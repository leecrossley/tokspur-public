//! One direct worker, one command in flight, independent GPU-resident slots.
//! Switches, prefill plans and suffix stages are control records. They never
//! enter the MTP event stream or replace the reply validating the next packet.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
struct BankBytes {
    target: u64,
    draft: u64,
}

struct SwitchAck {
    banks: BankBytes,
    times: (u64, u64),
    copied: u64,
}

pub(super) struct LiveLanes {
    active: usize,
    // The active state lives in OwnedWorker::lane. Its entry here is empty.
    suspended: Vec<LaneState>,
    last_switch: SwitchAck,
    // Indexed by physical slot even while selected. Planning reserves a
    // binding but cannot change the slot's previous MTP reply.
    bindings: Vec<Option<Binding>>,
    // Like the native plan, this follows the physical slot across switches.
    // A new validated plan replaces an abandoned ordinary prefill.
    pages: Vec<Option<PageRestore>>,
    retired: [(u64, u64); 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Root {
    slot: usize,
    epoch: u64,
    generation: u64,
    cut: usize,
}

impl Root {
    fn parse(value: &Json) -> Result<Self> {
        let slot = worker_integer(value, "slot")?;
        let epoch = worker_integer(value, "epoch")?;
        let generation = worker_integer(value, "generation")?;
        let cut = worker_integer(value, "cut")?;
        require(
            value.object()?.len() == 4
                && slot < 4
                && epoch > 0
                && generation > 0
                && (1..32_766).contains(&cut),
            "invalid live prompt root",
        )?;
        Ok(Self {
            slot: slot as usize,
            epoch,
            generation,
            cut: cut as usize,
        })
    }

    fn same_parent(self, other: Self) -> bool {
        (self.slot, self.epoch, self.generation) == (other.slot, other.epoch, other.generation)
    }

    fn json(self) -> Json {
        Json::new_object([
            ("slot", Json::integer(self.slot as u64)),
            ("epoch", Json::integer(self.epoch)),
            ("generation", Json::integer(self.generation)),
            ("cut", Json::integer(self.cut as u64)),
        ])
    }
}

// No capability or parent pin. Only a partial hit needs this additional
// check of its first reset and each unmodified suffix packet.
struct PageRestore {
    ids: Vec<u32>,
    chunks: std::vec::IntoIter<usize>,
    position: usize,
}

impl PageRestore {
    fn rows(&self) -> Result<usize> {
        self.chunks
            .as_slice()
            .first()
            .copied()
            .ok_or(WorkerError::Refused("live page plan exhausted"))
    }

    fn admit(&self, body: &Json, command: &Admitted) -> Result<()> {
        let rows = self.rows()?;
        let end = self.position + rows;
        let first = self.position == 0;
        require(
            command.reset == first
                && command.input_count == rows as u64
                && command.output_count == 0
                && worker_field(body, "prefill_final")?.boolean()? == (end == self.ids.len())
                && body.find("retain_live_prompt")?.is_none()
                && body.find("live_inherited")?.is_none()
                && body.find("lane_prompt")?.is_some() == first
                && body.find("sampling")?.is_some() == first
                && body.find("seed")?.is_some() == first
                && body.object()?.len() == if first { 7 } else { 4 },
            "input differs from live page plan",
        )?;
        if first {
            check_ids(worker_field(body, "lane_prompt")?, &self.ids)?;
        }
        check_ids(worker_field(body, "tokens")?, &self.ids[self.position..end])
    }

    fn commit(&mut self, done: &Json) -> Result<bool> {
        let rows = self.rows()?;
        let end = self.position + rows;
        let first = self.position == 0;
        let restored = if first { rows as u64 } else { 0 };
        let reuse = done
            .find("checkpoint_reuse")?
            .map(Json::string)
            .transpose()?;
        require(
            worker_integer(done, "committed_prefix")? == end as u64
                && worker_integer(done, "checkpoint_restored_tokens")? == restored
                && worker_integer(done, "replayed_input_tokens")? == rows as u64 - restored
                && (reuse == Some(b"restored")) == first
                && !matches!(reuse, Some(b"ssd_restored"))
                && matches!(
                    done.find("checkpoint_ssd_restored")?,
                    None | Some(Json::Bool(false))
                )
                && done.find("lane_restored_prefix")?.is_none()
                && done.find("exact_prompt_logits")?.is_none()
                && (!first || done.find("logits_available")? == Some(&Json::Bool(false))),
            "worker diverged from live page restore",
        )?;
        self.position = end;
        let consumed = self.chunks.next();
        debug_assert_eq!(consumed, Some(rows));
        Ok(end == self.ids.len())
    }
}

struct Binding {
    root: Root,
    ids: Vec<u32>,
    // Parent only. A seal never changes the original prompt cut or the
    // binding used to retire this slot.
    latest: Option<Vec<u32>>,
    chunks: std::vec::IntoIter<usize>,
    position: usize,
    // A staged child has physically inherited the cut, but its first MTP
    // packet does not commit until the final layer group completes.
    stage: u64,
}

impl Binding {
    fn prefix(&self, point: Root) -> Option<&[u32]> {
        if !self.root.same_parent(point) || self.position != self.ids.len() {
            return None;
        }
        if self.root == point {
            self.ids.get(..point.cut)
        } else {
            self.latest.as_deref().filter(|ids| ids.len() == point.cut)
        }
    }
}

// Six layer groups over the original width. The sixth is the regular reset.
const SUFFIX_STAGES: u64 = 5;

impl LiveLanes {
    // Planned children pin the same point as attached children, including
    // before the first inherited packet. Only one cut may have borrowers.
    fn children(&self, parent: Root) -> impl Iterator<Item = Root> + '_ {
        self.bindings
            .iter()
            .enumerate()
            .filter_map(move |(slot, binding)| {
                let point = binding.as_ref()?.root;
                (slot != parent.slot && point.same_parent(parent)).then_some(point)
            })
    }

    fn staging_slot(&self) -> Option<usize> {
        self.bindings
            .iter()
            .position(|b| b.as_ref().is_some_and(|b| b.stage != 0))
    }

    // Only an attached child may exchange a target tail via scratch.
    // A reservation has not changed any physical rows yet.
    fn copy_limit(&self, slot: usize) -> u64 {
        if self.bindings[slot]
            .as_ref()
            .is_some_and(|b| b.root.slot != slot && (b.position > b.root.cut || b.stage != 0))
        {
            self.last_switch.banks.target.saturating_mul(3)
        } else {
            0
        }
    }

    // Check the full acknowledged prompt or a later explicit seal. Never
    // borrow ancestry from a previous occupant or a still-planned sibling.
    fn check_root(&self, root: Root, retain: bool, ids: &[u32], marker: Option<u32>) -> Result<()> {
        require(
            root.slot < self.suspended.len()
                && root.cut < ids.len()
                && retain == (self.active == root.slot),
            "invalid live root owner or length",
        )?;
        let header = ids
            .iter()
            .rposition(|id| Some(*id) == marker)
            .filter(|at| ids.len() - *at <= 7);
        if retain {
            require(
                header == Some(root.cut)
                    && (root.epoch, root.generation) > self.retired[self.active],
                "invalid or retired live root marker",
            )
        } else {
            require(
                header.is_some_and(|at| at > root.cut)
                    && self.children(root).all(|point| point == root)
                    && self.bindings[root.slot]
                        .as_ref()
                        .and_then(|owner| owner.prefix(root))
                        == Some(&ids[..root.cut]),
                "missing or mismatched live prompt root",
            )
        }
    }

    pub(super) fn admit_packet(&self, body: &Json, command: &Admitted) -> Result<()> {
        let inherited = body.find("live_inherited")?;
        // There is one shared prefill scratch area. A paused child permits
        // generation on other slots, but never a competing input packet.
        if command.input_count != 0 {
            require(
                self.staging_slot().is_none_or(|slot| slot == self.active),
                "live child owns prefill scratch",
            )?;
        }
        if let Some(page) = &self.pages[self.active] {
            return page.admit(body, command);
        }
        let Some(binding) = &self.bindings[self.active] else {
            return require(inherited.is_none(), "unplanned live prompt inheritance");
        };
        let Some(&rows) = binding.chunks.as_slice().first() else {
            return require(
                inherited.is_none() && !command.reset && command.input_count == 0,
                "cannot replace a pinned prompt",
            );
        };
        let child = binding.root.slot != self.active;
        let start = binding.position;
        let end = start + rows;
        let first = if child {
            start == binding.root.cut
        } else {
            start == 0
        };
        let last = end == binding.ids.len();
        require(
            matches!(binding.stage, 0 | SUFFIX_STAGES)
                && command.reset == first
                && command.input_count == rows as u64
                && command.output_count == 0
                && worker_field(body, "prefill_final")?.boolean()? == last
                && body.find("retain_live_prompt")?
                    == (last && !child).then_some(&Json::Bool(true))
                && inherited.map(Json::unsigned_integer).transpose()?
                    == (first && child).then_some(start as u64),
            "input differs from live fork plan",
        )?;
        // A multi-packet parent supplies the entire rendered prompt once.
        // A child supplies only suffix IDs, including on the reset packet.
        if first && !child && !last {
            check_ids(worker_field(body, "lane_prompt")?, &binding.ids)?;
        } else {
            require(
                body.find("lane_prompt")?.is_none(),
                "unexpected live lane prompt",
            )?;
        }
        if first && child {
            require(
                body.object()?.len() == 7
                    && body.find("sampling")?.is_some()
                    && body.find("seed")?.is_some(),
                "invalid inherited reset packet",
            )?;
        }
        check_ids(worker_field(body, "tokens")?, &binding.ids[start..end])
    }

    // Publish on validated DONE, including a drained cancellation. This
    // records the physical frontier, not delivery of an HTTP response.
    pub(super) fn commit_input(&mut self, done: &Json) -> Result<()> {
        if let Some(page) = &mut self.pages[self.active] {
            if page.commit(done)? {
                self.pages[self.active] = None;
            }
            return Ok(());
        }
        if let Some(binding) = &mut self.bindings[self.active] {
            if binding.root.slot != self.active && binding.position == binding.root.cut {
                // The first child reset copies the target point and owner
                // tail once, plus one draft window. Each fits its own bank.
                let banks = self.last_switch.banks;
                for (field, limit) in [
                    ("live_target_copy_bytes", banks.target),
                    ("live_draft_copy_bytes", banks.draft),
                ] {
                    let bytes = worker_integer(done, field)?;
                    require(
                        bytes > 0 && bytes <= limit && bytes.is_multiple_of(4),
                        "invalid live inheritance copy charge",
                    )?;
                }
            }
            let rows = binding
                .chunks
                .next()
                .ok_or(WorkerError::Refused("unexpected live prompt input"))?;
            require(
                worker_integer(done, "committed_prefix")? == (binding.position + rows) as u64,
                "live fork input frontier changed",
            )?;
            binding.position += rows;
            binding.stage = 0;
        }
        Ok(())
    }
}

fn check_ids(tokens: &Json, ids: &[u32]) -> Result<()> {
    let tokens = tokens.array()?;
    require(tokens.len() == ids.len(), "live fork input length changed")?;
    for (token, &expected) in tokens.iter().zip(ids) {
        require(
            token.unsigned_integer()? == u64::from(expected),
            "live fork input IDs changed",
        )?;
    }
    Ok(())
}

/// A complete, validated partition of the submitted prompt. An exact hit
/// still consumes one ordinary reset packet containing all of its IDs.
#[derive(Debug)]
pub struct LivePrefillPlan {
    pub slot: usize,
    pub chunks: std::vec::IntoIter<usize>,
    pub restored: u64,
    pub inherited: u64,
}

impl LivePrefillPlan {
    /// Refuse malformed control traffic before it occupies a scheduler turn.
    pub fn validate_root(value: &Json) -> Result<()> {
        Root::parse(value).map(|_| ())
    }

    /// Check the whole reply before any MTP input is submitted. Both the
    /// owned worker and the session's in-process target use this contract.
    pub fn parse(ack: &Json, length: usize, packet: usize, retain: bool) -> Result<Self> {
        Self::parse_plan(ack, length, packet, retain, None, None)
    }

    /// Ordinary, unretained input only. Supply the trusted pre-header cut
    /// only when this worker negotiated page restoration at startup.
    pub fn parse_with_page_restore(
        ack: &Json,
        length: usize,
        packet: usize,
        cut: usize,
    ) -> Result<Self> {
        Self::parse_plan(ack, length, packet, false, None, Some(cut))
    }

    /// Fork plans carry a checked worker-local identity. Child
    /// chunks cover only the suffix, with packet boundaries from its start.
    pub fn parse_root(
        ack: &Json,
        length: usize,
        packet: usize,
        retain: bool,
        root: &Json,
    ) -> Result<Self> {
        Self::parse_plan(ack, length, packet, retain, Some(Root::parse(root)?), None)
    }

    fn parse_plan(
        ack: &Json,
        length: usize,
        packet: usize,
        retain: bool,
        root: Option<Root>,
        page_cut: Option<usize>,
    ) -> Result<Self> {
        let slot = worker_integer(ack, "slot")?;
        require(
            (1..=32_766).contains(&length)
                && packet > 0
                && ack.object()?.len() == (if root.is_some() { 7 } else { 5 })
                && event_is(ack, "live_prefill_plan")?
                && worker_integer(ack, "length")? == length as u64
                && slot < 4,
            "invalid live prefill plan identity",
        )?;
        let restored = worker_integer(ack, "restored")?;
        let inherited = if let Some(root) = root {
            let cut = if retain { 0 } else { root.cut };
            require(
                root.cut < length
                    && retain == (slot == root.slot as u64)
                    && Root::parse(worker_field(ack, "live_root")?)? == root
                    && worker_integer(ack, "inherited")? == cut as u64
                    && restored == 0,
                "invalid live fork plan acknowledgement",
            )?;
            cut
        } else {
            0
        };
        let length = length - inherited;
        let counts = worker_field(ack, "chunks")?.array()?;
        require(
            !counts.is_empty() && counts.len() <= length,
            "invalid live prefill chunk count",
        )?;
        let exact = restored == length as u64 && length <= packet && counts.len() == 1;
        // The first logical packet restores R IDs. Keep the original
        // packet origin for every suffix chunk, including a short tail.
        let page = page_cut.is_some_and(|cut| cut < length && restored <= cut as u64)
            && restored >= 2048
            && restored.is_multiple_of(512)
            && restored <= packet as u64
            && counts.len() >= 2
            && counts[0].unsigned_integer()? == restored;
        require(
            restored == 0 || (!retain && root.is_none() && (exact || page)),
            "invalid live prefill restore",
        )?;
        let mut chunks = Vec::with_capacity(counts.len());
        let mut offset = 0;
        for chunk in counts {
            let count = chunk.unsigned_integer()?;
            // Even two individually short chunks may cross an original
            // MTP packet boundary and change the model's arithmetic.
            let room = (length - offset).min(packet - offset % packet);
            require(
                count > 0 && count <= room as u64,
                "invalid live prefill chunk",
            )?;
            offset += count as usize;
            chunks.push(count as usize);
        }
        require(offset == length, "incomplete live prefill plan")?;
        Ok(Self {
            slot: slot as usize,
            chunks: chunks.into_iter(),
            restored,
            inherited: inherited as u64,
        })
    }
}

impl OwnedWorker {
    /// Reserve all independent GPU banks before the first input. Slot zero is
    /// selected by this command. An older worker must never see a switch.
    pub fn prepare_live_lanes(&mut self, count: usize, deadline: Instant) -> Result<()> {
        if let Some(latest) = self.ready_value.find("live_latest_forks_v1")? {
            require(
                latest.boolean()?
                    && self.ready_value.find("live_prompt_forks_v1")? == Some(&Json::Bool(true)),
                "invalid live latest capability",
            )?;
        }
        if let Some(reservations) = self.ready_value.find("live_page_reservations_v1")? {
            require(
                reservations.boolean()?
                    && self.ready_value.find("live_page_restore_v1")? == Some(&Json::Bool(true)),
                "invalid live page reservation capability",
            )?;
        }
        require(
            (2..=4).contains(&count)
                && self.live_lanes.is_none()
                && self.options.live_prompt_marker.is_some()
                && self.options.context_length == 32_768
                && !self.options.overlap_prefill
                && self.broker_epoch == 0
                && !self.resync_after_pressure
                && !self.lane.needs_reset
                && self.lane.last_response == self.ready_value
                && self.ready_value.find("live_prompt_points")? == Some(&Json::Bool(true))
                && self.ready_value.find("live_gpu_lanes_v1")? == Some(&Json::Bool(true))
                && self.ready_value.find("live_prefill_plan_v2")? == Some(&Json::Bool(true)),
            "GPU lanes require a fresh live-capable worker and two to four slots",
        )?;
        self.switch_live(0, count, 0, deadline)
    }

    /// Bind a slot at a fully drained packet boundary. The generation may
    /// still own unpublished overflow. Its physical prefix includes those IDs.
    pub fn select_live_lane(&mut self, slot: usize, deadline: Instant) -> Result<()> {
        let lanes = self
            .live_lanes
            .as_mut()
            .ok_or(WorkerError::Refused("GPU lanes are not prepared"))?;
        require(
            !self.io.closed && !self.io.failed && slot < lanes.suspended.len(),
            "unavailable GPU slot",
        )?;
        if lanes.active == slot {
            lanes.last_switch.times = (0, 0);
            lanes.last_switch.copied = 0;
            return Ok(());
        }
        let previous = &lanes.suspended[slot].last_response;
        let position = if let Some(binding) = lanes.bindings[slot].as_ref().filter(|b| b.stage != 0)
        {
            // No synthetic DONE. The MTP peer still uses the previous reply
            // while the native slot switches at the exact inherited cut.
            binding.root.cut as u64
        } else if event_is(previous, "ready")? {
            0
        } else {
            worker_integer(previous, "committed_prefix")?
        };
        let count = lanes.suspended.len();
        self.switch_live(slot, count, position, deadline)
    }

    /// Ask the bound slot for its native prompt partition. Planning a fresh
    /// reset must preserve the old generation, including pending output and
    /// any reset requirement, until the first input packet actually commits.
    pub fn plan_live_prefill(&mut self, command: &Json, deadline: Instant) -> Result<Json> {
        let lanes = self
            .live_lanes
            .as_ref()
            .ok_or(WorkerError::Refused("GPU lanes are not prepared"))?;
        let slot = lanes.active;
        let tokens = worker_field(command, "live_prefill_plan")?.array()?;
        let retain = worker_field(command, "retain_live_prompt")?.boolean()?;
        let root = command.find("live_root")?.map(Root::parse).transpose()?;
        let length = tokens.len();
        // Leave space for a generated token and the singleton verification pad.
        require(
            command.object()?.len() == 2 + usize::from(root.is_some())
                && lanes.bindings[slot].is_none()
                && lanes.staging_slot().is_none()
                && length > 0
                && length <= self.options.context_length.saturating_sub(2) as usize,
            "invalid live prefill request",
        )?;
        let pages = root.is_none()
            && !retain
            && length > 2048
            && self.ready_value.find("live_page_restore_v1")? == Some(&Json::Bool(true));
        let mut ids = Vec::new();
        if root.is_some() {
            require(
                self.ready_value.find("live_prompt_forks_v1")? == Some(&Json::Bool(true))
                    && !generation_active(&self.lane.last_response)?,
                "live root requires an idle, fork-capable worker",
            )?;
        }
        if pages || root.is_some() {
            ids.reserve(length);
        }
        for id in tokens {
            let id = id.unsigned_integer()?;
            require(id < 248_320, "live plan token outside vocabulary")?;
            if pages || root.is_some() {
                ids.push(id as u32);
            }
        }
        if let Some(root) = root {
            lanes.check_root(root, retain, &ids, self.options.live_prompt_marker)?;
        }
        let page_cut = if pages {
            ids.iter()
                .rposition(|id| Some(*id) == self.options.live_prompt_marker)
                .filter(|&cut| length - cut <= 7)
        } else {
            None
        };
        let packet = crate::mtp_wire::mtp_input_packet(&self.ready_value)? as usize;
        let (ack, plan) = self.live_control(command, deadline, |ack| {
            let plan = LivePrefillPlan::parse_plan(&ack, length, packet, retain, root, page_cut)?;
            require(plan.slot == slot, "unexpected live prefill plan slot")?;
            Ok((ack, plan))
        })?;
        let lanes = self
            .live_lanes
            .as_mut()
            .ok_or(WorkerError::Refused("missing GPU lanes"))?;
        lanes.pages[slot] = None;
        if let Some(root) = root {
            lanes.bindings[slot] = Some(Binding {
                root,
                ids,
                latest: None,
                chunks: plan.chunks,
                position: plan.inherited as usize,
                stage: 0,
            });
        } else if plan.restored != 0 && plan.restored < length as u64 {
            lanes.pages[slot] = Some(PageRestore {
                ids,
                chunks: plan.chunks,
                position: 0,
            });
        }
        Ok(ack)
    }

    /// Release an ordinary plan's host reservation without selecting its GPU
    /// slot or changing the previous MTP reply. A drained reset DONE already
    /// consumed the reservation, even if HTTP delivery was cancelled.
    pub fn cancel_live_page(&mut self, slot: usize, deadline: Instant) -> Result<()> {
        let page = self
            .live_lanes
            .as_ref()
            .and_then(|lanes| lanes.pages.get(slot))
            .ok_or(WorkerError::Refused("unavailable GPU slot"))?;
        if page.as_ref().is_none_or(|page| page.position != 0)
            || self.ready_value.find("live_page_reservations_v1")? != Some(&Json::Bool(true))
        {
            return Ok(());
        }
        let command = Json::new_object([("live_cancel_page", Json::integer(slot as u64))]);
        self.live_control(&command, deadline, |ack| {
            require(
                ack.object()?.len() == 2
                    && event_is(&ack, "live_cancel_page")?
                    && worker_integer(&ack, "slot")? == slot as u64,
                "invalid live page cancellation acknowledgement",
            )
        })?;
        let lanes = self
            .live_lanes
            .as_mut()
            .ok_or(WorkerError::Refused("missing GPU lanes"))?;
        lanes.pages[slot] = None;
        Ok(())
    }

    /// Seal a complete published parent frontier without changing its prompt
    /// point or MTP reply. The caller owns text publication. The worker checks
    /// the inherited IDs against its own lane before admitting a child.
    pub fn seal_live_latest(&mut self, root: &Json, ids: &[u32], deadline: Instant) -> Result<()> {
        let root = Root::parse(root)?;
        let lanes = self
            .live_lanes
            .as_ref()
            .ok_or(WorkerError::Refused("GPU lanes are not prepared"))?;
        let slot = lanes.active;
        let owner = lanes.bindings[slot]
            .as_ref()
            .ok_or(WorkerError::Refused("missing live parent"))?;
        let done = &self.lane.last_response;
        require(
            self.ready_value.find("live_latest_forks_v1")? == Some(&Json::Bool(true))
                && root.slot == slot
                && owner.root.same_parent(root)
                && owner.position == owner.ids.len()
                && root.cut == ids.len()
                && root.cut > owner.ids.len()
                && ids.starts_with(&owner.ids)
                && owner
                    .latest
                    .as_ref()
                    .is_none_or(|prior| ids.starts_with(prior))
                && ids.iter().all(|&id| id < 248_320)
                && lanes.children(root).next().is_none()
                && lanes.staging_slot().is_none()
                && !self.lane.needs_reset
                && event_is(done, "done")?
                && worker_integer(done, "committed_prefix")? == root.cut as u64
                && worker_integer(worker_field(done, "native_mtp_generation")?, "overflow")? == 0,
            "invalid or busy live latest frontier",
        )?;
        let ids = ids.to_vec();
        let command = Json::new_object([("live_seal_latest", root.json())]);
        self.live_control(&command, deadline, |ack| {
            require(
                ack.object()?.len() == 5
                    && event_is(&ack, "live_seal_latest")?
                    && worker_integer(&ack, "slot")? == slot as u64
                    && Root::parse(worker_field(&ack, "live_root")?)? == root
                    && worker_integer(&ack, "position")? == root.cut as u64
                    && worker_integer(&ack, "deferred_rows")? <= 16,
                "invalid live latest acknowledgement",
            )
        })?;
        let owner = self
            .live_lanes
            .as_mut()
            .and_then(|lanes| lanes.bindings[slot].as_mut())
            .ok_or(WorkerError::Refused("missing live parent"))?;
        owner.latest = Some(ids);
        Ok(())
    }

    /// Advance one group of a single short inherited packet. Its full suffix
    /// stays bound to this slot across switches. Only the matching ordinary
    /// reset after stage five (or an explicit release) frees prefill scratch.
    pub fn stage_live_suffix(&mut self, command: &Json, deadline: Instant) -> Result<Json> {
        let lanes = self
            .live_lanes
            .as_ref()
            .ok_or(WorkerError::Refused("GPU lanes are not prepared"))?;
        let slot = lanes.active;
        let binding = lanes.bindings[slot]
            .as_ref()
            .ok_or(WorkerError::Refused("missing live suffix plan"))?;
        let root = binding.root;
        let group = worker_integer(command, "live_suffix_stage")?;
        let rows = binding.ids.len() - root.cut;
        require(
            self.ready_value.find("live_suffix_stages_v1")? == Some(&Json::Bool(true))
                && command.object()?.len() == 3
                && worker_integer(command, "slot")? == slot as u64
                && Root::parse(worker_field(command, "live_root")?)? == root
                && root.slot != slot
                && binding.position == root.cut
                && (2..=32).contains(&rows)
                && binding.chunks.as_slice() == [rows]
                && lanes.staging_slot().is_none_or(|owner| owner == slot)
                && group == binding.stage + 1
                && group <= SUFFIX_STAGES
                && !generation_active(&self.lane.last_response)?,
            "invalid live suffix stage",
        )?;
        let ack = self.live_control(command, deadline, |ack| {
            require(
                ack.object()?.len() == 6
                    && event_is(&ack, "live_suffix_stage")?
                    && worker_integer(&ack, "slot")? == slot as u64
                    && worker_integer(&ack, "group")? == group
                    && worker_integer(&ack, "position")? == root.cut as u64
                    && worker_integer(&ack, "rows")? == rows as u64
                    && Root::parse(worker_field(&ack, "live_root")?)? == root,
                "invalid live suffix stage acknowledgement",
            )?;
            Ok(ack)
        })?;
        let binding = self
            .live_lanes
            .as_mut()
            .and_then(|lanes| lanes.bindings[slot].as_mut())
            .ok_or(WorkerError::Refused("missing live suffix binding"))?;
        binding.stage = group;
        Ok(ack)
    }

    /// Slot whose incomplete inherited input still owns prefill scratch.
    pub fn live_staging_slot(&self) -> Option<usize> {
        self.live_lanes.as_ref()?.staging_slot()
    }

    /// Acknowledged root binding, including a plan awaiting its reset packet.
    pub fn live_slot_root(&self, slot: usize) -> Option<Json> {
        if self.io.failed || self.io.closed {
            return None;
        }
        let lanes = self.live_lanes.as_ref()?;
        Some(lanes.bindings.get(slot)?.as_ref()?.root.json())
    }

    /// Drop the selected slot's binding, including a plan cancelled before
    /// reset. Keep the parent pinned until the last child has been released.
    pub fn release_live_root(&mut self, root: &Json, deadline: Instant) -> Result<u64> {
        let root = Root::parse(root)?;
        let lanes = self
            .live_lanes
            .as_ref()
            .ok_or(WorkerError::Refused("GPU lanes are not prepared"))?;
        let slot = lanes.active;
        require(
            lanes.bindings[slot]
                .as_ref()
                .is_some_and(|b| b.root == root)
                && !generation_active(&self.lane.last_response)?
                && (slot != root.slot || lanes.children(root).next().is_none()),
            "invalid or busy live root release",
        )?;
        let limit = lanes.copy_limit(slot);
        let command = Json::new_object([("live_release", root.json())]);
        let copied = self.live_control(&command, deadline, |ack| {
            let copied = worker_integer(&ack, "copied_state_bytes")?;
            require(
                ack.object()?.len() == 5
                    && event_is(&ack, "live_release")?
                    && worker_integer(&ack, "slot")? == slot as u64
                    && Root::parse(worker_field(&ack, "live_root")?)? == root
                    && worker_integer(&ack, "position")? == 0
                    && copied <= limit
                    && copied.is_multiple_of(4),
                "invalid live root release acknowledgement",
            )?;
            Ok(copied)
        })?;
        let lanes = self
            .live_lanes
            .as_mut()
            .ok_or(WorkerError::Refused("missing GPU lanes"))?;
        lanes.bindings[slot] = None;
        if slot == root.slot {
            lanes.retired[slot] = (root.epoch, root.generation);
        }
        self.lane = LaneState {
            last_response: Arc::clone(&self.ready_value),
            ..Default::default()
        };
        Ok(copied)
    }

    /// Native (drain, bind) nanoseconds for the last successful switch.
    /// Selecting the already-bound slot reports (0, 0).
    pub fn live_switch_times(&self) -> (u64, u64) {
        self.live_lanes
            .as_ref()
            .map_or((0, 0), |lanes| lanes.last_switch.times)
    }

    /// GPU state traffic for the last successful switch, excluding release.
    pub fn live_switch_copy_bytes(&self) -> u64 {
        self.live_lanes
            .as_ref()
            .map_or(0, |lanes| lanes.last_switch.copied)
    }

    /// Total resident (target, draft) byte charge for all negotiated banks.
    /// Acknowledgement validation bounds their sum by the lane allowance.
    pub fn live_bank_bytes(&self) -> (u64, u64) {
        self.live_lanes.as_ref().map_or((0, 0), |lanes| {
            let banks = lanes.last_switch.banks;
            (banks.target, banks.draft)
        })
    }

    /// Read a slot without binding it. A never-used slot has the ready reply.
    /// Invalid, unprepared and retired slots have no reply.
    pub fn live_lane_response(&self, slot: usize) -> &Json {
        match &self.live_lanes {
            Some(lanes) if !self.io.failed && !self.io.closed && slot < lanes.suspended.len() => {
                if lanes.active == slot {
                    &self.lane.last_response
                } else {
                    &lanes.suspended[slot].last_response
                }
            }
            _ => &Json::Null,
        }
    }

    fn live_control<T>(
        &mut self,
        command: &Json,
        deadline: Instant,
        validate: impl FnOnce(Json) -> Result<T>,
    ) -> Result<T> {
        let deadline = deadline.min(Instant::now() + self.options.step_timeout);
        require(
            !self.io.closed && !self.io.failed,
            "live worker unavailable",
        )?;
        if Instant::now() >= deadline {
            return Err(WorkerError::Cancelled(
                "live control expired before submission",
            ));
        }
        let mut bytes = command.dump_limited(self.io.line_limit.saturating_sub(1))?;
        bytes.push(b'\n');
        let result = self
            .io
            .exchange_live_control(&bytes, deadline)
            .and_then(|ack| {
                if event_is(&ack, "error")?
                    && host_pressure_refusal(&ack, self.options.context_length)?
                {
                    return Err(WorkerError::HostMemoryPressure);
                }
                validate(ack)
            });
        match result {
            Ok(value) => Ok(value),
            // Only a timeout before the first byte can safely leave bindings intact.
            Err(error @ WorkerError::Cancelled(_)) => Err(error),
            Err(error) => {
                self.invalidate();
                Err(match error {
                    WorkerError::HostMemoryPressure => error,
                    _ => WorkerError::CommandInvalidated(Some(Box::new(error))),
                })
            }
        }
    }

    fn switch_live(
        &mut self,
        slot: usize,
        count: usize,
        position: u64,
        deadline: Instant,
    ) -> Result<()> {
        let budget = worker_integer(&self.ready_value, "parked_lane_budget_bytes")?;
        require(budget != 0, "GPU lanes require a memory allowance")?;
        let mut fields = vec![("live_switch", Json::integer(slot as u64))];
        let banks = self
            .live_lanes
            .as_ref()
            .map(|lanes| lanes.last_switch.banks);
        if banks.is_none() {
            fields.push(("live_gpu_lanes", Json::integer(count as u64)));
        }
        let copy_limit = self.live_lanes.as_ref().map_or(0, |lanes| {
            lanes
                .copy_limit(lanes.active)
                .saturating_add(lanes.copy_limit(slot))
        });
        let last_switch = self.live_control(&Json::new_object(fields), deadline, |ack| {
            let switch = validate_switch(&ack, slot, count, position, budget, copy_limit)?;
            require(
                banks.is_none_or(|previous| previous == switch.banks),
                "GPU bank sizes changed during a switch",
            )?;
            Ok(switch)
        })?;

        // Publish only after checking the complete acknowledgement. Moving the
        // state preserves all previous-response counters without cloning a packet.
        if let Some(lanes) = &mut self.live_lanes {
            // Pass the empty placeholder to the new active slot without
            // allocating a fresh snapshot for every switch.
            std::mem::swap(&mut self.lane, &mut lanes.suspended[lanes.active]);
            std::mem::swap(&mut self.lane, &mut lanes.suspended[slot]);
            lanes.active = slot;
            lanes.last_switch = last_switch;
        } else {
            let mut suspended = vec![self.lane.clone(); count];
            suspended[0] = LaneState::default();
            self.live_lanes = Some(LiveLanes {
                active: 0,
                suspended,
                last_switch,
                bindings: (0..count).map(|_| None).collect(),
                pages: (0..count).map(|_| None).collect(),
                retired: [(0, 0); 4],
            });
        }
        Ok(())
    }
}

// The common MTP validator checks active, pending and remaining. A live
// abort must also retire this exact V2 generation before a slot can be reused.
pub(super) fn validate_abort(command: &Json, done: &Json) -> Result<()> {
    let generation = worker_field(done, "native_mtp_generation")?;
    let id = worker_integer(worker_field(command, "mtp_generation")?, "id")?;
    require(
        worker_integer(generation, "id")? == id
            && worker_integer(generation, "committed")? == 0
            && worker_integer(generation, "emitted")? == 0
            && worker_integer(generation, "overflow")? == 0
            && worker_integer(generation, "remaining_compute")? == 0,
        "live generation abort did not drain its slot",
    )
}

fn generation_active(response: &Json) -> Result<bool> {
    match response.find("native_mtp_generation")? {
        Some(generation) => Ok(worker_field(generation, "active")?.boolean()?),
        None => Ok(false),
    }
}

fn validate_switch(
    ack: &Json,
    slot: usize,
    count: usize,
    position: u64,
    budget: u64,
    copy_limit: u64,
) -> Result<SwitchAck> {
    let banks = BankBytes {
        target: worker_integer(ack, "target_bytes")?,
        draft: worker_integer(ack, "draft_bytes")?,
    };
    // Every field is required, including the integer timings. Reject unnegotiated
    // fields such as a broker epoch or MTP events on this direct worker channel.
    let times = (
        worker_integer(ack, "drain_ns")?,
        worker_integer(ack, "bind_ns")?,
    );
    let copied = worker_integer(ack, "copied_state_bytes")?;
    require(
        ack.object()?.len() == 10
            && event_is(ack, "live_switch")?
            && worker_integer(ack, "slot")? == slot as u64
            && worker_integer(ack, "gpu_lanes")? == count as u64
            && worker_integer(ack, "position")? == position
            && worker_field(ack, "restored")?.boolean()? == (position != 0)
            && copied <= copy_limit
            && copied.is_multiple_of(4)
            && banks.target != 0
            && banks.draft != 0
            && banks
                .target
                .checked_add(banks.draft)
                .is_some_and(|total| total <= budget),
        "invalid resident GPU switch acknowledgement",
    )?;
    Ok(SwitchAck {
        banks,
        times,
        copied,
    })
}

impl Io {
    fn exchange_live_control(&mut self, bytes: &[u8], deadline: Instant) -> Result<Json> {
        self.idle_check()?;
        let mut sent = 0;
        while sent < bytes.len() {
            if Instant::now() >= deadline {
                return Err(if sent == 0 {
                    WorkerError::Cancelled("live control expired before submission")
                } else {
                    WorkerError::Refused("partial live control timed out")
                });
            }
            let input = self
                .input
                .as_ref()
                .ok_or(WorkerError::Refused("missing worker input"))?;
            match sysfd::send(input.as_fd(), &bytes[sent..], 0) {
                Ok(0) => return Err(WorkerError::Refused("live control write failed")),
                Ok(n) => sent += n,
                Err(error) => match error.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => self.pump_channels(deadline, false, POLL_SLICE_MS, true)?,
                    _ => return Err(WorkerError::ControlSend(error)),
                },
            }
        }
        // No request cancellation probe may interrupt this transaction after
        // submission. Finish the control or lose the worker, including every slot.
        let ack = self.next(deadline)?;
        self.idle_check()?;
        Ok(ack)
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixStream;

    use tokspur_json::parse_json;

    use super::*;

    const PREPARE: &str = r#"{"live_switch":0,"live_gpu_lanes":4}"#;
    const FIRST: &str = r#"{"live_switch":0}"#;
    const LAST: &str = r#"{"live_switch":3}"#;
    const TIMEOUT: Duration = Duration::from_secs(3);

    fn ack(slot: usize, position: u64) -> String {
        format!(
            r#"{{"event":"live_switch","slot":{slot},"restored":{},"position":{position},"gpu_lanes":4,"target_bytes":1024,"draft_bytes":128,"copied_state_bytes":0,"drain_ns":11,"bind_ns":29}}"#,
            position != 0
        )
    }

    fn conversation(script: &[(&str, String)], exercise: impl FnOnce(&mut OwnedWorker)) {
        let (input, peer_in) = sysfd::socket_pair().unwrap();
        let (output, peer_out) = sysfd::pipe_pair().unwrap();
        let (error, _peer_err) = sysfd::pipe_pair().unwrap();
        let (status, _peer_status) = sysfd::pipe_pair().unwrap();
        for fd in [&input, &output, &error, &status] {
            sysfd::make_nonblocking(fd.as_fd()).unwrap();
        }
        let ready = parse_json(br#"{"event":"ready","live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v2":true,"parked_lane_budget_bytes":4294967296}"#).unwrap();
        let mut worker = OwnedWorker {
            io: Io {
                input: Some(input),
                output: Some(output),
                error: Some(error),
                status: Some(status),
                step_timeout: TIMEOUT,
                line_limit: LINE_LIMIT,
                ..Default::default()
            },
            options: WorkerOptions {
                scalar_channel: true,
                dflash2_dir: "mock-drafter".into(),
                mtp_request_carry: true,
                live_prompt_marker: Some(42),
                parked_lanes_mib: 4096,
                context_length: 32_768,
                step_timeout: TIMEOUT,
                ..Default::default()
            },
            pacing: None,
            ready_value: Arc::new(ready.clone()),
            lane: LaneState {
                last_response: Arc::new(ready),
                ..Default::default()
            },
            live_lanes: None,
            resync_after_pressure: false,
            broker_epoch: 0,
            broker_command: 0,
            broker_lease: 0,
            broker_position: 0,
        };
        let socket = UnixStream::from(peer_in);
        socket.set_read_timeout(Some(TIMEOUT)).unwrap();
        let mut reader = BufReader::new(socket);
        let mut writer = File::from(peer_out);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for (expected, reply) in script {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    assert_eq!(
                        parse_json(line.as_bytes()).unwrap(),
                        parse_json(expected.as_bytes()).unwrap()
                    );
                    writer.write_all(format!("{reply}\n").as_bytes()).unwrap();
                }
            });
            exercise(&mut worker);
        });
    }

    #[test]
    fn marker_alone_cannot_enable_gpu_switches() {
        conversation(&[], |worker| {
            let ready = parse_json(br#"{"event":"ready","live_prompt_points":true,"parked_lane_budget_bytes":4294967296}"#).unwrap();
            worker.ready_value = Arc::new(ready);
            worker.lane.last_response = Arc::clone(&worker.ready_value);
            assert!(
                worker
                    .prepare_live_lanes(2, Instant::now() + TIMEOUT)
                    .is_err()
            );
            assert!(!worker.io.failed);
            assert!(worker.live_lane_response(0).is_null());
        });
    }

    const PLAN: &str =
        r#"{"live_prefill_plan":[10,11,12,13,14,15,16,17,18],"retain_live_prompt":true}"#;
    const PLANNED: &str =
        r#"{"event":"live_prefill_plan","length":9,"slot":3,"chunks":[3,5,1],"restored":0}"#;
    const SHORT: &str =
        r#"{"live_prefill_plan":[10,11,12,13,14,15,16,17],"retain_live_prompt":false}"#;
    const HIT: &str =
        r#"{"event":"live_prefill_plan","length":8,"slot":0,"chunks":[8],"restored":8}"#;

    const ROOT: &str = r#"{"slot":0,"epoch":11,"generation":12,"cut":2}"#;
    const PARENT: &str = r#"{"live_prefill_plan":[10,11,42],"retain_live_prompt":true,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":2}}"#;
    const CHILD: &str = r#"{"live_prefill_plan":[10,11,12,13,42],"retain_live_prompt":false,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":2}}"#;
    const PARENT_ACK: &str = r#"{"event":"live_prefill_plan","length":3,"slot":0,"chunks":[2,1],"restored":0,"inherited":0,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":2}}"#;
    const CHILD_ACK: &str = r#"{"event":"live_prefill_plan","length":5,"slot":3,"chunks":[2,1],"restored":0,"inherited":2,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":2}}"#;
    const INHERIT: &str = r#"{"tokens":[12,13],"generate":0,"reset":true,"sampling":{"temperature":0},"seed":1,"prefill_final":false,"live_inherited":2}"#;
    const RELEASE: &str = r#"{"live_release":{"slot":0,"epoch":11,"generation":12,"cut":2}}"#;

    fn released(slot: usize, copied: u64) -> String {
        format!(
            r#"{{"event":"live_release","slot":{slot},"live_root":{ROOT},"position":0,"copied_state_bytes":{copied}}}"#
        )
    }

    fn json(text: &str) -> Json {
        parse_json(text.as_bytes()).unwrap()
    }

    fn prepare_forks(worker: &mut OwnedWorker, deadline: Instant) {
        worker.ready_value = Arc::new(json(
            r#"{"event":"ready","live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v2":true,"live_prompt_forks_v1":true,"live_suffix_stages_v1":true,"parked_lane_budget_bytes":4294967296}"#,
        ));
        worker.lane.last_response = Arc::clone(&worker.ready_value);
        worker.prepare_live_lanes(4, deadline).unwrap();
    }

    // MTP validates the full DONE separately. Drive the worker-side plan
    // frontier directly so the socket transcript contains only control I/O.
    fn commit(worker: &mut OwnedWorker, packet: &str, position: u64) {
        let packet = json(packet);
        worker.admit(&packet).unwrap();
        let mut fields = vec![
            ("event", Json::from("done")),
            ("committed_prefix", Json::integer(position)),
        ];
        if let Some(inherited) = packet.find("live_inherited").unwrap() {
            fields.extend([
                ("live_inherited", inherited.clone()),
                ("live_target_copy_bytes", Json::integer(64)),
                ("live_draft_copy_bytes", Json::integer(16)),
            ]);
        }
        let done = Json::new_object(fields);
        worker
            .live_lanes
            .as_mut()
            .unwrap()
            .commit_input(&done)
            .unwrap();
        worker.lane.last_response = Arc::new(done);
    }

    #[test]
    fn inherited_copy_requires_aligned_charges_within_each_negotiated_bank() {
        conversation(&[(PREPARE, ack(0, 0)), (LAST, ack(3, 0))], |worker| {
            let deadline = Instant::now() + TIMEOUT;
            prepare_forks(worker, deadline);
            worker.select_live_lane(3, deadline).unwrap();
            let lanes = worker.live_lanes.as_mut().unwrap();
            let root = Root::parse(&json(ROOT)).unwrap();
            let plan =
                LivePrefillPlan::parse_root(&json(CHILD_ACK), 5, 8, false, &root.json()).unwrap();
            lanes.bindings[3] = Some(Binding {
                root,
                ids: vec![10, 11, 12, 13, 42],
                latest: None,
                chunks: plan.chunks,
                position: root.cut,
                stage: 0,
            });
            let receipt = |target, draft| {
                Json::new_object([
                    ("committed_prefix", Json::integer(4)),
                    ("live_inherited", Json::integer(2)),
                    ("live_target_copy_bytes", Json::integer(target)),
                    ("live_draft_copy_bytes", Json::integer(draft)),
                ])
            };
            for (target, draft) in [(0, 4), (4, 0), (6, 4), (4, 6), (1028, 4), (4, 132)] {
                assert!(lanes.commit_input(&receipt(target, draft)).is_err());
                assert_eq!(lanes.copy_limit(3), 0);
            }
            lanes.commit_input(&receipt(1024, 128)).unwrap();
            assert_ne!(lanes.copy_limit(3), 0);
        });
    }

    #[test]
    fn fork_plan_acknowledges_exact_identity_and_suffix_packet_boundaries() {
        let root = json(ROOT);
        let plan = LivePrefillPlan::parse_root(&json(CHILD_ACK), 5, 2, false, &root).unwrap();
        assert_eq!(plan.inherited, 2);
        assert_eq!(plan.chunks.collect::<Vec<_>>(), [2, 1]);
        let parent = LivePrefillPlan::parse_root(&json(PARENT_ACK), 3, 2, true, &root).unwrap();
        assert_eq!(parent.inherited, 0);
        assert!(LivePrefillPlan::parse(&json(CHILD_ACK), 5, 2, false).is_err());
        assert!(LivePrefillPlan::parse_root(&json(HIT), 8, 8, false, &root).is_err());
        assert!(LivePrefillPlan::parse_root(&json(CHILD_ACK), 5, 2, true, &root).is_err());
        // The first suffix packet may cross a full-prompt packet boundary.
        let unaligned = CHILD_ACK.replace("[2,1]", "[3]");
        assert!(LivePrefillPlan::parse_root(&json(&unaligned), 5, 3, false, &root).is_ok());
        for invalid in [
            CHILD_ACK.replace("[2,1]", "[1,2]"),
            CHILD_ACK.replace("[2,1]", "[2,2,1]"),
            CHILD_ACK.replace(r#""inherited":2"#, r#""inherited":0"#),
            CHILD_ACK.replace(r#""restored":0"#, r#""restored":3"#),
            CHILD_ACK.replace(r#""slot":3"#, r#""slot":0"#),
            CHILD_ACK.replace(r#""epoch":11"#, r#""epoch":1"#),
            CHILD_ACK.replace(r#""generation":12"#, r#""generation":13"#),
            CHILD_ACK.replace(r#""cut":2"#, r#""cut":3"#),
            CHILD_ACK.replace(r#""cut":2"#, r#""cut":2,"extra":0"#),
        ] {
            assert!(LivePrefillPlan::parse_root(&json(&invalid), 5, 2, false, &root).is_err());
        }
    }

    #[test]
    fn live_root_requires_negotiation_and_can_release_before_reset() {
        let root = json(ROOT);
        conversation(&[(PREPARE, ack(0, 0))], |worker| {
            let deadline = Instant::now() + TIMEOUT;
            worker.prepare_live_lanes(4, deadline).unwrap();
            assert!(worker.plan_live_prefill(&json(PARENT), deadline).is_err());
            assert!(worker.admit(&json(INHERIT)).is_err());
            assert!(worker.live_slot_root(0).is_none());
            assert!(!worker.io.failed);
        });
        let script = [
            (PREPARE, ack(0, 0)),
            (PARENT, PARENT_ACK.to_owned()),
            (RELEASE, released(0, 0)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            prepare_forks(worker, deadline);
            let previous = json(
                r#"{"event":"done","committed_prefix":17,"native_mtp_generation":{"active":false}}"#,
            );
            worker.lane.last_response = Arc::new(previous.clone());
            worker.lane.needs_reset = true;
            for invalid in [
                PARENT.replace("11,42", "11,12"),
                PARENT.replace(r#""epoch":11"#, r#""epoch":0"#),
                PARENT.replace(r#""generation":12"#, r#""generation":0"#),
                PARENT.replace(r#""cut":2"#, r#""cut":1.0"#),
                PARENT.replace(r#""slot":0"#, r#""slot":1"#),
                PARENT.replace("true", "false"),
            ] {
                assert!(worker.plan_live_prefill(&json(&invalid), deadline).is_err());
            }
            assert!(
                worker
                    .plan_live_prefill(&json(PARENT), Instant::now())
                    .is_err()
            );
            assert!(worker.live_slot_root(0).is_none());
            worker.plan_live_prefill(&json(PARENT), deadline).unwrap();
            assert_eq!(worker.live_slot_root(0), Some(root.clone()));
            assert!(worker.plan_live_prefill(&json(SHORT), deadline).is_err());
            assert!(
                worker
                    .release_live_root(&json(&ROOT.replace("12", "13")), deadline)
                    .is_err()
            );
            assert!(worker.release_live_root(&root, Instant::now()).is_err());
            assert_eq!(worker.last_response(), &previous);
            assert!(worker.lane.needs_reset);
            assert_eq!(worker.release_live_root(&root, deadline).unwrap(), 0);
            assert!(!worker.lane.needs_reset);
            assert_eq!(worker.last_response(), worker.ready());
            assert!(worker.live_slot_root(0).is_none());
            assert!(worker.release_live_root(&root, deadline).is_err());
            assert!(worker.plan_live_prefill(&json(PARENT), deadline).is_err());
            assert!(!worker.io.failed);
        });
    }

    #[test]
    fn child_is_one_shot_and_pins_its_own_parent_until_release() {
        let copied = |slot, pos| {
            ack(slot, pos).replace(r#""copied_state_bytes":0"#, r#""copied_state_bytes":16"#)
        };
        let script = [
            (PREPARE, ack(0, 0)),
            (PARENT, PARENT_ACK.to_owned()),
            (LAST, ack(3, 0)),
            (FIRST, ack(0, 2)),
            (LAST, ack(3, 0)),
            (CHILD, CHILD_ACK.to_owned()),
            (FIRST, ack(0, 3)),
            (LAST, ack(3, 0)),
            (FIRST, copied(0, 3)),
            (LAST, copied(3, 4)),
            (RELEASE, released(3, 8)),
            (FIRST, ack(0, 3)),
            (RELEASE, released(0, 0)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            let root = json(ROOT);
            prepare_forks(worker, deadline);
            worker.plan_live_prefill(&json(PARENT), deadline).unwrap();
            let first = r#"{"tokens":[10,11],"generate":0,"reset":true,"lane_prompt":[10,11,42],"prefill_final":false}"#;
            assert!(
                worker
                    .admit(&json(&first.replace("11,42", "11,43")))
                    .is_err()
            );
            commit(worker, first, 2);
            worker.select_live_lane(3, deadline).unwrap();
            assert!(worker.plan_live_prefill(&json(CHILD), deadline).is_err());
            worker.select_live_lane(0, deadline).unwrap();
            commit(
                worker,
                r#"{"tokens":[42],"generate":0,"reset":false,"prefill_final":true,"retain_live_prompt":true}"#,
                3,
            );
            let parent = worker.last_response().clone();
            worker.select_live_lane(3, deadline).unwrap();
            for invalid in [
                CHILD.replace("10,11", "10,12"),
                CHILD.replace("epoch\":11", "epoch\":12"),
                CHILD.replace("12,13,42", "42"),
            ] {
                assert!(worker.plan_live_prefill(&json(&invalid), deadline).is_err());
            }
            worker.plan_live_prefill(&json(CHILD), deadline).unwrap();
            // Two short physical chunks cannot be combined for staging.
            assert!(
                worker
                    .stage_live_suffix(&json(&stage(3, 1)), deadline)
                    .is_err()
            );
            assert_eq!(worker.live_slot_root(3), Some(root.clone()));
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.release_live_root(&root, deadline).is_err());
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 0);
            for invalid in [
                INHERIT.replace("12,13", "12,14"),
                INHERIT.replace("true", "false"),
                INHERIT.replace("false", "true"),
                INHERIT.replace(r#","seed":1"#, ""),
                INHERIT.replace(r#","live_inherited":2"#, ""),
                INHERIT.replace(r#""live_inherited":2"#, r#""live_inherited":1"#),
                INHERIT.replace(
                    r#""live_inherited":2"#,
                    r#""live_inherited":2,"stop_ids":[]"#,
                ),
            ] {
                assert!(worker.admit(&json(&invalid)).is_err());
            }
            commit(worker, INHERIT, 4);
            assert!(worker.admit(&json(INHERIT)).is_err());
            worker.select_live_lane(0, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 16);
            assert_eq!(worker.last_response(), &parent);
            assert!(worker.release_live_root(&root, deadline).is_err());
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 16);
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 0);
            commit(
                worker,
                r#"{"tokens":[42],"generate":0,"reset":false,"prefill_final":true}"#,
                5,
            );
            assert!(worker.admit(&json(INHERIT)).is_err());
            worker.lane.last_response = Arc::new(json(
                r#"{"event":"done","native_mtp_generation":{"active":true}}"#,
            ));
            assert!(worker.release_live_root(&root, deadline).is_err());
            worker.lane.last_response = Arc::new(json(
                r#"{"event":"done","native_mtp_generation":{"active":false}}"#,
            ));
            assert_eq!(worker.release_live_root(&root, deadline).unwrap(), 8);
            assert_eq!(worker.last_response(), worker.ready());
            assert!(worker.live_slot_root(3).is_none());
            assert_eq!(worker.live_lane_response(0), &parent);
            worker.select_live_lane(0, deadline).unwrap();
            assert_eq!(worker.release_live_root(&root, deadline).unwrap(), 0);
            assert!(worker.live_slot_root(0).is_none());
        });
    }

    const SUFFIX: &str = r#"{"tokens":[12,13,42],"generate":0,"reset":true,"sampling":{"temperature":0},"seed":1,"prefill_final":true,"live_inherited":2}"#;
    const SECOND: &str = r#"{"live_switch":1}"#;

    fn stage(slot: u64, group: u64) -> String {
        format!(r#"{{"live_suffix_stage":{group},"slot":{slot},"live_root":{ROOT}}}"#)
    }

    fn staged(slot: u64, group: u64) -> String {
        format!(
            r#"{{"event":"live_suffix_stage","slot":{slot},"group":{group},"position":2,"rows":3,"live_root":{ROOT}}}"#
        )
    }

    fn staged_switch(slot: usize, pos: u64) -> String {
        ack(slot, pos).replace(r#""copied_state_bytes":0"#, r#""copied_state_bytes":16"#)
    }

    fn short_child_script() -> Vec<(&'static str, String)> {
        vec![
            (PREPARE, ack(0, 0)),
            (PARENT, PARENT_ACK.to_owned()),
            (LAST, ack(3, 0)),
            (CHILD, CHILD_ACK.replace("[2,1]", "[3]")),
        ]
    }

    fn plan_short_child(worker: &mut OwnedWorker, deadline: Instant) {
        prepare_forks(worker, deadline);
        bind_short_child(worker, deadline);
    }

    fn bind_parent(worker: &mut OwnedWorker, deadline: Instant) {
        worker.plan_live_prefill(&json(PARENT), deadline).unwrap();
        commit(
            worker,
            r#"{"tokens":[10,11],"generate":0,"reset":true,"lane_prompt":[10,11,42],"prefill_final":false}"#,
            2,
        );
        commit(
            worker,
            r#"{"tokens":[42],"generate":0,"reset":false,"prefill_final":true,"retain_live_prompt":true}"#,
            3,
        );
    }

    fn bind_short_child(worker: &mut OwnedWorker, deadline: Instant) {
        bind_parent(worker, deadline);
        worker.select_live_lane(3, deadline).unwrap();
        worker.plan_live_prefill(&json(CHILD), deadline).unwrap();
    }

    const ANSWER: &[u32] = &[10, 11, 42, 2, 3, 4];
    const LATEST: &str = r#"{"slot":0,"epoch":11,"generation":12,"cut":6}"#;
    const SEAL: &str = r#"{"live_seal_latest":{"slot":0,"epoch":11,"generation":12,"cut":6}}"#;
    const SEALED: &str = r#"{"event":"live_seal_latest","slot":0,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":6},"position":6,"deferred_rows":16}"#;
    const FOLLOW: &str = r#"{"live_prefill_plan":[10,11,42,2,3,4,12,13,42],"retain_live_prompt":false,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":6}}"#;
    const FOLLOW_ACK: &str = r#"{"event":"live_prefill_plan","length":9,"slot":3,"chunks":[3],"restored":0,"inherited":6,"live_root":{"slot":0,"epoch":11,"generation":12,"cut":6}}"#;

    fn prepare_latest(worker: &mut OwnedWorker, deadline: Instant) {
        let mut fields = page_config(false, None).object().unwrap().to_vec();
        fields.push((b"live_latest_forks_v1".to_vec(), Json::Bool(true)));
        worker.ready_value = Arc::new(Json::Object(fields));
        worker.lane.last_response = Arc::clone(&worker.ready_value);
        worker.prepare_live_lanes(4, deadline).unwrap();
        bind_parent(worker, deadline);
    }

    #[test]
    fn latest_requires_negotiation_and_the_complete_parent_frontier() {
        let script = [(PREPARE, ack(0, 0)), (PARENT, PARENT_ACK.to_owned())];
        let latest = json(LATEST);
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            prepare_forks(worker, deadline);
            bind_parent(worker, deadline);
            worker.lane.last_response = Arc::new(parent_generation(Some(0)));
            assert!(worker.seal_live_latest(&latest, ANSWER, deadline).is_err());
            assert!(!worker.io.failed);
        });
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            prepare_latest(worker, deadline);
            worker.lane.last_response = Arc::new(parent_generation(Some(1)));
            assert!(worker.seal_live_latest(&latest, ANSWER, deadline).is_err());
            worker.lane.last_response = Arc::new(parent_generation(Some(0)));
            for point in [
                LATEST.replace("epoch\":11", "epoch\":12"),
                LATEST.replace("generation\":12", "generation\":13"),
                LATEST.replace("slot\":0", "slot\":1"),
                LATEST.replace("cut\":6", "cut\":5"),
            ] {
                assert!(
                    worker
                        .seal_live_latest(&json(&point), ANSWER, deadline)
                        .is_err()
                );
            }
            for ids in [&[10, 11, 41, 2, 3, 4], &[10, 11, 42, 2, 3, 248_320]] {
                assert!(worker.seal_live_latest(&latest, ids, deadline).is_err());
            }
            let short = json(&LATEST.replace("cut\":6", "cut\":5"));
            assert!(
                worker
                    .seal_live_latest(&short, &ANSWER[..5], deadline)
                    .is_err()
            );
            assert!(
                worker
                    .seal_live_latest(&latest, ANSWER, Instant::now())
                    .is_err()
            );
            assert!(
                worker.live_lanes.as_ref().unwrap().bindings[0]
                    .as_ref()
                    .unwrap()
                    .latest
                    .is_none()
            );
            assert!(!worker.io.failed);
        });
    }

    #[test]
    fn latest_pins_one_point_across_planned_and_attached_children() {
        let release = RELEASE.replace(ROOT, LATEST);
        let script = [
            (PREPARE, ack(0, 0)),
            (PARENT, PARENT_ACK.to_owned()),
            (SEAL, SEALED.to_owned()),
            (LAST, ack(3, 0)),
            (FOLLOW, FOLLOW_ACK.to_owned()),
            (FIRST, ack(0, 6)),
            (SECOND, ack(1, 0)),
            (FOLLOW, FOLLOW_ACK.replace("slot\":3", "slot\":1")),
            (release.as_str(), released(1, 0).replace(ROOT, LATEST)),
            (LAST, ack(3, 0)),
            (FIRST, ack(0, 6)),
            (LAST, ack(3, 9)),
            (release.as_str(), released(3, 0).replace(ROOT, LATEST)),
            (CHILD, CHILD_ACK.to_owned()),
            (FIRST, ack(0, 6)),
            (SECOND, ack(1, 0)),
            (LAST, ack(3, 0)),
            (RELEASE, released(3, 0)),
            (FIRST, ack(0, 6)),
            (
                SEAL,
                SEALED.replace("deferred_rows\":16", "deferred_rows\":0"),
            ),
            (RELEASE, released(0, 0)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            let latest = json(LATEST);
            let root = json(ROOT);
            prepare_latest(worker, deadline);
            // A pending speculative anchor is not unpublished overflow.
            let active = json(
                r#"{"event":"done","committed_prefix":6,"native_mtp_generation":{"active":true,"pending":true,"overflow":0}}"#,
            );
            worker.lane.last_response = Arc::new(active.clone());
            worker.seal_live_latest(&latest, ANSWER, deadline).unwrap();
            assert_eq!(worker.last_response(), &active);
            assert_eq!(worker.live_slot_root(0), Some(root.clone()));
            worker.select_live_lane(3, deadline).unwrap();
            for bad in [
                FOLLOW.replace("2,3,4", "2,3,5"),
                FOLLOW.replace("cut\":6", "cut\":5"),
                FOLLOW.replace("generation\":12", "generation\":13"),
            ] {
                assert!(worker.plan_live_prefill(&json(&bad), deadline).is_err());
            }
            worker.plan_live_prefill(&json(FOLLOW), deadline).unwrap();
            assert_eq!(worker.live_slot_root(3), Some(latest.clone()));
            worker.select_live_lane(0, deadline).unwrap();
            let finished = json(
                r#"{"event":"done","committed_prefix":6,"native_mtp_generation":{"active":false,"pending":false,"overflow":0}}"#,
            );
            worker.lane.last_response = Arc::new(finished.clone());
            assert!(worker.seal_live_latest(&latest, ANSWER, deadline).is_err());
            assert!(worker.release_live_root(&root, deadline).is_err());
            worker.select_live_lane(1, deadline).unwrap();
            assert!(worker.plan_live_prefill(&json(CHILD), deadline).is_err());
            worker.plan_live_prefill(&json(FOLLOW), deadline).unwrap();
            worker.release_live_root(&latest, deadline).unwrap();
            worker.select_live_lane(3, deadline).unwrap();
            assert!(worker.admit(&json(SUFFIX)).is_err());
            commit(worker, &SUFFIX.replace("inherited\":2", "inherited\":6"), 9);
            assert!(worker.seal_live_latest(&latest, ANSWER, deadline).is_err());
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.release_live_root(&root, deadline).is_err());
            worker.select_live_lane(3, deadline).unwrap();
            assert!(worker.release_live_root(&root, deadline).is_err());
            assert_eq!(worker.release_live_root(&latest, deadline).unwrap(), 0);
            // The prompt cut remains valid once the latest borrowers drain.
            worker.plan_live_prefill(&json(CHILD), deadline).unwrap();
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.seal_live_latest(&latest, ANSWER, deadline).is_err());
            worker.select_live_lane(1, deadline).unwrap();
            assert!(worker.plan_live_prefill(&json(FOLLOW), deadline).is_err());
            worker.select_live_lane(3, deadline).unwrap();
            worker.release_live_root(&root, deadline).unwrap();
            worker.select_live_lane(0, deadline).unwrap();
            worker.seal_live_latest(&latest, ANSWER, deadline).unwrap();
            assert_eq!(worker.last_response(), &finished);
            assert!(worker.release_live_root(&latest, deadline).is_err());
            worker.release_live_root(&root, deadline).unwrap();
        });
    }

    #[test]
    fn invalid_latest_receipts_invalidate_every_slot() {
        for reply in [
            SEALED.replace("live_seal_latest", "live_release"),
            SEALED.replacen("slot\":0", "slot\":1", 1),
            SEALED.replace("epoch\":11", "epoch\":12"),
            SEALED.replace("position\":6", "position\":5"),
            SEALED.replace("deferred_rows\":16", "deferred_rows\":17"),
            SEALED.replace("deferred_rows\":16", "deferred_rows\":1.5"),
            SEALED.replace("deferred_rows\":16", "extra\":0"),
            PRESSURE.to_owned(),
        ] {
            let script = [
                (PREPARE, ack(0, 0)),
                (PARENT, PARENT_ACK.to_owned()),
                (SEAL, reply),
            ];
            conversation(&script, |worker| {
                let deadline = Instant::now() + TIMEOUT;
                prepare_latest(worker, deadline);
                worker.lane.last_response = Arc::new(parent_generation(Some(0)));
                assert!(
                    worker
                        .seal_live_latest(&json(LATEST), ANSWER, deadline)
                        .is_err()
                );
                assert!(worker.io.failed && worker.live_lanes.is_none());
            });
        }
    }

    #[test]
    fn suffix_stages_reserve_one_prefill_but_allow_parent_generation() {
        let commands: Vec<_> = (1..=5).map(|n| stage(3, n)).collect();
        let mut script = short_child_script();
        script.push((&commands[0], staged(3, 1)));
        script.extend([
            (FIRST, staged_switch(0, 3)),
            (SECOND, ack(1, 0)),
            (LAST, staged_switch(3, 2)),
        ]);
        for (index, command) in commands.iter().enumerate().skip(1) {
            script.push((command, staged(3, index as u64 + 1)));
        }
        script.push((RELEASE, released(3, 8)));
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            plan_short_child(worker, deadline);
            let first = json(&commands[0]);
            // A planned child may reuse a slot with unrelated last-response counters.
            let prior = json(r#"{"event":"done","committed_prefix":17}"#);
            worker.lane.last_response = Arc::new(prior.clone());
            assert!(worker.admit(&json(SUFFIX)).is_ok());
            assert!(worker.stage_live_suffix(&first, Instant::now()).is_err());
            for invalid in [
                stage(3, 0),
                stage(3, 2),
                stage(1, 1),
                commands[0].replace("epoch\":11", "epoch\":12"),
                commands[0].replace("slot\":3", "slot\":3,\"extra\":0"),
            ] {
                assert!(worker.stage_live_suffix(&json(&invalid), deadline).is_err());
            }
            worker.stage_live_suffix(&first, deadline).unwrap();
            assert_eq!(worker.last_response(), &prior);
            worker.select_live_lane(0, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 16);
            assert!(
                worker
                    .admit(&json(r#"{"tokens":[],"generate":1,"reset":false}"#))
                    .is_ok()
            );
            assert!(worker.release_live_root(&json(ROOT), deadline).is_err());
            worker.select_live_lane(1, deadline).unwrap();
            assert!(worker.plan_live_prefill(&json(SHORT), deadline).is_err());
            assert!(
                worker
                    .admit(&json(r#"{"tokens":[12,13],"generate":0,"reset":true}"#))
                    .is_err()
            );
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.live_switch_copy_bytes(), 16);
            assert_eq!(worker.last_response(), &prior);
            for command in &commands[1..] {
                assert!(worker.admit(&json(SUFFIX)).is_err());
                assert!(worker.stage_live_suffix(&first, deadline).is_err());
                worker.stage_live_suffix(&json(command), deadline).unwrap();
                assert_eq!(worker.last_response(), &prior);
            }
            assert!(
                worker
                    .stage_live_suffix(&json(&stage(3, 6)), deadline)
                    .is_err()
            );
            assert!(
                worker
                    .admit(&json(&SUFFIX.replace("12,13", "13,12")))
                    .is_err()
            );
            commit(worker, SUFFIX, 5);
            assert!(worker.live_lanes.as_ref().unwrap().staging_slot().is_none());
            assert!(worker.stage_live_suffix(&first, deadline).is_err());
            assert_eq!(worker.release_live_root(&json(ROOT), deadline).unwrap(), 8);
        });
    }

    #[test]
    fn releasing_a_paused_child_unblocks_a_preplanned_sibling() {
        let first = stage(3, 1);
        let sibling = stage(1, 1);
        let mut script = short_child_script();
        let plan = script[3].1.replace("slot\":3", "slot\":1");
        script.extend([
            (SECOND, ack(1, 0)),
            (CHILD, plan),
            (LAST, ack(3, 0)),
            (first.as_str(), staged(3, 1)),
            (SECOND, staged_switch(1, 0)),
            (LAST, staged_switch(3, 2)),
            (RELEASE, released(3, 16)),
            (SECOND, ack(1, 0)),
            (sibling.as_str(), staged(1, 1)),
            (RELEASE, released(1, 16)),
            (FIRST, ack(0, 3)),
            (RELEASE, released(0, 0)),
        ]);
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            let root = json(ROOT);
            plan_short_child(worker, deadline);
            worker.select_live_lane(1, deadline).unwrap();
            worker.plan_live_prefill(&json(CHILD), deadline).unwrap();
            worker.select_live_lane(3, deadline).unwrap();
            worker.stage_live_suffix(&json(&first), deadline).unwrap();
            worker.select_live_lane(1, deadline).unwrap();
            assert!(worker.stage_live_suffix(&json(&sibling), deadline).is_err());
            assert!(worker.admit(&json(SUFFIX)).is_err());
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.release_live_root(&root, deadline).unwrap(), 16);
            assert!(worker.live_slot_root(3).is_none());
            worker.select_live_lane(1, deadline).unwrap();
            worker.stage_live_suffix(&json(&sibling), deadline).unwrap();
            assert_eq!(worker.release_live_root(&root, deadline).unwrap(), 16);
            worker.select_live_lane(0, deadline).unwrap();
            worker.release_live_root(&root, deadline).unwrap();
        });
    }

    #[test]
    fn a_suffix_stage_requires_negotiation_and_a_short_child_packet() {
        let script = short_child_script();
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            plan_short_child(worker, deadline);
            let first = json(&stage(3, 1));
            let ready = worker.ready_value.clone();
            worker.ready_value = Arc::new(json(r#"{"event":"ready","live_prompt_forks_v1":true}"#));
            assert!(worker.stage_live_suffix(&first, deadline).is_err());
            worker.ready_value = ready;
            for rows in [1, 33] {
                let binding = worker.live_lanes.as_mut().unwrap().bindings[3]
                    .as_mut()
                    .unwrap();
                binding.ids.resize(binding.root.cut + rows, 42);
                binding.chunks = vec![rows].into_iter();
                assert!(worker.stage_live_suffix(&first, deadline).is_err());
            }
            assert!(!worker.io.failed);
        });
    }

    #[test]
    fn bad_suffix_stage_acknowledgements_retire_all_slots() {
        let first = stage(3, 1);
        let valid = staged(3, 1);
        for reply in [
            valid.replace("live_suffix_stage", "done"),
            valid.replace("generation\":12", "generation\":13"),
            valid.replace("position\":2", "position\":5"),
            valid.replace("slot\":3", "slot\":0"),
            valid.replace("group\":1", "group\":2"),
            valid.replace("rows\":3", "rows\":2"),
            valid.replace("rows\":3", "rows\":3,\"extra\":0"),
        ] {
            let mut script = short_child_script();
            script.push((&first, reply));
            conversation(&script, |worker| {
                let deadline = Instant::now() + TIMEOUT;
                plan_short_child(worker, deadline);
                assert!(matches!(
                    worker.stage_live_suffix(&json(&first), deadline),
                    Err(WorkerError::CommandInvalidated(_))
                ));
                assert!(worker.io.failed);
                assert!(worker.live_slot_root(0).is_none());
                assert!(worker.live_lane_response(3).is_null());
            });
        }
    }

    #[test]
    fn malformed_release_retires_the_worker() {
        let valid = released(0, 0);
        for reply in [
            valid.replace("live_release", "live_switch"),
            valid.replace("epoch\":11", "epoch\":12"),
            valid.replace("position\":0", "position\":3"),
            valid.replace("slot\":0", "slot\":3"),
            valid.replace("bytes\":0", "bytes\":4"),
            valid.replace("bytes\":0", "bytes\":0,\"restored\":false"),
        ] {
            conversation(
                &[
                    (PREPARE, ack(0, 0)),
                    (PARENT, PARENT_ACK.to_owned()),
                    (RELEASE, reply),
                ],
                |worker| {
                    let deadline = Instant::now() + TIMEOUT;
                    prepare_forks(worker, deadline);
                    worker.plan_live_prefill(&json(PARENT), deadline).unwrap();
                    assert!(matches!(
                        worker.release_live_root(&json(ROOT), deadline),
                        Err(WorkerError::CommandInvalidated(_))
                    ));
                    assert!(worker.io.failed);
                    assert!(worker.live_slot_root(0).is_none());
                    assert!(worker.live_lane_response(3).is_null());
                },
            );
        }
    }

    #[test]
    fn prefill_plan_requires_negotiation_and_no_overlap() {
        conversation(&[], |worker| {
            let deadline = Instant::now() + TIMEOUT;
            worker.options.overlap_prefill = true;
            assert!(worker.prepare_live_lanes(4, deadline).is_err());
            worker.options.overlap_prefill = false;
            let ready = parse_json(br#"{"event":"ready","live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v1":true,"parked_lane_budget_bytes":4294967296}"#).unwrap();
            worker.ready_value = Arc::new(ready);
            worker.lane.last_response = Arc::clone(&worker.ready_value);
            assert!(worker.prepare_live_lanes(4, deadline).is_err());
            assert!(
                worker
                    .plan_live_prefill(&parse_json(PLAN.as_bytes()).unwrap(), deadline)
                    .is_err()
            );
            assert!(!worker.io.failed);
        });
    }

    #[test]
    fn live_prefill_control_preserves_slot_and_generation_state() {
        let script = [
            (PREPARE, ack(0, 0)),
            (LAST, ack(3, 0)),
            (PLAN, PLANNED.to_owned()),
            (FIRST, ack(0, 0)),
            (LAST, ack(3, 27)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            worker.prepare_live_lanes(4, deadline).unwrap();
            worker.select_live_lane(3, deadline).unwrap();
            let previous = parse_json(br#"{"event":"done","committed_prefix":27,"native_mtp_generation":{"id":8,"active":true,"overflow":3}}"#).unwrap();
            worker.lane.last_response = Arc::new(previous.clone());
            worker.lane.needs_reset = true;
            for length in [0, 32_767, 32_768] {
                let request = Json::new_object([
                    (
                        "live_prefill_plan",
                        Json::Array(vec![Json::integer(3); length]),
                    ),
                    ("retain_live_prompt", Json::Bool(false)),
                ]);
                assert!(worker.plan_live_prefill(&request, deadline).is_err());
            }
            for invalid in [
                r#"{"live_prefill_plan":9}"#.to_owned(),
                PLAN.replace("10,", "248320,"),
                PLAN.replace("10,", "false,"),
                PLAN.replace("true", "1"),
                PLAN.replace(",\"retain_live_prompt\":true", ""),
                PLAN.replace('}', ",\"reset\":true}"),
            ] {
                let request = parse_json(invalid.as_bytes()).unwrap();
                assert!(worker.plan_live_prefill(&request, deadline).is_err());
            }
            let request = parse_json(PLAN.as_bytes()).unwrap();
            assert!(matches!(
                worker.plan_live_prefill(&request, Instant::now()),
                Err(WorkerError::Cancelled(_))
            ));
            let plan = worker.plan_live_prefill(&request, deadline).unwrap();
            assert_eq!(plan, parse_json(PLANNED.as_bytes()).unwrap());
            assert_eq!(worker.last_response(), &previous);
            assert_eq!(worker.live_switch_times(), (11, 29));
            worker.select_live_lane(0, deadline).unwrap();
            assert_eq!(worker.last_response(), worker.ready());
            assert!(!worker.lane.needs_reset);
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.last_response(), &previous);
            assert!(worker.lane.needs_reset);
        });
    }

    fn page_ready(worker: &mut OwnedWorker, deadline: Instant, enabled: bool) {
        configure_pages(worker, enabled, None);
        worker.prepare_live_lanes(4, deadline).unwrap();
    }

    fn configure_pages(worker: &mut OwnedWorker, enabled: bool, reservations: Option<Json>) {
        worker.ready_value = Arc::new(page_config(enabled, reservations));
        worker.lane.last_response = Arc::clone(&worker.ready_value);
    }

    fn page_config(enabled: bool, reservations: Option<Json>) -> Json {
        let mut ready = json(
            r#"{"event":"ready","context_length":32768,"live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v2":true,"live_prompt_forks_v1":true,"parked_lane_budget_bytes":4294967296,"native_drafter":"dflash2","native_mtp_depth":7,"native_mtp_draft_attention":"split16","native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":8192,"native_prefill_dense":"nax","native_prefill_grouped":"nax","native_mtp_priming_batch_capacity":2048,"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v2","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_prefill_output_policy":"final-input-v1"}"#,
        );
        if enabled && let Json::Object(fields) = &mut ready {
            fields.push((b"live_page_restore_v1".to_vec(), Json::Bool(true)));
        }
        if let Some(value) = reservations
            && let Json::Object(fields) = &mut ready
        {
            fields.push((b"live_page_reservations_v1".to_vec(), value));
            fields.push((b"live_suffix_stages_v1".to_vec(), Json::Bool(true)));
            fields.push((
                b"mapped_weight_region_limit_bytes".to_vec(),
                Json::integer(0),
            ));
        }
        ready
    }

    fn page_prompt(marker: usize) -> Json {
        let mut ids = vec![Json::integer(7); 2052];
        ids[marker] = Json::integer(42);
        Json::new_object([
            ("live_prefill_plan", Json::Array(ids)),
            ("retain_live_prompt", Json::Bool(false)),
        ])
    }

    const PAGE_ACK: &str =
        r#"{"event":"live_prefill_plan","slot":0,"length":2052,"chunks":[2048,4],"restored":2048}"#;
    const CANCEL_PAGE: &str = r#"{"live_cancel_page":0}"#;
    const CANCELLED_PAGE: &str = r#"{"event":"live_cancel_page","slot":0}"#;

    #[test]
    fn page_reservations_require_negotiated_page_restore() {
        for (pages, value) in [
            (false, Json::Bool(true)),
            (true, Json::Bool(false)),
            (true, Json::integer(1)),
        ] {
            conversation(&[], |worker| {
                configure_pages(worker, pages, Some(value));
                assert!(
                    worker
                        .prepare_live_lanes(4, Instant::now() + TIMEOUT)
                        .is_err()
                );
                assert!(!worker.io.failed);
            });
        }
    }

    #[test]
    fn page_cancellation_releases_only_the_suspended_reservation_once() {
        let request = page_prompt(2048);
        let text = String::from_utf8(request.dump().unwrap()).unwrap();
        let script = [
            (PREPARE, ack(0, 0)),
            (text.as_str(), PAGE_ACK.to_owned()),
            (LAST, ack(3, 0)),
            (CANCEL_PAGE, CANCELLED_PAGE.to_owned()),
            (FIRST, ack(0, 27)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            configure_pages(worker, true, Some(Json::Bool(true)));
            worker.prepare_live_lanes(4, deadline).unwrap();
            let previous = json(r#"{"event":"done","committed_prefix":27}"#);
            worker.lane.last_response = Arc::new(previous.clone());
            worker.lane.needs_reset = true;
            worker.plan_live_prefill(&request, deadline).unwrap();
            worker.select_live_lane(3, deadline).unwrap();
            let peer = worker.last_response().clone();
            assert!(worker.cancel_live_page(4, deadline).is_err());
            worker.cancel_live_page(3, deadline).unwrap();
            assert!(worker.cancel_live_page(0, Instant::now()).is_err());
            assert!(worker.live_lanes.as_ref().unwrap().pages[0].is_some());
            worker.cancel_live_page(0, deadline).unwrap();
            worker.cancel_live_page(0, deadline).unwrap();
            let lanes = worker.live_lanes.as_ref().unwrap();
            assert!(lanes.pages[0].is_none());
            assert_eq!(lanes.active, 3);
            assert_eq!(worker.last_response(), &peer);
            assert_eq!(worker.live_lane_response(0), &previous);
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.lane.needs_reset);
        });
    }

    #[test]
    fn malformed_page_cancellation_retires_the_worker() {
        let request = page_prompt(2048);
        let text = String::from_utf8(request.dump().unwrap()).unwrap();
        for reply in [
            CANCELLED_PAGE.replace("slot\":0", "slot\":3"),
            CANCELLED_PAGE.replace("live_cancel_page", "live_release"),
            CANCELLED_PAGE.replace('}', ",\"position\":0}"),
        ] {
            let script = [
                (PREPARE, ack(0, 0)),
                (text.as_str(), PAGE_ACK.to_owned()),
                (CANCEL_PAGE, reply),
            ];
            conversation(&script, |worker| {
                let deadline = Instant::now() + TIMEOUT;
                configure_pages(worker, true, Some(Json::Bool(true)));
                worker.prepare_live_lanes(4, deadline).unwrap();
                worker.plan_live_prefill(&request, deadline).unwrap();
                assert!(matches!(
                    worker.cancel_live_page(0, deadline),
                    Err(WorkerError::CommandInvalidated(_))
                ));
                assert!(worker.io.failed);
            });
        }
    }

    #[test]
    fn page_plan_requires_negotiation_the_correct_slot_and_a_trusted_marker() {
        for (enabled, marker, ack_json) in [
            (false, 2050, PAGE_ACK.to_owned()),
            (true, 2047, PAGE_ACK.to_owned()),
            (true, 2050, PAGE_ACK.replace("slot\":0", "slot\":1")),
        ] {
            let request = page_prompt(marker);
            let text = String::from_utf8(request.dump().unwrap()).unwrap();
            conversation(&[(PREPARE, ack(0, 0)), (&text, ack_json)], |worker| {
                let deadline = Instant::now() + TIMEOUT;
                page_ready(worker, deadline, enabled);
                assert!(matches!(
                    worker.plan_live_prefill(&request, deadline),
                    Err(WorkerError::CommandInvalidated(_))
                ));
                assert!(worker.io.failed);
            });
        }
    }

    #[test]
    fn page_restore_preserves_original_ids_and_switches_only_at_committed_positions() {
        let request = page_prompt(2050);
        let text = String::from_utf8(request.dump().unwrap()).unwrap();
        let script = [
            (PREPARE, ack(0, 0)),
            (text.as_str(), PAGE_ACK.to_owned()),
            (LAST, ack(3, 0)),
            (FIRST, ack(0, 2048)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            configure_pages(worker, true, Some(Json::Bool(true)));
            worker.prepare_live_lanes(4, deadline).unwrap();
            worker.plan_live_prefill(&request, deadline).unwrap();
            assert_eq!(worker.last_response(), worker.ready());
            let reset = |prompt: Json| {
                Json::new_object([
                    ("tokens", Json::Array(vec![Json::integer(7); 2048])),
                    ("generate", Json::integer(0)),
                    ("reset", Json::Bool(true)),
                    ("seed", Json::integer(123)),
                    ("sampling", json(r#"{"temperature":0}"#)),
                    ("prefill_final", Json::Bool(false)),
                    ("lane_prompt", prompt),
                ])
            };
            let prompt = |marker| {
                worker_field(&page_prompt(marker), "live_prefill_plan")
                    .unwrap()
                    .clone()
            };
            assert!(worker.admit(&reset(prompt(2049))).is_err());
            worker.admit(&reset(prompt(2050))).unwrap();
            let receipt = r#"{"event":"done","committed_prefix":2048,"checkpoint_restored_tokens":2048,"replayed_input_tokens":0,"logits_available":false,"checkpoint_reuse":"restored"}"#;
            let lanes = worker.live_lanes.as_mut().unwrap();
            for invalid in [
                receipt.replace("false", "true"),
                receipt.replace("restored_tokens\":2048", "restored_tokens\":1536"),
                receipt.replace("input_tokens\":0", "input_tokens\":2048"),
                receipt.replace("false", "false,\"exact_prompt_logits\":true"),
            ] {
                assert!(lanes.commit_input(&json(&invalid)).is_err());
            }
            let done = json(receipt);
            lanes.commit_input(&done).unwrap();
            worker.lane.last_response = Arc::new(done);
            worker.select_live_lane(3, deadline).unwrap();
            worker.cancel_live_page(0, deadline).unwrap();
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.admit(&reset(prompt(2050))).is_err());
            let tail = r#"{"tokens":[7,7,42,7],"generate":0,"reset":false,"prefill_final":true}"#;
            assert!(worker.admit(&json(&tail.replace("42", "41"))).is_err());
            worker.admit(&json(tail)).unwrap();
            let lanes = worker.live_lanes.as_mut().unwrap();
            let repeated = json(
                r#"{"committed_prefix":2052,"checkpoint_restored_tokens":4,"replayed_input_tokens":0,"checkpoint_reuse":"restored"}"#,
            );
            assert!(lanes.commit_input(&repeated).is_err());
            let done = json(
                r#"{"committed_prefix":2052,"checkpoint_restored_tokens":0,"replayed_input_tokens":4}"#,
            );
            lanes.commit_input(&done).unwrap();
            assert!(lanes.pages[0].is_none());
        });
    }

    #[test]
    fn abandoned_page_can_be_replaced_only_by_a_validated_new_plan() {
        let request = page_prompt(2048);
        let text = String::from_utf8(request.dump().unwrap()).unwrap();
        let script = [
            (PREPARE, ack(0, 0)),
            (text.as_str(), PAGE_ACK.to_owned()),
            (SHORT, HIT.to_owned()),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            page_ready(worker, deadline, true);
            worker.plan_live_prefill(&request, deadline).unwrap();
            worker.cancel_live_page(0, deadline).unwrap();
            assert!(
                worker
                    .plan_live_prefill(&json(SHORT), Instant::now())
                    .is_err()
            );
            assert!(worker.live_lanes.as_ref().unwrap().pages[0].is_some());
            worker.plan_live_prefill(&json(SHORT), deadline).unwrap();
            assert!(worker.live_lanes.as_ref().unwrap().pages[0].is_none());
            assert!(worker.live_slot_root(0).is_none());
        });
    }

    #[test]
    fn live_exact_hit_requires_one_unretained_prompt_packet() {
        conversation(&[(PREPARE, ack(0, 0)), (SHORT, HIT.to_owned())], |worker| {
            let deadline = Instant::now() + TIMEOUT;
            worker.prepare_live_lanes(4, deadline).unwrap();
            let request = parse_json(SHORT.as_bytes()).unwrap();
            let plan = worker.plan_live_prefill(&request, deadline).unwrap();
            assert_eq!(plan, parse_json(HIT.as_bytes()).unwrap());
            assert_eq!(worker.last_response(), worker.ready());
        });
        for (request, reply) in [
            (SHORT.to_owned(), HIT.replace("[8]", "[7,1]")),
            (
                SHORT.to_owned(),
                HIT.replace("\"restored\":8", "\"restored\":7"),
            ),
            (
                SHORT.to_owned(),
                HIT.replace("\"restored\":8", "\"restored\":true"),
            ),
            (SHORT.to_owned(), HIT.replace(",\"restored\":8", "")),
            (SHORT.replace("false", "true"), HIT.to_owned()),
            (
                PLAN.replace("true", "false"),
                PLANNED
                    .replace("\"slot\":3", "\"slot\":0")
                    .replace("\"restored\":0", "\"restored\":9"),
            ),
        ] {
            conversation(&[(PREPARE, ack(0, 0)), (&request, reply)], |worker| {
                let deadline = Instant::now() + TIMEOUT;
                worker.prepare_live_lanes(4, deadline).unwrap();
                let request = parse_json(request.as_bytes()).unwrap();
                assert!(matches!(
                    worker.plan_live_prefill(&request, deadline),
                    Err(WorkerError::CommandInvalidated(_))
                ));
                assert!(worker.io.failed);
            });
        }
    }

    #[test]
    fn malformed_or_cross_packet_prefill_plans_retire_all_slots() {
        // The minimal worker fixture negotiates the default eight-token
        // input packet. [7, 2] has the right total, but straddles token 8.
        for reply in [
            PLANNED.replace("live_prefill_plan", "done"),
            PLANNED.replace("\"slot\":3", "\"slot\":0"),
            PLANNED.replace("\"length\":9", "\"length\":8"),
            PLANNED.replace('}', ",\"epoch\":1}"),
            PLANNED.replace("[3,5,1]", "[]"),
            PLANNED.replace("[3,5,1]", "[7,2]"),
            PLANNED.replace("[3,5,1]", "[9]"),
            PLANNED.replace("[3,5,1]", "[8]"),
            PLANNED.replace("[3,5,1]", "[8,0,1]"),
            PLANNED.replace("[3,5,1]", "[8,2]"),
            PLANNED.replace("[3,5,1]", "[8,18446744073709551615]"),
            PLANNED.replace("[3,5,1]", "[8,true]"),
        ] {
            let script = [(PREPARE, ack(0, 0)), (LAST, ack(3, 0)), (PLAN, reply)];
            conversation(&script, |worker| {
                let deadline = Instant::now() + TIMEOUT;
                worker.prepare_live_lanes(4, deadline).unwrap();
                worker.select_live_lane(3, deadline).unwrap();
                assert!(matches!(
                    worker.plan_live_prefill(&parse_json(PLAN.as_bytes()).unwrap(), deadline),
                    Err(WorkerError::CommandInvalidated(_))
                ));
                assert!(worker.io.failed);
                assert!(worker.live_lane_response(0).is_null());
                assert!(worker.select_live_lane(0, deadline).is_err());
            });
        }
    }

    #[test]
    fn switches_preserve_pending_ids_counters_and_slot_local_cancellation() {
        let script = [
            (PREPARE, ack(0, 0)),
            (LAST, ack(3, 0)),
            (FIRST, ack(0, 27)),
            (LAST, ack(3, 9)),
        ];
        conversation(&script, |worker| {
            let deadline = Instant::now() + TIMEOUT;
            for count in [1, 5, 8] {
                assert!(worker.prepare_live_lanes(count, deadline).is_err());
            }
            worker.options.live_prompt_marker = None;
            assert!(worker.prepare_live_lanes(4, deadline).is_err());
            worker.options.live_prompt_marker = Some(42);
            assert!(worker.prepare_live_lanes(4, Instant::now()).is_err());
            assert_eq!(worker.live_bank_bytes(), (0, 0));
            worker.prepare_live_lanes(4, deadline).unwrap();
            assert_eq!(worker.live_bank_bytes(), (1024, 128));
            assert_eq!(worker.live_switch_times(), (11, 29));
            worker.select_live_lane(0, deadline).unwrap();
            assert_eq!(worker.live_switch_times(), (0, 0));
            assert!(worker.prepare_live_lanes(4, deadline).is_err());
            assert!(worker.select_live_lane(4, deadline).is_err());
            assert!(worker.live_lane_response(4).is_null());
            assert!(matches!(
                worker.select_live_lane(3, Instant::now()),
                Err(WorkerError::Cancelled(_))
            ));
            assert!(worker.alive());
            assert_eq!(worker.live_bank_bytes(), (1024, 128));
            let body = parse_json(br#"{"tokens":[1],"generate":0,"reset":true,"lane_prompt":[1,42],"retain_live_prompt":true}"#).unwrap();
            assert!(worker.admit(&body).is_ok());
            let body = parse_json(
                br#"{"tokens":[1],"generate":0,"reset":true,"transient_verifier":true}"#,
            )
            .unwrap();
            assert!(worker.admit(&body).is_err());

            let active = parse_json(br#"{"event":"done","committed_prefix":27,"native_mtp_rounds":7,"native_mtp_generation":{"id":8,"active":true,"pending":true,"remaining":9,"committed":8,"emitted":5,"overflow":3,"remaining_compute":6}}"#).unwrap();
            worker.lane.last_response = Arc::new(active.clone());
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.live_switch_times(), (11, 29));
            assert_eq!(worker.last_response(), worker.ready());
            assert_eq!(worker.live_lane_response(0), &active);

            let other =
                parse_json(br#"{"event":"done","committed_prefix":9,"native_mtp_rounds":1}"#)
                    .unwrap();
            worker.lane.last_response = Arc::new(other.clone());
            let job = parse_json(br#"{"tokens":[],"generate":1,"reset":false}"#).unwrap();
            assert!(matches!(
                worker.request(&job, deadline, Some(&mut || Ok(true)), None),
                Err(WorkerError::Cancelled(_))
            ));
            assert!(worker.admit(&job).is_err());
            worker.select_live_lane(0, deadline).unwrap();
            assert!(worker.admit(&job).is_ok());
            assert_eq!(worker.last_response(), &active);
            assert_eq!(worker.live_lane_response(3), &other);
            assert_eq!(worker.live_lane_response(1), worker.ready());
            worker.select_live_lane(3, deadline).unwrap();
            assert_eq!(worker.last_response(), &other);
            assert!(worker.admit(&job).is_err());
        });
    }

    const PRESSURE: &str = r#"{"event":"error","code":"host_memory_pressure","fatal":false,"automatic_retry_safe":false,"continuation_allowed":false,"logits_available":false,"status":"error","finish_reason":"error","committed_prefix":0}"#;

    fn parent_generation(overflow: Option<u32>) -> Json {
        let ready = page_config(true, Some(Json::Bool(true)));
        let mut fields = ready.object().unwrap().clone();
        fields.retain(|(key, _)| key != b"event" && key != b"native_mtp_generation");
        let (generation, ids) = match overflow {
            Some(0) => (
                json(
                    r#"{"id":8,"active":true,"remaining":6,"pending":false,"committed":3,"emitted":3,"overflow":0,"remaining_compute":6,"total_budget":9}"#,
                ),
                json("[2,3,4]"),
            ),
            Some(_) => (
                json(
                    r#"{"id":8,"active":true,"remaining":7,"pending":false,"committed":3,"emitted":2,"overflow":1,"remaining_compute":6,"total_budget":9}"#,
                ),
                json("[2,3]"),
            ),
            None => (
                json(
                    r#"{"id":8,"active":false,"remaining":0,"pending":false,"committed":0,"emitted":0,"overflow":0,"remaining_compute":0,"total_budget":9}"#,
                ),
                json("[]"),
            ),
        };
        let status = if overflow.is_some() {
            "length"
        } else {
            "prefilled"
        };
        let packet = Json::new_object([
            ("event", Json::from("done")),
            ("status", Json::from(status)),
            ("committed_prefix", Json::integer(6)),
            ("generated_ids", ids),
            ("continuation_allowed", Json::Bool(true)),
            (
                "sampling",
                json(r#"{"valid":true,"entropy_prefix":6,"entropy_words":0}"#),
            ),
            ("native_mtp_generation", generation),
            ("native_mtp_head_calls", Json::integer(0)),
            ("native_mtp_prime_calls", Json::integer(6)),
            ("native_mtp_rounds", Json::integer(1)),
            ("native_mtp_proposed", Json::integer(7)),
            ("native_mtp_accepted", Json::integer(2)),
            ("native_mtp_recovery_rounds", Json::integer(1)),
            ("native_mtp_carried_anchors", Json::integer(0)),
            ("native_mtp_discarded_anchors", Json::integer(0)),
        ]);
        fields.extend_from_slice(packet.object().unwrap());
        Json::Object(fields)
    }

    #[test]
    fn parent_abort_preserves_peer_reservations_only_after_a_valid_drain() {
        let request = page_prompt(2048);
        let text = String::from_utf8(request.dump().unwrap()).unwrap();
        let first = stage(3, 1);
        let abort =
            r#"{"tokens":[],"generate":0,"reset":false,"mtp_generation":{"id":8,"abort":true}}"#;
        let cancel = r#"{"live_cancel_page":1}"#;
        let valid = String::from_utf8(parent_generation(None).dump().unwrap()).unwrap();
        for (command, overflow, reply) in [
            (abort, 0, valid.clone()),
            (abort, 1, valid.clone()),
            (abort, 1, valid.replace("\"id\":8", "\"id\":7")),
            (
                abort,
                1,
                valid.replace("\"committed\":0", "\"committed\":1"),
            ),
            (abort, 1, valid.replace("\"emitted\":0", "\"emitted\":1")),
            (abort, 1, valid.replace("\"overflow\":0", "\"overflow\":1")),
            (
                abort,
                1,
                valid.replace("\"remaining_compute\":0", "\"remaining_compute\":1"),
            ),
            (abort, 1, PRESSURE.to_owned()),
            (cancel, 1, PRESSURE.to_owned()),
        ] {
            let mut script = short_child_script();
            script.extend([
                (SECOND, ack(1, 0)),
                (text.as_str(), PAGE_ACK.replace("slot\":0", "slot\":1")),
                (LAST, ack(3, 0)),
                (first.as_str(), staged(3, 1)),
                (FIRST, staged_switch(0, 3)),
                (command, reply.clone()),
            ]);
            conversation(&script, |worker| {
                let deadline = Instant::now() + TIMEOUT;
                configure_pages(worker, true, Some(Json::Bool(true)));
                worker.prepare_live_lanes(4, deadline).unwrap();
                bind_short_child(worker, deadline);
                worker.select_live_lane(1, deadline).unwrap();
                worker.plan_live_prefill(&request, deadline).unwrap();
                worker.select_live_lane(3, deadline).unwrap();
                worker.stage_live_suffix(&json(&first), deadline).unwrap();
                worker.select_live_lane(0, deadline).unwrap();
                // A cancelled output packet drained before callback delivery.
                worker.lane.last_response = Arc::new(parent_generation(Some(overflow)));
                worker.lane.needs_reset = true;
                let peers_intact = |worker: &OwnedWorker| {
                    assert_eq!(worker.live_slot_root(0), Some(json(ROOT)));
                    assert_eq!(worker.live_slot_root(3), Some(json(ROOT)));
                    assert_eq!(worker.live_staging_slot(), Some(3));
                    assert!(worker.live_lanes.as_ref().unwrap().pages[1].is_some());
                };
                peers_intact(worker);
                let result = if command == cancel {
                    worker.cancel_live_page(1, deadline)
                } else {
                    worker.abort_mtp_generation(deadline)
                };
                if reply == valid {
                    result.unwrap();
                    assert!(worker.alive() && worker.lane.needs_reset);
                    assert_eq!(worker.last_response(), &parent_generation(None));
                    peers_intact(worker);
                    return;
                }
                if reply == PRESSURE {
                    assert!(matches!(result, Err(WorkerError::HostMemoryPressure)));
                } else {
                    assert!(matches!(result, Err(WorkerError::CommandInvalidated(_))));
                }
                assert!(!worker.alive() && worker.lane.needs_reset);
                assert!(worker.live_lanes.is_none() && worker.last_response().is_null());
                assert_eq!(worker.live_bank_bytes(), (0, 0));
                assert!(worker.live_staging_slot().is_none());
                assert!(worker.cancel_live_page(1, deadline).is_err());
                assert!(worker.release_live_root(&json(ROOT), deadline).is_err());
                for slot in 0..4 {
                    assert!(worker.live_slot_root(slot).is_none());
                    assert!(worker.live_lane_response(slot).is_null());
                    assert!(worker.select_live_lane(slot, deadline).is_err());
                }
            });
        }
    }

    #[test]
    fn uncertain_switches_or_pressure_retire_every_slot() {
        let correct = ack(3, 0);
        for reply in [
            ack(1, 0),
            ack(3, 7),
            correct.replace("false", "true"),
            correct.replace("\"gpu_lanes\":4", "\"gpu_lanes\":2"),
            correct.replace("1024", "1025"),
            correct.replace("1024", "18446744073709551615"),
            correct.replace("\"copied_state_bytes\":0", "\"copied_state_bytes\":1"),
            correct.replace("29", "-1"),
            correct.replace('}', ",\"epoch\":1}"),
            format!("{correct}\n{correct}"),
            "malformed".to_owned(),
            PRESSURE.to_owned(),
        ] {
            let is_pressure = reply == PRESSURE;
            conversation(&[(PREPARE, ack(0, 0)), (LAST, reply)], |worker| {
                let deadline = Instant::now() + TIMEOUT;
                worker.prepare_live_lanes(4, deadline).unwrap();
                let error = worker.select_live_lane(3, deadline).unwrap_err();
                assert_eq!(
                    matches!(error, WorkerError::HostMemoryPressure),
                    is_pressure
                );
                assert!(worker.io.failed);
                for slot in 0..4 {
                    assert!(worker.live_lane_response(slot).is_null());
                    assert!(worker.select_live_lane(slot, deadline).is_err());
                }
            });
        }
    }
}
