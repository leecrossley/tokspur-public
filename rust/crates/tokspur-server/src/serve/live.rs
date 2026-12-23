//! Private four-slot GPU serving. Only the selected slot can issue GPU commands.
//! A slot owns its session and HTTP connection until the entire job ends.
//! The scheduler lock is separate from the worker lock so arrivals can
//! register while the previous command is still on the GPU.

use super::{
    AgentQueue, AtomicBool, CallbackFailed, Condvar, Duration, Instant, Job, Json, LIVE_SLOTS,
    Mutex, Ordering, OwnedWorker, Priority, PrivateState, ServeError, ServeSession, WorkerError,
    forks, run_job,
};
use crate::session::LIVE_PROTECTED_TAIL as PROTECTED_TAIL;
use std::sync::{Arc, MutexGuard};

type WorkerResult<T> = Result<T, WorkerError>;

// The HTTP parser and SSE sink run outside the GPU permit. Give the next
// packet a brief chance to arrive before declaring its foreground blocked.
const HANDOFF: Duration = Duration::from_millis(2);
const CANCEL_POLL: Duration = Duration::from_millis(5);
const FG_PER_BG: i128 = 12;
// Charge four units of foreground time per unit of child startup.
// Require a separate foreground publication for every grant.
const FG_PER_START: i128 = 4;

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    let Ok(guard) = mutex.lock() else {
        std::process::abort()
    };
    guard
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Kind {
    Plan,
    Seal,
    TrySeal,
    ChildPlan,
    SuffixStage(u64),
    SuffixFinish,
    ChildStart,
    ChildDecode,
    Prefill,
    Decode,
    UnbufferedDecode,
    Publish,
    LateDecode,
    LatePublish,
    Tail,
    Drain,
    Abort,
}

impl Kind {
    fn needs_prefill(self) -> bool {
        matches!(
            self,
            Self::Plan
                | Self::Seal
                | Self::ChildPlan
                | Self::Prefill
                | Self::SuffixStage(_)
                | Self::SuffixFinish
        )
    }

    fn starts_child(self) -> bool {
        matches!(
            self,
            Self::Seal
                | Self::TrySeal
                | Self::ChildPlan
                | Self::SuffixStage(_)
                | Self::SuffixFinish
                | Self::ChildStart
        )
    }

    fn metered(self) -> bool {
        self.starts_child() || matches!(self, Self::Decode | Self::ChildDecode)
    }

    fn output(self) -> bool {
        !self.needs_prefill() && !matches!(self, Self::Abort | Self::TrySeal)
    }

    // The probe and the actual packet must agree on the compute frontier.
    // The scheduler rechecks the waiting children at both boundaries.
    fn publication(remaining: u64) -> Self {
        if remaining <= PROTECTED_TAIL {
            Self::Drain
        } else if remaining <= 16 {
            Self::LatePublish
        } else {
            Self::Publish
        }
    }

    fn is_publication(self) -> bool {
        matches!(self, Self::Publish | Self::LatePublish)
    }

    fn from_request(request: &Json) -> Result<Self, ServeError> {
        if let Some(prompt) = request.find("live_prefill_plan")? {
            let root = request.find("live_root")?;
            if let Some(value) = root {
                tokspur_wire::worker::LivePrefillPlan::validate_root(value)?;
            }
            if prompt.array()?.is_empty()
                || request.object()?.len() != 2 + usize::from(root.is_some())
                || !matches!(request.find("retain_live_prompt")?, Some(Json::Bool(_)))
            {
                return Err(WorkerError::Refused("invalid live prefill plan request").into());
            }
            return Ok(Self::Plan);
        }
        let generation = request.find("mtp_generation")?;
        if let Some(generation) = generation
            && generation.find("abort")? == Some(&Json::Bool(true))
        {
            return Ok(Self::Abort);
        }
        let output = request
            .find("generate")?
            .map(Json::unsigned_integer)
            .transpose()?
            .unwrap_or(0);
        if output == 0 {
            return Ok(Self::Prefill);
        }
        // Use the native compute budget, not the number of visible IDs.
        // Unpublished overflow may already have consumed the last round.
        let Some(generation) = generation else {
            return Ok(Self::Tail);
        };
        let counter = |field: &str| -> Result<u64, ServeError> {
            Ok(generation
                .find(field)?
                .map(Json::unsigned_integer)
                .transpose()?
                .unwrap_or(0))
        };
        let pending = counter("pending")?;
        let publication = Self::publication(counter("remaining_compute")?);
        Ok(match pending.cmp(&output) {
            std::cmp::Ordering::Equal => publication,
            std::cmp::Ordering::Greater => Self::Drain,
            std::cmp::Ordering::Less if publication == Self::Drain => Self::Tail,
            std::cmp::Ordering::Less if publication == Self::LatePublish => Self::LateDecode,
            std::cmp::Ordering::Less if pending == 0 => Self::UnbufferedDecode,
            std::cmp::Ordering::Less => Self::Decode,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Packet {
    priority: Priority,
    kind: Kind,
}

impl Packet {
    fn new(priority: Priority, kind: Kind) -> Self {
        // A plan is read-only control traffic. It competes for the same
        // turn as prefill but does not advance MTP or earn decode credit.
        let kind = match kind {
            Kind::Plan => Kind::Prefill,
            Kind::Tail | Kind::LateDecode | Kind::UnbufferedDecode
                if priority == Priority::Background =>
            {
                Kind::Decode
            }
            Kind::Publish | Kind::LatePublish if priority == Priority::Background => Kind::Drain,
            other => other,
        };
        Self { priority, kind }
    }
}

#[derive(Clone, Copy)]
struct Waiter {
    packet: Packet,
    since: Instant,
    peer_prefill_wait_ns: u64,
}

struct Grant {
    charged: bool,
    peer_prefill_wait_ns: u64,
}

#[derive(Default)]
struct Schedule {
    waiting: [Option<Waiter>; LIVE_SLOTS],
    handoff: [Option<Instant>; LIVE_SLOTS],
    // A client may issue foreground work in response to a stream opening.
    // This window is never a runnable foreground and earns no credit.
    stream_open: Option<(usize, Instant)>,
    busy: bool,
    next_fg: usize,
    next_bg: usize,
    // Mirrors the worker's acknowledgement, even after a cancelled HTTP
    // request. Release or final publication relinquishes prefill scratch.
    suffix_owner: Option<usize>,
    charge_return: bool,
    // In foreground nanoseconds. An underestimated background quantum incurs
    // debt. No additional grant until both the debt and the next cost fit.
    balance: i128,
    last_fg_ns: i128,
    last_bg_ns: [i128; LIVE_SLOTS],
    fresh_fg: bool,
}

impl Schedule {
    fn published_first_content(&mut self, slot: usize, now: Instant) {
        if !self.busy && self.foregrounds(now) == 0 {
            self.stream_open = Some((slot, now + HANDOFF));
        }
    }

    fn runnable(&self, slot: usize, kind: Kind) -> bool {
        !kind.needs_prefill() || self.suffix_owner.is_none_or(|owner| owner == slot)
    }

    fn foregrounds(&self, now: Instant) -> usize {
        (0..LIVE_SLOTS)
            .filter(|&i| {
                self.waiting[i].is_some_and(|w| {
                    w.packet.priority == Priority::Foreground && self.runnable(i, w.packet.kind)
                }) || self.handoff[i].is_some_and(|until| now < until)
            })
            .count()
    }

    fn next(&self, cursor: usize, matches: impl Fn(Packet) -> bool) -> Option<usize> {
        (0..LIVE_SLOTS)
            .map(|offset| (cursor + offset) % LIVE_SLOTS)
            .find(|&i| {
                self.waiting[i]
                    .is_some_and(|w| self.runnable(i, w.packet.kind) && matches(w.packet))
            })
    }

    fn background_work(&self) -> Option<usize> {
        // Let each child publish once before spending credit on a second
        // round for a sibling. Only the scratch owner can resume a packet.
        let waiting = |matches: fn(Kind) -> bool| {
            self.next(self.next_bg, |p| {
                p.priority == Priority::Background && matches(p.kind)
            })
        };
        waiting(|kind| kind == Kind::ChildStart)
            .or_else(|| waiting(Kind::starts_child))
            .or_else(|| waiting(|kind| matches!(kind, Kind::Decode | Kind::ChildDecode)))
    }

    fn last_child_start(&self, kind: Kind) -> bool {
        kind == Kind::ChildStart
            && self
                .waiting
                .iter()
                .flatten()
                .filter(|w| w.packet.kind == Kind::ChildDecode)
                .count()
                == LIVE_SLOTS - 2
    }

    fn affordable_background(&self, foreground: Kind) -> Option<usize> {
        if !self.fresh_fg {
            return None;
        }
        // Decode holds pending text until a fresh verification finishes.
        // In mixed traffic the publish probe may have declined a costly
        // child. Substituting a cheaper unrelated job here would put two
        // computations in one visible gap. Keep the no-overflow fallback.
        if foreground == Kind::Decode
            && (self.suffix_owner.is_some()
                || self
                    .waiting
                    .iter()
                    .flatten()
                    .any(|w| w.packet.kind.starts_child() || w.packet.kind == Kind::ChildDecode))
        {
            return None;
        }
        let mut background = self.background_work()?;
        let kind = self.waiting[background]?.packet.kind;
        let last_start = self.last_child_start(kind);
        // Do not substitute another grant if the last child went away
        // between the probe and the foreground packet.
        if foreground == Kind::LatePublish && !last_start {
            return None;
        }
        if kind.starts_child() {
            // Do not combine a child quantum with the next foreground
            // verification. The queued publish uses already committed IDs.
            let estimate = match kind {
                Kind::ChildPlan => 250_000,
                Kind::SuffixStage(2..=5) | Kind::SuffixFinish => 15_000_000,
                _ => self.last_fg_ns,
            };
            // A full pool can run out of publications before the last
            // child produces any text. When all other background slots
            // are waiting for more output, advance at most half of this
            // first round's estimate. Charge the full turn in complete()
            // and keep the protected foreground tail intact.
            let cost = FG_PER_START * estimate;
            let threshold = if last_start { cost / 2 } else { cost };
            if foreground.is_publication() && estimate > 0 && self.balance >= threshold {
                return Some(background);
            }
        }
        if kind.starts_child() || (kind == Kind::ChildDecode && foreground != Kind::Publish) {
            // Even a later child decode can double a foreground gap when
            // back-to-back with verification. Keep those on publishes.
            // Single-token rounds may have no pending text to publish.
            // Keep the existing decode allowance for other waiting jobs.
            background = self.next(self.next_bg, |p| {
                p.priority == Priority::Background && p.kind == Kind::Decode
            })?;
        }
        // Keep rotation and each lane's own measured price. With no pending
        // IDs, prefer a later opportunity to publish without computing. At
        // 1.5 quanta of credit a stream of one-token rounds must still yield.
        let estimate = match self.last_bg_ns[background] {
            0 => self.last_fg_ns,
            ns => ns,
        };
        let cost = FG_PER_BG * estimate;
        let threshold = match foreground {
            Kind::Publish | Kind::Decode => cost,
            Kind::UnbufferedDecode => cost + cost / 2,
            _ => return None,
        };
        (estimate > 0 && self.balance >= threshold).then_some(background)
    }

    // A probe is advisory, never a reservation. The real packet rechecks
    // priority, runnable peers and credit when it reaches the gate.
    fn can_publish(
        &self,
        slot: usize,
        priority: Priority,
        now: Instant,
        publication: Kind,
    ) -> bool {
        priority == Priority::Foreground
            && !self.busy
            && self.handoff[slot].is_some_and(|until| now < until)
            && self.foregrounds(now) == 1
            && self.next(0, |p| p.kind == Kind::Abort).is_none()
            && self.affordable_background(publication).is_some()
    }

    fn blocked_input(&self) -> bool {
        self.suffix_owner.is_some()
            && self
                .waiting
                .iter()
                .flatten()
                .any(|w| w.packet.priority == Priority::Foreground && w.packet.kind.needs_prefill())
    }

    fn pick(&self, now: Instant) -> Option<usize> {
        if self.busy {
            return None;
        }
        // Cleanup cannot remain behind a suspended background job.
        if let Some(abort) = self.next(0, |p| p.kind == Kind::Abort) {
            return Some(abort);
        }
        let fg = self.foregrounds(now);
        if fg == 0 {
            // A waiting prefill cannot run until this owner releases scratch.
            // A live handoff or another runnable foreground takes precedence.
            if self.blocked_input() {
                return self.suffix_owner.filter(|&owner| {
                    self.waiting[owner].is_some_and(|w| w.packet.kind.needs_prefill())
                });
            }
            if self.stream_open.is_some_and(|(_, until)| now < until) {
                return None;
            }
            return self.next(self.next_bg, |p| p.priority == Priority::Background);
        }
        let next = self.next(self.next_fg, |p| p.priority == Priority::Foreground);
        // Require the actual next foreground command. During handoff we
        // cannot yet know if it will be a prefill, drain or protected tail.
        if fg == 1
            && let Some(waiter) = next.and_then(|slot| self.waiting[slot])
            && let Some(background) = self.affordable_background(waiter.packet.kind)
        {
            return Some(background);
        }
        next
    }

    fn register(&mut self, slot: usize, packet: Packet, since: Instant) {
        debug_assert!(self.waiting[slot].is_none());
        self.handoff[slot] = None;
        self.waiting[slot] = Some(Waiter {
            packet,
            since,
            peer_prefill_wait_ns: 0,
        });
    }

    // The executing slot left the waiting set on grant. Only the interval
    // inside a peer's prefill command can overlap another slot's gate wait.
    // Exclude the selector, plan queries, decode, and time after the reply.
    fn account_prefill(&mut self, started: Instant, finished: Instant) {
        for waiter in self.waiting.iter_mut().flatten() {
            let overlap = finished.saturating_duration_since(started.max(waiter.since));
            waiter.peer_prefill_wait_ns += overlap.as_nanos() as u64;
        }
    }

    fn grant(&mut self, slot: usize, packet: Packet, now: Instant) -> Grant {
        let charged = packet.priority == Priority::Background
            && packet.kind.metered()
            && (self.foregrounds(now) == 1 || self.blocked_input());
        let Some(waiter) = self.waiting[slot].take() else {
            std::process::abort()
        };
        self.busy = true;
        self.stream_open = None;
        if charged && let Some(publish) = self.next(self.next_fg, |p| p.kind.is_publication()) {
            // Finish the pending publication before a later foreground
            // arrival starts a potentially long prefill. Normal rotation
            // resumes as soon as that publication gets its turn.
            self.next_fg = publish;
        }
        match packet.priority {
            Priority::Foreground => self.next_fg = (slot + 1) % LIVE_SLOTS,
            Priority::Background => self.next_bg = (slot + 1) % LIVE_SLOTS,
        }
        Grant {
            charged,
            peer_prefill_wait_ns: waiter.peer_prefill_wait_ns,
        }
    }

    fn complete(
        &mut self,
        slot: usize,
        packet: Packet,
        charged: bool,
        elapsed: Duration,
        now: Instant,
    ) {
        self.busy = false;
        let ns = elapsed.as_nanos() as i128;
        if packet.priority == Priority::Foreground {
            self.handoff[slot] = Some(now + HANDOFF);
            let late_start = packet.kind == Kind::LateDecode
                && self
                    .waiting
                    .iter()
                    .flatten()
                    .any(|w| self.last_child_start(w.packet.kind));
            if matches!(packet.kind, Kind::Decode | Kind::UnbufferedDecode) || late_start {
                self.last_fg_ns = ns;
                self.balance += ns;
                self.fresh_fg = self.background_work().is_some();
                if !self.fresh_fg {
                    // Repay earlier overspend, but a future arrival cannot
                    // spend foreground time from before it was waiting.
                    self.balance = self.balance.min(0);
                }
            } else if packet.kind.is_publication() {
                // Even if an arrival invalidated the probe, publishing
                // overflow never authorizes another grant before fresh work.
                self.fresh_fg = false;
            }
        } else if packet.kind.metered() {
            if packet.kind.output() {
                self.last_bg_ns[slot] = ns;
            }
            self.fresh_fg = false;
            if charged {
                let weight = if packet.kind.starts_child() {
                    FG_PER_START
                } else {
                    FG_PER_BG
                };
                self.balance -= weight * ns;
            } else {
                // Any old credit predates this unopposed background round.
                self.balance = self.balance.min(0);
            }
        }
    }

    fn end(&mut self, slot: usize, priority: Priority) {
        self.handoff[slot] = None;
        if self.stream_open.is_some_and(|(owner, _)| owner == slot) {
            self.stream_open = None;
        }
        debug_assert!(self.waiting[slot].is_none());
        if priority == Priority::Foreground {
            // An unrelated request must earn its own budget.
            self.balance = self.balance.min(0);
            self.fresh_fg = false;
        } else {
            self.last_bg_ns[slot] = 0;
            if self.background_work().is_none() {
                self.balance = self.balance.min(0);
                self.fresh_fg = false;
            }
        }
    }
}

struct Gate<'a> {
    schedule: Mutex<Schedule>,
    changed: Condvar,
    available: &'a AtomicBool,
}

impl Gate<'_> {
    fn fail(&self) {
        self.available.store(false, Ordering::SeqCst);
        self.changed.notify_all();
    }

    fn publication_reply(&self, slot: usize, priority: Priority, publication: Kind) -> Json {
        let drain = self.available.load(Ordering::SeqCst)
            && lock(&self.schedule).can_publish(slot, priority, Instant::now(), publication);
        Json::new_object([("drain", Json::Bool(drain))])
    }

    fn acquire(
        &self,
        slot: usize,
        packet: Packet,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<Grant> {
        let mut schedule = lock(&self.schedule);
        schedule.register(slot, packet, Instant::now());
        self.changed.notify_all();
        loop {
            let now = Instant::now();
            let available = self.available.load(Ordering::SeqCst);
            if !available || now >= deadline || cancelled() {
                schedule.waiting[slot] = None;
                self.changed.notify_all();
                return Err(if available {
                    WorkerError::Cancelled("live worker request cancelled or expired")
                } else {
                    WorkerError::Refused("live GPU slots are unavailable")
                });
            }
            if schedule.pick(now) == Some(slot) {
                return Ok(schedule.grant(slot, packet, now));
            }
            let wait = schedule
                .handoff
                .iter()
                .flatten()
                .chain(schedule.stream_open.iter().map(|(_, until)| until))
                .filter_map(|until| until.checked_duration_since(now))
                .fold(CANCEL_POLL.min(deadline - now), Duration::min);
            let Ok((guard, _)) = self.changed.wait_timeout(schedule, wait) else {
                std::process::abort()
            };
            schedule = guard;
        }
    }
}

struct Pool<'w> {
    worker: Mutex<&'w mut OwnedWorker>,
    gate: Gate<'w>,
    drain_timeout: Duration,
    bank_bytes: (u64, u64),
}

// The first output includes planning and prefill in its wait. The first
// charged background command reports only its own wait. Neither includes
// the lane switch in command time or feeds back into scheduling.
struct FirstOutput {
    wait_ns: u64,
    command_ns: u64,
    batch: Option<[u64; 3]>,
    mtp: Option<[u64; 7]>,
}

impl FirstOutput {
    fn json(&self) -> Json {
        let batch = self.batch.map(|[native, wall, gpu]| {
            Json::new_object([
                ("native_ns", Json::integer(native)),
                ("wall_ns", Json::integer(wall)),
                ("gpu_ns", Json::integer(gpu)),
            ])
        });
        let mtp = self.mtp.map(
            |[
                wall,
                draft,
                draft_gpu,
                verify,
                verify_gpu,
                recovery,
                recovery_gpu,
            ]| {
                Json::new_object([
                    ("wall_ns", Json::integer(wall)),
                    ("draft_wall_ns", Json::integer(draft)),
                    ("draft_gpu_ns", Json::integer(draft_gpu)),
                    ("verification_wall_ns", Json::integer(verify)),
                    ("verification_gpu_ns", Json::integer(verify_gpu)),
                    ("recovery_wall_ns", Json::integer(recovery)),
                    ("recovery_gpu_ns", Json::integer(recovery_gpu)),
                ])
            },
        );
        Json::new_object([
            ("wait_ns", Json::integer(self.wait_ns)),
            ("command_ns", Json::integer(self.command_ns)),
            ("batch", batch.unwrap_or(Json::Null)),
            ("mtp", mtp.unwrap_or(Json::Null)),
        ])
    }
}

// An unopposed background packet can follow the first charged grant without
// changing background_quanta. Bind the snapshot to the submitted packet.
struct ChargedOutput {
    packet: u64,
    saw_mtp: bool,
    timing: FirstOutput,
}

#[derive(Default)]
struct Stats {
    completed: bool,
    first_output: Option<FirstOutput>,
    first_charged: Option<ChargedOutput>,
    packets: u64,
    prefill_plans: u64,
    answer_seals: u64,
    answer_seal_ns: u64,
    suffix_stages: u64,
    suffix_stages_ns: u64,
    charged_suffix_quanta: u64,
    prefill_packets: u64,
    background_quanta: u64,
    publication_packets: u64,
    output_command_ns: u64,
    timed_outputs: u64,
    native_output_ns: u64,
    round_wall_ns: u64,
    round_gpu_ns: u64,
    timed_mtp_rounds: u64,
    mtp_round_wall_ns: u64,
    mtp_draft_wall_ns: u64,
    mtp_draft_gpu_ns: u64,
    mtp_verification_wall_ns: u64,
    mtp_verification_gpu_ns: u64,
    mtp_recovery_wall_ns: u64,
    mtp_recovery_gpu_ns: u64,
    wait_ns: u64,
    peer_prefill_wait_ns: u64,
    select_ns: u64,
    drain_ns: u64,
    bind_ns: u64,
    copied_state_bytes: u64,
    command_ns: u64,
}

fn timing_ns(record: &Json, key: &str) -> Option<u64> {
    let ms = record
        .find(key)
        .ok()??
        .number_lexeme()
        .ok()?
        .parse::<f64>()
        .ok()?;
    let ns = (ms * 1e6).round();
    (ms >= 0.0 && ns < u64::MAX as f64).then_some(ns as u64)
}

impl Stats {
    fn charged_command(&mut self, wait_ns: u64, command_ns: u64) {
        self.background_quanta += 1;
        if self.first_charged.is_none() {
            self.first_charged = Some(ChargedOutput {
                packet: self.packets,
                saw_mtp: false,
                timing: FirstOutput {
                    wait_ns,
                    command_ns,
                    batch: None,
                    mtp: None,
                },
            });
        }
    }

    fn charged_packet(&mut self) -> Option<&mut ChargedOutput> {
        self.first_charged
            .as_mut()
            .filter(|p| p.packet == self.packets)
    }

    fn finish_output(&mut self) {
        if self.first_output.is_none() {
            self.first_output = Some(FirstOutput {
                wait_ns: self.wait_ns,
                command_ns: self.output_command_ns,
                batch: (self.timed_outputs == 1).then_some([
                    self.native_output_ns,
                    self.round_wall_ns,
                    self.round_gpu_ns,
                ]),
                mtp: (self.timed_mtp_rounds == 1).then_some([
                    self.mtp_round_wall_ns,
                    self.mtp_draft_wall_ns,
                    self.mtp_draft_gpu_ns,
                    self.mtp_verification_wall_ns,
                    self.mtp_verification_gpu_ns,
                    self.mtp_recovery_wall_ns,
                    self.mtp_recovery_gpu_ns,
                ]),
            });
        }
    }

    // Packet timing is diagnostic only. Count complete triples so an
    // absent or invalid duration cannot masquerade as a faster round.
    fn observe_output(&mut self, reply: &Json) {
        if let (Some(native), Some(wall), Some(gpu)) = (
            timing_ns(reply, "request_wall_ms"),
            timing_ns(reply, "generation_batch_wall_ms"),
            timing_ns(reply, "generation_batch_gpu_ms"),
        ) {
            self.timed_outputs += 1;
            self.native_output_ns = self.native_output_ns.saturating_add(native);
            self.round_wall_ns = self.round_wall_ns.saturating_add(wall);
            self.round_gpu_ns = self.round_gpu_ns.saturating_add(gpu);
            if let Some(first) = self.charged_packet() {
                first.timing.batch = Some([native, wall, gpu]);
            }
        }
    }

    // Only complete mtp_round events contribute. Ordinary steps and bypass
    // events need not have a draft, verification or recovery measurement.
    fn observe_mtp_round(&mut self, event: &Json) {
        if !matches!(event.find("event"), Ok(Some(name)) if name.string().is_ok_and(|s| s == b"mtp_round"))
        {
            return;
        }
        // Require exactly one complete round in this packet. A second
        // event cannot supply a missing duration or stand in for the first.
        let first_round = self.charged_packet().and_then(|first| {
            if first.saw_mtp {
                first.timing.mtp = None;
                None
            } else {
                first.saw_mtp = true;
                Some(&mut first.timing)
            }
        });
        let [
            Some(round_wall),
            Some(draft_wall),
            Some(draft_gpu),
            Some(verification_wall),
            Some(verification_gpu),
            Some(recovery_wall),
            Some(recovery_gpu),
        ] = [
            "round_wall_ms",
            "draft_wall_ms",
            "draft_gpu_ms",
            "verification_wall_ms",
            "verification_gpu_ms",
            "recovery_wall_ms",
            "recovery_gpu_ms",
        ]
        .map(|key| timing_ns(event, key))
        else {
            return;
        };
        if let Some(first) = first_round {
            first.mtp = Some([
                round_wall,
                draft_wall,
                draft_gpu,
                verification_wall,
                verification_gpu,
                recovery_wall,
                recovery_gpu,
            ]);
        }
        self.timed_mtp_rounds += 1;
        self.mtp_round_wall_ns = self.mtp_round_wall_ns.saturating_add(round_wall);
        self.mtp_draft_wall_ns = self.mtp_draft_wall_ns.saturating_add(draft_wall);
        self.mtp_draft_gpu_ns = self.mtp_draft_gpu_ns.saturating_add(draft_gpu);
        self.mtp_verification_wall_ns = self
            .mtp_verification_wall_ns
            .saturating_add(verification_wall);
        self.mtp_verification_gpu_ns = self
            .mtp_verification_gpu_ns
            .saturating_add(verification_gpu);
        self.mtp_recovery_wall_ns = self.mtp_recovery_wall_ns.saturating_add(recovery_wall);
        self.mtp_recovery_gpu_ns = self.mtp_recovery_gpu_ns.saturating_add(recovery_gpu);
    }

    fn submitted(&mut self, kind: Kind) {
        if matches!(kind, Kind::Seal | Kind::TrySeal) {
            // Only an acknowledged capture counts as a seal.
            return;
        }
        if matches!(kind, Kind::Plan | Kind::ChildPlan) {
            self.prefill_plans += 1;
        } else if matches!(kind, Kind::SuffixStage(_)) {
            self.suffix_stages += 1;
        } else {
            self.packets += 1;
            self.prefill_packets += u64::from(matches!(kind, Kind::Prefill | Kind::SuffixFinish));
            self.publication_packets += u64::from(kind.is_publication());
        }
    }

    fn may_have_generation(&self) -> bool {
        self.packets > self.prefill_packets
    }
}

// Only a retained parent's own thread may seal its lane. Never hold
// either admission lock while acquiring the GPU or waiting for a reply.
#[derive(Clone, Copy)]
struct Owner<'a> {
    root: forks::Root,
    registry: &'a Mutex<forks::Registry>,
    pending: &'a Mutex<AgentQueue<Job>>,
    condition: &'a Condvar,
}

impl Owner<'_> {
    fn current(self, ticket: forks::Ticket) -> bool {
        lock(self.registry).latest_needed(self.root) == Some(ticket)
    }

    fn notify(self, ticket: forks::Ticket, ids: Option<Arc<[u32]>>) {
        let _queue = lock(self.pending);
        lock(self.registry).sealed(ticket, ids);
        self.condition.notify_all();
    }
}

pub(super) struct Lane<'a, 'w> {
    pool: &'a Pool<'w>,
    slot: usize,
    priority: Priority,
    stats: &'a mut Stats,
    owner: Option<Owner<'a>>,
}

impl Lane<'_, '_> {
    fn seal(
        &mut self,
        ids: Option<&[u32]>,
        kind: Kind,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> WorkerResult<bool> {
        let owner = self
            .owner
            .ok_or(WorkerError::Refused("unbound latest point"))?;
        let root = owner.root;
        let Some(ticket) = lock(owner.registry).latest_needed(root) else {
            // The requesting client abandoned its reservation.
            return Ok(false);
        };
        // Never block a streaming parent behind an entire staged prefill.
        // The next complete publication can service the same reservation.
        if kind == Kind::TrySeal && lock(&self.pool.gate.schedule).suffix_owner.is_some() {
            return Ok(false);
        }
        let Some(ids) = ids.filter(|v| !v.is_empty() && v.len() < 32_766) else {
            owner.notify(ticket, None);
            return Ok(false);
        };
        let key = Json::new_object([
            ("slot", Json::integer(root.slot as u64)),
            ("epoch", Json::integer(root.epoch)),
            ("generation", Json::integer(root.generation)),
            ("cut", Json::integer(ids.len() as u64)),
        ]);
        let result = self.execute(
            kind,
            deadline,
            &|| cancelled() || !owner.current(ticket),
            |worker| {
                // A client may have withdrawn while we waited. Another
                // family may also have begun staging since the last check.
                if !owner.current(ticket) || worker.live_staging_slot().is_some() {
                    return Ok(false);
                }
                worker.seal_live_latest(&key, ids, deadline)?;
                Ok(true)
            },
        );
        match result {
            Ok(false) => Ok(false),
            Ok(true) => {
                self.stats.answer_seals += 1;
                owner.notify(ticket, Some(Arc::from(ids)));
                Ok(true)
            }
            Err(WorkerError::Cancelled(_))
                if !owner.current(ticket)
                    && !cancelled()
                    && self.pool.gate.available.load(Ordering::SeqCst)
                    && Instant::now() < deadline =>
            {
                Ok(false)
            }
            Err(error) => {
                owner.notify(ticket, None);
                Err(error)
            }
        }
    }

    fn plan(
        &mut self,
        request: &Json,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Json, ServeError> {
        let root = request
            .find("live_root")?
            .filter(|_| self.priority == Priority::Background);
        let child =
            root.is_some() && request.find("retain_live_prompt")? == Some(&Json::Bool(false));
        let kind = if child { Kind::ChildPlan } else { Kind::Plan };
        let (plan, can_stage) = self.execute(kind, deadline, cancelled, |worker| {
            let enabled = worker.ready().find("live_suffix_stages_v1")? == Some(&Json::Bool(true));
            Ok((worker.plan_live_prefill(request, deadline)?, enabled))
        })?;
        // The worker has validated the exact child IDs and the original
        // partition. Never combine chunks to make a short suffix eligible.
        if let Some(root) = root
            && child
            && can_stage
            && let Some(chunks) = plan.find("chunks")?
            && let [rows] = chunks.array()?.as_slice()
            && (2..=32).contains(&rows.unsigned_integer()?)
        {
            for group in 1..=5 {
                let stage = Json::new_object([
                    ("live_suffix_stage", Json::integer(group)),
                    ("slot", Json::integer(self.slot as u64)),
                    ("live_root", root.clone()),
                ]);
                self.execute(Kind::SuffixStage(group), deadline, cancelled, |worker| {
                    worker.stage_live_suffix(&stage, deadline)
                })?;
            }
        }
        Ok(plan)
    }

    fn execute<T>(
        &mut self,
        kind: Kind,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
        command: impl FnOnce(&mut OwnedWorker) -> WorkerResult<T>,
    ) -> WorkerResult<T> {
        let packet = Packet::new(self.priority, kind);
        let gate = &self.pool.gate;
        let queued = Instant::now();
        let grant = gate.acquire(self.slot, packet, deadline, cancelled)?;
        let mut worker = lock(&self.pool.worker);
        let started = Instant::now();
        let wait_ns = (started - queued).as_nanos() as u64;
        self.stats.wait_ns += wait_ns;
        self.stats.peer_prefill_wait_ns += grant.peer_prefill_wait_ns;
        let mut prefill = None;
        let mut selection = Duration::ZERO;
        // Always release the grant, including a failed selection. Only
        // cancellation before the first switch byte leaves the epoch usable.
        let result = if !gate.available.load(Ordering::SeqCst) {
            Err(WorkerError::Refused("live GPU slots are unavailable"))
        } else if started >= deadline || cancelled() {
            Err(WorkerError::Cancelled(
                "live worker request cancelled or expired",
            ))
        } else if let Err(error) = worker.select_live_lane(self.slot, deadline) {
            if !matches!(error, WorkerError::Cancelled(_)) || !worker.alive() {
                gate.fail();
            }
            Err(error)
        } else {
            let selected = Instant::now();
            let (drain, bind) = worker.live_switch_times();
            selection = selected - started;
            self.stats.select_ns += selection.as_nanos() as u64;
            self.stats.drain_ns += drain;
            self.stats.bind_ns += bind;
            self.stats.copied_state_bytes += worker.live_switch_copy_bytes();
            self.stats.submitted(kind);
            let command_start = Instant::now();
            let result = command(&mut worker);
            let command_end = Instant::now();
            let elapsed_ns = (command_end - command_start).as_nanos() as u64;
            if matches!(kind, Kind::SuffixStage(_)) {
                self.stats.suffix_stages_ns += elapsed_ns;
            }
            if matches!(kind, Kind::Seal | Kind::TrySeal) {
                self.stats.answer_seal_ns += elapsed_ns;
            }
            if grant.charged {
                if kind.output() {
                    self.stats.charged_command(wait_ns, elapsed_ns);
                } else if kind.starts_child() {
                    self.stats.charged_suffix_quanta += 1;
                }
            }
            self.stats.command_ns += elapsed_ns;
            if kind.output() {
                self.stats.output_command_ns += elapsed_ns;
            }
            if matches!(
                kind,
                Kind::Prefill | Kind::SuffixStage(_) | Kind::SuffixFinish
            ) {
                prefill = Some((command_start, command_end));
            }
            if matches!(result, Err(WorkerError::HostMemoryPressure)) || !worker.alive() {
                gate.fail();
            }
            result
        };
        let finished = Instant::now();
        let suffix_owner = worker.live_staging_slot();
        drop(worker);
        let mut schedule = lock(&gate.schedule);
        schedule.suffix_owner = suffix_owner;
        // A grant pays for both switches. Exclude the return switch from
        // any new foreground credit, including a second client's arrival.
        let mut elapsed = finished - started;
        if schedule.charge_return && packet.priority == Priority::Foreground {
            schedule.balance -= FG_PER_START * selection.as_nanos() as i128;
            elapsed -= selection;
        }
        schedule.charge_return = grant.charged && packet.kind.starts_child();
        if let Some((start, end)) = prefill {
            schedule.account_prefill(start, end);
        }
        schedule.complete(self.slot, packet, grant.charged, elapsed, finished);
        drop(schedule);
        gate.changed.notify_all();
        result
    }
}

// A cancellation can land before the plan, between plan and reset or
// after the first packet. Only the worker knows which binding exists.
// Use a cleanup grant even if the original client deadline has elapsed.
fn release_slot(pool: &Pool<'_>, session: &mut ServeSession, slot: usize, root: forks::Root) {
    // A cancellation before the plan never reserved a native root.
    // It needs no switch, even when another slot is generating.
    {
        let worker = lock(&pool.worker);
        if worker.live_slot_root(slot).is_none() {
            if session
                .reconcile_live_lane(worker.live_lane_response(slot))
                .is_err()
            {
                pool.gate.fail();
            }
            return;
        }
    }
    let mut stats = Stats::default();
    let mut lane = Lane {
        pool,
        slot,
        priority: Priority::Background,
        stats: &mut stats,
        owner: None,
    };
    let deadline = Instant::now() + pool.drain_timeout;
    let result = lane.execute(Kind::Abort, deadline, &|| false, |worker| {
        let key = worker
            .live_slot_root(slot)
            .ok_or(WorkerError::Refused("live release lost its binding"))?;
        for (name, expected) in [
            ("slot", root.slot as u64),
            ("epoch", root.epoch),
            ("generation", root.generation),
        ] {
            if key.find(name)?.map(Json::unsigned_integer).transpose()? != Some(expected) {
                return Err(WorkerError::Refused("live release identity changed"));
            }
        }
        worker.release_live_root(&key, deadline)?;
        Ok(())
    });
    match result {
        Ok(()) => session.reset_released_live_slot(),
        Err(_) => {
            // Losing the release acknowledgement invalidates every handle.
            // Never let another job inherit uncertain GPU state.
            session.invalidate();
            pool.gate.fail();
        }
    }
}

pub(super) enum Dispatch<'a, 'w> {
    Direct(&'a mut OwnedWorker),
    Live(Lane<'a, 'w>),
}

fn publication_probe(request: &Json) -> Result<Option<Kind>, ServeError> {
    let Some(remaining) = request.find("live_publication_probe")? else {
        return Ok(None);
    };
    let kind = Kind::publication(remaining.unsigned_integer()?);
    if request.object()?.len() != 1 || !kind.is_publication() {
        return Err(WorkerError::Refused("invalid live publication probe").into());
    }
    Ok(Some(kind))
}

impl<'a, 'w> Dispatch<'a, 'w> {
    pub(super) fn reconcile_cancelled(&self, session: &mut ServeSession) {
        if let Self::Live(lane) = self {
            let mut worker = lock(&lane.pool.worker);
            // The slot is still ours, but a peer may now be selected. Only
            // the worker knows if a drained reset consumed the reservation.
            let deadline = Instant::now() + lane.pool.drain_timeout;
            if worker.live_slot_root(lane.slot).is_none()
                && (worker.cancel_live_page(lane.slot, deadline).is_err()
                    || session
                        .reconcile_live_lane(worker.live_lane_response(lane.slot))
                        .is_err())
            {
                lane.pool.gate.fail();
            }
        }
    }

    pub(super) fn mark_completed(&mut self) {
        if let Self::Live(lane) = self {
            lane.stats.completed = true;
        }
    }

    // Called once after the first successful content write, outside the
    // worker permit. The gate can be interrupted immediately by a new
    // request. Never wait on a socket or sleep with the GPU reserved.
    pub(super) fn background_stream_open(&self) -> Option<impl FnOnce(Instant) + use<'a, 'w>> {
        let Self::Live(lane) = self else {
            return None;
        };
        let gate = &lane.pool.gate;
        let slot = lane.slot;
        (lane.priority == Priority::Background).then_some(move |now| {
            lock(&gate.schedule).published_first_content(slot, now);
        })
    }

    pub(super) fn request(
        &mut self,
        request: &Json,
        deadline: Instant,
        cancelled: &dyn Fn() -> bool,
        on_token: &mut dyn FnMut(&Json) -> Result<(), ServeError>,
    ) -> Result<Json, ServeError> {
        if let Some(published) = request.find("live_publish_latest")? {
            // Local session notification after a successful text flush.
            // The native control message carries only the identity and cut.
            let Self::Live(lane) = self else {
                return Err(WorkerError::Refused("latest requires live lanes").into());
            };
            if request.object()?.len() != 1 {
                return Err(WorkerError::Refused("invalid latest publication").into());
            }
            let mut ids = Vec::with_capacity(published.array()?.len());
            for token in published.array()? {
                ids.push(
                    u32::try_from(token.unsigned_integer()?)
                        .map_err(|_| WorkerError::Refused("invalid published token"))?,
                );
            }
            let sealed = lane.seal(Some(&ids), Kind::TrySeal, deadline, cancelled)?;
            return Ok(Json::new_object([("sealed", Json::Bool(sealed))]));
        }
        if let Some(publication) = publication_probe(request)? {
            // Local scheduling query only. No selection, wire command,
            // response accounting, callback or GPU permit.
            let Self::Live(lane) = self else {
                return Err(WorkerError::Refused("publication probe requires live lanes").into());
            };
            return Ok(lane
                .pool
                .gate
                .publication_reply(lane.slot, lane.priority, publication));
        }
        let mut probe = || Ok::<bool, CallbackFailed>(cancelled());
        match self {
            Self::Direct(worker) => {
                let mut sink = |event: &Json| on_token(event).map_err(|_| CallbackFailed);
                worker
                    .request(request, deadline, Some(&mut probe), Some(&mut sink))
                    .map_err(ServeError::from)
            }
            Self::Live(lane) => {
                // Only one bounded output packet can wait on the HTTP peer.
                // No parser callbacks or socket writes under the GPU permit.
                let kind = Kind::from_request(request)?;
                if kind == Kind::Plan {
                    return lane.plan(request, deadline, cancelled);
                }
                let kind = match kind {
                    Kind::Prefill if lane.stats.suffix_stages == 5 => Kind::SuffixFinish,
                    Kind::Decode | Kind::UnbufferedDecode | Kind::Tail | Kind::LateDecode
                        if lane.stats.suffix_stages == 5 =>
                    {
                        if lane.stats.first_output.is_none() {
                            Kind::ChildStart
                        } else {
                            Kind::ChildDecode
                        }
                    }
                    other => other,
                };
                let slot = lane.slot;
                let mut events = Vec::new();
                let done = lane.execute(kind, deadline, cancelled, |worker| {
                    let mut buffer = |event: &Json| {
                        events.push(event.clone());
                        Ok(())
                    };
                    let done =
                        worker.request(request, deadline, Some(&mut probe), Some(&mut buffer))?;
                    debug_assert_eq!(worker.live_lane_response(slot), &done);
                    Ok(done)
                })?;
                if kind.output() {
                    lane.stats.observe_output(&done);
                }
                for event in &events {
                    if cancelled() {
                        return Err(WorkerError::Cancelled("live packet delivery cancelled").into());
                    }
                    on_token(event)?;
                    lane.stats.observe_mtp_round(event);
                }
                if kind.output() {
                    lane.stats.finish_output();
                }
                Ok(done)
            }
        }
    }

    pub(super) fn abort(&mut self, started: Instant) {
        match self {
            Self::Direct(worker) => {
                drop(worker.abort_mtp_generation(started + worker.options().drain_timeout));
            }
            Self::Live(lane) => {
                // Planning and input-only packets cannot start generation.
                // This includes an attempted reset cancelled before its first
                // byte. Reconcile the host reservation without a GPU switch.
                if !lane.stats.may_have_generation() {
                    return;
                }
                let deadline = started + lane.pool.drain_timeout;
                if lane
                    .execute(Kind::Abort, deadline, &|| false, |worker| {
                        worker.abort_mtp_generation(deadline)
                    })
                    .is_err()
                {
                    lane.pool.gate.fail();
                }
            }
        }
    }

    pub(super) fn last_response<'s>(&'s self, session: &'s ServeSession) -> &'s Json {
        match self {
            Self::Direct(worker) => worker.last_response(),
            // Every successful V2 packet, including cleanup, is already
            // retained by this slot's session. A peer may now own the worker.
            Self::Live(lane) if lane.stats.packets != 0 => &session.mtp_previous,
            Self::Live(_) => &Json::Null,
        }
    }

    pub(super) fn refresh(&self, available: &AtomicBool) {
        match self {
            Self::Direct(worker) => available.store(worker.alive(), Ordering::SeqCst),
            Self::Live(lane) => {
                // A busy peer checks liveness when its command drains.
                if let Ok(worker) = lane.pool.worker.try_lock()
                    && !worker.alive()
                {
                    lane.pool.gate.fail();
                }
            }
        }
    }

    pub(super) fn annotate(&self, record: &mut Json, id: Option<&str>) {
        if let Self::Live(lane) = self
            && let Json::Object(fields) = record
        {
            let stats = &lane.stats;
            let priority = match lane.priority {
                Priority::Foreground => "foreground",
                Priority::Background => "background",
            };
            fields.push((
                b"live_dispatch".to_vec(),
                Json::new_object([
                    ("id", id.map(Json::from).unwrap_or(Json::Null)),
                    ("slot", Json::integer(lane.slot as u64)),
                    ("priority", Json::from(priority)),
                    ("packets", Json::integer(stats.packets)),
                    ("prefill_plans", Json::integer(stats.prefill_plans)),
                    ("answer_seals", Json::integer(stats.answer_seals)),
                    ("answer_seal_ns", Json::integer(stats.answer_seal_ns)),
                    ("suffix_stages", Json::integer(stats.suffix_stages)),
                    ("suffix_stages_ns", Json::integer(stats.suffix_stages_ns)),
                    (
                        "charged_suffix_quanta",
                        Json::integer(stats.charged_suffix_quanta),
                    ),
                    ("prefill_packets", Json::integer(stats.prefill_packets)),
                    ("background_quanta", Json::integer(stats.background_quanta)),
                    (
                        "publication_packets",
                        Json::integer(stats.publication_packets),
                    ),
                    ("output_command_ns", Json::integer(stats.output_command_ns)),
                    (
                        "first_output",
                        stats
                            .first_output
                            .as_ref()
                            .map_or(Json::Null, FirstOutput::json),
                    ),
                    (
                        "first_charged",
                        stats
                            .first_charged
                            .as_ref()
                            .map_or(Json::Null, |p| p.timing.json()),
                    ),
                    ("timed_outputs", Json::integer(stats.timed_outputs)),
                    ("native_output_ns", Json::integer(stats.native_output_ns)),
                    ("round_wall_ns", Json::integer(stats.round_wall_ns)),
                    ("round_gpu_ns", Json::integer(stats.round_gpu_ns)),
                    ("timed_mtp_rounds", Json::integer(stats.timed_mtp_rounds)),
                    ("mtp_round_wall_ns", Json::integer(stats.mtp_round_wall_ns)),
                    ("mtp_draft_wall_ns", Json::integer(stats.mtp_draft_wall_ns)),
                    ("mtp_draft_gpu_ns", Json::integer(stats.mtp_draft_gpu_ns)),
                    (
                        "mtp_verification_wall_ns",
                        Json::integer(stats.mtp_verification_wall_ns),
                    ),
                    (
                        "mtp_verification_gpu_ns",
                        Json::integer(stats.mtp_verification_gpu_ns),
                    ),
                    (
                        "mtp_recovery_wall_ns",
                        Json::integer(stats.mtp_recovery_wall_ns),
                    ),
                    (
                        "mtp_recovery_gpu_ns",
                        Json::integer(stats.mtp_recovery_gpu_ns),
                    ),
                    ("wait_ns", Json::integer(stats.wait_ns)),
                    (
                        "peer_prefill_wait_ns",
                        Json::integer(stats.peer_prefill_wait_ns),
                    ),
                    ("select_ns", Json::integer(stats.select_ns)),
                    ("drain_ns", Json::integer(stats.drain_ns)),
                    ("bind_ns", Json::integer(stats.bind_ns)),
                    ("command_ns", Json::integer(stats.command_ns)),
                    ("target_bytes", Json::integer(lane.pool.bank_bytes.0)),
                    ("draft_bytes", Json::integer(lane.pool.bank_bytes.1)),
                    (
                        "copied_state_bytes",
                        Json::integer(stats.copied_state_bytes),
                    ),
                ]),
            ));
        }
    }
}

// Hold both the queue and registry locks. A lane may observe failure
// while completing its own job or before dispatching the next one.
fn retire_worker<T>(queue: &mut AgentQueue<T>, roots: &mut forks::Registry) {
    roots.reset();
    queue.clear_live_pins();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generation_loop(
    worker: &mut OwnedWorker,
    sessions: &mut [ServeSession],
    registry: &Arc<Mutex<forks::Registry>>,
    shutdown: &AtomicBool,
    available: &AtomicBool,
    pending: &Mutex<AgentQueue<Job>>,
    condition: &Condvar,
    state: &Mutex<PrivateState>,
    prefix_trace: bool,
    telemetry_stdout: bool,
    diagnostic_errors: bool,
) {
    debug_assert_eq!(sessions.len(), LIVE_SLOTS);
    let pool = Pool {
        drain_timeout: worker.options().drain_timeout,
        bank_bytes: worker.live_bank_bytes(),
        worker: Mutex::new(worker),
        gate: Gate {
            schedule: Mutex::new(Schedule::default()),
            changed: Condvar::new(),
            available,
        },
    };
    std::thread::scope(|scope| {
        for (slot, session) in sessions.iter_mut().enumerate() {
            let pool = &pool;
            scope.spawn(move || {
                loop {
                    let Ok((mut queue, _)) = condition.wait_timeout_while(
                        lock(pending),
                        Duration::from_millis(100),
                        |queue| {
                            let roots = lock(registry);
                            !shutdown.load(Ordering::SeqCst)
                                && queue.next_live_slot() != Some(slot)
                                && roots.completed_request(slot).is_none()
                                && !roots.next_retired().is_some_and(|root| root.slot == slot)
                        },
                    ) else {
                        std::process::abort()
                    };
                    if shutdown.load(Ordering::SeqCst) {
                        queue.drain();
                        return;
                    }
                    let mut roots = lock(registry);
                    roots.expire(Instant::now());
                    if !available.load(Ordering::SeqCst) {
                        retire_worker(&mut queue, &mut roots);
                        let jobs = queue.failed_live_jobs();
                        drop(roots);
                        drop(queue);
                        condition.notify_all();
                        for mut job in jobs {
                            drop(super::answer(
                                &mut job.connection,
                                503,
                                &super::error_json(
                                    b"owned worker is unavailable",
                                    "worker_unavailable",
                                ),
                                false,
                            ));
                        }
                        return;
                    }
                    // The pinned slot is absent from next_live_slot until the
                    // native release is acknowledged. No I/O under either lock.
                    if let Some(root) = roots.next_retired().filter(|root| root.slot == slot) {
                        drop(roots);
                        drop(queue);
                        release_slot(pool, session, slot, root);
                        let mut queue = lock(pending);
                        if available.load(Ordering::SeqCst) {
                            if !lock(registry).released(root) {
                                pool.gate.fail();
                            } else {
                                queue.unpin_completed(slot);
                            }
                        }
                        drop(queue);
                        condition.notify_all();
                        continue;
                    }
                    // A completed answer stays on its pinned lane. Seal it
                    // on demand using the same grant as an active snapshot.
                    if let Some(ticket) = roots.completed_request(slot) {
                        drop(roots);
                        drop(queue);
                        let mut stats = Stats::default();
                        let mut lane = Lane {
                            pool,
                            slot,
                            priority: Priority::Background,
                            stats: &mut stats,
                            owner: Some(Owner {
                                root: ticket.root,
                                registry,
                                pending,
                                condition,
                            }),
                        };
                        // A refused or expired seal returns a failed ticket.
                        // Lost worker state is retired by the gate.
                        drop(lane.seal(
                            session.live_completed_ids(),
                            Kind::Seal,
                            Instant::now() + pool.drain_timeout,
                            &|| shutdown.load(Ordering::SeqCst),
                        ));
                        continue;
                    }
                    let Some(mut job) = queue.take_live(slot) else {
                        drop(roots);
                        drop(queue);
                        if let Ok(worker) = pool.worker.try_lock()
                            && !worker.alive()
                        {
                            pool.gate.fail();
                        }
                        continue;
                    };
                    let priority = job.priority;
                    let parent = if job.retain_live_prompt {
                        match roots.reserve(slot, Instant::now()) {
                            Ok(parent) => {
                                job.fork_capability = Some(parent.handle);
                                Some(parent.root)
                            }
                            Err(_) => {
                                // A pinned slot must never be dispatched.
                                pool.gate.fail();
                                return;
                            }
                        }
                    } else {
                        None
                    };
                    let child = job.child.take();
                    if let Some((user, _)) = &child {
                        if !roots.admitted(user)
                            || priority != Priority::Background
                            || parent.is_some()
                        {
                            pool.gate.fail();
                            return;
                        }
                        job.fork_capability = Some(user.capability());
                    }
                    drop(roots);
                    if priority == Priority::Foreground {
                        lock(&pool.gate.schedule).handoff[slot] = Some(Instant::now() + HANDOFF);
                    }
                    drop(queue);
                    condition.notify_all();

                    session.set_live_prompt_retention(job.retain_live_prompt);
                    if let Some(root) = parent {
                        let interest = Arc::clone(registry);
                        let registry = Arc::clone(registry);
                        session.set_live_parent(slot, root.epoch, root.generation, move |ids| {
                            lock(&registry).ready(root, ids).map_err(|_| {
                                WorkerError::Refused("live parent expired before capture").into()
                            })
                        });
                        if matches!(
                            session.mtp_ready.find("live_latest_forks_v1"),
                            Ok(Some(Json::Bool(true)))
                        ) {
                            session.set_live_latest_interest(move || {
                                lock(&interest).latest_needed(root).is_some()
                            });
                        }
                    }
                    let child = child.map(|(user, suffix)| {
                        let root = user.root();
                        let cut = user.prompt().len();
                        let mut prompt = Vec::with_capacity(cut + suffix.len());
                        prompt.extend_from_slice(user.prompt());
                        prompt.extend(suffix);
                        session.set_live_child(root.slot, root.epoch, root.generation, cut, prompt);
                        user
                    });
                    let mut stats = Stats::default();
                    let lane = Lane {
                        pool,
                        slot,
                        priority,
                        stats: &mut stats,
                        owner: parent.map(|root| Owner {
                            root,
                            registry,
                            pending,
                            condition,
                        }),
                    };
                    let continuation = run_job(
                        Dispatch::Live(lane),
                        session,
                        job,
                        shutdown,
                        available,
                        state,
                        prefix_trace,
                        telemetry_stdout,
                        diagnostic_errors,
                    );
                    if continuation.is_some() {
                        // Live sessions can never produce a RAM-parked turn.
                        std::process::abort()
                    }
                    lock(&pool.gate.schedule).end(slot, priority);
                    pool.gate.changed.notify_all();
                    if let Some(user) = child.as_ref() {
                        release_slot(pool, session, slot, user.root());
                    }
                    let mut queue = lock(pending);
                    queue.finish_live(slot);
                    let mut roots = lock(registry);
                    let now = Instant::now();
                    if !available.load(Ordering::SeqCst) {
                        retire_worker(&mut queue, &mut roots);
                    } else if let Some(root) = parent {
                        roots.finish_parent(root, stats.completed, now);
                        if roots.pinned(slot) {
                            queue.pin_completed(slot);
                        }
                    } else if let Some(user) = child {
                        roots.finish_child(user, now);
                    }
                    drop(roots);
                    drop(queue);
                    condition.notify_all();
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const FG: Packet = Packet {
        priority: Priority::Foreground,
        kind: Kind::Decode,
    };
    const BG: Packet = Packet {
        priority: Priority::Background,
        kind: Kind::Decode,
    };
    const UNBUFFERED: Packet = Packet {
        priority: Priority::Foreground,
        kind: Kind::UnbufferedDecode,
    };
    const PUBLISH: Packet = Packet {
        priority: Priority::Foreground,
        kind: Kind::Publish,
    };

    #[test]
    fn an_unrelated_suffix_cannot_force_a_streaming_seal_to_wait_for_every_layer() {
        let now = Instant::now();
        let mut schedule = Schedule {
            suffix_owner: Some(3),
            ..Schedule::default()
        };
        schedule.register(
            3,
            Packet::new(Priority::Background, Kind::SuffixStage(3)),
            now,
        );
        schedule.register(0, Packet::new(Priority::Foreground, Kind::TrySeal), now);
        assert!(!schedule.blocked_input());
        assert_eq!(schedule.pick(now), Some(0));
        assert!(!Kind::TrySeal.output());
        assert!(!schedule.runnable(1, Kind::Seal));
    }

    #[test]
    fn abandoned_seal_leaves_a_later_prompt_and_the_worker_intact() {
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(Schedule {
                busy: true,
                ..Schedule::default()
            }),
            changed: Condvar::new(),
            available: &available,
        };
        let registry = Mutex::new(forks::Registry::new());
        let pending = Mutex::new(AgentQueue::new(4));
        let condition = Condvar::new();
        let now = Instant::now();
        let parent = lock(&registry).reserve(0, now).unwrap();
        lock(&registry)
            .ready(parent.root, Arc::from([1, 2]))
            .unwrap();
        let handle = parent.handle.as_str();
        let owner = Owner {
            root: parent.root,
            registry: &registry,
            pending: &pending,
            condition: &condition,
        };
        let ticket = lock(&registry).begin_latest(handle, now).unwrap();
        std::thread::scope(|scope| {
            let waiting = scope.spawn(|| {
                let request = Packet::new(Priority::Foreground, Kind::TrySeal);
                assert!(matches!(
                    gate.acquire(0, request, now + Duration::from_secs(2), &|| !owner
                        .current(ticket)),
                    Err(WorkerError::Cancelled(_))
                ));
            });
            let (schedule, _) = gate
                .changed
                .wait_timeout_while(lock(&gate.schedule), Duration::from_secs(1), |s| {
                    s.waiting[0].is_none()
                })
                .unwrap();
            assert!(schedule.waiting[0].is_some());
            drop(schedule);
            lock(&registry).cancel_latest(ticket);
            let child = lock(&registry).fork(handle, None, now).unwrap();
            owner.notify(ticket, Some(Arc::from([1, 2, 3])));
            gate.changed.notify_all();
            waiting.join().unwrap();
            assert!(lock(&gate.schedule).waiting[0].is_none());
            assert!(available.load(Ordering::SeqCst) && lock(&registry).admitted(&child));
            assert_eq!(child.prompt(), &[1, 2]);
            lock(&registry).finish_child(child, now);
        });
    }

    #[test]
    fn private_lanes_require_the_explicit_four_slot_configuration() {
        use super::super::{
            AgentBatchMode, KvMode, PerfEnvConfig, WorkerOptions, private_live_lanes,
        };
        let enabled = Some(std::ffi::OsStr::new("1"));
        let mut worker = WorkerOptions {
            context_length: 32_768,
            ..WorkerOptions::default()
        };
        let perf = PerfEnvConfig {
            agents: LIVE_SLOTS,
            kv_mode: KvMode::Share,
            agent_batch: AgentBatchMode::Off,
            agent_batch_explicit: false,
            qsa_range: None,
        };
        assert!(matches!(
            private_live_lanes(true, enabled, &worker, perf),
            Ok(true)
        ));
        assert!(matches!(
            private_live_lanes(false, enabled, &worker, perf),
            Ok(false)
        ));
        for off in [None, Some(std::ffi::OsStr::new("on"))] {
            assert!(matches!(
                private_live_lanes(true, off, &worker, perf),
                Ok(false)
            ));
        }
        for invalid in [
            PerfEnvConfig { agents: 8, ..perf },
            PerfEnvConfig {
                kv_mode: KvMode::Auto,
                ..perf
            },
            PerfEnvConfig {
                agent_batch: AgentBatchMode::On,
                ..perf
            },
        ] {
            assert!(private_live_lanes(true, enabled, &worker, invalid).is_err());
        }
        worker.checkpoint_ssd = true;
        assert!(private_live_lanes(true, enabled, &worker, perf).is_err());
        worker.checkpoint_ssd = false;
        worker.context_length = 65_536;
        assert!(private_live_lanes(true, enabled, &worker, perf).is_err());
    }

    fn run(schedule: &mut Schedule, now: Instant, slot: usize, packet: Packet, ms: u64) -> bool {
        assert_eq!(schedule.pick(now), Some(slot));
        let charged = schedule.grant(slot, packet, now).charged;
        assert_eq!(schedule.pick(now), None);
        schedule.complete(slot, packet, charged, Duration::from_millis(ms), now);
        charged
    }

    #[test]
    fn child_work_needs_a_real_publish_and_pays_for_the_full_turn() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(1));
        s.register(1, stage, now);
        for _ in 0..4 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 20));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, stage, 27));
        assert_eq!(s.balance, -8_000_000);
        s.register(1, stage, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
    }

    #[test]
    fn last_child_can_start_before_the_tail_but_pays_the_full_cost() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        s.register(1, more, now);
        s.register(2, more, now);
        s.register(3, ready, now);
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 18));
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 18));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        for kind in [
            Kind::Decode,
            Kind::UnbufferedDecode,
            Kind::Tail,
            Kind::Drain,
        ] {
            assert_eq!(s.affordable_background(kind), None);
        }
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 3, ready, 22));
        assert_eq!(s.balance, -52_000_000);
        s.register(3, more, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        s.end(0, Priority::Foreground);
        assert_eq!(s.balance, -52_000_000);
    }

    #[test]
    fn last_child_advance_requires_two_other_decoding_children_at_dispatch() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let mut s = Schedule::default();
        s.register(1, more, now);
        s.register(2, more, now);
        s.register(3, ready, now);
        for _ in 0..3 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 18));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.waiting[2] = None;
        s.end(2, Priority::Background);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(2, BG, now);
        s.register(0, PUBLISH, now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 54_000_000);
    }

    #[test]
    fn final_child_uses_only_committed_overflow_before_the_last_eight_tokens() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let packet = |remaining, output| {
            let request = Json::new_object([
                ("generate", Json::integer(output)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("remaining_compute", Json::integer(remaining)),
                        ("pending", Json::integer(2)),
                    ]),
                ),
            ]);
            Packet::new(Priority::Foreground, Kind::from_request(&request).unwrap())
        };
        for remaining in [16, 15, 9] {
            let mut s = Schedule::default();
            s.register(1, more, now);
            s.register(2, more, now);
            s.register(3, ready, now);
            // A single eligible turn before the ordinary cutoff was
            // insufficient. A later verification can earn the difference.
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 18));
            let compute = packet(16, 3);
            s.register(0, compute, now);
            assert!(!run(&mut s, now, 0, compute, 18));
            assert_eq!(s.balance, 36_000_000);
            for protected in [packet(remaining, 3), packet(remaining, 1), packet(8, 2)] {
                assert_eq!(s.affordable_background(protected.kind), None);
            }
            let publish = packet(remaining, 2);
            assert_eq!(s.affordable_background(publish.kind), Some(3));
            s.register(0, publish, now);
            assert!(run(&mut s, now, 3, ready, 22));
            assert_eq!(s.balance, -52_000_000);
            s.register(3, more, now);
            assert!(!run(&mut s, now, 0, publish, 1));
            assert!(!s.fresh_fg);
        }
    }

    #[test]
    fn late_verification_does_not_spend_or_earn_credit_for_unrelated_work() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        let late = Packet::new(Priority::Foreground, Kind::LateDecode);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, late, now);
        assert!(!run(&mut s, now, 0, late, 18));
        assert_eq!(s.balance, 240_000_000);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::LatePublish));
    }

    #[test]
    fn late_publication_cannot_be_reassigned_after_a_child_leaves() {
        let now = Instant::now();
        let more = Packet::new(Priority::Background, Kind::ChildDecode);
        let ready = Packet::new(Priority::Background, Kind::ChildStart);
        let late = Packet::new(Priority::Foreground, Kind::LatePublish);
        for (slot, replacement) in [
            (1, BG),
            (2, FG),
            (3, more),
            (3, Packet::new(Priority::Background, Kind::ChildPlan)),
            (3, Packet::new(Priority::Background, Kind::SuffixFinish)),
        ] {
            let mut s = Schedule::default();
            s.register(1, more, now);
            s.register(2, more, now);
            s.register(3, ready, now);
            for _ in 0..15 {
                s.register(0, FG, now);
                assert!(!run(&mut s, now, 0, FG, 20));
            }
            assert!(s.can_publish(0, Priority::Foreground, now, late.kind));
            s.waiting[slot] = None;
            s.end(slot, Priority::Background);
            s.register(slot, replacement, now);
            assert!(!s.can_publish(0, Priority::Foreground, now, late.kind));
            s.register(0, late, now);
            assert_eq!(
                s.waiting[s.pick(now).unwrap()].unwrap().packet.priority,
                Priority::Foreground
            );
        }
    }

    #[test]
    fn staged_child_blocks_competing_input_until_release_or_completion() {
        let now = Instant::now();
        let mut s = Schedule {
            suffix_owner: Some(2),
            ..Schedule::default()
        };
        let second = Packet::new(Priority::Background, Kind::ChildPlan);
        let stage = Packet::new(Priority::Background, Kind::SuffixStage(3));
        let arrival = Packet::new(Priority::Foreground, Kind::Plan);
        s.register(1, second, now);
        assert_eq!(s.pick(now), None);
        s.register(0, arrival, now);
        assert_eq!(s.pick(now), None);
        s.register(2, stage, now);
        s.register(3, FG, now);
        assert!(!run(&mut s, now, 3, FG, 20));
        assert_eq!(s.pick(now), None, "active foreground handoff bypassed");
        s.end(3, Priority::Foreground);
        assert!(run(&mut s, now, 2, stage, 15));
        assert_eq!(s.pick(now), None);
        s.register(2, Packet::new(Priority::Background, Kind::Abort), now);
        assert!(!run(
            &mut s,
            now,
            2,
            Packet::new(Priority::Background, Kind::Abort),
            1
        ));
        s.suffix_owner = None;
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn give_each_child_its_first_output_before_repeated_background_decodes() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.register(1, BG, now);
        s.register(
            2,
            Packet::new(Priority::Background, Kind::SuffixStage(1)),
            now,
        );
        s.register(3, Packet::new(Priority::Background, Kind::ChildStart), now);
        assert_eq!(s.background_work(), Some(3));
        for _ in 0..4 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
        }
        s.register(0, PUBLISH, now);
        assert!(run(
            &mut s,
            now,
            3,
            Packet::new(Priority::Background, Kind::ChildStart),
            20
        ));
        assert_eq!(s.background_work(), Some(2));
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 0);
    }

    fn earn_one_grant(now: Instant) -> Schedule {
        let mut s = Schedule::default();
        s.register(2, BG, now);
        for _ in 0..12 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        s
    }

    #[test]
    fn stream_open_allows_immediate_arrival_without_inventing_a_foreground() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.published_first_content(2, now);
        s.register(2, BG, now);
        s.register(3, BG, now);
        assert_eq!(s.foregrounds(now), 0);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(2));
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        s.register(0, plan, now);
        assert!(!run(&mut s, now, 0, plan, 0));
        assert!(s.stream_open.is_none());
        assert_eq!(s.balance, 0);
        s.published_first_content(3, now);
        assert!(s.stream_open.is_none());
        s.end(0, Priority::Foreground);
        assert!(!run(&mut s, now, 2, BG, 30));
    }

    #[test]
    fn stream_open_never_delays_cleanup_or_survives_the_owner() {
        let now = Instant::now();
        let mut s = Schedule::default();
        s.register(1, BG, now);
        s.published_first_content(3, now);
        s.end(2, Priority::Background);
        assert_eq!(s.pick(now), None);
        s.end(3, Priority::Background);
        assert_eq!(s.pick(now), Some(1));
        s.published_first_content(2, now);
        let abort = Packet::new(Priority::Background, Kind::Abort);
        s.register(2, abort, now);
        assert!(!run(&mut s, now, 2, abort, 0));
        assert_eq!(s.pick(now), Some(1));
        s.grant(1, BG, now);
        s.published_first_content(3, now);
        assert!(s.stream_open.is_none());
    }

    #[test]
    fn publication_probe_is_exact_and_does_not_reserve_or_spend_credit() {
        let query = Json::new_object([("live_publication_probe", Json::integer(17))]);
        assert!(matches!(publication_probe(&query), Ok(Some(Kind::Publish))));
        let late = Json::new_object([("live_publication_probe", Json::integer(12))]);
        assert!(matches!(
            publication_probe(&late),
            Ok(Some(Kind::LatePublish))
        ));
        assert!(matches!(
            publication_probe(&Json::new_object([("generate", Json::integer(1))])),
            Ok(None)
        ));
        for invalid in [
            Json::new_object([("live_publication_probe", Json::Bool(false))]),
            Json::new_object([("live_publication_probe", Json::integer(8))]),
            Json::new_object([
                ("live_publication_probe", Json::integer(15)),
                ("generate", Json::integer(1)),
            ]),
        ] {
            assert!(publication_probe(&invalid).is_err());
        }
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        assert!(!s.can_publish(0, Priority::Foreground, now + HANDOFF, Kind::Publish));
        assert!(!s.can_publish(1, Priority::Foreground, now, Kind::Publish));
        // The response assertion should not depend on OS scheduling.
        s.handoff[0] = Some(now + Duration::from_secs(60));
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(s),
            changed: Condvar::new(),
            available: &available,
        };
        let expected = |drain| Json::new_object([("drain", Json::Bool(drain))]);
        for _ in 0..2 {
            assert_eq!(
                gate.publication_reply(0, Priority::Foreground, Kind::LatePublish),
                expected(false)
            );
            assert_eq!(
                gate.publication_reply(0, Priority::Foreground, Kind::Publish),
                expected(true)
            );
            assert_eq!(
                gate.publication_reply(0, Priority::Background, Kind::Publish),
                expected(false)
            );
        }
        let mut s = lock(&gate.schedule);
        assert_eq!(s.balance, 240_000_000);
        assert!(s.fresh_fg);
        assert_eq!(s.pick(now), None);
        // A new foreground supersedes the positive probe before admission.
        s.register(1, FG, now);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn publish_spends_one_grant_without_earning_or_authorizing_another() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(3, BG, now);
        s.last_bg_ns[3] = 1_000_000;
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 2, BG, 5));
        assert_eq!(s.balance, 180_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        assert_eq!(s.balance, 180_000_000);
        assert!(!s.fresh_fg);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, UNBUFFERED, now);
        assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
    }

    #[test]
    fn foreground_arriving_during_charged_round_runs_after_pending_publication() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(0, PUBLISH, now);
        assert_eq!(s.pick(now), Some(2));
        let grant = s.grant(2, BG, now);
        assert!(grant.charged);
        s.register(1, Packet::new(Priority::Foreground, Kind::Prefill), now);
        s.complete(2, BG, grant.charged, Duration::from_millis(20), now);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        s.register(0, UNBUFFERED, now);
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn later_child_rounds_never_share_a_gap_with_fresh_verification() {
        let now = Instant::now();
        let mut s = Schedule::default();
        let next_child = Packet::new(Priority::Background, Kind::ChildDecode);
        s.register(1, next_child, now);
        for _ in 0..20 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 20));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, next_child, 20));
        assert_eq!(s.balance, 180_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
    }

    #[test]
    fn a_declined_child_publish_cannot_turn_into_an_unrelated_decode() {
        let now = Instant::now();
        let child = Packet::new(Priority::Background, Kind::ChildDecode);
        let mut s = Schedule {
            fresh_fg: true,
            balance: 360_000_000,
            handoff: [Some(now + HANDOFF), None, None, None],
            ..Schedule::default()
        };
        // 12 x 35 ms for the next child does not fit. Skipping it for a
        // cheaper peer would delay the pending text by two verifications.
        s.last_bg_ns[1] = 35_000_000;
        s.last_bg_ns[2] = 29_000_000;
        s.register(1, child, now);
        s.register(2, BG, now);
        assert!(!s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 30));
        assert_eq!(s.balance, 390_000_000);
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 30));
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 1, child, 35));
        assert_eq!(s.balance, 0);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
        // Keep the next peer's place and spend its credit on a real
        // publication, even if another child is still waiting.
        s.register(1, child, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 30));
        }
        assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
        s.register(0, PUBLISH, now);
        assert!(run(&mut s, now, 2, BG, 29));
        assert_eq!(s.balance, 12_000_000);
        assert!(!run(&mut s, now, 0, PUBLISH, 1));
    }

    #[test]
    fn a_late_mixed_arrival_waits_for_a_publish_even_with_credit() {
        let now = Instant::now();
        for kind in [
            Kind::ChildPlan,
            Kind::SuffixStage(2),
            Kind::ChildStart,
            Kind::ChildDecode,
        ] {
            let mut s = earn_one_grant(now);
            s.register(3, Packet::new(Priority::Background, kind), now);
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
            // A probe may be skipped, for example on a late handoff.
            // A combined overflow and verification packet stays intact.
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 20));
            assert!(s.can_publish(0, Priority::Foreground, now, Kind::Publish));
            s.waiting[3] = None;
            s.end(3, Priority::Background);
            s.register(0, FG, now);
            assert!(run(&mut s, now, 2, BG, 20));
        }
    }

    #[test]
    fn single_token_rounds_can_serve_unrelated_decodes_with_a_child_waiting() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        s.register(3, Packet::new(Priority::Background, Kind::ChildPlan), now);
        for _ in 0..6 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        s.register(0, UNBUFFERED, now);
        assert!(run(&mut s, now, 2, BG, 20));
        assert_eq!(s.balance, 120_000_000);
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn no_pending_tokens_defer_until_one_and_a_half_quanta() {
        let now = Instant::now();
        let mut s = earn_one_grant(now);
        for _ in 0..6 {
            s.register(0, UNBUFFERED, now);
            assert!(!run(&mut s, now, 0, UNBUFFERED, 20));
        }
        assert_eq!(s.balance, 360_000_000);
        s.register(0, UNBUFFERED, now);
        assert!(run(&mut s, now, 2, BG, 20));
        assert_eq!(s.balance, 120_000_000);
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn live_plan_is_a_control_query_and_never_counts_as_an_mtp_packet() {
        let ids = Json::Array(vec![Json::integer(7)]);
        for retain in [false, true] {
            let query = Json::new_object([
                ("live_prefill_plan", ids.clone()),
                ("retain_live_prompt", Json::Bool(retain)),
            ]);
            assert!(matches!(Kind::from_request(&query), Ok(Kind::Plan)));
        }
        let bound = |slot, epoch, generation, cut| {
            Json::new_object([
                ("live_prefill_plan", Json::Array(vec![Json::integer(7); 8])),
                ("retain_live_prompt", Json::Bool(false)),
                (
                    "live_root",
                    Json::new_object([
                        ("slot", Json::integer(slot)),
                        ("epoch", Json::integer(epoch)),
                        ("generation", Json::integer(generation)),
                        ("cut", Json::integer(cut)),
                    ]),
                ),
            ])
        };
        assert!(matches!(
            Kind::from_request(&bound(3, 1, 1, 2)),
            Ok(Kind::Plan)
        ));
        for malformed in [
            bound(4, 1, 1, 2),
            bound(1, 0, 1, 2),
            bound(1, 1, 0, 2),
            bound(1, 1, 1, 0),
            bound(1, 1, 1, 32766),
            Json::new_object([("live_prefill_plan", Json::integer(0))]),
            Json::new_object([("live_prefill_plan", Json::Bool(true))]),
            Json::new_object([("live_prefill_plan", ids.clone())]),
            Json::new_object([
                ("live_prefill_plan", Json::Array(vec![])),
                ("retain_live_prompt", Json::Bool(true)),
            ]),
            Json::new_object([
                ("live_prefill_plan", ids.clone()),
                ("retain_live_prompt", Json::integer(1)),
            ]),
            Json::new_object([
                ("live_prefill_plan", ids),
                ("retain_live_prompt", Json::Bool(false)),
                ("generate", Json::integer(1)),
            ]),
        ] {
            assert!(Kind::from_request(&malformed).is_err());
        }
        let mut stats = Stats::default();
        stats.submitted(Kind::Plan);
        assert!(!stats.may_have_generation());
        assert_eq!(stats.packets, 0);
        assert_eq!(stats.prefill_packets, 0);
        stats.submitted(Kind::Prefill);
        assert!(!stats.may_have_generation());
        stats.submitted(Kind::Plan);
        stats.submitted(Kind::Prefill);
        stats.submitted(Kind::Decode);
        assert!(stats.may_have_generation());
        assert_eq!(stats.prefill_plans, 2);
        assert_eq!(stats.prefill_packets, 2);
        assert_eq!(stats.packets, 3);
        stats.submitted(Kind::Publish);
        assert_eq!(stats.publication_packets, 1);
        assert_eq!(stats.packets, 4);
        let done = Json::new_object([
            ("request_wall_ms", Json::integer(2)),
            ("generation_batch_wall_ms", Json::integer(1)),
            ("generation_batch_gpu_ms", Json::integer(0)),
        ]);
        stats.observe_output(&done);
        stats.finish_output();
        stats.observe_output(&Json::Null);
        stats.finish_output();
        assert_eq!(
            stats.first_output.as_ref().and_then(|p| p.batch),
            Some([2_000_000, 1_000_000, 0])
        );
        assert_eq!(stats.timed_outputs, 1);
        assert_eq!(stats.native_output_ns, 2_000_000);
        assert_eq!(stats.round_wall_ns, 1_000_000);
        assert_eq!(stats.round_gpu_ns, 0);
    }

    #[test]
    fn charged_snapshot_is_local_to_the_first_charged_packet() {
        let output = |ms| {
            Json::new_object([
                ("request_wall_ms", Json::integer(ms)),
                ("generation_batch_wall_ms", Json::integer(3)),
                ("generation_batch_gpu_ms", Json::integer(2)),
            ])
        };
        let round = |ms| {
            Json::new_object([
                ("event", Json::from("mtp_round")),
                ("round_wall_ms", Json::integer(ms)),
                ("draft_wall_ms", Json::integer(1)),
                ("draft_gpu_ms", Json::integer(1)),
                ("verification_wall_ms", Json::integer(2)),
                ("verification_gpu_ms", Json::integer(1)),
                ("recovery_wall_ms", Json::integer(0)),
                ("recovery_gpu_ms", Json::integer(0)),
            ])
        };
        let mut stats = Stats {
            wait_ns: 900,
            output_command_ns: 800,
            ..Stats::default()
        };
        stats.submitted(Kind::Decode);
        stats.observe_output(&output(4));
        stats.observe_mtp_round(&round(4));
        stats.finish_output();
        assert!(stats.first_charged.is_none());
        stats.submitted(Kind::Decode);
        stats.charged_command(70, 60);
        stats.observe_output(&output(5));
        stats.observe_mtp_round(&round(5));
        stats.finish_output();
        for charged in [false, true] {
            stats.submitted(Kind::Decode);
            if charged {
                stats.charged_command(90, 80);
            }
            stats.observe_output(&output(6));
            stats.observe_mtp_round(&round(6));
            stats.finish_output();
        }
        let Some(first) = stats.first_charged else {
            panic!("missing first charged packet")
        };
        assert_eq!((first.timing.wait_ns, first.timing.command_ns), (70, 60));
        assert_eq!(first.timing.batch, Some([5_000_000, 3_000_000, 2_000_000]));
        assert_eq!(
            first.timing.mtp,
            Some([5_000_000, 1_000_000, 1_000_000, 2_000_000, 1_000_000, 0, 0])
        );
        assert_eq!(
            stats.first_output.and_then(|p| p.batch),
            Some([4_000_000, 3_000_000, 2_000_000])
        );
        assert_eq!(stats.background_quanta, 2);
        assert_eq!((stats.timed_outputs, stats.timed_mtp_rounds), (4, 4));
        assert_eq!(
            (stats.native_output_ns, stats.mtp_round_wall_ns),
            (21_000_000, 21_000_000)
        );
    }

    #[test]
    fn first_charge_never_borrows_missing_timings() -> Result<(), tokspur_json::JsonError> {
        use tokspur_json::parse_json;
        let partial = parse_json(br#"{"event":"mtp_round","round_wall_ms":5}"#)?;
        let valid = parse_json(
            br#"{"event":"mtp_round","round_wall_ms":5,
            "draft_wall_ms":1,"draft_gpu_ms":1,"verification_wall_ms":2,
            "verification_gpu_ms":2,"recovery_wall_ms":0,"recovery_gpu_ms":0}"#,
        )?;
        for events in [
            vec![],
            vec![&partial],
            vec![&partial, &valid],
            vec![&valid, &partial],
        ] {
            let mut stats = Stats::default();
            stats.submitted(Kind::Decode);
            stats.charged_command(7, 6);
            stats.observe_output(&parse_json(
                br#"{"request_wall_ms":6,"generation_batch_wall_ms":5}"#,
            )?);
            for event in events {
                stats.observe_mtp_round(event);
            }
            stats.finish_output();
            stats.submitted(Kind::Decode);
            stats.observe_output(&parse_json(br#"{"request_wall_ms":6,"generation_batch_wall_ms":5,"generation_batch_gpu_ms":4}"#)?);
            stats.observe_mtp_round(&valid);
            stats.finish_output();
            let Some(first) = stats.first_charged else {
                panic!("missing first charged packet")
            };
            assert_eq!(first.timing.batch, None);
            assert_eq!(first.timing.mtp, None);
            assert_eq!(stats.timed_outputs, 1);
        }
        Ok(())
    }

    #[test]
    fn mtp_timings_require_complete_rounds_and_preserve_packet_totals()
    -> Result<(), tokspur_json::JsonError> {
        use tokspur_json::parse_json;

        let mut stats = Stats::default();
        let event = parse_json(
            br#"{
            "event":"mtp_round",
            "round_wall_ms":7.5,
            "draft_wall_ms":1.25,
            "draft_gpu_ms":0.0000016,
            "verification_wall_ms":4,
            "verification_gpu_ms":3.75,
            "recovery_wall_ms":0.375,
            "recovery_gpu_ms":0
        }"#,
        )?;
        stats.observe_mtp_round(&event);
        stats.finish_output();
        // Remove or corrupt each timing independently. No partial total
        // should be added, even when only the last field is unavailable.
        for i in 0..event.object()?.len() {
            let mut missing = event.object()?.clone();
            missing.remove(i);
            stats.observe_mtp_round(&Json::Object(missing));
            for invalid in [
                Json::Null,
                Json::from("token"),
                parse_json(b"-1")?,
                parse_json(b"1e20")?,
            ] {
                let mut fields = event.object()?.clone();
                fields[i].1 = invalid;
                stats.observe_mtp_round(&Json::Object(fields));
            }
        }
        stats.observe_mtp_round(&Json::Null);
        stats.observe_mtp_round(&Json::new_object([
            ("event", Json::from("mtp_bypass")),
            ("round_wall_ms", Json::integer(4)),
        ]));
        stats.observe_mtp_round(&event);
        stats.finish_output();
        let Some(first) = &stats.first_output else {
            panic!("missing first output")
        };
        assert_eq!(
            first.mtp,
            Some([7_500_000, 1_250_000, 2, 4_000_000, 3_750_000, 375_000, 0])
        );
        assert_eq!(first.batch, None);
        assert_eq!(first.json().find("batch")?, Some(&Json::Null));
        assert_eq!(stats.timed_mtp_rounds, 2);
        assert_eq!(stats.mtp_round_wall_ns, 15_000_000);
        assert_eq!(stats.mtp_draft_wall_ns, 2_500_000);
        assert_eq!(stats.mtp_draft_gpu_ns, 4);
        assert_eq!(stats.mtp_verification_wall_ns, 8_000_000);
        assert_eq!(stats.mtp_verification_gpu_ns, 7_500_000);
        assert_eq!(stats.mtp_recovery_wall_ns, 750_000);
        assert_eq!(stats.mtp_recovery_gpu_ns, 0);
        assert_eq!(stats.timed_outputs, 0);
        assert_eq!(stats.round_wall_ns, 0);
        assert_eq!(stats.round_gpu_ns, 0);
        Ok(())
    }

    #[test]
    fn foreground_plans_and_prefills_rotate_ahead_of_background_queries() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let plan = Packet::new(Priority::Foreground, Kind::Plan);
        let scan = Packet::new(Priority::Foreground, Kind::Prefill);
        let bg = Packet::new(Priority::Background, Kind::Plan);
        assert_eq!(plan.kind, Kind::Prefill);
        assert_eq!(bg.kind, Kind::Prefill);
        s.register(3, bg, now);
        s.register(0, plan, now);
        s.register(1, plan, now);
        for slot in [0, 1] {
            assert!(!run(&mut s, now, slot, plan, 1));
            s.register(slot, scan, now);
        }
        for slot in [0, 1] {
            assert!(!run(&mut s, now, slot, scan, 35));
        }
        assert_eq!(s.balance, 0);
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
    }

    #[test]
    fn peer_prefill_wait_counts_only_command_overlap_and_resets_per_grant() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let at = |ms| now + Duration::from_millis(ms);
        let scan = Packet::new(Priority::Background, Kind::Prefill);
        s.register(3, scan, now);
        assert!(!s.grant(3, scan, now).charged);
        // Arrivals during selection, during scan and after the reply.
        s.register(0, FG, at(2));
        s.register(1, FG, at(10));
        s.register(2, FG, at(27));
        s.account_prefill(at(5), at(25));
        s.complete(3, scan, false, Duration::from_millis(28), at(28));
        for (slot, expected) in [(0, 20_000_000), (1, 15_000_000), (2, 0)] {
            assert_eq!(s.pick(at(30)), Some(slot));
            assert_eq!(s.grant(slot, FG, at(30)).peer_prefill_wait_ns, expected);
            s.complete(slot, FG, false, Duration::ZERO, at(30));
        }
        s.register(0, FG, at(31));
        assert_eq!(s.grant(0, FG, at(32)).peer_prefill_wait_ns, 0);
    }

    #[test]
    fn three_background_slots_rotate_without_foreground_and_yield_to_an_arrival() {
        let mut s = Schedule::default();
        let now = Instant::now();
        for slot in 1..LIVE_SLOTS {
            s.register(slot, BG, now);
        }
        for slot in [1, 2, 3, 1] {
            assert!(!run(&mut s, now, slot, BG, 63));
            s.register(slot, BG, now);
        }
        s.register(0, FG, now);
        assert!(!run(&mut s, now, 0, FG, 63));
        assert_eq!(s.pick(now), None);
        // A blocked HTTP sink cannot stall other lanes indefinitely.
        assert_eq!(s.pick(now + HANDOFF), Some(2));
        s.end(0, Priority::Foreground);
        assert_eq!(s.pick(now), Some(2));
        assert_eq!(s.balance, 0);
    }

    #[test]
    fn budget_uses_measured_quanta_and_recharges_overspend_before_next_grant() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(2, BG, now);
        s.register(3, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            assert!(!run(&mut s, now, 0, FG, 50));
        }
        // A full budget never authorizes work during an HTTP handoff.
        assert_eq!(s.pick(now), None);
        s.register(0, FG, now);
        assert!(run(&mut s, now, 2, BG, 75));
        assert_eq!(s.balance, -300_000_000);
        s.register(2, BG, now);
        // The first grant to slot 3 costs the foreground estimate, even
        // though slot 2 ran long. Both its price and the debt must fit.
        for _ in 0..18 {
            assert!(!run(&mut s, now, 0, FG, 50));
            s.register(0, FG, now);
        }
        assert!(run(&mut s, now, 3, BG, 5));
        s.register(3, BG, now);
        assert_eq!(s.balance, 540_000_000);
        // Keep rotation fair even when one peer is much cheaper.
        for _ in 0..8 {
            assert!(!run(&mut s, now, 0, FG, 50));
            s.register(0, FG, now);
        }
        assert_eq!(s.pick(now), Some(2));
    }

    #[test]
    fn no_credit_before_demand_and_no_stale_estimate_on_slot_reuse() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(3, BG, now);
        assert!(!run(&mut s, now, 3, BG, 500));
        s.end(3, Priority::Background);
        assert_eq!(s.last_bg_ns[3], 0);
        for _ in 0..30 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        assert_eq!(s.balance, 0);
        s.register(3, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        s.register(0, FG, now);
        assert!(run(&mut s, now, 3, BG, 2));
        s.register(3, BG, now);
        // The cheap quantum gets another turn after fresh foreground work,
        // never a burst of consecutive turns.
        assert_eq!(s.pick(now), Some(0));
        run(&mut s, now, 0, FG, 20);
        assert_eq!(s.pick(now), None);
        s.register(0, FG, now);
        assert_eq!(s.pick(now), Some(3));
    }

    #[test]
    fn protect_remaining_compute_even_when_unpublished_ids_extend_the_reply() {
        let kind = |remaining| {
            Kind::from_request(&Json::new_object([
                ("generate", Json::integer(5)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("pending", Json::integer(4)),
                        ("remaining", Json::integer(remaining + 4)),
                        ("remaining_compute", Json::integer(remaining)),
                    ]),
                ),
            ]))
        };
        assert!(matches!(kind(8), Ok(Kind::Tail)));
        assert!(matches!(kind(9), Ok(Kind::LateDecode)));
        assert!(matches!(kind(16), Ok(Kind::LateDecode)));
        assert!(matches!(kind(17), Ok(Kind::Decode)));
        let mut s = Schedule::default();
        let now = Instant::now();
        let tail = Packet::new(Priority::Foreground, Kind::Tail);
        let short_bg = Packet::new(Priority::Background, Kind::Tail);
        s.register(3, short_bg, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 20);
        }
        assert!(s.fresh_fg);
        assert_eq!(s.pick(now), None);
        s.register(0, tail, now);
        assert!(!run(&mut s, now, 0, tail, 40));
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
        s.end(0, Priority::Foreground);
        assert!(!run(&mut s, now, 3, short_bg, 40));
    }

    #[test]
    fn overlapping_foregrounds_rotate_and_pause_background_even_with_credit() {
        let mut s = Schedule::default();
        let now = Instant::now();
        s.register(2, BG, now);
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 100);
        }
        assert_eq!(s.balance, 1_200_000_000);
        s.register(0, FG, now);
        s.register(1, FG, now);
        for slot in [1, 0, 1, 0] {
            run(&mut s, now, slot, FG, 100);
            s.register(slot, FG, now);
        }
        let abort = Packet {
            kind: Kind::Abort,
            ..BG
        };
        s.register(3, abort, now);
        assert!(!run(&mut s, now, 3, abort, 1));
        assert_eq!(s.pick(now), Some(1));
    }

    #[test]
    fn prefill_and_overflow_drain_cannot_earn_or_spend_decode_time() {
        let mut s = Schedule::default();
        let now = Instant::now();
        let prefill = Packet {
            kind: Kind::Prefill,
            ..BG
        };
        s.register(3, prefill, now);
        for kind in [Kind::Prefill, Kind::Drain] {
            let packet = Packet { kind, ..FG };
            s.register(0, packet, now);
            run(&mut s, now, 0, packet, 1000);
            assert_eq!(s.balance, 0);
        }
        for _ in 0..12 {
            s.register(0, FG, now);
            run(&mut s, now, 0, FG, 1);
        }
        assert_eq!(s.pick(now), None);
        assert_eq!(s.pick(now + HANDOFF), Some(3));
        s.register(2, BG, now);
        assert_eq!(s.balance, 0);
        assert_eq!(s.pick(now), None);
        s.register(
            0,
            Packet {
                kind: Kind::Prefill,
                ..FG
            },
            now,
        );
        assert_eq!(s.pick(now), Some(0));
    }

    #[test]
    fn cancellation_expiry_and_failed_epoch_remove_waiters() {
        let available = AtomicBool::new(true);
        let gate = Gate {
            schedule: Mutex::new(Schedule::default()),
            changed: Condvar::new(),
            available: &available,
        };
        let now = Instant::now();
        let later = now + Duration::from_secs(2);
        assert!(matches!(
            gate.acquire(0, FG, now, &|| false),
            Err(WorkerError::Cancelled(_))
        ));
        assert!(matches!(
            gate.acquire(0, FG, later, &|| true),
            Err(WorkerError::Cancelled(_))
        ));
        assert!(matches!(
            gate.acquire(1, BG, later, &|| false),
            Ok(Grant { charged: false, .. })
        ));
        std::thread::scope(|scope| {
            let (registered, ready) = std::sync::mpsc::sync_channel(1);
            let gate = &gate;
            scope.spawn(move || {
                let poll = || {
                    if registered.try_send(()).is_err() {
                        // The first probe already signalled the waiter.
                    }
                    false
                };
                assert!(matches!(
                    gate.acquire(0, FG, later, &poll),
                    Err(WorkerError::Refused(_))
                ));
            });
            assert!(ready.recv_timeout(Duration::from_secs(1)).is_ok());
            gate.fail();
        });
        assert!(lock(&gate.schedule).waiting.iter().all(Option::is_none));
        assert!(matches!(
            gate.acquire(2, BG, later, &|| false),
            Err(WorkerError::Refused(_))
        ));
    }

    // The real owned-worker transport negotiates V2 and switches to slot 1.
    // Its next packet either receives the native refusal or loses the pipe.
    fn failing_worker(pressure: bool) -> OwnedWorker {
        use super::super::WorkerOptions;
        use std::os::unix::fs::PermissionsExt;
        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                drop(std::fs::remove_dir_all(&self.0));
            }
        }
        let mut nonce = [0; 16];
        tokspur_sys::random_bytes(&mut nonce);
        let path = std::env::temp_dir().join(tokspur_text::sha256::hex(&nonce));
        std::fs::create_dir(&path).unwrap();
        let dir = Fixture(path);
        let file = |name: &str| {
            let path = dir.0.join(name);
            std::fs::write(&path, b"fixture").unwrap();
            path
        };
        let executable = dir.0.join("tokspur-native");
        let mut script = String::from(
            r#"#!/bin/sh
set -e
echo '{"event":"ready","context_length":32768,"maximum_generated_tokens":4096,"stack_execution":"direct","mapped_weight_region_limit_bytes":0,"live_prompt_points":true,"live_gpu_lanes_v1":true,"live_prefill_plan_v2":true,"live_prompt_forks_v1":true,"parked_lane_budget_bytes":4294967296,"native_drafter":"dflash2","native_mtp_depth":7,"native_mtp_draft_attention":"split16","native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":512,"native_prefill_dense":"f32","native_prefill_grouped":"f32","native_mtp_priming_batch_capacity":512,"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v2","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false,"committed":0,"emitted":0,"overflow":0,"remaining_compute":0,"total_budget":0,"continuation_allowed":false,"stop_queued":false,"stop_drained":false,"stage_a_controller":false},"native_prefill_output_policy":"final-input-v1","native_mtp_head_calls":0,"native_mtp_prime_calls":0,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}'
for slot in 0 1; do
    read -r line
    echo '{"event":"live_switch","slot":'"$slot"',"restored":false,"position":0,"gpu_lanes":4,"target_bytes":1024,"draft_bytes":128,"copied_state_bytes":0,"drain_ns":11,"bind_ns":29}'
done
read -r line
"#,
        );
        if pressure {
            script.push_str(
                r#"echo '{"event":"error","code":"host_memory_pressure","fatal":false,"automatic_retry_safe":false,"continuation_allowed":false,"logits_available":false,"status":"error","finish_reason":"error","committed_prefix":0}'
read -r line
"#,
            );
        }
        std::fs::write(&executable, script).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let mut worker = OwnedWorker::new(WorkerOptions {
            executable,
            policy: file("policy.json"),
            library: file("tokspur.metallib"),
            shards: vec![file("s0.gguf"), file("s1.gguf"), file("s2.gguf")],
            dflash2_dir: dir.0.clone(),
            qwen4: true,
            scalar_channel: true,
            context_length: 32_768,
            live_prompt_marker: Some(17),
            mtp_depth: Some(7),
            mtp_request_carry: true,
            prefill_input512: true,
            prefill_final_logits: true,
            known_token_capacity: Some(512),
            parked_lanes_mib: 4096,
            startup_timeout: Duration::from_secs(5),
            ..WorkerOptions::default()
        })
        .unwrap();
        worker
            .prepare_live_lanes(LIVE_SLOTS, Instant::now() + Duration::from_secs(5))
            .unwrap();
        worker
    }

    #[test]
    fn failed_live_worker_revokes_pins_children_and_waiters_before_slot_reuse() {
        for pressure in [true, false] {
            let mut worker = failing_worker(pressure);
            let now = Instant::now();
            let mut roots = forks::Registry::new();
            let mut queue = AgentQueue::new(LIVE_SLOTS);
            let old = roots.reserve(0, now).unwrap();
            let ids = Arc::<[u32]>::from([7, 8, 9]);
            let prompt = Arc::downgrade(&ids);
            roots.ready(old.root, ids).unwrap();
            roots.finish_parent(old.root, true, now);
            queue.pin_completed(0);
            let handle = old.handle.as_str();
            for _ in 0..2 {
                let child = roots.fork(handle, None, now).unwrap();
                queue.admit_with_priority(Priority::Background, Some(child));
            }
            let active = queue.take_live(3).unwrap().unwrap();
            let point = active.point().to_owned();
            queue.admit(None);
            assert!(queue.take_live(1).unwrap().is_none());
            assert!(queue.is_full() && roots.admitted(&active));
            let available = AtomicBool::new(true);
            let pool = Pool {
                drain_timeout: worker.options().drain_timeout,
                bank_bytes: worker.live_bank_bytes(),
                worker: Mutex::new(&mut worker),
                gate: Gate {
                    schedule: Mutex::new(Schedule::default()),
                    changed: Condvar::new(),
                    available: &available,
                },
            };
            let mut stats = Stats::default();
            let mut lane = Lane {
                pool: &pool,
                slot: 1,
                priority: Priority::Foreground,
                stats: &mut stats,
                owner: None,
            };
            let deadline = now + Duration::from_secs(5);
            let result = std::thread::scope(|scope| {
                lane.execute(Kind::Plan, deadline, &|| false, |worker| {
                    let (registered, ready) = std::sync::mpsc::sync_channel(1);
                    let gate = &pool.gate;
                    scope.spawn(move || {
                        let signal = std::sync::Once::new();
                        let probe = || {
                            signal.call_once(|| registered.send(()).unwrap());
                            false
                        };
                        assert!(matches!(
                            gate.acquire(3, BG, deadline, &probe),
                            Err(WorkerError::Refused(_))
                        ));
                    });
                    ready.recv_timeout(Duration::from_secs(3)).unwrap();
                    let query = Json::new_object([
                        ("live_prefill_plan", Json::Array(vec![Json::integer(1)])),
                        ("retain_live_prompt", Json::Bool(false)),
                    ]);
                    worker.plan_live_prefill(&query, deadline)
                })
            });
            if pressure {
                assert!(matches!(result, Err(WorkerError::HostMemoryPressure)));
            } else {
                assert!(matches!(result, Err(WorkerError::CommandInvalidated(_))));
            }
            assert!(!available.load(Ordering::SeqCst));
            assert!(!lock(&pool.worker).alive());
            let schedule = lock(&pool.gate.schedule);
            assert!(!schedule.busy && schedule.waiting.iter().all(Option::is_none));
            drop(schedule);
            queue.finish_live(1);
            retire_worker(&mut queue, &mut roots);
            let mut jobs = queue.failed_live_jobs();
            assert_eq!(jobs.len(), 1);
            let pending = jobs.pop().unwrap().unwrap();
            assert!(!roots.admitted(&active) && !roots.admitted(&pending));
            assert!(!queue.is_idle() && !roots.pinned(0));
            queue.finish_live(3);
            assert!(queue.is_idle());
            let new = roots.reserve(0, now).unwrap();
            assert_ne!(old.root.epoch, new.root.epoch);
            roots.ready(new.root, Arc::from([7, 8, 9])).unwrap();
            let current = roots.fork(new.handle.as_str(), None, now).unwrap();
            assert_eq!(
                roots.candidate(handle, None, now),
                Err(forks::Error::NotFound)
            );
            assert_eq!(
                roots.candidate(new.handle.as_str(), Some(&point), now),
                Err(forks::Error::Conflict)
            );
            roots.finish_child(active, now);
            roots.finish_child(pending, now);
            roots.finish_parent(old.root, false, now);
            assert!(!roots.released(old.root) && roots.admitted(&current));
            assert!(prompt.upgrade().is_none());
            roots.finish_child(current, now);
        }
    }

    #[test]
    fn v2_packets_distinguish_compute_cleanup_and_pure_publication() {
        let request = |n, pending, remaining, abort| {
            Json::new_object([
                ("generate", Json::integer(n)),
                (
                    "mtp_generation",
                    Json::new_object([
                        ("pending", Json::integer(pending)),
                        ("remaining_compute", Json::integer(remaining)),
                        ("abort", Json::Bool(abort)),
                    ]),
                ),
            ])
        };
        assert!(matches!(
            Kind::from_request(&request(0, 0, 32, true)),
            Ok(Kind::Abort)
        ));
        assert!(matches!(
            Kind::from_request(&request(0, 0, 32, false)),
            Ok(Kind::Prefill)
        ));
        assert!(matches!(
            Kind::from_request(&request(2, 3, 32, false)),
            Ok(Kind::Drain)
        ));
        for remaining in [0, 8] {
            assert!(matches!(
                Kind::from_request(&request(3, 3, remaining, false)),
                Ok(Kind::Drain)
            ));
        }
        for remaining in [9, 16] {
            assert!(matches!(
                Kind::from_request(&request(3, 3, remaining, false)),
                Ok(Kind::LatePublish)
            ));
        }
        assert_eq!(
            Packet::new(Priority::Background, Kind::LatePublish).kind,
            Kind::Drain
        );
        assert_eq!(
            Packet::new(Priority::Background, Kind::LateDecode).kind,
            Kind::Decode
        );
        assert!(matches!(
            Kind::from_request(&request(3, 3, 17, false)),
            Ok(Kind::Publish)
        ));
        assert_eq!(
            Packet::new(Priority::Background, Kind::Publish).kind,
            Kind::Drain
        );
        assert!(matches!(
            Kind::from_request(&request(4, 3, 32, false)),
            Ok(Kind::Decode)
        ));
        assert!(matches!(
            Kind::from_request(&request(1, 0, 32, false)),
            Ok(Kind::UnbufferedDecode)
        ));
        assert_eq!(
            Packet::new(Priority::Background, Kind::UnbufferedDecode).kind,
            Kind::Decode
        );
    }
}
