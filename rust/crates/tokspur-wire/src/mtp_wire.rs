//! Native MTP carrier wire protocol and reply admission, ported from `native/src/mtp_wire.cpp`.
//!
//! Provides validation and state tracking for multi-turn prefix caching,
//! sampled positive-temperature generation, and mid-stream cancellation.

use std::fmt;

use tokspur_json::{Json, JsonError, Kind, from_chars_f64};

/// The error type raised by MTP wire admission.
#[derive(Clone, PartialEq, Eq)]
pub enum MtpWireError {
    MissingField(String),
    Refused(&'static str),
    Json(JsonError),
    WorkerError(String),
}

impl fmt::Debug for MtpWireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingField(name) => formatter
                .debug_struct("MissingField")
                .field("name_bytes", &name.len())
                .finish(),
            Self::Refused(reason) => formatter.debug_tuple("Refused").field(reason).finish(),
            Self::Json(error) => formatter.debug_tuple("Json").field(error).finish(),
            Self::WorkerError(msg) => formatter
                .debug_struct("WorkerError")
                .field("message_bytes", &msg.len())
                .finish(),
        }
    }
}

impl fmt::Display for MtpWireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingField(name) => write!(formatter, "missing MTP wire field: {name}"),
            Self::Refused(reason) => formatter.write_str(reason),
            Self::Json(error) => error.fmt(formatter),
            Self::WorkerError(msg) => formatter.write_str(msg),
        }
    }
}

impl std::error::Error for MtpWireError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::MissingField(_) | Self::Refused(_) | Self::WorkerError(_) => None,
        }
    }
}

impl From<JsonError> for MtpWireError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

pub type Result<T> = std::result::Result<T, MtpWireError>;

fn need(ok: bool, message: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(MtpWireError::Refused(message))
    }
}

fn get<'a>(v: &'a Json, k: &str) -> Result<&'a Json> {
    v.find(k)?
        .ok_or_else(|| MtpWireError::MissingField(k.to_owned()))
}

fn integer(v: &Json, k: &str) -> Result<u64> {
    Ok(get(v, k)?.unsigned_integer()?)
}

fn real_value(value: &Json) -> Result<f64> {
    let lexeme = value.number_lexeme()?;
    from_chars_f64(lexeme)
        .filter(|n| n.is_finite())
        .ok_or(MtpWireError::Refused("nonfinite MTP wire number"))
}

fn real(v: &Json, k: &str) -> Result<f64> {
    real_value(get(v, k)?)
}

fn keys(value: &Json, allowed: &[&str]) -> Result<()> {
    for (name, _) in value.object()? {
        need(
            allowed
                .iter()
                .any(|candidate| candidate.as_bytes() == name.as_slice()),
            "unknown MTP event/command field",
        )?;
    }
    Ok(())
}

fn delta(previous: &Json, done: &Json, name: &str, expected: u64, resync: bool) -> Result<()> {
    let before = integer(previous, name)?;
    let after = integer(done, name)?;
    need(
        after >= before
            && (if resync {
                after - before >= expected
            } else {
                after - before == expected
            }),
        "MTP lifetime counter differs",
    )
}

pub const DEFAULT_CONTROLLER_POLICY_DIGEST: [u8; 32] = [
    0xa9, 0x72, 0x87, 0x4d, 0x5a, 0xdb, 0x82, 0xb0, 0x2e, 0xea, 0x0d, 0x7d, 0xa5, 0xd5, 0x24, 0x2a,
    0x86, 0xe4, 0xaa, 0xa3, 0xff, 0x16, 0x6d, 0xc3, 0xab, 0x58, 0x19, 0xdb, 0x7f, 0x2c, 0xbf, 0x5a,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasuredObservation {
    pub generation: u64,
    pub actions: u64,
    pub last_decode_ms: f64,
    pub acceptance: [f64; 7],
    pub cost_multiplier: f64,
    pub rate: f64,
    pub history_size: u32,
    pub since_deep_probe: u32,
    pub converged: bool,
    pub calibrated: bool,
}

impl MeasuredObservation {
    pub fn parse(v: &Json) -> Result<Self> {
        keys(
            v,
            &[
                "generation",
                "actions",
                "last_decode_ms",
                "acceptance",
                "cost_multiplier",
                "rate",
                "history_size",
                "since_deep_probe",
                "converged",
                "calibrated",
            ],
        )?;
        let mut acceptance = [0.0; 7];
        let a = get(v, "acceptance")?.array()?;
        need(a.len() == 7, "invalid measured acceptance shape")?;
        for (out, value) in acceptance.iter_mut().zip(a) {
            *out = real_value(value)?;
            need(
                (0.0..=1.0).contains(out),
                "invalid measured acceptance estimate",
            )?;
        }
        let generation = integer(v, "generation")?;
        let actions = integer(v, "actions")?;
        let last_decode_ms = real(v, "last_decode_ms")?;
        need(
            actions <= 32768
                && last_decode_ms >= 0.0
                && ((actions == 0) == (last_decode_ms == 0.0)),
            "incoherent measured action observation",
        )?;
        let cost_multiplier = real(v, "cost_multiplier")?;
        let rate = real(v, "rate")?;
        let history_size = integer(v, "history_size")?;
        let since_deep_probe = integer(v, "since_deep_probe")?;
        need(
            generation != 0
                && cost_multiplier > 0.0
                && rate >= 0.0
                && (1..=32).contains(&history_size)
                && since_deep_probe <= 16,
            "measured observation bounds exceeded",
        )?;
        Ok(Self {
            generation,
            actions,
            last_decode_ms,
            acceptance,
            cost_multiplier,
            rate,
            history_size: history_size as u32,
            since_deep_probe: since_deep_probe as u32,
            converged: get(v, "converged")?.boolean()?,
            calibrated: get(v, "calibrated")?.boolean()?,
        })
    }

    pub fn json(&self) -> Result<Json> {
        let number = |v| -> Result<Json> {
            let text = tokspur_json::to_chars_shortest(v)
                .ok_or(MtpWireError::Refused("invalid measured number"))?;
            Ok(tokspur_json::parse_json(text.as_bytes())?)
        };
        let acceptance: Result<Vec<Json>> = self.acceptance.iter().map(|&v| number(v)).collect();
        Ok(Json::new_object([
            ("generation", Json::integer(self.generation)),
            ("actions", Json::integer(self.actions)),
            ("last_decode_ms", number(self.last_decode_ms)?),
            ("acceptance", Json::Array(acceptance?)),
            ("cost_multiplier", number(self.cost_multiplier)?),
            ("rate", number(self.rate)?),
            ("history_size", Json::integer(u64::from(self.history_size))),
            (
                "since_deep_probe",
                Json::integer(u64::from(self.since_deep_probe)),
            ),
            ("converged", Json::Bool(self.converged)),
            ("calibrated", Json::Bool(self.calibrated)),
        ]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageAControllerState {
    pub ewma_alpha1: f64,
    pub current_mode: u8,
    pub consecutive_ordinary_steps: u8,
    pub controller_policy_digest: [u8; 32],
    pub measured: Option<MeasuredObservation>,
}

impl Default for StageAControllerState {
    fn default() -> Self {
        Self {
            ewma_alpha1: 0.45,
            current_mode: 0,
            consecutive_ordinary_steps: 0,
            controller_policy_digest: DEFAULT_CONTROLLER_POLICY_DIGEST,
            measured: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MtpGenerationCommand {
    pub id: u64,
    pub remaining: u32,
    pub begin: bool,
    pub abort: bool,
    pub committed: u32,
    pub emitted: u32,
    pub pending: u32,
    pub remaining_compute: u32,
    pub total_budget: u32,
    pub stage_a_controller: Option<StageAControllerState>,
    pub v2: bool,
}

pub fn mtp_generation_command(value: &Json) -> Result<MtpGenerationCommand> {
    need(
        value.kind() == Kind::Object,
        "MTP generation command must be an object",
    )?;
    let mut out = MtpGenerationCommand::default();
    let id_field = get(value, "id")?;
    let id = id_field.unsigned_integer()?;
    need(id != 0, "MTP generation requires a nonzero ID")?;
    out.id = id;
    if let Some(abort_val) = value.find("abort")? {
        need(
            abort_val.boolean()? && value.object()?.len() == 2,
            "invalid MTP generation abort",
        )?;
        out.abort = true;
    } else {
        let begin_val = get(value, "begin")?;
        let remaining_val = get(value, "remaining")?;
        out.begin = begin_val.boolean()?;
        let n = remaining_val.unsigned_integer()?;
        need(
            (1..=32768).contains(&n),
            "MTP generation output budget outside 1..32768",
        )?;
        out.remaining = n as u32;
        out.total_budget = out.remaining;
        out.remaining_compute = out.remaining;
        if value.object()?.len() == 3 {
            // v1 packet
        } else {
            let committed = get(value, "committed")?.unsigned_integer()?;
            let emitted = get(value, "emitted")?.unsigned_integer()?;
            let pending = get(value, "pending")?.unsigned_integer()?;
            keys(
                value,
                &[
                    "id",
                    "begin",
                    "remaining",
                    "committed",
                    "emitted",
                    "pending",
                    "remaining_compute",
                    "total_budget",
                    "stage_a_controller",
                ],
            )?;
            out.v2 = true;
            need(
                committed <= 131_072 && emitted <= 131_072 && pending <= 131_072,
                "MTP generation v2 counter bound exceeded",
            )?;
            out.committed = committed as u32;
            out.emitted = emitted as u32;
            out.pending = pending as u32;
            if let Some(rc) = value.find("remaining_compute")? {
                let rc_val = rc.unsigned_integer()?;
                need(
                    rc_val <= 131_072,
                    "MTP generation remaining_compute bound exceeded",
                )?;
                out.remaining_compute = rc_val as u32;
            }
            if let Some(tb) = value.find("total_budget")? {
                let tb_val = tb.unsigned_integer()?;
                need(
                    tb_val <= 131_072,
                    "MTP generation total_budget bound exceeded",
                )?;
                out.total_budget = tb_val as u32;
            }
            if let Some(sc) = value.find("stage_a_controller")? {
                need(
                    sc.kind() == Kind::Object,
                    "stage_a_controller must be an object",
                )?;
                let mut ctrl = StageAControllerState::default();
                if let Some(ea) = sc.find("ewma_alpha1")? {
                    ctrl.ewma_alpha1 = real_value(ea)?;
                }
                if let Some(cm) = sc.find("current_mode")? {
                    let mode = cm.unsigned_integer()?;
                    need(mode <= 255, "controller current_mode outside byte range")?;
                    ctrl.current_mode = mode as u8;
                }
                if let Some(co) = sc.find("consecutive_ordinary_steps")? {
                    let steps = co.unsigned_integer()?;
                    need(
                        steps <= 255,
                        "controller consecutive_ordinary_steps outside byte range",
                    )?;
                    ctrl.consecutive_ordinary_steps = steps as u8;
                }
                if let Some(cpd) = sc.find("controller_policy_digest")? {
                    need(
                        cpd.kind() == Kind::Array,
                        "controller_policy_digest must be an array",
                    )?;
                    let arr = cpd.array()?;
                    need(
                        arr.len() == 32,
                        "controller_policy_digest must be 32 elements",
                    )?;
                    for (i, elem) in arr.iter().enumerate() {
                        let byte = elem.unsigned_integer()?;
                        need(byte <= 255, "controller policy digest byte outside range")?;
                        ctrl.controller_policy_digest[i] = byte as u8;
                    }
                }
                if let Some(m) = sc.find("measured")? {
                    ctrl.measured = Some(MeasuredObservation::parse(m)?);
                }
                out.stage_a_controller = Some(ctrl);
            }
        }
    }
    Ok(out)
}

pub fn mtp_draft_attention(value: &Json) -> Result<&'static str> {
    let field = value.find("native_mtp_draft_attention")?;
    match field {
        Some(f) => {
            let s = f.string()?;
            match s {
                b"serial" => Ok("serial"),
                b"tiled128" => Ok("tiled128"),
                b"tiled256" => Ok("tiled256"),
                b"split16" => Ok("split16"),
                _ => Err(MtpWireError::Refused("unknown MTP draft-attention mode")),
            }
        }
        None => Ok("serial"),
    }
}

pub fn mtp_depth(value: &Json) -> Result<u32> {
    let depth = integer(value, "native_mtp_depth")?;
    need(
        depth == 1 || depth == 2 || depth == 3 || depth == 7,
        "unsupported native MTP depth",
    )?;
    Ok(depth as u32)
}

pub fn mtp_output_packet(value: &Json) -> Result<u32> {
    let cap = value.find("native_mtp_output_packet")?;
    let schema = value.find("native_mtp_output_packet_schema")?;
    match (cap, schema) {
        (Some(c), Some(s)) => {
            let limit = c.unsigned_integer()?;
            need(
                s.unsigned_integer()? == 1 && (limit == 8 || limit == 64),
                "MTP output-packet metadata bound/schema",
            )?;
            Ok(limit as u32)
        }
        (None, None) => Ok(8),
        _ => Err(MtpWireError::Refused(
            "MTP output-packet metadata is incomplete",
        )),
    }
}

const PRIMING_FIELDS: [&str; 3] = [
    "native_mtp_priming_batch_capacity",
    "native_mtp_priming_batch_bytes",
    "native_mtp_priming_batch_submits",
];

pub fn mtp_input_packet(value: &Json) -> Result<u32> {
    let cap = value.find("native_mtp_input_packet_max")?;
    let schema = value.find("native_mtp_input_packet_schema")?;
    let mut priming_count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_mtp_input_packet") {
            need(
                name == b"native_mtp_input_packet_max" || name == b"native_mtp_input_packet_schema",
                "unknown MTP input-packet metadata",
            )?;
        }
        if name.starts_with(b"native_mtp_priming_batch") {
            need(
                PRIMING_FIELDS.iter().any(|field| name == field.as_bytes()),
                "unknown MTP priming-batch metadata",
            )?;
            priming_count += 1;
        }
    }
    match (cap, schema) {
        (Some(c), Some(s)) => {
            let limit = c.unsigned_integer()?;
            need(
                s.unsigned_integer()? == 1
                    && matches!(limit, 512 | 1024 | 2048 | 4096 | 8192 | 65536),
                "MTP input-packet metadata bound/schema",
            )?;
            let depth = mtp_depth(value)?;
            let attention = mtp_draft_attention(value)?;
            need(
                mtp_request_carry(value)?
                    && ((matches!(depth, 1..=3) && attention == "tiled128")
                        || (depth == 7 && attention == "split16")),
                "MTP input512 requires fixed depth-one/two/three tiled128 or depth-seven split16 scoped carry",
            )?;
            let dense = get(value, "native_prefill_dense")?.string()?;
            need(
                matches!(dense, b"f16" | b"f32" | b"nax"),
                "MTP input512 requires explicit dense precision metadata",
            )?;
            let grouped_nax = value
                .find("native_prefill_grouped")?
                .map(Json::string)
                .transpose()?
                == Some(b"nax".as_slice());
            let expected_capacity = if depth == 7 || dense == b"nax" || grouped_nax {
                limit.min(2048)
            } else {
                limit.min(512)
            };
            let maximum_bytes = if expected_capacity >= 1024 || dense == b"nax" {
                160u64 << 20
            } else {
                32u64 << 20
            };
            need(
                priming_count == PRIMING_FIELDS.len(),
                "MTP priming-batch capacity/workspace bound",
            )?;
            let bytes = integer(value, PRIMING_FIELDS[1])?;
            need(
                integer(value, PRIMING_FIELDS[0])? == expected_capacity
                    && bytes > 0
                    && bytes <= maximum_bytes,
                "MTP priming-batch capacity/workspace bound",
            )?;
            integer(value, PRIMING_FIELDS[2])?;
            Ok(limit as u32)
        }
        (None, None) => {
            need(
                priming_count == 0,
                "MTP batch priming requires explicit input512 metadata",
            )?;
            Ok(8)
        }
        _ => Err(MtpWireError::Refused(
            "MTP input-packet metadata is incomplete",
        )),
    }
}

fn dflash2_max_proposals(value: &Json) -> Result<u32> {
    let mut cap = 7u32;
    if value.kind() == Kind::Object {
        if let Some(md) = value.find("native_dflash2_max_drafts")? {
            let v = md.unsigned_integer()?;
            need(
                (1..=15).contains(&v),
                "invalid native_dflash2_max_drafts bound",
            )?;
            cap = cap.max(v as u32);
        }
        if let Some(bd) = value.find("native_dflash2_burst_max_drafts")? {
            let v = bd.unsigned_integer()?;
            need(
                (8..=15).contains(&v),
                "invalid native_dflash2_burst_max_drafts bound",
            )?;
            cap = cap.max(v as u32);
        }
    }
    Ok(cap)
}

fn validate_runtime_policy_identity(ready: &Json, done: &Json) -> Result<()> {
    for name in [
        "native_controller_policy_digest",
        "native_prepared_validation",
        "native_measured_controller",
        "native_measured_timing_schema",
        "native_dflash2_draft_policy",
        "native_dflash2_burst_max_drafts",
        "native_target_m8_split_digest",
        "native_verify_narrow_rows",
        "native_pack_shared_mapping",
    ] {
        need(
            ready.find(name)? == done.find(name)?,
            "controller or validation policy differs from startup negotiation",
        )?;
    }
    Ok(())
}

fn validate_prefill_identity(ready: &Json, observed: &Json) -> Result<()> {
    let packet = mtp_input_packet(ready)?;
    need(
        mtp_input_packet(observed)? == packet,
        "MTP input-packet mode differs",
    )?;
    if packet >= 512 {
        for name in [PRIMING_FIELDS[0], PRIMING_FIELDS[1], "native_prefill_dense"] {
            need(
                get(ready, name)? == get(observed, name)?,
                "MTP immutable prefill preparation drift",
            )?;
        }
        for name in [
            "native_prefill_grouped",
            "native_prefill_grouped_kernel",
            "native_prefill_dense_kernel",
        ] {
            need(
                ready.find(name)? == observed.find(name)?,
                "MTP immutable grouped-prefill preparation drift",
            )?;
        }
    }
    Ok(())
}

fn validate_measured_timing_packet(
    ready: &Json,
    previous: &Json,
    done: &Json,
    begin: bool,
    generation: u64,
    actions: u32,
) -> Result<()> {
    let measured = ready.find("native_measured_controller")?;
    let packet = done.find("native_measured_decode_observations")?;
    let Some(measured) = measured else {
        return need(
            packet.is_none() && done.find("native_measured_timing_schema")?.is_none(),
            "unsolicited measured timing packet",
        );
    };
    need(
        measured.boolean()?
            && integer(ready, "native_measured_timing_schema")? == 1
            && integer(done, "native_measured_timing_schema")? == 1,
        "measured timing negotiation differs",
    )?;
    let packet = packet.ok_or(MtpWireError::Refused("missing measured timing packet"))?;
    keys(packet, &["first_action", "milliseconds"])?;
    let first = integer(packet, "first_action")?;
    let times = get(packet, "milliseconds")?.array()?;
    need(
        actions <= 64 && times.len() == actions as usize,
        "measured timing packet omitted or duplicated an action",
    )?;
    if actions == 0 {
        return need(first == 0, "empty measured timing packet has an action");
    }
    let state = |value: &Json| {
        MeasuredObservation::parse(get(
            get(get(value, "native_mtp_generation")?, "stage_a_controller")?,
            "measured",
        )?)
    };
    let before = if begin {
        0
    } else {
        let old = state(previous)?;
        need(
            old.generation == generation,
            "measured timing previous generation differs",
        )?;
        old.actions
    };
    let current = state(done)?;
    need(
        first == before + 1
            && current.generation == generation
            && current.actions == before + u64::from(actions),
        "measured timing action frontier differs",
    )?;
    let mut last = 0.0;
    for time in times {
        last = real_value(time)?;
        need(last > 0.0, "invalid measured cost or probability")?;
    }
    need(
        last == current.last_decode_ms,
        "measured timing final observation differs",
    )
}

pub fn mtp_request_carry(value: &Json) -> Result<bool> {
    let scope = value.find("native_mtp_carry_scope")?;
    let generation = value.find("native_mtp_generation")?;
    match (scope, generation) {
        (Some(sc), Some(generation_obj)) => {
            let sc_str = sc.string()?;
            need(
                sc_str == b"http-generation-v1" || sc_str == b"http-generation-v2",
                "unknown MTP carried-terminal scope",
            )?;
            if sc_str == b"http-generation-v1" {
                keys(generation_obj, &["id", "active", "remaining", "pending"])?;
            } else {
                keys(
                    generation_obj,
                    &[
                        "id",
                        "active",
                        "remaining",
                        "pending",
                        "committed",
                        "emitted",
                        "overflow",
                        "remaining_compute",
                        "total_budget",
                        "continuation_allowed",
                        "stop_queued",
                        "stop_drained",
                        "stage_a_controller",
                    ],
                )?;
            }
            let active = get(generation_obj, "active")?.boolean()?;
            let pending = get(generation_obj, "pending")?.boolean()?;
            let remaining = integer(generation_obj, "remaining")?;
            need(
                if active {
                    integer(generation_obj, "id")? != 0 && remaining != 0 && remaining <= 32768
                } else {
                    remaining == 0 && !pending
                },
                "invalid MTP generation lifetime metadata",
            )?;
            Ok(true)
        }
        (None, None) => Ok(false),
        _ => Err(MtpWireError::Refused(
            "MTP generation metadata presence differs",
        )),
    }
}

// A retained point is a worker-local capability. Only the ready event
// advertises it. Later replies cannot enable retention on an ordinary lane.
pub(crate) fn validate_live_prompt_points(ready: &Json, enabled: bool) -> Result<()> {
    let advertised = ready
        .find("live_prompt_points")?
        .map(Json::boolean)
        .transpose()?
        .unwrap_or(false);
    need(
        advertised == enabled,
        "live prompt point negotiation differs from startup",
    )?;
    if enabled {
        need(
            mtp_depth(ready)? == 7
                && get(ready, "native_drafter")?.string()? == b"dflash2"
                && get(ready, "native_mtp_carry_scope")?.string()? == b"http-generation-v2"
                && mtp_final_input_logits(ready)?,
            "live prompt points require scoped DFlash2 final-input prefill",
        )?;
    }
    Ok(())
}

fn validate_live_prompt_forks(ready: &Json) -> Result<()> {
    validate_live_prompt_points(ready, true)?;
    need(
        get(ready, "live_prompt_forks_v1")?.boolean()?
            && get(ready, "live_gpu_lanes_v1")?.boolean()?
            && get(ready, "live_prefill_plan_v2")?.boolean()?
            && ready_context_limit(ready)? == 32_768,
        "live prompt forks require a negotiated 32K resident prefill worker",
    )
}

// Only the DONE of the packet that installs a child may report a copy.
fn reject_live_inheritance(value: &Json) -> Result<()> {
    need(
        !value.object()?.iter().any(|(key, _)| {
            matches!(
                key.as_slice(),
                b"live_inherited" | b"live_target_copy_bytes" | b"live_draft_copy_bytes"
            )
        }),
        "unexpected live prompt inheritance metadata",
    )
}

pub fn mtp_final_input_logits(value: &Json) -> Result<bool> {
    let policy = value.find("native_prefill_output_policy")?;
    if let Some(p) = policy {
        need(
            mtp_input_packet(value)? >= 512 && p.string()? == b"final-input-v1",
            "MTP final-input policy differs",
        )?;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub fn mtp_hc_rows(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_prefill_hc_rows") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_router_window(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_prefill_router_window") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_hc_down_window(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_prefill_hc_down_window") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_qsa_sparse(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_qsa_sparse_") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_gdn_ported(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_gdn_ported_") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_hc_down_f32(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_prefill_hc_down_f32_") {
            count += 1;
        }
    }
    Ok(count > 0)
}

pub fn mtp_gdn_old_order(value: &Json) -> Result<bool> {
    let mut count = 0;
    for (name, _) in value.object()? {
        if name.starts_with(b"native_gdn_old_order_") {
            count += 1;
        }
    }
    Ok(count > 0)
}

fn mapped_weight_limit(value: &Json) -> Result<u64> {
    let limit = integer(value, "mapped_weight_region_limit_bytes")?;
    if limit != 0 {
        let schema = value.find("derived_pack_schema")?;
        let recipe = value.find("derived_pack_recipe")?;
        need(
            limit == 4 << 30
                && schema.and_then(|v| v.number_lexeme().ok()) == Some("3")
                && recipe.and_then(|v| v.string().ok()) == Some(b"tokspur-pack-v3"),
            "MTP unrelated prepared feature",
        )?;
    }
    Ok(limit)
}

fn validate_mapped_weight_identity(ready: &Json, observed: &Json) -> Result<()> {
    need(
        mapped_weight_limit(observed)? == mapped_weight_limit(ready)?,
        "MTP immutable preparation drift",
    )
}

pub fn validate_mtp_ready(
    ready: &Json,
    expected_draft_attention: &str,
    expected_request_carry: bool,
    expected_depth: u32,
) -> Result<()> {
    need(
        get(ready, "event")?.string()? == b"ready",
        "owned worker readiness/execution identity mismatch",
    )?;
    reject_live_inheritance(ready)?;
    let stages = ready.find("live_suffix_stages_v1")?;
    let pages = ready.find("live_page_restore_v1")?;
    if stages.is_some() || pages.is_some() || ready.find("live_prompt_forks_v1")?.is_some() {
        validate_live_prompt_forks(ready)?;
    }
    if let Some(pages) = pages {
        need(pages.boolean()?, "invalid live page restore capability")?;
    }
    if let Some(reservations) = ready.find("live_page_reservations_v1")? {
        need(
            reservations.boolean()? && pages.is_some(),
            "live reservations require document restores",
        )?;
    }
    if let Some(stages) = stages {
        need(stages.boolean()?, "invalid live suffix stage capability")?;
    }
    need(
        integer(ready, "maximum_generated_tokens")? == 4096,
        "maximum generated tokens mismatch",
    )?;
    need(
        get(ready, "stack_execution")?.string()? == b"direct",
        "MTP requires direct stack execution",
    )?;
    mapped_weight_limit(ready)?;
    need(
        mtp_depth(ready)? == expected_depth,
        "MTP depth startup selection differs",
    )?;
    if expected_depth == 7 {
        let _ = dflash2_max_proposals(ready)?;
    }
    need(
        mtp_draft_attention(ready)? == expected_draft_attention,
        "MTP draft-attention startup mode differs",
    )?;
    need(
        mtp_request_carry(ready)? == expected_request_carry,
        "MTP request-carry startup mode differs",
    )?;
    if mtp_input_packet(ready)? >= 512 {
        need(
            integer(ready, PRIMING_FIELDS[2])? == 0,
            "MTP ready already submitted batch priming",
        )?;
    }
    if expected_request_carry {
        let generation = get(ready, "native_mtp_generation")?;
        need(
            integer(generation, "id")? == 0 && !get(generation, "active")?.boolean()?,
            "MTP ready contains a generation",
        )?;
    }
    for name in [
        "native_mtp_head_calls",
        "native_mtp_prime_calls",
        "native_mtp_rounds",
        "native_mtp_proposed",
        "native_mtp_accepted",
        "native_mtp_recovery_rounds",
        "native_mtp_carried_anchors",
        "native_mtp_discarded_anchors",
    ] {
        need(integer(ready, name)? == 0, "MTP ready executed work")?;
    }
    Ok(())
}

fn validate_agent_frames(frames: &[Json], stops: &[Json]) -> Result<()> {
    need(frames.len() == 4, "agent frame count")?;
    for (i, id) in frames.iter().enumerate() {
        need(
            id.unsigned_integer()? < 248_320 && !stops.contains(id) && !frames[..i].contains(id),
            "invalid agent frame token",
        )?;
    }
    Ok(())
}

fn validate_agent_batch(batch: &Json, reply: Option<&Json>, lookup: bool) -> Result<()> {
    keys(batch, &["max_tokens", "suffixes", "stop_ids", "frame_ids"])?;
    let limit = integer(batch, "max_tokens")?;
    let tails = get(batch, "suffixes")?.array()?;
    let stops = get(batch, "stop_ids")?.array()?;
    let frames = get(batch, "frame_ids")?.array()?;
    need(
        (1..=128).contains(&limit)
            && (2..=8).contains(&tails.len())
            && stops.len() == 2
            && frames.len() == 4
            && stops[0] != stops[1],
        "agent batch geometry",
    )?;
    validate_agent_frames(frames, stops)?;
    let mut rows = 0;
    for tail in tails {
        let tokens = tail.array()?;
        need((1..=128).contains(&tokens.len()), "agent suffix length")?;
        for id in tokens.iter().chain(stops) {
            need(
                id.unsigned_integer()? < 248_320,
                "agent token outside vocabulary",
            )?;
        }
        rows += tokens.len() as u64;
    }
    if let Some(result) = reply {
        let answers = get(result, "answers")?.array()?;
        need(
            answers.len() == tails.len() && integer(result, "prefill_rows")? == rows,
            "agent batch cardinality",
        )?;
        let mut decode = 0;
        let mut longest = 0;
        for answer in answers {
            let tokens = answer.array()?;
            let len = tokens.len() as u64;
            need((1..=limit).contains(&len), "agent output length")?;
            for (i, token) in tokens.iter().enumerate() {
                need(
                    token.unsigned_integer()? < 248_320
                        && !frames.contains(token)
                        && (i + 1 == tokens.len() || !stops.contains(token)),
                    "invalid agent output token",
                )?;
            }
            need(
                len == limit || tokens.last().is_some_and(|t| stops.contains(t)),
                "agent stopped early",
            )?;
            decode += len - 1;
            longest = longest.max(len);
        }
        let submits = integer(result, "submissions")?;
        let counter = |name| -> Result<u64> {
            if lookup || result.find(name)?.is_some() {
                integer(result, name)
            } else {
                Ok(0)
            }
        };
        let proposed = counter("proposed")?;
        let accepted = counter("accepted")?;
        let replays = counter("replays")?;
        let discarded = counter("discarded_rows")?;
        // Each successful round advances every live client by one to four
        // rows. Each failed attempt must be followed by an ordinary step.
        need(
            (lookup || (proposed == 0 && accepted == 0 && replays == 0 && discarded == 0))
                && replays < longest
                && accepted <= decode
                && accepted <= proposed
                && (replays..=replays * 24).contains(&(proposed - accepted))
                && (replays..=replays * answers.len() as u64)
                    .contains(&discarded.saturating_sub(proposed - accepted))
                && discarded >= proposed - accepted
                && submits > replays
                && submits <= longest + 1 + replays,
            "agent lookup counters",
        )?;
        let progress = submits - replays;
        need(
            integer(result, "decode_rows")? == decode
                && integer(result, "frame_reselections")? <= decode + answers.len() as u64
                && progress + accepted >= longest
                && progress > replays
                && (progress - 1) * 4 + 1 >= longest
                && accepted <= (progress - 1 - replays) * 3 * answers.len() as u64
                && integer(result, "dispatches")? >= submits,
            "agent batch work counters",
        )?;
    }
    Ok(())
}

fn stop(id: u32, job: &Json) -> Result<bool> {
    if let Some(stops) = job.find("stop_ids")? {
        for item in stops.array()? {
            if item.unsigned_integer()? == u64::from(id) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// MTP wire reply session and admission tracker.
pub struct MtpWireReply<'a> {
    ready: &'a Json,
    previous: &'a Json,
    job: &'a Json,
    depth: u32,
    scoped: bool,
    abort: bool,
    generation: MtpGenerationCommand,
    reset: bool,
    resync: bool,
    inputs: u32,
    maximum: u32,
    base: u32,
    position: u32,
    rounds: u32,
    accepted: u32,
    proposed: u32,
    head_calls: u32,
    prime_extra: u32,
    rejected: u32,
    ordinary: u32,
    carried: u32,
    discarded: u64,
    pending_tokens: u32,
    round_end: u32,
    carry: bool,
    stopped: bool,
    finished: bool,
    restored_input_tokens: u32,
    lane_prompt: u32,
    lane_restored_prefix: u32,
    lane_seed: Option<u64>,
    final_input_logits: bool,
    final_input: bool,
    last_words: u64,
    events: Vec<Json>,
    ids: Vec<u32>,
    token_words: Vec<u64>,
}

fn ready_context_limit(ready: &Json) -> Result<u64> {
    if ready.kind() != Kind::Object {
        return Ok(65536);
    }
    let Some(field) = ready.find("context_length")? else {
        return Ok(65536);
    };
    let ctx = field.unsigned_integer()?;
    need(
        matches!(
            ctx,
            8_192 | 32_768 | 65_536 | 131_072 | 262_144 | 524_288 | 1_048_576
        ),
        "MTP context length bound",
    )?;
    Ok(ctx)
}

impl<'a> MtpWireReply<'a> {
    pub fn new(ready: &'a Json, previous: &'a Json, job: &'a Json, resync: bool) -> Result<Self> {
        validate_mapped_weight_identity(ready, previous)?;
        validate_prefill_identity(ready, previous)?;
        let depth = mtp_depth(ready)?;
        let scoped = mtp_request_carry(ready)?;
        let final_input_logits = mtp_final_input_logits(ready)?;

        if scoped {
            keys(
                job,
                &[
                    "tokens",
                    "generate",
                    "reset",
                    "stop_ids",
                    "sampling",
                    "seed",
                    "mtp_generation",
                    "prefill_final",
                    "lane_prompt",
                    "lane_inherit_seed",
                    "retry_prompt",
                    "transient_verifier",
                    "retain_live_prompt",
                    "live_inherited",
                    "agent_batch",
                    "plain_start_frames",
                ],
            )?;
        } else {
            keys(
                job,
                &[
                    "tokens",
                    "generate",
                    "reset",
                    "stop_ids",
                    "sampling",
                    "seed",
                    "lane_prompt",
                    "lane_inherit_seed",
                    "retry_prompt",
                    "transient_verifier",
                ],
            )?;
        }

        let mut generation = MtpGenerationCommand::default();
        let mut abort = false;
        if let Some(cmd) = job.find("mtp_generation")? {
            need(scoped, "MTP generation command lacks explicit scope")?;
            generation = mtp_generation_command(cmd)?;
            abort = generation.abort;
        }

        let reset = get(job, "reset")?.boolean()?;
        let tokens = get(job, "tokens")?.array()?;
        let inputs = tokens.len() as u32;
        let outputs = integer(job, "generate")?;
        if let Some(ids) = job.find("plain_start_frames")? {
            need(
                depth == 7
                    && get(ready, "agent_plain_start_v1")?.boolean()?
                    && real(get(previous, "sampling")?, "temperature")? == 0.0
                    && generation.begin
                    && !abort
                    && !reset
                    && inputs == 0
                    && outputs > 0,
                "plain frames require negotiated generation start",
            )?;
            validate_agent_frames(ids.array()?, get(job, "stop_ids")?.array()?)?;
        }
        if let Some(inherit) = job.find("lane_inherit_seed")? {
            need(
                inherit.boolean()? && reset && inputs > 0 && outputs == 0,
                "MTP lane seed inheritance requires a fresh input packet",
            )?;
        }

        if let Some(flag) = job.find("transient_verifier")? {
            need(
                flag.boolean()?
                    && inputs > 0
                    && outputs == 0
                    && job.find("retry_prompt")?.is_none()
                    && get(ready, "transient_verifier_v1")?.boolean()?,
                "transient verifier requires negotiated input without retry",
            )?;
        }
        if let Some(retry) = job.find("retry_prompt")? {
            need(
                reset && inputs > 0 && outputs == 0 && get(ready, "prompt_retry_v1")?.boolean()?,
                "prompt retry needs a negotiated fresh input packet",
            )?;
            retry.boolean()?;
        }
        let repeat_batch = inputs == 0
            && !reset
            && job.find("agent_batch")?.is_some()
            && previous.find("agent_batch")?.is_some()
            && !resync;
        let input_packet_limit = mtp_input_packet(ready)?;
        let output_packet_limit = mtp_output_packet(ready)?;

        need(
            (inputs >= 1 && inputs <= input_packet_limit && outputs == 0)
                || (inputs == 0 && outputs >= 1 && outputs <= u64::from(output_packet_limit))
                || (abort && inputs == 0 && outputs == 0)
                || (repeat_batch && outputs == 0),
            "MTP packet exceeds negotiated input or output bound",
        )?;

        let maximum = outputs as u32;
        let mut final_input = true;
        if let Some(final_val) = job.find("prefill_final")? {
            need(
                final_input_logits && inputs > 0,
                "MTP final-input flag presence differs",
            )?;
            final_input = final_val.boolean()?;
        }

        if let Some(retain) = job.find("retain_live_prompt")? {
            validate_live_prompt_points(ready, true)?;
            need(
                retain.boolean()?
                    && inputs > 0
                    && outputs == 0
                    && get(job, "prefill_final")?.boolean()?
                    && job.find("lane_prompt")?.is_none()
                    && job.find("retry_prompt")?.is_none()
                    && job.find("agent_batch")?.is_none()
                    && job.find("transient_verifier")?.is_none()
                    && real(
                        get(if reset { job } else { previous }, "sampling")?,
                        "temperature",
                    )? == 0.0,
                "live prompt retention requires a final greedy prefill packet",
            )?;
        }

        if let Some(batch) = job.find("agent_batch")? {
            need(
                (inputs > 0 || repeat_batch)
                    && outputs == 0
                    && final_input
                    && scoped
                    && get(ready, "agent_batch_v2")?.boolean()?
                    && job.find("transient_verifier")?.is_none()
                    && job.find("retry_prompt")?.is_none(),
                "agent batch needs negotiated final input",
            )?;
            validate_agent_batch(batch, None, false)?;
        }

        let event = get(previous, "event")?.string()?;
        need(
            event == b"ready" || event == b"done",
            "MTP previous ancestry event differs",
        )?;
        need(event != b"ready" || reset, "MTP first packet must reset")?;

        need(!reset || inputs > 0, "MTP reset must contain known inputs")?;
        if reset {
            let policy = get(job, "sampling")?;
            keys(policy, &["temperature", "top_k", "top_p", "min_p"])?;
            let temp = real(policy, "temperature")?;
            let top_k = integer(policy, "top_k")?;
            let top_p = real(policy, "top_p")?;
            let min_p = real(policy, "min_p")?;
            need(
                (0.0..=100.0).contains(&temp)
                    && top_k <= 248320
                    && top_p > 0.0
                    && top_p <= 1.0
                    && (0.0..=1.0).contains(&min_p),
                "MTP reset sampling policy bound",
            )?;
            integer(job, "seed")?;
        }

        let context_limit = ready_context_limit(ready)?;
        let before = if event == b"ready" {
            0
        } else {
            integer(previous, "committed_prefix")?
        };
        need(before <= context_limit, "MTP previous context bound")?;
        // The owned slot's plan binds the sealed parent IDs and the one-shot
        // cut. Reset installs the child's sampler, but physical rows already
        // begin at that cut. Lifetime counters still belong to this slot.
        let base = if let Some(value) = job.find("live_inherited")? {
            validate_live_prompt_forks(ready)?;
            keys(
                job,
                &[
                    "tokens",
                    "generate",
                    "reset",
                    "sampling",
                    "seed",
                    "prefill_final",
                    "live_inherited",
                ],
            )?;
            let cut = value.unsigned_integer()?;
            let prior = get(previous, "native_mtp_generation")?;
            // Reserve the next suffix row on nonfinal packets, a generation
            // row and its singleton verification pad. Check before narrowing.
            let needed = u64::from(inputs) + u64::from(!final_input) + 2;
            need(
                reset
                    && !resync
                    && inputs > 0
                    && outputs == 0
                    && job.find("prefill_final")?.is_some()
                    && real(get(job, "sampling")?, "temperature")? == 0.0
                    && !get(prior, "active")?.boolean()?
                    && !get(prior, "pending")?.boolean()?
                    && integer(prior, "remaining")? == 0
                    && cut > 0
                    && cut <= context_limit.saturating_sub(needed),
                "invalid live child prefill reset",
            )?;
            cut as u32
        } else if reset {
            0
        } else {
            before as u32
        };
        let pending_overflow = if generation.v2 && !generation.begin {
            generation.pending
        } else {
            0
        };
        let mut position = base;
        let mut pending_tokens = 0;
        let mut round_end = 0;
        if pending_overflow > 0 {
            let max_overflow = if depth == 7 {
                dflash2_max_proposals(ready)?
            } else {
                depth
            };
            need(
                pending_overflow <= max_overflow && pending_overflow <= position,
                "invalid MTP pending overflow bound",
            )?;
            position -= pending_overflow;
            pending_tokens = pending_overflow.min(maximum);
            round_end = base;
        }
        // Measure from the emitted frontier: pending overflow is already inside the committed prefix.
        need(
            u64::from(position) + u64::from(inputs) + u64::from(maximum) <= context_limit,
            "MTP packet exceeds context reservation",
        )?;

        let mut last_words = 0u64;
        if !reset {
            let sampling = get(previous, "sampling")?;
            need(
                get(sampling, "valid")?.boolean()?
                    && integer(sampling, "entropy_prefix")? == u64::from(base),
                "MTP previous entropy frontier differs",
            )?;
            if maximum > 0 {
                need(
                    get(previous, "continuation_allowed")?.boolean()?,
                    "MTP cannot continue stopped prefix without input",
                )?;
            }
            last_words = integer(sampling, "entropy_words")?;
        }

        let mut carry = false;
        let mut discarded = 0u64;
        if scoped {
            let scope_bytes = get(ready, "native_mtp_carry_scope")?.string()?;
            if let Some(prev_scope) = previous.find("native_mtp_carry_scope")? {
                need(
                    prev_scope.string()? == scope_bytes,
                    "MTP previous carry scope differs",
                )?;
            }
            let is_v2_scope = scope_bytes == b"http-generation-v2";
            let previous_generation = get(previous, "native_mtp_generation")?;
            let previous_id = integer(previous_generation, "id")?;
            let previous_remaining = integer(previous_generation, "remaining")?;
            let active = get(previous_generation, "active")?.boolean()?;
            let pending = get(previous_generation, "pending")?.boolean()?;
            if inputs > 0 || repeat_batch {
                need(
                    !repeat_batch || (!active && !pending),
                    "agent batch has speculative carry",
                )?;
                need(
                    job.find("mtp_generation")?.is_none(),
                    "known inputs cannot carry MTP generation commands",
                )?;
                discarded = if !resync && pending { 1 } else { 0 };
            } else {
                need(
                    job.find("mtp_generation")?.is_some(),
                    "MTP output/control requires a generation command",
                )?;
                if abort {
                    need(
                        active && generation.id == previous_id && job.find("stop_ids")?.is_none(),
                        "MTP abort identity differs",
                    )?;
                    discarded = if pending { 1 } else { 0 };
                } else {
                    need(
                        generation.v2 == is_v2_scope,
                        "MTP generation packet version differs from carry scope",
                    )?;
                    need(
                        u64::from(generation.remaining) >= u64::from(maximum),
                        "MTP packet exceeds remaining generation budget",
                    )?;
                    if generation.begin {
                        need(
                            !active && generation.id > previous_id,
                            "MTP overlapping/stale generation begin",
                        )?;
                        if generation.v2 {
                            need(
                                generation.committed == 0
                                    && generation.emitted == 0
                                    && generation.pending == 0,
                                "MTP generation begin must start with empty frontier",
                            )?;
                        }
                    } else {
                        need(
                            active
                                && generation.id == previous_id
                                && u64::from(generation.remaining) == previous_remaining,
                            "MTP continuation lifetime differs",
                        )?;
                        if generation.v2 {
                            need(
                                u64::from(generation.committed)
                                    == integer(previous_generation, "committed")?
                                    && u64::from(generation.emitted)
                                        == integer(previous_generation, "emitted")?
                                    && u64::from(generation.pending)
                                        == integer(previous_generation, "overflow")?
                                    && u64::from(generation.remaining_compute)
                                        == integer(previous_generation, "remaining_compute")?,
                                "MTP continuation v2 frontier differs",
                            )?;
                        }
                        carry = pending;
                    }
                }
            }
        }

        for token in tokens {
            need(token.unsigned_integer()? < 248320, "MTP input token bound")?;
        }
        let mut lane_prompt = 0u32;
        if let Some(lane) = job.find("lane_prompt")? {
            // The whole prompt of a fresh request; it must extend the packet and stay inside the context.
            let all = lane.array()?;
            need(
                reset
                    && inputs > 0
                    && outputs == 0
                    && all.len() > tokens.len()
                    && (all.len() as u64) < context_limit,
                "MTP lane prompt requires a fresh input packet it extends",
            )?;
            for (i, token) in all.iter().enumerate() {
                let id = token.unsigned_integer()?;
                need(id < 248320, "MTP lane prompt token bound")?;
                if i < tokens.len() {
                    need(
                        tokens[i].unsigned_integer()? == id,
                        "MTP lane prompt differs from its packet",
                    )?;
                }
            }
            lane_prompt = all.len() as u32;
        }

        if let Some(stops) = job.find("stop_ids")? {
            let arr = stops.array()?;
            need(arr.len() <= 16, "MTP stop set bound")?;
            for item in arr {
                need(
                    item.unsigned_integer()? < 248320,
                    "MTP invalid/duplicate stop ID",
                )?;
            }
        }

        Ok(Self {
            ready,
            previous,
            job,
            depth,
            scoped,
            abort,
            generation,
            reset,
            resync,
            inputs,
            maximum,
            base,
            position,
            rounds: 0,
            accepted: 0,
            proposed: 0,
            head_calls: 0,
            prime_extra: 0,
            rejected: 0,
            ordinary: 0,
            carried: 0,
            discarded,
            pending_tokens,
            round_end,
            carry,
            stopped: false,
            finished: false,
            restored_input_tokens: 0,
            lane_prompt,
            lane_restored_prefix: 0,
            lane_seed: None,
            final_input_logits,
            final_input,
            last_words,
            events: Vec::new(),
            ids: Vec::new(),
            token_words: Vec::new(),
        })
    }

    pub fn event(&mut self, value: &Json) -> Result<()> {
        need(!self.finished, "MTP unsolicited/excess/post-terminal event")?;
        let type_val = get(value, "event")?.string()?;
        if type_val == b"error" {
            let msg = match value.find("message")? {
                Some(m) if m.kind() == Kind::String => {
                    String::from_utf8_lossy(m.string()?).into_owned()
                }
                _ => "owned target emitted error event".to_owned(),
            };
            return Err(MtpWireError::WorkerError(msg));
        }
        need(
            self.maximum > 0 && !self.stopped,
            "MTP unsolicited/excess/post-terminal event",
        )?;
        reject_live_inheritance(value)?;
        if type_val == b"mtp_round" {
            let count = integer(value, "count")? as u32;
            let accepted = integer(value, "accepted")? as u32;
            let proposals = if let Some(p) = value.find("proposed")? {
                p.unsigned_integer()? as u32
            } else {
                self.depth
            };
            let max_proposals = if self.depth == 7 {
                dflash2_max_proposals(self.ready)?
            } else {
                self.depth
            };
            need(
                proposals >= 1 && proposals <= max_proposals,
                "variable-depth round omitted actual proposal count",
            )?;
            let head_calls_field = value.find("head_calls")?;
            let prime_extra_field = value.find("prime_extra")?;
            need(
                head_calls_field.is_some() == prime_extra_field.is_some()
                    && (head_calls_field.is_none() || matches!(self.depth, 2 | 3 | 7)),
                "MTP round lookup-bypass accounting incomplete",
            )?;
            let round_head_calls = match head_calls_field {
                Some(v) => v.unsigned_integer()? as u32,
                None => proposals,
            };
            let round_prime_extra = match prime_extra_field {
                Some(v) => v.unsigned_integer()? as u32,
                None => 0,
            };
            let expected_bypass_prime_extra = if self.depth == 7 { 0 } else { 1 };
            need(
                (round_head_calls == proposals && round_prime_extra == 0)
                    || (round_head_calls == 0 && round_prime_extra == expected_bypass_prime_extra),
                "MTP round head/prime bypass accounting invalid",
            )?;
            let count_valid = if self.generation.v2 {
                (self.ids.len() as u32) < self.maximum
            } else {
                count <= self.maximum - (self.ids.len() as u32)
            };
            need(
                self.pending_tokens == 0
                    && count >= 1
                    && count <= proposals + 1
                    && accepted <= proposals
                    && count == 1 + accepted
                    && count_valid
                    && integer(value, "base")? == u64::from(self.position)
                    && integer(value, "committed_prefix")? == u64::from(self.position + count)
                    && get(value, "lookahead_anchor")?.boolean()?
                    && get(value, "used_carried_anchor")?.boolean()? == self.carry,
                "MTP round prefix/shape/carry differs",
            )?;
            if self.carry {
                self.carried += 1;
            }
            self.carry = get(value, "pending_anchor")?.boolean()?;
            self.rounds += 1;
            self.proposed += proposals;
            self.head_calls += round_head_calls;
            self.prime_extra += round_prime_extra;
            if accepted < proposals {
                self.rejected += 1;
            }
            self.accepted += accepted;
            let tokens_in_packet = if self.generation.v2 {
                count.min(self.maximum - (self.ids.len() as u32))
            } else {
                count
            };
            self.pending_tokens = tokens_in_packet;
            self.round_end = self.position + count;
        } else if type_val == b"token" {
            let id = integer(value, "id")? as u32;
            let words = integer(value, "entropy_words")?;
            need(
                (self.ids.len() as u32) < self.maximum && id < 248320 && words >= self.last_words,
                "MTP token/entropy bound",
            )?;
            if self.pending_tokens > 0 {
                need(
                    integer(value, "committed_prefix")? == u64::from(self.round_end)
                        && integer(value, "round_committed_prefix")? == u64::from(self.round_end)
                        && integer(value, "token_prefix")? == u64::from(self.position + 1),
                    "MTP batched token prefix differs",
                )?;
                self.pending_tokens -= 1;
            } else {
                need(
                    integer(value, "committed_prefix")? == u64::from(self.position + 1),
                    "MTP ordinary token prefix differs",
                )?;
                self.ordinary += 1;
                if self.carry {
                    self.carried += 1;
                }
                self.carry = false;
            }
            self.position += 1;
            self.ids.push(id);
            self.token_words.push(words);
            self.last_words = words;
            self.stopped = stop(id, self.job)?;
            need(
                !self.stopped || (self.pending_tokens == 0 && !self.carry),
                "MTP terminal appeared before consumed round end",
            )?;
        } else {
            return Err(MtpWireError::Refused("MTP unknown native event"));
        }
        self.events.push(value.clone());
        Ok(())
    }

    pub fn finish(&mut self, done: &Json) -> Result<()> {
        match (self.job.find("agent_batch")?, done.find("agent_batch")?) {
            (Some(batch), Some(reply)) => validate_agent_batch(
                batch,
                Some(reply),
                self.ready
                    .find("agent_lookup_v1")?
                    .map(Json::boolean)
                    .transpose()?
                    .unwrap_or(false),
            )?,
            (None, None) => (),
            _ => return Err(MtpWireError::Refused("agent batch reply presence differs")),
        }
        validate_mapped_weight_identity(self.ready, done)?;
        validate_runtime_policy_identity(self.ready, done)?;
        validate_measured_timing_packet(
            self.ready,
            self.previous,
            done,
            self.generation.begin,
            self.generation.id,
            self.rounds + self.ordinary,
        )?;
        validate_prefill_identity(self.ready, done)?;
        if mtp_input_packet(self.ready)? >= 512 {
            need(
                integer(done, PRIMING_FIELDS[2])? >= integer(self.previous, PRIMING_FIELDS[2])?,
                "MTP priming submit counter rewound",
            )?;
        }
        need(
            !self.finished && self.pending_tokens == 0 && get(done, "event")?.string()? == b"done",
            "MTP incomplete/duplicate completion",
        )?;
        let count = self.ids.len() as u32;
        let expected_prefix = if self.generation.v2 && self.round_end > 0 {
            u64::from(self.round_end.max(self.position))
        } else {
            u64::from(self.base + self.inputs + count)
        };
        let actual_prefix = integer(done, "committed_prefix")?;
        // A proper prefix still needs a final prefill. Only a negotiated,
        // complete prompt hit may jump past the packet and publish logits.
        let exact = match done.find("exact_prompt_logits")? {
            None => false,
            Some(value) => {
                need(
                    value.boolean()?
                        && self.job.find("retry_prompt")?.is_some()
                        && done.find("lane_restored_prefix")?.is_some() == (self.lane_prompt != 0)
                        && get(done, "logits_available")?.boolean()?
                        && integer(get(done, "sampling")?, "seed")? == integer(self.job, "seed")?
                        && integer(get(done, "sampling")?, "entropy_words")? == 0,
                    "unexpected exact prompt restore",
                )?;
                true
            }
        };
        let lane_restored = match done.find("lane_restored_prefix")? {
            None => None,
            Some(value) => {
                let length = value.unsigned_integer()?;
                need(
                    self.lane_prompt > 0
                        && length > expected_prefix
                        && (if exact {
                            length == u64::from(self.lane_prompt)
                        } else {
                            length < u64::from(self.lane_prompt)
                        })
                        && actual_prefix == length
                        && get(done, "continuation_allowed")?.boolean()? == exact,
                    "MTP parked-lane restore differs from its lane prompt",
                )?;
                Some(length as u32)
            }
        };
        let expected_prefix = lane_restored.map_or(expected_prefix, u64::from);
        need(
            actual_prefix == expected_prefix
                && (if self.inputs > 0 {
                    count == 0
                } else if self.stopped {
                    count >= 1
                } else {
                    count == self.maximum
                }),
            "MTP completion prefix/count differs",
        )?;

        // Native input_at is the restored portion of this packet, not a lifetime cache counter or an absolute prefix. A carrier that omits both fields reports no native reuse.
        let restored_input_tokens = match (
            done.find("checkpoint_restored_tokens")?,
            done.find("replayed_input_tokens")?,
        ) {
            (None, None) => 0,
            (Some(restored), Some(replayed)) => {
                let restored = restored.unsigned_integer()?;
                let replayed = replayed.unsigned_integer()?;
                need(
                    restored <= u64::from(self.inputs)
                        && replayed == u64::from(self.inputs) - restored,
                    "MTP restored/replayed input accounting differs",
                )?;
                restored as u32
            }
            _ => {
                return Err(MtpWireError::Refused(
                    "MTP restored/replayed input metadata incomplete",
                ));
            }
        };

        need(
            !exact || restored_input_tokens == self.inputs,
            "incomplete exact prompt restore",
        )?;
        let inherit_seed = !exact && self.job.find("lane_inherit_seed")?.is_some();
        let lane_seed = match (done.find("lane_seed")?, done.find("lane_restored_tokens")?) {
            (None, None) => {
                need(
                    !inherit_seed || lane_restored.is_none(),
                    "MTP parked restore omitted its inherited seed",
                )?;
                None
            }
            (Some(seed), Some(tokens)) => {
                let seed = seed.unsigned_integer()?;
                let tokens = tokens.unsigned_integer()?;
                let packet = u64::from(self.inputs);
                let prompt = if self.lane_prompt == 0 {
                    packet
                } else {
                    u64::from(self.lane_prompt)
                };
                need(
                    inherit_seed
                        && tokens > 0
                        && tokens < prompt
                        && tokens.min(packet) == u64::from(restored_input_tokens)
                        && lane_restored.map(u64::from) == (tokens > packet).then_some(tokens)
                        && integer(get(done, "sampling")?, "seed")? == seed,
                    "MTP inherited seed differs from its parked restore",
                )?;
                Some(seed)
            }
            _ => return Err(MtpWireError::Refused("MTP parked seed metadata incomplete")),
        };

        let ids = get(done, "generated_ids")?.array()?;
        need(
            ids.len() == self.ids.len(),
            "MTP completion ID count differs",
        )?;
        for (i, token) in ids.iter().enumerate() {
            need(
                token.unsigned_integer()? == u64::from(self.ids[i]),
                "MTP token/DONE ID disagreement",
            )?;
        }

        let sampled = get(done, "sampling")?;
        need(
            get(sampled, "valid")?.boolean()?,
            "MTP sampler ancestry differs",
        )?;
        if self.reset && self.base != 0 {
            // No inherited row contributes to the submitted packet's
            // restored/replayed split or the DFlash2 priming delta.
            need(
                integer(done, "live_inherited")? == u64::from(self.base)
                    && integer(done, "live_target_copy_bytes")? > 0
                    && integer(done, "live_draft_copy_bytes")? > 0
                    && integer(done, "checkpoint_restored_tokens")? == 0
                    && integer(done, "replayed_input_tokens")? == u64::from(self.inputs)
                    && matches!(
                        done.find("checkpoint_ssd_restored")?,
                        None | Some(Json::Bool(false))
                    )
                    && done
                        .find("checkpoint_reuse")?
                        .map(Json::string)
                        .transpose()?
                        .is_none_or(|mode| mode == b"off")
                    && integer(sampled, "entropy_prefix")? == actual_prefix
                    && integer(sampled, "entropy_words")? == 0
                    && integer(sampled, "seed")? == integer(self.job, "seed")?
                    && integer(get(done, "native_mtp_generation")?, "id")?
                        == integer(get(self.previous, "native_mtp_generation")?, "id")?,
                "live child prefill reply differs from inherited reset",
            )?;
        } else {
            reject_live_inheritance(done)?;
        }

        let available = exact
            || ((!self.final_input_logits || self.inputs == 0 || self.final_input)
                && lane_restored.is_none());
        need(
            get(done, "continuation_allowed")?.boolean()? == (available && !self.stopped),
            "MTP continuation flag differs",
        )?;

        if self.inputs > 0 || self.abort || self.job.find("agent_batch")?.is_some() {
            need(
                get(done, "status")?.string()? == b"prefilled",
                "MTP input emitted terminal state",
            )?;
        } else if self.stopped {
            need(
                get(done, "status")?.string()? == b"stopped"
                    && integer(done, "stop_id")? == u64::from(self.ids[count as usize - 1]),
                "MTP stop completion differs",
            )?;
        } else {
            need(
                get(done, "status")?.string()? == b"length",
                "MTP length completion differs",
            )?;
        }

        if let Some(marker) = done.find("live_round")? {
            // Compact DONE is intermediate only. Derive both frontiers from
            // admitted events before callbacks or cancellation can use them.
            need(
                marker.boolean()?
                    && self.generation.v2
                    && self.depth == 7
                    && self.maximum > 0
                    && !self.stopped
                    && count < self.generation.remaining
                    && get(self.ready, "live_gpu_lanes_v1")?.boolean()?
                    && get(done, "finish_reason")?.string()? == b"length"
                    && get(done, "stop_id")? == &Json::Null,
                "unexpected compact live generation completion",
            )?;
            let observed = get(done, "native_mtp_generation")?;
            let overflow = actual_prefix
                .checked_sub(u64::from(self.position))
                .ok_or(MtpWireError::Refused("compact live prefix behind emission"))?;
            let emitted = u64::from(self.generation.emitted) + u64::from(count);
            let committed = emitted + overflow;
            let budget = u64::from(self.generation.total_budget);
            need(
                integer(observed, "id")? == self.generation.id
                    && integer(observed, "emitted")? == emitted
                    && integer(observed, "committed")? == committed
                    && integer(observed, "overflow")? == overflow
                    && integer(observed, "total_budget")? == budget
                    && integer(observed, "remaining_compute")? == budget.saturating_sub(committed)
                    && get(observed, "continuation_allowed")?.boolean()?
                    && !get(observed, "stop_drained")?.boolean()?
                    && (!get(observed, "stop_queued")?.boolean()? || overflow > 0),
                "compact live generation frontier differs",
            )?;
        }

        if self.scoped {
            let observed = get(done, "native_mtp_generation")?;
            let remaining = if self.maximum > 0 && !self.stopped {
                self.generation.remaining.saturating_sub(count)
            } else {
                0
            };
            need(
                get(observed, "active")?.boolean()? == (remaining > 0)
                    && integer(observed, "remaining")? == u64::from(remaining)
                    && get(observed, "pending")?.boolean()? == (remaining > 0 && self.carry),
                "MTP generation completion identity/budget/pending differs",
            )?;
            if self.maximum > 0 && remaining == 0 && self.carry {
                self.discarded += 1;
            }
        } else {
            self.discarded = if self.carry { 1 } else { 0 };
        }

        let primes = if self.depth == 7 {
            if self.inputs > 0 {
                u64::from(self.inputs)
            } else {
                u64::from(self.rounds + self.accepted + self.ordinary)
            }
        } else if self.inputs > 0 {
            u64::from(self.inputs.saturating_sub(if self.reset { 1 } else { 0 }))
        } else {
            u64::from(self.accepted + self.ordinary)
        };
        let expected = [
            u64::from(self.head_calls),
            primes + u64::from(self.prime_extra),
            u64::from(self.rounds),
            u64::from(self.proposed),
            u64::from(self.accepted),
            u64::from(self.rejected),
            u64::from(self.carried),
            self.discarded,
        ];
        let names = [
            "native_mtp_head_calls",
            "native_mtp_prime_calls",
            "native_mtp_rounds",
            "native_mtp_proposed",
            "native_mtp_accepted",
            "native_mtp_recovery_rounds",
            "native_mtp_carried_anchors",
            "native_mtp_discarded_anchors",
        ];
        for i in 0..names.len() {
            delta(self.previous, done, names[i], expected[i], self.resync)?;
        }

        self.restored_input_tokens = restored_input_tokens;
        self.lane_restored_prefix = lane_restored.unwrap_or(0);
        self.lane_seed = lane_seed;
        self.finished = true;
        Ok(())
    }

    /// The effective seed reported by a fully admitted, opted-in parked restore.
    pub fn lane_seed(&self) -> Result<Option<u64>> {
        need(self.finished, "MTP lane seed requires admitted completion")?;
        Ok(self.lane_seed)
    }

    /// Length of the parked conversation restored past this packet, or 0.
    pub fn lane_restored_prefix(&self) -> Result<u32> {
        need(
            self.finished,
            "MTP lane accounting requires admitted completion",
        )?;
        Ok(self.lane_restored_prefix)
    }

    pub fn restored_input_tokens(&self) -> Result<u32> {
        need(
            self.finished,
            "MTP input accounting requires admitted completion",
        )?;
        Ok(self.restored_input_tokens)
    }

    pub fn events(&self) -> &[Json] {
        &self.events
    }

    pub fn ready(&self) -> &Json {
        self.ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokspur_json::parse_json;

    fn parse(text: &str) -> Json {
        parse_json(text.as_bytes()).expect("valid test JSON")
    }

    #[test]
    fn lookup_bypass_round_accounting_and_refusals() {
        let ready = parse(
            r#"{"event":"ready","mapped_weight_region_limit_bytes":0,"native_mtp_depth":2,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false}}"#,
        );
        let prior = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":4,"continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":4,"entropy_words":0},"native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":3,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let job = parse(
            r#"{"tokens":[],"generate":3,"reset":false,"mtp_generation":{"id":1,"begin":true,"remaining":6}}"#,
        );

        let mut reply = MtpWireReply::new(&ready, &prior, &job, false).expect("valid job");
        reply
            .event(&parse(
                r#"{"event":"mtp_round","base":4,"committed_prefix":7,"count":3,"accepted":2,"proposed":2,"head_calls":0,"prime_extra":1,"lookahead_anchor":true,"used_carried_anchor":false,"pending_anchor":true}"#,
            ))
            .expect("lookup-bypass round admitted");
        for pos in 0..3u32 {
            reply
                .event(&parse(&format!(
                    r#"{{"event":"token","id":42,"entropy_words":0,"committed_prefix":7,"round_committed_prefix":7,"token_prefix":{}}}"#,
                    5 + pos
                )))
                .expect("batched token admitted");
        }
        let done = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":7,"generated_ids":[42,42,42],"status":"length","continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":7,"entropy_words":0},"native_mtp_generation":{"id":1,"active":true,"remaining":3,"pending":true},"native_mtp_head_calls":0,"native_mtp_prime_calls":6,"native_mtp_rounds":1,"native_mtp_proposed":2,"native_mtp_accepted":2,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        reply.finish(&done).expect("lookup-bypass done admitted");

        for (hc, pe) in [(0, 0), (1, 1), (2, 1)] {
            let mut bad = MtpWireReply::new(&ready, &prior, &job, false).expect("valid job");
            assert!(
                bad.event(&parse(&format!(
                    r#"{{"event":"mtp_round","base":4,"committed_prefix":7,"count":3,"accepted":2,"proposed":2,"head_calls":{hc},"prime_extra":{pe},"lookahead_anchor":true,"used_carried_anchor":false,"pending_anchor":true}}"#
                )))
                .is_err(),
                "malformed bypass pair ({hc}, {pe}) must be refused"
            );
        }
    }

    #[test]
    fn dflash2_lookup_bypass_round_accounting_and_refusals() {
        let ready = parse(
            r#"{"event":"ready","mapped_weight_region_limit_bytes":0,"native_mtp_depth":7,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false}}"#,
        );
        let prior = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":4,"continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":4,"entropy_words":0},"native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":4,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let job = parse(
            r#"{"tokens":[],"generate":5,"reset":false,"mtp_generation":{"id":1,"begin":true,"remaining":8}}"#,
        );

        let mut reply = MtpWireReply::new(&ready, &prior, &job, false).expect("valid job");
        reply
            .event(&parse(
                r#"{"event":"mtp_round","base":4,"committed_prefix":9,"count":5,"accepted":4,"proposed":4,"head_calls":0,"prime_extra":0,"lookahead_anchor":true,"used_carried_anchor":false,"pending_anchor":true}"#,
            ))
            .expect("DFlash2 lookup-bypass round admitted");
        for pos in 0..5u32 {
            reply
                .event(&parse(&format!(
                    r#"{{"event":"token","id":42,"entropy_words":0,"committed_prefix":9,"round_committed_prefix":9,"token_prefix":{}}}"#,
                    5 + pos
                )))
                .expect("batched token admitted");
        }
        let done = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":9,"generated_ids":[42,42,42,42,42],"status":"length","continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":9,"entropy_words":0},"native_mtp_generation":{"id":1,"active":true,"remaining":3,"pending":true},"native_mtp_head_calls":0,"native_mtp_prime_calls":9,"native_mtp_rounds":1,"native_mtp_proposed":4,"native_mtp_accepted":4,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        reply
            .finish(&done)
            .expect("DFlash2 lookup-bypass done admitted");
        // A valid, active legacy generation cannot opt into compact replies.
        let mut legacy = MtpWireReply::new(&ready, &prior, &job, false).unwrap();
        for event in reply.events() {
            legacy.event(event).unwrap();
        }
        assert!(
            legacy
                .finish(&with(&done, "live_round", Json::Bool(true)))
                .is_err()
        );

        for (hc, pe) in [(0, 1), (1, 0), (4, 1)] {
            let mut bad = MtpWireReply::new(&ready, &prior, &job, false).expect("valid job");
            assert!(
                bad.event(&parse(&format!(
                    r#"{{"event":"mtp_round","base":4,"committed_prefix":9,"count":5,"accepted":4,"proposed":4,"head_calls":{hc},"prime_extra":{pe},"lookahead_anchor":true,"used_carried_anchor":false,"pending_anchor":true}}"#
                )))
                .is_err(),
                "malformed DFlash2 bypass pair ({hc}, {pe}) must be refused"
            );
        }
    }
    fn with(value: &Json, name: &str, replacement: Json) -> Json {
        let mut fields = value.object().unwrap().to_vec();
        fields.retain(|(key, _)| key != name.as_bytes());
        fields.push((name.as_bytes().to_vec(), replacement));
        Json::Object(fields)
    }

    #[test]
    fn compact_live_round_validates_overflow_before_publication() {
        let ready = parse(
            r#"{"event":"ready","live_gpu_lanes_v1":true,"mapped_weight_region_limit_bytes":0,"native_mtp_depth":7,"native_mtp_carry_scope":"http-generation-v2","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false}}"#,
        );
        let prior = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":4,"continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":4,"entropy_words":0},"native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":4,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let job = parse(
            r#"{"tokens":[],"generate":1,"reset":false,"stop_ids":[99],"mtp_generation":{"id":1,"begin":true,"remaining":8,"committed":0,"emitted":0,"pending":0,"remaining_compute":8,"total_budget":8}}"#,
        );
        let round = parse(
            r#"{"event":"mtp_round","base":4,"committed_prefix":7,"count":3,"accepted":2,"proposed":2,"lookahead_anchor":true,"used_carried_anchor":false,"pending_anchor":false}"#,
        );
        let token = parse(
            r#"{"event":"token","id":42,"entropy_words":0,"committed_prefix":7,"round_committed_prefix":7,"token_prefix":5}"#,
        );
        let done = parse(
            r#"{"event":"done","live_round":true,"mapped_weight_region_limit_bytes":0,"committed_prefix":7,"generated_ids":[42],"status":"length","finish_reason":"length","stop_id":null,"continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":7,"entropy_words":0},"native_mtp_generation":{"id":1,"active":true,"remaining":7,"pending":false,"committed":3,"emitted":1,"overflow":2,"remaining_compute":5,"total_budget":8,"continuation_allowed":true,"stop_queued":true,"stop_drained":false},"native_mtp_head_calls":2,"native_mtp_prime_calls":7,"native_mtp_rounds":1,"native_mtp_proposed":2,"native_mtp_accepted":2,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let finish = |response: &Json| {
            let mut reply = MtpWireReply::new(&ready, &prior, &job, false).unwrap();
            reply.event(&round).unwrap();
            reply.event(&token).unwrap();
            reply.finish(response)
        };
        finish(&done).expect("a queued stop in overflow is still active");
        let key = "native_mtp_generation";
        let generation = get(&done, key).unwrap();
        for field in [
            "id",
            "committed",
            "emitted",
            "overflow",
            "total_budget",
            "remaining_compute",
        ] {
            let wrong = with(generation, field, Json::integer(9));
            assert!(finish(&with(&done, key, wrong)).is_err(), "wrong {field}");
            let mut fields = generation.object().unwrap().to_vec();
            fields.retain(|(name, _)| name != field.as_bytes());
            let missing = with(&done, key, Json::Object(fields));
            assert!(finish(&missing).is_err(), "missing {field}");
        }
        let drained = with(generation, "stop_drained", Json::Bool(true));
        assert!(finish(&with(&done, key, drained)).is_err());
        assert!(finish(&with(&done, "live_round", Json::Bool(false))).is_err());

        // Draining the queued stop ends generation. Only full DONE is legal.
        let drain = parse(
            r#"{"tokens":[],"generate":3,"reset":false,"stop_ids":[99],"mtp_generation":{"id":1,"begin":false,"remaining":7,"committed":3,"emitted":1,"pending":2,"remaining_compute":5,"total_budget":8}}"#,
        );
        let terminal = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":7,"generated_ids":[43,99],"status":"stopped","finish_reason":"stop","stop_id":99,"continuation_allowed":false,"sampling":{"valid":true,"entropy_prefix":7,"entropy_words":0},"native_mtp_generation":{"id":1,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":2,"native_mtp_prime_calls":7,"native_mtp_rounds":1,"native_mtp_proposed":2,"native_mtp_accepted":2,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let finish_drain = |response: &Json| {
            let mut reply = MtpWireReply::new(&ready, &done, &drain, false).unwrap();
            for (id, position) in [(43, 6), (99, 7)] {
                let next = with(&token, "id", Json::integer(id));
                reply
                    .event(&with(&next, "token_prefix", Json::integer(position)))
                    .unwrap();
            }
            reply.finish(response)
        };
        finish_drain(&terminal).expect("full queued-stop drain");
        assert!(finish_drain(&with(&terminal, "live_round", Json::Bool(true))).is_err());
    }

    fn prefill_ready(capacity: u32, depth: u32, dense: &str, grouped: &str) -> Json {
        let full = depth == 7 || dense == "nax" || grouped == "nax";
        let priming = if full {
            capacity.min(2048)
        } else {
            capacity.min(512)
        };
        let attention = if depth == 7 { "split16" } else { "tiled128" };
        parse(&format!(
            r#"{{"event":"ready","maximum_generated_tokens":4096,"stack_execution":"direct","mapped_weight_region_limit_bytes":0,"native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":{capacity},"native_mtp_depth":{depth},"native_mtp_draft_attention":"{attention}","native_prefill_dense":"{dense}","native_prefill_grouped":"{grouped}","native_mtp_priming_batch_capacity":{priming},"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{{"id":0,"active":false,"remaining":0,"pending":false}},"native_mtp_head_calls":0,"native_mtp_prime_calls":0,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}}"#
        ))
    }

    #[test]
    fn split_mapping_requires_pack_v3_and_stays_fixed_across_packets() {
        let raw = prefill_ready(512, 2, "f32", "f32");
        let split = with(
            &raw,
            "mapped_weight_region_limit_bytes",
            Json::integer(4 << 30),
        );
        let pack = with(
            &with(&split, "derived_pack_schema", Json::integer(3)),
            "derived_pack_recipe",
            Json::from("tokspur-pack-v3"),
        );
        for candidate in [&raw, &pack] {
            validate_mtp_ready(candidate, "tiled128", true, 2).unwrap();
        }
        for invalid in [
            split,
            with(&pack, "derived_pack_schema", Json::integer(2)),
            with(&pack, "derived_pack_recipe", Json::from("tokspur-pack-v2")),
            with(&pack, "mapped_weight_region_limit_bytes", Json::integer(1)),
        ] {
            assert_eq!(
                validate_mtp_ready(&invalid, "tiled128", true, 2)
                    .unwrap_err()
                    .to_string(),
                "MTP unrelated prepared feature"
            );
        }
        let job = parse(
            r#"{"tokens":[65],"generate":0,"reset":true,"seed":44,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0}}"#,
        );
        let done = with(&pack, "event", Json::from("done"));
        assert_eq!(
            MtpWireReply::new(&pack, &raw, &job, false)
                .err()
                .unwrap()
                .to_string(),
            "MTP immutable preparation drift"
        );
        let mut reply = MtpWireReply::new(&pack, &pack, &job, false).unwrap();
        assert_eq!(
            reply
                .finish(&with(
                    &done,
                    "mapped_weight_region_limit_bytes",
                    Json::integer(0)
                ))
                .unwrap_err()
                .to_string(),
            "MTP immutable preparation drift"
        );
    }

    #[test]
    fn priming_metadata_tracks_internal_capacity_and_refuses_wrong_bounds() {
        for capacity in [512, 1024, 2048, 8192] {
            for (depth, dense, grouped) in [
                (2, "f32", "f32"),
                (2, "f16", "serial"),
                (2, "nax", "f32"),
                (2, "f32", "nax"),
                (3, "f32", "f32"),
                (3, "nax", "nax"),
                (7, "f32", "f32"),
            ] {
                let ready = prefill_ready(capacity, depth, dense, grouped);
                let attention = if depth == 7 { "split16" } else { "tiled128" };
                assert_eq!(mtp_input_packet(&ready).unwrap(), capacity);
                validate_mtp_ready(&ready, attention, true, depth).unwrap();
                let expected = integer(&ready, PRIMING_FIELDS[0]).unwrap();
                for wrong in [0, 1, 256, 512, 1024, 2048, 4096] {
                    if wrong != expected {
                        assert!(
                            mtp_input_packet(&with(
                                &ready,
                                PRIMING_FIELDS[0],
                                Json::integer(wrong)
                            ))
                            .is_err()
                        );
                    }
                }
                let max_bytes = if expected >= 1024 || dense == "nax" {
                    160u64 << 20
                } else {
                    32u64 << 20
                };
                for bytes in [0, max_bytes + 1] {
                    assert!(
                        mtp_input_packet(&with(&ready, PRIMING_FIELDS[1], Json::integer(bytes)))
                            .is_err()
                    );
                }
                assert!(
                    mtp_input_packet(&with(&ready, PRIMING_FIELDS[1], Json::integer(max_bytes)))
                        .is_ok()
                );
                for field in PRIMING_FIELDS {
                    let mut fields = ready.object().unwrap().to_vec();
                    fields.retain(|(name, _)| name != field.as_bytes());
                    assert!(mtp_input_packet(&Json::Object(fields)).is_err());
                    assert!(mtp_input_packet(&with(&ready, field, Json::Bool(false))).is_err());
                }
                assert!(
                    validate_mtp_ready(
                        &with(&ready, PRIMING_FIELDS[2], Json::integer(1)),
                        attention,
                        true,
                        depth
                    )
                    .is_err()
                );
                assert!(
                    mtp_input_packet(&with(
                        &ready,
                        "native_mtp_priming_batch_extra",
                        Json::integer(0)
                    ))
                    .is_err()
                );
            }
        }
        assert!(mtp_input_packet(&parse(r#"{"native_mtp_priming_batch_capacity":512}"#)).is_err());
    }

    #[test]
    fn plain_start_requires_a_fresh_greedy_target_and_four_distinct_frames() {
        let gen_ready = parse(
            r#"{"event":"ready","mapped_weight_region_limit_bytes":0,"agent_plain_start_v1":true,"native_mtp_depth":7,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false}}"#,
        );
        let gen_prior = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":4,"continuation_allowed":true,"sampling":{"temperature":0,"valid":true,"entropy_prefix":4,"entropy_words":0},"native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":4,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let gen_job = parse(
            r#"{"tokens":[],"generate":4,"stop_ids":[11,12],"plain_start_frames":[6,7,8,9],"reset":false,"mtp_generation":{"id":1,"begin":true,"remaining":4}}"#,
        );

        assert!(MtpWireReply::new(&gen_ready, &gen_prior, &gen_job, false).is_ok());
        for ids in ["[]", "[6,6,7,8]", "[6,7,8,12]", "[6,7,8,248320]"] {
            let job = with(&gen_job, "plain_start_frames", parse(ids));
            assert!(MtpWireReply::new(&gen_ready, &gen_prior, &job, false).is_err());
        }
        let sampled = with(
            &gen_prior,
            "sampling",
            with(
                gen_prior.find("sampling").unwrap().unwrap(),
                "temperature",
                parse("0.2"),
            ),
        );
        assert!(MtpWireReply::new(&gen_ready, &sampled, &gen_job, false).is_err());
        let old = with(&gen_ready, "agent_plain_start_v1", Json::Bool(false));
        assert!(MtpWireReply::new(&old, &gen_prior, &gen_job, false).is_err());
        let continued = with(
            &gen_job,
            "mtp_generation",
            parse(r#"{"id":1,"begin":false,"remaining":4}"#),
        );
        assert!(MtpWireReply::new(&gen_ready, &gen_prior, &continued, false).is_err());
    }

    #[test]
    fn batch_admission_requires_complete_isolated_answers() {
        let plan = parse(
            r#"{"max_tokens":2,"stop_ids":[7,8],"frame_ids":[10,11,12,13],"suffixes":[[1,2],[3]]}"#,
        );
        let valid = parse(
            r#"{"answers":[[1,2],[8]],"prefill_rows":3,"decode_rows":1,"submissions":2,"dispatches":128,"frame_reselections":1}"#,
        );
        assert!(validate_agent_batch(&plan, Some(&valid), false).is_ok());
        let longer = with(&plan, "max_tokens", Json::integer(5));
        let hit = parse(
            r#"{"answers":[[1,2,3,4,5],[8]],"prefill_rows":3,"decode_rows":4,"submissions":2,"dispatches":120,"frame_reselections":0,"proposed":3,"accepted":3,"replays":0,"discarded_rows":0}"#,
        );
        assert!(validate_agent_batch(&longer, Some(&hit), true).is_ok());
        assert!(validate_agent_batch(&longer, Some(&hit), false).is_err());
        let miss = parse(
            r#"{"answers":[[1,2,3,4,5],[8]],"prefill_rows":3,"decode_rows":4,"submissions":6,"dispatches":120,"frame_reselections":0,"proposed":2,"accepted":0,"replays":1,"discarded_rows":3}"#,
        );
        assert!(validate_agent_batch(&longer, Some(&miss), true).is_ok());
        for name in [
            "accepted",
            "proposed",
            "replays",
            "submissions",
            "discarded_rows",
        ] {
            assert!(
                validate_agent_batch(
                    &longer,
                    Some(&with(&miss, name, Json::integer(u64::MAX))),
                    true
                )
                .is_err()
            );
        }
        for ids in ["[]", "[1,1,2,3]", "[7,1,2,3]", "[10,11,12,248320]"] {
            assert!(
                validate_agent_batch(&with(&plan, "frame_ids", parse(ids)), None, false).is_err()
            );
        }
        let excess = with(&valid, "frame_reselections", Json::integer(4));
        assert!(validate_agent_batch(&plan, Some(&excess), false).is_err());
        for bad in [
            "[[11,2],[8]]",
            "[[1,13],[8]]",
            "[[1,2]]",
            "[[7,2],[8]]",
            "[[1],[8]]",
            "[[1,2],[8,9]]",
            "[[1,248320],[8]]",
        ] {
            let broken = with(&valid, "answers", parse(bad));
            assert!(validate_agent_batch(&plan, Some(&broken), false).is_err());
        }
        for name in ["prefill_rows", "decode_rows", "submissions", "dispatches"] {
            assert!(
                validate_agent_batch(&plan, Some(&with(&valid, name, Json::integer(0))), false)
                    .is_err()
            );
        }
        for tails in ["[[],[1]]", "[[1]]", "[[248320],[1]]"] {
            assert!(
                validate_agent_batch(&with(&plan, "suffixes", parse(tails)), None, false).is_err()
            );
        }
    }

    #[test]
    fn live_prompt_retention_requires_negotiated_final_dflash2_prefill() {
        let mut ready = prefill_ready(2048, 7, "nax", "nax");
        for (name, value) in [
            ("native_drafter", Json::from("dflash2")),
            ("native_mtp_carry_scope", Json::from("http-generation-v2")),
            ("native_prefill_output_policy", Json::from("final-input-v1")),
            ("prompt_retry_v1", Json::Bool(true)),
            ("transient_verifier_v1", Json::Bool(true)),
        ] {
            ready = with(&ready, name, value);
        }
        let live = with(&ready, "live_prompt_points", Json::Bool(true));
        let plain = parse(
            r#"{"tokens":[42,43],"generate":0,"reset":true,"prefill_final":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":123}"#,
        );
        let job = with(&plain, "retain_live_prompt", Json::Bool(true));
        assert!(validate_live_prompt_points(&ready, false).is_ok());
        assert!(validate_live_prompt_points(&live, false).is_err());
        assert!(MtpWireReply::new(&ready, &ready, &plain, false).is_ok());
        assert!(MtpWireReply::new(&live, &live, &plain, false).is_ok());
        assert!(MtpWireReply::new(&live, &live, &job, false).is_ok());
        assert!(MtpWireReply::new(&ready, &ready, &job, false).is_err());
        for (name, value) in [
            ("live_prompt_points", Json::Bool(false)),
            ("live_prompt_points", Json::integer(1)),
            ("native_drafter", Json::from("mtp")),
            ("native_mtp_carry_scope", Json::from("http-generation-v1")),
        ] {
            let bad = with(&live, name, value);
            assert!(MtpWireReply::new(&bad, &bad, &job, false).is_err());
        }
        for (name, value) in [
            ("retain_live_prompt", Json::Bool(false)),
            ("retain_live_prompt", Json::integer(1)),
            ("prefill_final", Json::Bool(false)),
            ("lane_prompt", parse("[42,43,44]")),
            ("retry_prompt", Json::Bool(false)),
            ("agent_batch", Json::Null),
            ("transient_verifier", Json::Bool(true)),
            ("tokens", Json::Array(vec![])),
            ("generate", Json::integer(1)),
            (
                "sampling",
                parse(r#"{"temperature":1,"top_k":0,"top_p":1,"min_p":0}"#),
            ),
        ] {
            let bad = with(&job, name, value);
            assert!(MtpWireReply::new(&live, &live, &bad, false).is_err());
        }
        let missing_final = parse(
            r#"{"tokens":[42],"generate":0,"reset":true,"retain_live_prompt":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":123}"#,
        );
        assert!(MtpWireReply::new(&live, &live, &missing_final, false).is_err());
        let mut previous = with(&live, "event", Json::from("done"));
        previous = with(&previous, "committed_prefix", Json::integer(512));
        previous = with(
            &previous,
            "sampling",
            parse(r#"{"temperature":0,"valid":true,"entropy_prefix":512,"entropy_words":0}"#),
        );
        let append = parse(
            r#"{"tokens":[43],"generate":0,"reset":false,"prefill_final":true,"retain_live_prompt":true}"#,
        );
        assert!(MtpWireReply::new(&live, &previous, &append, false).is_ok());
    }

    const COPY_FIELDS: [&str; 3] = [
        "live_inherited",
        "live_target_copy_bytes",
        "live_draft_copy_bytes",
    ];

    fn child_prefill() -> (Json, Json, Json) {
        let mut ready = prefill_ready(2048, 7, "nax", "nax");
        for (name, value) in [
            ("native_drafter", Json::from("dflash2")),
            ("native_mtp_carry_scope", Json::from("http-generation-v2")),
            ("native_prefill_output_policy", Json::from("final-input-v1")),
            ("context_length", Json::integer(32_768)),
            ("live_prompt_points", Json::Bool(true)),
            ("live_gpu_lanes_v1", Json::Bool(true)),
            ("live_prefill_plan_v2", Json::Bool(true)),
            ("live_prompt_forks_v1", Json::Bool(true)),
        ] {
            ready = with(&ready, name, value);
        }
        let job = parse(
            r#"{"tokens":[42,43],"generate":0,"reset":true,"prefill_final":true,"live_inherited":2057,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":123}"#,
        );
        let mut done = with(&ready, "event", Json::from("done"));
        for (name, value) in [
            ("committed_prefix", Json::integer(2059)),
            ("generated_ids", Json::Array(vec![])),
            (
                "sampling",
                parse(r#"{"valid":true,"seed":123,"entropy_prefix":2059,"entropy_words":0}"#),
            ),
            ("continuation_allowed", Json::Bool(true)),
            ("status", Json::from("prefilled")),
            ("native_mtp_prime_calls", Json::integer(2)),
            ("live_inherited", Json::integer(2057)),
            ("live_target_copy_bytes", Json::integer(4096)),
            ("live_draft_copy_bytes", Json::integer(8192)),
            ("checkpoint_restored_tokens", Json::integer(0)),
            ("replayed_input_tokens", Json::integer(2)),
        ] {
            done = with(&done, name, value);
        }
        (ready, job, done)
    }

    fn without(value: &Json, name: &str) -> Json {
        let mut fields = value.object().unwrap().to_vec();
        fields.retain(|(key, _)| key != name.as_bytes());
        Json::Object(fields)
    }

    #[test]
    fn suffix_stages_are_optional_and_require_negotiated_prompt_forks() {
        let (ready, _, _) = child_prefill();
        let validate = |ready: &Json| validate_mtp_ready(ready, "split16", true, 7);
        validate(&ready).unwrap();
        let staged = with(&ready, "live_suffix_stages_v1", Json::Bool(true));
        validate(&staged).unwrap();
        assert!(validate(&without(&staged, "live_prompt_forks_v1")).is_err());
        for value in [Json::Bool(false), Json::integer(1), Json::Null] {
            assert!(validate(&with(&ready, "live_suffix_stages_v1", value)).is_err());
        }
    }

    #[test]
    fn page_restore_is_optional_and_requires_a_live_prefill_worker() {
        let (ready, _, _) = child_prefill();
        let validate = |ready: &Json| validate_mtp_ready(ready, "split16", true, 7);
        validate(&ready).unwrap();
        let pages = with(&ready, "live_page_restore_v1", Json::Bool(true));
        validate(&pages).unwrap();
        validate(&with(&pages, "live_page_reservations_v1", Json::Bool(true))).unwrap();
        assert!(validate(&with(&ready, "live_page_reservations_v1", Json::Bool(true))).is_err());
        for name in [
            "live_prompt_forks_v1",
            "live_prompt_points",
            "live_gpu_lanes_v1",
            "live_prefill_plan_v2",
            "native_prefill_output_policy",
            "context_length",
        ] {
            assert!(validate(&without(&pages, name)).is_err(), "{name}");
        }
        for value in [Json::Bool(false), Json::integer(1), Json::Null] {
            assert!(validate(&with(&pages, "live_page_reservations_v1", value.clone())).is_err());
            assert!(validate(&with(&ready, "live_page_restore_v1", value)).is_err());
        }
    }

    #[test]
    fn live_child_requires_negotiated_greedy_suffix_reset() {
        let (ready, job, done) = child_prefill();
        let mut reply = MtpWireReply::new(&ready, &ready, &job, false).unwrap();
        reply.finish(&done).unwrap();
        assert_eq!(reply.restored_input_tokens().unwrap(), 0);
        assert_eq!(reply.lane_restored_prefix().unwrap(), 0);
        assert!(MtpWireReply::new(&ready, &ready, &job, true).is_err());
        for name in [
            "live_prompt_forks_v1",
            "live_prompt_points",
            "live_prefill_plan_v2",
            "live_gpu_lanes_v1",
            "native_prefill_output_policy",
            "context_length",
        ] {
            let old = without(&ready, name);
            assert!(
                MtpWireReply::new(&old, &old, &job, false).is_err(),
                "{name}"
            );
        }
        for (name, value) in [
            ("live_inherited", Json::integer(0)),
            ("live_inherited", Json::integer(u64::MAX)),
            ("live_inherited", Json::integer(32_765)),
            ("reset", Json::Bool(false)),
            (
                "sampling",
                parse(r#"{"temperature":1,"top_k":0,"top_p":1,"min_p":0}"#),
            ),
            ("lane_prompt", parse("[42,43,44]")),
            ("lane_inherit_seed", Json::Bool(true)),
            ("retain_live_prompt", Json::Bool(true)),
            ("stop_ids", parse("[1]")),
        ] {
            let bad = with(&job, name, value);
            assert!(
                MtpWireReply::new(&ready, &done, &bad, false).is_err(),
                "{name}"
            );
        }
        let missing = without(&job, "prefill_final");
        assert!(MtpWireReply::new(&ready, &ready, &missing, false).is_err());
        let busy = with(
            &done,
            "native_mtp_generation",
            parse(r#"{"id":3,"active":true,"remaining":1,"pending":true}"#),
        );
        assert!(MtpWireReply::new(&ready, &busy, &job, false).is_err());
        let last = with(&job, "live_inherited", Json::integer(32_764));
        assert!(MtpWireReply::new(&ready, &ready, &last, false).is_ok());
        let truncated = with(&last, "prefill_final", Json::Bool(false));
        assert!(MtpWireReply::new(&ready, &ready, &truncated, false).is_err());
    }

    #[test]
    fn live_child_verifies_copy_and_charges_only_the_suffix() {
        let (ready, job, done) = child_prefill();
        let check =
            |response: &Json| MtpWireReply::new(&ready, &ready, &job, false)?.finish(response);
        for name in COPY_FIELDS {
            assert!(check(&without(&done, name)).is_err(), "{name}");
            assert!(
                check(&with(&done, name, Json::integer(0))).is_err(),
                "{name}"
            );
        }
        for (name, value) in [
            ("live_inherited", Json::integer(2056)),
            ("committed_prefix", Json::integer(2)),
            ("native_mtp_prime_calls", Json::integer(2059)),
            ("checkpoint_ssd_restored", Json::Bool(true)),
            ("checkpoint_reuse", Json::from("restored")),
            ("replayed_input_tokens", Json::integer(2059)),
            (
                "native_mtp_generation",
                with(
                    get(&done, "native_mtp_generation").unwrap(),
                    "id",
                    Json::integer(1),
                ),
            ),
        ] {
            assert!(check(&with(&done, name, value)).is_err(), "{name}");
        }
        let hit = with(&done, "checkpoint_restored_tokens", Json::integer(2));
        assert!(check(&with(&hit, "replayed_input_tokens", Json::integer(0))).is_err());
        for (name, value) in [("entropy_prefix", 2), ("entropy_words", 1), ("seed", 42)] {
            let bad = with(get(&done, "sampling").unwrap(), name, Json::integer(value));
            assert!(check(&with(&done, "sampling", bad)).is_err(), "{name}");
        }
    }

    #[test]
    fn live_child_suffix_continues_without_a_second_copy() {
        let (ready, job, done) = child_prefill();
        let first = with(&job, "prefill_final", Json::Bool(false));
        let partial = with(&done, "continuation_allowed", Json::Bool(false));
        // A recycled destination keeps its counters. Its old committed
        // prefix must not set the base of the new child.
        let prior = with(&done, "committed_prefix", Json::integer(77));
        let partial = with(&partial, "native_mtp_prime_calls", Json::integer(4));
        MtpWireReply::new(&ready, &prior, &first, false)
            .unwrap()
            .finish(&partial)
            .unwrap();
        let append = parse(r#"{"tokens":[44,45],"generate":0,"reset":false,"prefill_final":true}"#);
        let mut end = with(&partial, "native_mtp_prime_calls", Json::integer(6));
        for name in COPY_FIELDS {
            end = without(&end, name);
        }
        end = with(&end, "continuation_allowed", Json::Bool(true));
        end = with(&end, "committed_prefix", Json::integer(2061));
        let sample = with(
            get(&end, "sampling").unwrap(),
            "entropy_prefix",
            Json::integer(2061),
        );
        end = with(&end, "sampling", sample);
        let finish =
            |response: &Json| MtpWireReply::new(&ready, &partial, &append, false)?.finish(response);
        finish(&end).unwrap();
        for name in COPY_FIELDS {
            assert!(
                finish(&with(&end, name, Json::integer(1))).is_err(),
                "{name}"
            );
        }
    }

    #[test]
    fn ordinary_prefill_rejects_unsolicited_child_receipts() {
        let (ready, job, mut done) = child_prefill();
        let ready = without(&ready, "live_prompt_forks_v1");
        let job = without(&job, "live_inherited");
        for name in COPY_FIELDS {
            done = without(&done, name);
        }
        done = without(&done, "live_prompt_forks_v1");
        done = with(&done, "committed_prefix", Json::integer(2));
        done = with(
            &done,
            "sampling",
            parse(r#"{"valid":true,"seed":123,"entropy_prefix":2,"entropy_words":0}"#),
        );
        let check = |reply: &Json| MtpWireReply::new(&ready, &ready, &job, false)?.finish(reply);
        check(&done).unwrap();
        for name in COPY_FIELDS {
            assert!(
                check(&with(&done, name, Json::integer(1))).is_err(),
                "{name}"
            );
        }
    }

    #[test]
    fn lane_prompt_admits_only_a_parked_restore_inside_the_named_prompt() {
        let ready = prefill_ready(2048, 2, "f32", "f32");
        let fresh = r#""generate":0,"reset":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":0"#;
        let job = parse(&format!(
            r#"{{"tokens":[42,43],"lane_prompt":[42,43,44,45,46,47],{fresh}}}"#
        ));
        let done_at = |prefix: u64, continuation: bool, lane: Option<u64>| {
            let mut done = with(&ready, "event", Json::from("done"));
            for (name, value) in [
                ("committed_prefix", Json::integer(prefix)),
                ("generated_ids", Json::Array(vec![])),
                (
                    "sampling",
                    parse(&format!(
                        r#"{{"valid":true,"entropy_prefix":{prefix},"entropy_words":0}}"#
                    )),
                ),
                ("continuation_allowed", Json::Bool(continuation)),
                ("status", Json::from("prefilled")),
                (PRIMING_FIELDS[2], Json::integer(1)),
                // Two reset inputs prime one MTP row at depth 2.
                (
                    "native_mtp_prime_calls",
                    Json::integer(integer(&ready, "native_mtp_prime_calls").unwrap() + 1),
                ),
            ] {
                done = with(&done, name, value);
            }
            if let Some(length) = lane {
                done = with(&done, "lane_restored_prefix", Json::integer(length));
            }
            done
        };
        // No restore: the packet commits as usual.
        let mut reply = MtpWireReply::new(&ready, &ready, &job, false).unwrap();
        reply.finish(&done_at(2, true, None)).unwrap();
        assert_eq!(reply.lane_restored_prefix().unwrap(), 0);
        // A parked lane of five tokens restores past the packet and leaves the prompt's last token to prefill.
        let mut reply = MtpWireReply::new(&ready, &ready, &job, false).unwrap();
        reply.finish(&done_at(5, false, Some(5))).unwrap();
        assert_eq!(reply.lane_restored_prefix().unwrap(), 5);
        for bad in [
            done_at(6, false, Some(6)), // covers the whole prompt
            done_at(5, true, Some(5)),  // claims logits it cannot have
            done_at(4, false, Some(5)), // prefix differs from the claim
            done_at(2, false, Some(2)), // no jump past the packet
        ] {
            let mut reply = MtpWireReply::new(&ready, &ready, &job, false).unwrap();
            assert!(reply.finish(&bad).is_err());
        }
        // A restore claim needs a lane prompt.
        let plain = parse(&format!(r#"{{"tokens":[42,43],{fresh}}}"#));
        let mut reply = MtpWireReply::new(&ready, &ready, &plain, false).unwrap();
        assert!(reply.finish(&done_at(5, false, Some(5))).is_err());
        let opted_in = with(&job, "lane_inherit_seed", Json::Bool(true));
        let mut hit = done_at(5, false, Some(5));
        let sampled = with(get(&hit, "sampling").unwrap(), "seed", Json::integer(0));
        for (key, value) in [
            ("checkpoint_restored_tokens", Json::integer(2)),
            ("replayed_input_tokens", Json::integer(0)),
            ("lane_restored_tokens", Json::integer(5)),
            ("lane_seed", Json::integer(0)),
            ("sampling", sampled),
        ] {
            hit = with(&hit, key, value);
        }
        let check = |job, done: &Json| {
            let mut reply = MtpWireReply::new(&ready, &ready, job, false).unwrap();
            reply.finish(done)?;
            reply.lane_seed()
        };
        assert_eq!(check(&opted_in, &hit).unwrap(), Some(0));
        assert!(check(&job, &hit).is_err()); // same seed, no opt-in
        assert!(check(&opted_in, &done_at(5, false, Some(5))).is_err());
        for (key, value) in [
            ("lane_seed", Json::Null),
            ("lane_seed", Json::integer(1)),
            ("lane_restored_tokens", Json::integer(0)),
            ("lane_restored_tokens", Json::integer(1)),
            ("lane_restored_tokens", Json::integer(4)),
            ("lane_restored_tokens", Json::integer(6)),
        ] {
            assert!(check(&opted_in, &with(&hit, key, value)).is_err());
        }
        let short = done_at(2, true, None);
        for (field, value) in [
            ("lane_seed", Json::integer(0)),
            ("lane_restored_tokens", Json::integer(1)),
        ] {
            assert!(check(&opted_in, &with(&short, field, value)).is_err());
        }
        for malformed in [Json::Bool(false), Json::Null, Json::integer(1)] {
            let bad = with(&job, "lane_inherit_seed", malformed);
            assert!(MtpWireReply::new(&ready, &ready, &bad, false).is_err());
        }
        let temp = with(&opted_in, "transient_verifier", Json::Bool(true));
        let negotiated = with(&ready, "transient_verifier_v1", Json::Bool(true));
        assert!(MtpWireReply::new(&ready, &ready, &temp, false).is_err());
        assert!(MtpWireReply::new(&negotiated, &negotiated, &temp, false).is_ok());
        for invalid in [
            with(&temp, "retry_prompt", Json::Bool(true)),
            with(&opted_in, "transient_verifier", Json::Bool(false)),
        ] {
            assert!(MtpWireReply::new(&negotiated, &negotiated, &invalid, false).is_err());
        }
        // A complete jump must restore logits with a new sampling stream.
        let retry = with(&opted_in, "retry_prompt", Json::Bool(false));
        assert!(MtpWireReply::new(&ready, &ready, &retry, false).is_err());
        let capable = with(&ready, "prompt_retry_v1", Json::Bool(true));
        let mut exact = done_at(6, true, Some(6));
        let sampling = with(get(&exact, "sampling").unwrap(), "seed", Json::integer(0));
        for (key, value) in [
            ("checkpoint_restored_tokens", Json::integer(2)),
            ("replayed_input_tokens", Json::integer(0)),
            ("exact_prompt_logits", Json::Bool(true)),
            ("logits_available", Json::Bool(true)),
            ("sampling", sampling.clone()),
        ] {
            exact = with(&exact, key, value);
        }
        let restore = |request, done: &Json| {
            let mut reply = MtpWireReply::new(&capable, &capable, request, false).unwrap();
            reply.finish(done)?;
            reply.lane_restored_prefix()
        };
        assert_eq!(restore(&retry, &exact).unwrap(), 6);
        let single = with(&plain, "retry_prompt", Json::Bool(true));
        let mut full_packet = done_at(2, true, None);
        for key in [
            "checkpoint_restored_tokens",
            "replayed_input_tokens",
            "exact_prompt_logits",
            "logits_available",
        ] {
            full_packet = with(&full_packet, key, get(&exact, key).unwrap().clone());
        }
        let fresh_sampling = with(&sampling, "entropy_prefix", Json::integer(2));
        full_packet = with(&full_packet, "sampling", fresh_sampling);
        assert_eq!(restore(&single, &full_packet).unwrap(), 0);
        assert!(restore(&retry, &full_packet).is_err());
        assert!(restore(&single, &exact).is_err());
        assert!(restore(&opted_in, &exact).is_err());
        for (key, value) in [
            ("exact_prompt_logits", Json::Bool(false)),
            ("logits_available", Json::Bool(false)),
            ("lane_restored_prefix", Json::integer(5)),
            ("checkpoint_restored_tokens", Json::integer(1)),
            ("continuation_allowed", Json::Bool(false)),
            ("lane_seed", Json::integer(0)),
            ("sampling", with(&sampling, "seed", Json::integer(1))),
            (
                "sampling",
                with(&sampling, "entropy_words", Json::integer(1)),
            ),
        ] {
            assert!(restore(&retry, &with(&exact, key, value)).is_err(), "{key}");
        }
        // The lane prompt must extend its own fresh packet.
        for bad in [
            format!(r#"{{"tokens":[42,43],"lane_prompt":[42,43],{fresh}}}"#),
            format!(r#"{{"tokens":[42,43],"lane_prompt":[42,9,44],{fresh}}}"#),
            r#"{"tokens":[42],"generate":0,"reset":false,"lane_prompt":[42,43]}"#.to_owned(),
        ] {
            assert!(
                MtpWireReply::new(&ready, &ready, &parse(&bad), false).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn prefill_reply_refuses_metadata_drift_and_submit_counter_rewind() {
        let ready = prefill_ready(2048, 2, "f32", "f32");
        let job = parse(
            r#"{"tokens":[42],"generate":0,"reset":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":0}"#,
        );
        let mut done = with(&ready, "event", Json::from("done"));
        for (name, value) in [
            ("committed_prefix", Json::integer(1)),
            ("generated_ids", Json::Array(vec![])),
            (
                "sampling",
                parse(r#"{"valid":true,"entropy_prefix":1,"entropy_words":0}"#),
            ),
            ("continuation_allowed", Json::Bool(true)),
            ("status", Json::from("prefilled")),
            (PRIMING_FIELDS[2], Json::integer(1)),
        ] {
            done = with(&done, name, value);
        }
        MtpWireReply::new(&ready, &ready, &job, false)
            .unwrap()
            .finish(&done)
            .unwrap();
        for (field, changed) in [
            (PRIMING_FIELDS[0], Json::integer(2048)),
            (PRIMING_FIELDS[1], Json::integer(2048)),
            ("native_mtp_input_packet_max", Json::integer(1024)),
            ("native_prefill_dense", Json::from("f16")),
            ("native_prefill_grouped_kernel", Json::from("unexpected")),
        ] {
            assert!(
                MtpWireReply::new(&ready, &with(&ready, field, changed.clone()), &job, false)
                    .is_err()
            );
            assert!(
                MtpWireReply::new(&ready, &ready, &job, false)
                    .unwrap()
                    .finish(&with(&done, field, changed))
                    .is_err()
            );
        }
        let previous = with(&done, PRIMING_FIELDS[2], Json::integer(2));
        assert!(
            MtpWireReply::new(&ready, &previous, &job, false)
                .unwrap()
                .finish(&done)
                .is_err()
        );
    }

    #[test]
    fn worker_error_event_surfaces_message_during_prefill_and_generation() {
        let ready = prefill_ready(2048, 2, "f32", "f32");
        let prefill_job = parse(
            r#"{"tokens":[42],"generate":0,"reset":true,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0},"seed":0}"#,
        );
        let err_event = parse(r#"{"event":"error","message":"memory pressure exceeded"}"#);
        let mut prefill_reply = MtpWireReply::new(&ready, &ready, &prefill_job, false).unwrap();
        let err = prefill_reply.event(&err_event).unwrap_err();
        assert_eq!(
            err,
            MtpWireError::WorkerError("memory pressure exceeded".to_owned())
        );
        assert_eq!(err.to_string(), "memory pressure exceeded");

        let gen_ready = parse(
            r#"{"event":"ready","mapped_weight_region_limit_bytes":0,"native_mtp_depth":7,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false}}"#,
        );
        let gen_prior = parse(
            r#"{"event":"done","mapped_weight_region_limit_bytes":0,"committed_prefix":4,"continuation_allowed":true,"sampling":{"valid":true,"entropy_prefix":4,"entropy_words":0},"native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":4,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0}"#,
        );
        let gen_job = parse(
            r#"{"tokens":[],"generate":4,"reset":false,"mtp_generation":{"id":1,"begin":true,"remaining":4}}"#,
        );
        let mut gen_reply = MtpWireReply::new(&gen_ready, &gen_prior, &gen_job, false).unwrap();
        let gen_err = gen_reply.event(&err_event).unwrap_err();
        assert_eq!(
            gen_err,
            MtpWireError::WorkerError("memory pressure exceeded".to_owned())
        );
    }

    #[test]
    fn mtp_input_packet_admits_depth_one_tiled128_and_depth_seven_split16() {
        let depth1 = prefill_ready(512, 1, "nax", "f32");
        assert_eq!(mtp_input_packet(&depth1).unwrap(), 512);
        validate_mtp_ready(&depth1, "tiled128", true, 1).unwrap();
        let bad_depth1_attn = with(&depth1, "native_mtp_draft_attention", Json::from("serial"));
        assert!(mtp_input_packet(&bad_depth1_attn).is_err());

        let dflash = prefill_ready(512, 7, "nax", "f32");
        assert_eq!(mtp_input_packet(&dflash).unwrap(), 512);
        validate_mtp_ready(&dflash, "split16", true, 7).unwrap();
    }
}

#[cfg(test)]
#[path = "measured_observation_tests.rs"]
mod measured_observation_tests;
