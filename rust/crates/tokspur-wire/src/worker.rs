//! One persistent owned target, ported one to one from `native/src/owned_worker.cpp`.
//!
//! Fixed argv and one command in flight. Each admitted command performs at most one model step (one input OR one output), or in private V8 mode at most eight inputs OR eight outputs. Cancellation drains that command before reporting; the next request must explicitly reset. EOF, malformed framing and uncertain failures kill/drain the child, invalidate admission and never trigger restart, fallback or retry. Reentrant use is impossible: `request` takes `&mut self`.

use std::collections::BTreeSet;
use std::ffi::CString;
use std::fmt;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokspur_json::{Json, JsonError, JsonLimits, Kind, from_chars_f64, parse_json_limited};
use tokspur_sys::fd::{self as sysfd, PairError};
use tokspur_sys::process::{self, GuardianFds, GuardianPlan};
use tokspur_sys::{EAGAIN, EINTR, POLLIN, POLLNVAL, POLLOUT, PollFd, SIGKILL};

#[cfg(feature = "verify8")]
use crate::verify8::{Verify8Context, Verify8Error, Verify8Reply};

const LINE_LIMIT: usize = 1024 * 1024;
const EXTENDED_LINE_LIMIT: usize = 4 * LINE_LIMIT;
const STDERR_LIMIT: usize = 64 * 1024;
const POLL_SLICE_MS: i32 = 25;

/// Pace between drained commands so the model retains its packet and state semantics.
#[derive(Default)]
struct BurstPacing {
    outstanding: Option<(Instant, Duration)>,
}

impl BurstPacing {
    // At 60% duty, each three seconds of work incur two seconds of debt.
    const BURST_SLACK: Duration = Duration::from_nanos(28_000_000_000 * 2 / 3);

    fn debt_at(&self, now: Instant) -> Duration {
        self.outstanding.map_or(Duration::ZERO, |(end, debt)| {
            debt.saturating_sub(now.saturating_duration_since(end))
        })
    }

    fn delay_at(&self, now: Instant) -> Duration {
        self.debt_at(now).saturating_sub(Self::BURST_SLACK)
    }

    fn charge(&mut self, started: Instant, ended: Instant) {
        let elapsed = ended.saturating_duration_since(started);
        let debt = self.debt_at(started);
        self.outstanding = Some((ended, debt.saturating_add(elapsed.saturating_mul(2) / 3)));
    }
}

/// `WorkerError` / `WorkerCancelled`, plus the C++ `FormatError` paths that escape `request` unconverted.
pub enum WorkerError {
    /// `WorkerError`: refused, failed or ambiguous without an inner system/codec error.
    Refused(&'static str),
    HostMemoryPressure,
    StartupOutput {
        source: Box<WorkerError>,
        stderr: Vec<u8>,
    },
    /// `WorkerError`: pipe or socketpair creation/securing failed.
    Channel {
        create: &'static str,
        source: PairError,
    },
    /// `WorkerError`: guardian `fork` failed.
    GuardianLaunch(std::io::Error),
    /// `WorkerError`: `make_nonblocking` failed on a parent pipe/socket.
    PipeConfigure(std::io::Error),
    /// `WorkerError`: reading the guardian status pipe failed.
    StatusPipeRead(std::io::Error),
    /// `WorkerError`: reading worker stdout or stderr failed.
    PipeRead(std::io::Error),
    /// `WorkerError`: `poll` on worker descriptors failed.
    Poll(std::io::Error),
    /// `WorkerError`: sending a control byte to the guardian failed.
    ControlSend(std::io::Error),
    /// `WorkerError`: parsing a worker output line as JSON failed.
    MalformedReply(JsonError),
    /// `WorkerError`: startup configuration failed with an inner cause.
    StartupConfig(Box<dyn std::error::Error + Send + Sync>),
    /// `WorkerError`: MTP readiness validation failed during startup.
    MtpReady(crate::mtp_wire::MtpWireError),
    /// `WorkerError`: command encoding/admission failed before submission.
    EncodeBeforeSubmit(Box<WorkerError>),
    /// `WorkerError`: cancellation probe failed before submission.
    CancelProbe(CallbackFailed),
    /// `WorkerError`: MTP command validation failed before submission.
    MtpBeforeSubmit(crate::mtp_wire::MtpWireError),
    /// `WorkerError`: submitted command failed or became ambiguous; worker invalidated.
    CommandInvalidated(Option<Box<dyn std::error::Error + Send + Sync>>),
    /// `WorkerCancelled`: cancelled before submission or after a drain.
    Cancelled(&'static str),
    /// A JSON accessor refused the command before the submission guard.
    Json(JsonError),
    /// V8 admission refused the command before submission.
    #[cfg(feature = "verify8")]
    Admission(Verify8Error),
    /// MTP admission refused the command.
    Mtp(crate::mtp_wire::MtpWireError),
}

impl fmt::Debug for WorkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StartupOutput { stderr, .. } => formatter
                .debug_struct("StartupOutput")
                .field("bytes", &stderr.len())
                .finish_non_exhaustive(),
            Self::Refused(reason) => formatter.debug_tuple("Refused").field(reason).finish(),
            Self::HostMemoryPressure => formatter.write_str("HostMemoryPressure"),
            Self::Channel { create, .. } => formatter
                .debug_struct("Channel")
                .field("create", create)
                .field("source", &"[redacted]")
                .finish(),
            Self::GuardianLaunch(_) => formatter.write_str("GuardianLaunch([redacted])"),
            Self::PipeConfigure(_) => formatter.write_str("PipeConfigure([redacted])"),
            Self::StatusPipeRead(_) => formatter.write_str("StatusPipeRead([redacted])"),
            Self::PipeRead(_) => formatter.write_str("PipeRead([redacted])"),
            Self::Poll(_) => formatter.write_str("Poll([redacted])"),
            Self::ControlSend(_) => formatter.write_str("ControlSend([redacted])"),
            Self::MalformedReply(_) => formatter.write_str("MalformedReply([redacted])"),
            Self::StartupConfig(_) => formatter.write_str("StartupConfig([redacted])"),
            Self::MtpReady(_) => formatter.write_str("MtpReady([redacted])"),
            Self::EncodeBeforeSubmit(_) => formatter.write_str("EncodeBeforeSubmit([redacted])"),
            Self::CancelProbe(_) => formatter.write_str("CancelProbe(CallbackFailed)"),
            Self::MtpBeforeSubmit(_) => formatter.write_str("MtpBeforeSubmit([redacted])"),
            Self::CommandInvalidated(Some(_)) => {
                formatter.write_str("CommandInvalidated(Some([redacted]))")
            }
            Self::CommandInvalidated(None) => formatter.write_str("CommandInvalidated(None)"),
            Self::Cancelled(reason) => formatter.debug_tuple("Cancelled").field(reason).finish(),
            Self::Json(error) => formatter.debug_tuple("Json").field(error).finish(),
            #[cfg(feature = "verify8")]
            Self::Admission(error) => formatter.debug_tuple("Admission").field(error).finish(),
            Self::Mtp(error) => formatter.debug_tuple("Mtp").field(error).finish(),
        }
    }
}

impl fmt::Display for WorkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StartupOutput { source, .. } => source.fmt(formatter),
            Self::Refused(reason) | Self::Cancelled(reason) => formatter.write_str(reason),
            Self::HostMemoryPressure => {
                formatter.write_str("generation stopped because of host memory pressure")
            }
            Self::Channel { create, source } => formatter.write_str(match source {
                PairError::Create(_) => create,
                PairError::Secure(_) => "cannot secure worker pipe descriptor",
                PairError::NoSigpipe(_) => "cannot suppress local control-stream SIGPIPE",
            }),
            Self::GuardianLaunch(_) => formatter.write_str("cannot launch owned worker guardian"),
            Self::PipeConfigure(_) => formatter.write_str("cannot configure bounded worker pipe"),
            Self::StatusPipeRead(_) => formatter.write_str("worker guardian status pipe failed"),
            Self::PipeRead(_) => formatter.write_str("owned worker pipe read failed"),
            Self::Poll(_) => formatter.write_str("owned worker poll failed"),
            Self::ControlSend(_) => formatter.write_str("owned guardian control channel failed"),
            Self::MalformedReply(_) => formatter.write_str("owned worker emitted malformed JSON"),
            Self::StartupConfig(_) => {
                formatter.write_str("owned worker startup configuration failed")
            }
            Self::MtpReady(_) => formatter.write_str("MTP startup readiness validation failed"),
            Self::EncodeBeforeSubmit(_) => {
                formatter.write_str("owned worker encoding refused before submission")
            }
            Self::CancelProbe(_) => {
                formatter.write_str("owned cancellation probe failed before submission")
            }
            Self::MtpBeforeSubmit(_) => {
                formatter.write_str("MTP command refused before submission")
            }
            Self::CommandInvalidated(Some(source))
                if source
                    .downcast_ref::<crate::mtp_wire::MtpWireError>()
                    .is_some() =>
            {
                write!(
                    formatter,
                    "owned command failed or became ambiguous; worker invalidated without retry: {source}"
                )
            }
            Self::CommandInvalidated(_) => formatter.write_str(
                "owned command failed or became ambiguous; worker invalidated without retry",
            ),
            Self::Json(error) => error.fmt(formatter),
            #[cfg(feature = "verify8")]
            Self::Admission(error) => error.fmt(formatter),
            Self::Mtp(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for WorkerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::StartupOutput { source, .. } => Some(source.as_ref()),
            Self::Channel { source, .. } => Some(source),
            Self::GuardianLaunch(error)
            | Self::PipeConfigure(error)
            | Self::StatusPipeRead(error)
            | Self::PipeRead(error)
            | Self::Poll(error)
            | Self::ControlSend(error) => Some(error),
            Self::MalformedReply(error) | Self::Json(error) => Some(error),
            Self::StartupConfig(error) => Some(error.as_ref()),
            Self::MtpReady(error) | Self::MtpBeforeSubmit(error) | Self::Mtp(error) => Some(error),
            Self::EncodeBeforeSubmit(error) => Some(error.as_ref()),
            Self::CancelProbe(error) => Some(error),
            Self::CommandInvalidated(Some(error)) => Some(error.as_ref()),
            #[cfg(feature = "verify8")]
            Self::Admission(error) => Some(error),
            Self::Refused(_)
            | Self::Cancelled(_)
            | Self::HostMemoryPressure
            | Self::CommandInvalidated(None) => None,
        }
    }
}

impl WorkerError {
    /// Bounded pre-readiness stderr for the private command-line diagnostic only.
    pub fn startup_output(&self) -> Option<&[u8]> {
        match self {
            Self::StartupOutput { stderr, .. } => Some(stderr),
            _ => None,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        match self {
            Self::StartupOutput { source, .. } => source.is_cancelled(),
            _ => matches!(self, Self::Cancelled(_)),
        }
    }

    /// True when the error corresponds to C++ `WorkerError` rather than `WorkerCancelled` or `FormatError`.
    pub fn is_refused(&self) -> bool {
        match self {
            Self::StartupOutput { source, .. } => source.is_refused(),
            Self::Cancelled(_) | Self::Json(_) | Self::Mtp(_) => false,
            #[cfg(feature = "verify8")]
            Self::Admission(_) => false,
            Self::Refused(_)
            | Self::HostMemoryPressure
            | Self::Channel { .. }
            | Self::GuardianLaunch(_)
            | Self::PipeConfigure(_)
            | Self::StatusPipeRead(_)
            | Self::PipeRead(_)
            | Self::Poll(_)
            | Self::ControlSend(_)
            | Self::MalformedReply(_)
            | Self::StartupConfig(_)
            | Self::MtpReady(_)
            | Self::EncodeBeforeSubmit(_)
            | Self::CancelProbe(_)
            | Self::MtpBeforeSubmit(_)
            | Self::CommandInvalidated(_) => true,
        }
    }
}

impl From<JsonError> for WorkerError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<crate::mtp_wire::MtpWireError> for WorkerError {
    fn from(error: crate::mtp_wire::MtpWireError) -> Self {
        Self::Mtp(error)
    }
}

#[cfg(feature = "verify8")]
impl From<Verify8Error> for WorkerError {
    fn from(error: Verify8Error) -> Self {
        Self::Admission(error)
    }
}

type Result<T> = std::result::Result<T, WorkerError>;

fn require(ok: bool, message: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(WorkerError::Refused(message))
    }
}

/// `OwnedWorkerOptions`.
pub struct WorkerOptions {
    pub executable: PathBuf,
    pub policy: PathBuf,
    pub library: PathBuf,
    pub shards: Vec<PathBuf>,
    /// Selected from the target GGUF metadata by the serving process.
    pub qwen4: bool,
    /// Validated template marker in a dedicated, process-local live fork session.
    pub live_prompt_marker: Option<u32>,
    /// Startup only: `direct` or `recurrent-replay`.
    pub stack_execution: String,
    pub checkpoint_slots: u32,
    /// Paired opt-in; enables zero-step broker controls.
    pub checkpoint_budget_bytes: u64,
    pub startup_timeout: Duration,
    pub step_timeout: Duration,
    pub drain_timeout: Duration,
    /// Experimental host pacing between completed inference commands.
    pub burst_pacing: bool,
    /// Parent only; never invoked after fork.
    pub startup_cancelled: Option<Box<dyn Fn() -> bool + Send>>,
    /// Immutable, private greedy-only HTTP capability.
    #[cfg(feature = "verify8")]
    pub verify8: bool,
    /// Explicit new broker wire; never inferred from slots.
    #[cfg(feature = "branch8")]
    pub branch8: bool,
    /// Absent is not prepared-off.
    #[cfg(feature = "qsa-stage-v8")]
    pub stage8_present: bool,
    #[cfg(feature = "qsa-stage-v8")]
    pub stage8_enabled: bool,
    /// Explicit staged/channel pair; both use corrected signed-root PLE.
    #[cfg(feature = "fast-math")]
    pub fast_channel: Option<bool>,
    pub scalar_channel: bool,
    pub mtp_sidecar: PathBuf,
    pub dflash2_dir: PathBuf,
    pub drafter: Option<String>,
    pub dflash2_precision: Option<String>,
    pub dflash2_tap_dtype: Option<String>,
    pub dflash2_proposal_schedule: Option<String>,
    pub dflash2_ane: Option<String>,
    pub mtp_depth: Option<u32>,
    pub mtp_request_carry: bool,
    pub mtp_draft_attention: Option<String>,
    pub mtp_output_packet: Option<u32>,
    pub qsa_sparse: Option<bool>,
    pub gdn_ported: Option<bool>,
    pub gdn_prefill_ported: Option<bool>,
    pub prefill_input512: bool,
    pub prefill_dense: Option<String>,
    pub prefill_grouped: Option<String>,
    pub prefill_hc_rows: Option<bool>,
    pub prefill_router_window: Option<bool>,
    pub prefill_hc_down_window: Option<bool>,
    pub prefill_hc_down_f32: Option<bool>,
    pub prefill_final_logits: bool,
    pub gdn_old_order_batch: bool,
    pub q8_three_rows: Option<bool>,
    pub concurrent_dispatch: Option<bool>,
    pub derived_pack: Option<PathBuf>,
    pub derived_pack_auth_workers: Option<u32>,
    pub derived_pack_trust_mode: Option<String>,
    pub raw_decode: Option<bool>,
    pub mtp_draft_slice: Option<bool>,
    pub verify_nax: Option<bool>,
    pub verify_nax_m8: Option<bool>,
    pub verify_hc_gdn_fused: Option<bool>,
    pub host_logit_views: Option<bool>,
    pub logit_topk: Option<bool>,
    pub ple_async_gather: Option<bool>,
    pub ple_ram_resident: Option<bool>,
    pub mtp_fast_round: Option<bool>,
    pub dflash2_defer_context: Option<bool>,
    pub dflash2_verify_rows: Option<String>,
    pub prepared_validation: bool,
    pub verify_cost_profile: Option<PathBuf>,
    pub dflash2_draft_policy: String,
    pub verify_m8_splits: Option<PathBuf>,
    pub verify_early_commit: Option<u32>,
    pub dflash2_max_drafts: Option<u32>,
    pub dflash2_vocab_slice: Option<u32>,
    pub dflash2_vocab_gather: Option<String>,
    pub known_token_capacity: Option<u32>,
    pub checkpoint_ssd: bool,
    pub checkpoint_ssd_budget_bytes: u64,
    pub checkpoint_ssd_floor_bytes: u64,
    pub checkpoint_ssd_dir: PathBuf,
    pub checkpoint_policy: String,
    pub overlap_prefill: bool,
    pub swiglu_fused: Option<bool>,
    pub q8_gemv_rg4: Option<String>,
    pub q8_three_msg: Option<String>,
    pub moe_three_union: Option<bool>,
    pub mtp_lookup: Option<String>,
    pub mtp_lookup_match: Option<u32>,
    pub dflash2_lookup: Option<String>,
    pub dflash2_lookup_match: Option<u32>,
    pub prefill_m64: Option<String>,
    pub prefill_multiseg: Option<bool>,
    pub prefill_swizzle: Option<bool>,
    pub prefill_router_fast: Option<bool>,
    pub qsa_prefill_fused: Option<bool>,
    pub hc_consumer_fused: Option<bool>,
    pub ple_overlap: Option<bool>,
    pub shared_prefix_cache: Option<bool>,
    /// Host RAM for whole conversations parked on a lane switch; 0 keeps the single-lane reset.
    pub parked_lanes_mib: u32,
    pub parked_lanes_explicit: bool,
    pub context_length: u32,
    pub native_memory_gib: Option<u32>,
    pub q8_tile64_cache: Option<bool>,
    pub prompt_lookup: bool,
}

impl Default for WorkerOptions {
    fn default() -> Self {
        Self {
            executable: PathBuf::new(),
            policy: PathBuf::new(),
            library: PathBuf::new(),
            shards: Vec::new(),
            qwen4: false,
            live_prompt_marker: None,
            stack_execution: "direct".to_owned(),
            checkpoint_slots: 0,
            checkpoint_budget_bytes: 0,
            startup_timeout: Duration::from_millis(1_200_000),
            step_timeout: Duration::from_millis(60_000),
            drain_timeout: Duration::from_millis(10_000),
            burst_pacing: false,
            startup_cancelled: None,
            #[cfg(feature = "verify8")]
            verify8: false,
            #[cfg(feature = "branch8")]
            branch8: false,
            #[cfg(feature = "qsa-stage-v8")]
            stage8_present: false,
            #[cfg(feature = "qsa-stage-v8")]
            stage8_enabled: false,
            #[cfg(feature = "fast-math")]
            fast_channel: None,
            scalar_channel: false,
            mtp_sidecar: PathBuf::new(),
            dflash2_dir: PathBuf::new(),
            drafter: None,
            dflash2_precision: None,
            dflash2_tap_dtype: None,
            dflash2_proposal_schedule: None,
            dflash2_ane: None,
            mtp_depth: None,
            mtp_request_carry: false,
            mtp_draft_attention: None,
            mtp_output_packet: None,
            qsa_sparse: None,
            gdn_ported: None,
            gdn_prefill_ported: None,
            prefill_input512: false,
            prefill_dense: None,
            prefill_grouped: None,
            prefill_hc_rows: None,
            prefill_router_window: None,
            prefill_hc_down_window: None,
            prefill_hc_down_f32: None,
            prefill_final_logits: false,
            gdn_old_order_batch: false,
            q8_three_rows: None,
            concurrent_dispatch: None,
            derived_pack: None,
            derived_pack_auth_workers: None,
            derived_pack_trust_mode: None,
            raw_decode: None,
            mtp_draft_slice: None,
            verify_nax: None,
            verify_nax_m8: None,
            verify_hc_gdn_fused: None,
            host_logit_views: None,
            logit_topk: None,
            ple_async_gather: None,
            ple_ram_resident: None,
            mtp_fast_round: None,
            dflash2_defer_context: None,
            dflash2_verify_rows: None,
            prepared_validation: false,
            verify_cost_profile: None,
            dflash2_draft_policy: "always".to_owned(),
            verify_m8_splits: None,
            verify_early_commit: None,
            dflash2_max_drafts: None,
            dflash2_vocab_slice: None,
            dflash2_vocab_gather: None,
            known_token_capacity: None,
            checkpoint_ssd: false,
            checkpoint_ssd_budget_bytes: 8 * (1024 * 1024 * 1024),
            checkpoint_ssd_floor_bytes: 20 * (1024 * 1024 * 1024),
            checkpoint_ssd_dir: PathBuf::new(),
            checkpoint_policy: "recompute-cost".to_owned(),
            overlap_prefill: false,
            swiglu_fused: None,
            q8_gemv_rg4: None,
            q8_three_msg: None,
            moe_three_union: None,
            mtp_lookup: None,
            mtp_lookup_match: None,
            dflash2_lookup: None,
            dflash2_lookup_match: None,
            prefill_m64: None,
            prefill_multiseg: None,
            prefill_swizzle: None,
            prefill_router_fast: None,
            qsa_prefill_fused: None,
            hc_consumer_fused: None,
            ple_overlap: None,
            shared_prefix_cache: None,
            parked_lanes_mib: 0,
            parked_lanes_explicit: false,
            context_length: 65_536,
            native_memory_gib: None,
            q8_tile64_cache: None,
            prompt_lookup: false,
        }
    }
}

pub fn validate_dflash2_vocab_gather(
    value: &str,
    vocabulary: u32,
) -> std::result::Result<(), &'static str> {
    const REFUSAL: &str = "DFlash2 vocab gather must be control32k, qwen4-32k, qwen4-98k, fr48k, fr48k-prompt, cjk48k, cjk64k, cjk80k, or ascending token IDs/ranges such as 0-32734,248044-248076, a multiple of 32 in [256, vocabulary)";
    if matches!(
        value,
        "control32k"
            | "qwen4-32k"
            | "qwen4-98k"
            | "fr48k"
            | "fr48k-prompt"
            | "cjk48k"
            | "cjk64k"
            | "cjk80k"
    ) {
        return if vocabulary > 248_076 {
            Ok(())
        } else {
            Err(REFUSAL)
        };
    }
    if value.is_empty() || value.len() > 65_536 || vocabulary == 0 {
        return Err(REFUSAL);
    }
    let bytes = value.as_bytes();
    let mut at = 0usize;
    let mut prev_last: Option<u32> = None;
    let mut count: u64 = 0;
    let parse_num = |pos: &mut usize| -> std::result::Result<u32, &'static str> {
        let begin = *pos;
        let mut parsed = 0u64;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            parsed = parsed * 10 + u64::from(bytes[*pos] - b'0');
            if parsed >= u64::from(vocabulary) {
                return Err(REFUSAL);
            }
            *pos += 1;
        }
        if *pos == begin || (bytes[begin] == b'0' && *pos - begin > 1) {
            return Err(REFUSAL);
        }
        Ok(parsed as u32)
    };
    loop {
        let first = parse_num(&mut at)?;
        let mut last = first;
        if at < bytes.len() && bytes[at] == b'-' {
            at += 1;
            last = parse_num(&mut at)?;
        }
        if last < first || prev_last.is_some_and(|p| first <= p) {
            return Err(REFUSAL);
        }
        count += u64::from(last - first) + 1;
        prev_last = Some(last);
        if at == bytes.len() {
            break;
        }
        if bytes[at] != b',' {
            return Err(REFUSAL);
        }
        at += 1;
    }
    if count < 256 || count >= u64::from(vocabulary) || !count.is_multiple_of(32) {
        return Err(REFUSAL);
    }
    Ok(())
}

pub fn scalar_channel_transport(options: &WorkerOptions) -> bool {
    #[cfg(feature = "verify8")]
    let verify8 = options.verify8;
    #[cfg(not(feature = "verify8"))]
    let verify8 = false;

    #[cfg(feature = "branch8")]
    let branch8 = options.branch8;
    #[cfg(not(feature = "branch8"))]
    let branch8 = false;

    #[cfg(feature = "qsa-stage-v8")]
    let stage8 = options.stage8_present && options.stage8_enabled;
    #[cfg(not(feature = "qsa-stage-v8"))]
    let stage8 = false;

    #[cfg(feature = "fast-math")]
    let fast_channel = options.fast_channel == Some(true);
    #[cfg(not(feature = "fast-math"))]
    let fast_channel = false;

    options.scalar_channel
        && options.stack_execution == "direct"
        && !verify8
        && !branch8
        && options.checkpoint_slots <= 4
        && options.checkpoint_budget_bytes <= (512 << 20)
        && stage8
        && fast_channel
}

pub fn has_speculative(options: &WorkerOptions) -> bool {
    !options.mtp_sidecar.as_os_str().is_empty() || !options.dflash2_dir.as_os_str().is_empty()
}

pub fn owned_concurrent_transport(options: &WorkerOptions) -> bool {
    let mtp2_ok = !options.mtp_sidecar.as_os_str().is_empty()
        && options.dflash2_dir.as_os_str().is_empty()
        && matches!(options.mtp_depth, Some(1..=3))
        && options.mtp_request_carry
        && options.mtp_draft_attention.as_deref() == Some("tiled128");
    let dflash2_ok = !options.dflash2_dir.as_os_str().is_empty()
        && options.mtp_sidecar.as_os_str().is_empty()
        && options.mtp_depth == Some(7)
        && options.mtp_request_carry
        && options.mtp_draft_attention.as_deref() == Some("split16");
    scalar_channel_transport(options) && (mtp2_ok || dflash2_ok)
}

impl fmt::Debug for WorkerOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WorkerOptions")
            .field("stack_execution", &self.stack_execution)
            .field("checkpoint_slots", &self.checkpoint_slots)
            .field("checkpoint_budget_bytes", &self.checkpoint_budget_bytes)
            .field("burst_pacing", &self.burst_pacing)
            .field("shards", &self.shards.len())
            .finish_non_exhaustive()
    }
}

fn worker_field<'a>(value: &'a Json, name: &str) -> Result<&'a Json> {
    value
        .find(name)?
        .ok_or(WorkerError::Refused("missing owned broker field"))
}

fn worker_integer(value: &Json, name: &str) -> Result<u64> {
    Ok(worker_field(value, name)?.unsigned_integer()?)
}

fn worker_number(value: &Json) -> Result<f64> {
    let text = value.number_lexeme()?;
    from_chars_f64(text)
        .filter(|number| number.is_finite())
        .ok_or(WorkerError::Refused("invalid owned broker numeric field"))
}

fn host_pressure_refusal(value: &Json, context_length: u32) -> Result<bool> {
    let Some(code) = value.find("code")? else {
        return Ok(false);
    };
    if code.string()? != b"host_memory_pressure" {
        return Ok(false);
    }
    require(
        !worker_field(value, "fatal")?.boolean()?
            && !worker_field(value, "automatic_retry_safe")?.boolean()?
            && !worker_field(value, "continuation_allowed")?.boolean()?
            && !worker_field(value, "logits_available")?.boolean()?
            && worker_field(value, "status")?.string()? == b"error"
            && worker_field(value, "finish_reason")?.string()? == b"error"
            && worker_integer(value, "committed_prefix")? <= u64::from(context_length),
        "invalid host memory pressure refusal",
    )?;
    Ok(true)
}

fn worker_keys(value: &Json, allowed: &[&str]) -> Result<()> {
    worker_key_groups(value, &[allowed])
}

fn worker_key_groups(value: &Json, groups: &[&[&str]]) -> Result<()> {
    for (name, _) in value.object()? {
        require(
            groups.iter().any(|allowed| {
                allowed
                    .iter()
                    .any(|candidate| candidate.as_bytes() == name.as_slice())
            }),
            "unsupported owned broker command field",
        )?;
    }
    Ok(())
}

fn event_is(value: &Json, name: &str) -> Result<bool> {
    Ok(match value.find("event")? {
        Some(event) => event.kind() == Kind::String && event.string()? == name.as_bytes(),
        None => false,
    })
}

/// Startup failures before the constructor's conversion: a `WorkerError` passes through, anything else becomes the generic configuration refusal while retaining its cause.
enum StartError {
    Worker(WorkerError),
    Cause(Box<dyn std::error::Error + Send + Sync>),
}

impl From<WorkerError> for StartError {
    fn from(error: WorkerError) -> Self {
        if error.is_refused() || error.is_cancelled() {
            Self::Worker(error)
        } else {
            Self::Cause(Box::new(error))
        }
    }
}

impl From<JsonError> for StartError {
    fn from(error: JsonError) -> Self {
        Self::Cause(Box::new(error))
    }
}

#[cfg(feature = "verify8")]
impl From<Verify8Error> for StartError {
    fn from(error: Verify8Error) -> Self {
        Self::Cause(Box::new(error))
    }
}

fn pair_error(source: PairError, create: &'static str) -> WorkerError {
    WorkerError::Channel { create, source }
}

fn fixed_file(path: &Path) -> std::result::Result<PathBuf, StartError> {
    require(
        path.is_absolute() && !path.as_os_str().as_bytes().contains(&0),
        "worker assets require absolute fixed paths",
    )?;
    let result = std::fs::canonicalize(path).map_err(|error| StartError::Cause(Box::new(error)))?;
    let regular = std::fs::metadata(&result).is_ok_and(|state| state.is_file());
    require(regular, "worker asset must be a regular file")?;
    Ok(result)
}

fn fixed_dir(path: &Path) -> std::result::Result<PathBuf, StartError> {
    require(
        path.is_absolute() && !path.as_os_str().as_bytes().contains(&0),
        "worker assets require absolute fixed paths",
    )?;
    let result = std::fs::canonicalize(path).map_err(|error| StartError::Cause(Box::new(error)))?;
    let is_dir = std::fs::metadata(&result).is_ok_and(|state| state.is_dir());
    require(is_dir, "worker asset must be a directory")?;
    Ok(result)
}

fn milliseconds_until(deadline: Instant, now: Instant) -> i64 {
    // duration_cast<milliseconds>(deadline - now): truncates toward zero.
    if deadline >= now {
        i64::try_from((deadline - now).as_millis()).unwrap_or(i64::MAX)
    } else {
        -i64::try_from((now - deadline).as_millis()).unwrap_or(i64::MAX)
    }
}

/// The parent-side channel ends and process/framing state.
#[cfg_attr(test, derive(Default))]
struct Io {
    control: Option<OwnedFd>,
    status: Option<OwnedFd>,
    input: Option<OwnedFd>,
    output: Option<OwnedFd>,
    error: Option<OwnedFd>,
    guardian_pid: i32,
    worker_pid: i32,
    armed: bool,
    worker_exited: bool,
    guardian_reaped: bool,
    out_eof: bool,
    err_eof: bool,
    status_eof: bool,
    failed: bool,
    closed: bool,
    starting: bool,
    worker_status: i32,
    guardian_status: i32,
    stderr_bytes: usize,
    forward_profile_stderr: bool,
    profile_stderr_line: Vec<u8>,
    profile_stderr_oversized: bool,
    startup_stderr: Vec<u8>,
    pending: Vec<u8>,
    notice_bytes: Vec<u8>,
    step_timeout: Duration,
    drain_timeout: Duration,
    line_limit: usize,
    startup_cancelled: Option<Box<dyn Fn() -> bool + Send>>,
}

fn raw(fd: &Option<OwnedFd>, eof: bool) -> i32 {
    if eof {
        -1
    } else {
        fd.as_ref().map_or(-1, AsRawFd::as_raw_fd)
    }
}

impl Io {
    fn drop_channels(&mut self) {
        self.control = None;
        self.status = None;
        self.input = None;
        self.output = None;
        self.error = None;
    }

    fn status_input(&mut self) -> Result<()> {
        let mut data = [0u8; 128];
        loop {
            let Some(fd) = self.status.as_ref() else {
                return Err(WorkerError::Refused("worker guardian status pipe failed"));
            };
            match sysfd::read(fd.as_fd(), &mut data) {
                Ok(0) => {
                    self.status_eof = true;
                    break;
                }
                Ok(n) => {
                    self.notice_bytes.extend_from_slice(&data[..n]);
                    require(
                        self.notice_bytes.len() <= process::NOTICE_BYTES * 4,
                        "worker guardian status framing overflow",
                    )?;
                    while self.notice_bytes.len() >= process::NOTICE_BYTES {
                        let note: Vec<u8> =
                            self.notice_bytes.drain(..process::NOTICE_BYTES).collect();
                        let kind = i32::from_ne_bytes([note[0], note[1], note[2], note[3]]);
                        let value = i32::from_ne_bytes([note[4], note[5], note[6], note[7]]);
                        if kind == process::ARMED_NOTICE
                            && !self.armed
                            && value == self.guardian_pid
                        {
                            self.armed = true;
                        } else if kind == process::LAUNCHED_NOTICE
                            && self.armed
                            && self.worker_pid < 0
                            && value > 1
                        {
                            self.worker_pid = value;
                        } else if kind == process::EXIT_NOTICE && self.armed && !self.worker_exited
                        {
                            self.worker_exited = true;
                            self.worker_status = value;
                        } else {
                            return Err(WorkerError::Refused(
                                "worker guardian state transition refused",
                            ));
                        }
                    }
                }
                Err(error) => match error.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => break,
                    _ => return Err(WorkerError::StatusPipeRead(error)),
                },
            }
        }
        require(
            !self.status_eof || self.notice_bytes.is_empty(),
            "truncated worker guardian status",
        )
    }

    fn read_stream(&mut self, standard_output: bool, discard: bool) -> Result<()> {
        let mut data = [0u8; 4096];
        for _ in 0..16 {
            let stream = if standard_output {
                &self.output
            } else {
                &self.error
            };
            let Some(fd) = stream.as_ref() else {
                return Err(WorkerError::Refused("owned worker pipe read failed"));
            };
            let n = match sysfd::read(fd.as_fd(), &mut data) {
                Ok(0) => {
                    if standard_output {
                        self.out_eof = true;
                    } else {
                        self.err_eof = true;
                    }
                    break;
                }
                Ok(n) => n,
                Err(error) => match error.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => break,
                    _ => return Err(WorkerError::PipeRead(error)),
                },
            };
            if standard_output && !discard {
                self.pending.extend_from_slice(&data[..n]);
                // A partial read below the line limit cannot violate framing.
                // At the limit, a newline at exactly line_limit is still valid.
                require(
                    self.pending.len() <= self.line_limit + 65536
                        && (self.pending.len() <= self.line_limit
                            || self.pending[..=self.line_limit].contains(&b'\n')),
                    "owned worker output framing limit exceeded",
                )?;
            } else if !standard_output {
                self.stderr_bytes = STDERR_LIMIT.min(self.stderr_bytes + n);
                if self.starting {
                    let keep = (4096 - self.startup_stderr.len()).min(n);
                    self.startup_stderr.extend_from_slice(&data[..keep]);
                }
                if self.forward_profile_stderr {
                    let mut stderr = std::io::stderr().lock();
                    forward_profile_stderr_chunk(
                        &mut self.profile_stderr_line,
                        &mut self.profile_stderr_oversized,
                        &data[..n],
                        |line| {
                            drop(std::io::Write::write_all(&mut stderr, line));
                        },
                    );
                }
            }
        }
        Ok(())
    }

    // When a long prompt fills the socket, the worker can drain it without
    // emitting a single event. Wake on write readiness as well as output,
    // errors and guardian status. Do not poll a writable socket while idle.
    fn watches(&self, submitting: bool) -> [PollFd; 4] {
        [
            PollFd {
                fd: raw(&self.output, self.out_eof),
                events: POLLIN,
                revents: 0,
            },
            PollFd {
                fd: raw(&self.error, self.err_eof),
                events: POLLIN,
                revents: 0,
            },
            PollFd {
                fd: raw(&self.status, self.status_eof),
                events: POLLIN,
                revents: 0,
            },
            PollFd {
                fd: if submitting {
                    raw(&self.input, false)
                } else {
                    -1
                },
                events: POLLOUT,
                revents: 0,
            },
        ]
    }

    fn pump(&mut self, deadline: Instant, discard: bool, wait_ms: i32) -> Result<()> {
        self.pump_channels(deadline, discard, wait_ms, false)
    }

    fn pump_channels(
        &mut self,
        deadline: Instant,
        discard: bool,
        wait_ms: i32,
        submitting: bool,
    ) -> Result<()> {
        if !discard && self.starting && self.startup_cancelled.as_ref().is_some_and(|probe| probe())
        {
            return Err(WorkerError::Refused(
                "owned startup cancelled before readiness; no automatic restart",
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(());
        }
        let mut watches = self.watches(submitting);
        let remaining = milliseconds_until(deadline, Instant::now());
        let timeout = remaining.max(1).min(i64::from(wait_ms)) as i32;
        if let Err(error) = sysfd::poll(&mut watches, timeout)
            && error.raw_os_error() != Some(EINTR)
        {
            return Err(WorkerError::Poll(error));
        }
        for (i, watch) in watches.iter().enumerate() {
            if watch.revents == 0 {
                continue;
            }
            require(
                watch.revents & POLLNVAL == 0,
                "owned worker descriptor became invalid",
            )?;
            if i == 0 && !self.out_eof {
                self.read_stream(true, discard)?;
            }
            if i == 1 && !self.err_eof {
                self.read_stream(false, false)?;
            }
            if i == 2 && !self.status_eof {
                self.status_input()?;
            }
        }
        Ok(())
    }

    fn send_control(&mut self, byte: u8, deadline: Instant) -> Result<()> {
        loop {
            require(
                Instant::now() < deadline,
                "owned guardian handshake deadline expired",
            )?;
            let Some(fd) = self.control.as_ref() else {
                return Err(WorkerError::Refused(
                    "owned guardian control channel failed",
                ));
            };
            match sysfd::send(fd.as_fd(), &[byte], 0) {
                Ok(1) => return Ok(()),
                Ok(_) => {
                    return Err(WorkerError::Refused(
                        "owned guardian control channel failed",
                    ));
                }
                Err(error) => match error.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => self.pump(deadline, false, POLL_SLICE_MS)?,
                    _ => {
                        return Err(WorkerError::ControlSend(error));
                    }
                },
            }
        }
    }

    fn next(&mut self, deadline: Instant) -> Result<Json> {
        loop {
            require(
                Instant::now() < deadline,
                "owned worker response deadline expired",
            )?;
            if let Some(newline) = self.pending.iter().position(|&c| c == b'\n') {
                require(
                    newline != 0 && newline <= self.line_limit,
                    "owned worker emitted an empty/oversized line",
                )?;
                // Parsing produces owned JSON. Consume exactly this line, including
                // on a parse error, without first copying its entire byte buffer.
                let parsed = parse_json_limited(
                    &self.pending[..newline],
                    JsonLimits::new(self.line_limit, 300_000, 12),
                );
                drop(self.pending.drain(..=newline));
                return parsed.map_err(WorkerError::MalformedReply);
            }
            require(
                !self.out_eof && !self.worker_exited && !self.status_eof,
                "owned worker ended before a complete response",
            )?;
            self.pump(deadline, false, POLL_SLICE_MS)?;
        }
    }

    fn idle_check(&mut self) -> Result<()> {
        self.pump(Instant::now() + self.step_timeout, false, 0)?;
        require(
            !self.failed
                && !self.closed
                && !self.worker_exited
                && !self.out_eof
                && !self.status_eof
                && self.pending.is_empty(),
            "owned worker is not drained and ready for another command",
        )
    }

    fn shutdown(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if self.guardian_pid <= 0 {
            self.closed = true;
            self.drop_channels();
            return Ok(());
        }
        self.input = None;
        self.pending.clear();
        let mut deadline = Instant::now() + self.drain_timeout;
        let mut forced = false;
        loop {
            if self.worker_exited
                && self.out_eof
                && self.err_eof
                && self.status_eof
                && self.notice_bytes.is_empty()
            {
                break;
            }
            if self.worker_pid > 0
                && self.status_eof
                && !self.worker_exited
                && process::exited_without_reaping(self.guardian_pid)
            {
                // If the guardian itself crashes, keep its PID unreaped while checking the worker's exact owned session/group. A recycled PID in another session is never a permissible signal target.
                if process::session_of(self.worker_pid) == self.guardian_pid
                    && process::group_of(self.worker_pid) == self.worker_pid
                {
                    best_effort_kill(-self.worker_pid);
                    best_effort_kill(self.worker_pid);
                }
                if self.out_eof && self.err_eof && process::process_absent(self.worker_pid) {
                    // No exact guardian-to-worker wait record exists. Stop the child, reap our guardian, but never claim verified normal closure for this exceptional path.
                    self.guardian_status = process::reap_child(self.guardian_pid);
                    self.guardian_reaped = true;
                    return Err(WorkerError::Refused(
                        "guardian crashed; worker stopped but exact child wait evidence is missing",
                    ));
                }
            }
            if self.worker_pid < 0 && self.status_eof {
                // No exec acknowledgement was sent. A failed guardian cannot have started the target; close its gate/lifetime endpoint and verify the exact guardian wait rather than inventing a ready.
                self.control = None;
                let (result, status, error) = process::wait_nohang(self.guardian_pid);
                if result == self.guardian_pid {
                    self.guardian_status = status;
                    self.guardian_reaped = true;
                    self.closed = true;
                    self.drop_channels();
                    return Ok(());
                }
                require(
                    result == 0 || (result < 0 && error == EINTR),
                    "unlaunched guardian waitpid failed",
                )?;
            }
            if Instant::now() >= deadline {
                if forced {
                    return Err(WorkerError::Refused(
                        "owned worker exit/EOF drain could not be verified; guardian remains responsible",
                    ));
                }
                self.control = None;
                forced = true;
                deadline = Instant::now() + Duration::from_millis(1500);
            }
            self.pump(deadline, true, POLL_SLICE_MS)?;
        }
        self.control = None;
        if !self.guardian_reaped && self.guardian_pid > 0 {
            loop {
                let (result, status, error) = process::wait_nohang(self.guardian_pid);
                if result == self.guardian_pid {
                    self.guardian_status = status;
                    self.guardian_reaped = true;
                    break;
                }
                if result < 0 && error == EINTR {
                    continue;
                }
                require(
                    result == 0 && Instant::now() < deadline,
                    "exact owned guardian waitpid could not be verified",
                )?;
                sysfd::pause(POLL_SLICE_MS);
            }
        }
        require(
            self.guardian_reaped
                && process::exited_zero(self.guardian_status)
                && self.worker_status != -1,
            "owned guardian/worker exit was not verified",
        )?;
        self.closed = true;
        self.drop_channels();
        Ok(())
    }
}

/// The C++ ignores `kill` results while stopping an orphaned worker group.
fn best_effort_kill(pid: i32) {
    if process::kill(pid, SIGKILL).is_err() {
        // Nothing to do: the target is already gone or not ours to signal.
    }
}

mod live_lanes;
pub use live_lanes::LivePrefillPlan;

/// All reply-dependent admission state belongs to the selected native lane.
/// The worker lifetime, memory pressure and pacing debt span every lane.
#[derive(Clone, Default)]
struct LaneState {
    last_response: Arc<Json>,
    needs_reset: bool,
    #[cfg(feature = "verify8")]
    verify_previous: Arc<Json>,
    #[cfg(feature = "verify8")]
    verify_sampling: Json,
    #[cfg(feature = "verify8")]
    verify_seed: u64,
    #[cfg(feature = "verify8")]
    verify_position: u32,
}

/// `OwnedWorker`.
pub struct OwnedWorker {
    io: Io,
    options: WorkerOptions,
    pacing: Option<BurstPacing>,
    ready_value: Arc<Json>,
    lane: LaneState,
    live_lanes: Option<live_lanes::LiveLanes>,
    resync_after_pressure: bool,
    broker_epoch: u64,
    broker_command: u64,
    broker_lease: u64,
    broker_position: u32,
}

impl fmt::Debug for OwnedWorker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OwnedWorker")
            .field("guardian_pid", &self.io.guardian_pid)
            .field("worker_pid", &self.io.worker_pid)
            .field("closed", &self.io.closed)
            .field("failed", &self.io.failed)
            .finish_non_exhaustive()
    }
}

impl Drop for OwnedWorker {
    fn drop(&mut self) {
        if self.io.shutdown().is_err() {
            // `~Impl` swallows shutdown failures: the guardian stays responsible for the group, and the channels close below.
        }
        self.io.drop_channels();
    }
}

/// What a command admits before any byte is written.
struct Admitted {
    output_count: u64,
    input_count: u64,
    reset: bool,
    begin: bool,
    allow_restore: bool,
    control: bool,
    operation: Vec<u8>,
    mtp_abort: bool,
}

/// Failures inside the submitted-command block before its conversion.
enum CommandError {
    HostMemoryPressure,
    Cancelled(&'static str),
    Cause(Option<Box<dyn std::error::Error + Send + Sync>>),
}

impl From<WorkerError> for CommandError {
    fn from(error: WorkerError) -> Self {
        match error {
            WorkerError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Cause(Some(Box::new(other))),
        }
    }
}

impl From<JsonError> for CommandError {
    fn from(error: JsonError) -> Self {
        Self::Cause(Some(Box::new(error)))
    }
}

#[cfg(feature = "verify8")]
impl From<Verify8Error> for CommandError {
    fn from(error: Verify8Error) -> Self {
        Self::Cause(Some(Box::new(error)))
    }
}

impl From<crate::mtp_wire::MtpWireError> for CommandError {
    fn from(error: crate::mtp_wire::MtpWireError) -> Self {
        Self::Cause(Some(Box::new(error)))
    }
}

impl From<CallbackFailed> for CommandError {
    fn from(error: CallbackFailed) -> Self {
        Self::Cause(Some(Box::new(error)))
    }
}

/// A probe or callback failed; the worker records it and drains first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallbackFailed;

impl fmt::Display for CallbackFailed {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("worker callback failed")
    }
}

impl std::error::Error for CallbackFailed {}

/// `cancelled`: `Ok(true)` cancels; `Err` is a failed probe.
pub type CancelProbe<'a> = &'a mut dyn FnMut() -> std::result::Result<bool, CallbackFailed>;
/// `on_token`: receives token events (and, in V8 mode, admitted records).
pub type TokenSink<'a> = &'a mut dyn FnMut(&Json) -> std::result::Result<(), CallbackFailed>;

fn cancelled_before_submit(
    pacing: Option<&BurstPacing>,
    deadline: Instant,
    cancelled: &mut Option<CancelProbe<'_>>,
) -> Result<bool> {
    loop {
        if let Some(probe) = cancelled.as_mut()
            && probe().map_err(WorkerError::CancelProbe)?
        {
            return Ok(true);
        }
        let Some(pacing) = pacing else {
            return Ok(false);
        };
        let now = Instant::now();
        let wait = pacing
            .delay_at(now)
            .min(deadline.saturating_duration_since(now));
        if wait.is_zero() {
            return Ok(false);
        }
        std::thread::sleep(wait.min(Duration::from_millis(POLL_SLICE_MS as u64)));
    }
}

impl OwnedWorker {
    /// Validates the fixed startup, launches the guardian and admits the single ready event.
    pub fn new(options: WorkerOptions) -> Result<Self> {
        let mut options = options;
        let io = Io {
            control: None,
            status: None,
            input: None,
            output: None,
            error: None,
            guardian_pid: -1,
            worker_pid: -1,
            armed: false,
            worker_exited: false,
            guardian_reaped: false,
            out_eof: false,
            err_eof: false,
            status_eof: false,
            failed: false,
            closed: false,
            starting: true,
            worker_status: -1,
            guardian_status: -1,
            stderr_bytes: 0,
            forward_profile_stderr: profile_stderr_forwarding_enabled(),
            profile_stderr_line: Vec::new(),
            profile_stderr_oversized: false,
            startup_stderr: Vec::new(),
            pending: Vec::new(),
            notice_bytes: Vec::new(),
            step_timeout: options.step_timeout,
            drain_timeout: options.drain_timeout,
            line_limit: if options.context_length > 131_072 {
                8 * LINE_LIMIT
            } else if options.context_length > 65_536 {
                EXTENDED_LINE_LIMIT
            } else {
                LINE_LIMIT
            },
            startup_cancelled: options.startup_cancelled.take(),
        };
        let mut worker = Self {
            io,
            pacing: options.burst_pacing.then(BurstPacing::default),
            options,
            ready_value: Arc::new(Json::Null),
            lane: LaneState::default(),
            live_lanes: None,
            resync_after_pressure: false,
            broker_epoch: 0,
            broker_command: 0,
            broker_lease: 0,
            broker_position: 0,
        };
        match worker.start() {
            Ok(()) => Ok(worker),
            Err(StartError::Worker(error)) => {
                worker.invalidate();
                let stderr = std::mem::take(&mut worker.io.startup_stderr);
                Err(if stderr.is_empty() {
                    error
                } else {
                    WorkerError::StartupOutput {
                        source: Box::new(error),
                        stderr,
                    }
                })
            }
            Err(StartError::Cause(cause)) => {
                worker.invalidate();
                let stderr = std::mem::take(&mut worker.io.startup_stderr);
                let error = WorkerError::StartupConfig(cause);
                Err(if stderr.is_empty() {
                    error
                } else {
                    WorkerError::StartupOutput {
                        source: Box::new(error),
                        stderr,
                    }
                })
            }
        }
    }

    fn broker_storage(&self, value: &Json) -> Result<()> {
        require(
            worker_integer(value, "checkpoint_slots")? == u64::from(self.options.checkpoint_slots)
                && worker_integer(value, "checkpoint_combined_budget_bytes")?
                    == self.options.checkpoint_budget_bytes,
            "owned broker checkpoint configuration changed",
        )?;
        let mut total: u64 = 0;
        for name in [
            "checkpoint_host_bytes",
            "checkpoint_store_host_bytes",
            "checkpoint_gpu_bytes",
        ] {
            let bytes = worker_integer(value, name)?;
            require(
                bytes != 0 && bytes <= self.options.checkpoint_budget_bytes.wrapping_sub(total),
                "owned broker storage exceeds budget",
            )?;
            total = total.wrapping_add(bytes);
            if self.broker_epoch != 0 {
                require(
                    bytes == worker_integer(&self.ready_value, name)?,
                    "owned broker prepared storage changed",
                )?;
            }
        }
        Ok(())
    }

    fn broker_identity(&self, value: &Json, command: u64, lease: u64) -> Result<()> {
        require(
            worker_integer(value, "broker_epoch")? == self.broker_epoch
                && worker_integer(value, "command_id")? == command
                && worker_integer(value, "lease_id")? == lease,
            "stale owned broker reply identity",
        )?;
        #[cfg(feature = "branch8")]
        if self.options.branch8 {
            require(
                worker_field(value, "broker_protocol")?.string()? == b"branch8-v1"
                    && worker_integer(value, "broker_batch_width")? == 8,
                "owned branch8 wire identity changed",
            )?;
        }
        Ok(())
    }

    /// The fixed target argv (after path canonicalization), `argv[0]` first.
    fn words(&self) -> Vec<Vec<u8>> {
        fn text(words: &mut Vec<Vec<u8>>, items: &[&str]) {
            words.extend(items.iter().map(|item| item.as_bytes().to_vec()));
        }
        let o = &self.options;
        let path = |p: &Path| p.as_os_str().as_bytes().to_vec();
        let mut words = vec![path(&o.executable)];
        text(&mut words, &["target", "--policy"]);
        words.push(path(&o.policy));
        text(&mut words, &["--library"]);
        words.push(path(&o.library));
        text(
            &mut words,
            &[
                "--allow-full-model",
                "true",
                "--small-gemv-splits",
                "16",
                "--block-gemv-formats",
                "3",
                "--stack-execution",
                &o.stack_execution,
            ],
        );
        if let Some(ref pack) = o.derived_pack {
            text(&mut words, &["--derived-pack"]);
            words.push(path(pack));
            if let Some(workers) = o.derived_pack_auth_workers {
                let workers_str = workers.to_string();
                text(&mut words, &["--derived-pack-auth-workers", &workers_str]);
            }
            if let Some(ref mode) = o.derived_pack_trust_mode {
                text(&mut words, &["--derived-pack-trust-mode", mode]);
            }
        }
        if o.prompt_lookup {
            text(
                &mut words,
                &[
                    "--prompt-lookup",
                    "true",
                    "--verification-budget-bytes",
                    "134217728",
                ],
            );
        }
        #[cfg(feature = "verify8")]
        if o.verify8 {
            #[cfg(feature = "qsa-stage-v8")]
            let lookup_experiments = if o.stage8_present { "false" } else { "true" };
            #[cfg(not(feature = "qsa-stage-v8"))]
            let lookup_experiments = "true";
            text(
                &mut words,
                &[
                    "--known-token-capacity",
                    "8",
                    "--reuse-residual-projections",
                    "true",
                    "--prompt-lookup",
                    "true",
                    "--verification-budget-bytes",
                    "134217728",
                    "--allow-prompt-lookup-experiments",
                    lookup_experiments,
                    "--verification-max-tokens",
                    "8",
                    "--hc-exact",
                    "combined",
                    "--wide-q8-exact",
                    "off",
                    "--wide-q8-many",
                    "off",
                ],
            );
        }
        #[cfg(feature = "branch8")]
        if o.branch8 {
            text(
                &mut words,
                &[
                    "--verification8-branch-reuse",
                    "true",
                    "--worker-broker8",
                    "true",
                ],
            );
        }
        #[cfg(feature = "qsa-stage-v8")]
        if o.stage8_present {
            text(
                &mut words,
                &[
                    "--qsa-stage-v8",
                    if o.stage8_enabled { "on" } else { "off" },
                ],
            );
        }
        #[cfg(feature = "fast-math")]
        if let Some(channel) = o.fast_channel {
            text(
                &mut words,
                &[
                    "--ple-gate-transform",
                    "signed-root",
                    "--qsa-channel-chronological",
                    if channel { "on" } else { "off" },
                ],
            );
        }
        if o.checkpoint_slots != 0 {
            let slots = o.checkpoint_slots.to_string();
            let budget = o.checkpoint_budget_bytes.to_string();
            text(
                &mut words,
                &[
                    "--checkpoint-slots",
                    &slots,
                    "--checkpoint-budget-bytes",
                    &budget,
                    "--worker-broker",
                    "true",
                ],
            );
        }
        if o.checkpoint_ssd {
            let budget = o.checkpoint_ssd_budget_bytes.to_string();
            let floor = o.checkpoint_ssd_floor_bytes.to_string();
            text(
                &mut words,
                &[
                    "--checkpoint-ssd",
                    "on",
                    "--checkpoint-ssd-budget-bytes",
                    &budget,
                    "--checkpoint-ssd-floor-bytes",
                    &floor,
                    "--checkpoint-policy",
                    &o.checkpoint_policy,
                ],
            );
            if !o.checkpoint_ssd_dir.as_os_str().is_empty() {
                words.push(b"--checkpoint-ssd-dir".to_vec());
                words.push(path(&o.checkpoint_ssd_dir));
            }
        }
        if let Some(token) = o.live_prompt_marker {
            text(&mut words, &["--live-prompt-marker", &token.to_string()]);
        }
        if o.overlap_prefill {
            text(&mut words, &["--overlap-prefill", "on"]);
        }
        if let Some(swiglu) = o.swiglu_fused {
            text(
                &mut words,
                &["--swiglu-fused", if swiglu { "on" } else { "off" }],
            );
        }
        if let Some(ref rg4) = o.q8_gemv_rg4 {
            text(&mut words, &["--q8-gemv-rg4", rg4]);
        }
        if let Some(ref msg) = o.q8_three_msg {
            text(&mut words, &["--q8-three-msg", msg]);
        }
        if let Some(union_moe) = o.moe_three_union {
            text(
                &mut words,
                &["--moe-three-union", if union_moe { "on" } else { "off" }],
            );
        }
        if let Some(ref lookup) = o.mtp_lookup {
            text(&mut words, &["--mtp-lookup", lookup]);
        }
        if let Some(match_width) = o.mtp_lookup_match {
            let match_str = match_width.to_string();
            text(&mut words, &["--mtp-lookup-match", &match_str]);
        }
        if let Some(ref lookup) = o.dflash2_lookup {
            text(&mut words, &["--dflash2-lookup", lookup]);
        }
        if let Some(match_width) = o.dflash2_lookup_match {
            let match_str = match_width.to_string();
            text(&mut words, &["--dflash2-lookup-match", &match_str]);
        }
        if let Some(ref m64) = o.prefill_m64 {
            text(&mut words, &["--prefill-m64", m64]);
        }
        if let Some(multiseg) = o.prefill_multiseg {
            text(
                &mut words,
                &["--prefill-multiseg", if multiseg { "on" } else { "off" }],
            );
        }
        if let Some(swizzle) = o.prefill_swizzle {
            text(
                &mut words,
                &["--prefill-swizzle", if swizzle { "on" } else { "off" }],
            );
        }
        if let Some(qsa_fused) = o.qsa_prefill_fused {
            text(
                &mut words,
                &["--qsa-prefill-fused", if qsa_fused { "on" } else { "off" }],
            );
        }
        if let Some(hc_fused) = o.hc_consumer_fused {
            text(
                &mut words,
                &["--hc-consumer-fused", if hc_fused { "on" } else { "off" }],
            );
        }
        if let Some(ple_ov) = o.ple_overlap {
            text(
                &mut words,
                &["--ple-overlap", if ple_ov { "on" } else { "off" }],
            );
        }
        for (flag, enabled) in [
            ("--native-host-logit-views", o.host_logit_views),
            ("--native-logit-topk", o.logit_topk),
            ("--native-ple-async-gather", o.ple_async_gather),
            ("--native-ple-ram-resident", o.ple_ram_resident),
            ("--native-mtp-fast-round", o.mtp_fast_round),
            ("--native-prefill-router-fast", o.prefill_router_fast),
            ("--native-dflash2-defer-context", o.dflash2_defer_context),
            ("--native-q8-tile64-cache", o.q8_tile64_cache),
        ] {
            if let Some(enabled) = enabled {
                text(&mut words, &[flag, if enabled { "on" } else { "off" }]);
            }
        }
        if o.prepared_validation {
            text(&mut words, &["--native-prepared-validation", "on"]);
        }
        if let Some(ref profile) = o.verify_cost_profile {
            text(&mut words, &["--native-verify-cost-profile"]);
            words.push(path(profile));
        }
        if let Some(ref splits) = o.verify_m8_splits {
            text(&mut words, &["--native-verify-m8-splits"]);
            words.push(path(splits));
        }
        if let Some(early_commit) = o.verify_early_commit {
            let s = early_commit.to_string();
            text(&mut words, &["--native-verify-early-commit", &s]);
        }
        if o.dflash2_draft_policy == "auto" {
            text(&mut words, &["--native-dflash2-draft-policy", "auto"]);
        }
        if let Some(ref rows_mode) = o.dflash2_verify_rows {
            text(&mut words, &["--native-dflash2-verify-rows", rows_mode]);
        }
        if let Some(spc) = o.shared_prefix_cache {
            text(
                &mut words,
                &["--shared-prefix-cache", if spc { "on" } else { "off" }],
            );
        }
        if o.parked_lanes_mib > 0 || o.parked_lanes_explicit || o.shared_prefix_cache == Some(true)
        {
            let mib = o.parked_lanes_mib.to_string();
            text(&mut words, &["--native-parked-lanes-mib", &mib]);
        }
        if o.scalar_channel {
            text(
                &mut words,
                &[
                    "--hc-exact",
                    "combined",
                    "--wide-q8-exact",
                    "off",
                    "--wide-q8-many",
                    "off",
                ],
            );
            if has_speculative(o) {
                let cap =
                    o.known_token_capacity
                        .unwrap_or(if o.prefill_input512 { 512 } else { 8 });
                let cap_str = cap.to_string();
                if o.prefill_input512 {
                    let dense = o.prefill_dense.as_deref().unwrap_or("f16");
                    text(
                        &mut words,
                        &[
                            "--known-token-capacity",
                            &cap_str,
                            "--reuse-residual-projections",
                            "true",
                            "--native-prefill-chunks",
                            "fused",
                            "--native-prefill-dense",
                            dense,
                        ],
                    );
                } else {
                    text(
                        &mut words,
                        &[
                            "--known-token-capacity",
                            &cap_str,
                            "--reuse-residual-projections",
                            "true",
                            "--known-qsa-rows",
                            "q8",
                        ],
                    );
                }
                if !o.dflash2_dir.as_os_str().is_empty() {
                    text(&mut words, &["--drafter", "dflash2", "--dflash2-dir"]);
                    words.push(path(&o.dflash2_dir));
                    if let Some(ref prec) = o.dflash2_precision {
                        text(&mut words, &["--dflash2-precision", prec]);
                    }
                    if let Some(ref tap_dtype) = o.dflash2_tap_dtype {
                        text(&mut words, &["--dflash2-tap-dtype", tap_dtype]);
                    }
                    if let Some(ref prop_sched) = o.dflash2_proposal_schedule {
                        text(&mut words, &["--dflash2-proposal-schedule", prop_sched]);
                    }
                    if let Some(ref ane_mode) = o.dflash2_ane {
                        text(&mut words, &["--dflash2-ane", ane_mode]);
                    }
                    if let Some(max_drafts) = o.dflash2_max_drafts {
                        let s = max_drafts.to_string();
                        text(&mut words, &["--dflash2-max-drafts", &s]);
                    }
                    if let Some(vocab_slice) = o.dflash2_vocab_slice {
                        let s = vocab_slice.to_string();
                        text(&mut words, &["--dflash2-vocab-slice", &s]);
                    }
                    if let Some(ref vocab_gather) = o.dflash2_vocab_gather {
                        text(&mut words, &["--dflash2-vocab-gather", vocab_gather]);
                    }
                } else {
                    words.push(b"--mtp-sidecar".to_vec());
                    words.push(path(&o.mtp_sidecar));
                }
                text(&mut words, &["--mtp-lookahead-anchor", "on"]);
                if let Some(decode) = o.raw_decode {
                    text(
                        &mut words,
                        &["--raw-decode", if decode { "on" } else { "off" }],
                    );
                }
                if let Some(draft_slice) = o.mtp_draft_slice {
                    text(
                        &mut words,
                        &[
                            "--native-mtp-draft-slice",
                            if draft_slice { "on" } else { "off" },
                        ],
                    );
                }
                if o.prefill_final_logits {
                    text(&mut words, &["--native-prefill-final-logits", "on"]);
                }
                if let Some(hc_rows) = o.prefill_hc_rows {
                    text(
                        &mut words,
                        &[
                            "--native-prefill-hc-rows",
                            if hc_rows { "on" } else { "off" },
                        ],
                    );
                }
                if let Some(router) = o.prefill_router_window {
                    text(
                        &mut words,
                        &[
                            "--native-prefill-router-window",
                            if router { "on" } else { "off" },
                        ],
                    );
                }
                if let Some(hc_down) = o.prefill_hc_down_window {
                    text(
                        &mut words,
                        &[
                            "--native-prefill-hc-down-window",
                            if hc_down { "on" } else { "off" },
                        ],
                    );
                }
                if let Some(qsa) = o.qsa_sparse {
                    text(
                        &mut words,
                        &["--native-qsa-sparse", if qsa { "on" } else { "off" }],
                    );
                }
                if let Some(gdn) = o.gdn_ported {
                    text(
                        &mut words,
                        &["--native-gdn-ported", if gdn { "on" } else { "off" }],
                    );
                }
                if let Some(gdn_pre) = o.gdn_prefill_ported {
                    text(
                        &mut words,
                        &[
                            "--native-gdn-prefill-ported",
                            if gdn_pre { "on" } else { "off" },
                        ],
                    );
                }
                if let Some(hc_down_f32) = o.prefill_hc_down_f32 {
                    text(
                        &mut words,
                        &[
                            "--native-prefill-hc-down-f32",
                            if hc_down_f32 { "on" } else { "off" },
                        ],
                    );
                }
                if o.gdn_old_order_batch {
                    text(&mut words, &["--native-gdn-old-order-batch", "on"]);
                }
                if let Some(ref grouped) = o.prefill_grouped {
                    text(&mut words, &["--native-prefill-grouped", grouped]);
                }
                if let Some(vnax) = o.verify_nax {
                    text(
                        &mut words,
                        &["--verify-nax", if vnax { "on" } else { "off" }],
                    );
                }
                if let Some(vnax_m8) = o.verify_nax_m8 {
                    text(
                        &mut words,
                        &["--verify-nax-m8", if vnax_m8 { "on" } else { "off" }],
                    );
                }
                if let Some(vhcg) = o.verify_hc_gdn_fused {
                    text(
                        &mut words,
                        &["--verify-hc-gdn-fused", if vhcg { "on" } else { "off" }],
                    );
                }
                if let Some(depth) = o.mtp_depth {
                    let depth_str = depth.to_string();
                    text(&mut words, &["--mtp-depth", &depth_str]);
                }
                if o.mtp_request_carry {
                    text(&mut words, &["--mtp-request-carry", "on"]);
                }
                if let Some(packet) = o.mtp_output_packet {
                    let packet_str = packet.to_string();
                    text(&mut words, &["--mtp-output-packet", &packet_str]);
                }
                if let Some(ref attention) = o.mtp_draft_attention {
                    text(&mut words, &["--mtp-draft-attention", attention]);
                }
                if let Some(concurrent) = o.concurrent_dispatch {
                    text(
                        &mut words,
                        &[
                            "--concurrent-dispatch",
                            if concurrent { "on" } else { "off" },
                        ],
                    );
                }
                if let Some(q8_rows) = o.q8_three_rows {
                    text(
                        &mut words,
                        &["--q8-three-rows", if q8_rows { "on" } else { "off" }],
                    );
                }
            }
        }

        if o.context_length != 65_536 {
            let ctx_str = o.context_length.to_string();
            text(&mut words, &["--context-length", &ctx_str]);
        }
        if let Some(mem_gib) = o.native_memory_gib {
            let mem_str = mem_gib.to_string();
            text(&mut words, &["--native-memory-gib", &mem_str]);
        }

        for shard in &o.shards {
            words.push(path(shard));
        }
        words
    }

    /// `argv` the target would receive, for differential checks.
    pub fn argv(&self) -> Vec<Vec<u8>> {
        self.words()
    }

    fn start(&mut self) -> std::result::Result<(), StartError> {
        let o = &self.options;
        require(
            o.stack_execution == "direct" || o.stack_execution == "recurrent-replay",
            "unsupported owned startup execution mode",
        )?;
        require(
            matches!(
                o.context_length,
                8_192 | 32_768 | 65_536 | 131_072 | 262_144 | 524_288 | 1_048_576
            ),
            "unsupported owned worker context length",
        )?;
        require(
            o.context_length <= 131_072 || o.mtp_sidecar.as_os_str().is_empty(),
            "unsupported extended context or MTP sidecar",
        )?;
        require(
            o.verify_early_commit
                .is_none_or(|n| matches!(n, 0 | 2 | 4 | 8)),
            "unsupported verify early commit bound",
        )?;
        require(
            if o.qwen4 {
                o.native_memory_gib
                    .is_none_or(|gib| (24..=96).contains(&gib))
            } else {
                let required = match o.context_length {
                    524_288 => 104,
                    1_048_576 => 116,
                    _ => 96,
                };
                o.native_memory_gib.unwrap_or(96) == required
            },
            "unsupported owned worker native memory budget",
        )?;
        require(
            o.checkpoint_slots <= 4
                && o.checkpoint_budget_bytes <= (512 << 20)
                && (o.checkpoint_slots != 0) == (o.checkpoint_budget_bytes != 0)
                && (o.checkpoint_slots == 0 || o.stack_execution == "direct"),
            "owned broker requires paired bounded direct preparation",
        )?;
        if let Some(marker) = o.live_prompt_marker {
            require(
                marker < 248_320
                    && o.scalar_channel
                    && !o.dflash2_dir.as_os_str().is_empty()
                    && o.mtp_request_carry
                    && o.prefill_input512
                    && o.prefill_final_logits
                    && o.checkpoint_slots == 0,
                "live prompt marker requires direct DFlash2 final-input prefill",
            )?;
        }
        let executable = fixed_file(&o.executable)?;
        self.options.executable = executable;
        let o = &self.options;
        let expected_name = self.expected_executable_name()?;
        let executable_ok = o.executable.file_name().is_some_and(|name| {
            name.as_bytes() == expected_name.as_bytes()
                || (expected_name == "tokspur-native"
                    && name.as_bytes() == b"scalar-channel-target")
                || (expected_name == "scalar-channel-target"
                    && name.as_bytes() == b"tokspur-native")
        }) && CString::new(o.executable.as_os_str().as_bytes())
            .is_ok_and(|path| process::is_executable(&path));
        require(executable_ok, self.executable_refusal())?;
        self.options.policy = fixed_file(&self.options.policy)?;
        self.options.library = fixed_file(&self.options.library)?;
        require(
            self.options.mtp_sidecar.as_os_str().is_empty()
                || self.options.dflash2_dir.as_os_str().is_empty(),
            "cannot combine MTP sidecar and DFlash2 drafter",
        )?;
        require(
            !self.options.prompt_lookup
                || (!has_speculative(&self.options)
                    && !self.v8_mode()
                    && !self.options.scalar_channel
                    && self.options.checkpoint_slots == 0
                    && self.options.stack_execution == "direct"),
            "standalone prompt lookup requires direct execution without a speculative worker or broker",
        )?;
        if let Some(ref prec) = self.options.dflash2_precision {
            require(
                !self.options.dflash2_dir.as_os_str().is_empty()
                    && matches!(prec.as_str(), "q8_0" | "bf16"),
                "dflash2 precision requires --dflash2-dir and q8_0 or bf16",
            )?;
        }
        if let Some(ref tap_dtype) = self.options.dflash2_tap_dtype {
            require(
                !self.options.dflash2_dir.as_os_str().is_empty()
                    && matches!(tap_dtype.as_str(), "fp32" | "bf16"),
                "dflash2 tap dtype requires --dflash2-dir and fp32 or bf16",
            )?;
            require(
                tap_dtype != "bf16" || self.options.dflash2_precision.as_deref() != Some("bf16"),
                "BF16 DFlash2 tap staging requires q8_0 DFlash2 precision",
            )?;
        }
        if let Some(ref prop_sched) = self.options.dflash2_proposal_schedule {
            require(
                !self.options.dflash2_dir.as_os_str().is_empty()
                    && matches!(prop_sched.as_str(), "stock" | "horizon"),
                "dflash2 proposal schedule requires --dflash2-dir and stock or horizon",
            )?;
        }
        if let Some(ref ane_mode) = self.options.dflash2_ane {
            require(
                !self.options.dflash2_dir.as_os_str().is_empty()
                    && matches!(ane_mode.as_str(), "off" | "prime-only" | "full"),
                "dflash2 ane mode requires --dflash2-dir and off, prime-only or full",
            )?;
        }
        if let Some(ref gather) = self.options.dflash2_vocab_gather {
            require(
                !self.options.dflash2_dir.as_os_str().is_empty()
                    && self.options.dflash2_vocab_slice.is_none(),
                "dflash2 vocab gather requires --dflash2-dir and replaces --dflash2-vocab-slice",
            )?;
            validate_dflash2_vocab_gather(gather, 248_320)
                .map_err(|msg| StartError::Worker(WorkerError::Refused(msg)))?;
        }
        if !self.options.mtp_sidecar.as_os_str().is_empty() {
            self.options.mtp_sidecar = fixed_file(&self.options.mtp_sidecar)?;
        }
        if !self.options.dflash2_dir.as_os_str().is_empty() {
            self.options.dflash2_dir = fixed_dir(&self.options.dflash2_dir)?;
        }
        if self.options.qwen4 {
            require(
                self.options.shards.len() == 3
                    || (self.options.shards.len() == 1 && self.options.derived_pack.is_some()),
                "Qwen4 requires three target shards or one base file with a derived pack",
            )?;
        } else {
            require(
                self.options.shards.len() == 4
                    || (self.options.shards.len() == 1 && self.options.derived_pack.is_some()),
                // Match the native startup diagnostic for a missing pack.
                // Three shards are only valid on the Qwen4 branch above.
                if self.options.shards.len() == 3 {
                    "owned target requires four fixed shards or one base file with a derived pack"
                } else {
                    "owned target requires three or four fixed shards or one base file with a derived pack"
                },
            )?;
        }
        let mut distinct = BTreeSet::new();
        for i in 0..self.options.shards.len() {
            let shard = fixed_file(&self.options.shards[i])?;
            require(
                distinct.insert(shard.clone()),
                "owned target shard paths must be distinct",
            )?;
            self.options.shards[i] = shard;
        }
        for timeout in [
            self.options.startup_timeout,
            self.options.step_timeout,
            self.options.drain_timeout,
        ] {
            require(
                !timeout.is_zero() && timeout <= Duration::from_secs(24 * 3600),
                "invalid worker deadline bound",
            )?;
        }
        let ceiling = process::open_files_limit()
            .ok()
            .filter(|limit| *limit <= 1_048_576)
            .ok_or(WorkerError::Refused(
                "cannot bound inherited worker descriptors",
            ))?;
        let argv = self.words();
        if std::env::var_os("TOKSPUR_FORCE_METAL32").is_some_and(|v| v != "0" && v != "1") {
            return Err(WorkerError::Refused("TOKSPUR_FORCE_METAL32 must be 0 or 1").into());
        }
        let flash_reference =
            flash_reference_enabled(std::env::var_os("TOKSPUR_PERF_FLASH_REFERENCE").as_deref())?;
        let environment = worker_environment();
        let (control, control_child) = sysfd::socket_pair()
            .map_err(|e| pair_error(e, "cannot create worker control stream"))?;
        let (status, status_child) =
            sysfd::pipe_pair().map_err(|e| pair_error(e, "cannot create worker pipe"))?;
        let (input, input_child) = sysfd::socket_pair()
            .map_err(|e| pair_error(e, "cannot create worker control stream"))?;
        let (output, output_child) =
            sysfd::pipe_pair().map_err(|e| pair_error(e, "cannot create worker pipe"))?;
        let (error, error_child) =
            sysfd::pipe_pair().map_err(|e| pair_error(e, "cannot create worker pipe"))?;
        let (gate_read, gate_write) =
            sysfd::pipe_pair().map_err(|e| pair_error(e, "cannot create worker pipe"))?;
        // Parent ends are [0]; pipes return (read, write).
        let fds = GuardianFds {
            control: control_child.as_raw_fd(),
            status: status_child.as_raw_fd(),
            input: input_child.as_raw_fd(),
            output: output_child.as_raw_fd(),
            error: error_child.as_raw_fd(),
            gate_read: gate_read.as_raw_fd(),
            gate_write: gate_write.as_raw_fd(),
        };
        let plan = GuardianPlan::new(
            fds,
            ceiling as i32,
            process::current_pid(),
            &argv,
            &environment,
        )
        .map_err(|error| StartError::Cause(Box::new(error)))?;
        self.io.control = Some(control);
        self.io.status = Some(status);
        self.io.input = Some(input);
        self.io.output = Some(output);
        self.io.error = Some(error);
        let guardian = process::fork_guardian(&plan);
        drop((
            control_child,
            status_child,
            input_child,
            output_child,
            error_child,
            gate_read,
            gate_write,
        ));
        self.io.guardian_pid = guardian.map_err(WorkerError::GuardianLaunch)?;
        for fd in [
            &self.io.control,
            &self.io.status,
            &self.io.input,
            &self.io.output,
            &self.io.error,
        ]
        .into_iter()
        .flatten()
        {
            sysfd::make_nonblocking(fd.as_fd()).map_err(WorkerError::PipeConfigure)?;
        }
        let deadline = Instant::now() + self.options.startup_timeout;
        while !self.io.armed {
            require(
                Instant::now() < deadline && !self.io.status_eof,
                "owned guardian did not arm before the startup deadline",
            )?;
            self.io.pump(deadline, false, POLL_SLICE_MS)?;
        }
        self.io.send_control(b'L', deadline)?;
        while self.io.worker_pid < 0 {
            require(
                Instant::now() < deadline && !self.io.status_eof,
                "owned guardian did not identify its worker",
            )?;
            self.io.pump(deadline, false, POLL_SLICE_MS)?;
        }
        self.io.send_control(b'E', deadline)?;
        self.ready_value = Arc::new(self.io.next(deadline)?);
        require(
            self.ready_value.kind() == Kind::Object && event_is(&self.ready_value, "ready")?,
            "owned target did not emit a single ready event",
        )?;
        crate::mtp_wire::validate_live_prompt_points(
            &self.ready_value,
            self.options.live_prompt_marker.is_some(),
        )
        .map_err(WorkerError::MtpReady)?;
        require(
            self.ready_value
                .find("flash_reference_gain")?
                .map(|v| v.boolean())
                .transpose()?
                .unwrap_or(false)
                == flash_reference,
            "Flash-Next reference gain differs from the requested setting",
        )?;
        if !self.options.qwen4 && self.options.context_length > 262_144 {
            require(
                worker_integer(&self.ready_value, "flash_next_yarn_factor")? == 4
                    && worker_integer(&self.ready_value, "native_limit_bytes")?
                        == u64::from(self.options.native_memory_gib.unwrap_or_default()) << 30,
                "Flash-Next long context profile differs from the requested settings",
            )?;
        } else {
            require(
                self.ready_value.find("flash_next_yarn_factor")?.is_none(),
                "unexpected Flash-Next YaRN profile",
            )?;
        }
        if self.options.context_length != 65_536 {
            require(
                worker_integer(&self.ready_value, "context_length")?
                    == u64::from(self.options.context_length),
                "owned worker context length readiness differs",
            )?;
        } else if let Some(ctx) = self.ready_value.find("context_length")? {
            require(
                ctx.unsigned_integer()? == 65_536,
                "owned worker context length readiness differs",
            )?;
        }
        #[cfg(feature = "verify8")]
        if self.options.verify8 {
            #[cfg(feature = "branch8")]
            let branch8 = self.options.branch8;
            #[cfg(not(feature = "branch8"))]
            let branch8 = false;
            if branch8 {
                #[cfg(feature = "branch8")]
                crate::verify8::validate_branch8_ready(&self.ready_value)?;
                self.lane.verify_previous = Arc::clone(&self.ready_value);
            } else {
                crate::verify8::validate_verify8_ready(&self.ready_value)?;
            }
        }
        #[cfg(feature = "qsa-stage-v8")]
        {
            let staged = self.ready_value.find("qsa_stage_v8_prepared")?;
            let matches = staged.is_some() == self.options.stage8_present
                && match staged {
                    None => true,
                    Some(staged) => {
                        staged.boolean()?
                            && worker_field(&self.ready_value, "qsa_stage_v8_enabled")?.boolean()?
                                == self.options.stage8_enabled
                    }
                };
            require(
                matches,
                "owned staged-QSA readiness does not match the exact requested startup arm",
            )?;
        }
        #[cfg(feature = "fast-math")]
        if self.options.qwen4 && !has_speculative(&self.options) {
            require(
                self.options.fast_channel.is_none()
                    && !self
                        .ready_value
                        .object()?
                        .iter()
                        .any(|(name, _)| name.starts_with(b"qsa_channel_"))
                    && worker_field(&self.ready_value, "ple_gate_transform")?.string()?
                        == b"signed-root"
                    && worker_integer(&self.ready_value, "ple_gate_transform_schema")? == 1,
                "Qwen4 direct worker requires the signed-root PLE gate",
            )?;
        } else {
            require(
                crate::verify8::verify8_fast_math(&self.ready_value)? == self.options.fast_channel,
                "owned fast-math readiness does not match the exact requested startup arm",
            )?;
        }
        if self.options.scalar_channel {
            if has_speculative(&self.options) {
                let default_attn = if !self.options.dflash2_dir.as_os_str().is_empty() {
                    "split16"
                } else {
                    "serial"
                };
                let default_depth = if !self.options.dflash2_dir.as_os_str().is_empty() {
                    7
                } else {
                    1
                };
                crate::mtp_wire::validate_mtp_ready(
                    &self.ready_value,
                    self.options
                        .mtp_draft_attention
                        .as_deref()
                        .unwrap_or(default_attn),
                    self.options.mtp_request_carry,
                    self.options.mtp_depth.unwrap_or(default_depth),
                )
                .map_err(WorkerError::MtpReady)?;
                if let Some(ref prec) = self.options.dflash2_precision {
                    require(
                        worker_field(&self.ready_value, "native_dflash2_precision")?.string()?
                            == prec.as_bytes(),
                        "owned DFlash2 precision readiness differs",
                    )?;
                }
                if let Some(ref tap_dtype) = self.options.dflash2_tap_dtype {
                    require(
                        worker_field(&self.ready_value, "native_dflash2_tap_dtype")?.string()?
                            == tap_dtype.as_bytes()
                            && worker_integer(&self.ready_value, "native_dflash2_tap_gpu_bytes")?
                                > 0,
                        "owned DFlash2 tap dtype readiness differs",
                    )?;
                }
                if let Some(ref prop_sched) = self.options.dflash2_proposal_schedule {
                    require(
                        worker_field(&self.ready_value, "native_dflash2_proposal_schedule")?
                            .string()?
                            == prop_sched.as_bytes(),
                        "owned DFlash2 proposal schedule readiness differs",
                    )?;
                }
                if let Some(ref ane_mode) = self.options.dflash2_ane {
                    require(
                        worker_field(&self.ready_value, "native_dflash2_ane")?.string()?
                            == ane_mode.as_bytes(),
                        "owned DFlash2 ANE mode readiness differs",
                    )?;
                    let residency = worker_number(worker_field(
                        &self.ready_value,
                        "native_dflash2_ane_residency",
                    )?)?;
                    require(
                        (0.0..=1.0).contains(&residency)
                            && (ane_mode == "off" || residency >= 0.90),
                        "owned DFlash2 ANE residency readiness violates hardware floor",
                    )?;
                }
            }
            self.lane.last_response = Arc::clone(&self.ready_value);
        }
        if let Some(concurrent) = self.options.concurrent_dispatch {
            require(
                worker_integer(&self.ready_value, "concurrent_dispatch_schema")? == 1,
                "owned concurrent dispatch schema must be 1",
            )?;
            let expected_mode = if concurrent {
                b"on".as_slice()
            } else {
                b"off".as_slice()
            };
            require(
                worker_field(&self.ready_value, "concurrent_dispatch_mode")?.string()?
                    == expected_mode,
                "owned concurrent dispatch mode does not match requested option",
            )?;
            require(
                worker_integer(&self.ready_value, "concurrent_dispatch_barriers")? == 0,
                "owned concurrent dispatch barriers at startup must be zero",
            )?;
        } else if let Some(field) = self.ready_value.find("concurrent_dispatch_schema")? {
            require(
                field.is_null(),
                "unexpected owned concurrent dispatch readiness",
            )?;
        }
        if self.options.prepared_validation {
            require(
                worker_field(&self.ready_value, "native_prepared_validation")?.boolean()?,
                "prepared validation startup differs",
            )?;
        }
        if self.options.verify_cost_profile.is_some() {
            require(
                worker_field(&self.ready_value, "native_measured_controller")?.boolean()?
                    && worker_integer(&self.ready_value, "native_measured_timing_schema")? == 1,
                "measured controller startup differs",
            )?;
            let digest =
                worker_field(&self.ready_value, "native_controller_policy_digest")?.array()?;
            require(
                digest.len() == 32
                    && digest
                        .iter()
                        .all(|b| b.unsigned_integer().is_ok_and(|v| v <= 255)),
                "invalid negotiated controller digest",
            )?;
        }
        if self.options.dflash2_draft_policy == "auto" {
            require(
                worker_field(&self.ready_value, "native_dflash2_draft_policy")?.string()?
                    == b"auto",
                "drafting policy startup differs",
            )?;
        }
        if self.options.verify_m8_splits.is_some() {
            require(
                worker_field(&self.ready_value, "native_target_m8_split_digest")?
                    .string()?
                    .len()
                    == 64,
                "M8 split policy startup differs",
            )?;
        }
        for (name, requested) in [
            ("native_host_logit_views", self.options.host_logit_views),
            ("native_logit_topk", self.options.logit_topk),
            ("native_ple_async_gather", self.options.ple_async_gather),
            ("native_ple_ram_resident", self.options.ple_ram_resident),
            ("native_mtp_fast_round", self.options.mtp_fast_round),
            (
                "native_prefill_router_fast",
                self.options.prefill_router_fast,
            ),
            (
                "native_verify_hc_gdn_fused",
                self.options.verify_hc_gdn_fused,
            ),
            (
                "native_dflash2_defer_context",
                self.options.dflash2_defer_context,
            ),
            ("native_prefill_gdn_tb12", self.options.gdn_prefill_ported),
        ] {
            if let Some(requested) = requested {
                require(
                    worker_field(&self.ready_value, name)?.boolean()? == requested,
                    "owned host synchronisation readiness does not match requested option",
                )?;
            }
        }
        for (name, requested) in [
            ("native_dflash2_max_drafts", self.options.dflash2_max_drafts),
            (
                "native_dflash2_vocab_slice",
                self.options.dflash2_vocab_slice,
            ),
        ] {
            if let Some(requested) = requested {
                require(
                    worker_integer(&self.ready_value, name)? == u64::from(requested),
                    "owned DFlash2 numeric readiness does not match requested option",
                )?;
            }
        }
        if let Some(ref gather) = self.options.dflash2_vocab_gather {
            require(
                worker_field(&self.ready_value, "native_dflash2_vocab_gather")?.string()?
                    == gather.as_bytes(),
                "owned DFlash2 vocab gather readiness does not match requested option",
            )?;
            let gather_rows =
                worker_integer(&self.ready_value, "native_dflash2_vocab_gather_rows")?;
            require(
                (256..248_320).contains(&gather_rows) && gather_rows.is_multiple_of(32),
                "owned DFlash2 vocab gather row count readiness invalid",
            )?;
        }
        if self.options.checkpoint_slots != 0 {
            require(
                worker_field(&self.ready_value, "checkpoint_broker")?.boolean()?,
                "owned target did not prepare broker controls",
            )?;
            self.broker_storage(&self.ready_value)?;
            self.broker_epoch = worker_integer(&self.ready_value, "broker_epoch")?;
            require(self.broker_epoch != 0, "owned broker epoch is invalid")?;
        } else if let Some(broker) = self.ready_value.find("checkpoint_broker")? {
            require(!broker.boolean()?, "unexpected owned broker preparation")?;
        }
        self.io.idle_check()?;
        self.io.starting = false;
        Ok(())
    }

    /// The executable basename the explicit private startup mode requires.
    fn expected_executable_name(&self) -> std::result::Result<&'static str, StartError> {
        #[cfg(feature = "verify8")]
        {
            let o = &self.options;
            if scalar_channel_transport(o) {
                return Ok("scalar-channel-target");
            }
            #[cfg(feature = "branch8")]
            let branch_transport =
                o.branch8 && o.verify8 && o.checkpoint_slots != 0 && o.checkpoint_budget_bytes != 0;
            #[cfg(not(feature = "branch8"))]
            let branch_transport = false;
            #[cfg(feature = "branch8")]
            require(
                !o.branch8 || (branch_transport && o.stack_execution == "direct"),
                "branch8 worker requires explicit V8/history/direct consent",
            )?;
            #[cfg(feature = "qsa-stage-v8")]
            require(
                (!o.stage8_enabled || o.stage8_present)
                    && (!o.stage8_present || (branch_transport && o.stack_execution == "direct")),
                "staged HTTP worker requires selector presence and explicit branch8/V8/direct/history consent",
            )?;
            #[cfg(feature = "fast-math")]
            require(
                o.fast_channel.is_none()
                    || (branch_transport && o.stage8_present && o.stage8_enabled),
                "fast HTTP math requires explicit staged-ON branch8/V8/history consent",
            )?;
            require(
                !o.verify8
                    || (o.stack_execution == "direct"
                        && (branch_transport
                            || (o.checkpoint_slots == 0 && o.checkpoint_budget_bytes == 0))),
                "private HTTP V8 requires fixed direct execution without checkpoints",
            )?;
            Ok(if branch_transport {
                "branch8-target"
            } else if o.verify8 {
                "verify8-target"
            } else {
                "tokspur-native"
            })
        }
        #[cfg(not(feature = "verify8"))]
        {
            Ok("tokspur-native")
        }
    }

    fn executable_refusal(&self) -> &'static str {
        if cfg!(feature = "verify8") {
            "owned worker executable does not match the explicit private startup mode"
        } else {
            "only an explicit owned tokspur-native executable is admitted"
        }
    }

    /// `invalidate()`: fail, require a reset, close the lifetime endpoint and drain. Shutdown failures are swallowed, as in the C++.
    fn invalidate(&mut self) {
        self.io.failed = true;
        if self.live_lanes.take().is_some() {
            self.lane = LaneState::default();
        }
        self.lane.needs_reset = true;
        self.io.control = None;
        if self.io.shutdown().is_err() {
            // The guardian remains responsible; admission is already failed.
        }
    }

    pub fn ready(&self) -> &Json {
        &self.ready_value
    }

    /// No active command, no failure/EOF, and nothing readable on the status pipe.
    pub fn alive(&self) -> bool {
        let io = &self.io;
        if io.failed || io.closed || io.worker_exited || io.out_eof || io.status_eof {
            return false;
        }
        let mut status = [PollFd {
            fd: raw(&io.status, false),
            events: POLLIN,
            revents: 0,
        }];
        sysfd::poll(&mut status, 0).is_ok_and(|ready| ready == 0)
    }

    pub fn options(&self) -> &WorkerOptions {
        &self.options
    }

    pub fn last_response(&self) -> &Json {
        &self.lane.last_response
    }

    pub fn worker_pid(&self) -> Option<u32> {
        if self.io.worker_pid > 0 {
            Some(self.io.worker_pid as u32)
        } else {
            None
        }
    }

    pub fn guardian_pid(&self) -> Option<u32> {
        if self.io.guardian_pid > 0 {
            Some(self.io.guardian_pid as u32)
        } else {
            None
        }
    }

    pub fn abort_mtp_generation(&mut self, deadline: Instant) -> Result<()> {
        if self.io.failed || self.io.closed || self.resync_after_pressure {
            return Ok(());
        }
        let generation = match self.lane.last_response.find("native_mtp_generation") {
            Ok(Some(g)) => g,
            _ => return Ok(()),
        };
        let active = worker_field(generation, "active")
            .ok()
            .and_then(|a| a.boolean().ok())
            .unwrap_or(false);
        if !active {
            return Ok(());
        }
        let id = worker_integer(generation, "id")?;
        let job = Json::new_object([
            ("tokens", Json::Array(Vec::new())),
            ("generate", Json::integer(0)),
            ("reset", Json::Bool(false)),
            (
                "mtp_generation",
                Json::new_object([("id", Json::integer(id)), ("abort", Json::Bool(true))]),
            ),
        ]);
        let result = self.request(&job, deadline, None, None);
        if let Err(error) = result {
            if !matches!(error, WorkerError::HostMemoryPressure) {
                self.invalidate();
            }
            return Err(error);
        }
        self.lane.needs_reset = true;
        Ok(())
    }

    /// Throws unless the exact guardian wait, worker exit and pipe drain are verified.
    pub fn close(&mut self) -> Result<()> {
        self.io.shutdown()
    }

    /// Validates, submits and drains one command.
    pub fn request(
        &mut self,
        body: &Json,
        deadline: Instant,
        mut cancelled: Option<CancelProbe<'_>>,
        mut on_token: Option<TokenSink<'_>>,
    ) -> Result<Json> {
        // Validate admission before a single request byte is written.
        require(
            !self.io.failed && !self.io.closed,
            "owned worker context is unavailable; no automatic restart",
        )?;
        require(
            body.kind() == Kind::Object,
            "owned worker command must be an object",
        )?;
        let admitted = match self.admit(body) {
            Ok(admitted) => admitted,
            Err(error) if error.is_refused() => return Err(error),
            Err(other) => return Err(WorkerError::EncodeBeforeSubmit(Box::new(other))),
        };
        let pacing = self.pacing.as_ref().filter(|_| {
            admitted.control || admitted.input_count != 0 || admitted.output_count != 0
        });
        if cancelled_before_submit(pacing, deadline, &mut cancelled)? {
            self.lane.needs_reset = true;
            return Err(WorkerError::Cancelled(
                "owned request cancelled before submission",
            ));
        }
        let pace_work = pacing.is_some();
        let deadline = deadline.min(Instant::now() + self.options.step_timeout);
        require(
            Instant::now() < deadline,
            "owned request deadline expired before submission",
        )?;
        let mut command = self.broker_command;
        let mut lease = self.broker_lease;
        let before = self.broker_position;
        #[cfg(feature = "verify8")]
        let verify_inputs = if self.options.verify8 && !admitted.control && !admitted.mtp_abort {
            let policy = if admitted.reset {
                worker_field(body, "sampling")?.clone()
            } else {
                self.lane.verify_sampling.clone()
            };
            let seed = if admitted.reset {
                worker_integer(body, "seed")?
            } else {
                self.lane.verify_seed
            };
            Some((policy, seed))
        } else {
            None
        };
        // Validators pin immutable snapshots while submit publishes the next
        // reply. A packet need not deep-copy readiness or its entire predecessor.
        let mtp_snapshots = if has_speculative(&self.options) {
            Some((
                Arc::clone(&self.ready_value),
                Arc::clone(&self.lane.last_response),
            ))
        } else {
            None
        };
        let mut mtp_reply = match &mtp_snapshots {
            Some((ready, previous)) => Some(
                crate::mtp_wire::MtpWireReply::new(
                    ready,
                    previous,
                    body,
                    self.resync_after_pressure,
                )
                .map_err(WorkerError::MtpBeforeSubmit)?,
            ),
            None => None,
        };
        #[cfg(feature = "verify8")]
        let snapshots = verify_inputs.as_ref().map(|_| {
            (
                Arc::clone(&self.ready_value),
                Arc::clone(&self.lane.verify_previous),
            )
        });
        #[cfg(feature = "verify8")]
        let mut verify = match (&verify_inputs, &snapshots) {
            (Some((policy, seed)), Some((ready, previous))) => {
                #[cfg(feature = "branch8")]
                let branch8 = self.options.branch8;
                #[cfg(not(feature = "branch8"))]
                let branch8 = false;
                Some(Verify8Reply::new(Verify8Context {
                    ready,
                    previous,
                    job: body,
                    before: self.lane.verify_position,
                    policy,
                    seed: *seed,
                    reset_resync: false,
                    branch8,
                })?)
            }
            _ => None,
        };
        let envelope;
        let wire = if self.broker_epoch != 0 {
            require(command < u64::MAX, "owned broker command space exhausted")?;
            command += 1;
            if admitted.begin || admitted.reset {
                require(lease < u64::MAX, "owned broker lease space exhausted")?;
                lease += 1;
            }
            let mut fields = body.object()?.clone();
            fields.push((b"broker_epoch".to_vec(), Json::integer(self.broker_epoch)));
            fields.push((b"command_id".to_vec(), Json::integer(command)));
            fields.push((b"lease_id".to_vec(), Json::integer(lease)));
            fields.push((
                b"expected_prefix".to_vec(),
                Json::integer(u64::from(before)),
            ));
            #[cfg(feature = "branch8")]
            if self.options.branch8 {
                fields.push((b"broker_protocol".to_vec(), Json::from("branch8-v1")));
                fields.push((b"broker_batch_width".to_vec(), Json::integer(8)));
            }
            envelope = Json::Object(fields);
            &envelope
        } else {
            body
        };
        let mut bytes = wire.dump_limited(self.io.line_limit - 1)?;
        bytes.push(b'\n');
        let submission = Submission {
            body,
            bytes: &bytes,
            admitted: &admitted,
            command,
            lease,
            before,
            deadline,
            mtp_reply: mtp_reply.as_mut(),
            #[cfg(feature = "verify8")]
            verify: verify.as_mut(),
            #[cfg(feature = "verify8")]
            verify_inputs: verify_inputs.as_ref(),
            #[cfg(not(feature = "verify8"))]
            _snapshots: std::marker::PhantomData,
        };
        let started = pace_work.then(Instant::now);
        let outcome = self.submit(submission, &mut cancelled, &mut on_token);
        if let (Some(pacing), Some(started)) = (&mut self.pacing, started) {
            pacing.charge(started, Instant::now());
        }
        match outcome {
            Ok(value) => Ok(value),
            Err(CommandError::HostMemoryPressure) => {
                // A native pressure reset retires the entire set of GPU bindings.
                if self.live_lanes.is_some() {
                    self.invalidate();
                }
                Err(WorkerError::HostMemoryPressure)
            }
            Err(CommandError::Cancelled(reason)) => Err(WorkerError::Cancelled(reason)),
            Err(CommandError::Cause(cause)) => {
                self.invalidate();
                Err(WorkerError::CommandInvalidated(cause))
            }
        }
    }

    /// The command-shape admission block (C++ `try` before submission).
    fn admit(&self, body: &Json) -> Result<Admitted> {
        let tokens = body.find("tokens")?;
        let mut admitted = Admitted {
            output_count: 0,
            input_count: 0,
            reset: false,
            begin: false,
            allow_restore: false,
            control: false,
            operation: Vec::new(),
            mtp_abort: false,
        };
        if let Some(op) = body.find("op")? {
            require(
                self.broker_epoch != 0,
                "owned broker controls require explicit startup preparation",
            )?;
            admitted.operation = op.string()?.to_vec();
            admitted.control = true;
            admitted.begin = admitted.operation == b"branch_begin";
            require(
                admitted.begin || admitted.operation == b"branch_capture",
                "unknown owned broker operation",
            )?;
            if admitted.begin {
                worker_keys(
                    body,
                    &[
                        "op",
                        "prompt_ids",
                        "generation_requested",
                        "allow_restore",
                        "sampling",
                        "seed",
                    ],
                )?;
                let prompt = worker_field(body, "prompt_ids")?.array()?;
                require(
                    !prompt.is_empty() && prompt.len() <= self.options.context_length as usize,
                    "owned broker future prompt bound",
                )?;
                for token in prompt {
                    require(
                        token.unsigned_integer()? < 248_320,
                        "owned broker future token bound",
                    )?;
                }
                worker_field(body, "generation_requested")?.boolean()?;
                admitted.allow_restore = worker_field(body, "allow_restore")?.boolean()?;
                require(
                    !admitted.allow_restore || self.broker_lease != 0,
                    "owned broker reuse requires an established lease",
                )?;
                let policy = worker_field(body, "sampling")?;
                worker_keys(policy, &["temperature", "top_k", "top_p", "min_p"])?;
                let top_p = worker_number(worker_field(policy, "top_p")?)?;
                let min_p = worker_number(worker_field(policy, "min_p")?)?;
                require(
                    worker_number(worker_field(policy, "temperature")?)? == 0.0
                        && worker_integer(policy, "top_k")? <= 248_320
                        && top_p > 0.0
                        && top_p <= 1.0
                        && (0.0..=1.0).contains(&min_p),
                    "owned broker requires bounded greedy sampling",
                )?;
                worker_integer(body, "seed")?;
            } else {
                worker_keys(body, &["op"])?;
            }
        } else {
            let generate = body.find("generate")?;
            let clear = body.find("reset")?;
            let (Some(tokens), Some(generate), Some(clear)) = (tokens, generate, clear) else {
                return Err(WorkerError::Refused("owned worker command shape refused"));
            };
            require(
                tokens.kind() == Kind::Array
                    && generate.kind() == Kind::Number
                    && clear.kind() == Kind::Boolean,
                "owned worker command shape refused",
            )?;
            admitted.output_count = generate.unsigned_integer()?;
            admitted.input_count = tokens.array()?.len() as u64;
            admitted.reset = clear.boolean()?;
            for token in tokens.array()? {
                require(
                    token.unsigned_integer()? < 248_320,
                    "owned input token is outside vocabulary",
                )?;
            }
            let (inputs, outputs) = (admitted.input_count, admitted.output_count);
            let mut mtp_abort = false;
            if let Some(generation) = body.find("mtp_generation")? {
                if let Some(abort) = generation.find("abort")? {
                    mtp_abort = abort.boolean()?;
                } else {
                    worker_keys(
                        generation,
                        &[
                            "id",
                            "abort",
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
                }
            }
            admitted.mtp_abort = mtp_abort;
            if has_speculative(&self.options) {
                let input_limit = crate::mtp_wire::mtp_input_packet(&self.ready_value)? as u64;
                let output_limit = crate::mtp_wire::mtp_output_packet(&self.ready_value)? as u64;
                require(
                    (inputs >= 1 && inputs <= input_limit && outputs == 0)
                        || (inputs == 0 && outputs >= 1 && outputs <= output_limit)
                        || (mtp_abort && inputs == 0 && outputs == 0 && !admitted.reset)
                        || (inputs == 0
                            && outputs == 0
                            && !admitted.reset
                            && self.options.scalar_channel
                            && body.find("agent_batch")?.is_some()
                            && self.last_response().find("agent_batch")?.is_some()),
                    "MTP commands exceed the negotiated input or output bound",
                )?;
                if self.options.scalar_channel {
                    // Parked prompt identity and seed inheritance are negotiated at worker startup.
                    let ssd_checkpoint = self
                        .ready_value
                        .find("checkpoint_ssd_enabled")?
                        .is_some_and(|v| v.boolean().is_ok_and(|b| b));
                    let lane = if self.live_lanes.is_some() {
                        // Prompt identity is still required across prefill packets.
                        // Restore, transient verification and batching use different layouts.
                        &["lane_prompt", "plain_start_frames", "live_inherited"][..]
                    } else if self.options.parked_lanes_mib > 0 {
                        &[
                            "lane_prompt",
                            "lane_inherit_seed",
                            "retry_prompt",
                            "transient_verifier",
                            "plain_start_frames",
                        ][..]
                    } else if ssd_checkpoint {
                        &["lane_prompt"][..]
                    } else {
                        &[][..]
                    };
                    let base: &[&str] = if self.options.mtp_request_carry {
                        &[
                            "tokens",
                            "generate",
                            "reset",
                            "stop_ids",
                            "sampling",
                            "seed",
                            "mtp_generation",
                            "prefill_final",
                        ]
                    } else {
                        &[
                            "tokens", "generate", "reset", "stop_ids", "sampling", "seed",
                        ]
                    };
                    let batch = if self.live_lanes.is_none()
                        && self.options.parked_lanes_mib > 0
                        && self.options.mtp_request_carry
                        && self
                            .ready_value
                            .find("agent_batch_v2")?
                            .is_some_and(|v| v.boolean().is_ok_and(|b| b))
                    {
                        &["agent_batch"][..]
                    } else {
                        &[][..]
                    };
                    let live = if self.options.live_prompt_marker.is_some() {
                        &["retain_live_prompt"][..]
                    } else {
                        &[][..]
                    };
                    worker_key_groups(body, &[base, lane, batch, live])?;
                }
            } else if mtp_abort {
                require(
                    inputs == 0 && outputs == 0 && !admitted.reset,
                    "MTP abort must have zero tokens and no reset",
                )?;
            } else if self.options.prompt_lookup {
                require(
                    (inputs == 1 && outputs == 0) || (inputs == 0 && (1..=8).contains(&outputs)),
                    "prompt lookup requires one input or up to eight outputs",
                )?;
            } else if self.v8_mode() {
                require(
                    inputs <= 8 && outputs <= 8 && (inputs != 0) != (outputs != 0),
                    "private HTTP V8 commands require <=8 input OR output tokens",
                )?;
            } else {
                require(
                    inputs <= 1 && outputs <= 1 && inputs + outputs <= 1,
                    "owned worker commands are bounded to one model step",
                )?;
            }
            if self.broker_epoch != 0 {
                if self.branch8_mode() {
                    worker_keys(
                        body,
                        &[
                            "tokens",
                            "generate",
                            "reset",
                            "stop_ids",
                            "sampling",
                            "seed",
                            "prompt_lookup",
                            "mtp_generation",
                        ],
                    )?;
                } else {
                    worker_keys(
                        body,
                        &[
                            "tokens",
                            "generate",
                            "reset",
                            "stop_ids",
                            "sampling",
                            "seed",
                            "mtp_generation",
                        ],
                    )?;
                }
            }
        }
        require(
            !self.resync_after_pressure || admitted.reset,
            "host memory pressure requires a fresh input with reset",
        )?;
        require(
            !self.lane.needs_reset
                || admitted.reset
                || (admitted.begin && !admitted.allow_restore)
                || admitted.mtp_abort,
            "cancelled/ambiguous context requires an explicit cold reset",
        )?;
        require(
            self.broker_epoch == 0 || admitted.begin || admitted.reset || self.broker_lease != 0,
            "owned broker requires an initial reset or begin",
        )?;
        if let Some(lanes) = &self.live_lanes {
            lanes.admit_packet(body, &admitted)?;
        }
        Ok(admitted)
    }

    fn v8_mode(&self) -> bool {
        #[cfg(feature = "verify8")]
        {
            self.options.verify8
        }
        #[cfg(not(feature = "verify8"))]
        {
            false
        }
    }

    fn branch8_mode(&self) -> bool {
        #[cfg(feature = "branch8")]
        {
            self.options.branch8
        }
        #[cfg(not(feature = "branch8"))]
        {
            false
        }
    }
}

/// One encoded command and everything its drain needs.
struct Submission<'s, 'a> {
    body: &'s Json,
    bytes: &'s [u8],
    admitted: &'s Admitted,
    command: u64,
    lease: u64,
    before: u32,
    deadline: Instant,
    mtp_reply: Option<&'s mut crate::mtp_wire::MtpWireReply<'a>>,
    #[cfg(feature = "verify8")]
    verify: Option<&'s mut Verify8Reply<'a>>,
    #[cfg(feature = "verify8")]
    verify_inputs: Option<&'s (Json, u64)>,
    #[cfg(not(feature = "verify8"))]
    _snapshots: std::marker::PhantomData<&'a ()>,
}

impl OwnedWorker {
    /// Drains one submitted command. A validated pressure refusal requires a fresh input and preserves the worker.
    fn submit(
        &mut self,
        submission: Submission<'_, '_>,
        cancelled: &mut Option<CancelProbe<'_>>,
        on_token: &mut Option<TokenSink<'_>>,
    ) -> std::result::Result<Json, CommandError> {
        let Submission {
            body,
            bytes,
            admitted,
            command,
            lease,
            before,
            deadline,
            mut mtp_reply,
            #[cfg(feature = "verify8")]
            mut verify,
            #[cfg(feature = "verify8")]
            verify_inputs,
            ..
        } = submission;
        let mut cancellation = false;
        let mut timed_out = false;
        let mut consumer_failure = false;
        let mut drain_deadline = deadline;
        self.io.idle_check()?;
        let mut sent = 0;
        let mut write_deadline = deadline;
        let mut write_cancelled = false;
        while sent < bytes.len() {
            require(
                Instant::now() < write_deadline,
                "owned request submission deadline expired",
            )?;
            let Some(input) = self.io.input.as_ref() else {
                return Err(CommandError::Cause(None));
            };
            match sysfd::send(input.as_fd(), &bytes[sent..], 0) {
                Ok(n) if n > 0 => sent += n,
                Ok(_) => return Err(CommandError::Cause(None)),
                Err(error) => match error.raw_os_error() {
                    Some(EINTR) => continue,
                    Some(EAGAIN) => {
                        if !write_cancelled && !consumer_failure {
                            match cancelled.as_mut().map(|probe| probe()) {
                                Some(Ok(true)) => {
                                    if sent == 0 {
                                        self.lane.needs_reset = true;
                                        return Err(CommandError::Cancelled(
                                            "owned request cancelled before submission",
                                        ));
                                    }
                                    write_cancelled = true;
                                    self.lane.needs_reset = true;
                                    write_deadline = write_deadline
                                        .min(Instant::now() + self.options.drain_timeout);
                                }
                                Some(Err(probe_err)) => {
                                    if sent == 0 {
                                        return Err(CommandError::from(probe_err));
                                    }
                                    consumer_failure = true;
                                    self.lane.needs_reset = true;
                                    write_deadline = write_deadline
                                        .min(Instant::now() + self.options.drain_timeout);
                                }
                                Some(Ok(false)) | None => {}
                            }
                            require(
                                Instant::now() < write_deadline,
                                "owned request submission deadline expired",
                            )?;
                        }
                        self.io
                            .pump_channels(write_deadline, false, POLL_SLICE_MS, true)?;
                    }
                    _ => return Err(CommandError::Cause(Some(Box::new(error)))),
                },
            }
        }
        if write_cancelled && !consumer_failure {
            cancellation = true;
        }
        if cancellation || consumer_failure {
            self.lane.needs_reset = true;
            drain_deadline = deadline.max(Instant::now() + self.options.drain_timeout);
        }
        if self.broker_epoch != 0 {
            self.broker_command = command;
            self.broker_lease = lease;
        }
        let mut token_events: u64 = 0;
        let mut observed: Option<u64> = None;
        let mut lookup_rounds = 0u64;
        loop {
            if !cancellation && !timed_out && !consumer_failure {
                match cancelled.as_mut().map(|probe| probe()) {
                    Some(Ok(value)) => cancellation = value,
                    Some(Err(_)) => consumer_failure = true,
                    None => {}
                }
                timed_out = Instant::now() >= deadline;
                if cancellation || timed_out || consumer_failure {
                    self.lane.needs_reset = true;
                    drain_deadline = deadline.max(Instant::now() + self.options.drain_timeout);
                }
            }
            let draining = cancellation || timed_out || consumer_failure;
            if !self.io.pending.contains(&b'\n') {
                require(
                    !self.io.out_eof && !self.io.worker_exited && !self.io.status_eof,
                    "owned target ended during a command",
                )?;
                require(
                    !draining || Instant::now() < drain_deadline,
                    "owned cancelled/deadline command did not drain in time",
                )?;
                self.io.pump(
                    if draining { drain_deadline } else { deadline },
                    false,
                    POLL_SLICE_MS,
                )?;
                continue;
            }
            let value = self
                .io
                .next(if draining { drain_deadline } else { deadline })?;
            require(
                value.kind() == Kind::Object,
                "owned target emitted a nonobject event",
            )?;
            if self.options.scalar_channel
                && self.broker_epoch == 0
                && mtp_reply.is_some()
                && event_is(&value, "error")?
                && host_pressure_refusal(&value, self.options.context_length)?
            {
                self.io.idle_check()?;
                self.resync_after_pressure = true;
                return Err(CommandError::HostMemoryPressure);
            }
            if let Some(reply) = mtp_reply.as_deref_mut()
                && !event_is(&value, "done")?
            {
                reply.event(&value)?;
                continue;
            }
            #[cfg(feature = "verify8")]
            if let Some(reply) = verify.as_deref_mut()
                && !event_is(&value, "done")?
            {
                if self.broker_epoch != 0 {
                    self.broker_identity(&value, command, lease)?;
                }
                reply.event(&value)?;
                continue; // No token/round callback before complete admission.
            }
            if self.options.prompt_lookup && event_is(&value, "generation_round")? {
                lookup_rounds += 1;
                let base = worker_integer(&value, "round_base")?;
                let end = worker_integer(&value, "committed_prefix")?;
                require(
                    lookup_rounds <= admitted.output_count
                        && worker_integer(&value, "round_id")? == lookup_rounds
                        && end > base
                        && end - base <= admitted.output_count - token_events,
                    "invalid direct lookup round",
                )?;
                continue;
            }
            if event_is(&value, "token")? || event_is(&value, "mtp_round")? {
                if event_is(&value, "token")? {
                    token_events += 1;
                    require(
                        !admitted.control
                            && token_events
                                <= if self.options.prompt_lookup {
                                    admitted.output_count
                                } else {
                                    1
                                },
                        "owned target emitted unsolicited/excess token events",
                    )?;
                    if self.broker_epoch != 0 {
                        self.broker_identity(&value, command, lease)?;
                        let id = worker_integer(&value, "id")?;
                        let base = if admitted.reset { 0 } else { u64::from(before) };
                        require(
                            admitted.output_count == 1
                                && id < 248_320
                                && worker_integer(&value, "committed_prefix")? == base + 1,
                            "owned broker token publication mismatch",
                        )?;
                        observed = Some(id);
                    }
                }
                if !draining
                    && let Some(sink) = on_token.as_mut()
                    && sink(&value).is_err()
                {
                    consumer_failure = true;
                    self.lane.needs_reset = true;
                    drain_deadline = deadline.max(Instant::now() + self.options.drain_timeout);
                }
            } else if event_is(
                &value,
                if admitted.control {
                    "control_done"
                } else {
                    "done"
                },
            )? {
                if let Some(round) = value.find("live_round")? {
                    require(
                        self.live_lanes.is_some()
                            && mtp_reply.is_some()
                            && admitted.output_count != 0
                            && round.boolean()?
                            && worker_field(
                                worker_field(&value, "native_mtp_generation")?,
                                "active",
                            )?
                            .boolean()?,
                        "unexpected compact live generation reply",
                    )?;
                }
                let mtp_events = match mtp_reply.as_deref_mut() {
                    Some(reply) => {
                        reply.finish(&value)?;
                        if admitted.mtp_abort && self.live_lanes.is_some() {
                            live_lanes::validate_abort(body, &value)?;
                        }
                        Some(reply.events())
                    }
                    None => None,
                };
                // Preserve the physical frontier even if a later cancellation
                // suppresses publication. Abort and lane switches depend on it.
                if self.options.scalar_channel {
                    if admitted.input_count != 0
                        && let Some(lanes) = &mut self.live_lanes
                    {
                        lanes.commit_input(&value)?;
                    }
                    self.lane.last_response = Arc::new(value.clone());
                }
                #[cfg(feature = "verify8")]
                let admitted_events = match verify.as_deref_mut() {
                    Some(reply) => {
                        reply.finish(&value)?;
                        let events = reply.events()?;
                        self.lane.verify_previous = Arc::new(value.clone());
                        if let Some((policy, seed)) = verify_inputs {
                            self.lane.verify_sampling = policy.clone();
                            self.lane.verify_seed = *seed;
                        }
                        self.lane.verify_position =
                            worker_integer(&value, "committed_prefix")? as u32;
                        Some(events)
                    }
                    None => None,
                };
                if self.broker_epoch != 0 {
                    self.broker_identity(&value, command, lease)?;
                    self.broker_storage(&value)?;
                    let position = worker_integer(&value, "committed_prefix")?;
                    require(
                        position <= u64::from(self.options.context_length)
                            && worker_integer(&value, "checkpoint_retained")?
                                <= u64::from(self.options.checkpoint_slots),
                        "owned broker prefix/retention bound",
                    )?;
                    let generated = worker_field(&value, "generated_ids")?.array()?;
                    if admitted.control {
                        self.control_reply(body, &value, admitted, before, position, token_events)?;
                    } else {
                        #[cfg(feature = "verify8")]
                        let verified = admitted_events.is_some();
                        #[cfg(not(feature = "verify8"))]
                        let verified = false;
                        if verified {
                            #[cfg(feature = "verify8")]
                            require(
                                position == u64::from(self.lane.verify_position),
                                "owned branch8 verified prefix mismatch",
                            )?;
                        } else {
                            let base = if admitted.reset { 0 } else { u64::from(before) };
                            require(
                                position == base + admitted.input_count + admitted.output_count
                                    && generated.len() as u64 == admitted.output_count
                                    && token_events == admitted.output_count
                                    && match observed {
                                        None => true,
                                        Some(id) => generated[0].unsigned_integer()? == id,
                                    },
                                "owned broker step publication mismatch",
                            )?;
                        }
                    }
                    let sampling = worker_field(&value, "sampling")?;
                    require(
                        worker_field(sampling, "valid")?.boolean()?
                            && worker_integer(sampling, "entropy_prefix")? == position,
                        "owned broker entropy publication mismatch",
                    )?;
                    self.broker_position = position as u32;
                }
                self.io.idle_check()?;
                if consumer_failure {
                    return Err(CommandError::Cause(Some(Box::new(CallbackFailed))));
                }
                if cancellation {
                    return Err(CommandError::Cancelled(
                        "owned request cancelled after its current step drained; reset required",
                    ));
                }
                if timed_out {
                    return Err(CommandError::Cause(None));
                }
                if let (Some(events), Some(sink)) = (mtp_events, on_token.as_mut()) {
                    for event in events {
                        let stop = match cancelled.as_mut().map(|probe| probe()) {
                            Some(Ok(value)) => value,
                            Some(Err(error)) => return Err(CommandError::from(error)),
                            None => false,
                        };
                        if stop {
                            self.lane.needs_reset = true;
                            return Err(CommandError::Cancelled(
                                "MTP cancelled after admitted drain; reset required",
                            ));
                        }
                        self.lane.needs_reset = true;
                        sink(event)?;
                    }
                }
                #[cfg(feature = "verify8")]
                if let (Some(events), Some(sink)) = (admitted_events, on_token.as_mut()) {
                    for event in events {
                        let stop = match cancelled.as_mut().map(|probe| probe()) {
                            Some(Ok(value)) => value,
                            Some(Err(error)) => return Err(CommandError::from(error)),
                            None => false,
                        };
                        if stop {
                            self.lane.needs_reset = true;
                            return Err(CommandError::Cancelled(
                                "private V8 cancelled after admitted drain; reset required",
                            ));
                        }
                        // Callback failures invalidate, not a second drain of an already completed command.
                        sink(event)?;
                    }
                }
                self.lane.needs_reset = false;
                self.resync_after_pressure = false;
                if !self.options.scalar_channel {
                    self.lane.last_response = Arc::new(value.clone());
                }
                return Ok(value);
            } else {
                return Err(CommandError::Cause(None));
            }
        }
    }

    /// Zero-model-step control completion checks.
    fn control_reply(
        &mut self,
        body: &Json,
        value: &Json,
        admitted: &Admitted,
        before: u32,
        position: u64,
        token_events: u64,
    ) -> Result<()> {
        #[cfg(feature = "branch8")]
        if self.options.branch8 {
            crate::verify8::validate_branch8_control(
                &self.ready_value,
                &self.lane.verify_previous,
                body,
                value,
                false,
            )?;
            self.lane.verify_previous = Arc::new(value.clone());
            self.lane.verify_position = position as u32;
            if admitted.begin {
                self.lane.verify_sampling = worker_field(body, "sampling")?.clone();
                self.lane.verify_seed = worker_integer(body, "seed")?;
            }
        }
        let generated = worker_field(value, "generated_ids")?.array()?;
        require(
            worker_field(value, "op")?.string()? == admitted.operation.as_slice()
                && worker_integer(value, "model_steps")? == 0
                && generated.is_empty()
                && token_events == 0,
            "owned control executed model work",
        )?;
        let outcome = worker_field(value, "outcome")?.string()?;
        let common = worker_integer(value, "common_prefix")?;
        let before = u64::from(before);
        if admitted.begin {
            let count = worker_field(body, "prompt_ids")?.array()?.len() as u64;
            require(
                common <= before.min(count)
                    && (admitted.allow_restore || common == 0)
                    && position <= common
                    && ((outcome == b"cold_miss" && position == 0)
                        || (outcome == b"restored" && position != 0 && admitted.allow_restore)),
                "owned broker restore selection mismatch",
            )?;
            let sampling = worker_field(value, "sampling")?;
            require(
                worker_integer(sampling, "seed")? == worker_integer(body, "seed")?,
                "owned broker seed changed",
            )?;
            for (name, parameter) in worker_field(body, "sampling")?.object()? {
                let observed = sampling
                    .find(name)?
                    .ok_or(WorkerError::Refused("missing owned broker field"))?;
                require(
                    worker_number(observed)? == worker_number(parameter)?,
                    "owned broker sampling policy changed",
                )?;
            }
        } else {
            require(
                outcome == b"captured" && position == before && common == before,
                "owned broker capture prefix mismatch",
            )?;
        }
        let logits = worker_field(value, "logits_available")?.boolean()?;
        let stop = worker_field(value, "stop_id")?;
        require(
            logits == (position != 0)
                && (stop.is_null() || (logits && stop.unsigned_integer()? < 248_320))
                && worker_field(value, "continuation_allowed")?.boolean()?
                    == (logits && stop.is_null()),
            "owned broker terminal/logit metadata mismatch",
        )
    }
}

fn flash_reference_enabled(value: Option<&std::ffi::OsStr>) -> Result<bool> {
    match value {
        None => Ok(false),
        Some(v) if v == "0" => Ok(false),
        Some(v) if v == "1" => Ok(true),
        _ => Err(WorkerError::Refused(
            "TOKSPUR_PERF_FLASH_REFERENCE must be 0 or 1",
        )),
    }
}

const WORKER_PROFILE_ENV_ALLOWLIST: [&str; 11] = [
    "TOKSPUR_KV_MODE",
    "TOKSPUR_AGENT_BATCH",
    "TOKSPUR_QSA_RANGE",
    "TOKSPUR_PERF_KV",
    "TOKSPUR_PERF_BATCH",
    "TOKSPUR_PERF_QSA_RANGE",
    "TOKSPUR_PERF_FLASH_REFERENCE",
    "TOKSPUR_FORCE_METAL32",
    "TOKSPUR_ALLOW_KNOWN_PROFILE",
    "TOKSPUR_DUMP_VERIFY_PROFILE",
    "TOKSPUR_DUMP_PLANAR_UNION_PROFILE",
];

const PROFILE_STDERR_LINE_LIMIT: usize = 256 * 1024;
const PROFILE_STDERR_PREFIXES: [&[u8]; 4] = [
    b"VERIFY_PROFILE ",
    b"DRAFT_PROFILE ",
    b"PREFILL_PROFILE ",
    b"PLANAR_UNION_PROFILE ",
];

fn profile_stderr_forwarding_enabled() -> bool {
    std::env::var_os("TOKSPUR_DUMP_VERIFY_PROFILE").is_some()
        || std::env::var_os("TOKSPUR_DUMP_PLANAR_UNION_PROFILE").is_some()
}

fn forward_profile_stderr_chunk<F>(
    line: &mut Vec<u8>,
    oversized: &mut bool,
    chunk: &[u8],
    mut emit: F,
) where
    F: FnMut(&[u8]),
{
    for &byte in chunk {
        if byte == b'\n' {
            if !*oversized
                && PROFILE_STDERR_PREFIXES
                    .iter()
                    .any(|prefix| line.starts_with(prefix))
            {
                line.push(b'\n');
                emit(line);
            }
            line.clear();
            *oversized = false;
        } else if !*oversized {
            if line.len() < PROFILE_STDERR_LINE_LIMIT {
                line.push(byte);
            } else {
                line.clear();
                *oversized = true;
            }
        }
    }
}

fn worker_environment_from<F>(lookup: F) -> Vec<Vec<u8>>
where
    F: Fn(&str) -> Option<std::ffi::OsString>,
{
    // No loader/preload, Python, remote-model or runtime-selection variables.
    let mut env = vec![
        b"PATH=/usr/bin:/bin:/usr/sbin:/sbin".to_vec(),
        b"LANG=C".to_vec(),
        b"LC_ALL=C".to_vec(),
    ];
    for name in WORKER_PROFILE_ENV_ALLOWLIST {
        if let Some(value) = lookup(name) {
            let mut entry = Vec::with_capacity(name.len() + 1 + value.as_bytes().len());
            entry.extend_from_slice(name.as_bytes());
            entry.push(b'=');
            entry.extend_from_slice(value.as_bytes());
            env.push(entry);
        }
    }
    env
}

fn worker_environment() -> Vec<Vec<u8>> {
    worker_environment_from(|name| std::env::var_os(name))
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use tokspur_json::parse_json;

    use super::*;

    #[test]
    fn reply_framing_keeps_the_exact_limit_and_consumes_one_line_at_a_time() {
        use std::io::Write;

        let pipe = |data: &[u8]| {
            let (output, writer) = sysfd::pipe_pair().unwrap();
            std::fs::File::from(writer).write_all(data).unwrap();
            Io {
                output: Some(output),
                line_limit: 4,
                ..Default::default()
            }
        };
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut io = pipe(b"null\n!\ntrue\n");
        io.read_stream(true, false).unwrap();
        assert_eq!(io.next(deadline).unwrap(), Json::Null);
        assert!(matches!(
            io.next(deadline),
            Err(WorkerError::MalformedReply(_))
        ));
        assert_eq!(io.next(deadline).unwrap(), Json::Bool(true));
        assert!(io.pending.is_empty());
        for oversized in [b"false".as_slice(), b"false\n"] {
            assert!(pipe(oversized).read_stream(true, false).is_err());
        }
    }

    #[test]
    fn only_a_pending_submission_polls_for_write_space() {
        let (input, _peer) = sysfd::socket_pair().unwrap();
        let io = Io {
            input: Some(input),
            closed: true,
            ..Default::default()
        };
        let mut idle = io.watches(false);
        assert_eq!(sysfd::poll(&mut idle, 0).unwrap(), 0);
        let mut waiting = io.watches(true);
        assert_eq!(sysfd::poll(&mut waiting, 0).unwrap(), 1);
        assert_ne!(waiting[3].revents & POLLOUT, 0);
    }

    #[test]
    fn parked_seedless_command_passes_only_the_negotiated_worker_proxy() {
        // Command admission executes before I/O. The closed fixture has no pipes or process.
        let mut worker = OwnedWorker {
            io: Io {
                closed: true,
                ..Default::default()
            },
            options: WorkerOptions {
                scalar_channel: true,
                mtp_sidecar: "mock-sidecar".into(),
                ..Default::default()
            },
            pacing: None,
            ready_value: Arc::new(Json::Object(Vec::new())),
            lane: LaneState::default(),
            live_lanes: None,
            resync_after_pressure: false,
            broker_epoch: 0,
            broker_command: 0,
            broker_lease: 0,
            broker_position: 0,
        };
        let job = parse_json(br#"{"tokens":[42],"generate":0,"reset":true,"seed":7,"sampling":{"temperature":1,"top_k":20,"top_p":0.9,"min_p":0},"lane_inherit_seed":true}"#).unwrap();
        let ssd_prompt_job = parse_json(br#"{"tokens":[42],"lane_prompt":[42,43],"generate":0,"reset":true,"seed":7,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0}}"#).unwrap();
        for carry in [false, true] {
            worker.options.mtp_request_carry = carry;
            worker.options.parked_lanes_mib = 0;
            worker.ready_value = Arc::new(Json::Object(Vec::new()));
            assert!(worker.admit(&job).is_err());
            assert!(worker.admit(&ssd_prompt_job).is_err());
            worker.ready_value =
                Arc::new(parse_json(br#"{"checkpoint_ssd_enabled":true}"#).unwrap());
            assert!(worker.admit(&job).is_err());
            let ssd_admitted = worker.admit(&ssd_prompt_job).unwrap();
            assert!(ssd_admitted.reset);
            assert_eq!(
                (ssd_admitted.input_count, ssd_admitted.output_count),
                (1, 0)
            );
            worker.ready_value = Arc::new(Json::Object(Vec::new()));
            worker.options.parked_lanes_mib = 4096;
            let admitted = worker.admit(&job).unwrap();
            assert!(admitted.reset);
            assert_eq!((admitted.input_count, admitted.output_count), (1, 0));
        }
    }

    #[test]
    fn host_pressure_refusal_requires_a_discarded_context() {
        let terminal = r#"{"code":"host_memory_pressure","fatal":false,"automatic_retry_safe":false,"continuation_allowed":false,"logits_available":false,"status":"error","finish_reason":"error","committed_prefix":512}"#;
        let check = |text: &str| host_pressure_refusal(&parse_json(text.as_bytes()).unwrap(), 512);
        assert!(check(terminal).unwrap());
        assert!(!check("{}").unwrap());
        assert!(!check(&terminal.replace("host_memory_pressure", "invalid_request")).unwrap());
        for field in [
            "fatal",
            "automatic_retry_safe",
            "continuation_allowed",
            "logits_available",
        ] {
            let flag = format!(r#""{field}":false"#);
            assert!(check(&terminal.replace(&flag, &format!(r#""{field}":true"#))).is_err());
            assert!(check(&terminal.replace(&(flag + ","), "")).is_err());
        }
        assert!(check(&terminal.replace("512", "513")).is_err());
        assert!(check(&terminal.replace(r#""status":"error""#, r#""status":"ok""#)).is_err());
        assert!(
            check(&terminal.replace(r#""finish_reason":"error""#, r#""finish_reason":"stop""#))
                .is_err()
        );
    }

    #[test]
    fn burst_pacing_charges_only_work_and_recovers_when_idle() {
        let mut pacing = BurstPacing::default();
        let start = Instant::now();
        let mut now = start + Duration::from_secs(28);
        pacing.charge(start, now);
        assert_eq!(pacing.delay_at(now), Duration::ZERO);
        pacing.charge(now, now + Duration::from_secs(3));
        now += Duration::from_secs(3);
        assert_eq!(pacing.delay_at(now), Duration::from_secs(2));
        now += Duration::from_secs(2);
        assert_eq!(pacing.delay_at(now), Duration::ZERO);
        assert_eq!(
            pacing.debt_at(now + BurstPacing::BURST_SLACK),
            Duration::ZERO
        );
    }

    #[test]
    fn pacing_polls_cancellation_and_respects_the_request_deadline() {
        let now = Instant::now();
        let pacing = BurstPacing {
            outstanding: Some((now, BurstPacing::BURST_SLACK + Duration::from_secs(60))),
        };
        let mut polls = 0;
        let mut probe = || {
            polls += 1;
            Ok(polls >= 2)
        };
        assert!(
            cancelled_before_submit(
                Some(&pacing),
                now + Duration::from_secs(60),
                &mut Some(&mut probe),
            )
            .unwrap()
        );
        assert_eq!(polls, 2);
        assert!(!cancelled_before_submit(Some(&pacing), now, &mut None).unwrap());
    }

    #[test]
    fn worker_error_retains_immediate_sources_and_redacts_debug() {
        let json_err = parse_json(b"\"\xc0\x80\"").unwrap_err();
        let malformed = WorkerError::MalformedReply(json_err);
        assert_eq!(malformed.to_string(), "owned worker emitted malformed JSON");
        assert!(malformed.is_refused());
        let first = malformed
            .source()
            .expect("MalformedReply must expose JsonError");
        assert!(
            first.source().is_some(),
            "JsonError must expose UnicodeError"
        );

        let io_err = std::io::Error::other("/Users/secret/worker-pipe");
        let pipe = WorkerError::PipeRead(io_err);
        assert_eq!(pipe.to_string(), "owned worker pipe read failed");
        assert!(pipe.source().is_some());
        assert!(!format!("{pipe:?}").contains("secret"));
    }

    #[test]
    fn shared_prefix_and_parked_lanes_words_preserve_branch8_and_forward_opt_outs() {
        let make_worker = |options: WorkerOptions| OwnedWorker {
            io: Io {
                closed: true,
                ..Default::default()
            },
            options,
            pacing: None,
            ready_value: Arc::new(Json::Object(Vec::new())),
            lane: LaneState::default(),
            live_lanes: None,
            resync_after_pressure: false,
            broker_epoch: 0,
            broker_command: 0,
            broker_lease: 0,
            broker_position: 0,
        };
        let to_strings = |words: Vec<Vec<u8>>| {
            words
                .into_iter()
                .map(|w| String::from_utf8_lossy(&w).into_owned())
                .collect::<Vec<_>>()
        };

        // Default / branch8 omits both flags so rust-diff argv stays unchanged.
        #[cfg_attr(not(feature = "branch8"), allow(unused_mut))]
        let mut default_opts = WorkerOptions::default();
        #[cfg(feature = "branch8")]
        {
            default_opts.branch8 = true;
        }
        let default_words = to_strings(make_worker(default_opts).words());
        assert!(!default_words.iter().any(|w| w == "--shared-prefix-cache"));
        assert!(
            !default_words
                .iter()
                .any(|w| w == "--native-parked-lanes-mib")
        );

        // shared_prefix_cache = Some(false) emits --shared-prefix-cache off; parked_lanes_explicit emits --native-parked-lanes-mib 0.
        let spc_off = to_strings(
            make_worker(WorkerOptions {
                shared_prefix_cache: Some(false),
                parked_lanes_explicit: true,
                ..Default::default()
            })
            .words(),
        );
        assert!(
            spc_off
                .windows(2)
                .any(|w| w == ["--shared-prefix-cache", "off"])
        );
        assert!(
            spc_off
                .windows(2)
                .any(|w| w == ["--native-parked-lanes-mib", "0"])
        );

        // shared_prefix_cache = Some(true) with default 0 mib emits --native-parked-lanes-mib 0.
        let spc_on_park_0 = to_strings(
            make_worker(WorkerOptions {
                shared_prefix_cache: Some(true),
                ..Default::default()
            })
            .words(),
        );
        assert!(
            spc_on_park_0
                .windows(2)
                .any(|w| w == ["--shared-prefix-cache", "on"])
        );
        assert!(
            spc_on_park_0
                .windows(2)
                .any(|w| w == ["--native-parked-lanes-mib", "0"])
        );
    }

    #[test]
    fn flash_reference_requires_an_explicit_opt_in() {
        use std::ffi::OsStr;

        assert!(matches!(flash_reference_enabled(None), Ok(false)));
        let enabled = |v: &str| flash_reference_enabled(Some(OsStr::new(v)));
        assert!(matches!(enabled("0"), Ok(false)));
        assert!(matches!(enabled("1"), Ok(true)));
        for invalid in ["", "01", "true", "2"] {
            assert!(enabled(invalid).is_err());
        }
    }

    #[test]
    fn worker_environment_forwards_only_explicit_profile_vars() {
        use std::collections::BTreeMap;
        use std::ffi::OsString;

        let forced =
            worker_environment_from(|name| (name == "TOKSPUR_FORCE_METAL32").then(|| "1".into()));
        assert!(forced.contains(&b"TOKSPUR_FORCE_METAL32=1".to_vec()));
        let empty = worker_environment_from(|_| None);
        assert_eq!(
            empty,
            vec![
                b"PATH=/usr/bin:/bin:/usr/sbin:/sbin".to_vec(),
                b"LANG=C".to_vec(),
                b"LC_ALL=C".to_vec(),
            ]
        );

        let mut env = BTreeMap::new();
        for key in [
            "TOKSPUR_KV_MODE",
            "TOKSPUR_AGENT_BATCH",
            "TOKSPUR_QSA_RANGE",
            "TOKSPUR_PERF_KV",
            "TOKSPUR_PERF_BATCH",
            "TOKSPUR_PERF_QSA_RANGE",
            "TOKSPUR_PERF_FLASH_REFERENCE",
            "TOKSPUR_ALLOW_KNOWN_PROFILE",
            "TOKSPUR_DUMP_VERIFY_PROFILE",
            "TOKSPUR_DUMP_PLANAR_UNION_PROFILE",
            "TOKSPUR_AGENTS",
            "TOKSPUR_PERF_AGENTS",
            "DYLD_INSERT_LIBRARIES",
            "HF_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "PYTHONPATH",
            "TOKSPUR_FAKE_BIN",
            "TOKSPUR_CLI_IMPL",
        ] {
            env.insert(key, OsString::from("1"));
        }
        let populated = worker_environment_from(|name| env.get(name).cloned());
        assert_eq!(
            populated,
            vec![
                b"PATH=/usr/bin:/bin:/usr/sbin:/sbin".to_vec(),
                b"LANG=C".to_vec(),
                b"LC_ALL=C".to_vec(),
                b"TOKSPUR_KV_MODE=1".to_vec(),
                b"TOKSPUR_AGENT_BATCH=1".to_vec(),
                b"TOKSPUR_QSA_RANGE=1".to_vec(),
                b"TOKSPUR_PERF_KV=1".to_vec(),
                b"TOKSPUR_PERF_BATCH=1".to_vec(),
                b"TOKSPUR_PERF_QSA_RANGE=1".to_vec(),
                b"TOKSPUR_PERF_FLASH_REFERENCE=1".to_vec(),
                b"TOKSPUR_ALLOW_KNOWN_PROFILE=1".to_vec(),
                b"TOKSPUR_DUMP_VERIFY_PROFILE=1".to_vec(),
                b"TOKSPUR_DUMP_PLANAR_UNION_PROFILE=1".to_vec(),
            ]
        );
    }

    #[test]
    fn submit_write_loop_cancels_cleanly_at_zero_bytes_and_clamps_partial_write_drain() {
        let ready = parse_json(
            br#"{"event":"ready","context_length":1048576,"maximum_generated_tokens":4096,"stack_execution":"direct","mapped_weight_region_limit_bytes":0,"native_mtp_input_packet_schema":1,"native_mtp_input_packet_max":2048,"native_mtp_depth":2,"native_mtp_draft_attention":"tiled128","native_prefill_dense":"nax","native_prefill_grouped":"nax","native_mtp_priming_batch_capacity":2048,"native_mtp_priming_batch_bytes":1024,"native_mtp_priming_batch_submits":0,"native_mtp_carry_scope":"http-generation-v1","native_mtp_generation":{"id":0,"active":false,"remaining":0,"pending":false},"native_mtp_head_calls":0,"native_mtp_prime_calls":0,"native_mtp_rounds":0,"native_mtp_proposed":0,"native_mtp_accepted":0,"native_mtp_recovery_rounds":0,"native_mtp_carried_anchors":0,"native_mtp_discarded_anchors":0,"parked_lane_budget_bytes":4294967296}"#,
        )
        .unwrap();
        let make_live_fixture = |drain_timeout: Duration| {
            let (input, peer_in) = sysfd::socket_pair().unwrap();
            let (output, _peer_out) = sysfd::pipe_pair().unwrap();
            let (error, _peer_err) = sysfd::pipe_pair().unwrap();
            let (status, _peer_status) = sysfd::pipe_pair().unwrap();
            for fd in [&input, &output, &error, &status] {
                sysfd::make_nonblocking(fd.as_fd()).unwrap();
            }
            let worker = OwnedWorker {
                io: Io {
                    input: Some(input),
                    output: Some(output),
                    error: Some(error),
                    status: Some(status),
                    step_timeout: Duration::from_secs(3600),
                    drain_timeout,
                    line_limit: 8 * LINE_LIMIT,
                    ..Default::default()
                },
                options: WorkerOptions {
                    scalar_channel: true,
                    mtp_sidecar: "mock-sidecar".into(),
                    mtp_request_carry: true,
                    parked_lanes_mib: 4096,
                    context_length: 1_048_576,
                    step_timeout: Duration::from_secs(3600),
                    drain_timeout,
                    ..Default::default()
                },
                pacing: None,
                ready_value: Arc::new(ready.clone()),
                lane: LaneState {
                    last_response: Arc::new(ready.clone()),
                    ..Default::default()
                },
                live_lanes: None,
                resync_after_pressure: false,
                broker_epoch: 0,
                broker_command: 0,
                broker_lease: 0,
                broker_position: 0,
            };
            (worker, peer_in, _peer_out, _peer_err, _peer_status)
        };

        // 1. Pre-fill the socket buffer to the exact byte so `sent == 0` hits WouldBlock immediately;
        // cancelling inside the write-readiness loop returns `WorkerError::Cancelled` and keeps the worker valid.
        {
            let (mut worker, _peer_in, _po, _pe, _ps) =
                make_live_fixture(Duration::from_millis(80));
            let filler = [b' '; 16384];
            let mut prefilled = 0usize;
            while let Ok(n) = sysfd::send(worker.io.input.as_ref().unwrap().as_fd(), &filler, 0) {
                if n == 0 {
                    break;
                }
                prefilled += n;
            }
            while let Ok(n) = sysfd::send(worker.io.input.as_ref().unwrap().as_fd(), b" ", 0) {
                if n == 0 {
                    break;
                }
                prefilled += n;
            }
            assert!(prefilled > 0);
            let job = parse_json(
                br#"{"tokens":[1,2],"generate":0,"reset":true,"seed":7,"sampling":{"temperature":0,"top_k":0,"top_p":1,"min_p":0}}"#,
            )
            .unwrap();
            let mut polls = 0usize;
            let mut probe = || {
                polls += 1;
                // First poll is `cancelled_before_submit`; second poll is inside `submit` on WouldBlock at sent == 0.
                Ok(polls >= 2)
            };
            let res = worker.request(
                &job,
                Instant::now() + Duration::from_secs(3600),
                Some(&mut probe),
                None,
            );
            assert!(
                matches!(res, Err(WorkerError::Cancelled(_))),
                "expected Cancelled, got {res:?}"
            );
            assert_eq!(polls, 2);
            assert!(!worker.io.failed);
            assert!(worker.alive());
        }

        // 2. Partial write (`sent > 0`) on a large payload clamps write wait to `drain_timeout`
        // rather than blocking for 3600s, and invalidates the worker cleanly on timeout.
        {
            let (mut worker, _peer_in, _po, _pe, _ps) =
                make_live_fixture(Duration::from_millis(80));
            let big_tokens: Vec<Json> = (0..2048).map(|i| Json::integer(i % 100 + 1)).collect();
            let lane_prompt: Vec<Json> = (0..150_000).map(|i| Json::integer(i % 100 + 1)).collect();
            let job = Json::new_object([
                ("tokens", Json::Array(big_tokens)),
                ("lane_prompt", Json::Array(lane_prompt)),
                ("generate", Json::integer(0)),
                ("reset", Json::Bool(true)),
                ("seed", Json::integer(7)),
                (
                    "sampling",
                    parse_json(br#"{"temperature":0,"top_k":0,"top_p":1,"min_p":0}"#).unwrap(),
                ),
            ]);
            let mut polls = 0usize;
            let mut probe = || {
                polls += 1;
                Ok(polls >= 2)
            };
            let started = Instant::now();
            let res = worker.request(
                &job,
                started + Duration::from_secs(3600),
                Some(&mut probe),
                None,
            );
            let elapsed = started.elapsed();
            assert!(
                matches!(res, Err(WorkerError::CommandInvalidated(_))),
                "expected CommandInvalidated, got {res:?}"
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "partial write cancellation took too long: {elapsed:?}"
            );
            assert!(worker.io.failed);
            assert!(!worker.alive());
        }
    }

    #[test]
    fn command_invalidated_surfaces_mtp_wire_error_and_preserves_non_mtp_text() {
        let mtp_err = WorkerError::CommandInvalidated(Some(Box::new(
            crate::mtp_wire::MtpWireError::WorkerError("memory pressure exceeded".to_owned()),
        )));
        assert_eq!(
            mtp_err.to_string(),
            "owned command failed or became ambiguous; worker invalidated without retry: memory pressure exceeded"
        );

        let broker_err =
            WorkerError::CommandInvalidated(Some(Box::new(WorkerError::Refused("stale epoch"))));
        assert_eq!(
            broker_err.to_string(),
            "owned command failed or became ambiguous; worker invalidated without retry"
        );
    }

    #[test]
    fn forward_profile_stderr_chunk_forwards_only_matching_profile_lines() {
        let mut line = Vec::new();
        let mut oversized = false;
        let mut out = Vec::new();
        let input = b"noise line\nVERIFY_PROFILE sampled_ms=1.0 gpu_ms=0.5 ";
        forward_profile_stderr_chunk(&mut line, &mut oversized, input, |l| {
            out.extend_from_slice(l);
        });
        assert!(out.is_empty());

        let input2 =
            b"dispatches=10\nmore noise\nDRAFT_PROFILE sampled_ms=0.2 gpu_ms=0.1 dispatches=3\n";
        forward_profile_stderr_chunk(&mut line, &mut oversized, input2, |l| {
            out.extend_from_slice(l);
        });
        assert_eq!(
            String::from_utf8_lossy(&out),
            "VERIFY_PROFILE sampled_ms=1.0 gpu_ms=0.5 dispatches=10\nDRAFT_PROFILE sampled_ms=0.2 gpu_ms=0.1 dispatches=3\n"
        );
    }

    #[test]
    fn dflash2_ane_mode_forwards_flag_and_omits_when_unset() {
        let mut worker = OwnedWorker {
            io: Io {
                closed: true,
                ..Default::default()
            },
            options: WorkerOptions {
                scalar_channel: true,
                dflash2_dir: "/tmp/dflash2".into(),
                ..Default::default()
            },
            pacing: None,
            ready_value: Arc::new(Json::Object(Vec::new())),
            lane: LaneState::default(),
            live_lanes: None,
            resync_after_pressure: false,
            broker_epoch: 0,
            broker_command: 0,
            broker_lease: 0,
            broker_position: 0,
        };
        assert!(
            !worker
                .words()
                .iter()
                .any(|w| w.as_slice() == b"--dflash2-ane")
        );
        for mode in ["off", "prime-only", "full"] {
            worker.options.dflash2_ane = Some(mode.to_owned());
            let argv = worker.words();
            assert!(
                argv.windows(2)
                    .any(|pair| pair[0].as_slice() == b"--dflash2-ane"
                        && pair[1].as_slice() == mode.as_bytes()),
                "missing --dflash2-ane {mode}"
            );
        }
    }

    #[test]
    fn validate_dflash2_vocab_gather_admits_qwen4_presets_and_rejects_small_vocab() {
        for preset in [
            "control32k",
            "qwen4-32k",
            "qwen4-98k",
            "cjk48k",
            "cjk64k",
            "cjk80k",
        ] {
            assert!(validate_dflash2_vocab_gather(preset, 248_320).is_ok());
            assert!(validate_dflash2_vocab_gather(preset, 248_076).is_err());
            assert!(validate_dflash2_vocab_gather(preset, 98_304).is_err());
        }
        assert!(validate_dflash2_vocab_gather("0-98270,248044-248076", 248_320).is_ok());
        assert!(validate_dflash2_vocab_gather("qwen4-64k", 248_320).is_err());
    }
}
