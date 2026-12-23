//! Foreground serving lifecycle (`tokspur serve`): preflight verification, `SIGINT`/`SIGTERM` handling, RAII child-group escalation (`SIGTERM -> SIGKILL`), non-system descendant `drain_owned`, and `process.json` receipt ownership.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use tokspur_json::Json;
use tokspur_sys::fd::pause;
use tokspur_sys::host::{
    effective_host_memsize_bytes, list_live_bsd_identities, process_bsd_identity,
    process_executable_path,
};
use tokspur_sys::net::port_available;
use tokspur_sys::process::{kill, killpg};
use tokspur_sys::{
    ESRCH, SIGKILL, SIGTERM, install_cli_stop_handlers, restore_cli_signal_handlers, stop_requested,
};

use crate::error::CliError;
use crate::layout::RuntimeLayout;
use crate::state::{
    StateLock, adopt_weights_locked, adopted_mtp_path, adoption_records_dflash2_files,
    check_adoption, configure_runtime_locked, dflash2_profile_group_key,
    directory_has_candidate_assets, inference_processes, isolated_environment, json_str,
    private_dir, read_json_file, record_dflash2_in_adoption, repo_leaf_name,
    select_dflash2_checkpoint, write_private_json,
};
use crate::verify::verify_build;

/// Bounded escalation and descendant-drain timeouts matching `src/tokspur/cli.py:369-386`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainTimeouts {
    pub group_term_ms: u64,
    pub group_kill_ms: u64,
    pub owned_wait_ms: u64,
    pub owned_kill_ms: u64,
}

impl Default for DrainTimeouts {
    fn default() -> Self {
        Self {
            group_term_ms: 60_000,
            group_kill_ms: 15_000,
            owned_wait_ms: 45_000,
            owned_kill_ms: 15_000,
        }
    }
}

impl DrainTimeouts {
    pub fn parse_csv(text: &str) -> Result<Self, CliError> {
        let parts: Vec<&str> = text.split(',').collect();
        if parts.len() != 4 {
            return Err(CliError::Usage(
                "--drain-timeouts-ms expects four comma-separated millisecond values".to_owned(),
            ));
        }
        let nums: Vec<u64> = parts
            .iter()
            .map(|p| {
                p.parse::<u64>().map_err(|_| {
                    CliError::Usage("invalid integer in --drain-timeouts-ms".to_owned())
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            group_term_ms: nums[0],
            group_kill_ms: nums[1],
            owned_wait_ms: nums[2],
            owned_kill_ms: nums[3],
        })
    }
}

const DEFAULT_CHECKPOINT_FLOOR_GIB: f64 = 20.0;
const DEFAULT_CHECKPOINT_POLICY: &str = "recompute-cost";

/// Runtime, operator and supervision flags for `tokspur serve`, matching `src/tokspur/cli.py`.
#[derive(Clone, PartialEq)]
pub struct ServeOptions {
    pub model_dir: Option<PathBuf>,
    pub port: Option<u32>,
    pub raw_gguf: bool,
    pub raw_gguf_explicit: bool,
    pub pack_v3: bool,
    pub derived_pack: Option<PathBuf>,
    pub gdn_prefill_only: bool,
    pub derived_pack_trust_mode: String,
    pub output_packet: u32,
    pub worker_burst_pacing: bool,
    pub first_output_packet: Option<u32>,
    pub prefill_dense: String,
    pub prefill_dense_explicit: bool,
    pub prefill_grouped: String,
    pub prefill_grouped_explicit: bool,
    pub known_token_capacity: u32,
    pub context_length: u32,
    pub native_memory_gib: Option<u32>,
    pub q8_tile64_cache: Option<bool>,
    pub mtp_draft_slice: bool,
    pub mtp_draft_slice_selection: Option<bool>,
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
    pub dflash2_max_drafts: Option<u32>,
    pub dflash2_vocab_slice: Option<u32>,
    pub dflash2_vocab_gather: Option<String>,
    pub verify_nax: bool,
    pub verify_nax_selection: Option<bool>,
    pub verify_nax_m8: bool,
    pub verify_nax_m8_selection: Option<bool>,
    pub verify_m8_splits: Option<PathBuf>,
    pub verify_hc_gdn_fused: Option<bool>,
    pub verify_early_commit: Option<u32>,
    pub speed_preset: bool,
    pub mtp_depth: Option<u32>,
    pub dflash2_precision: Option<String>,
    pub dflash2_tap_dtype: Option<String>,
    pub dflash2_proposal_schedule: Option<String>,
    pub dflash2_ane: Option<String>,
    pub drafter: String,
    pub dflash2_dir: Option<PathBuf>,
    /// The pinned DFlash2 checkpoint to serve by name (`default` names the primary one). Without `dflash2_dir` it is read from its managed directory.
    pub dflash2_variant: Option<String>,
    pub concurrent_dispatch: bool,
    pub q8_gemv_rg4: String,
    pub q8_three_msg: String,
    pub prefill_multiseg: bool,
    pub prefill_swizzle: bool,
    pub prefill_router_fast: Option<bool>,
    pub qsa_prefill_fused: bool,
    pub hc_consumer_fused: bool,
    pub ple_overlap: bool,
    pub shared_prefix_cache: Option<bool>,
    pub parked_lanes_mib: u32,
    pub mtp_lookup: String,
    pub mtp_lookup_match: Option<u32>,
    pub dflash2_lookup: String,
    pub dflash2_lookup_match: Option<u32>,
    pub tool_enum_validation: String,
    pub tool_arg_validation: String,
    pub live_forks: bool,
    pub qualify_live_forks: bool,
    pub private_prefix_trace: bool,
    pub prompt_lookup: bool,
    pub telemetry_stdout: bool,
    pub diagnostic_errors: bool,
    pub repetition_guard: bool,
    pub request_timeout_seconds: u32,
    pub checkpoint_dir: Option<PathBuf>,
    pub checkpoint_cap_gib: Option<f64>,
    /// `None` until given; the default floor is `DEFAULT_CHECKPOINT_FLOOR_GIB`.
    pub checkpoint_floor_gib: Option<f64>,
    /// `None` until given; the default policy is `DEFAULT_CHECKPOINT_POLICY`.
    pub checkpoint_policy: Option<String>,
    pub overlap_prefill: bool,
    pub agents: Option<u32>,
    pub agent_batch: Option<String>,
    pub kv_mode: Option<String>,
    pub timeouts: DrainTimeouts,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            model_dir: None,
            port: None,
            raw_gguf: false,
            raw_gguf_explicit: false,
            pack_v3: false,
            derived_pack: None,
            gdn_prefill_only: false,
            derived_pack_trust_mode: "full".to_owned(),
            output_packet: 8,
            worker_burst_pacing: false,
            first_output_packet: None,
            prefill_dense: "f32-staged".to_owned(),
            prefill_dense_explicit: false,
            prefill_grouped: "f32".to_owned(),
            prefill_grouped_explicit: false,
            known_token_capacity: 2048,
            context_length: 65_536,
            native_memory_gib: None,
            q8_tile64_cache: None,
            mtp_draft_slice: false,
            mtp_draft_slice_selection: None,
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
            dflash2_max_drafts: None,
            dflash2_vocab_slice: None,
            dflash2_vocab_gather: None,
            verify_nax: false,
            verify_nax_selection: None,
            verify_nax_m8: false,
            verify_nax_m8_selection: None,
            verify_m8_splits: None,
            verify_hc_gdn_fused: None,
            verify_early_commit: None,
            speed_preset: false,
            mtp_depth: None,
            dflash2_precision: None,
            dflash2_tap_dtype: None,
            dflash2_proposal_schedule: None,
            dflash2_ane: None,
            drafter: "mtp".to_owned(),
            dflash2_dir: None,
            dflash2_variant: None,
            concurrent_dispatch: true,
            q8_gemv_rg4: "off".to_owned(),
            q8_three_msg: "off".to_owned(),
            prefill_multiseg: false,
            prefill_swizzle: true,
            prefill_router_fast: None,
            qsa_prefill_fused: true,
            hc_consumer_fused: true,
            ple_overlap: true,
            shared_prefix_cache: None,
            parked_lanes_mib: 0,
            mtp_lookup: "off".to_owned(),
            mtp_lookup_match: None,
            dflash2_lookup: "off".to_owned(),
            dflash2_lookup_match: None,
            tool_enum_validation: "strict".to_owned(),
            tool_arg_validation: "strict".to_owned(),
            live_forks: false,
            qualify_live_forks: false,
            private_prefix_trace: false,
            prompt_lookup: false,
            telemetry_stdout: false,
            diagnostic_errors: false,
            repetition_guard: false,
            request_timeout_seconds: 3600,
            checkpoint_dir: None,
            checkpoint_cap_gib: None,
            checkpoint_floor_gib: None,
            checkpoint_policy: None,
            overlap_prefill: false,
            agents: None,
            agent_batch: None,
            kv_mode: None,
            timeouts: DrainTimeouts::default(),
        }
    }
}

impl fmt::Debug for ServeOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServeOptions")
            .field("model_dir", &self.model_dir.as_ref().map(|_| "[redacted]"))
            .field("port", &self.port)
            .field("raw_gguf", &self.raw_gguf)
            .field("raw_gguf_explicit", &self.raw_gguf_explicit)
            .field("pack_v3", &self.pack_v3)
            .field(
                "derived_pack",
                &self.derived_pack.as_ref().map(|_| "[redacted]"),
            )
            .field("gdn_prefill_only", &self.gdn_prefill_only)
            .field("derived_pack_trust_mode", &self.derived_pack_trust_mode)
            .field("output_packet", &self.output_packet)
            .field("worker_burst_pacing", &self.worker_burst_pacing)
            .field("first_output_packet", &self.first_output_packet)
            .field("prefill_dense", &self.prefill_dense)
            .field("prefill_dense_explicit", &self.prefill_dense_explicit)
            .field("prefill_grouped", &self.prefill_grouped)
            .field("prefill_grouped_explicit", &self.prefill_grouped_explicit)
            .field("known_token_capacity", &self.known_token_capacity)
            .field("context_length", &self.context_length)
            .field("native_memory_gib", &self.native_memory_gib)
            .field("q8_tile64_cache", &self.q8_tile64_cache)
            .field("mtp_draft_slice", &self.mtp_draft_slice)
            .field("mtp_draft_slice_selection", &self.mtp_draft_slice_selection)
            .field("host_logit_views", &self.host_logit_views)
            .field("logit_topk", &self.logit_topk)
            .field("ple_async_gather", &self.ple_async_gather)
            .field("ple_ram_resident", &self.ple_ram_resident)
            .field("mtp_fast_round", &self.mtp_fast_round)
            .field("dflash2_defer_context", &self.dflash2_defer_context)
            .field("dflash2_verify_rows", &self.dflash2_verify_rows)
            .field("prepared_validation", &self.prepared_validation)
            .field(
                "verify_cost_profile",
                &self.verify_cost_profile.as_ref().map(|_| "[redacted]"),
            )
            .field("dflash2_draft_policy", &self.dflash2_draft_policy)
            .field("dflash2_max_drafts", &self.dflash2_max_drafts)
            .field("dflash2_vocab_slice", &self.dflash2_vocab_slice)
            .field("dflash2_vocab_gather", &self.dflash2_vocab_gather)
            .field("verify_nax", &self.verify_nax)
            .field("verify_nax_selection", &self.verify_nax_selection)
            .field("verify_nax_m8", &self.verify_nax_m8)
            .field("verify_nax_m8_selection", &self.verify_nax_m8_selection)
            .field(
                "verify_m8_splits",
                &self.verify_m8_splits.as_ref().map(|_| "[redacted]"),
            )
            .field("verify_hc_gdn_fused", &self.verify_hc_gdn_fused)
            .field("verify_early_commit", &self.verify_early_commit)
            .field("speed_preset", &self.speed_preset)
            .field("mtp_depth", &self.mtp_depth)
            .field("dflash2_precision", &self.dflash2_precision)
            .field("dflash2_tap_dtype", &self.dflash2_tap_dtype)
            .field("dflash2_proposal_schedule", &self.dflash2_proposal_schedule)
            .field("dflash2_ane", &self.dflash2_ane)
            .field("drafter", &self.drafter)
            .field(
                "dflash2_dir",
                &self.dflash2_dir.as_ref().map(|_| "[redacted]"),
            )
            .field("dflash2_variant", &self.dflash2_variant)
            .field("concurrent_dispatch", &self.concurrent_dispatch)
            .field("q8_gemv_rg4", &self.q8_gemv_rg4)
            .field("q8_three_msg", &self.q8_three_msg)
            .field("prefill_multiseg", &self.prefill_multiseg)
            .field("prefill_swizzle", &self.prefill_swizzle)
            .field("prefill_router_fast", &self.prefill_router_fast)
            .field("qsa_prefill_fused", &self.qsa_prefill_fused)
            .field("hc_consumer_fused", &self.hc_consumer_fused)
            .field("ple_overlap", &self.ple_overlap)
            .field("shared_prefix_cache", &self.shared_prefix_cache)
            .field("parked_lanes_mib", &self.parked_lanes_mib)
            .field("mtp_lookup", &self.mtp_lookup)
            .field("mtp_lookup_match", &self.mtp_lookup_match)
            .field("dflash2_lookup", &self.dflash2_lookup)
            .field("dflash2_lookup_match", &self.dflash2_lookup_match)
            .field("tool_enum_validation", &self.tool_enum_validation)
            .field("tool_arg_validation", &self.tool_arg_validation)
            .field("live_forks", &self.live_forks)
            .field("qualify_live_forks", &self.qualify_live_forks)
            .field("private_prefix_trace", &self.private_prefix_trace)
            .field("prompt_lookup", &self.prompt_lookup)
            .field("telemetry_stdout", &self.telemetry_stdout)
            .field("diagnostic_errors", &self.diagnostic_errors)
            .field("repetition_guard", &self.repetition_guard)
            .field(
                "checkpoint_dir",
                &self.checkpoint_dir.as_ref().map(|_| "[redacted]"),
            )
            .field("checkpoint_cap_gib", &self.checkpoint_cap_gib)
            .field("checkpoint_floor_gib", &self.checkpoint_floor_gib)
            .field("checkpoint_policy", &self.checkpoint_policy)
            .field("overlap_prefill", &self.overlap_prefill)
            .field("agents", &self.agents)
            .field("agent_batch", &self.agent_batch)
            .field("kv_mode", &self.kv_mode)
            .field("timeouts", &self.timeouts)
            .finish()
    }
}

/// Resolved speculative drafter asset forwarded to `tokspur-server`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeAsset<'a> {
    Off,
    Qwen4Off,
    MtpSidecar(&'a Path),
    Qwen4Mtp(&'a Path),
    Qwen4DFlash2(&'a Path),
    DFlash2Dir(&'a Path),
}

impl fmt::Debug for SpeculativeAsset<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off | Self::Qwen4Off => formatter.write_str("Off"),
            Self::MtpSidecar(_) | Self::Qwen4Mtp(_) => {
                formatter.write_str("MtpSidecar([redacted])")
            }
            Self::DFlash2Dir(_) | Self::Qwen4DFlash2(_) => {
                formatter.write_str("DFlash2Dir([redacted])")
            }
        }
    }
}

pub fn is_valid_dflash2_vocab_gather(value: &str, vocabulary: u32) -> bool {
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
        return vocabulary > 248_076;
    }
    if value.is_empty() || value.len() > 65_536 || vocabulary == 0 {
        return false;
    }
    let bytes = value.as_bytes();
    let mut at = 0usize;
    let mut prev_last: Option<u32> = None;
    let mut count: u64 = 0;
    let parse_num = |pos: &mut usize| -> Option<u32> {
        let begin = *pos;
        let mut parsed = 0u64;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            parsed = parsed * 10 + u64::from(bytes[*pos] - b'0');
            if parsed >= u64::from(vocabulary) {
                return None;
            }
            *pos += 1;
        }
        if *pos == begin || (bytes[begin] == b'0' && *pos - begin > 1) {
            return None;
        }
        Some(parsed as u32)
    };
    loop {
        let Some(first) = parse_num(&mut at) else {
            return false;
        };
        let mut last = first;
        if at < bytes.len() && bytes[at] == b'-' {
            at += 1;
            let Some(end) = parse_num(&mut at) else {
                return false;
            };
            last = end;
        }
        if last < first || prev_last.is_some_and(|p| first <= p) {
            return false;
        }
        count += u64::from(last - first) + 1;
        prev_last = Some(last);
        if at == bytes.len() {
            break;
        }
        if bytes[at] != b',' {
            return false;
        }
        at += 1;
    }
    count >= 256 && count < u64::from(vocabulary) && count.is_multiple_of(32)
}

fn model_cli_prefix(model: crate::layout::ModelProfile) -> &'static str {
    match model {
        crate::layout::ModelProfile::Qwen4 => "tokspur --model qwen4",
        crate::layout::ModelProfile::FlashNext => "tokspur",
    }
}

const PRIVATE_LANES: &str = "TOKSPUR_PRIVATE_LIVE_LANES";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedPerfEnv {
    live_lanes: bool,
    pub agents: u32,
    pub agents_to_set: Option<&'static str>,
    pub kv_mode: &'static str,
    pub kv_mode_to_set: Option<&'static str>,
    pub agent_batch: &'static str,
    pub agent_batch_to_set: Option<&'static str>,
    pub qsa_range: Option<&'static str>,
}

fn read_aliased_cli_env<F>(
    primary: &'static str,
    alias: &'static str,
    conflict_msg: &'static str,
    invalid_utf8_msg: &'static str,
    lookup: &F,
) -> Result<Option<String>, CliError>
where
    F: Fn(&str) -> Option<OsString>,
{
    match (lookup(primary), lookup(alias)) {
        (Some(p), Some(a)) => {
            if p != a {
                return Err(CliError::Validation(conflict_msg.to_owned()));
            }
            p.into_string()
                .map(Some)
                .map_err(|_| CliError::Validation(invalid_utf8_msg.to_owned()))
        }
        (Some(v), None) | (None, Some(v)) => v
            .into_string()
            .map(Some)
            .map_err(|_| CliError::Validation(invalid_utf8_msg.to_owned())),
        (None, None) => Ok(None),
    }
}

pub(crate) fn resolve_perf_env_with<F>(
    opts: &ServeOptions,
    model: crate::layout::ModelProfile,
    lookup: F,
) -> Result<ResolvedPerfEnv, CliError>
where
    F: Fn(&str) -> Option<OsString>,
{
    if let Some(cli_agents) = opts.agents
        && !matches!(cli_agents, 1 | 4 | 8)
    {
        return Err(CliError::Validation(format!(
            "Unsupported agents count: {cli_agents} (expected 1, 4 or 8)"
        )));
    }
    let cli_kv = match opts.kv_mode.as_deref() {
        None => None,
        Some("auto") => Some("auto"),
        Some("off") => Some("off"),
        Some("verify") => Some("verify"),
        Some("share") => Some("share"),
        Some(other) => {
            return Err(CliError::Validation(format!(
                "Unsupported kv_mode: {other} (expected auto, off, verify or share)"
            )));
        }
    };
    let cli_batch = match opts.agent_batch.as_deref() {
        None => None,
        Some("off") => Some("off"),
        Some("on") => Some("on"),
        Some("lookup") => Some("lookup"),
        Some(other) => {
            return Err(CliError::Validation(format!(
                "Unsupported agent_batch mode: {other} (expected off, on or lookup)"
            )));
        }
    };

    let env_agents = match read_aliased_cli_env(
        "TOKSPUR_AGENTS",
        "TOKSPUR_PERF_AGENTS",
        "conflicting TOKSPUR_AGENTS and TOKSPUR_PERF_AGENTS",
        "TOKSPUR_AGENTS requires 1, 4 or 8",
        &lookup,
    )?
    .as_deref()
    {
        None => None,
        Some("1") => Some(1u32),
        Some("4") => Some(4u32),
        Some("8") => Some(8u32),
        Some(_) => {
            return Err(CliError::Validation(
                "TOKSPUR_AGENTS requires 1, 4 or 8".to_owned(),
            ));
        }
    };

    let env_kv = match read_aliased_cli_env(
        "TOKSPUR_KV_MODE",
        "TOKSPUR_PERF_KV",
        "conflicting TOKSPUR_KV_MODE and TOKSPUR_PERF_KV",
        "TOKSPUR_KV_MODE requires auto, off, verify or share",
        &lookup,
    )?
    .as_deref()
    {
        None => None,
        Some("auto") => Some("auto"),
        Some("off") => Some("off"),
        Some("verify") => Some("verify"),
        Some("share") => Some("share"),
        Some(_) => {
            return Err(CliError::Validation(
                "TOKSPUR_KV_MODE requires auto, off, verify or share".to_owned(),
            ));
        }
    };

    let env_batch = match read_aliased_cli_env(
        "TOKSPUR_AGENT_BATCH",
        "TOKSPUR_PERF_BATCH",
        "conflicting TOKSPUR_AGENT_BATCH and TOKSPUR_PERF_BATCH",
        "TOKSPUR_AGENT_BATCH requires off, on, 0, 1 or lookup",
        &lookup,
    )?
    .as_deref()
    {
        None => None,
        Some("0") => Some(("off", "0")),
        Some("off") => Some(("off", "off")),
        Some("1") => Some(("on", "1")),
        Some("on") => Some(("on", "on")),
        Some("lookup") => Some(("lookup", "lookup")),
        Some(_) => {
            return Err(CliError::Validation(
                "TOKSPUR_AGENT_BATCH requires off, on, 0, 1 or lookup".to_owned(),
            ));
        }
    };

    let qsa_range = match read_aliased_cli_env(
        "TOKSPUR_QSA_RANGE",
        "TOKSPUR_PERF_QSA_RANGE",
        "conflicting TOKSPUR_QSA_RANGE and TOKSPUR_PERF_QSA_RANGE",
        "TOKSPUR_QSA_RANGE requires 0, 1 or 2",
        &lookup,
    )?
    .as_deref()
    {
        None => None,
        Some("0") => Some("0"),
        Some("1") => Some("1"),
        Some("2") => Some("2"),
        Some(_) => {
            return Err(CliError::Validation(
                "TOKSPUR_QSA_RANGE requires 0, 1 or 2".to_owned(),
            ));
        }
    };

    if let (Some(c), Some(e)) = (opts.agents, env_agents)
        && c != e
    {
        return Err(CliError::Validation(
            "conflicting --agents and TOKSPUR_AGENTS".to_owned(),
        ));
    }
    let agents = opts.agents.or(env_agents).unwrap_or(1);
    let agents_to_set = if opts.agents.is_some() || env_agents.is_some() {
        Some(match agents {
            1 => "1",
            4 => "4",
            _ => "8",
        })
    } else {
        None
    };

    if let (Some(c), Some(e)) = (cli_kv, env_kv)
        && c != e
    {
        return Err(CliError::Validation(
            "conflicting --kv-mode and TOKSPUR_KV_MODE".to_owned(),
        ));
    }
    let (kv_mode, kv_mode_to_set) = if let Some(c) = cli_kv {
        (c, Some(c))
    } else if let Some(e) = env_kv {
        (e, Some(e))
    } else if opts.agents.is_some_and(|n| n > 1) {
        ("share", Some("share"))
    } else {
        ("auto", None)
    };

    if let (Some(c), Some((e_norm, _))) = (cli_batch, env_batch)
        && c != e_norm
    {
        return Err(CliError::Validation(
            "conflicting --agent-batch and TOKSPUR_AGENT_BATCH".to_owned(),
        ));
    }
    let (agent_batch, agent_batch_to_set) = match (cli_batch, env_batch) {
        (Some("off"), _) => ("off", Some("off")),
        (Some("on"), _) => ("on", Some("1")),
        (Some("lookup"), _) => ("lookup", Some("lookup")),
        (None, Some((norm, wire))) => (norm, Some(wire)),
        _ => ("off", None),
    };

    let shared_prefix = opts.shared_prefix_cache.unwrap_or(true);
    let lane_parking = opts.parked_lanes_mib > 0;
    let ssd_enabled = opts.checkpoint_cap_gib.unwrap_or(0.0) > 0.0;

    if kv_mode == "verify"
        && (!lane_parking
            || opts.drafter == "off"
            || (model != crate::layout::ModelProfile::Qwen4 && opts.drafter != "dflash2"))
    {
        return Err(CliError::Validation(
            "transient verification requires parked Qwen4 or DFlash2 conversations".to_owned(),
        ));
    }
    if kv_mode == "share"
        && (opts.drafter != "dflash2" || !shared_prefix || !lane_parking || ssd_enabled)
    {
        return Err(CliError::Validation(
            "shared KV requires --drafter dflash2, shared prefix cache and parked lanes without SSD checkpoints".to_owned(),
        ));
    }
    if agents > 1
        && (kv_mode != "share"
            || opts.drafter != "dflash2"
            || !shared_prefix
            || !lane_parking
            || ssd_enabled)
    {
        return Err(CliError::Validation(
            "cooperative agents require --drafter dflash2, KV mode share, shared prefix cache and parked lanes without SSD checkpoints".to_owned(),
        ));
    }
    if agent_batch != "off" && (agents <= 1 || opts.known_token_capacity < 512) {
        return Err(CliError::Validation(
            "batched agents require 4 or 8 cooperative agents (--agents 4|8 or TOKSPUR_AGENTS=4|8)"
                .to_owned(),
        ));
    }

    if opts.qualify_live_forks && !opts.live_forks {
        return Err(CliError::Validation(
            "--private-qualify-live-forks requires --live-forks".to_owned(),
        ));
    }
    if opts.live_forks {
        // No configuration is qualified until the release evidence is recorded.
        if !opts.qualify_live_forks || option_env!("TOKSPUR_PRIVATE_LIVE_FORKS_BUILD") != Some("1")
        {
            return Err(CliError::Validation(
                "live forks are unqualified on this build".to_owned(),
            ));
        }
        if agents <= 1
            || agent_batch != "off"
            || !opts.speed_preset
            || opts.verify_cost_profile.is_some()
        {
            return Err(CliError::Validation("live forks require --agents 4 or 8, --speed-preset, no legacy batching or measured controller".to_owned()));
        }
    }
    // Keep the Phase A serial control available in the same private binary.
    // Only the checked qualification invocation may enable the resident pool.
    let live_lanes = match opts.live_forks.then(|| lookup(PRIVATE_LANES)).flatten() {
        None => false,
        Some(value) if value == "1" && agents == 4 && opts.context_length == 32_768 => true,
        Some(_) => {
            return Err(CliError::Validation(
                "private live lanes require TOKSPUR_PRIVATE_LIVE_LANES=1, --agents 4 and --context-length 32768".to_owned(),
            ));
        }
    };
    Ok(ResolvedPerfEnv {
        live_lanes,
        agents,
        agents_to_set,
        kv_mode,
        kv_mode_to_set,
        agent_batch,
        agent_batch_to_set,
        qsa_range,
    })
}

pub(crate) fn apply_perf_env(perf: &ResolvedPerfEnv, env: &mut BTreeMap<String, String>) {
    env.remove(PRIVATE_LANES);
    if perf.live_lanes {
        env.insert(PRIVATE_LANES.to_owned(), "1".to_owned());
    }
    if let Some(v) = perf.agents_to_set {
        env.remove("TOKSPUR_PERF_AGENTS");
        env.insert("TOKSPUR_AGENTS".to_owned(), v.to_owned());
    }
    if let Some(v) = perf.kv_mode_to_set {
        env.remove("TOKSPUR_PERF_KV");
        env.insert("TOKSPUR_KV_MODE".to_owned(), v.to_owned());
    }
    if let Some(v) = perf.agent_batch_to_set {
        env.remove("TOKSPUR_PERF_BATCH");
        env.insert("TOKSPUR_AGENT_BATCH".to_owned(), v.to_owned());
    }
    if let Some(v) = perf.qsa_range {
        env.remove("TOKSPUR_PERF_QSA_RANGE");
        env.insert("TOKSPUR_QSA_RANGE".to_owned(), v.to_owned());
    }
}

/// Validates individual option bounds and cross-flag compatibility before launching `tokspur-server`.
pub fn validate_serve_options(opts: &ServeOptions) -> Result<(), CliError> {
    validate_serve_options_for_model(opts, crate::layout::ModelProfile::FlashNext)
}

/// Validates individual option bounds and cross-flag compatibility for the selected model profile.
pub fn validate_serve_options_for_model(
    opts: &ServeOptions,
    model: crate::layout::ModelProfile,
) -> Result<(), CliError> {
    validate_serve_options_for_model_with_env(opts, model, |k| std::env::var_os(k))
}

pub(crate) fn validate_serve_options_for_model_with_env<F>(
    opts: &ServeOptions,
    model: crate::layout::ModelProfile,
    env_lookup: F,
) -> Result<(), CliError>
where
    F: Fn(&str) -> Option<OsString>,
{
    if opts.gdn_prefill_only {
        return Err(CliError::Validation(
            "--gdn-prefill-only was removed because its source could not be verified".to_owned(),
        ));
    }
    if opts.prefill_router_fast == Some(true) {
        return Err(CliError::Validation(
            "--native-prefill-router-fast requires the removed router-window implementation"
                .to_owned(),
        ));
    }
    if !(1..=86400).contains(&opts.request_timeout_seconds) {
        return Err(CliError::Validation(
            "request timeout requires 1..86400 seconds".to_owned(),
        ));
    }
    if let Some(port) = opts.port
        && !(1024..=65535).contains(&port)
    {
        return Err(CliError::Validation(
            "Use an unprivileged local port".to_owned(),
        ));
    }
    if opts.prompt_lookup && opts.drafter != "off" {
        return Err(CliError::Validation(
            "--prompt-lookup requires --drafter off. Use --mtp-lookup hybrid with MTP.".to_owned(),
        ));
    }
    if opts.raw_gguf && (opts.pack_v3 || opts.derived_pack.is_some()) {
        return Err(CliError::Validation(
            "--raw-gguf cannot be combined with --pack-v3 or --derived-pack".to_owned(),
        ));
    }
    if !matches!(opts.derived_pack_trust_mode.as_str(), "full" | "local-seal") {
        return Err(CliError::Validation(format!(
            "Unsupported derived_pack_trust_mode: {}",
            opts.derived_pack_trust_mode
        )));
    }
    if !matches!(opts.output_packet, 8 | 64) {
        return Err(CliError::Validation(format!(
            "Unsupported output_packet: {}",
            opts.output_packet
        )));
    }
    if let Some(first_pkt) = opts.first_output_packet {
        if !(1..=64).contains(&first_pkt) {
            return Err(CliError::Validation(format!(
                "Unsupported first_output_packet: {first_pkt} (expected 1..64)"
            )));
        }
        if first_pkt > opts.output_packet {
            return Err(CliError::Validation(format!(
                "--first-output-packet ({first_pkt}) cannot exceed --output-packet ({})",
                opts.output_packet
            )));
        }
    }
    if !matches!(
        opts.prefill_dense.as_str(),
        "f32-staged" | "nax" | "f32" | "f16"
    ) {
        return Err(CliError::Validation(format!(
            "Unsupported prefill_dense mode: {}",
            opts.prefill_dense
        )));
    }
    if !matches!(
        opts.prefill_grouped.as_str(),
        "f32" | "auto" | "serial" | "nax"
    ) {
        return Err(CliError::Validation(format!(
            "Unsupported prefill_grouped mode: {}",
            opts.prefill_grouped
        )));
    }
    let dense_staged_or_nax = matches!(opts.prefill_dense.as_str(), "f32-staged" | "nax");
    if dense_staged_or_nax && opts.prefill_grouped == "serial" {
        return Err(CliError::Validation(
            "--prefill-grouped serial requires --prefill-dense f32 or f16".to_owned(),
        ));
    }
    if opts.prefill_grouped == "nax" && !dense_staged_or_nax {
        return Err(CliError::Validation(
            "--prefill-grouped nax requires --prefill-dense f32-staged or nax".to_owned(),
        ));
    }
    if !matches!(opts.known_token_capacity, 512 | 1024 | 2048) {
        return Err(CliError::Validation(format!(
            "Unsupported known_token_capacity: {} (expected 512, 1024 or 2048)",
            opts.known_token_capacity
        )));
    }
    if extended_memory(opts.context_length).is_some() {
        if opts.drafter == "mtp" {
            return Err(CliError::Validation(
                "The MTP sidecar supports up to 131072 tokens. Use DFlash2 for longer prompts."
                    .to_owned(),
            ));
        }
        if opts.drafter == "off" {
            return Err(CliError::Validation(
                "Contexts above 131072 tokens require --drafter dflash2.".to_owned(),
            ));
        }
    }
    if !matches!(
        opts.context_length,
        8_192 | 32_768 | 65_536 | 131_072 | 262_144 | 524_288 | 1_048_576
    ) {
        return Err(CliError::Validation(format!(
            "Unsupported context_length: {} (expected 8192, 32768, 65536, 131072, 262144, 524288 or 1048576)",
            opts.context_length
        )));
    }
    if let Some(early_commit) = opts.verify_early_commit
        && !matches!(early_commit, 0 | 2 | 4 | 8)
    {
        return Err(CliError::Validation(format!(
            "Unsupported verify_early_commit: {early_commit} (expected 0, 2, 4 or 8)"
        )));
    }
    if !matches!(opts.drafter.as_str(), "off" | "mtp" | "dflash2") {
        return Err(CliError::Validation(format!(
            "Unsupported drafter mode: {}",
            opts.drafter
        )));
    }
    if !matches!(opts.q8_gemv_rg4.as_str(), "off" | "on" | "wide") {
        return Err(CliError::Validation(format!(
            "Unsupported q8_gemv_rg4 mode: {}",
            opts.q8_gemv_rg4
        )));
    }
    if !matches!(opts.q8_three_msg.as_str(), "off" | "on" | "wide") {
        return Err(CliError::Validation(format!(
            "Unsupported q8_three_msg mode: {}",
            opts.q8_three_msg
        )));
    }
    if !matches!(opts.mtp_lookup.as_str(), "off" | "bypass" | "hybrid") {
        return Err(CliError::Validation(format!(
            "Unsupported mtp_lookup mode: {}",
            opts.mtp_lookup
        )));
    }
    if let Some(match_len) = opts.mtp_lookup_match
        && !(2..=16).contains(&match_len)
    {
        return Err(CliError::Validation(format!(
            "Unsupported mtp_lookup_match: {match_len} (expected 2..16)"
        )));
    }
    if !matches!(opts.dflash2_lookup.as_str(), "off" | "bypass" | "hybrid") {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_lookup mode: {}",
            opts.dflash2_lookup
        )));
    }
    if let Some(match_len) = opts.dflash2_lookup_match
        && !(2..=16).contains(&match_len)
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_lookup_match: {match_len} (expected 2..16)"
        )));
    }
    if !matches!(opts.tool_enum_validation.as_str(), "strict" | "executor") {
        return Err(CliError::Validation(format!(
            "Unsupported tool_enum_validation mode: {}",
            opts.tool_enum_validation
        )));
    }
    if !matches!(opts.tool_arg_validation.as_str(), "strict" | "executor") {
        return Err(CliError::Validation(format!(
            "Unsupported tool_arg_validation mode: {}",
            opts.tool_arg_validation
        )));
    }
    if let Some(gib) = opts.checkpoint_cap_gib
        && (!gib.is_finite() || !(0.0..=32.0).contains(&gib))
    {
        return Err(CliError::Validation(
            "checkpoint_cap_gib must be between 0.0 and 32.0 GiB".to_owned(),
        ));
    }
    if let Some(gib) = opts.checkpoint_floor_gib
        && (!gib.is_finite() || !(0.0..=100.0).contains(&gib))
    {
        return Err(CliError::Validation(
            "checkpoint_floor_gib must be between 0.0 and 100.0 GiB".to_owned(),
        ));
    }
    if let Some(policy) = opts.checkpoint_policy.as_deref()
        && !matches!(policy, "recompute-cost" | "lru")
    {
        return Err(CliError::Validation(format!(
            "Unsupported checkpoint_policy: {policy}"
        )));
    }
    // Checkpoints are off until a positive capacity is given, so a checkpoint setting without one would be dropped silently.
    if opts.checkpoint_cap_gib.unwrap_or(0.0) <= 0.0 {
        let given = [
            ("--checkpoint-dir", opts.checkpoint_dir.is_some()),
            ("--checkpoint-policy", opts.checkpoint_policy.is_some()),
            (
                "--checkpoint-floor-gib",
                opts.checkpoint_floor_gib.is_some(),
            ),
        ];
        if let Some((flag, _)) = given.iter().find(|(_, is_given)| *is_given) {
            return Err(CliError::Validation(format!(
                "{flag} has no effect unless --checkpoint-cap-gib is greater than 0"
            )));
        }
    }

    if let Some(depth) = opts.mtp_depth {
        let depth_ok = if model == crate::layout::ModelProfile::Qwen4 {
            matches!(depth, 1..=3)
        } else {
            matches!(depth, 2 | 3)
        };
        if !depth_ok {
            let expected = if model == crate::layout::ModelProfile::Qwen4 {
                "1, 2 or 3"
            } else {
                "2 or 3"
            };
            return Err(CliError::Validation(format!(
                "Unsupported mtp_depth: {depth} (expected {expected})"
            )));
        }
    }
    if let Some(ref prec) = opts.dflash2_precision
        && !matches!(prec.as_str(), "q8_0" | "bf16")
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_precision: {prec} (expected q8_0 or bf16)"
        )));
    }
    if let Some(ref td) = opts.dflash2_tap_dtype
        && !matches!(td.as_str(), "fp32" | "bf16")
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_tap_dtype: {td} (expected fp32 or bf16)"
        )));
    }
    if let Some(ref ps) = opts.dflash2_proposal_schedule
        && !matches!(ps.as_str(), "stock" | "horizon")
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_proposal_schedule: {ps} (expected stock or horizon)"
        )));
    }
    if let Some(ref ane) = opts.dflash2_ane
        && !matches!(ane.as_str(), "off" | "prime-only" | "full")
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_ane: {ane} (expected off, prime-only or full)"
        )));
    }
    if opts.dflash2_ane.as_deref() == Some("full") && opts.dflash2_max_drafts.unwrap_or(7) > 7 {
        return Err(CliError::Validation(
            "--dflash2-ane full supports dflash2_max_drafts 1..7".to_owned(),
        ));
    }
    if let Some(md) = opts.dflash2_max_drafts
        && !(1..=15).contains(&md)
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_max_drafts: {md} (expected 1..15)"
        )));
    }
    if let Some(vs) = opts.dflash2_vocab_slice
        && !(vs == 0 || ((256..248_320).contains(&vs) && vs.is_multiple_of(32)))
    {
        return Err(CliError::Validation(format!(
            "Unsupported dflash2_vocab_slice: {vs} (expected 0 or a multiple of 32 in 256..248319)"
        )));
    }
    if let Some(ref vg) = opts.dflash2_vocab_gather {
        if !is_valid_dflash2_vocab_gather(vg, 248_320) {
            return Err(CliError::Validation(format!(
                "Unsupported dflash2_vocab_gather: {vg} (expected control32k, qwen4-32k, qwen4-98k, fr48k, fr48k-prompt, cjk48k, cjk64k, cjk80k, or ascending IDs/ranges multiple of 32 in 256..248319)"
            )));
        }
        if opts.dflash2_vocab_slice.is_some() {
            return Err(CliError::Validation(
                "--dflash2-vocab-gather and --dflash2-vocab-slice are mutually exclusive"
                    .to_owned(),
            ));
        }
    }
    if opts.verify_hc_gdn_fused == Some(true)
        && !opts.verify_nax
        && !opts.verify_nax_m8
        && opts.drafter != "dflash2"
    {
        return Err(CliError::Validation(
            "--native-verify-hc-gdn-fused on requires --verify-nax or --drafter dflash2".to_owned(),
        ));
    }

    if opts.drafter == "dflash2" {
        if opts.dflash2_dir.is_none() {
            return Err(CliError::Validation(format!(
                "--drafter dflash2 requires --dflash2-dir (or run '{} pull --dflash2')",
                model_cli_prefix(model)
            )));
        }
        if opts.mtp_depth.is_some() {
            return Err(CliError::Validation(
                "--mtp-depth is incompatible with --drafter dflash2".to_owned(),
            ));
        }
        if opts.mtp_draft_slice {
            return Err(CliError::Validation(
                "--mtp-draft-slice is incompatible with --drafter dflash2".to_owned(),
            ));
        }
        // An explicit OFF is refused too, so it cannot be mistaken for a full DFlash2 draft vocabulary: that is a separate setting.
        if opts.mtp_draft_slice_selection.is_some() {
            return Err(CliError::Validation(
                "--no-mtp-draft-slice and --native-mtp-draft-slice do not apply to --drafter dflash2; use --dflash2-vocab-slice 0 for the full draft vocabulary".to_owned(),
            ));
        }
        if opts.mtp_fast_round == Some(true) {
            return Err(CliError::Validation(
                "--native-mtp-fast-round on is incompatible with --drafter dflash2".to_owned(),
            ));
        }
        if opts.mtp_lookup != "off" || opts.mtp_lookup_match.is_some() {
            return Err(CliError::Validation(
                "--mtp-lookup is incompatible with --drafter dflash2".to_owned(),
            ));
        }
        if opts.dflash2_tap_dtype.as_deref() == Some("bf16")
            && opts.dflash2_precision.as_deref() == Some("bf16")
        {
            return Err(CliError::Validation(
                "--dflash2-tap-dtype bf16 requires --dflash2-precision q8_0".to_owned(),
            ));
        }
    } else if opts.dflash2_dir.is_some() {
        return Err(CliError::Validation(
            "--dflash2-dir requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_variant.is_some() {
        return Err(CliError::Validation(
            "--dflash2-variant requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_precision.is_some() {
        return Err(CliError::Validation(
            "--dflash2-precision requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_tap_dtype.is_some() {
        return Err(CliError::Validation(
            "--dflash2-tap-dtype requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_proposal_schedule.is_some() {
        return Err(CliError::Validation(
            "--dflash2-proposal-schedule requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_ane.is_some() {
        return Err(CliError::Validation(
            "--dflash2-ane requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_max_drafts.is_some() {
        return Err(CliError::Validation(
            "--dflash2-max-drafts requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_vocab_slice.is_some() {
        return Err(CliError::Validation(
            "--dflash2-vocab-slice requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_lookup != "off" || opts.dflash2_lookup_match.is_some() {
        return Err(CliError::Validation(
            "--dflash2-lookup requires --drafter dflash2".to_owned(),
        ));
    } else if opts.dflash2_vocab_gather.is_some() {
        return Err(CliError::Validation(
            "--dflash2-vocab-gather requires --drafter dflash2".to_owned(),
        ));
    }
    if opts.verify_m8_splits.is_some() && !opts.verify_nax_m8 {
        return Err(CliError::Validation(
            "--native-verify-m8-splits requires explicit --verify-nax-m8".to_owned(),
        ));
    }
    if opts.verify_cost_profile.is_some()
        && (opts.verify_nax
            || opts.verify_nax_m8
            || opts.verify_hc_gdn_fused == Some(true)
            || opts.mtp_fast_round == Some(true)
            || opts.mtp_lookup != "off"
            || opts.dflash2_lookup != "off"
            || opts.dflash2_lookup_match.is_some())
    {
        return Err(CliError::Validation(
            "measured controllers require exact target verification, fast round off and lookup off"
                .to_owned(),
        ));
    }
    if opts.verify_cost_profile.is_some()
        && opts.drafter == "dflash2"
        && opts.verify_nax_selection != Some(false)
    {
        return Err(CliError::Validation(
            "measured DFlash2 requires explicit target NAX off".to_owned(),
        ));
    }
    if opts.dflash2_draft_policy == "auto"
        && (opts.drafter != "dflash2"
            || opts.verify_cost_profile.is_none()
            || opts.dflash2_verify_rows.as_deref() != Some("auto"))
    {
        return Err(CliError::Validation("--native-dflash2-draft-policy auto requires DFlash2, a cost profile and automatic verify rows".to_owned()));
    }
    if opts
        .verify_cost_profile
        .as_ref()
        .is_some_and(|p| !p.is_absolute())
    {
        return Err(CliError::Validation(
            "--native-verify-cost-profile requires an absolute path".to_owned(),
        ));
    }
    if let Some(ref rows_mode) = opts.dflash2_verify_rows {
        if !matches!(rows_mode.as_str(), "all" | "auto" | "budget") {
            return Err(CliError::Validation(format!(
                "Unsupported dflash2_verify_rows mode: {rows_mode}"
            )));
        }
        if opts.drafter != "dflash2" {
            return Err(CliError::Validation(
                "--native-dflash2-verify-rows requires --drafter dflash2".to_owned(),
            ));
        }
    }
    if opts.prefill_router_fast == Some(true)
        && opts.prefill_dense != "nax"
        && opts.prefill_grouped != "nax"
    {
        return Err(CliError::Validation(
            "--native-prefill-router-fast on requires --prefill-dense nax or --prefill-grouped nax"
                .to_owned(),
        ));
    }
    if model == crate::layout::ModelProfile::FlashNext && opts.context_length == 1_048_576 {
        if opts.raw_gguf {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires Planar Pack v3 (--raw-gguf is unsupported)"
                    .to_owned(),
            ));
        }
        if opts
            .derived_pack
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("pack-v2"))
        {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires Planar Pack v3".to_owned(),
            ));
        }
        if !opts.qsa_prefill_fused {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires --qsa-prefill-fused".to_owned(),
            ));
        }
        if opts.q8_tile64_cache == Some(false) {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires the Q8 Tile64 cache".to_owned(),
            ));
        }
        if opts.prefill_dense != "nax"
            && (opts.prefill_dense_explicit || opts.prefill_dense != "f32-staged")
        {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires --prefill-dense nax".to_owned(),
            ));
        }
        if opts.prefill_grouped != "nax"
            && (opts.prefill_grouped_explicit || opts.prefill_grouped != "f32")
        {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires --prefill-grouped nax".to_owned(),
            ));
        }
        if opts.verify_nax_selection == Some(false) || opts.verify_nax_m8_selection == Some(false) {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires Metal 4 NAX verification".to_owned(),
            ));
        }
    }
    validate_worker_budget(opts, model).map_err(CliError::Validation)?;
    resolve_perf_env_with(opts, model, env_lookup).map(|_| ())
}

// Enlarging the Flash-Next worker is an explicit, context-specific opt-in.
// Validate the pair after argument parsing so flag order cannot affect it.
pub(crate) fn validate_worker_budget(
    opts: &ServeOptions,
    model: crate::layout::ModelProfile,
) -> Result<(), String> {
    if model == crate::layout::ModelProfile::Qwen4 {
        if opts
            .native_memory_gib
            .is_some_and(|gib| !(24..=96).contains(&gib))
        {
            return Err("Qwen4 requires a worker budget between 24 and 96 GiB".to_owned());
        }
    } else {
        let required = match opts.context_length {
            524_288 => 104,
            1_048_576 => 116,
            _ => 96,
        };
        if opts.native_memory_gib.unwrap_or(96) != required {
            return Err(format!(
                "Flash-Next at {} tokens requires --native-memory-gib {required}",
                opts.context_length
            ));
        }
    }
    Ok(())
}

/// Builds the `--derived-pack*` argument slice forwarded to `tokspur-server`.
pub fn build_derived_pack_flags(opts: &ServeOptions, pack_file: &Path) -> Vec<String> {
    if opts.raw_gguf {
        return Vec::new();
    }
    let mut flags = vec![
        "--derived-pack".to_owned(),
        pack_file.to_string_lossy().into_owned(),
        "--derived-pack-auth-workers".to_owned(),
        "16".to_owned(),
    ];
    if opts.derived_pack_trust_mode != "full" {
        flags.push("--derived-pack-trust-mode".to_owned());
        flags.push(opts.derived_pack_trust_mode.clone());
    }
    flags
}

fn resolve_checkpoint_dir(custom: Option<&Path>, state_dir: &Path) -> Result<PathBuf, CliError> {
    match custom {
        Some(path) if path.is_absolute() => Ok(path.to_path_buf()),
        Some(path) => Ok(std::env::current_dir()
            .map_err(|source| CliError::Io {
                context: "cannot resolve relative checkpoint directory".to_owned(),
                source,
            })?
            .join(path)),
        None => Ok(state_dir.join("checkpoints")),
    }
}

/// Builds the carrier and runtime argument slice forwarded to `tokspur-server` using the host GPU's Metal 4 NAX capability.
pub fn build_carrier_flags(
    opts: &ServeOptions,
    speculative_asset: SpeculativeAsset<'_>,
    state_dir: &Path,
) -> Result<Vec<String>, CliError> {
    build_carrier_flags_with_metal4(
        opts,
        speculative_asset,
        state_dir,
        tokspur_sys::host::host_supports_metal4(),
    )
}

/// Builds the carrier and runtime argument slice forwarded to `tokspur-server` for a known Metal 4 NAX host capability.
pub fn build_carrier_flags_with_metal4(
    opts: &ServeOptions,
    speculative_asset: SpeculativeAsset<'_>,
    state_dir: &Path,
    host_metal4: bool,
) -> Result<Vec<String>, CliError> {
    let model_for_asset = match speculative_asset {
        SpeculativeAsset::Qwen4Off
        | SpeculativeAsset::Qwen4Mtp(_)
        | SpeculativeAsset::Qwen4DFlash2(_) => crate::layout::ModelProfile::Qwen4,
        _ => crate::layout::ModelProfile::FlashNext,
    };
    validate_serve_options_for_model(opts, model_for_asset)?;
    let flash_1m = model_for_asset == crate::layout::ModelProfile::FlashNext
        && opts.context_length == 1_048_576;
    if flash_1m && !host_metal4 {
        return Err(CliError::Validation(
            "Flash-Next at 1048576 tokens requires Metal 4 NAX".to_owned(),
        ));
    }
    if opts.drafter == "off"
        && matches!(
            speculative_asset,
            SpeculativeAsset::Off | SpeculativeAsset::Qwen4Off
        )
    {
        let mut flags = vec![
            "--context-length".to_owned(),
            opts.context_length.to_string(),
            "--tool-enum-validation".to_owned(),
            opts.tool_enum_validation.clone(),
            "--tool-arg-validation".to_owned(),
            opts.tool_arg_validation.clone(),
        ];
        if let Some(enabled) = opts.q8_tile64_cache {
            flags.extend([
                "--native-q8-tile64-cache".to_owned(),
                if enabled { "on" } else { "off" }.to_owned(),
            ]);
        }
        if let Some(mem_gib) = opts.native_memory_gib {
            flags.extend(["--native-memory-gib".to_owned(), mem_gib.to_string()]);
        }
        if let Some(early_commit) = opts.verify_early_commit {
            flags.extend([
                "--native-verify-early-commit".to_owned(),
                early_commit.to_string(),
            ]);
        }
        if opts.prompt_lookup {
            flags.extend(["--native-prompt-lookup".to_owned(), "on".to_owned()]);
        }
        if opts.private_prefix_trace {
            flags.extend(["--private-prefix-trace".to_owned(), "on".to_owned()]);
        }
        if opts.telemetry_stdout {
            flags.extend(["--telemetry-stdout".to_owned(), "on".to_owned()]);
        }
        if opts.diagnostic_errors {
            flags.extend(["--diagnostic-errors".to_owned(), "on".to_owned()]);
        }
        if opts.repetition_guard {
            flags.extend(["--repetition-guard".to_owned(), "on".to_owned()]);
        }
        checkpoint_flags(opts, state_dir, &mut flags)?;
        return Ok(flags);
    }
    if matches!(
        speculative_asset,
        SpeculativeAsset::Qwen4Mtp(_) | SpeculativeAsset::Qwen4DFlash2(_)
    ) {
        let mut flags: Vec<String> = [
            "--native-scalar-channel",
            "on",
            "--native-fast-math",
            "channel",
            "--native-qsa-stage-v8",
            "on",
            "--native-mtp-request-carry",
            "on",
            "--native-mtp-output-packet",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        flags.push(opts.output_packet.to_string());
        if let Some(first_pkt) = opts.first_output_packet {
            flags.extend([
                "--native-mtp-first-output-packet".to_owned(),
                first_pkt.to_string(),
            ]);
        }
        if opts.concurrent_dispatch {
            flags.extend(["--native-concurrent-dispatch".to_owned(), "on".to_owned()]);
        }
        let use_verify_nax = opts.verify_nax_selection.unwrap_or(host_metal4);
        let use_verify_nax_m8 = opts.verify_nax_m8_selection.unwrap_or(use_verify_nax);
        let use_verify_hc_gdn_fused = opts.verify_hc_gdn_fused.unwrap_or(use_verify_nax);
        let verify_nax_flag = if use_verify_nax { "on" } else { "off" };
        let (asset_flag, path, depth, attention, verify_nax) =
            match (opts.drafter.as_str(), speculative_asset) {
                ("mtp", SpeculativeAsset::Qwen4Mtp(path)) => {
                    if opts.verify_nax_m8_selection == Some(true) {
                        flags.extend(["--native-verify-nax-m8".to_owned(), "on".to_owned()]);
                    } else if opts.verify_nax_m8_selection == Some(false) {
                        flags.extend(["--native-verify-nax-m8".to_owned(), "off".to_owned()]);
                    }
                    (
                        "--native-mtp-sidecar",
                        path,
                        opts.mtp_depth.unwrap_or(2),
                        "tiled128",
                        verify_nax_flag,
                    )
                }
                ("dflash2", SpeculativeAsset::Qwen4DFlash2(path)) => {
                    flags.extend([
                        "--native-drafter".to_owned(),
                        "dflash2".to_owned(),
                        "--native-dflash2-max-drafts".to_owned(),
                        opts.dflash2_max_drafts.unwrap_or(7).to_string(),
                        "--native-dflash2-proposal-schedule".to_owned(),
                        opts.dflash2_proposal_schedule
                            .clone()
                            .unwrap_or_else(|| "horizon".to_owned()),
                    ]);
                    if let Some(ref gather) = opts.dflash2_vocab_gather {
                        flags.extend(["--native-dflash2-vocab-gather".to_owned(), gather.clone()]);
                    } else {
                        flags.extend([
                            "--native-dflash2-vocab-slice".to_owned(),
                            opts.dflash2_vocab_slice.unwrap_or(0).to_string(),
                        ]);
                    }
                    if let Some(ref rows_mode) = opts.dflash2_verify_rows {
                        flags
                            .extend(["--native-dflash2-verify-rows".to_owned(), rows_mode.clone()]);
                    }
                    if let Some(ref ane) = opts.dflash2_ane {
                        flags.extend(["--native-dflash2-ane".to_owned(), ane.clone()]);
                    }
                    if use_verify_nax_m8 {
                        flags.extend(["--native-verify-nax-m8".to_owned(), "on".to_owned()]);
                    } else if opts.verify_nax_m8_selection == Some(false) {
                        flags.extend(["--native-verify-nax-m8".to_owned(), "off".to_owned()]);
                    }
                    if use_verify_hc_gdn_fused {
                        flags.extend(["--native-verify-hc-gdn-fused".to_owned(), "on".to_owned()]);
                    } else if opts.verify_hc_gdn_fused == Some(false) {
                        flags.extend(["--native-verify-hc-gdn-fused".to_owned(), "off".to_owned()]);
                    }
                    for flag in [
                        "--native-logit-topk",
                        "--native-host-logit-views",
                        "--native-ple-async-gather",
                        "--native-ple-ram-resident",
                        "--native-prepared-validation",
                    ] {
                        flags.extend([flag.to_owned(), "on".to_owned()]);
                    }
                    if let Some(defer) = opts.dflash2_defer_context {
                        flags.extend([
                            "--native-dflash2-defer-context".to_owned(),
                            if defer { "on" } else { "off" }.to_owned(),
                        ]);
                    } else {
                        flags
                            .extend(["--native-dflash2-defer-context".to_owned(), "on".to_owned()]);
                    }
                    ("--native-dflash2-dir", path, 7, "split16", verify_nax_flag)
                }
                _ => {
                    return Err(CliError::Validation(
                        "drafter and verified Qwen4 asset disagree".to_owned(),
                    ));
                }
            };
        for (name, value) in [
            (
                asset_flag,
                path.to_str()
                    .ok_or_else(|| CliError::Validation("drafter path must be UTF-8".to_owned()))?
                    .to_owned(),
            ),
            ("--native-mtp-depth", depth.to_string()),
            ("--native-mtp-draft-attention", attention.to_owned()),
            ("--native-verify-nax", verify_nax.to_owned()),
            ("--context-length", opts.context_length.to_string()),
            ("--tool-enum-validation", opts.tool_enum_validation.clone()),
            ("--tool-arg-validation", opts.tool_arg_validation.clone()),
        ] {
            flags.extend([name.to_owned(), value]);
        }
        let qwen4_prefill_dense = if verify_nax == "on" && opts.prefill_dense == "f32-staged" {
            "nax"
        } else {
            opts.prefill_dense.as_str()
        };
        let qwen4_hc_rows = if matches!(qwen4_prefill_dense, "nax" | "f32-staged")
            && matches!(opts.prefill_grouped.as_str(), "f32" | "auto" | "nax")
        {
            "on"
        } else {
            "off"
        };
        for (name, value) in [
            ("--native-prefill-input512", "on"),
            ("--native-known-token-capacity", "512"),
            ("--native-prefill-dense", qwen4_prefill_dense),
            ("--native-prefill-grouped", opts.prefill_grouped.as_str()),
            ("--native-prefill-final-logits", "on"),
            ("--native-prefill-hc-rows", qwen4_hc_rows),
            (
                "--native-prefill-swizzle",
                if opts.prefill_swizzle { "on" } else { "off" },
            ),
            (
                "--native-qsa-prefill-fused",
                if opts.qsa_prefill_fused { "on" } else { "off" },
            ),
            (
                "--native-hc-consumer-fused",
                if opts.hc_consumer_fused { "on" } else { "off" },
            ),
            (
                "--native-ple-overlap",
                if opts.ple_overlap { "on" } else { "off" },
            ),
        ] {
            flags.extend([name.to_owned(), value.to_owned()]);
        }
        let effective_shared_prefix = opts.shared_prefix_cache.unwrap_or(true);
        flags.extend([
            "--shared-prefix-cache".to_owned(),
            if effective_shared_prefix { "on" } else { "off" }.to_owned(),
        ]);
        if opts.parked_lanes_mib > 0 && !effective_shared_prefix {
            return Err(CliError::Validation(
                "--parked-lanes-mib requires the shared prefix cache".to_owned(),
            ));
        }
        flags.extend([
            "--native-parked-lanes-mib".to_owned(),
            opts.parked_lanes_mib.to_string(),
        ]);
        if opts.drafter == "mtp" {
            flags.extend(["--native-mtp-lookup".to_owned(), opts.mtp_lookup.clone()]);
            if let Some(length) = opts.mtp_lookup_match {
                flags.extend(["--native-mtp-lookup-match".to_owned(), length.to_string()]);
            }
        } else if opts.drafter == "dflash2" {
            flags.extend([
                "--native-dflash2-lookup".to_owned(),
                opts.dflash2_lookup.clone(),
            ]);
            if let Some(length) = opts.dflash2_lookup_match {
                flags.extend([
                    "--native-dflash2-lookup-match".to_owned(),
                    length.to_string(),
                ]);
            }
        }
        if let Some(enabled) = opts.q8_tile64_cache {
            flags.extend([
                "--native-q8-tile64-cache".to_owned(),
                if enabled { "on" } else { "off" }.to_owned(),
            ]);
        }
        if let Some(mem_gib) = opts.native_memory_gib {
            flags.extend(["--native-memory-gib".to_owned(), mem_gib.to_string()]);
        }
        if let Some(early_commit) = opts.verify_early_commit {
            flags.extend([
                "--native-verify-early-commit".to_owned(),
                early_commit.to_string(),
            ]);
        }
        if opts.private_prefix_trace {
            flags.extend(["--private-prefix-trace".to_owned(), "on".to_owned()]);
        }
        if opts.telemetry_stdout {
            flags.extend(["--telemetry-stdout".to_owned(), "on".to_owned()]);
        }
        if opts.diagnostic_errors {
            flags.extend(["--diagnostic-errors".to_owned(), "on".to_owned()]);
        }
        if opts.repetition_guard {
            flags.extend(["--repetition-guard".to_owned(), "on".to_owned()]);
        }
        checkpoint_flags(opts, state_dir, &mut flags)?;
        return Ok(flags);
    }
    let speculative_flags: Vec<String> = match (opts.drafter.as_str(), speculative_asset) {
        ("mtp", SpeculativeAsset::MtpSidecar(mtp_sidecar)) => {
            let mtp_sidecar_str = mtp_sidecar.to_str().ok_or_else(|| {
                CliError::Validation("MTP sidecar path is not valid UTF-8".to_owned())
            })?;
            let depth_str = opts.mtp_depth.unwrap_or(2).to_string();
            vec![
                "--native-mtp-sidecar".to_owned(),
                mtp_sidecar_str.to_owned(),
                "--native-mtp-depth".to_owned(),
                depth_str,
                "--native-mtp-request-carry".to_owned(),
                "on".to_owned(),
                "--native-mtp-draft-attention".to_owned(),
                "tiled128".to_owned(),
            ]
        }
        ("dflash2", SpeculativeAsset::DFlash2Dir(dflash2_dir)) => {
            let dflash2_str = dflash2_dir.to_str().ok_or_else(|| {
                CliError::Validation("DFlash2 directory path is not valid UTF-8".to_owned())
            })?;
            let mut flags = vec![
                "--native-drafter".to_owned(),
                "dflash2".to_owned(),
                "--native-dflash2-dir".to_owned(),
                dflash2_str.to_owned(),
                "--native-mtp-depth".to_owned(),
                "7".to_owned(),
                "--native-mtp-request-carry".to_owned(),
                "on".to_owned(),
                "--native-mtp-draft-attention".to_owned(),
                "split16".to_owned(),
            ];
            if let Some(ref prec) = opts.dflash2_precision {
                flags.push("--native-dflash2-precision".to_owned());
                flags.push(prec.clone());
            }
            if let Some(ref td) = opts.dflash2_tap_dtype {
                flags.push("--native-dflash2-tap-dtype".to_owned());
                flags.push(td.clone());
            }
            if let Some(ref ps) = opts.dflash2_proposal_schedule {
                flags.push("--native-dflash2-proposal-schedule".to_owned());
                flags.push(ps.clone());
            }
            if let Some(ref ane) = opts.dflash2_ane {
                flags.push("--native-dflash2-ane".to_owned());
                flags.push(ane.clone());
            }
            if let Some(md) = opts.dflash2_max_drafts {
                flags.push("--native-dflash2-max-drafts".to_owned());
                flags.push(md.to_string());
            }
            if let Some(vs) = opts.dflash2_vocab_slice {
                flags.push("--native-dflash2-vocab-slice".to_owned());
                flags.push(vs.to_string());
            }
            if let Some(ref vg) = opts.dflash2_vocab_gather {
                flags.push("--native-dflash2-vocab-gather".to_owned());
                flags.push(vg.clone());
            }
            flags
        }
        _ => {
            return Err(CliError::Validation(
                "speculative asset does not match selected drafter mode".to_owned(),
            ));
        }
    };

    let effective_prefill_dense = if flash_1m {
        "nax"
    } else {
        opts.prefill_dense.as_str()
    };
    let effective_prefill_grouped = if flash_1m {
        "nax"
    } else {
        opts.prefill_grouped.as_str()
    };
    let effective_verify_nax = flash_1m || opts.verify_nax || opts.verify_nax_m8;
    let effective_verify_nax_m8 = flash_1m || opts.verify_nax_m8;
    let effective_qsa_prefill_fused = flash_1m || opts.qsa_prefill_fused;
    let effective_q8_tile64_cache = if flash_1m {
        // Flash-Next enables Q8 Tile64 cache by default in `target.cpp` when omitted; passing
        // `--native-q8-tile64-cache` on Flash-Next argv is rejected by `target.cpp`.
        None
    } else {
        opts.q8_tile64_cache
    };

    let staged_carrier = if matches!(effective_prefill_dense, "f32-staged" | "nax")
        && matches!(effective_prefill_grouped, "f32" | "auto" | "nax")
    {
        "on"
    } else {
        "off"
    };

    let mut flags = vec![
        "--native-scalar-channel".to_owned(),
        "on".to_owned(),
        "--native-fast-math".to_owned(),
        "channel".to_owned(),
        "--native-qsa-stage-v8".to_owned(),
        "on".to_owned(),
    ];
    flags.extend(speculative_flags);
    flags.extend([
        "--native-mtp-output-packet".to_owned(),
        opts.output_packet.to_string(),
    ]);
    if let Some(first_pkt) = opts.first_output_packet {
        flags.push("--native-mtp-first-output-packet".to_owned());
        flags.push(first_pkt.to_string());
    }
    flags.extend([
        "--native-qsa-sparse".to_owned(),
        "off".to_owned(),
        "--native-gdn-ported".to_owned(),
        "off".to_owned(),
    ]);
    flags.extend([
        "--native-prefill-input512".to_owned(),
        "on".to_owned(),
        "--native-known-token-capacity".to_owned(),
        opts.known_token_capacity.to_string(),
    ]);
    if opts.context_length != 65_536 {
        flags.push("--context-length".to_owned());
        flags.push(opts.context_length.to_string());
    }
    if let Some(mem_gib) = opts.native_memory_gib {
        flags.push("--native-memory-gib".to_owned());
        flags.push(mem_gib.to_string());
    }
    if opts.raw_gguf {
        flags.push("--native-raw-decode".to_owned());
        flags.push("on".to_owned());
    }
    for (flag, enabled) in [
        ("--native-q8-tile64-cache", effective_q8_tile64_cache),
        ("--native-host-logit-views", opts.host_logit_views),
        ("--native-logit-topk", opts.logit_topk),
        ("--native-ple-async-gather", opts.ple_async_gather),
        ("--native-ple-ram-resident", opts.ple_ram_resident),
        ("--native-mtp-fast-round", opts.mtp_fast_round),
        ("--native-prefill-router-fast", opts.prefill_router_fast),
        ("--native-dflash2-defer-context", opts.dflash2_defer_context),
        ("--native-verify-hc-gdn-fused", opts.verify_hc_gdn_fused),
    ] {
        if let Some(enabled) = enabled {
            flags.extend([
                flag.to_owned(),
                if enabled { "on" } else { "off" }.to_owned(),
            ]);
        }
    }
    if let Some(early_commit) = opts.verify_early_commit {
        flags.extend([
            "--native-verify-early-commit".to_owned(),
            early_commit.to_string(),
        ]);
    }
    if let Some(ref path) = opts.verify_m8_splits {
        flags.extend([
            "--native-verify-m8-splits".to_owned(),
            path.to_string_lossy().into_owned(),
        ]);
    }
    if opts.prepared_validation {
        flags.extend(["--native-prepared-validation".to_owned(), "on".to_owned()]);
    }
    if opts.worker_burst_pacing {
        flags.extend(["--worker-burst-pacing".to_owned(), "on".to_owned()]);
    }
    if let Some(ref profile) = opts.verify_cost_profile {
        flags.extend([
            "--native-verify-cost-profile".to_owned(),
            profile.to_string_lossy().into_owned(),
        ]);
    }
    if opts.dflash2_draft_policy == "auto" {
        flags.extend([
            "--native-dflash2-draft-policy".to_owned(),
            "auto".to_owned(),
        ]);
    }
    if let Some(ref rows_mode) = opts.dflash2_verify_rows {
        flags.push("--native-dflash2-verify-rows".to_owned());
        flags.push(rows_mode.clone());
    }
    if opts.mtp_draft_slice {
        flags.push("--native-mtp-draft-slice".to_owned());
        flags.push("on".to_owned());
    } else if opts.mtp_draft_slice_selection == Some(false) {
        flags.extend(["--native-mtp-draft-slice".to_owned(), "off".to_owned()]);
    }
    if effective_verify_nax {
        flags.push("--native-verify-nax".to_owned());
        flags.push("on".to_owned());
    } else if opts.verify_nax_selection == Some(false) {
        flags.extend(["--native-verify-nax".to_owned(), "off".to_owned()]);
    }
    if effective_verify_nax_m8 {
        flags.push("--native-verify-nax-m8".to_owned());
        flags.push("on".to_owned());
    } else if opts.verify_nax_m8_selection == Some(false) {
        flags.extend(["--native-verify-nax-m8".to_owned(), "off".to_owned()]);
    }
    flags.extend(
        [
            "--native-prefill-dense",
            effective_prefill_dense,
            "--native-prefill-grouped",
            effective_prefill_grouped,
            "--native-prefill-hc-rows",
            staged_carrier,
            "--native-prefill-router-window",
            "off",
            "--native-prefill-hc-down-window",
            "off",
            "--native-prefill-hc-down-f32",
            "off",
            "--native-prefill-final-logits",
            "on",
            "--native-q8-three-rows",
            "on",
        ]
        .into_iter()
        .map(str::to_owned),
    );
    if opts.concurrent_dispatch {
        flags.push("--native-concurrent-dispatch".to_owned());
        flags.push("on".to_owned());
    }
    if opts.q8_gemv_rg4 != "off" {
        flags.push("--native-q8-gemv-rg4".to_owned());
        flags.push(opts.q8_gemv_rg4.clone());
    }
    if opts.q8_three_msg != "off" {
        flags.push("--native-q8-three-msg".to_owned());
        flags.push(opts.q8_three_msg.clone());
    }
    if opts.prefill_multiseg {
        flags.push("--native-prefill-multiseg".to_owned());
        flags.push("on".to_owned());
    }
    if opts.prefill_swizzle {
        flags.push("--native-prefill-swizzle".to_owned());
        flags.push("on".to_owned());
    }
    if effective_qsa_prefill_fused {
        flags.push("--native-qsa-prefill-fused".to_owned());
        flags.push("on".to_owned());
    }
    if opts.hc_consumer_fused {
        flags.push("--native-hc-consumer-fused".to_owned());
        flags.push("on".to_owned());
    }
    if opts.ple_overlap {
        flags.push("--native-ple-overlap".to_owned());
        flags.push("on".to_owned());
    }
    let effective_shared_prefix = opts.shared_prefix_cache.unwrap_or(true);
    flags.push("--shared-prefix-cache".to_owned());
    flags.push(if effective_shared_prefix { "on" } else { "off" }.to_owned());
    if opts.parked_lanes_mib > 0 && !effective_shared_prefix {
        return Err(CliError::Validation(
            "--parked-lanes-mib requires the shared prefix cache".to_owned(),
        ));
    }
    flags.push("--native-parked-lanes-mib".to_owned());
    flags.push(opts.parked_lanes_mib.to_string());
    if opts.mtp_lookup != "off" || (opts.drafter == "mtp" && opts.verify_cost_profile.is_none()) {
        flags.push("--native-mtp-lookup".to_owned());
        flags.push(opts.mtp_lookup.clone());
    }
    if let Some(match_len) = opts.mtp_lookup_match {
        flags.push("--native-mtp-lookup-match".to_owned());
        flags.push(match_len.to_string());
    }
    if opts.dflash2_lookup != "off"
        || (opts.drafter == "dflash2" && opts.verify_cost_profile.is_none())
    {
        flags.push("--native-dflash2-lookup".to_owned());
        flags.push(opts.dflash2_lookup.clone());
    }
    if let Some(match_len) = opts.dflash2_lookup_match {
        flags.push("--native-dflash2-lookup-match".to_owned());
        flags.push(match_len.to_string());
    }
    flags.push("--tool-enum-validation".to_owned());
    flags.push(opts.tool_enum_validation.clone());
    if opts.tool_arg_validation != "strict" {
        flags.push("--tool-arg-validation".to_owned());
        flags.push(opts.tool_arg_validation.clone());
    }
    if opts.private_prefix_trace {
        flags.push("--private-prefix-trace".to_owned());
        flags.push("on".to_owned());
    }
    if opts.telemetry_stdout {
        flags.push("--telemetry-stdout".to_owned());
        flags.push("on".to_owned());
    }
    if opts.diagnostic_errors {
        flags.push("--diagnostic-errors".to_owned());
        flags.push("on".to_owned());
    }
    if opts.repetition_guard {
        flags.push("--repetition-guard".to_owned());
        flags.push("on".to_owned());
    }
    checkpoint_flags(opts, state_dir, &mut flags)?;
    if opts.overlap_prefill {
        flags.push("--overlap-prefill".to_owned());
        flags.push("on".to_owned());
    }
    Ok(flags)
}

pub(crate) struct SignalGuard;

impl SignalGuard {
    pub(crate) fn install() -> Result<Self, CliError> {
        if !install_cli_stop_handlers() {
            return Err(CliError::Validation(
                "cannot install SIGINT/SIGTERM/SIGHUP stop handlers".to_owned(),
            ));
        }
        Ok(Self)
    }
}

impl Drop for SignalGuard {
    fn drop(&mut self) {
        // Keep cooperative handlers through process exit after a requested stop, so a signal burst cannot interrupt the completed drain while the CLI returns its status.
        if !stop_requested() {
            restore_cli_signal_handlers();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct OwnedDescendantKey {
    pid: i32,
    start_tvsec: u64,
    start_tvusec: u64,
}

fn exit_status_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        code
    } else if let Some(sig) = status.signal() {
        128 + sig
    } else {
        1
    }
}

fn send_group_signal(pgid: i32, sig: i32) {
    if let Err(err) = killpg(pgid, sig)
        && err.raw_os_error() != Some(ESRCH)
    {
        // Best-effort group signal during drain.
    }
}

fn wait_child_until(child: &mut Child, timeout_ms: u64) -> Result<Option<ExitStatus>, CliError> {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        if let Some(status) = child.try_wait().map_err(|source| CliError::Io {
            context: "failed polling server child status".to_owned(),
            source,
        })? {
            return Ok(Some(status));
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(None);
        }
        let sleep_ms = deadline.saturating_duration_since(now).as_millis().min(25) as i32;
        pause(sleep_ms.max(1));
    }
}

struct SupervisorGuard {
    child: Child,
    child_pid: i32,
    seen: BTreeSet<OwnedDescendantKey>,
    owned: BTreeSet<OwnedDescendantKey>,
    process_receipt_path: PathBuf,
    timeouts: DrainTimeouts,
    finished: bool,
}

impl SupervisorGuard {
    fn new(child: Child, process_receipt_path: PathBuf, timeouts: DrainTimeouts) -> Self {
        let child_pid = child.id() as i32;
        Self {
            child,
            child_pid,
            seen: BTreeSet::new(),
            owned: BTreeSet::new(),
            process_receipt_path,
            timeouts,
            finished: false,
        }
    }

    fn refresh_descendants(&mut self) {
        let Ok(procs) = list_live_bsd_identities() else {
            return;
        };
        let mut by_ppid: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (idx, p) in procs.iter().enumerate() {
            by_ppid.entry(p.ppid).or_default().push(idx);
        }
        let mut queue = VecDeque::new();
        let mut visited = BTreeSet::new();
        queue.push_back(self.child_pid);
        visited.insert(self.child_pid);

        while let Some(parent_pid) = queue.pop_front() {
            let Some(children) = by_ppid.get(&parent_pid) else {
                continue;
            };
            for &idx in children {
                let proc_snap = &procs[idx];
                if !visited.insert(proc_snap.pid) {
                    continue;
                }
                queue.push_back(proc_snap.pid);
                if proc_snap.is_zombie() {
                    continue;
                }
                let key = OwnedDescendantKey {
                    pid: proc_snap.pid,
                    start_tvsec: proc_snap.start_tvsec,
                    start_tvusec: proc_snap.start_tvusec,
                };
                if !self.seen.insert(key) {
                    continue;
                }
                // Exclude Apple system XPC/Metal shader compiler daemons (`cli.py:354-357`).
                let is_system_service = process_executable_path(proc_snap.pid)
                    .as_deref()
                    .is_some_and(|exe| {
                        exe.starts_with("/System/") || exe.starts_with("/usr/libexec/")
                    });
                if !is_system_service {
                    self.owned.insert(key);
                }
            }
        }
    }

    fn live_owned(&self) -> Vec<i32> {
        let mut remaining = Vec::new();
        for item in &self.owned {
            if let Ok(Some(snap)) = process_bsd_identity(item.pid)
                && snap.start_tvsec == item.start_tvsec
                && snap.start_tvusec == item.start_tvusec
                && !snap.is_zombie()
            {
                remaining.push(item.pid);
            }
        }
        remaining
    }

    fn drain_owned(&self, timeout_ms: u64) -> Vec<i32> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            let remaining = self.live_owned();
            if remaining.is_empty() || Instant::now() >= deadline {
                return remaining;
            }
            pause(50);
        }
    }

    fn finish(&mut self, natural_status: Option<ExitStatus>) -> Result<ExitStatus, CliError> {
        self.finished = true;
        self.refresh_descendants();

        let status = if let Some(done) = natural_status {
            done
        } else if let Some(done) = self.child.try_wait().map_err(|source| CliError::Io {
            context: "failed polling server child".to_owned(),
            source,
        })? {
            done
        } else {
            send_group_signal(self.child_pid, SIGTERM);
            if let Some(done) = wait_child_until(&mut self.child, self.timeouts.group_term_ms)? {
                done
            } else {
                send_group_signal(self.child_pid, SIGKILL);
                match wait_child_until(&mut self.child, self.timeouts.group_kill_ms)? {
                    Some(done) => done,
                    None => {
                        return Err(CliError::Validation(
                            "Server process group did not exit after SIGKILL; retained process receipt"
                                .to_owned(),
                        ));
                    }
                }
            }
        };

        let mut remaining = self.drain_owned(self.timeouts.owned_wait_ms);
        if !remaining.is_empty() {
            for &pid in &remaining {
                let _ignored = kill(pid, SIGKILL);
            }
            remaining = self.drain_owned(self.timeouts.owned_kill_ms);
        }
        if !remaining.is_empty() {
            return Err(CliError::Validation(format!(
                "Owned processes have not exited: {remaining:?}; retained process receipt"
            )));
        }

        if let Err(err) = fs::remove_file(&self.process_receipt_path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            return Err(CliError::Io {
                context: "cannot remove state/process.json after clean drain".to_owned(),
                source: err,
            });
        }
        Ok(status)
    }
}

impl Drop for SupervisorGuard {
    fn drop(&mut self) {
        if !self.finished {
            let _ignored = self.finish(None);
        }
    }
}

fn resolve_tokenizer_and_template(
    target_dir: &Path,
    state_dir: &Path,
    configured: &Json,
) -> (PathBuf, PathBuf) {
    let derived = state_dir.join("gguf").join(crate::text_assets::DERIVED_DIR);
    let derived_tokenizer = derived.join("tokenizer.json");
    let derived_template = derived.join("chat_template.jinja");
    if derived_tokenizer.is_file() && derived_template.is_file() {
        return (derived_tokenizer, derived_template);
    }
    let mut tokenizer = target_dir.join("tokenizer.json");
    let mut template = target_dir.join("chat_template.jinja");
    if tokenizer.is_file() && template.is_file() {
        return (tokenizer, template);
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    let gguf_dir = state_dir.join("gguf");
    let internal_model = configured
        .find("internal_model")
        .ok()
        .flatten()
        .and_then(|v| v.string().ok())
        .and_then(|b| std::str::from_utf8(b).ok());

    if gguf_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&gguf_dir)
    {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        if let Some(prefix) = internal_model {
            for d in &dirs {
                if d.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with(prefix))
                {
                    candidates.push(d.clone());
                }
            }
        }
        for d in dirs {
            if !candidates.contains(&d) {
                candidates.push(d);
            }
        }
    }
    if let Some(parent) = target_dir.parent()
        && parent.is_dir()
        && !candidates.contains(&parent.to_path_buf())
    {
        candidates.push(parent.to_path_buf());
    }

    for cand in candidates {
        let cand_tok = cand.join("tokenizer.json");
        let cand_tmpl = cand.join("chat_template.jinja");
        if cand_tok.is_file() && !tokenizer.is_file() {
            tokenizer = cand_tok;
        }
        if cand_tmpl.is_file() && !template.is_file() {
            template = cand_tmpl;
        }
        if tokenizer.is_file() && template.is_file() {
            break;
        }
    }
    (tokenizer, template)
}

pub(crate) fn default_derived_pack_path(tokspur_base: &Path, pack_v3: bool) -> PathBuf {
    let (asa_rel, legacy_rel) = if pack_v3 {
        (
            "derived/tokspur-pack-v3.asa.gguf",
            "derived/tokspur-pack-v3.gguf",
        )
    } else {
        (
            "derived/tokspur-pack-v2.asa.gguf",
            "derived/tokspur-pack-v2.gguf",
        )
    };
    let asa_path = tokspur_base.join(asa_rel);
    if asa_path.is_file() {
        return asa_path;
    }
    let legacy_path = tokspur_base.join(legacy_rel);
    if legacy_path.is_file() {
        return legacy_path;
    }
    asa_path
}

pub(crate) fn resolve_derived_pack_path(
    tokspur_base: &Path,
    pack_v3: bool,
    prefer_v3: bool,
) -> PathBuf {
    if !pack_v3 && prefer_v3 {
        for rel in [
            "derived/tokspur-pack-v3.asa.gguf",
            "derived/tokspur-pack-v3.gguf",
        ] {
            let candidate = tokspur_base.join(rel);
            if candidate.is_file() {
                return candidate;
            }
        }
        // With neither format installed, name the default format (v3) in the refusal.
        let v2 = default_derived_pack_path(tokspur_base, false);
        if !v2.is_file() {
            return tokspur_base.join("derived/tokspur-pack-v3.asa.gguf");
        }
        return v2;
    }
    default_derived_pack_path(tokspur_base, pack_v3)
}

fn adoption_matches_dirs(
    existing: &Json,
    assets_profile: &Json,
    resolved_dir: &Path,
    explicit_dflash2: Option<&Path>,
    named_dflash2_files: Option<&[Json]>,
) -> bool {
    let Some(resolved_str) = resolved_dir.to_str() else {
        return false;
    };
    let target_ok = existing
        .find("target")
        .ok()
        .flatten()
        .and_then(|g| json_str(g, "directory").ok())
        == Some(resolved_str);
    let draft_ok = existing
        .find("draft")
        .ok()
        .flatten()
        .and_then(|g| json_str(g, "directory").ok())
        == Some(resolved_str);
    if !target_ok || (!crate::state::target_only(assets_profile) && !draft_ok) {
        return false;
    }
    if let Some(raw_df) = explicit_dflash2
        && !adoption_records_dflash2_checkpoint(existing, raw_df, named_dflash2_files)
    {
        return false;
    }
    check_adoption(existing, assets_profile).is_ok()
}

/// Whether the adoption records `raw_dir` under `dflash2_draft` and, when the caller named a checkpoint, that the record is that checkpoint and not another one the profile pins.
fn adoption_records_dflash2_checkpoint(
    adoption: &Json,
    raw_dir: &Path,
    named_files: Option<&[Json]>,
) -> bool {
    adoption_records_dflash2_dir(adoption, raw_dir)
        && named_files.is_none_or(|files| adoption_records_dflash2_files(adoption, files))
}

/// The directory `serve --dflash2-variant <name>` reads: `--dflash2-dir` when given, otherwise the managed directory `pull --dflash2-variant <name>` downloads into.
fn resolve_dflash2_variant_dir(
    layout: &RuntimeLayout,
    assets_profile: &Json,
    name: &str,
    explicit_dir: Option<&Path>,
) -> Result<PathBuf, CliError> {
    let checkpoint = select_dflash2_checkpoint(assets_profile, Some(name))?;
    if let Some(dir) = explicit_dir {
        return Ok(dir.to_path_buf());
    }
    let dir = layout
        .managed_models_dir()?
        .join(checkpoint.managed_leaf()?);
    if dir.is_dir() {
        return Ok(dir);
    }
    let cli_prefix = model_cli_prefix(layout.model());
    Err(CliError::Validation(if checkpoint.variant.is_none() {
        format!("The default DFlash2 drafter is not downloaded; run '{cli_prefix} pull --dflash2'")
    } else if checkpoint.revision.is_some() {
        format!(
            "DFlash2 variant '{name}' is not downloaded; run '{cli_prefix} pull --dflash2-variant {name}'"
        )
    } else {
        format!(
            "DFlash2 variant '{name}' cannot be downloaded; pass the directory that holds it with --dflash2-dir"
        )
    }))
}

/// Whether `raw_dir` resolves to the directory the adoption records under `dflash2_draft`. The record is only trusted once `check_adoption` has passed on the same adoption.
fn adoption_records_dflash2_dir(adoption: &Json, raw_dir: &Path) -> bool {
    let Ok(resolved) = fs::canonicalize(raw_dir) else {
        return false;
    };
    let recorded = adoption
        .find("dflash2_draft")
        .ok()
        .flatten()
        .and_then(|group| json_str(group, "directory").ok());
    recorded.is_some() && recorded == resolved.to_str()
}

fn resolve_serve_config_port(
    layout: &RuntimeLayout,
    configured_path: &Path,
    explicit_port: Option<u32>,
) -> Result<u32, CliError> {
    if let Some(p) = explicit_port {
        return Ok(p);
    }
    if configured_path.is_file()
        && let Ok(existing) = read_json_file(configured_path)
        && let Some(p) = existing
            .find("port")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .and_then(|n| u32::try_from(n).ok())
        && (1024..=65535).contains(&p)
    {
        return Ok(p);
    }
    let profile = read_json_file(&layout.hardware_profile_path())?;
    Ok(profile
        .find("port")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(18081))
}

pub(crate) fn check_serve_host_memory(
    total_mem: u64,
    required_gib: u64,
    model: crate::layout::ModelProfile,
) -> Result<(), CliError> {
    const GIB: u64 = 1024 * 1024 * 1024;
    if total_mem >= required_gib.saturating_mul(GIB) {
        return Ok(());
    }
    let host_gib = total_mem / GIB;
    if model == crate::layout::ModelProfile::FlashNext && total_mem >= 32 * GIB {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; Flash-Next requires {required_gib} GiB unified memory. Run 'tokspur --model qwen4 serve' for Qwen4-35B-A3B."
        )))
    } else if total_mem < 32 * GIB {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; Tokspur requires at least 32 GiB unified memory for Qwen4-35B-A3B (or 128 GiB for Flash-Next)."
        )))
    } else {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; the selected profile requires {required_gib} GiB unified memory."
        )))
    }
}

// Profiles must opt in explicitly. A temporary allocation alone cannot
// authorize writing a persistent prefix. An explicit CLI cap, including zero,
// overrides the profile before directory and option validation.
fn profile_checkpoint_cap(profile: &Json) -> Result<Option<f64>, CliError> {
    if profile.find("persistent_cache").ok().flatten() != Some(&Json::Bool(true)) {
        return Ok(None);
    }
    let cap = profile
        .find("temporary_ssd_cache_gib")
        .ok()
        .flatten()
        .and_then(|j| j.unsigned_integer().ok())
        .filter(|n| (1..=32).contains(n))
        .ok_or_else(|| {
            CliError::Validation(
                "persistent_cache requires temporary_ssd_cache_gib in 1..32".into(),
            )
        })?;
    Ok(Some(cap as f64))
}

#[test]
fn persistent_profiles_require_an_explicit_budget() {
    let mut profile = Json::new_object([
        ("temporary_ssd_cache_gib", Json::integer(2)),
        ("persistent_cache", Json::Bool(false)),
    ]);
    assert_eq!(profile_checkpoint_cap(&profile).unwrap(), None);
    profile = Json::new_object([
        ("temporary_ssd_cache_gib", Json::integer(2)),
        ("persistent_cache", Json::Bool(true)),
    ]);
    assert_eq!(profile_checkpoint_cap(&profile).unwrap(), Some(2.0));
    let invalid = Json::new_object([("persistent_cache", Json::Bool(true))]);
    assert!(profile_checkpoint_cap(&invalid).is_err());
}

/// Runs `tokspur serve [dir] [options]` and returns the process exit code (`0` on `SIGINT`/`SIGTERM` drain, otherwise the child's exit code).
pub fn serve_foreground(layout: &RuntimeLayout, opts: &ServeOptions) -> Result<i32, CliError> {
    let tokspur_base = layout.tokspur_base()?;
    let total_mem = effective_host_memsize_bytes().map_err(|source| CliError::Io {
        context: "cannot query hw.memsize".to_owned(),
        source,
    })?;
    let hw_profile = read_json_file(&layout.hardware_profile_path_for_ram(total_mem))?;
    let mut resolved = opts.clone();
    if resolved.checkpoint_cap_gib.is_none() {
        resolved.checkpoint_cap_gib = profile_checkpoint_cap(&hw_profile)?;
    }
    let opts = &resolved;
    {
        let mut flag_probe = opts.clone();
        if flag_probe.drafter == "dflash2" && flag_probe.dflash2_dir.is_none() {
            flag_probe.dflash2_dir = Some(PathBuf::from("/__deferred_dflash2__"));
        }
        validate_serve_options_for_model(&flag_probe, layout.model())?;
        if layout.model() == crate::layout::ModelProfile::FlashNext
            && flag_probe.context_length == 1_048_576
            && !tokspur_sys::host::host_supports_metal4()
        {
            return Err(CliError::Validation(
                "Flash-Next at 1048576 tokens requires Metal 4 NAX".to_owned(),
            ));
        }
    }

    let required_gib = hw_profile
        .find("hardware")
        .ok()
        .flatten()
        .and_then(|h| h.find("unified_memory_gib").ok().flatten())
        .and_then(|v| v.unsigned_integer().ok())
        .unwrap_or(128);
    check_serve_host_memory(total_mem, required_gib, layout.model())?;

    let state = private_dir(&tokspur_base, Path::new("state"))?;
    if opts.checkpoint_cap_gib.unwrap_or(0.0) > 0.0 {
        let resolved_ckpt_dir = resolve_checkpoint_dir(opts.checkpoint_dir.as_deref(), &state)?;
        crate::layout::ensure_no_symlink_components(&resolved_ckpt_dir, "checkpoint directory")?;
    }
    let _lock = StateLock::acquire(&tokspur_base)?;

    let assets_profile = read_json_file(&layout.assets_profile_path())?;
    // A named checkpoint becomes an explicit directory that must hold exactly that checkpoint.
    let dflash2_variant = opts.dflash2_variant.as_deref();
    let named_dflash2_files = match dflash2_variant {
        Some(name) => Some(select_dflash2_checkpoint(&assets_profile, Some(name))?.files),
        None => None,
    };
    let variant_opts;
    let opts = if let Some(name) = dflash2_variant {
        let mut resolved = opts.clone();
        resolved.dflash2_dir = Some(resolve_dflash2_variant_dir(
            layout,
            &assets_profile,
            name,
            opts.dflash2_dir.as_deref(),
        )?);
        variant_opts = resolved;
        &variant_opts
    } else {
        opts
    };
    let named_dflash2_files = named_dflash2_files.map(Vec::as_slice);
    let adoption_path = tokspur_base.join("adoption.json");
    let mut auto_adopted = false;
    let mut adoption = if let Some(raw_dir) = opts.model_dir.as_deref() {
        let resolved_dir = fs::canonicalize(raw_dir).map_err(|source| CliError::Io {
            context: "cannot resolve model directory".to_owned(),
            source,
        })?;
        if adoption_path.is_file()
            && let Ok(existing) = read_json_file(&adoption_path)
            && adoption_matches_dirs(
                &existing,
                &assets_profile,
                &resolved_dir,
                opts.dflash2_dir.as_deref(),
                named_dflash2_files,
            )
        {
            existing
        } else {
            auto_adopted = true;
            let mut stderr = std::io::stderr().lock();
            adopt_weights_locked(
                layout,
                &tokspur_base,
                &resolved_dir,
                &resolved_dir,
                opts.dflash2_dir.as_deref(),
                dflash2_variant,
                &mut stderr,
            )?
        }
    } else if adoption_path.is_file() {
        let existing = read_json_file(&adoption_path)?;
        match opts.dflash2_dir.as_deref() {
            // An explicit checkpoint the adoption does not record is hashed against the pinned profile and recorded, as the two other branches do. It replaces any checkpoint recorded before.
            Some(raw_df)
                if !adoption_records_dflash2_checkpoint(&existing, raw_df, named_dflash2_files) =>
            {
                let mut stderr = std::io::stderr().lock();
                record_dflash2_in_adoption(
                    &tokspur_base,
                    &assets_profile,
                    &existing,
                    raw_df,
                    dflash2_variant,
                    &mut stderr,
                )?
                .0
            }
            _ => {
                check_adoption(&existing, &assets_profile)?;
                existing
            }
        }
    } else {
        let managed_root = layout.managed_models_dir()?;
        let target_repo = assets_profile
            .find("target")
            .ok()
            .flatten()
            .ok_or_else(|| CliError::Validation("flash-next-assets.json missing target".to_owned()))
            .and_then(|g| json_str(g, "repo"))?;
        let draft_repo = assets_profile
            .find("draft")
            .ok()
            .flatten()
            .ok_or_else(|| CliError::Validation("flash-next-assets.json missing draft".to_owned()))
            .and_then(|g| json_str(g, "repo"))?;
        let managed_target = managed_root.join(repo_leaf_name(target_repo)?);
        let managed_draft = managed_root.join(repo_leaf_name(draft_repo)?);
        if directory_has_candidate_assets(&assets_profile, "target", &managed_target)?
            && (crate::state::target_only(&assets_profile)
                || directory_has_candidate_assets(&assets_profile, "draft", &managed_draft)?)
        {
            let managed_df = if opts.dflash2_dir.is_some() {
                opts.dflash2_dir.clone()
            } else if let Some(df_key) = dflash2_profile_group_key(&assets_profile)
                && let Some(df_obj) = assets_profile.find(df_key).ok().flatten()
                && let Ok(df_repo) = json_str(df_obj, "repo")
                && let Ok(df_leaf) = repo_leaf_name(df_repo)
            {
                let candidate = managed_root.join(df_leaf);
                if directory_has_candidate_assets(&assets_profile, df_key, &candidate)? {
                    Some(candidate)
                } else {
                    None
                }
            } else {
                None
            };
            auto_adopted = true;
            let mut stderr = std::io::stderr().lock();
            adopt_weights_locked(
                layout,
                &tokspur_base,
                &managed_target,
                &managed_draft,
                managed_df.as_deref(),
                dflash2_variant,
                &mut stderr,
            )?
        } else {
            return Err(CliError::Validation(
                if crate::state::target_only(&assets_profile) { "Run 'tokspur --model qwen4 pull' to adopt the Qwen4 weights." } else { "No adopted model weights found. Run 'tokspur pull' or 'tokspur serve /path/to/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF'." }.to_owned(),
            ));
        }
    };

    let configured_path = tokspur_base.join("configured.json");
    let configured = if !configured_path.is_file()
        || opts.port.is_some()
        || opts.model_dir.is_some()
        || auto_adopted
    {
        let cfg_port = resolve_serve_config_port(layout, &configured_path, opts.port)?;
        let mut stderr = std::io::stderr().lock();
        configure_runtime_locked(layout, &tokspur_base, cfg_port, true, &mut stderr)?;
        read_json_file(&configured_path)?
    } else {
        read_json_file(&configured_path)?
    };

    let mut effective_opts = opts.clone();
    if effective_opts.drafter == "dflash2" && effective_opts.dflash2_dir.is_none() {
        if let Some(df_dir) = adoption
            .find("dflash2_draft")
            .ok()
            .flatten()
            .and_then(|g| json_str(g, "directory").ok())
        {
            effective_opts.dflash2_dir = Some(PathBuf::from(df_dir));
        } else if let Some(df_key) = dflash2_profile_group_key(&assets_profile)
            && let Some(df_obj) = assets_profile.find(df_key).ok().flatten()
            && let Ok(df_repo) = json_str(df_obj, "repo")
            && let Ok(df_leaf) = repo_leaf_name(df_repo)
            && let Ok(managed_root) = layout.managed_models_dir()
        {
            let candidate_df = managed_root.join(df_leaf);
            if directory_has_candidate_assets(&assets_profile, df_key, &candidate_df)? {
                let mut stderr = std::io::stderr().lock();
                let (updated_adoption, resolved_df) = record_dflash2_in_adoption(
                    &tokspur_base,
                    &assets_profile,
                    &adoption,
                    &candidate_df,
                    None,
                    &mut stderr,
                )?;
                adoption = updated_adoption;
                effective_opts.dflash2_dir = Some(resolved_df);
            }
        }
    }
    validate_serve_options_for_model(&effective_opts, layout.model())?;

    let port = configured
        .find("port")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .and_then(|p| u16::try_from(p).ok())
        .ok_or_else(|| CliError::Validation("missing valid port in configured.json".to_owned()))?;
    if !port_available(port) {
        return Err(CliError::Validation(
            "Requested port is occupied".to_owned(),
        ));
    }

    let workers = inference_processes()?;
    if !workers.is_empty() {
        return Err(CliError::Validation(format!(
            "Other inference workers found: {workers:?}. Stop them explicitly first."
        )));
    }

    // Only Qwen4 selects a default budget from the requested long context.
    if layout.model() == crate::layout::ModelProfile::Qwen4
        && let Some((host, worker)) = extended_memory(effective_opts.context_length)
        && (total_mem < u64::from(host) * (1u64 << 30)
            || *effective_opts.native_memory_gib.get_or_insert(worker) < worker)
    {
        return Err(CliError::Validation(format!(
            "Qwen4 {} context requires {host} GiB host memory and {worker} GiB worker memory",
            effective_opts.context_length
        )));
    }
    if effective_opts.native_memory_gib.is_none()
        && layout.model() == crate::layout::ModelProfile::Qwen4
        && let Some(profile_native_gib) = hw_profile
            .find("native_memory_gib")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .and_then(|g| u32::try_from(g).ok())
    {
        effective_opts.native_memory_gib = Some(profile_native_gib);
    }
    if layout.model() == crate::layout::ModelProfile::Qwen4
        && effective_opts.context_length > 65536
        && (total_mem < 48 * (1u64 << 30)
            || effective_opts.native_memory_gib.is_none_or(|g| g < 36))
    {
        return Err(CliError::Validation(
            "Qwen4 131072 context requires 48 GiB host memory and 36 GiB worker memory".to_owned(),
        ));
    }
    if effective_opts.q8_tile64_cache.is_none()
        && layout.model() == crate::layout::ModelProfile::Qwen4
    {
        let profile_tile64 = hw_profile
            .find("q8_tile64_cache")
            .ok()
            .flatten()
            .and_then(|v| v.boolean().ok());
        if profile_tile64 == Some(false) || effective_opts.native_memory_gib.is_some_and(|g| g < 36)
        {
            effective_opts.q8_tile64_cache = Some(false);
        }
    }
    let opts = &effective_opts;

    let perf_env = resolve_perf_env_with(opts, layout.model(), |k| std::env::var_os(k))?;

    // Verify source/build/package provenance and exact launch targets before touching weights.
    let targets = verify_build(layout)?;

    // The server reads and checks state/api-key itself, so the key never enters its environment.
    let mut env = isolated_environment(&tokspur_base)?;
    apply_perf_env(&perf_env, &mut env);

    let target_obj = adoption
        .find("target")
        .ok()
        .flatten()
        .ok_or_else(|| CliError::Validation("adoption.json missing target".to_owned()))?;
    let target_dir = PathBuf::from(
        target_obj
            .find("directory")
            .ok()
            .flatten()
            .and_then(|v| v.string().ok())
            .and_then(|b| std::str::from_utf8(b).ok())
            .unwrap_or(""),
    );
    let target_assets = target_obj
        .find("assets")
        .ok()
        .flatten()
        .and_then(|a| a.array().ok())
        .ok_or_else(|| CliError::Validation("adoption.json missing target assets".to_owned()))?;
    let mut shards: Vec<String> = Vec::with_capacity(target_assets.len());
    let mut adopted_pack: Option<PathBuf> = None;
    for asset in target_assets {
        let p = asset
            .find("path")
            .ok()
            .flatten()
            .and_then(|v| v.string().ok())
            .and_then(|b| std::str::from_utf8(b).ok())
            .ok_or_else(|| CliError::Validation("adopted target asset missing path".to_owned()))?;
        if crate::state::optional_asset_role(asset)? == Some("derived_pack") {
            if adopted_pack.is_some() {
                return Err(CliError::Validation(
                    "multiple derived packs in adopted target assets".to_owned(),
                ));
            }
            adopted_pack = Some(PathBuf::from(p));
        } else {
            shards.push(p.to_owned());
        }
    }
    let mut effective_opts;
    let opts = if layout.model() == crate::layout::ModelProfile::Qwen4
        && opts.raw_gguf
        && !opts.raw_gguf_explicit
        && adopted_pack.is_some()
    {
        effective_opts = opts.clone();
        effective_opts.raw_gguf = false;
        effective_opts.pack_v3 = true;
        if effective_opts.derived_pack_trust_mode == "full" {
            effective_opts.derived_pack_trust_mode = "local-seal".to_owned();
        }
        &effective_opts
    } else {
        opts
    };

    if adopted_pack.is_some() && opts.raw_gguf {
        return Err(CliError::Validation(
            "--raw-gguf is unavailable for pack-only adopted weights (no raw GPU GGUF shards)"
                .to_owned(),
        ));
    }

    let (tokenizer, template) = resolve_tokenizer_and_template(&target_dir, &state, &configured);

    let require_v3 = opts.pack_v3
        || (layout.model() == crate::layout::ModelProfile::FlashNext
            && opts.context_length == 1_048_576);
    let pack_file = match opts.derived_pack.as_ref() {
        Some(custom) if custom.is_absolute() => custom.clone(),
        Some(custom) => std::env::current_dir()
            .map_err(|source| CliError::Io {
                context: "cannot resolve relative derived pack path".to_owned(),
                source,
            })?
            .join(custom),
        None => adopted_pack
            .unwrap_or_else(|| resolve_derived_pack_path(&tokspur_base, require_v3, true)),
    };
    if require_v3
        && !opts.raw_gguf
        && pack_file
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("pack-v2"))
    {
        return Err(CliError::Validation(
            "Flash-Next at 1048576 tokens requires Planar Pack v3".to_owned(),
        ));
    }
    if !opts.raw_gguf && !pack_file.is_file() {
        return Err(CliError::Validation(format!(
            "Lossless derived weight pack not found at {}; run pack construction or pass --raw-gguf to allow raw GGUF fallback",
            pack_file.display()
        )));
    }
    let derived_pack_flags = build_derived_pack_flags(opts, &pack_file);

    let speculative_path: PathBuf;
    let speculative_asset = if opts.drafter == "off" {
        if layout.model() == crate::layout::ModelProfile::Qwen4 {
            SpeculativeAsset::Qwen4Off
        } else {
            SpeculativeAsset::Off
        }
    } else if opts.drafter == "dflash2" {
        let cli_prefix = model_cli_prefix(layout.model());
        let raw_dflash2 = opts.dflash2_dir.as_deref().ok_or_else(|| {
            CliError::Validation(format!(
                "--drafter dflash2 requires --dflash2-dir (or run '{cli_prefix} pull --dflash2')"
            ))
        })?;
        speculative_path = fs::canonicalize(raw_dflash2).map_err(|source| CliError::Io {
            context: format!(
                "DFlash2 checkpoint directory not found: {}",
                raw_dflash2.display()
            ),
            source,
        })?;
        if !speculative_path.is_dir() {
            return Err(CliError::Validation(format!(
                "DFlash2 checkpoint directory not found: {}",
                speculative_path.display()
            )));
        }
        // The native drafter hashes only config.json, so the weights are pinned here: the worker is given a directory only if the checked adoption records it.
        if !adoption_records_dflash2_dir(&adoption, &speculative_path) {
            return Err(CliError::Validation(format!(
                "DFlash2 checkpoint directory is not the verified adoption; re-run '{cli_prefix} adopt' with --dflash2-dir"
            )));
        }
        if layout.model() == crate::layout::ModelProfile::Qwen4 {
            SpeculativeAsset::Qwen4DFlash2(&speculative_path)
        } else {
            SpeculativeAsset::DFlash2Dir(&speculative_path)
        }
    } else {
        let missing_mtp_hint = || {
            if layout.model() == crate::layout::ModelProfile::Qwen4 {
                CliError::Validation(
                    "Adopted draft assets do not contain a verified MTP sidecar. Run 'tokspur --model qwen4 pull --mtp'."
                        .to_owned(),
                )
            } else {
                CliError::Validation("adoption.json missing draft assets".to_owned())
            }
        };
        let draft_assets = adoption
            .find("draft")
            .ok()
            .flatten()
            .and_then(|d| d.find("assets").ok().flatten())
            .and_then(|a| a.array().ok())
            .ok_or_else(missing_mtp_hint)?;
        speculative_path = adopted_mtp_path(draft_assets).ok_or_else(|| {
            CliError::Validation(
                "Adopted draft assets do not contain a verified MTP sidecar. Run pull --mtp with the selected model."
                    .to_owned(),
            )
        })?;
        if !speculative_path.is_file() {
            return Err(CliError::Validation(format!(
                "Adopted MTP sidecar file not found: {}",
                speculative_path.display()
            )));
        }
        if layout.model() == crate::layout::ModelProfile::Qwen4 {
            SpeculativeAsset::Qwen4Mtp(&speculative_path)
        } else {
            SpeculativeAsset::MtpSidecar(&speculative_path)
        }
    };

    let model_alias = configured
        .find("model")
        .ok()
        .flatten()
        .and_then(|v| v.string().ok())
        .and_then(|b| std::str::from_utf8(b).ok())
        .unwrap_or("tokspur");

    let mut carrier_flags = build_carrier_flags(opts, speculative_asset, &state)?;
    if opts.live_forks {
        carrier_flags.extend(["--live-forks".to_owned(), "qualify".to_owned()]);
    }

    // Declare SignalGuard before SupervisorGuard so the handlers remain active throughout the child-group drain.
    let _signal_guard = SignalGuard::install()?;
    if stop_requested() {
        return Ok(0);
    }

    let mut cmd = Command::new(&targets.server_bin);
    cmd.stdin(Stdio::piped())
        .env_clear()
        .envs(&env)
        .process_group(0)
        .arg("--worker")
        .arg(&targets.worker_bin)
        .arg("--policy")
        .arg(&targets.policy)
        .arg("--library")
        .arg(&targets.metallib)
        .arg("--tokenizer")
        .arg(&tokenizer)
        .arg("--template")
        .arg(&template)
        .arg("--state-dir")
        .arg(&state)
        .arg("--model-alias")
        .arg(model_alias)
        .arg("--port")
        .arg(port.to_string())
        .arg("--owner-lifetime-stdin")
        .arg("on")
        .arg("--request-timeout-seconds")
        .arg(opts.request_timeout_seconds.to_string())
        .arg("--allow-full-model")
        .arg("true")
        .args(&derived_pack_flags)
        .args(&carrier_flags)
        .args(&shards);

    let child = cmd.spawn().map_err(|source| CliError::Io {
        context: "failed to spawn tokspur-server".to_owned(),
        source,
    })?;
    let child_pid = child.id();

    let process_receipt = state.join("process.json");
    let mut supervisor = SupervisorGuard::new(child, process_receipt, opts.timeouts);

    // SupervisorGuard owns the child before process.json is written, so a failed receipt write still drains the child group with stop handlers active.
    let supervisor_pid = std::process::id();
    let mut receipt_fields = vec![
        ("pid", Json::integer(u64::from(child_pid))),
        ("supervisor", Json::integer(u64::from(supervisor_pid))),
        ("model", Json::from(layout.model().cli_name())),
        ("port", Json::integer(u64::from(port))),
        ("drafter", Json::from(opts.drafter.as_str())),
    ];
    if let Ok(Some(child_bsd)) = process_bsd_identity(child_pid as i32) {
        receipt_fields.push(("start_tvsec", Json::integer(child_bsd.start_tvsec)));
        receipt_fields.push(("start_tvusec", Json::integer(child_bsd.start_tvusec)));
    }
    if let Ok(Some(sup_bsd)) = process_bsd_identity(supervisor_pid as i32) {
        receipt_fields.push(("supervisor_start_tvsec", Json::integer(sup_bsd.start_tvsec)));
        receipt_fields.push((
            "supervisor_start_tvusec",
            Json::integer(sup_bsd.start_tvusec),
        ));
    }
    write_private_json(
        &tokspur_base,
        Path::new("state/process.json"),
        &Json::new_object(receipt_fields),
    )?;

    let mut natural_exit: Option<ExitStatus> = None;
    while !stop_requested() {
        supervisor.refresh_descendants();
        if let Some(status) = supervisor.child.try_wait().map_err(|source| CliError::Io {
            context: "failed polling tokspur-server child".to_owned(),
            source,
        })? {
            natural_exit = Some(status);
            break;
        }
        pause(200);
    }

    let final_status = supervisor.finish(natural_exit)?;
    if stop_requested() {
        Ok(0)
    } else {
        Ok(exit_status_code(final_status))
    }
}

fn checkpoint_flags(
    opts: &ServeOptions,
    state_dir: &Path,
    flags: &mut Vec<String>,
) -> Result<(), CliError> {
    let effective_checkpoint_cap = opts.checkpoint_cap_gib.unwrap_or(0.0);
    if effective_checkpoint_cap > 0.0 {
        let resolved_ckpt_dir = resolve_checkpoint_dir(opts.checkpoint_dir.as_deref(), state_dir)?;
        if opts.checkpoint_dir.is_some() {
            crate::layout::ensure_no_symlink_components(
                &resolved_ckpt_dir,
                "checkpoint directory",
            )?;
        }
        let ckpt_dir_str = resolved_ckpt_dir.to_str().ok_or_else(|| {
            CliError::Validation("checkpoint directory path is not valid UTF-8".to_owned())
        })?;
        flags.extend([
            "--checkpoint-ssd".to_owned(),
            "on".to_owned(),
            "--checkpoint-cap-gib".to_owned(),
            effective_checkpoint_cap.to_string(),
            "--checkpoint-floor-gib".to_owned(),
            opts.checkpoint_floor_gib
                .unwrap_or(DEFAULT_CHECKPOINT_FLOOR_GIB)
                .to_string(),
            "--checkpoint-dir".to_owned(),
            ckpt_dir_str.to_owned(),
            "--checkpoint-policy".to_owned(),
            opts.checkpoint_policy
                .clone()
                .unwrap_or_else(|| DEFAULT_CHECKPOINT_POLICY.to_owned()),
        ]);
    }
    Ok(())
}

fn extended_memory(context: u32) -> Option<(u32, u32)> {
    match context {
        262_144 => Some((64, 48)),
        524_288 => Some((96, 56)),
        1_048_576 => Some((128, 72)),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod live_forks_tests {
    use super::*;

    #[test]
    fn live_forks_require_explicit_private_qualification_and_compatible_agents() {
        for flag in ["--live-forks=on", "--private-qualify-live-forks=on"] {
            assert!(crate::parse_args_with_metal4(["serve", flag], true).is_err());
        }
        for model in ["flash-next", "qwen4"] {
            let parsed = crate::parse_args_with_metal4(
                [
                    "--model",
                    model,
                    "serve",
                    "--speed-preset",
                    "--drafter",
                    "dflash2",
                    "--dflash2-dir",
                    "/tmp/dflash2",
                    "--agents",
                    "4",
                    "--live-forks",
                    "--private-qualify-live-forks",
                ],
                true,
            )
            .unwrap();
            let crate::Command::Serve(opts) = parsed.command else {
                panic!("expected Serve");
            };
            let resolve =
                |options: &ServeOptions| resolve_perf_env_with(options, parsed.model, |_| None);
            assert!(opts.live_forks && opts.qualify_live_forks);
            let mut ordinary = opts.clone();
            ordinary.live_forks = false;
            ordinary.qualify_live_forks = false;
            assert!(resolve(&ordinary).is_ok());
            let lanes = |options: &ServeOptions, value: &str| {
                resolve_perf_env_with(options, parsed.model, |k| {
                    (k == PRIVATE_LANES).then(|| OsString::from(value))
                })
            };
            let mut env = BTreeMap::from([(PRIVATE_LANES.to_owned(), "1".to_owned())]);
            apply_perf_env(&lanes(&ordinary, "1").unwrap(), &mut env);
            assert!(!env.contains_key(PRIVATE_LANES));
            ordinary.qualify_live_forks = true;
            assert!(
                resolve(&ordinary)
                    .unwrap_err()
                    .to_string()
                    .contains("requires --live-forks")
            );
            let mut live_only = opts.clone();
            live_only.qualify_live_forks = false;
            assert!(
                resolve(&live_only)
                    .unwrap_err()
                    .to_string()
                    .contains("unqualified")
            );

            if option_env!("TOKSPUR_PRIVATE_LIVE_FORKS_BUILD") != Some("1") {
                assert!(
                    resolve(&opts)
                        .unwrap_err()
                        .to_string()
                        .contains("unqualified")
                );
                continue;
            }
            let mut pool = opts.clone();
            pool.context_length = 32_768;
            assert!(!resolve(&pool).unwrap().live_lanes);
            apply_perf_env(&lanes(&pool, "1").unwrap(), &mut env);
            assert_eq!(env[PRIVATE_LANES], "1");
            assert!(lanes(&pool, "0").is_err());
            pool.agents = Some(8);
            assert!(lanes(&pool, "1").is_err());
            pool.agents = Some(4);
            pool.context_length = 65_536;
            assert!(lanes(&pool, "1").is_err());

            for agents in [4, 8] {
                let mut config = opts.clone();
                config.agents = Some(agents);
                let perf = resolve(&config).unwrap();
                assert_eq!(
                    (perf.agents, perf.kv_mode, perf.agent_batch),
                    (agents, "share", "off")
                );
            }
            let mut solo = opts.clone();
            solo.agents = Some(1);
            assert!(resolve(&solo).is_err());
            let mut no_preset = opts.clone();
            no_preset.speed_preset = false;
            assert!(resolve(&no_preset).is_err());
            let mut measured = opts.clone();
            measured.verify_cost_profile = Some(PathBuf::from("/tmp/profile"));
            assert!(resolve(&measured).is_err());
            let mut no_sharing = opts.clone();
            no_sharing.kv_mode = Some("off".to_owned());
            assert!(resolve(&no_sharing).is_err());
            for batch in ["on", "lookup"] {
                let mut batched = opts.clone();
                batched.agent_batch = Some(batch.to_owned());
                assert!(resolve(&batched).is_err());
                assert!(
                    resolve_perf_env_with(&opts, parsed.model, |key| {
                        (key == "TOKSPUR_AGENT_BATCH").then(|| OsString::from(batch))
                    })
                    .is_err()
                );
            }
        }
    }
}
