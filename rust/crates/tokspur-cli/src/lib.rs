//! Standalone Rust CLI library (`tokspur-cli`) implementing `pull`, `doctor`, `adopt`, `configure`, `plan`, `verify-build`, `serve`, and `pack {plan,build}`.

#![forbid(unsafe_code)]

pub mod error;
pub mod layout;
pub mod mcp;
mod model_config;
pub mod ops;
mod pack_command;
pub mod pull;
pub mod review;
pub mod serve;
pub mod state;
mod text_assets;
pub mod verify;

use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};

use tokspur_gguf::ModelFiles;
use tokspur_json::Json;
use tokspur_pack::{
    DEFAULT_CHUNK_BYTES, DEFAULT_RESERVE_BYTES, build_derived_pack_with_progress, plan_static_pack,
};
use tokspur_sys::net::port_available;

use crate::error::CliError;
use crate::layout::RuntimeLayout;
use crate::pull::{PullOptions, pull_weights};
use crate::review::{ReviewOptions, run_review};
use crate::serve::{DrainTimeouts, ServeOptions, serve_foreground};
use crate::state::{
    StateLock, adopt_weights_with_dflash2, check_adopted_weights, configure_runtime,
    format_pretty_sorted_json, inference_processes, private_dir, read_json_file,
};
use crate::verify::verify_build;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Host RAM `--speed-preset` gives parked lanes when the shared prefix cache is on and SSD
/// checkpoints are off: about 120K tokens of parked conversation at ~33 KB per token.
const SPEED_PRESET_PARKED_LANES_MIB: u32 = 4096;

/// Help topic for `--help` and `-h` requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelpTopic {
    General,
    Pull,
    Doctor,
    Status,
    Stop,
    Key,
    CheckModelConfig,
    Adopt,
    Configure,
    Plan,
    VerifyBuild,
    Serve,
    ServeQwen4,
    Review,
    Mcp,
    Pack,
    PackPlan,
    PackBuild,
}

/// Lossless derived pack format selected for planning or construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    V2,
    V3,
}

impl PackFormat {
    fn parse(value: &str) -> Result<Self, CliError> {
        match value {
            "v2" => Ok(Self::V2),
            "v3" => Ok(Self::V3),
            _ => Err(CliError::Usage("--format requires v2 or v3".to_owned())),
        }
    }

    const fn default_chunk_mib(self) -> u64 {
        match self {
            Self::V2 => DEFAULT_CHUNK_BYTES / (1 << 20),
            Self::V3 => 16,
        }
    }

    const fn filename(self) -> &'static str {
        match self {
            Self::V2 => "tokspur-pack-v2.asa.gguf",
            Self::V3 => "tokspur-pack-v3.asa.gguf",
        }
    }
}

/// Parsed CLI subcommand.
#[derive(Clone, PartialEq)]
pub enum Command {
    PrintVersion,
    PrintHelp(HelpTopic),
    Pull(PullOptions),
    Doctor,
    Status {
        json: bool,
        all_models: bool,
    },
    Stop {
        timeout_seconds: u64,
        all_models: bool,
    },
    Key,
    CheckModelConfig(PathBuf),
    Adopt {
        target: Option<PathBuf>,
        draft: Option<PathBuf>,
        dflash2_dir: Option<PathBuf>,
        check_only: bool,
    },
    Configure {
        port: Option<u32>,
    },
    Plan,
    VerifyBuild,
    Serve(Box<ServeOptions>),
    Review(Box<ReviewOptions>),
    Mcp(crate::mcp::McpOptions),
    PackPlan {
        format: PackFormat,
        target_dir: Option<PathBuf>,
        chunk_mib: Option<u64>,
        reserve_gb: f64,
        json: bool,
        check: bool,
    },
    PackBuild {
        format: PackFormat,
        output: Option<PathBuf>,
        reserve_gb: f64,
        chunk_mib: u64,
    },
}

impl fmt::Debug for Command {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrintVersion => formatter.write_str("PrintVersion"),
            Self::PrintHelp(topic) => formatter.debug_tuple("PrintHelp").field(topic).finish(),
            Self::Pull(opts) => formatter.debug_tuple("Pull").field(opts).finish(),
            Self::Doctor => formatter.write_str("Doctor"),
            Self::Status { json, all_models } => formatter
                .debug_struct("Status")
                .field("json", json)
                .field("all_models", all_models)
                .finish(),
            Self::Stop {
                timeout_seconds,
                all_models,
            } => formatter
                .debug_struct("Stop")
                .field("timeout_seconds", timeout_seconds)
                .field("all_models", all_models)
                .finish(),
            Self::Key => formatter.write_str("Key"),
            Self::CheckModelConfig(_) => formatter.write_str("CheckModelConfig([redacted])"),
            Self::Adopt {
                target,
                draft,
                dflash2_dir,
                check_only,
            } => formatter
                .debug_struct("Adopt")
                .field("target", &target.as_ref().map(|_| "[redacted]"))
                .field("draft", &draft.as_ref().map(|_| "[redacted]"))
                .field("dflash2_dir", &dflash2_dir.as_ref().map(|_| "[redacted]"))
                .field("check_only", check_only)
                .finish(),
            Self::Configure { port } => formatter
                .debug_struct("Configure")
                .field("port", port)
                .finish(),
            Self::Plan => formatter.write_str("Plan"),
            Self::VerifyBuild => formatter.write_str("VerifyBuild"),
            Self::Serve(opts) => formatter.debug_tuple("Serve").field(opts).finish(),
            Self::Review(opts) => formatter.debug_tuple("Review").field(opts).finish(),
            Self::Mcp(opts) => formatter.debug_tuple("Mcp").field(opts).finish(),
            Self::PackPlan {
                format,
                target_dir,
                chunk_mib,
                reserve_gb,
                json,
                check,
            } => formatter
                .debug_struct("PackPlan")
                .field("format", format)
                .field("target_dir", &target_dir.as_ref().map(|_| "[redacted]"))
                .field("chunk_mib", chunk_mib)
                .field("reserve_gb", reserve_gb)
                .field("json", json)
                .field("check", check)
                .finish(),
            Self::PackBuild {
                format,
                output,
                reserve_gb,
                chunk_mib,
            } => formatter
                .debug_struct("PackBuild")
                .field("format", format)
                .field("output", &output.as_ref().map(|_| "[redacted]"))
                .field("reserve_gb", reserve_gb)
                .field("chunk_mib", chunk_mib)
                .finish(),
        }
    }
}

/// Host memory, layout manifest and state-root context for default model selection when `--model` is omitted.
#[derive(Clone, PartialEq, Eq)]
pub struct HostModelContext {
    pub host_memsize_bytes: u64,
    pub ram_override_explicit: bool,
    pub host_metal4: bool,
    pub env_state_root: Option<PathBuf>,
    pub layout_state_root: Option<PathBuf>,
    pub has_flash_next_manifest: bool,
    pub has_qwen4_manifest: bool,
}

impl fmt::Debug for HostModelContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostModelContext")
            .field("host_memsize_bytes", &self.host_memsize_bytes)
            .field("ram_override_explicit", &self.ram_override_explicit)
            .field("host_metal4", &self.host_metal4)
            .field(
                "env_state_root",
                &self.env_state_root.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "layout_state_root",
                &self.layout_state_root.as_ref().map(|_| "[redacted]"),
            )
            .field("has_flash_next_manifest", &self.has_flash_next_manifest)
            .field("has_qwen4_manifest", &self.has_qwen4_manifest)
            .finish()
    }
}

impl HostModelContext {
    /// Probes effective host unified memory, Metal 4 NAX capability, `TOKSPUR_STATE_ROOT` and layout manifests.
    pub fn from_env() -> Result<Self, CliError> {
        let (host_memsize_bytes, ram_override_explicit) =
            tokspur_sys::host::effective_host_memsize().map_err(|source| CliError::Io {
                context: "cannot query hw.memsize".to_owned(),
                source,
            })?;
        let host_metal4 = tokspur_sys::host::host_supports_metal4();
        let env_state_root = std::env::var_os("TOKSPUR_STATE_ROOT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let (layout_state_root, has_flash_next_manifest, has_qwen4_manifest) =
            layout::probe_layout_manifests_and_default_state_root();
        Ok(Self {
            host_memsize_bytes,
            ram_override_explicit,
            host_metal4,
            env_state_root,
            layout_state_root,
            has_flash_next_manifest,
            has_qwen4_manifest,
        })
    }
}

/// Returns `true` if `<root>/<profile.state_dir_name()>` contains `adoption.json`, `configured.json`, `state/api-key`, or `state/server.json`.
#[must_use]
pub fn has_model_state(root: &Path, profile: layout::ModelProfile) -> bool {
    if layout::validate_clean_absolute_path(root, "state root").is_err()
        || layout::ensure_no_symlink_components(root, "state root").is_err()
    {
        return false;
    }
    let base = root.join(profile.state_dir_name());
    [
        "adoption.json",
        "configured.json",
        "state/api-key",
        "state/server.json",
    ]
    .iter()
    .any(|rel| {
        let candidate = base.join(rel);
        layout::ensure_no_symlink_components(&candidate, "model state").is_ok()
            && std::fs::symlink_metadata(&candidate).is_ok_and(|meta| meta.file_type().is_file())
    })
}

fn resolve_default_model_for_host(
    explicit_state_root: Option<&Path>,
    ctx: &HostModelContext,
) -> layout::ModelProfile {
    const GIB: u64 = 1 << 30;
    let effective_state_root = explicit_state_root
        .or(ctx.env_state_root.as_deref())
        .or(ctx.layout_state_root.as_deref());
    if let Some(root) = effective_state_root {
        let has_flash = has_model_state(root, layout::ModelProfile::FlashNext);
        let has_qwen4 = has_model_state(root, layout::ModelProfile::Qwen4);
        if has_flash && !has_qwen4 {
            return layout::ModelProfile::FlashNext;
        }
        if has_qwen4 && !has_flash {
            return layout::ModelProfile::Qwen4;
        }
    }
    if !ctx.ram_override_explicit {
        if ctx.has_flash_next_manifest && !ctx.has_qwen4_manifest {
            return layout::ModelProfile::FlashNext;
        }
        if ctx.has_qwen4_manifest && !ctx.has_flash_next_manifest {
            return layout::ModelProfile::Qwen4;
        }
    }
    if ctx.host_memsize_bytes >= 128 * GIB {
        layout::ModelProfile::FlashNext
    } else {
        layout::ModelProfile::Qwen4
    }
}

/// Parsed CLI invocation including optional `--state-root`.
#[derive(Clone, PartialEq)]
pub struct CliArgs {
    pub model: layout::ModelProfile,
    pub state_root: Option<PathBuf>,
    pub command: Command,
}

impl fmt::Debug for CliArgs {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CliArgs")
            .field("model", &self.model)
            .field(
                "state_root",
                &self.state_root.as_ref().map(|_| "[redacted]"),
            )
            .field("command", &self.command)
            .finish()
    }
}

const HELP_TEXT: &str = "\
usage: tokspur [--version] [--model flash-next|qwen4] [--state-root <abs-path>] <command> [options]

commands:
  pull              Download and verify pinned weights; configures local state
  serve             Foreground API; refuses other inference workers
  review            Run or resume a clause-by-clause contract review (--evidence-ledger opt-in)
  mcp               Local zero-egress stdio Model Context Protocol (MCP) server
  status            Show whether local model servers are running or stopped
  stop              Cooperatively stop a running local server and drain its worker
  key               Print the local bearer API key for the selected model
  doctor            Read-only readiness summary; never loads a model
  check-model-config  Compare a local config.json with the native text model profiles
  adopt             Verify existing weights in place without copying them
  configure         Write isolated settings; never starts inference
  plan              Show the selected native policy
  verify-build      Verify built or staged executables, metallib and provenance
  pack plan         Plan the selected lossless pack layout and check 50 GiB reserve
  pack build        Stream and seal a lossless pack with byte-exact inverse proof

packaged install commands (via ~/.local/bin/tokspur):
  update            Update to the latest signed release (--check, --off, --on, --count-off, --count-on)
  uninstall         Remove installed tokspur binaries (keeps weights unless --purge-data)
";

const PULL_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] pull [<dir>] [--dir <dir>] [--mtp] [--dflash2] [--dflash2-variant <name>] [--dflash2-dir <dir>] [--port <port>] [--allow-unsupported-host] [--skip-disk-check]

Download and verify pinned weights from Hugging Face over HTTPS without sending tokens, then configure local state.

options:
  --dir <dir>                 Custom target and MTP weight destination directory
  --mtp                       Also download the optional Qwen4 MTP head
  --dflash2                   Also download the pinned DFlash2 speculative drafter checkpoint
  --all                       Download all pinned target and drafter weights
  --dflash2-variant <name>    Download a pinned DFlash2 drafter variant in place of the default one, into its own directory (implies --dflash2; for example japanese with --model qwen4)
  --dflash2-dir <dir>         Custom DFlash2 checkpoint destination directory (implies --dflash2)
  --port <port>               Unprivileged local TCP port to record in configured.json (1024..65535)
  --allow-unsupported-host    Download and stage weights even if this Mac has less RAM than required to serve
  --skip-disk-check           Download even if the destination volume reports too little free space
  -h, --help                  Show this help message and exit
";

const STATUS_HELP_TEXT: &str = "\
usage: tokspur [--model flash-next|qwen4] [--state-root <abs-path>] status [--json] [-h | --help]

Show whether local model servers are running or stopped. Without --model, inspects both Flash-Next and Qwen4.

options:
  --json       Emit structured JSON status output
  -h, --help   Show this help message and exit
";

const STOP_HELP_TEXT: &str = "\
usage: tokspur [--model flash-next|qwen4] [--state-root <abs-path>] stop [--timeout-seconds <1..300>] [-h | --help]

Cooperatively stop a running local server (SIGTERM) and wait for clean worker drain. Without --model, stops any active Flash-Next or Qwen4 server under the state root.

options:
  --timeout-seconds <1..300>  Maximum seconds to wait for clean drain (default: 60)
  -h, --help                  Show this help message and exit
";

const KEY_HELP_TEXT: &str = "\
usage: tokspur [--model flash-next|qwen4] [--state-root <abs-path>] key [-h | --help]

Print the local bearer API key for the selected model (for example: tokspur --model qwen4 key | pbcopy).
";

const DOCTOR_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] doctor [-h | --help]

Read-only readiness summary; never loads a model.
";

const ADOPT_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] adopt [<dir> | --target <dir> [--draft <dir>] [--dflash2-dir <dir>] | --check-only]

options:
  --target <dir>      Existing target GGUF directory to verify in place
  --draft <dir>       Existing MTP draft sidecar directory to verify in place (defaults to --target)
  --dflash2-dir <dir> Optional DFlash2 checkpoint directory to verify in place
  --check-only        Verify existing adopted weights without rehashing
  -h, --help          Show this help message and exit
";

const CONFIGURE_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] configure [--port <port>]

options:
  --port <port>     Unprivileged local TCP port (1024..65535)
  -h, --help        Show this help message and exit
";

const PLAN_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] plan [-h | --help]

Show the selected native hardware and policy profile.
";

const VERIFY_BUILD_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] verify-build [-h | --help]

Verify build-manifest.json or staged package provenance and launch artefacts.
";

const REVIEW_HELP_TEXT: &str = "\
usage: tokspur [--model flash-next|qwen4] [--state-root <abs-path>] review (--session <dir> (--clauses <file> | --document <file>) | --resume <dir> [--clauses <file> | --document <file>]) [options]

Run or resume a clause-by-clause contract review against a running local tokspur server.
Stock detailed-note mode is the default. Pass --evidence-ledger when starting a new review
to load each clause in the client, request up to six compact findings with canonical
evidence IDs, validate language and factual grounding, and render verbatim citations.

options:
  --session <dir>             New private directory to create or populate with review state
  --resume <dir>              Resume an existing review session in its persisted mode
  --clauses <file>            JSON array of {id, title, text} clauses (on --resume, reconciles revisions)
  --document <file>           Agreement file (.md, .markdown, .txt, .text, .docx or .pdf) to segment into clauses
  --corpus <path>             Reference file or directory for search_corpus and lookup_reference
                              On --resume, update an existing corpus and recheck affected ledger notes
  --rubric <file>             Domain review rubric JSON policy (role, introduction, required_checks, acronyms, guards)
  --verify-claims[=auto|audit]  Check findings after drafting (auto tries inline, audit skips repairs)\n  --evidence-ledger           Explicit opt-in to compact evidence-ledger review at session start
  --no-evidence-ledger        Explicitly select stock review mode at session start
  --legacy-history <file>     Import an archived stock chat-completion request JSON into --session
  --export-docx <file>        Write reviewed agreement with margin comments to <file.docx>
  --docx-track-changes        Emit tracked-change redlines alongside margin comments (requires --export-docx)
  --language <mode>           Review output language: japanese, bilingual or english (default: auto)
  --port <port>               Local server TCP port override (1024..65535)
  --api-key-file <file>       Read bearer API key from <file> instead of state/api-key
  --seed <u64>                Optional deterministic sampling seed
  --temperature <0..2>        Sampling temperature (default: 1.0)
  --top-p <0..1>              Nucleus sampling top-p (default: 0.95)
  --top-k <u32>               Top-k sampling limit (default: 20)
  --thinking-budget <u32>     Thinking token budget per turn (default: 2048)
  --thinking-schedule <mode>  Per-turn thinking budget schedule: fixed or adaptive (default: fixed)
  --reasoning-effort <level>  Reasoning effort: low, medium or high (default: medium)
  --max-tokens <u32>          Maximum completion tokens per turn (default: 4096)
  --max-rejections <1..16>    Consecutive rejected turns before pausing for resume (default: 4)
  --warmup-request <file>     Optional warmup request JSON sent before timing starts
  --warmup-count <0..4>       Number of warmup requests to run on a new session (default: 0)
  --no-stream                 Use buffered JSON responses instead of SSE streaming
  -h, --help                  Show this help message and exit
";

const MCP_HELP_TEXT: &str = "\
usage: tokspur [--model flash-next|qwen4] [--state-root <abs-path>] mcp [--port <port>] [--api-key-file <path>] [-h | --help]

Run a local zero-egress JSON-RPC 2.0 stdio Model Context Protocol (MCP) server.

options:
  --port <port>          Local server TCP port override (1024..65535)
  --api-key-file <path>  Read bearer API key from <path> instead of state/api-key
  -h, --help             Show this help message and exit
";

const SERVE_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] serve [dir] [options]

options:
  --model-dir <dir>                           Verify and serve weights directly from <dir>
  --port <port>                               Unprivileged local TCP port (1024..65535)
  --raw-gguf                                  Explicit opt-in to raw GGUF instead of derived pack
  --pack-v3                                   Require planar derived pack v3 (the default when installed; v2 is the fallback)
  --derived-pack <file>                       Explicit derived pack GGUF file path
  --gdn-prefill-only                          Retired GDN prefill experiment
  --derived-pack-trust-mode {full,local-seal} Derived pack verification at start (default: full). full reads and checks
                                              the whole pack. local-seal skips that when the seal beside the pack records
                                              this exact file (inode, size and times): the file passed full verification
                                              and is unchanged since. The seal also records which source files the pack
                                              was compared with and is accepted only by a start that has no source beyond
                                              those; otherwise that start does the full verification and widens the seal.
                                              Any change to the pack file costs one full verification. No protection
                                              against a process running as the same user, which can rewrite both files
  --output-packet {8,64}                      Speculative output packet size (default: 8)
  --first-output-packet <1..64>               Opt-in initial speculative output packet cap before steady-state packets
  --prefill-dense {f32-staged,nax,f32,f16}    Dense Q8 prefill kernel mode (default: f32-staged)
  --prefill-grouped {f32,auto,serial,nax}     Grouped MoE prefill kernel mode (default: f32)
  --known-token-capacity {512,1024,2048}           Known-token IPC packet capacity (default: 2048)
  --context-length {8192,32768,65536,131072,262144,524288,1048576}  Prompt and generation limit (default: 65536)
  --native-memory-gib {96,104,116}  Flash-Next uses 96 GiB through 262144 tokens. Experimental 4x YaRN requires 104 for 524288 or 116 for 1048576.
  --native-verify-early-commit {0,2,4,8}      Verifier early command-buffer commit boundary (default: 2)
  --native-host-logit-views {off,on}          Opt-in native host logit views (default: off)
  --native-logit-topk {off,on}                Opt-in GPU two-stage logit top-k verification (default: off)
  --native-ple-async-gather {off,on}          Opt-in asynchronous 16-bucket PLE gather overlap (default: off)
  --ple-ram-resident, --no-ple-ram-resident   Opt-in clean read-only mmap PLE RAM residency (default: off)
  --native-ple-ram-resident {off,on}          Explicit native PLE RAM residency mode (default: off)
  --native-mtp-fast-round {off,on}            Opt-in GPU-resident MTP fast round and fused priming (default: off)
  --native-verify-hc-gdn-fused {off,on}       Opt-in fused HC+GDN multi-row verification (default: off)
  --native-dflash2-defer-context {off,on}     Deferred DFlash2 context mode (default: on for dflash2)
  --native-prepared-validation {off,on}     Opt-in scoped sampling scan reuse (default: off)
  --worker-burst-pacing {off,on}            Opt-in pacing between worker packets (default: off)
  --native-verify-cost-profile PATH         Qualified measured controller costs (default: absent)
  --native-dflash2-draft-policy {always,auto} Opt-in DFlash2 drafting decisions (default: always)
  --dflash2-verify-rows, --native-dflash2-verify-rows {all,auto,budget}
                                              Opt-in DFlash2 verify row budget (default: all; auto or budget without anchor gate)
  --dflash2-max-drafts <1..15>                Opt-in DFlash2 maximum drafted proposals per round
  --dflash2-vocab-slice <n>                   Opt-in DFlash2 draft vocabulary slice (0 or multiple of 32)
  --dflash2-vocab-gather <spec>               Opt-in DFlash2 gathered draft vocabulary (control32k, qwen4-32k, qwen4-98k, cjk48k, cjk64k, cjk80k, or ID ranges)
  --mtp-draft-slice, --no-mtp-draft-slice     Opt-in top-32K MTP draft vocabulary slice (default: off)
  --native-mtp-draft-slice {off,on}           Explicit native top-32K MTP draft vocabulary slice (default: off)
  --verify-nax, --no-verify-nax               Opt-in Metal 4 NAX batched speculative verification (default: off)
  --native-verify-nax {off,on}                Explicit native batched verification mode (default: off)
  --verify-nax-m8, --no-verify-nax-m8         Opt-in Metal 4 matmul2d(8,32,32) speculative verification (default: off)
  --native-verify-nax-m8 {off,on}             Explicit native matmul2d(8,32,32) verification mode (default: off)
  --native-verify-m8-splits <path>             Explicit M8 split policy (requires --verify-nax-m8)
  --request-timeout-seconds <1..86400>         Overall request deadline (default: 3600 seconds)
  --speed-preset                              Opt-in Pack v3, NAX, MTP3/DFlash2, first8/output64, parked lanes and executor speed preset
  --mtp-depth {2,3}                           Opt-in MTP speculative lookahead depth (default: 2)
  --drafter {off,mtp,dflash2}                 Drafter (default: mtp for Flash-Next, off for Qwen4)
  --dflash2-dir <dir>                         Opt-in DFlash2 safetensors checkpoint directory
  --dflash2-variant <name>                    Serve a pinned DFlash2 drafter variant downloaded with 'pull --dflash2-variant <name>' (default returns to the default drafter)
  --dflash2-precision {q8_0,bf16}             Opt-in DFlash2 dense projection precision (default: q8_0)
  --dflash2-tap-dtype {fp32,bf16}             Opt-in DFlash2 context tap staging dtype (default: fp32; bf16 with --speed-preset)
  --dflash2-proposal-schedule {stock,horizon} Opt-in DFlash2 lossless proposal schedule (default: stock; horizon with --speed-preset)
  --dflash2-ane {off,prime-only,full}         Opt-in DFlash2 Apple Neural Engine offload mode (default: off)
  --concurrent-dispatch, --no-concurrent-dispatch Metal concurrent compute dispatch (default: on)
  --q8-gemv-rg4 {off,on,wide}                 Retired Q8 GEMV experiment (default: off)
  --q8-three-msg {off,on,wide}                Retired multi-SG Q8 experiment (default: off)
  --prefill-multiseg, --no-prefill-multiseg   Retired multi-segment prefill (default: off)
  --prefill-swizzle, --no-prefill-swizzle     Swizzled QSA prefill projection (default: on)
  --qsa-prefill-fused, --no-qsa-prefill-fused Fused QSA prefill operator (default: on)
  --hc-consumer-fused, --no-hc-consumer-fused Fused HC consumer operator (default: on)
  --ple-overlap, --no-ple-overlap             Chunk-ahead PLE prefill overlap (default: on)
  --shared-prefix-cache, --no-shared-prefix-cache Host-RAM shared system-prefix cache (default: on)
  --parked-lanes-mib <mib>                    Host RAM for conversations parked on a switch (0..16384, default: 4096 when shared prefix cache is enabled)
  --mtp-lookup {off,bypass,hybrid}            MTP prompt-lookup mode (default: hybrid for mtp)
  --mtp-lookup-match <2..16>                  Opt-in MTP prompt-lookup match length
  --dflash2-lookup {off,bypass,hybrid}        DFlash2 prompt-lookup mode (default: hybrid for dflash2)
  --dflash2-lookup-match <2..16>              Opt-in DFlash2 prompt-lookup match length
  --tool-enum-validation {strict,executor}    OpenAI tool enum schema policy (default: strict)
  --tool-arg-validation {strict,executor}     OpenAI tool argument schema policy (default: strict)
  --private-prefix-trace                      Opt-in private prefix reuse trace telemetry
  --telemetry-stdout                          Opt-in structured JSONL telemetry on stdout
  --diagnostic-errors, --no-diagnostic-errors Emit diagnostic error details in HTTP/SSE responses (default: off)
  --repetition-guard, --no-repetition-guard   Stop repetitive generation (on by default with Qwen4 --speed-preset)
  --checkpoint-cap-gib, --checkpoint-ssd-budget-gib <gib> SSD checkpoint capacity budget in GiB (0.0..32.0, default: 0.0, opt in with 8.0)
  --checkpoint-dir, --checkpoint-ssd-dir <dir> Custom SSD checkpoint directory (default: .tokspur/state/checkpoints; needs a capacity above 0)
  --checkpoint-floor-gib, --checkpoint-ssd-floor-gib <gib> APFS free space floor in GiB (0.0..100.0, default: 20.0; needs a capacity above 0)
  --checkpoint-policy {recompute-cost,lru}    Eviction priority policy (default: recompute-cost; needs a capacity above 0)
  --overlap-prefill                           Enable 16-token overlap background prefill with boundary protection
  --agents {1,4,8}                            Cooperative multi-agent slots (4 or 8 defaults TOKSPUR_KV_MODE=share)
  --live-forks                               Share an in-progress prompt with up to three other chats (off by default)
                                             Requires --speed-preset --drafter dflash2 --agents 4 --context-length 32768
                                             Chat completions only, temperature 0, thinking off, no tools or custom stops
  --agent-batch {off,on,lookup}               Batched multi-agent decode (on or lookup requires 4 or 8 cooperative agents)
  --kv-mode {auto,off,verify,share}           Explicit KV sharing and transient verification mode
  --drain-timeouts-ms <ms,ms,ms,ms>           Graceful drain timeouts in milliseconds
  -h, --help                                  Show this help message and exit
";

const PACK_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] pack <plan|build> [options]

subcommands:
  plan              Plan the selected lossless pack layout and check 50 GiB reserve
  build             Stream and seal a lossless pack with byte-exact inverse proof
";

const PACK_PLAN_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] pack plan [--format v2|v3] [--target-dir <dir>] [--reserve-gb <gb>] [--chunk-mib <mib>] [--json] [--check]

options:
  --format <v2|v3>   Pack layout (default: v3); v3 plans use adopted shards and the MTP sidecar
  --target-dir <dir> Directory whose volume free space is checked against reserve
  --reserve-gb <gb>  Required free disk reserve in GiB (default: 50.0)
  --chunk-mib <mib>  V3 streaming chunk size in MiB (1..64, default: 16)
  --json             Emit structured JSON plan output
  --check            Exit non-zero if the disk or streaming RAM budget check fails
  -h, --help         Show this help message and exit
";

const PACK_BUILD_HELP_TEXT: &str = "\
usage: tokspur [--state-root <abs-path>] pack build [--format v2|v3] [--output <file>] [--reserve-gb <gb>] [--chunk-mib <mib>]

options:
  --format <v2|v3>   Pack layout (default: v3)
  --output <file>    Destination file (default: derived/tokspur-pack-<format>.asa.gguf); v3 requires a .gguf suffix
  --reserve-gb <gb>  Required free disk reserve in GiB (default: 50.0)
  --chunk-mib <mib>  Streaming copy chunk size in MiB (v2 default: 4; v3: 1..64, default: 16)
  -h, --help         Show this help message and exit
";

impl HelpTopic {
    const fn text(self) -> &'static str {
        match self {
            Self::General => HELP_TEXT,
            Self::Pull => PULL_HELP_TEXT,
            Self::Doctor => DOCTOR_HELP_TEXT,
            Self::Status => STATUS_HELP_TEXT,
            Self::Stop => STOP_HELP_TEXT,
            Self::Key => KEY_HELP_TEXT,
            Self::CheckModelConfig => {
                "usage: tokspur check-model-config <config.json>\n\nCompare the text architecture and dimensions offline before downloading weights. Exit 0 means the checked fields match; asset adoption is a separate check.\n"
            }
            Self::Adopt => ADOPT_HELP_TEXT,
            Self::Configure => CONFIGURE_HELP_TEXT,
            Self::Plan => PLAN_HELP_TEXT,
            Self::VerifyBuild => VERIFY_BUILD_HELP_TEXT,
            Self::Serve => SERVE_HELP_TEXT,
            Self::ServeQwen4 => {
                "usage: tokspur --model qwen4 serve [model-dir] [--speed-preset] [--port PORT] [--raw-gguf] [--pack-v3] [--derived-pack PATH] [--derived-pack-trust-mode full|local-seal] [--context-length 8192|32768|65536|131072|262144|524288|1048576] [--native-memory-gib 24..96] [--checkpoint-cap-gib 0..32] [--checkpoint-dir <dir>] [--checkpoint-floor-gib 0..100] [--checkpoint-policy recompute-cost|lru] [--native-q8-tile64-cache off|on] [--native-verify-early-commit 0|2|4|8] [--drafter off|mtp|dflash2] [--dflash2-variant japanese|default] [--mtp-depth 1|2|3] [--dflash2-max-drafts 1..7] [--dflash2-vocab-gather qwen4-32k|qwen4-98k|cjk80k|<spec>] [--dflash2-vocab-slice 0|<n>] [--native-dflash2-ane off|prime-only|full] [--prefill-swizzle|--no-prefill-swizzle] [--qsa-prefill-fused|--no-qsa-prefill-fused] [--agents 1|4|8] [--live-forks] [--agent-batch off|on|lookup] [--kv-mode auto|off|verify|share] [--private-prefix-trace] [--diagnostic-errors|--no-diagnostic-errors] [--repetition-guard|--no-repetition-guard] [--prompt-lookup] [--telemetry-stdout]\n\nServe the three pinned Q4_K target shards (or an adopted/built Planar Pack v3). Use --model qwen4 pull --mtp or --dflash2 to download and verify the selected drafter (pull --dflash2-variant japanese for the drafter trained on Japanese, then serve with the same option); --speed-preset enables DFlash2 with the lossless qwen4-98k draft vocabulary and shared prefix cache (add --dflash2-vocab-gather cjk80k for CJK prompts or --dflash2-vocab-slice 0 for the full draft vocabulary, and keep parked lanes enabled so multi-packet prompts reuse shared prefixes).\n\nUse --live-forks with --speed-preset --drafter dflash2 --agents 4 --context-length 32768 for chat completions at temperature 0 with thinking off and no tools or custom stops.\n"
            }
            Self::Review => REVIEW_HELP_TEXT,
            Self::Mcp => MCP_HELP_TEXT,
            Self::Pack => PACK_HELP_TEXT,
            Self::PackPlan => PACK_PLAN_HELP_TEXT,
            Self::PackBuild => PACK_BUILD_HELP_TEXT,
        }
    }
}

pub fn parse_args<I, S>(args: I) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    parse_args_with_metal4(args, tokspur_sys::host::host_supports_metal4())
}

pub fn parse_args_with_metal4<I, S>(args: I, host_metal4: bool) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    parse_args_impl(args, host_metal4, None)
}

pub fn parse_args_for_host<I, S>(args: I, ctx: &HostModelContext) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    parse_args_impl(args, ctx.host_metal4, Some(ctx))
}

pub fn parse_args_from_env<I, S>(args: I) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let ctx = HostModelContext::from_env()?;
    parse_args_for_host(args, &ctx)
}

fn parse_args_impl<I, S>(
    args: I,
    host_metal4: bool,
    host_ctx: Option<&HostModelContext>,
) -> Result<CliArgs, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let raw: Vec<String> = args.into_iter().map(Into::into).collect();
    let mut explicit_model: Option<layout::ModelProfile> = None;
    let mut model_seen = false;
    let mut state_root: Option<PathBuf> = None;
    let mut filtered: Vec<String> = Vec::with_capacity(raw.len());
    let mut idx = 0usize;
    while idx < raw.len() {
        match raw[idx].as_str() {
            arg if arg == "--model" || arg.starts_with("--model=") => {
                if model_seen {
                    return Err(CliError::Usage("duplicate --model".to_owned()));
                }
                model_seen = true;
                let value = if let Some(v) = arg.strip_prefix("--model=") {
                    v
                } else {
                    idx += 1;
                    raw.get(idx).ok_or_else(|| {
                        CliError::Usage("--model requires flash-next or qwen4".to_owned())
                    })?
                };
                explicit_model = Some(match value.to_ascii_lowercase().as_str() {
                    "flash-next" => layout::ModelProfile::FlashNext,
                    "qwen4" | "qwen4-35b-a3b" => layout::ModelProfile::Qwen4,
                    _ => {
                        return Err(CliError::Usage(
                            "--model requires flash-next or qwen4".to_owned(),
                        ));
                    }
                });
            }
            "--state-root" => {
                idx += 1;
                let Some(val) = raw.get(idx) else {
                    return Err(CliError::Usage(
                        "--state-root requires an argument".to_owned(),
                    ));
                };
                state_root = Some(PathBuf::from(val));
            }
            arg if arg.starts_with("--state-root=") => {
                let val = &arg["--state-root=".len()..];
                state_root = Some(PathBuf::from(val));
            }
            _ => filtered.push(raw[idx].clone()),
        }
        idx += 1;
    }

    let model = match (explicit_model, host_ctx) {
        (Some(m), _) => m,
        (None, Some(ctx)) => resolve_default_model_for_host(state_root.as_deref(), ctx),
        (None, None) => layout::ModelProfile::FlashNext,
    };

    if filtered.is_empty() {
        return Err(CliError::Usage(HELP_TEXT.to_owned()));
    }
    match filtered[0].as_str() {
        "--version" | "-V" => {
            return Ok(CliArgs {
                model,
                state_root,
                command: Command::PrintVersion,
            });
        }
        "--help" | "-h" | "help" => {
            return Ok(CliArgs {
                model,
                state_root,
                command: Command::PrintHelp(HelpTopic::General),
            });
        }
        _ => {}
    }

    let sub = filtered[0].as_str();
    let rest = &filtered[1..];
    let command = match sub {
        "check-model-config" => match rest {
            [arg] if matches!(arg.as_str(), "--help" | "-h") => {
                Command::PrintHelp(HelpTopic::CheckModelConfig)
            }
            [path] if !path.starts_with('-') => Command::CheckModelConfig(PathBuf::from(path)),
            _ => {
                return Err(CliError::Usage(
                    "usage: tokspur check-model-config <config.json>".to_owned(),
                ));
            }
        },
        "doctor" => {
            if matches!(rest.first().map(String::as_str), Some("--help" | "-h")) {
                return Ok(CliArgs {
                    model,
                    state_root,
                    command: Command::PrintHelp(HelpTopic::Doctor),
                });
            }
            reject_extra_args("doctor", rest)?;
            Command::Doctor
        }
        "key" => {
            if matches!(rest.first().map(String::as_str), Some("--help" | "-h")) {
                return Ok(CliArgs {
                    model,
                    state_root,
                    command: Command::PrintHelp(HelpTopic::Key),
                });
            }
            reject_extra_args("key", rest)?;
            Command::Key
        }
        "status" => {
            let mut json = false;
            for arg in rest {
                match arg.as_str() {
                    "--json" => json = true,
                    "--help" | "-h" => {
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Status),
                        });
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "unrecognised status argument: {other}"
                        )));
                    }
                }
            }
            Command::Status {
                json,
                all_models: !model_seen,
            }
        }
        "stop" => {
            let mut timeout_seconds: u64 = 60;
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                match flag {
                    "--timeout-seconds" => {
                        let val = if let Some(v) = inline_val {
                            v.to_owned()
                        } else {
                            i += 1;
                            rest.get(i).cloned().ok_or_else(|| {
                                CliError::Usage("--timeout-seconds requires 1..300".to_owned())
                            })?
                        };
                        let secs = val.parse::<u64>().map_err(|_| {
                            CliError::Usage(format!("invalid --timeout-seconds integer: {val}"))
                        })?;
                        if !(1..=300).contains(&secs) {
                            return Err(CliError::Usage(format!(
                                "invalid --timeout-seconds '{secs}' (expected 1..300)"
                            )));
                        }
                        timeout_seconds = secs;
                    }
                    "--help" | "-h" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(format!("{flag} does not take a value")));
                        }
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Stop),
                        });
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "unrecognised stop argument: {other}"
                        )));
                    }
                }
                i += 1;
            }
            Command::Stop {
                timeout_seconds,
                all_models: !model_seen,
            }
        }
        "plan" => {
            if matches!(rest.first().map(String::as_str), Some("--help" | "-h")) {
                return Ok(CliArgs {
                    model,
                    state_root,
                    command: Command::PrintHelp(HelpTopic::Plan),
                });
            }
            reject_extra_args("plan", rest)?;
            Command::Plan
        }
        "verify-build" => {
            if matches!(rest.first().map(String::as_str), Some("--help" | "-h")) {
                return Ok(CliArgs {
                    model,
                    state_root,
                    command: Command::PrintHelp(HelpTopic::VerifyBuild),
                });
            }
            reject_extra_args("verify-build", rest)?;
            Command::VerifyBuild
        }
        "pull" => {
            let mut opts = PullOptions::default();
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                let take_val = |flag: &str,
                                inline: Option<&str>,
                                idx: &mut usize,
                                hint: &str|
                 -> Result<String, CliError> {
                    if let Some(v) = inline {
                        return Ok(v.to_owned());
                    }
                    *idx += 1;
                    rest.get(*idx)
                        .cloned()
                        .ok_or_else(|| CliError::Usage(format!("{flag} {hint}")))
                };
                match flag {
                    "--dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage("--dir cannot be empty".to_owned()));
                        }
                        if opts.dir.is_some() {
                            return Err(CliError::Usage(
                                "pull accepts a single model directory".to_owned(),
                            ));
                        }
                        opts.dir = Some(PathBuf::from(val));
                    }
                    "--mtp" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage("--mtp does not take a value".to_owned()));
                        }
                        opts.mtp = true;
                    }
                    "--dflash2" | "--all" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(format!("{flag} does not take a value")));
                        }
                        opts.dflash2 = true;
                        opts.mtp |= flag == "--all";
                    }
                    "--dflash2-dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--dflash2-dir cannot be empty".to_owned(),
                            ));
                        }
                        opts.dflash2 = true;
                        opts.dflash2_dir = Some(PathBuf::from(val));
                    }
                    "--dflash2-variant" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a variant name")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--dflash2-variant cannot be empty".to_owned(),
                            ));
                        }
                        opts.dflash2 = true;
                        opts.dflash2_variant = Some(val);
                    }
                    "--port" => {
                        let val = take_val(flag, inline_val, &mut i, "requires an integer")?;
                        let parsed = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --port integer: {val}"))
                        })?;
                        opts.port = Some(parsed);
                    }
                    "--allow-unsupported-host" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(
                                "--allow-unsupported-host does not take a value".to_owned(),
                            ));
                        }
                        opts.allow_unsupported_host = true;
                    }
                    "--skip-disk-check" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(
                                "--skip-disk-check does not take a value".to_owned(),
                            ));
                        }
                        opts.skip_disk_check = true;
                    }
                    "--help" | "-h" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(format!("{flag} does not take a value")));
                        }
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Pull),
                        });
                    }
                    other if !other.starts_with('-') => {
                        if other.is_empty() {
                            return Err(CliError::Usage(
                                "model directory cannot be empty".to_owned(),
                            ));
                        }
                        if opts.dir.is_some() {
                            return Err(CliError::Usage(
                                "pull accepts a single model directory".to_owned(),
                            ));
                        }
                        opts.dir = Some(PathBuf::from(other));
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "unrecognised pull argument: {other}"
                        )));
                    }
                }
                i += 1;
            }
            Command::Pull(opts)
        }
        "adopt" => {
            let mut positional: Option<PathBuf> = None;
            let mut target = None;
            let mut draft = None;
            let mut dflash2_dir = None;
            let mut check_only = false;
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                let take_val = |flag: &str,
                                inline: Option<&str>,
                                idx: &mut usize,
                                hint: &str|
                 -> Result<String, CliError> {
                    if let Some(v) = inline {
                        return Ok(v.to_owned());
                    }
                    *idx += 1;
                    rest.get(*idx)
                        .cloned()
                        .ok_or_else(|| CliError::Usage(format!("{flag} {hint}")))
                };
                match flag {
                    "--target" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage("--target cannot be empty".to_owned()));
                        }
                        target = Some(PathBuf::from(val));
                    }
                    "--draft" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage("--draft cannot be empty".to_owned()));
                        }
                        draft = Some(PathBuf::from(val));
                    }
                    "--dflash2-dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--dflash2-dir cannot be empty".to_owned(),
                            ));
                        }
                        dflash2_dir = Some(PathBuf::from(val));
                    }
                    "--check-only" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(
                                "--check-only does not take a value".to_owned(),
                            ));
                        }
                        check_only = true;
                    }
                    "--help" | "-h" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(format!("{flag} does not take a value")));
                        }
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Adopt),
                        });
                    }
                    other if !other.starts_with('-') => {
                        if other.is_empty() {
                            return Err(CliError::Usage(
                                "adopt directory cannot be empty".to_owned(),
                            ));
                        }
                        if positional.is_some() {
                            return Err(CliError::Usage(
                                "adopt accepts at most one positional directory".to_owned(),
                            ));
                        }
                        positional = Some(PathBuf::from(other));
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "unrecognised adopt argument: {other}"
                        )));
                    }
                }
                i += 1;
            }
            if let Some(dir) = positional {
                if target.is_some() || draft.is_some() || check_only {
                    return Err(CliError::Usage(
                        "adopt <dir> cannot be combined with --target, --draft or --check-only"
                            .to_owned(),
                    ));
                }
                target = Some(dir.clone());
                draft = Some(dir);
            } else if !check_only && target.is_some() && draft.is_none() {
                draft = target.clone();
            }
            if check_only && (target.is_some() || draft.is_some() || dflash2_dir.is_some()) {
                return Err(CliError::Usage(
                    "--check-only cannot be combined with directory arguments".to_owned(),
                ));
            }
            Command::Adopt {
                target,
                draft,
                dflash2_dir,
                check_only,
            }
        }
        "configure" => {
            let mut port = None;
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                match flag {
                    "--port" => {
                        let val =
                            flag_value(rest, &mut i, flag, inline_val, "requires an integer")?;
                        let parsed = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --port integer: {val}"))
                        })?;
                        port = Some(parsed);
                    }
                    "--help" | "-h" if inline_val.is_none() => {
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Configure),
                        });
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unrecognised configure argument: {}",
                            rest[i]
                        )));
                    }
                }
                i += 1;
            }
            Command::Configure { port }
        }
        "serve" => {
            let mut opts = ServeOptions::default();
            if model == layout::ModelProfile::Qwen4 {
                opts.raw_gguf = true;
                opts.drafter = "off".to_owned();
            }
            let mut prefill_dense_explicit = false;
            let mut prefill_grouped_explicit = false;
            let mut mtp_draft_slice_explicit = false;
            let mut verify_nax_explicit = false;
            let mut verify_nax_m8_explicit = false;
            let mut prepared_validation_explicit = false;
            let mut output_packet_explicit = false;
            let mut parked_lanes_explicit = false;
            let mut mtp_lookup_explicit = false;
            let mut dflash2_lookup_explicit = false;
            let mut tool_enum_explicit = false;
            let mut tool_arg_explicit = false;
            let mut drafter_explicit = false;
            let mut repetition_guard_explicit = false;
            let mut i = 0;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                let take_val = |flag: &str,
                                inline: Option<&str>,
                                idx: &mut usize,
                                hint: &str|
                 -> Result<String, CliError> {
                    if let Some(v) = inline {
                        return Ok(v.to_owned());
                    }
                    *idx += 1;
                    rest.get(*idx)
                        .cloned()
                        .ok_or_else(|| CliError::Usage(format!("{flag} {hint}")))
                };
                let forbid_val = |flag: &str, inline: Option<&str>| -> Result<(), CliError> {
                    if inline.is_some() {
                        return Err(CliError::Usage(format!("{flag} does not take a value")));
                    }
                    Ok(())
                };
                if model == layout::ModelProfile::Qwen4
                    && flag.starts_with('-')
                    && !matches!(
                        flag,
                        "--model-dir"
                            | "--port"
                            | "--raw-gguf"
                            | "--pack-v3"
                            | "--derived-pack"
                            | "--derived-pack-trust-mode"
                            | "--context-length"
                            | "--native-context-length"
                            | "--native-q8-tile64-cache"
                            | "--native-verify-early-commit"
                            | "--verify-early-commit"
                            | "--verify-nax"
                            | "--no-verify-nax"
                            | "--native-verify-nax"
                            | "--verify-nax-m8"
                            | "--no-verify-nax-m8"
                            | "--native-verify-nax-m8"
                            | "--checkpoint-cap-gib"
                            | "--checkpoint-ssd-budget-gib"
                            | "--checkpoint-dir"
                            | "--checkpoint-ssd-dir"
                            | "--checkpoint-floor-gib"
                            | "--checkpoint-ssd-floor-gib"
                            | "--checkpoint-policy"
                            | "--native-memory-gib"
                            | "--memory-budget-gib"
                            | "--request-timeout-seconds"
                            | "--tool-enum-validation"
                            | "--tool-arg-validation"
                            | "--live-forks"
                            | "--private-prefix-trace"
                            | "--telemetry-stdout"
                            | "--diagnostic-errors"
                            | "--no-diagnostic-errors"
                            | "--repetition-guard"
                            | "--no-repetition-guard"
                            | "--prefill-swizzle"
                            | "--no-prefill-swizzle"
                            | "--qsa-prefill-fused"
                            | "--no-qsa-prefill-fused"
                            | "--drain-timeouts-ms"
                            | "--drafter"
                            | "--mtp-depth"
                            | "--mtp-lookup"
                            | "--mtp-lookup-match"
                            | "--prompt-lookup"
                            | "--dflash2-max-drafts"
                            | "--dflash2-dir"
                            | "--dflash2-variant"
                            | "--dflash2-proposal-schedule"
                            | "--dflash2-ane"
                            | "--native-dflash2-ane"
                            | "--dflash2-vocab-slice"
                            | "--dflash2-vocab-gather"
                            | "--dflash2-lookup"
                            | "--dflash2-lookup-match"
                            | "--dflash2-verify-rows"
                            | "--native-dflash2-verify-rows"
                            | "--shared-prefix-cache"
                            | "--no-shared-prefix-cache"
                            | "--parked-lanes-mib"
                            | "--agents"
                            | "--agent-batch"
                            | "--kv-mode"
                            | "--output-packet"
                            | "--first-output-packet"
                            | "--speed-preset"
                            | "--help"
                            | "-h"
                    )
                {
                    return Err(CliError::Usage(format!(
                        "{flag} is unavailable for the Qwen4 profile"
                    )));
                }
                match flag {
                    "--model-dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage("--model-dir cannot be empty".to_owned()));
                        }
                        if opts.model_dir.is_some() {
                            return Err(CliError::Usage(
                                "serve accepts a single model directory".to_owned(),
                            ));
                        }
                        opts.model_dir = Some(PathBuf::from(val));
                    }
                    "--port" => {
                        let val = take_val(flag, inline_val, &mut i, "requires an integer")?;
                        let parsed = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --port integer: {val}"))
                        })?;
                        opts.port = Some(parsed);
                    }
                    "--raw-gguf" => {
                        forbid_val(flag, inline_val)?;
                        opts.raw_gguf = true;
                        opts.raw_gguf_explicit = true;
                    }
                    "--pack-v3" => {
                        forbid_val(flag, inline_val)?;
                        opts.pack_v3 = true;
                    }
                    "--derived-pack" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a GGUF file path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--derived-pack cannot be empty".to_owned(),
                            ));
                        }
                        opts.derived_pack = Some(PathBuf::from(val));
                    }
                    "--gdn-prefill-only" => {
                        forbid_val(flag, inline_val)?;
                        opts.gdn_prefill_only = true;
                    }
                    "--derived-pack-trust-mode" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires full or local-seal")?;
                        if val != "full" && val != "local-seal" {
                            return Err(CliError::Usage(format!(
                                "invalid --derived-pack-trust-mode '{val}' (expected full or local-seal)"
                            )));
                        }
                        opts.derived_pack_trust_mode = val;
                    }
                    "--output-packet" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 8 or 64")?;
                        let pkt = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --output-packet integer: {val}"))
                        })?;
                        if pkt != 8 && pkt != 64 {
                            return Err(CliError::Usage(format!(
                                "invalid --output-packet '{pkt}' (expected 8 or 64)"
                            )));
                        }
                        opts.output_packet = pkt;
                        output_packet_explicit = true;
                    }
                    "--first-output-packet" | "--native-mtp-first-output-packet" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 1..64")?;
                        let pkt = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if !(1..=64).contains(&pkt) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{pkt}' (expected 1..64)"
                            )));
                        }
                        opts.first_output_packet = Some(pkt);
                    }
                    "--prefill-dense" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires f32-staged, nax, f32 or f16",
                        )?;
                        if !matches!(val.as_str(), "f32-staged" | "nax" | "f32" | "f16") {
                            return Err(CliError::Usage(format!(
                                "invalid --prefill-dense '{val}' (expected f32-staged, nax, f32 or f16)"
                            )));
                        }
                        opts.prefill_dense = val;
                        opts.prefill_dense_explicit = true;
                        prefill_dense_explicit = true;
                    }
                    "--prefill-grouped" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires f32, auto, serial or nax",
                        )?;
                        if !matches!(val.as_str(), "f32" | "auto" | "serial" | "nax") {
                            return Err(CliError::Usage(format!(
                                "invalid --prefill-grouped '{val}' (expected f32, auto, serial or nax)"
                            )));
                        }
                        opts.prefill_grouped = val;
                        opts.prefill_grouped_explicit = true;
                        prefill_grouped_explicit = true;
                    }
                    "--known-token-capacity" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 512, 1024 or 2048")?;
                        let cap = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!(
                                "invalid --known-token-capacity integer: {val}"
                            ))
                        })?;
                        if !matches!(cap, 512 | 1024 | 2048) {
                            return Err(CliError::Usage(format!(
                                "invalid --known-token-capacity '{cap}' (expected 512, 1024 or 2048)"
                            )));
                        }
                        opts.known_token_capacity = cap;
                    }
                    "--context-length" | "--native-context-length" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires 8192, 32768, 65536, 131072, 262144, 524288 or 1048576",
                        )?;
                        let ctx = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if !matches!(
                            ctx,
                            8_192 | 32_768 | 65_536 | 131_072 | 262_144 | 524_288 | 1_048_576
                        ) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{ctx}' (expected 8192, 32768, 65536, 131072, 262144, 524288 or 1048576)"
                            )));
                        }
                        opts.context_length = ctx;
                    }
                    "--native-verify-early-commit" | "--verify-early-commit" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 0, 2, 4 or 8")?;
                        let layers = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if !matches!(layers, 0 | 2 | 4 | 8) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{layers}' (expected 0, 2, 4 or 8)"
                            )));
                        }
                        opts.verify_early_commit = Some(layers);
                    }
                    "--native-host-logit-views"
                    | "--native-logit-topk"
                    | "--native-ple-async-gather"
                    | "--native-ple-ram-resident"
                    | "--native-mtp-fast-round"
                    | "--mtp-fast-round"
                    | "--native-prefill-router-fast"
                    | "--prefill-router-fast"
                    | "--native-verify-hc-gdn-fused"
                    | "--native-dflash2-defer-context"
                    | "--native-mtp-draft-slice"
                    | "--native-verify-nax"
                    | "--native-q8-tile64-cache"
                    | "--native-verify-nax-m8" => {
                        let value = take_val(flag, inline_val, &mut i, "requires off or on")?;
                        let enabled = match value.as_str() {
                            "off" => false,
                            "on" => true,
                            _ => {
                                return Err(CliError::Usage(format!(
                                    "invalid {flag} '{value}' (expected off or on)"
                                )));
                            }
                        };
                        match flag {
                            "--native-host-logit-views" => opts.host_logit_views = Some(enabled),
                            "--native-logit-topk" => opts.logit_topk = Some(enabled),
                            "--native-ple-async-gather" => opts.ple_async_gather = Some(enabled),
                            "--native-ple-ram-resident" => opts.ple_ram_resident = Some(enabled),
                            "--native-mtp-fast-round" | "--mtp-fast-round" => {
                                opts.mtp_fast_round = Some(enabled);
                            }
                            "--native-prefill-router-fast" | "--prefill-router-fast" => {
                                opts.prefill_router_fast = Some(enabled);
                            }
                            "--native-verify-hc-gdn-fused" => {
                                opts.verify_hc_gdn_fused = Some(enabled);
                            }
                            "--native-mtp-draft-slice" => {
                                opts.mtp_draft_slice = enabled;
                                opts.mtp_draft_slice_selection = Some(enabled);
                                mtp_draft_slice_explicit = true;
                            }
                            "--native-verify-nax" => {
                                opts.verify_nax = enabled;
                                opts.verify_nax_selection = Some(enabled);
                                verify_nax_explicit = true;
                            }
                            "--native-q8-tile64-cache" => {
                                if model != layout::ModelProfile::Qwen4 {
                                    return Err(CliError::Usage(
                                        "--native-q8-tile64-cache requires qwen4".to_owned(),
                                    ));
                                }
                                opts.q8_tile64_cache = Some(enabled);
                            }
                            "--native-verify-nax-m8" => {
                                opts.verify_nax_m8 = enabled;
                                opts.verify_nax_m8_selection = Some(enabled);
                                verify_nax_m8_explicit = true;
                            }
                            _ => opts.dflash2_defer_context = Some(enabled),
                        }
                    }
                    "--mtp-draft-slice" => {
                        forbid_val(flag, inline_val)?;
                        opts.mtp_draft_slice = true;
                        opts.mtp_draft_slice_selection = Some(true);
                        mtp_draft_slice_explicit = true;
                    }
                    "--ple-ram-resident" => {
                        forbid_val(flag, inline_val)?;
                        opts.ple_ram_resident = Some(true);
                    }
                    "--no-ple-ram-resident" => {
                        forbid_val(flag, inline_val)?;
                        opts.ple_ram_resident = Some(false);
                    }
                    "--no-mtp-draft-slice" => {
                        forbid_val(flag, inline_val)?;
                        opts.mtp_draft_slice = false;
                        opts.mtp_draft_slice_selection = Some(false);
                        mtp_draft_slice_explicit = true;
                    }
                    "--verify-nax" => {
                        forbid_val(flag, inline_val)?;
                        opts.verify_nax = true;
                        opts.verify_nax_selection = Some(true);
                        verify_nax_explicit = true;
                    }
                    "--no-verify-nax" => {
                        forbid_val(flag, inline_val)?;
                        opts.verify_nax = false;
                        opts.verify_nax_selection = Some(false);
                        verify_nax_explicit = true;
                    }
                    "--verify-nax-m8" => {
                        forbid_val(flag, inline_val)?;
                        opts.verify_nax_m8 = true;
                        opts.verify_nax_m8_selection = Some(true);
                        verify_nax_m8_explicit = true;
                    }
                    "--no-verify-nax-m8" => {
                        forbid_val(flag, inline_val)?;
                        opts.verify_nax_m8 = false;
                        opts.verify_nax_m8_selection = Some(false);
                        verify_nax_m8_explicit = true;
                    }
                    "--request-timeout-seconds" => {
                        let value = take_val(flag, inline_val, &mut i, "requires seconds")?;
                        let seconds = value.parse::<u32>().map_err(|_| {
                            CliError::Usage("request timeout requires 1..86400 seconds".to_owned())
                        })?;
                        if !(1..=86400).contains(&seconds) {
                            return Err(CliError::Usage(
                                "request timeout requires 1..86400 seconds".to_owned(),
                            ));
                        }
                        opts.request_timeout_seconds = seconds;
                    }
                    "--dflash2-verify-rows" | "--native-dflash2-verify-rows" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires all, auto or budget")?;
                        if !matches!(val.as_str(), "all" | "auto" | "budget") {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected all, auto or budget)"
                            )));
                        }
                        opts.dflash2_verify_rows = Some(val);
                    }
                    "--native-prepared-validation" => {
                        let val = take_val(flag, inline_val, &mut i, "requires off or on")?;
                        if !matches!(val.as_str(), "off" | "on") {
                            return Err(CliError::Usage(
                                "--native-prepared-validation requires off or on".to_owned(),
                            ));
                        }
                        opts.prepared_validation = val == "on";
                        prepared_validation_explicit = true;
                    }
                    "--worker-burst-pacing" => {
                        let val = take_val(flag, inline_val, &mut i, "requires off or on")?;
                        if !matches!(val.as_str(), "off" | "on") {
                            return Err(CliError::Usage(
                                "--worker-burst-pacing requires off or on".to_owned(),
                            ));
                        }
                        opts.worker_burst_pacing = val == "on";
                    }
                    "--native-verify-m8-splits" => {
                        opts.verify_m8_splits = Some(PathBuf::from(take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires a path",
                        )?));
                    }
                    "--native-verify-cost-profile" => {
                        opts.verify_cost_profile = Some(PathBuf::from(take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires an absolute path",
                        )?));
                    }
                    "--native-dflash2-draft-policy" => {
                        let val = take_val(flag, inline_val, &mut i, "requires always or auto")?;
                        if !matches!(val.as_str(), "always" | "auto") {
                            return Err(CliError::Usage(
                                "--native-dflash2-draft-policy requires always or auto".to_owned(),
                            ));
                        }
                        opts.dflash2_draft_policy = val;
                    }
                    "--speed-preset" => {
                        forbid_val(flag, inline_val)?;
                        opts.speed_preset = true;
                    }
                    "--native-memory-gib" | "--memory-budget-gib" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires a memory budget in GiB")?;
                        let mem_gib = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if !(24..=96).contains(&mem_gib)
                            && !(model == layout::ModelProfile::FlashNext
                                && matches!(mem_gib, 104 | 116))
                        {
                            return Err(CliError::Usage(format!("unsupported {flag} '{mem_gib}'")));
                        }
                        opts.native_memory_gib = Some(mem_gib);
                    }
                    "--mtp-depth" => {
                        let expected = if model == layout::ModelProfile::Qwen4 {
                            "1, 2 or 3"
                        } else {
                            "2 or 3"
                        };
                        let val =
                            take_val(flag, inline_val, &mut i, &format!("requires {expected}"))?;
                        let depth = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --mtp-depth integer: {val}"))
                        })?;
                        let depth_ok = if model == layout::ModelProfile::Qwen4 {
                            matches!(depth, 1..=3)
                        } else {
                            matches!(depth, 2 | 3)
                        };
                        if !depth_ok {
                            return Err(CliError::Usage(format!(
                                "invalid --mtp-depth '{depth}' (expected {expected})"
                            )));
                        }
                        opts.mtp_depth = Some(depth);
                    }
                    "--drafter" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires off, mtp or dflash2")?;
                        if !matches!(val.as_str(), "off" | "mtp" | "dflash2") {
                            return Err(CliError::Usage(format!(
                                "invalid --drafter '{val}' (expected off, mtp or dflash2)"
                            )));
                        }
                        if val == "off" && model == layout::ModelProfile::FlashNext {
                            return Err(CliError::Usage(
                                "Flash-Next supports --drafter mtp or dflash2".to_owned(),
                            ));
                        }
                        opts.drafter = val;
                        drafter_explicit = true;
                    }
                    "--dflash2-dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--dflash2-dir cannot be empty".to_owned(),
                            ));
                        }
                        opts.dflash2_dir = Some(PathBuf::from(val));
                    }
                    "--dflash2-variant" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a variant name")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(
                                "--dflash2-variant cannot be empty".to_owned(),
                            ));
                        }
                        opts.dflash2_variant = Some(val);
                    }
                    "--dflash2-precision" => {
                        let val = take_val(flag, inline_val, &mut i, "requires q8_0 or bf16")?;
                        if !matches!(val.as_str(), "q8_0" | "bf16") {
                            return Err(CliError::Usage(format!(
                                "invalid --dflash2-precision '{val}' (expected q8_0 or bf16)"
                            )));
                        }
                        opts.dflash2_precision = Some(val);
                    }
                    "--dflash2-tap-dtype" | "--native-dflash2-tap-dtype" => {
                        let val = take_val(flag, inline_val, &mut i, "requires fp32 or bf16")?;
                        if !matches!(val.as_str(), "fp32" | "bf16") {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected fp32 or bf16)"
                            )));
                        }
                        opts.dflash2_tap_dtype = Some(val);
                    }
                    "--dflash2-proposal-schedule" | "--native-dflash2-proposal-schedule" => {
                        let val = take_val(flag, inline_val, &mut i, "requires stock or horizon")?;
                        if !matches!(val.as_str(), "stock" | "horizon") {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected stock or horizon)"
                            )));
                        }
                        opts.dflash2_proposal_schedule = Some(val);
                    }
                    "--dflash2-ane" | "--native-dflash2-ane" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires off, prime-only or full")?;
                        if !matches!(val.as_str(), "off" | "prime-only" | "full") {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected off, prime-only or full)"
                            )));
                        }
                        opts.dflash2_ane = Some(val);
                    }
                    "--dflash2-max-drafts" | "--native-dflash2-max-drafts" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 1..15")?;
                        let md = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if !(1..=15).contains(&md) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{md}' (expected 1..15)"
                            )));
                        }
                        opts.dflash2_max_drafts = Some(md);
                    }
                    "--dflash2-vocab-slice" | "--native-dflash2-vocab-slice" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires 0, full or multiple of 32",
                        )?;
                        let vs = if val == "full" {
                            0u32
                        } else {
                            val.parse::<u32>().map_err(|_| {
                                CliError::Usage(format!("invalid {flag} integer: {val}"))
                            })?
                        };
                        if !(vs == 0 || ((256..248_320).contains(&vs) && vs.is_multiple_of(32))) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected 0, full or a multiple of 32 in 256..248319)"
                            )));
                        }
                        opts.dflash2_vocab_slice = Some(vs);
                    }
                    "--dflash2-vocab-gather" | "--native-dflash2-vocab-gather" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires control32k, qwen4-32k, qwen4-98k, cjk48k, cjk64k, cjk80k, or ascending token IDs/ranges",
                        )?;
                        if !serve::is_valid_dflash2_vocab_gather(&val, 248_320) {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{val}' (expected control32k, qwen4-32k, qwen4-98k, cjk48k, cjk64k, cjk80k, or ascending IDs/ranges multiple of 32 in 256..248319)"
                            )));
                        }
                        opts.dflash2_vocab_gather = Some(val);
                    }
                    "--concurrent-dispatch" => {
                        forbid_val(flag, inline_val)?;
                        opts.concurrent_dispatch = true;
                    }
                    "--no-concurrent-dispatch" => {
                        forbid_val(flag, inline_val)?;
                        opts.concurrent_dispatch = false;
                    }
                    "--q8-gemv-rg4" => {
                        let val = take_val(flag, inline_val, &mut i, "requires off, on or wide")?;
                        if !matches!(val.as_str(), "off" | "on" | "wide") {
                            return Err(CliError::Usage(format!(
                                "invalid --q8-gemv-rg4 '{val}' (expected off, on or wide)"
                            )));
                        }
                        opts.q8_gemv_rg4 = val;
                    }
                    "--q8-three-msg" => {
                        let val = take_val(flag, inline_val, &mut i, "requires off, on or wide")?;
                        if !matches!(val.as_str(), "off" | "on" | "wide") {
                            return Err(CliError::Usage(format!(
                                "invalid --q8-three-msg '{val}' (expected off, on or wide)"
                            )));
                        }
                        opts.q8_three_msg = val;
                    }
                    "--prefill-multiseg" => {
                        forbid_val(flag, inline_val)?;
                        opts.prefill_multiseg = true;
                    }
                    "--no-prefill-multiseg" => {
                        forbid_val(flag, inline_val)?;
                        opts.prefill_multiseg = false;
                    }
                    "--prefill-swizzle" => {
                        forbid_val(flag, inline_val)?;
                        opts.prefill_swizzle = true;
                    }
                    "--no-prefill-swizzle" => {
                        forbid_val(flag, inline_val)?;
                        opts.prefill_swizzle = false;
                    }
                    "--qsa-prefill-fused" => {
                        forbid_val(flag, inline_val)?;
                        opts.qsa_prefill_fused = true;
                    }
                    "--no-qsa-prefill-fused" => {
                        forbid_val(flag, inline_val)?;
                        opts.qsa_prefill_fused = false;
                    }
                    "--hc-consumer-fused" => {
                        forbid_val(flag, inline_val)?;
                        opts.hc_consumer_fused = true;
                    }
                    "--no-hc-consumer-fused" => {
                        forbid_val(flag, inline_val)?;
                        opts.hc_consumer_fused = false;
                    }
                    "--ple-overlap" => {
                        forbid_val(flag, inline_val)?;
                        opts.ple_overlap = true;
                    }
                    "--no-ple-overlap" => {
                        forbid_val(flag, inline_val)?;
                        opts.ple_overlap = false;
                    }
                    "--shared-prefix-cache" => {
                        forbid_val(flag, inline_val)?;
                        opts.shared_prefix_cache = Some(true);
                    }
                    "--no-shared-prefix-cache" => {
                        forbid_val(flag, inline_val)?;
                        opts.shared_prefix_cache = Some(false);
                    }
                    "--parked-lanes-mib" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 0..16384")?;
                        let mib = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} integer: {val}"))
                        })?;
                        if mib > 16_384 {
                            return Err(CliError::Usage(format!(
                                "invalid {flag} '{mib}' (expected 0..16384)"
                            )));
                        }
                        opts.parked_lanes_mib = mib;
                        parked_lanes_explicit = true;
                    }
                    "--mtp-lookup" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires off, bypass or hybrid")?;
                        if !matches!(val.as_str(), "off" | "bypass" | "hybrid") {
                            return Err(CliError::Usage(format!(
                                "invalid --mtp-lookup '{val}' (expected off, bypass or hybrid)"
                            )));
                        }
                        opts.mtp_lookup = val;
                        mtp_lookup_explicit = true;
                    }
                    "--mtp-lookup-match" => {
                        let val = take_val(flag, inline_val, &mut i, "requires an integer 2..16")?;
                        let match_len = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --mtp-lookup-match integer: {val}"))
                        })?;
                        if !(2..=16).contains(&match_len) {
                            return Err(CliError::Usage(format!(
                                "invalid --mtp-lookup-match '{match_len}' (expected 2..16)"
                            )));
                        }
                        opts.mtp_lookup_match = Some(match_len);
                    }
                    "--dflash2-lookup" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires off, bypass or hybrid")?;
                        if !matches!(val.as_str(), "off" | "bypass" | "hybrid") {
                            return Err(CliError::Usage(format!(
                                "invalid --dflash2-lookup '{val}' (expected off, bypass or hybrid)"
                            )));
                        }
                        opts.dflash2_lookup = val;
                        dflash2_lookup_explicit = true;
                    }
                    "--dflash2-lookup-match" => {
                        let val = take_val(flag, inline_val, &mut i, "requires an integer 2..16")?;
                        let match_len = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!(
                                "invalid --dflash2-lookup-match integer: {val}"
                            ))
                        })?;
                        if !(2..=16).contains(&match_len) {
                            return Err(CliError::Usage(format!(
                                "invalid --dflash2-lookup-match '{match_len}' (expected 2..16)"
                            )));
                        }
                        opts.dflash2_lookup_match = Some(match_len);
                    }
                    "--tool-enum-validation" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires strict or executor")?;
                        if val != "strict" && val != "executor" {
                            return Err(CliError::Usage(format!(
                                "invalid --tool-enum-validation '{val}' (expected strict or executor)"
                            )));
                        }
                        opts.tool_enum_validation = val;
                        tool_enum_explicit = true;
                    }
                    "--tool-arg-validation" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires strict or executor")?;
                        if val != "strict" && val != "executor" {
                            return Err(CliError::Usage(format!(
                                "invalid --tool-arg-validation '{val}' (expected strict or executor)"
                            )));
                        }
                        opts.tool_arg_validation = val;
                        tool_arg_explicit = true;
                    }
                    "--live-forks" => {
                        forbid_val(flag, inline_val)?;
                        opts.live_forks = true;
                    }
                    "--private-prefix-trace" => {
                        forbid_val(flag, inline_val)?;
                        opts.private_prefix_trace = true;
                    }
                    "--prompt-lookup" => {
                        forbid_val(flag, inline_val)?;
                        opts.prompt_lookup = true;
                    }
                    "--telemetry-stdout" => {
                        forbid_val(flag, inline_val)?;
                        opts.telemetry_stdout = true;
                    }
                    "--diagnostic-errors" => {
                        forbid_val(flag, inline_val)?;
                        opts.diagnostic_errors = true;
                    }
                    "--no-diagnostic-errors" => {
                        forbid_val(flag, inline_val)?;
                        opts.diagnostic_errors = false;
                    }
                    "--repetition-guard" => {
                        forbid_val(flag, inline_val)?;
                        opts.repetition_guard = true;
                        repetition_guard_explicit = true;
                    }
                    "--no-repetition-guard" => {
                        forbid_val(flag, inline_val)?;
                        opts.repetition_guard = false;
                        repetition_guard_explicit = true;
                    }
                    "--checkpoint-dir" | "--checkpoint-ssd-dir" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a directory path")?;
                        if val.is_empty() {
                            return Err(CliError::Usage(format!("{flag} cannot be empty")));
                        }
                        opts.checkpoint_dir = Some(PathBuf::from(val));
                    }
                    "--checkpoint-cap-gib" | "--checkpoint-ssd-budget-gib" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a number")?;
                        let gib = val.parse::<f64>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} number: {val}"))
                        })?;
                        if !gib.is_finite() || !(0.0..=32.0).contains(&gib) {
                            return Err(CliError::Usage(format!(
                                "{flag} must be between 0.0 and 32.0 GiB"
                            )));
                        }
                        opts.checkpoint_cap_gib = Some(gib);
                    }
                    "--checkpoint-floor-gib" | "--checkpoint-ssd-floor-gib" => {
                        let val = take_val(flag, inline_val, &mut i, "requires a number")?;
                        let gib = val.parse::<f64>().map_err(|_| {
                            CliError::Usage(format!("invalid {flag} number: {val}"))
                        })?;
                        if !gib.is_finite() || !(0.0..=100.0).contains(&gib) {
                            return Err(CliError::Usage(format!(
                                "{flag} must be between 0.0 and 100.0 GiB"
                            )));
                        }
                        opts.checkpoint_floor_gib = Some(gib);
                    }
                    "--checkpoint-policy" => {
                        let val =
                            take_val(flag, inline_val, &mut i, "requires recompute-cost or lru")?;
                        if val != "recompute-cost" && val != "lru" {
                            return Err(CliError::Usage(format!(
                                "invalid --checkpoint-policy '{val}' (expected recompute-cost or lru)"
                            )));
                        }
                        opts.checkpoint_policy = Some(val);
                    }
                    "--overlap-prefill" => {
                        forbid_val(flag, inline_val)?;
                        opts.overlap_prefill = true;
                    }
                    "--agents" => {
                        let val = take_val(flag, inline_val, &mut i, "requires 1, 4 or 8")?;
                        let n = val.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --agents integer: {val}"))
                        })?;
                        if !matches!(n, 1 | 4 | 8) {
                            return Err(CliError::Usage(format!(
                                "invalid --agents '{n}' (expected 1, 4 or 8)"
                            )));
                        }
                        opts.agents = Some(n);
                    }
                    "--agent-batch" => {
                        let val = take_val(flag, inline_val, &mut i, "requires off, on or lookup")?;
                        if !matches!(val.as_str(), "off" | "on" | "lookup") {
                            return Err(CliError::Usage(format!(
                                "invalid --agent-batch '{val}' (expected off, on or lookup)"
                            )));
                        }
                        opts.agent_batch = Some(val);
                    }
                    "--kv-mode" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires auto, off, verify or share",
                        )?;
                        if !matches!(val.as_str(), "auto" | "off" | "verify" | "share") {
                            return Err(CliError::Usage(format!(
                                "invalid --kv-mode '{val}' (expected auto, off, verify or share)"
                            )));
                        }
                        opts.kv_mode = Some(val);
                    }
                    "--drain-timeouts-ms" => {
                        let val = take_val(
                            flag,
                            inline_val,
                            &mut i,
                            "requires four comma-separated integers",
                        )?;
                        opts.timeouts = DrainTimeouts::parse_csv(&val)?;
                    }
                    "--help" | "-h" => {
                        forbid_val(flag, inline_val)?;
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(if model == layout::ModelProfile::Qwen4 {
                                HelpTopic::ServeQwen4
                            } else {
                                HelpTopic::Serve
                            }),
                        });
                    }
                    other if !other.starts_with('-') => {
                        if other.is_empty() {
                            return Err(CliError::Usage(
                                "model directory cannot be empty".to_owned(),
                            ));
                        }
                        if opts.model_dir.is_some() {
                            return Err(CliError::Usage(
                                "serve accepts a single model directory".to_owned(),
                            ));
                        }
                        opts.model_dir = Some(PathBuf::from(other));
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "unrecognised serve argument: {other}"
                        )));
                    }
                }
                i += 1;
            }
            if model == layout::ModelProfile::Qwen4
                && opts.dflash2_max_drafts.is_some_and(|n| n > 7)
            {
                return Err(CliError::Usage(
                    "Qwen4 DFlash2 supports up to seven draft tokens".to_owned(),
                ));
            }
            if opts.speed_preset {
                if model == layout::ModelProfile::Qwen4 {
                    if !repetition_guard_explicit {
                        opts.repetition_guard = true;
                    }
                    if !drafter_explicit {
                        opts.drafter = "dflash2".to_owned();
                    }
                    if opts.shared_prefix_cache.is_none() {
                        opts.shared_prefix_cache = Some(true);
                    }
                }
                if !prefill_dense_explicit {
                    opts.prefill_dense = if host_metal4 { "nax" } else { "f32-staged" }.to_owned();
                }
                if !prefill_grouped_explicit {
                    opts.prefill_grouped = if model == layout::ModelProfile::Qwen4 || !host_metal4 {
                        "f32".to_owned()
                    } else {
                        "nax".to_owned()
                    };
                }
                if !verify_nax_explicit {
                    opts.verify_nax = host_metal4;
                }
                if opts.verify_hc_gdn_fused.is_none() && (opts.verify_nax || opts.verify_nax_m8) {
                    opts.verify_hc_gdn_fused = Some(true);
                }
                if opts.host_logit_views.is_none() {
                    opts.host_logit_views = Some(true);
                }
                if opts.logit_topk.is_none() {
                    opts.logit_topk = Some(true);
                }
                if opts.ple_async_gather.is_none() {
                    opts.ple_async_gather = Some(true);
                }
                if !prepared_validation_explicit && opts.verify_cost_profile.is_none() {
                    opts.prepared_validation = true;
                }
                if !tool_enum_explicit {
                    opts.tool_enum_validation = "executor".to_owned();
                }
                if !tool_arg_explicit {
                    opts.tool_arg_validation = "executor".to_owned();
                }
                if opts.drafter == "mtp" {
                    if opts.verify_nax
                        && !verify_nax_m8_explicit
                        && opts.verify_cost_profile.is_none()
                    {
                        opts.verify_nax_m8 = true;
                    }
                    if opts.mtp_fast_round.is_none() && opts.verify_cost_profile.is_none() {
                        opts.mtp_fast_round = Some(true);
                    }
                    if opts.mtp_depth.is_none() {
                        opts.mtp_depth = Some(3);
                    }
                    if !mtp_draft_slice_explicit {
                        opts.mtp_draft_slice = true;
                    }
                } else if opts.drafter == "dflash2" {
                    if opts.verify_nax
                        && !verify_nax_m8_explicit
                        && opts.verify_cost_profile.is_none()
                    {
                        opts.verify_nax_m8 = true;
                    }
                    if opts.dflash2_precision.is_none() {
                        opts.dflash2_precision = Some("q8_0".to_owned());
                    }
                    if model != layout::ModelProfile::Qwen4
                        && opts.dflash2_tap_dtype.is_none()
                        && opts.dflash2_precision.as_deref() == Some("q8_0")
                        && opts.verify_cost_profile.is_none()
                    {
                        opts.dflash2_tap_dtype = Some("bf16".to_owned());
                    }
                    if opts.dflash2_proposal_schedule.is_none()
                        && opts.verify_cost_profile.is_none()
                    {
                        opts.dflash2_proposal_schedule = Some("horizon".to_owned());
                    }
                    if opts.dflash2_defer_context.is_none() {
                        opts.dflash2_defer_context = Some(true);
                    }
                    if opts.dflash2_max_drafts.is_none() {
                        opts.dflash2_max_drafts = Some(7);
                    }
                    if opts.dflash2_vocab_slice.is_none() && opts.dflash2_vocab_gather.is_none() {
                        if model == layout::ModelProfile::Qwen4 {
                            opts.dflash2_vocab_gather = Some("qwen4-98k".to_owned());
                        } else {
                            opts.dflash2_vocab_slice = Some(32_768);
                        }
                    }
                    if model != layout::ModelProfile::Qwen4 && opts.dflash2_verify_rows.is_none() {
                        opts.dflash2_verify_rows = Some("auto".to_owned());
                    }
                }
                if !output_packet_explicit {
                    opts.output_packet = 64;
                }
                if opts.output_packet == 64 && opts.first_output_packet.is_none() {
                    // Start streaming Qwen4 immediately. Keep the larger packet
                    // for subsequent rounds and honour an explicit first packet.
                    let stream_first =
                        model == layout::ModelProfile::Qwen4 && opts.drafter == "dflash2";
                    opts.first_output_packet = Some(if stream_first { 1 } else { 8 });
                }
            }
            if opts.drafter == "dflash2" && opts.dflash2_defer_context.is_none() {
                opts.dflash2_defer_context = Some(true);
            }
            if !mtp_lookup_explicit && opts.drafter == "mtp" && opts.verify_cost_profile.is_none() {
                opts.mtp_lookup = "hybrid".to_owned();
            }
            if !dflash2_lookup_explicit
                && opts.drafter == "dflash2"
                && opts.verify_cost_profile.is_none()
            {
                opts.dflash2_lookup = "hybrid".to_owned();
            }
            if opts.raw_gguf_explicit && (opts.pack_v3 || opts.derived_pack.is_some()) {
                return Err(CliError::Usage(
                    "--raw-gguf cannot be combined with --pack-v3 or --derived-pack".to_owned(),
                ));
            }
            if model == layout::ModelProfile::Qwen4
                && !opts.raw_gguf_explicit
                && (opts.pack_v3 || opts.derived_pack.is_some())
            {
                opts.raw_gguf = false;
            }
            if model == layout::ModelProfile::Qwen4
                && matches!(opts.drafter.as_str(), "mtp" | "dflash2")
            {
                if !output_packet_explicit {
                    opts.output_packet = 64;
                }
                if opts.output_packet == 64 && opts.first_output_packet.is_none() {
                    opts.first_output_packet = Some(8);
                }
            }
            if !parked_lanes_explicit && opts.shared_prefix_cache.unwrap_or(true) {
                // Four independent Flash-Next banks plus the prompt and
                // answer checkpoints exceed 4 GiB. This is a sub-budget
                // within the existing worker limit. Respect explicit caps.
                opts.parked_lanes_mib = if opts.live_forks
                    && model == layout::ModelProfile::FlashNext
                    && opts.context_length == 32_768
                {
                    5120
                } else {
                    SPEED_PRESET_PARKED_LANES_MIB
                };
            }
            serve::validate_worker_budget(&opts, model).map_err(CliError::Usage)?;
            Command::Serve(Box::new(opts))
        }
        "review" => {
            let mut opts = ReviewOptions::default();
            let mut i = 0usize;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                let mut value = |hint: &str| flag_value(rest, &mut i, flag, inline_val, hint);
                match flag {
                    "--clauses" => {
                        let v = value("requires a clauses JSON path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--clauses cannot be empty".to_owned()));
                        }
                        opts.clauses_path = Some(PathBuf::from(v));
                    }
                    "--document" => {
                        let v = value("requires a document file path (.md, .txt, .docx or .pdf)")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--document cannot be empty".to_owned()));
                        }
                        opts.document_path = Some(PathBuf::from(v));
                    }
                    "--corpus" => {
                        let v = value("requires a corpus JSON file or directory path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--corpus cannot be empty".to_owned()));
                        }
                        opts.corpus_path = Some(PathBuf::from(v));
                    }
                    "--rubric" => {
                        let v = value("requires a rubric policy JSON file path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--rubric cannot be empty".to_owned()));
                        }
                        opts.rubric_path = Some(PathBuf::from(v));
                    }
                    "--session" => {
                        let v = value("requires a session directory path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--session cannot be empty".to_owned()));
                        }
                        opts.session_dir = Some(PathBuf::from(v));
                    }
                    "--resume" => {
                        let v = value("requires an existing session directory path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage("--resume cannot be empty".to_owned()));
                        }
                        opts.resume_dir = Some(PathBuf::from(v));
                    }
                    "--legacy-history" => {
                        let v = value("requires a legacy request JSON path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage(
                                "--legacy-history cannot be empty".to_owned(),
                            ));
                        }
                        opts.legacy_history_path = Some(PathBuf::from(v));
                    }
                    "--verify-claims" => {
                        opts.verify_claims = Some(
                            match inline_val {
                                None => "deferred",
                                Some("auto") => "auto",
                                Some("audit") => "audit",
                                _ => {
                                    return Err(CliError::Usage(
                                        "use --verify-claims, --verify-claims=auto or --verify-claims=audit".into(),
                                    ));
                                }
                            }
                            .into(),
                        );
                    }
                    "--evidence-ledger" if inline_val.is_none() => {
                        if opts.explicit_mode == Some(review::session::ReviewMode::Stock) {
                            return Err(CliError::Usage(
                                "cannot combine --evidence-ledger and --no-evidence-ledger"
                                    .to_owned(),
                            ));
                        }
                        opts.explicit_mode = Some(review::session::ReviewMode::EvidenceLedger);
                    }
                    "--no-evidence-ledger" if inline_val.is_none() => {
                        if opts.explicit_mode == Some(review::session::ReviewMode::EvidenceLedger) {
                            return Err(CliError::Usage(
                                "cannot combine --evidence-ledger and --no-evidence-ledger"
                                    .to_owned(),
                            ));
                        }
                        opts.explicit_mode = Some(review::session::ReviewMode::Stock);
                    }
                    "--language" => {
                        let v = value("requires japanese, bilingual or english")?;
                        let Some(lang) = review::ledger::ReviewLanguage::parse(&v) else {
                            return Err(CliError::Usage(format!(
                                "invalid --language '{v}' (expected japanese, bilingual or english)"
                            )));
                        };
                        opts.language = Some(lang);
                    }
                    "--port" => {
                        let v = value("requires an integer in 1024..65535")?;
                        let port = v
                            .parse::<u16>()
                            .map_err(|_| CliError::Usage(format!("invalid --port integer: {v}")))?;
                        if port < 1024 {
                            return Err(CliError::Usage(
                                "--port must be between 1024 and 65535".to_owned(),
                            ));
                        }
                        opts.port = Some(port);
                    }
                    "--api-key-file" => {
                        let v = value("requires a file path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage(
                                "--api-key-file cannot be empty".to_owned(),
                            ));
                        }
                        opts.api_key_file = Some(PathBuf::from(v));
                    }
                    "--seed" => {
                        let v = value("requires a non-negative integer")?;
                        let s = v
                            .parse::<u64>()
                            .map_err(|_| CliError::Usage(format!("invalid --seed integer: {v}")))?;
                        opts.seed = Some(s);
                    }
                    "--temperature" => {
                        let v = value("requires a number in 0.0..=2.0")?;
                        let temp = v.parse::<f64>().map_err(|_| {
                            CliError::Usage(format!("invalid --temperature number: {v}"))
                        })?;
                        if !temp.is_finite() || !(0.0..=2.0).contains(&temp) {
                            return Err(CliError::Usage(
                                "--temperature must be between 0.0 and 2.0".to_owned(),
                            ));
                        }
                        opts.temperature = Some(temp);
                    }
                    "--top-p" => {
                        let v = value("requires a number in (0.0..=1.0]")?;
                        let tp = v
                            .parse::<f64>()
                            .map_err(|_| CliError::Usage(format!("invalid --top-p number: {v}")))?;
                        if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
                            return Err(CliError::Usage(
                                "--top-p must be in (0.0, 1.0]".to_owned(),
                            ));
                        }
                        opts.top_p = Some(tp);
                    }
                    "--top-k" => {
                        let v = value("requires a non-negative integer")?;
                        let tk = v.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --top-k integer: {v}"))
                        })?;
                        opts.top_k = Some(tk);
                    }
                    "--thinking-budget" => {
                        let v = value("requires an integer")?;
                        let tb = v.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --thinking-budget integer: {v}"))
                        })?;
                        opts.thinking_budget = Some(tb);
                    }
                    "--thinking-schedule" => {
                        let v = value("requires fixed or adaptive")?;
                        let Some(sched) = review::session::ThinkingSchedule::parse(&v) else {
                            return Err(CliError::Usage(format!(
                                "invalid --thinking-schedule '{v}' (expected fixed or adaptive)"
                            )));
                        };
                        opts.thinking_schedule = Some(sched);
                    }
                    "--export-docx" => {
                        let v = value("requires an output .docx file path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage(
                                "--export-docx cannot be empty".to_owned(),
                            ));
                        }
                        opts.export_docx_path = Some(PathBuf::from(v));
                    }
                    "--docx-track-changes" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(
                                "--docx-track-changes does not take a value".to_owned(),
                            ));
                        }
                        opts.docx_track_changes = true;
                    }
                    "--reasoning-effort" => {
                        let v = value("requires low, medium or high")?;
                        if !matches!(v.as_str(), "low" | "medium" | "high") {
                            return Err(CliError::Usage(format!(
                                "invalid --reasoning-effort '{v}' (expected low, medium or high)"
                            )));
                        }
                        opts.reasoning_effort = Some(v);
                    }
                    "--max-tokens" => {
                        let v = value("requires an integer in 1..65536")?;
                        let mt = v.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --max-tokens integer: {v}"))
                        })?;
                        if !(1..=65_536).contains(&mt) {
                            return Err(CliError::Usage(
                                "--max-tokens must be between 1 and 65536".to_owned(),
                            ));
                        }
                        opts.max_tokens = Some(mt);
                    }
                    "--max-rejections" => {
                        let v = value("requires an integer in 1..16")?;
                        let mr = v.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --max-rejections integer: {v}"))
                        })?;
                        if !(1..=16).contains(&mr) {
                            return Err(CliError::Usage(
                                "--max-rejections must be between 1 and 16".to_owned(),
                            ));
                        }
                        opts.max_rejections = mr;
                    }
                    "--warmup-request" => {
                        let v = value("requires a request JSON file path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage(
                                "--warmup-request cannot be empty".to_owned(),
                            ));
                        }
                        opts.warmup_request_path = Some(PathBuf::from(v));
                    }
                    "--warmup-count" => {
                        let v = value("requires an integer in 0..4")?;
                        let wc = v.parse::<u32>().map_err(|_| {
                            CliError::Usage(format!("invalid --warmup-count integer: {v}"))
                        })?;
                        if wc > 4 {
                            return Err(CliError::Usage(
                                "--warmup-count must be between 0 and 4".to_owned(),
                            ));
                        }
                        opts.warmup_count = wc;
                    }
                    "--no-stream" if inline_val.is_none() => {
                        opts.no_stream = true;
                    }
                    "--help" | "-h" if inline_val.is_none() => {
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Review),
                        });
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unrecognised review argument: {}",
                            rest[i]
                        )));
                    }
                }
                i += 1;
            }
            if opts.session_dir.is_some() && opts.resume_dir.is_some() {
                return Err(CliError::Usage(
                    "pass either --session <dir> or --resume <dir>, not both".to_owned(),
                ));
            }
            if opts.session_dir.is_none() && opts.resume_dir.is_none() {
                return Err(CliError::Usage(
                    "tokspur review requires --session <dir> or --resume <dir>".to_owned(),
                ));
            }
            if opts.clauses_path.is_some() && opts.document_path.is_some() {
                return Err(CliError::Usage(
                    "pass either --clauses <clauses.json> or --document <file>, not both"
                        .to_owned(),
                ));
            }
            if opts.resume_dir.is_none()
                && opts.clauses_path.is_none()
                && opts.document_path.is_none()
            {
                return Err(CliError::Usage(
                    "starting a review requires --clauses <clauses.json> or --document <file>"
                        .to_owned(),
                ));
            }
            if opts.warmup_count > 0 && opts.warmup_request_path.is_none() {
                return Err(CliError::Usage(
                    "--warmup-count requires --warmup-request <file>".to_owned(),
                ));
            }
            if opts.docx_track_changes && opts.export_docx_path.is_none() {
                return Err(CliError::Usage(
                    "--docx-track-changes requires --export-docx <file.docx>".to_owned(),
                ));
            }
            if opts.export_docx_path.is_some() {
                if opts.clauses_path.is_some() {
                    return Err(CliError::Usage(
                        "--export-docx requires a .docx source document (--document <file.docx>), not --clauses"
                            .to_owned(),
                    ));
                }
                if let Some(ref doc_path) = opts.document_path
                    && !doc_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("docx"))
                {
                    return Err(CliError::Usage(
                        "--export-docx requires a .docx input document (--document <file.docx>)"
                            .to_owned(),
                    ));
                }
            }
            Command::Review(Box::new(opts))
        }
        "mcp" => {
            let mut opts = mcp::McpOptions::default();
            let mut i = 0usize;
            while i < rest.len() {
                let (flag, inline_val) = split_inline_value(&rest[i]);
                let mut value = |hint: &str| flag_value(rest, &mut i, flag, inline_val, hint);
                match flag {
                    "--port" => {
                        let v = value("requires an integer in 1024..65535")?;
                        let port = v
                            .parse::<u16>()
                            .map_err(|_| CliError::Usage(format!("invalid --port integer: {v}")))?;
                        if port < 1024 {
                            return Err(CliError::Usage(
                                "--port must be between 1024 and 65535".to_owned(),
                            ));
                        }
                        opts.port = Some(port);
                    }
                    "--api-key-file" => {
                        let v = value("requires a file path")?;
                        if v.is_empty() {
                            return Err(CliError::Usage(
                                "--api-key-file cannot be empty".to_owned(),
                            ));
                        }
                        opts.api_key_file = Some(PathBuf::from(v));
                    }
                    "--help" | "-h" => {
                        if inline_val.is_some() {
                            return Err(CliError::Usage(format!("{flag} does not take a value")));
                        }
                        return Ok(CliArgs {
                            model,
                            state_root,
                            command: Command::PrintHelp(HelpTopic::Mcp),
                        });
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unrecognised mcp argument: {}",
                            rest[i]
                        )));
                    }
                }
                i += 1;
            }
            Command::Mcp(opts)
        }
        "pack" => {
            let Some(action) = rest.first().map(String::as_str) else {
                return Err(CliError::Usage(
                    "pack requires subcommand 'plan' or 'build'".to_owned(),
                ));
            };
            if matches!(action, "--help" | "-h") {
                return Ok(CliArgs {
                    model,
                    state_root,
                    command: Command::PrintHelp(HelpTopic::Pack),
                });
            }
            let pack_rest = &rest[1..];
            match action {
                "plan" => {
                    let mut target_dir = None;
                    let mut chunk_mib = None;
                    let mut format = PackFormat::V3;
                    let mut reserve_gb = 50.0f64;
                    let mut json = false;
                    let mut check = false;
                    let mut i = 0;
                    while i < pack_rest.len() {
                        let (flag, inline_val) = split_inline_value(&pack_rest[i]);
                        let mut value =
                            |hint: &str| flag_value(pack_rest, &mut i, flag, inline_val, hint);
                        match flag {
                            "--chunk-mib" => {
                                chunk_mib = Some(parse_chunk_mib(&value("requires an integer")?)?);
                            }
                            "--format" => {
                                format = PackFormat::parse(&value("requires v2 or v3")?)?;
                            }
                            "--target-dir" => {
                                target_dir = Some(PathBuf::from(value("requires a path")?));
                            }
                            "--reserve-gb" => {
                                reserve_gb = parse_nonnegative_gb(&value("requires a number")?)?;
                            }
                            "--json" if inline_val.is_none() => json = true,
                            "--check" if inline_val.is_none() => check = true,
                            "--help" | "-h" if inline_val.is_none() => {
                                return Ok(CliArgs {
                                    model,
                                    state_root,
                                    command: Command::PrintHelp(HelpTopic::PackPlan),
                                });
                            }
                            _ => {
                                return Err(CliError::Usage(format!(
                                    "unrecognised pack plan argument: {}",
                                    pack_rest[i]
                                )));
                            }
                        }
                        i += 1;
                    }
                    if model == layout::ModelProfile::Qwen4 && format == PackFormat::V2 {
                        return Err(CliError::Usage(
                            "Qwen4-35B-A3B supports Planar Pack v3 (--format v3) only".to_owned(),
                        ));
                    }
                    if chunk_mib.is_some() && format == PackFormat::V2 {
                        return Err(CliError::Usage(
                            "unrecognised pack plan argument: --chunk-mib".to_owned(),
                        ));
                    }
                    Command::PackPlan {
                        chunk_mib,
                        format,
                        target_dir,
                        reserve_gb,
                        json,
                        check,
                    }
                }
                "build" => {
                    let mut output = None;
                    let mut format = PackFormat::V3;
                    let mut reserve_gb = 50.0f64;
                    let mut chunk_mib = None;
                    let mut i = 0;
                    while i < pack_rest.len() {
                        let (flag, inline_val) = split_inline_value(&pack_rest[i]);
                        let mut value =
                            |hint: &str| flag_value(pack_rest, &mut i, flag, inline_val, hint);
                        match flag {
                            "--chunk-mib" => {
                                chunk_mib = Some(parse_chunk_mib(&value("requires an integer")?)?);
                            }
                            "--format" => {
                                format = PackFormat::parse(&value("requires v2 or v3")?)?;
                            }
                            "--output" => {
                                output = Some(PathBuf::from(value("requires a file path")?));
                            }
                            "--reserve-gb" => {
                                reserve_gb = parse_nonnegative_gb(&value("requires a number")?)?;
                            }
                            "--help" | "-h" if inline_val.is_none() => {
                                return Ok(CliArgs {
                                    model,
                                    state_root,
                                    command: Command::PrintHelp(HelpTopic::PackBuild),
                                });
                            }
                            _ => {
                                return Err(CliError::Usage(format!(
                                    "unrecognised pack build argument: {}",
                                    pack_rest[i]
                                )));
                            }
                        }
                        i += 1;
                    }
                    if model == layout::ModelProfile::Qwen4 && format == PackFormat::V2 {
                        return Err(CliError::Usage(
                            "Qwen4-35B-A3B supports Planar Pack v3 (--format v3) only".to_owned(),
                        ));
                    }
                    Command::PackBuild {
                        format,
                        output,
                        reserve_gb,
                        chunk_mib: chunk_mib.unwrap_or_else(|| format.default_chunk_mib()),
                    }
                }
                other => {
                    return Err(CliError::Usage(format!(
                        "unknown pack subcommand '{other}' (expected plan or build)"
                    )));
                }
            }
        }
        other => {
            return Err(CliError::Usage(format!("unknown subcommand '{other}'")));
        }
    };

    Ok(CliArgs {
        model,
        state_root,
        command,
    })
}

/// Splits `--flag=value` into the flag and its inline value. Any other argument is returned whole.
fn split_inline_value(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => (flag, Some(value)),
        _ => (arg, None),
    }
}

/// Returns a flag's value: the inline `--flag=value` part if present, otherwise the next argument.
fn flag_value(
    args: &[String],
    idx: &mut usize,
    flag: &str,
    inline: Option<&str>,
    hint: &str,
) -> Result<String, CliError> {
    if let Some(value) = inline {
        return Ok(value.to_owned());
    }
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| CliError::Usage(format!("{flag} {hint}")))
}

fn parse_chunk_mib(value: &str) -> Result<u64, CliError> {
    value
        .parse()
        .map_err(|_| CliError::Usage("invalid --chunk-mib integer".to_owned()))
}

fn parse_nonnegative_gb(raw: &str) -> Result<f64, CliError> {
    let val = raw
        .parse::<f64>()
        .map_err(|_| CliError::Usage(format!("invalid --reserve-gb number: {raw}")))?;
    if !val.is_finite() || val < 0.0 || val > 1_000_000.0 {
        return Err(CliError::Usage(
            "--reserve-gb must be a finite non-negative number".to_owned(),
        ));
    }
    Ok(val)
}

fn reject_extra_args(cmd: &str, rest: &[String]) -> Result<(), CliError> {
    if let Some(first) = rest.first() {
        return Err(CliError::Usage(format!(
            "unexpected argument '{first}' for {cmd}"
        )));
    }
    Ok(())
}

/// Executes a parsed `CliArgs` invocation, writing normal output to `out` and returning the process exit code.
pub fn execute(cli: CliArgs, out: &mut dyn Write) -> Result<i32, CliError> {
    match cli.command {
        Command::PrintVersion => {
            writeln!(out, "{VERSION}").map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            return Ok(0);
        }
        Command::PrintHelp(topic) => {
            out.write_all(topic.text().as_bytes())
                .map_err(|source| CliError::Io {
                    context: "stdout write failed".to_owned(),
                    source,
                })?;
            return Ok(0);
        }
        Command::CheckModelConfig(ref path) => return model_config::check_file(path, out),
        _ => {}
    }

    let layout = RuntimeLayout::for_model(cli.state_root.as_deref(), cli.model)?;

    match cli.command {
        Command::PrintVersion | Command::PrintHelp(_) | Command::CheckModelConfig(_) => Ok(0),
        Command::Plan => {
            let total_mem =
                tokspur_sys::host::effective_host_memsize_bytes().map_err(|source| {
                    CliError::Io {
                        context: "cannot query hw.memsize".to_owned(),
                        source,
                    }
                })?;
            let profile = read_json_file(&layout.hardware_profile_path_for_ram(total_mem))?;
            let formatted = format_pretty_sorted_json(&profile)?;
            out.write_all(&formatted).map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            Ok(0)
        }
        Command::VerifyBuild => {
            verify_build(&layout)?;
            writeln!(
                out,
                "Pinned build artefacts, system library links, Metal library and sources verified."
            )
            .map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            Ok(0)
        }
        Command::Key => ops::print_api_key(&layout, out),
        Command::Status { json, all_models } => {
            ops::print_status(cli.state_root.as_deref(), cli.model, !all_models, json, out)
        }
        Command::Stop {
            timeout_seconds,
            all_models,
        } => ops::stop_servers(
            cli.state_root.as_deref(),
            cli.model,
            !all_models,
            timeout_seconds,
            out,
        ),
        Command::Doctor => {
            let tokspur_base = layout.tokspur_base()?;
            let total_mem =
                tokspur_sys::host::effective_host_memsize_bytes().map_err(|source| {
                    CliError::Io {
                        context: "cannot query hw.memsize".to_owned(),
                        source,
                    }
                })?;
            let profile = read_json_file(&layout.hardware_profile_path_for_ram(total_mem))?;
            let default_port = profile
                .find("port")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .and_then(|p| u16::try_from(p).ok())
                .unwrap_or(18081);
            let targets = layout.resolve_launch_targets()?;
            let workers: Vec<Json> = inference_processes()?
                .into_iter()
                .map(|pid| {
                    Json::new_object([
                        ("pid", Json::integer(u64::try_from(pid).unwrap_or(0))),
                        ("runtime", Json::from("inference worker")),
                    ])
                })
                .collect();

            let summary = Json::new_object([
                ("host_memory_gib", Json::integer(total_mem / (1 << 30))),
                ("selected_model", Json::from(layout.model().cli_name())),
                ("model_licence", Json::from(layout.model().licence_name())),
                (
                    "selected_hardware_profile",
                    Json::from(layout.model().hardware_profile_for_ram(total_mem)),
                ),
                ("version", Json::from(VERSION)),
                ("cli_implementation", Json::from("rust")),
                ("layout", Json::from(layout.kind_name())),
                ("native_built", Json::from(targets.worker_bin.is_file())),
                ("server_built", Json::from(targets.server_bin.is_file())),
                (
                    "weights_adopted",
                    Json::from(tokspur_base.join("adoption.json").is_file()),
                ),
                (
                    "configured",
                    Json::from(tokspur_base.join("configured.json").is_file()),
                ),
                (
                    "default_port_available",
                    Json::from(port_available(default_port)),
                ),
                ("other_inference_workers", Json::Array(workers)),
            ]);
            let formatted = format_pretty_sorted_json(&summary)?;
            out.write_all(&formatted).map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            Ok(0)
        }
        Command::Pull(opts) => {
            pull_weights(&layout, &opts, out)?;
            Ok(0)
        }
        Command::Review(opts) => {
            if let RuntimeLayout::Staged(staged) = &layout
                && let Some(target_dir) = opts.session_dir.as_ref().or(opts.resume_dir.as_ref())
            {
                let absolute = std::path::absolute(target_dir).map_err(|source| CliError::Io {
                    context: "cannot resolve review session directory".to_owned(),
                    source,
                })?;
                layout::ensure_no_symlink_components(&absolute, "review session directory")?;
                if layout::at_or_below_directory(&absolute, &staged.package_dir)? {
                    return Err(CliError::Validation(
                        "review session directory must be outside the immutable package directory"
                            .to_owned(),
                    ));
                }
            }
            if let Some(ref export_path) = opts.export_docx_path {
                let absolute = std::path::absolute(export_path).map_err(|source| CliError::Io {
                    context: "cannot resolve export docx output".to_owned(),
                    source,
                })?;
                layout::ensure_no_symlink_components(&absolute, "export docx output")?;
                if let RuntimeLayout::Staged(staged) = &layout
                    && layout::at_or_below_directory(&absolute, &staged.package_dir)?
                {
                    return Err(CliError::Validation(
                        "export docx output must be outside the immutable package directory"
                            .to_owned(),
                    ));
                }
            }
            let _signal_guard = serve::SignalGuard::install()?;
            run_review(&layout, &opts, out)
        }
        Command::Mcp(opts) => {
            if let Some(ref key_file) = opts.api_key_file {
                let absolute = std::path::absolute(key_file).map_err(|source| CliError::Io {
                    context: "cannot resolve API key file".to_owned(),
                    source,
                })?;
                layout::ensure_no_symlink_components(&absolute, "API key file")?;
                if let RuntimeLayout::Staged(staged) = &layout
                    && layout::at_or_below_directory(&absolute, &staged.package_dir)?
                {
                    return Err(CliError::Validation(
                        "API key file must be outside the immutable package directory".to_owned(),
                    ));
                }
            }
            let stdin = std::io::stdin();
            let mut input = stdin.lock();
            crate::mcp::run_mcp_stdio(&opts, cli.state_root.as_deref(), &layout, &mut input, out)
        }
        Command::Adopt {
            target,
            draft,
            dflash2_dir,
            check_only,
        } => {
            if check_only {
                check_adopted_weights(&layout, out)?;
            } else {
                let (Some(t), Some(d)) = (target, draft) else {
                    return Err(CliError::Validation(
                        "Pass a model directory (tokspur adopt <dir>) or --target/--draft, or --check-only"
                            .to_owned(),
                    ));
                };
                adopt_weights_with_dflash2(&layout, &t, &d, dflash2_dir.as_deref(), out)?;
            }
            Ok(0)
        }
        Command::Configure { port } => {
            let resolved_port = if let Some(p) = port {
                p
            } else {
                let profile = read_json_file(&layout.hardware_profile_path())?;
                profile
                    .find("port")
                    .ok()
                    .flatten()
                    .and_then(|v| v.unsigned_integer().ok())
                    .and_then(|p| u32::try_from(p).ok())
                    .unwrap_or(18081)
            };
            configure_runtime(&layout, resolved_port, out)?;
            Ok(0)
        }
        Command::Serve(opts) => serve_foreground(&layout, &opts),
        Command::PackPlan {
            format,
            target_dir,
            chunk_mib,
            reserve_gb,
            json,
            check,
        } => {
            let default_base = layout.tokspur_base()?;
            if format == PackFormat::V3 {
                return pack_command::plan_v3(
                    &layout,
                    target_dir.as_deref(),
                    reserve_gb,
                    chunk_mib.unwrap_or_else(|| format.default_chunk_mib()),
                    json,
                    check,
                    out,
                );
            }
            let dir = target_dir.unwrap_or_else(|| {
                serve::default_derived_pack_path(&default_base, false)
                    .parent()
                    .unwrap_or(&default_base)
                    .to_path_buf()
            });
            let existing_pack = serve::default_derived_pack_path(&default_base, false);
            let existing_lanes =
                default_base.join("derived/lane-layout-v1/flash-next-lanes-v1.gguf");
            let reserve_bytes = (reserve_gb * (1024.0 * 1024.0 * 1024.0)) as u64;
            let plan = plan_static_pack(
                &dir,
                Some(&existing_pack),
                Some(&existing_lanes),
                reserve_bytes,
            )?;
            if json {
                let raw_summary = plan.summary_json()?;
                out.write_all(&raw_summary).map_err(|source| CliError::Io {
                    context: "stdout write failed".to_owned(),
                    source,
                })?;
                out.write_all(b"\n").map_err(|source| CliError::Io {
                    context: "stdout write failed".to_owned(),
                    source,
                })?;
            } else {
                writeln!(
                    out,
                    "=== Tokspur Pack Planner: tokspur-pack-v2 ===\nTensor count: {}\nPayload bytes: {}\nPlanned file bytes: {}\nPeak additional allocation: {}\nRequired reserve: {}\nAvailable disk space: {}\nBudget check status: {}\nBudget message: {}",
                    plan.tensors.len(),
                    plan.payload_bytes,
                    plan.planned_file_bytes,
                    plan.peak_additional_allocation,
                    plan.reserve_bytes,
                    plan.available_space,
                    if plan.budget_passed { "PASS" } else { "FAIL" },
                    plan.budget_message
                )
                .map_err(|source| CliError::Io {
                    context: "stdout write failed".to_owned(),
                    source,
                })?;
            }
            Ok(if !check || plan.budget_passed { 0 } else { 1 })
        }
        Command::PackBuild {
            format,
            output,
            reserve_gb,
            chunk_mib,
        } => {
            let tokspur_base = layout.tokspur_base()?;
            if let (RuntimeLayout::Staged(staged), Some(path)) = (&layout, &output) {
                let absolute = std::path::absolute(path).map_err(|source| CliError::Io {
                    context: "cannot resolve pack output".to_owned(),
                    source,
                })?;
                layout::ensure_no_symlink_components(&absolute, "pack output")?;
                if layout::at_or_below_directory(&absolute, &staged.package_dir)? {
                    return Err(CliError::Validation(
                        "pack output must be outside the immutable package directory".to_owned(),
                    ));
                }
            }
            let _lock = StateLock::acquire(&tokspur_base)?;
            if format == PackFormat::V3 {
                return pack_command::build_v3(
                    &layout,
                    output.as_deref(),
                    reserve_gb,
                    chunk_mib,
                    out,
                );
            }
            let (shard_paths, mtp_path) = pack_command::adopted_pack_sources(&layout)?;
            let mtp_path = mtp_path.ok_or_else(|| {
                CliError::Validation("adopted draft missing MTP sidecar".to_owned())
            })?;
            let out_path = if let Some(explicit) = output {
                explicit
            } else {
                let derived_dir = private_dir(&tokspur_base, Path::new("derived"))?;
                derived_dir.join(format.filename())
            };

            let source_models =
                ModelFiles::new(&shard_paths).map_err(tokspur_pack::PackError::Gguf)?;
            let mtp_models = ModelFiles::new(&[mtp_path]).map_err(tokspur_pack::PackError::Gguf)?;

            let reserve_bytes = if reserve_gb == 50.0 {
                DEFAULT_RESERVE_BYTES
            } else {
                (reserve_gb * (1024.0 * 1024.0 * 1024.0)) as u64
            };
            let chunk_bytes = chunk_mib.saturating_mul(1024 * 1024);

            let _signal_guard = serve::SignalGuard::install()?;
            let mut reported = std::time::Instant::now();
            let mut progress_output = std::io::stderr().lock();
            let built = build_derived_pack_with_progress(
                &source_models,
                Some(&mtp_models),
                &out_path,
                reserve_bytes,
                chunk_bytes,
                |written, total| {
                    if written == 0 || reported.elapsed().as_secs() >= 5 {
                        if writeln!(
                            progress_output,
                            "pack build: {written}/{total} bytes verified"
                        )
                        .is_err()
                        {
                            return false;
                        }
                        reported = std::time::Instant::now();
                    }
                    !tokspur_sys::stop_requested()
                },
            )?;
            let receipt = Json::new_object([
                ("recipe", Json::from(built.recipe)),
                ("version", Json::integer(u64::from(built.version))),
                ("tensor_count", Json::integer(built.tensors.len() as u64)),
                ("file_bytes", Json::integer(built.file_bytes)),
                ("data_offset", Json::integer(built.data_offset)),
                (
                    "output",
                    Json::from(out_path.to_string_lossy().into_owned()),
                ),
            ]);
            let formatted = format_pretty_sorted_json(&receipt)?;
            out.write_all(&formatted).map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::{SpeculativeAsset, build_carrier_flags, build_derived_pack_flags};

    #[test]
    fn pack_chunk_defaults_match_native_and_plan_accepts_v3_only_override() {
        for (format, expected) in [("v2", 4), ("v3", 16)] {
            let Command::PackBuild { chunk_mib, .. } =
                parse_args(["pack", "build", "--format", format])
                    .unwrap()
                    .command
            else {
                panic!("expected build")
            };
            assert_eq!(chunk_mib, expected);
        }
        assert!(parse_args(["pack", "plan", "--format", "v2", "--chunk-mib", "2"]).is_err());
        assert!(matches!(
            parse_args(["pack", "plan", "--chunk-mib", "2", "--format", "v3"])
                .unwrap()
                .command,
            Command::PackPlan {
                chunk_mib: Some(2),
                ..
            }
        ));
    }

    #[test]
    fn qwen4_drafters_use_their_verified_assets_and_qualified_verifiers() {
        let path = std::path::Path::new("/verified");
        for (name, asset, option, verifier) in [
            (
                "mtp",
                serve::SpeculativeAsset::Qwen4Mtp(path),
                "--native-mtp-sidecar",
                "on",
            ),
            (
                "dflash2",
                serve::SpeculativeAsset::Qwen4DFlash2(path),
                "--native-dflash2-dir",
                "on",
            ),
        ] {
            let mut args = vec!["--model", "qwen4", "serve", "--drafter", name];
            if name == "dflash2" {
                args.extend(["--dflash2-dir", "/verified"]);
            }
            let parsed = parse_args(args).unwrap();
            let Command::Serve(opts) = parsed.command else {
                panic!("expected serve")
            };
            let flags = serve::build_carrier_flags_with_metal4(&opts, asset, path, true).unwrap();
            assert!(flags.windows(2).any(|pair| pair == [option, "/verified"]));
            assert!(
                flags
                    .windows(2)
                    .any(|pair| pair == ["--native-verify-nax", verifier])
            );
            for (flag, value) in [
                ("--native-prefill-input512", "on"),
                ("--native-known-token-capacity", "512"),
                ("--native-prefill-dense", "nax"),
                ("--native-prefill-grouped", "f32"),
                ("--native-prefill-final-logits", "on"),
                ("--native-prefill-hc-rows", "on"),
                ("--native-hc-consumer-fused", "on"),
                ("--native-ple-overlap", "on"),
            ] {
                assert!(flags.windows(2).any(|pair| pair == [flag, value]));
            }
            if name == "dflash2" {
                for (flag, value) in [
                    ("--native-verify-nax-m8", "on"),
                    ("--native-verify-hc-gdn-fused", "on"),
                    ("--native-logit-topk", "on"),
                ] {
                    assert!(flags.windows(2).any(|pair| pair == [flag, value]));
                }
                assert!(
                    flags
                        .windows(2)
                        .any(|pair| pair == ["--native-dflash2-max-drafts", "7"])
                );
            }
        }
        let parsed = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/verified",
            "--dflash2-max-drafts",
            "2",
        ])
        .unwrap();
        let Command::Serve(opts) = parsed.command else {
            panic!("expected serve")
        };
        let flags =
            serve::build_carrier_flags(&opts, serve::SpeculativeAsset::Qwen4DFlash2(path), path)
                .unwrap();
        assert!(
            flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-max-drafts", "2"])
        );
        let parsed = parse_args(["--model", "qwen4", "pull", "--all"]).unwrap();
        let Command::Pull(opts) = parsed.command else {
            panic!("expected pull")
        };
        assert!(opts.mtp && opts.dflash2);
    }

    #[test]
    fn qwen4_selection_is_isolated_and_uses_direct_decoding() {
        for args in [
            vec!["--model", "qwen4", "serve"],
            vec!["serve", "--model=Qwen4-35B-A3B", "--drafter", "off"],
        ] {
            let parsed = parse_args(args).unwrap();
            assert_eq!(parsed.model, layout::ModelProfile::Qwen4);
            let Command::Serve(opts) = parsed.command else {
                panic!("expected serve")
            };
            assert!(opts.raw_gguf);
            assert_eq!(opts.drafter, "off");
            assert!(
                serve::build_carrier_flags(
                    &opts,
                    serve::SpeculativeAsset::Off,
                    std::path::Path::new("/unused")
                )
                .is_ok()
            );
        }
        let Command::Serve(ssd) =
            parse_args(["--model", "qwen4", "serve", "--checkpoint-cap-gib", "8.0"])
                .unwrap()
                .command
        else {
            panic!("expected serve")
        };
        for asset in [
            serve::SpeculativeAsset::Off,
            serve::SpeculativeAsset::Qwen4DFlash2(std::path::Path::new("/tmp/df")),
        ] {
            let mut opts = (*ssd).clone();
            if asset != serve::SpeculativeAsset::Off {
                opts.drafter = "dflash2".into();
                opts.dflash2_dir = Some("/tmp/df".into());
            }
            let flags =
                serve::build_carrier_flags(&opts, asset, std::path::Path::new("/tmp/state"))
                    .unwrap();
            assert!(
                flags
                    .windows(2)
                    .any(|pair| pair == ["--checkpoint-cap-gib", "8"])
            );
        }
        assert!(parse_args(["--model", "qwen4", "serve", "--speed-preset"]).is_ok());
        assert!(parse_args(["--model", "qwen4", "serve", "--drafter", "dflash2"]).is_ok());
        assert!(
            parse_args([
                "--model",
                "qwen4",
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-max-drafts",
                "8"
            ])
            .is_err()
        );
        assert!(parse_args(["serve", "--drafter", "off"]).is_err());
    }

    #[test]
    fn pack_v3_is_the_default_and_format_is_explicit() {
        for action in ["plan", "build"] {
            let implicit = parse_args(["pack", action]).unwrap();
            assert_eq!(
                parse_args(["pack", action, "--format", "v3"]).unwrap(),
                implicit
            );
            assert_ne!(
                parse_args(["pack", action, "--format", "v2"]).unwrap(),
                implicit
            );
            assert!(parse_args(["pack", action, "--format"]).is_err());
            assert!(parse_args(["pack", action, "--format", "v4"]).is_err());
        }
    }

    #[test]
    fn checkpoint_settings_without_a_positive_capacity_are_refused() {
        let options = |args: &[&str]| {
            let Command::Serve(opts) = parse_args(args.iter().copied()).unwrap().command else {
                panic!("expected Serve");
            };
            opts
        };
        // The default capacity is 0, and an explicit default value still counts as given.
        for (args, flag) in [
            (
                &["serve", "--checkpoint-dir", "/tmp/checkpoints"][..],
                "--checkpoint-dir",
            ),
            (
                &["serve", "--checkpoint-policy", "recompute-cost"][..],
                "--checkpoint-policy",
            ),
            (
                &["serve", "--checkpoint-ssd-floor-gib", "20"][..],
                "--checkpoint-floor-gib",
            ),
            (
                &[
                    "serve",
                    "--checkpoint-cap-gib",
                    "0",
                    "--checkpoint-policy=lru",
                ][..],
                "--checkpoint-policy",
            ),
        ] {
            let error = serve::validate_serve_options(&options(args)).unwrap_err();
            assert!(matches!(error, CliError::Validation(_)), "{args:?}");
            assert_eq!(
                error.to_string(),
                format!("{flag} has no effect unless --checkpoint-cap-gib is greater than 0")
            );
        }
        serve::validate_serve_options(&options(&["serve"])).unwrap();
        serve::validate_serve_options(&options(&["serve", "--checkpoint-cap-gib", "0"])).unwrap();

        // With a capacity, unset settings take their defaults.
        let flags = build_carrier_flags(
            &options(&["serve", "--checkpoint-cap-gib", "4"]),
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        for pair in [
            ["--checkpoint-floor-gib", "20"],
            ["--checkpoint-dir", "/tmp/state/checkpoints"],
            ["--checkpoint-policy", "recompute-cost"],
        ] {
            assert!(flags.windows(2).any(|window| window == pair), "{pair:?}");
        }
    }

    #[test]
    fn checkpoint_dir_rejects_symlinks_and_accepts_clean_paths() {
        let base = std::fs::canonicalize(std::env::temp_dir())
            .unwrap()
            .join(format!("tokspur-ckpt-symlink-test-{}", std::process::id()));
        let _cleanup = std::fs::remove_dir_all(&base);
        let real_dir = base.join("real_ckpt");
        std::fs::create_dir_all(&real_dir).unwrap();
        let sym_dir = base.join("sym_ckpt");
        std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();

        let build_with_dir = |ckpt: &Path| {
            let ckpt_str = ckpt.to_str().unwrap();
            let Command::Serve(opts) = parse_args([
                "serve",
                "--checkpoint-cap-gib",
                "2.0",
                "--checkpoint-dir",
                ckpt_str,
            ])
            .unwrap()
            .command
            else {
                panic!("expected Serve");
            };
            build_carrier_flags(
                &opts,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                &base,
            )
        };

        let sym_err = build_with_dir(&sym_dir).unwrap_err();
        assert_eq!(
            sym_err.to_string(),
            "checkpoint directory must not traverse symlinks"
        );
        let nested_sym_err = build_with_dir(&sym_dir.join("nested")).unwrap_err();
        assert_eq!(
            nested_sym_err.to_string(),
            "checkpoint directory must not traverse symlinks"
        );
        let rel_err = build_with_dir(Path::new("../escape")).unwrap_err();
        assert_eq!(
            rel_err.to_string(),
            "checkpoint directory must not contain relative traversal components"
        );

        let clean_nested = real_dir.join("nested");
        let ok_flags = build_with_dir(&clean_nested).unwrap();
        assert!(
            ok_flags
                .windows(2)
                .any(|w| { w[0] == "--checkpoint-dir" && w[1] == clean_nested.to_str().unwrap() })
        );

        let _cleanup_after = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn configure_and_pack_accept_inline_flag_values() {
        for (inline, spaced) in [
            (
                vec!["configure", "--port=18081"],
                vec!["configure", "--port", "18081"],
            ),
            (
                vec![
                    "pack",
                    "plan",
                    "--format=v3",
                    "--chunk-mib=2",
                    "--target-dir=/tmp/plan",
                    "--reserve-gb=1.5",
                    "--json",
                ],
                vec![
                    "pack",
                    "plan",
                    "--format",
                    "v3",
                    "--chunk-mib",
                    "2",
                    "--target-dir",
                    "/tmp/plan",
                    "--reserve-gb",
                    "1.5",
                    "--json",
                ],
            ),
            (
                vec![
                    "pack",
                    "build",
                    "--format=v2",
                    "--chunk-mib=8",
                    "--output=/tmp/out.gguf",
                    "--reserve-gb=2",
                ],
                vec![
                    "pack",
                    "build",
                    "--format",
                    "v2",
                    "--chunk-mib",
                    "8",
                    "--output",
                    "/tmp/out.gguf",
                    "--reserve-gb",
                    "2",
                ],
            ),
        ] {
            assert_eq!(parse_args(inline).unwrap(), parse_args(spaced).unwrap());
        }
        assert_eq!(
            parse_args(["configure", "--port=18081"]).unwrap().command,
            Command::Configure { port: Some(18081) }
        );
        // A value on a flag that takes none is refused, and the refusal names the whole argument.
        for (args, expected) in [
            (
                vec!["configure", "--bogus=1"],
                "unrecognised configure argument: --bogus=1",
            ),
            (
                vec!["pack", "plan", "--json=1"],
                "unrecognised pack plan argument: --json=1",
            ),
            (
                vec!["pack", "build", "--help=1"],
                "unrecognised pack build argument: --help=1",
            ),
            (vec!["configure", "--port="], "invalid --port integer: "),
            (
                vec!["pack", "plan", "--format="],
                "--format requires v2 or v3",
            ),
        ] {
            assert_eq!(parse_args(args).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn cli_args_and_serve_options_redact_paths_in_debug() {
        let parsed = parse_args([
            "--state-root",
            "/Users/secret/state-root",
            "serve",
            "--checkpoint-dir",
            "/Users/secret/ckpt-dir",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/Users/secret/dflash2-dir",
        ])
        .unwrap();
        let dbg = format!("{parsed:?}");
        assert!(!dbg.contains("secret"), "leaked path in Debug: {dbg}");
        assert!(dbg.contains("[redacted]"));

        let asset_dbg = format!(
            "{:?} {:?}",
            SpeculativeAsset::MtpSidecar(Path::new("/Users/secret/mtp.gguf")),
            SpeculativeAsset::DFlash2Dir(Path::new("/Users/secret/dflash2")),
        );
        assert!(
            !asset_dbg.contains("secret"),
            "leaked speculative asset path in Debug: {asset_dbg}"
        );

        let adopt = parse_args([
            "adopt",
            "--target",
            "/Users/secret/target",
            "--draft",
            "/Users/secret/draft",
        ])
        .unwrap();
        assert!(!format!("{adopt:?}").contains("secret"));
    }

    #[test]
    fn serve_options_default_and_opt_in_flags_match_python_cli() {
        let default_cli = parse_args(["serve"]).unwrap();
        let Command::Serve(default_opts) = default_cli.command else {
            panic!("expected Serve");
        };
        let pack = Path::new("/tmp/derived/tokspur-pack-v2.asa.gguf");
        let sidecar = Path::new("/tmp/draft/mtp.gguf");
        let dflash2 = Path::new("/tmp/draft/dflash2");
        let state = Path::new("/tmp/state");
        assert_eq!(
            build_derived_pack_flags(&default_opts, pack),
            vec![
                "--derived-pack",
                "/tmp/derived/tokspur-pack-v2.asa.gguf",
                "--derived-pack-auth-workers",
                "16",
            ]
        );
        let default_carrier =
            build_carrier_flags(&default_opts, SpeculativeAsset::MtpSidecar(sidecar), state)
                .unwrap();
        for pair in [
            ["--native-mtp-sidecar", "/tmp/draft/mtp.gguf"],
            ["--native-mtp-depth", "2"],
            ["--native-mtp-draft-attention", "tiled128"],
            ["--native-mtp-output-packet", "8"],
            ["--native-known-token-capacity", "2048"],
            ["--native-prefill-dense", "f32-staged"],
            ["--native-prefill-grouped", "f32"],
            ["--native-gdn-ported", "off"],
            ["--native-prefill-router-window", "off"],
            ["--native-prefill-hc-down-window", "off"],
            ["--native-qsa-sparse", "off"],
            ["--native-concurrent-dispatch", "on"],
            ["--native-prefill-swizzle", "on"],
            ["--native-qsa-prefill-fused", "on"],
            ["--native-hc-consumer-fused", "on"],
            ["--native-ple-overlap", "on"],
            ["--shared-prefix-cache", "on"],
            ["--native-parked-lanes-mib", "4096"],
            ["--native-mtp-lookup", "hybrid"],
            ["--tool-enum-validation", "strict"],
        ] {
            assert!(
                default_carrier.windows(2).any(|w| w == pair),
                "missing default pair {pair:?} in {default_carrier:?}"
            );
        }
        for opt_in_only in [
            "--native-q8-gemv-rg4",
            "--native-q8-three-msg",
            "--native-prefill-multiseg",
            "--native-raw-decode",
            "--native-verify-nax",
            "--native-verify-nax-m8",
            "--native-dflash2-verify-rows",
            "--native-drafter",
            "--native-mtp-draft-slice",
            "--native-mtp-lookup-match",
            "--overlap-prefill",
            "--private-prefix-trace",
            "--telemetry-stdout",
        ] {
            assert!(
                !default_carrier.iter().any(|f| f == opt_in_only),
                "unexpected opt-in flag {opt_in_only} in default carrier: {default_carrier:?}"
            );
        }

        // Verify explicit opt-out flags disable every default-on exact optimisation.
        let opt_out = parse_args([
            "serve",
            "--known-token-capacity=512",
            "--no-concurrent-dispatch",
            "--q8-gemv-rg4=off",
            "--q8-three-msg",
            "off",
            "--no-prefill-multiseg",
            "--no-prefill-swizzle",
            "--no-qsa-prefill-fused",
            "--no-hc-consumer-fused",
            "--no-ple-overlap",
            "--no-shared-prefix-cache",
            "--checkpoint-cap-gib",
            "0",
        ])
        .unwrap();
        let Command::Serve(opt_out_opts) = opt_out.command else {
            panic!("expected Serve");
        };
        let opt_out_carrier =
            build_carrier_flags(&opt_out_opts, SpeculativeAsset::MtpSidecar(sidecar), state)
                .unwrap();
        assert!(
            opt_out_carrier
                .windows(2)
                .any(|w| w == ["--native-known-token-capacity", "512"])
        );
        for disabled in [
            "--native-concurrent-dispatch",
            "--native-q8-gemv-rg4",
            "--native-q8-three-msg",
            "--native-prefill-multiseg",
            "--native-prefill-swizzle",
            "--native-qsa-prefill-fused",
            "--native-hc-consumer-fused",
            "--native-ple-overlap",
            "--checkpoint-ssd",
        ] {
            assert!(
                !opt_out_carrier.iter().any(|f| f == disabled),
                "opt-out failed to disable {disabled}: {opt_out_carrier:?}"
            );
        }
        assert!(
            opt_out_carrier
                .windows(2)
                .any(|w| w == ["--shared-prefix-cache", "off"])
        );
        assert!(
            opt_out_carrier
                .windows(2)
                .any(|w| w == ["--native-parked-lanes-mib", "0"])
        );

        let park_zero = parse_args(["serve", "--parked-lanes-mib", "0"]).unwrap();
        let Command::Serve(park_zero_opts) = park_zero.command else {
            panic!("expected Serve");
        };
        let park_zero_carrier = build_carrier_flags(
            &park_zero_opts,
            SpeculativeAsset::MtpSidecar(sidecar),
            state,
        )
        .unwrap();
        assert!(
            park_zero_carrier
                .windows(2)
                .any(|w| w == ["--shared-prefix-cache", "on"])
        );
        assert!(
            park_zero_carrier
                .windows(2)
                .any(|w| w == ["--native-parked-lanes-mib", "0"])
        );

        let opt_in = parse_args([
            "serve",
            "--derived-pack-trust-mode",
            "local-seal",
            "--output-packet",
            "64",
            "--prefill-grouped",
            "auto",
            "--known-token-capacity",
            "2048",
            "--mtp-draft-slice",
            "--q8-gemv-rg4",
            "wide",
            "--q8-three-msg",
            "wide",
            "--mtp-lookup",
            "hybrid",
            "--mtp-lookup-match",
            "4",
            "--tool-enum-validation",
            "executor",
            "--private-prefix-trace",
            "--telemetry-stdout",
            "--checkpoint-cap-gib",
            "4.0",
            "--checkpoint-floor-gib",
            "25.0",
            "--checkpoint-policy",
            "lru",
            "--overlap-prefill",
        ])
        .unwrap();
        let Command::Serve(opts) = opt_in.command else {
            panic!("expected Serve");
        };
        assert_eq!(
            build_derived_pack_flags(&opts, pack),
            vec![
                "--derived-pack",
                "/tmp/derived/tokspur-pack-v2.asa.gguf",
                "--derived-pack-auth-workers",
                "16",
                "--derived-pack-trust-mode",
                "local-seal",
            ]
        );
        let carrier =
            build_carrier_flags(&opts, SpeculativeAsset::MtpSidecar(sidecar), state).unwrap();
        for pair in [
            ["--native-mtp-output-packet", "64"],
            ["--native-known-token-capacity", "2048"],
            ["--native-mtp-draft-slice", "on"],
            ["--native-prefill-grouped", "auto"],
            ["--native-concurrent-dispatch", "on"],
            ["--native-q8-gemv-rg4", "wide"],
            ["--native-q8-three-msg", "wide"],
            ["--native-mtp-lookup", "hybrid"],
            ["--native-mtp-lookup-match", "4"],
            ["--tool-enum-validation", "executor"],
            ["--private-prefix-trace", "on"],
            ["--telemetry-stdout", "on"],
            ["--checkpoint-ssd", "on"],
            ["--checkpoint-cap-gib", "4"],
            ["--checkpoint-floor-gib", "25"],
            ["--checkpoint-dir", "/tmp/state/checkpoints"],
            ["--checkpoint-policy", "lru"],
            ["--overlap-prefill", "on"],
        ] {
            assert!(
                carrier.windows(2).any(|w| w == pair),
                "missing pair {pair:?} in {carrier:?}"
            );
        }

        // DFlash2 enables shared prefix cache, parked lanes, deferred context and hybrid lookup by default; SSD checkpoints remain opt-in.
        let nax_dflash2 = parse_args([
            "serve",
            "--prefill-dense",
            "nax",
            "--prefill-grouped",
            "nax",
            "--verify-nax",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/draft/dflash2",
        ])
        .unwrap();
        let Command::Serve(dflash2_opts) = nax_dflash2.command else {
            panic!("expected Serve");
        };
        let dflash2_carrier =
            build_carrier_flags(&dflash2_opts, SpeculativeAsset::DFlash2Dir(dflash2), state)
                .unwrap();
        for pair in [
            ["--native-drafter", "dflash2"],
            ["--native-dflash2-dir", "/tmp/draft/dflash2"],
            ["--native-mtp-depth", "7"],
            ["--native-mtp-draft-attention", "split16"],
            ["--native-prefill-dense", "nax"],
            ["--native-prefill-grouped", "nax"],
            ["--native-verify-nax", "on"],
            ["--shared-prefix-cache", "on"],
            ["--native-parked-lanes-mib", "4096"],
            ["--native-dflash2-defer-context", "on"],
            ["--native-dflash2-lookup", "hybrid"],
        ] {
            assert!(
                dflash2_carrier.windows(2).any(|w| w == pair),
                "missing DFlash2/NAX pair {pair:?} in {dflash2_carrier:?}"
            );
        }
        assert!(!dflash2_carrier.iter().any(|f| f == "--checkpoint-ssd"));

        let mut cached_dflash2 = dflash2_opts.clone();
        cached_dflash2.shared_prefix_cache = Some(true);
        cached_dflash2.checkpoint_cap_gib = Some(4.0);
        cached_dflash2.dflash2_lookup = "hybrid".to_owned();
        cached_dflash2.dflash2_lookup_match = Some(4);
        let flags = build_carrier_flags(
            &cached_dflash2,
            SpeculativeAsset::DFlash2Dir(dflash2),
            state,
        )
        .unwrap();
        for pair in [
            ["--shared-prefix-cache", "on"],
            ["--checkpoint-ssd", "on"],
            ["--checkpoint-cap-gib", "4"],
            ["--native-dflash2-lookup", "hybrid"],
            ["--native-dflash2-lookup-match", "4"],
        ] {
            assert!(flags.windows(2).any(|window| window == pair));
        }

        // Verify cross-flag incompatibilities are rejected cleanly.
        for bad_args in [
            vec!["serve", "--drafter", "dflash2"],
            vec!["serve", "--dflash2-dir", "/tmp/draft/dflash2"],
            vec![
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/draft/dflash2",
                "--mtp-draft-slice",
            ],
            vec![
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/draft/dflash2",
                "--mtp-lookup",
                "bypass",
            ],
            vec!["serve", "--dflash2-lookup", "hybrid"],
            vec!["serve", "--dflash2-lookup-match", "4"],
            vec!["serve", "--prefill-grouped", "serial"],
            vec![
                "serve",
                "--prefill-dense",
                "f32",
                "--prefill-grouped",
                "nax",
            ],
        ] {
            let parsed_bad = parse_args(bad_args.clone()).unwrap();
            let Command::Serve(bad_opts) = parsed_bad.command else {
                panic!("expected Serve");
            };
            let asset = if bad_opts.drafter == "dflash2" {
                SpeculativeAsset::DFlash2Dir(dflash2)
            } else {
                SpeculativeAsset::MtpSidecar(sidecar)
            };
            assert!(
                build_carrier_flags(&bad_opts, asset, state).is_err(),
                "expected incompatible flags {bad_args:?} to be rejected"
            );
        }

        let raw_cli = parse_args(["serve", "--raw-gguf"]).unwrap();
        let Command::Serve(raw_opts) = raw_cli.command else {
            panic!("expected Serve");
        };
        assert!(build_derived_pack_flags(&raw_opts, pack).is_empty());
        let raw_carrier =
            build_carrier_flags(&raw_opts, SpeculativeAsset::MtpSidecar(sidecar), state).unwrap();
        assert!(
            raw_carrier
                .windows(2)
                .any(|w| w == ["--native-raw-decode", "on"])
        );
    }

    #[test]
    fn subcommand_help_prints_subcommand_flags() {
        let serve_help = parse_args(["serve", "--help"]).unwrap();
        assert_eq!(serve_help.command, Command::PrintHelp(HelpTopic::Serve));
        let mut out = Vec::new();
        assert_eq!(execute(serve_help, &mut out).unwrap(), 0);
        let text = String::from_utf8(out).unwrap();
        for expected in [
            "--raw-gguf",
            "--derived-pack-trust-mode",
            "local-seal",
            "--output-packet",
            "--prefill-dense",
            "--prefill-grouped",
            "--known-token-capacity",
            "--mtp-draft-slice",
            "--no-mtp-draft-slice",
            "--native-mtp-draft-slice",
            "--verify-nax",
            "--no-verify-nax",
            "--native-verify-nax",
            "--drafter",
            "--dflash2-dir",
            "--concurrent-dispatch",
            "--no-concurrent-dispatch",
            "--q8-gemv-rg4",
            "--q8-three-msg",
            "--prefill-multiseg",
            "--prefill-swizzle",
            "--qsa-prefill-fused",
            "--hc-consumer-fused",
            "--ple-overlap",
            "--shared-prefix-cache",
            "--mtp-lookup",
            "--mtp-lookup-match",
            "--dflash2-lookup",
            "--dflash2-lookup-match",
            "--dflash2-variant",
            "--tool-enum-validation",
            "--private-prefix-trace",
            "--telemetry-stdout",
            "--checkpoint-dir",
            "--checkpoint-cap-gib",
            "--checkpoint-floor-gib",
            "--checkpoint-policy",
            "--overlap-prefill",
            "--drain-timeouts-ms",
        ] {
            assert!(
                text.contains(expected),
                "missing '{expected}' in serve --help: {text}"
            );
        }

        for (args, expected_topic, marker) in [
            (vec!["--help"], HelpTopic::General, "commands:"),
            (vec!["doctor", "-h"], HelpTopic::Doctor, "doctor"),
            (vec!["adopt", "--help"], HelpTopic::Adopt, "--check-only"),
            (vec!["configure", "-h"], HelpTopic::Configure, "--port"),
            (vec!["plan", "--help"], HelpTopic::Plan, "plan"),
            (
                vec!["verify-build", "--help"],
                HelpTopic::VerifyBuild,
                "verify-build",
            ),
            (vec!["pack", "--help"], HelpTopic::Pack, "subcommands:"),
            (
                vec!["pack", "plan", "--help"],
                HelpTopic::PackPlan,
                "--reserve-gb",
            ),
            (
                vec!["pack", "build", "-h"],
                HelpTopic::PackBuild,
                "--chunk-mib",
            ),
        ] {
            let parsed = parse_args(args).unwrap();
            assert_eq!(parsed.command, Command::PrintHelp(expected_topic));
            let mut buf = Vec::new();
            assert_eq!(execute(parsed, &mut buf).unwrap(), 0);
            let rendered = String::from_utf8(buf).unwrap();
            assert!(rendered.contains(marker));
        }
    }

    #[test]
    fn native_sync_selectors_are_opt_in_typed_and_forwarded() {
        use crate::serve::build_carrier_flags;
        let Command::Serve(defaults) = parse_args(["serve"]).unwrap().command else {
            panic!("expected serve")
        };
        assert_eq!(defaults.host_logit_views, None);
        assert_eq!(defaults.dflash2_defer_context, None);
        let default_flags = build_carrier_flags(
            &defaults,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        for flag in [
            "--native-host-logit-views",
            "--native-dflash2-defer-context",
        ] {
            assert!(!default_flags.iter().any(|word| word == flag));
            for value in ["off", "on"] {
                let Command::Serve(opts) = parse_args(["serve", flag, value]).unwrap().command
                else {
                    panic!("expected serve")
                };
                let selected = if flag == "--native-host-logit-views" {
                    opts.host_logit_views
                } else {
                    opts.dflash2_defer_context
                };
                assert_eq!(selected, Some(value == "on"));
                let inline = format!("{flag}={value}");
                assert_eq!(
                    parse_args(["serve", inline.as_str()]).unwrap().command,
                    Command::Serve(opts.clone())
                );
                let forwarded = build_carrier_flags(
                    &opts,
                    SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                    Path::new("/tmp/state"),
                )
                .unwrap();
                assert!(forwarded.windows(2).any(|pair| pair == [flag, value]));
            }
            for value in ["true", "false", "1", "", "auto"] {
                assert!(matches!(
                    parse_args(["serve", flag, value]),
                    Err(CliError::Usage(_))
                ));
            }
            assert!(matches!(
                parse_args(["serve", flag]),
                Err(CliError::Usage(_))
            ));
        }
    }

    #[test]
    fn known_token_capacity_admits_1024() {
        for cap in ["512", "1024", "2048"] {
            let parsed = parse_args(["serve", "--known-token-capacity", cap]).unwrap();
            let Command::Serve(opts) = parsed.command else {
                panic!("expected Serve");
            };
            assert_eq!(opts.known_token_capacity, cap.parse::<u32>().unwrap());
            let flags = build_carrier_flags(
                &opts,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                Path::new("/tmp/state"),
            )
            .unwrap();
            assert!(
                flags
                    .windows(2)
                    .any(|pair| pair == ["--native-known-token-capacity", cap])
            );
        }
        let err = parse_args(["serve", "--known-token-capacity", "256"]).unwrap_err();
        assert!(matches!(err, CliError::Usage(_)));
    }

    #[test]
    fn verify_nax_m8_enables_fused_verification_without_separate_nax_flag() {
        for args in [
            &[
                "serve",
                "--verify-nax-m8",
                "--native-verify-hc-gdn-fused",
                "on",
            ][..],
            &[
                "serve",
                "--speed-preset",
                "--no-verify-nax",
                "--verify-nax-m8",
            ][..],
            &[
                "serve",
                "--verify-nax-m8",
                "--native-verify-nax",
                "off",
                "--native-verify-hc-gdn-fused",
                "on",
            ][..],
        ] {
            let Command::Serve(opts) = parse_args(args.iter().copied()).unwrap().command else {
                panic!("expected Serve");
            };
            assert!(!opts.verify_nax);
            assert!(opts.verify_nax_m8);
            assert_eq!(opts.verify_hc_gdn_fused, Some(true));
            let flags = build_carrier_flags(
                &opts,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                Path::new("/tmp/state"),
            )
            .unwrap();
            for flag in [
                "--native-verify-nax",
                "--native-verify-nax-m8",
                "--native-verify-hc-gdn-fused",
            ] {
                assert!(flags.windows(2).any(|pair| pair == [flag, "on"]));
            }
        }
    }

    #[test]
    fn dflash2_verify_rows_are_forwarded_and_refused_for_mtp() {
        for mode in ["all", "auto", "budget"] {
            for flag in ["--native-dflash2-verify-rows", "--dflash2-verify-rows"] {
                let Command::Serve(opts) = parse_args([
                    "serve",
                    "--drafter",
                    "dflash2",
                    "--dflash2-dir",
                    "/tmp/dflash2",
                    flag,
                    mode,
                ])
                .unwrap()
                .command
                else {
                    panic!("expected Serve");
                };
                let flags = build_carrier_flags(
                    &opts,
                    SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
                    Path::new("/tmp/state"),
                )
                .unwrap();
                assert!(
                    flags
                        .windows(2)
                        .any(|pair| pair == ["--native-dflash2-verify-rows", mode])
                );
            }

            let Command::Serve(mtp_opts) =
                parse_args(["serve", "--native-dflash2-verify-rows", mode])
                    .unwrap()
                    .command
            else {
                panic!("expected Serve");
            };
            let error = build_carrier_flags(
                &mtp_opts,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                Path::new("/tmp/state"),
            )
            .unwrap_err();
            assert_eq!(
                error.to_string(),
                "--native-dflash2-verify-rows requires --drafter dflash2"
            );
        }
        assert!(matches!(
            parse_args(["serve", "--native-dflash2-verify-rows", "off"]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn speed_preset_repetition_guard_is_qwen4_only_and_respects_explicit_values() {
        for (model, flags, expected) in [
            ("qwen4", vec!["--speed-preset"], true),
            (
                "qwen4",
                vec!["--no-repetition-guard", "--speed-preset"],
                false,
            ),
            (
                "qwen4",
                vec!["--speed-preset", "--no-repetition-guard"],
                false,
            ),
            ("flash-next", vec!["--speed-preset"], false),
        ] {
            let mut args = vec!["--model", model, "serve"];
            args.extend(flags);
            let Command::Serve(opts) = parse_args(args).unwrap().command else {
                panic!("expected serve");
            };
            assert_eq!(opts.repetition_guard, expected);
        }
    }

    #[test]
    fn speed_preset_preserves_explicit_packet_overrides_in_either_order() {
        use crate::serve::build_carrier_flags;
        let Command::Serve(defaults) = parse_args(["serve"]).unwrap().command else {
            panic!("expected Serve");
        };
        assert_eq!(defaults.output_packet, 8);
        assert_eq!(defaults.first_output_packet, None);
        for (packet, first) in [("8", None), ("8", Some("3")), ("64", Some("3"))] {
            for preset_first in [false, true] {
                for inline in [false, true] {
                    let mut args = vec!["serve".to_owned()];
                    if preset_first {
                        args.push("--speed-preset".to_owned());
                    }
                    if inline {
                        args.push(format!("--output-packet={packet}"));
                    } else {
                        args.extend(["--output-packet".to_owned(), packet.to_owned()]);
                    }
                    if let Some(value) = first {
                        args.extend(["--first-output-packet".to_owned(), value.to_owned()]);
                    }
                    if !preset_first {
                        args.push("--speed-preset".to_owned());
                    }
                    let Command::Serve(selected) = parse_args(args).unwrap().command else {
                        panic!("expected Serve");
                    };
                    assert_eq!(selected.output_packet, packet.parse::<u32>().unwrap());
                    assert_eq!(
                        selected.first_output_packet,
                        first.map(|v| v.parse::<u32>().unwrap())
                    );
                    let flags = build_carrier_flags(
                        &selected,
                        SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                        Path::new("/tmp/state"),
                    )
                    .unwrap();
                    assert!(
                        flags
                            .windows(2)
                            .any(|p| p == ["--native-mtp-output-packet", packet])
                    );
                    assert_eq!(
                        flags
                            .iter()
                            .any(|v| v == "--native-mtp-first-output-packet"),
                        first.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn answer_checkpoints_only_raise_the_default_flash_live_allowance() {
        let allowance = |model, args: &[&str]| {
            let mut full = vec![
                "--model",
                model,
                "serve",
                "--speed-preset",
                "--context-length",
                "32768",
            ];
            full.extend_from_slice(args);
            let Command::Serve(opts) = parse_args_with_metal4(full, true).unwrap().command else {
                panic!("expected Serve");
            };
            opts.parked_lanes_mib
        };
        assert_eq!(allowance("flash-next", &[]), 4096);
        assert_eq!(allowance("flash-next", &["--live-forks"]), 5120);
        assert_eq!(allowance("qwen4", &["--live-forks"]), 4096);
        assert_eq!(
            allowance(
                "flash-next",
                &["--live-forks", "--parked-lanes-mib", "4096"]
            ),
            4096
        );
    }

    #[test]
    fn speed_preset_parks_lanes_only_beside_the_shared_prefix_cache() {
        let parked = |args: &[&str]| {
            let mut full = vec!["serve", "--speed-preset"];
            full.extend_from_slice(args);
            let Command::Serve(opts) = parse_args(full).unwrap().command else {
                panic!("expected Serve");
            };
            opts.parked_lanes_mib
        };
        assert_eq!(parked(&[]), SPEED_PRESET_PARKED_LANES_MIB);
        assert_eq!(
            parked(&["--drafter", "dflash2", "--shared-prefix-cache"]),
            SPEED_PRESET_PARKED_LANES_MIB
        );
        assert_eq!(
            parked(&[
                "--drafter",
                "dflash2",
                "--shared-prefix-cache",
                "--parked-lanes-mib",
                "1024"
            ]),
            1024
        );
        assert_eq!(
            parked(&["--drafter", "dflash2"]),
            SPEED_PRESET_PARKED_LANES_MIB
        );
        assert_eq!(parked(&["--no-shared-prefix-cache"]), 0);
        assert_eq!(
            parked(&["--checkpoint-cap-gib", "8"]),
            SPEED_PRESET_PARKED_LANES_MIB
        );
        assert_eq!(parked(&["--parked-lanes-mib", "0"]), 0);
        assert_eq!(parked(&["--parked-lanes-mib", "1024"]), 1024);
        let Command::Serve(plain) = parse_args(["serve"]).unwrap().command else {
            panic!("expected Serve");
        };
        assert_eq!(plain.parked_lanes_mib, SPEED_PRESET_PARKED_LANES_MIB);
        assert_eq!(plain.mtp_lookup, "hybrid");

        let Command::Serve(cost_profiled) = parse_args([
            "serve",
            "--native-verify-cost-profile",
            "/tmp/verify-costs.json",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(cost_profiled.mtp_lookup, "off");
        assert_eq!(cost_profiled.dflash2_lookup, "off");
    }

    #[test]
    fn mtp_depth_dflash2_precision_and_speed_preset_flags() {
        use crate::serve::build_carrier_flags;
        let Command::Serve(mtp3) = parse_args(["serve", "--mtp-depth", "3"]).unwrap().command
        else {
            panic!("expected Serve");
        };
        let mtp3_flags = build_carrier_flags(
            &mtp3,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            mtp3_flags
                .windows(2)
                .any(|pair| pair == ["--native-mtp-depth", "3"])
        );

        let Command::Serve(preset) = parse_args_with_metal4(["serve", "--speed-preset"], true)
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(preset.prefill_dense, "nax");
        assert_eq!(preset.prefill_grouped, "nax");
        assert_eq!(preset.prefill_router_fast, None);
        assert!(!preset.gdn_prefill_only);
        assert!(preset.verify_nax);
        assert!(preset.verify_nax_m8);
        assert_eq!(preset.dflash2_verify_rows, None);
        assert_eq!(preset.verify_hc_gdn_fused, Some(true));
        assert_eq!(preset.host_logit_views, Some(true));
        assert_eq!(preset.logit_topk, Some(true));
        assert_eq!(preset.ple_async_gather, Some(true));
        assert!(preset.prepared_validation);
        assert_eq!(preset.tool_enum_validation, "executor");
        assert_eq!(preset.tool_arg_validation, "executor");
        assert_eq!(preset.mtp_depth, Some(3));
        assert!(preset.mtp_draft_slice);
        assert_eq!(preset.mtp_fast_round, Some(true));
        assert_eq!(preset.output_packet, 64);
        assert_eq!(preset.first_output_packet, Some(8));
        assert_eq!(preset.parked_lanes_mib, SPEED_PRESET_PARKED_LANES_MIB);

        let Command::Serve(preset_m32) = parse_args_with_metal4(["serve", "--speed-preset"], false)
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(preset_m32.prefill_dense, "f32-staged");
        assert_eq!(preset_m32.prefill_grouped, "f32");
        assert!(!preset_m32.verify_nax);
        assert!(!preset_m32.verify_nax_m8);
        assert_eq!(preset_m32.verify_hc_gdn_fused, None);
        assert_eq!(preset_m32.mtp_depth, Some(3));
        assert!(preset_m32.mtp_draft_slice);
        assert_eq!(preset_m32.output_packet, 64);
        assert_eq!(preset_m32.first_output_packet, Some(8));

        let Command::Serve(preset_fast_off) = parse_args_with_metal4(
            [
                "serve",
                "--speed-preset",
                "--native-mtp-fast-round",
                "off",
                "--no-verify-nax-m8",
            ],
            true,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(preset_fast_off.mtp_fast_round, Some(false));
        assert!(preset_fast_off.verify_nax);
        assert!(!preset_fast_off.verify_nax_m8);
        assert_eq!(preset_fast_off.verify_nax_m8_selection, Some(false));

        let Command::Serve(preset_overrides) = parse_args_with_metal4(
            [
                "serve",
                "--speed-preset",
                "--mtp-depth",
                "2",
                "--no-verify-nax",
                "--tool-enum-validation",
                "strict",
                "--tool-arg-validation",
                "strict",
            ],
            true,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(preset_overrides.mtp_depth, Some(2));
        assert!(!preset_overrides.verify_nax);
        assert!(!preset_overrides.verify_nax_m8);
        assert_eq!(preset_overrides.verify_hc_gdn_fused, None);
        assert_eq!(preset_overrides.tool_enum_validation, "strict");
        assert_eq!(preset_overrides.tool_arg_validation, "strict");

        let Command::Serve(preset_df) = parse_args_with_metal4(
            [
                "serve",
                "--speed-preset",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
            ],
            true,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert!(preset_df.verify_nax);
        assert!(preset_df.verify_nax_m8);
        assert!(preset_df.prepared_validation);
        assert_eq!(preset_df.dflash2_precision.as_deref(), Some("q8_0"));
        assert_eq!(preset_df.dflash2_tap_dtype.as_deref(), Some("bf16"));
        assert_eq!(
            preset_df.dflash2_proposal_schedule.as_deref(),
            Some("horizon")
        );
        assert_eq!(preset_df.dflash2_defer_context, Some(true));
        assert_eq!(preset_df.dflash2_max_drafts, Some(7));
        assert_eq!(preset_df.dflash2_vocab_slice, Some(32_768));
        assert_eq!(preset_df.dflash2_vocab_gather, None);
        assert_eq!(preset_df.dflash2_verify_rows.as_deref(), Some("auto"));
        assert_eq!(preset_df.output_packet, 64);
        assert_eq!(preset_df.first_output_packet, Some(8));

        for gather in [
            "control32k",
            "qwen4-32k",
            "qwen4-98k",
            "cjk48k",
            "cjk64k",
            "cjk80k",
            "0-32734,248044-248076",
        ] {
            let Command::Serve(gather_df) = parse_args([
                "serve",
                "--speed-preset",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
                "--dflash2-vocab-gather",
                gather,
            ])
            .unwrap()
            .command
            else {
                panic!("expected Serve");
            };
            assert_eq!(gather_df.dflash2_vocab_slice, None);
            assert_eq!(gather_df.dflash2_vocab_gather.as_deref(), Some(gather));
            let flags = serve::build_carrier_flags(
                &gather_df,
                serve::SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
                Path::new("/tmp/state"),
            )
            .unwrap();
            assert!(!flags.iter().any(|f| f == "--native-dflash2-vocab-slice"));
            let idx = flags
                .iter()
                .position(|f| f == "--native-dflash2-vocab-gather")
                .unwrap();
            assert_eq!(flags[idx + 1], gather);
        }
        assert!(parse_args(["serve", "--dflash2-vocab-gather", "bad"]).is_err());
        let Command::Serve(conflict_df) = parse_args([
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/dflash2",
            "--dflash2-vocab-slice",
            "32768",
            "--dflash2-vocab-gather",
            "cjk64k",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert!(serve::validate_serve_options(&conflict_df).is_err());

        let Command::Serve(v060_df) = parse_args([
            "serve",
            "--speed-preset",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/dflash2",
            "--dflash2-tap-dtype",
            "fp32",
            "--dflash2-proposal-schedule",
            "stock",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(v060_df.dflash2_tap_dtype.as_deref(), Some("fp32"));
        assert_eq!(v060_df.dflash2_proposal_schedule.as_deref(), Some("stock"));
        let v060_flags = serve::build_carrier_flags(
            &v060_df,
            serve::SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            v060_flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-tap-dtype", "fp32"])
        );
        assert!(
            v060_flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-proposal-schedule", "stock"])
        );
        let preset_df_flags = serve::build_carrier_flags(
            &preset_df,
            serve::SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            preset_df_flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-tap-dtype", "bf16"])
        );
        assert!(
            preset_df_flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-proposal-schedule", "horizon"])
        );

        assert!(parse_args(["serve", "--dflash2-tap-dtype", "fp16"]).is_err());
        assert!(parse_args(["serve", "--dflash2-proposal-schedule", "conf_only"]).is_err());
        assert!(parse_args(["serve", "--dflash2-ane", "hybrid"]).is_err());
        for mode in ["off", "prime-only", "full"] {
            let Command::Serve(ane_df) = parse_args([
                "--model",
                "qwen4",
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
                "--dflash2-ane",
                mode,
            ])
            .unwrap()
            .command
            else {
                panic!("expected Serve");
            };
            assert_eq!(ane_df.dflash2_ane.as_deref(), Some(mode));
            for asset in [
                serve::SpeculativeAsset::Qwen4DFlash2(Path::new("/tmp/dflash2")),
                serve::SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            ] {
                let ane_flags =
                    serve::build_carrier_flags(&ane_df, asset, Path::new("/tmp/state")).unwrap();
                assert!(
                    ane_flags
                        .windows(2)
                        .any(|pair| pair == ["--native-dflash2-ane", mode])
                );
            }
        }
        let Command::Serve(bad_ane_mtp) = parse_args(["serve", "--dflash2-ane", "prime-only"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(serve::validate_serve_options(&bad_ane_mtp).is_err());
        let Command::Serve(bad_tap_mtp) = parse_args(["serve", "--dflash2-tap-dtype", "bf16"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(serve::validate_serve_options(&bad_tap_mtp).is_err());
        let Command::Serve(bad_tap_bf16_prec) = parse_args([
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/dflash2",
            "--dflash2-precision",
            "bf16",
            "--dflash2-tap-dtype",
            "bf16",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert!(serve::validate_serve_options(&bad_tap_bf16_prec).is_err());

        for preset_first in [false, true] {
            let mut args = vec![
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
            ];
            let overrides = [
                "--dflash2-precision",
                "bf16",
                "--dflash2-max-drafts",
                "4",
                "--native-dflash2-verify-rows",
                "all",
                "--native-prepared-validation",
                "off",
            ];
            if preset_first {
                args.push("--speed-preset");
                args.extend(overrides);
            } else {
                args.extend(overrides);
                args.push("--speed-preset");
            }
            let Command::Serve(df_override) = parse_args(args).unwrap().command else {
                panic!("expected Serve");
            };
            assert_eq!(df_override.dflash2_precision.as_deref(), Some("bf16"));
            assert_eq!(df_override.dflash2_max_drafts, Some(4));
            assert_eq!(df_override.dflash2_verify_rows.as_deref(), Some("all"));
            assert!(!df_override.prepared_validation);
        }

        let Command::Serve(preset64) =
            parse_args_with_metal4(["serve", "--speed-preset", "--output-packet", "64"], true)
                .unwrap()
                .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(preset64.first_output_packet, Some(8));
        let preset64_flags = serve::build_carrier_flags_with_metal4(
            &preset64,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
            true,
        )
        .unwrap();
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-mtp-first-output-packet", "8"])
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-mtp-fast-round", "on"])
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-mtp-depth", "3"])
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-verify-nax", "on"])
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-verify-nax-m8", "on"])
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--native-verify-hc-gdn-fused", "on"])
        );
        assert!(
            !preset64_flags
                .iter()
                .any(|flag| flag == "--native-gdn-prefill-ported")
        );
        assert!(
            !preset64_flags
                .iter()
                .any(|flag| flag == "--native-prefill-router-fast")
        );
        assert!(
            preset64_flags
                .windows(2)
                .any(|pair| pair == ["--tool-arg-validation", "executor"])
        );

        let Command::Serve(bad_first) = parse_args([
            "serve",
            "--output-packet",
            "8",
            "--first-output-packet",
            "16",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert!(
            build_carrier_flags(
                &bad_first,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                Path::new("/tmp/state"),
            )
            .is_err()
        );

        let Command::Serve(vnax_off) = parse_args(["serve", "--verify-nax", "--no-verify-nax"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(!vnax_off.verify_nax);
        let Command::Serve(vnax_native_on) = parse_args(["serve", "--native-verify-nax", "on"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(vnax_native_on.verify_nax);
        let Command::Serve(vnax_native_off) =
            parse_args(["serve", "--verify-nax", "--native-verify-nax=off"])
                .unwrap()
                .command
        else {
            panic!("expected Serve");
        };
        assert!(!vnax_native_off.verify_nax);

        let Command::Serve(mds_off) =
            parse_args(["serve", "--mtp-draft-slice", "--no-mtp-draft-slice"])
                .unwrap()
                .command
        else {
            panic!("expected Serve");
        };
        assert!(!mds_off.mtp_draft_slice);
        let Command::Serve(mds_native_on) = parse_args(["serve", "--native-mtp-draft-slice", "on"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(mds_native_on.mtp_draft_slice);
        let Command::Serve(mds_native_off) =
            parse_args(["serve", "--speed-preset", "--native-mtp-draft-slice=off"])
                .unwrap()
                .command
        else {
            panic!("expected Serve");
        };
        assert!(!mds_native_off.mtp_draft_slice);
        assert_eq!(mds_native_off.mtp_depth, Some(3));

        let Command::Serve(df_bf16) = parse_args([
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/dflash2",
            "--dflash2-precision",
            "bf16",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let df_flags = build_carrier_flags(
            &df_bf16,
            SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            df_flags
                .windows(2)
                .any(|pair| pair == ["--native-dflash2-precision", "bf16"])
        );

        let Command::Serve(exec_args) = parse_args(["serve", "--tool-arg-validation", "executor"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(exec_args.tool_arg_validation, "executor");
        let exec_flags = build_carrier_flags(
            &exec_args,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            exec_flags
                .windows(2)
                .any(|pair| pair == ["--tool-arg-validation", "executor"])
        );

        let Command::Serve(rf_bad) = parse_args(["serve", "--native-prefill-router-fast", "on"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert!(
            build_carrier_flags(
                &rf_bad,
                SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
                Path::new("/tmp/state"),
            )
            .is_err()
        );
        let Command::Serve(rf_off) = parse_args([
            "serve",
            "--speed-preset",
            "--native-prefill-router-fast",
            "off",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let rf_flags = build_carrier_flags(
            &rf_off,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            rf_flags
                .windows(2)
                .any(|pair| pair == ["--native-prefill-router-fast", "off"])
        );
        assert!(!rf_flags.iter().any(|arg| arg == "--context-length"));
        assert!(parse_args(["serve", "--tool-arg-validation", "permissive"]).is_err());

        let Command::Serve(ctx64) = parse_args(["serve", "--context-length", "65536"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(ctx64.context_length, 65_536);
        let ctx64_flags = build_carrier_flags(
            &ctx64,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(!ctx64_flags.iter().any(|arg| arg == "--context-length"));

        for flag in ["--context-length", "--native-context-length"] {
            for (raw, expected) in [
                ("8192", 8_192),
                ("32768", 32_768),
                ("131072", 131_072),
                ("262144", 262_144),
                ("524288", 524_288),
                ("1048576", 1_048_576),
            ] {
                let args = if expected > 131_072 {
                    parse_args([
                        "--model",
                        "qwen4",
                        "serve",
                        "--drafter",
                        "dflash2",
                        "--dflash2-dir",
                        "/tmp/dflash2",
                        flag,
                        raw,
                    ])
                } else {
                    parse_args(["serve", flag, raw])
                };
                let Command::Serve(ctx_opts) = args.unwrap().command else {
                    panic!("expected Serve");
                };
                assert_eq!(ctx_opts.context_length, expected);
                let ctx_flags = build_carrier_flags(
                    &ctx_opts,
                    if expected > 131_072 {
                        SpeculativeAsset::Qwen4DFlash2(Path::new("/tmp/dflash2"))
                    } else {
                        SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf"))
                    },
                    Path::new("/tmp/state"),
                )
                .unwrap_or_else(|e| panic!("context {expected}: {e}"));
                assert!(
                    ctx_flags
                        .windows(2)
                        .any(|pair| pair == ["--context-length", raw])
                );
            }
        }
        for bad in ["16384", "262145", "1048577", "4294967296"] {
            assert!(parse_args(["--model", "qwen4", "serve", "--context-length", bad]).is_err());
        }
        let Command::Serve(flash) = parse_args([
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/dflash2",
            "--context-length",
            "262144",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve")
        };
        let flash_flags = build_carrier_flags(
            &flash,
            SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            flash_flags
                .windows(2)
                .any(|pair| pair == ["--context-length", "262144"])
        );
        for (ctx, budget) in [("524288", "104"), ("1048576", "116")] {
            let Command::Serve(opts) = parse_args([
                "serve",
                "--native-memory-gib",
                budget,
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
                "--context-length",
                ctx,
            ])
            .unwrap()
            .command
            else {
                panic!("expected Serve")
            };
            let flags = serve::build_carrier_flags_with_metal4(
                &opts,
                SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
                Path::new("/tmp/state"),
                true,
            )
            .unwrap();
            for (flag, value) in [("--context-length", ctx), ("--native-memory-gib", budget)] {
                assert!(flags.windows(2).any(|pair| pair == [flag, value]));
            }
            assert!(parse_args(["serve", "--native-memory-gib", budget]).is_err());
            assert!(
                parse_args([
                    "serve",
                    "--context-length",
                    ctx,
                    "--native-memory-gib",
                    "96"
                ])
                .is_err()
            );
            assert!(
                parse_args([
                    "--model",
                    "qwen4",
                    "serve",
                    "--context-length",
                    ctx,
                    "--native-memory-gib",
                    budget
                ])
                .is_err()
            );
        }
        assert!(
            parse_args([
                "serve",
                "--context-length",
                "524288",
                "--native-memory-gib",
                "116"
            ])
            .is_err()
        );
        for bad in [
            "0", "4096", "16384", "100000", "262145", "524288", "1048576", "abc",
        ] {
            assert!(parse_args(["serve", "--context-length", bad]).is_err());
        }

        let Command::Serve(ple_ram_on) =
            parse_args(["serve", "--ple-ram-resident"]).unwrap().command
        else {
            panic!("expected Serve");
        };
        assert_eq!(ple_ram_on.ple_ram_resident, Some(true));
        let ple_ram_on_flags = build_carrier_flags(
            &ple_ram_on,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            ple_ram_on_flags
                .windows(2)
                .any(|pair| pair == ["--native-ple-ram-resident", "on"])
        );

        let Command::Serve(ple_ram_off) = parse_args(["serve", "--no-ple-ram-resident"])
            .unwrap()
            .command
        else {
            panic!("expected Serve");
        };
        assert_eq!(ple_ram_off.ple_ram_resident, Some(false));
        let ple_ram_off_flags = build_carrier_flags(
            &ple_ram_off,
            SpeculativeAsset::MtpSidecar(Path::new("/tmp/mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            ple_ram_off_flags
                .windows(2)
                .any(|pair| pair == ["--native-ple-ram-resident", "off"])
        );
    }

    #[test]
    fn default_derived_pack_path_prefers_asa_and_falls_back_to_legacy_gguf() {
        use std::fs;
        let dir = std::env::temp_dir().join(format!(
            "tokspur_asa_pack_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let derived = dir.join("derived");
        fs::create_dir_all(&derived).unwrap();

        for (pack_v3, asa_name, legacy_name) in [
            (false, "tokspur-pack-v2.asa.gguf", "tokspur-pack-v2.gguf"),
            (true, "tokspur-pack-v3.asa.gguf", "tokspur-pack-v3.gguf"),
        ] {
            assert_eq!(
                serve::default_derived_pack_path(&dir, pack_v3),
                derived.join(asa_name)
            );

            let legacy = derived.join(legacy_name);
            fs::write(&legacy, b"legacy").unwrap();
            assert_eq!(serve::default_derived_pack_path(&dir, pack_v3), legacy);

            let asa = derived.join(asa_name);
            fs::write(&asa, b"asa").unwrap();
            assert_eq!(serve::default_derived_pack_path(&dir, pack_v3), asa);

            fs::remove_file(&asa).unwrap();
            fs::remove_file(&legacy).unwrap();
        }

        let v2_asa = derived.join("tokspur-pack-v2.asa.gguf");
        assert_eq!(
            serve::resolve_derived_pack_path(&dir, false, true),
            derived.join("tokspur-pack-v3.asa.gguf")
        );
        fs::write(&v2_asa, b"v2").unwrap();
        assert_eq!(serve::resolve_derived_pack_path(&dir, false, true), v2_asa);

        let v3_legacy = derived.join("tokspur-pack-v3.gguf");
        fs::write(&v3_legacy, b"v3-legacy").unwrap();
        assert_eq!(
            serve::resolve_derived_pack_path(&dir, false, true),
            v3_legacy
        );

        let v3_asa = derived.join("tokspur-pack-v3.asa.gguf");
        fs::write(&v3_asa, b"v3-asa").unwrap();
        assert_eq!(serve::resolve_derived_pack_path(&dir, false, true), v3_asa);
        assert_eq!(serve::resolve_derived_pack_path(&dir, false, false), v2_asa);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn pull_single_path_adopt_and_serve_dir_parse_and_redact_paths() {
        let pull_default = parse_args(["pull"]).unwrap();
        assert_eq!(
            pull_default.command,
            Command::Pull(PullOptions {
                mtp: false,
                dir: None,
                dflash2: false,
                dflash2_dir: None,
                dflash2_variant: None,
                port: None,
                allow_unsupported_host: false,
                skip_disk_check: false,
            })
        );

        let pull_full = parse_args([
            "pull",
            "/Users/secret/models-dir",
            "--dflash2-dir",
            "/Users/secret/dflash2-dir",
            "--port",
            "18999",
            "--allow-unsupported-host",
            "--skip-disk-check",
        ])
        .unwrap();
        assert!(
            !format!("{pull_full:?}").contains("secret"),
            "leaked pull path in Debug: {pull_full:?}"
        );
        assert_eq!(
            pull_full.command,
            Command::Pull(PullOptions {
                mtp: false,
                dir: Some(PathBuf::from("/Users/secret/models-dir")),
                dflash2: true,
                dflash2_dir: Some(PathBuf::from("/Users/secret/dflash2-dir")),
                dflash2_variant: None,
                port: Some(18999),
                allow_unsupported_host: true,
                skip_disk_check: true,
            })
        );
        assert!(parse_args(["pull", "/tmp/a", "--dir", "/tmp/b"]).is_err());
        assert!(parse_args(["pull", "--skip-disk-check=1"]).is_err());

        // A named drafter variant implies --dflash2 and keeps the destination unset, so it gets its own managed directory.
        for args in [
            vec!["--model", "qwen4", "pull", "--dflash2-variant", "japanese"],
            vec!["--model", "qwen4", "pull", "--dflash2-variant=japanese"],
        ] {
            let Command::Pull(opts) = parse_args(args).unwrap().command else {
                panic!("expected pull")
            };
            assert!(opts.dflash2 && !opts.mtp);
            assert_eq!(opts.dflash2_variant.as_deref(), Some("japanese"));
            assert_eq!(opts.dflash2_dir, None);
        }
        assert!(parse_args(["pull", "--dflash2-variant"]).is_err());
        assert!(parse_args(["pull", "--dflash2-variant="]).is_err());

        let pull_help = parse_args(["pull", "--help"]).unwrap();
        assert_eq!(pull_help.command, Command::PrintHelp(HelpTopic::Pull));
        let mut help_out = Vec::new();
        assert_eq!(execute(pull_help, &mut help_out).unwrap(), 0);
        let help_text = String::from_utf8(help_out).unwrap();
        assert!(help_text.contains("--dflash2 "));
        assert!(help_text.contains("[--dflash2-variant <name>]"));
        assert!(help_text.contains("  --dflash2-variant <name>    Download a pinned"));

        // serve takes the same name; without the DFlash2 drafter it is refused.
        let Command::Serve(named) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-variant",
            "japanese",
        ])
        .unwrap()
        .command
        else {
            panic!("expected serve")
        };
        assert_eq!(named.dflash2_variant.as_deref(), Some("japanese"));
        assert_eq!(named.dflash2_dir, None);
        let Command::Serve(no_drafter) =
            parse_args(["serve", "--dflash2-variant", "v0.5.0-block16"])
                .unwrap()
                .command
        else {
            panic!("expected serve")
        };
        assert_eq!(
            serve::validate_serve_options(&no_drafter)
                .unwrap_err()
                .to_string(),
            "--dflash2-variant requires --drafter dflash2"
        );
        assert!(parse_args(["serve", "--dflash2-variant="]).is_err());

        let adopt_pos = parse_args([
            "adopt",
            "/Users/secret/unified-dir",
            "--dflash2-dir",
            "/Users/secret/df-dir",
        ])
        .unwrap();
        assert!(!format!("{adopt_pos:?}").contains("secret"));
        assert_eq!(
            adopt_pos.command,
            Command::Adopt {
                target: Some(PathBuf::from("/Users/secret/unified-dir")),
                draft: Some(PathBuf::from("/Users/secret/unified-dir")),
                dflash2_dir: Some(PathBuf::from("/Users/secret/df-dir")),
                check_only: false,
            }
        );

        let adopt_target_only = parse_args(["adopt", "--target", "/tmp/only-target"]).unwrap();
        assert_eq!(
            adopt_target_only.command,
            Command::Adopt {
                target: Some(PathBuf::from("/tmp/only-target")),
                draft: Some(PathBuf::from("/tmp/only-target")),
                dflash2_dir: None,
                check_only: false,
            }
        );
        assert!(parse_args(["adopt", "/tmp/a", "--target", "/tmp/b"]).is_err());
        assert!(parse_args(["adopt", "--check-only", "/tmp/a"]).is_err());

        let serve_pos =
            parse_args(["serve", "/Users/secret/serve-dir", "--port", "18123"]).unwrap();
        assert!(!format!("{serve_pos:?}").contains("secret"));
        let Command::Serve(serve_opts) = serve_pos.command else {
            panic!("expected Serve");
        };
        assert_eq!(
            serve_opts.model_dir,
            Some(PathBuf::from("/Users/secret/serve-dir"))
        );
        assert_eq!(serve_opts.port, Some(18123));
        assert!(parse_args(["serve", "/tmp/a", "--model-dir", "/tmp/b"]).is_err());
    }

    #[test]
    fn qwen4_memory_tiers_and_tile64_override() -> Result<(), CliError> {
        for (gib, name) in [
            (31, "qwen4-32gb.json"),
            (32, "qwen4-32gb.json"),
            (35, "qwen4-32gb.json"),
            (36, "qwen4-36gb.json"),
            (47, "qwen4-36gb.json"),
            (48, "qwen4-48gb.json"),
            (63, "qwen4-48gb.json"),
            (64, "m5-max-64.json"),
            (128, "m5-max-64.json"),
        ] {
            assert_eq!(
                layout::ModelProfile::Qwen4.hardware_profile_for_ram(gib << 30),
                name
            );
            assert_eq!(
                layout::ModelProfile::FlashNext.hardware_profile_for_ram(gib << 30),
                "m5-max-128.json"
            );
        }
        for (value, enabled) in [("off", false), ("on", true)] {
            let args = parse_args([
                "--model",
                "qwen4",
                "serve",
                "--native-q8-tile64-cache",
                value,
            ])?;
            let Command::Serve(opts) = args.command else {
                panic!("expected serve")
            };
            assert_eq!(opts.q8_tile64_cache, Some(enabled));
            let flags = serve::build_carrier_flags(
                &opts,
                serve::SpeculativeAsset::Off,
                Path::new("/tmp/state"),
            )?;
            assert_eq!(
                flags
                    .windows(2)
                    .filter(|pair| *pair == ["--native-q8-tile64-cache", value])
                    .count(),
                1
            );
        }
        assert!(
            parse_args([
                "--model",
                "qwen4",
                "serve",
                "--native-q8-tile64-cache",
                "auto"
            ])
            .is_err()
        );
        assert!(parse_args(["serve", "--native-q8-tile64-cache", "off"]).is_err());
        Ok(())
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn qwen4_pack_v3_and_serve_derived_pack_parse() {
        let plan = parse_args(["--model", "qwen4", "pack", "plan", "--json"]).unwrap();
        assert_eq!(plan.model, layout::ModelProfile::Qwen4);
        assert_eq!(
            plan.command,
            Command::PackPlan {
                format: PackFormat::V3,
                target_dir: None,
                chunk_mib: None,
                reserve_gb: 50.0,
                json: true,
                check: false,
            }
        );
        assert!(parse_args(["--model", "qwen4", "pack", "plan", "--format", "v2"]).is_err());
        assert!(parse_args(["--model", "qwen4", "pack", "build", "--format", "v2"]).is_err());

        let build = parse_args([
            "--model",
            "qwen4",
            "pack",
            "build",
            "--output",
            "/tmp/qwen4-pack-v3.asa.gguf",
            "--reserve-gb",
            "12",
        ])
        .unwrap();
        assert_eq!(
            build.command,
            Command::PackBuild {
                format: PackFormat::V3,
                output: Some(PathBuf::from("/tmp/qwen4-pack-v3.asa.gguf")),
                reserve_gb: 12.0,
                chunk_mib: 16,
            }
        );

        let default_serve = parse_args(["--model", "qwen4", "serve"]).unwrap();
        let Command::Serve(default_opts) = default_serve.command else {
            panic!("expected Serve");
        };
        assert!(default_opts.raw_gguf);
        assert!(!default_opts.raw_gguf_explicit);
        assert!(!default_opts.pack_v3);

        let explicit_raw = parse_args(["--model", "qwen4", "serve", "--raw-gguf"]).unwrap();
        let Command::Serve(raw_opts) = explicit_raw.command else {
            panic!("expected Serve");
        };
        assert!(raw_opts.raw_gguf);
        assert!(raw_opts.raw_gguf_explicit);
        assert!(parse_args(["--model", "qwen4", "serve", "--raw-gguf", "--pack-v3"]).is_err());

        let packed_serve = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--pack-v3",
            "--derived-pack",
            "/tmp/qwen4-pack-v3.asa.gguf",
            "--derived-pack-trust-mode",
            "local-seal",
            "--drafter",
            "dflash2",
        ])
        .unwrap();
        let Command::Serve(packed_opts) = packed_serve.command else {
            panic!("expected Serve");
        };
        assert!(!packed_opts.raw_gguf);
        assert!(packed_opts.pack_v3);
        assert_eq!(
            packed_opts.derived_pack,
            Some(PathBuf::from("/tmp/qwen4-pack-v3.asa.gguf"))
        );
        assert_eq!(packed_opts.derived_pack_trust_mode, "local-seal");

        assert_eq!(
            layout::ModelProfile::FlashNext.hardware_profile(),
            "m5-max-128.json"
        );
        assert_eq!(
            layout::ModelProfile::Qwen4.hardware_profile(),
            "m5-max-64.json"
        );
        let qwen4_64 =
            parse_args(["--model", "qwen4", "serve", "--native-memory-gib", "48"]).unwrap();
        let Command::Serve(qwen4_64_opts) = qwen4_64.command else {
            panic!("expected Serve");
        };
        assert_eq!(qwen4_64_opts.native_memory_gib, Some(48));
        let df_path = Path::new("/tmp/qwen4-dflash2");
        let qwen4_64_flags = serve::build_carrier_flags(
            &ServeOptions {
                drafter: "dflash2".to_owned(),
                dflash2_dir: Some(df_path.to_path_buf()),
                native_memory_gib: Some(48),
                ..*qwen4_64_opts
            },
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            qwen4_64_flags
                .windows(2)
                .any(|w| w == ["--native-memory-gib", "48"])
        );
        assert!(
            qwen4_64_flags
                .windows(2)
                .any(|w| w == ["--native-dflash2-vocab-slice", "0"])
        );
        for (choice, value, flag) in [
            (
                "--dflash2-vocab-slice",
                "16384",
                "--native-dflash2-vocab-slice",
            ),
            (
                "--dflash2-vocab-gather",
                "control32k",
                "--native-dflash2-vocab-gather",
            ),
        ] {
            let args = parse_args([
                "--model",
                "qwen4",
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/qwen4-dflash2",
                choice,
                value,
            ])
            .unwrap();
            let Command::Serve(opts) = args.command else {
                panic!("expected Serve");
            };
            let flags = serve::build_carrier_flags(
                &opts,
                serve::SpeculativeAsset::Qwen4DFlash2(df_path),
                Path::new("/tmp/state"),
            )
            .unwrap();
            assert!(flags.windows(2).any(|w| w == [flag, value]));
            assert_eq!(
                flags
                    .iter()
                    .filter(|f| f.starts_with("--native-dflash2-vocab-"))
                    .count(),
                1
            );
        }
        assert!(parse_args(["--model", "qwen4", "serve", "--native-memory-gib", "23"]).is_err());
        assert!(parse_args(["--model", "qwen4", "serve", "--native-memory-gib", "97"]).is_err());
        assert!(parse_args(["serve", "--native-memory-gib", "48"]).is_err());
        assert!(parse_args(["serve", "--native-memory-gib", "96"]).is_ok());

        let missing_df = parse_args(["--model", "qwen4", "serve", "--drafter", "dflash2"]).unwrap();
        let Command::Serve(missing_df_opts) = missing_df.command else {
            panic!("expected Serve");
        };
        let qwen4_err =
            serve::validate_serve_options_for_model(&missing_df_opts, layout::ModelProfile::Qwen4)
                .unwrap_err()
                .to_string();
        assert!(qwen4_err.contains("tokspur --model qwen4 pull --dflash2"));
        let flash_err = serve::validate_serve_options_for_model(
            &missing_df_opts,
            layout::ModelProfile::FlashNext,
        )
        .unwrap_err()
        .to_string();
        assert!(flash_err.contains("tokspur pull --dflash2"));

        let qwen4_speed = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--speed-preset",
            "--dflash2-dir",
            "/tmp/qwen4-dflash2",
        ])
        .unwrap();
        let Command::Serve(qwen4_speed_opts) = qwen4_speed.command else {
            panic!("expected Serve");
        };
        assert_eq!(qwen4_speed_opts.drafter, "dflash2");
        assert_eq!(
            qwen4_speed_opts.dflash2_vocab_gather.as_deref(),
            Some("qwen4-98k")
        );
        assert_eq!(qwen4_speed_opts.first_output_packet, Some(1));
        assert_eq!(qwen4_speed_opts.output_packet, 64);
        for (extra, expected) in [
            (
                vec!["--speed-preset", "--first-output-packet", "7"],
                Some(7),
            ),
            (vec!["--speed-preset", "--output-packet", "8"], None),
            (vec!["--drafter", "dflash2"], Some(8)),
            (vec!["--drafter", "mtp"], Some(8)),
        ] {
            let args = ["--model", "qwen4", "serve"].into_iter().chain(extra);
            let Command::Serve(opts) = parse_args(args).unwrap().command else {
                panic!("expected Serve");
            };
            assert_eq!(opts.first_output_packet, expected);
        }
        assert_eq!(qwen4_speed_opts.shared_prefix_cache, Some(true));
        let qwen4_speed_flags = serve::build_carrier_flags_with_metal4(
            &qwen4_speed_opts,
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            Path::new("/tmp/state"),
            true,
        )
        .unwrap();
        assert!(
            qwen4_speed_flags
                .windows(2)
                .any(|w| w == ["--native-dflash2-vocab-gather", "qwen4-98k"])
        );
        for (flag, value) in [
            ("--native-mtp-first-output-packet", "1"),
            ("--native-prefill-input512", "on"),
            ("--native-known-token-capacity", "512"),
            ("--native-prefill-dense", "nax"),
            ("--native-prefill-grouped", "f32"),
            ("--native-prefill-final-logits", "on"),
            ("--native-prefill-hc-rows", "on"),
            ("--native-hc-consumer-fused", "on"),
            ("--native-ple-overlap", "on"),
        ] {
            assert!(qwen4_speed_flags.windows(2).any(|w| w == [flag, value]));
        }

        let qwen4_mtp1 = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "mtp",
            "--mtp-depth",
            "1",
        ])
        .unwrap();
        let Command::Serve(qwen4_mtp1_opts) = qwen4_mtp1.command else {
            panic!("expected Serve");
        };
        assert_eq!(qwen4_mtp1_opts.mtp_depth, Some(1));
        serve::validate_serve_options_for_model(&qwen4_mtp1_opts, layout::ModelProfile::Qwen4)
            .unwrap();
        let qwen4_mtp1_flags = serve::build_carrier_flags(
            &qwen4_mtp1_opts,
            serve::SpeculativeAsset::Qwen4Mtp(Path::new("/tmp/qwen4-mtp.gguf")),
            Path::new("/tmp/state"),
        )
        .unwrap();
        assert!(
            qwen4_mtp1_flags
                .windows(2)
                .any(|w| w == ["--native-mtp-depth", "1"])
        );
        assert!(
            qwen4_mtp1_flags
                .windows(2)
                .any(|w| w == ["--native-prefill-input512", "on"])
        );

        let qwen4_speed_full = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--speed-preset",
            "--dflash2-vocab-slice",
            "0",
        ])
        .unwrap();
        let Command::Serve(qwen4_speed_full_opts) = qwen4_speed_full.command else {
            panic!("expected Serve");
        };
        assert_eq!(qwen4_speed_full_opts.dflash2_vocab_slice, Some(0));
        assert_eq!(qwen4_speed_full_opts.dflash2_vocab_gather, None);

        assert_eq!(
            parse_args(["status"]).unwrap().command,
            Command::Status {
                json: false,
                all_models: true,
            }
        );
        assert_eq!(
            parse_args(["--model", "qwen4", "status", "--json"])
                .unwrap()
                .command,
            Command::Status {
                json: true,
                all_models: false,
            }
        );
        assert_eq!(
            parse_args(["stop", "--timeout-seconds", "15"])
                .unwrap()
                .command,
            Command::Stop {
                timeout_seconds: 15,
                all_models: true,
            }
        );
        assert!(parse_args(["stop", "--timeout-seconds", "0"]).is_err());
        assert_eq!(
            parse_args(["--model", "qwen4", "key"]).unwrap().command,
            Command::Key
        );

        let Command::Serve(qwen4_m32_opts) = parse_args_with_metal4(
            [
                "--model",
                "qwen4",
                "serve",
                "--speed-preset",
                "--dflash2-dir",
                "/tmp/qwen4-dflash2",
            ],
            false,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        assert!(!qwen4_m32_opts.verify_nax);
        assert!(!qwen4_m32_opts.verify_nax_m8);
        assert_eq!(qwen4_m32_opts.prefill_dense, "f32-staged");
        assert_eq!(qwen4_m32_opts.prefill_grouped, "f32");
        let qwen4_m32_flags = serve::build_carrier_flags_with_metal4(
            &qwen4_m32_opts,
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            Path::new("/tmp/state"),
            false,
        )
        .unwrap();
        assert!(
            qwen4_m32_flags
                .windows(2)
                .any(|w| w == ["--native-verify-nax", "off"])
        );
        assert!(
            !qwen4_m32_flags
                .iter()
                .any(|f| f == "--native-verify-nax-m8" || f == "--native-verify-hc-gdn-fused")
        );

        let Command::Serve(qwen4_explicit_nax) = parse_args_with_metal4(
            [
                "--model",
                "qwen4",
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/qwen4-dflash2",
                "--verify-nax",
            ],
            false,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let qwen4_explicit_nax_flags = serve::build_carrier_flags_with_metal4(
            &qwen4_explicit_nax,
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            Path::new("/tmp/state"),
            false,
        )
        .unwrap();
        assert!(
            qwen4_explicit_nax_flags
                .windows(2)
                .any(|w| w == ["--native-verify-nax", "on"])
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn parse_args_for_host_follows_state_manifest_and_ram_precedence() {
        use std::os::unix::fs::PermissionsExt;

        const GIB: u64 = 1 << 30;
        let base_tmp = std::fs::canonicalize(std::env::temp_dir()).unwrap();
        let root = base_tmp.join(format!("tokspur-host-model-ctx-{}", std::process::id()));
        let _ignored = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();

        let empty_root = root.join("empty-state");
        std::fs::create_dir_all(&empty_root).unwrap();
        std::fs::set_permissions(&empty_root, std::fs::Permissions::from_mode(0o700)).unwrap();

        let mk_ctx =
            |gib: u64, explicit_ram: bool, state_root: &Path, flash_m: bool, qwen_m: bool| {
                HostModelContext {
                    host_memsize_bytes: gib * GIB,
                    ram_override_explicit: explicit_ram,
                    host_metal4: true,
                    env_state_root: None,
                    layout_state_root: Some(state_root.to_path_buf()),
                    has_flash_next_manifest: flash_m,
                    has_qwen4_manifest: qwen_m,
                }
            };

        // 1. RAM tiers when both manifests exist and no model state is present.
        for (gib, expected) in [
            (16, layout::ModelProfile::Qwen4),
            (32, layout::ModelProfile::Qwen4),
            (64, layout::ModelProfile::Qwen4),
            (127, layout::ModelProfile::Qwen4),
            (128, layout::ModelProfile::FlashNext),
            (192, layout::ModelProfile::FlashNext),
        ] {
            let ctx = mk_ctx(gib, false, &empty_root, true, true);
            let parsed = parse_args_for_host(["doctor"], &ctx).unwrap();
            assert_eq!(parsed.model, expected, "gib={gib}");
        }

        // 2. Deterministic parse_args / parse_args_with_metal4 stay on FlashNext without probing.
        assert_eq!(
            parse_args(["doctor"]).unwrap().model,
            layout::ModelProfile::FlashNext
        );
        assert_eq!(
            parse_args_with_metal4(["serve", "--checkpoint-cap-gib", "8.0"], false)
                .unwrap()
                .model,
            layout::ModelProfile::FlashNext
        );

        // 3. Layout manifest fallback when ram_override_explicit == false vs skipped when true.
        let flash_only_64 = mk_ctx(64, false, &empty_root, true, false);
        assert_eq!(
            parse_args_for_host(["doctor"], &flash_only_64)
                .unwrap()
                .model,
            layout::ModelProfile::FlashNext
        );
        let flash_only_64_explicit_ram = mk_ctx(64, true, &empty_root, true, false);
        assert_eq!(
            parse_args_for_host(["doctor"], &flash_only_64_explicit_ram)
                .unwrap()
                .model,
            layout::ModelProfile::Qwen4
        );
        let qwen_only_128 = mk_ctx(128, false, &empty_root, false, true);
        assert_eq!(
            parse_args_for_host(["doctor"], &qwen_only_128)
                .unwrap()
                .model,
            layout::ModelProfile::Qwen4
        );

        // 4. Single-model state-root precedence across each marker file, and dual-model fallthrough.
        for marker in [
            "adoption.json",
            "configured.json",
            "state/api-key",
            "state/server.json",
        ] {
            let sr = root.join(format!("sr-{}", marker.replace(['/', '.'], "_")));
            let flash_marker = sr.join(".tokspur").join(marker);
            std::fs::create_dir_all(flash_marker.parent().unwrap()).unwrap();
            std::fs::write(&flash_marker, b"{}\n").unwrap();

            // Even on a 64 GiB host with explicit RAM override, single-model FlashNext state wins.
            let ctx_64 = mk_ctx(64, true, &sr, true, true);
            assert_eq!(
                parse_args_for_host(["doctor"], &ctx_64).unwrap().model,
                layout::ModelProfile::FlashNext,
                "marker={marker}"
            );
            // Explicit --model qwen4 still overrides single-model state.
            assert_eq!(
                parse_args_for_host(["--model", "qwen4", "doctor"], &ctx_64)
                    .unwrap()
                    .model,
                layout::ModelProfile::Qwen4
            );

            // Adding Qwen4 state makes it dual-model, falling back to RAM tier (64 GiB -> Qwen4, 128 GiB -> FlashNext).
            let qwen_marker = sr.join(".tokspur-qwen4-35b").join(marker);
            std::fs::create_dir_all(qwen_marker.parent().unwrap()).unwrap();
            std::fs::write(&qwen_marker, b"{}\n").unwrap();
            assert_eq!(
                parse_args_for_host(["doctor"], &ctx_64).unwrap().model,
                layout::ModelProfile::Qwen4
            );
            let ctx_128 = mk_ctx(128, true, &sr, true, true);
            assert_eq!(
                parse_args_for_host(["doctor"], &ctx_128).unwrap().model,
                layout::ModelProfile::FlashNext
            );
        }

        // Single-model Qwen4 state on a 128 GiB host selects Qwen4; --state-root overrides layout_state_root.
        let qwen_sr = root.join("qwen-only-sr");
        std::fs::create_dir_all(qwen_sr.join(".tokspur-qwen4-35b")).unwrap();
        std::fs::write(qwen_sr.join(".tokspur-qwen4-35b/configured.json"), b"{}\n").unwrap();
        let ctx_128_empty_layout = mk_ctx(128, true, &empty_root, true, true);
        assert_eq!(
            parse_args_for_host(
                ["--state-root", qwen_sr.to_str().unwrap(), "doctor"],
                &ctx_128_empty_layout
            )
            .unwrap()
            .model,
            layout::ModelProfile::Qwen4
        );

        let _ignored = std::fs::remove_dir_all(&root);
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn diagnostic_errors_repetition_guard_and_qwen4_prefill_trace_flags_forward_cleanly() {
        let state_dir = Path::new("/tmp/state");
        let df_path = Path::new("/tmp/qwen4-df");
        let mtp_path = Path::new("/tmp/mtp.gguf");

        // 1. Omitted by default on both FlashNext and Qwen4 (Direct, MTP, DFlash2).
        let Command::Serve(flash_default) = parse_args(["serve"]).unwrap().command else {
            panic!("expected Serve");
        };
        let flash_default_flags = serve::build_carrier_flags(
            &flash_default,
            serve::SpeculativeAsset::MtpSidecar(mtp_path),
            state_dir,
        )
        .unwrap();
        assert!(
            !flash_default_flags
                .iter()
                .any(|f| f == "--diagnostic-errors" || f == "--repetition-guard")
        );

        let Command::Serve(qwen_default) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/qwen4-df",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let qwen_default_flags = serve::build_carrier_flags(
            &qwen_default,
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            state_dir,
        )
        .unwrap();
        assert!(!qwen_default_flags.iter().any(|f| {
            f == "--diagnostic-errors" || f == "--repetition-guard" || f == "--private-prefix-trace"
        }));
        assert!(
            qwen_default_flags
                .windows(2)
                .any(|w| w == ["--native-prefill-swizzle", "on"])
        );
        assert!(
            qwen_default_flags
                .windows(2)
                .any(|w| w == ["--native-qsa-prefill-fused", "on"])
        );

        // 2. Enabled on FlashNext, and --no-* toggles back off.
        let Command::Serve(flash_on) =
            parse_args(["serve", "--diagnostic-errors", "--repetition-guard"])
                .unwrap()
                .command
        else {
            panic!("expected Serve");
        };
        let flash_on_flags = serve::build_carrier_flags(
            &flash_on,
            serve::SpeculativeAsset::MtpSidecar(mtp_path),
            state_dir,
        )
        .unwrap();
        assert!(
            flash_on_flags
                .windows(2)
                .any(|w| w == ["--diagnostic-errors", "on"])
        );
        assert!(
            flash_on_flags
                .windows(2)
                .any(|w| w == ["--repetition-guard", "on"])
        );

        let Command::Serve(flash_toggled_off) = parse_args([
            "serve",
            "--diagnostic-errors",
            "--no-diagnostic-errors",
            "--repetition-guard",
            "--no-repetition-guard",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let flash_off_flags = serve::build_carrier_flags(
            &flash_toggled_off,
            serve::SpeculativeAsset::MtpSidecar(mtp_path),
            state_dir,
        )
        .unwrap();
        assert!(
            !flash_off_flags
                .iter()
                .any(|f| f == "--diagnostic-errors" || f == "--repetition-guard")
        );

        // 3. Enabled on Qwen4 DFlash2/MTP along with --no-prefill-swizzle, --no-qsa-prefill-fused, --private-prefix-trace.
        let Command::Serve(qwen_custom) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "dflash2",
            "--dflash2-dir",
            "/tmp/qwen4-df",
            "--no-prefill-swizzle",
            "--no-qsa-prefill-fused",
            "--private-prefix-trace",
            "--diagnostic-errors",
            "--repetition-guard",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        let qwen_custom_flags = serve::build_carrier_flags(
            &qwen_custom,
            serve::SpeculativeAsset::Qwen4DFlash2(df_path),
            state_dir,
        )
        .unwrap();
        for pair in [
            ["--native-prefill-swizzle", "off"],
            ["--native-qsa-prefill-fused", "off"],
            ["--private-prefix-trace", "on"],
            ["--diagnostic-errors", "on"],
            ["--repetition-guard", "on"],
        ] {
            assert!(
                qwen_custom_flags.windows(2).any(|w| w == pair),
                "missing {pair:?} in {qwen_custom_flags:?}"
            );
        }

        // 4. Qwen4 direct mode (--drafter off) forwards --diagnostic-errors and --repetition-guard across Qwen4 memory tiers without triggering Flash-Next's 96 GiB gate.
        let Command::Serve(mut qwen_direct) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--drafter",
            "off",
            "--diagnostic-errors",
            "--repetition-guard",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        for budget in [None, Some(25), Some(27), Some(36), Some(48)] {
            qwen_direct.native_memory_gib = budget;
            let qwen_direct_flags = serve::build_carrier_flags(
                &qwen_direct,
                serve::SpeculativeAsset::Qwen4Off,
                state_dir,
            )
            .unwrap();
            assert!(
                qwen_direct_flags
                    .windows(2)
                    .any(|w| w == ["--diagnostic-errors", "on"])
            );
            assert!(
                qwen_direct_flags
                    .windows(2)
                    .any(|w| w == ["--repetition-guard", "on"])
            );
        }
    }

    #[test]
    fn multi_agent_cli_flags_and_ambient_perf_env_validate_before_weight_load() {
        use std::collections::BTreeMap;
        use std::ffi::OsString;

        let env_from = |pairs: &[(&str, &str)]| {
            let owned: Vec<(String, OsString)> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), OsString::from(*v)))
                .collect();
            move |key: &str| -> Option<OsString> {
                owned.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
            }
        };

        // 1. Both Flash-Next and Qwen4 `--help` advertise `--agents`, `--agent-batch`, and `--kv-mode`.
        for help_args in [
            &["serve", "--help"][..],
            &["--model", "qwen4", "serve", "--help"][..],
        ] {
            let Command::PrintHelp(topic) = parse_args(help_args.iter().copied()).unwrap().command
            else {
                panic!("expected PrintHelp");
            };
            let text = topic.text();
            assert!(text.contains("--agents"), "{text}");
            assert!(text.contains("--agent-batch"), "{text}");
            assert!(text.contains("--live-forks"), "{text}");
            assert!(text.contains("--kv-mode"), "{text}");
        }

        // 2. `--agents 8 --agent-batch lookup` defaults `TOKSPUR_KV_MODE=share` and sets `TOKSPUR_AGENT_BATCH=lookup`.
        let Command::Serve(mut qwen_agents) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--speed-preset",
            "--agents",
            "8",
            "--agent-batch",
            "lookup",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        qwen_agents.dflash2_dir = Some(PathBuf::from("/tmp/dflash2"));
        assert_eq!(qwen_agents.agents, Some(8));
        assert_eq!(qwen_agents.agent_batch.as_deref(), Some("lookup"));
        assert_eq!(qwen_agents.kv_mode, None);

        let resolved =
            serve::resolve_perf_env_with(&qwen_agents, layout::ModelProfile::Qwen4, env_from(&[]))
                .unwrap();
        assert_eq!(resolved.agents, 8);
        assert_eq!(resolved.kv_mode, "share");
        assert_eq!(resolved.agent_batch, "lookup");
        let mut server_env = BTreeMap::from([
            ("TOKSPUR_PERF_BATCH".to_owned(), "lookup".to_owned()),
            ("TOKSPUR_PERF_KV".to_owned(), "share".to_owned()),
        ]);
        serve::apply_perf_env(&resolved, &mut server_env);
        assert_eq!(
            server_env.get("TOKSPUR_AGENTS").map(String::as_str),
            Some("8")
        );
        assert_eq!(
            server_env.get("TOKSPUR_KV_MODE").map(String::as_str),
            Some("share")
        );
        assert_eq!(
            server_env.get("TOKSPUR_AGENT_BATCH").map(String::as_str),
            Some("lookup")
        );
        assert!(!server_env.contains_key("TOKSPUR_PERF_BATCH"));
        assert!(!server_env.contains_key("TOKSPUR_PERF_KV"));

        // 3. `--agent-batch on` maps to `TOKSPUR_AGENT_BATCH=1` and accepts `TOKSPUR_AGENTS=4` from ambient env.
        let Command::Serve(mut batch_via_env) = parse_args([
            "--model",
            "qwen4",
            "serve",
            "--speed-preset",
            "--agent-batch",
            "on",
        ])
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        batch_via_env.dflash2_dir = Some(PathBuf::from("/tmp/dflash2"));
        // Without `--agents 4|8` or `TOKSPUR_AGENTS=4|8`, `--agent-batch on` is rejected up front.
        assert!(
            serve::validate_serve_options_for_model_with_env(
                &batch_via_env,
                layout::ModelProfile::Qwen4,
                env_from(&[]),
            )
            .is_err()
        );
        // With `TOKSPUR_AGENTS=4` + `TOKSPUR_KV_MODE=share`, it succeeds and normalises to `"1"`.
        let resolved_on = serve::resolve_perf_env_with(
            &batch_via_env,
            layout::ModelProfile::Qwen4,
            env_from(&[("TOKSPUR_AGENTS", "4"), ("TOKSPUR_KV_MODE", "share")]),
        )
        .unwrap();
        assert_eq!(resolved_on.agent_batch_to_set, Some("1"));

        // 4. Invalid CLI values, conflicting CLI/env or primary/alias env vars, and incompatible serving flags fail closed.
        for bad_cli in [
            &["serve", "--agents", "2"][..],
            &["serve", "--agent-batch", "auto"][..],
            &["serve", "--kv-mode", "transient"][..],
        ] {
            assert!(parse_args(bad_cli.iter().copied()).is_err(), "{bad_cli:?}");
        }

        // Conflicting `--agents 8` with `TOKSPUR_AGENTS=4` or `TOKSPUR_KV_MODE=off`, or primary vs `TOKSPUR_PERF_*` mismatch:
        for bad_env in [
            &[("TOKSPUR_AGENTS", "4")][..],
            &[("TOKSPUR_KV_MODE", "off")][..],
            &[("TOKSPUR_AGENT_BATCH", "off")][..],
            &[("TOKSPUR_QSA_RANGE", "9")][..],
            &[("TOKSPUR_QSA_RANGE", "1"), ("TOKSPUR_PERF_QSA_RANGE", "2")][..],
        ] {
            assert!(
                serve::validate_serve_options_for_model_with_env(
                    &qwen_agents,
                    layout::ModelProfile::Qwen4,
                    env_from(bad_env),
                )
                .is_err(),
                "expected refusal for {bad_env:?}"
            );
        }

        // Incompatible flags with `share` / `agents > 1`:
        // `--checkpoint-cap-gib > 0`, `--drafter != dflash2`, `--no-shared-prefix-cache`, `--parked-lanes-mib 0`.
        for mutate in [
            |o: &mut ServeOptions| o.checkpoint_cap_gib = Some(4.0),
            |o: &mut ServeOptions| {
                o.drafter = "mtp".to_owned();
                o.dflash2_dir = None;
                o.dflash2_vocab_gather = None;
                o.dflash2_proposal_schedule = None;
                o.dflash2_max_drafts = None;
                o.dflash2_defer_context = None;
                o.dflash2_lookup = "off".to_owned();
            },
            |o: &mut ServeOptions| {
                o.shared_prefix_cache = Some(false);
                o.parked_lanes_mib = 0;
            },
            |o: &mut ServeOptions| o.parked_lanes_mib = 0,
        ] {
            let mut broken = (*qwen_agents).clone();
            mutate(&mut broken);
            assert!(
                serve::validate_serve_options_for_model_with_env(
                    &broken,
                    layout::ModelProfile::Qwen4,
                    env_from(&[]),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn extended_context_and_flash_next_1m_cli_guards_and_nax_promotions() {
        // 1. Extended contexts (>131,072) reject BOTH `drafter == "mtp"` AND `drafter == "off"`.
        for ctx in [262_144u32, 524_288, 1_048_576] {
            let mut mtp_opts = ServeOptions {
                context_length: ctx,
                drafter: "mtp".to_owned(),
                ..ServeOptions::default()
            };
            let mtp_err =
                serve::validate_serve_options_for_model(&mtp_opts, layout::ModelProfile::Qwen4)
                    .unwrap_err();
            assert_eq!(
                mtp_err.to_string(),
                "The MTP sidecar supports up to 131072 tokens. Use DFlash2 for longer prompts."
            );

            mtp_opts.drafter = "off".to_owned();
            let off_err =
                serve::validate_serve_options_for_model(&mtp_opts, layout::ModelProfile::Qwen4)
                    .unwrap_err();
            assert_eq!(
                off_err.to_string(),
                "Contexts above 131072 tokens require --drafter dflash2."
            );
        }

        // 2. Flash-Next at 1,048,576 tokens promotes NAX prefill + NAX/M8 verification + fused QSA without `--speed-preset`
        //    when `host_metal4 == true`, and refuses `!host_metal4`.
        let Command::Serve(mut flash_1m) = parse_args_with_metal4(
            [
                "serve",
                "--drafter",
                "dflash2",
                "--context-length",
                "1048576",
                "--native-memory-gib",
                "116",
            ],
            true,
        )
        .unwrap()
        .command
        else {
            panic!("expected Serve");
        };
        flash_1m.dflash2_dir = Some(PathBuf::from("/tmp/dflash2"));
        assert!(!flash_1m.speed_preset);
        assert!(!flash_1m.prefill_dense_explicit);
        assert!(!flash_1m.prefill_grouped_explicit);

        let no_metal4_err = serve::build_carrier_flags_with_metal4(
            &flash_1m,
            SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
            false,
        )
        .unwrap_err();
        assert_eq!(
            no_metal4_err.to_string(),
            "Flash-Next at 1048576 tokens requires Metal 4 NAX"
        );

        let promoted = serve::build_carrier_flags_with_metal4(
            &flash_1m,
            SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
            Path::new("/tmp/state"),
            true,
        )
        .unwrap();
        for expected_pair in [
            ["--context-length", "1048576"],
            ["--native-memory-gib", "116"],
            ["--native-prefill-dense", "nax"],
            ["--native-prefill-grouped", "nax"],
            ["--native-prefill-hc-rows", "on"],
            ["--native-verify-nax", "on"],
            ["--native-verify-nax-m8", "on"],
            ["--native-qsa-prefill-fused", "on"],
        ] {
            assert!(
                promoted.windows(2).any(|w| w == expected_pair),
                "missing {expected_pair:?} in {promoted:?}"
            );
        }
        // Flash-Next must NOT pass `--native-q8-tile64-cache` on argv (enabled by default in `target.cpp`).
        assert!(!promoted.iter().any(|f| f == "--native-q8-tile64-cache"));

        // 3. Explicit incompatible Flash-Next 1M flags are rejected up front.
        for bad_extra in [
            &["--raw-gguf"][..],
            &["--derived-pack", "/tmp/tokspur-pack-v2.asa.gguf"][..],
            &["--no-qsa-prefill-fused"][..],
            &["--prefill-dense", "f32-staged"][..],
            &["--prefill-grouped", "f32"][..],
            &["--no-verify-nax"][..],
            &["--no-verify-nax-m8"][..],
        ] {
            let mut argv = vec![
                "serve",
                "--drafter",
                "dflash2",
                "--dflash2-dir",
                "/tmp/dflash2",
                "--context-length",
                "1048576",
                "--native-memory-gib",
                "116",
            ];
            argv.extend_from_slice(bad_extra);
            let Command::Serve(bad_opts) = parse_args_with_metal4(argv, true).unwrap().command
            else {
                panic!("expected Serve");
            };
            assert!(
                serve::build_carrier_flags_with_metal4(
                    &bad_opts,
                    SpeculativeAsset::DFlash2Dir(Path::new("/tmp/dflash2")),
                    Path::new("/tmp/state"),
                    true,
                )
                .is_err(),
                "expected Flash-Next 1M refusal for {bad_extra:?}"
            );
        }

        let mut tile64_off = (*flash_1m).clone();
        tile64_off.q8_tile64_cache = Some(false);
        assert!(
            serve::validate_serve_options_for_model(&tile64_off, layout::ModelProfile::FlashNext)
                .is_err()
        );
    }
}

#[cfg(test)]
mod runtime_check_tests;
