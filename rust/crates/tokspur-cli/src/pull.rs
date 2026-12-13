//! Pinned weight downloader (`tokspur pull`) with resumable `.part` transfers, single-pass SHA-256 verification and automatic state configuration.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File};
use std::io::{IsTerminal, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::Duration;

use tokspur_json::Json;
use tokspur_sys::fd::filesystem_space;
use tokspur_sys::host::effective_host_memsize_bytes;

use crate::error::CliError;
use crate::layout::{
    ModelProfile, RuntimeLayout, at_or_below_directory, ensure_no_symlink_components,
    validate_clean_absolute_path,
};
use crate::serve::SignalGuard;
use crate::state::{
    StateLock, configure_runtime_locked, finalize_and_write_adoption, json_str, json_u64,
    preserved_dflash2_group, publish_verified_part, read_json_file, repo_leaf_name,
    select_dflash2_checkpoint, verify_asset,
};

const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";
const QWEN_LICENCE_URL: &str = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/34567a4712bc9766c4449e2e98e4468bfa24d915/LICENSE";
const QWEN4_LICENCE_URL: &str = "https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/LICENSE";

/// Options for `tokspur pull`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PullOptions {
    pub dir: Option<PathBuf>,
    pub mtp: bool,
    pub dflash2: bool,
    pub dflash2_dir: Option<PathBuf>,
    /// The named DFlash2 checkpoint to download in place of the primary one (`default` names the primary).
    pub dflash2_variant: Option<String>,
    pub port: Option<u32>,
    pub allow_unsupported_host: bool,
    pub skip_disk_check: bool,
}

impl fmt::Debug for PullOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PullOptions")
            .field("dir", &self.dir.as_ref().map(|_| "[redacted]"))
            .field("mtp", &self.mtp)
            .field("dflash2", &self.dflash2)
            .field(
                "dflash2_dir",
                &self.dflash2_dir.as_ref().map(|_| "[redacted]"),
            )
            .field("dflash2_variant", &self.dflash2_variant)
            .field("port", &self.port)
            .field("allow_unsupported_host", &self.allow_unsupported_host)
            .field("skip_disk_check", &self.skip_disk_check)
            .finish()
    }
}

fn resolve_hf_base_url() -> Result<(String, bool), CliError> {
    let Some(raw) = std::env::var_os("TOKSPUR_HF_BASE_URL").filter(|v| !v.is_empty()) else {
        return Ok((DEFAULT_HF_BASE_URL.to_owned(), false));
    };
    let text = raw
        .into_string()
        .map_err(|_| CliError::Validation("TOKSPUR_HF_BASE_URL must be valid UTF-8".to_owned()))?;
    let trimmed = text.trim_end_matches('/');
    let port_part = trimmed
        .strip_prefix("http://127.0.0.1:")
        .or_else(|| trimmed.strip_prefix("http://[::1]:"))
        .ok_or_else(|| {
            CliError::Validation(
                "TOKSPUR_HF_BASE_URL only permits loopback http://127.0.0.1:<port> or http://[::1]:<port>"
                    .to_owned(),
            )
        })?;
    let port = port_part.parse::<u16>().map_err(|_| {
        CliError::Validation("TOKSPUR_HF_BASE_URL has an invalid loopback port".to_owned())
    })?;
    if port == 0 {
        return Err(CliError::Validation(
            "TOKSPUR_HF_BASE_URL loopback port must be non-zero".to_owned(),
        ));
    }
    Ok((trimmed.to_owned(), true))
}

fn validate_pinned_revision(revision: &str) -> Result<&str, CliError> {
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(CliError::Validation(format!(
            "asset profile requires a 40-character lowercase hex revision, found '{revision}'"
        )));
    }
    Ok(revision)
}

fn validate_asset_rel_path(name: &str) -> Result<&Path, CliError> {
    if name.is_empty() {
        return Err(CliError::Validation(
            "asset filename must not be empty".to_owned(),
        ));
    }
    let rel = Path::new(name);
    if rel.is_absolute() {
        return Err(CliError::Validation(
            "asset filename must be a relative path".to_owned(),
        ));
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                let Some(s) = part.to_str() else {
                    return Err(CliError::Validation(
                        "asset filename must be UTF-8".to_owned(),
                    ));
                };
                if s.is_empty()
                    || s == "."
                    || s == ".."
                    || !s.bytes().all(|b| {
                        matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-')
                    })
                {
                    return Err(CliError::Validation(format!(
                        "invalid asset filename component '{s}'"
                    )));
                }
            }
            _ => {
                return Err(CliError::Validation(format!(
                    "asset filename must not traverse directories: {name}"
                )));
            }
        }
    }
    Ok(rel)
}

/// The directory a group downloads into: `explicit` when given, otherwise `managed_leaf` under the managed models directory.
fn resolve_destination_dir(
    layout: &RuntimeLayout,
    explicit: Option<&Path>,
    managed_leaf: &str,
    label: &str,
) -> Result<PathBuf, CliError> {
    if let Some(raw) = explicit {
        let abs = std::path::absolute(raw).map_err(|source| CliError::Io {
            context: format!("cannot resolve {label}"),
            source,
        })?;
        let clean = validate_clean_absolute_path(&abs, label)?;
        ensure_no_symlink_components(&clean, label)?;
        if let RuntimeLayout::Staged(staged) = layout
            && at_or_below_directory(&clean, &staged.package_dir)?
        {
            return Err(CliError::Validation(format!(
                "{label} must be outside the immutable package directory"
            )));
        }
        Ok(clean)
    } else {
        let managed = layout.managed_models_dir()?;
        let dest = managed.join(managed_leaf);
        ensure_no_symlink_components(&dest, label)?;
        Ok(dest)
    }
}

fn curl_environment() -> Result<BTreeMap<String, String>, CliError> {
    const BLOCKED_PREFIXES: &[&str] = &["HF_", "HUGGING_FACE_", "HUGGINGFACE_"];
    let mut env = BTreeMap::new();
    for (key, value) in std::env::vars_os() {
        let Ok(k) = key.into_string() else {
            continue;
        };
        if BLOCKED_PREFIXES.iter().any(|p| k.starts_with(p))
            || matches!(
                k.as_str(),
                "PYTHONPATH" | "PYTHONHOME" | "TOKSPUR_HF_BASE_URL"
            )
        {
            continue;
        }
        if let Ok(v) = value.into_string() {
            env.insert(k, v);
        }
    }
    env.insert("HF_HUB_DISABLE_IMPLICIT_TOKEN".to_owned(), "1".to_owned());
    env.insert("DO_NOT_TRACK".to_owned(), "1".to_owned());
    Ok(env)
}

/// Fails once a stop signal has arrived, so an interrupted pull adopts and configures nothing.
fn ensure_not_interrupted() -> Result<(), CliError> {
    if tokspur_sys::stop_requested() {
        return Err(CliError::Validation(
            "Download interrupted; re-run 'tokspur pull' to resume".to_owned(),
        ));
    }
    Ok(())
}

/// Runs curl to completion. A stop signal sent only to the CLI (SIGTERM, or SIGINT from another process) does not reach curl, so it is passed on once and the wait continues until curl has gone.
fn run_curl(cmd: &mut Command) -> Result<(ExitStatus, String), CliError> {
    // The body goes to the partial file. Only the three-digit HTTP status uses the pipe.
    let mut child = cmd
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|source| CliError::Io {
            context: "cannot execute /usr/bin/curl".to_owned(),
            source,
        })?;
    let mut forwarded = false;
    loop {
        if let Some(status) = child.try_wait().map_err(|source| CliError::Io {
            context: "cannot wait for /usr/bin/curl".to_owned(),
            source,
        })? {
            let mut response = String::new();
            if let Some(mut pipe) = child.stdout.take() {
                pipe.read_to_string(&mut response)
                    .map_err(|source| CliError::Io {
                        context: "cannot read the download response code".to_owned(),
                        source,
                    })?;
            }
            return Ok((status, response));
        }
        if tokspur_sys::stop_requested() && !forwarded {
            forwarded = true;
            if let Err(source) = tokspur_sys::process::kill(child.id() as i32, tokspur_sys::SIGTERM)
                && source.raw_os_error() != Some(tokspur_sys::ESRCH)
            {
                return Err(CliError::Io {
                    context: "cannot interrupt /usr/bin/curl".to_owned(),
                    source,
                });
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// curl's exit status when a transfer would exceed `--max-filesize`.
const CURL_FILESIZE_EXCEEDED: i32 = 63;

/// Whether a failed curl invocation is a transient transport or HTTP failure safe to retry from the saved `.part` offset.
fn is_transient_curl_failure(code: Option<i32>, response_code: &str) -> bool {
    match code {
        // DNS, connect, partial transfer, timeout, empty reply and mid-stream recv reset.
        Some(6 | 7 | 18 | 28 | 52 | 56) => true,
        Some(22) => matches!(
            response_code.trim(),
            "408" | "429" | "500" | "502" | "503" | "504"
        ),
        _ => false,
    }
}

/// The least `--max-filesize` given to curl. Before 8.11.0 curl also counts the cap against the body of each redirect it follows, and the model host answers `/resolve/` with a redirect whose body is a kilobyte or two, so a smaller cap fails the transfer on the redirect (and macOS ships 8.7.1).
const MIN_TRANSFER_CAP: u64 = 64 << 10;

/// The `--max-filesize` for a transfer into a partial file of `part_len` bytes: what the file still lacks, but never less than a redirect body may need. A file is held to its pin by the size check after the transfer.
fn transfer_cap(expected_size: u64, part_len: u64) -> u64 {
    expected_size.saturating_sub(part_len).max(MIN_TRANSFER_CAP)
}

/// The curl arguments for one asset transfer into `part_path`, of at most `max_transfer` bytes.
fn curl_arguments(
    url: &str,
    part_path: &Path,
    allow_http: bool,
    resume: bool,
    max_transfer: u64,
    progress_bar: bool,
) -> Vec<OsString> {
    // `-q` only works as the first argument. It stops curl reading the caller's ~/.curlrc, whose settings (netrc credentials, extra headers, a proxy, `insecure`) would otherwise apply to a download promised to send no tokens.
    let mut args: Vec<OsString> = [
        "-q",
        "--fail",
        "--location",
        "--proto",
        if allow_http { "=http,https" } else { "=https" },
        "--write-out",
        "%{response_code}",
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    if progress_bar {
        args.push("--progress-bar".into());
    } else {
        args.extend(["--silent".into(), "--show-error".into()]);
    }
    if resume {
        args.extend(["--continue-at".into(), "-".into()]);
    }
    // curl counts the cap against the body of each response, so on a resume it is what the partial file still lacks (see `transfer_cap`). A larger declared length is refused before anything is written, and a body with no declared length is cut off at the cap (curl 8.4.0 and later; an older curl only checks a declared length, and the size check after the transfer catches the rest).
    args.extend(["--max-filesize".into(), max_transfer.to_string().into()]);
    args.extend(["--output".into(), part_path.into(), "--".into(), url.into()]);
    args
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    const MIB: f64 = (1u64 << 20) as f64;
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= (1u64 << 20) {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

#[allow(clippy::too_many_arguments)]
fn pull_single_asset(
    base_url: &str,
    allow_http: bool,
    env: &BTreeMap<String, String>,
    repo: &str,
    revision: &str,
    dest_dir: &Path,
    spec: &Json,
    cache: &mut BTreeMap<PathBuf, Json>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    ensure_not_interrupted()?;
    let name = json_str(spec, "name")?;
    let expected_size = json_u64(spec, "size")?;
    let rel = validate_asset_rel_path(name)?;
    let dest_path = dest_dir.join(rel);
    if let Some(already) = cache.get(&dest_path) {
        return Ok(already.clone());
    }

    let parent = dest_path
        .parent()
        .ok_or_else(|| CliError::Validation("destination asset has no parent".to_owned()))?;
    ensure_no_symlink_components(parent, "download directory")?;
    fs::create_dir_all(parent).map_err(|source| CliError::Io {
        context: "cannot create model download directory".to_owned(),
        source,
    })?;
    ensure_no_symlink_components(parent, "download directory")?;

    let file_name_str = dest_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| CliError::Validation("asset filename must be UTF-8".to_owned()))?;
    let part_path = parent.join(format!("{file_name_str}.part"));

    match fs::symlink_metadata(&dest_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(CliError::Validation(format!(
                "Refusing symlink asset path: {name}"
            )));
        }
        Ok(_) => {
            let record = verify_asset(&dest_path, spec)?;
            if let Ok(part_meta) = fs::symlink_metadata(&part_path)
                && part_meta.file_type().is_file()
            {
                let _ignored = fs::remove_file(&part_path);
            }
            writeln!(out, "Already verified: {name}").map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
            out.flush().map_err(|source| CliError::Io {
                context: "stdout flush failed".to_owned(),
                source,
            })?;
            cache.insert(dest_path, record.clone());
            return Ok(record);
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(CliError::Io {
                context: format!("cannot inspect {name}"),
                source,
            });
        }
    }

    // With --retry, macOS curl 8.14.1 can print error 63 and exit successfully.
    // Run each attempt separately, rechecking the partial file and its cap on every retry.
    let mut retries = 0;
    loop {
        ensure_not_interrupted()?;
        ensure_no_symlink_components(parent, "download directory")?;
        let part_len = match fs::symlink_metadata(&part_path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    return Err(CliError::Validation(format!(
                        "Partial download path must be a regular file: {name}.part"
                    )));
                }
                if meta.nlink() != 1 {
                    return Err(CliError::Validation(format!(
                        "Partial download file must not have multiple hard links: {name}.part"
                    )));
                }
                if meta.len() > expected_size {
                    fs::remove_file(&part_path).map_err(|source| CliError::Io {
                        context: "cannot remove oversized partial download".to_owned(),
                        source,
                    })?;
                    0
                } else {
                    meta.len()
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
            Err(source) => {
                return Err(CliError::Io {
                    context: format!("cannot inspect partial download {name}.part"),
                    source,
                });
            }
        };

        if part_len == expected_size {
            break;
        }
        let url = format!("{base_url}/{repo}/resolve/{revision}/{name}");
        if part_len > 0 {
            writeln!(
                out,
                "Resuming {repo}/{name} ({} / {})...",
                format_bytes(part_len),
                format_bytes(expected_size)
            )
            .map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
        } else {
            writeln!(
                out,
                "Downloading {repo}/{name} ({})...",
                format_bytes(expected_size)
            )
            .map_err(|source| CliError::Io {
                context: "stdout write failed".to_owned(),
                source,
            })?;
        }
        out.flush().map_err(|source| CliError::Io {
            context: "stdout flush failed".to_owned(),
            source,
        })?;

        let mut cmd = Command::new("/usr/bin/curl");
        cmd.env_clear().envs(env).args(curl_arguments(
            &url,
            &part_path,
            allow_http,
            part_len > 0,
            transfer_cap(expected_size, part_len),
            std::io::stderr().is_terminal(),
        ));

        let (status, response) = run_curl(&mut cmd)?;
        ensure_not_interrupted()?;
        // The cap can exceed what a small file or a nearly complete one still lacks. Nothing of a partial file past its pin can be resumed, so it goes now rather than on the next run.
        let oversized = fs::symlink_metadata(&part_path)
            .is_ok_and(|meta| meta.file_type().is_file() && meta.len() > expected_size);
        if oversized {
            let _ignored = fs::remove_file(&part_path);
        }
        if oversized || status.code() == Some(CURL_FILESIZE_EXCEEDED) {
            return Err(CliError::Validation(format!(
                "Refusing {repo}/{name}: the server offered more than the pinned {expected_size} bytes"
            )));
        }
        if status.success() {
            break;
        }
        if !is_transient_curl_failure(status.code(), &response) || retries == 3 {
            return Err(CliError::Validation(format!(
                "Failed to download {repo}/{name}; re-run 'tokspur pull' to resume"
            )));
        }
        retries += 1;
        for _ in 0..40 {
            ensure_not_interrupted()?;
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    writeln!(out, "Verifying: {name}").map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    out.flush().map_err(|source| CliError::Io {
        context: "stdout flush failed".to_owned(),
        source,
    })?;

    let record = publish_verified_part(&part_path, &dest_path, spec)?;
    cache.insert(dest_path, record.clone());
    Ok(record)
}

fn group_files<'a>(
    specs: &'a Json,
    group_key: &str,
) -> Result<(&'a Json, &'a Vec<Json>), CliError> {
    let group_obj = specs.find(group_key).ok().flatten().ok_or_else(|| {
        CliError::Validation(format!("flash-next-assets.json missing {group_key}"))
    })?;
    let files = group_obj
        .find("files")
        .ok()
        .flatten()
        .and_then(|f| f.array().ok())
        .ok_or_else(|| {
            CliError::Validation(format!("flash-next-assets.json {group_key} missing files"))
        })?;
    Ok((group_obj, files))
}

#[allow(clippy::too_many_arguments)]
fn pull_group(
    specs: &Json,
    group_key: &str,
    dest_dir: &Path,
    base_url: &str,
    allow_http: bool,
    env: &BTreeMap<String, String>,
    cache: &mut BTreeMap<PathBuf, Json>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let (group_obj, files) = group_files(specs, group_key)?;
    pull_files(
        json_str(group_obj, "repo")?,
        json_str(group_obj, "revision")?,
        files,
        dest_dir,
        base_url,
        allow_http,
        env,
        cache,
        out,
    )
}

/// Downloads and verifies `files` of `repo` at the pinned `revision` into `dest_dir`, and returns the adoption record for them.
#[allow(clippy::too_many_arguments)]
fn pull_files(
    repo: &str,
    revision: &str,
    files: &[Json],
    dest_dir: &Path,
    base_url: &str,
    allow_http: bool,
    env: &BTreeMap<String, String>,
    cache: &mut BTreeMap<PathBuf, Json>,
    out: &mut dyn Write,
) -> Result<Json, CliError> {
    let _leaf = repo_leaf_name(repo)?;
    let revision = validate_pinned_revision(revision)?;

    ensure_no_symlink_components(dest_dir, "model destination directory")?;
    fs::create_dir_all(dest_dir).map_err(|source| CliError::Io {
        context: "cannot create model destination directory".to_owned(),
        source,
    })?;

    let mut verified = Vec::with_capacity(files.len());
    for spec in files {
        verified.push(pull_single_asset(
            base_url, allow_http, env, repo, revision, dest_dir, spec, cache, out,
        )?);
    }

    let resolved_dir = fs::canonicalize(dest_dir).map_err(|source| CliError::Io {
        context: "cannot resolve model destination directory".to_owned(),
        source,
    })?;
    let resolved_str = resolved_dir.to_str().ok_or_else(|| {
        CliError::Validation("model directory path is not valid UTF-8".to_owned())
    })?;

    Ok(Json::new_object([
        ("directory", Json::from(resolved_str)),
        ("assets", Json::Array(verified)),
    ]))
}

fn resolve_pull_port(
    layout: &RuntimeLayout,
    tokspur_base: &Path,
    explicit_port: Option<u32>,
) -> Result<u32, CliError> {
    if let Some(p) = explicit_port {
        if !(1024..=65535).contains(&p) {
            return Err(CliError::Validation(
                "Use an unprivileged local port".to_owned(),
            ));
        }
        return Ok(p);
    }
    let configured_path = tokspur_base.join("configured.json");
    if configured_path.is_file()
        && let Ok(existing) = read_json_file(&configured_path)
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

const PULL_GIB: u64 = 1024 * 1024 * 1024;
const PULL_DISK_HEADROOM_THRESHOLD: u64 = 64 * 1024 * 1024;
const PULL_DISK_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

pub(crate) fn check_pull_host_memory(
    total_mem: u64,
    required_gib: u64,
    model: ModelProfile,
    allow_unsupported_host: bool,
) -> Result<(), CliError> {
    if allow_unsupported_host || total_mem >= required_gib.saturating_mul(PULL_GIB) {
        return Ok(());
    }
    let host_gib = total_mem / PULL_GIB;
    if model == ModelProfile::FlashNext && total_mem >= 32 * PULL_GIB {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; Flash-Next requires {required_gib} GiB. Run 'tokspur --model qwen4 pull --dflash2' for Qwen4-35B-A3B, or pass --allow-unsupported-host to stage weights on disk."
        )))
    } else if total_mem < 32 * PULL_GIB {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; Tokspur requires at least 32 GiB unified memory for Qwen4-35B-A3B (or 128 GiB for Flash-Next). Pass --allow-unsupported-host to stage weights on disk."
        )))
    } else {
        Err(CliError::Validation(format!(
            "This Mac has {host_gib} GiB unified memory; the selected profile requires {required_gib} GiB. Pass --allow-unsupported-host to stage weights on disk."
        )))
    }
}

pub(crate) fn check_pull_disk_budget(
    available_bytes: u64,
    remaining_bytes: u64,
) -> Result<(), CliError> {
    if remaining_bytes == 0 {
        return Ok(());
    }
    let reserve = if remaining_bytes >= PULL_DISK_HEADROOM_THRESHOLD {
        PULL_DISK_HEADROOM_BYTES
    } else {
        0
    };
    let Some(required_bytes) = remaining_bytes.checked_add(reserve) else {
        return Err(CliError::Validation(
            "Insufficient disk space: required download size overflowed".to_owned(),
        ));
    };
    if available_bytes < required_bytes {
        let avail_gib = (available_bytes as f64) / (PULL_GIB as f64);
        let req_gib = (required_bytes as f64) / (PULL_GIB as f64);
        return Err(CliError::Validation(format!(
            "Insufficient free disk space: {avail_gib:.2} GiB available, {req_gib:.2} GiB required. Pass --skip-disk-check to download anyway."
        )));
    }
    Ok(())
}

/// What one destination directory still needs, with the volume that holds it and that volume's free space.
struct PullDestination {
    volume: u64,
    available_bytes: u64,
    remaining_bytes: u64,
}

/// Checks free space once per volume. Directories on one volume share its free space, so what each still needs is added up first.
fn check_pull_disk_budgets(destinations: &[PullDestination]) -> Result<(), CliError> {
    let mut volumes: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for destination in destinations {
        let (available, remaining) = volumes
            .entry(destination.volume)
            .or_insert((destination.available_bytes, 0));
        *available = (*available).min(destination.available_bytes);
        *remaining = remaining.saturating_add(destination.remaining_bytes);
    }
    for (available, remaining) in volumes.into_values() {
        check_pull_disk_budget(available, remaining)?;
    }
    Ok(())
}

/// The device that holds `dest_dir` and its free bytes, read from the nearest ancestor that exists.
fn query_destination_volume(dest_dir: &Path) -> Result<(u64, u64), CliError> {
    let mut probe = dest_dir;
    while !probe.exists() {
        probe = probe.parent().ok_or_else(|| {
            CliError::Validation("destination directory has no existing ancestor".to_owned())
        })?;
    }
    let dir_file = File::open(probe).map_err(|source| CliError::Io {
        context: "cannot open destination ancestor for disk space check".to_owned(),
        source,
    })?;
    let volume = dir_file
        .metadata()
        .map_err(|source| CliError::Io {
            context: "cannot identify the destination volume for disk space check".to_owned(),
            source,
        })?
        .dev();
    let space = filesystem_space(dir_file.as_fd()).map_err(|source| CliError::Io {
        context: "cannot query free disk space (fstatvfs)".to_owned(),
        source,
    })?;
    Ok((volume, space.available_bytes))
}

fn group_remaining_bytes(specs: &Json, group_key: &str, dest_dir: &Path) -> Result<u64, CliError> {
    files_remaining_bytes(group_files(specs, group_key)?.1, dest_dir)
}

/// The bytes `files` still lack in `dest_dir`, counting verified-size files as complete and partial downloads as resumable.
fn files_remaining_bytes(files: &[Json], dest_dir: &Path) -> Result<u64, CliError> {
    let mut total: u64 = 0;
    for spec in files {
        let expected_size = json_u64(spec, "size")?;
        let needed = if let Ok(name) = json_str(spec, "name")
            && let Ok(rel) = validate_asset_rel_path(name)
        {
            let final_path = dest_dir.join(rel);
            let mut part_os = OsString::from(&final_path);
            part_os.push(".part");
            let part_path = PathBuf::from(part_os);
            if let Ok(meta) = fs::symlink_metadata(&final_path)
                && meta.file_type().is_file()
                && meta.len() == expected_size
            {
                0
            } else if let Ok(pmeta) = fs::symlink_metadata(&part_path)
                && pmeta.file_type().is_file()
                && pmeta.len() <= expected_size
            {
                expected_size - pmeta.len()
            } else {
                expected_size
            }
        } else {
            expected_size
        };
        total = total.saturating_add(needed);
    }
    Ok(total)
}

/// Downloads and verifies pinned weights into the managed models directory (or `--dir`), writes `adoption.json`, and configures local state.
pub fn pull_weights(
    layout: &RuntimeLayout,
    opts: &PullOptions,
    out: &mut dyn Write,
) -> Result<(), CliError> {
    if let Some(p) = opts.port
        && !(1024..=65535).contains(&p)
    {
        return Err(CliError::Validation(
            "Use an unprivileged local port".to_owned(),
        ));
    }
    let (base_url, allow_http) = resolve_hf_base_url()?;
    let env = curl_environment()?;
    let tokspur_base = layout.tokspur_base()?;
    let _lock = StateLock::acquire(&tokspur_base)?;
    let _signal_guard = SignalGuard::install()?;

    let specs = read_json_file(&layout.assets_profile_path())?;
    let target_group =
        specs.find("target").ok().flatten().ok_or_else(|| {
            CliError::Validation("flash-next-assets.json missing target".to_owned())
        })?;
    let draft_group =
        specs.find("draft").ok().flatten().ok_or_else(|| {
            CliError::Validation("flash-next-assets.json missing draft".to_owned())
        })?;
    let target_repo = json_str(target_group, "repo")?;
    let draft_repo = json_str(draft_group, "repo")?;

    let target_dir = resolve_destination_dir(
        layout,
        opts.dir.as_deref(),
        repo_leaf_name(target_repo)?,
        "model directory",
    )?;
    let draft_dir = if opts.dir.is_some() || target_repo == draft_repo {
        target_dir.clone()
    } else {
        resolve_destination_dir(layout, None, repo_leaf_name(draft_repo)?, "draft directory")?
    };

    let include_dflash2 =
        opts.dflash2 || opts.dflash2_dir.is_some() || opts.dflash2_variant.is_some();
    // An unknown variant, or one the profile cannot download, is refused here, before any transfer starts.
    let dflash2_plan = if include_dflash2 {
        let checkpoint = select_dflash2_checkpoint(&specs, opts.dflash2_variant.as_deref())?;
        let revision = match (checkpoint.revision, checkpoint.variant) {
            (Some(revision), _) => validate_pinned_revision(revision)?,
            (None, variant) => {
                let cli = match layout.model() {
                    ModelProfile::FlashNext => "tokspur",
                    ModelProfile::Qwen4 => "tokspur --model qwen4",
                };
                return Err(CliError::Validation(format!(
                    "DFlash2 variant '{}' has no pinned revision, so it cannot be downloaded; verify a local copy with '{cli} adopt --dflash2-dir <dir>'",
                    variant.unwrap_or("default")
                )));
            }
        };
        // A variant has a managed directory of its own, so the primary checkpoint's files stay in place.
        let df_dir = resolve_destination_dir(
            layout,
            opts.dflash2_dir.as_deref(),
            &checkpoint.managed_leaf()?,
            "DFlash2 directory",
        )?;
        Some((checkpoint, revision, df_dir))
    } else {
        None
    };

    let include_mtp = !crate::state::target_only(&specs)
        || opts.mtp
        || crate::state::directory_has_candidate_assets(&specs, "draft", &draft_dir)?;

    let total_mem = effective_host_memsize_bytes().map_err(|source| CliError::Io {
        context: "cannot query hw.memsize".to_owned(),
        source,
    })?;
    let hw_profile = read_json_file(&layout.hardware_profile_path_for_ram(total_mem))?;
    let required_gib = hw_profile
        .find("hardware")
        .ok()
        .flatten()
        .and_then(|h| h.find("unified_memory_gib").ok().flatten())
        .and_then(|v| v.unsigned_integer().ok())
        .unwrap_or(128);
    check_pull_host_memory(
        total_mem,
        required_gib,
        layout.model(),
        opts.allow_unsupported_host,
    )?;

    let mut per_dir_needed: BTreeMap<PathBuf, u64> = BTreeMap::new();
    *per_dir_needed.entry(target_dir.clone()).or_insert(0) = per_dir_needed
        .get(&target_dir)
        .copied()
        .unwrap_or(0)
        .saturating_add(group_remaining_bytes(&specs, "target", &target_dir)?);
    if include_mtp {
        let add = group_remaining_bytes(&specs, "draft", &draft_dir)?;
        let cur = per_dir_needed.entry(draft_dir.clone()).or_insert(0);
        *cur = cur.saturating_add(add);
    }
    if let Some((ref checkpoint, _, ref df_dir)) = dflash2_plan {
        let add = files_remaining_bytes(checkpoint.files, df_dir)?;
        let cur = per_dir_needed.entry(df_dir.clone()).or_insert(0);
        *cur = cur.saturating_add(add);
    }
    if !opts.skip_disk_check {
        let mut destinations = Vec::with_capacity(per_dir_needed.len());
        for (dir, needed) in &per_dir_needed {
            if *needed > 0 {
                let (volume, available_bytes) = query_destination_volume(dir)?;
                destinations.push(PullDestination {
                    volume,
                    available_bytes,
                    remaining_bytes: *needed,
                });
            }
        }
        check_pull_disk_budgets(&destinations)?;
    }

    let licence = match layout.model() {
        crate::layout::ModelProfile::FlashNext => {
            format!("Qwen Community License 1.0 ({QWEN_LICENCE_URL})")
        }
        crate::layout::ModelProfile::Qwen4 => {
            format!("Apache-2.0 (Qwen/Qwen4-35B-A3B, {QWEN4_LICENCE_URL})")
        }
    };
    writeln!(out, "Model licence: {licence}").map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    if include_dflash2 {
        let drafter_terms = match layout.model() {
            crate::layout::ModelProfile::FlashNext => {
                "Drafter licence: Apache-2.0 checkpoint subject to Qwen Community License 1.0"
            }
            crate::layout::ModelProfile::Qwen4 => {
                "Drafter checkpoint: Apache-2.0 (https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2)"
            }
        };
        writeln!(out, "{drafter_terms}").map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
    }
    out.flush().map_err(|source| CliError::Io {
        context: "stdout flush failed".to_owned(),
        source,
    })?;

    let mut verified_cache = BTreeMap::new();
    let mut fields: Vec<(&str, Json)> = vec![
        ("schema", Json::integer(1)),
        ("verification", Json::from("full-sha256")),
    ];
    fields.push((
        "target",
        pull_group(
            &specs,
            "target",
            &target_dir,
            &base_url,
            allow_http,
            &env,
            &mut verified_cache,
            out,
        )?,
    ));
    if include_mtp {
        fields.push((
            "draft",
            pull_group(
                &specs,
                "draft",
                &draft_dir,
                &base_url,
                allow_http,
                &env,
                &mut verified_cache,
                out,
            )?,
        ));
    }
    // The variant to name in the serve command: one pulled into its managed directory, where `serve --dflash2-variant` looks for it.
    let managed_variant = dflash2_plan
        .as_ref()
        .filter(|_| opts.dflash2_dir.is_none())
        .and_then(|(checkpoint, _, _)| checkpoint.variant);
    if let Some((checkpoint, revision, df_dir)) = dflash2_plan {
        fields.push((
            "dflash2_draft",
            pull_files(
                checkpoint.repo,
                revision,
                checkpoint.files,
                &df_dir,
                &base_url,
                allow_http,
                &env,
                &mut verified_cache,
                out,
            )?,
        ));
    } else if let Some(existing_df) = preserved_dflash2_group(&tokspur_base, &specs) {
        fields.push(("dflash2_draft", existing_df));
    }

    // The last point at which a stop signal cancels the pull: once the adoption is written, the short configuration step runs to completion.
    ensure_not_interrupted()?;
    finalize_and_write_adoption(&tokspur_base, &specs, Json::new_object(fields), out)?;
    let port = resolve_pull_port(layout, &tokspur_base, opts.port)?;
    configure_runtime_locked(layout, &tokspur_base, port, opts.port.is_some(), out)?;

    if let Some(variant) = managed_variant {
        let serve = if crate::state::target_only(&specs) {
            "tokspur --model qwen4 serve --drafter dflash2"
        } else {
            "tokspur serve --speed-preset --drafter dflash2"
        };
        writeln!(
            out,
            "Ready. Start serving with: {serve} --dflash2-variant {variant}\nThe '{variant}' drafter stays selected until another is pulled or served; --dflash2-variant default returns to the default drafter."
        )
    } else if crate::state::target_only(&specs) && include_dflash2 {
        writeln!(
            out,
            "Ready. Start serving with: tokspur --model qwen4 serve --drafter dflash2"
        )
    } else if crate::state::target_only(&specs) && include_mtp {
        writeln!(
            out,
            "Ready. Start serving with: tokspur --model qwen4 serve --drafter mtp"
        )
    } else if crate::state::target_only(&specs) {
        writeln!(
            out,
            "Ready. Start serving with: tokspur --model qwen4 serve"
        )
    } else if include_dflash2 {
        writeln!(
            out,
            "Ready. Start serving with: tokspur serve --speed-preset --drafter dflash2"
        )
    } else {
        writeln!(
            out,
            "Ready. Start serving with: tokspur serve --speed-preset"
        )
    }
    .map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curl_arguments_skip_the_curlrc_and_cap_the_transfer() {
        for (allow_http, resume, progress_bar) in [(false, false, false), (true, true, true)] {
            let args = curl_arguments(
                "https://huggingface.co/owner/repo/resolve/rev/file.gguf",
                Path::new("/models/file.gguf.part"),
                allow_http,
                resume,
                4096,
                progress_bar,
            );
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--max-filesize" && w[1] == "4096")
            );
            // curl honours `-q` only in first position.
            assert_eq!(args[0], "-q");
            assert!(!args.iter().any(|a| a == "--retry"));
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--write-out" && w[1] == "%{response_code}")
            );
            assert_eq!(args.iter().filter(|arg| *arg == "-q").count(), 1);
            let protocols = if allow_http { "=http,https" } else { "=https" };
            assert!(
                args.windows(2)
                    .any(|w| w[0] == "--proto" && w[1] == protocols)
            );
            assert_eq!(
                args.windows(2)
                    .any(|w| w[0] == "--continue-at" && w[1] == "-"),
                resume
            );
            assert_eq!(
                args[args.len() - 4..],
                [
                    "--output",
                    "/models/file.gguf.part",
                    "--",
                    "https://huggingface.co/owner/repo/resolve/rev/file.gguf"
                ]
            );
        }
    }

    #[test]
    fn transfer_cap_is_what_is_left_but_never_below_a_redirect_body() {
        const GIB: u64 = 1 << 30;
        assert_eq!(transfer_cap(40 * GIB, 0), 40 * GIB);
        assert_eq!(transfer_cap(40 * GIB, GIB), 39 * GIB);
        assert_eq!(
            transfer_cap(40 * GIB, 40 * GIB - MIN_TRANSFER_CAP - 1),
            MIN_TRANSFER_CAP + 1
        );
        // A small file, and a large one with little left, keep room for the redirect.
        assert_eq!(transfer_cap(1015, 0), MIN_TRANSFER_CAP);
        assert_eq!(transfer_cap(40 * GIB, 40 * GIB - 100), MIN_TRANSFER_CAP);
        assert_eq!(transfer_cap(1015, 1015), MIN_TRANSFER_CAP);
    }

    #[test]
    fn pull_host_memory_and_disk_guards_recommend_qwen4_and_honour_override() {
        const GIB: u64 = 1 << 30;
        let err_64 =
            check_pull_host_memory(64 * GIB, 128, ModelProfile::FlashNext, false).unwrap_err();
        assert!(
            err_64
                .to_string()
                .contains("tokspur --model qwen4 pull --dflash2")
        );
        assert!(check_pull_host_memory(64 * GIB, 128, ModelProfile::FlashNext, true).is_ok());

        let err_16 = check_pull_host_memory(16 * GIB, 32, ModelProfile::Qwen4, false).unwrap_err();
        assert!(err_16.to_string().contains("--allow-unsupported-host"));
        assert!(check_pull_host_memory(32 * GIB, 32, ModelProfile::Qwen4, false).is_ok());

        assert!(check_pull_disk_budget(0, 0).is_ok());
        assert!(check_pull_disk_budget(4096, 2048).is_ok());
        assert!(check_pull_disk_budget(1024, 2048).is_err());
        assert!(check_pull_disk_budget(33 * GIB, 33 * GIB).is_err());
        assert!(check_pull_disk_budget(34 * GIB, 33 * GIB).is_ok());
        let err_disk = check_pull_disk_budget(GIB, 2 * GIB).unwrap_err();
        assert!(err_disk.to_string().contains("--skip-disk-check"));
    }

    #[test]
    fn pull_disk_guard_adds_up_directories_on_one_volume() {
        const GIB: u64 = 1 << 30;
        let on = |volume: u64, remaining_gib: u64| PullDestination {
            volume,
            available_bytes: 30 * GIB,
            remaining_bytes: remaining_gib * GIB,
        };
        // Each directory fits alone, and both fit when they are on different volumes.
        assert!(check_pull_disk_budgets(&[on(1, 20)]).is_ok());
        assert!(check_pull_disk_budgets(&[on(1, 20), on(2, 20)]).is_ok());
        // On one volume the two share its 30 GiB.
        assert!(check_pull_disk_budgets(&[on(1, 20), on(1, 20)]).is_err());
        assert!(check_pull_disk_budgets(&[on(1, 20), on(1, 9)]).is_ok());
        assert!(check_pull_disk_budgets(&[on(1, 20), on(2, 5), on(1, 10)]).is_err());
        assert!(check_pull_disk_budgets(&[]).is_ok());
    }

    #[test]
    fn transient_curl_filter_retries_transport_and_5xx_but_rejects_cap_and_4xx() {
        for code in [6, 7, 18, 28, 52, 56] {
            assert!(is_transient_curl_failure(Some(code), "000"));
            assert!(is_transient_curl_failure(Some(code), "200"));
        }
        for status in ["408", "429", "500", "502", "503", "504"] {
            assert!(is_transient_curl_failure(Some(22), status));
        }
        for status in ["400", "401", "403", "404", "416", "000"] {
            assert!(!is_transient_curl_failure(Some(22), status));
        }
        assert!(!is_transient_curl_failure(
            Some(CURL_FILESIZE_EXCEEDED),
            "200"
        ));
        assert!(!is_transient_curl_failure(None, "503"));
    }
}
