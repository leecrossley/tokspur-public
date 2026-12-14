#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use tokspur_cli::state::StateLock;
use tokspur_cli::verify::{
    NATIVE_SOURCE_SCOPE, audit_macho_dependencies, collect_native_sources, collect_rust_sources,
    inspect_and_hash_nofollow, is_native_build_input,
};
use tokspur_json::{Json, parse_json};
use tokspur_sys::process::kill;
use tokspur_sys::{ESRCH, SIGINT, SIGTERM};
use tokspur_text::sha256::{Sha256, hex};

/// The packaged CLI can inspect config metadata on a machine with no Tokspur
/// state, target shards, draft sidecar, or built worker.
#[test]
fn check_model_config_before_adoption() {
    let dir = TempDir::new("model-config");
    let path = dir.0.join("config.json");
    let layers: Vec<_> = (0..48)
        .map(|i| {
            if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let text = format!(
        r#"{{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48,
        "vocab_size":248320,"num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,
        "num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640,
        "shared_expert_intermediate_size":640,"full_attention_interval":4,"linear_conv_kernel_dim":4,
        "linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,
        "linear_value_head_dim":128,"hc_count":4,"hc_lowrank":320,"indexer_n_heads":4,
        "indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,"indexer_compress_ratio":4,
        "ngram_size":3,"heads_per_ngram":8,"ple_conv_kernel_size":4,"ple_embed_dim":2560,
        "rms_norm_eps":1e-6,"partial_rotary_factor":0.25,"rope_parameters":{{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[11,11,10]}},
        "max_position_embeddings":262144,"layer_types":{layers:?},"ple_layer_ids":[2]}}"#
    );
    let check = |config: &str| {
        fs::write(&path, config).unwrap();
        Command::new(env!("CARGO_BIN_EXE_tokspur"))
            .current_dir(&dir.0)
            .env("TOKSPUR_STATE_ROOT", dir.0.join("unused-state"))
            .arg("check-model-config")
            .arg(&path)
            .output()
            .unwrap()
    };
    let nested = format!(
        r#"{{"model_type":"qwen4_exp","vision_config":{{"hidden_size":64}},"text_config":{text}}}"#
    );
    let qwen4 = text
        .replace("qwen4_exp_text", "qwen4_moe_text")
        .replace("2560", "2048")
        .replace("640", "512")
        .replace(r#""num_experts":512"#, r#""num_experts":256"#)
        .replace(r#""num_experts_per_tok":10"#, r#""num_experts_per_tok":8"#)
        .replace(r#""num_attention_heads":24"#, r#""num_attention_heads":16"#)
        .replace(r#""num_hidden_layers":48"#, r#""num_hidden_layers":40"#)
        .replace(
            r#""linear_num_value_heads":48"#,
            r#""linear_num_value_heads":32"#,
        )
        .replace(r#""hc_lowrank":320"#, r#""hc_lowrank":256"#)
        .replace(&format!("{layers:?}"), &format!("{:?}", &layers[..40]));
    let positive = check(&qwen4);
    assert!(positive.status.success(), "{positive:?}");
    assert!(String::from_utf8_lossy(&positive.stdout).contains("Qwen4-35B-A3B"));
    assert!(
        !check(&qwen4.replace(r#""hc_lowrank":256"#, r#""hc_lowrank":320"#))
            .status
            .success()
    );
    let duplicate = nested.replace(r#""vision_config":"#, r#""hidden_size":2560,"rms_norm_eps":0.000001,"rope_scaling":{"rope_theta":1e7},"vision_config":"#);
    let valid_bounds = nested.replace("1e-6", "0.01").replace("10000000", "1.01");
    for config in [&text, &nested, &duplicate, &valid_bounds] {
        let output = check(config);
        assert!(output.status.success(), "{output:?}");
        assert!(
            String::from_utf8(output.stdout)
                .unwrap()
                .contains("checked fields match")
        );
    }
    for invalid_rope in [
        nested.replace("[11,11,10]", "[12,10,10]"),
        nested.replacen("0.25", "0.5", 1),
        nested.replace(
            "\"vision_config\":",
            "\"partial_rotary_factor\":0.5,\"vision_config\":",
        ),
    ] {
        let output = check(&invalid_rope);
        assert_eq!(output.status.code(), Some(1));
        let report = String::from_utf8(output.stdout).unwrap();
        assert!(
            report.contains("partial_rotary_factor expected")
                || report.contains("mrope_section expected")
        );
    }
    for (field, replacement, expected) in [
        (
            r#""indexer_kv_heads":1"#,
            r#""indexer_kv_heads":2"#,
            "indexer_kv_heads expected 1",
        ),
        (
            r#""rms_norm_eps":1e-6"#,
            r#""rms_norm_eps":0"#,
            "rms_norm_eps expected",
        ),
        (
            r#""rms_norm_eps":1e-6"#,
            r#""rms_norm_eps":0.011"#,
            "rms_norm_eps expected",
        ),
        (
            r#""rope_theta":10000000"#,
            r#""rope_theta":1"#,
            "rope_theta expected",
        ),
        (
            r#""rope_theta":10000000"#,
            r#""rope_theta":"10000000""#,
            "rope_theta expected",
        ),
        (
            r#""vision_config":"#,
            r#""hidden_size":1536,"vision_config":"#,
            "root.hidden_size conflicts",
        ),
        (
            r#""vision_config":"#,
            r#""max_position_embeddings":131072,"vision_config":"#,
            "root.max_position_embeddings conflicts",
        ),
        (
            r#""vision_config":"#,
            r#""rope_theta":1000,"vision_config":"#,
            "conflicts with the other rope_theta",
        ),
        (
            r#""vision_config":"#,
            r#""rms_norm_eps":0.001,"vision_config":"#,
            "conflicts with the other rms_norm_eps",
        ),
    ] {
        let output = check(&nested.replace(field, replacement));
        assert_eq!(output.status.code(), Some(1), "{field}");
        assert!(
            String::from_utf8(output.stdout).unwrap().contains(expected),
            "{expected}"
        );
    }
    for (declaration, expected) in [
        (r#""indexer_kv_heads":1,"#, "indexer_kv_heads"),
        (r#""rms_norm_eps":1e-6,"#, "rms_norm_eps"),
        (r#""rope_theta":10000000,"#, "rope_theta"),
    ] {
        let output = check(&nested.replace(declaration, ""));
        assert_eq!(output.status.code(), Some(1));
        assert!(
            String::from_utf8(output.stdout)
                .unwrap()
                .contains(&format!("Unverified fields: {expected}"))
        );
    }
    let changed = nested
        .replace("\"num_experts_per_tok\":10", "\"num_experts_per_tok\":4")
        .replace("262144", "8192")
        .replace("linear_attention", "full_attention");
    let output = check(&changed);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("num_experts_per_tok expected 10, found 4"));
    assert!(text.contains("max_position_embeddings requires at least 65536"));
    assert!(text.contains("layer_types expected"));
    let missing = check(r#"{"model_type":"future_flash","hidden_size":2560}"#);
    assert_eq!(missing.status.code(), Some(1));
    assert!(
        String::from_utf8(missing.stdout)
            .unwrap()
            .contains("insufficient evidence")
    );
    for invalid in [
        "[]",
        "{}",
        r#"{"text_config":null,"num_hidden_layers":48}"#,
        r#"{"hidden_size":true}"#,
        r#"{"hidden_size":2560,"hidden_size":1}"#,
        "not json",
    ] {
        assert_eq!(check(invalid).status.code(), Some(1), "{invalid}");
    }
    assert!(!dir.0.join("unused-state").exists());
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static SERVE_TEST_MUTEX: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let base = fs::canonicalize(std::env::temp_dir()).unwrap();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!(
            "tokspur-cli-test-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ignored = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ignored = fs::remove_dir_all(&self.0);
    }
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex(&h.finalize())
}

#[test]
fn legacy_launcher_can_uninstall_the_upgraded_release() {
    let dir = TempDir::new("legacy-uninstall");
    let home = dir.path().join("install home");
    let bin = dir.path().join("command bin");
    let launcher = bin.join("tokspur");
    let tag = format!("v{}", env!("CARGO_PKG_VERSION"));
    let release = home.join("releases").join(&tag);
    let cli = release.join("package/tokspur");
    let data = home.join("data/saved-model");
    let run = |exe: &Path, args: &[&str]| {
        Command::new(exe)
            .env("TOKSPUR_HOME", &home)
            .env("TOKSPUR_BIN_DIR", &bin)
            .args(args)
            .output()
            .unwrap()
    };
    for purge in [false, true] {
        fs::create_dir_all(cli.parent().unwrap()).unwrap();
        fs::copy(env!("CARGO_BIN_EXE_tokspur"), &cli).unwrap();
        write_mode(
            &release.join("install.sh"),
            include_bytes!("../../../../scripts/install.sh"),
            0o700,
        );
        // v0.7.0 forwards commands it does not handle to the newly installed binary.
        let forward =
            format!("#!/bin/sh\nexec \"$TOKSPUR_HOME/releases/{tag}/package/tokspur\" \"$@\"\n");
        write_mode(&launcher, forward.as_bytes(), 0o700);
        write_mode(&data, b"keep", 0o600);
        fs::write(home.join("current"), "v0.7.0\n").unwrap();
        assert_eq!(run(&launcher, &["uninstall"]).status.code(), Some(1));
        fs::write(home.join("current"), format!("{tag}\n")).unwrap();
        assert_eq!(
            run(Path::new(env!("CARGO_BIN_EXE_tokspur")), &["uninstall"])
                .status
                .code(),
            Some(1)
        );
        assert_eq!(
            run(&launcher, &["uninstall", "--purge-data", "extra"])
                .status
                .code(),
            Some(2)
        );
        let args: &[&str] = if purge {
            &["uninstall", "--purge-data"]
        } else {
            &["uninstall"]
        };
        let result = run(&launcher, args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(!launcher.exists());
        assert!(!release.exists());
        assert_eq!(data.exists(), !purge);
    }
}

fn free_loopback_port() -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.local_addr().unwrap().port()
}

fn write_mode(path: &Path, data: &[u8], mode: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, data).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

fn dump_json(value: &Json) -> Vec<u8> {
    let mut out = value.dump().unwrap();
    out.push(b'\n');
    out
}

// The fake server takes its controls from `TOKSPUR_FAKE_*` variables: `tokspur serve` forwards only an allowlist of variables to the server, and `TOKSPUR_*` is on it.
const FAKE_SERVER_C: &str = r#"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern char **environ;

static volatile sig_atomic_t got_stop = 0;

static void on_stop(int sig) {
    (void)sig;
    got_stop = 1;
}

static void write_pid_file(const char *env_key, pid_t pid) {
    const char *path = getenv(env_key);
    if (!path || !path[0]) {
        return;
    }
    FILE *f = fopen(path, "w");
    if (f) {
        fprintf(f, "%d\n", (int)pid);
        fclose(f);
    }
}

// A model-free stand-in for the verified native pack protocol. Exercise
// argv conversion here, including absolute paths with spaces and all four shards.
static int pack_command(int argc, char **argv) {
    const char *name = strrchr(argv[0], '/');
    if (!name || strcmp(name + 1, "tokspur-native") != 0) return 5;
    const char *out = NULL, *mtp = NULL, *reserve = NULL, *chunk = NULL;
    int shards = 0;
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) return 6;
        const char *value = argv[i + 1];
        if (!strcmp(argv[i], "--output")) out = value;
        else if (!strcmp(argv[i], "--mtp")) mtp = value;
        else if (!strcmp(argv[i], "--reserve-bytes")) reserve = value;
        else if (!strcmp(argv[i], "--chunk-bytes")) chunk = value;
        else if (!strcmp(argv[i], "--gguf") && value[0] == '/' && access(value, R_OK) == 0) ++shards;
        else return 6;
    }
    if (!out || out[0] != '/' || !mtp || mtp[0] != '/' || access(mtp, R_OK) != 0 || shards != 4 || !reserve)
        return 6;
    if (strstr(out, "cancel-pending")) {
        signal(SIGTERM, on_stop);
        FILE *f = fopen(out, "w");
        if (!f) return 9;
        fputs("streaming", f);
        fclose(f);
        while (!got_stop) usleep(1000);
        unlink(out);
        return 10;
    }
    if (strstr(out, "native-refusal")) {
        fputs("native fixture refused output\n", stderr);
        return 7;
    }
    if (!strcmp(argv[1], "pack-v3-plan")) {
        if (!chunk || strcmp(chunk, "16777216")) return 8;
        printf("{\"recipe\":\"tokspur-pack-v3\",\"version\":3,\"tensor_count\":1254,\"payload_bytes\":4096,"
               "\"file_bytes\":8192,\"available_bytes\":999999,\"reserve_bytes\":%s,"
               "\"disk_ok\":%s,\"streaming_buffer_bytes\":4096,\"streaming_ceiling_bytes\":8192,\"ram_ok\":%s}\n",
               reserve, strstr(out, "disk-fail") ? "false" : "true", strstr(out, "ram-fail") ? "false" : "true");
    } else {
        if (!chunk || strcmp(chunk, "2097152") || strcmp(reserve, "1610612736")) return 8;
        printf("{\"status\":\"verified-existing\",\"recipe\":\"tokspur-pack-v3\",\"version\":3,"
               "\"tensor_count\":1254,\"payload_bytes\":4096,\"file_bytes\":8192,"
               "\"manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}\n");
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && (!strcmp(argv[1], "pack-v3-plan") || !strcmp(argv[1], "pack-v3-build")))
        return pack_command(argc, argv);
    const char *argv_out = getenv("TOKSPUR_FAKE_SERVER_ARGV_FILE");
    if (argv_out && argv_out[0]) {
        FILE *af = fopen(argv_out, "w");
        if (af) {
            for (int i = 0; i < argc; ++i) fprintf(af, "%s\n", argv[i]);
            fclose(af);
        }
    }
    const char *env_out = getenv("TOKSPUR_FAKE_SERVER_ENV_FILE");
    if (env_out && env_out[0]) {
        FILE *ef = fopen(env_out, "w");
        if (ef) {
            for (char **entry = environ; *entry; ++entry) fprintf(ef, "%s\n", *entry);
            fclose(ef);
        }
    }
    const char *mode = getenv("TOKSPUR_FAKE_SERVER_MODE");
    if (!mode) {
        mode = "sleep_sigterm";
    }

    if (strcmp(mode, "exit_code") == 0) {
        write_pid_file("TOKSPUR_FAKE_SERVER_PID_FILE", getpid());
        const char *code_s = getenv("TOKSPUR_FAKE_EXIT_CODE");
        return code_s ? atoi(code_s) : 0;
    }

    if (strcmp(mode, "ignore_sigterm") == 0) {
        signal(SIGTERM, SIG_IGN);
        signal(SIGINT, SIG_IGN);
        write_pid_file("TOKSPUR_FAKE_SERVER_PID_FILE", getpid());
        for (int i = 0; i < 300; ++i) {
            usleep(100000);
        }
        return 0;
    }

    if (strcmp(mode, "spawn_detached") == 0) {
        pid_t child = fork();
        if (child == 0) {
            setsid();
            signal(SIGTERM, on_stop);
            signal(SIGINT, on_stop);
            write_pid_file("TOKSPUR_FAKE_DESCENDANT_PID_FILE", getpid());
            while (!got_stop) {
                usleep(20000);
            }
            _exit(0);
        }
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_stop;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    write_pid_file("TOKSPUR_FAKE_SERVER_PID_FILE", getpid());
    while (!got_stop) {
        usleep(20000);
    }
    return 0;
}
"#;

fn compile_fake_macho(tmp: &Path, out_bin: &Path) {
    let src = tmp.join("fake_server.c");
    fs::write(&src, FAKE_SERVER_C).unwrap();
    if let Some(parent) = out_bin.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let status = Command::new("/usr/bin/xcrun")
        .args(["clang", "-O2", "-Wall", "-Werror"])
        .arg(&src)
        .arg("-o")
        .arg(out_bin)
        .status()
        .unwrap();
    assert!(
        status.success(),
        "xcrun clang failed compiling fake_server.c"
    );
    fs::set_permissions(out_bin, fs::Permissions::from_mode(0o755)).unwrap();
}

fn clang_version_output() -> String {
    let out = Command::new("/usr/bin/xcrun")
        .args(["clang++", "--version"])
        .output()
        .unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout).unwrap()
}

struct SyntheticCheckout {
    _tmp: TempDir,
    root: PathBuf,
    target_dir: PathBuf,
    draft_dir: PathBuf,
}

impl SyntheticCheckout {
    fn create(prefix: &str) -> Self {
        let tmp = TempDir::new(prefix);
        let root = tmp.path().join("repo");
        fs::create_dir_all(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();

        let target_dir = tmp.path().join("weights/target");
        let draft_dir = tmp.path().join("weights/draft");
        fs::create_dir_all(&target_dir).unwrap();
        fs::create_dir_all(draft_dir.join("MTP")).unwrap();

        let shard_names = [
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
        ];
        let mut target_files = Vec::new();
        for (i, name) in shard_names.iter().enumerate() {
            let content = format!("synthetic-gguf-shard-{i}\n");
            let sha = sha256_bytes(content.as_bytes());
            fs::write(target_dir.join(name), content.as_bytes()).unwrap();
            target_files.push(Json::new_object([
                ("name", Json::from(*name)),
                ("size", Json::integer(content.len() as u64)),
                ("sha256", Json::from(sha)),
            ]));
        }

        let mtp_rel = "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
        let mtp_bytes = b"synthetic-mtp-sidecar\n";
        let mtp_sha = sha256_bytes(mtp_bytes);
        fs::write(draft_dir.join(mtp_rel), mtp_bytes).unwrap();

        let dflash2_cfg = b"{\"architectures\":[\"DFlash2\"]}\n";
        let dflash2_st = b"synthetic-legacy-safetensors\n";
        let dflash2_files = Json::Array(vec![
            Json::new_object([
                ("name", Json::from("config.json")),
                ("size", Json::integer(dflash2_cfg.len() as u64)),
                ("sha256", Json::from(sha256_bytes(dflash2_cfg))),
            ]),
            Json::new_object([
                ("name", Json::from("model.safetensors")),
                ("size", Json::integer(dflash2_st.len() as u64)),
                ("sha256", Json::from(sha256_bytes(dflash2_st))),
            ]),
        ]);

        let assets_json = Json::new_object([
            ("schema", Json::integer(1)),
            (
                "target",
                Json::new_object([
                    ("repo", Json::from("unsloth/Qwen3.8-Flash-Next-GGUF")),
                    (
                        "revision",
                        Json::from("766911a6b7369840a91dbcd95f9f997acaab6cd6"),
                    ),
                    ("variant", Json::from("UD-Q4_K_XL")),
                    ("files", Json::Array(target_files)),
                ]),
            ),
            (
                "draft",
                Json::new_object([
                    ("repo", Json::from("unsloth/Qwen3.8-Flash-Next-GGUF")),
                    (
                        "revision",
                        Json::from("766911a6b7369840a91dbcd95f9f997acaab6cd6"),
                    ),
                    (
                        "files",
                        Json::Array(vec![Json::new_object([
                            ("name", Json::from(mtp_rel)),
                            ("size", Json::integer(mtp_bytes.len() as u64)),
                            ("sha256", Json::from(mtp_sha)),
                        ])]),
                    ),
                ]),
            ),
            (
                "dflash2_draft",
                Json::new_object([
                    ("repo", Json::from("incoai/Qwen3.8-Flash-Next-DFlash2")),
                    (
                        "revision",
                        Json::from("a22a1744e85c17364dcc54a6a420af7135d4c7f6"),
                    ),
                    ("files", dflash2_files),
                ]),
            ),
        ]);
        write_mode(
            &root.join("profiles/flash-next-assets.json"),
            &dump_json(&assets_json),
            0o644,
        );

        let hw_json = Json::new_object([
            ("schema", Json::integer(1)),
            ("name", Json::from("m5-max-128-baseline")),
            (
                "hardware",
                Json::new_object([
                    ("chip", Json::from("Apple M5 Max")),
                    ("gpu_cores", Json::integer(40)),
                    ("unified_memory_gib", Json::integer(1)),
                ]),
            ),
            ("context_tokens", Json::integer(65536)),
            ("native_memory_gib", Json::integer(96)),
            ("api_memory_ceiling_gib", Json::integer(108)),
            ("kv_format", Json::from("bf16")),
            ("state_format", Json::from("fp32")),
            ("verify_rows", Json::from("all")),
            ("ple_memory_mib", Json::integer(512)),
            ("resident_experts", Json::Bool(true)),
            ("ane_prefill", Json::Bool(false)),
            ("temporary_ssd_cache_gib", Json::integer(2)),
            ("persistent_cache", Json::Bool(false)),
            ("text_only", Json::Bool(true)),
            ("queue_size", Json::integer(1)),
            ("serialize_requests", Json::Bool(true)),
            ("host", Json::from("127.0.0.1")),
            ("port", Json::integer(18081)),
            ("public_model", Json::from("tokspur")),
        ]);
        write_mode(
            &root.join("profiles/m5-max-128.json"),
            &dump_json(&hw_json),
            0o644,
        );
        write_mode(
            &root.join("profiles/owned-target-experimental.json"),
            b"{\"schema\": 1}\n",
            0o644,
        );

        // Minimal source trees for `verify-build`. The Markdown note is documentation, so the recorded `native_sources` leaves it out, and the licence text is a pinned build input.
        write_mode(&root.join("native/Makefile"), b"# synthetic\n", 0o644);
        write_mode(
            &root.join("native/README.md"),
            b"# synthetic notes\n",
            0o644,
        );
        write_mode(
            &root.join("native/data/UNICODE-LICENSE.txt"),
            b"synthetic licence\n",
            0o644,
        );
        write_mode(
            &root.join("rust/Cargo.toml"),
            b"[workspace]\nmembers = []\n",
            0o644,
        );
        write_mode(&root.join("rust/Cargo.lock"), b"version = 4\n", 0o644);
        write_mode(
            &root.join("rust/rust-toolchain.toml"),
            b"[toolchain]\nchannel = \"1.99.1\"\n",
            0o644,
        );
        write_mode(
            &root.join("rust/.cargo/config.toml"),
            b"[build]\nrustflags = []\n",
            0o644,
        );
        write_mode(&root.join("rust/crates/stub.rs"), b"// stub\n", 0o644);

        let worker_bin = root.join("build/owned-native/tokspur-native");
        let server_bin = root.join("build/rust-fast-math/release/tokspur-server");
        compile_fake_macho(tmp.path(), &worker_bin);
        compile_fake_macho(tmp.path(), &server_bin);
        let cli_src = Path::new(env!("CARGO_BIN_EXE_tokspur"));
        let cli_dst = root.join("build/rust-fast-math/release/tokspur");
        fs::copy(cli_src, &cli_dst).unwrap();
        fs::set_permissions(&cli_dst, fs::Permissions::from_mode(0o755)).unwrap();

        let metallib = root.join("build/owned-native/tokspur-owned.metallib");
        write_mode(&metallib, b"MTLB\x01\x00\x02\x00synthetic-metallib", 0o644);
        let nax_metallib = root.join("build/owned-native/tokspur-nax.metallib");
        write_mode(
            &nax_metallib,
            b"MTLB\x01\x00\x02\x00synthetic-nax-metallib",
            0o644,
        );

        let mut this = Self {
            _tmp: tmp,
            root,
            target_dir,
            draft_dir,
        };
        this.refresh_build_manifest();
        this
    }

    fn refresh_build_manifest(&mut self) {
        let mut rel_artifacts = vec![
            ("build/owned-native/tokspur-native", false),
            ("build/owned-native/tokspur-owned.metallib", true),
            ("build/owned-native/tokspur-nax.metallib", true),
            ("build/rust-fast-math/release/tokspur-server", false),
            ("build/rust-fast-math/release/tokspur", false),
        ];
        if self
            .root
            .join("build/owned-native/scalar-channel-target")
            .is_file()
        {
            rel_artifacts.push(("build/owned-native/scalar-channel-target", false));
        }
        let mut artifacts_obj = Vec::new();
        let mut sys_deps_obj = Vec::new();
        for (rel, is_metallib) in rel_artifacts {
            let full = self.root.join(rel);
            let (st, sha, _m) = inspect_and_hash_nofollow(&full, 512 << 20, rel).unwrap();
            artifacts_obj.push((
                rel.to_owned(),
                Json::new_object([
                    ("sha256", Json::from(sha)),
                    ("size", Json::integer(st.size)),
                    ("mode", Json::from(format!("0o{:o}", st.permissions()))),
                ]),
            ));
            if !is_metallib {
                let deps = audit_macho_dependencies(&full).unwrap();
                sys_deps_obj.push((
                    rel.to_owned(),
                    Json::Array(deps.into_iter().map(Json::from).collect()),
                ));
            }
        }

        let mut prof_obj = Vec::new();
        for rel in [
            "profiles/flash-next-assets.json",
            "profiles/m5-max-128.json",
            "profiles/owned-target-experimental.json",
        ] {
            let (_st, sha, _m) =
                inspect_and_hash_nofollow(&self.root.join(rel), 16 << 20, rel).unwrap();
            prof_obj.push((rel.to_owned(), Json::from(sha)));
        }

        let native_sources = collect_native_sources(&self.root).unwrap();
        let rust_sources = collect_rust_sources(&self.root).unwrap();
        let map_to_json = |m: &BTreeMap<String, String>| {
            Json::new_object(m.iter().map(|(k, v)| (k.clone(), Json::from(v.clone()))))
        };

        let manifest = Json::new_object([
            ("schema", Json::integer(2)),
            ("native_source_scope", Json::from(NATIVE_SOURCE_SCOPE)),
            (
                "git_head",
                Json::from("45563e6000000000000000000000000000000000"),
            ),
            ("git_dirty", Json::Bool(false)),
            ("enable_metal", Json::Bool(true)),
            ("frozen", Json::Bool(true)),
            ("metallib_function_count", Json::integer(12)),
            ("target_triple", Json::from("aarch64-apple-darwin")),
            ("profile", Json::from("release")),
            ("rustflags", Json::from("")),
            ("clang_version", Json::from(clang_version_output())),
            ("metal_version", Json::from("Apple metal version 32023")),
            ("rustc_verbose", Json::from("rustc 1.99.1")),
            ("cargo_version", Json::from("cargo 1.99.1")),
            (
                "rust_toolchain_sha256",
                Json::from(rust_sources["rust/rust-toolchain.toml"].clone()),
            ),
            (
                "cargo_lock_sha256",
                Json::from(rust_sources["rust/Cargo.lock"].clone()),
            ),
            (
                "cargo_config_sha256",
                Json::from(rust_sources["rust/.cargo/config.toml"].clone()),
            ),
            (
                "native_config",
                Json::new_object([
                    ("NATIVE_CONFIG", Json::from("carrier")),
                    ("ENABLE_METAL", Json::integer(1)),
                ]),
            ),
            (
                "tracked_cflags",
                Json::Array(vec![
                    Json::from("carrier"),
                    Json::from(":"),
                    Json::from("-O3"),
                ]),
            ),
            ("tracked_metalflags", Json::Array(vec![Json::from("-O2")])),
            (
                "rust_targets",
                Json::new_object([
                    ("tokspur-server", Json::Array(vec![Json::from("fast-math")])),
                    ("tokspur", Json::Array(Vec::new())),
                ]),
            ),
            ("profile_digests", Json::new_object(prof_obj)),
            ("native_sources", map_to_json(&native_sources)),
            ("rust_sources", map_to_json(&rust_sources)),
            ("artifacts", Json::new_object(artifacts_obj)),
            ("system_dependencies", Json::new_object(sys_deps_obj)),
        ]);

        let receipt_dir = self.root.join(".tokspur/receipts");
        fs::create_dir_all(&receipt_dir).unwrap();
        fs::set_permissions(
            self.root.join(".tokspur"),
            fs::Permissions::from_mode(0o700),
        )
        .unwrap();
        fs::set_permissions(&receipt_dir, fs::Permissions::from_mode(0o700)).unwrap();
        write_mode(
            &receipt_dir.join("build-manifest.json"),
            &dump_json(&manifest),
            0o600,
        );
    }

    fn cli_bin(&self) -> PathBuf {
        self.root.join("build/rust-fast-math/release/tokspur")
    }
}

fn wait_for_pid_file(path: &Path, timeout: Duration) -> i32 {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(text) = fs::read_to_string(path)
            && let Ok(pid) = text.trim().parse::<i32>()
            && pid > 0
        {
            return pid;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for pid file {}",
            path.display()
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn spawn_serve_with_pid_file(
    mut make_cmd: impl FnMut() -> Command,
    pid_file: &Path,
    timeout: Duration,
) -> (Child, i32) {
    let deadline = Instant::now() + timeout;
    let stderr_path = pid_file.with_extension("stderr");
    let mut last_stderr = String::new();
    loop {
        let _ignored = fs::remove_file(pid_file);
        let stderr_file = fs::File::create(&stderr_path).unwrap();
        let mut cmd = make_cmd();
        cmd.stderr(Stdio::from(stderr_file));
        let mut child = cmd.spawn().unwrap();
        loop {
            if let Ok(text) = fs::read_to_string(pid_file)
                && let Ok(pid) = text.trim().parse::<i32>()
                && pid > 0
            {
                return (child, pid);
            }
            if let Some(status) = child.try_wait().unwrap() {
                let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
                if !stderr.is_empty() {
                    last_stderr = stderr.clone();
                }
                if stderr.contains("Other inference workers found:") && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(150));
                    break;
                }
                panic!(
                    "tokspur serve exited early ({status:?}) before writing {}: {stderr}",
                    pid_file.display()
                );
            }
            if Instant::now() >= deadline {
                let cur_stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
                let diag = if cur_stderr.is_empty() {
                    last_stderr
                } else {
                    cur_stderr
                };
                panic!(
                    "timed out waiting for pid file {} (stderr: {diag})",
                    pid_file.display()
                );
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

fn output_serve_retrying_transient_workers(
    mut make_cmd: impl FnMut() -> Command,
    timeout: Duration,
) -> Output {
    let deadline = Instant::now() + timeout;
    loop {
        let out = make_cmd().output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success()
            && stderr.contains("Other inference workers found:")
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(150));
            continue;
        }
        return out;
    }
}

fn pid_is_alive(pid: i32) -> bool {
    match kill(pid, 0) {
        Ok(()) => true,
        Err(err) => err.raw_os_error() != Some(ESRCH),
    }
}

fn wait_until_pid_gone(pid: i32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while pid_is_alive(pid) {
        assert!(
            Instant::now() < deadline,
            "pid {pid} remained alive past deadline"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn adopted_assets_survive_device_renumbering_only_on_the_verified_volume() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("adoption-remount");
    let adopted = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .output()
        .unwrap();
    assert!(adopted.status.success());
    let path = fixture.root.join(".tokspur/adoption.json");
    let baseline = parse_json(&fs::read(&path).unwrap()).unwrap();
    let first = &baseline
        .find("target")
        .unwrap()
        .unwrap()
        .find("assets")
        .unwrap()
        .unwrap()
        .array()
        .unwrap()[0];
    let changed_device = first
        .find("device")
        .unwrap()
        .unwrap()
        .unsigned_integer()
        .unwrap()
        + 1;
    let edit = |input: &Json, key: &[u8], value: Option<Json>| {
        let mut output = input.clone();
        let Json::Object(root) = &mut output else {
            panic!("adoption object")
        };
        let Json::Object(target) = &mut root.iter_mut().find(|(k, _)| k == b"target").unwrap().1
        else {
            panic!("target object")
        };
        let Json::Array(assets) = &mut target.iter_mut().find(|(k, _)| k == b"assets").unwrap().1
        else {
            panic!("assets array")
        };
        let Json::Object(fields) = &mut assets[0] else {
            panic!("asset object")
        };
        fields.retain(|(k, _)| k != key);
        if let Some(value) = value {
            fields.push((key.to_vec(), value));
        }
        output
    };
    let check = |value: &Json| {
        write_mode(&path, &dump_json(value), 0o600);
        Command::new(fixture.cli_bin())
            .args(["adopt", "--check-only"])
            .output()
            .unwrap()
            .status
            .success()
    };
    let remounted = edit(&baseline, b"device", Some(Json::integer(changed_device)));
    assert!(
        check(&remounted),
        "device renumbering on the verified volume must remain usable"
    );
    assert_eq!(
        first
            .find("volume_uuid")
            .unwrap()
            .unwrap()
            .string()
            .unwrap()
            .len(),
        32
    );
    assert!(!check(&edit(
        &remounted,
        b"volume_uuid",
        Some(Json::from("0".repeat(32)))
    )));
    for key in ["inode", "size", "mtime_ns", "ctime_ns"] {
        let value = first
            .find(key)
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap()
            + 1;
        assert!(
            !check(&edit(
                &remounted,
                key.as_bytes(),
                Some(Json::integer(value))
            )),
            "changed {key} must refuse"
        );
    }
    assert!(!check(&edit(
        &remounted,
        b"sha256",
        Some(Json::from("0".repeat(64)))
    )));
    for value in [
        parse_json(b"-1").unwrap(),
        Json::Bool(true),
        Json::integer(0x8000_0000),
    ] {
        assert!(!check(&edit(&remounted, b"device", Some(value))));
    }
    for value in [
        Json::Null,
        Json::integer(0),
        Json::from("bad"),
        Json::from("z".repeat(32)),
    ] {
        assert!(!check(&edit(&baseline, b"volume_uuid", Some(value))));
    }
    let legacy = edit(&baseline, b"volume_uuid", None);
    assert!(check(&legacy));
    assert!(!check(&edit(
        &legacy,
        b"device",
        Some(Json::integer(changed_device))
    )));
}

#[test]
fn checkout_doctor_plan_adopt_legacy_compat_and_configure_succeed() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("checkout-cmds");
    let unrelated_cwd = TempDir::new("unrelated-cwd");

    let doc_out = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .arg("doctor")
        .output()
        .unwrap();
    assert!(
        doc_out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&doc_out.stderr)
    );
    let doc = parse_json(&doc_out.stdout).unwrap();
    assert_eq!(
        doc.find("cli_implementation")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"rust"
    );
    assert_eq!(
        doc.find("layout").unwrap().unwrap().string().unwrap(),
        b"checkout"
    );

    let plan_out = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .arg("plan")
        .output()
        .unwrap();
    assert!(plan_out.status.success());

    let adopt_out = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .args(["adopt", "--target"])
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .output()
        .unwrap();
    assert!(
        adopt_out.status.success(),
        "adopt stderr={}",
        String::from_utf8_lossy(&adopt_out.stderr)
    );

    let check_out = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .args(["adopt", "--check-only"])
        .output()
        .unwrap();
    assert!(check_out.status.success());

    let port = free_loopback_port();
    let cfg_out = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .args(["configure", "--port", &port.to_string()])
        .output()
        .unwrap();
    assert!(
        cfg_out.status.success(),
        "configure stderr={}",
        String::from_utf8_lossy(&cfg_out.stderr)
    );

    // A receipt whose draft group is the DFlash2 checkpoint pinned under `dflash2_draft` passes the adoption check; serve then needs `--drafter dflash2`.
    let legacy_dir = fixture._tmp.path().join("weights/legacy-draft");
    fs::create_dir_all(&legacy_dir).unwrap();
    let cfg_bytes = b"{\"architectures\":[\"DFlash2\"]}\n";
    let st_bytes = b"synthetic-legacy-safetensors\n";
    fs::write(legacy_dir.join("config.json"), cfg_bytes).unwrap();
    fs::write(legacy_dir.join("model.safetensors"), st_bytes).unwrap();

    let adoption_path = fixture.root.join(".tokspur/adoption.json");
    let current_adoption = parse_json(&fs::read(&adoption_path).unwrap()).unwrap();
    let target_group = current_adoption.find("target").unwrap().unwrap().clone();

    let legacy_entry = |p: &Path, bytes: &[u8]| -> Json {
        let (st, _sha, _m) = inspect_and_hash_nofollow(p, 16 << 20, "legacy").unwrap();
        Json::new_object([
            ("path", Json::from(p.to_string_lossy().into_owned())),
            ("sha256", Json::from(sha256_bytes(bytes))),
            ("device", Json::integer(u64::try_from(st.dev).unwrap())),
            ("inode", Json::integer(st.ino)),
            ("size", Json::integer(st.size)),
            (
                "mtime_ns",
                Json::integer(u64::try_from(st.mtime_ns).unwrap()),
            ),
            (
                "ctime_ns",
                Json::integer(u64::try_from(st.ctime_ns).unwrap()),
            ),
        ])
    };
    let legacy_adoption = Json::new_object([
        ("schema", Json::integer(1)),
        ("verification", Json::from("full-sha256")),
        ("target", target_group),
        (
            "draft",
            Json::new_object([
                (
                    "directory",
                    Json::from(legacy_dir.to_string_lossy().into_owned()),
                ),
                (
                    "assets",
                    Json::Array(vec![
                        legacy_entry(&legacy_dir.join("config.json"), cfg_bytes),
                        legacy_entry(&legacy_dir.join("model.safetensors"), st_bytes),
                    ]),
                ),
            ]),
        ),
    ]);
    write_mode(&adoption_path, &dump_json(&legacy_adoption), 0o600);

    let legacy_check = Command::new(fixture.cli_bin())
        .current_dir(unrelated_cwd.path())
        .args(["adopt", "--check-only"])
        .output()
        .unwrap();
    assert!(
        legacy_check.status.success(),
        "dflash2_draft receipt check failed: {}",
        String::from_utf8_lossy(&legacy_check.stderr)
    );
    let missing_mtp = Command::new(fixture.cli_bin())
        .args(["pack", "plan", "--format", "v3"])
        .output()
        .unwrap();
    assert!(!missing_mtp.status.success());
    assert!(
        String::from_utf8_lossy(&missing_mtp.stderr).contains("adopted draft missing MTP sidecar")
    );
}

#[test]
fn state_commands_run_from_an_unreadable_or_deleted_working_directory() {
    let fixture = SyntheticCheckout::create("lost-cwd");
    let adoption = fixture.root.join(".tokspur/adoption.json");

    // The shell takes its own working directory away, then becomes the CLI.
    for (name, prelude) in [("unreadable", "chmod 000 ."), ("deleted", "rmdir \"$PWD\"")] {
        let cwd = fixture._tmp.path().join(format!("{name}-cwd"));
        fs::create_dir(&cwd).unwrap();
        let _ignored = fs::remove_file(&adoption);
        let adopt_out = Command::new("/bin/sh")
            .current_dir(&cwd)
            .arg("-c")
            .arg(format!(
                "{prelude} && exec \"$0\" adopt --target \"$1\" --draft \"$2\""
            ))
            .arg(fixture.cli_bin())
            .arg(&fixture.target_dir)
            .arg(&fixture.draft_dir)
            .output()
            .unwrap();
        assert!(
            adopt_out.status.success(),
            "adopt from the {name} working directory failed: {}",
            String::from_utf8_lossy(&adopt_out.stderr)
        );
        assert!(adoption.is_file());
        if cwd.exists() {
            fs::set_permissions(&cwd, fs::Permissions::from_mode(0o700)).unwrap();
        }
    }
}

#[test]
fn pack_format_controls_verified_native_dispatch_and_budget_failures() {
    let mut fixture = SyntheticCheckout::create("pack-format");
    let cli = fixture.cli_bin();
    let run = |args: &[&str]| Command::new(&cli).args(args).output().unwrap();
    let native = fixture.root.join("build/owned-native/tokspur-native");
    fs::copy(
        &native,
        fixture
            .root
            .join("build/owned-native/scalar-channel-target"),
    )
    .unwrap();
    fixture.refresh_build_manifest();

    // V2's static plan remains available before adoption when it is named explicitly.
    {
        let output = run(&["pack", "plan", "--format", "v2", "--json"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let value = parse_json(&output.stdout).unwrap();
        assert_eq!(
            value.find("recipe").unwrap().unwrap().string().unwrap(),
            b"tokspur-pack-v2"
        );
    }
    // V3 is the default and needs adopted sources; both spellings enter the same implementation.
    assert!(!run(&["pack", "plan"]).status.success());
    assert!(!run(&["pack", "plan", "--format", "v3"]).status.success());
    assert!(
        Command::new(&cli)
            .args(["adopt", "--target"])
            .arg(&fixture.target_dir)
            .arg("--draft")
            .arg(&fixture.draft_dir)
            .output()
            .unwrap()
            .status
            .success()
    );
    let before = fixture.root.join(".tokspur/derived");
    assert!(!before.exists());
    let default_plan = run(&["pack", "plan", "--format", "v3", "--check"]);
    assert!(
        default_plan.status.success(),
        "{}",
        String::from_utf8_lossy(&default_plan.stderr)
    );
    assert!(String::from_utf8_lossy(&default_plan.stdout).contains("RAM budget: PASS"));
    assert!(!before.exists());

    for name in ["disk-fail", "ram-fail"] {
        let dir = fixture.root.join(name);
        fs::create_dir(&dir).unwrap();
        for check in [false, true] {
            let mut cmd = Command::new(&cli);
            cmd.args([
                "pack",
                "plan",
                "--format",
                "v3",
                "--json",
                "--reserve-gb",
                "1.5",
                "--target-dir",
            ])
            .arg(&dir);
            if check {
                cmd.arg("--check");
            }
            let output = cmd.output().unwrap();
            assert_eq!(
                output.status.code(),
                Some(i32::from(check)),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let plan = parse_json(&output.stdout).unwrap();
            assert_eq!(
                plan.find("reserve_bytes")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
                1_610_612_736
            );
        }
    }
    let options = [
        "pack",
        "build",
        "--format",
        "v3",
        "--chunk-mib",
        "2",
        "--reserve-gb",
        "1.5",
    ];
    let explicit = fixture.root.join("custom pack.gguf");
    for path in [None, Some(&explicit)] {
        let mut cmd = Command::new(&cli);
        cmd.args(options);
        if let Some(path) = path {
            cmd.arg("--output").arg(path);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt = parse_json(&output.stdout).unwrap();
        assert_eq!(
            receipt.find("status").unwrap().unwrap().string().unwrap(),
            b"verified-existing"
        );
        let expected = path
            .cloned()
            .unwrap_or_else(|| before.join("tokspur-pack-v3.asa.gguf"));
        assert_eq!(
            receipt.find("output").unwrap().unwrap().string().unwrap(),
            expected.to_str().unwrap().as_bytes()
        );
    }
    let refusal = Command::new(&cli)
        .args(options)
        .arg("--output")
        .arg(fixture.root.join("native-refusal.gguf"))
        .output()
        .unwrap();
    assert!(!refusal.status.success());
    assert!(refusal.stdout.is_empty());
    assert!(String::from_utf8_lossy(&refusal.stderr).contains("native fixture refused output"));
    let pending = fixture.root.join("cancel-pending.gguf");
    let mut building = Command::new(&cli)
        .args(options)
        .arg("--output")
        .arg(&pending)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let timeout = Instant::now() + Duration::from_secs(10);
    while !pending.is_file() {
        assert!(building.try_wait().unwrap().is_none() && Instant::now() < timeout);
        thread::sleep(Duration::from_millis(10));
    }
    assert!(StateLock::acquire(&fixture.root.join(".tokspur")).is_err());
    kill(building.id() as i32, SIGTERM).unwrap();
    assert!(!building.wait().unwrap().success());
    assert!(!pending.exists());
    assert!(StateLock::acquire(&fixture.root.join(".tokspur")).is_ok());
    // The selected scalar worker is still valid; this auxiliary executable is not.
    write_mode(&native, b"modified pack tool", 0o755);
    let tampered = run(&["pack", "plan", "--format", "v3"]);
    assert!(!tampered.status.success());
    assert!(String::from_utf8_lossy(&tampered.stderr).contains("artifact changed"));
}

#[test]
fn cross_language_serve_lock_excludes_python_and_rust() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("cross-lock");
    let state_dir = fixture.root.join(".tokspur/state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::set_permissions(
        fixture.root.join(".tokspur"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let lock_file = state_dir.join("serve.lock");

    // 1. Python holds `serve.lock` -> Rust CLI refuses with exact message.
    let mut py_holder = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(
            r#"import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
sys.stdout.write("LOCKED\n")
sys.stdout.flush()
sys.stdin.read()
"#,
        )
        .arg(&lock_file)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let mut line = [0u8; 7];
    py_holder
        .stdout
        .as_mut()
        .unwrap()
        .read_exact(&mut line)
        .unwrap();
    assert_eq!(&line, b"LOCKED\n");

    let port = free_loopback_port();
    let rust_attempt = Command::new(fixture.cli_bin())
        .args(["configure", "--port", &port.to_string()])
        .output()
        .unwrap();
    assert_eq!(rust_attempt.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&rust_attempt.stderr)
            .contains("Another tokspur operation owns this state"),
        "stderr={}",
        String::from_utf8_lossy(&rust_attempt.stderr)
    );

    drop(py_holder.stdin.take());
    let _ = py_holder.wait().unwrap();

    // 2. Rust `StateLock` holds `serve.lock` -> Python `flock(LOCK_EX | LOCK_NB)` fails with BlockingIOError.
    let guard = StateLock::acquire(&fixture.root.join(".tokspur")).unwrap();
    let py_probe = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(
            r#"import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(42)
sys.exit(0)
"#,
        )
        .arg(&lock_file)
        .status()
        .unwrap();
    assert_eq!(py_probe.code(), Some(42));
    drop(guard);
}

#[test]
fn verify_build_refuses_unrecorded_scalar_worker_and_bad_metallib() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut fixture = SyntheticCheckout::create("verify-build");

    let ok_out = Command::new(fixture.cli_bin())
        .arg("verify-build")
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "verify-build failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // Drop an unrecorded `scalar-channel-target` into `build/owned-native/`
    let scalar = fixture
        .root
        .join("build/owned-native/scalar-channel-target");
    fs::copy(
        fixture.root.join("build/owned-native/tokspur-native"),
        &scalar,
    )
    .unwrap();
    fs::set_permissions(&scalar, fs::Permissions::from_mode(0o755)).unwrap();

    let bad_scalar = Command::new(fixture.cli_bin())
        .arg("verify-build")
        .output()
        .unwrap();
    assert!(!bad_scalar.status.success());
    assert!(
        String::from_utf8_lossy(&bad_scalar.stderr)
            .contains("Built artifact changed or unrecorded: scalar-channel-target"),
        "stderr={}",
        String::from_utf8_lossy(&bad_scalar.stderr)
    );
    fs::remove_file(&scalar).unwrap();

    // Corrupt `.metallib` header so it lacks `MTLB`
    write_mode(
        &fixture
            .root
            .join("build/owned-native/tokspur-owned.metallib"),
        b"BAD!\x01\x00\x02\x00synthetic-metallib",
        0o644,
    );
    fixture.refresh_build_manifest();
    let bad_mtlb = Command::new(fixture.cli_bin())
        .arg("verify-build")
        .output()
        .unwrap();
    assert!(!bad_mtlb.status.success());
    assert!(
        String::from_utf8_lossy(&bad_mtlb.stderr)
            .contains("tokspur-owned.metallib lacks valid MTLB header magic"),
        "stderr={}",
        String::from_utf8_lossy(&bad_mtlb.stderr)
    );
}

/// Shared with `tests/test_native_build_inputs.py`, which builds the same tree and holds the Python collectors to the same inventory.
const NATIVE_BUILD_INPUT_CORPUS: &str =
    include_str!("../../../../tests/fixtures/native-build-inputs.txt");

fn native_build_input_corpus() -> Vec<(bool, &'static str)> {
    NATIVE_BUILD_INPUT_CORPUS
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (verdict, path) = line.split_once(' ').unwrap();
            match verdict {
                "pinned" => (true, path),
                "unpinned" => (false, path),
                other => panic!("unknown verdict {other:?} in the build-input corpus"),
            }
        })
        .collect()
}

#[test]
fn native_build_input_rule_and_inventory_match_the_shared_corpus() {
    let cases = native_build_input_corpus();
    assert!(cases.iter().any(|(pinned, _)| *pinned));
    assert!(cases.iter().any(|(pinned, _)| !*pinned));

    let tmp = TempDir::new("native-corpus");
    let mut expected = BTreeMap::new();
    for (pinned, path) in &cases {
        let name = path.rsplit('/').next().unwrap();
        assert_eq!(is_native_build_input(name), *pinned, "{path}");
        let body = format!("{path}\n");
        write_mode(&tmp.path().join(path), body.as_bytes(), 0o644);
        if *pinned {
            expected.insert((*path).to_owned(), sha256_bytes(body.as_bytes()));
        }
    }
    assert_eq!(collect_native_sources(tmp.path()).unwrap(), expected);
}

#[test]
fn verify_build_pins_native_build_inputs_but_not_documentation() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("native-scope");
    let root = &fixture.root;
    let verify = || {
        Command::new(fixture.cli_bin())
            .arg("verify-build")
            .output()
            .unwrap()
    };
    let assert_accepted = |step: &str| {
        let out = verify();
        assert!(
            out.status.success(),
            "{step}: verify-build refused: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    let assert_drift = |step: &str| {
        let out = verify();
        assert!(!out.status.success(), "{step}: verify-build accepted");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Source drift in native/"),
            "{step}: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    };

    let manifest =
        parse_json(&fs::read(root.join(".tokspur/receipts/build-manifest.json")).unwrap()).unwrap();
    assert_eq!(
        manifest
            .find("native_source_scope")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        NATIVE_SOURCE_SCOPE.as_bytes()
    );
    let recorded = manifest.find("native_sources").unwrap().unwrap();
    assert!(recorded.find("native/Makefile").unwrap().is_some());
    assert!(
        recorded
            .find("native/data/UNICODE-LICENSE.txt")
            .unwrap()
            .is_some()
    );
    assert!(recorded.find("native/README.md").unwrap().is_none());
    assert_accepted("as recorded");

    // Notes edited, added in a new directory, replaced by a leftover and removed after the manifest was recorded.
    write_mode(&root.join("native/README.md"), b"# edited notes\n", 0o644);
    write_mode(
        &root.join("native/PROVENANCE.md"),
        b"# added notes\n",
        0o644,
    );
    write_mode(
        &root.join("native/notes/NOTES.md"),
        b"# nested notes\n",
        0o644,
    );
    write_mode(&root.join("native/Makefile.orig"), b"# leftover\n", 0o644);
    assert_accepted("documentation edited and added");
    fs::remove_file(root.join("native/README.md")).unwrap();
    assert_accepted("documentation removed");

    // Build inputs and licence text stay pinned.
    let makefile = root.join("native/Makefile");
    write_mode(&makefile, b"# edited\n", 0o644);
    assert_drift("Makefile edited");
    write_mode(&makefile, b"# synthetic\n", 0o644);
    assert_accepted("Makefile restored");
    let licence = root.join("native/data/UNICODE-LICENSE.txt");
    write_mode(&licence, b"edited licence\n", 0o644);
    assert_drift("licence edited");
    write_mode(&licence, b"synthetic licence\n", 0o644);
    assert_accepted("licence restored");
    let added = root.join("native/src/added.cpp");
    write_mode(&added, b"// added\n", 0o644);
    assert_drift("build input added");
    fs::remove_file(&added).unwrap();
    assert_accepted("build input removed again");
    // `native/Makefile` also marks the checkout root, so delete the licence text to show that a recorded build input going missing is drift.
    fs::remove_file(&licence).unwrap();
    assert_drift("build input removed");
}

#[test]
fn verify_build_refuses_a_manifest_from_before_the_native_source_scope() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("native-scope-old");
    let manifest_path = fixture.root.join(".tokspur/receipts/build-manifest.json");
    let recorded = fs::read_to_string(&manifest_path).unwrap();
    assert!(recorded.contains("\"native_source_scope\""));

    let attempts = [
        (
            "scope absent",
            recorded.replace("\"native_source_scope\"", "\"native_source_scope_unread\""),
        ),
        (
            "scope from another rule",
            recorded.replace(NATIVE_SOURCE_SCOPE, "everything-v0"),
        ),
    ];
    for (label, edited) in attempts {
        write_mode(&manifest_path, edited.as_bytes(), 0o600);
        let out = Command::new(fixture.cli_bin())
            .arg("verify-build")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{label}: manifest accepted");
        assert!(stderr.contains("native_source_scope"), "{label}: {stderr}");
        assert!(stderr.contains(NATIVE_SOURCE_SCOPE), "{label}: {stderr}");
        assert!(
            stderr.contains("run scripts/bootstrap.py"),
            "{label}: {stderr}"
        );
        assert!(!stderr.contains("Source drift"), "{label}: {stderr}");
    }
}

#[test]
fn serve_subprocess_lifecycle_signals_escalation_receipt_failure_descendants_and_exit_code() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("serve-lifecycle");
    let adopt = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .status()
        .unwrap();
    assert!(adopt.success());

    let port = free_loopback_port();
    let cfg = Command::new(fixture.cli_bin())
        .args(["configure", "--port", &port.to_string()])
        .status()
        .unwrap();
    assert!(cfg.success());

    let process_receipt = fixture.root.join(".tokspur/state/process.json");

    // 1. Early SIGTERM & SIGINT cancellation -> exit 0, process.json removed, zero orphans
    for sig in [SIGTERM, SIGINT] {
        let server_pid_file = fixture._tmp.path().join(format!("srv-sig-{sig}.pid"));
        let (mut child, srv_pid) = spawn_serve_with_pid_file(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "400,400,400,400",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "sleep_sigterm")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            &server_pid_file,
            Duration::from_secs(15),
        );
        // Wait briefly for `process.json` to appear
        let deadline = Instant::now() + Duration::from_secs(2);
        while !process_receipt.exists() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(15));
        }
        assert!(process_receipt.exists());

        kill(child.id() as i32, sig).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(!process_receipt.exists());
        wait_until_pid_gone(srv_pid, Duration::from_secs(2));
    }

    // 2. Repeated signal burst during drain -> bounded clean exit 0
    {
        let server_pid_file = fixture._tmp.path().join("srv-burst.pid");
        let (mut child, srv_pid) = spawn_serve_with_pid_file(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "400,400,400,400",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "sleep_sigterm")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            &server_pid_file,
            Duration::from_secs(15),
        );
        for sig in [SIGTERM, SIGINT, SIGTERM, SIGINT, SIGTERM] {
            let _ignored = kill(child.id() as i32, sig);
            thread::sleep(Duration::from_millis(5));
        }
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(!process_receipt.exists());
        wait_until_pid_gone(srv_pid, Duration::from_secs(2));
    }

    // 3. Child ignoring SIGTERM -> escalated to SIGKILL -> exit 0, process.json removed
    {
        let server_pid_file = fixture._tmp.path().join("srv-ignore.pid");
        let (mut child, srv_pid) = spawn_serve_with_pid_file(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "250,500,250,250",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "ignore_sigterm")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            &server_pid_file,
            Duration::from_secs(15),
        );
        kill(child.id() as i32, SIGTERM).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(!process_receipt.exists());
        wait_until_pid_gone(srv_pid, Duration::from_secs(2));
    }

    // 4. Failed `process.json` write (pre-existing symlink) -> SupervisorGuard::drop kills spawned child
    {
        let server_pid_file = fixture._tmp.path().join("srv-bad-receipt.pid");
        symlink(fixture._tmp.path().join("nowhere"), &process_receipt).unwrap();
        let out = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "sleep_sigterm")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            Duration::from_secs(15),
        );
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Refusing to overwrite a symlink"),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        if let Ok(pid_text) = fs::read_to_string(&server_pid_file)
            && let Ok(srv_pid) = pid_text.trim().parse::<i32>()
        {
            wait_until_pid_gone(srv_pid, Duration::from_secs(2));
        }
        let _ignored = fs::remove_file(&process_receipt);
    }

    // 5. Detached `setsid()` non-system descendant tracked and killed by `drain_owned`
    {
        let server_pid_file = fixture._tmp.path().join("srv-parent.pid");
        let desc_pid_file = fixture._tmp.path().join("srv-descendant.pid");
        let (mut child, srv_pid) = spawn_serve_with_pid_file(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "spawn_detached")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file)
                .env("TOKSPUR_FAKE_DESCENDANT_PID_FILE", &desc_pid_file);
                cmd
            },
            &server_pid_file,
            Duration::from_secs(15),
        );
        let desc_pid = wait_for_pid_file(&desc_pid_file, Duration::from_secs(5));
        // Let the supervisor's poll loop snapshot the live descendant
        thread::sleep(Duration::from_millis(260));
        kill(child.id() as i32, SIGTERM).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(0));
        assert!(!process_receipt.exists());
        wait_until_pid_gone(srv_pid, Duration::from_secs(2));
        wait_until_pid_gone(desc_pid, Duration::from_secs(2));
    }

    // 6. Natural child exit code preserved (`7`)
    {
        let server_pid_file = fixture._tmp.path().join("srv-exit7.pid");
        let out = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "7")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            Duration::from_secs(15),
        );
        assert_eq!(out.status.code(), Some(7));
        assert!(!process_receipt.exists());
    }

    // 7. `--drafter dflash2 --dflash2-dir <dir>` launches without requiring `blk.48` MTP sidecar
    {
        let dflash2_dir = fixture._tmp.path().join("weights/dflash2-draft");
        fs::create_dir_all(&dflash2_dir).unwrap();
        let cfg_bytes = b"{\"architectures\":[\"DFlash2\"]}\n";
        let st_bytes = b"synthetic-legacy-safetensors\n";
        fs::write(dflash2_dir.join("config.json"), cfg_bytes).unwrap();
        fs::write(dflash2_dir.join("model.safetensors"), st_bytes).unwrap();

        let adoption_path = fixture.root.join(".tokspur/adoption.json");
        let current_adoption = parse_json(&fs::read(&adoption_path).unwrap()).unwrap();
        let target_group = current_adoption.find("target").unwrap().unwrap().clone();
        let asset_entry = |p: &Path, bytes: &[u8]| -> Json {
            let (st, _sha, _m) = inspect_and_hash_nofollow(p, 16 << 20, "dflash2").unwrap();
            Json::new_object([
                ("path", Json::from(p.to_string_lossy().into_owned())),
                ("sha256", Json::from(sha256_bytes(bytes))),
                ("device", Json::integer(u64::try_from(st.dev).unwrap())),
                ("inode", Json::integer(st.ino)),
                ("size", Json::integer(st.size)),
                (
                    "mtime_ns",
                    Json::integer(u64::try_from(st.mtime_ns).unwrap()),
                ),
                (
                    "ctime_ns",
                    Json::integer(u64::try_from(st.ctime_ns).unwrap()),
                ),
            ])
        };
        let dflash2_adoption = Json::new_object([
            ("schema", Json::integer(1)),
            ("verification", Json::from("full-sha256")),
            ("target", target_group),
            (
                "draft",
                Json::new_object([
                    (
                        "directory",
                        Json::from(dflash2_dir.to_string_lossy().into_owned()),
                    ),
                    (
                        "assets",
                        Json::Array(vec![
                            asset_entry(&dflash2_dir.join("config.json"), cfg_bytes),
                            asset_entry(&dflash2_dir.join("model.safetensors"), st_bytes),
                        ]),
                    ),
                ]),
            ),
        ]);
        write_mode(&adoption_path, &dump_json(&dflash2_adoption), 0o600);

        let mtp_refused = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args(["serve", "--raw-gguf"]);
                cmd
            },
            Duration::from_secs(15),
        );
        assert_eq!(mtp_refused.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&mtp_refused.stderr).contains("MTP sidecar"),
            "expected missing MTP sidecar refusal, got: {}",
            String::from_utf8_lossy(&mtp_refused.stderr)
        );

        let server_pid_file = fixture._tmp.path().join("srv-dflash2.pid");
        let dflash2_ok = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drafter",
                    "dflash2",
                    "--dflash2-dir",
                    dflash2_dir.to_str().unwrap(),
                    "--verify-nax",
                    "--prefill-dense",
                    "nax",
                    "--prefill-grouped",
                    "nax",
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
                cmd
            },
            Duration::from_secs(15),
        );
        assert_eq!(
            dflash2_ok.status.code(),
            Some(0),
            "dflash2 serve failed: {}",
            String::from_utf8_lossy(&dflash2_ok.stderr)
        );
        assert!(!process_receipt.exists());
    }
}

#[test]
fn adopts_pinned_dflash2_variants_with_shared_filenames() {
    let mut fixture = SyntheticCheckout::create("dflash2-variants");
    let dir = fixture._tmp.path().join("trained");
    fs::create_dir(&dir).unwrap();
    let files = [
        (
            "config.json",
            b"{\"architectures\":[\"DFlash2\"]}\n".as_slice(),
        ),
        ("model.safetensors", b"trained fixture".as_slice()),
    ];
    let mut specs = Vec::new();
    for (name, bytes) in files {
        fs::write(dir.join(name), bytes).unwrap();
        specs.push(Json::new_object([
            ("name", Json::from(name)),
            ("size", Json::integer(bytes.len() as u64)),
            ("sha256", Json::from(sha256_bytes(bytes))),
        ]));
    }
    let profile_path = fixture.root.join("profiles/flash-next-assets.json");
    let mut profile = parse_json(&fs::read(&profile_path).unwrap()).unwrap();
    let Json::Object(groups) = &mut profile else {
        unreachable!()
    };
    let (_, Json::Object(draft)) = groups
        .iter_mut()
        .find(|(k, _)| k == b"dflash2_draft")
        .unwrap()
    else {
        unreachable!()
    };
    draft.push((
        b"variants".to_vec(),
        Json::Array(vec![Json::new_object([("files", Json::Array(specs))])]),
    ));
    write_mode(&profile_path, &dump_json(&profile), 0o644);
    fixture.refresh_build_manifest();
    let adopt = || {
        Command::new(fixture.cli_bin())
            .args(["adopt", "--target"])
            .arg(&fixture.target_dir)
            .arg("--draft")
            .arg(&fixture.draft_dir)
            .arg("--dflash2-dir")
            .arg(&dir)
            .output()
            .unwrap()
    };
    let good = adopt();
    assert!(
        good.status.success(),
        "{}",
        String::from_utf8_lossy(&good.stderr)
    );
    fs::write(dir.join("model.safetensors"), b"changed fixture").unwrap();
    let bad = adopt();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("Checksum mismatch"));
}

#[test]
fn serve_verifies_an_explicit_dflash2_dir_against_an_existing_adoption() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("serve-dflash2-dir");
    let adopt = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .status()
        .unwrap();
    assert!(adopt.success());
    let port = free_loopback_port();
    let cfg = Command::new(fixture.cli_bin())
        .args(["configure", "--port", &port.to_string()])
        .status()
        .unwrap();
    assert!(cfg.success());

    // Both checkpoints carry the pinned config.json, the only file the native drafter hashes; the tampered one has other weights of the pinned size.
    let checkpoint = |name: &str, weights: &[u8]| -> PathBuf {
        let dir = fixture._tmp.path().join("weights").join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            b"{\"architectures\":[\"DFlash2\"]}\n",
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), weights).unwrap();
        fs::canonicalize(dir).unwrap()
    };
    let genuine = checkpoint("dflash2-genuine", b"synthetic-legacy-safetensors\n");
    let tampered = checkpoint("dflash2-tampered", b"synthetic-forged-safetensors\n");

    let adoption_path = fixture.root.join(".tokspur/adoption.json");
    let recorded_dir = || -> Option<PathBuf> {
        let adoption = parse_json(&fs::read(&adoption_path).unwrap()).unwrap();
        let group = adoption.find("dflash2_draft").unwrap()?;
        let dir = group.find("directory").unwrap().unwrap().string().unwrap();
        Some(PathBuf::from(std::str::from_utf8(dir).unwrap()))
    };
    let serve = |dflash2_dir: &Path, tag: &str| -> (Output, PathBuf) {
        let argv_file = fixture._tmp.path().join(format!("srv-{tag}.argv"));
        let out = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args([
                    "serve",
                    "--raw-gguf",
                    "--drafter",
                    "dflash2",
                    "--dflash2-dir",
                ])
                .arg(dflash2_dir)
                .args(["--drain-timeouts-ms", "300,300,300,300"])
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &argv_file);
                cmd
            },
            Duration::from_secs(15),
        );
        (out, argv_file)
    };
    let assert_refused = |tag: &str| {
        let (out, argv_file) = serve(&tampered, tag);
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Checksum mismatch: model.safetensors"),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!argv_file.exists(), "the server was launched");
    };

    // 1. The adoption records no checkpoint: the tampered directory is hashed and refused.
    assert_refused("tampered-first");
    assert_eq!(recorded_dir(), None);

    // 2. The genuine directory passes, is recorded and is the one forwarded.
    let (ok, argv_file) = serve(&genuine, "genuine");
    assert_eq!(
        ok.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let argv: Vec<String> = fs::read_to_string(&argv_file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(
        argv.windows(2)
            .any(|w| w[0] == "--native-dflash2-dir" && Path::new(&w[1]) == genuine),
        "missing --native-dflash2-dir in {argv:?}"
    );
    assert_eq!(recorded_dir(), Some(genuine.clone()));

    // 3. A recorded checkpoint elsewhere does not vouch for another explicit directory.
    assert_refused("tampered-second");
    assert_eq!(recorded_dir(), Some(genuine));
}

#[test]
fn serve_gives_the_server_an_allowlisted_environment() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("serve-environment");
    let adopt = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .status()
        .unwrap();
    assert!(adopt.success());
    let port = free_loopback_port();
    let cfg = Command::new(fixture.cli_bin())
        .args(["configure", "--port", &port.to_string()])
        .status()
        .unwrap();
    assert!(cfg.success());

    let env_file = fixture._tmp.path().join("srv.env");
    let out = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.args([
                "serve",
                "--raw-gguf",
                "--drain-timeouts-ms",
                "300,300,300,300",
            ])
            .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
            .env("TOKSPUR_FAKE_EXIT_CODE", "0")
            .env("TOKSPUR_FAKE_SERVER_ENV_FILE", &env_file)
            .env("LC_CTYPE", "en_GB.UTF-8")
            .env("TZ", "Europe/London")
            // Loader overrides, credentials and tool settings must not reach the server.
            .env("DYLD_FRAMEWORK_PATH", "/do-not-inherit")
            .env("DYLD_FALLBACK_LIBRARY_PATH", "/do-not-inherit")
            .env("AWS_SECRET_ACCESS_KEY", "do-not-inherit")
            .env("OPENAI_API_KEY", "do-not-inherit")
            .env("HF_TOKEN", "do-not-inherit")
            .env("PYTHONPATH", "/do-not-inherit")
            .env("SSH_AUTH_SOCK", "/do-not-inherit")
            .env("HTTPS_PROXY", "http://do-not-inherit.invalid")
            .env("TMPDIR", "/do-not-inherit");
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let dumped = fs::read_to_string(&env_file).unwrap();
    assert!(!dumped.contains("do-not-inherit"), "leaked: {dumped}");
    let env: BTreeMap<&str, &str> = dumped
        .lines()
        .filter_map(|line| line.split_once('='))
        .collect();
    for (name, value) in &env {
        let allowed = matches!(
            *name,
            "PATH"
                | "HOME"
                | "USER"
                | "LOGNAME"
                | "SHELL"
                | "LANG"
                | "TZ"
                | "TERM"
                | "TMPDIR"
                | "NO_PROXY"
                | "DO_NOT_TRACK"
                | "HF_HOME"
                | "HF_HUB_OFFLINE"
                | "HF_HUB_DISABLE_IMPLICIT_TOKEN"
                | "HF_HUB_DISABLE_TELEMETRY"
        ) || name.starts_with("LC_")
            || name.starts_with("TOKSPUR_");
        assert!(allowed, "unexpected server variable {name}={value}");
    }
    assert_eq!(env.get("LC_CTYPE"), Some(&"en_GB.UTF-8"));
    assert_eq!(env.get("TZ"), Some(&"Europe/London"));
    assert_eq!(env.get("HF_HUB_OFFLINE"), Some(&"1"));
    let state_tmp = fs::canonicalize(fixture.root.join(".tokspur/state/tmp")).unwrap();
    assert_eq!(env.get("TMPDIR").map(Path::new), Some(state_tmp.as_path()));
    assert!(env.contains_key("PATH"));
}

#[test]
fn staged_layout_invoked_from_unrelated_working_directory() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("staged-src");
    let stage_tmp = TempDir::new("staged-pkg");
    let pkg_dir = stage_tmp.path().join("pkg");
    let ext_cwd = stage_tmp.path().join("unrelated-cwd");
    let ext_state = stage_tmp.path().join("ext-state");
    fs::create_dir_all(&pkg_dir).unwrap();
    fs::set_permissions(&pkg_dir, fs::Permissions::from_mode(0o700)).unwrap();
    fs::create_dir_all(&ext_cwd).unwrap();
    fs::create_dir_all(&ext_state).unwrap();
    fs::set_permissions(&ext_state, fs::Permissions::from_mode(0o700)).unwrap();

    let copy_staged = |src: &Path, name: &str, mode: u32| {
        let dst = pkg_dir.join(name);
        fs::copy(src, &dst).unwrap();
        fs::set_permissions(&dst, fs::Permissions::from_mode(mode)).unwrap();
    };
    copy_staged(&fixture.cli_bin(), "tokspur", 0o700);
    copy_staged(
        &fixture
            .root
            .join("build/rust-fast-math/release/tokspur-server"),
        "tokspur-server",
        0o700,
    );
    copy_staged(
        &fixture.root.join("build/owned-native/tokspur-native"),
        "tokspur-native",
        0o700,
    );
    copy_staged(
        &fixture
            .root
            .join("build/owned-native/tokspur-owned.metallib"),
        "tokspur-owned.metallib",
        0o600,
    );
    copy_staged(
        &fixture.root.join("build/owned-native/tokspur-nax.metallib"),
        "tokspur-nax.metallib",
        0o600,
    );
    copy_staged(
        &fixture.root.join("profiles/owned-target-experimental.json"),
        "owned-target-experimental.json",
        0o600,
    );
    copy_staged(
        &fixture.root.join("profiles/m5-max-128.json"),
        "m5-max-128.json",
        0o600,
    );
    copy_staged(
        &fixture.root.join("profiles/flash-next-assets.json"),
        "flash-next-assets.json",
        0o600,
    );

    let mut entries = Vec::new();
    let mut sys_deps = Vec::new();
    for (name, is_exec, is_metallib) in [
        ("tokspur", true, false),
        ("tokspur-server", true, false),
        ("tokspur-native", true, false),
        ("tokspur-owned.metallib", false, true),
        ("tokspur-nax.metallib", false, true),
        ("owned-target-experimental.json", false, false),
        ("m5-max-128.json", false, false),
        ("flash-next-assets.json", false, false),
    ] {
        let p = pkg_dir.join(name);
        let (st, sha, _m) = inspect_and_hash_nofollow(&p, 512 << 20, name).unwrap();
        entries.push((
            name.to_owned(),
            Json::new_object([
                ("sha256", Json::from(sha)),
                ("size", Json::integer(st.size)),
                ("mode", Json::from(format!("0{:o}", st.permissions()))),
            ]),
        ));
        if is_exec && !is_metallib {
            let deps = audit_macho_dependencies(&p).unwrap();
            sys_deps.push((
                name.to_owned(),
                Json::Array(deps.into_iter().map(Json::from).collect()),
            ));
        }
    }

    let prov = Json::new_object([
        ("schema", Json::integer(2)),
        ("control_plane", Json::from("rust")),
        ("entries", Json::new_object(entries)),
        ("system_dependencies", Json::new_object(sys_deps)),
    ]);
    let mut prov_file = fs::File::create(pkg_dir.join("provenance.json")).unwrap();
    prov_file.write_all(&dump_json(&prov)).unwrap();
    fs::set_permissions(
        pkg_dir.join("provenance.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();

    let staged_cli = pkg_dir.join("tokspur");

    // 1. Missing `--state-root` / `TOKSPUR_STATE_ROOT` fails on stateful commands
    let missing_state = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env_remove("TOKSPUR_STATE_ROOT")
        .env_remove("TOKSPUR_ROOT")
        .args(["adopt", "--check-only"])
        .output()
        .unwrap();
    assert!(!missing_state.status.success());
    assert!(
        String::from_utf8_lossy(&missing_state.stderr).contains("TOKSPUR_STATE_ROOT"),
        "stderr={}",
        String::from_utf8_lossy(&missing_state.stderr)
    );

    // 2. Overlapping `--state-root` inside `pkg_dir` is refused
    let overlap_state = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .arg("--state-root")
        .arg(pkg_dir.join("nested-state"))
        .args(["adopt", "--check-only"])
        .output()
        .unwrap();
    assert!(!overlap_state.status.success());
    assert!(
        String::from_utf8_lossy(&overlap_state.stderr)
            .contains("separate from the immutable package directory")
    );

    // 3. Undeclared file inside `pkg_dir` is refused by `verify-build`
    write_mode(&pkg_dir.join("stray.txt"), b"stray", 0o600);
    let stray_check = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env("TOKSPUR_STATE_ROOT", &ext_state)
        .arg("verify-build")
        .output()
        .unwrap();
    assert!(!stray_check.status.success());
    assert!(
        String::from_utf8_lossy(&stray_check.stderr)
            .contains("Staged package contains undeclared or missing files")
    );
    fs::remove_file(pkg_dir.join("stray.txt")).unwrap();

    // 4. `doctor`, `plan`, `verify-build`, `adopt`, `configure` and `serve` from `ext_cwd` all pass!
    let doc_out = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env("TOKSPUR_STATE_ROOT", &ext_state)
        .arg("doctor")
        .output()
        .unwrap();
    assert!(doc_out.status.success());
    let doc = parse_json(&doc_out.stdout).unwrap();
    assert_eq!(
        doc.find("layout").unwrap().unwrap().string().unwrap(),
        b"staged"
    );

    assert!(
        Command::new(&staged_cli)
            .current_dir(&ext_cwd)
            .env("TOKSPUR_STATE_ROOT", &ext_state)
            .arg("plan")
            .status()
            .unwrap()
            .success()
    );

    let vb_out = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env("TOKSPUR_STATE_ROOT", &ext_state)
        .arg("verify-build")
        .output()
        .unwrap();
    assert!(
        vb_out.status.success(),
        "staged verify-build stderr={}",
        String::from_utf8_lossy(&vb_out.stderr)
    );

    assert!(
        Command::new(&staged_cli)
            .current_dir(&ext_cwd)
            .env("TOKSPUR_STATE_ROOT", &ext_state)
            .args(["adopt", "--target"])
            .arg(&fixture.target_dir)
            .arg("--draft")
            .arg(&fixture.draft_dir)
            .status()
            .unwrap()
            .success()
    );

    let staged_pack = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env("TOKSPUR_STATE_ROOT", &ext_state)
        .args(["pack", "plan", "--format", "v3", "--json", "--check"])
        .output()
        .unwrap();
    assert!(
        staged_pack.status.success(),
        "{}",
        String::from_utf8_lossy(&staged_pack.stderr)
    );
    assert_eq!(
        parse_json(&staged_pack.stdout)
            .unwrap()
            .find("version")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        3
    );
    let staged_build = Command::new(&staged_cli)
        .current_dir(&ext_cwd)
        .env("TOKSPUR_STATE_ROOT", &ext_state)
        .args([
            "pack",
            "build",
            "--format",
            "v3",
            "--chunk-mib",
            "2",
            "--reserve-gb",
            "1.5",
        ])
        .output()
        .unwrap();
    assert!(
        staged_build.status.success(),
        "{}",
        String::from_utf8_lossy(&staged_build.stderr)
    );
    let check_pack_output = |output_dir: &Path, format: &str| {
        Command::new(&staged_cli)
            .current_dir(&ext_cwd)
            .env("TOKSPUR_STATE_ROOT", &ext_state)
            .args([
                "pack",
                "build",
                "--format",
                format,
                "--chunk-mib",
                "2",
                "--reserve-gb",
                "1.5",
                "--output",
            ])
            .arg(output_dir.join("custom.gguf"))
            .output()
            .unwrap()
    };
    assert!(check_pack_output(&ext_cwd, "v3").status.success());
    let future = stage_tmp.path().join("future-state");
    let future_plan = Command::new(&staged_cli)
        .arg("--state-root")
        .arg(&future)
        .arg("plan")
        .output()
        .unwrap();
    assert!(future_plan.status.success());
    assert!(!future.exists());
    let case_alias = stage_tmp.path().join("PKG");
    for internal in [&pkg_dir, &case_alias].into_iter().filter(|p| p.is_dir()) {
        for format in ["v2", "v3"] {
            let rejected = check_pack_output(internal, format);
            assert!(!rejected.status.success());
            assert!(
                String::from_utf8_lossy(&rejected.stderr).contains("immutable package directory")
            );
        }
    }
    if case_alias.is_dir() {
        let parent = stage_tmp.path();
        let parent_alias = parent.with_file_name(parent.file_name().unwrap().to_ascii_uppercase());
        for state in [&case_alias, &case_alias.join("nested-state"), &parent_alias] {
            let rejected = Command::new(&staged_cli)
                .arg("--state-root")
                .arg(state)
                .args(["pack", "build", "--format", "v3"])
                .output()
                .unwrap();
            assert!(!rejected.status.success());
            assert!(
                String::from_utf8_lossy(&rejected.stderr).contains("immutable package directory")
            );
            assert!(!state.join(".tokspur").exists());
        }
        assert!(!pkg_dir.join("nested-state").exists());
    }
    let link = stage_tmp.path().join("link-to-package");
    symlink(&pkg_dir, &link).unwrap();
    let rejected = check_pack_output(&link, "v3");
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("symlink"));
    let port = free_loopback_port();
    assert!(
        Command::new(&staged_cli)
            .current_dir(&ext_cwd)
            .env("TOKSPUR_STATE_ROOT", &ext_state)
            .args(["configure", "--port", &port.to_string()])
            .status()
            .unwrap()
            .success()
    );

    let staged_pid_file = stage_tmp.path().join("staged-srv.pid");
    let (mut srv, srv_pid) = spawn_serve_with_pid_file(
        || {
            let mut cmd = Command::new(&staged_cli);
            cmd.current_dir(&ext_cwd)
                .env("TOKSPUR_STATE_ROOT", &ext_state)
                .env("TOKSPUR_FAKE_SERVER_MODE", "sleep_sigterm")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &staged_pid_file)
                .args([
                    "serve",
                    "--raw-gguf",
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ]);
            cmd
        },
        &staged_pid_file,
        Duration::from_secs(15),
    );
    kill(srv.id() as i32, SIGTERM).unwrap();
    assert_eq!(srv.wait().unwrap().code(), Some(0));
    wait_until_pid_gone(srv_pid, Duration::from_secs(2));
}

#[test]
fn pack_only_variant_adoption_seals_pack_and_refuses_raw_gguf_and_repack() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut fixture = SyntheticCheckout::create("pack-only-variant");

    let pack_stage = fixture._tmp.path().join("weights/pack-stage");
    let alt4_stage = fixture._tmp.path().join("weights/alt4-stage");
    fs::create_dir_all(&pack_stage).unwrap();
    fs::create_dir_all(&alt4_stage).unwrap();

    let base_gguf = pack_stage.join("Qwen3.8-Flash-Next-base.gguf");
    let pack_gguf = pack_stage.join("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf");
    write_mode(&base_gguf, b"synthetic-cpu-base-gguf\n", 0o644);
    write_mode(&pack_gguf, b"synthetic-prebuilt-pack-v3\n", 0o644);

    let mut alt4_files = Vec::new();
    for i in 1..=4 {
        let name = format!("Qwen3.8-Flash-Next-Q4_K-0000{i}-of-00004.gguf");
        let content = format!("synthetic-own-shard-{i}\n");
        write_mode(&alt4_stage.join(&name), content.as_bytes(), 0o644);
        alt4_files.push(Json::new_object([
            ("name", Json::from(name)),
            ("size", Json::integer(content.len() as u64)),
            ("sha256", Json::from(sha256_bytes(content.as_bytes()))),
        ]));
    }

    let pack_files = vec![
        Json::new_object([
            ("name", Json::from("Qwen3.8-Flash-Next-base.gguf")),
            (
                "size",
                Json::integer(b"synthetic-cpu-base-gguf\n".len() as u64),
            ),
            (
                "sha256",
                Json::from(sha256_bytes(b"synthetic-cpu-base-gguf\n")),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf")),
            (
                "size",
                Json::integer(b"synthetic-prebuilt-pack-v3\n".len() as u64),
            ),
            (
                "sha256",
                Json::from(sha256_bytes(b"synthetic-prebuilt-pack-v3\n")),
            ),
            ("role", Json::from("derived_pack")),
        ]),
    ];

    let assets_path = fixture.root.join("profiles/flash-next-assets.json");
    let mut assets_json = parse_json(&fs::read(&assets_path).unwrap()).unwrap();
    {
        let Json::Object(root_obj) = &mut assets_json else {
            panic!("assets root object");
        };
        let Json::Object(target_obj) =
            &mut root_obj.iter_mut().find(|(k, _)| k == b"target").unwrap().1
        else {
            panic!("target object");
        };
        target_obj.push((
            b"variants".to_vec(),
            Json::Array(vec![
                Json::new_object([("files", Json::Array(alt4_files))]),
                Json::new_object([("files", Json::Array(pack_files))]),
            ]),
        ));
    }
    write_mode(&assets_path, &dump_json(&assets_json), 0o644);
    fixture.refresh_build_manifest();

    // Alternative 4-file variant adopts and verifies without colliding with the primary 4-file variant.
    let alt_adopt = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&alt4_stage)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .output()
        .unwrap();
    assert!(
        alt_adopt.status.success(),
        "alt4 adopt stderr={}",
        String::from_utf8_lossy(&alt_adopt.stderr)
    );
    assert!(
        Command::new(fixture.cli_bin())
            .args(["adopt", "--check-only"])
            .status()
            .unwrap()
            .success()
    );

    // Hard-linked derived pack is refused before sealing.
    let hard_link = fixture._tmp.path().join("extra-pack.link");
    fs::hard_link(&pack_gguf, &hard_link).unwrap();
    let link_refused = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&pack_stage)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .output()
        .unwrap();
    assert!(!link_refused.status.success());
    assert!(
        String::from_utf8_lossy(&link_refused.stderr).contains("hard links"),
        "stderr={}",
        String::from_utf8_lossy(&link_refused.stderr)
    );
    fs::remove_file(&hard_link).unwrap();

    // Pack-only variant adopts, seals 0444 in place, and passes --check-only.
    let pack_adopt = Command::new(fixture.cli_bin())
        .args(["adopt", "--target"])
        .arg(&pack_stage)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .output()
        .unwrap();
    assert!(
        pack_adopt.status.success(),
        "pack adopt stderr={}",
        String::from_utf8_lossy(&pack_adopt.stderr)
    );
    assert_eq!(
        fs::metadata(&pack_gguf).unwrap().permissions().mode() & 0o777,
        0o444
    );
    assert!(
        Command::new(fixture.cli_bin())
            .args(["adopt", "--check-only"])
            .status()
            .unwrap()
            .success()
    );

    // Making the derived pack writable after adoption fails check-only.
    fs::set_permissions(&pack_gguf, fs::Permissions::from_mode(0o644)).unwrap();
    let unsealed_check = Command::new(fixture.cli_bin())
        .args(["adopt", "--check-only"])
        .output()
        .unwrap();
    assert!(!unsealed_check.status.success());
    fs::set_permissions(&pack_gguf, fs::Permissions::from_mode(0o444)).unwrap();
    // Re-adopt so ctime_ns matches the re-sealed inode.
    assert!(
        Command::new(fixture.cli_bin())
            .args(["adopt", "--target"])
            .arg(&pack_stage)
            .arg("--draft")
            .arg(&fixture.draft_dir)
            .status()
            .unwrap()
            .success()
    );

    // `tokspur pack plan` refuses when the adopted target already uses a pre-built derived pack.
    let repack_refused = Command::new(fixture.cli_bin())
        .args(["pack", "plan", "--format", "v3"])
        .output()
        .unwrap();
    assert!(!repack_refused.status.success());
    assert!(
        String::from_utf8_lossy(&repack_refused.stderr)
            .contains("already uses a pre-built derived pack"),
        "stderr={}",
        String::from_utf8_lossy(&repack_refused.stderr)
    );

    let port = free_loopback_port();
    assert!(
        Command::new(fixture.cli_bin())
            .args(["configure", "--port", &port.to_string()])
            .status()
            .unwrap()
            .success()
    );

    // `tokspur serve --raw-gguf` refuses when the adopted target requires pack-backed serving.
    let raw_refused = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.args(["serve", "--raw-gguf"]);
            cmd
        },
        Duration::from_secs(15),
    );
    assert!(!raw_refused.status.success());
    assert!(
        String::from_utf8_lossy(&raw_refused.stderr)
            .contains("--raw-gguf is unavailable for pack-only adopted weights"),
        "stderr={}",
        String::from_utf8_lossy(&raw_refused.stderr)
    );

    // `tokspur serve` passes `--derived-pack <pack_gguf>` and single `<base_gguf>` positional shard.
    let pid_file = fixture._tmp.path().join("pack-srv.pid");
    let argv_file = fixture._tmp.path().join("pack-srv.argv");
    let serve_ok = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.args(["serve", "--drain-timeouts-ms", "300,300,300,300"])
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &pid_file)
                .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &argv_file);
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        serve_ok.status.code(),
        Some(0),
        "pack-only serve failed: {}",
        String::from_utf8_lossy(&serve_ok.stderr)
    );
    let argv_lines: Vec<String> = fs::read_to_string(&argv_file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    assert!(
        argv_lines
            .windows(2)
            .any(|w| { w[0] == "--derived-pack" && Path::new(&w[1]) == pack_gguf }),
        "missing --derived-pack in server argv: {argv_lines:?}"
    );
    assert!(
        argv_lines.iter().any(|a| Path::new(a) == base_gguf),
        "missing base.gguf in server argv: {argv_lines:?}"
    );
    assert_eq!(
        argv_lines
            .iter()
            .filter(|a| Path::new(a.as_str()) == pack_gguf)
            .count(),
        1,
        "pack_gguf must only appear once (after --derived-pack), not as a positional shard: {argv_lines:?}"
    );
}

#[test]
fn pull_downloads_seals_pack_autoadopts_dflash2_and_serve_dir_autoconfigures() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut fixture = SyntheticCheckout::create("pull-and-autoconfig");

    let target_rev = "7c236c2d3f55e04045c4729ed4c7bac207eab069";
    let dflash2_rev = "dd826e37c887c4b6f360023d0ae855683f51068d";
    let base_bytes = b"synthetic-cpu-base-gguf-v031\n".to_vec();
    let pack_bytes = b"synthetic-prebuilt-pack-v3-v031\n".to_vec();
    let mtp_bytes = b"synthetic-mtp-sidecar-v031\n".to_vec();
    let df_cfg_bytes = b"{\"architectures\":[\"DFlash2\"]}\n".to_vec();
    let df_st_bytes = b"synthetic-dflash2-safetensors-v031\n".to_vec();

    let assets_json = Json::new_object([
        ("schema", Json::integer(1)),
        (
            "target",
            Json::new_object([
                (
                    "repo",
                    Json::from("san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF"),
                ),
                ("revision", Json::from(target_rev)),
                ("variant", Json::from("Q4_K")),
                (
                    "files",
                    Json::Array(vec![
                        Json::new_object([
                            ("name", Json::from("Qwen3.8-Flash-Next-base.gguf")),
                            ("size", Json::integer(base_bytes.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&base_bytes))),
                        ]),
                        Json::new_object([
                            ("name", Json::from("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf")),
                            ("size", Json::integer(pack_bytes.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&pack_bytes))),
                            ("role", Json::from("derived_pack")),
                        ]),
                    ]),
                ),
            ]),
        ),
        (
            "draft",
            Json::new_object([
                (
                    "repo",
                    Json::from("san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF"),
                ),
                ("revision", Json::from(target_rev)),
                (
                    "files",
                    Json::Array(vec![Json::new_object([
                        (
                            "name",
                            Json::from("MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"),
                        ),
                        ("size", Json::integer(mtp_bytes.len() as u64)),
                        ("sha256", Json::from(sha256_bytes(&mtp_bytes))),
                    ])]),
                ),
            ]),
        ),
        (
            "dflash2_draft",
            Json::new_object([
                ("repo", Json::from("san-digital/Qwen3.8-Flash-Next-DFlash2")),
                ("revision", Json::from(dflash2_rev)),
                (
                    "files",
                    Json::Array(vec![
                        Json::new_object([
                            ("name", Json::from("config.json")),
                            ("size", Json::integer(df_cfg_bytes.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&df_cfg_bytes))),
                        ]),
                        Json::new_object([
                            ("name", Json::from("model.safetensors")),
                            ("size", Json::integer(df_st_bytes.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&df_st_bytes))),
                        ]),
                    ]),
                ),
            ]),
        ),
    ]);
    write_mode(
        &fixture.root.join("profiles/flash-next-assets.json"),
        &dump_json(&assets_json),
        0o644,
    );
    fixture.refresh_build_manifest();

    // Start a tiny deterministic loopback HTTP server serving the pinned paths.
    let routes: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::from([
        (
            format!(
                "/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/resolve/{target_rev}/Qwen3.8-Flash-Next-base.gguf"
            ),
            base_bytes.clone(),
        ),
        (
            format!(
                "/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/resolve/{target_rev}/Qwen3.8-Flash-Next-Q4_K.tokspur.gguf"
            ),
            pack_bytes.clone(),
        ),
        (
            format!(
                "/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/resolve/{target_rev}/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
            ),
            mtp_bytes.clone(),
        ),
        (
            format!("/san-digital/Qwen3.8-Flash-Next-DFlash2/resolve/{dflash2_rev}/config.json"),
            df_cfg_bytes,
        ),
        (
            format!(
                "/san-digital/Qwen3.8-Flash-Next-DFlash2/resolve/{dflash2_rev}/model.safetensors"
            ),
            df_st_bytes,
        ),
    ])));
    let hit_count = Arc::new(AtomicU64::new(0));
    let stop_http = Arc::new(AtomicU64::new(0));
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let http_port = listener.local_addr().unwrap().port();
    let base_url = format!("http://127.0.0.1:{http_port}");

    let routes_bg = Arc::clone(&routes);
    let hits_bg = Arc::clone(&hit_count);
    let stop_bg = Arc::clone(&stop_http);
    let server_thread = thread::spawn(move || {
        while stop_bg.load(Ordering::Relaxed) == 0 {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    let mut req_buf = [0u8; 4096];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&req_buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("");
                    hits_bg.fetch_add(1, Ordering::Relaxed);
                    let body_opt = routes_bg.lock().unwrap().get(path).cloned();
                    if let Some(body) = body_opt {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ignored = stream.write_all(hdr.as_bytes());
                        let _ignored = stream.write_all(&body);
                    } else {
                        let _ignored = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    // 1. Non-loopback TOKSPUR_HF_BASE_URL is refused before making any request.
    let bad_url = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", "https://example.com")
        .arg("pull")
        .output()
        .unwrap();
    assert!(!bad_url.status.success());
    assert!(
        String::from_utf8_lossy(&bad_url.stderr)
            .contains("TOKSPUR_HF_BASE_URL only permits loopback"),
        "stderr={}",
        String::from_utf8_lossy(&bad_url.stderr)
    );
    assert_eq!(hit_count.load(Ordering::Relaxed), 0);

    // 2. Checksum mismatch from server is refused and leaves neither destination nor .part file.
    {
        let key = format!(
            "/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/resolve/{target_rev}/Qwen3.8-Flash-Next-base.gguf"
        );
        let mut corrupt = base_bytes.clone();
        corrupt[0] ^= 0xff;
        routes.lock().unwrap().insert(key.clone(), corrupt);

        let mismatch = Command::new(fixture.cli_bin())
            .env("TOKSPUR_HF_BASE_URL", &base_url)
            .arg("pull")
            .output()
            .unwrap();
        assert!(!mismatch.status.success());
        assert!(
            String::from_utf8_lossy(&mismatch.stderr).contains("Checksum mismatch"),
            "stderr={}",
            String::from_utf8_lossy(&mismatch.stderr)
        );
        let managed_gguf = fixture
            .root
            .join(".tokspur/models/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF");
        assert!(!managed_gguf.join("Qwen3.8-Flash-Next-base.gguf").exists());
        assert!(
            !managed_gguf
                .join("Qwen3.8-Flash-Next-base.gguf.part")
                .exists()
        );
        routes.lock().unwrap().insert(key, base_bytes.clone());
    }

    // 3. `tokspur pull --port <free>` downloads target + MTP draft, seals pack 0444, writes adoption + configured + api-key.
    hit_count.store(0, Ordering::Relaxed);
    let serve_port = free_loopback_port();
    let pull_ok = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &base_url)
        .args(["pull", "--port", &serve_port.to_string()])
        .output()
        .unwrap();
    assert!(
        pull_ok.status.success(),
        "pull failed: stdout={} stderr={}",
        String::from_utf8_lossy(&pull_ok.stdout),
        String::from_utf8_lossy(&pull_ok.stderr)
    );
    assert_eq!(hit_count.load(Ordering::Relaxed), 3);
    let managed_gguf = fixture
        .root
        .join(".tokspur/models/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF");
    let pulled_pack = managed_gguf.join("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf");
    assert_eq!(
        fs::metadata(&pulled_pack).unwrap().permissions().mode() & 0o777,
        0o444
    );
    assert!(fixture.root.join(".tokspur/adoption.json").is_file());
    assert!(fixture.root.join(".tokspur/configured.json").is_file());
    assert!(fixture.root.join(".tokspur/state/api-key").is_file());

    // 4. Re-running `tokspur pull` skips already-verified files with zero network requests.
    let pull_again = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &base_url)
        .arg("pull")
        .output()
        .unwrap();
    assert!(pull_again.status.success());
    assert!(
        String::from_utf8_lossy(&pull_again.stdout).contains("Already verified:"),
        "stdout={}",
        String::from_utf8_lossy(&pull_again.stdout)
    );
    assert_eq!(hit_count.load(Ordering::Relaxed), 3);

    // 5. `tokspur pull --dflash2` downloads DFlash2 and `tokspur serve --drafter dflash2` auto-resolves `--native-dflash2-dir` without `--dflash2-dir`.
    let pull_df = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &base_url)
        .args(["pull", "--dflash2"])
        .output()
        .unwrap();
    assert!(
        pull_df.status.success(),
        "pull --dflash2 stderr={}",
        String::from_utf8_lossy(&pull_df.stderr)
    );
    assert_eq!(hit_count.load(Ordering::Relaxed), 5);

    let df_pid_file = fixture._tmp.path().join("pull-df-srv.pid");
    let df_argv_file = fixture._tmp.path().join("pull-df-srv.argv");
    let serve_df = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.args([
                "serve",
                "--drafter",
                "dflash2",
                "--drain-timeouts-ms",
                "300,300,300,300",
            ])
            .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
            .env("TOKSPUR_FAKE_EXIT_CODE", "0")
            .env("TOKSPUR_FAKE_SERVER_PID_FILE", &df_pid_file)
            .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &df_argv_file);
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        serve_df.status.code(),
        Some(0),
        "auto-resolved dflash2 serve failed: {}",
        String::from_utf8_lossy(&serve_df.stderr)
    );
    let df_argv: Vec<String> = fs::read_to_string(&df_argv_file)
        .unwrap()
        .lines()
        .map(str::to_owned)
        .collect();
    let expected_df_dir = fs::canonicalize(
        fixture
            .root
            .join(".tokspur/models/Qwen3.8-Flash-Next-DFlash2"),
    )
    .unwrap();
    assert!(
        df_argv
            .windows(2)
            .any(|w| w[0] == "--native-dflash2-dir" && Path::new(&w[1]) == expected_df_dir),
        "missing auto-resolved --native-dflash2-dir in {df_argv:?}"
    );

    stop_http.store(1, Ordering::Relaxed);
    server_thread.join().unwrap();

    // 6. Fresh `--state-root`: zero-ceremony `tokspur serve <dir> --port <free>` auto-adopts, auto-configures, and launches cleanly.
    let fresh_state = fixture._tmp.path().join("fresh-state-root");
    let dir_port = free_loopback_port();
    let dir_pid_file = fixture._tmp.path().join("dir-srv.pid");
    let dir_argv_file = fixture._tmp.path().join("dir-srv.argv");
    let serve_dir = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.arg("--state-root")
                .arg(&fresh_state)
                .arg("serve")
                .arg(&managed_gguf)
                .args([
                    "--port",
                    &dir_port.to_string(),
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_PID_FILE", &dir_pid_file)
                .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &dir_argv_file);
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        serve_dir.status.code(),
        Some(0),
        "serve <dir> failed: {}",
        String::from_utf8_lossy(&serve_dir.stderr)
    );
    assert!(fresh_state.join(".tokspur/adoption.json").is_file());
    assert!(fresh_state.join(".tokspur/configured.json").is_file());
    assert!(fresh_state.join(".tokspur/state/api-key").is_file());

    // 7. Single-path `tokspur adopt <dir>` also works on another fresh `--state-root`.
    let adopt_state = fixture._tmp.path().join("single-adopt-state");
    let single_adopt = Command::new(fixture.cli_bin())
        .arg("--state-root")
        .arg(&adopt_state)
        .arg("adopt")
        .arg(&managed_gguf)
        .output()
        .unwrap();
    assert!(
        single_adopt.status.success(),
        "single-path adopt failed: {}",
        String::from_utf8_lossy(&single_adopt.stderr)
    );
    assert!(adopt_state.join(".tokspur/adoption.json").is_file());
}

/// How the loopback asset server answers a request for one path.
enum Reply {
    /// A transient HTTP 503 response followed by a normal download.
    BusyOnce(AtomicBool, Vec<u8>),
    /// A prematurely closed body on the first request followed by a resumed download.
    TruncatedOnce(AtomicBool, Vec<u8>),
    /// The body with a Content-Length.
    Sized(Vec<u8>),
    /// The body with no Content-Length, ended by closing the connection.
    Unsized(Vec<u8>),
    /// A Content-Length for the whole body, half of it sent, then nothing until the client hangs up.
    Stall(Vec<u8>),
    /// A 302 to another path of this server, with a body of the given length as the model host sends.
    Redirect(&'static str, usize),
}

/// A loopback stand-in for the model host. A `Range: bytes=N-` request is answered with the rest of the body as a 206.
struct AssetServer {
    base_url: String,
    requests: Arc<Mutex<Vec<String>>>,
    /// Set once the client of a stalled transfer has closed its connection.
    stalled_client_gone: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl AssetServer {
    fn start(routes: BTreeMap<String, Reply>) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let base_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let routes = Arc::new(routes);
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stalled_client_gone = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (requests_bg, stop_bg) = (Arc::clone(&requests), Arc::clone(&stop));
        let gone_bg = Arc::clone(&stalled_client_gone);
        let thread = thread::spawn(move || {
            let mut connections = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let routes = Arc::clone(&routes);
                        let requests = Arc::clone(&requests_bg);
                        let (gone, stop) = (Arc::clone(&gone_bg), Arc::clone(&stop_bg));
                        connections.push(thread::spawn(move || {
                            answer_asset_request(stream, &routes, &requests, &gone, &stop);
                        }));
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            for connection in connections {
                let _ignored = connection.join();
            }
        });
        Self {
            base_url,
            requests,
            stalled_client_gone,
            stop,
            thread: Some(thread),
        }
    }

    /// The request heads received so far, in arrival order.
    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for AssetServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ignored = thread.join();
        }
    }
}

fn answer_asset_request(
    mut stream: TcpStream,
    routes: &BTreeMap<String, Reply>,
    requests: &Mutex<Vec<String>>,
    stalled_client_gone: &AtomicBool,
    stop: &AtomicBool,
) {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let head = String::from_utf8_lossy(&buf[..n]).into_owned();
    let path = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("")
        .to_owned();
    let range_start = head.lines().find_map(|line| {
        let line = line.to_ascii_lowercase();
        let start = line.strip_prefix("range: bytes=")?.trim_end_matches('-');
        start.parse::<usize>().ok()
    });
    requests.lock().unwrap().push(head);
    let Some(reply) = routes.get(&path) else {
        let _ignored = stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    let rest = |body: &[u8]| body[range_start.unwrap_or(0).min(body.len())..].to_vec();
    let status = |body: &[u8]| match range_start {
        Some(start) => format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{}/{}\r\n",
            body.len().saturating_sub(1),
            body.len()
        ),
        None => "HTTP/1.1 200 OK\r\n".to_owned(),
    };
    match reply {
        Reply::BusyOnce(first, _) if first.swap(false, Ordering::Relaxed) => {
            let _ignored = stream.write_all(
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
        Reply::TruncatedOnce(first, body) if first.swap(false, Ordering::Relaxed) => {
            let rest = rest(body);
            let head = format!(
                "{}Content-Length: {}\r\nConnection: close\r\n\r\n",
                status(body),
                rest.len()
            );
            let _ignored = stream.write_all(head.as_bytes());
            let _ignored = stream.write_all(&rest[..rest.len() / 2]);
        }
        Reply::Sized(body) | Reply::BusyOnce(_, body) | Reply::TruncatedOnce(_, body) => {
            let rest = rest(body);
            let head = format!(
                "{}Content-Length: {}\r\nConnection: close\r\n\r\n",
                status(body),
                rest.len()
            );
            let _ignored = stream.write_all(head.as_bytes());
            let _ignored = stream.write_all(&rest);
        }
        Reply::Unsized(body) => {
            let head = format!("{}Connection: close\r\n\r\n", status(body));
            let _ignored = stream.write_all(head.as_bytes());
            let _ignored = stream.write_all(&rest(body));
        }
        Reply::Redirect(location, body_len) => {
            let head = format!(
                "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Type: text/html\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n"
            );
            let _ignored = stream.write_all(head.as_bytes());
            let _ignored = stream.write_all(&vec![b'r'; *body_len]);
        }
        Reply::Stall(body) => {
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ignored = stream.write_all(head.as_bytes());
            let _ignored = stream.write_all(&body[..body.len() / 2]);
            stream
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            while !stop.load(Ordering::Relaxed) {
                match stream.read(&mut buf) {
                    Ok(0) => {
                        stalled_client_gone.store(true, Ordering::Relaxed);
                        break;
                    }
                    Ok(_) => {}
                    Err(err)
                        if matches!(
                            err.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(_) => {
                        stalled_client_gone.store(true, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
    }
}

const PULL_REPO: &str = "fixture-org/Fixture-Pull-GGUF";
const PULL_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// One file of the pinned pull profile.
struct PinnedFile {
    name: &'static str,
    size: u64,
    sha256: String,
}

impl PinnedFile {
    fn of(name: &'static str, bytes: &[u8]) -> Self {
        Self {
            name,
            size: bytes.len() as u64,
            sha256: sha256_bytes(bytes),
        }
    }

    /// The path the asset server sees for this file.
    fn route(&self) -> String {
        format!("/{PULL_REPO}/resolve/{PULL_REVISION}/{}", self.name)
    }
}

/// Pins a one-shard target and a one-file draft in the fixture's asset profile and returns the managed directory `tokspur pull` downloads them into.
fn pin_pull_profile(
    fixture: &SyntheticCheckout,
    target: &PinnedFile,
    draft: &PinnedFile,
) -> PathBuf {
    let group = |file: &PinnedFile| {
        Json::new_object([
            ("repo", Json::from(PULL_REPO)),
            ("revision", Json::from(PULL_REVISION)),
            (
                "files",
                Json::Array(vec![Json::new_object([
                    ("name", Json::from(file.name)),
                    ("size", Json::integer(file.size)),
                    ("sha256", Json::from(file.sha256.clone())),
                ])]),
            ),
        ])
    };
    let profile = Json::new_object([
        ("schema", Json::integer(1)),
        ("target", group(target)),
        ("draft", group(draft)),
    ]);
    write_mode(
        &fixture.root.join("profiles/flash-next-assets.json"),
        &dump_json(&profile),
        0o644,
    );
    fixture.root.join(".tokspur/models/Fixture-Pull-GGUF")
}

#[test]
fn pull_ignores_the_callers_curlrc() {
    let fixture = SyntheticCheckout::create("pull-curlrc");
    let target_bytes = b"synthetic-pull-target\n";
    let draft_bytes = b"synthetic-pull-draft\n";
    let target = PinnedFile::of("target.gguf", target_bytes);
    let draft = PinnedFile::of("draft.gguf", draft_bytes);
    pin_pull_profile(&fixture, &target, &draft);
    let server = AssetServer::start(BTreeMap::from([
        (target.route(), Reply::Sized(target_bytes.to_vec())),
        (draft.route(), Reply::Sized(draft_bytes.to_vec())),
    ]));

    // A curlrc that would mark every request it applies to.
    let home = fixture._tmp.path().join("home");
    fs::create_dir(&home).unwrap();
    fs::write(
        home.join(".curlrc"),
        "header = \"X-Curlrc-Leak: 1\"\nuser-agent = \"curlrc-leak\"\n",
    )
    .unwrap();

    let out = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &server.base_url)
        .env("HOME", &home)
        .env_remove("CURL_HOME")
        .env_remove("XDG_CONFIG_HOME")
        .arg("pull")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "pull failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 2, "{requests:?}");
    for request in requests {
        assert!(
            !request.to_ascii_lowercase().contains("curlrc-leak"),
            "~/.curlrc applied to the download: {request}"
        );
    }
}

#[test]
fn pull_retries_transient_http_and_partial_transfer_errors_preserving_part_files() {
    let fixture = SyntheticCheckout::create("pull-retry");
    let bytes = b"pinned target bytes!";
    let target = PinnedFile::of("target.gguf", bytes);
    let draft_bytes = b"pinned draft bytes!!";
    let draft = PinnedFile::of("draft.gguf", draft_bytes);
    let managed = pin_pull_profile(&fixture, &target, &draft);
    fs::create_dir_all(&managed).unwrap();
    fs::write(managed.join("target.gguf.part"), &bytes[..6]).unwrap();
    let server = AssetServer::start(BTreeMap::from([
        (
            target.route(),
            Reply::BusyOnce(AtomicBool::new(true), bytes.to_vec()),
        ),
        (
            draft.route(),
            Reply::TruncatedOnce(AtomicBool::new(true), draft_bytes.to_vec()),
        ),
    ]));
    let out = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &server.base_url)
        .arg("pull")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let requests = server.requests();
    assert_eq!(requests.len(), 4, "{requests:?}");
    assert!(
        requests[..2].iter().all(|r| r.contains("Range: bytes=6-")),
        "{requests:?}"
    );
    assert!(requests[3].contains("Range: bytes=10-"), "{requests:?}");
    assert_eq!(fs::read(managed.join("target.gguf")).unwrap(), bytes);
    assert_eq!(fs::read(managed.join("draft.gguf")).unwrap(), draft_bytes);
}

#[test]
fn pull_caps_each_transfer_at_the_pinned_size() {
    let fixture = SyntheticCheckout::create("pull-size-cap");
    // Larger than the least cap curl is given, so the caps below are the pin itself.
    let target_bytes: Vec<u8> = (0..128u32 << 10).map(|i| (i % 251) as u8).collect();
    let draft_bytes = b"synthetic-pull-draft\n";
    let target = PinnedFile::of("target.gguf", &target_bytes);
    let draft = PinnedFile::of("draft.gguf", draft_bytes);
    let managed = pin_pull_profile(&fixture, &target, &draft);
    let part = managed.join("target.gguf.part");
    let pinned_size = target_bytes.len() as u64;
    // Far more than the pin, and not the pinned content.
    let oversized = vec![b'x'; target_bytes.len() + (256 << 10)];

    let pull = |target_reply: Reply| -> (Output, Vec<String>) {
        let server = AssetServer::start(BTreeMap::from([
            (target.route(), target_reply),
            (draft.route(), Reply::Sized(draft_bytes.to_vec())),
        ]));
        let out = Command::new(fixture.cli_bin())
            .env("TOKSPUR_HF_BASE_URL", &server.base_url)
            .arg("pull")
            .output()
            .unwrap();
        (out, server.requests())
    };
    let assert_refused = |out: &Output| {
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("more than the pinned 131072 bytes"),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!managed.join("target.gguf").exists());
        assert!(!fixture.root.join(".tokspur/adoption.json").exists());
    };
    let part_len = || fs::metadata(&part).map_or(0, |meta| meta.len());

    // 1. A declared length above the pin is refused before a byte is written.
    let (out, requests) = pull(Reply::Sized(oversized.clone()));
    assert_eq!(requests.len(), 1);
    assert_refused(&out);
    assert_eq!(part_len(), 0);

    // 2. With no declared length the transfer stops at the pin.
    let (out, _) = pull(Reply::Unsized(oversized.clone()));
    assert_refused(&out);
    assert!(part_len() <= pinned_size, "kept {} bytes", part_len());
    fs::remove_file(&part).unwrap();

    // 3. On a resume the cap is what the partial file still lacks.
    fs::write(&part, &target_bytes[..1024]).unwrap();
    let (out, requests) = pull(Reply::Unsized(oversized));
    assert_refused(&out);
    assert!(requests[0].contains("Range: bytes=1024-"), "{requests:?}");
    assert!(part_len() <= pinned_size, "kept {} bytes", part_len());

    // 4. A resume that stays within the pin completes.
    fs::write(&part, &target_bytes[..1024]).unwrap();
    let (out, requests) = pull(Reply::Sized(target_bytes.clone()));
    assert!(
        out.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(requests[0].contains("Range: bytes=1024-"), "{requests:?}");
    assert_eq!(fs::read(managed.join("target.gguf")).unwrap(), target_bytes);
    assert!(!part.exists());
}

#[test]
fn pull_follows_a_redirect_whose_body_exceeds_what_the_file_lacks() {
    let fixture = SyntheticCheckout::create("pull-redirect-body");
    // The size of the pinned DFlash2 config.json, which is smaller than the redirect body in front of it.
    let target_bytes: Vec<u8> = (0..1015u32).map(|i| (i % 251) as u8).collect();
    let draft_bytes = b"synthetic-pull-draft\n";
    let target = PinnedFile::of("target.gguf", &target_bytes);
    let draft = PinnedFile::of("draft.gguf", draft_bytes);
    let managed = pin_pull_profile(&fixture, &target, &draft);
    let part = managed.join("target.gguf.part");

    let pull = |stored: Reply| -> (Output, Vec<String>) {
        let server = AssetServer::start(BTreeMap::from([
            (target.route(), Reply::Redirect("/stored/target", 2048)),
            ("/stored/target".to_owned(), stored),
            (draft.route(), Reply::Redirect("/stored/draft", 2048)),
            (
                "/stored/draft".to_owned(),
                Reply::Sized(draft_bytes.to_vec()),
            ),
        ]));
        let out = Command::new(fixture.cli_bin())
            .env("TOKSPUR_HF_BASE_URL", &server.base_url)
            .arg("pull")
            .output()
            .unwrap();
        (out, server.requests())
    };
    let assert_pulled = |out: &Output| {
        assert!(
            out.status.success(),
            "pull failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(fs::read(managed.join("target.gguf")).unwrap(), target_bytes);
        assert!(!part.exists());
        assert!(fixture.root.join(".tokspur/adoption.json").is_file());
    };
    let reset = || {
        fs::remove_file(managed.join("target.gguf")).unwrap();
        fs::remove_file(managed.join("draft.gguf")).unwrap();
        fs::remove_file(fixture.root.join(".tokspur/adoption.json")).unwrap();
    };

    // 1. A file smaller than the redirect body in front of it.
    let (out, requests) = pull(Reply::Sized(target_bytes.clone()));
    assert_pulled(&out);
    assert_eq!(requests.len(), 4, "{requests:?}");
    reset();

    // 2. A resume with less left than the redirect body.
    fs::write(&part, &target_bytes[..915]).unwrap();
    let (out, requests) = pull(Reply::Sized(target_bytes.clone()));
    assert_pulled(&out);
    assert!(requests[0].contains("Range: bytes=915-"), "{requests:?}");
    assert!(requests[1].contains("Range: bytes=915-"), "{requests:?}");
    reset();

    // 3. The room left for the redirect does not loosen the pin: more than the pinned size is refused and not kept, with or without a declared length.
    let oversized = vec![b'x'; 4096];
    for stored in [
        Reply::Sized(oversized.clone()),
        Reply::Unsized(oversized.clone()),
    ] {
        let (out, _) = pull(stored);
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("more than the pinned 1015 bytes"),
            "stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!part.exists());
        assert!(!managed.join("target.gguf").exists());
        assert!(!fixture.root.join(".tokspur/adoption.json").exists());
    }
}

/// Waits for a child to exit, killing it and failing the test if it outlives the deadline.
fn wait_with_deadline(
    child: &mut Child,
    timeout: Duration,
    what: &str,
) -> std::process::ExitStatus {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() >= deadline {
            let _ignored = child.kill();
            let _ignored = child.wait();
            panic!("{what} was still running after {timeout:?}");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn pull_interrupted_during_a_transfer_stops_curl_and_adopts_nothing() {
    let fixture = SyntheticCheckout::create("pull-stop-transfer");
    let target_bytes = vec![b't'; 64 << 10];
    let draft_bytes = b"synthetic-pull-draft\n";
    let target = PinnedFile::of("target.gguf", &target_bytes);
    let draft = PinnedFile::of("draft.gguf", draft_bytes);
    let managed = pin_pull_profile(&fixture, &target, &draft);

    // SIGTERM reaches only the CLI. SIGINT is sent the same way, as `kill -INT` would; a terminal Ctrl-C also reaches curl directly.
    for signal in [SIGTERM, SIGINT] {
        let _ignored = fs::remove_file(managed.join("target.gguf.part"));
        let server = AssetServer::start(BTreeMap::from([
            (target.route(), Reply::Stall(target_bytes.clone())),
            (draft.route(), Reply::Sized(draft_bytes.to_vec())),
        ]));
        let mut child = Command::new(fixture.cli_bin())
            .env("TOKSPUR_HF_BASE_URL", &server.base_url)
            .arg("pull")
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while server.requests().is_empty() {
            assert!(Instant::now() < deadline, "curl never asked for the asset");
            thread::sleep(Duration::from_millis(10));
        }

        kill(child.id() as i32, signal).unwrap();
        let status = wait_with_deadline(&mut child, Duration::from_secs(5), "interrupted pull");
        assert_eq!(status.code(), Some(1));
        let mut stderr = String::new();
        child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut stderr)
            .unwrap();
        assert!(stderr.contains("Download interrupted"), "stderr={stderr}");

        // curl was told to stop, so the stalled connection closes.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !server.stalled_client_gone.load(Ordering::Relaxed) {
            assert!(
                Instant::now() < deadline,
                "curl outlived the interrupted pull"
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!fixture.root.join(".tokspur/adoption.json").exists());
        assert!(!fixture.root.join(".tokspur/configured.json").exists());
    }
}

#[test]
fn pull_interrupted_while_verifying_adopts_and_configures_nothing() {
    // SHA-256 of 64 MiB of zero bytes: long enough to hash that a signal sent on "Verifying:" lands mid-hash, and sparse on disk.
    const ZEROS_LEN: u64 = 64 << 20;
    const ZEROS_SHA256: &str = "3b6a07d0d404fab4e23b6d34bc6696a6a312dd92821332385e5af7c01c421351";

    let fixture = SyntheticCheckout::create("pull-stop-verify");
    let target_bytes = b"synthetic-pull-target\n";
    let target = PinnedFile::of("target.gguf", target_bytes);
    let draft = PinnedFile {
        name: "draft.gguf",
        size: ZEROS_LEN,
        sha256: ZEROS_SHA256.to_owned(),
    };
    let managed = pin_pull_profile(&fixture, &target, &draft);

    // Both files are already on disk, so pull goes straight to hashing: the target as a finished file, the last asset as a complete partial download.
    fs::create_dir_all(&managed).unwrap();
    fs::write(managed.join("target.gguf"), target_bytes).unwrap();
    let part = managed.join("draft.gguf.part");
    fs::File::create(&part).unwrap().set_len(ZEROS_LEN).unwrap();

    let mut child = Command::new(fixture.cli_bin())
        // Nothing listens here; no request is expected.
        .env("TOKSPUR_HF_BASE_URL", "http://127.0.0.1:9")
        .arg("pull")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut seen = String::new();
    loop {
        let mut line = String::new();
        let read = std::io::BufRead::read_line(&mut stdout, &mut line).unwrap();
        assert!(
            read > 0,
            "pull ended before verifying the last asset: {seen}"
        );
        seen.push_str(&line);
        if line.starts_with("Verifying: draft.gguf") {
            break;
        }
    }
    kill(child.id() as i32, SIGINT).unwrap();

    let status = wait_with_deadline(&mut child, Duration::from_secs(60), "interrupted pull");
    stdout.read_to_string(&mut seen).unwrap();
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert_eq!(status.code(), Some(1), "stdout={seen} stderr={stderr}");
    assert!(stderr.contains("interrupted"), "stderr={stderr}");
    assert!(!seen.contains("Ready."), "stdout={seen}");
    assert!(!fixture.root.join(".tokspur/adoption.json").exists());
    assert!(!fixture.root.join(".tokspur/configured.json").exists());
    // The complete partial download is kept for the next run.
    assert_eq!(fs::metadata(&part).unwrap().len(), ZEROS_LEN);
    assert!(!managed.join("draft.gguf").exists());
}

#[test]
fn key_status_stop_and_pull_host_guard_lifecycle() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = SyntheticCheckout::create("ops-key-status-stop");

    // 1. `tokspur key` before configure refuses with a helpful setup hint.
    let key_missing = Command::new(fixture.cli_bin()).arg("key").output().unwrap();
    assert!(!key_missing.status.success());
    assert!(
        String::from_utf8_lossy(&key_missing.stderr).contains("API key not found"),
        "stderr={}",
        String::from_utf8_lossy(&key_missing.stderr)
    );

    // 2. Adopt + configure, then verify `tokspur key` prints the exact 64-char key.
    let adopt = Command::new(fixture.cli_bin())
        .arg("adopt")
        .arg("--target")
        .arg(&fixture.target_dir)
        .arg("--draft")
        .arg(&fixture.draft_dir)
        .status()
        .unwrap();
    assert!(adopt.success());
    let port = free_loopback_port();
    let cfg = Command::new(fixture.cli_bin())
        .args(["configure", "--port", &port.to_string()])
        .status()
        .unwrap();
    assert!(cfg.success());

    let expected_key = fs::read_to_string(fixture.root.join(".tokspur/state/api-key")).unwrap();
    let key_ok = Command::new(fixture.cli_bin()).arg("key").output().unwrap();
    assert!(key_ok.status.success());
    assert_eq!(String::from_utf8_lossy(&key_ok.stdout), expected_key);

    // 3. `tokspur status` and `tokspur status --json` when stopped, and `tokspur stop` no-op.
    let st_idle = Command::new(fixture.cli_bin())
        .arg("status")
        .output()
        .unwrap();
    assert!(st_idle.status.success());
    let st_idle_text = String::from_utf8_lossy(&st_idle.stdout);
    assert!(
        st_idle_text.contains("flash-next: stopped"),
        "stdout={st_idle_text}"
    );
    assert!(
        st_idle_text.contains("qwen4: stopped"),
        "stdout={st_idle_text}"
    );

    let stop_idle = Command::new(fixture.cli_bin())
        .arg("stop")
        .output()
        .unwrap();
    assert!(stop_idle.status.success());
    assert!(
        String::from_utf8_lossy(&stop_idle.stdout).contains("No tokspur server is running."),
        "stdout={}",
        String::from_utf8_lossy(&stop_idle.stdout)
    );

    // 4. Spawn fake server, verify `tokspur key` + `tokspur status --json` work while serve holds serve.lock, then stop via `tokspur stop`.
    let process_receipt = fixture.root.join(".tokspur/state/process.json");
    let server_pid_file = fixture._tmp.path().join("srv-ops-stop.pid");
    let (mut child, srv_pid) = spawn_serve_with_pid_file(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.args([
                "serve",
                "--raw-gguf",
                "--drain-timeouts-ms",
                "400,400,400,400",
            ])
            .env("TOKSPUR_FAKE_SERVER_MODE", "sleep_sigterm")
            .env("TOKSPUR_FAKE_SERVER_PID_FILE", &server_pid_file);
            cmd
        },
        &server_pid_file,
        Duration::from_secs(15),
    );
    let deadline = Instant::now() + Duration::from_secs(2);
    while !process_receipt.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(15));
    }
    assert!(process_receipt.exists());

    let key_live = Command::new(fixture.cli_bin()).arg("key").output().unwrap();
    assert!(key_live.status.success());
    assert_eq!(String::from_utf8_lossy(&key_live.stdout), expected_key);

    let st_live = Command::new(fixture.cli_bin())
        .args(["status", "--json"])
        .output()
        .unwrap();
    assert!(st_live.status.success());
    let st_doc = parse_json(&st_live.stdout).unwrap();
    assert_eq!(
        st_doc
            .find("active_servers")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        1
    );

    let stop_live = Command::new(fixture.cli_bin())
        .arg("stop")
        .output()
        .unwrap();
    assert!(
        stop_live.status.success(),
        "stop failed: stdout={} stderr={}",
        String::from_utf8_lossy(&stop_live.stdout),
        String::from_utf8_lossy(&stop_live.stderr)
    );
    assert!(String::from_utf8_lossy(&stop_live.stdout).contains("Stopped tokspur (flash-next"));
    let serve_status = wait_with_deadline(&mut child, Duration::from_secs(5), "stopped serve");
    assert_eq!(serve_status.code(), Some(0));
    assert!(!process_receipt.exists());
    wait_until_pid_gone(srv_pid, Duration::from_secs(2));

    // 5. Stale `process.json` pointing to a mismatched start_tvsec (simulating PID reuse) is cleaned without signalling the live process.
    fs::write(
        &process_receipt,
        format!(
            "{{\"pid\":{},\"supervisor\":{},\"start_tvsec\":1,\"start_tvusec\":1,\"supervisor_start_tvsec\":1,\"supervisor_start_tvusec\":1}}\n",
            std::process::id(),
            std::process::id()
        ),
    )
    .unwrap();
    let st_stale = Command::new(fixture.cli_bin())
        .arg("status")
        .output()
        .unwrap();
    assert!(st_stale.status.success());
    assert!(String::from_utf8_lossy(&st_stale.stdout).contains("flash-next: stale"));
    let stop_stale = Command::new(fixture.cli_bin())
        .arg("stop")
        .output()
        .unwrap();
    assert!(stop_stale.status.success());
    assert!(String::from_utf8_lossy(&stop_stale.stdout).contains("Removed stale process record"));
    assert!(!process_receipt.exists());

    // 5b. A receipt written by 0.7.0 records no start times. A process that started after such a receipt was written has taken over a reused PID, so it is never signalled, even when it is a tokspur-server.
    let legacy_server_bin = fixture
        .root
        .join("build/rust-fast-math/release/tokspur-server");
    // The stand-in is a tokspur-server by name, so it must not outlive a failed assertion here.
    struct KillOnDrop(Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ignored = self.0.kill();
            let _ignored = self.0.wait();
        }
    }
    let mut later = KillOnDrop(Command::new(&legacy_server_bin).spawn().unwrap());
    let later_pid = later.0.id();
    fs::write(
        &process_receipt,
        format!("{{\"pid\":{later_pid},\"supervisor\":{later_pid}}}\n"),
    )
    .unwrap();
    fs::File::options()
        .write(true)
        .open(&process_receipt)
        .unwrap()
        .set_modified(std::time::SystemTime::now() - Duration::from_secs(3600))
        .unwrap();
    let st_reused = Command::new(fixture.cli_bin())
        .arg("status")
        .output()
        .unwrap();
    assert!(st_reused.status.success());
    assert!(String::from_utf8_lossy(&st_reused.stdout).contains("flash-next: stale"));
    let stop_reused = Command::new(fixture.cli_bin())
        .arg("stop")
        .output()
        .unwrap();
    assert!(stop_reused.status.success());
    assert!(String::from_utf8_lossy(&stop_reused.stdout).contains("Removed stale process record"));
    assert!(!process_receipt.exists());
    assert!(
        later.0.try_wait().unwrap().is_none(),
        "a process on a reused PID was signalled"
    );

    // 5c. The same receipt written after the process started still identifies it, so a server left running by 0.7.0 can be stopped.
    fs::write(&process_receipt, format!("{{\"pid\":{later_pid}}}\n")).unwrap();
    let stop_legacy = Command::new(fixture.cli_bin())
        .arg("stop")
        .output()
        .unwrap();
    assert!(
        stop_legacy.status.success(),
        "legacy stop failed: stdout={} stderr={}",
        String::from_utf8_lossy(&stop_legacy.stdout),
        String::from_utf8_lossy(&stop_legacy.stderr)
    );
    assert!(String::from_utf8_lossy(&stop_legacy.stdout).contains("Stopped tokspur (flash-next"));
    let legacy_status = wait_with_deadline(&mut later.0, Duration::from_secs(5), "legacy server");
    assert_eq!(legacy_status.code(), Some(0));
    assert!(!process_receipt.exists());

    // 6. `tokspur pull` refuses upfront when unified_memory_gib exceeds host RAM, unless `--allow-unsupported-host` is passed.
    let target = PinnedFile::of("target.gguf", b"synthetic-pull-target\n");
    let draft = PinnedFile::of("draft.gguf", b"synthetic-pull-draft\n");
    let managed = pin_pull_profile(&fixture, &target, &draft);
    fs::create_dir_all(&managed).unwrap();
    fs::write(managed.join("target.gguf"), b"synthetic-pull-target\n").unwrap();
    fs::write(managed.join("draft.gguf"), b"synthetic-pull-draft\n").unwrap();

    let hw_path = fixture.root.join("profiles/m5-max-128.json");
    let orig_hw = fs::read_to_string(&hw_path).unwrap();
    let updated_hw = orig_hw
        .replace("\"unified_memory_gib\":1", "\"unified_memory_gib\":512")
        .replace("\"unified_memory_gib\": 1", "\"unified_memory_gib\": 512");
    assert_ne!(updated_hw, orig_hw);
    fs::write(&hw_path, updated_hw).unwrap();

    let pull_refused = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", "http://127.0.0.1:9")
        .arg("pull")
        .output()
        .unwrap();
    assert!(!pull_refused.status.success());
    assert!(
        String::from_utf8_lossy(&pull_refused.stderr).contains("--allow-unsupported-host"),
        "stderr={}",
        String::from_utf8_lossy(&pull_refused.stderr)
    );

    let pull_override = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", "http://127.0.0.1:9")
        .args(["pull", "--allow-unsupported-host"])
        .output()
        .unwrap();
    assert!(
        pull_override.status.success(),
        "override pull failed: stdout={} stderr={}",
        String::from_utf8_lossy(&pull_override.stdout),
        String::from_utf8_lossy(&pull_override.stderr)
    );
}

/// `pull --dflash2-variant` downloads a named drafter at its own pinned revision into its own directory, and `serve --dflash2-variant` serves exactly the checkpoint named.
#[test]
fn pull_and_serve_select_a_pinned_dflash2_variant_by_name() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut fixture = SyntheticCheckout::create("pull-dflash2-variant");

    const TARGET_REPO: &str = "san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF";
    const DRAFTER_REPO: &str = "san-digital/Qwen3.8-Flash-Next-DFlash2";
    let target_rev = "7c236c2d3f55e04045c4729ed4c7bac207eab069";
    let default_rev = "84fb99ec6b85c4a41d8007d53a6d41d835ae1d00";
    let japanese_rev = "19651b4e62df18bf5982e25293c309649c151050";
    let base_bytes = b"synthetic-cpu-base-gguf-variant\n".to_vec();
    let pack_bytes = b"synthetic-prebuilt-pack-v3-variant\n".to_vec();
    let mtp_bytes = b"synthetic-mtp-sidecar-variant\n".to_vec();
    let cfg_bytes = b"{\"architectures\":[\"DFlash2\"]}\n".to_vec();
    let default_weights = b"synthetic-dflash2-default\n".to_vec();
    let japanese_weights = b"synthetic-dflash2-japanese-fit\n".to_vec();
    let local_weights = b"synthetic-dflash2-local-only-fit!\n".to_vec();

    let file = |name: &str, bytes: &[u8]| {
        Json::new_object([
            ("name", Json::from(name)),
            ("size", Json::integer(bytes.len() as u64)),
            ("sha256", Json::from(sha256_bytes(bytes))),
        ])
    };
    let checkpoint = |weights: &[u8]| {
        Json::Array(vec![
            file("config.json", &cfg_bytes),
            file("model.safetensors", weights),
        ])
    };
    let mut pack = file("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf", &pack_bytes);
    if let Json::Object(fields) = &mut pack {
        fields.push((b"role".to_vec(), Json::from("derived_pack")));
    }
    let profile = Json::new_object([
        ("schema", Json::integer(1)),
        (
            "target",
            Json::new_object([
                ("repo", Json::from(TARGET_REPO)),
                ("revision", Json::from(target_rev)),
                (
                    "files",
                    Json::Array(vec![
                        file("Qwen3.8-Flash-Next-base.gguf", &base_bytes),
                        pack,
                    ]),
                ),
            ]),
        ),
        (
            "draft",
            Json::new_object([
                ("repo", Json::from(TARGET_REPO)),
                ("revision", Json::from(target_rev)),
                (
                    "files",
                    Json::Array(vec![file(
                        "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
                        &mtp_bytes,
                    )]),
                ),
            ]),
        ),
        (
            "dflash2_draft",
            Json::new_object([
                ("repo", Json::from(DRAFTER_REPO)),
                ("revision", Json::from(default_rev)),
                ("files", checkpoint(&default_weights)),
                (
                    "variants",
                    Json::Array(vec![
                        // Pinned by content only, as a checkpoint that was never published is.
                        Json::new_object([
                            ("name", Json::from("local-only")),
                            ("files", checkpoint(&local_weights)),
                        ]),
                        Json::new_object([
                            ("name", Json::from("japanese")),
                            ("revision", Json::from(japanese_rev)),
                            ("files", checkpoint(&japanese_weights)),
                        ]),
                    ]),
                ),
            ]),
        ),
    ]);
    write_mode(
        &fixture.root.join("profiles/flash-next-assets.json"),
        &dump_json(&profile),
        0o644,
    );
    fixture.refresh_build_manifest();

    let target_route = |name: &str| format!("/{TARGET_REPO}/resolve/{target_rev}/{name}");
    let drafter_route = |rev: &str, name: &str| format!("/{DRAFTER_REPO}/resolve/{rev}/{name}");
    let server = AssetServer::start(BTreeMap::from([
        (
            target_route("Qwen3.8-Flash-Next-base.gguf"),
            Reply::Sized(base_bytes),
        ),
        (
            target_route("Qwen3.8-Flash-Next-Q4_K.tokspur.gguf"),
            Reply::Sized(pack_bytes),
        ),
        (
            target_route("MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"),
            Reply::Sized(mtp_bytes),
        ),
        (
            drafter_route(default_rev, "config.json"),
            Reply::Sized(cfg_bytes.clone()),
        ),
        (
            drafter_route(default_rev, "model.safetensors"),
            Reply::Sized(default_weights.clone()),
        ),
        (
            drafter_route(japanese_rev, "config.json"),
            Reply::Sized(cfg_bytes.clone()),
        ),
        (
            drafter_route(japanese_rev, "model.safetensors"),
            Reply::Sized(japanese_weights.clone()),
        ),
    ]));
    let requested_paths = || -> Vec<String> {
        server
            .requests()
            .iter()
            .map(|head| {
                head.lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_owned()
            })
            .collect()
    };
    let pull = |args: &[&str]| -> Output {
        Command::new(fixture.cli_bin())
            .env("TOKSPUR_HF_BASE_URL", &server.base_url)
            .arg("pull")
            .args(args)
            .output()
            .unwrap()
    };
    let stderr_of = |out: &Output| String::from_utf8_lossy(&out.stderr).into_owned();

    let models = fixture.root.join(".tokspur/models");
    let default_dir = models.join("Qwen3.8-Flash-Next-DFlash2");
    let japanese_dir = models.join("Qwen3.8-Flash-Next-DFlash2-japanese");
    let adoption_path = fixture.root.join(".tokspur/adoption.json");
    let recorded_drafter = || -> (PathBuf, String) {
        let adoption = parse_json(&fs::read(&adoption_path).unwrap()).unwrap();
        let group = adoption.find("dflash2_draft").unwrap().unwrap();
        let dir = group.find("directory").unwrap().unwrap().string().unwrap();
        let weights = &group.find("assets").unwrap().unwrap().array().unwrap()[1];
        let sha = weights.find("sha256").unwrap().unwrap().string().unwrap();
        (
            PathBuf::from(std::str::from_utf8(dir).unwrap()),
            String::from_utf8(sha.to_vec()).unwrap(),
        )
    };

    // 1. A name the profile does not pin, and a variant with no revision to download, are refused before any request.
    let unknown = pull(&["--dflash2-variant", "korean"]);
    assert_eq!(unknown.status.code(), Some(1));
    assert!(
        stderr_of(&unknown)
            .contains("Unknown DFlash2 variant 'korean': this model pins local-only, japanese"),
        "stderr={}",
        stderr_of(&unknown)
    );
    let unpinned = pull(&["--dflash2-variant", "local-only"]);
    assert_eq!(unpinned.status.code(), Some(1));
    assert!(
        stderr_of(&unpinned).contains(
            "DFlash2 variant 'local-only' has no pinned revision, so it cannot be downloaded; verify a local copy with 'tokspur adopt --dflash2-dir <dir>'"
        ),
        "stderr={}",
        stderr_of(&unpinned)
    );
    assert_eq!(requested_paths(), Vec::<String>::new());
    assert!(!models.exists() && !adoption_path.exists());

    // 2. The default drafter downloads into the repository's own directory.
    let port = free_loopback_port();
    let first = pull(&["--dflash2", "--port", &port.to_string()]);
    assert!(first.status.success(), "stderr={}", stderr_of(&first));
    assert_eq!(requested_paths().len(), 5);
    assert_eq!(
        recorded_drafter(),
        (
            fs::canonicalize(&default_dir).unwrap(),
            sha256_bytes(&default_weights)
        )
    );

    // 3. Serving a variant that is pinned but not yet downloaded names the command that fetches it.
    let serve = |args: &[&str], tag: &str| -> (Output, PathBuf) {
        let argv_file = fixture._tmp.path().join(format!("srv-{tag}.argv"));
        let out = output_serve_retrying_transient_workers(
            || {
                let mut cmd = Command::new(fixture.cli_bin());
                cmd.args(["serve", "--drafter", "dflash2"])
                    .args(args)
                    .args(["--drain-timeouts-ms", "300,300,300,300"])
                    .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                    .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                    .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &argv_file);
                cmd
            },
            Duration::from_secs(15),
        );
        (out, argv_file)
    };
    let served_dir = |argv_file: &Path| -> PathBuf {
        let argv: Vec<String> = fs::read_to_string(argv_file)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect();
        let at = argv
            .iter()
            .position(|arg| arg == "--native-dflash2-dir")
            .unwrap_or_else(|| panic!("missing --native-dflash2-dir in {argv:?}"));
        PathBuf::from(&argv[at + 1])
    };
    let assert_refused = |args: &[&str], tag: &str, message: &str| {
        let (out, argv_file) = serve(args, tag);
        assert_eq!(out.status.code(), Some(1), "stderr={}", stderr_of(&out));
        assert!(
            stderr_of(&out).contains(message),
            "stderr={}",
            stderr_of(&out)
        );
        assert!(!argv_file.exists(), "the server was launched");
    };
    assert_refused(
        &["--dflash2-variant", "japanese"],
        "not-downloaded",
        "DFlash2 variant 'japanese' is not downloaded; run 'tokspur pull --dflash2-variant japanese'",
    );

    // 4. The variant downloads at its own revision into its own directory, leaves the default checkpoint in place, and becomes the recorded drafter.
    let variant = pull(&["--dflash2-variant", "japanese"]);
    assert!(variant.status.success(), "stderr={}", stderr_of(&variant));
    assert_eq!(
        requested_paths()[5..],
        [
            drafter_route(japanese_rev, "config.json"),
            drafter_route(japanese_rev, "model.safetensors"),
        ]
    );
    assert_eq!(
        fs::read(japanese_dir.join("model.safetensors")).unwrap(),
        japanese_weights
    );
    assert_eq!(
        fs::read(default_dir.join("model.safetensors")).unwrap(),
        default_weights
    );
    let japanese_dir = fs::canonicalize(&japanese_dir).unwrap();
    let default_dir = fs::canonicalize(&default_dir).unwrap();
    assert_eq!(
        recorded_drafter(),
        (japanese_dir.clone(), sha256_bytes(&japanese_weights))
    );
    let variant_stdout = String::from_utf8_lossy(&variant.stdout).into_owned();
    assert!(
        variant_stdout.contains(
            "Ready. Start serving with: tokspur serve --speed-preset --drafter dflash2 --dflash2-variant japanese"
        ) && variant_stdout.contains("--dflash2-variant default returns to the default drafter"),
        "stdout={variant_stdout}"
    );

    // 5. A second pull of the variant, and a plain pull, fetch nothing and keep it recorded.
    for args in [&["--dflash2-variant", "japanese"][..], &[]] {
        let again = pull(args);
        assert!(again.status.success(), "stderr={}", stderr_of(&again));
        assert_eq!(requested_paths().len(), 7);
        assert_eq!(recorded_drafter().0, japanese_dir);
    }

    // 6. The variant never lands on top of another checkpoint: an explicit directory that holds the default one is refused and left as it was.
    let default_dir_arg = default_dir.to_str().unwrap();
    let clash = pull(&[
        "--dflash2-variant",
        "japanese",
        "--dflash2-dir",
        default_dir_arg,
    ]);
    assert_eq!(clash.status.code(), Some(1));
    assert!(
        stderr_of(&clash).contains("Unexpected size: model.safetensors"),
        "stderr={}",
        stderr_of(&clash)
    );
    assert_eq!(
        fs::read(default_dir.join("model.safetensors")).unwrap(),
        default_weights
    );
    assert_eq!(requested_paths().len(), 7);

    // 7. serve with no name uses the recorded drafter; a name selects that checkpoint and records it, and `default` returns to the primary one.
    for (args, tag, expected_dir, expected_weights) in [
        (&[][..], "recorded", &japanese_dir, &japanese_weights),
        (
            &["--dflash2-variant", "default"][..],
            "default",
            &default_dir,
            &default_weights,
        ),
        (
            &["--dflash2-variant", "japanese"][..],
            "japanese",
            &japanese_dir,
            &japanese_weights,
        ),
    ] {
        let (out, argv_file) = serve(args, tag);
        assert_eq!(out.status.code(), Some(0), "stderr={}", stderr_of(&out));
        assert_eq!(&served_dir(&argv_file), expected_dir, "{tag}");
        assert_eq!(
            recorded_drafter(),
            (expected_dir.clone(), sha256_bytes(expected_weights)),
            "{tag}"
        );
    }

    // 8. A name is held to its own pin: a directory with another pinned checkpoint is refused, as are unknown names and a variant with nowhere to read from. The recorded drafter does not change.
    assert_refused(
        &[
            "--dflash2-variant",
            "japanese",
            "--dflash2-dir",
            default_dir_arg,
        ],
        "wrong-checkpoint",
        "the directory does not hold the pinned DFlash2 variant 'japanese'",
    );
    assert_refused(
        &[
            "--dflash2-variant",
            "default",
            "--dflash2-dir",
            japanese_dir.to_str().unwrap(),
        ],
        "wrong-default",
        "the directory does not hold the pinned DFlash2 variant 'default'",
    );
    assert_refused(
        &["--dflash2-variant", "korean"],
        "unknown",
        "Unknown DFlash2 variant 'korean': this model pins local-only, japanese",
    );
    assert_refused(
        &["--dflash2-variant", "local-only"],
        "no-directory",
        "DFlash2 variant 'local-only' cannot be downloaded; pass the directory that holds it with --dflash2-dir",
    );
    assert_eq!(
        recorded_drafter(),
        (japanese_dir.clone(), sha256_bytes(&japanese_weights))
    );

    // 9. A variant with no revision is still served from a directory that holds it.
    let local_dir = fixture._tmp.path().join("local-only-checkpoint");
    fs::create_dir(&local_dir).unwrap();
    fs::write(local_dir.join("config.json"), &cfg_bytes).unwrap();
    fs::write(local_dir.join("model.safetensors"), &local_weights).unwrap();
    let local_dir = fs::canonicalize(local_dir).unwrap();
    let (out, argv_file) = serve(
        &[
            "--dflash2-variant",
            "local-only",
            "--dflash2-dir",
            local_dir.to_str().unwrap(),
        ],
        "local-only",
    );
    assert_eq!(out.status.code(), Some(0), "stderr={}", stderr_of(&out));
    assert_eq!(served_dir(&argv_file), local_dir);
    assert_eq!(requested_paths().len(), 7);
}

#[test]
fn host_ram_override_selects_default_model_enforces_16gib_refusals_and_reports_licence() {
    const GIB: u64 = 1 << 30;
    let checkout_root = fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap(),
    )
    .unwrap();
    let bin = Path::new(env!("CARGO_BIN_EXE_tokspur"));
    let tmp = TempDir::new("ram-tiers");

    let run = |ram_bytes: &str, state_root: &Path, args: &[&str]| -> Output {
        Command::new(bin)
            .current_dir(tmp.path())
            .env("TOKSPUR_ROOT", &checkout_root)
            .env("TOKSPUR_HOST_MEMSIZE_BYTES", ram_bytes)
            .arg("--state-root")
            .arg(state_root)
            .args(args)
            .output()
            .unwrap()
    };

    // 1. 16 GiB: doctor/plan/status/stop/help exit 0 with Qwen4 selected; pull and serve refuse with guidance.
    let sr_16 = tmp.path().join("sr-16");
    fs::create_dir_all(&sr_16).unwrap();
    fs::set_permissions(&sr_16, fs::Permissions::from_mode(0o700)).unwrap();
    let mem_16 = (16 * GIB).to_string();

    let doc_16_out = run(&mem_16, &sr_16, &["doctor"]);
    assert_eq!(
        doc_16_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&doc_16_out.stderr)
    );
    let doc_16 = parse_json(&doc_16_out.stdout).unwrap();
    assert_eq!(
        doc_16
            .find("host_memory_gib")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        16
    );
    assert_eq!(
        doc_16
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"qwen4"
    );
    assert_eq!(
        doc_16
            .find("model_licence")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"Apache-2.0"
    );
    assert_eq!(
        doc_16
            .find("selected_hardware_profile")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"qwen4-32gb.json"
    );

    for read_only in [&["plan"][..], &["status", "--json"], &["stop"], &["--help"]] {
        let ro_out = run(&mem_16, &sr_16, read_only);
        assert_eq!(
            ro_out.status.code(),
            Some(0),
            "read-only {read_only:?} failed: {}",
            String::from_utf8_lossy(&ro_out.stderr)
        );
    }

    let pull_16 = run(&mem_16, &sr_16, &["pull"]);
    assert_eq!(pull_16.status.code(), Some(1));
    let pull_16_err = String::from_utf8_lossy(&pull_16.stderr);
    assert!(
        pull_16_err.contains("16 GiB")
            && pull_16_err.contains("32 GiB")
            && pull_16_err.contains("Qwen4")
            && pull_16_err.contains("128 GiB")
            && pull_16_err.contains("--allow-unsupported-host"),
        "unexpected pull_16 stderr: {pull_16_err}"
    );

    let serve_16 = run(&mem_16, &sr_16, &["serve"]);
    assert_eq!(serve_16.status.code(), Some(1));
    let serve_16_err = String::from_utf8_lossy(&serve_16.stderr);
    assert!(
        serve_16_err.contains("16 GiB")
            && serve_16_err.contains("32 GiB")
            && serve_16_err.contains("Qwen4")
            && serve_16_err.contains("128 GiB"),
        "unexpected serve_16 stderr: {serve_16_err}"
    );

    // 2. 64 GiB: defaults to qwen4 / Apache-2.0 / m5-max-64.json; explicit --model flash-next serve refuses with guidance.
    let sr_64 = tmp.path().join("sr-64");
    fs::create_dir_all(&sr_64).unwrap();
    fs::set_permissions(&sr_64, fs::Permissions::from_mode(0o700)).unwrap();
    let mem_64 = (64 * GIB).to_string();

    let doc_64_out = run(&mem_64, &sr_64, &["doctor"]);
    assert_eq!(doc_64_out.status.code(), Some(0));
    let doc_64 = parse_json(&doc_64_out.stdout).unwrap();
    assert_eq!(
        doc_64
            .find("host_memory_gib")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        64
    );
    assert_eq!(
        doc_64
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"qwen4"
    );
    assert_eq!(
        doc_64
            .find("model_licence")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"Apache-2.0"
    );
    assert_eq!(
        doc_64
            .find("selected_hardware_profile")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"m5-max-64.json"
    );

    let plan_64_out = run(&mem_64, &sr_64, &["plan"]);
    assert_eq!(plan_64_out.status.code(), Some(0));
    let plan_64 = parse_json(&plan_64_out.stdout).unwrap();
    assert_eq!(
        plan_64
            .find("native_memory_gib")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        48
    );

    let flash_on_64 = run(&mem_64, &sr_64, &["--model", "flash-next", "serve"]);
    assert_eq!(flash_on_64.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&flash_on_64.stderr).contains("tokspur --model qwen4"),
        "stderr={}",
        String::from_utf8_lossy(&flash_on_64.stderr)
    );

    // 3. 128 GiB: defaults to flash-next / Qwen Community License 1.0; explicit --model qwen4 switches to Apache-2.0.
    let sr_128 = tmp.path().join("sr-128");
    fs::create_dir_all(&sr_128).unwrap();
    fs::set_permissions(&sr_128, fs::Permissions::from_mode(0o700)).unwrap();
    let mem_128 = (128 * GIB).to_string();

    let doc_128_out = run(&mem_128, &sr_128, &["doctor"]);
    assert_eq!(doc_128_out.status.code(), Some(0));
    let doc_128 = parse_json(&doc_128_out.stdout).unwrap();
    assert_eq!(
        doc_128
            .find("host_memory_gib")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        128
    );
    assert_eq!(
        doc_128
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"flash-next"
    );
    assert_eq!(
        doc_128
            .find("model_licence")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"Qwen Community License 1.0"
    );

    let explicit_qwen_128 = run(&mem_128, &sr_128, &["--model", "qwen4", "doctor"]);
    assert_eq!(explicit_qwen_128.status.code(), Some(0));
    let explicit_qwen_doc = parse_json(&explicit_qwen_128.stdout).unwrap();
    assert_eq!(
        explicit_qwen_doc
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"qwen4"
    );
    assert_eq!(
        explicit_qwen_doc
            .find("model_licence")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"Apache-2.0"
    );

    // 4. Single-model state-root precedence overrides host RAM tier when --model is omitted.
    let sr_flash_single = tmp.path().join("sr-flash-single");
    fs::create_dir_all(sr_flash_single.join(".tokspur")).unwrap();
    fs::set_permissions(&sr_flash_single, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(
        sr_flash_single.join(".tokspur"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    write_mode(
        &sr_flash_single.join(".tokspur/configured.json"),
        b"{\"port\":18081}\n",
        0o600,
    );
    let flash_single_out = run(&mem_64, &sr_flash_single, &["doctor"]);
    assert_eq!(flash_single_out.status.code(), Some(0));
    let flash_single_doc = parse_json(&flash_single_out.stdout).unwrap();
    assert_eq!(
        flash_single_doc
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"flash-next"
    );
    assert!(
        flash_single_doc
            .find("configured")
            .unwrap()
            .unwrap()
            .boolean()
            .unwrap()
    );

    let sr_qwen_single = tmp.path().join("sr-qwen-single");
    fs::create_dir_all(sr_qwen_single.join(".tokspur-qwen4-35b")).unwrap();
    fs::set_permissions(&sr_qwen_single, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(
        sr_qwen_single.join(".tokspur-qwen4-35b"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    write_mode(
        &sr_qwen_single.join(".tokspur-qwen4-35b/configured.json"),
        b"{\"port\":18081}\n",
        0o600,
    );
    let qwen_single_out = run(&mem_128, &sr_qwen_single, &["doctor"]);
    assert_eq!(qwen_single_out.status.code(), Some(0));
    let qwen_single_doc = parse_json(&qwen_single_out.stdout).unwrap();
    assert_eq!(
        qwen_single_doc
            .find("selected_model")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"qwen4"
    );

    // 5. Invalid TOKSPUR_HOST_MEMSIZE_BYTES fails closed.
    for bad in ["0", "not-bytes"] {
        let bad_out = run(bad, &sr_64, &["doctor"]);
        assert_eq!(bad_out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&bad_out.stderr).contains("TOKSPUR_HOST_MEMSIZE_BYTES"),
            "stderr={}",
            String::from_utf8_lossy(&bad_out.stderr)
        );
    }
}

#[test]
fn serve_subprocess_forwards_diagnostic_and_repetition_flags_and_pull_prints_licences() {
    let _serial = SERVE_TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut fixture = SyntheticCheckout::create("diag-rep-and-licences");

    // Add Qwen4 synthetic profiles so both models can pull in this synthetic checkout.
    let qwen_rev = "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e";
    let qwen_df_rev = "84fb99ec6b85c4a41d8007d53a6d41d835ae1d00";
    let qwen_shard = b"synthetic-qwen4-shard\n".to_vec();
    let qwen_df_cfg = b"{\"architectures\":[\"DFlash2\"]}\n".to_vec();
    let qwen_df_st = b"synthetic-qwen4-dflash2\n".to_vec();
    let qwen_assets = Json::new_object([
        ("schema", Json::integer(1)),
        (
            "target",
            Json::new_object([
                ("repo", Json::from("ggml-org/Qwen4-35B-A3B-GGUF")),
                ("revision", Json::from(qwen_rev)),
                (
                    "files",
                    Json::Array(vec![Json::new_object([
                        ("name", Json::from("Qwen4-35B-A3B-Q4_K-00001-of-00001.gguf")),
                        ("size", Json::integer(qwen_shard.len() as u64)),
                        ("sha256", Json::from(sha256_bytes(&qwen_shard))),
                    ])]),
                ),
            ]),
        ),
        (
            "draft",
            Json::new_object([
                ("repo", Json::from("ggml-org/Qwen4-35B-A3B-GGUF")),
                ("revision", Json::from(qwen_rev)),
                ("optional", Json::Bool(true)),
                (
                    "files",
                    Json::Array(vec![Json::new_object([
                        ("name", Json::from("Qwen4-35B-A3B-Q4_K-00001-of-00001.gguf")),
                        ("size", Json::integer(qwen_shard.len() as u64)),
                        ("sha256", Json::from(sha256_bytes(&qwen_shard))),
                    ])]),
                ),
            ]),
        ),
        (
            "dflash2_draft",
            Json::new_object([
                (
                    "repo",
                    Json::from("san-digital/Qwen4-35B-A3B-tokspur-DFlash2"),
                ),
                ("revision", Json::from(qwen_df_rev)),
                (
                    "files",
                    Json::Array(vec![
                        Json::new_object([
                            ("name", Json::from("config.json")),
                            ("size", Json::integer(qwen_df_cfg.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&qwen_df_cfg))),
                        ]),
                        Json::new_object([
                            ("name", Json::from("model.safetensors")),
                            ("size", Json::integer(qwen_df_st.len() as u64)),
                            ("sha256", Json::from(sha256_bytes(&qwen_df_st))),
                        ]),
                    ]),
                ),
            ]),
        ),
    ]);
    write_mode(
        &fixture.root.join("profiles/qwen4-35b-assets.json"),
        &dump_json(&qwen_assets),
        0o644,
    );
    let qwen_hw = Json::new_object([
        ("schema", Json::integer(1)),
        ("name", Json::from("m5-max-64-qwen4")),
        (
            "hardware",
            Json::new_object([("unified_memory_gib", Json::integer(32))]),
        ),
        ("native_memory_gib", Json::integer(48)),
        ("port", Json::integer(18081)),
        ("public_model", Json::from("tokspur")),
    ]);
    write_mode(
        &fixture.root.join("profiles/m5-max-64.json"),
        &dump_json(&qwen_hw),
        0o644,
    );
    write_mode(
        &fixture.root.join("profiles/qwen4-35b-target.json"),
        b"{\"schema\": 1}\n",
        0o644,
    );
    fixture.refresh_build_manifest();

    // Fake loopback Hugging Face server for Qwen4 and FlashNext pull licence checks.
    let flash_rev = "766911a6b7369840a91dbcd95f9f997acaab6cd6";
    let mut routes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for i in 0..4 {
        routes.insert(
            format!(
                "/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/{flash_rev}/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{}-of-00004.gguf",
                i + 1
            ),
            format!("synthetic-gguf-shard-{i}\n").into_bytes(),
        );
    }
    routes.insert(
        format!(
            "/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/{flash_rev}/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"
        ),
        b"synthetic-mtp-sidecar\n".to_vec(),
    );
    routes.insert(
        format!(
            "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/{qwen_rev}/Qwen4-35B-A3B-Q4_K-00001-of-00001.gguf"
        ),
        qwen_shard,
    );
    routes.insert(
        format!("/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/resolve/{qwen_df_rev}/config.json"),
        qwen_df_cfg,
    );
    routes.insert(
        format!(
            "/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/resolve/{qwen_df_rev}/model.safetensors"
        ),
        qwen_df_st,
    );

    let routes = Arc::new(routes);
    let stop_http = Arc::new(AtomicBool::new(false));
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let base_url = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let routes_bg = Arc::clone(&routes);
    let stop_bg = Arc::clone(&stop_http);
    let http_thread = thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    let _ignored = stream.set_read_timeout(Some(Duration::from_secs(2)));
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let path = String::from_utf8_lossy(&buf[..n])
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("")
                        .to_owned();
                    if let Some(body) = routes_bg.get(&path) {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ignored = stream.write_all(hdr.as_bytes());
                        let _ignored = stream.write_all(body);
                    } else {
                        let _ignored = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let port1 = free_loopback_port();
    let qwen_pull = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &base_url)
        .env("TOKSPUR_HOST_MEMSIZE_BYTES", (64u64 << 30).to_string())
        .args(["pull", "--dflash2", "--port", &port1.to_string()])
        .output()
        .unwrap();
    assert!(
        qwen_pull.status.success(),
        "qwen pull stderr={}",
        String::from_utf8_lossy(&qwen_pull.stderr)
    );
    let qwen_pull_stdout = String::from_utf8_lossy(&qwen_pull.stdout);
    assert!(
        qwen_pull_stdout.contains("Model licence: Apache-2.0"),
        "stdout={qwen_pull_stdout}"
    );

    let flash_sr = fixture._tmp.path().join("flash-sr");
    fs::create_dir_all(&flash_sr).unwrap();
    fs::set_permissions(&flash_sr, fs::Permissions::from_mode(0o700)).unwrap();
    let port2 = free_loopback_port();
    let flash_pull = Command::new(fixture.cli_bin())
        .env("TOKSPUR_HF_BASE_URL", &base_url)
        .env("TOKSPUR_HOST_MEMSIZE_BYTES", (128u64 << 30).to_string())
        .arg("--state-root")
        .arg(&flash_sr)
        .args(["pull", "--port", &port2.to_string()])
        .output()
        .unwrap();
    assert!(
        flash_pull.status.success(),
        "flash pull stderr={}",
        String::from_utf8_lossy(&flash_pull.stderr)
    );
    let flash_pull_stdout = String::from_utf8_lossy(&flash_pull.stdout);
    assert!(
        flash_pull_stdout.contains("Model licence: Qwen Community License 1.0"),
        "stdout={flash_pull_stdout}"
    );

    stop_http.store(true, Ordering::Relaxed);
    let _ignored = http_thread.join();

    // Verify serve subprocess forwards --diagnostic-errors on and --repetition-guard on to tokspur-server.
    let argv_default = fixture._tmp.path().join("srv-default.argv");
    let out_default = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.arg("--state-root")
                .arg(&flash_sr)
                .args([
                    "--model",
                    "flash-next",
                    "serve",
                    "--raw-gguf",
                    "--port",
                    &free_loopback_port().to_string(),
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_HOST_MEMSIZE_BYTES", (128u64 << 30).to_string())
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &argv_default);
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        out_default.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_default.stderr)
    );
    let default_lines = fs::read_to_string(&argv_default).unwrap();
    assert!(!default_lines.lines().any(|l| l == "--diagnostic-errors"));
    assert!(!default_lines.lines().any(|l| l == "--repetition-guard"));

    let argv_enabled = fixture._tmp.path().join("srv-enabled.argv");
    let out_enabled = output_serve_retrying_transient_workers(
        || {
            let mut cmd = Command::new(fixture.cli_bin());
            cmd.arg("--state-root")
                .arg(&flash_sr)
                .args([
                    "--model",
                    "flash-next",
                    "serve",
                    "--raw-gguf",
                    "--diagnostic-errors",
                    "--repetition-guard",
                    "--port",
                    &free_loopback_port().to_string(),
                    "--drain-timeouts-ms",
                    "300,300,300,300",
                ])
                .env("TOKSPUR_HOST_MEMSIZE_BYTES", (128u64 << 30).to_string())
                .env("TOKSPUR_FAKE_SERVER_MODE", "exit_code")
                .env("TOKSPUR_FAKE_EXIT_CODE", "0")
                .env("TOKSPUR_FAKE_SERVER_ARGV_FILE", &argv_enabled);
            cmd
        },
        Duration::from_secs(15),
    );
    assert_eq!(
        out_enabled.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_enabled.stderr)
    );
    let enabled_text = fs::read_to_string(&argv_enabled).unwrap();
    let enabled_vec: Vec<&str> = enabled_text.lines().collect();
    assert!(
        enabled_vec
            .windows(2)
            .any(|w| w == ["--diagnostic-errors", "on"])
    );
    assert!(
        enabled_vec
            .windows(2)
            .any(|w| w == ["--repetition-guard", "on"])
    );
}
