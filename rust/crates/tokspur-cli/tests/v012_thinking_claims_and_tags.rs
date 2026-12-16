//! Integration and unit tests for v0.12 CLI wiring (`tokspur mcp`, `--export-docx`,
//! `--docx-track-changes`, `--thinking-schedule`), KV-cache-preserving turn-adaptive
//! thinking (`#146`), universal-scope claim guards (`#146`), and residual control/wrapper
//! tag hygiene (`#147`).

#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::let_underscore_must_use
)]

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command as ProcessCommand;
use std::sync::{Arc, Mutex};
use std::thread;

use tokspur_cli::error::CliError;
use tokspur_cli::layout::RuntimeLayout;
use tokspur_cli::review::deflate::deflate_raw_fixed;
use tokspur_cli::review::ingest::crc32_ieee;
use tokspur_cli::review::ledger::{
    ReviewLanguage, check_claim, check_claim_with_guards, clause_evidence, render_note,
};
use tokspur_cli::review::rubric::RubricGuards;
use tokspur_cli::review::session::{
    ClauseInput, SessionState, ThinkingSchedule, validate_stock_note,
    validate_stock_note_with_context,
};
use tokspur_cli::{Command, HelpTopic, execute, parse_args};
use tokspur_json::{Json, parse_json};

enum MockReply {
    SseToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    BufferedToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    SseProse {
        content: String,
    },
}

struct MockServer {
    port: u16,
    requests: Arc<Mutex<Vec<Json>>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockServer {
    fn start(script: Vec<MockReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let queue = Arc::new(Mutex::new(VecDeque::from(script)));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let req_clone = Arc::clone(&requests);
        let q_clone = Arc::clone(&queue);

        let handle = thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    break;
                };
                let next_reply = {
                    let mut guard = q_clone.lock().unwrap();
                    guard.pop_front()
                };
                let Some(reply) = next_reply else {
                    break;
                };

                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();
                if let Ok(parsed) = parse_json(&body) {
                    req_clone.lock().unwrap().push(parsed);
                }

                match reply {
                    MockReply::SseToolCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        let tc = Json::Object(vec![
                            (b"index".to_vec(), Json::integer(0)),
                            (b"id".to_vec(), Json::from(call_id.as_str())),
                            (b"type".to_vec(), Json::from("function")),
                            (
                                b"function".to_vec(),
                                Json::Object(vec![
                                    (b"name".to_vec(), Json::from(name.as_str())),
                                    (b"arguments".to_vec(), Json::from(arguments.as_str())),
                                ]),
                            ),
                        ]);
                        let f1 = Json::Object(vec![(
                            b"choices".to_vec(),
                            Json::Array(vec![Json::Object(vec![
                                (b"index".to_vec(), Json::integer(0)),
                                (
                                    b"delta".to_vec(),
                                    Json::Object(vec![
                                        (b"role".to_vec(), Json::from("assistant")),
                                        (
                                            b"reasoning_content".to_vec(),
                                            Json::from("checking clause"),
                                        ),
                                        (b"tool_calls".to_vec(), Json::Array(vec![tc])),
                                    ]),
                                ),
                                (b"finish_reason".to_vec(), Json::Null),
                            ])]),
                        )]);
                        let f2 = Json::Object(vec![
                            (
                                b"choices".to_vec(),
                                Json::Array(vec![Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(0)),
                                    (b"delta".to_vec(), Json::Object(Vec::new())),
                                    (b"finish_reason".to_vec(), Json::from("tool_calls")),
                                ])]),
                            ),
                            (
                                b"usage".to_vec(),
                                Json::Object(vec![
                                    (b"prompt_tokens".to_vec(), Json::integer(200)),
                                    (
                                        b"prompt_tokens_details".to_vec(),
                                        Json::new_object([("cached_tokens", Json::integer(200))]),
                                    ),
                                    (b"completion_tokens".to_vec(), Json::integer(60)),
                                    (b"total_tokens".to_vec(), Json::integer(260)),
                                ]),
                            ),
                        ]);
                        let s1 = String::from_utf8(f1.dump().unwrap()).unwrap();
                        let s2 = String::from_utf8(f2.dump().unwrap()).unwrap();
                        let payload = format!("data: {s1}\n\ndata: {s2}\n\ndata: [DONE]\n\n");
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                    MockReply::BufferedToolCall {
                        call_id,
                        name,
                        arguments,
                    } => {
                        let tc = Json::Object(vec![
                            (b"id".to_vec(), Json::from(call_id.as_str())),
                            (b"type".to_vec(), Json::from("function")),
                            (
                                b"function".to_vec(),
                                Json::Object(vec![
                                    (b"name".to_vec(), Json::from(name.as_str())),
                                    (b"arguments".to_vec(), Json::from(arguments.as_str())),
                                ]),
                            ),
                        ]);
                        let resp = Json::Object(vec![
                            (
                                b"choices".to_vec(),
                                Json::Array(vec![Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(0)),
                                    (
                                        b"message".to_vec(),
                                        Json::Object(vec![
                                            (b"role".to_vec(), Json::from("assistant")),
                                            (b"content".to_vec(), Json::Null),
                                            (b"tool_calls".to_vec(), Json::Array(vec![tc])),
                                        ]),
                                    ),
                                    (b"finish_reason".to_vec(), Json::from("tool_calls")),
                                ])]),
                            ),
                            (
                                b"usage".to_vec(),
                                Json::Object(vec![
                                    (b"prompt_tokens".to_vec(), Json::integer(120)),
                                    (b"completion_tokens".to_vec(), Json::integer(20)),
                                    (b"total_tokens".to_vec(), Json::integer(140)),
                                ]),
                            ),
                        ]);
                        let payload = String::from_utf8(resp.dump().unwrap()).unwrap();
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                    MockReply::SseProse { content } => {
                        let f1 = Json::Object(vec![(
                            b"choices".to_vec(),
                            Json::Array(vec![Json::Object(vec![
                                (b"index".to_vec(), Json::integer(0)),
                                (
                                    b"delta".to_vec(),
                                    Json::Object(vec![
                                        (b"role".to_vec(), Json::from("assistant")),
                                        (b"content".to_vec(), Json::from(content.as_str())),
                                    ]),
                                ),
                                (b"finish_reason".to_vec(), Json::Null),
                            ])]),
                        )]);
                        let f2 = Json::Object(vec![
                            (
                                b"choices".to_vec(),
                                Json::Array(vec![Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(0)),
                                    (b"delta".to_vec(), Json::Object(Vec::new())),
                                    (b"finish_reason".to_vec(), Json::from("stop")),
                                ])]),
                            ),
                            (
                                b"usage".to_vec(),
                                Json::Object(vec![
                                    (b"prompt_tokens".to_vec(), Json::integer(200)),
                                    (b"completion_tokens".to_vec(), Json::integer(40)),
                                    (b"total_tokens".to_vec(), Json::integer(240)),
                                ]),
                            ),
                        ]);
                        let s1 = String::from_utf8(f1.dump().unwrap()).unwrap();
                        let s2 = String::from_utf8(f2.dump().unwrap()).unwrap();
                        let payload = format!("data: {s1}\n\ndata: {s2}\n\ndata: [DONE]\n\n");
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                            payload.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                }
            }
        });

        Self {
            port,
            requests,
            handle: Some(handle),
        }
    }

    fn finish(mut self) -> Vec<Json> {
        let _ = std::net::TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.requests.lock().unwrap().clone()
    }
}

fn repo_root() -> PathBuf {
    fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap(),
    )
    .unwrap()
}

fn tokspur_cmd() -> ProcessCommand {
    let mut cmd = ProcessCommand::new(env!("CARGO_BIN_EXE_tokspur"));
    cmd.env("TOKSPUR_ROOT", repo_root());
    cmd
}

fn clean_temp_dir(label: &str) -> PathBuf {
    let base = fs::canonicalize(std::env::temp_dir()).unwrap();
    let unique = format!(
        "tokspur-v012-test-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = base.join(unique);
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn write_key_and_state(root: &Path) -> PathBuf {
    let state_root = root.join("state-root");
    let state_dir = state_root.join(".tokspur/state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::set_permissions(
        state_root.join(".tokspur"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let key_path = state_dir.join("api-key");
    fs::write(
        &key_path,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n",
    )
    .unwrap();
    fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
    state_root
}

fn make_test_docx(document_xml: &str) -> Vec<u8> {
    let entry_name = b"word/document.xml";
    let raw = document_xml.as_bytes();
    let crc = crc32_ieee(raw);
    let deflated = deflate_raw_fixed(raw);
    let flags: u16 = 0x0008;

    let mut buf = Vec::new();
    buf.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(entry_name);
    buf.extend_from_slice(&deflated);
    buf.extend_from_slice(&[0x50, 0x4b, 0x07, 0x08]);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&(deflated.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());

    let cd_offset = buf.len() as u32;
    buf.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&(deflated.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(entry_name);
    let cd_size = (buf.len() as u32) - cd_offset;

    buf.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&cd_size.to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf
}

fn json_str(v: &Json) -> &str {
    std::str::from_utf8(v.string().unwrap()).unwrap()
}

#[test]
fn cli_wiring_mcp_docx_and_thinking_schedule_parse_help_and_redact_debug() {
    // General help and subcommand help entries.
    let mut general_buf = Vec::new();
    execute(parse_args(["--help"]).unwrap(), &mut general_buf).unwrap();
    let general_help = String::from_utf8(general_buf).unwrap();
    assert!(general_help.contains("  mcp "));

    let mcp_help_args = parse_args(["mcp", "--help"]).unwrap();
    assert_eq!(mcp_help_args.command, Command::PrintHelp(HelpTopic::Mcp));
    let mut mcp_help_buf = Vec::new();
    execute(mcp_help_args, &mut mcp_help_buf).unwrap();
    let mcp_help = String::from_utf8(mcp_help_buf).unwrap();
    assert!(mcp_help.contains("--port <port>"));
    assert!(mcp_help.contains("--api-key-file <path>"));

    let mut review_help_buf = Vec::new();
    execute(parse_args(["review", "-h"]).unwrap(), &mut review_help_buf).unwrap();
    let review_help = String::from_utf8(review_help_buf).unwrap();
    assert!(review_help.contains("--export-docx <file>"));
    assert!(review_help.contains("--docx-track-changes"));
    assert!(review_help.contains("--thinking-schedule <mode>"));

    // MCP option parsing, inline values, redacting Debug, and unknown/invalid flag rejection.
    let parsed_mcp = parse_args([
        "--state-root=/private/state",
        "mcp",
        "--port=19123",
        "--api-key-file=/private/secret/mcp-token",
    ])
    .unwrap();
    let mcp_debug = format!("{parsed_mcp:?}");
    assert!(!mcp_debug.contains("/private/state"));
    assert!(!mcp_debug.contains("/private/secret/mcp-token"));
    assert!(mcp_debug.contains("[redacted]"));
    assert!(mcp_debug.contains("19123"));
    let Command::Mcp(ref mcp_opts) = parsed_mcp.command else {
        panic!("expected Command::Mcp");
    };
    assert_eq!(mcp_opts.port, Some(19123));
    assert_eq!(
        mcp_opts.api_key_file.as_deref(),
        Some(Path::new("/private/secret/mcp-token"))
    );

    assert!(matches!(
        parse_args(["mcp", "--port", "80"]),
        Err(CliError::Usage(_))
    ));
    assert!(matches!(
        parse_args(["mcp", "--bogus"]),
        Err(CliError::Usage(_))
    ));

    // Direct run_mcp_stdio wiring and symlink rejection check on api_key_file.
    let work = clean_temp_dir("mcp-wiring");
    let key_file = work.join("token.txt");
    fs::write(&key_file, "secret\n").unwrap();
    let layout =
        RuntimeLayout::for_model(Some(&work), tokspur_cli::layout::ModelProfile::FlashNext);
    if let Ok(rt_layout) = layout {
        let mut input = Cursor::new(Vec::<u8>::new());
        let mut out = Vec::new();
        let rc = tokspur_cli::mcp::run_mcp_stdio(
            mcp_opts,
            Some(&work),
            &rt_layout,
            &mut input,
            &mut out,
        )
        .unwrap();
        assert_eq!(rc, 0);
    }
    let sym_key = work.join("sym-token.txt");
    symlink(&key_file, &sym_key).unwrap();
    let sym_mcp = tokspur_cmd()
        .args([
            "--state-root",
            work.to_str().unwrap(),
            "mcp",
            "--api-key-file",
            sym_key.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!sym_mcp.status.success());
    assert!(String::from_utf8_lossy(&sym_mcp.stderr).contains("symlink"));

    // Review options parsing, redacting Debug, and early flag refusals.
    let parsed_review = parse_args([
        "review",
        "--session",
        "/private/review-session",
        "--document",
        "/private/contracts/msa.docx",
        "--export-docx",
        "/private/contracts/msa-reviewed.docx",
        "--docx-track-changes",
        "--thinking-schedule",
        "adaptive",
    ])
    .unwrap();
    let review_debug = format!("{parsed_review:?}");
    for secret in [
        "/private/review-session",
        "/private/contracts/msa.docx",
        "/private/contracts/msa-reviewed.docx",
    ] {
        assert!(
            !review_debug.contains(secret),
            "leaked path in Debug: {review_debug}"
        );
    }
    assert!(review_debug.contains("docx_track_changes: true"));
    assert!(review_debug.contains("Adaptive"));

    let Command::Review(ref rev_opts) = parsed_review.command else {
        panic!("expected Command::Review");
    };
    assert_eq!(rev_opts.thinking_schedule, Some(ThinkingSchedule::Adaptive));
    assert!(rev_opts.docx_track_changes);
    assert_eq!(
        rev_opts.export_docx_path.as_deref(),
        Some(Path::new("/private/contracts/msa-reviewed.docx"))
    );

    let Command::Review(fixed_opts) = parse_args([
        "review",
        "--session",
        "/tmp/s",
        "--document",
        "/tmp/in.docx",
        "--thinking-schedule=fixed",
    ])
    .unwrap()
    .command
    else {
        panic!("expected Command::Review");
    };
    assert_eq!(fixed_opts.thinking_schedule, Some(ThinkingSchedule::Fixed));

    // Reject invalid combinations early with CliError::Usage.
    for bad_args in [
        vec![
            "review",
            "--session",
            "/tmp/s",
            "--document",
            "/tmp/in.docx",
            "--docx-track-changes",
        ],
        vec![
            "review",
            "--session",
            "/tmp/s",
            "--clauses",
            "/tmp/clauses.json",
            "--export-docx",
            "/tmp/out.docx",
        ],
        vec![
            "review",
            "--session",
            "/tmp/s",
            "--document",
            "/tmp/in.md",
            "--export-docx",
            "/tmp/out.docx",
        ],
        vec![
            "review",
            "--session",
            "/tmp/s",
            "--document",
            "/tmp/in.pdf",
            "--export-docx",
            "/tmp/out.docx",
        ],
        vec![
            "review",
            "--session",
            "/tmp/s",
            "--document",
            "/tmp/in.docx",
            "--thinking-schedule",
            "turbo",
        ],
    ] {
        assert!(
            matches!(parse_args(bad_args.clone()), Err(CliError::Usage(_))),
            "expected CliError::Usage for {bad_args:?}"
        );
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn offline_resume_export_docx_succeeds_without_running_server_and_enforces_symlink_safety() {
    let work = clean_temp_dir("offline-docx-export");
    let state_root = write_key_and_state(&work);

    let docx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>1. Term</w:t></w:r></w:p>
    <w:p><w:r><w:t>This Agreement continues for twelve months unless terminated on thirty days written notice.</w:t></w:r></w:p>
  </w:body>
</w:document>"#;
    let source_docx = work.join("agreement.docx");
    fs::write(&source_docx, make_test_docx(docx_xml)).unwrap();

    let live_export = work.join("live-reviewed.docx");
    let srv = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "c1".to_owned(),
        name: "save_note".to_owned(),
        arguments: r#"{"clause_id":"1","findings":[]}"#.to_owned(),
    }]);

    let session_dir = work.join("docx-session");
    let live_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            session_dir.to_str().unwrap(),
            "--document",
            source_docx.to_str().unwrap(),
            "--evidence-ledger",
            "--language",
            "english",
            "--port",
            &srv.port.to_string(),
            "--export-docx",
            live_export.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        live_out.status.success(),
        "live docx review failed: {}",
        String::from_utf8_lossy(&live_out.stderr)
    );
    let dead_port = srv.port;
    let requests = srv.finish();
    assert_eq!(requests.len(), 1);

    // Verify source_document_path was persisted in session.json.
    let session_doc = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let persisted_src = session_doc
        .find("source_document_path")
        .unwrap()
        .expect("source_document_path should be persisted for .docx");
    assert_eq!(json_str(persisted_src), source_docx.to_str().unwrap());

    // Delete the state-root API key and point --port at the stopped mock server to prove
    // offline --resume --export-docx makes zero server or API-key calls!
    fs::remove_file(state_root.join(".tokspur/state/api-key")).unwrap();
    let offline_export = work.join("offline-reviewed.docx");
    let offline_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &dead_port.to_string(),
            "--export-docx",
            offline_export.to_str().unwrap(),
            "--docx-track-changes",
        ])
        .output()
        .unwrap();
    assert!(
        offline_out.status.success(),
        "offline resume export failed: {}",
        String::from_utf8_lossy(&offline_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&offline_out.stdout);
    assert!(stdout.contains("Exported reviewed .docx"));

    // Symlink in --export-docx path must be rejected before running.
    let real_sub = work.join("real-out");
    fs::create_dir_all(&real_sub).unwrap();
    let sym_sub = work.join("sym-out");
    symlink(&real_sub, &sym_sub).unwrap();
    let sym_target = sym_sub.join("escaped.docx");
    let sym_res = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--export-docx",
            sym_target.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!sym_res.status.success());
    assert!(
        String::from_utf8_lossy(&sym_res.stderr).contains("symlink"),
        "expected symlink rejection, got: {}",
        String::from_utf8_lossy(&sym_res.stderr)
    );

    // Pre-v0.12 session compatibility: remove source_document_path from session.json.
    let Json::Object(mut fields) = session_doc else {
        panic!("expected session object");
    };
    fields.retain(|(k, _)| k.as_slice() != b"source_document_path");
    let legacy_bytes = Json::Object(fields).dump().unwrap();
    fs::write(session_dir.join("session.json"), &legacy_bytes).unwrap();
    fs::set_permissions(
        session_dir.join("session.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();

    // Without --document, offline export asks clearly for --document <source.docx>.
    let missing_src = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--export-docx",
            offline_export.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing_src.status.success());
    assert!(String::from_utf8_lossy(&missing_src.stderr).contains("--document"));

    // Passing --document <source.docx> succeeds offline with no running server!
    let explicit_src = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--document",
            source_docx.to_str().unwrap(),
            "--export-docx",
            offline_export.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        explicit_src.status.success(),
        "offline resume with explicit --document failed: {}",
        String::from_utf8_lossy(&explicit_src.stderr)
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn adaptive_thinking_schedule_preserves_kv_prefix_and_persists_across_resume() {
    let work = clean_temp_dir("adaptive-thinking");
    let state_root = write_key_and_state(&work);

    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[
  {"id":"1","title":"Return Shipping","text":"The Supplier shall pay return shipping costs upon termination."},
  {"id":"2","title":"Governing Law","text":"This Agreement is governed by the laws of England and Wales."}
]"#,
    )
    .unwrap();

    let corpus_dir = work.join("corpus");
    fs::create_dir_all(&corpus_dir).unwrap();
    fs::write(
        corpus_dir.join("policy.md"),
        "# Shipping Policy\n\nReturn shipping costs must be allocated expressly upon termination.\n",
    )
    .unwrap();

    // Script part 1 (pauses after 2 consecutive rejections on clause 1):
    // Turn 1: initial corpus-search turn -> expected thinking_budget = 256
    // Turn 2: clean save_note turn -> expected thinking_budget = 512 (rejected due to unstated "regardless of cause")
    // Turn 3: escalated retry turn -> expected thinking_budget = 2048 (rejected again -> hits --max-rejections 2)
    let srv1 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "t1_search".to_owned(),
            name: "search_corpus".to_owned(),
            arguments: r#"{"query":"return shipping"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "t2_bad_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier pays return shipping costs regardless of cause.","replacement":"The Supplier pays return shipping costs only upon Customer termination for breach."}]}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "t3_bad_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier pays return shipping costs without exception.","replacement":"Limit return shipping costs to Supplier breach."}]}"#.to_owned(),
        },
    ]);

    let session_dir = work.join("adaptive-session");
    let run1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            session_dir.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            corpus_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--language",
            "english",
            "--thinking-schedule",
            "adaptive",
            "--max-rejections",
            "2",
            "--port",
            &srv1.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(!run1.status.success(), "expected pause at max-rejections 2");
    let reqs1 = srv1.finish();
    assert_eq!(reqs1.len(), 3);

    let budgets1: Vec<u64> = reqs1
        .iter()
        .map(|r| {
            r.find("thinking_budget")
                .unwrap()
                .unwrap()
                .unsigned_integer()
                .unwrap()
        })
        .collect();
    assert_eq!(budgets1, vec![256, 512, 2048]);
    for req in &reqs1 {
        assert_eq!(
            json_str(req.find("reasoning_effort").unwrap().unwrap()),
            "medium"
        );
        assert!(req.find("enable_thinking").unwrap().is_none());
        assert_ne!(
            req.find("thinking_budget")
                .unwrap()
                .unwrap()
                .unsigned_integer()
                .unwrap(),
            0
        );
    }

    // Verify controls.thinking_schedule == "adaptive" in session.json.
    let saved_session = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let controls = saved_session.find("controls").unwrap().unwrap();
    assert_eq!(
        json_str(controls.find("thinking_schedule").unwrap().unwrap()),
        "adaptive"
    );

    // Legacy session.json without controls.thinking_schedule defaults to ThinkingSchedule::Fixed.
    let mut legacy_session_doc = saved_session.clone();
    if let Json::Object(ref mut top_fields) = legacy_session_doc
        && let Some((_, Json::Object(ctrl_fields))) = top_fields
            .iter_mut()
            .find(|(k, _)| k.as_slice() == b"controls")
    {
        ctrl_fields.retain(|(k, _)| k.as_slice() != b"thinking_schedule");
    }
    let loaded_legacy_sched = SessionState::from_session_json(&legacy_session_doc).unwrap();
    assert_eq!(
        loaded_legacy_sched.controls.thinking_schedule,
        ThinkingSchedule::Fixed
    );
    assert_eq!(loaded_legacy_sched.effective_thinking_budget(0, 0), 2048);

    // Script part 2: resume WITHOUT passing --thinking-schedule on CLI!
    // Turn 4 (resuming clause 1 after trailing rejection): escalated thinking_budget = 2048 -> valid save_note
    // Turn 5 (clause 2 initial corpus-search decision turn): thinking_budget = 256 -> valid save_note
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "t4_good_save_c1".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier bears return shipping costs upon termination without distinguishing who terminated.","replacement":"Limit the Supplier's return shipping cost obligation to termination for the Supplier's breach."}]}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "t5_good_save_c2".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"2","findings":[]}"#.to_owned(),
        },
    ]);

    let run2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        run2.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&run2.stderr)
    );
    let reqs2 = srv2.finish();
    assert_eq!(reqs2.len(), 2);
    let budgets2: Vec<u64> = reqs2
        .iter()
        .map(|r| {
            r.find("thinking_budget")
                .unwrap()
                .unwrap()
                .unsigned_integer()
                .unwrap()
        })
        .collect();
    assert_eq!(budgets2, vec![2048, 256]);
    for req in &reqs2 {
        assert_eq!(
            json_str(req.find("reasoning_effort").unwrap().unwrap()),
            "medium"
        );
        assert!(req.find("enable_thinking").unwrap().is_none());
    }

    // Also verify Stock mode progression: 256 on lookup_clause -> 512 on clean save_note.
    let srv_stock = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "s1_lookup".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: r#"{"clause_id":"1"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s2_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","risk":"low","body":"Return shipping costs upon termination are borne by the Supplier."}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s3_lookup".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: r#"{"clause_id":"2"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s4_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"2","risk":"low","body":"English governing law applies."}"#.to_owned(),
        },
    ]);
    let stock_session = work.join("stock-adaptive-session");
    let run_stock = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            stock_session.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--language",
            "english",
            "--thinking-schedule",
            "adaptive",
            "--port",
            &srv_stock.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        run_stock.status.success(),
        "stock adaptive failed: {}",
        String::from_utf8_lossy(&run_stock.stderr)
    );
    let stock_reqs = srv_stock.finish();
    let stock_budgets: Vec<u64> = stock_reqs
        .iter()
        .map(|r| {
            r.find("thinking_budget")
                .unwrap()
                .unwrap()
                .unsigned_integer()
                .unwrap()
        })
        .collect();
    assert_eq!(stock_budgets, vec![256, 512, 256, 512]);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn universal_scope_claim_guard_checks_english_japanese_policy_attribution_omissions_and_reopen() {
    let check_pair =
        |contract_text: &str, policy_text: Option<&str>, issue: &str| -> Result<(), String> {
            let mut reg = clause_evidence("1", "Terms", contract_text, false).unwrap();
            if let Some(p_text) = policy_text {
                let p_reg = clause_evidence("1", "Policy", p_text, false).unwrap();
                let p_spans: Vec<_> = p_reg
                    .spans
                    .into_iter()
                    .enumerate()
                    .map(|(idx, mut sp)| {
                        sp.id = format!("POL1.P{}", idx + 1);
                        sp.clause_id = "POL1".to_owned();
                        sp.label = "Internal Policy".to_owned();
                        sp
                    })
                    .collect();
                reg.merge_reference_spans(
                    tokspur_cli::review::ledger::RetrievedSource {
                        source_id: "POL1".to_owned(),
                        title: "Internal Policy".to_owned(),
                        text: p_text.to_owned(),
                        text_sha256: tokspur_cli::review::ledger::sha256_hex(p_text.as_bytes()),
                    },
                    &p_spans,
                );
            }
            let span_refs: Vec<_> = reg.spans.iter().collect();
            check_claim(issue, &span_refs)
        };

    // 1. Exact v0.11 audit gap (English & Japanese): unstated "regardless of cause" / "原因の如何を問わず".
    assert!(
        check_pair(
            "The Supplier shall pay return shipping costs upon termination.",
            None,
            "The Supplier pays return shipping costs regardless of cause.",
        )
        .is_err()
    );
    assert!(
        check_pair(
            "乙は契約終了時の返還費用を負担する。",
            None,
            "乙は原因の如何を問わず返還費用を負担する。",
        )
        .is_err()
    );

    // Reject additional unstated cause and circumstance universal qualifiers.
    for unstated_issue in [
        "The Supplier is liable irrespective of fault.",
        "The Customer must pay for any reason whatsoever.",
        "The Supplier indemnifies losses howsoever caused.",
        "The fee applies whatever the cause.",
        "The Supplier must perform under any circumstances.",
        "The penalty applies in all circumstances.",
        "Payment is due without exception.",
        "The deadline applies with no exceptions.",
        "乙は事由の如何を問わず責任を負う。",
        "乙は理由のいかんを問わず費用を負担する。",
        "甲はいかなる理由でも支払義務を負う。",
        "乙はいかなる場合も損害を賠償する。",
        "本条は例外なく適用される。",
        "乙は一切の責任を負う。",
    ] {
        assert!(
            check_pair(
                "The Supplier shall pay return shipping costs upon termination. 乙は契約終了時の返還費用を負担する。",
                None,
                unstated_issue,
            )
            .is_err(),
            "expected rejection for unstated universal scope: {unstated_issue}"
        );
    }

    // 2. Accept when expressly stated in the contract.
    assert!(
        check_pair(
            "The Supplier shall pay return shipping costs upon termination regardless of cause.",
            None,
            "The Supplier pays return shipping costs regardless of cause.",
        )
        .is_ok()
    );
    assert!(
        check_pair(
            "乙は原因の如何を問わず契約終了時の返還費用を負担する。",
            None,
            "乙は原因の如何を問わず返還費用を負担する。",
        )
        .is_ok()
    );
    assert!(
        check_pair(
            "乙は契約終了に伴う一切の責任を負う。",
            None,
            "乙は原因の如何を問わず責任を負う。",
        )
        .is_ok()
    );

    // Cross-family separation: circumstance-universal evidence does not justify cause-universal claim,
    // and negated contract evidence does not satisfy an affirmative universal claim.
    assert!(
        check_pair(
            "The Supplier shall pay return shipping costs without exception.",
            None,
            "The Supplier pays return shipping costs regardless of cause.",
        )
        .is_err()
    );
    assert!(
        check_pair(
            "The Supplier is not liable regardless of cause.",
            None,
            "The Supplier is liable regardless of cause.",
        )
        .is_err()
    );
    assert!(
        check_pair(
            "乙は原因の如何を問わず責任を負うものではない。",
            None,
            "乙は原因の如何を問わず責任を負う。",
        )
        .is_err()
    );
    assert!(check_pair("乙は一切の責任を負わない。", None, "乙は一切の責任を負う。",).is_err());

    // 3. Policy-attributed contrast checks Source::Policy rather than Source::Contract.
    let policy_contrast = "Under our policy, the Supplier must indemnify regardless of fault, whereas the agreement limits indemnity to negligence.";
    assert!(
        check_pair(
            "The Supplier shall indemnify the Customer for losses caused by the Supplier's negligence.",
            Some("The Supplier must indemnify the Customer regardless of fault."),
            policy_contrast,
        )
        .is_ok()
    );
    assert!(
        check_pair(
            "The Supplier shall indemnify the Customer for losses caused by the Supplier's negligence.",
            Some("The Supplier must indemnify the Customer for direct losses."),
            policy_contrast,
        )
        .is_err()
    );
    let ja_policy_contrast =
        "当社の社内方針では、乙は原因の如何を問わず補償する一方、本契約では過失に限られる。";
    assert!(
        check_pair(
            "乙は自己の過失による損害に限り補償する。",
            Some("乙は原因の如何を問わず補償責任を負う。"),
            ja_policy_contrast,
        )
        .is_ok()
    );
    assert!(
        check_pair(
            "乙は自己の過失による損害に限り補償する。",
            Some("乙は直接損害に限り補償責任を負う。"),
            ja_policy_contrast,
        )
        .is_err()
    );

    // 4. Omission and negated meta-statements on the issue side pass without requiring universal evidence.
    for omission_issue in [
        "The clause does not state that liability applies regardless of cause.",
        "The Supplier is not liable regardless of cause.",
        "The clause omits any without-exception indemnity obligation.",
        "原因の如何を問わずとは規定されていない。",
        "原因の如何を問わない旨の記載はない。",
        "一切の責任を負う旨の定めがない。",
        "例外なく適用されるわけではない。",
    ] {
        assert!(
            check_pair(
                "The Supplier shall pay return shipping costs upon termination. 乙は契約終了時の返還費用を負担する。",
                None,
                omission_issue,
            )
            .is_ok(),
            "expected omission/negated framing to pass: {omission_issue}"
        );
    }

    // 5. Preserve "regardless of whether ..." (claims.rs:1105).
    assert!(
        check_pair(
            "The indemnity is capped regardless of whether the Buyer objects.",
            None,
            "The indemnity is capped.",
        )
        .is_ok()
    );
    assert!(
        check_pair(
            "The indemnity is capped.",
            None,
            "The indemnity is capped regardless of whether the Buyer objects.",
        )
        .is_ok()
    );

    // RubricGuards gating: when both forbid_fault_attribution and require_express_cap_for_unlimited are disabled, universal guard is inactive.
    let reg = clause_evidence(
        "1",
        "Terms",
        "The Supplier shall pay return shipping costs upon termination.",
        false,
    )
    .unwrap();
    let relaxed = RubricGuards {
        forbid_fault_attribution: false,
        require_express_cap_for_unlimited: false,
        ..RubricGuards::default()
    };
    assert!(
        check_claim_with_guards(
            "The Supplier pays return shipping costs regardless of cause.",
            &reg.spans.iter().collect::<Vec<_>>(),
            &relaxed,
        )
        .is_ok()
    );

    // 6. Legacy pre-v0.12 checkpoint with an unstated universal-scope note reopens cleanly via reopen_consent on --resume!
    let work = clean_temp_dir("universal-reopen");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let clause_text = "The Supplier shall pay return shipping costs upon termination.";
    fs::write(
        &clauses_path,
        format!(r#"[{{"id":"1","title":"Return Shipping","text":"{clause_text}"}}]"#),
    )
    .unwrap();

    // First create a valid 1-clause session, then rewrite its saved note in session.json to simulate
    // a pre-v0.12 note containing "regardless of cause" (which was accepted before v0.12).
    let srv_init = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "init_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier bears return shipping costs upon termination.","replacement":"Limit return shipping costs to termination for Supplier breach."}]}"#.to_owned(),
    }]);
    let session_dir = work.join("legacy-universal-session");
    let init_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            session_dir.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--evidence-ledger",
            "--language",
            "english",
            "--port",
            &srv_init.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(init_out.status.success());
    let _ = srv_init.finish();

    let raw_session =
        String::from_utf8(fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let legacy_session = raw_session.replace(
        "The Supplier bears return shipping costs upon termination.",
        "The Supplier pays return shipping costs regardless of cause.",
    );
    assert_ne!(raw_session, legacy_session);
    fs::write(session_dir.join("session.json"), legacy_session.as_bytes()).unwrap();
    fs::set_permissions(
        session_dir.join("session.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();

    // Also verify SessionState::from_session_json loads cleanly before running --resume.
    let parsed_legacy = parse_json(legacy_session.as_bytes()).unwrap();
    assert!(SessionState::from_session_json(&parsed_legacy).is_ok());

    let srv_resume = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "reopened_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier bears return shipping costs upon termination without distinguishing fault.","replacement":"Limit return shipping costs to termination caused by the Supplier's breach."}]}"#.to_owned(),
    }]);
    let resume_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv_resume.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        resume_out.status.success(),
        "resume of legacy universal-scope checkpoint failed: {}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    let resume_reqs = srv_resume.finish();
    assert_eq!(
        resume_reqs.len(),
        1,
        "expected reopened clause 1 to be redrafted"
    );

    let notes_md = fs::read_to_string(session_dir.join("notes.md")).unwrap();
    assert!(!notes_md.contains("regardless of cause"));
    assert!(notes_md.contains("without distinguishing fault"));

    let updated_session = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let revisions = updated_session
        .find("revisions")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(revisions.len(), 1);
    assert_eq!(
        json_str(revisions[0].find("invalidated").unwrap().unwrap()),
        "consent_holder"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn residual_tag_hygiene_rejects_unquoted_markers_allows_verbatim_source_and_omits_polluted_turn() {
    let normal_clause = "The Supplier shall deliver the software within thirty days.";
    let normal_reg = clause_evidence("1", "Delivery", normal_clause, false).unwrap();

    // 1. Reject <tool_call>, </final_answer>, <think>, <|im_end|>, etc. in ledger issue & replacement and stock body.
    for bad_tag in [
        "<tool_call>",
        "</tool_call>",
        "<final_answer>",
        "</final_answer>",
        "<think>",
        "</think>",
        "<function=",
        "</function>",
        "<parameter=",
        "</parameter>",
        "<tool_response>",
        "</tool_response>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
    ] {
        let bad_issue_args = format!(
            r#"{{"clause_id":"1","risk":"medium","findings":[{{"issue":"Delivery has no remedies {bad_tag}","replacement":"Add liquidated damages.","evidence_ids":["C01.S1"]}}]}}"#
        );
        assert!(
            render_note(
                &bad_issue_args,
                "1",
                &normal_reg,
                normal_clause,
                ReviewLanguage::English,
                true,
            )
            .is_err(),
            "expected issue rejection for {bad_tag}"
        );

        let bad_rep_args = format!(
            r#"{{"clause_id":"1","risk":"medium","findings":[{{"issue":"Delivery has no remedies.","replacement":"Add liquidated damages {bad_tag}","evidence_ids":["C01.S1"]}}]}}"#
        );
        assert!(
            render_note(
                &bad_rep_args,
                "1",
                &normal_reg,
                normal_clause,
                ReviewLanguage::English,
                true,
            )
            .is_err(),
            "expected replacement rejection for {bad_tag}"
        );

        let bad_stock_args = format!(
            r#"{{"clause_id":"1","risk":"medium","body":"Delivery risk summary {bad_tag}"}}"#
        );
        assert!(
            validate_stock_note(
                &bad_stock_args,
                "1",
                &normal_reg.clause_sha256,
                ReviewLanguage::English,
                None,
                1,
                0.1,
            )
            .is_err(),
            "expected stock body rejection for {bad_tag}"
        );
    }

    // 2. Allow verbatim <tool_call> when the reviewed clause itself documents <tool_call>,
    //    while still rejecting </final_answer> which does not appear in the clause!
    let spec_clause = "The parser rejects malformed frames opened by a literal <tool_call> token.";
    let spec_reg = clause_evidence("1", "Parser Specification", spec_clause, false).unwrap();
    let verbatim_ledger = r#"{"clause_id":"1","risk":"low","findings":[{"issue":"The specification covers literal <tool_call> frames without defining a byte ceiling.","replacement":"Specify an 8 MiB frame limit for <tool_call> payloads.","evidence_ids":["C01.S1"]}]}"#;
    assert!(
        render_note(
            verbatim_ledger,
            "1",
            &spec_reg,
            spec_clause,
            ReviewLanguage::English,
            true,
        )
        .is_ok()
    );
    let leaked_final_answer = r#"{"clause_id":"1","risk":"low","findings":[{"issue":"The specification covers literal <tool_call> frames.</final_answer>","replacement":"Specify an 8 MiB frame limit.","evidence_ids":["C01.S1"]}]}"#;
    assert!(
        render_note(
            leaked_final_answer,
            "1",
            &spec_reg,
            spec_clause,
            ReviewLanguage::English,
            true,
        )
        .is_err()
    );

    let spec_clause_input = ClauseInput {
        id: "1".to_owned(),
        title: "Parser Specification".to_owned(),
        text: spec_clause.to_owned(),
        text_sha256: spec_reg.clause_sha256.clone(),
        provenance: None,
    };
    let verbatim_stock =
        r#"{"clause_id":"1","risk":"low","body":"Clause 1 governs <tool_call> frame handling."}"#;
    assert!(
        validate_stock_note_with_context(
            verbatim_stock,
            &spec_clause_input,
            &spec_reg,
            ReviewLanguage::English,
            None,
            1,
            0.1,
        )
        .is_ok()
    );

    // 3. Loopback mock-server test:
    //    - Turn 1 returns non-tool text containing </final_answer> and <tool_call>; verify it is
    //      OMITTED from session.messages (message_omitted: true) and retried cleanly!
    //    - Turn 2 (in Stock mode) returns non-tool prose wrapped in <final_answer>...</final_answer>
    //      without <tool_call>; verify outer <final_answer> tags are stripped from session.messages!
    //    - Turns 3 & 4 look up and save the valid note!
    let work = clean_temp_dir("tag-hygiene-live");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[{"id":"1","title":"Delivery","text":"The Supplier shall deliver the software within thirty days."}]"#,
    )
    .unwrap();

    // First test EvidenceLedger mode: Turn 1 polluted <tool_call> + </final_answer> -> Turn 2 clean save_note.
    let srv_ledger = MockServer::start(vec![
        MockReply::SseProse {
            content: "Reviewing delivery timing.</final_answer>\n<tool_call>{\"name\":\"save_note\"".to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "clean_save_1".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"operations_and_governance","contract_posture":"omission","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The thirty-day delivery obligation states no remedy for delay.","replacement":"Add a daily delay credit if delivery exceeds thirty days."}]}"#.to_owned(),
        },
    ]);
    let ledger_session = work.join("ledger-tag-session");
    let ledger_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            ledger_session.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--evidence-ledger",
            "--language",
            "english",
            "--port",
            &srv_ledger.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        ledger_out.status.success(),
        "ledger tag recovery failed: {}",
        String::from_utf8_lossy(&ledger_out.stderr)
    );
    let ledger_reqs = srv_ledger.finish();
    assert_eq!(ledger_reqs.len(), 2);

    let session_json_raw = fs::read_to_string(ledger_session.join("session.json")).unwrap();
    let session_doc = parse_json(session_json_raw.as_bytes()).unwrap();
    let messages = session_doc
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    for msg in messages {
        let dumped = String::from_utf8(msg.dump().unwrap()).unwrap();
        assert!(
            !dumped.contains("<tool_call>") && !dumped.contains("</final_answer>"),
            "polluted turn leaked into session.messages: {dumped}"
        );
    }
    let rejections = session_doc
        .find("rejections")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(rejections.len(), 1);
    assert!(
        rejections[0]
            .find("message_omitted")
            .unwrap()
            .unwrap()
            .boolean()
            .unwrap()
    );

    // Second test Stock mode: non-tool prose wrapped in <final_answer>...</final_answer> has outer tags stripped.
    let srv_stock = MockServer::start(vec![
        MockReply::SseProse {
            content: "<final_answer>Let me inspect clause 1 first.</final_answer>\n".to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "st_lookup".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: r#"{"clause_id":"1"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "st_save".to_owned(),
            name: "save_note".to_owned(),
            arguments:
                r#"{"clause_id":"1","risk":"low","body":"Delivery is due within thirty days."}"#
                    .to_owned(),
        },
    ]);
    let stock_session = work.join("stock-tag-session");
    let stock_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            stock_session.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--language",
            "english",
            "--port",
            &srv_stock.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        stock_out.status.success(),
        "stock tag recovery failed: {}",
        String::from_utf8_lossy(&stock_out.stderr)
    );
    let _ = srv_stock.finish();

    let stock_doc = parse_json(&fs::read(stock_session.join("session.json")).unwrap()).unwrap();
    let stock_msgs = stock_doc
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    let mut saw_stripped_prose = false;
    for msg in stock_msgs {
        if let Ok(Some(c)) = msg.find("content")
            && let Ok(bytes) = c.string()
        {
            let text = std::str::from_utf8(bytes).unwrap();
            assert!(!text.contains("<final_answer>") && !text.contains("</final_answer>"));
            if text == "Let me inspect clause 1 first." {
                saw_stripped_prose = true;
            }
        }
    }
    assert!(
        saw_stripped_prose,
        "expected stripped assistant prose in history"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn schema2_verifier_prompt_includes_universal_scope_and_rejects_tags_and_unstated_scope() {
    let work = clean_temp_dir("schema2-verifier-universal");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[{"id":"1","title":"Return Shipping","text":"The Supplier shall pay return shipping costs upon termination."}]"#,
    )
    .unwrap();

    // Turn 1: Schema 2 save_note with residual </final_answer> -> rejected by typed::validate
    // Turn 2: Schema 2 save_note with unstated "regardless of cause" -> rejected by typed::validate
    // Turn 3: Valid Schema 2 save_note -> accepted, followed by deferred audit verify_claims call!
    let srv = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "s2_tag_bad".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"Return shipping costs apply upon termination.</final_answer>","replacement":"Limit return shipping costs to Supplier breach."}]}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s2_univ_bad".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier pays return shipping costs regardless of cause.","replacement":"Limit return shipping costs to Supplier breach."}]}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s2_good".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","findings":[{"severity":"medium","category":"termination_and_remedies","contract_posture":"express_term","contract_span_ids":["C01.S1"],"reference_span_ids":[],"issue":"The Supplier pays return shipping costs upon termination even if the Customer terminates for convenience.","replacement":"Limit the Supplier's return shipping cost obligation to termination for Supplier breach."}]}"#.to_owned(),
        },
        MockReply::BufferedToolCall {
            call_id: "v_call_1".to_owned(),
            name: "verify_claims".to_owned(),
            arguments: r#"{"v0":"supported"}"#.to_owned(),
        },
    ]);

    let session_dir = work.join("schema2-session");
    let out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--session",
            session_dir.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--evidence-ledger",
            "--verify-claims=audit",
            "--language",
            "english",
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "schema2 review failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 4);

    // Request 4 is the verifier request; confirm its system prompt contains universal-scope checks.
    let verifier_req = &reqs[3];
    let verifier_msgs = verifier_req
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    let verifier_system = json_str(verifier_msgs[0].find("content").unwrap().unwrap());
    for expected in [
        "universal scope qualifiers",
        "regardless of cause or fault",
        "under any circumstances",
        "without exception",
        "原因/事由/理由の如何を問わず",
        "一切の責任",
        "例外なく",
    ] {
        assert!(
            verifier_system.contains(expected),
            "verifier POLICY missing '{expected}': {verifier_system}"
        );
    }

    let _ = fs::remove_dir_all(&work);
}
