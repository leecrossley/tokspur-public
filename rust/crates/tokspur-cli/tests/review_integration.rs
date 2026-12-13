//! End-to-end integration tests for `tokspur review` (`--evidence-ledger`, `--resume`,
//! legacy tool-history resume, interrupted/rejected save atomicity, and document revisions).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::let_underscore_must_use
)]

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

use tokspur_json::{Json, parse_json};

enum MockReply {
    HttpError,
    Capabilities(bool),
    Loop,
    SseToolCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    SseBatchToolCalls(Vec<(String, String, String)>),
    BufferedToolCallWithReasoning {
        call_id: String,
        name: String,
        arguments: String,
        reasoning_tokens: u64,
    },
    SseInterruptedError,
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
                    MockReply::HttpError => write!(stream, "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap(),
                    MockReply::Capabilities(available) => {
                        let status = if available { "200 OK" } else { "404 Not Found" };
                        let body = r#"{"parked_lanes_budget_bytes":4294967296,"occupied_bytes":0,"shared_prefix_cache_budget_bytes":4294967296,"lane_snapshot_fixed_bytes":80000000,"lane_snapshot_bytes_per_token":50000,"tight_cache_cap":false,"repetition_guard":true}"#;
                        write!(stream,"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
                    }
                    MockReply::Loop => {
                        let body = format!(
                            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
                            "albaed".repeat(40)
                        );
                        write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 500000\r\n\r\n{body}").unwrap();
                        stream
                            .set_read_timeout(Some(std::time::Duration::from_secs(3)))
                            .unwrap();
                        assert_eq!(stream.read(&mut [0; 1]).unwrap(), 0);
                    }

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
                    MockReply::SseBatchToolCalls(calls) => {
                        let tcs: Vec<Json> = calls
                            .iter()
                            .enumerate()
                            .map(|(idx, (call_id, name, arguments))| {
                                Json::Object(vec![
                                    (b"index".to_vec(), Json::integer(idx as u64)),
                                    (b"id".to_vec(), Json::from(call_id.as_str())),
                                    (b"type".to_vec(), Json::from("function")),
                                    (
                                        b"function".to_vec(),
                                        Json::Object(vec![
                                            (b"name".to_vec(), Json::from(name.as_str())),
                                            (b"arguments".to_vec(), Json::from(arguments.as_str())),
                                        ]),
                                    ),
                                ])
                            })
                            .collect();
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
                                            Json::from("batching corpus lookups"),
                                        ),
                                        (b"tool_calls".to_vec(), Json::Array(tcs)),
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
                    MockReply::BufferedToolCallWithReasoning {
                        call_id,
                        name,
                        arguments,
                        reasoning_tokens,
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
                                    (b"completion_tokens".to_vec(), Json::integer(60)),
                                    (b"total_tokens".to_vec(), Json::integer(260)),
                                    (
                                        b"completion_tokens_details".to_vec(),
                                        Json::Object(vec![(
                                            b"reasoning_tokens".to_vec(),
                                            Json::integer(reasoning_tokens),
                                        )]),
                                    ),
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
                    MockReply::SseInterruptedError => {
                        let payload = "data: {\"error\":{\"message\":\"response bytes/frame validation failed\",\"code\":\"generation_failed_no_retry\"}}\n\n";
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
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
        // Trigger listener exit if any thread is still waiting.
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

fn tokspur_cmd() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tokspur"));
    cmd.env("TOKSPUR_ROOT", repo_root());
    cmd
}

fn clean_temp_dir(label: &str) -> PathBuf {
    let base = fs::canonicalize(std::env::temp_dir()).unwrap();
    let unique = format!(
        "tokspur-review-test-{label}-{}-{}",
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

fn ledger_args(clause_id: &str, issue: &str, replacement: &str, ids: &[&str]) -> String {
    let (contract, reference): (Vec<&&str>, Vec<&&str>) = ids
        .iter()
        .partition(|id| id.starts_with('C') && id.contains(".S"));
    let finding = Json::new_object([
        ("issue", Json::from(issue)),
        ("replacement", Json::from(replacement)),
        ("severity", Json::from("high")),
        ("category", Json::from("operations_and_governance")),
        ("contract_posture", Json::from("express_term")),
        (
            "contract_span_ids",
            Json::Array(contract.into_iter().map(|id| Json::from(*id)).collect()),
        ),
        (
            "reference_span_ids",
            Json::Array(reference.into_iter().map(|id| Json::from(*id)).collect()),
        ),
    ]);
    let obj = Json::new_object([
        ("clause_id", Json::from(clause_id)),
        ("findings", Json::Array(vec![finding])),
    ]);
    String::from_utf8(obj.dump().unwrap()).unwrap()
}

#[test]
fn interrupted_and_rejected_saves_stay_pending_and_retry_saves_once() {
    let work = clean_temp_dir("retry-once");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let clauses_json = r#"[
      {"id":"1","title":"計算手順書の預託","text":"乙は分析用の計算手順書を四半期ごとに第三者機関に預託する。乙が業務を停止してから六十暦日を経過したときに甲は交付を受ける。"}
    ]"#;
    fs::write(&clauses_path, clauses_json).unwrap();

    // Server 1: returns an interrupted SSE stream; with --max-rejections 1, session stops pending.
    let srv1 = MockServer::start(vec![MockReply::SseInterruptedError]);
    let session_dir = work.join("session");

    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success(), "interrupted run should pause");
    let _ = srv1.finish();

    // Clause 1 must still be pending (0 saved notes).
    let notes_after_interrupt =
        parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    assert_eq!(
        notes_after_interrupt
            .find("clauses")
            .unwrap()
            .unwrap()
            .array()
            .unwrap()
            .len(),
        0
    );

    // Mid-session switch to --no-evidence-ledger must be refused offline before calling server.
    let switch_err = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--no-evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!switch_err.status.success());
    assert!(
        String::from_utf8_lossy(&switch_err.stderr).contains("cannot switch an existing"),
        "stderr={}",
        String::from_utf8_lossy(&switch_err.stderr)
    );

    // Server 2:
    // Turn 1: rejected stray English word (`against`)
    // Turn 2: rejected ungrounded selection authority (`第三者機関の選定が乙に委ねられ`)
    // Turn 3: valid grounded omission -> produces exactly one saved note!
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_bad_stray".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "六十暦日は事業リスクagainst比較して長すぎる。",
                "期間を短縮する。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c1_bad_authority".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "第三者機関の選定が乙に委ねられているため中立性を確認できない。",
                "双方が合意して定める。",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c1_good".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "第三者機関の選定方法が定められておらず、業務停止から六十暦日の待機も長い。",
                "第三者機関を双方合意とし、停止後十営業日以内の交付を定める。",
                &["C01.S1", "C01.S2"],
            ),
        },
    ]);

    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
            "--max-rejections",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let recorded_requests = srv2.finish();
    assert_eq!(recorded_requests.len(), 3);

    // Verify client lookup `ledger-lookup-1` was NOT duplicated across the interrupt and 2 rejections.
    let last_msgs = recorded_requests[2]
        .find("messages")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    let lookup_tool_replies = last_msgs
        .iter()
        .filter(|m| {
            m.find("tool_call_id")
                .ok()
                .flatten()
                .and_then(|v| v.string().ok())
                .is_some_and(|b| b == b"ledger-lookup-1")
        })
        .count();
    assert_eq!(lookup_tool_replies, 1);

    let saved_notes = parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    let notes_arr = saved_notes
        .find("clauses")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(notes_arr.len(), 1);
    let citations = notes_arr[0]
        .find("citations")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(citations.len(), 2);
    assert_eq!(
        citations[0]
            .find("quote")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        "乙は分析用の計算手順書を四半期ごとに第三者機関に預託する。".as_bytes()
    );
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn document_revision_on_resume_invalidates_changed_clauses_and_verifies_spans() {
    let work = clean_temp_dir("revisions");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let v1 = r#"[
      {"id":"1","title":"対象品目","text":"対象品目は管理画面による。個別通知なく削除できる。"},
      {"id":"2","title":"受入検査","text":"五暦日以内に異議がなければ合格とみなす。"},
      {"id":"3","title":"記録保存","text":"計算記録は二十一暦日で削除する。"}
    ]"#;
    fs::write(&clauses_path, v1).unwrap();

    // Save clauses 1 and 2, then interrupt on clause 3 so clause 3 has a pending lookup for v1 text.
    let srv1 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "個別通知なく品目を削除でき業務が止まるおそれがある。",
                "三十日前の書面通知と合意を要件とする。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c2_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                "検査期間を十営業日に延長する。",
                &["C02.S1"],
            ),
        },
        MockReply::SseInterruptedError,
    ]);

    let session_dir = work.join("session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success());
    let _ = srv1.finish();

    // Revise Clause 1 (already saved) and Clause 3 (pending lookup), leaving Clause 2 untouched!
    let c1_v2_text = "対象品目は別紙一覧による。乙は七日前の掲示で対象品目を削除できる。";
    let c2_v1_text = "五暦日以内に異議がなければ合格とみなす。";
    let c3_v2_text = "計算記録は十四暦日で削除する。紛争中も削除を停止しない。";
    let v2 = format!(
        r#"[
          {{"id":"1","title":"対象品目","text":"{c1_v2_text}"}},
          {{"id":"2","title":"受入検査","text":"{c2_v1_text}"}},
          {{"id":"3","title":"記録保存","text":"{c3_v2_text}"}}
        ]"#
    );
    fs::write(&clauses_path, v2).unwrap();

    // Resume with revised --clauses: only Clause 1 and Clause 3 should be queried (2 turns total!).
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "c1_v2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "七日前の掲示のみで対象品目が削除され代替調達が間に合わないおそれがある。",
                "削除には六十日前の個別書面通知を要するものとする。",
                &["C01.S2"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "c3_v2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "3",
                "十四暦日での削除に加え紛争中も停止しないため検証手段を失うおそれがある。",
                "保存期間を一年とし紛争通知後は解決まで削除を停止する。",
                &["C03.S1", "C03.S2"],
            ),
        },
    ]);

    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "revised resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let reqs = srv2.finish();
    assert_eq!(reqs.len(), 2, "unchanged clause 2 must not be re-queried");

    // Verify all 3 clauses are in order and every rendered citation resolves to an exact span of v2!
    let current_texts = [c1_v2_text, c2_v1_text, c3_v2_text];
    let saved = parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    let arr = saved.find("clauses").unwrap().unwrap().array().unwrap();
    assert_eq!(arr.len(), 3);
    for (idx, note) in arr.iter().enumerate() {
        let expected_id = (idx + 1).to_string();
        assert_eq!(
            note.find("clause_id").unwrap().unwrap().string().unwrap(),
            expected_id.as_bytes()
        );
        let clause_text = current_texts[idx];
        for cited in note.find("citations").unwrap().unwrap().array().unwrap() {
            let start = usize::try_from(
                cited
                    .find("byte_start")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
            )
            .unwrap();
            let end = usize::try_from(
                cited
                    .find("byte_end")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
            )
            .unwrap();
            let quote =
                std::str::from_utf8(cited.find("quote").unwrap().unwrap().string().unwrap())
                    .unwrap();
            assert_eq!(&clause_text[start..end], quote);
        }
    }
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn legacy_tool_history_resumes_in_stock_mode_and_refuses_ledger_switch() {
    let work = clean_temp_dir("legacy-resume");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    let clauses_json = r#"[
      {"id":"1","title":"Scope","text":"The Supplier performs the Services."},
      {"id":"2","title":"検査","text":"検査期間は五暦日とする。"}
    ]"#;
    fs::write(&clauses_path, clauses_json).unwrap();

    // Legacy history: clause 1 saved (`save_note` with `body`), clause 2 already looked up (`lookup_clause` + `tool`).
    let legacy_path = work.join("legacy-live-08.request.json");
    let legacy = r#"{
      "model": "tokspur",
      "seed": 84553,
      "messages": [
        {"role":"system","content":"You are a contracts reviewer."},
        {"role":"user","content":"Review clauses 1 and 2."},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_1","type":"function","function":{"name":"lookup_clause","arguments":"{\"clause_id\":\"1\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_1","content":"The Supplier performs the Services."},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_2","type":"function","function":{"name":"save_note","arguments":"{\"clause_id\":\"1\",\"risk\":\"low\",\"body\":\"Clause 1 summary and analysis.\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_2","content":"saved"},
        {"role":"assistant","content":"","tool_calls":[{"id":"legacy_call_3","type":"function","function":{"name":"lookup_clause","arguments":"{\"clause_id\":\"2\"}"}}]},
        {"role":"tool","tool_call_id":"legacy_call_3","content":"検査期間は五暦日とする。"}
      ]
    }"#;
    fs::write(&legacy_path, legacy).unwrap();

    let bad_session = work.join("bad-ledger-switch");
    let refused = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            bad_session.to_str().unwrap(),
            "--legacy-history",
            legacy_path.to_str().unwrap(),
            "--evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("cannot switch a legacy review history")
    );

    // Resuming in stock mode (no --evidence-ledger) immediately asks for `save_note` on clause 2 and completes!
    let srv = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "stock_c2_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: "{\"clause_id\":\"2\",\"risk\":\"high\",\"body\":\"第2条の検査期間は五暦日と短く、期間延長が必要である。\"}".to_owned(),
    }]);

    let ok_session = work.join("stock-resumed");
    let resumed = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            ok_session.to_str().unwrap(),
            "--legacy-history",
            legacy_path.to_str().unwrap(),
            "--language",
            "bilingual",
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "legacy stock resume failed: {}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 1);

    let saved = parse_json(&fs::read(ok_session.join("notes.json")).unwrap()).unwrap();
    assert_eq!(saved.array().unwrap().len(), 2);
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn default_review_runs_stock_mode_and_refuses_mid_session_ledger_opt_in() {
    let work = clean_temp_dir("stock-default");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[{"id":"1","title":"受入検査","text":"納品後五暦日以内に異議を述べないときは合格とみなす。"}]"#,
    )
    .unwrap();

    let srv = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "look_1".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: "{\"clause_id\":\"1\"}".to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "save_1".to_owned(),
            name: "save_note".to_owned(),
            arguments: "{\"clause_id\":\"1\",\"risk\":\"high\",\"body\":\"五暦日の異議申立期間は短く期間延長を要する。\"}".to_owned(),
        },
    ]);

    let session_dir = work.join("stock-session");
    let out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stock review failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 2);
    assert!(reqs[0].find("tool_choice").unwrap().is_none());

    let session_doc = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    assert_eq!(
        session_doc.find("mode").unwrap().unwrap().string().unwrap(),
        b"stock"
    );

    // Attempting to resume the stock session with --evidence-ledger must be refused.
    let switch_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
        ])
        .output()
        .unwrap();
    assert!(!switch_out.status.success());
    assert!(String::from_utf8_lossy(&switch_out.stderr).contains("cannot switch an existing"));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn reasoning_tokens_total_persists_across_turns_and_resumes_v090_sessions() {
    let work = clean_temp_dir("reasoning-tokens");
    let state_root = write_key_and_state(&work);
    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[
          {"id":"1","title":"受入検査","text":"五暦日以内に異議がなければ合格とみなす。"},
          {"id":"2","title":"記録保存","text":"計算記録は二十一暦日で削除する。"}
        ]"#,
    )
    .unwrap();

    // Run 1: save clause 1 with 37 reasoning tokens, then pause on clause 2.
    let srv1 = MockServer::start(vec![
        MockReply::BufferedToolCallWithReasoning {
            call_id: "c1_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                "検査期間を十営業日に延長する。",
                &["C01.S1"],
            ),
            reasoning_tokens: 37,
        },
        MockReply::SseInterruptedError,
    ]);
    let session_dir = work.join("session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success());
    let _ = srv1.finish();

    let session_1 = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let live_1 = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        session_1
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        37
    );
    assert_eq!(
        live_1
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        37
    );

    // Run 2: resume clause 2 with 23 reasoning tokens -> total must reach 60 in both session.json and live.json.
    let srv2 = MockServer::start(vec![MockReply::BufferedToolCallWithReasoning {
        call_id: "c2_save".to_owned(),
        name: "save_note".to_owned(),
        arguments: ledger_args(
            "2",
            "二十一暦日での削除は短く検証手段を失うおそれがある。",
            "保存期間を一年とする。",
            &["C02.S1"],
        ),
        reasoning_tokens: 23,
    }]);
    let out2 = tokspur_cmd()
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
        out2.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let _ = srv2.finish();

    let session_2 = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    let live_2 = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        session_2
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        60
    );
    assert_eq!(
        live_2
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        60
    );

    // Run 3: simulate a v0.9.0 session.json (without reasoning_tokens_total) and verify --resume defaults to 0.
    let v090_dir = work.join("v090-session");
    fs::create_dir_all(&v090_dir).unwrap();
    fs::set_permissions(&v090_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let Json::Object(mut fields) = session_1 else {
        panic!("expected object");
    };
    fields.retain(|(k, _)| k != b"reasoning_tokens_total");
    let v090_bytes = Json::Object(fields).dump().unwrap();
    fs::write(v090_dir.join("session.json"), &v090_bytes).unwrap();
    fs::set_permissions(
        v090_dir.join("session.json"),
        fs::Permissions::from_mode(0o600),
    )
    .unwrap();

    let srv3 = MockServer::start(vec![MockReply::BufferedToolCallWithReasoning {
        call_id: "c2_v090".to_owned(),
        name: "save_note".to_owned(),
        arguments: ledger_args(
            "2",
            "二十一暦日での削除は短く検証手段を失うおそれがある。",
            "保存期間を一年とする。",
            &["C02.S1"],
        ),
        reasoning_tokens: 15,
    }]);
    let out3 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            v090_dir.to_str().unwrap(),
            "--port",
            &srv3.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "v0.9.0 resume failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let _ = srv3.finish();

    let live_3 = parse_json(&fs::read(v090_dir.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        live_3
            .find("reasoning_tokens_total")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        15
    );

    let _ = fs::remove_dir_all(&work);
}

fn make_test_docx(document_xml: &str) -> Vec<u8> {
    use tokspur_cli::review::deflate::deflate_raw_fixed;
    use tokspur_cli::review::ingest::crc32_ieee;

    let entry_name = b"word/document.xml";
    let raw = document_xml.as_bytes();
    let crc = crc32_ieee(raw);
    let deflated = deflate_raw_fixed(raw);
    let flags: u16 = 0x0008; // bit-3 data descriptor

    let mut buf = Vec::new();
    // Local file header with zeroed sizes/CRC (bit 3)
    buf.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
    buf.extend_from_slice(&20u16.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&8u16.to_le_bytes()); // method 8 = raw deflate
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(entry_name.len() as u16).to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(entry_name);
    buf.extend_from_slice(&deflated);
    // Data descriptor
    buf.extend_from_slice(&[0x50, 0x4b, 0x07, 0x08]);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf.extend_from_slice(&(deflated.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());

    let cd_offset = buf.len() as u32;
    // Central directory entry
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

    // EOCD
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

fn make_multipage_cjk_and_english_pdf() -> Vec<u8> {
    use tokspur_cli::review::deflate::compress_zlib_fixed;

    // Map 2-byte CIDs to UTF-16BE for:
    // Page 1: `第1条（検査）` + English sentence
    // Page 2: `第2条（保存）` + Japanese sentence `記録は五日で消す。`
    let cmap = b"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
8 beginbfchar
<0001> <7B2C>
<0002> <6761>
<0003> <FF08>
<0004> <691C>
<0005> <67FB>
<0006> <FF09>
<0007> <4FDD>
<0008> <5B58>
endbfchar
2 beginbfrange
<0010> <0011> <0031>
<0020> <0028> [<8A18> <9332> <306F> <4E94> <65E5> <3067> <6D88> <3059> <3002>]
endbfrange
endcmap";
    let cmap_z = compress_zlib_fixed(cmap);

    let p1 = b"BT
/F2 12 Tf
72 720 Td
<0001001000020003000400050006> Tj
/F1 11 Tf
0 -18 Td
[(Inspection) -250 (takes) -250 (five) -250 (calendar) -250 (days.)] TJ
ET";
    let p1_z = compress_zlib_fixed(p1);

    let p2 = b"BT
/F2 12 Tf
72 720 Td
<0001001100020003000700080006> Tj
0 -18 Td
<002000210022002300240025002600270028> Tj
ET";
    let p2_z = compress_zlib_fixed(p2);

    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");
    pdf.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
    pdf.extend_from_slice(
        b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >> endobj\n",
    );
    pdf.extend_from_slice(b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 7 0 R >> endobj\n");
    pdf.extend_from_slice(b"4 0 obj << /Type /Page /Parent 2 0 R /Contents 8 0 R >> endobj\n");
    pdf.extend_from_slice(
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n",
    );
    pdf.extend_from_slice(
        b"6 0 obj << /Type /Font /Subtype /Type0 /BaseFont /KozMin /Encoding /Identity-H /ToUnicode 9 0 R >> endobj\n",
    );
    for (oid, stream_bytes) in [(7u32, &p1_z), (8u32, &p2_z), (9u32, &cmap_z)] {
        pdf.extend_from_slice(
            format!(
                "{oid} 0 obj << /Filter /FlateDecode /Length {} >>\nstream\n",
                stream_bytes.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(stream_bytes);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    pdf.extend_from_slice(b"trailer << /Root 1 0 R >>\n%%EOF\n");
    pdf
}

#[test]
fn document_ingestion_markdown_text_and_resume_revision_reconciliation() {
    let work = clean_temp_dir("doc-md-txt-revise");
    let state_root = write_key_and_state(&work);

    // 1. Passing both --clauses and --document must fail usage check offline.
    let clauses_dummy = work.join("dummy.json");
    fs::write(&clauses_dummy, r#"[{"id":"1","title":"T","text":"Body."}]"#).unwrap();
    let md_path = work.join("agreement.md");
    let md_v1 = "\u{feff}# Cloud Services Agreement\r\n\r\n\
## 1. Service Availability\r\n\
1.1 Monthly uptime target is 99.0 per cent.\r\n\
(1) Planned maintenance is excluded.\r\n\r\n\
## 2. 記録保存\r\n\
計算記録は二十一暦日で削除する。\r\n";
    fs::write(&md_path, md_v1).unwrap();

    let both_err = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_dummy.to_str().unwrap(),
            "--document",
            md_path.to_str().unwrap(),
            "--session",
            work.join("both-err").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!both_err.status.success());
    assert!(String::from_utf8_lossy(&both_err.stderr).contains("not both"));

    // 2. Run --document agreement.md (v1) in --evidence-ledger mode.
    let srv1 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "md_c1_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "The 99.0 per cent monthly uptime target allows extended downtime.",
                "Raise the monthly uptime commitment to 99.9 per cent.",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "md_c2_v1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "二十一暦日での削除は短く監査記録を失うおそれがある。",
                "保存期間を一年間に延長する。",
                &["C02.S1"],
            ),
        },
    ]);
    let md_session = work.join("md-session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            md_path.to_str().unwrap(),
            "--session",
            md_session.to_str().unwrap(),
            "--language",
            "bilingual",
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "md review failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let _ = srv1.finish();

    let extracted =
        parse_json(&fs::read(md_session.join("clauses.extracted.json")).unwrap()).unwrap();
    let ext_arr = extracted.array().unwrap();
    assert_eq!(ext_arr.len(), 2);
    let prov1 = ext_arr[0].find("provenance").unwrap().unwrap();
    assert_eq!(
        prov1
            .find("source_format")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"markdown"
    );
    assert!(
        prov1
            .find("paragraph_start")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .is_ok()
    );

    let live1 = parse_json(&fs::read(md_session.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        live1
            .find("document_format")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"markdown"
    );

    // 3. Revise Clause 1 in agreement.md, leaving Clause 2 unchanged, and --resume --document agreement.md!
    let md_v2 = "# Cloud Services Agreement\n\n\
## 1. Service Availability\n\
1.1 Monthly uptime target is 99.5 per cent.\n\
(1) Emergency patching is also excluded.\n\n\
## 2. 記録保存\n\
計算記録は二十一暦日で削除する。\n";
    fs::write(&md_path, md_v2).unwrap();

    let srv2 = MockServer::start(vec![MockReply::SseToolCall {
        call_id: "md_c1_v2".to_owned(),
        name: "save_note".to_owned(),
        arguments: ledger_args(
            "1",
            "The 99.5 per cent uptime target and broad emergency patching exclusion weaken remedies.",
            "Set a 99.9 per cent commitment and cap excluded emergency maintenance hours.",
            &["C01.S1", "C01.S2"],
        ),
    }]);
    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            md_session.to_str().unwrap(),
            "--document",
            md_path.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "md revised resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let reqs2 = srv2.finish();
    assert_eq!(
        reqs2.len(),
        1,
        "only revised clause 1 should be re-reviewed"
    );

    // 4. Plain text (.txt) Japanese Kanji & fullwidth headings end-to-end.
    let txt_path = work.join("agreement.txt");
    fs::write(
        &txt_path,
        "第一条（受入検査）\n五暦日以内に異議がなければ合格とみなす。\n\n第２条（記録保存）\n計算記録は十四暦日で削除する。\n",
    )
    .unwrap();
    let srv_txt = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "txt_1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                "十営業日以内に延長する。",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "txt_2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "十四暦日での削除は短く検証手段を失うおそれがある。",
                "一年間の保存義務を定める。",
                &["C02.S1"],
            ),
        },
    ]);
    let txt_session = work.join("txt-session");
    let out_txt = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            txt_path.to_str().unwrap(),
            "--session",
            txt_session.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv_txt.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_txt.status.success(),
        "txt review failed: {}",
        String::from_utf8_lossy(&out_txt.stderr)
    );
    let _ = srv_txt.finish();
    let live_txt = parse_json(&fs::read(txt_session.join("live.json")).unwrap()).unwrap();
    assert_eq!(
        live_txt
            .find("document_format")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"text"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn document_ingestion_deflated_docx_and_flate_tounicode_pdf_end_to_end() {
    let work = clean_temp_dir("doc-docx-pdf");
    let state_root = write_key_and_state(&work);

    // 1. Real ZIP-deflated DOCX with bit-3 descriptor, <w:delText> & <w:instrText> excluded, Japanese + English articles!
    let docx_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Article 1: Service Levels</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t>Target availability is &#x39;9.1 per cent &amp; credits are capped.</w:t></w:r>
      <w:del><w:r><w:delText>Deleted 99.99 per cent guarantee must not appear.</w:delText></w:r></w:del>
      <w:r><w:instrText> DOCPROPERTY Secret </w:instrText></w:r>
    </w:p>
    <w:p><w:r><w:t>第2条（記録削除）</w:t></w:r></w:p>
    <w:p><w:r><w:t>ログは十暦日で削除する。</w:t></w:r></w:p>
  </w:body>
</w:document>"#;
    let docx_path = work.join("agreement.docx");
    fs::write(&docx_path, make_test_docx(docx_xml)).unwrap();

    let srv_docx = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "docx_c1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "The 99.1 per cent availability target and credit cap limit customer remedies.",
                "Increase availability to 99.9 per cent with uncapped termination rights for chronic outage.",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "docx_c2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "ログが十暦日で削除されるため障害調査ができないおそれがある。",
                "ログの保存期間を一年以上とする。",
                &["C02.S1"],
            ),
        },
    ]);
    let docx_session = work.join("docx-session");
    let out_docx = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            docx_path.to_str().unwrap(),
            "--session",
            docx_session.to_str().unwrap(),
            "--language",
            "bilingual",
            "--evidence-ledger",
            "--port",
            &srv_docx.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_docx.status.success(),
        "docx review failed: {}",
        String::from_utf8_lossy(&out_docx.stderr)
    );
    let _ = srv_docx.finish();

    let docx_extracted =
        parse_json(&fs::read(docx_session.join("clauses.extracted.json")).unwrap()).unwrap();
    let docx_arr = docx_extracted.array().unwrap();
    assert_eq!(docx_arr.len(), 2);
    let c1_text =
        std::str::from_utf8(docx_arr[0].find("text").unwrap().unwrap().string().unwrap()).unwrap();
    assert_eq!(
        c1_text,
        "Target availability is 99.1 per cent & credits are capped."
    );
    assert!(!c1_text.contains("Deleted"));

    // 2. Real multi-page FlateDecode + ToUnicode CMap PDF!
    let pdf_path = work.join("agreement.pdf");
    fs::write(&pdf_path, make_multipage_cjk_and_english_pdf()).unwrap();

    let srv_pdf = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "pdf_c1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "Five calendar days for inspection is too short for thorough verification.",
                "Extend the inspection period to ten business days.",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "pdf_c2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "記録が五日で消去されるため監査証跡が残らないおそれがある。",
                "記録の保存期間を一年間とする。",
                &["C02.S1"],
            ),
        },
    ]);
    let pdf_session = work.join("pdf-session");
    let out_pdf = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            pdf_path.to_str().unwrap(),
            "--session",
            pdf_session.to_str().unwrap(),
            "--language",
            "bilingual",
            "--evidence-ledger",
            "--port",
            &srv_pdf.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_pdf.status.success(),
        "pdf review failed: {}",
        String::from_utf8_lossy(&out_pdf.stderr)
    );
    let _ = srv_pdf.finish();

    let pdf_extracted =
        parse_json(&fs::read(pdf_session.join("clauses.extracted.json")).unwrap()).unwrap();
    let pdf_arr = pdf_extracted.array().unwrap();
    assert_eq!(pdf_arr.len(), 2);
    assert_eq!(
        pdf_arr[0]
            .find("provenance")
            .unwrap()
            .unwrap()
            .find("page_start")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        1
    );
    assert_eq!(
        pdf_arr[1]
            .find("provenance")
            .unwrap()
            .unwrap()
            .find("page_start")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        2
    );

    // 3. Encrypted and zero-text PDFs must fail offline with actionable errors.
    let enc_pdf_path = work.join("encrypted.pdf");
    fs::write(
        &enc_pdf_path,
        b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj\ntrailer << /Root 1 0 R /Encrypt 9 0 R >>\n%%EOF\n",
    )
    .unwrap();
    let enc_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            enc_pdf_path.to_str().unwrap(),
            "--session",
            work.join("enc-sess").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!enc_out.status.success());
    assert!(String::from_utf8_lossy(&enc_out.stderr).contains("encrypted PDF"));

    let empty_pdf_path = work.join("scanned.pdf");
    fs::write(
        &empty_pdf_path,
        b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n",
    )
    .unwrap();
    let empty_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--document",
            empty_pdf_path.to_str().unwrap(),
            "--session",
            work.join("empty-sess").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!empty_out.status.success());
    assert!(String::from_utf8_lossy(&empty_out.stderr).contains("no extractable text"));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn corpus_json_and_directory_multi_turn_lookup_budget_and_resume_persistence() {
    let work = clean_temp_dir("corpus-e2e");
    let state_root = write_key_and_state(&work);

    let clauses_path = work.join("clauses.json");
    let clause_1_text = "個人データの漏えいが発生したときは、乙は速やかに甲へ連絡する。";
    fs::write(
        &clauses_path,
        format!(r#"[{{"id":"1","title":"事故報告","text":"{clause_1_text}"}}]"#),
    )
    .unwrap();

    // 1. Colliding corpus ID `C01` must be rejected fast.
    let bad_corpus = work.join("bad_corpus.json");
    fs::write(
        &bad_corpus,
        r#"[{"id":"C01","title":"Bad","text":"Collides with contract clause prefix."}]"#,
    )
    .unwrap();
    let bad_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            bad_corpus.to_str().unwrap(),
            "--session",
            work.join("bad-corpus-sess").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    assert!(String::from_utf8_lossy(&bad_out.stderr).contains("invalid corpus document id"));

    // 2. Build a corpus directory containing sorted files (.md + .json), verifying auto S01 + explicit S02!
    let corpus_dir = work.join("corpus-dir");
    fs::create_dir_all(&corpus_dir).unwrap();
    let s01_text =
        "委託先は個人データの漏えい発覚から72時間以内に委託元へ書面で報告しなければならない。";
    fs::write(corpus_dir.join("01_breach_policy.md"), s01_text).unwrap();
    fs::write(
        corpus_dir.join("02_retention.json"),
        r#"{"documents":[{"id":"S02","title":"ログ保管基準","text":"監査ログは最低一年間保管しなければならない。"}]}"#,
    )
    .unwrap();

    // Configure rubric with max_reference_lookups_per_clause = 2 to test budget enforcement!
    let rubric_path = work.join("budget_rubric.json");
    fs::write(&rubric_path, r#"{"max_reference_lookups_per_clause": 2}"#).unwrap();

    // Server 1:
    // Turn 1: batched search_corpus + lookup_reference S01 in one assistant turn (2/2 budget)
    // Turn 2: SSE interrupted -> pauses mid-lookup with S01.P1 in pending_lookup!
    let srv1 = MockServer::start(vec![
        MockReply::SseBatchToolCalls(vec![
            (
                "call_search_1".to_owned(),
                "search_corpus".to_owned(),
                r#"{"query":"漏えい 72時間","limit":2}"#.to_owned(),
            ),
            (
                "call_lookup_s01".to_owned(),
                "lookup_reference".to_owned(),
                r#"{"reference_id":"S01"}"#.to_owned(),
            ),
        ]),
        MockReply::SseInterruptedError,
    ]);

    let session_dir = work.join("corpus-session");
    let out1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            corpus_dir.to_str().unwrap(),
            "--rubric",
            rubric_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv1.port.to_string(),
            "--max-rejections",
            "1",
        ])
        .output()
        .unwrap();
    assert!(!out1.status.success(), "expected pause after interrupt");
    let reqs1 = srv1.finish();
    assert_eq!(reqs1.len(), 2);
    // When corpus is active in evidence-ledger mode, tool_choice is "required" and parallel_tool_calls is true so batched read-only lookup tools are callable without SSE abort.
    assert_eq!(
        reqs1[0]
            .find("tool_choice")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"required"
    );
    assert!(
        reqs1[0]
            .find("parallel_tool_calls")
            .unwrap()
            .unwrap()
            .boolean()
            .unwrap()
    );
    assert!(session_dir.join("corpus.json").is_file());
    let pending = session_dir.join("session.json");
    let before = fs::read_to_string(&pending).unwrap();
    let altered = before.replace(r#""id": "S01.P1""#, r#""id": "S01.P8""#);
    assert_ne!(before, altered);
    fs::write(&pending, &altered).unwrap();
    let refused = tokspur_cmd()
        .arg("--state-root")
        .arg(&state_root)
        .args(["review", "--resume"])
        .arg(&session_dir)
        .output()
        .unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("pending evidence differs"));
    assert_eq!(fs::read_to_string(&pending).unwrap(), altered);
    fs::write(&pending, before).unwrap();

    // Server 2 (resumed WITHOUT passing --corpus or --rubric again — must reload from session_dir!):
    // Turn 1: attempts 3rd corpus call (exceeds budget 2!) -> receives budget error instructing save_note
    // Turn 2: attempts save_note citing unretrieved S02.P1 -> rejected
    // Turn 3: attempts save_note typing S01.P1 inline in prose -> rejected
    // Turn 4: valid save_note citing ["C01.S1", "S01.P1"] -> succeeds!
    let srv2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "call_over_budget".to_owned(),
            name: "lookup_reference".to_owned(),
            arguments: r#"{"reference_id":"S02"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "call_unretrieved".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "速やかにという通知期限では不十分である。",
                "72時間以内の書面通知義務を定める。",
                &["C01.S1", "S02.P1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "call_inline_ref".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "基準S01.P1の72時間報告義務に比べて速やかにという規定は曖昧である。",
                "72時間以内の書面通知義務を定める。",
                &["C01.S1", "S01.P1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "call_valid_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "通知期限が速やかにとしか定められておらず、発覚から72時間以内の書面報告基準を満たさないおそれがある。",
                "発覚から72時間以内に甲へ書面で報告する義務を定める。",
                &["C01.S1", "S01.P1"],
            ),
        },
    ]);

    let out2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            session_dir.to_str().unwrap(),
            "--port",
            &srv2.port.to_string(),
            "--max-rejections",
            "5",
        ])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "corpus resume failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let _ = srv2.finish();

    // Verify both C01.S1 and S01.P1 citations are verified byte-for-byte in notes.json!
    let notes_doc = parse_json(&fs::read(session_dir.join("notes.json")).unwrap()).unwrap();
    let notes_arr = notes_doc.find("clauses").unwrap().unwrap().array().unwrap();
    assert_eq!(notes_arr.len(), 1);
    let citations = notes_arr[0]
        .find("citations")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(citations.len(), 2);
    assert_eq!(
        citations[0].find("id").unwrap().unwrap().string().unwrap(),
        b"C01.S1"
    );
    assert_eq!(
        citations[1].find("id").unwrap().unwrap().string().unwrap(),
        b"S01.P1"
    );
    assert_eq!(
        citations[1]
            .find("source_id")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"S01"
    );
    let s01_start = usize::try_from(
        citations[1]
            .find("byte_start")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
    )
    .unwrap();
    let s01_end = usize::try_from(
        citations[1]
            .find("byte_end")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(&s01_text[s01_start..s01_end], s01_text);

    // Verify live.json records corpus_sha256, rubric_sha256, and origin="corpus" lookup receipt!
    let live_doc = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert!(
        live_doc
            .find("corpus_sha256")
            .unwrap()
            .unwrap()
            .string()
            .is_ok()
    );
    assert!(
        live_doc
            .find("rubric_sha256")
            .unwrap()
            .unwrap()
            .string()
            .is_ok()
    );
    let lookups = live_doc.find("lookups").unwrap().unwrap().array().unwrap();
    assert!(lookups.iter().any(|l| {
        l.find("origin").unwrap().unwrap().string().unwrap() == b"corpus"
            && l.find("reference_id").unwrap().unwrap().string().unwrap() == b"S01"
    }));

    // Also verify --corpus <corpus.json> single-file loading works end-to-end!
    let corpus_json_file = work.join("single_corpus.json");
    fs::write(
        &corpus_json_file,
        format!(r#"[{{"id":"S01","title":"事故報告基準","text":"{s01_text}"}}]"#),
    )
    .unwrap();
    let srv3 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "s3_look".to_owned(),
            name: "lookup_reference".to_owned(),
            arguments: r#"{"reference_id":"S01"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "s3_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "速やかにという規定では72時間以内の書面報告基準を満たさないおそれがある。",
                "72時間以内の書面報告を明記する。",
                &["C01.S1", "S01.P1"],
            ),
        },
    ]);
    let json_corpus_sess = work.join("json-corpus-session");
    let out3 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            corpus_json_file.to_str().unwrap(),
            "--session",
            json_corpus_sess.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv3.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out3.status.success(),
        "json corpus review failed: {}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let _ = srv3.finish();

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn rubric_custom_prompt_acronyms_guard_toggles_forbid_phrases_and_unknown_key_error() {
    let work = clean_temp_dir("rubric-e2e");
    let state_root = write_key_and_state(&work);

    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[
          {"id":"1","title":"Indemnity and Escrow","text":"The Customer indemnifies the Supplier for third-party claims and deposits runbooks with an escrow agent."},
          {"id":"2","title":"認証基盤","text":"乙は認証基盤を運用しログを記録する。"}
        ]"#,
    )
    .unwrap();

    // 1. Unknown rubric key must fail fast offline.
    let bad_rubric = work.join("bad_rubric.json");
    fs::write(&bad_rubric, r#"{"role":"buyer","invented_key":true}"#).unwrap();
    let bad_out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--rubric",
            bad_rubric.to_str().unwrap(),
            "--session",
            work.join("bad-rubric-sess").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    assert!(
        String::from_utf8_lossy(&bad_out.stderr).contains("unknown rubric field 'invented_key'")
    );

    // 2. Valid domain rubric with custom introduction, required_checks, allowed_acronyms,
    // selective guard toggles, and forbid_phrases.
    let rubric_path = work.join("security_rubric.json");
    fs::write(
        &rubric_path,
        r#"{
          "name": "eu-cloud-security",
          "role": "security_compliance",
          "introduction": "Audit this cloud agreement for regulatory compliance.",
          "required_checks": [
            "Verify liability cap applicability",
            "Verify identity assurance standards"
          ],
          "allowed_acronyms": ["eIDAS", "k8s", "SOC2"],
          "guards": {
            "guard_prose": true,
            "require_express_cap_for_unlimited": false,
            "forbid_fault_attribution": true,
            "require_express_authority": false,
            "forbid_phrases": ["market standard", "業界標準"]
          }
        }"#,
    )
    .unwrap();

    // Turn 1 (Clause 1, English): contains forbidden phrase "Market Standard" -> rejected!
    // Turn 2 (Clause 1, English): asserts uncapped indemnity & Supplier escrow choice -> accepted because
    //   `require_express_cap_for_unlimited: false` and `require_express_authority: false`!
    // Turn 3 (Clause 2, Japanese): contains ordinary stray word "against" -> rejected because `guard_prose: true`!
    // Turn 4 (Clause 2, Japanese): contains `eIDAS`, `k8s`, `SOC2` -> accepted via `allowed_acronyms`!
    let srv = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "r_c1_forbid".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "This indemnity deviates from Market Standard practice.",
                "Add a liability cap.",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "r_c1_ok".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "The indemnity is uncapped and the Supplier chooses the escrow agent.",
                "Subject the indemnity to an aggregate cap and require mutual escrow selection.",
                &["C01.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "r_c2_stray".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "ログ基盤のリスクagainst比較して保存期間が不明である。",
                "保存期間を定める。",
                &["C02.S1"],
            ),
        },
        MockReply::SseToolCall {
            call_id: "r_c2_ok".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "2",
                "eIDASおよびSOC2監査に対応したk8s基盤のログ保存期間が明記されていない。",
                "eIDASおよびSOC2要件を満たす一年以上のログ保存義務を定める。",
                &["C02.S1"],
            ),
        },
    ]);

    let session_dir = work.join("rubric-session");
    let out = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--rubric",
            rubric_path.to_str().unwrap(),
            "--session",
            session_dir.to_str().unwrap(),
            "--language",
            "bilingual",
            "--evidence-ledger",
            "--port",
            &srv.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rubric review failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let reqs = srv.finish();
    assert_eq!(reqs.len(), 4);

    // Verify system prompt includes custom introduction, role, and required_checks!
    let sys_msg = std::str::from_utf8(
        reqs[0].find("messages").unwrap().unwrap().array().unwrap()[0]
            .find("content")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
    )
    .unwrap();
    assert!(sys_msg.contains("Audit this cloud agreement for regulatory compliance."));
    assert!(sys_msg.contains("security_compliance"));
    assert!(sys_msg.contains("Verify liability cap applicability"));
    assert!(sys_msg.contains("Verify identity assurance standards"));

    let session_doc = parse_json(&fs::read(session_dir.join("session.json")).unwrap()).unwrap();
    assert_eq!(
        session_doc
            .find("rubric")
            .unwrap()
            .unwrap()
            .find("name")
            .unwrap()
            .unwrap()
            .string()
            .unwrap(),
        b"eu-cloud-security"
    );
    let live_doc = parse_json(&fs::read(session_dir.join("live.json")).unwrap()).unwrap();
    assert!(
        live_doc
            .find("rubric_sha256")
            .unwrap()
            .unwrap()
            .string()
            .is_ok()
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn corpus_works_in_stock_mode_and_reconciles_corpus_revisions_on_resume() {
    let work = clean_temp_dir("corpus-stock-and-revise");
    let state_root = write_key_and_state(&work);

    let clauses_path = work.join("clauses.json");
    fs::write(
        &clauses_path,
        r#"[{"id":"1","title":"Data Protection","text":"The Supplier shall report security incidents promptly."}]"#,
    )
    .unwrap();

    let corpus_path = work.join("corpus.json");
    fs::write(
        &corpus_path,
        r#"[{"id":"S01","title":"Incident Standard","text":"Incidents must be reported in writing within 72 hours."}]"#,
    )
    .unwrap();

    // 1. Stock mode with --corpus exposes lookup_clause, search_corpus, lookup_reference, and save_note.
    let budget = work.join("stock-policy.json");
    fs::write(&budget, r#"{"max_reference_lookups_per_clause":2}"#).unwrap();
    let srv_stock = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "st_look_c1".to_owned(),
            name: "lookup_clause".to_owned(),
            arguments: r#"{"clause_id":"1"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "st_search".to_owned(),
            name: "search_corpus".to_owned(),
            arguments: r#"{"query":"72 hours"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "st_ref".to_owned(),
            name: "lookup_reference".to_owned(),
            arguments: r#"{"reference_id":"S01"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "st_repeat".into(), name: "lookup_clause".into(), arguments: r#"{"clause_id":"1"}"#.into(),
        },
        MockReply::SseToolCall {
            call_id: "st_excess".into(), name: "lookup_reference".into(), arguments: r#"{"reference_id":"S01"}"#.into(),
        },
        MockReply::SseToolCall {
            call_id: "st_save".to_owned(),
            name: "save_note".to_owned(),
            arguments: r#"{"clause_id":"1","risk":"high","body":"Prompt reporting lacks the 72-hour written requirement in S01."}"#.to_owned(),
        },
    ]);
    let stock_session = work.join("stock-corpus-session");
    let out_stock = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            corpus_path.to_str().unwrap(),
            "--rubric",
            budget.to_str().unwrap(),
            "--session",
            stock_session.to_str().unwrap(),
            "--port",
            &srv_stock.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_stock.status.success(),
        "stock corpus review failed: {}",
        String::from_utf8_lossy(&out_stock.stderr)
    );
    let requests = srv_stock.finish();
    assert_eq!(requests.len(), 6);
    assert!(requests.iter().all(|req| {
        req.find("parallel_tool_calls")
            .unwrap()
            .unwrap()
            .boolean()
            .unwrap()
    }));
    let session = fs::read_to_string(stock_session.join("session.json")).unwrap();
    assert!(session.contains("Reference lookup limit (2) reached"));

    // 2. Evidence-ledger session citing S01.P1, followed by --resume --corpus <revised> invalidating the stale citation!
    let srv_led1 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "led_ref1".to_owned(),
            name: "lookup_reference".to_owned(),
            arguments: r#"{"reference_id":"S01"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "led_save1".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "Prompt reporting omits the 72-hour written reporting deadline.",
                "Require written incident notification within 72 hours.",
                &["C01.S1", "S01.P1"],
            ),
        },
    ]);
    let led_session = work.join("ledger-corpus-session");
    let out_led1 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--clauses",
            clauses_path.to_str().unwrap(),
            "--corpus",
            corpus_path.to_str().unwrap(),
            "--session",
            led_session.to_str().unwrap(),
            "--evidence-ledger",
            "--port",
            &srv_led1.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(out_led1.status.success());
    let _ = srv_led1.finish();

    // Revise S01 text -> --resume --corpus corpus.json must invalidate Clause 1's note and re-verify against revised S01!
    let s01_v2 = "Incidents must be reported in writing within 24 hours of detection.";
    fs::write(
        &corpus_path,
        format!(r#"[{{"id":"S01","title":"Incident Standard","text":"{s01_v2}"}}]"#),
    )
    .unwrap();

    let srv_led2 = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "led_ref2".to_owned(),
            name: "lookup_reference".to_owned(),
            arguments: r#"{"reference_id":"S01"}"#.to_owned(),
        },
        MockReply::SseToolCall {
            call_id: "led_save2".to_owned(),
            name: "save_note".to_owned(),
            arguments: ledger_args(
                "1",
                "Prompt reporting omits the 24-hour written reporting deadline.",
                "Require written incident notification within 24 hours of detection.",
                &["C01.S1", "S01.P1"],
            ),
        },
    ]);
    let out_led2 = tokspur_cmd()
        .args([
            "--state-root",
            state_root.to_str().unwrap(),
            "review",
            "--resume",
            led_session.to_str().unwrap(),
            "--corpus",
            corpus_path.to_str().unwrap(),
            "--port",
            &srv_led2.port.to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_led2.status.success(),
        "corpus revision resume failed: {}",
        String::from_utf8_lossy(&out_led2.stderr)
    );
    let _ = srv_led2.finish();

    let notes_v2 = parse_json(&fs::read(led_session.join("notes.json")).unwrap()).unwrap();
    let cits = notes_v2.find("clauses").unwrap().unwrap().array().unwrap()[0]
        .find("citations")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(
        cits[1].find("quote").unwrap().unwrap().string().unwrap(),
        s01_v2.as_bytes()
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn invalid_revision_and_inconsistent_ledger_leave_the_checkpoint_intact() {
    let work = clean_temp_dir("review-integrity");
    let state_root = write_key_and_state(&work);
    let session = work.join("out");
    let policy = work.join("policy.txt");
    let rubric = work.join("rubric.json");
    let document = work.join("terms.md");
    fs::write(&policy, "Written notice is required within 72 hours.").unwrap();
    fs::write(
        &rubric,
        r#"{"guards":{"require_express_cap_for_unlimited":true}}"#,
    )
    .unwrap();
    fs::write(
        &document,
        "# Agreement\r\n\r\n## First\r\n\r\nNotice is required.",
    )
    .unwrap();
    let server = MockServer::start(vec![
        MockReply::SseToolCall {
            call_id: "read".into(),
            name: "lookup_reference".into(),
            arguments: r#"{"reference_id":"S01"}"#.into(),
        },
        MockReply::SseToolCall {
            call_id: "save".into(),
            name: "save_note".into(),
            arguments: ledger_args(
                "1",
                "The clause omits the policy deadline.",
                "Require written notice within 72 hours.",
                &["C01.S1", "S01.P1"],
            ),
        },
    ]);
    let mut start = tokspur_cmd();
    let result = start
        .arg("--state-root")
        .arg(&state_root)
        .args(["review", "--evidence-ledger", "--document"])
        .arg(&document)
        .arg("--session")
        .arg(&session)
        .arg("--corpus")
        .arg(&policy)
        .arg("--rubric")
        .arg(&rubric)
        .arg("--port")
        .arg(server.port.to_string())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(server.finish().len(), 2);
    let resume = || {
        let mut command = tokspur_cmd();
        command
            .arg("--state-root")
            .arg(&state_root)
            .args(["review", "--resume"])
            .arg(&session);
        command
    };
    let snapshot = || {
        [
            "session.json",
            "corpus.json",
            "clauses.extracted.json",
            "notes.json",
            "notes.md",
            "live.json",
        ]
        .map(|name| fs::read(session.join(name)).unwrap())
    };
    let original = snapshot();
    let invalid = work.join("invalid.pdf");
    fs::write(&invalid, "invalid").unwrap();
    fs::write(&policy, "Updated policy.").unwrap();
    let failed = resume()
        .arg("--corpus")
        .arg(&policy)
        .arg("--document")
        .arg(&invalid)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert_eq!(original, snapshot());

    // Both files fit their individual input limits. Their serialised
    // checkpoints exceed the limits used by a subsequent plain resume.
    let large = work.join("large.txt");
    for (document_path, corpus_path, words) in
        [(&large, &policy, 1_200_000), (&document, &large, 1_677_680)]
    {
        fs::write(&large, "word ".repeat(words)).unwrap();
        let failed = resume()
            .arg("--corpus")
            .arg(corpus_path)
            .arg("--document")
            .arg(document_path)
            .output()
            .unwrap();
        let message = String::from_utf8_lossy(&failed.stderr);
        assert!(
            !failed.status.success() && message.contains("byte limit"),
            "{message}"
        );
        assert!(original == snapshot());
    }

    let file = session.join("session.json");
    for (path, value) in [
        (
            "rubric/guards/require_express_cap_for_unlimited",
            Json::from(false),
        ),
        ("notes/0/body", Json::from("Edited note")),
        ("notes/0/citations/1/quote", Json::from("Edited quote")),
        ("notes/0/citations/1/byte_end", Json::integer(3)),
        ("notes/0/citations/1/span_sha256", Json::from("edited")),
        ("notes/0/findings/0/evidence_ids/1", Json::from("S01.P9")),
        ("lookups/1/text_sha256", Json::from("edited")),
        ("lookups/1/turn", Json::integer(3)),
    ] {
        let mut json = parse_json(&original[0]).unwrap();
        let mut item = &mut json;
        for component in path.split('/') {
            item = match item {
                Json::Object(fields) => {
                    &mut fields
                        .iter_mut()
                        .find(|(name, _)| name.as_slice() == component.as_bytes())
                        .unwrap()
                        .1
                }
                Json::Array(values) => &mut values[component.parse::<usize>().unwrap()],
                _ => unreachable!(),
            };
        }
        *item = value;
        fs::write(&file, json.dump().unwrap()).unwrap();
        assert!(!resume().output().unwrap().status.success(), "{path}");
        fs::write(&file, &original[0]).unwrap();
        assert_eq!(original, snapshot(), "{path}");
    }
    assert!(resume().output().unwrap().status.success());
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn revised_earlier_clause_displaces_pending_lookup() {
    let work = clean_temp_dir("review-pending");
    let state_root = write_key_and_state(&work);
    let document = work.join("agreement.md");
    let session = work.join("out");
    let text =
        "# Agreement\n\n## First\n\nNotice is required.\n\n## Second\n\nLogs must be retained.";
    fs::write(&document, text).unwrap();
    let save = |id: &str| MockReply::SseToolCall {
        call_id: format!("save-{id}"),
        name: "save_note".into(),
        arguments: ledger_args(
            id,
            "The clause lacks a deadline.",
            "Specify a deadline.",
            &[&format!("C0{id}.S1")],
        ),
    };
    for (initial, replies) in [
        (true, vec![save("1"), MockReply::SseInterruptedError]),
        (false, vec![save("1"), save("2")]),
    ] {
        let server = MockServer::start(replies);
        let mut cmd = tokspur_cmd();
        cmd.arg("--state-root").arg(&state_root).arg("review");
        if initial {
            cmd.args(["--evidence-ledger", "--session"]).arg(&session);
        } else {
            fs::write(&document, text.replace("Notice is", "Written notice is")).unwrap();
            cmd.arg("--resume").arg(&session);
        }
        let out = cmd
            .arg("--document")
            .arg(&document)
            .arg("--port")
            .arg(server.port.to_string())
            .output()
            .unwrap();
        assert_eq!(
            out.status.success(),
            !initial,
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(server.finish().len(), 2);
    }
    let notes = parse_json(&fs::read(session.join("notes.json")).unwrap()).unwrap();
    assert_eq!(
        notes
            .find("clauses")
            .unwrap()
            .unwrap()
            .array()
            .unwrap()
            .len(),
        2
    );
    assert!(
        fs::read_to_string(session.join("notes.md"))
            .unwrap()
            .contains("Written notice is required.")
    );
    fs::remove_dir_all(work).unwrap();
}

#[test]
fn reverting_a_corpus_restores_evidence_and_keeps_the_spent_allowance() {
    for ledger in [true, false] {
        let work = clean_temp_dir(if ledger {
            "revert-ledger"
        } else {
            "revert-stock"
        });
        let root = write_key_and_state(&work);
        let session = work.join("out");
        let checkpoint = session.join("session.json");
        let agreement = work.join("agreement.txt");
        let policy = work.join("policy.txt");
        let budget = work.join("budget.json");
        fs::write(&agreement, "Notice is required.").unwrap();
        fs::write(&budget, r#"{"max_reference_lookups_per_clause":2}"#).unwrap();
        let run = |server: MockServer, new_session: bool, text: Option<&str>| {
            let mut cmd = tokspur_cmd();
            cmd.arg("--state-root").arg(&root).arg("review").args([
                "--port",
                &server.port.to_string(),
                "--max-rejections",
                "1",
            ]);
            if new_session {
                cmd.arg("--session")
                    .arg(&session)
                    .arg("--document")
                    .arg(&agreement)
                    .arg("--rubric")
                    .arg(&budget)
                    .args(["--language", "english"]);
                if ledger {
                    cmd.arg("--evidence-ledger");
                }
            } else {
                cmd.arg("--resume").arg(&session);
            }
            if let Some(contents) = text {
                fs::write(&policy, contents).unwrap();
                cmd.arg("--corpus").arg(&policy);
            }
            let result = cmd.output().unwrap();
            let requests = server.finish();
            assert!(
                !requests.is_empty(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            result.status.success()
        };
        let mut calls = Vec::new();
        if !ledger {
            calls.push(MockReply::SseToolCall {
                call_id: "start".into(),
                name: "lookup_clause".into(),
                arguments: r#"{"clause_id":"1"}"#.into(),
            });
        }
        calls.push(MockReply::SseBatchToolCalls(vec![
            (
                "q".into(),
                "search_corpus".into(),
                r#"{"query":"notice"}"#.into(),
            ),
            (
                "r".into(),
                "lookup_reference".into(),
                r#"{"reference_id":"S01"}"#.into(),
            ),
        ]));
        if !ledger {
            calls.push(MockReply::SseToolCall {
                call_id: "repeat".into(),
                name: "lookup_clause".into(),
                arguments: r#"{"clause_id":"1"}"#.into(),
            });
        }
        calls.push(MockReply::SseInterruptedError);
        let original = "Provide written notice.";
        assert!(!run(MockServer::start(calls), true, Some(original)));
        // Neither a corpus call nor a later re-read can become the
        // boundary of the spent allowance, even with a reset counter.
        let raw = fs::read_to_string(&checkpoint).unwrap();
        let active = if ledger { "ledger-lookup-1" } else { "start" };
        for forged in ["q", "r", "repeat"] {
            let edited = raw.replace(
                &format!(r#""call_id": "{active}""#),
                &format!(r#""call_id": "{forged}""#),
            );
            assert_ne!(raw, edited);
            let edited = edited.replace(r#""reference_lookups": 2"#, r#""reference_lookups": 0"#);
            fs::write(&checkpoint, &edited).unwrap();
            let result = tokspur_cmd()
                .arg("--state-root")
                .arg(&root)
                .args(["review", "--resume"])
                .arg(&session)
                .output()
                .unwrap();
            assert!(!result.status.success());
            let error = String::from_utf8_lossy(&result.stderr);
            assert!(
                error.contains("invalid pending corpus lookup history"),
                "{error}"
            );
            assert_eq!(fs::read_to_string(&checkpoint).unwrap(), edited);
        }
        fs::write(&checkpoint, raw).unwrap();
        for (text, expected) in [("Log all calls.", false), (original, true)] {
            assert!(!run(
                MockServer::start(vec![MockReply::SseInterruptedError]),
                false,
                Some(text)
            ));
            let raw = fs::read_to_string(&checkpoint).unwrap();
            let json = parse_json(raw.as_bytes()).unwrap();
            let pending = json.find("pending_lookup").unwrap().unwrap();
            assert_eq!(
                pending
                    .find("reference_lookups")
                    .unwrap()
                    .unwrap()
                    .unsigned_integer()
                    .unwrap(),
                2
            );
            let spans = pending.find("spans").unwrap().unwrap().array().unwrap();
            assert_eq!(spans.len(), if expected { 2 } else { 1 });
            // A missing or lowered counter must not restore either spent tool call.
            let changed = if ledger {
                raw.replace(r#""reference_lookups": 2,"#, "")
            } else {
                raw.replace(r#""reference_lookups": 2"#, r#""reference_lookups": 0"#)
            };
            assert_ne!(raw, changed);
            fs::write(&checkpoint, changed).unwrap();
        }
        let excess = MockReply::SseToolCall {
            call_id: "over".into(),
            name: "search_corpus".into(),
            arguments: r#"{"query":"notice"}"#.into(),
        };
        assert!(!run(MockServer::start(vec![excess]), false, None));
        let raw = fs::read_to_string(&checkpoint).unwrap();
        assert!(raw.contains("Reference lookup limit (2) reached"));
        let save = MockReply::SseToolCall {
            call_id: "save".into(),
            name: "save_note".into(),
            arguments: if ledger {
                ledger_args(
                    "1",
                    "The delivery method is unclear.",
                    "Require written notice.",
                    &["C01.S1", "S01.P1"],
                )
            } else {
                r#"{"clause_id":"1","risk":"medium","body":"Require written notice."}"#.into()
            },
        };
        assert!(run(MockServer::start(vec![save]), false, None));
        fs::remove_dir_all(work).unwrap();
    }
}

#[test]
fn third_dispute_commits_after_restart_and_skips_priorities() {
    let root = clean_temp_dir("third-dispute");
    let state = write_key_and_state(&root);
    let dir = root.join("session");
    let path = root.join("clauses.json");
    fs::write(
        &path,
        r#"[{"id":"1","title":"Fees","text":"The customer pays on demand."}]"#,
    )
    .unwrap();
    let draft = |n| MockReply::SseToolCall {
        call_id: format!("s{n}"),
        name: "save_note".into(),
        arguments: ledger_args(
            "1",
            "Payment on demand could reduce cash reserves.",
            "Allow a thirty-day payment period.",
            &["C01.S1"],
        ),
    };
    let verifier = MockReply::SseToolCall {
        call_id: "v".into(),
        name: "verify_claims".into(),
        arguments: r#"{"v0":"contradicted"}"#.into(),
    };
    let first = MockServer::start(vec![
        MockReply::Capabilities(true),
        draft(1),
        verifier,
        draft(2),
    ]);
    let mut cmd = tokspur_cmd();
    cmd.arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--port",
            &first.port.to_string(),
            "--verify-claims=auto",
            "--evidence-ledger",
            "--max-rejections",
            "2",
            "--session",
        ])
        .arg(&dir)
        .arg("--clauses")
        .arg(&path);
    let out = cmd.output().unwrap();
    assert!(!out.status.success());
    let req = first.finish();
    assert_eq!(req.len(), 3, "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(
        req[1].find("max_tokens").unwrap(),
        Some(&Json::integer(384))
    );
    assert!(req[1].find("reasoning_effort").unwrap().is_none());
    let second = MockServer::start(vec![MockReply::Capabilities(true), draft(3)]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args(["review", "--port", &second.port.to_string(), "--resume"])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(second.finish().len(), 1);
    let notes = parse_json(&fs::read(dir.join("notes.json")).unwrap()).unwrap();
    assert!(
        notes
            .find("priorities")
            .unwrap()
            .unwrap()
            .array()
            .unwrap()
            .is_empty()
    );
    assert!(
        fs::read_to_string(dir.join("notes.md"))
            .unwrap()
            .contains("[要確認]")
    );
    let checkpoint = parse_json(&fs::read(dir.join("session.json")).unwrap()).unwrap();
    assert_eq!(
        checkpoint.find("turns_completed").unwrap(),
        Some(&Json::integer(3))
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn cancellation_closes_socket_and_omits_the_ephemeral_retry() {
    let root = clean_temp_dir("review-cancel");
    let state = write_key_and_state(&root);
    let dir = root.join("session");
    let path = root.join("clauses.json");
    fs::write(
        &path,
        r#"[{"id":"1","title":"Payments","text":"All fees are due immediately."}]"#,
    )
    .unwrap();
    let srv = MockServer::start(vec![
        MockReply::Loop,
        MockReply::SseToolCall {
            call_id: "s".into(),
            name: "save_note".into(),
            arguments: r#"{"clause_id":"1","findings":[]}"#.into(),
        },
    ]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--port",
            &srv.port.to_string(),
            "--seed",
            "22",
            "--evidence-ledger",
            "--session",
        ])
        .arg(&dir)
        .arg("--clauses")
        .arg(path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let requests = srv.finish();
    assert_eq!(requests[1].find("seed").unwrap(), Some(&Json::integer(23)));
    let text = fs::read_to_string(dir.join("session.json")).unwrap();
    assert!(!text.contains("albaed") && !text.contains("Stop repeating"));
    assert!(text.contains("repetition_cancelled"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn internal_evidence_requires_the_primary_and_uncited_definitions_reopen_dependent_notes() {
    let root = clean_temp_dir("related-contract");
    let state = write_key_and_state(&root);
    let dir = root.join("session");
    let path = root.join("clauses.json");
    let input = r#"[{"id":"1","title":"Definitions","text":"A day is a business day."},{"id":"2","title":"Payment","text":"Payment is subject to Article 5."},{"id":"3","title":"Article 5 Fees","text":"Payment falls due within a day."}]"#;
    fs::write(&path, input).unwrap();
    let draft = |n: &str, args: String| MockReply::SseToolCall {
        call_id: n.into(),
        name: "save_note".into(),
        arguments: args,
    };
    let empty = |id: &str| draft(id, format!(r#"{{"clause_id":"{id}","findings":[]}}"#));
    let issue = |ids: &[&str]| {
        ledger_args(
            "2",
            "Article 5 leaves little time for payment.",
            "Allow ten days for payment.",
            ids,
        )
    };
    let run = |srv: MockServer, resume: bool| {
        let mut cmd = tokspur_cmd();
        cmd.arg("--state-root")
            .arg(&state)
            .args(["review", "--port", &srv.port.to_string(), "--clauses"])
            .arg(&path);
        if resume {
            cmd.arg("--resume");
        } else {
            cmd.args(["--evidence-ledger", "--session"]);
        }
        let out = cmd.arg(&dir).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        srv.finish()
    };
    let valid = || draft("ok", issue(&["C02.S1", "C03.S1"]));
    let first = run(
        MockServer::start(vec![
            empty("1"),
            draft("bad", issue(&["C03.S1"])),
            valid(),
            empty("3"),
        ]),
        false,
    );
    assert_eq!(first.len(), 4);
    let request = String::from_utf8(first[2].dump().unwrap()).unwrap();
    assert!(request.contains("cite the primary") && request.contains("Related contract evidence"));
    fs::write(&path, input.replace("business", "calendar")).unwrap();
    let second = run(
        MockServer::start(vec![empty("1"), valid(), empty("3")]),
        true,
    );
    assert_eq!(second.len(), 3);
    let checkpoint = fs::read_to_string(dir.join("session.json")).unwrap();
    assert!(checkpoint.contains("contract_refs") && checkpoint.contains("extractor_schema"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn verification_modes_preserve_drafting_history_and_repair_only_when_permitted() {
    for mode in ["audit", "deferred", "ambiguous", "missing"] {
        let root = clean_temp_dir(mode);
        let state = write_key_and_state(&root);
        let dir = root.join("session");
        let path = root.join("clauses.json");
        fs::write(
            &path,
            r#"[{"id":"1","title":"Notice","text":"Only written notices are valid."}]"#,
        )
        .unwrap();
        let call = |id: &str, name: &str, args: &str| MockReply::SseToolCall {
            call_id: id.into(),
            name: name.into(),
            arguments: args.into(),
        };
        let draft = call(
            "draft",
            "save_note",
            &ledger_args(
                "1",
                "Written notice may delay receipt.",
                "Permit notice by email.",
                &["C01.S1"],
            ),
        );
        let verdict = |code: &str| call("v", "verify_claims", &format!(r#"{{"v0":"{code}"}}"#));
        let mut script = vec![];
        if mode == "missing" {
            script.push(MockReply::Capabilities(false));
        }
        script.push(draft);
        match mode {
            "audit" => script.push(verdict("contradicted")),
            "deferred" => {
                script.push(verdict("missing"));
                script.push(call(
                    "fix",
                    "save_note",
                    r#"{"clause_id":"1","findings":[]}"#,
                ));
            }
            "ambiguous" => {
                script.push(verdict("ambiguous"));
                script.push(verdict("ambiguous"));
            }
            _ => {
                script.push(verdict("invalid"));
                script.push(verdict("invalid"));
            }
        }
        let srv = MockServer::start(script);
        let flag = match mode {
            "audit" => "--verify-claims=audit",
            "missing" => "--verify-claims=auto",
            _ => "--verify-claims",
        };
        let out = tokspur_cmd()
            .arg("--state-root")
            .arg(&state)
            .args([
                "review",
                "--port",
                &srv.port.to_string(),
                flag,
                "--evidence-ledger",
                "--session",
            ])
            .arg(&dir)
            .arg("--clauses")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let requests = srv.finish();
        assert_eq!(requests.len(), if mode == "audit" { 2 } else { 3 });
        let check = String::from_utf8(requests[1].dump().unwrap()).unwrap();
        assert!(check.contains("Written notice may delay receipt.") && check.contains("v5"));
        assert!(!check.contains("Permit notice by email.") && !check.contains("sha256"));
        if mode == "deferred" {
            let repair = String::from_utf8(requests[2].dump().unwrap()).unwrap();
            assert!(repair.contains("Permit notice by email.") && repair.contains("C01.S1"));
        }
        let json = |file: &str| parse_json(&fs::read(dir.join(file)).unwrap()).unwrap();
        let checkpoint = json("session.json");
        assert_eq!(
            checkpoint.find("turns_completed").unwrap(),
            Some(&Json::integer(1))
        );
        let live = json("live.json");
        assert_eq!(
            live.find("repair_requests").unwrap(),
            Some(&Json::integer(u64::from(mode == "deferred")))
        );
        assert!(
            !String::from_utf8(
                checkpoint
                    .find("messages")
                    .unwrap()
                    .unwrap()
                    .dump()
                    .unwrap()
            )
            .unwrap()
            .contains("verify_claims")
        );
        let md = fs::read_to_string(dir.join("notes.md")).unwrap();
        match mode {
            "audit" => assert!(md.contains("[要確認]")),
            "deferred" => assert!(!md.contains("Written notice may delay receipt.")),
            _ => assert!(md.contains("[inconclusive]")),
        }
        let out = tokspur_cmd()
            .arg("--state-root")
            .arg(&state)
            .args(["review", "--resume"])
            .arg(&dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn japanese_ledger_requires_source_for_rare_simplified_variant() {
    for (label, party) in [("rare-variant", "甲社"), ("cited-variant", "异社")] {
        let root = clean_temp_dir(label);
        let state = write_key_and_state(&root);
        let dir = root.join("session");
        let path = root.join("clauses.json");
        fs::write(&path,format!(r#"[{{"id":"1","title":"受入検査","text":"{party}が五暦日以内に異議を出さなければ合格とみなす。"}}]"#)).unwrap();
        let save = |id: &str, replacement: &str| MockReply::SseToolCall {
            call_id: id.into(),
            name: "save_note".into(),
            arguments: ledger_args(
                "1",
                "五暦日の検査期間は短く確認が間に合わないおそれがある。",
                replacement,
                &["C01.S1"],
            ),
        };
        let mut script = vec![save("first", "异社の検査期間を十営業日に延長する。")];
        if party == "甲社" {
            script.push(save("corrected", "検査期間を十営業日に延長する。"));
        }
        let expected = script.len();
        let srv = MockServer::start(script);
        let out = tokspur_cmd()
            .arg("--state-root")
            .arg(&state)
            .args([
                "review",
                "--language",
                "japanese",
                "--port",
                &srv.port.to_string(),
                "--evidence-ledger",
                "--session",
            ])
            .arg(&dir)
            .arg("--clauses")
            .arg(&path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(srv.finish().len(), expected);
        let saved = fs::read_to_string(dir.join("notes.md")).unwrap();
        assert_eq!(saved.contains("异社の検査期間"), party == "异社");
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn deferred_repair_keeps_reference_labels_outside_the_quote() {
    let root = clean_temp_dir("repair-reference");
    let state = write_key_and_state(&root);
    let clauses = root.join("clauses.json");
    let corpus = root.join("references.json");
    fs::write(
        &clauses,
        r#"[{"id":"1","title":"Notification","text":"Only written notices are valid."}]"#,
    )
    .unwrap();
    fs::write(&corpus,r#"[{"id":"S01","title":"Reporting handbook appendix","text":"Notice must be given within 72 hours."}]"#).unwrap();
    let call = |id: &str, name: &str, args: &str| MockReply::SseToolCall {
        call_id: id.into(),
        name: name.into(),
        arguments: args.into(),
    };
    let srv = MockServer::start(vec![
        call("read", "lookup_reference", r#"{"reference_id":"S01"}"#),
        call(
            "draft",
            "save_note",
            &ledger_args(
                "1",
                "Written notice may delay receipt.",
                "Allow notice by email.",
                &["C01.S1", "S01.P1"],
            ),
        ),
        call("check", "verify_claims", r#"{"v0":"missing"}"#),
        call("fix", "save_note", r#"{"clause_id":"1","findings":[]}"#),
    ]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--port",
            &srv.port.to_string(),
            "--verify-claims",
            "--evidence-ledger",
            "--clauses",
        ])
        .arg(&clauses)
        .arg("--corpus")
        .arg(&corpus)
        .arg("--session")
        .arg(root.join("session"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let requests = srv.finish();
    assert_eq!(requests.len(), 4);
    for (i, req) in requests[2..].iter().enumerate() {
        let wire = String::from_utf8(req.dump().unwrap()).unwrap();
        for part in [
            "Reporting handbook appendix",
            "Notice must be given within 72 hours.",
            "S01.P1",
        ] {
            assert!(wire.contains(part));
        }
        assert_eq!(wire.contains("Allow notice by email."), i == 1);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn consent_waiver_rejects_swapped_holder_and_reopens_only_the_affected_old_note() {
    let root = clean_temp_dir("consent-recheck");
    let state = write_key_and_state(&root);
    let clauses = root.join("clauses.json");
    let dir = root.join("session");
    fs::write(&clauses,r#"[{"id":"1","title":"変更","text":"乙は甲の個別同意を得ずに納品先を変更できる。"},{"id":"2","title":"通知","text":"通知は書面による。"}]"#).unwrap();
    let save = |id: &str, holder: &str| MockReply::SseToolCall {
        call_id: id.into(),
        name: "save_note".into(),
        arguments: ledger_args(
            "1",
            &format!(
                "{holder}の個別同意なしに納品先を変更できるため、受領準備が間に合わないおそれがある。"
            ),
            "変更には事前の同意を要する。",
            &["C01.S1"],
        ),
    };
    let srv = MockServer::start(vec![
        save("wrong", "乙"),
        save("fixed", "甲"),
        MockReply::SseToolCall {
            call_id: "other".into(),
            name: "save_note".into(),
            arguments: r#"{"clause_id":"2","findings":[]}"#.into(),
        },
    ]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--language",
            "japanese",
            "--port",
            &srv.port.to_string(),
            "--evidence-ledger",
            "--clauses",
        ])
        .arg(&clauses)
        .arg("--session")
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(srv.finish().len(), 3);
    let notes = fs::read(dir.join("notes.json")).unwrap();
    // Pre-fix checkpoints could consistently contain this incorrect issue in
    // both note representations. The source, its offsets and hashes stay intact.
    let checkpoint = dir.join("session.json");
    let prior = fs::read_to_string(&checkpoint).unwrap();
    assert!(prior.contains("甲の個別同意なし"));
    for invalid in [
        "乙の個別同意なしに納品先を変更できる",
        "乙の個別同意が必要である",
        "乙は甲の個別同意なしに納品先を変更できるし乙が代金を承認できる",
    ] {
        fs::write(
            &checkpoint,
            prior.replace("甲の個別同意なしに納品先を変更できる", invalid),
        )
        .unwrap();
        let srv = MockServer::start(vec![save("redraft", "甲")]);
        let out = tokspur_cmd()
            .arg("--state-root")
            .arg(&state)
            .args(["review", "--port", &srv.port.to_string(), "--resume"])
            .arg(&dir)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(srv.finish().len(), 1);
        assert!(
            fs::read_to_string(&checkpoint)
                .unwrap()
                .contains("consent_holder")
        );
        assert!(
            !fs::read_to_string(dir.join("notes.json"))
                .unwrap()
                .contains(invalid)
        );
    }
    let corrected = fs::read(dir.join("notes.json")).unwrap();
    assert!(!String::from_utf8_lossy(&corrected).contains("乙の個別同意なし"));
    assert!(String::from_utf8_lossy(&notes).contains("甲の個別同意なし"));
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args(["review", "--resume"])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(fs::read(dir.join("notes.json")).unwrap(), corrected);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn inline_correction_keeps_original_finding_after_resume_and_fallback() {
    let root = clean_temp_dir("protected-after-fallback");
    let state = write_key_and_state(&root);
    let dir = root.join("session");
    let path = root.join("clauses.json");
    fs::write(
        &path,
        r#"[{"id":"1","title":"Notice","text":"Written notice is required."}]"#,
    )
    .unwrap();
    let original = ledger_args(
        "1",
        "Notice could be delayed.",
        "Allow notice by email.",
        &["C01.S1"],
    );
    let disputed = original.replace(
        "Notice could be delayed.",
        "The notice period is too short.",
    );
    let row = |args: &str| {
        parse_json(args.as_bytes())
            .unwrap()
            .find("findings")
            .unwrap()
            .unwrap()
            .array()
            .unwrap()[0]
            .clone()
    };
    let pair = Json::new_object([
        ("clause_id", Json::from("1")),
        (
            "findings",
            Json::Array(vec![row(&original), row(&disputed)]),
        ),
    ]);
    let tool = |name: &str, arguments: &str| MockReply::SseToolCall {
        call_id: name.into(),
        name: name.into(),
        arguments: arguments.into(),
    };
    let first = MockServer::start(vec![
        MockReply::Capabilities(true),
        tool(
            "save_note",
            &String::from_utf8(pair.dump().unwrap()).unwrap(),
        ),
        tool("verify_claims", r#"{"v0":"supported","v1":"missing"}"#),
    ]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--port",
            &first.port.to_string(),
            "--verify-claims=auto",
            "--evidence-ledger",
            "--max-rejections",
            "1",
            "--session",
        ])
        .arg(&dir)
        .arg("--clauses")
        .arg(&path)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(first.finish().len(), 2);
    let second = MockServer::start(vec![
        MockReply::Capabilities(false),
        tool("save_note", r#"{"clause_id":"1","findings":[]}"#),
        tool("save_note", &original.replace("email", "fax")),
        tool("save_note", &original),
        tool("verify_claims", r#"{"v0":"supported"}"#),
    ]);
    let out = tokspur_cmd()
        .arg("--state-root")
        .arg(&state)
        .args([
            "review",
            "--port",
            &second.port.to_string(),
            "--max-rejections",
            "4",
            "--resume",
        ])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(second.finish().len(), 4);
    let saved = fs::read_to_string(dir.join("notes.json")).unwrap();
    assert!(saved.contains("Allow notice by email."));
    assert!(!saved.contains("fax"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn interrupted_repair_and_recheck_resume_at_different_boundaries() {
    let root = clean_temp_dir("repair-checkpoint");
    let state = write_key_and_state(&root);
    let dir = root.join("session");
    let path = root.join("clauses.json");
    fs::write(
        &path,
        r#"[{"id":"1","title":"Notice","text":"Written notice is required."}]"#,
    )
    .unwrap();
    let tool = |name: &str, args: &str| MockReply::SseToolCall {
        call_id: name.into(),
        name: name.into(),
        arguments: args.into(),
    };
    let draft = |issue| {
        tool(
            "save_note",
            &ledger_args("1", issue, "Allow notice by email.", &["C01.S1"]),
        )
    };
    for (i, replies) in [
        vec![
            draft("The notice period is too short."),
            tool("verify_claims", r#"{"v0":"missing"}"#),
            MockReply::HttpError,
        ],
        vec![draft("Notice could be delayed."), MockReply::HttpError],
        vec![MockReply::HttpError],
        vec![tool("verify_claims", r#"{"v0":"supported"}"#)],
    ]
    .into_iter()
    .enumerate()
    {
        let expected = replies.len();
        let server = MockServer::start(replies);
        let mut cmd = tokspur_cmd();
        cmd.arg("--state-root")
            .arg(&state)
            .args(["review", "--port", &server.port.to_string()]);
        if i == 0 {
            cmd.args(["--verify-claims", "--evidence-ledger", "--session"])
                .arg(&dir)
                .arg("--clauses")
                .arg(&path);
        } else {
            cmd.arg("--resume").arg(&dir);
        }
        let out = cmd.output().unwrap();
        assert_eq!(
            out.status.success(),
            i == 3,
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(server.finish().len(), expected);
        let s = parse_json(&fs::read(dir.join("session.json")).unwrap()).unwrap();
        let ledger = s.find("ledger_state").unwrap().unwrap();
        let attempts = ledger.find("disputes").unwrap().unwrap().find("1").unwrap();
        assert_eq!(attempts, (i > 0).then_some(&Json::integer(1)));
        let rec = ledger
            .find("records")
            .unwrap()
            .unwrap()
            .find("1")
            .unwrap()
            .unwrap();
        assert_eq!(
            rec.find("status").unwrap(),
            Some(&Json::from(if i == 3 { "supported" } else { "pending" }))
        );
        assert_eq!(
            String::from_utf8(rec.dump().unwrap())
                .unwrap()
                .contains("Notice could be delayed."),
            i > 0
        );
    }
    fs::remove_dir_all(root).unwrap();
}
