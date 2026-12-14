//! Loopback HTTP/1.1 and Server-Sent Events client for `POST /v1/chat/completions`.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpStream};
use std::time::Duration;

use tokspur_json::{Json, Kind, parse_json};

use crate::error::CliError;
use crate::review::ledger::json_str;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const READ_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;

/// One assembled tool call emitted by the assistant.
#[derive(Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Token accounting reported in `usage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnUsage {
    pub cached_tokens: Option<u64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub reasoning_tokens: u64,
}

/// Complete, validated chat-completion turn reconstructed from SSE or JSON.
#[derive(Clone, PartialEq, Eq)]
pub struct CompletedTurn {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: String,
    pub usage: TurnUsage,
    /// Normalized chat-completion JSON written to `requests/live-NN.response.json`.
    pub normalized_response: Json,
}

impl CompletedTurn {
    /// Converts this assistant turn into a message object suitable for `messages` history.
    /// Never emits an empty `tool_calls` array (`tokspur-server` requires `tool_calls` to be non-empty when present).
    pub fn to_history_message(&self) -> Json {
        let mut fields = vec![
            (b"role".to_vec(), Json::from(self.role.as_str())),
            (b"content".to_vec(), Json::from(self.content.as_str())),
        ];
        if let Some(reasoning) = &self.reasoning_content {
            fields.push((
                b"reasoning_content".to_vec(),
                Json::from(reasoning.as_str()),
            ));
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Json> = self
                .tool_calls
                .iter()
                .map(|call| {
                    Json::Object(vec![
                        (b"id".to_vec(), Json::from(call.id.as_str())),
                        (b"type".to_vec(), Json::from("function")),
                        (
                            b"function".to_vec(),
                            Json::Object(vec![
                                (b"name".to_vec(), Json::from(call.name.as_str())),
                                (b"arguments".to_vec(), Json::from(call.arguments.as_str())),
                            ]),
                        ),
                    ])
                })
                .collect();
            fields.push((b"tool_calls".to_vec(), Json::Array(calls)));
        }
        Json::Object(fields)
    }
}

/// Outcome of a single chat-completion HTTP request.
pub enum ChatTurnOutcome {
    Completed(CompletedTurn),
    /// Transport interruption, SSE error frame, or incomplete stream before `[DONE]`/`usage`.
    Interrupted {
        reason: String,
        partial_response: Option<Json>,
    },
}

/// Sends `request_body` to `http://127.0.0.1:<port>/v1/chat/completions` and parses the response.
pub fn post_chat_completion(
    port: u16,
    api_key: &str,
    request_body: &Json,
) -> Result<ChatTurnOutcome, CliError> {
    let payload = request_body.dump().map_err(|source| CliError::Json {
        context: "cannot serialise chat completion request",
        source,
    })?;
    let expect_stream = request_body
        .find("stream")
        .ok()
        .flatten()
        .and_then(|v| v.boolean().ok())
        .unwrap_or(false);

    let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    let mut stream =
        TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).map_err(|source| CliError::Io {
            context: format!("cannot connect to local tokspur server on 127.0.0.1:{port}"),
            source,
        })?;
    stream
        .set_read_timeout(Some(READ_TIMEOUT))
        .map_err(|source| CliError::Io {
            context: "cannot set socket read timeout".to_owned(),
            source,
        })?;
    stream
        .set_write_timeout(Some(CONNECT_TIMEOUT))
        .map_err(|source| CliError::Io {
            context: "cannot set socket write timeout".to_owned(),
            source,
        })?;

    let accept = if expect_stream {
        "text/event-stream"
    } else {
        "application/json"
    };
    let header = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Authorization: Bearer {api_key}\r\n\
         Content-Type: application/json\r\n\
         Accept: {accept}\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\r\n",
        payload.len()
    );
    stream
        .write_all(header.as_bytes())
        .and_then(|()| stream.write_all(&payload))
        .and_then(|()| stream.flush())
        .map_err(|source| CliError::Io {
            context: "failed sending request to local tokspur server".to_owned(),
            source,
        })?;

    let mut reader = BufReader::new(stream);
    let outcome = parse_http_response(&mut reader, expect_stream);
    if matches!(&outcome, Ok(ChatTurnOutcome::Interrupted { reason, .. })
        if reason.contains("repetition_cancelled"))
    {
        // Drop immediately even if the peer already closed. The server owns the worker drain.
        drop(reader.into_inner().shutdown(std::net::Shutdown::Both));
    }
    outcome
}

struct HttpHead {
    status: u16,
    content_type: String,
    chunked: bool,
    content_length: Option<usize>,
}

fn read_http_head(reader: &mut dyn BufRead) -> Result<HttpHead, String> {
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .map_err(|err| format!("io_error:{err}"))?;
    if n == 0 {
        return Err("eof_before_status_line".to_owned());
    }
    let mut parts = status_line.split_whitespace();
    let Some(proto) = parts.next() else {
        return Err("malformed_status_line".to_owned());
    };
    if !proto.starts_with("HTTP/1.") {
        return Err("unsupported_http_protocol".to_owned());
    }
    let status = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| "malformed_http_status".to_owned())?;

    let mut total_bytes = status_line.len();
    let mut content_type = String::new();
    let mut chunked = false;
    let mut content_length = None;

    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|err| format!("io_error:{err}"))?;
        if read == 0 {
            return Err("eof_in_headers".to_owned());
        }
        total_bytes += read;
        if total_bytes > MAX_HTTP_HEADER_BYTES {
            return Err("headers_exceed_limit".to_owned());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let v = val.trim();
            if name.eq_ignore_ascii_case("content-type") {
                content_type = v.to_ascii_lowercase();
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if v.to_ascii_lowercase().contains("chunked") {
                    chunked = true;
                }
            } else if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(
                    v.parse::<usize>()
                        .map_err(|_| "invalid_content_length".to_owned())?,
                );
            }
        }
    }

    Ok(HttpHead {
        status,
        content_type,
        chunked,
        content_length,
    })
}

// Consume framed bodies in bounded pieces, even if the peer advertises one enormous chunk.
fn body_parts(
    reader: &mut dyn BufRead,
    head: &HttpHead,
    mut part: impl FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mut left = MAX_RESPONSE_BYTES;
    let mut headers = MAX_HTTP_HEADER_BYTES;
    let mut buf = [0u8; 8192];
    loop {
        let mut remaining = if head.chunked {
            let mut line = String::new();
            let n = reader
                .take(headers as u64)
                .read_line(&mut line)
                .map_err(|err| format!("chunk_size_io:{err}"))?;
            if n == 0 || !line.ends_with('\n') {
                return Err("truncated_chunked_body".into());
            }
            headers -= n;
            let size = usize::from_str_radix(line.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| "invalid_chunk_size")?;
            if size == 0 {
                loop {
                    line.clear();
                    let n = reader
                        .take(headers as u64)
                        .read_line(&mut line)
                        .map_err(|err| format!("chunk_trailer_io:{err}"))?;
                    if n == 0 || !line.ends_with('\n') {
                        return Err("truncated_chunk_trailer".into());
                    }
                    headers -= n;
                    if line.trim().is_empty() {
                        return Ok(());
                    }
                }
            }
            // Limit individual chunk metadata without penalising long streams.
            headers = MAX_HTTP_HEADER_BYTES;
            size
        } else {
            head.content_length.unwrap_or(MAX_RESPONSE_BYTES + 1)
        };
        let eof_body = !head.chunked && head.content_length.is_none();
        if !eof_body && remaining > left {
            return Err("response_exceeds_byte_limit".into());
        }
        while remaining > 0 {
            let len = remaining.min(buf.len());
            let n = reader
                .read(&mut buf[..len])
                .map_err(|err| format!("body_read_error:{err}"))?;
            if n == 0 {
                return if eof_body {
                    Ok(())
                } else {
                    Err("truncated_body".into())
                };
            }
            left = left.checked_sub(n).ok_or("response_exceeds_byte_limit")?;
            part(&buf[..n])?;
            remaining -= n;
        }
        if !head.chunked {
            return Ok(());
        }
        let mut crlf = [0; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|_| "missing_chunk_crlf")?;
        if crlf != *b"\r\n" {
            return Err("malformed_chunk_crlf".into());
        }
    }
}

fn read_http_body(reader: &mut dyn BufRead, head: &HttpHead) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    body_parts(reader, head, |b| {
        bytes.extend_from_slice(b);
        Ok(())
    })?;
    Ok(bytes)
}

pub(super) fn capabilities(port: u16, key: &str) -> Option<Json> {
    let mut socket = TcpStream::connect_timeout(
        &SocketAddrV4::new(Ipv4Addr::LOCALHOST, port).into(),
        CONNECT_TIMEOUT,
    )
    .ok()?;
    socket.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    socket.set_write_timeout(Some(CONNECT_TIMEOUT)).ok()?;
    write!(socket,"GET /v1/tokspur/capabilities HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\n\r\n").ok()?;
    let mut r = BufReader::new(socket);
    let head = read_http_head(&mut r).ok()?;
    if head.status != 200 {
        return None;
    }
    parse_json(&read_http_body(&mut r, &head).ok()?).ok()
}

fn repeated(text: &[u8]) -> bool {
    if text.len() < 192 {
        return false;
    }
    (2..=48usize).any(|p| {
        let n = p * 24usize.max(192usize.div_ceil(p));
        text.len() >= n
            && text[text.len() - p..]
                .iter()
                .any(|b| !b.is_ascii() || b.is_ascii_alphanumeric())
            && text[text.len() - n..text.len() - p] == text[text.len() - n + p..]
    })
}

fn parse_http_response(
    reader: &mut dyn BufRead,
    expect_stream: bool,
) -> Result<ChatTurnOutcome, CliError> {
    let head = match read_http_head(reader) {
        Ok(h) => h,
        Err(reason) => {
            return Ok(ChatTurnOutcome::Interrupted {
                reason,
                partial_response: None,
            });
        }
    };

    if head.status == 200 && (expect_stream || head.content_type.contains("text/event-stream")) {
        return Ok(parse_sse(reader, &head));
    }
    let body_result = read_http_body(reader, &head);
    if head.status == 401 {
        return Err(CliError::Validation(
            "server returned HTTP 401 Unauthorized; verify the bearer API key".to_owned(),
        ));
    }
    if head.status != 200 {
        let detail = match &body_result {
            Ok(bytes) => String::from_utf8_lossy(bytes).trim().to_owned(),
            Err(err) => err.clone(),
        };
        if head.status == 400 {
            return Err(CliError::Validation(format!(
                "server refused chat request with HTTP 400: {detail}"
            )));
        }
        return Ok(ChatTurnOutcome::Interrupted {
            reason: format!("http_status_{}:{detail}", head.status),
            partial_response: None,
        });
    }

    match body_result {
        Ok(bytes) => Ok(parse_buffered_json_payload(&bytes)),
        Err(io_reason) => {
            // Even when the transport dropped early, surface any SSE error detail if needed.
            Ok(ChatTurnOutcome::Interrupted {
                reason: io_reason,
                partial_response: None,
            })
        }
    }
}

#[derive(Default)]
struct ToolCallAccum {
    id: String,
    name: String,
    arguments: String,
}

fn parse_sse(reader: &mut dyn BufRead, head: &HttpHead) -> ChatTurnOutcome {
    let mut role = "assistant".to_owned();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut saw_reasoning = false;
    let mut tool_accum: BTreeMap<u64, ToolCallAccum> = BTreeMap::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<TurnUsage> = None;
    let mut saw_done = false;
    let mut issues: Vec<String> = Vec::new();
    let mut frame_bytes = Vec::new();
    let result = body_parts(reader, head, |bytes| {
        for &byte in bytes {
            frame_bytes.push(byte);
            if !frame_bytes.ends_with(b"\n\n") && !frame_bytes.ends_with(b"\r\n\r\n") {
                continue;
            }
            let raw = std::mem::take(&mut frame_bytes);
            let block = std::str::from_utf8(&raw).map_err(|_| "invalid_utf8_in_sse_stream")?;
            let trimmed = block.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut data_lines = Vec::new();
            for line in trimmed.lines() {
                if let Some(rest) = line.strip_prefix("data:") {
                    data_lines.push(rest.trim_start());
                }
            }
            if data_lines.is_empty() {
                continue;
            }
            let payload = data_lines.join("\n");
            if payload == "[DONE]" {
                saw_done = true;
                return Err("done".into());
            }
            let Ok(frame) = parse_json(payload.as_bytes()) else {
                issues.push("malformed_sse_json_frame".to_owned());
                continue;
            };
            if let Ok(Some(err_obj)) = frame.find("error")
                && !err_obj.is_null()
            {
                let dumped = err_obj
                    .dump()
                    .ok()
                    .and_then(|b| String::from_utf8(b).ok())
                    .unwrap_or_else(|| "error".to_owned());
                issues.push(format!("sse_error_frame:{dumped}"));
                continue;
            }
            if let Ok(Some(u_obj)) = frame.find("usage")
                && u_obj.kind() == Kind::Object
            {
                usage = Some(extract_usage(u_obj));
            }
            if let Ok(Some(choices)) = frame.find("choices")
                && let Ok(arr) = choices.array()
                && let Some(choice) = arr.first()
            {
                if let Ok(Some(fr)) = choice.find("finish_reason")
                    && fr.kind() == Kind::String
                    && let Some(s) = json_str(fr)
                {
                    finish_reason = Some(s.to_owned());
                }
                if let Ok(Some(delta)) = choice.find("delta")
                    && delta.kind() == Kind::Object
                {
                    if let Ok(Some(r)) = delta.find("role")
                        && let Some(rs) = json_str(r)
                    {
                        role = rs.to_owned();
                    }
                    if let Ok(Some(c)) = delta.find("content")
                        && let Some(cs) = json_str(c)
                    {
                        content.push_str(cs);
                    }
                    if let Ok(Some(rc)) = delta.find("reasoning_content")
                        && let Some(rcs) = json_str(rc)
                    {
                        saw_reasoning = true;
                        reasoning.push_str(rcs);
                    }
                    if let Ok(Some(tcs)) = delta.find("tool_calls")
                        && let Ok(tc_arr) = tcs.array()
                    {
                        for (pos, tc) in tc_arr.iter().enumerate() {
                            let idx = tc
                                .find("index")
                                .ok()
                                .flatten()
                                .and_then(|v| v.unsigned_integer().ok())
                                .unwrap_or(pos as u64);
                            let entry = tool_accum.entry(idx).or_default();
                            if let Ok(Some(id_v)) = tc.find("id")
                                && let Some(id_s) = json_str(id_v)
                            {
                                entry.id.push_str(id_s);
                            }
                            if let Ok(Some(fn_v)) = tc.find("function") {
                                if let Ok(Some(name_v)) = fn_v.find("name")
                                    && let Some(name_s) = json_str(name_v)
                                {
                                    entry.name.push_str(name_s);
                                }
                                if let Ok(Some(arg_v)) = fn_v.find("arguments")
                                    && let Some(arg_s) = json_str(arg_v)
                                {
                                    entry.arguments.push_str(arg_s);
                                }
                            }
                        }
                    }
                }
            }
            if tool_accum.is_empty()
                && (repeated(content.as_bytes()) || repeated(reasoning.as_bytes()))
            {
                return Err("repetition_cancelled".into());
            }
            if !issues.is_empty() {
                return Err("invalid_sse".into());
            }
        }
        Ok(())
    });
    if let Err(reason) = result
        && !saw_done
        && issues.is_empty()
    {
        issues.push(reason);
    }
    if !saw_done {
        issues.push("missing_done_marker_before_eof".to_owned());
    }
    if finish_reason.is_none() {
        issues.push("missing_finish_reason".to_owned());
    }
    if usage.is_none() {
        issues.push("missing_usage_frame".to_owned());
    }

    let tool_calls: Vec<ToolCall> = tool_accum
        .into_values()
        .map(|acc| ToolCall {
            id: acc.id,
            name: acc.name,
            arguments: acc.arguments,
        })
        .collect();

    let reasoning_opt = if saw_reasoning { Some(reasoning) } else { None };
    let normalized_response = build_normalized_response_json(
        &role,
        &content,
        reasoning_opt.as_deref(),
        &tool_calls,
        finish_reason.as_deref(),
        usage,
    );

    if !issues.is_empty() {
        return ChatTurnOutcome::Interrupted {
            reason: issues.join(";"),
            partial_response: Some(normalized_response),
        };
    }

    let Some(fr) = finish_reason else {
        return ChatTurnOutcome::Interrupted {
            reason: "missing_finish_reason".to_owned(),
            partial_response: Some(normalized_response),
        };
    };
    let Some(u) = usage else {
        return ChatTurnOutcome::Interrupted {
            reason: "missing_usage_frame".to_owned(),
            partial_response: Some(normalized_response),
        };
    };

    ChatTurnOutcome::Completed(CompletedTurn {
        role,
        content,
        reasoning_content: reasoning_opt,
        tool_calls,
        finish_reason: fr,
        usage: u,
        normalized_response,
    })
}

fn parse_buffered_json_payload(bytes: &[u8]) -> ChatTurnOutcome {
    let Ok(doc) = parse_json(bytes) else {
        return ChatTurnOutcome::Interrupted {
            reason: "malformed_json_response".to_owned(),
            partial_response: None,
        };
    };
    let Some(choices) = doc
        .find("choices")
        .ok()
        .flatten()
        .and_then(|c| c.array().ok())
    else {
        return ChatTurnOutcome::Interrupted {
            reason: "missing_choices".to_owned(),
            partial_response: Some(doc),
        };
    };
    if choices.len() != 1 {
        return ChatTurnOutcome::Interrupted {
            reason: "unexpected_choices_count".to_owned(),
            partial_response: Some(doc),
        };
    }
    let choice = &choices[0];
    let finish_reason = choice
        .find("finish_reason")
        .ok()
        .flatten()
        .and_then(json_str)
        .map(str::to_owned);
    let usage = doc
        .find("usage")
        .ok()
        .flatten()
        .filter(|u| u.kind() == Kind::Object)
        .map(extract_usage);
    let Some(msg) = choice.find("message").ok().flatten() else {
        return ChatTurnOutcome::Interrupted {
            reason: "missing_message".to_owned(),
            partial_response: Some(doc),
        };
    };
    let role = msg
        .find("role")
        .ok()
        .flatten()
        .and_then(json_str)
        .unwrap_or("assistant")
        .to_owned();
    let content = msg
        .find("content")
        .ok()
        .flatten()
        .and_then(json_str)
        .unwrap_or("")
        .to_owned();
    let reasoning_content = msg
        .find("reasoning_content")
        .ok()
        .flatten()
        .and_then(json_str)
        .map(str::to_owned);

    let mut tool_calls = Vec::new();
    if let Ok(Some(tcs)) = msg.find("tool_calls")
        && let Ok(arr) = tcs.array()
    {
        for tc in arr {
            let id = tc
                .find("id")
                .ok()
                .flatten()
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            let fn_obj = tc.find("function").ok().flatten();
            let name = fn_obj
                .and_then(|f| f.find("name").ok().flatten())
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            let arguments = fn_obj
                .and_then(|f| f.find("arguments").ok().flatten())
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            tool_calls.push(ToolCall {
                id,
                name,
                arguments,
            });
        }
    }

    let (Some(fr), Some(u)) = (finish_reason, usage) else {
        return ChatTurnOutcome::Interrupted {
            reason: "incomplete_buffered_response".to_owned(),
            partial_response: Some(doc),
        };
    };

    ChatTurnOutcome::Completed(CompletedTurn {
        role,
        content,
        reasoning_content,
        tool_calls,
        finish_reason: fr,
        usage: u,
        normalized_response: doc,
    })
}

fn extract_usage(u_obj: &Json) -> TurnUsage {
    let get_u64 = |key: &str| {
        u_obj
            .find(key)
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .unwrap_or(0)
    };
    let prompt_tokens = get_u64("prompt_tokens");
    let completion_tokens = get_u64("completion_tokens");
    let total_tokens = u_obj
        .find("total_tokens")
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .unwrap_or(prompt_tokens.saturating_add(completion_tokens));
    let reasoning_tokens = u_obj
        .find("completion_tokens_details")
        .ok()
        .flatten()
        .filter(|v| v.kind() == Kind::Object)
        .and_then(|d| d.find("reasoning_tokens").ok().flatten())
        .and_then(|v| v.unsigned_integer().ok())
        .unwrap_or(0);
    TurnUsage {
        cached_tokens: u_obj
            .find("prompt_tokens_details")
            .ok()
            .flatten()
            .and_then(|details| details.find("cached_tokens").ok().flatten())
            .and_then(|v| v.unsigned_integer().ok())
            .filter(|n| *n <= prompt_tokens),
        prompt_tokens,
        completion_tokens,
        total_tokens,
        reasoning_tokens,
    }
}

fn build_normalized_response_json(
    role: &str,
    content: &str,
    reasoning: Option<&str>,
    tool_calls: &[ToolCall],
    finish_reason: Option<&str>,
    usage: Option<TurnUsage>,
) -> Json {
    let mut msg_fields = vec![
        (b"role".to_vec(), Json::from(role)),
        (b"content".to_vec(), Json::from(content)),
    ];
    if let Some(rc) = reasoning {
        msg_fields.push((b"reasoning_content".to_vec(), Json::from(rc)));
    }
    if !tool_calls.is_empty() {
        let calls: Vec<Json> = tool_calls
            .iter()
            .map(|call| {
                Json::Object(vec![
                    (b"id".to_vec(), Json::from(call.id.as_str())),
                    (b"type".to_vec(), Json::from("function")),
                    (
                        b"function".to_vec(),
                        Json::Object(vec![
                            (b"name".to_vec(), Json::from(call.name.as_str())),
                            (b"arguments".to_vec(), Json::from(call.arguments.as_str())),
                        ]),
                    ),
                ])
            })
            .collect();
        msg_fields.push((b"tool_calls".to_vec(), Json::Array(calls)));
    }

    let fr_val = finish_reason.map_or(Json::Null, Json::from);
    let choice = Json::Object(vec![
        (b"index".to_vec(), Json::integer(0)),
        (b"message".to_vec(), Json::Object(msg_fields)),
        (b"finish_reason".to_vec(), fr_val),
    ]);
    let usage_val = usage.map_or(Json::Null, |u| {
        Json::Object(vec![
            (b"prompt_tokens".to_vec(), Json::integer(u.prompt_tokens)),
            (
                b"completion_tokens".to_vec(),
                Json::integer(u.completion_tokens),
            ),
            (b"total_tokens".to_vec(), Json::integer(u.total_tokens)),
            (
                b"completion_tokens_details".to_vec(),
                Json::Object(vec![(
                    b"reasoning_tokens".to_vec(),
                    Json::integer(u.reasoning_tokens),
                )]),
            ),
        ])
    });

    Json::Object(vec![
        (b"choices".to_vec(), Json::Array(vec![choice])),
        (b"usage".to_vec(), usage_val),
    ])
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn chunked_encode(chunks: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for c in chunks {
            out.extend_from_slice(format!("{:x}\r\n", c.len()).as_bytes());
            out.extend_from_slice(c);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\n\r\n");
        out
    }

    #[test]
    fn parses_chunked_sse_tool_call_with_reasoning_and_usage() {
        let sse1 = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"check \"}}]}\n\n";
        let sse2 = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"clause\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"save_note\",\"arguments\":\"{\\\"clause_id\\\":\"}}]}}]}\n\n";
        let sse3 = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"1\\\"}\"}}]},\"finish_reason\":null}]}\n\n";
        let sse4 = b"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":45,\"total_tokens\":165}}\n\ndata: [DONE]\n\n";

        let mut wire = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        wire.extend_from_slice(&chunked_encode(&[sse1, sse2, sse3, sse4]));

        let mut cursor = Cursor::new(wire);
        let outcome = parse_http_response(&mut cursor, true).unwrap();
        let ChatTurnOutcome::Completed(turn) = outcome else {
            panic!("expected Completed");
        };
        assert_eq!(turn.role, "assistant");
        assert_eq!(turn.reasoning_content.as_deref(), Some("check clause"));
        assert_eq!(turn.finish_reason, "tool_calls");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].id, "call_1");
        assert_eq!(turn.tool_calls[0].name, "save_note");
        assert_eq!(turn.tool_calls[0].arguments, "{\"clause_id\":\"1\"}");
        assert_eq!(turn.usage.prompt_tokens, 120);
        assert_eq!(turn.usage.completion_tokens, 45);
        assert_eq!(turn.usage.reasoning_tokens, 0);
    }

    #[test]
    fn extracts_reasoning_tokens_from_sse_and_buffered_json_responses() {
        let sse = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"think\",\"content\":\"done\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":30,\"total_tokens\":80,\"completion_tokens_details\":{\"reasoning_tokens\":19}}}\n\ndata: [DONE]\n\n";
        let mut sse_wire =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                .to_vec();
        sse_wire.extend_from_slice(&chunked_encode(&[sse]));
        let mut sse_cursor = Cursor::new(sse_wire);
        let ChatTurnOutcome::Completed(sse_turn) =
            parse_http_response(&mut sse_cursor, true).unwrap()
        else {
            panic!("expected Completed SSE turn");
        };
        assert_eq!(sse_turn.usage.reasoning_tokens, 19);
        assert_eq!(
            sse_turn
                .normalized_response
                .find("usage")
                .unwrap()
                .unwrap()
                .find("completion_tokens_details")
                .unwrap()
                .unwrap()
                .find("reasoning_tokens")
                .unwrap()
                .unwrap()
                .unsigned_integer()
                .unwrap(),
            19
        );

        let body = b"{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":12,\"total_tokens\":22,\"completion_tokens_details\":{\"reasoning_tokens\":7}}}";
        let mut json_wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        json_wire.extend_from_slice(body);
        let mut json_cursor = Cursor::new(json_wire);
        let ChatTurnOutcome::Completed(json_turn) =
            parse_http_response(&mut json_cursor, false).unwrap()
        else {
            panic!("expected Completed JSON turn");
        };
        assert_eq!(json_turn.usage.reasoning_tokens, 7);
    }

    #[test]
    fn classifies_sse_error_frame_and_truncated_stream_as_interrupted() {
        let err_sse = b"data: {\"error\":{\"message\":\"response bytes/frame validation failed\",\"code\":\"generation_failed_no_retry\"}}\n\n";
        let mut wire =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                .to_vec();
        wire.extend_from_slice(&chunked_encode(&[err_sse]));

        let mut cursor = Cursor::new(wire);
        let outcome = parse_http_response(&mut cursor, true).unwrap();
        let ChatTurnOutcome::Interrupted { reason, .. } = outcome else {
            panic!("expected Interrupted");
        };
        assert!(reason.contains("sse_error_frame"));
        assert!(reason.contains("missing_done_marker_before_eof"));
    }
}
