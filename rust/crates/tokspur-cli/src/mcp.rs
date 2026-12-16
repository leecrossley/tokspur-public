//! Local zero-egress `stdio` Model Context Protocol (MCP) server (`tokspur mcp`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{BufRead, Write};
use std::path::{Component, Path, PathBuf};

use tokspur_json::{Json, JsonLimits, Kind, from_chars_i64, parse_json_limited};

use crate::error::CliError;
use crate::layout::{
    CheckoutLayout, RuntimeLayout, StagedLayout, at_or_below_directory,
    ensure_no_symlink_components, validate_clean_absolute_path,
};
use crate::review::corpus::{Corpus, CorpusDocument, load_corpus_path};
use crate::review::docx_export::{DocxExportOptions, export_reviewed_docx};
use crate::review::ingest::{ClauseProvenance, ingest_document_file};
use crate::review::ledger::{
    ClauseRegistry, EvidenceSpan, RetrievedSource, ReviewLanguage, clause_evidence,
    contains_japanese, json_str, sha256_hex, verify_registry_against_clause,
};
use crate::review::session::{ClauseInput, ReviewMode};
use crate::review::{ReviewOptions, run_review};
use crate::state::{format_pretty_sorted_json, read_bounded, read_json_file};

/// Maximum JSON-RPC message payload accepted over `stdio` (`8 MiB`).
const MAX_MCP_MESSAGE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum header block bytes permitted in `Content-Length:` framing (`16 KiB`).
const MAX_HEADER_BLOCK_BYTES: usize = 16 * 1024;

/// Maximum output `.docx` file size inspected after `export_docx` (`64 MiB`).
const MAX_EXPORTED_DOCX_BYTES: usize = 64 * 1024 * 1024;

const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 3] = ["2024-11-05", "2025-03-26", "2025-06-18"];

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Options for `tokspur mcp`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct McpOptions {
    pub port: Option<u16>,
    pub api_key_file: Option<std::path::PathBuf>,
}

impl fmt::Debug for McpOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpOptions")
            .field("port", &self.port)
            .field(
                "api_key_file",
                &self.api_key_file.as_ref().map(|_| "[redacted]"),
            )
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FramingMode {
    LineDelimited,
    ContentLength,
}

enum ReadFrameOutcome {
    Eof,
    Message(Vec<u8>),
    OversizedError,
    HeaderParseError,
}

/// Run the JSON-RPC 2.0 `stdio` MCP loop until EOF.
pub fn run_mcp_stdio(
    opts: &McpOptions,
    state_root: Option<&Path>,
    layout: &RuntimeLayout,
    input: &mut dyn BufRead,
    output: &mut dyn Write,
) -> Result<i32, CliError> {
    let effective_layout = apply_state_root_override(layout, state_root)?;
    let frozen_tools = build_frozen_tools_list();

    let mut framing: Option<FramingMode> = None;

    loop {
        let outcome = match framing {
            None => {
                let Some(first_line) = read_non_blank_line_bounded(input, MAX_MCP_MESSAGE_BYTES)?
                else {
                    return Ok(0);
                };
                match first_line {
                    BoundedLine::Oversized => {
                        framing = Some(FramingMode::LineDelimited);
                        ReadFrameOutcome::OversizedError
                    }
                    BoundedLine::Data(line_bytes) => {
                        if looks_like_header_frame(&line_bytes) {
                            framing = Some(FramingMode::ContentLength);
                            read_content_length_frame(input, Some(line_bytes))?
                        } else {
                            framing = Some(FramingMode::LineDelimited);
                            ReadFrameOutcome::Message(line_bytes)
                        }
                    }
                }
            }
            Some(FramingMode::LineDelimited) => {
                match read_non_blank_line_bounded(input, MAX_MCP_MESSAGE_BYTES)? {
                    None => ReadFrameOutcome::Eof,
                    Some(BoundedLine::Oversized) => ReadFrameOutcome::OversizedError,
                    Some(BoundedLine::Data(bytes)) => ReadFrameOutcome::Message(bytes),
                }
            }
            Some(FramingMode::ContentLength) => read_content_length_frame(input, None)?,
        };

        let active_framing = framing.unwrap_or(FramingMode::LineDelimited);

        match outcome {
            ReadFrameOutcome::Eof => return Ok(0),
            ReadFrameOutcome::OversizedError => {
                let err_resp = jsonrpc_error_response(
                    Json::Null,
                    JSONRPC_INVALID_REQUEST,
                    "MCP message exceeds 8 MiB maximum size limit",
                );
                write_mcp_frame(output, active_framing, &err_resp)?;
                if active_framing == FramingMode::ContentLength {
                    return Ok(0);
                }
            }
            ReadFrameOutcome::HeaderParseError => {
                let err_resp = jsonrpc_error_response(
                    Json::Null,
                    JSONRPC_PARSE_ERROR,
                    "Malformed Content-Length frame header",
                );
                write_mcp_frame(output, active_framing, &err_resp)?;
                return Ok(0);
            }
            ReadFrameOutcome::Message(raw_bytes) => {
                if let Some(response) =
                    handle_raw_jsonrpc_message(&raw_bytes, opts, &effective_layout, &frozen_tools)
                {
                    write_mcp_frame(output, active_framing, &response)?;
                }
            }
        }
    }
}

fn apply_state_root_override(
    layout: &RuntimeLayout,
    state_root: Option<&Path>,
) -> Result<RuntimeLayout, CliError> {
    let Some(raw_sr) = state_root else {
        return Ok(layout.clone());
    };
    let clean_sr = validate_clean_absolute_path(raw_sr, "state root")?;
    ensure_no_symlink_components(&clean_sr, "state root")?;
    match layout {
        RuntimeLayout::Checkout(c) => {
            let overridden = clean_sr != c.root;
            Ok(RuntimeLayout::Checkout(CheckoutLayout {
                model: c.model,
                root: c.root.clone(),
                state_root: clean_sr,
                state_root_overridden: overridden,
            }))
        }
        RuntimeLayout::Staged(s) => {
            if at_or_below_directory(&clean_sr, &s.package_dir)?
                || at_or_below_directory(&s.package_dir, &clean_sr)?
            {
                return Err(CliError::Validation(
                    "Staged state root must be separate from the immutable package directory"
                        .to_owned(),
                ));
            }
            Ok(RuntimeLayout::Staged(StagedLayout {
                model: s.model,
                package_dir: s.package_dir.clone(),
                state_root: Some(clean_sr),
            }))
        }
    }
}

// ============================================================================
// 1. Transport Framing (Auto-Detected Line-Delimited & `Content-Length:`)
// ============================================================================

enum BoundedLine {
    Data(Vec<u8>),
    Oversized,
}

fn read_single_line_bounded(
    input: &mut dyn BufRead,
    max_bytes: usize,
) -> Result<Option<BoundedLine>, CliError> {
    let mut buf = Vec::new();
    let mut oversized = false;

    loop {
        let available = input.fill_buf().map_err(|source| CliError::Io {
            context: "failed reading MCP stdio input".to_owned(),
            source,
        })?;
        if available.is_empty() {
            if buf.is_empty() && !oversized {
                return Ok(None);
            }
            break;
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk = &available[..=nl_pos];
            if !oversized {
                if buf.len().saturating_add(chunk.len()) > max_bytes.saturating_add(2) {
                    oversized = true;
                    buf.clear();
                } else {
                    buf.extend_from_slice(chunk);
                }
            }
            let consumed = nl_pos + 1;
            input.consume(consumed);
            break;
        }
        let chunk_len = available.len();
        if !oversized {
            if buf.len().saturating_add(chunk_len) > max_bytes.saturating_add(2) {
                oversized = true;
                buf.clear();
            } else {
                buf.extend_from_slice(available);
            }
        }
        input.consume(chunk_len);
    }

    if oversized {
        return Ok(Some(BoundedLine::Oversized));
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        let _ = buf.pop();
    }
    if buf.len() > max_bytes {
        return Ok(Some(BoundedLine::Oversized));
    }
    Ok(Some(BoundedLine::Data(buf)))
}

fn read_non_blank_line_bounded(
    input: &mut dyn BufRead,
    max_bytes: usize,
) -> Result<Option<BoundedLine>, CliError> {
    loop {
        let Some(line) = read_single_line_bounded(input, max_bytes)? else {
            return Ok(None);
        };
        match line {
            BoundedLine::Oversized => return Ok(Some(BoundedLine::Oversized)),
            BoundedLine::Data(bytes) => {
                if bytes.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                return Ok(Some(BoundedLine::Data(bytes)));
            }
        }
    }
}

fn looks_like_header_frame(first_non_blank_line: &[u8]) -> bool {
    let trimmed_start = trim_ascii_start(first_non_blank_line);
    starts_with_ignore_ascii_case(trimmed_start, b"content-length:")
        || starts_with_ignore_ascii_case(trimmed_start, b"content-type:")
}

fn starts_with_ignore_ascii_case(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn trim_ascii_start(mut bytes: &[u8]) -> &[u8] {
    while let Some((first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

fn read_content_length_frame(
    input: &mut dyn BufRead,
    first_header: Option<Vec<u8>>,
) -> Result<ReadFrameOutcome, CliError> {
    let mut header_bytes_seen = 0usize;
    let mut content_length: Option<usize> = None;
    let mut pending = first_header;
    let mut saw_any_header = false;

    loop {
        let line_bytes = if let Some(first) = pending.take() {
            first
        } else {
            match read_single_line_bounded(input, MAX_HEADER_BLOCK_BYTES)? {
                None => {
                    if !saw_any_header {
                        return Ok(ReadFrameOutcome::Eof);
                    }
                    return Ok(ReadFrameOutcome::HeaderParseError);
                }
                Some(BoundedLine::Oversized) => return Ok(ReadFrameOutcome::HeaderParseError),
                Some(BoundedLine::Data(b)) => b,
            }
        };

        if line_bytes.is_empty() {
            if !saw_any_header {
                // Skip leading blank lines between frames.
                continue;
            }
            break;
        }

        saw_any_header = true;
        header_bytes_seen = header_bytes_seen.saturating_add(line_bytes.len());
        if header_bytes_seen > MAX_HEADER_BLOCK_BYTES {
            return Ok(ReadFrameOutcome::HeaderParseError);
        }

        let Ok(line_str) = std::str::from_utf8(&line_bytes) else {
            return Ok(ReadFrameOutcome::HeaderParseError);
        };
        let Some((name, val)) = line_str.split_once(':') else {
            return Ok(ReadFrameOutcome::HeaderParseError);
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            let Ok(parsed_len) = val.trim().parse::<usize>() else {
                return Ok(ReadFrameOutcome::HeaderParseError);
            };
            content_length = Some(parsed_len);
        }
    }

    let Some(body_len) = content_length else {
        return Ok(ReadFrameOutcome::HeaderParseError);
    };
    if body_len > MAX_MCP_MESSAGE_BYTES {
        return Ok(ReadFrameOutcome::OversizedError);
    }

    let mut body = vec![0u8; body_len];
    input.read_exact(&mut body).map_err(|source| CliError::Io {
        context: "unexpected EOF while reading Content-Length MCP payload".to_owned(),
        source,
    })?;
    Ok(ReadFrameOutcome::Message(body))
}

fn write_mcp_frame(
    output: &mut dyn Write,
    framing: FramingMode,
    message: &Json,
) -> Result<(), CliError> {
    let encoded = message.dump().map_err(|source| CliError::Json {
        context: "failed to serialise MCP JSON-RPC response",
        source,
    })?;
    let io_err = |source| CliError::Io {
        context: "failed writing MCP stdio response".to_owned(),
        source,
    };
    match framing {
        FramingMode::ContentLength => {
            let header = format!("Content-Length: {}\r\n\r\n", encoded.len());
            output.write_all(header.as_bytes()).map_err(io_err)?;
            output.write_all(&encoded).map_err(io_err)?;
        }
        FramingMode::LineDelimited => {
            output.write_all(&encoded).map_err(io_err)?;
            output.write_all(b"\n").map_err(io_err)?;
        }
    }
    output.flush().map_err(io_err)
}

// ============================================================================
// 2. JSON-RPC 2.0 Envelope & MCP Lifecycle Dispatch
// ============================================================================

fn json_signed_int(code: i64) -> Json {
    if let Ok(pos) = u64::try_from(code) {
        return Json::integer(pos);
    }
    let text = code.to_string();
    parse_json_limited(text.as_bytes(), JsonLimits::default()).unwrap_or_else(|_| Json::integer(0))
}

fn jsonrpc_result_response(id: Json, result: Json) -> Json {
    Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_error_response(id: Json, code: i64, message: &str) -> Json {
    Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", id),
        (
            "error",
            Json::new_object([
                ("code", json_signed_int(code)),
                ("message", Json::from(message)),
            ]),
        ),
    ])
}

fn is_valid_jsonrpc_id(val: &Json) -> bool {
    matches!(val.kind(), Kind::String | Kind::Number | Kind::Null)
}

fn handle_raw_jsonrpc_message(
    raw_bytes: &[u8],
    opts: &McpOptions,
    layout: &RuntimeLayout,
    frozen_tools: &Json,
) -> Option<Json> {
    let parsed = match parse_json_limited(raw_bytes, JsonLimits::default()) {
        Ok(doc) => doc,
        Err(_) => {
            return Some(jsonrpc_error_response(
                Json::Null,
                JSONRPC_PARSE_ERROR,
                "Parse error",
            ));
        }
    };

    if parsed.kind() != Kind::Object {
        return Some(jsonrpc_error_response(
            Json::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: expected JSON-RPC 2.0 object",
        ));
    }

    let raw_id_opt = parsed.find("id").ok().flatten().cloned();
    if let Some(ref id_val) = raw_id_opt
        && !is_valid_jsonrpc_id(id_val)
    {
        return Some(jsonrpc_error_response(
            Json::Null,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: 'id' must be a string, number, or null",
        ));
    }
    let error_id = raw_id_opt.clone().unwrap_or(Json::Null);

    let version_ok = parsed
        .find("jsonrpc")
        .ok()
        .flatten()
        .and_then(json_str)
        .is_some_and(|v| v == "2.0");
    if !version_ok {
        return Some(jsonrpc_error_response(
            error_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: 'jsonrpc' must be \"2.0\"",
        ));
    }

    let Some(method) = parsed
        .find("method")
        .ok()
        .flatten()
        .and_then(json_str)
        .filter(|m| !m.is_empty())
    else {
        return Some(jsonrpc_error_response(
            error_id,
            JSONRPC_INVALID_REQUEST,
            "Invalid Request: missing string 'method'",
        ));
    };

    let params = parsed.find("params").ok().flatten();
    if let Some(p) = params
        && !matches!(p.kind(), Kind::Object | Kind::Array | Kind::Null)
    {
        return raw_id_opt.map(|id| {
            jsonrpc_error_response(
                id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'params' must be an object or array",
            )
        });
    }

    // Notifications (requests without an "id" member) never emit a response frame.
    let req_id = raw_id_opt?;

    match method {
        "initialize" => {
            let negotiated = params
                .and_then(|p| p.find("protocolVersion").ok().flatten())
                .and_then(json_str)
                .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let result = Json::new_object([
                ("protocolVersion", Json::from(negotiated)),
                (
                    "capabilities",
                    Json::new_object([(
                        "tools",
                        Json::new_object([("listChanged", Json::from(false))]),
                    )]),
                ),
                (
                    "serverInfo",
                    Json::new_object([
                        ("name", Json::from("tokspur")),
                        ("version", Json::from(crate::VERSION)),
                    ]),
                ),
            ]);
            Some(jsonrpc_result_response(req_id, result))
        }
        "ping" => Some(jsonrpc_result_response(req_id, Json::Object(Vec::new()))),
        "tools/list" => {
            let result = Json::new_object([("tools", frozen_tools.clone())]);
            Some(jsonrpc_result_response(req_id, result))
        }
        "tools/call" => Some(dispatch_tools_call(req_id, params, opts, layout)),
        _ => Some(jsonrpc_error_response(
            req_id,
            JSONRPC_METHOD_NOT_FOUND,
            "Method not found",
        )),
    }
}

fn dispatch_tools_call(
    req_id: Json,
    params: Option<&Json>,
    opts: &McpOptions,
    layout: &RuntimeLayout,
) -> Json {
    let Some(params_obj) = params.filter(|p| p.kind() == Kind::Object) else {
        return jsonrpc_error_response(
            req_id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: tools/call requires a params object",
        );
    };
    let Some(tool_name) = params_obj
        .find("name")
        .ok()
        .flatten()
        .and_then(json_str)
        .filter(|n| !n.is_empty())
    else {
        return jsonrpc_error_response(
            req_id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: tools/call requires string 'name'",
        );
    };

    let empty_args = Json::Object(Vec::new());
    let args = match params_obj.find("arguments").ok().flatten() {
        None | Some(Json::Null) => &empty_args,
        Some(v) if v.kind() == Kind::Object => v,
        Some(_) => {
            return jsonrpc_error_response(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "Invalid params: tools/call 'arguments' must be a JSON object",
            );
        }
    };

    let tool_outcome = match tool_name {
        "inspect_document" => tool_inspect_document(args, layout),
        "inspect_clause" => tool_inspect_clause(args, layout),
        "search_corpus" => tool_search_corpus(args, layout),
        "review_status" => tool_review_status(args, layout),
        "export_docx" => tool_export_docx(args, layout),
        "run_review" => tool_run_review(args, opts, layout),
        _ => {
            return jsonrpc_error_response(
                req_id,
                JSONRPC_INVALID_PARAMS,
                &format!("Unknown tool '{tool_name}'"),
            );
        }
    };

    match tool_outcome {
        Ok(structured) => {
            let text = format_pretty_sorted_json(&structured)
                .ok()
                .and_then(|b| String::from_utf8(b).ok())
                .map(|s| s.trim_end().to_owned())
                .unwrap_or_else(|| "{}".to_owned());
            let result = Json::new_object([
                ("isError", Json::from(false)),
                (
                    "content",
                    Json::Array(vec![Json::new_object([
                        ("type", Json::from("text")),
                        ("text", Json::from(text)),
                    ])]),
                ),
                ("structuredContent", structured),
            ]);
            jsonrpc_result_response(req_id, result)
        }
        Err(err_msg) => {
            let result = Json::new_object([
                ("isError", Json::from(true)),
                (
                    "content",
                    Json::Array(vec![Json::new_object([
                        ("type", Json::from("text")),
                        ("text", Json::from(err_msg)),
                    ])]),
                ),
            ]);
            jsonrpc_result_response(req_id, result)
        }
    }
}

// ============================================================================
// 3. Frozen, Deterministic Tool Schemas (`tools/list`)
// ============================================================================

fn build_frozen_tools_list() -> Json {
    Json::Array(vec![
        Json::new_object([
            ("name", Json::from("inspect_document")),
            (
                "description",
                Json::from(
                    "Ingest a local .docx, .pdf, .md, or .txt agreement file and return its raw SHA-256, format, clause count, and clause provenance metadata.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([(
                            "path",
                            Json::new_object([
                                ("type", Json::from("string")),
                                (
                                    "description",
                                    Json::from(
                                        "Local path to the .docx, .pdf, .md, or .txt agreement file.",
                                    ),
                                ),
                            ]),
                        )]),
                    ),
                    ("required", Json::Array(vec![Json::from("path")])),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("inspect_clause")),
            (
                "description",
                Json::from(
                    "Ingest a local agreement and return one clause's full text, canonical sentence spans (C01.S1..), and attached one-hop definition or cross-referenced contract spans.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([
                            (
                                "path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local path to the .docx, .pdf, .md, or .txt agreement file.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "clause_id",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Clause identifier to inspect, for example \"1\".",
                                        ),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "required",
                        Json::Array(vec![Json::from("path"), Json::from("clause_id")]),
                    ),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("search_corpus")),
            (
                "description",
                Json::from(
                    "Run deterministic lexical and CJK BM25 retrieval over a local reference corpus file or directory.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([
                            (
                                "corpus_path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local path to a reference corpus file or directory.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "query",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Keywords, phrase, or statutory locator to search for.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "limit",
                                Json::new_object([
                                    ("type", Json::from("integer")),
                                    (
                                        "description",
                                        Json::from(
                                            "Maximum ranked matches to return (default 5, clamped to 1..=20).",
                                        ),
                                    ),
                                    ("minimum", Json::integer(1)),
                                    ("maximum", Json::integer(20)),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "required",
                        Json::Array(vec![Json::from("corpus_path"), Json::from("query")]),
                    ),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("review_status")),
            (
                "description",
                Json::from(
                    "Inspect an existing local review session directory (session.json and notes.json) and return completion progress, verification counts, and Top 3 priorities.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([(
                            "session_dir",
                            Json::new_object([
                                ("type", Json::from("string")),
                                (
                                    "description",
                                    Json::from("Local path to the review session directory."),
                                ),
                            ]),
                        )]),
                    ),
                    ("required", Json::Array(vec![Json::from("session_dir")])),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("export_docx")),
            (
                "description",
                Json::from(
                    "Export a review session onto an annotated .docx contract with anchored margin comments, Top 3 executive summary table, and optional tracked changes.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([
                            (
                                "source_docx",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from("Local path to the original .docx contract."),
                                    ),
                                ]),
                            ),
                            (
                                "session_dir",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local path to the review session directory containing notes.json.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "output_docx",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local destination path for the annotated .docx output (must differ from source_docx).",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "track_changes",
                                Json::new_object([
                                    ("type", Json::from("boolean")),
                                    (
                                        "description",
                                        Json::from(
                                            "Emit OOXML tracked-change deletions and insertions for unambiguous express-term replacements (default false).",
                                        ),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    (
                        "required",
                        Json::Array(vec![
                            Json::from("source_docx"),
                            Json::from("session_dir"),
                            Json::from("output_docx"),
                        ]),
                    ),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
        Json::new_object([
            ("name", Json::from("run_review")),
            (
                "description",
                Json::from(
                    "Run or resume a local contract review session against loopback 127.0.0.1 tokspur-server, optionally exporting an annotated .docx upon completion.",
                ),
            ),
            (
                "inputSchema",
                Json::new_object([
                    ("type", Json::from("object")),
                    (
                        "properties",
                        Json::new_object([
                            (
                                "session_dir",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local directory for new review state or existing session when resume is true.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "resume",
                                Json::new_object([
                                    ("type", Json::from("boolean")),
                                    (
                                        "description",
                                        Json::from(
                                            "Resume an existing review session in session_dir (default false).",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "document_path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Local path to the agreement file (.docx, .pdf, .md, or .txt).",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "corpus_path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Optional local path to a reference corpus file or directory.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "rubric_path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Optional local path to a domain review rubric JSON file.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "evidence_ledger",
                                Json::new_object([
                                    ("type", Json::from("boolean")),
                                    (
                                        "description",
                                        Json::from(
                                            "Enable compact evidence-ledger mode on a new review session.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "verify_claims",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "enum",
                                        Json::Array(vec![
                                            Json::from("off"),
                                            Json::from("auto"),
                                            Json::from("audit"),
                                            Json::from("deferred"),
                                        ]),
                                    ),
                                    (
                                        "description",
                                        Json::from(
                                            "Claim verification mode for a new evidence-ledger review session.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "language",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "enum",
                                        Json::Array(vec![
                                            Json::from("japanese"),
                                            Json::from("bilingual"),
                                            Json::from("english"),
                                        ]),
                                    ),
                                    (
                                        "description",
                                        Json::from("Optional review output language override."),
                                    ),
                                ]),
                            ),
                            (
                                "export_docx_path",
                                Json::new_object([
                                    ("type", Json::from("string")),
                                    (
                                        "description",
                                        Json::from(
                                            "Optional output path to export an annotated .docx after review completion.",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "track_changes",
                                Json::new_object([
                                    ("type", Json::from("boolean")),
                                    (
                                        "description",
                                        Json::from(
                                            "Enable OOXML tracked changes when export_docx_path is supplied (default false).",
                                        ),
                                    ),
                                ]),
                            ),
                            (
                                "port",
                                Json::new_object([
                                    ("type", Json::from("integer")),
                                    ("minimum", Json::integer(1024)),
                                    ("maximum", Json::integer(65535)),
                                    (
                                        "description",
                                        Json::from(
                                            "Optional loopback 127.0.0.1 TCP port override (1024..65535).",
                                        ),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                    ("required", Json::Array(vec![Json::from("session_dir")])),
                    ("additionalProperties", Json::from(false)),
                ]),
            ),
        ]),
    ])
}

// ============================================================================
// 4. Zero-Egress Path Security & Argument Validation Helpers
// ============================================================================

fn ensure_allowed_keys(args: &Json, allowed: &[&str], tool_name: &str) -> Result<(), String> {
    let fields = args
        .object()
        .map_err(|_| format!("{tool_name} arguments must be a JSON object"))?;
    for (raw_key, _) in fields {
        let key = std::str::from_utf8(raw_key).unwrap_or("");
        if !allowed.contains(&key) {
            return Err(format!("unknown argument '{key}' for tool '{tool_name}'"));
        }
    }
    Ok(())
}

fn req_str_arg<'a>(args: &'a Json, key: &str, tool_name: &str) -> Result<&'a str, String> {
    let val = args
        .find(key)
        .ok()
        .flatten()
        .ok_or_else(|| format!("{tool_name} requires string argument '{key}'"))?;
    let s =
        json_str(val).ok_or_else(|| format!("{tool_name} argument '{key}' must be a string"))?;
    if s.trim().is_empty() {
        return Err(format!("{tool_name} argument '{key}' must not be empty"));
    }
    Ok(s)
}

fn opt_str_arg<'a>(args: &'a Json, key: &str, tool_name: &str) -> Result<Option<&'a str>, String> {
    match args.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let s = json_str(v)
                .ok_or_else(|| format!("{tool_name} argument '{key}' must be a string"))?;
            if s.trim().is_empty() {
                return Err(format!("{tool_name} argument '{key}' must not be empty"));
            }
            Ok(Some(s))
        }
    }
}

fn opt_bool_arg(args: &Json, key: &str, default: bool, tool_name: &str) -> Result<bool, String> {
    match args.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .boolean()
            .map_err(|_| format!("{tool_name} argument '{key}' must be a boolean")),
    }
}

fn resolve_mcp_path(
    raw_input: &str,
    label: &str,
    layout: &RuntimeLayout,
) -> Result<PathBuf, String> {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if trimmed.contains('\0') {
        return Err(format!("{label} contains a NUL byte"));
    }
    if trimmed.contains("://") {
        return Err(format!(
            "{label} must be a local filesystem path; remote URIs are refused"
        ));
    }

    let candidate = Path::new(trimmed);
    let abs = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        let cwd = std::env::current_dir()
            .map_err(|e| format!("cannot resolve working directory for {label}: {e}"))?;
        cwd.join(candidate)
    };

    let mut normalised = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(format!("{label} must not contain '..' parent traversal"));
            }
            other => normalised.push(other.as_os_str()),
        }
    }

    let clean = validate_clean_absolute_path(&normalised, label).map_err(|e| e.to_string())?;
    ensure_no_symlink_components(&clean, label).map_err(|e| e.to_string())?;

    if let RuntimeLayout::Staged(staged) = layout
        && at_or_below_directory(&clean, &staged.package_dir).map_err(|e| e.to_string())?
    {
        return Err(format!(
            "{label} must be outside the immutable package directory"
        ));
    }

    Ok(clean)
}

// ============================================================================
// 5. Six Frozen Zero-Egress Tool Implementations
// ============================================================================

fn tool_inspect_document(args: &Json, layout: &RuntimeLayout) -> Result<Json, String> {
    ensure_allowed_keys(args, &["path"], "inspect_document")?;
    let raw_path = req_str_arg(args, "path", "inspect_document")?;
    let doc_path = resolve_mcp_path(raw_path, "document path", layout)?;

    let ingested = ingest_document_file(&doc_path).map_err(|e| e.to_string())?;
    let clauses_json: Vec<Json> = ingested
        .clauses
        .iter()
        .map(|c| {
            Json::new_object([
                ("id", Json::from(c.id.as_str())),
                ("title", Json::from(c.title.as_str())),
                ("text_sha256", Json::from(c.text_sha256.as_str())),
                (
                    "provenance",
                    c.provenance
                        .as_ref()
                        .map_or(Json::Null, ClauseProvenance::to_json),
                ),
            ])
        })
        .collect();

    Ok(Json::new_object([
        ("source_sha256", Json::from(ingested.source_sha256)),
        ("format", Json::from(ingested.format.as_str())),
        ("clause_count", Json::integer(ingested.clauses.len() as u64)),
        ("clauses", Json::Array(clauses_json)),
    ]))
}

fn tool_inspect_clause(args: &Json, layout: &RuntimeLayout) -> Result<Json, String> {
    ensure_allowed_keys(args, &["path", "clause_id"], "inspect_clause")?;
    let raw_path = req_str_arg(args, "path", "inspect_clause")?;
    let requested_id = req_str_arg(args, "clause_id", "inspect_clause")?.trim();
    let doc_path = resolve_mcp_path(raw_path, "document path", layout)?;

    let ingested = ingest_document_file(&doc_path).map_err(|e| e.to_string())?;
    let Some(clause) = ingested.clauses.iter().find(|c| c.id == requested_id) else {
        let available: Vec<&str> = ingested
            .clauses
            .iter()
            .take(24)
            .map(|c| c.id.as_str())
            .collect();
        return Err(format!(
            "clause_id '{requested_id}' not found in document (available: {})",
            available.join(", ")
        ));
    };

    let japanese_labels = infer_japanese_labels(&ingested.clauses);
    let mut registry = clause_evidence(&clause.id, &clause.title, &clause.text, japanese_labels)?;
    let primary_count = registry.spans.len();

    attach_one_hop_related_clauses(&mut registry, &ingested.clauses, clause, japanese_labels)?;
    verify_registry_against_clause(&registry, &clause.text)?;

    let primary_spans: Vec<Json> = registry.spans[..primary_count]
        .iter()
        .map(span_to_primary_json)
        .collect();
    let related_spans: Vec<Json> = registry.spans[primary_count..]
        .iter()
        .map(span_to_related_json)
        .collect();

    Ok(Json::new_object([
        ("id", Json::from(clause.id.as_str())),
        ("title", Json::from(clause.title.as_str())),
        ("text", Json::from(clause.text.as_str())),
        ("text_sha256", Json::from(clause.text_sha256.as_str())),
        (
            "provenance",
            clause
                .provenance
                .as_ref()
                .map_or(Json::Null, ClauseProvenance::to_json),
        ),
        ("spans", Json::Array(primary_spans)),
        ("related_spans", Json::Array(related_spans)),
    ]))
}

fn span_to_primary_json(span: &EvidenceSpan) -> Json {
    Json::new_object([
        ("id", Json::from(span.id.as_str())),
        ("label", Json::from(span.label.as_str())),
        ("quote", Json::from(span.quote.as_str())),
        ("byte_start", Json::integer(span.byte_start as u64)),
        ("byte_end", Json::integer(span.byte_end as u64)),
        ("span_sha256", Json::from(span.span_sha256.as_str())),
    ])
}

fn span_to_related_json(span: &EvidenceSpan) -> Json {
    Json::new_object([
        ("id", Json::from(span.id.as_str())),
        ("clause_id", Json::from(span.clause_id.as_str())),
        ("label", Json::from(span.label.as_str())),
        ("quote", Json::from(span.quote.as_str())),
        ("byte_start", Json::integer(span.byte_start as u64)),
        ("byte_end", Json::integer(span.byte_end as u64)),
        ("span_sha256", Json::from(span.span_sha256.as_str())),
    ])
}

fn infer_japanese_labels(clauses: &[ClauseInput]) -> bool {
    !clauses.is_empty()
        && clauses.iter().all(|c| {
            contains_japanese(&c.text)
                && c.text.chars().filter(char::is_ascii_alphabetic).count()
                    <= c.text
                        .chars()
                        .filter(
                            |&ch| matches!(ch, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}'),
                        )
                        .count()
        })
}

fn mentions_ascii_locator(text: &str, reference: &str) -> bool {
    text.match_indices(reference).any(|(i, _)| {
        !text[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
            && !text[i + reference.len()..].starts_with(|c: char| {
                c.is_ascii_digit()
                    || c == '.'
                        && text[i + reference.len() + 1..]
                            .starts_with(|ch: char| ch.is_ascii_digit())
            })
    })
}

fn fold_ascii_fullwidth_lower(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(ch as u32 - 0xfee0).unwrap_or(ch),
            '\u{3000}' => ' ',
            _ => ch,
        };
        for lc in mapped.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

fn extract_japanese_article_key(text: &str) -> Option<String> {
    let after_dai = text.strip_prefix('第')?;
    let digit_end = after_dai
        .find(|c: char| {
            !(c.is_ascii_digit()
                || "０１２３４５６７８９〇零一二三四五六七八九十百千万".contains(c))
        })
        .unwrap_or(after_dai.len());
    if digit_end == 0 {
        return None;
    }
    let n = crate::review::ingest::parse_japanese_numeral(&after_dai[..digit_end])?;
    let mut rest = after_dai[digit_end..].strip_prefix('条')?;
    let mut key = format!("第{n}条");
    while let Some(after_no) = rest.strip_prefix('の') {
        let sub_end = after_no
            .find(|c: char| {
                !(c.is_ascii_digit()
                    || "０１２３４５６７８９〇零一二三四五六七八九十百千万".contains(c))
            })
            .unwrap_or(after_no.len());
        if sub_end == 0 {
            break;
        }
        let Some(sub_n) = crate::review::ingest::parse_japanese_numeral(&after_no[..sub_end])
        else {
            break;
        };
        key.push_str(&format!("の{sub_n}"));
        rest = &after_no[sub_end..];
    }
    Some(key)
}

fn attach_one_hop_related_clauses(
    registry: &mut ClauseRegistry,
    clauses: &[ClauseInput],
    current: &ClauseInput,
    japanese_labels: bool,
) -> Result<(), String> {
    let folded_text = fold_ascii_fullwidth_lower(&current.text);
    let referenced_articles: BTreeSet<String> = folded_text
        .match_indices('第')
        .filter_map(|(i, _)| extract_japanese_article_key(&folded_text[i..]))
        .collect();

    let mut used_bytes = 0usize;
    let mut attached_count = 0usize;

    for other in clauses {
        if other.id == current.id {
            continue;
        }
        let title_lower = fold_ascii_fullwidth_lower(&other.title);
        let mut parts = title_lower.split_whitespace();
        let first = parts.next().unwrap_or_default();
        let number = match first {
            "clause" | "article" | "section" => parts.next().unwrap_or_default(),
            _ => first,
        }
        .trim_end_matches('.');

        let locator = if !number.is_empty()
            && number
                .split('.')
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            number
        } else if let Some((article, _)) = first
            .strip_prefix('第')
            .and_then(|s| s.split_once('条'))
            .filter(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        {
            article
        } else {
            other.id.as_str()
        };

        let base_article = format!("第{locator}条");
        let target_article =
            extract_japanese_article_key(first).unwrap_or_else(|| base_article.clone());

        let explicit = referenced_articles.contains(&target_article)
            || (target_article == base_article
                && (mentions_ascii_locator(&folded_text, &format!("clause {locator}"))
                    || mentions_ascii_locator(&folded_text, &format!("article {locator}"))
                    || mentions_ascii_locator(&folded_text, &format!("section {locator}"))));

        let is_definitions = title_lower.contains("definitions")
            || title_lower.contains("defined terms")
            || title_lower.contains("定義");

        if !(is_definitions || explicit) {
            continue;
        }

        if used_bytes.saturating_add(other.text.len()) > 32_768 || attached_count >= 8 {
            break;
        }
        used_bytes = used_bytes.saturating_add(other.text.len());
        attached_count += 1;

        let rel_reg = clause_evidence(&other.id, &other.title, &other.text, japanese_labels)?;
        registry.merge_reference_spans(
            RetrievedSource {
                source_id: rel_reg.clause_id,
                title: rel_reg.title,
                text: rel_reg.clause_text,
                text_sha256: rel_reg.clause_sha256,
            },
            &rel_reg.spans,
        );
    }
    Ok(())
}

fn tool_search_corpus(args: &Json, layout: &RuntimeLayout) -> Result<Json, String> {
    ensure_allowed_keys(args, &["corpus_path", "query", "limit"], "search_corpus")?;
    let raw_corpus = req_str_arg(args, "corpus_path", "search_corpus")?;
    let query = req_str_arg(args, "query", "search_corpus")?.trim();
    let limit = match args.find("limit").ok().flatten() {
        None | Some(Json::Null) => 5usize,
        Some(v) => {
            let lexeme = v
                .number_lexeme()
                .map_err(|_| "search_corpus 'limit' must be an integer".to_owned())?;
            let signed = from_chars_i64(lexeme)
                .ok_or_else(|| "search_corpus 'limit' must be an integer".to_owned())?;
            usize::try_from(signed.clamp(1, 20)).unwrap_or(5)
        }
    };

    let corpus_path = resolve_mcp_path(raw_corpus, "corpus path", layout)?;
    let corpus = load_corpus_path(&corpus_path).map_err(|e| e.to_string())?;
    let matches = rank_corpus_matches(&corpus, query, limit);

    Ok(Json::new_object([
        ("query", Json::from(query)),
        ("corpus_sha256", Json::from(corpus.corpus_sha256)),
        ("matches", Json::Array(matches)),
    ]))
}

fn rank_corpus_matches(corpus: &Corpus, query: &str, limit: usize) -> Vec<Json> {
    let clamped = limit.clamp(1, 20);
    let primary_search = corpus.search_json(query, clamped.min(10));
    let mut matches = Vec::new();
    let mut included_ids = BTreeSet::new();

    if let Some(results) = primary_search
        .find("results")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
    {
        for hit in results {
            let Some(ref_id) = hit.find("reference_id").ok().flatten().and_then(json_str) else {
                continue;
            };
            let Some(doc) = corpus.get(ref_id) else {
                continue;
            };
            let score = hit
                .find("score")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .unwrap_or(1);
            let matching_spans = hit
                .find("matching_spans")
                .ok()
                .flatten()
                .cloned()
                .unwrap_or_else(|| Json::Array(Vec::new()));
            included_ids.insert(doc.id.clone());
            matches.push(corpus_doc_match_json(doc, score, matching_spans));
        }
    }

    // If caller requested limit in 11..=20 and at least 10 documents matched, rank remaining docs.
    if clamped > 10 && matches.len() == 10 && corpus.documents.len() > 10 {
        let tokens = extract_fallback_search_grams(query);
        let mut extra_hits: Vec<(u64, usize)> = Vec::new();
        for (idx, doc) in corpus.documents.iter().enumerate() {
            if included_ids.contains(&doc.id) {
                continue;
            }
            let sc = score_fallback_doc(doc, &tokens);
            if sc > 0 {
                extra_hits.push((sc, idx));
            }
        }
        extra_hits.sort_by_key(|&(sc, idx)| (Reverse(sc), idx));
        for (sc, idx) in extra_hits.into_iter().take(clamped - matches.len()) {
            let doc = &corpus.documents[idx];
            matches.push(corpus_doc_match_json(doc, sc, Json::Array(Vec::new())));
        }
    }

    matches.truncate(clamped);
    matches
}

fn corpus_doc_match_json(doc: &CorpusDocument, score: u64, matching_spans: Json) -> Json {
    Json::new_object([
        ("id", Json::from(doc.id.as_str())),
        ("title", Json::from(doc.title.as_str())),
        ("text", Json::from(doc.text.as_str())),
        ("sha256", Json::from(doc.source_sha256.as_str())),
        ("score", Json::integer(score)),
        ("matching_spans", matching_spans),
    ])
}

fn extract_fallback_search_grams(query: &str) -> Vec<String> {
    let lower = fold_ascii_fullwidth_lower(query);
    let mut grams = BTreeSet::new();
    for word in lower.split(|c: char| !c.is_alphanumeric()) {
        let trimmed = word.trim();
        if trimmed.chars().count() >= 2 {
            grams.insert(trimmed.to_owned());
        }
    }
    let cjk: Vec<char> = lower
        .chars()
        .filter(|&ch| matches!(ch, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}'))
        .collect();
    for win in cjk.windows(2) {
        grams.insert(win.iter().collect());
    }
    for win in cjk.windows(3) {
        grams.insert(win.iter().collect());
    }
    grams.into_iter().collect()
}

fn score_fallback_doc(doc: &CorpusDocument, grams: &[String]) -> u64 {
    if grams.is_empty() {
        return 0;
    }
    let title = fold_ascii_fullwidth_lower(&doc.title);
    let body = fold_ascii_fullwidth_lower(&doc.text);
    let mut score = 0u64;
    for g in grams {
        if title.contains(g) {
            score = score.saturating_add(4);
        }
        if body.contains(g) {
            score = score.saturating_add(2);
        }
    }
    score
}

fn tool_review_status(args: &Json, layout: &RuntimeLayout) -> Result<Json, String> {
    ensure_allowed_keys(args, &["session_dir"], "review_status")?;
    let raw_dir = req_str_arg(args, "session_dir", "review_status")?;
    let session_dir = resolve_mcp_path(raw_dir, "session directory", layout)?;
    read_review_status_json(&session_dir, None, None)
}

fn read_review_status_json(
    session_dir: &Path,
    summary_override: Option<&str>,
    exported_docx: Option<&Path>,
) -> Result<Json, String> {
    let dir_meta = fs::symlink_metadata(session_dir)
        .map_err(|e| format!("cannot inspect session directory: {e}"))?;
    if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
        return Err("session_dir must be an existing directory and not a symlink".to_owned());
    }

    let session_file = session_dir.join("session.json");
    let notes_file = session_dir.join("notes.json");

    let session_doc = if fs::symlink_metadata(&session_file).is_ok() {
        ensure_no_symlink_components(&session_file, "session.json").map_err(|e| e.to_string())?;
        let meta = fs::symlink_metadata(&session_file)
            .map_err(|e| format!("cannot inspect session.json: {e}"))?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err("session.json must be a regular file".to_owned());
        }
        Some(read_json_file(&session_file).map_err(|e| e.to_string())?)
    } else {
        None
    };

    let notes_doc = if fs::symlink_metadata(&notes_file).is_ok() {
        ensure_no_symlink_components(&notes_file, "notes.json").map_err(|e| e.to_string())?;
        let meta = fs::symlink_metadata(&notes_file)
            .map_err(|e| format!("cannot inspect notes.json: {e}"))?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err("notes.json must be a regular file".to_owned());
        }
        Some(read_json_file(&notes_file).map_err(|e| e.to_string())?)
    } else {
        None
    };

    if session_doc.is_none() && notes_doc.is_none() {
        return Err(
            "review session directory contains neither session.json nor notes.json".to_owned(),
        );
    }

    let mode = session_doc
        .as_ref()
        .and_then(|d| d.find("mode").ok().flatten())
        .and_then(json_str)
        .or_else(|| {
            notes_doc
                .as_ref()
                .and_then(|d| d.find("mode").ok().flatten())
                .and_then(json_str)
        })
        .unwrap_or_else(|| {
            if let Some(arr) = notes_doc.as_ref().and_then(|d| d.array().ok())
                && arr
                    .iter()
                    .any(|item| item.find("findings").ok().flatten().is_some())
            {
                "evidence_ledger"
            } else {
                "stock"
            }
        })
        .to_owned();

    let language = session_doc
        .as_ref()
        .and_then(|d| d.find("language").ok().flatten())
        .and_then(json_str)
        .or_else(|| {
            notes_doc
                .as_ref()
                .and_then(|d| d.find("language").ok().flatten())
                .and_then(json_str)
        })
        .unwrap_or("english")
        .to_owned();

    let completed_clauses = if let Some(s_notes) = session_doc
        .as_ref()
        .and_then(|d| d.find("notes").ok().flatten())
        .and_then(|v| v.array().ok())
    {
        s_notes.len() as u64
    } else if let Some(n_clauses) = notes_doc
        .as_ref()
        .and_then(|d| d.find("clauses").ok().flatten())
        .and_then(|v| v.array().ok())
    {
        n_clauses.len() as u64
    } else if let Some(n_arr) = notes_doc.as_ref().and_then(|d| d.array().ok()) {
        n_arr.len() as u64
    } else {
        0
    };

    let total_clauses = if let Some(s_clauses) = session_doc
        .as_ref()
        .and_then(|d| d.find("clauses").ok().flatten())
        .and_then(|v| v.array().ok())
    {
        s_clauses.len() as u64
    } else {
        completed_clauses
    };

    let verification = if let Some(v) = notes_doc
        .as_ref()
        .and_then(|d| d.find("verification").ok().flatten())
    {
        v.clone()
    } else if let Some(ledger_state) = session_doc
        .as_ref()
        .and_then(|d| d.find("ledger_state").ok().flatten())
    {
        let schedule = ledger_state
            .find("schedule")
            .ok()
            .flatten()
            .and_then(json_str)
            .unwrap_or("off");
        let mut counts = BTreeMap::<String, u64>::new();
        if let Some(records) = ledger_state
            .find("records")
            .ok()
            .flatten()
            .and_then(|v| v.object().ok())
        {
            for (_, rec) in records {
                let rec_status = rec
                    .find("status")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .unwrap_or("off");
                if let Some(verdicts) = rec
                    .find("verdicts")
                    .ok()
                    .flatten()
                    .and_then(|v| v.array().ok())
                    && !verdicts.is_empty()
                {
                    for vd in verdicts {
                        let st = vd
                            .find("verdict")
                            .ok()
                            .flatten()
                            .and_then(json_str)
                            .unwrap_or(rec_status);
                        *counts.entry(st.to_owned()).or_default() += 1;
                    }
                } else if let Some(findings) = rec
                    .find("args")
                    .ok()
                    .flatten()
                    .and_then(|a| a.find("findings").ok().flatten())
                    .and_then(|f| f.array().ok())
                {
                    *counts.entry(rec_status.to_owned()).or_default() += findings.len() as u64;
                }
            }
        }
        Json::new_object([
            ("schedule", Json::from(schedule)),
            (
                "counts",
                Json::Object(
                    counts
                        .into_iter()
                        .map(|(k, v)| (k.into_bytes(), Json::integer(v)))
                        .collect(),
                ),
            ),
        ])
    } else {
        Json::Null
    };

    let priorities = notes_doc
        .as_ref()
        .and_then(|d| d.find("priorities").ok().flatten())
        .filter(|v| v.kind() == Kind::Array)
        .cloned()
        .unwrap_or_else(|| Json::Array(Vec::new()));

    let mut fields = vec![
        (b"mode".to_vec(), Json::from(mode)),
        (b"language".to_vec(), Json::from(language)),
        (
            b"completed_clauses".to_vec(),
            Json::integer(completed_clauses),
        ),
        (b"total_clauses".to_vec(), Json::integer(total_clauses)),
        (
            b"complete".to_vec(),
            Json::from(total_clauses > 0 && completed_clauses >= total_clauses),
        ),
        (b"verification".to_vec(), verification),
        (b"priorities".to_vec(), priorities),
    ];
    if let Some(summary) = summary_override.map(str::trim).filter(|s| !s.is_empty()) {
        fields.push((b"summary".to_vec(), Json::from(summary)));
    }
    if let Some(out_docx) = exported_docx {
        fields.push((
            b"output_docx".to_vec(),
            Json::from(out_docx.display().to_string()),
        ));
    }

    Ok(Json::Object(fields))
}

fn tool_export_docx(args: &Json, layout: &RuntimeLayout) -> Result<Json, String> {
    ensure_allowed_keys(
        args,
        &["source_docx", "session_dir", "output_docx", "track_changes"],
        "export_docx",
    )?;
    let raw_src = req_str_arg(args, "source_docx", "export_docx")?;
    let raw_sess = req_str_arg(args, "session_dir", "export_docx")?;
    let raw_out = req_str_arg(args, "output_docx", "export_docx")?;
    let track_changes = opt_bool_arg(args, "track_changes", false, "export_docx")?;

    let source_docx = resolve_mcp_path(raw_src, "source DOCX path", layout)?;
    let session_dir = resolve_mcp_path(raw_sess, "session directory", layout)?;
    let output_docx = resolve_mcp_path(raw_out, "output DOCX path", layout)?;

    export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &session_dir,
        output_docx: &output_docx,
        track_changes,
    })
    .map_err(|e| e.to_string())?;

    ensure_no_symlink_components(&output_docx, "exported DOCX file").map_err(|e| e.to_string())?;
    let written = read_bounded(&output_docx, MAX_EXPORTED_DOCX_BYTES).map_err(|e| e.to_string())?;
    let digest = sha256_hex(&written);

    Ok(Json::new_object([
        ("output_docx", Json::from(output_docx.display().to_string())),
        ("sha256", Json::from(digest)),
        ("bytes", Json::integer(written.len() as u64)),
    ]))
}

fn tool_run_review(
    args: &Json,
    mcp_opts: &McpOptions,
    layout: &RuntimeLayout,
) -> Result<Json, String> {
    ensure_allowed_keys(
        args,
        &[
            "session_dir",
            "resume",
            "document_path",
            "corpus_path",
            "rubric_path",
            "evidence_ledger",
            "verify_claims",
            "language",
            "export_docx_path",
            "track_changes",
            "port",
        ],
        "run_review",
    )?;

    let raw_sess = req_str_arg(args, "session_dir", "run_review")?;
    let session_dir = resolve_mcp_path(raw_sess, "session directory", layout)?;
    let resume = opt_bool_arg(args, "resume", false, "run_review")?;

    let document_path = match opt_str_arg(args, "document_path", "run_review")? {
        Some(raw) => Some(resolve_mcp_path(raw, "document path", layout)?),
        None => None,
    };
    let corpus_path = match opt_str_arg(args, "corpus_path", "run_review")? {
        Some(raw) => Some(resolve_mcp_path(raw, "corpus path", layout)?),
        None => None,
    };
    let rubric_path = match opt_str_arg(args, "rubric_path", "run_review")? {
        Some(raw) => Some(resolve_mcp_path(raw, "rubric path", layout)?),
        None => None,
    };
    let export_docx_path = match opt_str_arg(args, "export_docx_path", "run_review")? {
        Some(raw) => Some(resolve_mcp_path(raw, "export DOCX path", layout)?),
        None => None,
    };
    let track_changes = opt_bool_arg(args, "track_changes", false, "run_review")?;

    if export_docx_path.is_some() {
        let Some(ref doc_p) = document_path else {
            return Err(
                "run_review with 'export_docx_path' requires 'document_path' pointing to the source .docx contract"
                    .to_owned(),
            );
        };
        let is_docx = doc_p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("docx"));
        if !is_docx {
            return Err(
                "run_review 'export_docx_path' requires a .docx 'document_path'".to_owned(),
            );
        }
    }

    let explicit_mode = match args.find("evidence_ledger").ok().flatten() {
        None | Some(Json::Null) => None,
        Some(v) => {
            let enabled = v
                .boolean()
                .map_err(|_| "run_review argument 'evidence_ledger' must be a boolean")?;
            Some(if enabled {
                ReviewMode::EvidenceLedger
            } else {
                ReviewMode::Stock
            })
        }
    };

    let verify_claims = match opt_str_arg(args, "verify_claims", "run_review")? {
        None => None,
        Some(v) => {
            if !matches!(v, "off" | "auto" | "audit" | "deferred") {
                return Err(
                    "run_review 'verify_claims' must be one of: off, auto, audit, deferred"
                        .to_owned(),
                );
            }
            Some(v.to_owned())
        }
    };

    let language = match opt_str_arg(args, "language", "run_review")? {
        None => None,
        Some(raw_lang) => Some(ReviewLanguage::parse(raw_lang).ok_or_else(|| {
            "run_review 'language' must be japanese, bilingual, or english".to_owned()
        })?),
    };

    let tool_port = match args.find("port").ok().flatten() {
        None | Some(Json::Null) => None,
        Some(v) => {
            let n = v.unsigned_integer().map_err(|_| {
                "run_review 'port' must be an integer between 1024 and 65535".to_owned()
            })?;
            let p = u16::try_from(n)
                .ok()
                .filter(|&p| p >= 1024)
                .ok_or_else(|| {
                    "run_review 'port' must be an unprivileged TCP port in 1024..=65535".to_owned()
                })?;
            Some(p)
        }
    };

    let api_key_file = match &mcp_opts.api_key_file {
        None => None,
        Some(p) => {
            let s = p
                .to_str()
                .ok_or_else(|| "API key file path is not valid UTF-8".to_owned())?;
            Some(resolve_mcp_path(s, "API key file", layout)?)
        }
    };

    let mut review_opts = ReviewOptions {
        verify_claims,
        clauses_path: None,
        document_path: document_path.clone(),
        corpus_path,
        rubric_path,
        session_dir: if resume {
            None
        } else {
            Some(session_dir.clone())
        },
        resume_dir: if resume {
            Some(session_dir.clone())
        } else {
            None
        },
        legacy_history_path: None,
        explicit_mode,
        language,
        port: tool_port.or(mcp_opts.port),
        api_key_file,
        ..ReviewOptions::default()
    };
    review_opts.max_rejections = 4;

    let mut summary_buf = Vec::new();
    run_review(layout, &review_opts, &mut summary_buf).map_err(|e| e.to_string())?;

    if let (Some(out_docx), Some(src_docx)) = (&export_docx_path, &document_path) {
        export_reviewed_docx(&DocxExportOptions {
            source_docx: src_docx,
            session_dir: &session_dir,
            output_docx: out_docx,
            track_changes,
        })
        .map_err(|e| e.to_string())?;
    }

    let summary_text = String::from_utf8(summary_buf).ok();
    read_review_status_json(
        &session_dir,
        summary_text.as_deref(),
        export_docx_path.as_deref(),
    )
}
