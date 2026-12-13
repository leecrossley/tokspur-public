//! Supported contract-review client (`tokspur review`) with explicit `--evidence-ledger` opt-in,
//! atomic session persistence, `--resume`, document-revision span checks, and legacy history resume.

pub mod corpus;
pub mod deflate;
pub mod http;
pub mod ingest;
pub mod ledger;
mod locators;
pub mod rubric;
pub mod session;
mod typed;
mod verification;

use std::fmt;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::Instant;

use tokspur_json::{Json, parse_json};
use tokspur_sys::host::host_thermal_state;
use tokspur_sys::stop_requested;

use crate::error::CliError;
use crate::layout::{ModelProfile, RuntimeLayout, ensure_no_symlink_components};
use crate::review::corpus::{Corpus, load_corpus_path};
use crate::review::http::{ChatTurnOutcome, post_chat_completion};
use crate::review::ingest::{DocumentFormat, ingest_document_file};
use crate::review::ledger::{
    ReviewLanguage, clause_evidence, contains_japanese, json_str, render_note_with_rubric,
};
use crate::review::rubric::load_rubric_file;
use crate::review::session::{
    ClauseInput, LookupReceipt, PendingLookup, RejectionReceipt, RequestControls, ReviewMode,
    SavedNote, SessionLock, SessionState, ensure_private_session_dir, json_f64, load_clauses_file,
    validate_stock_note, write_private_atomic,
};
use crate::state::{format_pretty_sorted_json, read_json_file};

/// Parsed options for `tokspur review`.
#[derive(Clone, PartialEq)]
pub struct ReviewOptions {
    pub verify_claims: Option<String>,
    pub clauses_path: Option<PathBuf>,
    pub document_path: Option<PathBuf>,
    pub corpus_path: Option<PathBuf>,
    pub rubric_path: Option<PathBuf>,
    pub session_dir: Option<PathBuf>,
    pub resume_dir: Option<PathBuf>,
    pub legacy_history_path: Option<PathBuf>,
    pub explicit_mode: Option<ReviewMode>,
    pub language: Option<ReviewLanguage>,
    pub port: Option<u16>,
    pub api_key_file: Option<PathBuf>,
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub thinking_budget: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub max_tokens: Option<u32>,
    pub max_rejections: u32,
    pub no_stream: bool,
    pub warmup_request_path: Option<PathBuf>,
    pub warmup_count: u32,
}

impl Default for ReviewOptions {
    fn default() -> Self {
        Self {
            verify_claims: None,
            clauses_path: None,
            document_path: None,
            corpus_path: None,
            rubric_path: None,
            session_dir: None,
            resume_dir: None,
            legacy_history_path: None,
            explicit_mode: None,
            language: None,
            port: None,
            api_key_file: None,
            seed: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking_budget: None,
            reasoning_effort: None,
            max_tokens: None,
            max_rejections: 4,
            no_stream: false,
            warmup_request_path: None,
            warmup_count: 0,
        }
    }
}

impl fmt::Debug for ReviewOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReviewOptions")
            .field(
                "clauses_path",
                &self.clauses_path.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "document_path",
                &self.document_path.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "corpus_path",
                &self.corpus_path.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "rubric_path",
                &self.rubric_path.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "session_dir",
                &self.session_dir.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "resume_dir",
                &self.resume_dir.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "legacy_history_path",
                &self.legacy_history_path.as_ref().map(|_| "[redacted]"),
            )
            .field("explicit_mode", &self.explicit_mode)
            .field("language", &self.language)
            .field("port", &self.port)
            .field(
                "api_key_file",
                &self.api_key_file.as_ref().map(|_| "[redacted]"),
            )
            .field("seed", &self.seed)
            .field("max_rejections", &self.max_rejections)
            .field("no_stream", &self.no_stream)
            .field("warmup_count", &self.warmup_count)
            .finish()
    }
}

/// Runs or resumes a contract review session against a local `tokspur` server.
pub fn run_review(
    layout: &RuntimeLayout,
    opts: &ReviewOptions,
    out: &mut dyn Write,
) -> Result<i32, CliError> {
    if opts.session_dir.is_some() && opts.resume_dir.is_some() {
        return Err(CliError::Usage(
            "pass either --session <dir> to start (or import) a review or --resume <dir> to continue one"
                .to_owned(),
        ));
    }
    if opts.session_dir.is_none() && opts.resume_dir.is_none() {
        return Err(CliError::Usage(
            "tokspur review requires --session <dir> (new review) or --resume <dir> (existing review)"
                .to_owned(),
        ));
    }

    if opts.clauses_path.is_some() && opts.document_path.is_some() {
        return Err(CliError::Usage(
            "pass either --clauses <clauses.json> or --document <file>, not both".to_owned(),
        ));
    }

    let is_resume = opts.resume_dir.is_some();
    let raw_dir = opts
        .resume_dir
        .as_ref()
        .or(opts.session_dir.as_ref())
        .ok_or_else(|| CliError::Usage("missing session directory".to_owned()))?;
    let session_dir = resolve_clean_path(raw_dir, "session directory")?;

    if is_resume && opts.legacy_history_path.is_some() {
        return Err(CliError::Usage(
            "use --session <new-dir> --legacy-history <file> (--clauses <file> | --document <file>) to import a legacy history"
                .to_owned(),
        ));
    }

    if is_resume && !session_dir.join("session.json").is_file() {
        return Err(CliError::Validation(
            "session.json not found in --resume directory; start a new review with --session <dir>"
                .to_owned(),
        ));
    }

    ensure_private_session_dir(&session_dir)?;
    let _lock = SessionLock::acquire(&session_dir)?;
    let session_file = session_dir.join("session.json");

    // Hold updated inputs in memory until every validation and serialisation
    // step has succeeded, including the first pending ledger lookup.
    let mut extracted = None;
    let mut session = if is_resume {
        ensure_no_symlink_components(&session_file, "review session file")?;
        let doc = read_json_file(&session_file)?;
        let mut loaded = SessionState::from_session_json(&doc)?;
        if let Some(expected) = &loaded.corpus_sha256 {
            loaded.corpus = Some(Corpus::load_from_session_dir(&session_dir, expected)?);
        }
        loaded.validate_restored_evidence(opts.corpus_path.is_some())?;
        let mut inputs_changed = false;
        if let Some(req_mode) = opts.explicit_mode
            && req_mode != loaded.mode
        {
            return Err(CliError::Validation(format!(
                "cannot switch an existing {} review session to {} mid-session; \
                 resume without changing mode, or start a new --session directory",
                loaded.mode.as_str(),
                req_mode.as_str()
            )));
        }
        if let Some(rubric_rel) = &opts.rubric_path {
            let rubric_abs = resolve_clean_path(rubric_rel, "rubric file")?;
            let (new_rubric, new_sha) = load_rubric_file(&rubric_abs)?;
            if loaded.rubric_sha256.as_deref() != Some(new_sha.as_str()) {
                return Err(CliError::Validation(
                    "cannot change --rubric mid-session; omit --rubric on --resume to use the persisted rubric, or start a new --session directory"
                        .to_owned(),
                ));
            }
            loaded.rubric = Some(new_rubric);
        }
        if let Some(corpus_rel) = &opts.corpus_path {
            if loaded.corpus_sha256.is_none() {
                return Err(CliError::Validation(
                    "cannot attach --corpus to a session created without a corpus; start a new --session directory with --corpus"
                        .to_owned(),
                ));
            }
            let corpus_abs = resolve_clean_path(corpus_rel, "corpus path")?;
            let updated_corpus = load_corpus_path(&corpus_abs)?;
            inputs_changed |= loaded.corpus_sha256.as_ref() != Some(&updated_corpus.corpus_sha256);
            loaded.reconcile_corpus(updated_corpus);
        }
        if let Some(clauses_rel) = &opts.clauses_path {
            let clauses_abs = resolve_clean_path(clauses_rel, "clauses file")?;
            let updated = load_clauses_file(&clauses_abs)?;
            loaded.document_format = DocumentFormat::ClausesJson;
            inputs_changed |= loaded.clauses != updated;
            loaded.reconcile_clauses(updated)?;
        } else if let Some(doc_rel) = &opts.document_path {
            let doc_abs = resolve_clean_path(doc_rel, "document file")?;
            let ingested = ingest::ingest_versioned(&doc_abs, loaded.extractor_schema)?;
            extracted = Some(format_pretty_sorted_json(
                &ingested.to_extracted_clauses_json(),
            )?);
            loaded.document_format = ingested.format;
            inputs_changed |= loaded.clauses != ingested.clauses;
            loaded.reconcile_clauses(ingested.clauses)?;
        }
        if opts.corpus_path.is_some() || opts.document_path.is_some() || opts.clauses_path.is_some()
        {
            loaded.revalidate_revisions(inputs_changed)?;
        }
        apply_optional_control_overrides(&mut loaded.controls, opts);
        loaded
    } else {
        if session_file.exists() {
            return Err(CliError::Validation(
                "session directory already contains session.json; pass --resume <dir> to continue or choose a new --session directory"
                    .to_owned(),
            ));
        }
        let (document_format, clauses) = if let Some(doc_rel) = &opts.document_path {
            let doc_abs = resolve_clean_path(doc_rel, "document file")?;
            let ingested = ingest_document_file(&doc_abs)?;
            extracted = Some(format_pretty_sorted_json(
                &ingested.to_extracted_clauses_json(),
            )?);
            (ingested.format, ingested.clauses)
        } else if let Some(clauses_rel) = &opts.clauses_path {
            let clauses_abs = resolve_clean_path(clauses_rel, "clauses file")?;
            (
                DocumentFormat::ClausesJson,
                load_clauses_file(&clauses_abs)?,
            )
        } else {
            return Err(CliError::Usage(
                "starting a review requires --clauses <clauses.json> or --document <file>"
                    .to_owned(),
            ));
        };

        let corpus = if let Some(corpus_rel) = &opts.corpus_path {
            let corpus_abs = resolve_clean_path(corpus_rel, "corpus path")?;
            Some(load_corpus_path(&corpus_abs)?)
        } else {
            None
        };

        let rubric_pair = if let Some(rubric_rel) = &opts.rubric_path {
            let rubric_abs = resolve_clean_path(rubric_rel, "rubric file")?;
            Some(load_rubric_file(&rubric_abs)?)
        } else {
            None
        };

        let language = opts
            .language
            .unwrap_or_else(|| infer_review_language(&clauses));
        let mut controls = RequestControls::default();
        apply_optional_control_overrides(&mut controls, opts);

        if let Some(legacy_rel) = &opts.legacy_history_path {
            let legacy_abs = resolve_clean_path(legacy_rel, "legacy history file")?;
            ensure_no_symlink_components(&legacy_abs, "legacy history file")?;
            let legacy_doc = read_json_file(&legacy_abs)?;
            let mut imported = SessionState::from_legacy_history(
                &legacy_doc,
                clauses,
                language,
                Some(controls),
                opts.explicit_mode,
            )?;
            imported.document_format = document_format;
            if let Some(c) = corpus {
                imported.corpus_sha256 = Some(c.corpus_sha256.clone());
                imported.corpus = Some(c);
            }
            if let Some((r, sha)) = rubric_pair {
                imported.rubric = Some(r);
                imported.rubric_sha256 = Some(sha);
            }
            imported
        } else {
            let mode = opts.explicit_mode.unwrap_or(ReviewMode::Stock);
            SessionState::new_with_options(
                mode,
                language,
                document_format,
                clauses,
                controls,
                corpus,
                rubric_pair,
            )?
        }
    };
    if !is_resume && session.mode == ReviewMode::EvidenceLedger {
        typed::configure(&mut session, opts.verify_claims.as_deref().unwrap_or("off"))?;
    }
    // The bare flag used to mean adaptive verification. Keep the original
    // schedule when an older command is repeated with --resume.
    let legacy_auto = is_resume
        && session.typed.script_schema == 1
        && session.typed.mode == "auto"
        && opts.verify_claims.as_deref() == Some("deferred");
    if let Some(mode) = &opts.verify_claims
        && (!session.typed.enabled || (mode != &session.typed.mode && !legacy_auto))
    {
        return Err(CliError::Usage(
            "verification requires a new evidence-ledger session and a consistent mode".into(),
        ));
    }
    if session.mode == ReviewMode::EvidenceLedger {
        session.ensure_ledger_client_lookup(session.turns_completed.saturating_add(1))?;
    }
    session.persist_with_inputs(
        &session_dir,
        extracted.as_deref(),
        opts.corpus_path.is_some(),
    )?;

    let thermal_before = host_thermal_state().unwrap_or(0);

    // If all clauses are already saved (e.g. resuming a completed session with unchanged clauses), write live.json and exit 0.
    if session.next_pending_clause().is_none() && !session.typed.pending() {
        write_live_receipt(
            &session_dir,
            &session,
            "complete",
            thermal_before,
            host_thermal_state().unwrap_or(thermal_before),
        )?;
        writeln!(
            out,
            "Review complete ({} mode): {}/{} clauses saved in {:.2}s ({} turns).",
            session.mode.as_str(),
            session.notes.len(),
            session.clauses.len(),
            session.cumulative_elapsed_s,
            session.turns_completed
        )
        .map_err(|source| CliError::Io {
            context: "stdout write failed".to_owned(),
            source,
        })?;
        return Ok(0);
    }

    let port = resolve_port(layout, opts.port)?;
    let api_key = resolve_api_key(layout, opts.api_key_file.as_deref())?;

    let verifier = verification::Local {
        port,
        key: &api_key,
    };
    verifier.plan(&mut session);
    if !is_resume && opts.warmup_count > 0 {
        let warmup_rel = opts.warmup_request_path.as_ref().ok_or_else(|| {
            CliError::Usage("--warmup-count requires --warmup-request <file>".to_owned())
        })?;
        let warmup_abs = resolve_clean_path(warmup_rel, "warmup request file")?;
        ensure_no_symlink_components(&warmup_abs, "warmup request file")?;
        let warmup_doc = read_json_file(&warmup_abs)?;
        for idx in 1..=opts.warmup_count {
            let req_dir = session_dir.join("requests");
            let req_bytes = format_pretty_sorted_json(&warmup_doc)?;
            write_private_atomic(&req_dir, &format!("warm{idx}.request.json"), &req_bytes)?;
            match post_chat_completion(port, &api_key, &warmup_doc)? {
                ChatTurnOutcome::Completed(done) => {
                    let resp_bytes = format_pretty_sorted_json(&done.normalized_response)?;
                    write_private_atomic(
                        &req_dir,
                        &format!("warm{idx}.response.json"),
                        &resp_bytes,
                    )?;
                }
                ChatTurnOutcome::Interrupted { reason, .. } => {
                    return Err(CliError::Validation(format!(
                        "warmup request warm{idx} failed: {reason}"
                    )));
                }
            }
        }
    }

    let thermal_after_warmup = host_thermal_state().unwrap_or(thermal_before);
    let run_started = Instant::now();
    let base_elapsed = session.cumulative_elapsed_s;
    let per_clause_turns = 4u32.saturating_add(if session.corpus.is_some() {
        session.max_reference_lookups_per_clause()
    } else {
        0
    });
    let max_turns = session.turns_completed.saturating_add(
        per_clause_turns
            .saturating_mul(u32::try_from(session.clauses.len()).unwrap_or(64))
            .saturating_add(4),
    );
    let mut consecutive_rejections = 0u32;
    let mut retry = session
        .rejections
        .iter()
        .rev()
        .zip((1..=session.turns_completed).rev())
        .take_while(|(r, turn)| r.turn == *turn && r.error.starts_with("incomplete_stream:"))
        .count() as u32;
    let mut stop_reason = "turn_limit";

    while session.turns_completed < max_turns {
        if stop_requested() {
            stop_reason = "interrupted_signal";
            break;
        }
        let Some(current_clause) = session.next_pending_clause().cloned() else {
            stop_reason = "complete";
            break;
        };
        let next_turn = session.turns_completed.saturating_add(1);

        if session.mode == ReviewMode::EvidenceLedger && session.pending_lookup.is_none() {
            session.ensure_ledger_client_lookup(next_turn)?;
            session.persist_checkpoint(&session_dir)?;
        }

        let mut request_body = session.build_turn_request();
        if retry > 0 {
            verification::retry_request(&mut request_body, retry, session.controls.seed);
        }
        let req_dir = session_dir.join("requests");
        let label = format!("live-{next_turn:02}");
        let req_pretty = format_pretty_sorted_json(&request_body)?;
        write_private_atomic(&req_dir, &format!("{label}.request.json"), &req_pretty)?;

        let outcome = post_chat_completion(port, &api_key, &request_body)?;
        let thermal_now = host_thermal_state().unwrap_or(0);
        session.turns_completed = next_turn;
        session.thermal_after_requests.push(thermal_now);
        session.cumulative_elapsed_s = base_elapsed + run_started.elapsed().as_secs_f64();

        match outcome {
            ChatTurnOutcome::Interrupted {
                reason,
                partial_response,
            } => {
                let fatal = verification::fatal(&reason, session.controls.temperature, retry);
                retry = retry.saturating_add(1);
                if let Some(partial) = partial_response {
                    let partial_pretty = format_pretty_sorted_json(&partial)?;
                    write_private_atomic(
                        &req_dir,
                        &format!("{label}.partial.json"),
                        &partial_pretty,
                    )?;
                }
                session.rejections.push(RejectionReceipt {
                    turn: next_turn,
                    clause_id: current_clause.id.clone(),
                    error: format!("incomplete_stream:{reason}"),
                });
                consecutive_rejections = consecutive_rejections.saturating_add(1);
                session.persist_checkpoint(&session_dir)?;
                if fatal || consecutive_rejections >= opts.max_rejections {
                    stop_reason = "incomplete_stream";
                    break;
                }
            }
            ChatTurnOutcome::Completed(turn_res) => {
                session.prompt_tokens_total = session
                    .prompt_tokens_total
                    .saturating_add(turn_res.usage.prompt_tokens);
                session.completion_tokens_total = session
                    .completion_tokens_total
                    .saturating_add(turn_res.usage.completion_tokens);
                session.reasoning_tokens_total = session
                    .reasoning_tokens_total
                    .saturating_add(turn_res.usage.reasoning_tokens);

                let resp_pretty = format_pretty_sorted_json(&turn_res.normalized_response)?;
                write_private_atomic(&req_dir, &format!("{label}.response.json"), &resp_pretty)?;

                if turn_res.tool_calls.is_empty() && turn_res.finish_reason == "length" {
                    session.rejections.push(RejectionReceipt {
                        turn: next_turn,
                        clause_id: current_clause.id.clone(),
                        error: "incomplete_stream:length_without_tool".into(),
                    });
                    session.persist_checkpoint(&session_dir)?;
                    consecutive_rejections = consecutive_rejections.saturating_add(1);
                    retry = retry.saturating_add(1);
                    if consecutive_rejections >= opts.max_rejections
                        || (session.controls.temperature == 0.0 && retry > 1)
                    {
                        stop_reason = "length_without_tool";
                        break;
                    }
                    continue;
                }
                // A cancelled or length-limited draft and its deliberate
                // retry are not ordinary cache samples. Rebuild this from
                // persisted rejection receipts on resume as well.
                let repetition_retry =
                    session
                        .rejections
                        .iter()
                        .rev()
                        .take(retry as usize)
                        .any(|r| {
                            r.error.contains("repetition_cancelled")
                                || r.error == "incomplete_stream:length_without_tool"
                        });
                session
                    .typed
                    .observe(turn_res.usage.cached_tokens, repetition_retry);
                retry = 0;
                session.messages.push(turn_res.to_history_message());

                if turn_res.tool_calls.is_empty() {
                    let next_tool = if session.pending_lookup.is_some() {
                        "save_note"
                    } else {
                        "lookup_clause"
                    };
                    let nudge = format!(
                        "Continue with {next_tool} for clause {}.",
                        current_clause.id
                    );
                    session.messages.push(Json::Object(vec![
                        (b"role".to_vec(), Json::from("user")),
                        (b"content".to_vec(), Json::from(nudge.as_str())),
                    ]));
                    session.rejections.push(RejectionReceipt {
                        turn: next_turn,
                        clause_id: current_clause.id.clone(),
                        error: "no_tool_call".to_owned(),
                    });
                    consecutive_rejections = consecutive_rejections.saturating_add(1);
                } else if turn_res.tool_calls.len() > 1 {
                    let all_corpus_lookups = session.corpus.is_some()
                        && turn_res
                            .tool_calls
                            .iter()
                            .all(|c| c.name == "search_corpus" || c.name == "lookup_reference");
                    if all_corpus_lookups {
                        let mut any_ok = false;
                        for call in &turn_res.tool_calls {
                            match handle_single_tool_call(
                                &mut session,
                                &current_clause,
                                call,
                                next_turn,
                                &verifier,
                                turn_res.usage.prompt_tokens,
                            ) {
                                Ok(reply_text) => {
                                    session
                                        .messages
                                        .push(tool_reply_json(&call.id, &reply_text));
                                    any_ok = true;
                                }
                                Err(err_msg) => {
                                    let err_payload = error_tool_json(&err_msg);
                                    session
                                        .messages
                                        .push(tool_reply_json(&call.id, &err_payload));
                                    session.rejections.push(RejectionReceipt {
                                        turn: next_turn,
                                        clause_id: current_clause.id.clone(),
                                        error: err_msg,
                                    });
                                }
                            }
                        }
                        if any_ok {
                            consecutive_rejections = 0;
                        } else {
                            consecutive_rejections = consecutive_rejections.saturating_add(1);
                        }
                    } else {
                        let err_msg = if session.corpus.is_some() {
                            "Call lookup_clause and save_note one at a time; only search_corpus and lookup_reference may be batched."
                        } else {
                            "Call one tool at a time."
                        };
                        let err_payload = error_tool_json(err_msg);
                        for call in &turn_res.tool_calls {
                            session
                                .messages
                                .push(tool_reply_json(&call.id, &err_payload));
                        }
                        session.rejections.push(RejectionReceipt {
                            turn: next_turn,
                            clause_id: current_clause.id.clone(),
                            error: err_msg.to_owned(),
                        });
                        consecutive_rejections = consecutive_rejections.saturating_add(1);
                    }
                } else {
                    let call = &turn_res.tool_calls[0];
                    match handle_single_tool_call(
                        &mut session,
                        &current_clause,
                        call,
                        next_turn,
                        &verifier,
                        turn_res.usage.prompt_tokens,
                    ) {
                        Ok(reply_text) => {
                            session
                                .messages
                                .push(tool_reply_json(&call.id, &reply_text));
                            consecutive_rejections = 0;
                        }
                        Err(err_msg) => {
                            let err_payload = error_tool_json(&err_msg);
                            session
                                .messages
                                .push(tool_reply_json(&call.id, &err_payload));
                            session.rejections.push(RejectionReceipt {
                                turn: next_turn,
                                clause_id: current_clause.id.clone(),
                                error: err_msg,
                            });
                            consecutive_rejections = consecutive_rejections.saturating_add(1);
                        }
                    }
                }

                session.cumulative_elapsed_s = base_elapsed + run_started.elapsed().as_secs_f64();
                session.persist_checkpoint(&session_dir)?;

                if session.next_pending_clause().is_none() {
                    stop_reason = "complete";
                    break;
                }
                if consecutive_rejections >= opts.max_rejections {
                    stop_reason = "consecutive_rejections";
                    break;
                }
            }
        }
    }

    session.cumulative_elapsed_s = base_elapsed + run_started.elapsed().as_secs_f64();
    session.persist_checkpoint(&session_dir)?;
    if session.next_pending_clause().is_none() && session.typed.pending() {
        let result = verifier.sweep(&mut session, &session_dir);
        session.cumulative_elapsed_s = base_elapsed + run_started.elapsed().as_secs_f64();
        session.persist_checkpoint(&session_dir)?;
        result?;
        stop_reason = "complete";
    }
    let thermal_end = host_thermal_state().unwrap_or(thermal_after_warmup);
    write_live_receipt(
        &session_dir,
        &session,
        stop_reason,
        thermal_after_warmup,
        thermal_end,
    )?;

    if stop_reason != "complete" {
        return Err(CliError::Validation(format!(
            "review stopped before completion ({stop_reason}; {}/{} clauses saved); \
             run 'tokspur review --resume {}' to continue from the pending clause",
            session.notes.len(),
            session.clauses.len(),
            session_dir.display()
        )));
    }

    writeln!(
        out,
        "Review complete ({} mode): {}/{} clauses saved in {:.2}s ({} turns, {} rejections).",
        session.mode.as_str(),
        session.notes.len(),
        session.clauses.len(),
        session.cumulative_elapsed_s,
        session.turns_completed,
        session.rejections.len()
    )
    .map_err(|source| CliError::Io {
        context: "stdout write failed".to_owned(),
        source,
    })?;
    Ok(0)
}

fn handle_single_tool_call(
    session: &mut SessionState,
    current_clause: &ClauseInput,
    call: &http::ToolCall,
    turn: u32,
    verifier: &verification::Local<'_>,
    prompt: u64,
) -> Result<String, String> {
    if call.name == "lookup_clause" {
        if session.mode == ReviewMode::EvidenceLedger {
            return Err("The current clause is loaded. Save its note with save_note.".to_owned());
        }
        let parsed = parse_json(call.arguments.as_bytes())
            .map_err(|_| format!("Look up the current clause {}.", current_clause.id))?;
        let requested_id = parsed
            .find("clause_id")
            .ok()
            .flatten()
            .and_then(json_str)
            .ok_or_else(|| format!("Look up the current clause {}.", current_clause.id))?;
        if requested_id != current_clause.id {
            return Err(format!("Look up the current clause {}.", current_clause.id));
        }
        if session
            .pending_lookup
            .as_ref()
            .is_some_and(|p| p.clause_id == current_clause.id)
        {
            // Re-reading a clause must not renew its reference allowance.
            return Ok(current_clause.text.clone());
        }
        let mut registry = clause_evidence(
            &current_clause.id,
            &current_clause.title,
            &current_clause.text,
            session.language.japanese_labels(),
        )?;
        session.merge_session_retrieved_references(&mut registry);
        session.lookups.push(LookupReceipt {
            turn,
            clause_id: current_clause.id.clone(),
            origin: "model".to_owned(),
            text_sha256: current_clause.text_sha256.clone(),
            reference_id: None,
        });
        session.pending_lookup = Some(PendingLookup {
            clause_id: current_clause.id.clone(),
            call_id: call.id.clone(),
            origin: "model".to_owned(),
            reference_lookups: 0,
            registry,
        });
        return Ok(current_clause.text.clone());
    }

    if call.name == "search_corpus" {
        let Some(corpus) = session.corpus.as_ref() else {
            return Err("Use lookup_clause or save_note.".to_owned());
        };
        let budget = session.max_reference_lookups_per_clause();
        let Some(pending) = session.pending_lookup.as_ref() else {
            return Err(format!(
                "Look up the current clause {} before searching the corpus.",
                current_clause.id
            ));
        };
        if pending.clause_id != current_clause.id {
            return Err(format!(
                "Look up the current clause {} before searching the corpus.",
                current_clause.id
            ));
        }
        if pending.reference_lookups >= budget {
            return Err(format!(
                "Reference lookup limit ({budget}) reached for clause {}. Save its note with save_note.",
                current_clause.id
            ));
        }
        let reply = corpus.execute_search_tool(&call.arguments)?;
        if let Some(pending_mut) = session.pending_lookup.as_mut() {
            pending_mut.reference_lookups = pending_mut.reference_lookups.saturating_add(1);
        }
        return Ok(reply);
    }

    if call.name == "lookup_reference" {
        let Some(corpus) = session.corpus.as_ref() else {
            return Err("Use lookup_clause or save_note.".to_owned());
        };
        let budget = session.max_reference_lookups_per_clause();
        let Some(pending) = session.pending_lookup.as_ref() else {
            return Err(format!(
                "Look up the current clause {} before retrieving references.",
                current_clause.id
            ));
        };
        if pending.clause_id != current_clause.id {
            return Err(format!(
                "Look up the current clause {} before retrieving references.",
                current_clause.id
            ));
        }
        if pending.reference_lookups >= budget {
            return Err(format!(
                "Reference lookup limit ({budget}) reached for clause {}. Save its note with save_note.",
                current_clause.id
            ));
        }
        let (doc, payload) = corpus.execute_lookup_tool(&call.arguments)?;
        let doc_id = doc.id.clone();
        let doc_sha = doc.source_sha256.clone();
        let retrieved_source = doc.to_retrieved_source();
        let doc_spans = doc.spans.clone();

        if let Some(pending_mut) = session.pending_lookup.as_mut() {
            pending_mut.reference_lookups = pending_mut.reference_lookups.saturating_add(1);
            pending_mut
                .registry
                .merge_reference_spans(retrieved_source, &doc_spans);
        }
        session.lookups.push(LookupReceipt {
            turn,
            clause_id: current_clause.id.clone(),
            origin: "corpus".to_owned(),
            text_sha256: doc_sha,
            reference_id: Some(doc_id),
        });
        return Ok(payload);
    }

    if call.name == "save_note" {
        let Some(pending) = session.pending_lookup.clone() else {
            return Err(format!(
                "Look up the current clause {} before saving it.",
                current_clause.id
            ));
        };
        if pending.clause_id != current_clause.id {
            return Err(format!(
                "Look up the current clause {} before saving it.",
                current_clause.id
            ));
        }

        let elapsed_now = session.cumulative_elapsed_s;
        let saved = match session.mode {
            ReviewMode::EvidenceLedger => {
                let rendered = if session.typed.enabled {
                    verifier.save(
                        session,
                        current_clause,
                        &pending.registry,
                        &call.arguments,
                        prompt,
                    )?
                } else {
                    render_note_with_rubric(
                        &call.arguments,
                        &current_clause.id,
                        &pending.registry,
                        &current_clause.text,
                        session.language,
                        session.rubric.as_ref(),
                    )?
                };
                SavedNote::Ledger {
                    note: rendered,
                    turn,
                    elapsed_s: elapsed_now,
                }
            }
            ReviewMode::Stock => validate_stock_note(
                &call.arguments,
                &current_clause.id,
                &current_clause.text_sha256,
                session.language,
                session.rubric.as_ref(),
                turn,
                elapsed_now,
            )?,
        };

        session.commit_saved_note(saved);
        let next_clause = session.next_pending_clause().map(|c| c.id.clone());
        let next_val = next_clause.map_or(Json::Null, Json::from);
        let ack = Json::Object(vec![
            (
                b"saved_clause_id".to_vec(),
                Json::from(current_clause.id.as_str()),
            ),
            (b"next_clause_id".to_vec(), next_val),
        ]);
        let dumped = ack
            .dump()
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_else(|| format!("{{\"saved_clause_id\":\"{}\"}}", current_clause.id));
        return Ok(dumped);
    }

    if session.corpus.is_some() {
        Err("Use search_corpus, lookup_reference or save_note.".to_owned())
    } else {
        Err("Use lookup_clause or save_note.".to_owned())
    }
}

fn tool_reply_json(call_id: &str, content: &str) -> Json {
    Json::Object(vec![
        (b"role".to_vec(), Json::from("tool")),
        (b"tool_call_id".to_vec(), Json::from(call_id)),
        (b"content".to_vec(), Json::from(content)),
    ])
}

fn error_tool_json(message: &str) -> String {
    Json::Object(vec![(b"error".to_vec(), Json::from(message))])
        .dump()
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_else(|| "{\"error\":\"validation failed\"}".to_owned())
}

fn write_live_receipt(
    session_dir: &Path,
    session: &SessionState,
    reason: &str,
    thermal_before: u64,
    thermal_after: u64,
) -> Result<(), CliError> {
    let lookups_json: Vec<Json> = session
        .lookups
        .iter()
        .map(|l| {
            let mut fields = vec![
                (b"turn".to_vec(), Json::integer(u64::from(l.turn))),
                (b"clause_id".to_vec(), Json::from(l.clause_id.as_str())),
                (b"origin".to_vec(), Json::from(l.origin.as_str())),
                (b"text_sha256".to_vec(), Json::from(l.text_sha256.as_str())),
            ];
            if let Some(ref_id) = &l.reference_id {
                fields.push((b"reference_id".to_vec(), Json::from(ref_id.as_str())));
            }
            Json::Object(fields)
        })
        .collect();
    let rejections_json: Vec<Json> = session
        .rejections
        .iter()
        .map(|r| {
            Json::Object(vec![
                (b"turn".to_vec(), Json::integer(u64::from(r.turn))),
                (b"clause_id".to_vec(), Json::from(r.clause_id.as_str())),
                (b"error".to_vec(), Json::from(r.error.as_str())),
            ])
        })
        .collect();
    let thermals_json: Vec<Json> = session
        .thermal_after_requests
        .iter()
        .map(|&t| Json::integer(t))
        .collect();
    let first_nonnominal = session
        .thermal_after_requests
        .iter()
        .position(|&t| t != 0)
        .map_or(Json::Null, |idx| Json::integer((idx + 1) as u64));

    let mut receipt = Json::Object(vec![
        (b"mode".to_vec(), Json::from(session.mode.as_str())),
        (b"language".to_vec(), Json::from(session.language.as_str())),
        (
            b"document_format".to_vec(),
            Json::from(session.document_format.as_str()),
        ),
        (
            b"corpus_sha256".to_vec(),
            session
                .corpus_sha256
                .as_deref()
                .map_or(Json::Null, Json::from),
        ),
        (
            b"rubric_sha256".to_vec(),
            session
                .rubric_sha256
                .as_deref()
                .map_or(Json::Null, Json::from),
        ),
        (
            b"elapsed_s".to_vec(),
            json_f64(session.cumulative_elapsed_s),
        ),
        (
            b"turns".to_vec(),
            Json::integer(u64::from(session.turns_completed)),
        ),
        (b"reason".to_vec(), Json::from(reason)),
        (
            b"valid_notes".to_vec(),
            Json::integer(session.notes.len() as u64),
        ),
        (
            b"total_clauses".to_vec(),
            Json::integer(session.clauses.len() as u64),
        ),
        (b"lookups".to_vec(), Json::Array(lookups_json)),
        (b"rejections".to_vec(), Json::Array(rejections_json)),
        (
            b"japanese_only".to_vec(),
            Json::from(session.language == ReviewLanguage::Japanese),
        ),
        (
            b"guard_prose".to_vec(),
            Json::from(
                session.mode == ReviewMode::EvidenceLedger
                    && session.effective_guards().guard_prose,
            ),
        ),
        (
            b"prompt_tokens_total".to_vec(),
            Json::integer(session.prompt_tokens_total),
        ),
        (
            b"completion_tokens_total".to_vec(),
            Json::integer(session.completion_tokens_total),
        ),
        (
            b"reasoning_tokens_total".to_vec(),
            Json::integer(session.reasoning_tokens_total),
        ),
        (b"thermal_before".to_vec(), Json::integer(thermal_before)),
        (b"thermal_after".to_vec(), Json::integer(thermal_after)),
        (
            b"thermal_after_each_request".to_vec(),
            Json::Array(thermals_json),
        ),
        (b"first_nonnominal_turn".to_vec(), first_nonnominal),
    ]);
    if session.typed.enabled {
        let state = &session.typed;
        for (name, n) in [
            ("verifier_requests", state.requests),
            ("verifier_tokens_total", state.tokens),
            ("repair_requests", state.repairs),
            ("repair_tokens_total", state.repair_tokens),
            ("verification_elapsed_ms", state.elapsed_ms),
        ] {
            typed::set(&mut receipt, name, Json::integer(n));
        }
        typed::set(
            &mut receipt,
            "verification_schedule",
            Json::from(state.schedule.as_str()),
        );
        typed::set(
            &mut receipt,
            "verification_fallback",
            Json::from(state.reason.as_str()),
        );
        typed::set(
            &mut receipt,
            "replayed_tokens",
            state.replay.map_or(Json::Null, Json::integer),
        );
    }
    let pretty = format_pretty_sorted_json(&receipt)?;
    write_private_atomic(session_dir, "live.json", &pretty)
}

fn infer_review_language(clauses: &[ClauseInput]) -> ReviewLanguage {
    let all_japanese_without_english_lead = clauses.iter().all(|c| {
        contains_japanese(&c.text)
            && c.text.chars().filter(char::is_ascii_alphabetic).count()
                <= c.text
                    .chars()
                    .filter(|&ch| matches!(ch, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}'))
                    .count()
    });
    if all_japanese_without_english_lead {
        return ReviewLanguage::Japanese;
    }
    let any_japanese = clauses
        .iter()
        .any(|c| contains_japanese(&c.text) || contains_japanese(&c.title));
    if !any_japanese {
        ReviewLanguage::English
    } else {
        ReviewLanguage::Bilingual
    }
}

fn apply_optional_control_overrides(controls: &mut RequestControls, opts: &ReviewOptions) {
    if let Some(seed) = opts.seed {
        controls.seed = Some(seed);
    }
    if let Some(temp) = opts.temperature {
        controls.temperature = temp;
    }
    if let Some(tp) = opts.top_p {
        controls.top_p = tp;
    }
    if let Some(tk) = opts.top_k {
        controls.top_k = tk;
    }
    if let Some(tb) = opts.thinking_budget {
        controls.thinking_budget = tb;
    }
    if let Some(re) = &opts.reasoning_effort {
        controls.reasoning_effort = re.clone();
    }
    if let Some(mt) = opts.max_tokens {
        controls.max_tokens = mt;
    }
    if opts.no_stream {
        controls.stream = false;
    }
}

fn resolve_clean_path(input: &Path, label: &str) -> Result<PathBuf, CliError> {
    let abs = if input.is_absolute() {
        input.to_path_buf()
    } else {
        let cwd = std::env::current_dir().map_err(|source| CliError::Io {
            context: format!("cannot resolve working directory for {label}"),
            source,
        })?;
        cwd.join(input)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                return Err(CliError::Validation(format!(
                    "{label} must not contain '..' parent traversal"
                )));
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    Ok(normalized)
}

fn resolve_port(layout: &RuntimeLayout, explicit: Option<u16>) -> Result<u16, CliError> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    let tokspur_base = layout.tokspur_base()?;
    let configured_path = tokspur_base.join("configured.json");
    if configured_path.is_file()
        && let Ok(existing) = read_json_file(&configured_path)
        && let Some(p) = existing
            .find("port")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .and_then(|n| u16::try_from(n).ok())
        && p >= 1024
    {
        return Ok(p);
    }
    Ok(read_json_file(&layout.hardware_profile_path())
        .ok()
        .and_then(|prof| {
            prof.find("port")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .and_then(|n| u16::try_from(n).ok())
        })
        .unwrap_or(18081))
}

fn resolve_api_key(
    layout: &RuntimeLayout,
    explicit_file: Option<&Path>,
) -> Result<String, CliError> {
    if let Some(custom) = explicit_file {
        let abs = resolve_clean_path(custom, "API key file")?;
        ensure_no_symlink_components(&abs, "API key file")?;
        let meta = fs::symlink_metadata(&abs).map_err(|source| CliError::Io {
            context: "cannot inspect API key file".to_owned(),
            source,
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(CliError::Validation(
                "API key path must be a regular file".to_owned(),
            ));
        }
        let raw = fs::read_to_string(&abs).map_err(|source| CliError::Io {
            context: "cannot read API key file".to_owned(),
            source,
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CliError::Validation(
                "API key file must not be empty".to_owned(),
            ));
        }
        return Ok(trimmed.to_owned());
    }

    let tokspur_base = layout.tokspur_base()?;
    if let Some(parent) = tokspur_base.parent() {
        ensure_no_symlink_components(parent, "state root")?;
    }
    if tokspur_base.exists() {
        ensure_no_symlink_components(&tokspur_base, "private state base")?;
    }
    let state_dir = tokspur_base.join("state");
    if state_dir.exists() {
        ensure_no_symlink_components(&state_dir, "private state directory")?;
    }
    let key_file = state_dir.join("api-key");
    let setup_hint = match layout.model() {
        ModelProfile::FlashNext => {
            "API key not found; run 'tokspur pull', 'tokspur configure', or pass --api-key-file <file>"
        }
        ModelProfile::Qwen4 => {
            "API key not found; run 'tokspur --model qwen4 pull --dflash2', 'tokspur --model qwen4 configure', or pass --api-key-file <file>"
        }
    };
    let meta = match fs::symlink_metadata(&key_file) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(CliError::Validation(setup_hint.to_owned()));
        }
        Err(source) => {
            return Err(CliError::Io {
                context: "cannot inspect state/api-key".to_owned(),
                source,
            });
        }
    };
    if meta.file_type().is_symlink() {
        return Err(CliError::Validation(
            "state/api-key must not be a symlink".to_owned(),
        ));
    }
    if !meta.file_type().is_file()
        || meta.permissions().mode() & 0o777 != 0o600
        || meta.nlink() != 1
        || meta.len() != 65
    {
        return Err(CliError::Validation(
            "state/api-key has invalid permissions, link count or length; re-run configure"
                .to_owned(),
        ));
    }
    let bytes = fs::read(&key_file).map_err(|source| CliError::Io {
        context: "cannot read state/api-key".to_owned(),
        source,
    })?;
    let valid = bytes.split_last().is_some_and(|(last, digits)| {
        *last == b'\n'
            && digits.len() == 64
            && digits
                .iter()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    });
    if !valid {
        return Err(CliError::Validation(
            "state/api-key is malformed; re-run configure".to_owned(),
        ));
    }
    let key = String::from_utf8_lossy(&bytes[..64]).into_owned();
    Ok(key)
}
