//! Persistent contract-review session state, atomic checkpoints, document-revision
//! reconciliation, and legacy tool-history resume.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::fs::{self, File};
use std::os::fd::AsFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::Path;

use tokspur_json::{Json, Kind, from_chars_f64, parse_json, to_chars_shortest};
use tokspur_sys::fd::{
    O_CLOEXEC, O_CREAT, O_EXCL, O_NOFOLLOW, O_RDWR, O_WRONLY, flock_exclusive_nonblocking, fstat,
    fsync, openat, pwrite_all, unlink_at,
};
use tokspur_sys::random_bytes;

use crate::error::CliError;
use crate::layout::ensure_no_symlink_components;
use crate::review::corpus::Corpus;
use crate::review::ingest::{ClauseProvenance, DocumentFormat};
use crate::review::ledger::{
    ClauseLanguage, ClauseRegistry, EvidenceSpan, RenderedCitation, RenderedLedgerNote,
    RetrievedSource, ReviewLanguage, ValidatedFinding, check_residual_control_markers,
    clause_evidence, contains_japanese, json_str, ledger_lookup_result,
    parse_positive_clause_number, render_ledger_json, sha256_hex, verify_registry_against_clause,
};
use crate::review::rubric::{
    DEFAULT_MAX_REFERENCE_LOOKUPS_PER_CLAUSE, Rubric, RubricGuards, check_forbidden_phrases,
};
use crate::state::{format_pretty_sorted_json, open_nofollow_dir, parse_state_json, read_bounded};

pub const SESSION_SCHEMA: u64 = 1;

const STOCK_INTRODUCTION: &str = "You are a contracts reviewer working through a master services agreement between a Japanese supplier and a UK customer. Review one clause per turn. ";
const JAPANESE_INTRODUCTION: &str =
    "Review this agreement for the customer (甲). Review one clause per turn. ";
const ALTERNATING_LANGUAGE: &str =
    "Write odd-numbered clauses in English and even-numbered clauses in Japanese (日本語). ";
const GROUNDING_POLICY: &str = "Start each issue from an express term or an omission in this clause, then state the practical risk conditionally. \
An unstated cap does not establish unlimited liability. Describe who bears the risk under the clause without inferring actual fault or who controls the cause. \
Do not assert who may choose, select, approve or decide unless the clause expressly grants that authority; referral, notice or a duty to use a third party does not assign choice or decision power. \
Skip external legal or market assertions. ";
const LEDGER_REVIEW_POLICY: &str = "Include every concrete, independently remediable risk in the supplied clause. \
Check each duty, condition, exception, timing constraint, limit and remedy as applicable. \
Use a separate finding for each independently remediable risk. Assess a numerical commitment or threshold on its own merits, even when an exception or exclusion appears in the same sentence. \
State the concrete risk to the customer and propose usable replacement wording. Keep each issue and replacement to one short sentence. \
Supply the evidence IDs whose exact text supports that finding in evidence_ids. Use only IDs returned for the current clause. \
The client inserts the quotations and citations. Do not repeat them in issue or replacement text. \
Do not add factual details or statutes absent from the evidence. If the clause has no material risk, save an empty findings list with risk low. \
After the saved tool result, move straight on to the next clause.";

/// Persisted review mode chosen explicitly at session creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewMode {
    Stock,
    EvidenceLedger,
}

impl ReviewMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::EvidenceLedger => "evidence_ledger",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "stock" => Some(Self::Stock),
            "evidence_ledger" | "evidence-ledger" => Some(Self::EvidenceLedger),
            _ => None,
        }
    }
}

/// One input clause in the contract under review.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClauseInput {
    pub id: String,
    pub title: String,
    pub text: String,
    pub text_sha256: String,
    pub provenance: Option<ClauseProvenance>,
}

impl ClauseInput {
    pub fn to_clause_json(&self) -> Json {
        let mut fields = vec![
            (b"id".to_vec(), Json::from(self.id.as_str())),
            (b"title".to_vec(), Json::from(self.title.as_str())),
            (b"text".to_vec(), Json::from(self.text.as_str())),
            (
                b"text_sha256".to_vec(),
                Json::from(self.text_sha256.as_str()),
            ),
        ];
        if let Some(prov) = &self.provenance {
            fields.push((b"provenance".to_vec(), prov.to_json()));
        }
        Json::Object(fields)
    }
}

/// Per-turn decode thinking-budget schedule (`--thinking-schedule`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingSchedule {
    #[default]
    Fixed,
    Adaptive,
}

impl ThinkingSchedule {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Adaptive => "adaptive",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "fixed" => Some(Self::Fixed),
            "adaptive" => Some(Self::Adaptive),
            _ => None,
        }
    }
}

/// Sampling and generation parameters persisted across `--resume`.
#[derive(Clone, PartialEq)]
pub struct RequestControls {
    pub model_alias: String,
    pub seed: Option<u64>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub thinking_budget: u32,
    pub thinking_schedule: ThinkingSchedule,
    pub reasoning_effort: String,
    pub max_tokens: u32,
    pub stream: bool,
}

impl Default for RequestControls {
    fn default() -> Self {
        Self {
            model_alias: "tokspur".to_owned(),
            seed: None,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            thinking_budget: 2048,
            thinking_schedule: ThinkingSchedule::Fixed,
            reasoning_effort: "medium".to_owned(),
            max_tokens: 4096,
            stream: true,
        }
    }
}

/// Active lookup state for an unsaved (pending) clause.
#[derive(Clone, PartialEq, Eq)]
pub struct PendingLookup {
    pub clause_id: String,
    pub call_id: String,
    pub origin: String,
    pub reference_lookups: u32,
    pub registry: ClauseRegistry,
}

#[derive(Clone, PartialEq)]
pub struct LookupReceipt {
    pub turn: u32,
    pub clause_id: String,
    pub origin: String,
    pub text_sha256: String,
    pub reference_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectionReceipt {
    pub turn: u32,
    pub clause_id: String,
    pub error: String,
    pub message_omitted: bool,
}

#[derive(Clone, PartialEq, Eq)]
pub struct RevisionEvent {
    pub clause_id: String,
    pub old_sha256: String,
    pub new_sha256: String,
    pub invalidated: String,
}

/// One saved note for a clause (either stock prose or validated compact ledger findings).
#[derive(Clone, PartialEq)]
pub enum SavedNote {
    Stock {
        clause_id: String,
        clause_sha256: String,
        risk: String,
        body: String,
        turn: u32,
        elapsed_s: f64,
    },
    Ledger {
        note: RenderedLedgerNote,
        turn: u32,
        elapsed_s: f64,
    },
}

impl RenderedLedgerNote {
    fn findings_json(&self) -> Json {
        let findings: Vec<Json> = self
            .findings
            .iter()
            .map(|f| {
                let ids: Vec<Json> = f
                    .evidence_ids
                    .iter()
                    .map(|id| Json::from(id.as_str()))
                    .collect();
                Json::Object(vec![
                    (b"issue".to_vec(), Json::from(f.issue.as_str())),
                    (b"replacement".to_vec(), Json::from(f.replacement.as_str())),
                    (b"evidence_ids".to_vec(), Json::Array(ids)),
                ])
            })
            .collect();
        Json::Array(findings)
    }
}

impl SavedNote {
    pub fn clause_id(&self) -> &str {
        match self {
            Self::Stock { clause_id, .. } => clause_id,
            Self::Ledger { note, .. } => &note.clause_id,
        }
    }

    pub fn clause_sha256(&self) -> &str {
        match self {
            Self::Stock { clause_sha256, .. } => clause_sha256,
            Self::Ledger { note, .. } => &note.clause_sha256,
        }
    }

    pub fn body(&self) -> &str {
        match self {
            Self::Stock { body, .. } => body,
            Self::Ledger { note, .. } => &note.body,
        }
    }

    pub fn to_notes_json(&self) -> Json {
        match self {
            Self::Stock {
                clause_id,
                clause_sha256,
                risk,
                body,
                turn,
                elapsed_s,
            } => Json::Object(vec![
                (b"clause_id".to_vec(), Json::from(clause_id.as_str())),
                (
                    b"clause_sha256".to_vec(),
                    Json::from(clause_sha256.as_str()),
                ),
                (b"risk".to_vec(), Json::from(risk.as_str())),
                (b"body".to_vec(), Json::from(body.as_str())),
                (b"turn".to_vec(), Json::integer(u64::from(*turn))),
                (b"elapsed_s".to_vec(), json_f64(*elapsed_s)),
            ]),
            Self::Ledger {
                note,
                turn,
                elapsed_s,
            } => {
                let citations: Vec<Json> = note
                    .citations
                    .iter()
                    .map(|c| {
                        Json::Object(vec![
                            (b"id".to_vec(), Json::from(c.id.as_str())),
                            (b"source_id".to_vec(), Json::from(c.source_id.as_str())),
                            (
                                b"source_sha256".to_vec(),
                                Json::from(c.source_sha256.as_str()),
                            ),
                            (b"label".to_vec(), Json::from(c.label.as_str())),
                            (b"quote".to_vec(), Json::from(c.quote.as_str())),
                            (b"byte_start".to_vec(), Json::integer(c.byte_start as u64)),
                            (b"byte_end".to_vec(), Json::integer(c.byte_end as u64)),
                            (b"span_sha256".to_vec(), Json::from(c.span_sha256.as_str())),
                        ])
                    })
                    .collect();
                Json::Object(vec![
                    (b"clause_id".to_vec(), Json::from(note.clause_id.as_str())),
                    (
                        b"clause_sha256".to_vec(),
                        Json::from(note.clause_sha256.as_str()),
                    ),
                    (b"risk".to_vec(), Json::from(note.risk.as_str())),
                    (b"findings".to_vec(), note.findings_json()),
                    (b"citations".to_vec(), Json::Array(citations)),
                    (b"body".to_vec(), Json::from(note.body.as_str())),
                    (b"turn".to_vec(), Json::integer(u64::from(*turn))),
                    (b"elapsed_s".to_vec(), json_f64(*elapsed_s)),
                ])
            }
        }
    }
}

/// Exclusive `flock` held on `<session_dir>/review.lock` while a review runs.
pub struct SessionLock {
    _file: File,
}

impl SessionLock {
    pub fn acquire(session_dir: &Path) -> Result<Self, CliError> {
        let dir_fd = open_nofollow_dir(session_dir, "review session directory")?;
        let file = openat(
            dir_fd.as_fd(),
            c"review.lock",
            O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC,
            0o600,
        )
        .map_err(|source| CliError::Io {
            context: "cannot open review.lock".to_owned(),
            source,
        })?;
        let info = fstat(file.as_fd()).map_err(|source| CliError::Io {
            context: "cannot stat review.lock".to_owned(),
            source,
        })?;
        if !info.is_regular() {
            return Err(CliError::Validation(
                "review.lock must be a regular file".to_owned(),
            ));
        }
        flock_exclusive_nonblocking(file.as_fd()).map_err(|err| {
            if err.kind() == std::io::ErrorKind::WouldBlock {
                CliError::Validation(
                    "another tokspur review process holds this session directory".to_owned(),
                )
            } else {
                CliError::Io {
                    context: "cannot lock review.lock".to_owned(),
                    source: err,
                }
            }
        })?;
        Ok(Self { _file: file })
    }
}

/// Complete serialisable review session state.
pub struct SessionState {
    pub(super) typed: super::typed::State,
    pub(super) extractor_schema: u64,
    pub mode: ReviewMode,
    pub language: ReviewLanguage,
    pub document_format: DocumentFormat,
    pub source_document_path: Option<String>,
    pub clauses: Vec<ClauseInput>,
    pub controls: RequestControls,
    pub corpus: Option<Corpus>,
    pub corpus_sha256: Option<String>,
    pub rubric: Option<Rubric>,
    pub rubric_sha256: Option<String>,
    pub tools: Json,
    pub messages: Vec<Json>,
    pub pending_lookup: Option<PendingLookup>,
    pub notes: Vec<SavedNote>,
    pub lookups: Vec<LookupReceipt>,
    pub rejections: Vec<RejectionReceipt>,
    pub revisions: Vec<RevisionEvent>,
    pub turns_completed: u32,
    pub lookup_seq: u32,
    pub cumulative_elapsed_s: f64,
    pub prompt_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub reasoning_tokens_total: u64,
    pub thermal_after_requests: Vec<u64>,
}

impl SessionState {
    pub fn new(
        mode: ReviewMode,
        language: ReviewLanguage,
        clauses: Vec<ClauseInput>,
        controls: RequestControls,
    ) -> Result<Self, CliError> {
        Self::new_with_options(
            mode,
            language,
            DocumentFormat::ClausesJson,
            clauses,
            controls,
            None,
            None,
        )
    }

    pub fn new_with_options(
        mode: ReviewMode,
        language: ReviewLanguage,
        document_format: DocumentFormat,
        clauses: Vec<ClauseInput>,
        controls: RequestControls,
        corpus: Option<Corpus>,
        rubric_pair: Option<(Rubric, String)>,
    ) -> Result<Self, CliError> {
        if clauses.is_empty() {
            return Err(CliError::Validation(
                "clauses file must contain at least one clause".to_owned(),
            ));
        }
        let has_corpus = corpus.is_some();
        let corpus_sha256 = corpus.as_ref().map(|c| c.corpus_sha256.clone());
        let (rubric, rubric_sha256) = match rubric_pair {
            Some((r, sha)) => (Some(r), Some(sha)),
            None => (None, None),
        };
        let system_prompt = build_system_prompt(mode, language, has_corpus, rubric.as_ref());
        let user_prompt = build_user_prompt(&clauses, language);
        let tools = build_tools_schema_with_corpus(mode, has_corpus);
        let messages = vec![
            Json::Object(vec![
                (b"role".to_vec(), Json::from("system")),
                (b"content".to_vec(), Json::from(system_prompt.as_str())),
            ]),
            Json::Object(vec![
                (b"role".to_vec(), Json::from("user")),
                (b"content".to_vec(), Json::from(user_prompt.as_str())),
            ]),
        ];
        Ok(Self {
            typed: Default::default(),
            extractor_schema: 2,
            mode,
            language,
            document_format,
            source_document_path: None,
            clauses,
            controls,
            corpus,
            corpus_sha256,
            rubric,
            rubric_sha256,
            tools,
            messages,
            pending_lookup: None,
            notes: Vec::new(),
            lookups: Vec::new(),
            rejections: Vec::new(),
            revisions: Vec::new(),
            turns_completed: 0,
            lookup_seq: 0,
            cumulative_elapsed_s: 0.0,
            prompt_tokens_total: 0,
            completion_tokens_total: 0,
            reasoning_tokens_total: 0,
            thermal_after_requests: Vec::new(),
        })
    }

    pub fn record_rejection(
        &mut self,
        turn: u32,
        clause_id: String,
        error: String,
        message_omitted: bool,
    ) {
        self.rejections.push(RejectionReceipt {
            turn,
            clause_id,
            error,
            message_omitted,
        });
    }

    pub fn effective_guards(&self) -> RubricGuards {
        self.rubric
            .as_ref()
            .map(|r| r.guards.clone())
            .unwrap_or_default()
    }

    pub fn max_reference_lookups_per_clause(&self) -> u32 {
        self.rubric.as_ref().map_or(
            DEFAULT_MAX_REFERENCE_LOOKUPS_PER_CLAUSE,
            Rubric::effective_max_reference_lookups,
        )
    }

    /// Imports an archived/legacy OpenAI chat-completion request JSON (`messages` + optional `tools`)
    /// as a resumable `Stock` review session. Refuses mid-session switching to `--evidence-ledger`.
    pub fn from_legacy_history(
        legacy_doc: &Json,
        clauses: Vec<ClauseInput>,
        language: ReviewLanguage,
        controls_override: Option<RequestControls>,
        requested_mode: Option<ReviewMode>,
    ) -> Result<Self, CliError> {
        if requested_mode == Some(ReviewMode::EvidenceLedger) {
            return Err(CliError::Validation(
                "cannot switch a legacy review history to --evidence-ledger mid-session; \
                 omit --evidence-ledger to resume in stock mode, or start a new review with --evidence-ledger"
                    .to_owned(),
            ));
        }
        if clauses.is_empty() {
            return Err(CliError::Validation(
                "clauses file must contain at least one clause".to_owned(),
            ));
        }
        let clause_map: BTreeMap<&str, &ClauseInput> =
            clauses.iter().map(|c| (c.id.as_str(), c)).collect();

        let messages_arr = if legacy_doc.kind() == Kind::Array {
            legacy_doc.array().map_err(|source| CliError::Json {
                context: "legacy history array",
                source,
            })?
        } else {
            legacy_doc
                .find("messages")
                .map_err(|source| CliError::Json {
                    context: "legacy history messages lookup",
                    source,
                })?
                .ok_or_else(|| {
                    CliError::Validation("legacy history JSON is missing messages".to_owned())
                })?
                .array()
                .map_err(|source| CliError::Json {
                    context: "legacy history messages must be an array",
                    source,
                })?
        };

        if messages_arr.is_empty() {
            return Err(CliError::Validation(
                "legacy history messages must not be empty".to_owned(),
            ));
        }

        // Reject if legacy tools or history actually belonged to an evidence-ledger session with findings.
        let mut call_meta: BTreeMap<String, (String, String)> = BTreeMap::new();
        let mut saved_by_clause: BTreeMap<String, SavedNote> = BTreeMap::new();
        let mut lookups = Vec::new();
        let mut pending_lookup_candidate: Option<(String, String, String)> = None;
        let mut turn_counter = 0u32;

        for msg in messages_arr {
            let role = msg
                .find("role")
                .ok()
                .flatten()
                .and_then(json_str)
                .ok_or_else(|| {
                    CliError::Validation("legacy message missing string role".to_owned())
                })?;
            if role == "assistant" {
                turn_counter = turn_counter.saturating_add(1);
                if let Ok(Some(tcs)) = msg.find("tool_calls")
                    && let Ok(arr) = tcs.array()
                {
                    for tc in arr {
                        let id = tc
                            .find("id")
                            .ok()
                            .flatten()
                            .and_then(json_str)
                            .ok_or_else(|| {
                                CliError::Validation("legacy tool_call missing id".to_owned())
                            })?
                            .to_owned();
                        let fn_obj = tc.find("function").ok().flatten().ok_or_else(|| {
                            CliError::Validation("legacy tool_call missing function".to_owned())
                        })?;
                        let name = fn_obj
                            .find("name")
                            .ok()
                            .flatten()
                            .and_then(json_str)
                            .ok_or_else(|| {
                                CliError::Validation(
                                    "legacy tool_call missing function.name".to_owned(),
                                )
                            })?
                            .to_owned();
                        let args_str = match fn_obj.find("arguments").ok().flatten() {
                            Some(v) if v.kind() == Kind::String => {
                                json_str(v).unwrap_or("").to_owned()
                            }
                            Some(v) if v.kind() == Kind::Object => v
                                .dump()
                                .ok()
                                .and_then(|b| String::from_utf8(b).ok())
                                .unwrap_or_default(),
                            _ => {
                                return Err(CliError::Validation(
                                    "legacy tool_call has invalid arguments".to_owned(),
                                ));
                            }
                        };
                        call_meta.insert(id, (name, args_str));
                    }
                }
            } else if role == "tool" {
                let tool_call_id = msg
                    .find("tool_call_id")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .ok_or_else(|| {
                        CliError::Validation("legacy tool message missing tool_call_id".to_owned())
                    })?;
                let content = msg
                    .find("content")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .unwrap_or("");
                let Some((fn_name, raw_args)) = call_meta.get(tool_call_id).cloned() else {
                    return Err(CliError::Validation(
                        "legacy tool message references unknown tool_call_id".to_owned(),
                    ));
                };
                if content.trim_start().starts_with("{\"error\":") {
                    continue;
                }
                if fn_name == "lookup_clause" {
                    if let Ok(parsed) = parse_json(raw_args.as_bytes())
                        && let Ok(Some(cid_v)) = parsed.find("clause_id")
                        && let Some(cid) = json_str(cid_v)
                    {
                        let sha = sha256_hex(content.as_bytes());
                        lookups.push(LookupReceipt {
                            turn: turn_counter,
                            clause_id: cid.to_owned(),
                            origin: "model".to_owned(),
                            text_sha256: sha,
                            reference_id: None,
                        });
                        pending_lookup_candidate =
                            Some((cid.to_owned(), tool_call_id.to_owned(), content.to_owned()));
                    }
                } else if fn_name == "save_note"
                    && let Ok(parsed) = parse_json(raw_args.as_bytes())
                {
                    if parsed.find("findings").ok().flatten().is_some() {
                        return Err(CliError::Validation(
                            "legacy history contains compact findings; resume its session.json directly"
                                .to_owned(),
                        ));
                    }
                    let cid = parsed
                        .find("clause_id")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .ok_or_else(|| {
                            CliError::Validation("legacy save_note missing clause_id".to_owned())
                        })?
                        .to_owned();
                    let risk = parsed
                        .find("risk")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("medium")
                        .to_owned();
                    let body = parsed
                        .find("body")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("")
                        .to_owned();
                    let clause_sha = clause_map
                        .get(cid.as_str())
                        .map_or_else(|| sha256_hex(b""), |c| c.text_sha256.clone());
                    saved_by_clause.insert(
                        cid.clone(),
                        SavedNote::Stock {
                            clause_id: cid.clone(),
                            clause_sha256: clause_sha,
                            risk,
                            body,
                            turn: turn_counter,
                            elapsed_s: 0.0,
                        },
                    );
                    if pending_lookup_candidate
                        .as_ref()
                        .is_some_and(|(pcid, _, _)| pcid == &cid)
                    {
                        pending_lookup_candidate = None;
                    }
                }
            }
        }

        let mut controls = controls_override.unwrap_or_default();
        if legacy_doc.kind() == Kind::Object {
            if let Ok(Some(seed_v)) = legacy_doc.find("seed")
                && let Ok(s) = seed_v.unsigned_integer()
            {
                controls.seed = Some(s);
            }
            if let Ok(Some(mt_v)) = legacy_doc.find("max_tokens")
                && let Ok(mt) = mt_v.unsigned_integer()
                && let Ok(mt32) = u32::try_from(mt)
            {
                controls.max_tokens = mt32;
            }
            if let Ok(Some(tb_v)) = legacy_doc.find("thinking_budget")
                && let Ok(tb) = tb_v.unsigned_integer()
                && let Ok(tb32) = u32::try_from(tb)
            {
                controls.thinking_budget = tb32;
            }
        }

        let mut ordered_notes = Vec::new();
        for clause in &clauses {
            if let Some(note) = saved_by_clause.remove(&clause.id) {
                ordered_notes.push(note);
            }
        }

        let mut pending_lookup = None;
        if let Some((pcid, call_id, looked_up_text)) = pending_lookup_candidate
            && let Some(clause) = clause_map.get(pcid.as_str())
            && !ordered_notes.iter().any(|n| n.clause_id() == pcid)
            && looked_up_text == clause.text
            && let Ok(registry) = clause_evidence(
                &clause.id,
                &clause.title,
                &clause.text,
                language.japanese_labels(),
            )
        {
            pending_lookup = Some(PendingLookup {
                clause_id: pcid,
                call_id,
                origin: "model".to_owned(),
                reference_lookups: 0,
                registry,
            });
        }

        let tools = if legacy_doc.kind() == Kind::Object
            && let Ok(Some(t)) = legacy_doc.find("tools")
            && t.kind() == Kind::Array
        {
            t.clone()
        } else {
            build_tools_schema(ReviewMode::Stock)
        };

        Ok(Self {
            typed: Default::default(),
            extractor_schema: 1,
            mode: ReviewMode::Stock,
            language,
            document_format: DocumentFormat::ClausesJson,
            source_document_path: None,
            clauses,
            controls,
            corpus: None,
            corpus_sha256: None,
            rubric: None,
            rubric_sha256: None,
            tools,
            messages: messages_arr.clone(),
            pending_lookup,
            notes: ordered_notes,
            lookups,
            rejections: Vec::new(),
            revisions: Vec::new(),
            turns_completed: turn_counter,
            lookup_seq: u32::try_from(call_meta.len()).unwrap_or(0),
            cumulative_elapsed_s: 0.0,
            prompt_tokens_total: 0,
            completion_tokens_total: 0,
            reasoning_tokens_total: 0,
            thermal_after_requests: Vec::new(),
        })
    }

    /// Returns the next unsaved clause in document order, or `None` when every clause is saved.
    pub fn next_pending_clause(&self) -> Option<&ClauseInput> {
        let saved: BTreeSet<&str> = self.notes.iter().map(SavedNote::clause_id).collect();
        self.clauses
            .iter()
            .find(|clause| !saved.contains(clause.id.as_str()))
    }

    /// Records or replaces the single saved note for `note.clause_id()`, maintaining clause order
    /// and clearing `pending_lookup`.
    pub fn commit_saved_note(&mut self, note: SavedNote) {
        let cid = note.clause_id().to_owned();
        self.notes.retain(|existing| existing.clause_id() != cid);
        self.notes.push(note);
        let order: BTreeMap<&str, usize> = self
            .clauses
            .iter()
            .enumerate()
            .map(|(idx, c)| (c.id.as_str(), idx))
            .collect();
        self.notes
            .sort_by_key(|n| order.get(n.clause_id()).copied().unwrap_or(usize::MAX));
        self.pending_lookup = None;
    }

    /// Reconciles persisted state against a revised clauses file:
    /// - Any saved note whose `clause_sha256` differs from the revised clause text (or whose
    ///   rendered citations fail span verification against the current clause) is invalidated and
    ///   re-queued for review.
    /// - Any `pending_lookup` whose `clause_sha256` differs from the revised clause text is
    ///   cleared so fresh evidence spans are loaded on the next turn.
    pub fn reconcile_clauses(&mut self, updated: Vec<ClauseInput>) -> Result<(), CliError> {
        if updated.is_empty() {
            return Err(CliError::Validation(
                "revised clauses file must contain at least one clause".to_owned(),
            ));
        }
        let titles: BTreeMap<_, _> = self
            .clauses
            .iter()
            .map(|c| (c.id.as_str(), c.title.as_str()))
            .collect();
        let mut changed = BTreeSet::new();
        if self.typed.enabled {
            for c in &updated {
                if let Some(old) = self.typed.dependencies.get(&c.id) {
                    let mut reg =
                        clause_evidence(&c.id, &c.title, &c.text, self.language.japanese_labels())
                            .map_err(CliError::Validation)?;
                    if *old
                        != super::typed::attach(
                            &mut reg,
                            &updated,
                            c,
                            self.language.japanese_labels(),
                        )?
                    {
                        changed.insert(c.id.clone());
                    }
                }
            }
        }
        let updated_map: BTreeMap<&str, &ClauseInput> =
            updated.iter().map(|c| (c.id.as_str(), c)).collect();

        let mut kept_notes = Vec::with_capacity(self.notes.len());
        for note in self.notes.drain(..) {
            let cid = note.clause_id().to_owned();
            let Some(current) = updated_map.get(cid.as_str()) else {
                self.typed.forget(&cid);
                self.revisions.push(RevisionEvent {
                    clause_id: cid,
                    old_sha256: note.clause_sha256().to_owned(),
                    new_sha256: "removed".to_owned(),
                    invalidated: "saved_note".to_owned(),
                });
                continue;
            };
            let mut valid = !changed.contains(&cid)
                && note.clause_sha256() == current.text_sha256
                && titles.get(cid.as_str()).copied() == Some(current.title.as_str());
            if valid
                && let SavedNote::Ledger {
                    note: ledger_note, ..
                } = &note
            {
                valid = ledger_note.citations.iter().all(|c| {
                    if c.source_id == cid {
                        current.text.get(c.byte_start..c.byte_end) == Some(c.quote.as_str())
                            && sha256_hex(c.quote.as_bytes()) == c.span_sha256
                    } else if let Some(corpus) = &self.corpus
                        && let Some(doc) = corpus.get(&c.source_id)
                    {
                        doc.text.get(c.byte_start..c.byte_end) == Some(c.quote.as_str())
                            && sha256_hex(c.quote.as_bytes()) == c.span_sha256
                    } else {
                        sha256_hex(c.quote.as_bytes()) == c.span_sha256
                    }
                });
            }
            if valid {
                kept_notes.push(note);
            } else {
                self.typed.forget(&cid);
                self.revisions.push(RevisionEvent {
                    clause_id: cid,
                    old_sha256: note.clause_sha256().to_owned(),
                    new_sha256: current.text_sha256.clone(),
                    invalidated: "saved_note".to_owned(),
                });
            }
        }
        self.notes = kept_notes;

        // A pending clause can move behind a reopened earlier clause.
        // Its protected rows survive that reorder, but not a real revision.
        for prior in &self.clauses {
            if self.typed.protected.contains_key(&prior.id)
                && (changed.contains(&prior.id)
                    || updated_map.get(prior.id.as_str()).is_none_or(|c| {
                        prior.text_sha256 != c.text_sha256 || prior.title != c.title
                    }))
            {
                self.typed.forget(&prior.id);
            }
        }
        let saved: BTreeSet<_> = self.notes.iter().map(SavedNote::clause_id).collect();
        let next_id = updated
            .iter()
            .find(|c| !saved.contains(c.id.as_str()))
            .map(|c| c.id.as_str());
        if let Some(pending) = &self.pending_lookup {
            let stale = Some(pending.clause_id.as_str()) != next_id
                || match updated_map.get(pending.clause_id.as_str()) {
                    None => true,
                    Some(current) => {
                        changed.contains(&current.id)
                            || pending.registry.title != current.title
                            || pending.registry.clause_sha256 != current.text_sha256
                            || verify_registry_against_clause(&pending.registry, &current.text)
                                .is_err()
                    }
                };
            if stale {
                if !self.typed.protected.contains_key(&pending.clause_id) {
                    self.typed.forget(&pending.clause_id);
                }
                let new_sha = updated_map
                    .get(pending.clause_id.as_str())
                    .map_or_else(|| "removed".to_owned(), |c| c.text_sha256.clone());
                self.revisions.push(RevisionEvent {
                    clause_id: pending.clause_id.clone(),
                    old_sha256: pending.registry.clause_sha256.clone(),
                    new_sha256: new_sha,
                    invalidated: "pending_lookup".to_owned(),
                });
                self.pending_lookup = None;
            }
        }

        let order: BTreeMap<&str, usize> = updated
            .iter()
            .enumerate()
            .map(|(idx, c)| (c.id.as_str(), idx))
            .collect();
        self.notes
            .sort_by_key(|n| order.get(n.clause_id()).copied().unwrap_or(usize::MAX));
        self.clauses = updated;
        Ok(())
    }

    /// Reconciles persisted state against a revised reference corpus on `--resume --corpus <path>`.
    pub fn reconcile_corpus(&mut self, updated: Corpus) {
        if self.corpus_sha256.as_deref() == Some(updated.corpus_sha256.as_str()) {
            self.corpus = Some(updated);
            return;
        }
        let mut kept_notes = Vec::with_capacity(self.notes.len());
        for note in self.notes.drain(..) {
            let cid = note.clause_id().to_owned();
            let mut valid = true;
            let mut old_ref_sha = String::new();
            let mut new_ref_sha = String::new();
            if let SavedNote::Ledger {
                note: ledger_note, ..
            } = &note
            {
                for cited in &ledger_note.citations {
                    if cited.source_id == cid
                        || (self.typed.enabled && super::typed::internal(&cited.source_id))
                    {
                        continue;
                    }
                    let Some(doc) = updated.get(&cited.source_id) else {
                        valid = false;
                        old_ref_sha = cited.source_sha256.clone();
                        new_ref_sha = "removed".to_owned();
                        break;
                    };
                    if !doc
                        .spans
                        .iter()
                        .any(|span| span.id == cited.id && span.label == cited.label)
                        || doc.text.get(cited.byte_start..cited.byte_end)
                            != Some(cited.quote.as_str())
                        || sha256_hex(cited.quote.as_bytes()) != cited.span_sha256
                        || (!cited.source_sha256.is_empty()
                            && cited.source_sha256 != doc.source_sha256)
                    {
                        valid = false;
                        old_ref_sha = cited.source_sha256.clone();
                        new_ref_sha = doc.source_sha256.clone();
                        break;
                    }
                }
            }
            if valid {
                kept_notes.push(note);
            } else {
                self.typed.forget(&cid);
                self.revisions.push(RevisionEvent {
                    clause_id: cid,
                    old_sha256: old_ref_sha,
                    new_sha256: new_ref_sha,
                    invalidated: "saved_note_corpus".to_owned(),
                });
            }
        }
        self.notes = kept_notes;

        // A corpus change does not start a new clause or renew its allowance.
        // Only displace the lookup if a previously saved clause reopened first.
        if let Some(pending) = &self.pending_lookup
            && self
                .next_pending_clause()
                .is_none_or(|c| c.id != pending.clause_id)
        {
            self.revisions.push(RevisionEvent {
                clause_id: pending.clause_id.clone(),
                old_sha256: self.corpus_sha256.clone().unwrap_or_default(),
                new_sha256: updated.corpus_sha256.clone(),
                invalidated: "pending_lookup_corpus".to_owned(),
            });
            self.pending_lookup = None;
        }

        self.corpus_sha256 = Some(updated.corpus_sha256.clone());
        self.corpus = Some(updated);
    }

    /// Merges any corpus reference documents previously retrieved via `lookup_reference` during
    /// this session whose `source_sha256` still matches the active corpus into `registry`, so
    /// subsequent clauses can cite references already visible in `messages` without redundant lookups.
    pub fn merge_session_retrieved_references(&self, registry: &mut ClauseRegistry) {
        self.merge_references_before(registry, None, None);
    }

    fn merge_references_before(
        &self,
        registry: &mut ClauseRegistry,
        before: Option<u32>,
        subset: Option<&ClauseRegistry>,
    ) {
        let Some(corpus) = self.corpus.as_ref() else {
            return;
        };
        for receipt in &self.lookups {
            if receipt.origin == "corpus"
                && (1..=self.turns_completed).contains(&receipt.turn)
                && before.is_none_or(|turn| receipt.turn < turn)
                && let Some(ref_id) = receipt.reference_id.as_deref()
                && let Some(doc) = corpus.get(ref_id)
                && doc.source_sha256 == receipt.text_sha256
                && !registry.has_reference(ref_id)
                && subset.is_none_or(|stored| stored.has_reference(ref_id))
            {
                registry.merge_reference_spans(doc.to_retrieved_source(), &doc.spans);
            }
        }
    }

    pub(super) fn registry_for(
        &self,
        clause: &ClauseInput,
        before: Option<u32>,
        subset: Option<&ClauseRegistry>,
    ) -> Result<ClauseRegistry, CliError> {
        let mut registry = clause_evidence(
            &clause.id,
            &clause.title,
            &clause.text,
            self.language.japanese_labels(),
        )
        .map_err(CliError::Validation)?;
        if self.typed.enabled {
            let deps = super::typed::attach_for_restore(
                &mut registry,
                &self.clauses,
                clause,
                self.language.japanese_labels(),
                self.typed.restoring_legacy_links,
            )?;
            if self.typed.dependencies.get(&clause.id) != Some(&deps) {
                return Err(CliError::Validation(
                    "contract reference receipt changed".into(),
                ));
            }
        }
        self.merge_references_before(&mut registry, before, subset);
        Ok(registry)
    }

    /// Rebuild only after validating the saved evidence and reconciling both inputs.
    pub(super) fn refresh_pending_registry(&mut self) -> Result<(), CliError> {
        if let Some(pending) = &self.pending_lookup {
            let clause = self
                .next_pending_clause()
                .filter(|c| c.id == pending.clause_id)
                .ok_or_else(|| {
                    CliError::Validation("pending lookup has no matching clause".to_owned())
                })?;
            let registry = self.registry_for(clause, None, None)?;
            if let Some(pending) = &mut self.pending_lookup {
                pending.registry = registry;
            }
        }
        Ok(())
    }

    // Locate the active lookup by its receipt turn, independently of any call ID.
    // An interrupted stream has no assistant message. The client injects one
    // extra assistant message at the start of each ledger lookup, before the
    // first request (which might not have completed when we checkpointed).
    fn active_lookup(&self, pending: &PendingLookup) -> Result<(usize, usize), CliError> {
        let invalid = || CliError::Validation("invalid pending corpus lookup history".to_owned());
        let (start, receipt) = self
            .lookups
            .iter()
            .enumerate()
            .rev()
            .find(|(_, l)| l.origin != "corpus")
            .ok_or_else(invalid)?;
        let ledger = self.mode == ReviewMode::EvidenceLedger;
        let origin = if ledger { "client" } else { "model" };
        if receipt.origin != origin
            || pending.origin != receipt.origin
            || receipt.turn == 0
            || receipt.clause_id != pending.clause_id
            || receipt.text_sha256 != pending.registry.clause_sha256
        {
            return Err(invalid());
        }
        let missing = self
            .rejections
            .iter()
            .filter(|r| {
                r.turn >= receipt.turn
                    && (r.message_omitted || r.error.starts_with("incomplete_stream:"))
            })
            .map(|r| r.turn)
            .collect::<BTreeSet<_>>()
            .len();
        let turns = self
            .turns_completed
            .checked_sub(receipt.turn - 1)
            .ok_or_else(invalid)?;
        let responses = (turns as usize).checked_sub(missing).ok_or_else(invalid)?;
        let offset = (responses + usize::from(ledger))
            .checked_sub(1)
            .ok_or_else(invalid)?;
        let (i, assistant) = self
            .messages
            .iter()
            .enumerate()
            .rev()
            .filter(
                |(_, m)| matches!(m.find("role"), Ok(Some(r)) if json_str(r) == Some("assistant")),
            )
            .nth(offset)
            .ok_or_else(invalid)?;
        let [call] = assistant
            .find("tool_calls")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
            .ok_or_else(invalid)?
            .as_slice()
        else {
            return Err(invalid());
        };
        let function = call.find("function").ok().flatten().ok_or_else(invalid)?;
        let args =
            parse_json(get_req_str(function, "arguments")?.as_bytes()).map_err(|_| invalid())?;
        let reply = self.messages.get(i + 1).ok_or_else(invalid)?;
        if get_req_str(call, "id")? != pending.call_id
            || get_req_str(function, "name")? != "lookup_clause"
            || get_req_str(&args, "clause_id")? != pending.clause_id
            || get_req_str(reply, "role")? != "tool"
            || get_req_str(reply, "tool_call_id")? != pending.call_id
        {
            return Err(invalid());
        }
        let content = get_req_str(reply, "content")?;
        let registry = &pending.registry;
        if ledger {
            let n = parse_positive_clause_number(&pending.clause_id).ok_or_else(invalid)?;
            let end = registry.spans.partition_point(|s| {
                s.clause_id == pending.clause_id
                    || (self.typed.enabled && super::typed::internal(&s.clause_id))
            });
            if content
                != ledger_lookup_result(
                    &pending.clause_id,
                    &registry.spans[..end],
                    self.language.for_clause(n),
                    self.effective_guards().guard_prose,
                )
            {
                return Err(invalid());
            }
        } else if content != registry.clause_text {
            return Err(invalid());
        }
        Ok((start + 1, i + 2))
    }

    fn recorded_reference_uses(&self, pending: &PendingLookup) -> Result<u32, CliError> {
        if self.corpus.is_none() {
            return Ok(0);
        }
        let invalid = || CliError::Validation("invalid pending corpus lookup history".to_owned());
        let (first_receipt, first_message) = self.active_lookup(pending)?;
        let mut receipts = self.lookups[first_receipt..].iter();
        let mut uses = 0u32;
        for (i, msg) in self.messages.iter().enumerate().skip(first_message) {
            let Some(calls) = msg.find("tool_calls").map_err(|_| invalid())? else {
                continue;
            };
            if get_req_str(msg, "role")? != "assistant" {
                return Err(invalid());
            }
            for (offset, call) in calls.array().map_err(|_| invalid())?.iter().enumerate() {
                let function = call.find("function").ok().flatten().ok_or_else(invalid)?;
                let name = get_req_str(function, "name")?;
                if !matches!(name.as_str(), "search_corpus" | "lookup_reference") {
                    continue;
                }
                let reply = self.messages.get(i + 1 + offset).ok_or_else(invalid)?;
                if get_req_str(reply, "role")? != "tool"
                    || get_req_str(reply, "tool_call_id")? != get_req_str(call, "id")?
                {
                    return Err(invalid());
                }
                let content = get_req_str(reply, "content")?;
                if name == "lookup_reference" && !content.starts_with('{') {
                    // A corpus revision can change the document. Bind to its
                    // original receipt, not the text of the new document.
                    let args = parse_json(get_req_str(function, "arguments")?.as_bytes())
                        .map_err(|_| invalid())?;
                    let id = get_req_str(&args, "reference_id")?;
                    let receipt = receipts.next().ok_or_else(invalid)?;
                    if receipt.clause_id != pending.clause_id
                        || receipt.reference_id.as_deref() != Some(id.trim())
                        || !content.starts_with(&format!("{} — ", id.trim()))
                    {
                        return Err(invalid());
                    }
                } else {
                    let result = parse_json(content.as_bytes()).map_err(|_| invalid())?;
                    let success = name == "search_corpus"
                        && matches!(result.find("results"), Ok(Some(v)) if v.kind() == Kind::Array);
                    if !success {
                        if matches!(result.find("error"), Ok(Some(_))) {
                            continue;
                        }
                        return Err(invalid());
                    }
                }
                uses = uses.checked_add(1).ok_or_else(invalid)?;
            }
        }
        if receipts.next().is_some() {
            return Err(invalid());
        }
        Ok(uses)
    }

    fn recheck_note(&self, saved: &SavedNote, clause: &ClauseInput) -> Result<bool, CliError> {
        if let SavedNote::Ledger { note, turn, .. } = saved {
            let registry = self.registry_for(clause, Some(*turn), None)?;
            let args = Json::Object(vec![
                (b"clause_id".to_vec(), Json::from(note.clause_id.as_str())),
                (b"risk".to_vec(), Json::from(note.risk.as_str())),
                (b"findings".to_vec(), note.findings_json()),
            ]);
            let mut invalid_consent = false;
            let rendered = render_ledger_json(
                &args,
                &clause.id,
                &registry,
                &clause.text,
                self.language,
                self.rubric.as_ref(),
                Some(&mut invalid_consent),
            )
            .map_err(CliError::Validation)?;
            if self.typed.enabled {
                let record = self
                    .typed
                    .records
                    .get(&clause.id)
                    .ok_or_else(|| CliError::Validation("missing typed note".into()))?;
                if !super::verification::valid_record(record, &self.typed.mode, note.findings.len())
                {
                    return Err(CliError::Validation(
                        "invalid saved verification status or verdicts".into(),
                    ));
                }
                let args = super::typed::get(record, "args")
                    .ok_or_else(|| CliError::Validation("missing typed findings".into()))?;
                if super::typed::validate(args, self, clause, &registry, Some(&mut invalid_consent))
                    .map_err(CliError::Validation)?
                    != *note
                {
                    return Err(CliError::Validation(
                        "typed findings differ from saved evidence".into(),
                    ));
                }
            }
            if rendered != *note {
                return Err(CliError::Validation(
                    "saved ledger note differs from its verified evidence".to_owned(),
                ));
            }
            return Ok(invalid_consent);
        }
        Ok(false)
    }

    fn reopen_notes(&mut self, reopen: BTreeMap<String, String>, reason: &str) {
        if !reopen.is_empty() {
            self.notes
                .retain(|note| !reopen.contains_key(note.clause_id()));
            for (id, digest) in reopen {
                self.typed.forget(&id);
                self.revisions.push(RevisionEvent {
                    clause_id: id,
                    old_sha256: digest.clone(),
                    new_sha256: digest,
                    invalidated: reason.into(),
                });
            }
        }
    }

    /// The original checkpoint has already passed strict integrity checks.
    /// Only now may a changed input invalidate an otherwise sound note.
    pub(super) fn revalidate_revisions(&mut self, changed: bool) -> Result<(), CliError> {
        if changed {
            self.typed.legacy_sources.clear();
        }
        let mut reopen = BTreeMap::new();
        for saved in &self.notes {
            let clause = self
                .clauses
                .iter()
                .find(|c| c.id == saved.clause_id())
                .ok_or_else(|| {
                    CliError::Validation("retained note has no matching clause".into())
                })?;
            let valid = match saved {
                SavedNote::Stock {
                    turn, elapsed_s, ..
                } => {
                    let args = super::typed::encode(&saved.to_notes_json())
                        .map_err(CliError::Validation)?;
                    validate_stock_note_inner(
                        &args,
                        &clause.id,
                        &clause.text_sha256,
                        &clause.text,
                        &[],
                        self.language,
                        self.rubric.as_ref(),
                        *turn,
                        *elapsed_s,
                        false,
                    )
                    .is_ok()
                }
                SavedNote::Ledger { .. } => matches!(self.recheck_note(saved, clause), Ok(false)),
            };
            if !valid {
                reopen.insert(clause.id.clone(), clause.text_sha256.clone());
            }
        }
        self.reopen_notes(reopen, "revised_evidence");
        if let Some(pending) = &self.pending_lookup
            && self
                .next_pending_clause()
                .is_none_or(|next| next.id != pending.clause_id)
        {
            self.pending_lookup = None;
        }
        self.refresh_pending_registry()?;
        // A previously rejected inline draft may refer to an old corpus
        // span. Reopen just that revision if its retained rows are invalid.
        let mut stale = Vec::new();
        for (id, rows) in &self.typed.protected {
            if self.typed.records.contains_key(id) {
                continue;
            }
            let Some(clause) = self.clauses.iter().find(|c| c.id == *id) else {
                return Err(CliError::Validation(
                    "protected findings without a clause".into(),
                ));
            };
            let r = self.registry_for(clause, None, None)?;
            let args = Json::new_object([
                ("clause_id", Json::from(id.as_str())),
                ("findings", rows.clone()),
            ]);
            if super::typed::validate(&args, self, clause, &r, None).is_err() {
                stale.push((id.clone(), clause.text_sha256.clone()));
            }
        }
        for (id, digest) in stale {
            self.typed.protected.remove(&id);
            self.typed.disputes.remove(&id);
            self.revisions.push(RevisionEvent {
                clause_id: id,
                old_sha256: digest.clone(),
                new_sha256: digest,
                invalidated: "revised_inline_evidence".into(),
            });
        }
        Ok(())
    }

    /// Reconstruct evidence from the loaded inputs and the lookup history.
    /// A reference first retrieved after a save cannot authorise that save.
    pub(super) fn validate_restored_evidence(
        &mut self,
        refreshing_corpus: bool,
    ) -> Result<(), CliError> {
        let clauses: BTreeMap<_, _> = self.clauses.iter().map(|c| (c.id.as_str(), c)).collect();
        let mut seen = BTreeSet::new();
        let mut reopen = BTreeMap::new();
        for saved in &self.notes {
            let clause = clauses.get(saved.clause_id()).ok_or_else(|| {
                CliError::Validation("saved note has no matching clause".to_owned())
            })?;
            if !seen.insert(saved.clause_id()) || saved.clause_sha256() != clause.text_sha256 {
                return Err(CliError::Validation(
                    "duplicate or stale saved note".to_owned(),
                ));
            }
            if self.recheck_note(saved, clause)? {
                reopen.insert(clause.id.clone(), clause.text_sha256.clone());
            }
        }
        self.reopen_notes(reopen, "consent_holder");
        if let Some(pending) = &self.pending_lookup {
            let clause = self
                .clauses
                .iter()
                .find(|c| c.id == pending.clause_id)
                .ok_or_else(|| {
                    CliError::Validation("pending lookup has no matching clause".to_owned())
                })?;
            // Older clients could omit references on A -> B -> A after a
            // corpus invalidation. During explicit recovery every retained
            // source still needs an exact match to an authorised receipt.
            let recover = refreshing_corpus
                && self.revisions.iter().any(|rev| {
                    rev.clause_id == clause.id && rev.invalidated == "pending_lookup_corpus"
                });
            let registry = self.registry_for(clause, None, recover.then_some(&pending.registry))?;
            if registry != pending.registry {
                return Err(CliError::Validation(
                    "pending evidence differs from the clause or retrieved references".to_owned(),
                ));
            }
            let uses = self.recorded_reference_uses(pending)?;
            if self
                .next_pending_clause()
                .is_none_or(|c| c.id != pending.clause_id)
            {
                self.pending_lookup = None;
            } else if let Some(pending) = &mut self.pending_lookup {
                pending.registry = registry;
                pending.reference_lookups = pending.reference_lookups.max(uses);
            }
        }
        if std::mem::take(&mut self.typed.restoring_legacy_links) {
            // All saved and pending receipts just matched the old selector.
            // Keep an uncited sibling out of future checks. Only notes that
            // fail against the corrected set need another drafting turn.
            let mut narrowed = false;
            for c in &self.clauses {
                let Some(old) = self.typed.dependencies.get_mut(&c.id) else {
                    continue;
                };
                let ja = self.language.japanese_labels();
                let mut reg =
                    clause_evidence(&c.id, &c.title, &c.text, ja).map_err(CliError::Validation)?;
                let exact = super::typed::attach(&mut reg, &self.clauses, c, ja)?;
                if *old != exact {
                    *old = exact;
                    narrowed = true;
                    if self
                        .pending_lookup
                        .as_ref()
                        .is_some_and(|p| p.clause_id == c.id)
                    {
                        self.pending_lookup = None;
                    }
                }
            }
            if narrowed {
                self.revalidate_revisions(false)?;
            }
        }
        Ok(())
    }

    /// Injects a client-side `lookup_clause` tool call + tagged evidence reply into `messages`
    /// with a unique tool call ID.
    pub fn ensure_ledger_client_lookup(&mut self, turn: u32) -> Result<(), CliError> {
        if self.pending_lookup.is_some() {
            return Ok(());
        }
        let Some(clause) = self.next_pending_clause().cloned() else {
            return Ok(());
        };
        let Some(clause_num) = parse_positive_clause_number(&clause.id) else {
            return Err(CliError::Validation(format!(
                "invalid clause id '{}'",
                clause.id
            )));
        };
        let mut registry = clause_evidence(
            &clause.id,
            &clause.title,
            &clause.text,
            self.language.japanese_labels(),
        )
        .map_err(CliError::Validation)?;

        self.lookup_seq = self.lookup_seq.saturating_add(1);
        let call_id = if self.lookup_seq == 1
            && !self.messages_contain_tool_id(&format!("ledger-lookup-{}", clause.id))
        {
            format!("ledger-lookup-{}", clause.id)
        } else {
            let mut candidate = format!("ledger-lookup-{}-r{}", clause.id, self.lookup_seq);
            while self.messages_contain_tool_id(&candidate) {
                self.lookup_seq = self.lookup_seq.saturating_add(1);
                candidate = format!("ledger-lookup-{}-r{}", clause.id, self.lookup_seq);
            }
            candidate
        };

        let args_str = Json::Object(vec![(
            b"clause_id".to_vec(),
            Json::from(clause.id.as_str()),
        )])
        .dump()
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_else(|| format!("{{\"clause_id\":\"{}\"}}", clause.id));

        let call_json = Json::Object(vec![
            (b"id".to_vec(), Json::from(call_id.as_str())),
            (b"type".to_vec(), Json::from("function")),
            (
                b"function".to_vec(),
                Json::Object(vec![
                    (b"name".to_vec(), Json::from("lookup_clause")),
                    (b"arguments".to_vec(), Json::from(args_str.as_str())),
                ]),
            ),
        ]);
        let assistant_msg = Json::Object(vec![
            (b"role".to_vec(), Json::from("assistant")),
            (b"content".to_vec(), Json::from("")),
            (b"tool_calls".to_vec(), Json::Array(vec![call_json])),
        ]);
        let clause_lang: ClauseLanguage = self.language.for_clause(clause_num);
        let guard_prose = self.effective_guards().guard_prose;
        if self.typed.enabled {
            let deps = super::typed::attach(
                &mut registry,
                &self.clauses,
                &clause,
                self.language.japanese_labels(),
            )?;
            self.typed.dependencies.insert(clause.id.clone(), deps);
        }
        let payload = ledger_lookup_result(&clause.id, &registry.spans, clause_lang, guard_prose);
        self.merge_session_retrieved_references(&mut registry);
        let tool_msg = Json::Object(vec![
            (b"role".to_vec(), Json::from("tool")),
            (b"tool_call_id".to_vec(), Json::from(call_id.as_str())),
            (b"content".to_vec(), Json::from(payload.as_str())),
        ]);

        self.messages.push(assistant_msg);
        self.messages.push(tool_msg);
        self.lookups.push(LookupReceipt {
            turn,
            clause_id: clause.id.clone(),
            origin: "client".to_owned(),
            text_sha256: clause.text_sha256.clone(),
            reference_id: None,
        });
        self.pending_lookup = Some(PendingLookup {
            clause_id: clause.id,
            call_id,
            origin: "client".to_owned(),
            reference_lookups: 0,
            registry,
        });
        Ok(())
    }

    fn messages_contain_tool_id(&self, target_id: &str) -> bool {
        for msg in &self.messages {
            if let Ok(Some(tcs)) = msg.find("tool_calls")
                && let Ok(arr) = tcs.array()
                && arr.iter().any(|tc| {
                    tc.find("id")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .is_some_and(|s| s == target_id)
                })
            {
                return true;
            }
        }
        false
    }

    /// Computes the KV-prefix-cache-safe decode `thinking_budget` for the next drafting turn.
    ///
    /// Never alters `reasoning_effort`, never emits `enable_thinking: false`, and never returns
    /// `0` when `self.controls.thinking_budget > 0`.
    pub fn effective_thinking_budget(&self, consecutive_rejections: u32, retry: u32) -> u32 {
        let base = self.controls.thinking_budget;
        if self.controls.thinking_schedule == ThinkingSchedule::Fixed || base == 0 {
            return base;
        }
        let has_corpus = self.corpus.is_some() || self.corpus_sha256.is_some();
        let resumed_after_rejection = consecutive_rejections == 0
            && self.turns_completed > 0
            && self.next_pending_clause().is_some_and(|clause| {
                self.rejections
                    .last()
                    .is_some_and(|r| r.turn == self.turns_completed && r.clause_id == clause.id)
                    && !self.lookups.iter().any(|l| {
                        l.turn == self.turns_completed
                            && l.clause_id == clause.id
                            && l.origin == "corpus"
                    })
            });
        if consecutive_rejections > 0 || retry > 0 || resumed_after_rejection {
            base
        } else if (self.mode == ReviewMode::Stock && self.pending_lookup.is_none())
            || (self.mode == ReviewMode::EvidenceLedger
                && has_corpus
                && self
                    .pending_lookup
                    .as_ref()
                    .is_some_and(|p| p.reference_lookups == 0))
        {
            base.min(256)
        } else {
            base.min(512)
        }
    }

    /// Builds the chat-completion request body for the next turn.
    pub fn build_turn_request(&self) -> Json {
        self.build_turn_request_with_context(0, 0)
    }

    /// Builds the chat-completion request body for the next turn with active rejection/retry state.
    pub fn build_turn_request_with_context(&self, consecutive_rejections: u32, retry: u32) -> Json {
        let effective_budget = self.effective_thinking_budget(consecutive_rejections, retry);
        let mut fields = vec![
            (
                b"model".to_vec(),
                Json::from(self.controls.model_alias.as_str()),
            ),
            (b"messages".to_vec(), Json::Array(self.messages.clone())),
            (b"tools".to_vec(), self.tools.clone()),
            (b"temperature".to_vec(), json_f64(self.controls.temperature)),
            (b"top_p".to_vec(), json_f64(self.controls.top_p)),
            (
                b"top_k".to_vec(),
                Json::integer(u64::from(self.controls.top_k)),
            ),
            (b"min_p".to_vec(), Json::integer(0)),
            (b"presence_penalty".to_vec(), Json::integer(0)),
            (
                b"thinking_budget".to_vec(),
                Json::integer(u64::from(effective_budget)),
            ),
            (
                b"reasoning_effort".to_vec(),
                Json::from(self.controls.reasoning_effort.as_str()),
            ),
            (
                b"max_tokens".to_vec(),
                Json::integer(u64::from(self.controls.max_tokens)),
            ),
            (b"stream".to_vec(), Json::from(self.controls.stream)),
        ];
        if self.controls.stream {
            fields.push((
                b"stream_options".to_vec(),
                Json::Object(vec![(b"include_usage".to_vec(), Json::from(true))]),
            ));
        }
        if let Some(seed) = self.controls.seed {
            fields.push((b"seed".to_vec(), Json::integer(seed)));
        }
        if self.corpus.is_some() {
            fields.push((b"parallel_tool_calls".to_vec(), Json::from(true)));
        }
        if self.mode == ReviewMode::EvidenceLedger {
            if self.corpus.is_some() {
                fields.push((b"tool_choice".to_vec(), Json::from("required")));
            } else {
                fields.push((
                    b"tool_choice".to_vec(),
                    Json::Object(vec![
                        (b"type".to_vec(), Json::from("function")),
                        (
                            b"function".to_vec(),
                            Json::Object(vec![(b"name".to_vec(), Json::from("save_note"))]),
                        ),
                    ]),
                ));
                fields.push((b"parallel_tool_calls".to_vec(), Json::from(false)));
            }
        }
        Json::Object(fields)
    }

    pub fn to_session_json(&self) -> Json {
        let clauses_json: Vec<Json> = self
            .clauses
            .iter()
            .map(ClauseInput::to_clause_json)
            .collect();

        let mut ctrl_fields = vec![
            (
                b"model_alias".to_vec(),
                Json::from(self.controls.model_alias.as_str()),
            ),
            (b"temperature".to_vec(), json_f64(self.controls.temperature)),
            (b"top_p".to_vec(), json_f64(self.controls.top_p)),
            (
                b"top_k".to_vec(),
                Json::integer(u64::from(self.controls.top_k)),
            ),
            (
                b"thinking_budget".to_vec(),
                Json::integer(u64::from(self.controls.thinking_budget)),
            ),
            (
                b"thinking_schedule".to_vec(),
                Json::from(self.controls.thinking_schedule.as_str()),
            ),
            (
                b"reasoning_effort".to_vec(),
                Json::from(self.controls.reasoning_effort.as_str()),
            ),
            (
                b"max_tokens".to_vec(),
                Json::integer(u64::from(self.controls.max_tokens)),
            ),
            (b"stream".to_vec(), Json::from(self.controls.stream)),
        ];
        if let Some(seed) = self.controls.seed {
            ctrl_fields.push((b"seed".to_vec(), Json::integer(seed)));
        }

        let pending_val = match &self.pending_lookup {
            None => Json::Null,
            Some(p) => {
                let spans_json: Vec<Json> = p
                    .registry
                    .spans
                    .iter()
                    .map(|s| {
                        Json::Object(vec![
                            (b"id".to_vec(), Json::from(s.id.as_str())),
                            (b"clause_id".to_vec(), Json::from(s.clause_id.as_str())),
                            (b"label".to_vec(), Json::from(s.label.as_str())),
                            (b"quote".to_vec(), Json::from(s.quote.as_str())),
                            (b"byte_start".to_vec(), Json::integer(s.byte_start as u64)),
                            (b"byte_end".to_vec(), Json::integer(s.byte_end as u64)),
                            (b"char_start".to_vec(), Json::integer(s.char_start as u64)),
                            (b"char_end".to_vec(), Json::integer(s.char_end as u64)),
                            (b"span_sha256".to_vec(), Json::from(s.span_sha256.as_str())),
                            (
                                b"source_sha256".to_vec(),
                                Json::from(s.source_sha256.as_str()),
                            ),
                        ])
                    })
                    .collect();
                let extra_sources_json: Vec<Json> = p
                    .registry
                    .extra_sources
                    .iter()
                    .map(|src| {
                        Json::Object(vec![
                            (b"source_id".to_vec(), Json::from(src.source_id.as_str())),
                            (b"title".to_vec(), Json::from(src.title.as_str())),
                            (b"text".to_vec(), Json::from(src.text.as_str())),
                            (
                                b"text_sha256".to_vec(),
                                Json::from(src.text_sha256.as_str()),
                            ),
                        ])
                    })
                    .collect();
                Json::Object(vec![
                    (b"clause_id".to_vec(), Json::from(p.clause_id.as_str())),
                    (b"call_id".to_vec(), Json::from(p.call_id.as_str())),
                    (b"origin".to_vec(), Json::from(p.origin.as_str())),
                    (
                        b"reference_lookups".to_vec(),
                        Json::integer(u64::from(p.reference_lookups)),
                    ),
                    (b"title".to_vec(), Json::from(p.registry.title.as_str())),
                    // The clause array already holds the complete text.
                    (
                        b"clause_sha256".to_vec(),
                        Json::from(p.registry.clause_sha256.as_str()),
                    ),
                    (b"spans".to_vec(), Json::Array(spans_json)),
                    (b"extra_sources".to_vec(), Json::Array(extra_sources_json)),
                ])
            }
        };

        let notes_json: Vec<Json> = self.notes.iter().map(SavedNote::to_notes_json).collect();
        let lookups_json: Vec<Json> = self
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
        let rejections_json: Vec<Json> = self
            .rejections
            .iter()
            .map(|r| {
                Json::Object(vec![
                    (b"turn".to_vec(), Json::integer(u64::from(r.turn))),
                    (b"clause_id".to_vec(), Json::from(r.clause_id.as_str())),
                    (b"error".to_vec(), Json::from(r.error.as_str())),
                    (
                        b"message_omitted".to_vec(),
                        Json::Bool(r.message_omitted || r.error.starts_with("incomplete_stream:")),
                    ),
                ])
            })
            .collect();
        let revisions_json: Vec<Json> = self
            .revisions
            .iter()
            .map(|rev| {
                Json::Object(vec![
                    (b"clause_id".to_vec(), Json::from(rev.clause_id.as_str())),
                    (b"old_sha256".to_vec(), Json::from(rev.old_sha256.as_str())),
                    (b"new_sha256".to_vec(), Json::from(rev.new_sha256.as_str())),
                    (
                        b"invalidated".to_vec(),
                        Json::from(rev.invalidated.as_str()),
                    ),
                ])
            })
            .collect();
        let thermals_json: Vec<Json> = self
            .thermal_after_requests
            .iter()
            .map(|&t| Json::integer(t))
            .collect();

        let mut checkpoint = Json::Object(vec![
            (b"schema".to_vec(), Json::integer(SESSION_SCHEMA)),
            (b"mode".to_vec(), Json::from(self.mode.as_str())),
            (b"language".to_vec(), Json::from(self.language.as_str())),
            (
                b"document_format".to_vec(),
                Json::from(self.document_format.as_str()),
            ),
            (
                b"corpus_sha256".to_vec(),
                self.corpus_sha256.as_deref().map_or(Json::Null, Json::from),
            ),
            (
                b"rubric".to_vec(),
                self.rubric.as_ref().map_or(Json::Null, Rubric::to_json),
            ),
            (
                b"rubric_sha256".to_vec(),
                self.rubric_sha256.as_deref().map_or(Json::Null, Json::from),
            ),
            (b"clauses".to_vec(), Json::Array(clauses_json)),
            (b"controls".to_vec(), Json::Object(ctrl_fields)),
            (b"tools".to_vec(), self.tools.clone()),
            (b"messages".to_vec(), Json::Array(self.messages.clone())),
            (b"pending_lookup".to_vec(), pending_val),
            (b"notes".to_vec(), Json::Array(notes_json)),
            (b"lookups".to_vec(), Json::Array(lookups_json)),
            (b"rejections".to_vec(), Json::Array(rejections_json)),
            (b"revisions".to_vec(), Json::Array(revisions_json)),
            (
                b"turns_completed".to_vec(),
                Json::integer(u64::from(self.turns_completed)),
            ),
            (
                b"lookup_seq".to_vec(),
                Json::integer(u64::from(self.lookup_seq)),
            ),
            (
                b"cumulative_elapsed_s".to_vec(),
                json_f64(self.cumulative_elapsed_s),
            ),
            (
                b"prompt_tokens_total".to_vec(),
                Json::integer(self.prompt_tokens_total),
            ),
            (
                b"completion_tokens_total".to_vec(),
                Json::integer(self.completion_tokens_total),
            ),
            (
                b"reasoning_tokens_total".to_vec(),
                Json::integer(self.reasoning_tokens_total),
            ),
            (
                b"thermal_after_requests".to_vec(),
                Json::Array(thermals_json),
            ),
        ]);
        if let Some(ref src_doc) = self.source_document_path {
            super::typed::set(
                &mut checkpoint,
                "source_document_path",
                Json::from(src_doc.as_str()),
            );
        }
        if self.extractor_schema == 2 {
            super::typed::set(&mut checkpoint, "extractor_schema", Json::integer(2));
        }
        if self.typed.enabled {
            super::typed::set(&mut checkpoint, "ledger_schema", Json::integer(2));
            super::typed::set(&mut checkpoint, "ledger_state", self.typed.json());
        }
        checkpoint
    }

    pub fn from_session_json(doc: &Json) -> Result<Self, CliError> {
        let schema = doc
            .find("schema")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .ok_or_else(|| CliError::Validation("session.json missing schema".to_owned()))?;
        if schema != SESSION_SCHEMA {
            return Err(CliError::Validation(format!(
                "unsupported session.json schema {schema}"
            )));
        }
        let mode_str = doc
            .find("mode")
            .ok()
            .flatten()
            .and_then(json_str)
            .ok_or_else(|| CliError::Validation("session.json missing mode".to_owned()))?;
        let mode = ReviewMode::parse(mode_str)
            .ok_or_else(|| CliError::Validation(format!("invalid session mode '{mode_str}'")))?;

        let lang_str = doc
            .find("language")
            .ok()
            .flatten()
            .and_then(json_str)
            .ok_or_else(|| CliError::Validation("session.json missing language".to_owned()))?;
        let language = ReviewLanguage::parse(lang_str).ok_or_else(|| {
            CliError::Validation(format!("invalid session language '{lang_str}'"))
        })?;

        let clauses_arr = doc
            .find("clauses")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
            .ok_or_else(|| CliError::Validation("session.json missing clauses".to_owned()))?;
        let clauses = parse_clauses_array(clauses_arr)?;

        let document_format = match doc.find("document_format").ok().flatten() {
            None | Some(Json::Null) => clauses
                .first()
                .and_then(|c| c.provenance.as_ref())
                .and_then(|p| DocumentFormat::parse(&p.source_format))
                .unwrap_or(DocumentFormat::ClausesJson),
            Some(v) => {
                let s = json_str(v).ok_or_else(|| {
                    CliError::Validation("session.json document_format must be a string".to_owned())
                })?;
                DocumentFormat::parse(s).ok_or_else(|| {
                    CliError::Validation(format!("invalid session.json document_format '{s}'"))
                })?
            }
        };

        let corpus_sha256 = match doc.find("corpus_sha256").ok().flatten() {
            None | Some(Json::Null) => None,
            Some(v) => Some(
                json_str(v)
                    .ok_or_else(|| {
                        CliError::Validation(
                            "session.json corpus_sha256 must be a string".to_owned(),
                        )
                    })?
                    .to_owned(),
            ),
        };

        let rubric = match doc.find("rubric").ok().flatten() {
            None | Some(Json::Null) => None,
            Some(r_json) => Some(Rubric::from_json(r_json)?),
        };
        let rubric_sha256 = rubric.as_ref().map(Rubric::canonical_sha256).transpose()?;
        match doc.find("rubric_sha256").map_err(|source| CliError::Json {
            context: "invalid stored rubric digest",
            source,
        })? {
            None | Some(Json::Null) if rubric.is_none() => {}
            Some(digest)
                if rubric_sha256.is_some() && json_str(digest) == rubric_sha256.as_deref() => {}
            _ => {
                return Err(CliError::Validation(
                    "session.json rubric digest mismatch".to_owned(),
                ));
            }
        }

        let ctrl_obj = doc
            .find("controls")
            .ok()
            .flatten()
            .ok_or_else(|| CliError::Validation("session.json missing controls".to_owned()))?;
        let mut controls = RequestControls::default();
        if let Some(m) = ctrl_obj
            .find("model_alias")
            .ok()
            .flatten()
            .and_then(json_str)
        {
            controls.model_alias = m.to_owned();
        }
        controls.seed = ctrl_obj
            .find("seed")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok());
        if let Some(t) = json_get_f64(ctrl_obj, "temperature") {
            controls.temperature = t;
        }
        if let Some(tp) = json_get_f64(ctrl_obj, "top_p") {
            controls.top_p = tp;
        }
        if let Some(tk) = json_get_u32(ctrl_obj, "top_k") {
            controls.top_k = tk;
        }
        if let Some(tb) = json_get_u32(ctrl_obj, "thinking_budget") {
            controls.thinking_budget = tb;
        }
        match ctrl_obj.find("thinking_schedule").ok().flatten() {
            None | Some(Json::Null) => controls.thinking_schedule = ThinkingSchedule::Fixed,
            Some(v) => {
                let s = json_str(v).ok_or_else(|| {
                    CliError::Validation(
                        "session.json controls.thinking_schedule must be a string".to_owned(),
                    )
                })?;
                controls.thinking_schedule = ThinkingSchedule::parse(s).ok_or_else(|| {
                    CliError::Validation(format!(
                        "invalid session.json controls.thinking_schedule '{s}'"
                    ))
                })?;
            }
        }
        if let Some(re) = ctrl_obj
            .find("reasoning_effort")
            .ok()
            .flatten()
            .and_then(json_str)
        {
            controls.reasoning_effort = re.to_owned();
        }
        if let Some(mt) = json_get_u32(ctrl_obj, "max_tokens") {
            controls.max_tokens = mt;
        }
        if let Some(st) = ctrl_obj
            .find("stream")
            .ok()
            .flatten()
            .and_then(|v| v.boolean().ok())
        {
            controls.stream = st;
        }

        let tools = doc
            .find("tools")
            .ok()
            .flatten()
            .cloned()
            .unwrap_or_else(|| build_tools_schema_with_corpus(mode, corpus_sha256.is_some()));
        let messages = doc
            .find("messages")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
            .ok_or_else(|| CliError::Validation("session.json missing messages".to_owned()))?
            .clone();

        let pending_lookup = match doc.find("pending_lookup").ok().flatten() {
            None | Some(Json::Null) => None,
            Some(p) => Some(parse_pending_lookup(p, &clauses)?),
        };

        let mut notes = Vec::new();
        if let Some(notes_arr) = doc
            .find("notes")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
        {
            for item in notes_arr {
                notes.push(parse_saved_note(item, mode)?);
            }
        }

        let mut lookups = Vec::new();
        if let Some(arr) = doc
            .find("lookups")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
        {
            for l in arr {
                lookups.push(LookupReceipt {
                    turn: json_get_u32(l, "turn").unwrap_or(0),
                    clause_id: get_req_str(l, "clause_id")?,
                    origin: l
                        .find("origin")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("model")
                        .to_owned(),
                    text_sha256: get_req_str(l, "text_sha256")?,
                    reference_id: l
                        .find("reference_id")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .map(str::to_owned),
                });
            }
        }

        let mut rejections = Vec::new();
        if let Some(arr) = doc
            .find("rejections")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
        {
            for r in arr {
                let error = get_req_str(r, "error")?;
                let message_omitted = r
                    .find("message_omitted")
                    .ok()
                    .flatten()
                    .and_then(|v| v.boolean().ok())
                    .unwrap_or_else(|| error.starts_with("incomplete_stream:"));
                rejections.push(RejectionReceipt {
                    turn: json_get_u32(r, "turn").unwrap_or(0),
                    clause_id: get_req_str(r, "clause_id")?,
                    error,
                    message_omitted,
                });
            }
        }

        let mut revisions = Vec::new();
        if let Some(arr) = doc
            .find("revisions")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
        {
            for rev in arr {
                revisions.push(RevisionEvent {
                    clause_id: get_req_str(rev, "clause_id")?,
                    old_sha256: get_req_str(rev, "old_sha256")?,
                    new_sha256: get_req_str(rev, "new_sha256")?,
                    invalidated: get_req_str(rev, "invalidated")?,
                });
            }
        }

        let turns_completed = json_get_u32(doc, "turns_completed").unwrap_or(0);
        let lookup_seq = json_get_u32(doc, "lookup_seq").unwrap_or(0);
        let cumulative_elapsed_s = json_get_f64(doc, "cumulative_elapsed_s").unwrap_or(0.0);
        let prompt_tokens_total = doc
            .find("prompt_tokens_total")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .unwrap_or(0);
        let completion_tokens_total = doc
            .find("completion_tokens_total")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .unwrap_or(0);
        let reasoning_tokens_total = doc
            .find("reasoning_tokens_total")
            .ok()
            .flatten()
            .and_then(|v| v.unsigned_integer().ok())
            .unwrap_or(0);
        let mut thermal_after_requests = Vec::new();
        if let Some(arr) = doc
            .find("thermal_after_requests")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
        {
            for v in arr {
                if let Ok(t) = v.unsigned_integer() {
                    thermal_after_requests.push(t);
                }
            }
        }

        let source_document_path = match doc.find("source_document_path").ok().flatten() {
            None | Some(Json::Null) => None,
            Some(v) => Some(
                json_str(v)
                    .ok_or_else(|| {
                        CliError::Validation(
                            "session.json source_document_path must be a string".to_owned(),
                        )
                    })?
                    .to_owned(),
            ),
        };

        Ok(Self {
            typed: super::typed::State::load(doc)?,
            extractor_schema: match super::typed::get(doc, "extractor_schema") {
                None => 1,
                Some(v) => v
                    .unsigned_integer()
                    .ok()
                    .filter(|n| matches!(n, 1 | 2))
                    .ok_or_else(|| CliError::Validation("invalid extractor_schema".into()))?,
            },
            mode,
            language,
            document_format,
            source_document_path,
            clauses,
            controls,
            corpus: None,
            corpus_sha256,
            rubric,
            rubric_sha256,
            tools,
            messages,
            pending_lookup,
            notes,
            lookups,
            rejections,
            revisions,
            turns_completed,
            lookup_seq,
            cumulative_elapsed_s,
            prompt_tokens_total,
            completion_tokens_total,
            reasoning_tokens_total,
            thermal_after_requests,
        })
    }

    /// Writes `session.json`, `notes.json`, and `notes.md` atomically (`0600`) inside `session_dir`.
    pub fn persist_checkpoint(&self, session_dir: &Path) -> Result<(), CliError> {
        self.persist_with_inputs(session_dir, None, false)
    }

    pub(super) fn persist_with_inputs(
        &self,
        session_dir: &Path,
        extracted: Option<&[u8]>,
        update_corpus: bool,
    ) -> Result<(), CliError> {
        let session_bytes = format_pretty_sorted_json(&self.to_session_json())?;
        // Check against exactly the limits used by read_json_file on resume.
        parse_state_json(&session_bytes)?;

        let (notes_arr, mut md) = if self.typed.enabled {
            super::typed::report(self)?
        } else {
            (
                Json::Array(self.notes.iter().map(SavedNote::to_notes_json).collect()),
                self.notes
                    .iter()
                    .map(SavedNote::body)
                    .collect::<Vec<_>>()
                    .join("\n\n"),
            )
        };
        let notes_bytes = format_pretty_sorted_json(&notes_arr)?;
        parse_state_json(&notes_bytes)?;
        if !md.ends_with('\n') {
            md.push('\n');
        }
        let mut files = Vec::new();
        if update_corpus && let Some(corpus) = &self.corpus {
            files.push(("corpus.json", corpus.checkpoint_bytes()));
        }
        if let Some(bytes) = extracted {
            files.push(("clauses.extracted.json", bytes));
        }
        let input_update = !files.is_empty();
        files.extend([
            ("notes.json", notes_bytes.as_slice()),
            ("notes.md", md.as_bytes()),
            ("session.json", session_bytes.as_slice()),
        ]);
        if input_update {
            publish_input_update(session_dir, &files)
        } else {
            for (name, bytes) in files {
                write_private_atomic(session_dir, name, bytes)?;
            }
            Ok(())
        }
    }
}

/// The caller holds review.lock. Prepare every replacement and its rollback
/// copy before the first rename. Publish the authoritative session last.
fn publish_input_update(dir: &Path, files: &[(&str, &[u8])]) -> Result<(), CliError> {
    let mut nonce = [0u8; 8];
    random_bytes(&mut nonce);
    let stage = dir.join(format!(".review-{:016x}", u64::from_le_bytes(nonce)));
    let io = |source| CliError::Io {
        context: "cannot publish review inputs".to_owned(),
        source,
    };
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&stage)
        .map_err(io)?;
    let mut keep_backups = false;
    let result = (|| {
        let mut prepared = Vec::new();
        for &(name, bytes) in files {
            let target = dir.join(name);
            let backup = stage.join(format!("{name}.previous"));
            let previous = match fs::symlink_metadata(&target) {
                Ok(meta) if meta.is_file() && meta.nlink() == 1 => {
                    fs::copy(&target, &backup).map_err(io)?;
                    Some(backup)
                }
                Ok(_) => {
                    return Err(CliError::Validation(format!(
                        "refusing to overwrite linked or non-file {name}"
                    )));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(io(e)),
            };
            write_private_atomic(&stage, name, bytes)?;
            prepared.push((stage.join(name), target, previous));
        }
        for (idx, (replacement, target, _)) in prepared.iter().enumerate() {
            if let Err(source) = fs::rename(replacement, target) {
                let mut rollback_error = None;
                for (_, original, previous) in prepared[..idx].iter().rev() {
                    let restored = match previous {
                        Some(backup) => fs::rename(backup, original),
                        None => fs::remove_file(original),
                    };
                    if let Err(err) = restored {
                        rollback_error.get_or_insert(err);
                    }
                }
                if let Some(err) = rollback_error {
                    keep_backups = true;
                    return Err(CliError::Io {
                        context: format!(
                            "could not restore all review inputs, backups retained in {}",
                            stage.display()
                        ),
                        source: err,
                    });
                }
                return Err(io(source));
            }
        }
        Ok(())
    })();
    if !keep_backups {
        let cleanup = fs::remove_dir_all(&stage).map_err(io);
        result?;
        cleanup?;
        let dir_fd = open_nofollow_dir(dir, "session directory")?;
        fsync(dir_fd.as_fd()).map_err(io)?;
        return Ok(());
    }
    result
}

pub fn validate_stock_note(
    raw_arguments: &str,
    expected_clause_id: &str,
    clause_sha256: &str,
    language: ReviewLanguage,
    rubric: Option<&Rubric>,
    turn: u32,
    elapsed_s: f64,
) -> Result<SavedNote, String> {
    validate_stock_note_inner(
        raw_arguments,
        expected_clause_id,
        clause_sha256,
        "",
        &[],
        language,
        rubric,
        turn,
        elapsed_s,
        true,
    )
}

pub fn validate_stock_note_with_context(
    raw_arguments: &str,
    clause: &ClauseInput,
    registry: &ClauseRegistry,
    language: ReviewLanguage,
    rubric: Option<&Rubric>,
    turn: u32,
    elapsed_s: f64,
) -> Result<SavedNote, String> {
    let quotes: Vec<&str> = registry.spans.iter().map(|s| s.quote.as_str()).collect();
    validate_stock_note_inner(
        raw_arguments,
        &clause.id,
        &clause.text_sha256,
        &clause.text,
        &quotes,
        language,
        rubric,
        turn,
        elapsed_s,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_stock_note_inner(
    raw_arguments: &str,
    expected_clause_id: &str,
    clause_sha256: &str,
    clause_text: &str,
    evidence_quotes: &[&str],
    language: ReviewLanguage,
    rubric: Option<&Rubric>,
    turn: u32,
    elapsed_s: f64,
    check_fresh_tags: bool,
) -> Result<SavedNote, String> {
    let Some(clause_num) = parse_positive_clause_number(expected_clause_id) else {
        return Err(format!("Save the current clause {expected_clause_id}."));
    };
    let parsed = parse_json(raw_arguments.as_bytes())
        .map_err(|_| format!("Save the current clause {expected_clause_id}."))?;
    let cid = parsed
        .find("clause_id")
        .ok()
        .flatten()
        .and_then(json_str)
        .ok_or_else(|| format!("Save the current clause {expected_clause_id}."))?;
    if cid != expected_clause_id {
        return Err(format!("Save the current clause {expected_clause_id}."));
    }
    let risk = parsed
        .find("risk")
        .ok()
        .flatten()
        .and_then(json_str)
        .ok_or_else(|| "Use low, medium or high for risk.".to_owned())?;
    if !matches!(risk, "low" | "medium" | "high") {
        return Err("Use low, medium or high for risk.".to_owned());
    }
    let body = parsed
        .find("body")
        .ok()
        .flatten()
        .and_then(json_str)
        .ok_or_else(|| "Supply the note in body.".to_owned())?;
    if body.trim().is_empty() {
        return Err("Supply the note in body.".to_owned());
    }
    if check_fresh_tags {
        check_residual_control_markers("note body", body, clause_text, evidence_quotes)?;
    }
    if language.for_clause(clause_num) == ClauseLanguage::Japanese && !contains_japanese(body) {
        return Err(format!(
            "Write the note for clause {expected_clause_id} in Japanese."
        ));
    }
    if let Some(r) = rubric {
        check_forbidden_phrases("note body", body, &r.guards.forbid_phrases)?;
    }
    Ok(SavedNote::Stock {
        clause_id: expected_clause_id.to_owned(),
        clause_sha256: clause_sha256.to_owned(),
        risk: risk.to_owned(),
        body: body.to_owned(),
        turn,
        elapsed_s,
    })
}

pub fn load_clauses_file(path: &Path) -> Result<Vec<ClauseInput>, CliError> {
    ensure_no_symlink_components(path, "clauses file")?;
    let meta = fs::symlink_metadata(path).map_err(|source| CliError::Io {
        context: "cannot inspect clauses file".to_owned(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::Validation(
            "clauses path must be a regular file".to_owned(),
        ));
    }
    let raw_bytes = read_bounded(path, tokspur_json::JsonLimits::default().bytes)?;
    let source_sha256 = sha256_hex(&raw_bytes);
    let doc = parse_json(&raw_bytes).map_err(|source| CliError::Json {
        context: "cannot parse clauses JSON file",
        source,
    })?;
    let arr = doc.array().map_err(|_| {
        CliError::Validation(
            "clauses file must be a JSON array of {id, title, text} objects".to_owned(),
        )
    })?;
    let mut clauses = parse_clauses_array(arr)?;
    let mut byte_cursor = 0usize;
    for (idx, clause) in clauses.iter_mut().enumerate() {
        if idx > 0 {
            byte_cursor += 2; // "\n\n" canonical clause separator
        }
        let byte_start = byte_cursor;
        let byte_end = byte_start + clause.text.len();
        byte_cursor = byte_end;
        if clause.provenance.is_none() {
            clause.provenance = Some(ClauseProvenance {
                source_format: DocumentFormat::ClausesJson.as_str().to_owned(),
                source_sha256: source_sha256.clone(),
                byte_start,
                byte_end,
                page_start: None,
                page_end: None,
                paragraph_start: None,
                paragraph_end: None,
            });
        }
    }
    Ok(clauses)
}

fn parse_clauses_array(arr: &[Json]) -> Result<Vec<ClauseInput>, CliError> {
    if arr.is_empty() {
        return Err(CliError::Validation(
            "clauses list must not be empty".to_owned(),
        ));
    }
    let mut seen_ids = BTreeSet::new();
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = get_req_str(item, "id")?;
        if parse_positive_clause_number(&id).is_none() {
            return Err(CliError::Validation(format!(
                "clause id '{id}' must be a positive integer string"
            )));
        }
        if !seen_ids.insert(id.clone()) {
            return Err(CliError::Validation(format!("duplicate clause id '{id}'")));
        }
        let title = get_req_str(item, "title")?;
        let text = get_req_str(item, "text")?;
        if title.trim().is_empty() || text.trim().is_empty() {
            return Err(CliError::Validation(format!(
                "clause '{id}' must have non-empty title and text"
            )));
        }
        let provenance = match item.find("provenance").ok().flatten() {
            None | Some(Json::Null) => None,
            Some(p_json) => Some(ClauseProvenance::from_json(p_json)?),
        };
        let text_sha256 = sha256_hex(text.as_bytes());
        if let Some(digest) = item.find("text_sha256").map_err(|source| CliError::Json {
            context: "invalid clause digest",
            source,
        })? && json_str(digest) != Some(text_sha256.as_str())
        {
            return Err(CliError::Validation(
                "clause text digest mismatch".to_owned(),
            ));
        }
        out.push(ClauseInput {
            id,
            title,
            text,
            text_sha256,
            provenance,
        });
    }
    Ok(out)
}

pub fn ensure_private_session_dir(path: &Path) -> Result<(), CliError> {
    if !path.is_absolute() {
        return Err(CliError::Usage(
            "session directory must be an absolute path".to_owned(),
        ));
    }
    if let Some(parent) = path.parent() {
        ensure_no_symlink_components(parent, "session parent directory")?;
        if !parent.exists() {
            fs::create_dir_all(parent).map_err(|source| CliError::Io {
                context: "cannot create session parent directory".to_owned(),
                source,
            })?;
        }
    }
    ensure_no_symlink_components(path, "session directory")?;
    if !path.exists() {
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path).map_err(|source| CliError::Io {
            context: "cannot create session directory".to_owned(),
            source,
        })?;
    }
    let meta = fs::symlink_metadata(path).map_err(|source| CliError::Io {
        context: "cannot inspect session directory".to_owned(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
        return Err(CliError::Validation(
            "session path must be a directory and not a symlink".to_owned(),
        ));
    }
    if meta.permissions().mode() & 0o077 != 0 {
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|source| {
            CliError::Io {
                context: "cannot tighten session directory permissions to 0700".to_owned(),
                source,
            }
        })?;
    }
    let requests_dir = path.join("requests");
    if !requests_dir.exists() {
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder
            .create(&requests_dir)
            .map_err(|source| CliError::Io {
                context: "cannot create session requests directory".to_owned(),
                source,
            })?;
    }
    let req_meta = fs::symlink_metadata(&requests_dir).map_err(|source| CliError::Io {
        context: "cannot inspect session requests directory".to_owned(),
        source,
    })?;
    if req_meta.file_type().is_symlink() || !req_meta.file_type().is_dir() {
        return Err(CliError::Validation(
            "session requests subdirectory must not be a symlink".to_owned(),
        ));
    }
    Ok(())
}

/// Atomically writes `bytes` to `<dir>/<filename>` with mode `0600` (`O_CREAT | O_EXCL | O_NOFOLLOW` + `fsync` + `rename`).
pub fn write_private_atomic(dir: &Path, filename: &str, bytes: &[u8]) -> Result<(), CliError> {
    if filename.is_empty() || filename.contains('/') || filename == "." || filename == ".." {
        return Err(CliError::Validation(
            "atomic write requires a single filename".to_owned(),
        ));
    }
    let dir_fd = open_nofollow_dir(dir, "session directory")?;
    let mut nonce = [0u8; 8];
    random_bytes(&mut nonce);
    let mut suffix = String::with_capacity(16);
    for b in nonce {
        suffix.push_str(&format!("{b:02x}"));
    }
    let tmp_name = format!(".{filename}.tmp.{suffix}");
    let tmp_c = CString::new(tmp_name.as_bytes())
        .map_err(|_| CliError::Validation("temporary filename contains NUL".to_owned()))?;
    let tmp_file = openat(
        dir_fd.as_fd(),
        &tmp_c,
        O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
        0o600,
    )
    .map_err(|source| CliError::Io {
        context: format!("cannot create temporary file for {filename}"),
        source,
    })?;
    let write_res = pwrite_all(tmp_file.as_fd(), bytes, 0)
        .and_then(|()| fsync(tmp_file.as_fd()))
        .map_err(|source| CliError::Io {
            context: format!("cannot write temporary file for {filename}"),
            source,
        });
    drop(tmp_file);
    if let Err(err) = write_res {
        drop(unlink_at(dir_fd.as_fd(), &tmp_c, false));
        return Err(err);
    }
    let src_path = dir.join(&tmp_name);
    let dst_path = dir.join(filename);
    if let Ok(dst_meta) = fs::symlink_metadata(&dst_path)
        && (dst_meta.file_type().is_symlink() || dst_meta.nlink() > 1)
    {
        drop(unlink_at(dir_fd.as_fd(), &tmp_c, false));
        return Err(CliError::Validation(format!(
            "refusing to overwrite symlink or multi-link file {filename}"
        )));
    }
    if let Err(source) = fs::rename(&src_path, &dst_path) {
        drop(unlink_at(dir_fd.as_fd(), &tmp_c, false));
        return Err(CliError::Io {
            context: format!("cannot atomically replace {filename}"),
            source,
        });
    }
    drop(fsync(dir_fd.as_fd()));
    Ok(())
}

fn ensure_trailing_space(text: &str) -> String {
    if text.ends_with(' ') {
        text.to_owned()
    } else {
        format!("{text} ")
    }
}

fn build_system_prompt(
    mode: ReviewMode,
    language: ReviewLanguage,
    has_corpus: bool,
    rubric: Option<&Rubric>,
) -> String {
    let intro = match language {
        ReviewLanguage::Japanese => rubric
            .and_then(|r| r.japanese_introduction.as_deref())
            .map_or_else(|| JAPANESE_INTRODUCTION.to_owned(), ensure_trailing_space),
        ReviewLanguage::Bilingual | ReviewLanguage::English => rubric
            .and_then(|r| r.introduction.as_deref())
            .map_or_else(|| STOCK_INTRODUCTION.to_owned(), ensure_trailing_space),
    };

    let role_clause = match rubric.and_then(|r| r.role.as_deref()) {
        None => String::new(),
        Some(role) => match language {
            ReviewLanguage::Japanese => format!("審査立場: {role}。 "),
            ReviewLanguage::Bilingual | ReviewLanguage::English => {
                format!("Review perspective: {role}. ")
            }
        },
    };

    let checks_clause = match rubric.filter(|r| !r.required_checks.is_empty()) {
        None => String::new(),
        Some(r) => {
            let numbered: Vec<String> = r
                .required_checks
                .iter()
                .enumerate()
                .map(|(i, item)| format!("{}) {}", i + 1, item))
                .collect();
            match language {
                ReviewLanguage::Japanese => {
                    format!("必須確認事項: {} ", numbered.join(" "))
                }
                ReviewLanguage::Bilingual | ReviewLanguage::English => {
                    format!("Required checks: {} ", numbered.join(" "))
                }
            }
        }
    };

    match mode {
        ReviewMode::EvidenceLedger => {
            let workflow = if has_corpus {
                "The client loads the current clause before your response. You may call search_corpus and lookup_reference to retrieve supporting reference documents before saving, then call save_note once with clause_id, risk, and a list of at most six findings for that clause. "
            } else {
                "The client loads the clause before your response. Call save_note once with clause_id, risk, and a list of at most six findings for that clause. "
            };
            let ledger_policy = if has_corpus {
                "Include every concrete, independently remediable risk in the supplied clause. \
Check each duty, condition, exception, timing constraint, limit and remedy as applicable. \
Use a separate finding for each independently remediable risk. Assess a numerical commitment or threshold on its own merits, even when an exception or exclusion appears in the same sentence. \
State the concrete risk to the customer and propose usable replacement wording. Keep each issue and replacement to one short sentence. \
Include at least one current clause sentence ID in evidence_ids for every finding. Cite retrieved reference IDs alongside it for separate policy rules. Only clause text can establish contract terms. \
The client inserts the quotations and citations. Do not repeat them in issue or replacement text. \
Do not add factual details or statutes absent from the retrieved evidence. If the clause has no material risk, save an empty findings list with risk low. \
After the saved tool result, move straight on to the next clause. "
            } else {
                LEDGER_REVIEW_POLICY
            };
            let lang_rule = match language {
                ReviewLanguage::Japanese => "Write every note in Japanese (日本語). ",
                ReviewLanguage::Bilingual => ALTERNATING_LANGUAGE,
                ReviewLanguage::English => "Write every note in English. ",
            };
            let grounding = if has_corpus {
                "Start each issue from an express term or an omission in this clause, then state the practical risk conditionally. \
An unstated cap does not establish unlimited liability. Describe who bears the risk under the clause without inferring actual fault or who controls the cause. \
Do not assert who may choose, select, approve or decide unless the clause expressly grants that authority; referral, notice or a duty to use a third party does not assign choice or decision power. \
Make external statutory, regulatory or policy claims only when supported by retrieved corpus evidence IDs (such as S01.P1) obtained via search_corpus and lookup_reference; skip unsupported external legal or market assertions. "
            } else {
                GROUNDING_POLICY
            };
            format!(
                "{intro}{role_clause}{workflow}{ledger_policy}{lang_rule}{grounding}{checks_clause}"
            )
        }
        ReviewMode::Stock => {
            let lang_clause = match language {
                ReviewLanguage::Japanese => "Write each note in Japanese (日本語)",
                ReviewLanguage::Bilingual => {
                    "Write notes for odd-numbered clauses in English and notes for even-numbered clauses in Japanese (日本語)"
                }
                ReviewLanguage::English => "Write each note in English",
            };
            let examples = match language {
                ReviewLanguage::Japanese => {
                    "with dates, amounts and references drawn from the retrieved clause"
                }
                ReviewLanguage::Bilingual | ReviewLanguage::English => {
                    "with dates, amounts such as ¥12,500,000 or £84,300.50, and section references like §14.3(b)(ii)"
                }
            };
            let corpus_note = if has_corpus {
                " You may call search_corpus and lookup_reference to inspect reference documents for the current clause; make external statutory, regulatory or policy claims only when supported by retrieved corpus references."
            } else {
                ""
            };
            let trailing_checks = if checks_clause.is_empty() {
                String::new()
            } else {
                format!(" {}", checks_clause.trim_end())
            };
            format!(
                "{intro}{role_clause}For each clause call save_note exactly once with a thorough note of at least 500 words: \
                 summarise the clause, list concrete risks for the customer, quote the wording that causes each risk, \
                 and propose replacement wording. {lang_clause}, keeping quoted contract wording in its original language. \
                 Include a short table of obligations in plain text, {examples}.{corpus_note}{trailing_checks} After the tool result, move straight on to the next clause."
            )
        }
    }
}

fn build_user_prompt(clauses: &[ClauseInput], language: ReviewLanguage) -> String {
    let listing: Vec<String> = clauses
        .iter()
        .map(|c| format!("{}. {}", c.id, c.title))
        .collect();
    let first = &clauses[0].id;
    match language {
        ReviewLanguage::Japanese => format!(
            "以下の条項を順に日本語で審査してください。\n{}\n最初は{first}番です。",
            listing.join("\n")
        ),
        ReviewLanguage::Bilingual | ReviewLanguage::English => format!(
            "Review these clauses in order, one per turn:\n{}\nStart with clause {first}.",
            listing.join("\n")
        ),
    }
}

pub fn build_tools_schema(mode: ReviewMode) -> Json {
    build_tools_schema_with_corpus(mode, false)
}

pub fn build_tools_schema_with_corpus(mode: ReviewMode, has_corpus: bool) -> Json {
    let lookup_tool = Json::Object(vec![
        (b"type".to_vec(), Json::from("function")),
        (
            b"function".to_vec(),
            Json::Object(vec![
                (b"name".to_vec(), Json::from("lookup_clause")),
                (
                    b"description".to_vec(),
                    Json::from("Return the full text of one clause of the agreement under review."),
                ),
                (
                    b"parameters".to_vec(),
                    Json::Object(vec![
                        (b"type".to_vec(), Json::from("object")),
                        (
                            b"properties".to_vec(),
                            Json::Object(vec![(
                                b"clause_id".to_vec(),
                                Json::Object(vec![
                                    (b"type".to_vec(), Json::from("string")),
                                    (
                                        b"description".to_vec(),
                                        Json::from("Clause number, for example 1"),
                                    ),
                                ]),
                            )]),
                        ),
                        (
                            b"required".to_vec(),
                            Json::Array(vec![Json::from("clause_id")]),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);

    let risk_schema = Json::Object(vec![
        (b"type".to_vec(), Json::from("string")),
        (
            b"enum".to_vec(),
            Json::Array(vec![
                Json::from("low"),
                Json::from("medium"),
                Json::from("high"),
            ]),
        ),
    ]);

    let save_tool = match mode {
        ReviewMode::Stock => Json::Object(vec![
            (b"type".to_vec(), Json::from("function")),
            (
                b"function".to_vec(),
                Json::Object(vec![
                    (b"name".to_vec(), Json::from("save_note")),
                    (
                        b"description".to_vec(),
                        Json::from(
                            "Save one review note. Call once per clause with the complete note.",
                        ),
                    ),
                    (
                        b"parameters".to_vec(),
                        Json::Object(vec![
                            (b"type".to_vec(), Json::from("object")),
                            (
                                b"properties".to_vec(),
                                Json::Object(vec![
                                    (
                                        b"clause_id".to_vec(),
                                        Json::Object(vec![(
                                            b"type".to_vec(),
                                            Json::from("string"),
                                        )]),
                                    ),
                                    (b"risk".to_vec(), risk_schema),
                                    (
                                        b"body".to_vec(),
                                        Json::Object(vec![
                                            (b"type".to_vec(), Json::from("string")),
                                            (
                                                b"description".to_vec(),
                                                Json::from("The full review note, plain text"),
                                            ),
                                        ]),
                                    ),
                                ]),
                            ),
                            (
                                b"required".to_vec(),
                                Json::Array(vec![
                                    Json::from("clause_id"),
                                    Json::from("risk"),
                                    Json::from("body"),
                                ]),
                            ),
                        ]),
                    ),
                ]),
            ),
        ]),
        ReviewMode::EvidenceLedger => {
            let finding_item = Json::Object(vec![
                (b"type".to_vec(), Json::from("object")),
                (
                    b"properties".to_vec(),
                    Json::Object(vec![
                        (
                            b"issue".to_vec(),
                            Json::Object(vec![
                                (b"type".to_vec(), Json::from("string")),
                                (
                                    b"description".to_vec(),
                                    Json::from("One short sentence describing the risk."),
                                ),
                            ]),
                        ),
                        (
                            b"replacement".to_vec(),
                            Json::Object(vec![
                                (b"type".to_vec(), Json::from("string")),
                                (
                                    b"description".to_vec(),
                                    Json::from("One short sentence of replacement wording."),
                                ),
                            ]),
                        ),
                        (
                            b"evidence_ids".to_vec(),
                            Json::Object(vec![
                                (b"type".to_vec(), Json::from("array")),
                                (
                                    b"items".to_vec(),
                                    Json::Object(vec![(b"type".to_vec(), Json::from("string"))]),
                                ),
                                (b"minItems".to_vec(), Json::integer(1)),
                            ]),
                        ),
                    ]),
                ),
                (
                    b"required".to_vec(),
                    Json::Array(vec![
                        Json::from("issue"),
                        Json::from("replacement"),
                        Json::from("evidence_ids"),
                    ]),
                ),
                (b"additionalProperties".to_vec(), Json::from(false)),
            ]);
            Json::Object(vec![
                (b"type".to_vec(), Json::from("function")),
                (
                    b"function".to_vec(),
                    Json::Object(vec![
                        (b"name".to_vec(), Json::from("save_note")),
                        (
                            b"description".to_vec(),
                            Json::from(
                                "Save one compact note with each finding linked to returned evidence.",
                            ),
                        ),
                        (
                            b"parameters".to_vec(),
                            Json::Object(vec![
                                (b"type".to_vec(), Json::from("object")),
                                (
                                    b"properties".to_vec(),
                                    Json::Object(vec![
                                        (
                                            b"clause_id".to_vec(),
                                            Json::Object(vec![(
                                                b"type".to_vec(),
                                                Json::from("string"),
                                            )]),
                                        ),
                                        (b"risk".to_vec(), risk_schema),
                                        (
                                            b"findings".to_vec(),
                                            Json::Object(vec![
                                                (b"type".to_vec(), Json::from("array")),
                                                (b"maxItems".to_vec(), Json::integer(6)),
                                                (b"items".to_vec(), finding_item),
                                            ]),
                                        ),
                                    ]),
                                ),
                                (
                                    b"required".to_vec(),
                                    Json::Array(vec![
                                        Json::from("clause_id"),
                                        Json::from("risk"),
                                        Json::from("findings"),
                                    ]),
                                ),
                                (b"additionalProperties".to_vec(), Json::from(false)),
                            ]),
                        ),
                    ]),
                ),
            ])
        }
    };

    if !has_corpus {
        return Json::Array(vec![lookup_tool, save_tool]);
    }

    let search_corpus_tool = Json::Object(vec![
        (b"type".to_vec(), Json::from("function")),
        (
            b"function".to_vec(),
            Json::Object(vec![
                (b"name".to_vec(), Json::from("search_corpus")),
                (
                    b"description".to_vec(),
                    Json::from(
                        "Search the local reference corpus for statutes, standards or policy documents relevant to the current clause.",
                    ),
                ),
                (
                    b"parameters".to_vec(),
                    Json::Object(vec![
                        (b"type".to_vec(), Json::from("object")),
                        (
                            b"properties".to_vec(),
                            Json::Object(vec![
                                (
                                    b"query".to_vec(),
                                    Json::Object(vec![
                                        (b"type".to_vec(), Json::from("string")),
                                        (
                                            b"description".to_vec(),
                                            Json::from("Keywords or phrase to search for"),
                                        ),
                                    ]),
                                ),
                                (
                                    b"limit".to_vec(),
                                    Json::Object(vec![
                                        (b"type".to_vec(), Json::from("integer")),
                                        (
                                            b"description".to_vec(),
                                            Json::from(
                                                "Maximum matching references to return (1..10, default 5)",
                                            ),
                                        ),
                                    ]),
                                ),
                            ]),
                        ),
                        (b"required".to_vec(), Json::Array(vec![Json::from("query")])),
                        (b"additionalProperties".to_vec(), Json::from(false)),
                    ]),
                ),
            ]),
        ),
    ]);

    let lookup_reference_tool = Json::Object(vec![
        (b"type".to_vec(), Json::from("function")),
        (
            b"function".to_vec(),
            Json::Object(vec![
                (b"name".to_vec(), Json::from("lookup_reference")),
                (
                    b"description".to_vec(),
                    Json::from(
                        "Retrieve the segmented text and canonical evidence IDs (such as S01.P1) for one reference document.",
                    ),
                ),
                (
                    b"parameters".to_vec(),
                    Json::Object(vec![
                        (b"type".to_vec(), Json::from("object")),
                        (
                            b"properties".to_vec(),
                            Json::Object(vec![(
                                b"reference_id".to_vec(),
                                Json::Object(vec![
                                    (b"type".to_vec(), Json::from("string")),
                                    (
                                        b"description".to_vec(),
                                        Json::from("Reference document ID, for example S01"),
                                    ),
                                ]),
                            )]),
                        ),
                        (
                            b"required".to_vec(),
                            Json::Array(vec![Json::from("reference_id")]),
                        ),
                        (b"additionalProperties".to_vec(), Json::from(false)),
                    ]),
                ),
            ]),
        ),
    ]);

    Json::Array(vec![
        lookup_tool,
        search_corpus_tool,
        lookup_reference_tool,
        save_tool,
    ])
}

pub fn json_f64(value: f64) -> Json {
    let Some(lexeme) = to_chars_shortest(value) else {
        return Json::integer(0);
    };
    parse_json(lexeme.as_bytes()).unwrap_or_else(|_| Json::integer(0))
}

fn json_get_f64(obj: &Json, key: &str) -> Option<f64> {
    let val = obj.find(key).ok().flatten()?;
    let lexeme = val.number_lexeme().ok()?;
    from_chars_f64(lexeme)
}

fn json_get_u32(obj: &Json, key: &str) -> Option<u32> {
    obj.find(key)
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .and_then(|n| u32::try_from(n).ok())
}

fn get_req_str(obj: &Json, key: &str) -> Result<String, CliError> {
    obj.find(key)
        .ok()
        .flatten()
        .and_then(json_str)
        .map(str::to_owned)
        .ok_or_else(|| CliError::Validation(format!("missing or non-string JSON field '{key}'")))
}

fn parse_pending_lookup(obj: &Json, clauses: &[ClauseInput]) -> Result<PendingLookup, CliError> {
    let clause_id = get_req_str(obj, "clause_id")?;
    let call_id = get_req_str(obj, "call_id")?;
    let origin = get_req_str(obj, "origin")?;
    let reference_lookups = json_get_u32(obj, "reference_lookups").unwrap_or(0);
    let title = get_req_str(obj, "title")?;
    // Older checkpoints included a second copy. Check it when present.
    let clause_text = match obj.find("clause_text").map_err(|source| CliError::Json {
        context: "invalid pending lookup",
        source,
    })? {
        Some(_) => get_req_str(obj, "clause_text")?,
        None => clauses
            .iter()
            .find(|c| c.id == clause_id)
            .ok_or_else(|| CliError::Validation("pending clause missing".to_owned()))?
            .text
            .clone(),
    };
    let clause_sha256 = get_req_str(obj, "clause_sha256")?;

    let mut extra_sources = Vec::new();
    if let Some(extra_arr) = obj
        .find("extra_sources")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
    {
        for es in extra_arr {
            extra_sources.push(RetrievedSource {
                source_id: get_req_str(es, "source_id")?,
                title: get_req_str(es, "title")?,
                text: get_req_str(es, "text")?,
                text_sha256: get_req_str(es, "text_sha256")?,
            });
        }
    }

    let spans_arr = obj
        .find("spans")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
        .ok_or_else(|| CliError::Validation("pending_lookup missing spans".to_owned()))?;
    let mut spans = Vec::with_capacity(spans_arr.len());
    for s in spans_arr {
        let span_clause_id = get_req_str(s, "clause_id")?;
        let source_sha256 = match s.find("source_sha256").ok().flatten().and_then(json_str) {
            Some(sha) => sha.to_owned(),
            None if span_clause_id == clause_id => clause_sha256.clone(),
            None => extra_sources
                .iter()
                .find(|es| es.source_id == span_clause_id)
                .map_or_else(String::new, |es| es.text_sha256.clone()),
        };
        spans.push(EvidenceSpan {
            id: get_req_str(s, "id")?,
            clause_id: span_clause_id,
            label: get_req_str(s, "label")?,
            quote: get_req_str(s, "quote")?,
            byte_start: parse_usize_field(s, "byte_start")?,
            byte_end: parse_usize_field(s, "byte_end")?,
            char_start: parse_usize_field(s, "char_start")?,
            char_end: parse_usize_field(s, "char_end")?,
            span_sha256: get_req_str(s, "span_sha256")?,
            source_sha256,
        });
    }
    Ok(PendingLookup {
        clause_id: clause_id.clone(),
        call_id,
        origin,
        reference_lookups,
        registry: ClauseRegistry::from_parts(
            clause_id,
            title,
            clause_text,
            clause_sha256,
            spans,
            extra_sources,
        ),
    })
}

fn parse_saved_note(obj: &Json, mode: ReviewMode) -> Result<SavedNote, CliError> {
    let clause_id = get_req_str(obj, "clause_id")?;
    let clause_sha256 = get_req_str(obj, "clause_sha256")?;
    let risk = get_req_str(obj, "risk")?;
    let body = get_req_str(obj, "body")?;
    let turn = json_get_u32(obj, "turn").unwrap_or(0);
    let elapsed_s = json_get_f64(obj, "elapsed_s").unwrap_or(0.0);

    match mode {
        ReviewMode::Stock => Ok(SavedNote::Stock {
            clause_id,
            clause_sha256,
            risk,
            body,
            turn,
            elapsed_s,
        }),
        ReviewMode::EvidenceLedger => {
            let findings_arr = obj
                .find("findings")
                .ok()
                .flatten()
                .and_then(|v| v.array().ok())
                .ok_or_else(|| {
                    CliError::Validation("saved ledger note missing findings".to_owned())
                })?;
            let mut findings = Vec::with_capacity(findings_arr.len());
            for f in findings_arr {
                let ids_arr = f
                    .find("evidence_ids")
                    .ok()
                    .flatten()
                    .and_then(|v| v.array().ok())
                    .ok_or_else(|| {
                        CliError::Validation("saved finding missing evidence_ids".to_owned())
                    })?;
                let mut evidence_ids = Vec::with_capacity(ids_arr.len());
                for id_v in ids_arr {
                    let s = json_str(id_v).ok_or_else(|| {
                        CliError::Validation("saved evidence_id must be a string".to_owned())
                    })?;
                    evidence_ids.push(s.to_owned());
                }
                findings.push(ValidatedFinding {
                    issue: get_req_str(f, "issue")?,
                    replacement: get_req_str(f, "replacement")?,
                    evidence_ids,
                });
            }

            let citations_arr = obj
                .find("citations")
                .ok()
                .flatten()
                .and_then(|v| v.array().ok())
                .ok_or_else(|| {
                    CliError::Validation("saved ledger note missing citations".to_owned())
                })?;
            let mut citations = Vec::with_capacity(citations_arr.len());
            for c in citations_arr {
                let cid = get_req_str(c, "id")?;
                let source_id = c
                    .find("source_id")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .map_or_else(|| clause_id.clone(), str::to_owned);
                let source_sha256 = c
                    .find("source_sha256")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .map_or_else(
                        || {
                            if source_id == clause_id {
                                clause_sha256.clone()
                            } else {
                                String::new()
                            }
                        },
                        str::to_owned,
                    );
                citations.push(RenderedCitation {
                    id: cid,
                    source_id,
                    source_sha256,
                    label: get_req_str(c, "label")?,
                    quote: get_req_str(c, "quote")?,
                    byte_start: parse_usize_field(c, "byte_start")?,
                    byte_end: parse_usize_field(c, "byte_end")?,
                    span_sha256: get_req_str(c, "span_sha256")?,
                });
            }

            Ok(SavedNote::Ledger {
                note: RenderedLedgerNote {
                    clause_id,
                    clause_sha256,
                    risk,
                    findings,
                    citations,
                    body,
                },
                turn,
                elapsed_s,
            })
        }
    }
}

fn parse_usize_field(obj: &Json, key: &str) -> Result<usize, CliError> {
    let n = obj
        .find(key)
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .ok_or_else(|| CliError::Validation(format!("missing unsigned integer '{key}'")))?;
    usize::try_from(n).map_err(|_| CliError::Validation(format!("integer '{key}' overflows usize")))
}
