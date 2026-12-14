//! Evidence-bound local reference corpus ingestion, deterministic lexical and CJK BM25 search,
//! canonical `<DOC_ID>.P1..Pn` span segmentation, and session persistence (`--corpus <path>`).

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use tokspur_json::{Json, JsonLimits, Kind, parse_json};

use crate::error::CliError;
use crate::layout::ensure_no_symlink_components;
use crate::review::ingest::extract_document_text;
use crate::review::ledger::{
    EvidenceSpan, MAX_SPANS, RetrievedSource, SentenceRange, json_str, sentence_ranges, sha256_hex,
    tagged_source,
};
use crate::review::session::write_private_atomic;
use crate::state::{format_pretty_sorted_json, read_json_file};

pub const CORPUS_SCHEMA: u64 = 2;

const MAX_CORPUS_INPUT: u64 = 64 * 1024 * 1024;
const MAX_DOCUMENTS: usize = 4096;

struct CorpusBudget {
    text: usize,
    labels: usize,
    spans: usize,
}

impl Default for CorpusBudget {
    fn default() -> Self {
        Self {
            text: JsonLimits::default().bytes,
            labels: JsonLimits::default().bytes,
            spans: MAX_SPANS,
        }
    }
}

impl CorpusBudget {
    fn charge_label(&mut self, label: &str) -> Result<(), CliError> {
        self.labels = self
            .labels
            .checked_sub(label.len())
            .ok_or_else(|| CliError::Validation("corpus exceeds aggregate label limit".into()))?;
        Ok(())
    }
    fn charge(&mut self, title: &str, text: &str, count: usize) -> Result<(), CliError> {
        let exceeded =
            || CliError::Validation("corpus exceeds the aggregate text or span limit".to_owned());
        self.text = self
            .text
            .checked_sub(text.len())
            .and_then(|n| n.checked_sub(title.len()))
            .ok_or_else(exceeded)?;
        self.spans = self.spans.checked_sub(count).ok_or_else(exceeded)?;
        Ok(())
    }
}

/// Validates an explicit corpus document identifier:
/// - Must match `^[A-Z][A-Z0-9]{0,15}$`
/// - Must not be `C` or `C\d+` so contract spans (`C01.S1`) and corpus spans (`S01.P1`) never collide.
pub fn is_valid_corpus_doc_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 16 {
        return false;
    }
    if !bytes[0].is_ascii_uppercase() {
        return false;
    }
    if !bytes[1..]
        .iter()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return false;
    }
    if bytes[0] == b'C' && (bytes.len() == 1 || bytes[1..].iter().all(u8::is_ascii_digit)) {
        return false;
    }
    true
}

/// One segmented reference document in a local lookup corpus.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusDocument {
    pub id: String,
    pub title: String,
    pub text: String,
    pub source_sha256: String,
    pub spans: Vec<EvidenceSpan>,
}

impl CorpusDocument {
    pub fn build(id: String, title: String, text: String) -> Result<Self, CliError> {
        Self::build_bounded(id, title, text, &mut CorpusBudget::default())
    }

    fn build_bounded(
        id: String,
        title: String,
        text: String,
        budget: &mut CorpusBudget,
    ) -> Result<Self, CliError> {
        if !is_valid_corpus_doc_id(&id) {
            return Err(CliError::Validation(format!(
                "invalid corpus document id '{id}'; expected ^[A-Z][A-Z0-9]{{0,15}}$ and not C followed solely by digits"
            )));
        }
        let clean_title = title.trim().to_owned();
        if clean_title.is_empty() {
            return Err(CliError::Validation(format!(
                "corpus document '{id}' must have a non-empty title"
            )));
        }
        if text.trim().is_empty() {
            return Err(CliError::Validation(format!(
                "corpus document '{id}' must have non-empty text"
            )));
        }

        let ranges = sentence_ranges(&text, budget.spans).map_err(CliError::Validation)?;
        budget.charge(&clean_title, &text, ranges.len())?;
        if ranges.is_empty() {
            return Err(CliError::Validation(format!(
                "corpus document '{id}' contains no extractable sentence spans"
            )));
        }

        let source_sha256 = sha256_hex(text.as_bytes());
        let base_label = format!("{id} — {clean_title}");
        let mut label = base_label.clone();
        let mut spans = Vec::with_capacity(ranges.len());
        for (
            idx,
            SentenceRange {
                byte_start,
                byte_end,
                char_start,
                char_end,
            },
        ) in ranges.into_iter().enumerate()
        {
            let slice = text.get(byte_start..byte_end).ok_or_else(|| {
                CliError::Validation(format!(
                    "corpus document '{id}' sentence span fell outside UTF-8 boundaries"
                ))
            })?;
            if let Some(key) = super::locators::heading(slice) {
                label = format!("{base_label} > {key}");
            }
            budget.charge_label(&label)?;
            let span_num = idx + 1;
            spans.push(EvidenceSpan {
                id: format!("{id}.P{span_num}"),
                clause_id: id.clone(),
                label: label.clone(),
                quote: slice.to_owned(),
                byte_start,
                byte_end,
                char_start,
                char_end,
                span_sha256: sha256_hex(slice.as_bytes()),
                source_sha256: source_sha256.clone(),
            });
        }

        let built = Self {
            id,
            title: clean_title,
            text,
            source_sha256,
            spans,
        };
        built.verify_integrity().map_err(CliError::Validation)?;
        Ok(built)
    }

    /// Verifies `source_sha256` and every span byte-for-byte against `self.text`.
    pub fn verify_integrity(&self) -> Result<(), String> {
        if !is_valid_corpus_doc_id(&self.id) {
            return Err(format!("invalid corpus document id '{}'", self.id));
        }
        if self.spans.is_empty() {
            return Err(format!("corpus document '{}' has no spans", self.id));
        }
        let actual_sha = sha256_hex(self.text.as_bytes());
        if actual_sha != self.source_sha256 {
            return Err(format!(
                "corpus document '{}' text digest mismatch",
                self.id
            ));
        }
        let mut seen = BTreeSet::new();
        for (idx, span) in self.spans.iter().enumerate() {
            let expected_id = format!("{}.P{}", self.id, idx + 1);
            if span.id != expected_id || span.clause_id != self.id {
                return Err(format!(
                    "corpus span '{}' does not match expected '{}'",
                    span.id, expected_id
                ));
            }
            if !seen.insert(span.id.as_str()) {
                return Err(format!("duplicate corpus span id '{}'", span.id));
            }
            if span.source_sha256 != self.source_sha256 {
                return Err(format!("corpus span '{}' source_sha256 mismatch", span.id));
            }
            if span.byte_start >= span.byte_end || span.byte_end > self.text.len() {
                return Err(format!(
                    "corpus span '{}' byte offsets out of bounds",
                    span.id
                ));
            }
            let Some(slice) = self.text.get(span.byte_start..span.byte_end) else {
                return Err(format!(
                    "corpus span '{}' fell outside UTF-8 boundaries",
                    span.id
                ));
            };
            if slice != span.quote || sha256_hex(slice.as_bytes()) != span.span_sha256 {
                return Err(format!(
                    "corpus span '{}' quote or digest differs from document text",
                    span.id
                ));
            }
        }
        Ok(())
    }

    pub fn to_retrieved_source(&self) -> RetrievedSource {
        RetrievedSource {
            source_id: self.id.clone(),
            title: self.title.clone(),
            text: self.text.clone(),
            text_sha256: self.source_sha256.clone(),
        }
    }
}

/// Loaded and verified reference corpus ready for deterministic lookup tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Corpus {
    pub documents: Vec<CorpusDocument>,
    pub corpus_sha256: String,
    canonical_bytes: Vec<u8>,
    by_id: HashMap<String, usize>,
}

struct RawCorpusEntry {
    explicit_id: Option<String>,
    title: String,
    text: String,
}

impl Corpus {
    fn from_raw_entries(entries: Vec<RawCorpusEntry>) -> Result<Self, CliError> {
        if entries.is_empty() {
            return Err(CliError::Validation(
                "corpus must contain at least one reference document".to_owned(),
            ));
        }

        if entries.len() > MAX_DOCUMENTS {
            return Err(CliError::Validation("too many corpus documents".to_owned()));
        }
        let mut budget = CorpusBudget::default();
        let mut used_ids = BTreeSet::new();
        for entry in &entries {
            if let Some(id) = &entry.explicit_id {
                if !is_valid_corpus_doc_id(id) {
                    return Err(CliError::Validation(format!(
                        "invalid corpus document id '{id}'; expected ^[A-Z][A-Z0-9]{{0,15}}$ and not C followed solely by digits"
                    )));
                }
                if !used_ids.insert(id.clone()) {
                    return Err(CliError::Validation(format!(
                        "duplicate corpus document id '{id}'"
                    )));
                }
            }
        }

        let mut auto_seq = 1u32;
        let mut documents = Vec::with_capacity(entries.len());
        for entry in entries {
            let assigned_id = if let Some(id) = entry.explicit_id {
                id
            } else {
                loop {
                    let cand = format!("S{auto_seq:02}");
                    auto_seq = auto_seq.saturating_add(1);
                    if used_ids.insert(cand.clone()) {
                        break cand;
                    }
                }
            };
            documents.push(CorpusDocument::build_bounded(
                assigned_id,
                entry.title,
                entry.text,
                &mut budget,
            )?);
        }

        Self::from_documents(documents)
    }

    pub fn from_documents(documents: Vec<CorpusDocument>) -> Result<Self, CliError> {
        if documents.is_empty() {
            return Err(CliError::Validation(
                "corpus must contain at least one reference document".to_owned(),
            ));
        }
        let mut budget = CorpusBudget::default();
        let mut by_id = HashMap::with_capacity(documents.len());
        for (index, doc) in documents.iter().enumerate() {
            budget.charge(&doc.title, &doc.text, doc.spans.len())?;
            for span in &doc.spans {
                budget.charge_label(&span.label)?;
            }
            if by_id.insert(doc.id.clone(), index).is_some() {
                return Err(CliError::Validation(format!(
                    "duplicate corpus document id '{}'",
                    doc.id
                )));
            }
            doc.verify_integrity().map_err(CliError::Validation)?;
        }
        let json_doc = serialize_corpus_json(&documents, CORPUS_SCHEMA);
        let canonical_bytes = format_pretty_sorted_json(&json_doc)?;
        // Exercise the actual reader's byte, node and depth limits before publication.
        parse_json(&canonical_bytes).map_err(|source| CliError::Json {
            context: "corpus cannot be saved within the JSON reader limits",
            source,
        })?;
        let corpus_sha256 = sha256_hex(&canonical_bytes);
        Ok(Self {
            documents,
            corpus_sha256,
            canonical_bytes,
            by_id,
        })
    }

    pub fn get(&self, reference_id: &str) -> Option<&CorpusDocument> {
        self.documents.get(*self.by_id.get(reference_id)?)
    }

    pub(super) fn checkpoint_bytes(&self) -> &[u8] {
        &self.canonical_bytes
    }

    /// Writes `<session_dir>/corpus.json` atomically (`0600`).
    pub fn persist_to_session_dir(&self, session_dir: &Path) -> Result<(), CliError> {
        write_private_atomic(session_dir, "corpus.json", &self.canonical_bytes)
    }

    /// Reloads `<session_dir>/corpus.json` and verifies its SHA-256 against `expected_sha256`.
    pub fn load_from_session_dir(
        session_dir: &Path,
        expected_sha256: &str,
    ) -> Result<Self, CliError> {
        let corpus_path = session_dir.join("corpus.json");
        ensure_no_symlink_components(&corpus_path, "persisted corpus.json")?;
        let meta = fs::symlink_metadata(&corpus_path).map_err(|source| CliError::Io {
            context: "cannot inspect persisted corpus.json in session directory".to_owned(),
            source,
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(CliError::Validation(
                "persisted corpus.json must be a regular file".to_owned(),
            ));
        }
        let raw_bytes = crate::state::read_bounded(&corpus_path, JsonLimits::default().bytes)?;
        let actual_sha = sha256_hex(&raw_bytes);
        if actual_sha != expected_sha256 {
            return Err(CliError::Validation(
                "persisted corpus.json digest does not match session.json corpus_sha256".to_owned(),
            ));
        }
        let parsed = parse_json(&raw_bytes).map_err(|source| CliError::Json {
            context: "cannot parse persisted corpus.json",
            source,
        })?;
        let entries = parse_corpus_json_entries(&parsed)?;
        let mut loaded = Self::from_raw_entries(entries)?;
        // Legacy formats used the document title alone as a label. Only migrate an
        // exact byte-for-byte regeneration. Keep original labels for existing receipts.
        if loaded.corpus_sha256 != expected_sha256 {
            let schema = parsed
                .find("schema")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .unwrap_or_default();
            if matches!(schema, 1 | 2) {
                for doc in &mut loaded.documents {
                    for span in &mut doc.spans {
                        span.label = format!("{} — {}", doc.id, doc.title);
                    }
                }
                if format_pretty_sorted_json(&serialize_corpus_json(&loaded.documents, schema))?
                    == raw_bytes
                {
                    loaded.canonical_bytes = raw_bytes;
                    loaded.corpus_sha256 = actual_sha;
                }
            }
        }
        if loaded.corpus_sha256 != expected_sha256 {
            return Err(CliError::Validation(
                "reloaded corpus canonical digest differs from session.json corpus_sha256"
                    .to_owned(),
            ));
        }
        Ok(loaded)
    }

    /// Executes `search_corpus` (`{"query": "...", "limit": 5}`) using a deterministic
    /// integer lexical + CJK 2-gram scorer.
    pub fn execute_search_tool(&self, raw_arguments: &str) -> Result<String, String> {
        let parsed = parse_json(raw_arguments.as_bytes())
            .map_err(|_| "Supply a JSON object with query for search_corpus.".to_owned())?;
        let fields = parsed
            .object()
            .map_err(|_| "Supply a JSON object with query for search_corpus.".to_owned())?;
        for (k, _) in fields {
            if k != b"query" && k != b"limit" {
                return Err("search_corpus accepts only query and optional limit.".to_owned());
            }
        }
        let query = parsed
            .find("query")
            .ok()
            .flatten()
            .and_then(json_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Supply a non-empty query string for search_corpus.".to_owned())?;

        let limit = match parsed.find("limit").ok().flatten() {
            None | Some(Json::Null) => 5usize,
            Some(v) => {
                let n = v.unsigned_integer().map_err(|_| {
                    "search_corpus limit must be an integer between 1 and 10.".to_owned()
                })?;
                if !(1..=10).contains(&n) {
                    return Err("search_corpus limit must be between 1 and 10.".to_owned());
                }
                usize::try_from(n).unwrap_or(5)
            }
        };

        let result_json = self.search_json(query, limit);
        result_json
            .dump()
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .ok_or_else(|| "failed to serialise search_corpus results".to_owned())
    }

    pub fn search_json(&self, query: &str, limit: usize) -> Json {
        let features = QueryFeatures::extract(query);
        let scores = bm25(&self.documents, &features);
        let mut doc_hits: Vec<(u64, usize, Vec<usize>)> = Vec::new();

        for (doc_idx, doc) in self.documents.iter().enumerate() {
            let title_score = features.score_text(&doc.title, 6, 4, 10);
            let mut span_scores: Vec<(u64, usize)> = Vec::new();
            for (s_idx, span) in doc.spans.iter().enumerate() {
                let s_score = features.score_text(&span.quote, 3, 2, 8) + scores[doc_idx][s_idx];
                if s_score > 0 {
                    span_scores.push((s_score, s_idx));
                }
            }
            span_scores.sort_by_key(|&(sc, s_idx)| (Reverse(sc), s_idx));
            let top_span_sum: u64 = span_scores.iter().take(3).map(|&(sc, _)| sc).sum();
            let total_score = title_score + top_span_sum;
            if total_score > 0 {
                let mut preview_indices: Vec<usize> = span_scores
                    .into_iter()
                    .take(3)
                    .map(|(_, idx)| idx)
                    .collect();
                if preview_indices.is_empty() && !doc.spans.is_empty() {
                    preview_indices.push(0);
                }
                doc_hits.push((total_score, doc_idx, preview_indices));
            }
        }

        doc_hits.sort_by_key(|&(score, doc_idx, _)| (Reverse(score), doc_idx));
        let capped_limit = limit.clamp(1, 10);

        let results_json: Vec<Json> = doc_hits
            .into_iter()
            .take(capped_limit)
            .map(|(score, doc_idx, span_indices)| {
                let doc = &self.documents[doc_idx];
                let matching_spans: Vec<Json> = span_indices
                    .into_iter()
                    .map(|s_idx| {
                        let sp = &doc.spans[s_idx];
                        let preview = truncate_preview(&sp.quote, 160);
                        Json::Object(vec![
                            (b"id".to_vec(), Json::from(sp.id.as_str())),
                            (b"preview".to_vec(), Json::from(preview.as_str())),
                        ])
                    })
                    .collect();
                Json::Object(vec![
                    (b"reference_id".to_vec(), Json::from(doc.id.as_str())),
                    (b"title".to_vec(), Json::from(doc.title.as_str())),
                    (b"score".to_vec(), Json::integer(score)),
                    (b"matching_spans".to_vec(), Json::Array(matching_spans)),
                ])
            })
            .collect();

        Json::Object(vec![
            (b"query".to_vec(), Json::from(query)),
            (b"results".to_vec(), Json::Array(results_json)),
        ])
    }

    /// Executes `lookup_reference` (`{"reference_id": "S01"}`), returning `(&CorpusDocument, tagged_output)`.
    pub fn execute_lookup_tool(
        &self,
        raw_arguments: &str,
    ) -> Result<(&CorpusDocument, String), String> {
        let parsed = parse_json(raw_arguments.as_bytes()).map_err(|_| {
            "Supply a JSON object with reference_id for lookup_reference.".to_owned()
        })?;
        let fields = parsed.object().map_err(|_| {
            "Supply a JSON object with reference_id for lookup_reference.".to_owned()
        })?;
        if fields.len() != 1 || fields[0].0 != b"reference_id" {
            return Err("lookup_reference accepts only reference_id.".to_owned());
        }
        let ref_id = parsed
            .find("reference_id")
            .ok()
            .flatten()
            .and_then(json_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Supply a non-empty reference_id for lookup_reference.".to_owned())?;

        let Some(doc) = self.get(ref_id) else {
            let known: Vec<&str> = self
                .documents
                .iter()
                .take(12)
                .map(|d| d.id.as_str())
                .collect();
            return Err(format!(
                "Unknown reference_id '{ref_id}'. Available reference IDs: {}.",
                known.join(", ")
            ));
        };

        let payload = format!("{} — {}\n{}", doc.id, doc.title, tagged_source(&doc.spans));
        Ok((doc, payload))
    }
}

/// Loads `--corpus <path>` where `<path>` is either a corpus JSON file (or single document file)
/// or a directory of `.json`, `.md`, `.markdown`, `.txt`, `.text`, `.docx`, or `.pdf` files.
pub fn load_corpus_path(path: &Path) -> Result<Corpus, CliError> {
    ensure_no_symlink_components(path, "corpus path")?;
    let meta = fs::symlink_metadata(path).map_err(|source| CliError::Io {
        context: "cannot inspect corpus path".to_owned(),
        source,
    })?;
    if meta.file_type().is_symlink() {
        return Err(CliError::Validation(
            "corpus path must not be a symlink".to_owned(),
        ));
    }

    if meta.file_type().is_file() {
        let entries = load_single_corpus_file(path)?;
        return Corpus::from_raw_entries(entries);
    }

    if meta.file_type().is_dir() {
        let read_dir = fs::read_dir(path).map_err(|source| CliError::Io {
            context: "cannot read corpus directory".to_owned(),
            source,
        })?;
        let mut sorted_files = Vec::new();
        let mut remaining_input = MAX_CORPUS_INPUT;
        for dir_entry in read_dir {
            let entry = dir_entry.map_err(|source| CliError::Io {
                context: "cannot inspect corpus directory entry".to_owned(),
                source,
            })?;
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            if name_str.starts_with('.') {
                continue;
            }
            let entry_path = entry.path();
            let entry_meta = fs::symlink_metadata(&entry_path).map_err(|source| CliError::Io {
                context: format!("cannot inspect corpus entry '{name_str}'"),
                source,
            })?;
            if entry_meta.file_type().is_symlink() {
                return Err(CliError::Validation(format!(
                    "corpus directory must not contain symlink '{name_str}'"
                )));
            }
            if !entry_meta.file_type().is_file() {
                continue;
            }
            let ext = entry_path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if matches!(
                ext.as_str(),
                "json" | "md" | "markdown" | "txt" | "text" | "docx" | "pdf"
            ) {
                remaining_input =
                    remaining_input
                        .checked_sub(entry_meta.len())
                        .ok_or_else(|| {
                            CliError::Validation(
                                "corpus exceeds aggregate input byte limit".to_owned(),
                            )
                        })?;
                if sorted_files.len() >= MAX_DOCUMENTS {
                    return Err(CliError::Validation("too many corpus files".to_owned()));
                }
                sorted_files.push((name_str.to_owned(), entry_path));
            }
        }
        sorted_files.sort_by(|a, b| a.0.cmp(&b.0));
        if sorted_files.is_empty() {
            return Err(CliError::Validation(
                "corpus directory contains no supported files (.json, .md, .markdown, .txt, .docx, .pdf)"
                    .to_owned(),
            ));
        }

        let mut all_entries = Vec::new();
        let mut remaining_text = JsonLimits::default().bytes;
        for (_, file_path) in sorted_files {
            for entry in load_single_corpus_file(&file_path)? {
                remaining_text = remaining_text
                    .checked_sub(entry.text.len())
                    .and_then(|n| n.checked_sub(entry.title.len()))
                    .ok_or_else(|| {
                        CliError::Validation(
                            "corpus exceeds aggregate normalised byte limit".to_owned(),
                        )
                    })?;
                if all_entries.len() >= MAX_DOCUMENTS {
                    return Err(CliError::Validation("too many corpus documents".to_owned()));
                }
                all_entries.push(entry);
            }
        }
        return Corpus::from_raw_entries(all_entries);
    }

    Err(CliError::Validation(
        "corpus path must be a regular file or directory".to_owned(),
    ))
}

fn load_single_corpus_file(path: &Path) -> Result<Vec<RawCorpusEntry>, CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "md" | "markdown" | "txt" | "text" | "docx" | "pdf" => {
            let (_, _, canonical_text) = extract_document_text(path)?;
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Reference");
            Ok(vec![RawCorpusEntry {
                explicit_id: None,
                title: stem.to_owned(),
                text: canonical_text,
            }])
        }
        _ => {
            let doc = read_json_file(path)?;
            parse_corpus_json_entries(&doc)
        }
    }
}

fn parse_corpus_json_entries(doc: &Json) -> Result<Vec<RawCorpusEntry>, CliError> {
    let items: &[Json] = match doc.kind() {
        Kind::Array => doc
            .array()
            .map_err(|_| CliError::Validation("corpus JSON array could not be read".to_owned()))?,
        Kind::Object => {
            if let Some(arr_val) = doc.find("documents").ok().flatten() {
                arr_val.array().map_err(|_| {
                    CliError::Validation(
                        "corpus JSON field 'documents' must be an array".to_owned(),
                    )
                })?
            } else if doc.find("title").ok().flatten().is_some()
                && doc.find("text").ok().flatten().is_some()
            {
                return Ok(vec![parse_single_corpus_obj(doc)?]);
            } else {
                return Err(CliError::Validation(
                    "corpus JSON must be an array of {id, title, text} objects or {\"documents\": [...]}"
                        .to_owned(),
                ));
            }
        }
        _ => {
            return Err(CliError::Validation(
                "corpus JSON must be an array or object".to_owned(),
            ));
        }
    };

    if items.is_empty() {
        return Err(CliError::Validation(
            "corpus JSON documents array must not be empty".to_owned(),
        ));
    }
    let mut entries = Vec::with_capacity(items.len());
    for item in items {
        entries.push(parse_single_corpus_obj(item)?);
    }
    Ok(entries)
}

fn parse_single_corpus_obj(item: &Json) -> Result<RawCorpusEntry, CliError> {
    let fields = item.object().map_err(|_| {
        CliError::Validation(
            "each corpus JSON document must be an object with title and text".to_owned(),
        )
    })?;
    for (raw_k, _) in fields {
        let key = std::str::from_utf8(raw_k).unwrap_or("");
        if !matches!(key, "id" | "title" | "text" | "source_sha256" | "spans") {
            return Err(CliError::Validation(format!(
                "unknown field '{key}' in corpus document object (expected id, title, text)"
            )));
        }
    }
    let explicit_id = match item.find("id").ok().flatten() {
        None | Some(Json::Null) => None,
        Some(v) => {
            let s = json_str(v).ok_or_else(|| {
                CliError::Validation("corpus document 'id' must be a string".to_owned())
            })?;
            Some(s.trim().to_owned())
        }
    };
    let title = item
        .find("title")
        .ok()
        .flatten()
        .and_then(json_str)
        .ok_or_else(|| CliError::Validation("corpus document missing string 'title'".to_owned()))?
        .to_owned();
    let text = item
        .find("text")
        .ok()
        .flatten()
        .and_then(json_str)
        .ok_or_else(|| CliError::Validation("corpus document missing string 'text'".to_owned()))?
        .to_owned();

    if let Some(expected_sha) = item.find("source_sha256").ok().flatten().and_then(json_str)
        && sha256_hex(text.as_bytes()) != expected_sha
    {
        return Err(CliError::Validation(
            "corpus document source_sha256 does not match text".to_owned(),
        ));
    }

    Ok(RawCorpusEntry {
        explicit_id,
        title,
        text,
    })
}

fn serialize_corpus_json(documents: &[CorpusDocument], schema: u64) -> Json {
    let docs_json: Vec<Json> = documents
        .iter()
        .map(|doc| {
            let spans_json: Vec<Json> = doc
                .spans
                .iter()
                .map(|s| {
                    let mut fields = vec![
                        (b"id".to_vec(), Json::from(s.id.as_str())),
                        (b"clause_id".to_vec(), Json::from(s.clause_id.as_str())),
                        (b"label".to_vec(), Json::from(s.label.as_str())),
                        (b"byte_start".to_vec(), Json::integer(s.byte_start as u64)),
                        (b"byte_end".to_vec(), Json::integer(s.byte_end as u64)),
                        (b"char_start".to_vec(), Json::integer(s.char_start as u64)),
                        (b"char_end".to_vec(), Json::integer(s.char_end as u64)),
                        (b"span_sha256".to_vec(), Json::from(s.span_sha256.as_str())),
                        (
                            b"source_sha256".to_vec(),
                            Json::from(s.source_sha256.as_str()),
                        ),
                    ];
                    if schema == 1 {
                        fields.push((b"quote".to_vec(), Json::from(s.quote.as_str())));
                    }
                    Json::Object(fields)
                })
                .collect();
            Json::Object(vec![
                (b"id".to_vec(), Json::from(doc.id.as_str())),
                (b"title".to_vec(), Json::from(doc.title.as_str())),
                (b"text".to_vec(), Json::from(doc.text.as_str())),
                (
                    b"source_sha256".to_vec(),
                    Json::from(doc.source_sha256.as_str()),
                ),
                (b"spans".to_vec(), Json::Array(spans_json)),
            ])
        })
        .collect();

    Json::Object(vec![
        (b"schema".to_vec(), Json::integer(schema)),
        (b"documents".to_vec(), Json::Array(docs_json)),
    ])
}

struct QueryFeatures {
    norm_phrase: String,
    words: Vec<String>,
    cjk_grams: Vec<String>,
}

impl QueryFeatures {
    fn extract(raw_query: &str) -> Self {
        let folded = super::locators::normalise(raw_query).to_ascii_lowercase();
        let norm_phrase = folded.trim().to_owned();
        let words = extract_lexical_words(&folded);
        let cjk_grams = extract_cjk_ngrams(&folded);
        Self {
            norm_phrase,
            words,
            cjk_grams,
        }
    }

    fn score_text(
        &self,
        raw_target: &str,
        word_weight: u64,
        cjk_weight: u64,
        phrase_bonus: u64,
    ) -> u64 {
        let folded = super::locators::normalise(raw_target).to_ascii_lowercase();
        let mut score = 0u64;
        if self.norm_phrase.chars().count() >= 2 && folded.contains(&self.norm_phrase) {
            score += phrase_bonus;
        }
        if !self.words.is_empty() {
            let target_words: BTreeSet<String> =
                extract_lexical_words(&folded).into_iter().collect();
            for w in &self.words {
                if target_words.contains(w) {
                    score += word_weight;
                }
            }
        }
        if !self.cjk_grams.is_empty() {
            for gram in &self.cjk_grams {
                if folded.contains(gram) {
                    score += cjk_weight;
                }
            }
        }
        score
    }
}

fn extract_lexical_words(lower: &str) -> Vec<String> {
    let bytes = lower.as_bytes();
    let mut set = BTreeSet::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let tok = &lower[start..i];
        let all_digits = tok.bytes().all(|b| b.is_ascii_digit());
        if tok.len() >= 2 || all_digits {
            set.insert(tok.to_owned());
        }
    }
    set.into_iter().collect()
}

fn is_cjk_index_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3040}'..='\u{309f}'
            | '\u{30a0}'..='\u{30ff}'
            | '\u{3400}'..='\u{9fff}'
            | '\u{f900}'..='\u{faff}'
            | '\u{20000}'..='\u{2fa1f}'
    )
}

// Retain only query term frequencies. Memory use is independent of the number of
// distinct identifiers in untrusted sources. Quantise scores before deterministic ties.
fn bm25(docs: &[CorpusDocument], q: &QueryFeatures) -> Vec<Vec<u64>> {
    let query: HashMap<&str, usize> = q
        .words
        .iter()
        .chain(&q.cjk_grams)
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut df = vec![0usize; query.len()];
    let mut total = 0usize;
    let mut n = 0usize;
    let stats: Vec<Vec<_>> = docs
        .iter()
        .map(|d| {
            d.spans
                .iter()
                .map(|sp| {
                    let text = super::locators::normalise(&format!("{} {}", sp.label, sp.quote))
                        .to_ascii_lowercase();
                    let mut freq = std::collections::BTreeMap::<usize, usize>::new();
                    let mut len = 0;
                    let mut push = |term: &str| {
                        len += 1;
                        if let Some(&idx) = query.get(term) {
                            *freq.entry(idx).or_default() += 1
                        }
                    };
                    for word in text
                        .split(|ch: char| !ch.is_ascii_alphanumeric())
                        .filter(|w| !w.is_empty())
                    {
                        push(word)
                    }
                    for run in text
                        .split(|ch| !is_cjk_index_char(ch))
                        .filter(|r| !r.is_empty())
                    {
                        let chars: Vec<_> = run.chars().collect();
                        for k in [2, 3] {
                            for gram in chars.windows(k) {
                                push(&gram.iter().collect::<String>());
                            }
                        }
                    }
                    for idx in freq.keys() {
                        df[*idx] += 1
                    }
                    total += len;
                    n += 1;
                    (len, freq)
                })
                .collect()
        })
        .collect();
    let mean = total.max(1) as f64 / n.max(1) as f64;
    stats
        .into_iter()
        .map(|doc| {
            doc.into_iter()
                .map(|(len, freq)| {
                    let norm = 1.2 * (0.25 + 0.75 * len as f64 / mean);
                    freq.into_iter()
                        .map(|(i, tf)| {
                            let idf =
                                (1.0 + (n as f64 - df[i] as f64 + 0.5) / (df[i] as f64 + 0.5)).ln();
                            (1000.0 * idf * 2.2 * (tf as f64) / (tf as f64 + norm)).round() as u64
                        })
                        .sum()
                })
                .collect()
        })
        .collect()
}

fn extract_cjk_ngrams(text: &str) -> Vec<String> {
    let mut set = BTreeSet::new();
    let mut run: Vec<char> = Vec::new();
    let flush_run = |chars: &[char], out: &mut BTreeSet<String>| {
        if chars.len() == 1 {
            out.insert(chars[0].to_string());
        } else if chars.len() >= 2 {
            for win in chars.windows(3) {
                out.insert(win.iter().collect());
            }
            for win in chars.windows(2) {
                let mut s = String::with_capacity(win[0].len_utf8() + win[1].len_utf8());
                s.push(win[0]);
                s.push(win[1]);
                out.insert(s);
            }
        }
    };

    for ch in text.chars() {
        if is_cjk_index_char(ch) {
            run.push(ch);
        } else if !run.is_empty() {
            flush_run(&run, &mut set);
            run.clear();
        }
    }
    if !run.is_empty() {
        flush_run(&run, &mut set);
    }
    set.into_iter().collect()
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let mut out = String::new();
    for ch in text.chars().take(max_chars) {
        out.push(ch);
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_corpus_doc_ids_and_prevents_clause_prefix_collision() {
        assert!(is_valid_corpus_doc_id("S01"));
        assert!(is_valid_corpus_doc_id("GDPR"));
        assert!(is_valid_corpus_doc_id("CCPA"));
        assert!(is_valid_corpus_doc_id("CIS01"));
        assert!(!is_valid_corpus_doc_id("C01"));
        assert!(!is_valid_corpus_doc_id("C1"));
        assert!(!is_valid_corpus_doc_id("C"));
        assert!(!is_valid_corpus_doc_id("s01"));
        assert!(!is_valid_corpus_doc_id("1S"));
        assert!(!is_valid_corpus_doc_id("TOO_LONG_WITH_UNDERSCORE"));
    }

    #[test]
    fn builds_corpus_segments_spans_and_searches_english_and_japanese() {
        let doc1 = CorpusDocument::build(
            "S01".to_owned(),
            "個人情報保護方針".to_owned(),
            "委託先は個人データの漏えい発生から72時間以内に委託元へ書面で報告しなければならない。再委託には事前の書面許諾を要する。"
                .to_owned(),
        )
        .unwrap();
        assert_eq!(doc1.spans.len(), 2);
        assert_eq!(doc1.spans[0].id, "S01.P1");
        assert_eq!(doc1.spans[1].id, "S01.P2");

        let doc2 = CorpusDocument::build(
            "GDPR28".to_owned(),
            "GDPR Article 28 Processor Obligations".to_owned(),
            "The processor shall not engage another sub-processor without prior written authorisation. Personal data breaches must be notified without undue delay."
                .to_owned(),
        )
        .unwrap();

        let corpus = Corpus::from_documents(vec![doc1, doc2]).unwrap();

        // Japanese CJK 2-gram search
        let ja_res = corpus
            .execute_search_tool(r#"{"query":"漏えい 72時間","limit":3}"#)
            .unwrap();
        let ja_json = parse_json(ja_res.as_bytes()).unwrap();
        let ja_hits = ja_json.find("results").unwrap().unwrap().array().unwrap();
        assert_eq!(
            ja_hits[0]
                .find("reference_id")
                .unwrap()
                .unwrap()
                .string()
                .unwrap(),
            b"S01"
        );

        // English lexical search
        let en_res = corpus
            .execute_search_tool(r#"{"query":"sub-processor written authorisation"}"#)
            .unwrap();
        let en_json = parse_json(en_res.as_bytes()).unwrap();
        let en_hits = en_json.find("results").unwrap().unwrap().array().unwrap();
        assert_eq!(
            en_hits[0]
                .find("reference_id")
                .unwrap()
                .unwrap()
                .string()
                .unwrap(),
            b"GDPR28"
        );

        // Exact lookup_reference output
        let (looked_doc, payload) = corpus
            .execute_lookup_tool(r#"{"reference_id":"S01"}"#)
            .unwrap();
        assert_eq!(looked_doc.id, "S01");
        assert!(payload.contains("[S01.P1]"));
        assert!(payload.contains("[S01.P2]"));
    }

    #[test]
    fn multilingual_span_offsets_include_gaps_at_scale() {
        let block = "  é.　日本！  ";
        for n in [512, 1024] {
            let text = block.repeat(n);
            let document =
                CorpusDocument::build("S01".into(), "Terms".into(), text.clone()).unwrap();
            let clause =
                crate::review::ledger::clause_evidence("1", "Terms", &text, false).unwrap();
            for spans in [&document.spans, &clause.spans] {
                assert_eq!(spans.len(), 2 * n);
                for (i, pair) in spans.as_chunks::<2>().0.iter().enumerate() {
                    let c = i * block.chars().count();
                    let b = i * block.len();
                    assert_eq!((pair[0].char_start, pair[0].char_end), (c + 2, c + 4));
                    assert_eq!((pair[1].char_start, pair[1].char_end), (c + 5, c + 8));
                    assert_eq!((pair[1].byte_start, pair[1].byte_end), (b + 8, b + 17));
                }
            }
        }
    }

    #[test]
    fn corpus_limits_apply_across_documents() {
        let mut budget = CorpusBudget {
            text: 24,
            labels: 20,
            spans: 3,
        };
        assert!(
            CorpusDocument::build_bounded(
                "S01".into(),
                "A".into(),
                "One. Two.".into(),
                &mut budget
            )
            .is_ok()
        );
        assert!(
            CorpusDocument::build_bounded(
                "S02".into(),
                "B".into(),
                "One. Two.".into(),
                &mut budget
            )
            .is_err()
        );
        assert!(budget.charge("B", "excessive text length", 1).is_err());
    }
}
