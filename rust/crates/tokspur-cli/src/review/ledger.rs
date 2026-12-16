//! Evidence-ledger segmentation, span verification, prose validation, and grounding guards.

mod claims;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use tokspur_json::{Json, Kind, parse_json};
use tokspur_text::sha256::{Sha256, hex};

use crate::review::rubric::{Rubric, RubricGuards, check_forbidden_phrases};

/// Required output language for a clause's findings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClauseLanguage {
    Japanese,
    English,
}

/// Review-wide language policy selected at session start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewLanguage {
    /// Every clause is written in Japanese (`japanese_only = true`).
    Japanese,
    /// Odd-numbered clauses are written in English and even-numbered clauses in Japanese.
    Bilingual,
    /// Every clause is written in English.
    English,
}

impl ReviewLanguage {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "japanese" | "ja" => Some(Self::Japanese),
            "bilingual" | "alternating" => Some(Self::Bilingual),
            "english" | "en" => Some(Self::English),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Japanese => "japanese",
            Self::Bilingual => "bilingual",
            Self::English => "english",
        }
    }

    pub const fn japanese_labels(self) -> bool {
        matches!(self, Self::Japanese)
    }

    pub fn for_clause(self, clause_num: u32) -> ClauseLanguage {
        match self {
            Self::Japanese => ClauseLanguage::Japanese,
            Self::English => ClauseLanguage::English,
            Self::Bilingual => {
                if clause_num.is_multiple_of(2) {
                    ClauseLanguage::Japanese
                } else {
                    ClauseLanguage::English
                }
            }
        }
    }
}

/// One retrieved, verbatim sentence span within a clause or reference document.
#[derive(Clone, PartialEq, Eq)]
pub struct EvidenceSpan {
    pub id: String,
    pub clause_id: String,
    pub label: String,
    pub quote: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
    pub span_sha256: String,
    pub source_sha256: String,
}

impl fmt::Debug for EvidenceSpan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EvidenceSpan")
            .field("id", &self.id)
            .field("clause_id", &self.clause_id)
            .field("byte_start", &self.byte_start)
            .field("byte_end", &self.byte_end)
            .finish()
    }
}

/// One retrieved corpus reference document attached to a clause's active lookup registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetrievedSource {
    pub source_id: String,
    pub title: String,
    pub text: String,
    pub text_sha256: String,
}

/// Canonical evidence registry for a single retrieved clause revision (and any retrieved corpus documents).
#[derive(Clone, PartialEq, Eq)]
pub struct ClauseRegistry {
    pub clause_id: String,
    pub title: String,
    pub clause_text: String,
    pub clause_sha256: String,
    pub spans: Vec<EvidenceSpan>,
    pub extra_sources: Vec<RetrievedSource>,
    // Derived only from the ordered data. The checkpoint never supplies indices.
    source_indices: HashMap<String, usize>,
    span_ids: HashSet<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SpanTier {
    Primary,
    RelatedContract,
    External,
}

impl ClauseRegistry {
    // Only registry spans are accepted here. Clause ids are positive decimals.
    // Corpus sources use a separate, letter-prefixed identifier space.
    pub(super) fn tier(&self, span: &EvidenceSpan) -> SpanTier {
        if span.clause_id == self.clause_id {
            SpanTier::Primary
        } else if parse_positive_clause_number(&span.clause_id).is_some() {
            SpanTier::RelatedContract
        } else {
            SpanTier::External
        }
    }

    pub(super) fn from_parts(
        clause_id: String,
        title: String,
        clause_text: String,
        clause_sha256: String,
        spans: Vec<EvidenceSpan>,
        extra_sources: Vec<RetrievedSource>,
    ) -> Self {
        let source_indices = extra_sources
            .iter()
            .enumerate()
            .map(|(i, source)| (source.source_id.clone(), i))
            .collect();
        let span_ids = spans.iter().map(|s| s.id.clone()).collect();
        Self {
            clause_id,
            title,
            clause_text,
            clause_sha256,
            spans,
            extra_sources,
            source_indices,
            span_ids,
        }
    }

    pub(super) fn has_reference(&self, id: &str) -> bool {
        self.source_indices.contains_key(id)
    }

    /// Preserve retrieval order while indexing each new ID just once.
    pub fn merge_reference_spans(&mut self, source: RetrievedSource, spans: &[EvidenceSpan]) {
        if let Some(&index) = self.source_indices.get(&source.source_id) {
            self.extra_sources[index] = source;
        } else {
            self.source_indices
                .insert(source.source_id.clone(), self.extra_sources.len());
            self.extra_sources.push(source);
        }
        for span in spans {
            if self.span_ids.insert(span.id.clone()) {
                self.spans.push(span.clone());
            }
        }
    }
}

impl fmt::Debug for ClauseRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClauseRegistry")
            .field("clause_id", &self.clause_id)
            .field("clause_sha256", &self.clause_sha256)
            .field("spans", &self.spans.len())
            .field("extra_sources", &self.extra_sources.len())
            .finish()
    }
}

/// One validated compact finding.
#[derive(Clone, PartialEq, Eq)]
pub struct ValidatedFinding {
    pub issue: String,
    pub replacement: String,
    pub evidence_ids: Vec<String>,
}

/// One rendered citation resolved against the active clause registry.
#[derive(Clone, PartialEq, Eq)]
pub struct RenderedCitation {
    pub id: String,
    pub source_id: String,
    pub source_sha256: String,
    pub label: String,
    pub quote: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub span_sha256: String,
}

/// Validated and rendered ledger note ready for persistence.
#[derive(Clone, PartialEq, Eq)]
pub struct RenderedLedgerNote {
    pub clause_id: String,
    pub clause_sha256: String,
    pub risk: String,
    pub findings: Vec<ValidatedFinding>,
    pub citations: Vec<RenderedCitation>,
    pub body: String,
}

impl fmt::Debug for RenderedLedgerNote {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RenderedLedgerNote")
            .field("clause_id", &self.clause_id)
            .field("risk", &self.risk)
            .field("findings", &self.findings.len())
            .field("citations", &self.citations.len())
            .finish()
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

pub fn parse_positive_clause_number(clause_id: &str) -> Option<u32> {
    let bytes = clause_id.as_bytes();
    if bytes.is_empty() || !matches!(bytes[0], b'1'..=b'9') {
        return None;
    }
    if !bytes[1..].iter().all(u8::is_ascii_digit) {
        return None;
    }
    clause_id.parse::<u32>().ok()
}

/// Splits `text` into sentence spans while recording exact byte and scalar offsets in `text`.
pub fn clause_evidence(
    clause_id: &str,
    title: &str,
    text: &str,
    japanese_labels: bool,
) -> Result<ClauseRegistry, String> {
    let Some(clause_num) = parse_positive_clause_number(clause_id) else {
        return Err("invalid clause evidence".to_owned());
    };
    if title.trim().is_empty() || text.trim().is_empty() {
        return Err("invalid clause evidence".to_owned());
    }

    let label = if japanese_labels {
        format!("第{clause_id}条 — {title}")
    } else {
        format!("Clause {clause_id} — {title}")
    };

    let raw_ranges = sentence_ranges(text, MAX_SPANS)?;
    if raw_ranges.len().saturating_mul(label.len()) > tokspur_json::JsonLimits::default().bytes {
        return Err("clause labels exceed evidence size limit".to_owned());
    }
    if raw_ranges.is_empty() {
        return Err("invalid clause evidence".to_owned());
    }

    let clause_sha256 = sha256_hex(text.as_bytes());
    let mut spans = Vec::with_capacity(raw_ranges.len());
    for (
        idx,
        SentenceRange {
            byte_start,
            byte_end,
            char_start,
            char_end,
        },
    ) in raw_ranges.into_iter().enumerate()
    {
        let Some(slice) = text.get(byte_start..byte_end) else {
            return Err("sentence span fell outside clause text".to_owned());
        };
        let span_num = idx + 1;
        spans.push(EvidenceSpan {
            id: format!("C{clause_num:02}.S{span_num}"),
            clause_id: clause_id.to_owned(),
            label: label.clone(),
            quote: slice.to_owned(),
            byte_start,
            byte_end,
            char_start,
            char_end,
            span_sha256: sha256_hex(slice.as_bytes()),
            source_sha256: clause_sha256.clone(),
        });
    }

    let registry = ClauseRegistry::from_parts(
        clause_id.to_owned(),
        title.to_owned(),
        text.to_owned(),
        clause_sha256,
        spans,
        Vec::new(),
    );
    verify_registry_against_clause(&registry, text)?;
    Ok(registry)
}

pub(super) const MAX_SPANS: usize = 16_384;

pub(super) struct SentenceRange {
    pub byte_start: usize,
    pub byte_end: usize,
    pub char_start: usize,
    pub char_end: usize,
}

/// Byte and Unicode scalar positions advance together, including whitespace in
/// gaps. Delimiters inside English abbreviations do not end a sentence.
pub(super) fn sentence_ranges(text: &str, limit: usize) -> Result<Vec<SentenceRange>, String> {
    let mut ranges = Vec::new();
    let mut chars = text.char_indices().enumerate().peekable();
    let mut start = None;
    let mut end = (0, 0);
    while let Some((scalar, (byte, ch))) = chars.next() {
        if ch.is_whitespace() {
            continue;
        }
        start.get_or_insert((byte, scalar));
        end = (byte + ch.len_utf8(), scalar + 1);
        let stop = matches!(ch, '。' | '！' | '？')
            || matches!(ch, '.' | '!' | '?')
                && chars
                    .peek()
                    .is_none_or(|(_, (_, next))| next.is_whitespace());
        if stop && let Some((byte_start, char_start)) = start.take() {
            if ranges.len() >= limit {
                return Err("too many evidence spans".to_owned());
            }
            ranges.push(SentenceRange {
                byte_start,
                byte_end: end.0,
                char_start,
                char_end: end.1,
            });
        }
    }
    if let Some((byte_start, char_start)) = start {
        if ranges.len() >= limit {
            return Err("too many evidence spans".to_owned());
        }
        ranges.push(SentenceRange {
            byte_start,
            byte_end: end.0,
            char_start,
            char_end: end.1,
        });
    }
    Ok(ranges)
}

/// Verifies that `registry` and every contract or retrieved corpus span in it match their
/// respective source text byte for byte.
pub fn verify_registry_against_clause(
    registry: &ClauseRegistry,
    current_clause_text: &str,
) -> Result<(), String> {
    if registry.spans.is_empty() {
        return Err("clause evidence registry is empty".to_owned());
    }
    let actual_clause_sha = sha256_hex(current_clause_text.as_bytes());
    if registry.clause_sha256 != actual_clause_sha || registry.clause_text != current_clause_text {
        return Err("clause text changed since evidence was retrieved".to_owned());
    }
    let mut extra_map: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    for src in &registry.extra_sources {
        if src.source_id == registry.clause_id {
            return Err("extra reference source collides with contract clause ID".to_owned());
        }
        if sha256_hex(src.text.as_bytes()) != src.text_sha256 {
            return Err("retrieved reference text changed since lookup".to_owned());
        }
        if extra_map
            .insert(
                src.source_id.as_str(),
                (src.text.as_str(), src.text_sha256.as_str()),
            )
            .is_some()
        {
            return Err("duplicate retrieved reference source in registry".to_owned());
        }
    }

    let mut seen_ids = BTreeSet::new();
    let mut has_clause_span = false;
    for span in &registry.spans {
        if !seen_ids.insert(span.id.as_str()) {
            return Err("duplicate evidence ID in registry".to_owned());
        }
        let (target_text, expected_source_sha) = if span.clause_id == registry.clause_id {
            has_clause_span = true;
            (current_clause_text, actual_clause_sha.as_str())
        } else if let Some(&(ref_text, ref_sha)) = extra_map.get(span.clause_id.as_str()) {
            (ref_text, ref_sha)
        } else {
            return Err(
                "evidence span belongs to another clause or unretrieved reference".to_owned(),
            );
        };
        if !span.source_sha256.is_empty() && span.source_sha256 != expected_source_sha {
            return Err("evidence span source digest mismatch".to_owned());
        }
        if span.byte_start >= span.byte_end || span.byte_end > target_text.len() {
            return Err("evidence span byte offsets are out of bounds".to_owned());
        }
        let Some(slice) = target_text.get(span.byte_start..span.byte_end) else {
            return Err("evidence span does not fall on UTF-8 boundaries".to_owned());
        };
        if slice != span.quote {
            return Err("evidence span quote differs from source text".to_owned());
        }
        if sha256_hex(slice.as_bytes()) != span.span_sha256 {
            return Err("evidence span digest differs from source text".to_owned());
        }
    }
    if !has_clause_span {
        return Err("clause evidence registry contains no contract clause spans".to_owned());
    }
    Ok(())
}

/// Formats `[ID] sentence` lines for client-injected lookup output.
pub fn tagged_source(spans: &[EvidenceSpan]) -> String {
    let mut lines = Vec::with_capacity(spans.len());
    for span in spans {
        lines.push(format!("[{}] {}", span.id, span.quote));
    }
    lines.join("\n")
}

/// Formats the client-loaded tool payload with its explicit per-clause language instruction.
pub fn ledger_lookup_result(
    clause_id: &str,
    spans: &[EvidenceSpan],
    clause_lang: ClauseLanguage,
    guard_prose: bool,
) -> String {
    let instruction = match clause_lang {
        ClauseLanguage::Japanese => {
            if guard_prose {
                format!(
                    "{clause_id}番の全ての issue と replacement を日本語で記述してください。一般の英単語を混ぜず、必要な技術略語のみ大文字のまま使用してください。"
                )
            } else {
                format!("{clause_id}番の全ての issue と replacement を日本語で記述してください。")
            }
        }
        ClauseLanguage::English => {
            format!("Write every issue and replacement for clause {clause_id} in English.")
        }
    };
    let mut tagged = String::new();
    let mut last = None;
    for span in spans {
        if last != Some(&span.clause_id) && span.clause_id != clause_id {
            tagged.push_str(&format!("\nRelated contract evidence — {}\n", span.label));
        }
        last = Some(&span.clause_id);
        tagged.push_str(&format!("[{}] {}\n", span.id, span.quote));
    }
    format!("{tagged}\n{instruction}")
}

/// Resolves canonical IDs against `spans`, rejecting empty lists (unless `allow_empty`),
/// duplicates, and any ID absent from `spans`.
pub fn resolve_spans<'a>(
    ids: &[String],
    spans: &'a [EvidenceSpan],
    allow_empty: bool,
) -> Result<Vec<&'a EvidenceSpan>, String> {
    if !allow_empty && ids.is_empty() {
        return Err("evidence_ids must contain canonical identifiers".to_owned());
    }
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.is_empty() {
            return Err("evidence_ids must contain canonical identifiers".to_owned());
        }
        if !seen.insert(id.as_str()) {
            return Err("duplicate evidence ID".to_owned());
        }
    }
    let mut resolved = Vec::with_capacity(ids.len());
    for id in ids {
        let Some(found) = spans.iter().find(|span| &span.id == id) else {
            return Err(format!(
                "citation '{id}' refers to evidence not returned by the lookup; cite only returned clause IDs or call lookup_reference first"
            ));
        };
        resolved.push(found);
    }
    Ok(resolved)
}

pub fn render_citations(
    ids: &[String],
    spans: &[EvidenceSpan],
    allow_empty: bool,
) -> Result<Vec<RenderedCitation>, String> {
    let resolved = resolve_spans(ids, spans, allow_empty)?;
    Ok(resolved
        .into_iter()
        .map(|item| RenderedCitation {
            id: item.id.clone(),
            source_id: item.clause_id.clone(),
            source_sha256: item.source_sha256.clone(),
            label: item.label.clone(),
            quote: item.quote.clone(),
            byte_start: item.byte_start,
            byte_end: item.byte_end,
            span_sha256: item.span_sha256.clone(),
        })
        .collect())
}

/// Validates a `save_note` JSON argument string against `registry` and renders the note.
pub fn render_note(
    raw_arguments: &str,
    expected_clause_id: &str,
    registry: &ClauseRegistry,
    current_clause_text: &str,
    review_lang: ReviewLanguage,
    guard_prose: bool,
) -> Result<RenderedLedgerNote, String> {
    let policy = Rubric {
        guards: if guard_prose {
            RubricGuards::default()
        } else {
            RubricGuards::all_disabled()
        },
        ..Rubric::default()
    };
    render_note_with_rubric(
        raw_arguments,
        expected_clause_id,
        registry,
        current_clause_text,
        review_lang,
        Some(&policy),
    )
}

/// Validates a `save_note` JSON argument string against `registry` and an optional `Rubric` policy.
pub fn render_note_with_rubric(
    raw_arguments: &str,
    expected_clause_id: &str,
    registry: &ClauseRegistry,
    current_clause_text: &str,
    review_lang: ReviewLanguage,
    rubric: Option<&Rubric>,
) -> Result<RenderedLedgerNote, String> {
    let parsed = parse_json(raw_arguments.as_bytes())
        .map_err(|_| "use the save_note argument schema".to_owned())?;
    render_ledger_json(
        &parsed,
        expected_clause_id,
        registry,
        current_clause_text,
        review_lang,
        rubric,
        None,
    )
}

/// Use the same checks for a fresh tool call and a stored finding on resume.
pub(super) fn render_ledger_json(
    parsed: &Json,
    expected_clause_id: &str,
    registry: &ClauseRegistry,
    current_clause_text: &str,
    review_lang: ReviewLanguage,
    rubric: Option<&Rubric>,
    mut reopen_consent: Option<&mut bool>,
) -> Result<RenderedLedgerNote, String> {
    let default_rubric = Rubric::default();
    let active_rubric = rubric.unwrap_or(&default_rubric);

    if registry.clause_id != expected_clause_id {
        return Err("look up the current clause before saving it".to_owned());
    }
    verify_registry_against_clause(registry, current_clause_text)?;
    let Some(clause_num) = parse_positive_clause_number(expected_clause_id) else {
        return Err("invalid clause evidence".to_owned());
    };

    let fields = parsed
        .object()
        .map_err(|_| "use the save_note argument schema".to_owned())?;
    if !exact_keys(fields, &["clause_id", "risk", "findings"]) {
        return Err("use the save_note argument schema".to_owned());
    }

    let arg_clause_id = required_str_field(parsed, "clause_id")?;
    if arg_clause_id != expected_clause_id {
        return Err("look up the current clause before saving it".to_owned());
    }
    let risk = required_str_field(parsed, "risk")?;
    if !matches!(risk, "low" | "medium" | "high") {
        return Err("invalid risk".to_owned());
    }
    let findings_json = parsed
        .find("findings")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
        .ok_or_else(|| "supply up to six compact findings".to_owned())?;
    if findings_json.len() > 6 || (findings_json.is_empty() && risk != "low") {
        return Err("supply up to six compact findings".to_owned());
    }

    let clause_lang = review_lang.for_clause(clause_num);
    let mut validated_findings = Vec::with_capacity(findings_json.len());
    let mut ordered_used_ids: Vec<String> = Vec::new();

    for item_json in findings_json {
        let item_obj = item_json
            .object()
            .map_err(|_| "use the finding argument schema".to_owned())?;
        if !exact_keys(item_obj, &["issue", "replacement", "evidence_ids"]) {
            return Err("use the finding argument schema".to_owned());
        }
        let issue_raw = required_str_field(item_json, "issue")?;
        let replacement_raw = required_str_field(item_json, "replacement")?;
        let ids_array = item_json
            .find("evidence_ids")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
            .ok_or_else(|| "evidence_ids must contain canonical identifiers".to_owned())?;
        let mut evidence_ids = Vec::with_capacity(ids_array.len());
        for id_val in ids_array {
            if id_val.kind() != Kind::String {
                return Err("evidence_ids must contain canonical identifiers".to_owned());
            }
            let s = json_str(id_val)
                .ok_or_else(|| "evidence_ids must contain canonical identifiers".to_owned())?;
            evidence_ids.push(s.to_owned());
        }

        // Resolve cited spans first so verbatim source quotations can be checked against cited text.
        let cited_spans = resolve_spans(&evidence_ids, &registry.spans, false)?;
        let cited_quotes: Vec<&str> = cited_spans.iter().map(|s| s.quote.as_str()).collect();

        for (key, text) in [("issue", issue_raw), ("replacement", replacement_raw)] {
            let trimmed_chars = text.trim().chars().count();
            if !(1..=400).contains(&trimmed_chars) {
                return Err(format!("finding {key} must contain 1–400 characters"));
            }
            if reopen_consent.is_none() {
                check_residual_control_markers(
                    &format!("finding {key}"),
                    text,
                    current_clause_text,
                    &cited_quotes,
                )?;
            }
            let sources: Vec<_> = cited_spans
                .iter()
                .flat_map(|sp| [sp.label.as_str(), sp.quote.as_str()])
                .collect();
            let prose = strip_verbatim_cited_quotations(text, &cited_quotes);
            if has_inline_reference(&super::locators::authorised(&prose, &sources), &[]) {
                return Err("put all citations in evidence_ids".to_owned());
            }
            let language_ok = match clause_lang {
                ClauseLanguage::Japanese => contains_kana(text),
                ClauseLanguage::English => count_ascii_latin(text) > count_japanese_chars(text),
            };
            if !language_ok {
                let lang_name = match clause_lang {
                    ClauseLanguage::Japanese => "Japanese",
                    ClauseLanguage::English => "English",
                };
                return Err(format!(
                    "write every issue and replacement for clause {expected_clause_id} in {lang_name}"
                ));
            }
            if active_rubric.guards.guard_prose
                && clause_lang == ClauseLanguage::Japanese
                && !stray_latin_words_with_allowlist(
                    text,
                    &cited_quotes,
                    &active_rubric.allowed_acronyms,
                )
                .is_empty()
            {
                return Err(
                    "issue と replacement は普通の英単語を混ぜず、日本語の文章で記述してください。"
                        .to_owned(),
                );
            }
            check_forbidden_phrases(
                &format!("finding {key}"),
                text,
                &active_rubric.guards.forbid_phrases,
            )?;
        }

        // Attached contract terms can establish rights and limits. External
        // policy and statute evidence stays on the reference side.
        let (contract, references): (Vec<_>, Vec<_>) = cited_spans
            .iter()
            .copied()
            .partition(|span| registry.tier(span) != SpanTier::External);
        if contract.is_empty() {
            return Err(
                "cite the current contract clause for each finding, alongside any policy evidence"
                    .to_owned(),
            );
        }
        claims::check(
            issue_raw,
            &contract,
            &references,
            &active_rubric.guards,
            reopen_consent.as_deref_mut(),
        )?;

        for id in &evidence_ids {
            if !ordered_used_ids.iter().any(|existing| existing == id) {
                ordered_used_ids.push(id.clone());
            }
        }

        validated_findings.push(ValidatedFinding {
            issue: issue_raw.to_owned(),
            replacement: replacement_raw.to_owned(),
            evidence_ids,
        });
    }

    let citations = render_citations(&ordered_used_ids, &registry.spans, true)?;
    for cited in &citations {
        let source_text = if cited.source_id == expected_clause_id {
            current_clause_text
        } else if let Some(extra) = registry
            .extra_sources
            .iter()
            .find(|s| s.source_id == cited.source_id)
        {
            if !cited.source_sha256.is_empty() && cited.source_sha256 != extra.text_sha256 {
                return Err("rendered reference citation failed digest verification".to_owned());
            }
            extra.text.as_str()
        } else {
            return Err("rendered citation refers to unknown source".to_owned());
        };
        if source_text.get(cited.byte_start..cited.byte_end) != Some(cited.quote.as_str())
            || sha256_hex(cited.quote.as_bytes()) != cited.span_sha256
        {
            return Err("rendered citation failed span verification".to_owned());
        }
    }

    let japanese_labels = review_lang.japanese_labels();
    let title_line = if japanese_labels {
        format!("第{expected_clause_id}条 — {}", registry.title)
    } else {
        format!("Clause {expected_clause_id} — {}", registry.title)
    };
    let rendered_risk = if japanese_labels {
        match risk {
            "low" => "低",
            "medium" => "中",
            _ => "高",
        }
    } else {
        risk
    };
    let risk_label = if japanese_labels { "リスク" } else { "Risk" };

    let mut lines = vec![
        format!("## {title_line}"),
        String::new(),
        format!("{risk_label} — {rendered_risk}"),
        String::new(),
    ];
    for item in &validated_findings {
        let tags: Vec<String> = item
            .evidence_ids
            .iter()
            .map(|source_id| format!("[{source_id}]"))
            .collect();
        lines.push(format!("- {} {}", item.issue.trim(), tags.join(" ")));
        lines.push(format!("  {}", item.replacement.trim()));
        lines.push(String::new());
    }
    if !citations.is_empty() {
        lines.push(
            if japanese_labels {
                "### 根拠"
            } else {
                "### Sources"
            }
            .to_owned(),
        );
        lines.push(String::new());
        for cited in &citations {
            lines.push(format!("[{}] {}", cited.id, cited.label));
            lines.push(format!("> {}", cited.quote));
            lines.push(String::new());
        }
    }

    Ok(RenderedLedgerNote {
        clause_id: expected_clause_id.to_owned(),
        clause_sha256: registry.clause_sha256.clone(),
        risk: risk.to_owned(),
        findings: validated_findings,
        citations,
        body: lines.join("\n"),
    })
}

pub const RESIDUAL_CONTROL_MARKERS: &[&str] = &[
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
];

pub fn check_residual_control_markers(
    field_label: &str,
    text: &str,
    clause_text: &str,
    cited_quotes: &[&str],
) -> Result<(), String> {
    for &marker in RESIDUAL_CONTROL_MARKERS {
        if text.contains(marker)
            && !clause_text.contains(marker)
            && !cited_quotes.iter().any(|q| q.contains(marker))
        {
            return Err(format!(
                "{field_label} contains residual control tag '{marker}'; remove model wrapper or control markup"
            ));
        }
    }
    Ok(())
}

fn exact_keys(fields: &[(Vec<u8>, Json)], expected: &[&str]) -> bool {
    fields.len() == expected.len()
        && expected.iter().all(|want| {
            fields
                .iter()
                .any(|(key, _)| key.as_slice() == want.as_bytes())
        })
}

pub fn json_str(val: &Json) -> Option<&str> {
    val.string().ok().and_then(|b| std::str::from_utf8(b).ok())
}

fn required_str_field<'a>(object: &'a Json, key: &str) -> Result<&'a str, String> {
    let val = object
        .find(key)
        .map_err(|_| "use the save_note argument schema".to_owned())?
        .ok_or_else(|| "use the save_note argument schema".to_owned())?;
    if val.kind() != Kind::String {
        return Err("use the save_note argument schema".to_owned());
    }
    json_str(val).ok_or_else(|| "use the save_note argument schema".to_owned())
}

pub fn contains_japanese(text: &str) -> bool {
    text.chars().any(is_japanese_char)
}

fn is_japanese_char(ch: char) -> bool {
    matches!(ch, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}')
}

fn contains_kana(text: &str) -> bool {
    text.chars()
        .any(|ch| matches!(ch, '\u{3041}'..='\u{3096}' | '\u{30a1}'..='\u{30fa}'))
}

fn count_japanese_chars(text: &str) -> usize {
    text.chars().filter(|&ch| is_japanese_char(ch)).count()
}

fn count_ascii_latin(text: &str) -> usize {
    text.chars().filter(char::is_ascii_alphabetic).count()
}

pub(crate) fn fold_fullwidth_ascii_pub(text: &str) -> String {
    fold_fullwidth_ascii(text)
}

/// Normalises fullwidth ASCII printable scalars (`U+FF01..=U+FF5E`) to ASCII (`0x21..=0x7E`),
/// matching Unicode NFKC on fullwidth Latin letters, digits, and punctuation.
fn fold_fullwidth_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if (0xff01..=0xff5e).contains(&code)
            && let Some(ascii) = char::from_u32(code - 0xfee0)
        {
            out.push(ascii);
            continue;
        }
        if ch == '\u{3000}' {
            out.push(' ');
            continue;
        }
        out.push(ch);
    }
    out
}

/// Replaces paired quotations (`「...」`, `『...』`, `"..."`, `“...”`) whose inner content appears
/// verbatim inside at least one cited source span (and does not embed a canonical ledger ID) with
/// empty brackets so verbatim source quotations are allowed in Japanese prose.
fn strip_verbatim_cited_quotations(text: &str, cited_quotes: &[&str]) -> String {
    const QUOTE_PAIRS: &[(char, char)] = &[('「', '」'), ('『', '』'), ('"', '"'), ('“', '”')];
    if cited_quotes.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let Some(first) = rest.chars().next() else {
            break;
        };
        let after_open = &rest[first.len_utf8()..];
        if let Some(&(_, close)) = QUOTE_PAIRS.iter().find(|&&(open, _)| open == first)
            && let Some(end_offset) = after_open.find(close)
        {
            let inner = &after_open[..end_offset];
            let inner_chars = inner.chars().count();
            if inner_chars >= 2
                && !contains_canonical_id(inner)
                && cited_quotes.iter().any(|quote| quote.contains(inner))
            {
                out.push(first);
                out.push(close);
                rest = &after_open[end_offset + close.len_utf8()..];
                continue;
            }
        }
        out.push(first);
        rest = after_open;
    }
    out
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn contains_canonical_id(text: &str) -> bool {
    let folded = fold_fullwidth_ascii(text);
    let bytes = folded.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_word_start = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_word_start && bytes[i].is_ascii_alphabetic() {
            // Check `C\d+\.S\d+` (case-insensitive)
            if bytes[i].eq_ignore_ascii_case(&b'c') {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1
                    && j + 1 < bytes.len()
                    && bytes[j] == b'.'
                    && bytes[j + 1].eq_ignore_ascii_case(&b's')
                {
                    let mut k = j + 2;
                    while k < bytes.len() && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                    if k > j + 2 && (k == bytes.len() || !is_word_byte(bytes[k])) {
                        return true;
                    }
                }
            }
            // Check `[A-Z][A-Z0-9]{0,15}\.P\d+` corpus span IDs (case-insensitive)
            let mut rp = i + 1;
            while rp < bytes.len() && bytes[rp].is_ascii_alphanumeric() && (rp - i) <= 15 {
                rp += 1;
            }
            if rp + 1 < bytes.len()
                && bytes[rp] == b'.'
                && bytes[rp + 1].eq_ignore_ascii_case(&b'p')
            {
                let mut rk = rp + 2;
                while rk < bytes.len() && bytes[rk].is_ascii_digit() {
                    rk += 1;
                }
                if rk > rp + 2 && (rk == bytes.len() || !is_word_byte(bytes[rk])) {
                    return true;
                }
            }
            // Check `[A-Z]\d+#\d+(?:\.\d+)*` (case-insensitive)
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j < bytes.len() && bytes[j] == b'#' {
                let mut k = j + 1;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    k += 1;
                }
                if k > j + 1 {
                    let mut end = k;
                    loop {
                        if end < bytes.len() && bytes[end] == b'.' {
                            let mut next = end + 1;
                            while next < bytes.len() && bytes[next].is_ascii_digit() {
                                next += 1;
                            }
                            if next > end + 1 {
                                end = next;
                                continue;
                            }
                        }
                        break;
                    }
                    if end == bytes.len() || !is_word_byte(bytes[end]) {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// Detects inline citation locators (`C04.S1`, `A101#3.1`, `Article 5`, `art. 5`, `§ 14`, `第5条`)
/// outside verbatim cited source quotations.
pub fn has_inline_reference(text: &str, cited_quotes: &[&str]) -> bool {
    if contains_canonical_id(text) {
        return true;
    }
    let stripped = strip_verbatim_cited_quotations(text, cited_quotes);
    let folded = fold_fullwidth_ascii(&stripped);
    let bytes = folded.as_bytes();

    // `art(?:icle)?\.?\s+\d+` at word boundary
    let mut i = 0usize;
    while i < bytes.len() {
        let at_start = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_start && bytes[i..].len() >= 5 {
            let lower_rem = &bytes[i..];
            let prefix_len =
                if lower_rem.len() >= 7 && lower_rem[..7].eq_ignore_ascii_case(b"article") {
                    Some(7usize)
                } else if lower_rem[..3].eq_ignore_ascii_case(b"art") {
                    Some(3usize)
                } else {
                    None
                };
            if let Some(plen) = prefix_len {
                let mut j = i + plen;
                if j < bytes.len() && bytes[j] == b'.' {
                    j += 1;
                }
                let ws_start = j;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j > ws_start {
                    let d_start = j;
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    if j > d_start && (j == bytes.len() || !is_word_byte(bytes[j])) {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }

    // `§\s*\d` or `第[0-9０-９一二三四五六七八九十百千]+[条項]`
    let chars: Vec<char> = stripped.chars().collect();
    for idx in 0..chars.len() {
        if chars[idx] == '§' {
            let mut j = idx + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && is_ascii_or_fullwidth_digit(chars[j]) {
                return true;
            }
        }
        if chars[idx] == '第' {
            let mut j = idx + 1;
            while j < chars.len() && is_article_numeral(chars[j]) {
                j += 1;
            }
            if j > idx + 1 && j < chars.len() && matches!(chars[j], '条' | '項') {
                return true;
            }
        }
    }
    false
}

fn is_ascii_or_fullwidth_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '０'..='９')
}

fn is_article_numeral(ch: char) -> bool {
    is_ascii_or_fullwidth_digit(ch)
        || matches!(
            ch,
            '〇' | '零'
                | '一'
                | '二'
                | '三'
                | '四'
                | '五'
                | '六'
                | '七'
                | '八'
                | '九'
                | '十'
                | '百'
                | '千'
                | '万'
        )
}

const ALLOWED_MIXED_ACRONYMS: &[&str] = &[
    "DDoS",
    "GitHub",
    "GraphQL",
    "IPv4",
    "IPv6",
    "IaaS",
    "OAuth",
    "OAuth2",
    "OpenAPI",
    "PaaS",
    "PostgreSQL",
    "RESTful",
    "SQLite",
    "SaaS",
    "WebSocket",
    "gRPC",
    "iOS",
    "mTLS",
    "macOS",
];

/// Returns ordinary Latin words found in Japanese prose after removing verbatim quotations from
/// `cited_quotes`. Uppercase acronyms (`API`, `SLA`, `S3`, `ISO27001`, `SHA-256`) and curated
/// mixed-case technical identifiers (`IPv4`, `OAuth`, `SaaS`, `mTLS`) are allowed.
pub fn stray_latin_words(text: &str, cited_quotes: &[&str]) -> Vec<String> {
    stray_latin_words_with_allowlist(text, cited_quotes, &[])
}

/// Like [`stray_latin_words`], with additional rubric-configured `extra_allowed` mixed/ASCII tokens.
pub fn stray_latin_words_with_allowlist(
    text: &str,
    cited_quotes: &[&str],
    extra_allowed: &[String],
) -> Vec<String> {
    let without_verbatim = strip_verbatim_cited_quotations(text, cited_quotes);
    let folded = fold_fullwidth_ascii(&without_verbatim);
    let bytes = folded.as_bytes();
    let mut stray = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        // Check multi-character rubric allowlist entries (including dotted/hyphenated forms like `Next.js`).
        let mut matched_multi = None;
        for allowed in extra_allowed {
            let len = allowed.len();
            if len > 0
                && bytes.get(i..i + len) == Some(allowed.as_bytes())
                && bytes
                    .get(i + len)
                    .is_none_or(|b| !b.is_ascii_alphanumeric())
            {
                matched_multi = Some(len);
                break;
            }
        }
        if let Some(advance) = matched_multi {
            i += advance;
            continue;
        }

        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let token = &folded[start..i];
        if !token.bytes().any(|b| b.is_ascii_alphabetic()) {
            continue;
        }
        if ALLOWED_MIXED_ACRONYMS.contains(&token)
            || extra_allowed.iter().any(|allowed| allowed == token)
        {
            continue;
        }
        let all_letters_upper = token
            .bytes()
            .filter(|b| b.is_ascii_alphabetic())
            .all(|b| b.is_ascii_uppercase());
        if all_letters_upper && token.len() >= 2 {
            continue;
        }
        // Extract contiguous alphabetic words inside the rejected token.
        let mut w = 0usize;
        let tbytes = token.as_bytes();
        while w < tbytes.len() {
            if !tbytes[w].is_ascii_alphabetic() {
                w += 1;
                continue;
            }
            let wstart = w;
            while w < tbytes.len() && tbytes[w].is_ascii_alphabetic() {
                w += 1;
            }
            stray.push(token[wstart..w].to_owned());
        }
    }
    stray
}

/// Checks strong factual assertions against the cited evidence spans:
/// 1. Liability/indemnity cap overstatement (turning silence into unlimited liability);
/// 2. Staffing/operational control inference (turning risk allocation into actual control);
/// 3. Referral/reporting vs decision authority;
/// 4. Express support requirement for claims about who may choose, approve, or decide.
pub fn check_claim(issue: &str, cited: &[&EvidenceSpan]) -> Result<(), String> {
    check_claim_with_guards(issue, cited, &RubricGuards::default())
}

/// Checks factual assertions against `cited` using the active [`RubricGuards`] toggles.
pub fn check_claim_with_guards(
    issue: &str,
    cited: &[&EvidenceSpan],
    guards: &RubricGuards,
) -> Result<(), String> {
    let (contract, references): (Vec<_>, Vec<_>) = cited
        .iter()
        .copied()
        .partition(|span| parse_positive_clause_number(&span.clause_id).is_some());
    claims::check(issue, &contract, &references, guards, None)
}

fn ascii_lower_normalized(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '’' | '‘' => out.push('\''),
            '-' | '–' | '—' => out.push(' '),
            c if c.is_ascii_uppercase() => out.push(c.to_ascii_lowercase()),
            c => out.push(c),
        }
    }
    out
}

fn tokenize_english_words(lower: &str) -> Vec<&str> {
    let bytes = lower.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric()
                || (bytes[i] == b'\'' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic()))
        {
            i += 1;
        }
        tokens.push(&lower[start..i]);
    }
    tokens
}

fn contains_word_seq(words: &[&str], seq: &[&str]) -> bool {
    !seq.is_empty() && words.windows(seq.len()).any(|w| w == seq)
}

fn has_absolute_cap(raw: &str, words: &[&str]) -> bool {
    words.contains(&"uncapped")
        || (words.contains(&"unlimited")
            && words.iter().any(|w| {
                matches!(
                    *w,
                    "liability"
                        | "indemnity"
                        | "indemnification"
                        | "payment"
                        | "payments"
                        | "exposure"
                )
            }))
        || contains_word_seq(words, &["no", "upper", "limit"])
        || contains_word_seq(words, &["without", "an", "upper", "limit"])
        || [
            "無制限",
            "上限がない",
            "上限はありません",
            "上限がありません",
            "上限額がない",
            "上限額はない",
            "上限を設定しない",
            "上限を設けていない",
            "上限はない",
            "上限なし",
            "上限のない",
            "上限を設けない",
            "上限を定めない",
            "上限がなく",
            "上限はなく",
            "上限を設けず",
            "限度額がない",
        ]
        .iter()
        .any(|pat| raw.contains(pat))
}

fn has_en_no_cap(words: &[&str]) -> bool {
    const MODIFIERS: &[&str] = &[
        "monetary",
        "aggregate",
        "liability",
        "contractual",
        "express",
    ];
    for i in 0..words.len() {
        if words[i] != "no" {
            continue;
        }
        for skip in 0..=2 {
            let cap_idx = i + 1 + skip;
            if cap_idx < words.len()
                && words[cap_idx] == "cap"
                && words[i + 1..cap_idx].iter().all(|m| MODIFIERS.contains(m))
            {
                return true;
            }
        }
    }
    false
}

fn has_en_clause_scope(words: &[&str]) -> bool {
    const NOUNS: &[&str] = &["clause", "text", "provision"];
    for i in 0..words.len() {
        if words[i] == "this" && words.get(i + 1).is_some_and(|n| NOUNS.contains(n)) {
            return true;
        }
        if words[i] == "the"
            && words
                .get(i + 1)
                .is_some_and(|adj| matches!(*adj, "supplied" | "retrieved"))
            && words.get(i + 2).is_some_and(|n| NOUNS.contains(n))
        {
            return true;
        }
        if matches!(words[i], "in" | "under")
            && words.get(i + 1) == Some(&"the")
            && words.get(i + 2) == Some(&"clause")
        {
            return true;
        }
    }
    false
}

fn has_explicit_no_cap(raw: &str, words: &[&str]) -> bool {
    if has_absolute_cap(raw, words) {
        return true;
    }
    if contains_word_seq(words, &["has", "no", "cap"])
        || contains_word_seq(words, &["has", "no", "liability", "cap"])
        || contains_word_seq(words, &["no", "cap", "applies"])
        || contains_word_seq(words, &["no", "liability", "cap", "applies"])
    {
        return true;
    }
    for i in 0..words.len() {
        if words[i] != "without" {
            continue;
        }
        let mut j = i + 1;
        if words.get(j).is_some_and(|w| matches!(*w, "a" | "any")) {
            j += 1;
        }
        if words.get(j) == Some(&"liability") {
            j += 1;
        }
        if words.get(j).is_some_and(|w| matches!(*w, "cap" | "limit")) {
            return true;
        }
    }
    false
}

fn has_control_assertion(raw: &str, words: &[&str]) -> bool {
    for i in 0..words.len() {
        if matches!(words[i], "supplier" | "vendor" | "customer" | "buyer")
            && (matches!(words.get(i + 1), Some(&"controls" | &"control"))
                || words[i + 1..].starts_with(&["does", "control"])
                || words[i + 1..].starts_with(&["has", "control", "over"]))
        {
            return true;
        }
        if !matches!(words[i], "is" | "are" | "remain" | "remains") {
            continue;
        }
        let mut j = i + 1;
        if words[j..].starts_with(&["controlled", "by"]) {
            return true;
        }
        if words
            .get(j)
            .is_some_and(|w| matches!(*w, "entirely" | "necessarily"))
        {
            j += 1;
        }
        if !matches!(words.get(j), Some(&"within" | &"under")) {
            continue;
        }
        j += 1;
        let owner_len = if words.get(j).is_some_and(|w| matches!(*w, "its" | "their")) {
            Some(1usize)
        } else if words.get(j) == Some(&"the")
            && words
                .get(j + 1)
                .is_some_and(|w| matches!(*w, "supplier's" | "customer's" | "vendor's" | "buyer's"))
        {
            Some(2usize)
        } else if words
            .get(j)
            .is_some_and(|w| matches!(*w, "supplier's" | "customer's" | "vendor's" | "buyer's"))
        {
            Some(1usize)
        } else {
            None
        };
        let Some(olen) = owner_len else {
            continue;
        };
        j += olen;
        for skip in 0..=2 {
            let ctrl_idx = j + skip;
            if ctrl_idx < words.len()
                && words[ctrl_idx] == "control"
                && words[j..ctrl_idx]
                    .iter()
                    .all(|m| matches!(*m, "own" | "reasonable"))
            {
                return true;
            }
        }
    }

    const PARTIES: &[&str] = &["供給者", "受注者", "発注者", "顧客", "自社", "乙", "甲"];
    const SUFFIXES: &[&str] = &[
        "の管理下にある",
        "の管理下にあり",
        "の合理的な管理下にある",
        "の合理的な管理下にあり",
        "の合理的管理下にある",
        "の合理的管理下にあり",
        "の支配下にある",
        "の支配下にあり",
    ];
    for party in PARTIES {
        for suffix in SUFFIXES {
            let mut pat = String::with_capacity(party.len() + suffix.len());
            pat.push_str(party);
            pat.push_str(suffix);
            if raw.contains(&pat) {
                return true;
            }
        }
    }
    false
}

fn has_referral_or_reporting(raw: &str, words: &[&str]) -> bool {
    if raw.contains("付託") || raw.contains("報告") {
        return true;
    }
    for i in 0..words.len() {
        if (words[i].starts_with("refer") || words[i].starts_with("report"))
            && words.get(i + 1) == Some(&"to")
        {
            return true;
        }
    }
    false
}

fn preceded_by_english_negation_or_omission(words: &[&str], idx: usize) -> bool {
    let start = idx.saturating_sub(6);
    words[start..idx].iter().any(|w| {
        matches!(
            *w,
            "no" | "not"
                | "never"
                | "neither"
                | "without"
                | "whether"
                | "who"
                | "whom"
                | "how"
                | "unspecified"
                | "silent"
                | "unclear"
                | "omit"
                | "omits"
                | "omitted"
        )
    })
}

fn followed_by_english_omission(words: &[&str], end_idx: usize) -> bool {
    let limit = (end_idx + 5).min(words.len());
    let tail = &words[end_idx..limit];
    tail.iter().any(|w| {
        matches!(
            *w,
            "unspecified" | "undefined" | "unclear" | "absent" | "missing"
        )
    }) || contains_word_seq(tail, &["not", "specified"])
        || contains_word_seq(tail, &["not", "stated"])
        || contains_word_seq(tail, &["not", "defined"])
        || contains_word_seq(tail, &["not", "assigned"])
}

const DECISION_VERBS: &[&str] = &[
    "decide",
    "decides",
    "determine",
    "determines",
    "adjudicate",
    "adjudicates",
    "rule",
    "rules",
];
const CHOICE_VERBS: &[&str] = &[
    "choose",
    "chooses",
    "select",
    "selects",
    "designate",
    "designates",
    "appoint",
    "appoints",
    "nominate",
    "nominates",
];
const APPROVAL_VERBS: &[&str] = &[
    "approve",
    "approves",
    "consent",
    "consents",
    "veto",
    "vetoes",
    "authorise",
    "authorises",
    "authorize",
    "authorizes",
];
fn has_english_delegation_pattern(words: &[&str], nouns: &[&str], verbs: &[&str]) -> bool {
    const DELEGATED_PREDS: &[&str] = &[
        "left",
        "delegated",
        "entrusted",
        "assigned",
        "committed",
        "vested",
        "reserved",
        "given",
        "granted",
    ];
    const DELEGATING_VERBS: &[&str] = &[
        "delegates",
        "delegate",
        "assigns",
        "assign",
        "leaves",
        "leave",
        "grants",
        "grant",
        "vests",
        "vest",
        "entrusts",
        "entrust",
        "reserves",
        "reserve",
    ];
    const PARTIES: &[&str] = &["supplier", "customer", "vendor", "buyer"];
    const AUTHORITY_NOUNS: &[&str] = &["right", "power", "authority", "discretion"];

    for i in 0..words.len() {
        // `right|power|authority|discretion to <verb>`
        if AUTHORITY_NOUNS.contains(&words[i])
            && words.get(i + 1) == Some(&"to")
            && words.get(i + 2).is_some_and(|v| verbs.contains(v))
            && !preceded_by_english_negation_or_omission(words, i)
            && !followed_by_english_omission(words, i + 3)
        {
            return true;
        }

        // `<noun> ... (left|delegated|vested|...) to|in|with`
        if nouns.contains(&words[i]) && !preceded_by_english_negation_or_omission(words, i) {
            let end = (i + 9).min(words.len());
            for j in i + 1..end {
                if DELEGATED_PREDS.contains(&words[j])
                    && !preceded_by_english_negation_or_omission(&words[i..=j], j - i)
                    && words
                        .get(j + 1)
                        .is_some_and(|p| matches!(*p, "to" | "in" | "with"))
                {
                    return true;
                }
                if words[j] == "rests" && words.get(j + 1) == Some(&"with") {
                    return true;
                }
            }
        }

        // `(delegates|assigns|leaves|grants|vests) ... <noun>`
        if DELEGATING_VERBS.contains(&words[i])
            && !preceded_by_english_negation_or_omission(words, i)
        {
            let end = (i + 8).min(words.len());
            if words[i + 1..end].iter().any(|w| nouns.contains(w)) {
                return true;
            }
        }

        // `(supplier|customer|vendor|buyer) [alone|unilaterally|freely|may|can] <verb>`
        if PARTIES.contains(&words[i]) && !preceded_by_english_negation_or_omission(words, i) {
            let mut j = i + 1;
            while words.get(j).is_some_and(|m| {
                matches!(
                    *m,
                    "alone"
                        | "unilaterally"
                        | "freely"
                        | "may"
                        | "can"
                        | "must"
                        | "shall"
                        | "will"
                        | "does"
                        | "do"
                )
            }) {
                j += 1;
            }
            if words.get(j).is_some_and(|v| verbs.contains(v)) {
                return true;
            }
        }
    }
    false
}

/// Checks Japanese `<term>[権|権限]?[がはを]<within max_chars>(委ね|付与|一任|与え|留保|専権)`
/// without crossing sentence boundary `。`.
fn has_japanese_delegation(raw: &str, terms: &[&str], max_gap_chars: usize) -> bool {
    const PARTICLES: &[char] = &['が', 'は', 'を'];
    const GRANTS: &[&str] = &["委ね", "付与", "一任", "与え", "留保", "専権"];
    for term in terms {
        let mut search_from = 0usize;
        while let Some(rel) = raw[search_from..].find(term) {
            let after_term = search_from + rel + term.len();
            search_from = after_term;
            let tail = &raw[after_term..];
            let after_opt_power = if let Some(rest) = tail.strip_prefix("権限") {
                rest
            } else if let Some(rest) = tail.strip_prefix('権') {
                rest
            } else {
                tail
            };
            let Some(first_ch) = after_opt_power.chars().next() else {
                continue;
            };
            if !PARTICLES.contains(&first_ch) {
                continue;
            }
            let window_src = &after_opt_power[first_ch.len_utf8()..];
            let mut window = String::new();
            for (count, ch) in window_src.chars().enumerate() {
                if count >= max_gap_chars || ch == '。' {
                    break;
                }
                window.push(ch);
            }
            if GRANTS.iter().any(|g| window.contains(g)) {
                return true;
            }
        }
    }
    false
}

/// Checks Japanese `<party>が[自ら|単独で|一方的に|自由に|裁量で]<within 24 chars><term>(する|でき|し得|権を有)`
/// while ignoring interrogative/negated omission phrases (`するか...定め`, `しない`, `できない`).
fn has_japanese_party_action_claim(raw: &str, terms: &[&str]) -> bool {
    const PARTIES: &[&str] = &[
        "供給者が",
        "受注者が",
        "発注者が",
        "顧客が",
        "乙が",
        "甲が",
        "供給者のみが",
        "乙のみが",
        "甲のみが",
    ];
    const AFFIRMATIVE_SUFFIXES: &[&str] = &["する", "でき", "し得", "権を有", "権限を有"];
    const NEGATED_PREFIXES: &[&str] = &["するか", "するかどうか", "できるか", "しない", "できない"];

    // Check `<party>` before `<term>` without crossing `、` or `。` or interrogative `誰が`.
    for party in PARTIES {
        let mut search_from = 0usize;
        while let Some(rel) = raw[search_from..].find(party) {
            let abs = search_from + rel;
            let after_party = abs + party.len();
            search_from = after_party;
            let mut window = String::new();
            for (count, ch) in raw[after_party..].chars().enumerate() {
                if count >= 28 || matches!(ch, '。' | '、') {
                    break;
                }
                window.push(ch);
            }
            for term in terms {
                if let Some(tpos) = window.find(term) {
                    let after_term = &window[tpos + term.len()..];
                    if NEGATED_PREFIXES
                        .iter()
                        .any(|neg| after_term.starts_with(neg))
                    {
                        continue;
                    }
                    if AFFIRMATIVE_SUFFIXES
                        .iter()
                        .any(|pos| after_term.starts_with(pos))
                    {
                        return true;
                    }
                }
            }
        }
    }

    // Also `<party without が>(の単独|の一方的|の自由|の裁量)で...<term>`
    const PARTY_ROOTS: &[&str] = &["供給者", "受注者", "発注者", "顧客", "乙", "甲"];
    const UNILATERAL_MODS: &[&str] = &["の単独で", "の一方的判断で", "の自由裁量で", "の裁量で"];
    for root in PARTY_ROOTS {
        for umod in UNILATERAL_MODS {
            let pat = format!("{root}{umod}");
            let mut search_from = 0usize;
            while let Some(rel) = raw[search_from..].find(&pat) {
                let after = search_from + rel + pat.len();
                search_from = after;
                let mut window = String::new();
                for (count, ch) in raw[after..].chars().enumerate() {
                    if count >= 20 || matches!(ch, '。' | '、') {
                        break;
                    }
                    window.push(ch);
                }
                if terms.iter().any(|t| window.contains(t)) {
                    return true;
                }
            }
        }
    }
    false
}

// Recognise the predicate even when its agent is absent or unknown.
// The claim matcher must then resolve the agent before accepting it.
fn passive_authority(words: &[&str], verbs: &[&str]) -> bool {
    words.iter().enumerate().any(|(i, w)| {
        verbs.contains(w)
            && (words.get(i + 1) == Some(&"by")
                || i > 0 && matches!(words[i - 1], "is" | "are" | "be" | "been" | "was" | "were"))
    })
}

fn has_decision_authority_claim(raw: &str, words: &[&str]) -> bool {
    if passive_authority(words, &["decided", "determined", "adjudicated", "ruled"]) {
        return true;
    }
    for i in 0..words.len() {
        if words[i] == "decision"
            && words.get(i + 1) == Some(&"maker")
            && !preceded_by_english_negation_or_omission(words, i)
        {
            return true;
        }
    }
    if has_english_delegation_pattern(
        words,
        &["decision", "determination", "adjudication"],
        DECISION_VERBS,
    ) {
        return true;
    }
    has_japanese_delegation(raw, &["判断", "決定", "裁定"], 42)
        || has_japanese_party_action_claim(raw, &["判断", "決定", "裁定"])
}

fn has_express_decision_authority(raw: &str, words: &[&str]) -> bool {
    const EN_VERBS: &[&str] = &["decide", "determine", "adjudicate", "rule"];
    for i in 0..words.len() {
        if matches!(words[i], "shall" | "may" | "will" | "can")
            && words.get(i + 1).is_some_and(|v| EN_VERBS.contains(v))
        {
            return true;
        }
        if matches!(words[i], "right" | "power" | "authority" | "discretion")
            && words.get(i + 1) == Some(&"to")
            && words.get(i + 2).is_some_and(|v| EN_VERBS.contains(v))
        {
            return true;
        }
        if matches!(words[i], "decides" | "determines" | "adjudicates") {
            return true;
        }
    }
    const JA_ROOTS: &[&str] = &["判断", "決定", "裁定", "確定"];
    const JA_TAILS: &[&str] = &[
        "権限",
        "権",
        "する",
        "しなければならない",
        "できる",
        "ものとする",
    ];
    for root in JA_ROOTS {
        for tail in JA_TAILS {
            let pat = format!("{root}{tail}");
            if raw.contains(&pat) {
                return true;
            }
        }
    }
    false
}

fn has_choice_authority_claim(raw: &str, words: &[&str]) -> bool {
    if passive_authority(
        words,
        &["chosen", "selected", "designated", "appointed", "nominated"],
    ) {
        return true;
    }
    if has_english_delegation_pattern(
        words,
        &[
            "choice",
            "selection",
            "designation",
            "appointment",
            "nomination",
        ],
        CHOICE_VERBS,
    ) {
        return true;
    }
    has_japanese_delegation(raw, &["選定", "選択", "指定", "指名"], 36)
        || has_japanese_party_action_claim(raw, &["選定", "選択", "指定", "指名"])
}

fn has_express_choice_authority(raw: &str, words: &[&str]) -> bool {
    if words.iter().any(|w| {
        matches!(
            *w,
            "choose"
                | "chooses"
                | "chosen"
                | "choice"
                | "select"
                | "selects"
                | "selected"
                | "selection"
                | "designate"
                | "designates"
                | "designated"
                | "designation"
                | "appoint"
                | "appoints"
                | "appointed"
                | "appointment"
                | "nominate"
                | "nominates"
                | "nominated"
        )
    }) {
        return true;
    }
    ["選定", "選択", "指定", "指名"]
        .iter()
        .any(|pat| raw.contains(pat))
}

fn has_approval_authority_claim(raw: &str, words: &[&str]) -> bool {
    if passive_authority(words, &["approved", "authorised", "authorized", "vetoed"]) {
        return true;
    }
    if words.windows(3).any(|w| {
        matches!(
            w,
            [
                "approval" | "consent",
                "is",
                "required" | "mandatory" | "necessary"
            ]
        )
    }) {
        return true;
    }
    if has_english_delegation_pattern(
        words,
        &[
            "approval",
            "consent",
            "veto",
            "authorisation",
            "authorization",
        ],
        APPROVAL_VERBS,
    ) {
        return true;
    }
    // `requires (the)? (supplier's|customer's) (written)? (approval|consent)` or `subject to (the)? (supplier's|customer's) (approval|consent)`
    for i in 0..words.len() {
        let trigger_end = if matches!(words[i], "requires" | "require") {
            Some(i + 1)
        } else if words[i] == "subject" && words.get(i + 1) == Some(&"to") {
            Some(i + 2)
        } else {
            None
        };
        if let Some(mut j) = trigger_end
            && !preceded_by_english_negation_or_omission(words, i)
        {
            if words.get(j) == Some(&"the") {
                j += 1;
            }
            if words
                .get(j)
                .is_some_and(|w| matches!(*w, "prior" | "written"))
            {
                j += 1;
            }
            if words.get(j).is_some_and(|p| {
                matches!(
                    *p,
                    "supplier's" | "customer's" | "vendor's" | "buyer's" | "supplier" | "customer"
                )
            }) {
                j += 1;
                while words
                    .get(j)
                    .is_some_and(|w| matches!(*w, "prior" | "written"))
                {
                    j += 1;
                }
                if words
                    .get(j)
                    .is_some_and(|n| matches!(*n, "approval" | "consent"))
                {
                    return true;
                }
            }
        }
    }

    // Possessive consent requirements and waivers are paired with their
    // holders in claims::japanese_consent before this general authority test.
    has_japanese_delegation(raw, &["承認", "承諾", "同意", "許可", "認可"], 36)
        || has_japanese_party_action_claim(raw, &["承認", "承諾", "許可", "認可"])
}

fn has_express_approval_authority(raw: &str, words: &[&str]) -> bool {
    if words.iter().any(|w| {
        matches!(
            *w,
            "approve"
                | "approves"
                | "approved"
                | "approval"
                | "consent"
                | "consents"
                | "consented"
                | "veto"
                | "vetoes"
                | "authorise"
                | "authorises"
                | "authorised"
                | "authorisation"
                | "authorize"
                | "authorizes"
                | "authorized"
                | "authorization"
        )
    }) {
        return true;
    }
    ["承認", "承諾", "同意", "許可", "認可"]
        .iter()
        .any(|pat| raw.contains(pat))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note_json(
        clause_id: &str,
        risk: &str,
        issue: &str,
        replacement: &str,
        ids: &[&str],
    ) -> String {
        let ids_json: Vec<Json> = ids.iter().map(|s| Json::from(*s)).collect();
        let finding = Json::Object(vec![
            (b"issue".to_vec(), Json::from(issue)),
            (b"replacement".to_vec(), Json::from(replacement)),
            (b"evidence_ids".to_vec(), Json::Array(ids_json)),
        ]);
        let root = Json::Object(vec![
            (b"clause_id".to_vec(), Json::from(clause_id)),
            (b"risk".to_vec(), Json::from(risk)),
            (b"findings".to_vec(), Json::Array(vec![finding])),
        ]);
        root.dump()
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_default()
    }

    #[test]
    fn canonical_note_renders_exact_spans_and_verifies_against_clause() {
        let text = "The target is 99.3 per cent. 月間稼働率は99.3パーセントとする。";
        let reg = clause_evidence("4", "Service levels", text, false).unwrap();
        assert_eq!(reg.spans.len(), 2);
        assert_eq!(reg.spans[0].id, "C04.S1");
        assert_eq!(reg.spans[1].id, "C04.S2");
        assert_eq!(
            &text[reg.spans[0].byte_start..reg.spans[0].byte_end],
            "The target is 99.3 per cent."
        );
        assert_eq!(
            &text[reg.spans[1].byte_start..reg.spans[1].byte_end],
            "月間稼働率は99.3パーセントとする。"
        );

        let raw = note_json(
            "4",
            "high",
            "水準が低く停止時間が長くなる。",
            "目標稼働率を引き上げる。",
            &["C04.S2"],
        );
        let rendered = render_note(&raw, "4", &reg, text, ReviewLanguage::Bilingual, true).unwrap();
        assert_eq!(rendered.citations.len(), 1);
        assert_eq!(rendered.citations[0].id, "C04.S2");
        assert_eq!(rendered.citations[0].label, "Clause 4 — Service levels");
        assert_eq!(
            rendered.citations[0].quote,
            "月間稼働率は99.3パーセントとする。"
        );
        assert!(rendered.body.contains("[C04.S2]"));

        // Revising the underlying clause invalidates the old registry.
        let revised = "The target is 99.9 per cent. 月間稼働率は99.9パーセントとする。";
        let err =
            render_note(&raw, "4", &reg, revised, ReviewLanguage::Bilingual, true).unwrap_err();
        assert!(err.contains("changed since evidence was retrieved"));
    }

    #[test]
    fn unretrieved_or_duplicate_source_rejected() {
        let text = "The target is 99.3 per cent. 月間稼働率は99.3パーセントとする。";
        let reg = clause_evidence("4", "Service levels", text, false).unwrap();
        for bad_ids in [
            &["C05.S1"][..],
            &["C04.S9"][..],
            &["C04.S2", "C04.S2"][..],
            &[][..],
        ] {
            let raw = note_json(
                "4",
                "high",
                "水準が低く停止時間が長くなる。",
                "目標稼働率を引き上げる。",
                bad_ids,
            );
            assert!(
                render_note(&raw, "4", &reg, text, ReviewLanguage::Bilingual, true).is_err(),
                "expected failure for {bad_ids:?}"
            );
        }
    }

    #[test]
    fn inline_reference_rejected_while_verbatim_cited_quote_allowed() {
        let text = "The target is 99.3 per cent. 月間稼働率は99.3パーセントとする。";
        let reg = clause_evidence("4", "Service levels", text, false).unwrap();
        let bad = note_json(
            "4",
            "high",
            "水準が低く停止時間が長くなる。",
            "第５条を引用する。",
            &["C04.S2"],
        );
        let err = render_note(&bad, "4", &reg, text, ReviewLanguage::Bilingual, true).unwrap_err();
        assert_eq!(err, "put all citations in evidence_ids");

        // When the clause itself contains an internal article phrase and the finding quotes it verbatim:
        let clause_with_ref = "第3条の通知を受けた後、乙はbest effortsで対応する。";
        let reg2 = clause_evidence("6", "対応", clause_with_ref, true).unwrap();
        let quoted_ok = note_json(
            "6",
            "high",
            "文中の「best efforts」という基準は曖昧で履行水準を特定できない。",
            "「第3条の通知」から二十四時間以内に復旧する義務を定める。",
            &["C06.S1"],
        );
        assert!(
            render_note(
                &quoted_ok,
                "6",
                &reg2,
                clause_with_ref,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );
    }

    #[test]
    fn japanese_prose_guard_exercises_prose_stray_words_acronyms_and_verbatim_quotes() {
        let text = "乙は webhook 通知を送信し、月間稼働率は99.3パーセントとする。";
        let reg = clause_evidence("4", "通知と稼働率", text, true).unwrap();

        // 1. Accepted Japanese prose with legitimate acronyms (API, SLA, S3, IPv4, SHA-256)
        let ok_acronyms = note_json(
            "4",
            "high",
            "APIおよびS3連携のSLA水準が低く、IPv4環境での停止時間が長くなる。",
            "SHA-256署名を付した通知と99.9パーセント以上の稼働率を定める。",
            &["C04.S1"],
        );
        assert!(
            render_note(
                &ok_acronyms,
                "4",
                &reg,
                text,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );

        // 2. Verbatim source quotation ("webhook") from the cited evidence span is accepted
        let ok_verbatim = note_json(
            "4",
            "medium",
            "条文の「webhook」通知には到達確認と再送回数の定めがない。",
            "通知失敗時の再送義務と代替連絡手段を明記する。",
            &["C04.S1"],
        );
        assert!(
            render_note(
                &ok_verbatim,
                "4",
                &reg,
                text,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );

        // 3. Stray Latin words (ASCII and fullwidth, and ungrounded quoted English) are rejected
        for stray_issue in [
            "契約期間全体のリスクagainst比較して著しく低い。",
            "契約期間全体のリスクａｇａｉｎｓｔ比較して著しく低い。",
            "条文の「against」という条件が不明確である。",
        ] {
            let bad = note_json("4", "high", stray_issue, "上限を引き上げる。", &["C04.S1"]);
            let err =
                render_note(&bad, "4", &reg, text, ReviewLanguage::Japanese, true).unwrap_err();
            assert!(err.contains("英単語"), "missed stray word in {stray_issue}");
        }
    }

    #[test]
    fn grounding_guard_cap_silence_vs_explicit_grant() {
        let silent = "The Customer indemnifies the Supplier for third-party claims.";
        let reg_silent = clause_evidence("9", "Indemnity", silent, false).unwrap();
        for bad_issue in [
            "The indemnity is uncapped.",
            "The indemnity is expressed with no monetary cap.",
            "This leaves the Customer exposed to unlimited indemnity payments.",
        ] {
            let raw = note_json("9", "high", bad_issue, "Specify a cap.", &["C09.S1"]);
            let err = render_note(
                &raw,
                "9",
                &reg_silent,
                silent,
                ReviewLanguage::English,
                true,
            )
            .unwrap_err();
            assert!(err.contains("missing cap as an omission"), "{bad_issue}");
        }
        let scoped_ok = note_json(
            "9",
            "high",
            "This clause sets no express cap on the indemnity.",
            "Subject the indemnity to the agreement's liability cap.",
            &["C09.S1"],
        );
        assert!(
            render_note(
                &scoped_ok,
                "9",
                &reg_silent,
                silent,
                ReviewLanguage::English,
                true
            )
            .is_ok()
        );

        let express = "The Customer's indemnity applies without any liability cap.";
        let reg_express = clause_evidence("9", "Indemnity", express, false).unwrap();
        let express_ok = note_json(
            "9",
            "high",
            "The indemnity is uncapped, exposing the Customer to unbounded liability.",
            "Subject the indemnity to an aggregate cap.",
            &["C09.S1"],
        );
        assert!(
            render_note(
                &express_ok,
                "9",
                &reg_express,
                express,
                ReviewLanguage::English,
                true
            )
            .is_ok()
        );
    }

    #[test]
    fn grounding_guard_staffing_control_silence_vs_express() {
        let silent = "A shortage of the Supplier's staff excuses performance.";
        let reg = clause_evidence("11", "Continuity", silent, false).unwrap();
        for bad_issue in [
            "Staff shortages are within the Supplier's reasonable control.",
            "It excuses performance for a risk that is within the Supplier's own control.",
        ] {
            let raw = note_json(
                "11",
                "high",
                bad_issue,
                "Exclude avoidable staffing failures.",
                &["C11.S1"],
            );
            let err =
                render_note(&raw, "11", &reg, silent, ReviewLanguage::English, true).unwrap_err();
            assert!(err.contains("who controls the cause"));
        }
        let ok = note_json(
            "11",
            "high",
            "The clause excuses performance for staff shortages without a control test.",
            "Limit force majeure to events beyond reasonable control.",
            &["C11.S1"],
        );
        assert!(render_note(&ok, "11", &reg, silent, ReviewLanguage::English, true).is_ok());
    }

    #[test]
    fn grounding_guard_referral_and_authority_to_choose_approve_or_decide() {
        // 1. Deposit with third party silent on who chooses (Clause 11 regression, Japanese & English)
        let ja_deposit = "乙は分析用の計算手順書を四半期ごとに第三者機関に預託する。乙が業務を停止してから六十暦日を経過し、かつ乙が書面で承諾したときに限り、甲は預託物の交付を受けることができる。";
        let reg_ja = clause_evidence("11", "計算手順書の預託", ja_deposit, true).unwrap();

        // Notice C11.S2 grants consent (`承諾`) for release, NOT choice (`選定`) of the third party!
        let ungrounded_choice_ja = note_json(
            "11",
            "high",
            "第三者機関の選定が乙に委ねられ、その名称、預託の範囲及び費用負担が定められていないため、甲が預託の実在を検証できないおそれがある。",
            "第三者機関は甲乙双方が書面で合意して定める。",
            &["C11.S1", "C11.S2"],
        );
        let err = render_note(
            &ungrounded_choice_ja,
            "11",
            &reg_ja,
            ja_deposit,
            ReviewLanguage::Japanese,
            true,
        )
        .unwrap_err();
        assert!(err.contains("who may choose, approve or decide"));

        // Grounded omission about selection passes:
        let omission_choice_ja = note_json(
            "11",
            "high",
            "第三者機関の選定方法、名称、預託の範囲及び費用負担が定められていないため、甲が預託の実在と対象内容を検証できないおそれがある。",
            "第三者機関は甲乙双方が書面で合意して定める。",
            &["C11.S1", "C11.S2"],
        );
        assert!(
            render_note(
                &omission_choice_ja,
                "11",
                &reg_ja,
                ja_deposit,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );

        // Actual grant of release-consent authority in C11.S2 passes:
        let express_consent_ja = note_json(
            "11",
            "high",
            "交付に乙の書面承諾を要する条件があるため、業務停止中の乙が承諾せず交付を受けられないおそれがある。",
            "客観的な業務停止事実のみで交付を受けられるよう改める。",
            &["C11.S2"],
        );
        assert!(
            render_note(
                &express_consent_ja,
                "11",
                &reg_ja,
                ja_deposit,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );

        // Actual grant of choice authority passes (Japanese & English):
        let ja_grant = "乙は自ら選定する第三者機関に計算手順書を預託する。";
        let reg_ja_grant = clause_evidence("11", "計算手順書の預託", ja_grant, true).unwrap();
        let granted_choice_ja = note_json(
            "11",
            "high",
            "第三者機関の選定が乙に委ねられているため、中立性や保管水準を甲が確認できないおそれがある。",
            "第三者機関は甲乙の合意で選定する。",
            &["C11.S1"],
        );
        assert!(
            render_note(
                &granted_choice_ja,
                "11",
                &reg_ja_grant,
                ja_grant,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );

        let en_silent =
            "The Supplier shall deposit the runbook quarterly with a third-party escrow agent.";
        let reg_en_silent = clause_evidence("11", "Escrow", en_silent, false).unwrap();
        let ungrounded_en = note_json(
            "11",
            "high",
            "The Supplier chooses the third-party escrow agent, leaving reliability unchecked.",
            "Require mutual written agreement on the escrow agent.",
            &["C11.S1"],
        );
        assert!(
            render_note(
                &ungrounded_en,
                "11",
                &reg_en_silent,
                en_silent,
                ReviewLanguage::English,
                true
            )
            .is_err()
        );
        let omission_en = note_json(
            "11",
            "high",
            "The clause does not specify who chooses the third-party escrow agent.",
            "Require mutual written agreement on the escrow agent.",
            &["C11.S1"],
        );
        assert!(
            render_note(
                &omission_en,
                "11",
                &reg_en_silent,
                en_silent,
                ReviewLanguage::English,
                true
            )
            .is_ok()
        );

        let en_grant = "The Supplier shall deposit the runbook with a third-party agent selected by the Supplier.";
        let reg_en_grant = clause_evidence("11", "Escrow", en_grant, false).unwrap();
        assert!(
            render_note(
                &ungrounded_en,
                "11",
                &reg_en_grant,
                en_grant,
                ReviewLanguage::English,
                true
            )
            .is_ok()
        );

        // 2. Approval authority: silence vs express grant
        let ungrounded_approval_en = note_json(
            "11",
            "high",
            "Release of the deposit requires the Supplier's written approval.",
            "Allow objective release triggers.",
            &["C11.S1"],
        );
        assert!(
            render_note(
                &ungrounded_approval_en,
                "11",
                &reg_en_silent,
                en_silent,
                ReviewLanguage::English,
                true
            )
            .is_err()
        );
        let en_approval_grant =
            "The Customer may obtain the deposit only with the Supplier's written approval.";
        let reg_en_app = clause_evidence("11", "Escrow", en_approval_grant, false).unwrap();
        assert!(
            render_note(
                &ungrounded_approval_en,
                "11",
                &reg_en_app,
                en_approval_grant,
                ReviewLanguage::English,
                true
            )
            .is_ok()
        );

        // 3. Decision authority: referral vs silence vs express grant
        let ja_referral = "紛争はまず供給者の代表取締役に付託する。";
        let reg_ref = clause_evidence("18", "紛争処理", ja_referral, true).unwrap();
        let bad_ref = note_json(
            "18",
            "high",
            "紛争の第一次的判断が供給者の代表取締役に委ねられている。",
            "双方の責任者に同時に付託する。",
            &["C18.S1"],
        );
        let ref_err = render_note(
            &bad_ref,
            "18",
            &reg_ref,
            ja_referral,
            ReviewLanguage::Japanese,
            true,
        )
        .unwrap_err();
        assert!(ref_err.contains("referral or reporting"));

        let ja_decide_grant = "紛争は供給者の代表取締役が裁定する。";
        let reg_dec = clause_evidence("18", "紛争処理", ja_decide_grant, true).unwrap();
        assert!(
            render_note(
                &bad_ref,
                "18",
                &reg_dec,
                ja_decide_grant,
                ReviewLanguage::Japanese,
                true
            )
            .is_ok()
        );
    }

    #[test]
    fn corpus_reference_spans_verify_and_inline_corpus_ids_are_rejected() {
        let clause_text = "個人データの漏えい時は速やかに甲へ通知する。";
        let mut reg = clause_evidence("1", "漏えい通知", clause_text, true).unwrap();

        let corpus_doc = crate::review::corpus::CorpusDocument::build(
            "S01".to_owned(),
            "個人情報取扱基準".to_owned(),
            "漏えい発覚から72時間以内に書面で報告しなければならない。".to_owned(),
        )
        .unwrap();
        reg.merge_reference_spans(corpus_doc.to_retrieved_source(), &corpus_doc.spans);
        reg.merge_reference_spans(corpus_doc.to_retrieved_source(), &corpus_doc.spans); // deduplicated
        assert_eq!(reg.spans.len(), 2);

        // Inline S01.P1 or R02.P3 in prose must be rejected!
        for bad_inline in [
            "基準S01.P1の72時間上限が契約条文に明記されていない。",
            "基準Ｒ０２．Ｐ３に照らして期限が不明確である。",
        ] {
            let bad = note_json(
                "1",
                "high",
                bad_inline,
                "72時間以内の通知義務を明記する。",
                &["C01.S1", "S01.P1"],
            );
            let err = render_note(&bad, "1", &reg, clause_text, ReviewLanguage::Japanese, true)
                .unwrap_err();
            assert_eq!(err, "put all citations in evidence_ids");
        }

        // Unretrieved S02.P1 must be rejected!
        let unretrieved = note_json(
            "1",
            "high",
            "通知期限が速やかにとしか定められていない。",
            "72時間以内の書面通知を定める。",
            &["C01.S1", "S02.P1"],
        );
        assert!(
            render_note(
                &unretrieved,
                "1",
                &reg,
                clause_text,
                ReviewLanguage::Japanese,
                true
            )
            .is_err()
        );

        // Proper citation in evidence_ids citing both C01.S1 and S01.P1 passes and renders both!
        let good = note_json(
            "1",
            "high",
            "通知期限が速やかにとしか定められておらず、72時間以内の書面報告基準を満たさないおそれがある。",
            "発覚から72時間以内に書面で報告する義務を定める。",
            &["C01.S1", "S01.P1"],
        );
        let rendered = render_note(
            &good,
            "1",
            &reg,
            clause_text,
            ReviewLanguage::Japanese,
            true,
        )
        .unwrap();
        assert_eq!(rendered.citations.len(), 2);
        assert_eq!(rendered.citations[0].id, "C01.S1");
        assert_eq!(rendered.citations[1].id, "S01.P1");
        assert_eq!(rendered.citations[1].source_id, "S01");
        assert!(rendered.body.contains("[C01.S1] [S01.P1]"));
    }

    #[test]
    fn rubric_acronyms_guard_toggles_and_forbid_phrases_take_effect() {
        let ja_text = "乙は認証基盤を運用し、第三者機関に手順書を預託する。";
        let reg_ja = clause_evidence("2", "認証と預託", ja_text, true).unwrap();

        // Without custom rubric, mixed-case `eIDAS` and `k8s` are rejected as stray Latin words.
        let with_custom_terms = note_json(
            "2",
            "high",
            "eIDAS準拠およびk8s基盤の監査証跡要件と、第三者機関の選定権限が乙に委ねられている。",
            "監査要件と双方合意による選定を明記する。",
            &["C02.S1"],
        );
        assert!(
            render_note(
                &with_custom_terms,
                "2",
                &reg_ja,
                ja_text,
                ReviewLanguage::Japanese,
                true
            )
            .is_err()
        );

        // Rubric allowing `eIDAS` + `k8s` and disabling `require_express_authority` permits it!
        let mut rubric = Rubric {
            allowed_acronyms: vec!["eIDAS".to_owned(), "k8s".to_owned()],
            ..Rubric::default()
        };
        rubric.guards.require_express_authority = false;
        rubric.guards.forbid_phrases = vec!["絶対安全".to_owned()];

        assert!(
            render_note_with_rubric(
                &with_custom_terms,
                "2",
                &reg_ja,
                ja_text,
                ReviewLanguage::Japanese,
                Some(&rubric),
            )
            .is_ok()
        );

        // `forbid_phrases` rejects forbidden substring with actionable message.
        let forbidden = note_json(
            "2",
            "medium",
            "絶対安全とはいえない運用体制となっている。",
            "監査基準を定める。",
            &["C02.S1"],
        );
        let f_err = render_note_with_rubric(
            &forbidden,
            "2",
            &reg_ja,
            ja_text,
            ReviewLanguage::Japanese,
            Some(&rubric),
        )
        .unwrap_err();
        assert!(f_err.contains("絶対安全"), "err={f_err}");
    }

    #[test]
    fn policy_cannot_supply_a_missing_contractual_term() {
        let silent = "The Customer indemnifies the Supplier for third-party claims.";
        let express = "The Customer's indemnity applies without any liability cap.";
        let policy = crate::review::corpus::CorpusDocument::build(
            "S01".into(),
            "Policy".into(),
            express.into(),
        )
        .unwrap();
        let check = |text: &str, ids: &[&str], issue: &str| {
            let mut reg = clause_evidence("1", "Indemnity", text, false).unwrap();
            reg.merge_reference_spans(policy.to_retrieved_source(), &policy.spans);
            let args = note_json("1", "high", issue, "Define a limit.", ids);
            render_note(&args, "1", &reg, text, ReviewLanguage::English, true)
        };
        let issue = "The indemnity is uncapped.";
        let mixed = &["C01.S1", "S01.P1"];
        assert!(check(silent, &["C01.S1"], issue).is_err());
        assert!(check(silent, mixed, issue).is_err());
        assert!(check(silent, &["S01.P1"], issue).is_err());
        assert!(check(express, &["C01.S1"], issue).is_ok());
        assert!(
            check(
                silent,
                mixed,
                "The clause leaves the cap unclear compared with the policy."
            )
            .is_ok()
        );
    }
}
