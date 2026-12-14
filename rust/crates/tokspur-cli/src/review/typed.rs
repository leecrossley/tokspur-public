//! Schema 2 lives alongside the original note projection. Both are revalidated on resume.
use super::{ledger::*, session::*, *};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const CATEGORIES: [&str; 6] = [
    "regulatory_compliance",
    "liability_and_indemnity",
    "payment_and_pricing",
    "ip_and_confidentiality",
    "termination_and_remedies",
    "operations_and_governance",
];
pub(super) const SEVERITIES: [&str; 3] = ["high", "medium", "low"];

pub(super) fn get<'a>(j: &'a Json, k: &str) -> Option<&'a Json> {
    j.find(k).ok().flatten()
}
pub(super) fn string<'a>(j: &'a Json, k: &str) -> Option<&'a str> {
    get(j, k).and_then(json_str)
}
pub(super) fn number(j: &Json, k: &str) -> Option<u64> {
    get(j, k)?.unsigned_integer().ok()
}
pub(super) fn list<'a>(j: &'a Json, k: &str) -> Option<&'a [Json]> {
    get(j, k)?.array().ok().map(Vec::as_slice)
}
pub(super) fn set(j: &mut Json, k: &str, v: Json) {
    if let Json::Object(fields) = j {
        if let Some((_, old)) = fields.iter_mut().find(|(key, _)| key == k.as_bytes()) {
            *old = v
        } else {
            fields.push((k.as_bytes().to_vec(), v));
        }
    }
}
pub(super) fn encode(j: &Json) -> Result<String, String> {
    String::from_utf8(j.dump().map_err(|_| "review JSON exceeds limits")?)
        .map_err(|_| "invalid review UTF-8".into())
}
// Checkpoints sort object keys on disk. Use the same canonical order for
// receipt comparisons, verification cache inputs and immutable repair rows.
pub(super) fn canonical(mut j: Json) -> Json {
    fn sort(v: &mut Json) {
        match v {
            Json::Object(fields) => {
                fields.sort_by(|a, b| a.0.cmp(&b.0));
                for (_, child) in fields {
                    sort(child)
                }
            }
            Json::Array(items) => items.iter_mut().for_each(sort),
            _ => {}
        }
    }
    sort(&mut j);
    j
}
fn invalid() -> CliError {
    CliError::Validation("invalid schema-2 ledger checkpoint".into())
}

#[derive(Default)]
pub(super) struct State {
    pub enabled: bool,
    pub script_schema: u64,
    pub mode: String,
    pub schedule: String,
    pub replay: Option<u64>,
    pub reason: String,
    pub previous: Option<u64>,
    pub requests: u64,
    pub tokens: u64,
    pub repairs: u64,
    pub repair_tokens: u64,
    pub elapsed_ms: u64,
    pub cache: BTreeMap<String, Json>,
    pub records: BTreeMap<String, Json>,
    pub disputes: BTreeMap<String, u64>,
    // Canonical, complete rows protected by an earlier inline verdict.
    pub protected: BTreeMap<String, Json>,
    // Before source scoping, completed notes could use names anywhere in
    // the agreement or retrieved corpus. Keep this only until inputs change.
    pub legacy_sources: BTreeSet<String>,
    // Transient. Validate old receipts before deriving the exact branch set.
    pub restoring_legacy_links: bool,
    pub dependencies: BTreeMap<String, Json>,
}
impl State {
    pub fn json(&self) -> Json {
        let map = |m: &BTreeMap<String, Json>| {
            Json::Object(
                m.iter()
                    .map(|(k, v)| (k.as_bytes().to_vec(), v.clone()))
                    .collect(),
            )
        };
        Json::new_object([
            ("script_schema", Json::integer(self.script_schema)),
            ("mode", Json::from(self.mode.as_str())),
            ("schedule", Json::from(self.schedule.as_str())),
            (
                "replayed_tokens",
                self.replay.map_or(Json::Null, Json::integer),
            ),
            ("fallback", Json::from(self.reason.as_str())),
            (
                "previous_clean_prompt_tokens",
                self.previous.map_or(Json::Null, Json::integer),
            ),
            ("verifier_requests", Json::integer(self.requests)),
            ("verifier_tokens_total", Json::integer(self.tokens)),
            ("repair_requests", Json::integer(self.repairs)),
            ("repair_tokens_total", Json::integer(self.repair_tokens)),
            ("elapsed_ms", Json::integer(self.elapsed_ms)),
            ("cache", map(&self.cache)),
            ("records", map(&self.records)),
            ("protected_findings", map(&self.protected)),
            (
                "legacy_source_scope",
                Json::Array(
                    self.legacy_sources
                        .iter()
                        .map(|id| Json::from(id.as_str()))
                        .collect(),
                ),
            ),
            ("contract_refs", map(&self.dependencies)),
            (
                "disputes",
                Json::Object(
                    self.disputes
                        .iter()
                        .map(|(k, v)| (k.as_bytes().to_vec(), Json::integer(*v)))
                        .collect(),
                ),
            ),
        ])
    }
    pub fn load(doc: &Json) -> Result<Self, CliError> {
        if get(doc, "ledger_schema").is_none() {
            if get(doc, "ledger_state").is_some() {
                return Err(invalid());
            }
            return Ok(Self::default());
        }
        if number(doc, "ledger_schema") != Some(2) {
            return Err(invalid());
        }
        let j = get(doc, "ledger_state").ok_or_else(invalid)?;
        let map = |k| -> Result<BTreeMap<String, Json>, CliError> {
            get(j, k)
                .ok_or_else(invalid)?
                .object()
                .map_err(|_| invalid())?
                .iter()
                .map(|(key, v)| {
                    Ok((
                        std::str::from_utf8(key).map_err(|_| invalid())?.to_owned(),
                        v.clone(),
                    ))
                })
                .collect()
        };
        let n = |k| number(j, k).ok_or_else(invalid);
        let mode = string(j, "mode").ok_or_else(invalid)?;
        let schedule = string(j, "schedule").ok_or_else(invalid)?;
        let script_schema = match get(j, "script_schema") {
            None => 1, // Original schema-2 sessions exempted JIS X 0213 as well.
            Some(v) => v.unsigned_integer().map_err(|_| invalid())?,
        };
        if !matches!(script_schema, 1 | 2)
            || !matches!(mode, "off" | "deferred" | "auto" | "audit")
            || !matches!(schedule, "off" | "probe" | "inline" | "deferred")
            || (mode == "off") != (schedule == "off")
            || (matches!(mode, "audit" | "deferred") && schedule != "deferred")
        {
            return Err(invalid());
        }
        let disputes: BTreeMap<String, u64> = map("disputes")?
            .into_iter()
            .map(|(k, v)| {
                Ok((
                    k,
                    v.unsigned_integer()
                        .ok()
                        .filter(|n| *n <= 2)
                        .ok_or_else(invalid)?,
                ))
            })
            .collect::<Result<_, CliError>>()?;
        let records = map("records")?;
        let protected = if get(j, "protected_findings").is_some() {
            map("protected_findings")?
        } else {
            BTreeMap::new()
        };
        for (id, saved) in &protected {
            let rows = saved.array().map_err(|_| invalid())?;
            if mode != "auto"
                || disputes.get(id).copied().unwrap_or(0) == 0
                || rows.is_empty()
                || rows.len() > 6
                || rows.iter().any(|f| f.object().is_err())
            {
                return Err(invalid());
            }
        }
        let legacy_sources = match get(j, "legacy_source_scope") {
            None => records.keys().cloned().collect(),
            Some(ids) => ids
                .array()
                .map_err(|_| invalid())?
                .iter()
                .map(|v| {
                    json_str(v)
                        .filter(|id| records.contains_key(*id))
                        .map(str::to_owned)
                        .ok_or_else(invalid)
                })
                .collect::<Result<_, _>>()?,
        };
        Ok(Self {
            enabled: true,
            protected,
            legacy_sources,
            restoring_legacy_links: get(j, "legacy_source_scope").is_none(),
            script_schema,
            mode: mode.into(),
            schedule: schedule.into(),
            previous: number(j, "previous_clean_prompt_tokens"),
            replay: number(j, "replayed_tokens"),
            reason: string(j, "fallback").unwrap_or_default().into(),
            requests: n("verifier_requests")?,
            tokens: n("verifier_tokens_total")?,
            repairs: n("repair_requests")?,
            repair_tokens: n("repair_tokens_total")?,
            elapsed_ms: n("elapsed_ms")?,
            cache: map("cache")?,
            records,
            dependencies: map("contract_refs")?,
            disputes,
        })
    }
    pub fn observe(&mut self, cached: Option<u64>, repetition_retry: bool) {
        if repetition_retry {
            return;
        }
        let Some(previous) = self.previous.take() else {
            return;
        };
        if self.schedule != "inline" {
            return;
        }
        self.replay = cached.map(|c| previous.saturating_sub(c));
        if self.replay.is_none_or(|v| v > 512) {
            self.schedule = "deferred".into();
            self.reason = if cached.is_none() {
                "missing_usage"
            } else {
                "prefix_evicted"
            }
            .into();
        }
    }
    pub fn pending(&self) -> bool {
        self.records
            .values()
            .any(|v| string(v, "status") == Some("pending"))
    }
    pub fn forget(&mut self, id: &str) {
        self.protected.remove(id);
        self.legacy_sources.remove(id);
        self.records.remove(id);
        self.disputes.remove(id);
        self.dependencies.remove(id);
    }
}
pub(super) fn configure(s: &mut SessionState, mode: &str) -> Result<(), CliError> {
    s.typed.enabled = true;
    s.typed.script_schema = 2;
    s.typed.mode = mode.into();
    s.typed.schedule = match mode {
        "off" => "off",
        "audit" | "deferred" => "deferred",
        _ => "probe",
    }
    .into();
    let Json::Array(tools) = &mut s.tools else {
        return Err(invalid());
    };
    let save = tools
        .iter_mut()
        .find(|t| get(t, "function").and_then(|f| string(f, "name")) == Some("save_note"))
        .ok_or_else(invalid)?;
    *save = parse_json(include_bytes!("save_note.json")).map_err(|_| invalid())?;
    let msg = s.messages.first_mut().ok_or_else(invalid)?;
    let mut prompt = string(msg, "content")
        .ok_or_else(invalid)?
        .replace("evidence_ids", "contract_span_ids")
        .replace(" with risk low", "");
    prompt.push_str("\nFor each finding specify severity, category and contract_posture. Use express_term for an actual term or omission for a missing protection. Always cite the primary clause in contract_span_ids. Other supplied C spans are related contractual evidence. Cite external policy or statute spans only in reference_span_ids, otherwise supply []. Return clause_id and findings. Risk is derived by the client.");
    set(msg, "content", Json::from(prompt.as_str()));
    Ok(())
}

// Contract IDs are decimal, whereas every authorised external source starts with a letter.
pub(super) fn internal(id: &str) -> bool {
    parse_positive_clause_number(id).is_some()
}
fn mentions(text: &str, reference: &str) -> bool {
    text.match_indices(reference).any(|(i, _)| {
        !text[..i].ends_with(|c: char| c.is_ascii_alphanumeric())
            && !text[i + reference.len()..].starts_with(|c: char| {
                c.is_ascii_digit()
                    || c == '.'
                        && text[i + reference.len() + 1..].starts_with(|c: char| c.is_ascii_digit())
            })
    })
}
fn related(
    clauses: &[ClauseInput],
    c: &ClauseInput,
    ja: bool,
    legacy: bool,
) -> Result<Vec<ClauseRegistry>, CliError> {
    let normalise = |text: &str| super::locators::normalise_links(text, legacy).to_lowercase();
    let text = normalise(&c.text);
    let articles: BTreeSet<_> = text
        .match_indices('第')
        .filter_map(|(i, _)| super::locators::article(&text[i..]))
        .collect();
    let mut out = Vec::new();
    let mut used = 0usize;
    for other in clauses {
        if c.id == other.id {
            continue;
        }
        let title = normalise(&other.title);
        let mut parts = title.split_whitespace();
        let first = parts.next().unwrap_or_default();
        let number = match first {
            "clause" | "article" | "section" => parts.next().unwrap_or_default(),
            _ => first,
        }
        .trim_end_matches('.');
        let locator = if number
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
            &other.id
        };
        let base = format!("第{locator}条");
        let target = super::locators::article(first).unwrap_or(&base);
        let explicit = (if legacy {
            text.contains(&base)
        } else {
            articles.contains(target)
        }) || ((legacy || target == base)
            && (mentions(&text, &format!("clause {locator}"))
                || mentions(&text, &format!("article {locator}"))
                || mentions(&text, &format!("section {locator}"))));
        let definitions = title.contains("definitions")
            || title.contains("defined terms")
            || title.contains("定義");
        if !(definitions || explicit) {
            continue;
        }
        used = used.saturating_add(other.text.len());
        if used > 32768 || out.len() >= 8 {
            return Err(CliError::Validation(
                "related clauses exceed the review evidence budget".into(),
            ));
        }
        out.push(
            clause_evidence(&other.id, &other.title, &other.text, ja)
                .map_err(CliError::Validation)?,
        );
    }
    Ok(out)
}
pub(super) fn attach(
    reg: &mut ClauseRegistry,
    clauses: &[ClauseInput],
    c: &ClauseInput,
    ja: bool,
) -> Result<Json, CliError> {
    attach_for_restore(reg, clauses, c, ja, false)
}

pub(super) fn attach_for_restore(
    reg: &mut ClauseRegistry,
    clauses: &[ClauseInput],
    c: &ClauseInput,
    ja: bool,
    legacy: bool,
) -> Result<Json, CliError> {
    let mut receipts = vec![];
    for item in related(clauses, c, ja, legacy)? {
        receipts.push(Json::new_object([
            ("clause_id", Json::from(item.clause_id.as_str())),
            ("text_sha256", Json::from(item.clause_sha256.as_str())),
            (
                "title_sha256",
                Json::from(sha256_hex(item.title.as_bytes()).as_str()),
            ),
            (
                "span_ids",
                Json::Array(
                    item.spans
                        .iter()
                        .map(|v| Json::from(v.id.as_str()))
                        .collect(),
                ),
            ),
        ]));
        reg.merge_reference_spans(
            RetrievedSource {
                source_id: item.clause_id,
                title: item.title,
                text: item.clause_text,
                text_sha256: item.clause_sha256,
            },
            &item.spans,
        );
    }
    Ok(canonical(Json::Array(receipts)))
}

// Count occurrences, not just membership. One row cannot discharge two
// identical protected findings. Object keys are canonical at both boundaries.
pub(super) fn preserves<'a>(items: &[Json], kept: impl Iterator<Item = &'a Json>) -> bool {
    let mut available: Vec<_> = items.iter().collect();
    for row in kept {
        let Some(i) = available.iter().position(|v| *v == row) else {
            return false;
        };
        available.swap_remove(i);
    }
    true
}

pub(super) fn validate(
    args: &Json,
    s: &SessionState,
    c: &ClauseInput,
    registry: &ClauseRegistry,
    reopen_consent: Option<&mut bool>,
) -> Result<RenderedLedgerNote, String> {
    if args
        .object()
        .map_err(|_| "expected save_note object")?
        .len()
        != 2
        || string(args, "clause_id") != Some(&c.id)
    {
        return Err("Supply only the current clause_id and findings.".into());
    }
    let items = list(args, "findings")
        .filter(|items| items.len() <= 6)
        .ok_or("Supply up to six findings.")?;
    if let Some(kept) = s.typed.protected.get(&c.id)
        && !preserves(
            items,
            kept.array()
                .map_err(|_| "invalid protected findings")?
                .iter(),
        )
    {
        return Err(
            "Preserve each non-disputed finding unchanged. Only correct or drop disputed findings."
                .into(),
        );
    }
    // Only reloading an existing note can use its old scope. A newly
    // submitted draft or repair must always pass the current rules.
    let legacy = reopen_consent.is_some() && s.typed.legacy_sources.contains(&c.id);
    let mut risk = 2;
    let mut projected = Vec::new();
    for (i, f) in items.iter().enumerate() {
        let bad = || {
            format!(
                "Finding {i} requires severity, category, contract_posture, contract_span_ids, reference_span_ids, issue and replacement."
            )
        };
        let severity = string(f, "severity").ok_or_else(bad)?;
        risk = risk.min(
            SEVERITIES
                .iter()
                .position(|x| *x == severity)
                .ok_or_else(bad)?,
        );
        if f.object().map_err(|_| bad())?.len() != 7
            || !CATEGORIES.contains(&string(f, "category").ok_or_else(bad)?)
            || !matches!(
                string(f, "contract_posture"),
                Some("express_term" | "omission")
            )
        {
            return Err(bad());
        }
        let contract = list(f, "contract_span_ids").ok_or_else(bad)?;
        let external = list(f, "reference_span_ids").ok_or_else(bad)?;
        let mut primary = false;
        let mut ids = Vec::new();
        let mut cited_refs = Vec::new();
        for (spans, kind) in [(contract, true), (external, false)] {
            for id in spans {
                let span = registry
                    .spans
                    .iter()
                    .find(|v| Some(v.id.as_str()) == json_str(id))
                    .ok_or_else(|| format!("Finding {i} cites unknown evidence."))?;
                if (registry.tier(span) != SpanTier::External) != kind {
                    return Err(format!("Finding {i} mixes contract and reference sources."));
                }
                primary |= registry.tier(span) == SpanTier::Primary;
                if !kind {
                    cited_refs.push(span);
                }
                ids.push(id.clone());
            }
        }
        if !primary {
            return Err(format!("Finding {i} must cite the primary clause."));
        }
        let issue = string(f, "issue").ok_or_else(bad)?;
        let replacement = string(f, "replacement").ok_or_else(bad)?;
        if s.language
            .for_clause(parse_positive_clause_number(&c.id).ok_or_else(bad)?)
            == ClauseLanguage::Japanese
        {
            for ch in issue
                .chars()
                .chain(replacement.chars())
                .filter(|c| super::locators::simplified(*c, s.typed.script_schema))
            {
                let cited = cited_refs
                    .iter()
                    .any(|span| span.quote.contains(ch) || span.label.contains(ch));
                let related = registry.extra_sources.iter().any(|v| {
                    if legacy || internal(&v.source_id) {
                        v.text.contains(ch) || v.title.contains(ch)
                    } else {
                        v.title.contains(ch)
                            && cited_refs.iter().any(|span| span.clause_id == v.source_id)
                    }
                });
                if !c.text.contains(ch)
                    && !c.title.contains(ch)
                    && !cited
                    && !related
                    && !(legacy
                        && s.clauses
                            .iter()
                            .any(|v| v.text.contains(ch) || v.title.contains(ch)))
                    && !s
                        .rubric
                        .as_ref()
                        .is_some_and(|r| encode(&r.to_json()).is_ok_and(|v| v.contains(ch)))
                {
                    return Err(format!(
                        "Finding {i} contains an unsupported Simplified Chinese character ({ch}). Use Japanese orthography."
                    ));
                }
            }
        }
        projected.push(Json::new_object([
            ("issue", Json::from(issue)),
            ("replacement", Json::from(replacement)),
            ("evidence_ids", Json::Array(ids)),
        ]));
    }
    let legacy = Json::new_object([
        ("clause_id", Json::from(c.id.as_str())),
        ("risk", Json::from(SEVERITIES[risk])),
        ("findings", Json::Array(projected)),
    ]);
    render_ledger_json(
        &legacy,
        &c.id,
        registry,
        &c.text,
        s.language,
        s.rubric.as_ref(),
        reopen_consent,
    )
}

#[derive(Clone, Copy)]
struct Candidate {
    severity: usize,
    uncertain: bool,
    posture: usize,
    category: usize,
    sources: usize,
    clause: usize,
    finding: usize,
}

fn top_three(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    let mut selected = Vec::new();
    let mut appearances = BTreeMap::new();
    // Repeat a clause only after peers of equal severity, confidence,
    // posture and category have had a turn. Low risk never displaces high.
    while selected.len() < 3 {
        let Some((idx, _)) = candidates.iter().enumerate().min_by_key(|(_, c)| {
            (
                c.severity,
                c.uncertain,
                c.posture,
                c.category,
                appearances.get(&c.clause).copied().unwrap_or(0),
                Reverse(c.sources),
                c.clause,
                c.finding,
            )
        }) else {
            break;
        };
        let winner = candidates.swap_remove(idx);
        *appearances.entry(winner.clause).or_insert(0usize) += 1;
        selected.push(winner);
    }
    selected
}

pub(super) fn report(s: &SessionState) -> Result<(Json, String), CliError> {
    let mut notes = Vec::new();
    let mut md = String::new();
    let mut ranks = Vec::new();
    let mut counts = BTreeMap::<String, u64>::new();
    let priority = s
        .rubric
        .as_ref()
        .map(|r| r.category_priority.as_slice())
        .unwrap_or_default();
    for (ord, saved) in s.notes.iter().enumerate() {
        let SavedNote::Ledger { note, .. } = saved else {
            return Err(invalid());
        };
        let record = s.typed.records.get(&note.clause_id).ok_or_else(invalid)?;
        let status = string(record, "status").ok_or_else(invalid)?;
        let mut items = list(get(record, "args").ok_or_else(invalid)?, "findings")
            .ok_or_else(invalid)?
            .to_vec();
        let mut obj = saved.to_notes_json();
        let mut body = note.body.clone();
        for (i, item) in items.iter_mut().enumerate() {
            let verdict = list(record, "verdicts").and_then(|v| v.get(i));
            let state = verdict.and_then(|v| string(v, "verdict")).unwrap_or(status);
            *counts.entry(state.into()).or_default() += 1;
            let severity = string(item, "severity").ok_or_else(invalid)?;
            let sev = SEVERITIES
                .iter()
                .position(|v| *v == severity)
                .ok_or_else(invalid)?;
            let category = string(item, "category").ok_or_else(invalid)?;
            let cat = priority
                .iter()
                .position(|v| v == category)
                .unwrap_or_else(|| {
                    priority.len() + CATEGORIES.iter().position(|v| *v == category).unwrap_or(6)
                });
            let refs = list(item, "reference_span_ids")
                .ok_or_else(invalid)?
                .iter()
                .filter_map(|r| json_str(r)?.split_once('.').map(|pair| pair.0))
                .collect::<BTreeSet<_>>()
                .len();
            let posture = usize::from(string(item, "contract_posture") == Some("omission"))
                + 2 * usize::from(refs == 0);
            let id = format!(
                "C{:02}.F{}",
                parse_positive_clause_number(&note.clause_id).ok_or_else(invalid)?,
                i + 1
            );
            if !matches!(state, "disputed" | "pending") {
                ranks.push(Candidate {
                    severity: sev,
                    uncertain: state == "inconclusive",
                    posture,
                    category: cat,
                    sources: refs,
                    clause: ord,
                    finding: i,
                });
            }
            let badge = match state {
                "disputed" => "[要確認] [disputed] ",
                "pending" => "[pending] ",
                "inconclusive" => "[inconclusive] ",
                _ => "",
            };
            let issue = string(item, "issue").ok_or_else(invalid)?.trim();
            body = body.replacen(
                &format!("- {issue} "),
                &format!("- {badge}{id} · {severity} · {category} — {issue} "),
                1,
            );
            set(item, "id", Json::from(id.as_str()));
            set(item, "priority_rank", Json::Null);
            set(
                item,
                "verification",
                Json::new_object([
                    ("status", Json::from(state)),
                    (
                        "reason",
                        verdict
                            .and_then(|v| get(v, "reason"))
                            .cloned()
                            .unwrap_or(Json::Null),
                    ),
                ]),
            );
        }
        set(&mut obj, "findings", Json::Array(items));
        set(&mut obj, "body", Json::from(body.as_str()));
        set(
            &mut obj,
            "verification",
            Json::new_object([("status", Json::from(status))]),
        );
        notes.push(obj);
        md.push_str(&body);
        md.push_str("\n\n");
    }
    let mut selected = Vec::new();
    for candidate in top_three(ranks) {
        let Json::Object(fields) = &mut notes[candidate.clause] else {
            return Err(invalid());
        };
        let Some((_, Json::Array(items))) = fields.iter_mut().find(|(k, _)| k == b"findings")
        else {
            return Err(invalid());
        };
        let item = items.get_mut(candidate.finding).ok_or_else(invalid)?;
        set(
            item,
            "priority_rank",
            Json::integer(selected.len() as u64 + 1),
        );
        selected.push(item.clone());
    }
    if !selected.is_empty() {
        let mut preface = String::from(if s.language == ReviewLanguage::Japanese {
            "## 最優先修正事項\n\n"
        } else {
            "## Top priorities\n\n"
        });
        for (rank, f) in selected.iter().enumerate() {
            let badge = if get(f, "verification").and_then(|v| string(v, "status"))
                == Some("inconclusive")
            {
                "[inconclusive] "
            } else {
                ""
            };
            preface.push_str(&format!(
                "{}. {badge}{} — {}\n   {}\n",
                rank + 1,
                string(f, "id").ok_or_else(invalid)?,
                string(f, "issue").ok_or_else(invalid)?,
                string(f, "replacement").ok_or_else(invalid)?
            ))
        }
        md = format!("{preface}\n{md}");
    }
    let out = Json::new_object([
        ("schema", Json::integer(2)),
        ("mode", Json::from(s.mode.as_str())),
        ("language", Json::from(s.language.as_str())),
        (
            "verification",
            Json::new_object([
                ("schedule", Json::from(s.typed.schedule.as_str())),
                (
                    "counts",
                    Json::Object(
                        counts
                            .into_iter()
                            .map(|(k, v)| (k.into_bytes(), Json::integer(v)))
                            .collect(),
                    ),
                ),
            ]),
        ),
        ("priorities", Json::Array(selected)),
        ("clauses", Json::Array(notes)),
    ]);
    Ok((out, md))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_retry_leaves_the_next_ordinary_cache_measurement_armed() {
        for (cached, reason) in [
            (Some(488), ""),
            (Some(487), "prefix_evicted"),
            (None, "missing_usage"),
        ] {
            let mut state = State {
                previous: Some(1000),
                schedule: "inline".into(),
                ..State::default()
            };
            for exempt in [None, Some(0)] {
                state.observe(exempt, true);
                assert_eq!(state.previous, Some(1000));
                assert_eq!(state.schedule, "inline");
            }
            state.observe(cached, false);
            assert_eq!(state.previous, None);
            assert_eq!(state.reason, reason);
            assert_eq!(state.schedule == "inline", reason.is_empty());
        }
    }

    #[test]
    fn protected_rows_preserve_multiplicity() {
        let kept = [Json::from("a"), Json::from("a")];
        assert!(!preserves(&[Json::from("a"), Json::from("b")], kept.iter()));
        assert!(preserves(&kept, kept.iter()));
    }

    #[test]
    fn related_articles_include_only_the_named_branch_and_definitions() {
        let clause = |id: &str, title: &str, text: &str| ClauseInput {
            id: id.into(),
            title: title.into(),
            text: text.into(),
            text_sha256: sha256_hex(text.as_bytes()),
            provenance: None,
        };
        let clauses = [
            clause("2", "第三条（通知）", "通知を行う。"),
            clause("3", "第三条の二（報告）", "報告を行う。"),
            clause("4", "定義", "次のとおりとする。"),
        ];
        for (source, expected) in [
            ("第三条", "2"),
            ("第３条の２", "3"),
            ("第三条の二第一項", "3"),
        ] {
            let c = clause("1", "確認", source);
            let links = related(&clauses, &c, true, false).unwrap();
            assert_eq!(
                links
                    .iter()
                    .map(|r| r.clause_id.as_str())
                    .collect::<Vec<_>>(),
                [expected, "4"]
            );
        }
    }

    #[test]
    fn top_three_respects_risk_before_diversity_and_count_before_ordinal() {
        let a = Candidate {
            severity: 0,
            uncertain: false,
            posture: 0,
            category: 1,
            sources: 1,
            clause: 1,
            finding: 0,
        };
        let result = top_three(vec![
            Candidate {
                severity: 2,
                clause: 0,
                ..a
            },
            Candidate {
                uncertain: true,
                clause: 4,
                ..a
            },
            Candidate {
                clause: 2,
                sources: 2,
                ..a
            },
            Candidate { finding: 1, ..a },
            a,
        ]);
        assert_eq!(
            result
                .iter()
                .map(|c| (c.clause, c.finding))
                .collect::<Vec<_>>(),
            [(2, 0), (1, 0), (1, 1)]
        );
        assert!(top_three(Vec::new()).is_empty());
    }
}
