//! Configurable domain review rubrics and guard policies (`--rubric <policy.json>`).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use tokspur_json::{Json, Kind};

use crate::error::CliError;
use crate::layout::ensure_no_symlink_components;
use crate::review::ledger::{fold_fullwidth_ascii_pub, json_str, sha256_hex};
use crate::state::{format_pretty_sorted_json, read_json_file};

/// Default per-clause reference lookup tool budget when a corpus is active.
pub const DEFAULT_MAX_REFERENCE_LOOKUPS_PER_CLAUSE: u32 = 4;

const ALLOWED_RUBRIC_KEYS: &[&str] = &[
    "name",
    "role",
    "introduction",
    "japanese_introduction",
    "required_checks",
    "allowed_acronyms",
    "category_priority",
    "max_reference_lookups_per_clause",
    "guards",
];

const ALLOWED_GUARD_KEYS: &[&str] = &[
    "guard_prose",
    "require_express_cap_for_unlimited",
    "forbid_fault_attribution",
    "require_express_authority",
    "forbid_phrases",
];

/// Configurable validation guards for `--evidence-ledger` (and forbidden-phrase checks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RubricGuards {
    pub guard_prose: bool,
    pub require_express_cap_for_unlimited: bool,
    pub forbid_fault_attribution: bool,
    pub require_express_authority: bool,
    pub forbid_phrases: Vec<String>,
}

impl Default for RubricGuards {
    fn default() -> Self {
        Self {
            guard_prose: true,
            require_express_cap_for_unlimited: true,
            forbid_fault_attribution: true,
            require_express_authority: true,
            forbid_phrases: Vec::new(),
        }
    }
}

impl RubricGuards {
    pub const fn all_disabled() -> Self {
        Self {
            guard_prose: false,
            require_express_cap_for_unlimited: false,
            forbid_fault_attribution: false,
            require_express_authority: false,
            forbid_phrases: Vec::new(),
        }
    }

    pub fn from_json(val: &Json) -> Result<Self, CliError> {
        let fields = val.object().map_err(|_| {
            CliError::Validation("rubric field 'guards' must be a JSON object".to_owned())
        })?;
        let mut seen = BTreeSet::new();
        for (raw_key, _) in fields {
            let key = std::str::from_utf8(raw_key).map_err(|_| {
                CliError::Validation("rubric.guards contains invalid UTF-8 key".to_owned())
            })?;
            if !ALLOWED_GUARD_KEYS.contains(&key) {
                return Err(CliError::Validation(format!(
                    "unknown rubric.guards field '{key}'; allowed fields are {}",
                    ALLOWED_GUARD_KEYS.join(", ")
                )));
            }
            if !seen.insert(key) {
                return Err(CliError::Validation(format!(
                    "duplicate rubric.guards field '{key}'"
                )));
            }
        }

        let mut guards = Self::default();
        if let Some(v) = parse_opt_bool(val, "guard_prose", "rubric.guards")? {
            guards.guard_prose = v;
        }
        if let Some(v) = parse_opt_bool(val, "require_express_cap_for_unlimited", "rubric.guards")?
        {
            guards.require_express_cap_for_unlimited = v;
        }
        if let Some(v) = parse_opt_bool(val, "forbid_fault_attribution", "rubric.guards")? {
            guards.forbid_fault_attribution = v;
        }
        if let Some(v) = parse_opt_bool(val, "require_express_authority", "rubric.guards")? {
            guards.require_express_authority = v;
        }
        if let Some(phrases) = parse_opt_string_list(val, "forbid_phrases", "rubric.guards")? {
            guards.forbid_phrases = phrases;
        }
        Ok(guards)
    }

    pub fn to_json(&self) -> Json {
        let phrases: Vec<Json> = self
            .forbid_phrases
            .iter()
            .map(|s| Json::from(s.as_str()))
            .collect();
        Json::Object(vec![
            (b"guard_prose".to_vec(), Json::from(self.guard_prose)),
            (
                b"require_express_cap_for_unlimited".to_vec(),
                Json::from(self.require_express_cap_for_unlimited),
            ),
            (
                b"forbid_fault_attribution".to_vec(),
                Json::from(self.forbid_fault_attribution),
            ),
            (
                b"require_express_authority".to_vec(),
                Json::from(self.require_express_authority),
            ),
            (b"forbid_phrases".to_vec(), Json::Array(phrases)),
        ])
    }
}

/// Domain review rubric controlling system prompt framing, required checks, acronym allowlists,
/// reference lookup budgets, and grounding guards.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rubric {
    pub name: Option<String>,
    pub role: Option<String>,
    pub introduction: Option<String>,
    pub japanese_introduction: Option<String>,
    pub required_checks: Vec<String>,
    pub category_priority: Vec<String>,
    pub allowed_acronyms: Vec<String>,
    pub max_reference_lookups_per_clause: Option<u32>,
    pub guards: RubricGuards,
}

impl Rubric {
    pub fn effective_max_reference_lookups(&self) -> u32 {
        self.max_reference_lookups_per_clause
            .unwrap_or(DEFAULT_MAX_REFERENCE_LOOKUPS_PER_CLAUSE)
    }

    pub fn from_json(doc: &Json) -> Result<Self, CliError> {
        let fields = doc
            .object()
            .map_err(|_| CliError::Validation("rubric policy must be a JSON object".to_owned()))?;
        let mut seen = BTreeSet::new();
        for (raw_key, _) in fields {
            let key = std::str::from_utf8(raw_key).map_err(|_| {
                CliError::Validation("rubric JSON contains invalid UTF-8 key".to_owned())
            })?;
            if !ALLOWED_RUBRIC_KEYS.contains(&key) {
                return Err(CliError::Validation(format!(
                    "unknown rubric field '{key}'; allowed fields are {}",
                    ALLOWED_RUBRIC_KEYS.join(", ")
                )));
            }
            if !seen.insert(key) {
                return Err(CliError::Validation(format!(
                    "duplicate rubric field '{key}'"
                )));
            }
        }

        let name = parse_opt_nonempty_str(doc, "name", "rubric")?;
        let role = parse_opt_nonempty_str(doc, "role", "rubric")?;
        let introduction = parse_opt_nonempty_str(doc, "introduction", "rubric")?;
        let japanese_introduction = parse_opt_nonempty_str(doc, "japanese_introduction", "rubric")?;
        let required_checks =
            parse_opt_string_list(doc, "required_checks", "rubric")?.unwrap_or_default();
        let category_priority =
            parse_opt_string_list(doc, "category_priority", "rubric")?.unwrap_or_default();
        if category_priority.iter().collect::<BTreeSet<_>>().len() != category_priority.len()
            || category_priority
                .iter()
                .any(|c| !super::typed::CATEGORIES.contains(&c.as_str()))
        {
            return Err(CliError::Validation(
                "invalid or duplicate category priority".into(),
            ));
        }
        let allowed_acronyms =
            parse_opt_string_list(doc, "allowed_acronyms", "rubric")?.unwrap_or_default();

        for acronym in &allowed_acronyms {
            if acronym.chars().any(char::is_whitespace) {
                return Err(CliError::Validation(format!(
                    "rubric allowed_acronyms entry '{acronym}' must not contain whitespace"
                )));
            }
        }

        let max_reference_lookups_per_clause = match doc
            .find("max_reference_lookups_per_clause")
            .ok()
            .flatten()
        {
            None | Some(Json::Null) => None,
            Some(v) => {
                let raw = v.unsigned_integer().map_err(|_| {
                        CliError::Validation(
                            "rubric field 'max_reference_lookups_per_clause' must be an integer between 1 and 16"
                                .to_owned(),
                        )
                    })?;
                let parsed = u32::try_from(raw).ok().filter(|n| (1..=16).contains(n)).ok_or_else(
                        || {
                            CliError::Validation(
                                "rubric field 'max_reference_lookups_per_clause' must be between 1 and 16"
                                    .to_owned(),
                            )
                        },
                    )?;
                Some(parsed)
            }
        };

        let guards = match doc.find("guards").ok().flatten() {
            None | Some(Json::Null) => RubricGuards::default(),
            Some(g) => RubricGuards::from_json(g)?,
        };

        Ok(Self {
            name,
            role,
            introduction,
            japanese_introduction,
            required_checks,
            category_priority,
            allowed_acronyms,
            max_reference_lookups_per_clause,
            guards,
        })
    }

    pub fn to_json(&self) -> Json {
        let checks: Vec<Json> = self
            .required_checks
            .iter()
            .map(|s| Json::from(s.as_str()))
            .collect();
        let acronyms: Vec<Json> = self
            .allowed_acronyms
            .iter()
            .map(|s| Json::from(s.as_str()))
            .collect();
        let max_lookups = self
            .max_reference_lookups_per_clause
            .map_or(Json::Null, |n| Json::integer(u64::from(n)));

        let mut out = Json::Object(vec![
            (
                b"name".to_vec(),
                self.name.as_deref().map_or(Json::Null, Json::from),
            ),
            (
                b"role".to_vec(),
                self.role.as_deref().map_or(Json::Null, Json::from),
            ),
            (
                b"introduction".to_vec(),
                self.introduction.as_deref().map_or(Json::Null, Json::from),
            ),
            (
                b"japanese_introduction".to_vec(),
                self.japanese_introduction
                    .as_deref()
                    .map_or(Json::Null, Json::from),
            ),
            (b"required_checks".to_vec(), Json::Array(checks)),
            (b"allowed_acronyms".to_vec(), Json::Array(acronyms)),
            (b"max_reference_lookups_per_clause".to_vec(), max_lookups),
            (b"guards".to_vec(), self.guards.to_json()),
        ]);
        if !self.category_priority.is_empty() {
            super::typed::set(
                &mut out,
                "category_priority",
                Json::Array(
                    self.category_priority
                        .iter()
                        .map(|s| Json::from(s.as_str()))
                        .collect(),
                ),
            );
        }
        out
    }

    pub fn canonical_sha256(&self) -> Result<String, CliError> {
        let bytes = format_pretty_sorted_json(&self.to_json())?;
        Ok(sha256_hex(&bytes))
    }
}

/// Loads and validates a `--rubric <file.json>` policy from disk, returning `(Rubric, canonical_sha256)`.
pub fn load_rubric_file(path: &Path) -> Result<(Rubric, String), CliError> {
    ensure_no_symlink_components(path, "rubric file")?;
    let meta = fs::symlink_metadata(path).map_err(|source| CliError::Io {
        context: "cannot inspect rubric file".to_owned(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::Validation(
            "rubric path must be a regular file".to_owned(),
        ));
    }
    let doc = read_json_file(path)?;
    let rubric = Rubric::from_json(&doc)?;
    let sha = rubric.canonical_sha256()?;
    Ok((rubric, sha))
}

/// Checks `text` against `forbid_phrases` (case-insensitive on ASCII and fullwidth-normalised).
pub fn check_forbidden_phrases(
    field_label: &str,
    text: &str,
    forbid_phrases: &[String],
) -> Result<(), String> {
    if forbid_phrases.is_empty() {
        return Ok(());
    }
    let normalised_text = fold_fullwidth_ascii_pub(text).to_ascii_lowercase();
    for phrase in forbid_phrases {
        let needle = fold_fullwidth_ascii_pub(phrase).to_ascii_lowercase();
        if !needle.is_empty() && normalised_text.contains(&needle) {
            return Err(format!(
                "{field_label} contains forbidden phrase '{phrase}'; rewrite without '{phrase}'"
            ));
        }
    }
    Ok(())
}

fn parse_opt_nonempty_str(obj: &Json, key: &str, scope: &str) -> Result<Option<String>, CliError> {
    match obj.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            if v.kind() != Kind::String {
                return Err(CliError::Validation(format!(
                    "{scope} field '{key}' must be a string"
                )));
            }
            let s = json_str(v).ok_or_else(|| {
                CliError::Validation(format!("{scope} field '{key}' must be valid UTF-8"))
            })?;
            if s.trim().is_empty() {
                return Err(CliError::Validation(format!(
                    "{scope} field '{key}' must not be empty"
                )));
            }
            Ok(Some(s.to_owned()))
        }
    }
}

fn parse_opt_bool(obj: &Json, key: &str, scope: &str) -> Result<Option<bool>, CliError> {
    match obj.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let b = v.boolean().map_err(|_| {
                CliError::Validation(format!("{scope} field '{key}' must be a boolean"))
            })?;
            Ok(Some(b))
        }
    }
}

fn parse_opt_string_list(
    obj: &Json,
    key: &str,
    scope: &str,
) -> Result<Option<Vec<String>>, CliError> {
    match obj.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let arr = v.array().map_err(|_| {
                CliError::Validation(format!("{scope} field '{key}' must be an array of strings"))
            })?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if item.kind() != Kind::String {
                    return Err(CliError::Validation(format!(
                        "{scope} field '{key}' must contain only strings"
                    )));
                }
                let s = json_str(item).ok_or_else(|| {
                    CliError::Validation(format!("{scope} field '{key}' contains invalid UTF-8"))
                })?;
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err(CliError::Validation(format!(
                        "{scope} field '{key}' must not contain empty strings"
                    )));
                }
                out.push(trimmed.to_owned());
            }
            Ok(Some(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use tokspur_json::parse_json;

    use super::*;

    #[test]
    fn parses_valid_rubric_and_roundtrips_json() {
        let raw = r#"{
            "name": "security-audit",
            "role": "security_compliance",
            "introduction": "You are a security compliance reviewer auditing a cloud services agreement.",
            "japanese_introduction": "情報セキュリティ監査の観点から契約条項を審査してください。",
            "required_checks": ["Verify breach notification window", "Check sub-processor audit rights"],
            "allowed_acronyms": ["GDPR", "SOC2", "eIDAS", "k8s"],
            "max_reference_lookups_per_clause": 6,
            "guards": {
                "guard_prose": true,
                "require_express_cap_for_unlimited": false,
                "forbid_fault_attribution": true,
                "require_express_authority": false,
                "forbid_phrases": ["market standard", "業界標準"]
            }
        }"#;
        let doc = parse_json(raw.as_bytes()).unwrap();
        let rubric = Rubric::from_json(&doc).unwrap();
        assert_eq!(rubric.name.as_deref(), Some("security-audit"));
        assert_eq!(rubric.role.as_deref(), Some("security_compliance"));
        assert_eq!(rubric.effective_max_reference_lookups(), 6);
        assert!(!rubric.guards.require_express_cap_for_unlimited);
        assert!(!rubric.guards.require_express_authority);
        assert!(rubric.guards.guard_prose);
        assert!(rubric.guards.forbid_fault_attribution);

        let sha1 = rubric.canonical_sha256().unwrap();
        let reloaded = Rubric::from_json(&rubric.to_json()).unwrap();
        assert_eq!(reloaded, rubric);
        assert_eq!(reloaded.canonical_sha256().unwrap(), sha1);

        // Forbidden phrase check is case-insensitive on ASCII and exact on CJK.
        let err_en = check_forbidden_phrases(
            "finding issue",
            "This deviates from Market Standard terms.",
            &rubric.guards.forbid_phrases,
        )
        .unwrap_err();
        assert!(err_en.contains("market standard"));

        let err_ja = check_forbidden_phrases(
            "finding replacement",
            "業界標準の水準に改める。",
            &rubric.guards.forbid_phrases,
        )
        .unwrap_err();
        assert!(err_ja.contains("業界標準"));
    }

    #[test]
    fn rejects_unknown_keys_and_out_of_range_budgets() {
        let bad_top = parse_json(br#"{"role": "buyer", "unknown_field": true}"#).unwrap();
        let err = Rubric::from_json(&bad_top).unwrap_err().to_string();
        assert!(
            err.contains("unknown rubric field 'unknown_field'"),
            "{err}"
        );

        let bad_guard =
            parse_json(br#"{"guards": {"guard_prose": true, "typo_guard": false}}"#).unwrap();
        let err_g = Rubric::from_json(&bad_guard).unwrap_err().to_string();
        assert!(
            err_g.contains("unknown rubric.guards field 'typo_guard'"),
            "{err_g}"
        );

        for bad_budget in [0u32, 17u32] {
            let doc = parse_json(
                format!("{{\"max_reference_lookups_per_clause\": {bad_budget}}}").as_bytes(),
            )
            .unwrap();
            assert!(Rubric::from_json(&doc).is_err());
        }
    }
}
