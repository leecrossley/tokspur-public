//! Match each guarded assertion to a single attributed passage. Neither the
//! actor nor the polarity may be borrowed from another sentence or citation.

mod consent;

use super::{
    APPROVAL_VERBS, CHOICE_VERBS, DECISION_VERBS, EvidenceSpan, RubricGuards,
    ascii_lower_normalized, contains_word_seq, has_approval_authority_claim,
    has_choice_authority_claim, has_control_assertion, has_decision_authority_claim,
    has_en_clause_scope, has_en_no_cap, has_explicit_no_cap, has_express_approval_authority,
    has_express_choice_authority, has_express_decision_authority, has_referral_or_reporting,
    tokenize_english_words,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Party {
    Customer,
    Supplier,
    Both,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Claim {
    Unlimited,
    Control,
    Decision,
    Choice,
    Approval,
    // Permission to act without consent is distinct from inability to approve.
    ConsentWaiver,
    UniversalCause,
    UniversalCircumstance,
}

impl Claim {
    fn predicate(self, word: &str) -> bool {
        match self {
            Self::Unlimited => {
                matches!(word, "uncapped" | "unlimited" | "cap" | "limit" | "capped")
            }
            Self::Control => matches!(word, "control" | "controls" | "controlled"),
            Self::Decision => matches!(
                word,
                "decision"
                    | "decide"
                    | "decides"
                    | "decided"
                    | "determined"
                    | "adjudicated"
                    | "ruled"
                    | "determination"
                    | "determine"
                    | "determines"
                    | "adjudicate"
                    | "adjudicates"
                    | "rule"
                    | "rules"
            ),
            Self::Choice => [
                "choos", "chos", "choice", "select", "designat", "appoint", "nominat",
            ]
            .iter()
            .any(|v| word.starts_with(v)),
            Self::Approval | Self::ConsentWaiver => {
                ["approv", "consent", "veto", "authoris", "authoriz"]
                    .iter()
                    .any(|v| word.starts_with(v))
            }
            Self::UniversalCause | Self::UniversalCircumstance => false,
        }
    }

    fn japanese_terms(self) -> &'static [&'static str] {
        match self {
            Self::Unlimited => &["無制限", "上限", "限度額"],
            Self::Control => &["管理下", "支配下"],
            Self::Decision => &["判断", "決定", "裁定", "確定"],
            Self::Choice => &["選定", "選択", "指定", "指名"],
            Self::Approval | Self::ConsentWaiver => &["承認", "承諾", "同意", "許可", "認可"],
            Self::UniversalCause | Self::UniversalCircumstance => &[],
        }
    }

    fn error(self, referral: bool) -> &'static str {
        match self {
            Self::Unlimited => {
                "The evidence does not state unlimited liability. Describe any missing cap as an omission in this clause."
            }
            Self::Control => {
                "The evidence does not establish who controls the cause. Describe the contractual allocation of risk."
            }
            Self::ConsentWaiver => {
                "The cited evidence does not waive this party's consent. Check whose consent is waived."
            }
            Self::UniversalCause => {
                "The evidence does not state that the obligation or liability applies regardless of cause or fault. Remove unstated universal cause qualifiers or describe the omission."
            }
            Self::UniversalCircumstance => {
                "The evidence does not state universal or without-exception scope. Remove unstated universal qualifiers or describe the omission."
            }
            Self::Decision if referral => {
                "The evidence describes referral or reporting. State the referral and its risk without assigning decision authority."
            }
            _ => {
                "The evidence does not state who may choose, approve or decide. Check the party and any limits on its authority."
            }
        }
    }
}

fn english_party(word: &str) -> Option<Party> {
    match word.trim_end_matches("'s") {
        "supplier" | "vendor" => Some(Party::Supplier),
        "customer" | "buyer" => Some(Party::Customer),
        _ => None,
    }
}

fn joint_subject(words: &[&str], i: usize) -> bool {
    // Keep "the Buyer and the Vendor" together. An "and" between
    // predicates starts a new phrase, even if the subject is implicit.
    let left = words[..i].last().and_then(|w| english_party(w));
    let right = &words[i + 1..];
    let right = right
        .strip_prefix(&["the"])
        .unwrap_or(right)
        .first()
        .and_then(|w| english_party(w));
    left.is_some() && right.is_some() && left != right
}

fn english_actor(kind: Claim, words: &[&str], i: usize) -> Option<Party> {
    let after = &words[i + 1..];
    let passive = matches!(
        words[i],
        "approved"
            | "decided"
            | "determined"
            | "adjudicated"
            | "ruled"
            | "vetoed"
            | "chosen"
            | "selected"
            | "designated"
            | "appointed"
            | "nominated"
            | "controlled"
            | "authorised"
            | "authorized"
    );
    let delegated = matches!(
        words[i],
        "decision" | "selection" | "choice" | "approval" | "consent"
    );
    let by = after.iter().take(6).position(|w| {
        passive && *w == "by"
            || delegated && matches!(*w, "by" | "with" | "to" | "in" | "of")
            || kind == Claim::Unlimited && matches!(*w, "for" | "of")
    });
    let actors = if let Some(j) = by {
        &after[j + 1..]
    } else if passive {
        return None;
    } else {
        &words[..i]
    };
    if actors
        .iter()
        .enumerate()
        .any(|(j, w)| *w == "or" && joint_subject(actors, j))
    {
        return None;
    }
    if actors
        .iter()
        .enumerate()
        .any(|(j, w)| matches!(*w, "and" | "nor") && joint_subject(actors, j))
    {
        return Some(Party::Both);
    }
    if by.is_some() {
        actors
            .iter()
            .find(|w| !matches!(**w, "the" | "only"))
            .and_then(|w| english_party(w))
    } else {
        actors.iter().rev().find_map(|w| english_party(w))
    }
}

// In 乙は甲の個別同意を得ず… the topic is the actor, not the consent holder.
// Match only the possessive immediately before the approval noun.
fn consent_holder(before: &str) -> Option<Party> {
    let (i, party) = before.rmatch_indices(['甲', '乙']).next()?;
    // Permit adjacent modifiers and their particles, but never step over
    // another person (甲の代理人の同意) or a predicate to reach an actor.
    let mut modifiers = before[i + party.len()..].strip_prefix('の')?;
    while !modifiers.is_empty() {
        let rest = ["個別", "事前", "書面", "明示的", "明示"]
            .iter()
            .find_map(|s| modifiers.strip_prefix(s))?;
        modifiers = ["による", "での", "かつ", "の", "な"]
            .iter()
            .find_map(|s| rest.strip_prefix(s))
            .unwrap_or(rest);
    }
    Some(if party == "甲" {
        Party::Customer
    } else {
        Party::Supplier
    })
}

// Consume only a local waiver. The same negative ending can qualify a
// later predicate, so a sentence-wide search would reverse the wrong claim.
fn consent_waiver_len(tail: &str) -> Option<usize> {
    for stem in [
        "を得る必要は",
        "を得る必要が",
        "を必要とし",
        "を条件とし",
        "を要し",
        "が必要",
        "は必要",
    ] {
        if let Some(rest) = tail.strip_prefix(stem)
            && let Some(ending) = ["ではない", "ではありません", "ない", "ありません", "ません"]
                .iter()
                .find(|ending| rest.starts_with(**ending))
        {
            return Some(stem.len() + ending.len());
        }
    }
    [
        "を得ず",
        "を得ることなく",
        "を得ないで",
        "なく",
        "なし",
        "無し",
        "は不要",
        "が不要",
    ]
    .into_iter()
    .find(|phrase| tail.starts_with(phrase))
    .map(str::len)
}

// Resolve each explicit requirement or waiver at its own noun. Remove the
// matched predicate from the working copy so a second approval still gets
// its own check. The original quotation and byte offsets remain untouched.
fn japanese_consent(raw: &mut String, mut emit: impl FnMut(Assertion)) -> bool {
    let mut matched = false;
    for noun in Claim::Approval.japanese_terms() {
        let mut offset = 0;
        while let Some(relative) = raw[offset..].find(noun) {
            let pos = offset + relative;
            offset = pos + noun.len();
            let Some(holder) = consent_holder(&raw[..pos]) else {
                continue;
            };
            let tail = &raw[offset..];
            let waiver = consent_waiver_len(tail);
            let required = [
                "を要する",
                "を要し",
                "が必要",
                "は必要",
                "を得る必要がある",
                "を必要と",
                "を条件と",
                "を得なければならない",
            ]
            .iter()
            .any(|s| tail.starts_with(s));
            if waiver.is_none() && !required {
                continue;
            }
            // 「同意なしには変更できない」requires consent. Stop at the
            // permitted action or its consequence, e.g. 変更できるため…できない.
            // The first boundary wins, so 不可能 precedes its suffix 可能.
            let prohibited = [
                ("できる", false),
                ("ため", false),
                ("ので", false),
                ("結果", false),
                ("可能", false),
                ("場合", false),
                ("不可能", true),
                ("できない", true),
                ("できません", true),
                ("てはならない", true),
                ("禁止され", true),
            ]
            .into_iter()
            .filter_map(|(word, denied)| tail.find(word).map(|i| (i, denied)))
            .min()
            .is_some_and(|(_, denied)| denied);
            emit(Assertion {
                kind: if waiver.is_some() && !prohibited {
                    Claim::ConsentWaiver
                } else {
                    Claim::Approval
                },
                party: Some(holder),
                scope: consent::japanese(raw, Some(offset + waiver.unwrap_or(0))),
                recheck_consent: true,
                negated: false,
                ambiguous: false,
            });
            raw.replace_range(pos..offset + waiver.unwrap_or(0), " ");
            offset = pos + 1;
            matched = true;
        }
    }
    matched
}

fn japanese_actor(kind: Claim, raw: &str) -> Option<Party> {
    let i = kind
        .japanese_terms()
        .iter()
        .filter_map(|term| raw.find(term))
        .min()?;
    if kind == Claim::Approval
        && let Some(holder) = consent_holder(&raw[..i])
    {
        return Some(holder);
    }
    let tail = &raw[i..];
    let delegated = ["委ね", "付与", "一任", "与え", "留保", "専権"]
        .iter()
        .any(|term| tail.contains(term));
    if delegated {
        for (name, party) in [('甲', Party::Customer), ('乙', Party::Supplier)] {
            if tail.split_once(name).is_some_and(|(_, rest)| {
                rest.starts_with('に') || rest.starts_with("の代表取締役に")
            }) {
                return Some(party);
            }
        }
    }
    let before = &raw[..i];
    before
        .rmatch_indices(['甲', '乙'])
        .find_map(|(pos, party)| {
            let rest = &before[pos + party.len()..];
            let owner = rest.starts_with('の')
                && (matches!(kind, Claim::Unlimited | Claim::Control)
                    || rest.starts_with("の代表取締役が")
                    || matches!(
                        rest,
                        "の" | "の書面"
                            | "の事前"
                            | "の事前の書面"
                            | "のみが"
                            | "の裁量で"
                            | "の自由裁量で"
                            | "の単独で"
                            | "の一方的判断で"
                    ));
            (owner || rest.starts_with(['は', 'が']) || delegated && rest.starts_with('に'))
                .then_some(if party == "甲" {
                    Party::Customer
                } else {
                    Party::Supplier
                })
        })
}

// Attribute only direct statements by a named external source. Contract
// language takes precedence even inside a discussion of policy.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Contract,
    Policy,
}

fn attribution(raw: &str, words: &[&str]) -> Option<Source> {
    if words.iter().any(|w| {
        matches!(
            w.trim_end_matches("'s"),
            "agreement" | "contract" | "contractual" | "clause" | "review"
        )
    }) || ["契約", "本条", "条文"].iter().any(|t| raw.contains(t))
    {
        return Some(Source::Contract);
    }
    let words = words
        .strip_prefix(&["the"])
        .or_else(|| words.strip_prefix(&["our"]))
        .unwrap_or(words);
    let ja_head = ["当社の", "弊社の", "自社の"]
        .iter()
        .find_map(|p| raw.strip_prefix(p))
        .unwrap_or(raw);
    let policy = matches!(
        words,
        [
            "policy" | "statute" | "standard" | "law",
            "states"
                | "says"
                | "requires"
                | "provides"
                | "specifies"
                | "mandates"
                | "permits"
                | "allows"
                | "grants"
                | "imposes"
                | "indemnity"
                | "liability",
            ..
        ] | [
            "under",
            "the" | "our",
            "policy" | "statute" | "standard" | "law",
            ..
        ] | [
            "according",
            "to",
            "the" | "our",
            "policy" | "statute" | "standard" | "law",
            ..
        ]
    ) || [
        "社内方針",
        "社内基準",
        "社内規程",
        "社内規定",
        "規程",
        "方針",
        "基準",
        "法令",
        "法律",
        "ポリシー",
        "民法",
    ]
    .iter()
    .any(|name| {
        ja_head.strip_prefix(name).is_some_and(|rest| {
            ["は", "が", "では", "によれば", "によると", "上"]
                .iter()
                .any(|s| rest.starts_with(s))
        })
    });
    policy.then_some(Source::Policy)
}

fn segments(text: &str) -> String {
    let mut text = ascii_lower_normalized(text)
        .replace("委託者", "甲")
        .replace("発注者", "甲")
        .replace("顧客", "甲")
        .replace("買主", "甲")
        .replace("受託者", "乙")
        .replace("受注者", "乙")
        .replace("供給者", "乙")
        .replace("売主", "乙")
        .replace('，', "、")
        // A Japanese topic can include a possessive, as in 甲の補償は、…
        .replace("は、", "は")
        .replace("甲が、", "甲が")
        .replace("乙が、", "乙が")
        .replace("ときに限り、", "ときに限り")
        .replace("なく、", "なく")
        .replace("なしに、", "なしに")
        .replace("得ずに、", "得ずに")
        .replace(", without ", " without ")
        .replace("consent,", "consent")
        .replace("approval,", "approval")
        .replace("甲の、", "甲の")
        .replace("乙の、", "乙の");
    // A comma immediately after the source introduction belongs to the
    // following assertion. Other commas separate assertions.
    for prefix in [
        "under the policy",
        "under our policy",
        "under the statute",
        "under the standard",
        "under our standard",
        "under the law",
        "according to the policy",
        "according to our policy",
        "according to the statute",
        "according to the standard",
        "according to our standard",
        "according to the law",
        "によれば",
        "によると",
        "規程では",
        "方針では",
        "基準では",
    ] {
        if text.contains(prefix) {
            text = text
                .replace(&format!("{prefix},"), &format!("{prefix} "))
                .replace(&format!("{prefix}、"), prefix);
        }
    }
    for marker in [
        " whereas ",
        " while ",
        " however ",
        "であるが",
        "一方で",
        "一方、",
        "これに対し",
        "しかし",
        "だが",
        "のに対し",
    ] {
        if text.contains(marker) {
            text = text.replace(marker, "\n");
        }
    }
    text
}

#[derive(Clone, PartialEq, Eq)]
struct Assertion {
    kind: Claim,
    scope: consent::Scope,
    party: Option<Party>,
    // Only the new holder checks can reopen a previously saved assertion.
    recheck_consent: bool,
    negated: bool,
    ambiguous: bool,
}

fn denial(word: &str) -> bool {
    matches!(
        word,
        "not" | "never" | "cannot" | "neither" | "no" | "without"
    ) || word.ends_with("n't")
}

// Count only denials attached to this predicate. In particular the "no"
// in "no upper limit" is already part of the uncapped predicate.
fn negative(kind: Claim, words: &[&str], i: usize) -> bool {
    let before = &words[..i];
    let after = &words[i + 1..];
    let boundary = before
        .iter()
        .rposition(|w| {
            matches!(
                *w,
                "controls" | "controlled" | "capped" | "uncapped" | "unlimited"
            ) || CHOICE_VERBS.contains(w)
                || APPROVAL_VERBS.contains(w)
                || DECISION_VERBS.contains(w)
        })
        .map_or(0, |j| j + 1);
    let before = &before[boundary..];
    let mut count = before
        .iter()
        .enumerate()
        .filter(|(j, w)| {
            if !denial(w) || before.get(j + 1) == Some(&"only") {
                return false;
            }
            if matches!(**w, "without" | "no") {
                // These determiners negate a right, not an unrelated noun
                // in an introductory phrase. "No cap" is itself positive
                // evidence for an unlimited liability claim.
                return kind != Claim::Unlimited
                    && before[j + 1..].iter().all(|word| {
                        matches!(
                            *word,
                            "any"
                                | "a"
                                | "the"
                                | "right"
                                | "authority"
                                | "power"
                                | "discretion"
                                | "to"
                                | "prior"
                                | "written"
                        ) || english_party(word).is_some()
                    });
            }
            true
        })
        .count();
    if matches!(after, ["is" | "are" | "was", "not" | "never", ..]) {
        count += 1;
    }
    count % 2 == 1
}

// A modal grant is still an assertion if the actor is an unresolved
// pronoun. It must not disappear simply because no party was recognised.
fn modal_action(words: &[&str], verbs: &[&str]) -> bool {
    words.windows(2).any(|w| {
        matches!(
            w[0],
            "may" | "can" | "must" | "shall" | "will" | "does" | "do"
        ) && verbs.contains(&w[1])
    })
}

fn assertions(
    raw: &str,
    original: &[&str],
    guards: &RubricGuards,
    evidence: bool,
    inherited: Option<(Party, bool)>,
    mut emit: impl FnMut(Assertion),
) {
    let mut normal = raw.replace("甲は", "甲が").replace("乙は", "乙が");
    let scoped_consent =
        guards.require_express_authority && japanese_consent(&mut normal, &mut emit);
    let en_consent = guards
        .require_express_authority
        .then(|| consent::english_consent(original))
        .flatten();
    let scoped_english = en_consent.is_some();
    if let Some(assertion) = en_consent {
        emit(assertion);
    }
    let ja_negative = [
        "ではない",
        "ではなく",
        "ではありません",
        "でありません",
        "でない",
        "できない",
        "できません",
        "を有さない",
        "を有しない",
        "を負わない",
        "を要しない",
        "管理下にない",
        "支配下にない",
        "権限がない",
        "権限はない",
        "権がない",
        "権はない",
        "認められない",
        "選択しない",
        "選定しない",
        "決定しない",
        "承認しない",
        "承認は不要",
        "承認が不要",
        "承諾は不要",
        "承諾が不要",
        "委ねられていない",
    ]
    .iter()
    .any(|n| normal.contains(n));
    let affirmative;
    let raw = if ja_negative {
        affirmative = normal
            .replace("できない", "できる")
            .replace("できません", "できる")
            .replace("は不要", "が必要")
            .replace("が不要", "が必要")
            .replace("を有しない", "を有する")
            .replace("を有さない", "を有する")
            .replace("を要しない", "を要する")
            .replace("しない", "する")
            .replace("にない", "にある");
        affirmative.as_str()
    } else {
        &normal
    };
    // The existing recognisers match affirmative wording. Preserve the
    // original tokens for party and polarity resolution, including "no cap".
    let mut positive = Vec::with_capacity(original.len() + 1);
    if let Some((party, _)) = inherited {
        positive.push(if party == Party::Customer {
            "customer"
        } else {
            "supplier"
        });
    }
    for &word in original {
        match word {
            "cannot" | "can't" => positive.push("can"),
            "doesn't" => positive.push("does"),
            "won't" => positive.push("will"),
            _ if !denial(word) => positive.push(word),
            _ => {}
        }
    }
    let words = positive.as_slice();
    let mut add = |kind: Claim, opposite: bool| {
        let (party, denied) = if let Some(i) = original.iter().position(|w| kind.predicate(w)) {
            let actor = english_actor(kind, original, i);
            (
                actor.or(inherited.map(|s| s.0)),
                negative(kind, original, i) ^ inherited.is_some_and(|s| s.1),
            )
        } else {
            (japanese_actor(kind, raw), ja_negative)
        };
        // Only a genuinely impersonal limit can omit the actor. If the
        // text names a party but the binding is unclear, ask for a rewrite.
        let ambiguous = party.is_none()
            && (kind != Claim::Unlimited
                || raw.contains(['甲', '乙'])
                || original.iter().any(|w| english_party(w).is_some()));
        emit(Assertion {
            kind,
            party,
            scope: if kind != Claim::Approval || !evidence {
                consent::Scope::default()
            } else if original.is_empty() {
                consent::japanese(raw, None)
            } else {
                consent::english(original, None)
            },
            // Older checks stopped at the first consent phrase and could
            // miss a second approval within the same segment.
            recheck_consent: scoped_consent && kind == Claim::Approval,
            negated: opposite ^ denied,
            ambiguous,
        });
    };
    if guards.require_express_cap_for_unlimited {
        if has_explicit_no_cap(raw, original)
            || !evidence && has_en_no_cap(original) && !has_en_clause_scope(original)
        {
            add(Claim::Unlimited, false);
        } else if words.contains(&"capped")
            || contains_word_seq(words, &["subject", "to", "a", "cap"])
            || contains_word_seq(words, &["sets", "a", "cap"])
            || contains_word_seq(words, &["imposes", "a", "cap"])
            || [
                "上限がある",
                "上限を設ける",
                "上限を定める",
                "上限を設けている",
                "上限を定めている",
            ]
            .iter()
            .any(|s| raw.contains(s))
        {
            add(Claim::Unlimited, true);
        }
    }
    if guards.forbid_fault_attribution
        && (has_control_assertion(raw, words) || modal_action(words, &["control"]))
    {
        add(Claim::Control, false);
    }
    if guards.require_express_authority {
        if has_decision_authority_claim(raw, words)
            || modal_action(words, DECISION_VERBS)
            || evidence && has_express_decision_authority(raw, words)
        {
            add(Claim::Decision, false);
        }
        if has_choice_authority_claim(raw, words)
            || modal_action(words, CHOICE_VERBS)
            || evidence && has_express_choice_authority(raw, words)
        {
            add(Claim::Choice, false);
        }
        if !scoped_english
            && (has_approval_authority_claim(raw, words)
                || modal_action(words, APPROVAL_VERBS)
                || evidence && has_express_approval_authority(raw, words))
        {
            add(Claim::Approval, false);
        }
    }
}

// A conjunction can start another predicate with the same subject. A new
// modal starts its own polarity scope ("may not choose and may approve").
fn continuation(words: &[&str], previous: Option<(Party, bool)>) -> Option<(Party, bool)> {
    let (party, negated) = previous?;
    for (i, word) in words.iter().enumerate() {
        if matches!(
            *word,
            "may" | "can" | "must" | "will" | "shall" | "does" | "do" | "also" | "only" | "to"
        ) || denial(word)
        {
            continue;
        }
        return (CHOICE_VERBS.contains(word)
            || APPROVAL_VERBS.contains(word)
            || DECISION_VERBS.contains(word)
            || matches!(*word, "control" | "controls"))
        .then_some((
            party,
            negated && words[..i].iter().all(|w| matches!(*w, "also" | "to")),
        ));
    }
    None
}

fn subordinate(word: &str) -> bool {
    matches!(
        word,
        "whether"
            | "unless"
            | "if"
            | "when"
            | "although"
            | "though"
            | "provided"
            | "except"
            | "regardless"
            | "where"
    )
}

const EN_UNIVERSAL_CAUSE: &[&[&str]] = &[
    &["regardless", "of", "cause"],
    &["regardless", "of", "the", "cause"],
    &["regardless", "of", "any", "cause"],
    &["regardless", "of", "fault"],
    &["irrespective", "of", "cause"],
    &["irrespective", "of", "the", "cause"],
    &["irrespective", "of", "any", "cause"],
    &["irrespective", "of", "fault"],
    &["irrespective", "of", "reason"],
    &["irrespective", "of", "the", "reason"],
    &["for", "any", "reason", "whatsoever"],
    &["howsoever", "caused"],
    &["whatever", "the", "cause"],
];

const EN_UNIVERSAL_CIRCUMSTANCE: &[&[&str]] = &[
    &["under", "any", "circumstances"],
    &["under", "all", "circumstances"],
    &["in", "all", "circumstances"],
    &["in", "any", "circumstances"],
    &["without", "exception"],
    &["without", "exceptions"],
    &["with", "no", "exception"],
    &["with", "no", "exceptions"],
];

const EN_BLANKET_LIABILITY: &[&[&str]] = &[&["all", "liability", "whatsoever"]];

const JA_UNIVERSAL_CAUSE: &[&str] = &[
    "原因の如何を問わず",
    "原因のいかんを問わず",
    "事由の如何を問わず",
    "事由のいかんを問わず",
    "理由の如何を問わず",
    "理由のいかんを問わず",
    "原因の如何にかかわらず",
    "原因のいかんにかかわらず",
    "事由の如何にかかわらず",
    "事由のいかんにかかわらず",
    "理由の如何にかかわらず",
    "理由のいかんにかかわらず",
    "いかなる理由",
    "いかなる事由",
    "いかなる原因",
];

const JA_UNIVERSAL_CIRCUMSTANCE: &[&str] = &[
    "いかなる場合も",
    "いかなる場合にも",
    "いかなる場合であっても",
    "いかなる場合においても",
    "例外なく",
];

const JA_BLANKET_LIABILITY: &[&str] = &["一切の責任"];

fn tokenize_english_words_with_offsets(lower: &str) -> Vec<(&str, usize)> {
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
        tokens.push((&lower[start..i], start));
    }
    tokens
}

fn is_english_negation_or_omission_token(words: &[&str], idx: usize) -> bool {
    let w = words[idx];
    if w == "not" && words.get(idx + 1) == Some(&"only") {
        return false;
    }
    if denial(w)
        || matches!(
            w,
            "nor"
                | "none"
                | "nothing"
                | "nowhere"
                | "omit"
                | "omits"
                | "omitted"
                | "omitting"
                | "omission"
                | "lack"
                | "lacks"
                | "lacking"
                | "lacked"
                | "absent"
                | "absence"
                | "missing"
                | "silent"
                | "silence"
                | "unspecified"
                | "undefined"
                | "unstated"
                | "unmentioned"
                | "unclear"
                | "whether"
        )
    {
        return true;
    }
    matches!(w, "fail" | "fails" | "failed") && words.get(idx + 1) == Some(&"to")
}

fn is_intro_attribution_only(words: &[&str]) -> bool {
    matches!(
        words,
        [] | [
            "under",
            "the" | "our" | "this",
            "policy" | "statute" | "standard" | "law" | "contract" | "agreement" | "clause"
        ] | [
            "according",
            "to",
            "the" | "our" | "this",
            "policy" | "statute" | "standard" | "law" | "contract" | "agreement" | "clause"
        ]
    )
}

fn english_universal_negated_or_omitted(
    seg: &str,
    tokens: &[(&str, usize)],
    words: &[&str],
    q_start: usize,
    q_end: usize,
) -> bool {
    let mut clause_start = 0usize;
    for idx in 0..q_start {
        if (matches!(words[idx], "and" | "or" | "nor") && !joint_subject(words, idx))
            || words[idx] == "so"
        {
            clause_start = idx + 1;
        }
    }
    let sub_lead = matches!(
        words.get(clause_start..q_start),
        Some(
            [
                "if" | "when" | "unless" | "although" | "though" | "where",
                ..
            ] | ["even", "if" | "when" | "though", ..]
        )
    );
    if sub_lead {
        let start_byte = tokens[clause_start].1;
        let q_byte = tokens[q_start].1;
        if let Some(rel_comma) = seg[start_byte..q_byte].find(',') {
            let comma_byte = start_byte + rel_comma;
            let after_comma = (clause_start..q_start).find(|&k| tokens[k].1 > comma_byte);
            if let Some(ac_idx) = after_comma
                && q_start.saturating_sub(ac_idx) >= 2
            {
                clause_start = ac_idx;
            }
        }
    }

    let before = &words[clause_start..q_start];
    if (0..before.len()).any(|k| is_english_negation_or_omission_token(before, k)) {
        return true;
    }

    let clause_end = (q_end..words.len())
        .find(|&idx| {
            (matches!(words[idx], "and" | "or" | "nor") && !joint_subject(words, idx))
                || matches!(
                    words[idx],
                    "but"
                        | "so"
                        | "because"
                        | "which"
                        | "meaning"
                        | "leaving"
                        | "making"
                        | "creating"
                        | "exposing"
                        | "allowing"
                        | "permitting"
                        | "forcing"
                        | "requiring"
                )
        })
        .unwrap_or(words.len());
    let tail = &words[q_end..clause_end];
    let head_end = tail.len().min(7);
    let tail_head = &tail[..head_end];
    if tail_head.iter().any(|w| {
        matches!(
            *w,
            "unspecified"
                | "undefined"
                | "unstated"
                | "unmentioned"
                | "unclear"
                | "absent"
                | "missing"
                | "omitted"
                | "excluded"
                | "inapplicable"
        )
    }) || tail_head.windows(2).any(|pair| {
        pair[0] == "not"
            && matches!(
                pair[1],
                "stated"
                    | "specified"
                    | "defined"
                    | "provided"
                    | "mentioned"
                    | "included"
                    | "addressed"
                    | "applicable"
                    | "imposed"
                    | "required"
                    | "permitted"
                    | "allowed"
            )
    }) || tail_head.windows(3).any(|tri| {
        matches!(tri[0], "does" | "do")
            && tri[1] == "not"
            && matches!(tri[2], "apply" | "exist" | "appear")
    }) {
        return true;
    }

    if is_intro_attribution_only(before) {
        let pred_end = tail
            .iter()
            .position(|w| {
                matches!(
                    *w,
                    "if" | "when" | "unless" | "although" | "though" | "where" | "even"
                )
            })
            .unwrap_or(tail.len());
        let pred = &tail[..pred_end];
        if (0..pred.len()).any(|k| is_english_negation_or_omission_token(pred, k)) {
            return true;
        }
    }
    false
}

fn japanese_universal_negated_or_omitted(seg: &str, pat_end: usize) -> bool {
    const JA_OMISSION_OR_NEGATION_MARKERS: &[&str] = &[
        "記載はない",
        "記載がない",
        "記載はなく",
        "記載がなく",
        "記載はありません",
        "記載がありません",
        "記載されておらず",
        "記載されていない",
        "記載されていません",
        "定めはない",
        "定めがない",
        "定めはなく",
        "定めがなく",
        "定めはありません",
        "定めがありません",
        "定められておらず",
        "定められていない",
        "定められていません",
        "規定はない",
        "規定がない",
        "規定はなく",
        "規定がなく",
        "規定はありません",
        "規定がありません",
        "規定されておらず",
        "規定されていない",
        "規定されていません",
        "明記はない",
        "明記がない",
        "明記はなく",
        "明記がなく",
        "明記されておらず",
        "明記されていない",
        "明記されていません",
        "言及はない",
        "言及がない",
        "言及されておらず",
        "言及されていない",
        "触れていない",
        "触れられていない",
        "とはいえない",
        "とは言えない",
        "とは限らない",
        "わけではない",
        "わけではなく",
        "わけではありません",
        "ものではない",
        "ものではなく",
        "ものではありません",
        "ではなく",
        "おらず",
        "不明",
        "欠落",
        "欠如",
        "不存在",
    ];
    let after = seg[pat_end..].trim_start_matches(['、', ' ', '」', '』', '"', '”']);
    let mut cut = after.len();
    for boundary in [
        "ため、",
        "ので、",
        "ことから",
        "結果、",
        "ものの、",
        "けれども",
    ] {
        if let Some(idx) = after.find(boundary) {
            cut = cut.min(idx);
        }
    }
    for (pos, _) in after.match_indices("ため") {
        if !after[pos + "ため".len()..].starts_with('ら') {
            cut = cut.min(pos);
            break;
        }
    }
    for (pos, _) in after.match_indices("ので") {
        if !after[pos + "ので".len()..].starts_with(['は', 'も']) {
            cut = cut.min(pos);
            break;
        }
    }
    let predicate_tail = &after[..cut];
    if JA_OMISSION_OR_NEGATION_MARKERS
        .iter()
        .any(|m| predicate_tail.contains(m))
    {
        return true;
    }
    for sub in predicate_tail.split('、') {
        let trimmed = sub.trim().trim_end_matches(['。', '」', '』', '"', '”']);
        if trimmed.is_empty()
            || trimmed.ends_with("問わず")
            || trimmed.ends_with("かかわらず")
            || trimmed.ends_with("例外なく")
        {
            continue;
        }
        if [
            "ない",
            "ません",
            "ませんでした",
            "なかった",
            "ず",
            "ぬ",
            "になく",
            "がなく",
            "はなく",
            "ことなく",
        ]
        .iter()
        .any(|neg| trimmed.ends_with(neg))
        {
            return true;
        }
        if [
            "負担し",
            "負い",
            "適用され",
            "課され",
            "求められ",
            "生じ",
            "発生し",
        ]
        .iter()
        .any(|aff| trimmed.ends_with(aff))
        {
            return false;
        }
    }
    false
}

fn split_universal_contrast_units(segmented: &str) -> Vec<&str> {
    let mut units = Vec::new();
    for line in segmented.split(['.', ';', '\n', '。', '；']) {
        let mut rest = line.trim();
        while !rest.is_empty() {
            let next_split = [", but ", " but ", "が、"]
                .iter()
                .filter_map(|sep| rest.find(sep).map(|idx| (idx, sep.len())))
                .min_by_key(|(idx, _)| *idx);
            if let Some((idx, sep_len)) = next_split {
                let head = rest[..idx].trim();
                if !head.is_empty() {
                    units.push(head);
                }
                rest = rest[idx + sep_len..].trim();
            } else {
                units.push(rest);
                break;
            }
        }
    }
    units
}

fn visit_universal_scope(
    segmented: &str,
    source: Option<Source>,
    mut emit: impl FnMut(Source, Assertion),
) {
    let mk_assertion = |kind: Claim| Assertion {
        kind,
        scope: consent::Scope::default(),
        party: None,
        recheck_consent: true,
        negated: false,
        ambiguous: false,
    };
    for seg in split_universal_contrast_units(segmented) {
        let tokens = tokenize_english_words_with_offsets(seg);
        let words: Vec<&str> = tokens.iter().map(|(w, _)| *w).collect();
        let origin = attribution(seg, &words)
            .or(source)
            .unwrap_or(Source::Contract);
        if source.is_some_and(|s| s != origin) {
            continue;
        }

        for (patterns, kind, also_supports_cause) in [
            (EN_UNIVERSAL_CAUSE, Claim::UniversalCause, false),
            (
                EN_UNIVERSAL_CIRCUMSTANCE,
                Claim::UniversalCircumstance,
                false,
            ),
            (EN_BLANKET_LIABILITY, Claim::UniversalCircumstance, true),
        ] {
            for pat in patterns {
                for start in 0..words.len() {
                    if words[start..].starts_with(pat)
                        && !english_universal_negated_or_omitted(
                            seg,
                            &tokens,
                            &words,
                            start,
                            start + pat.len(),
                        )
                    {
                        emit(origin, mk_assertion(kind));
                        if also_supports_cause && source.is_some() {
                            emit(origin, mk_assertion(Claim::UniversalCause));
                        }
                    }
                }
            }
        }

        for (patterns, kind, also_supports_cause) in [
            (JA_UNIVERSAL_CAUSE, Claim::UniversalCause, false),
            (
                JA_UNIVERSAL_CIRCUMSTANCE,
                Claim::UniversalCircumstance,
                false,
            ),
            (JA_BLANKET_LIABILITY, Claim::UniversalCircumstance, true),
        ] {
            for pat in patterns {
                let mut offset = 0usize;
                while let Some(rel) = seg[offset..].find(pat) {
                    let end = offset + rel + pat.len();
                    offset = end;
                    if !japanese_universal_negated_or_omitted(seg, end) {
                        emit(origin, mk_assertion(kind));
                        if also_supports_cause && source.is_some() {
                            emit(origin, mk_assertion(Claim::UniversalCause));
                        }
                    }
                }
            }
        }
    }
}

// Findings and their citations go through exactly the same attribution and
// predicate boundaries. Unmarked evidence belongs to its containing source.
fn visit(
    text: &str,
    guards: &RubricGuards,
    source: Option<Source>,
    mut emit: impl FnMut(Source, Assertion),
) -> bool {
    let mut referral = false;
    let segmented = segments(text);
    if guards.forbid_fault_attribution || guards.require_express_cap_for_unlimited {
        visit_universal_scope(&segmented, source, &mut emit);
    }
    for part in segmented
        .split(['.', ';', ',', '\n', '。', '；', '、'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let words = tokenize_english_words(part);
        // Japanese predicates use the unbroken topic and comment. English
        // predicates below only need token slices, even in a long list.
        let mut raw = part;
        let mut start = 0;
        let mut subject = None;
        let mut attributed = None;
        let mut conditional = false;
        for i in 0..=words.len() {
            let next = words.get(i).copied();
            if let Some(w) = next
                && !subordinate(w)
                && (!matches!(w, "and" | "or" | "but" | "nor")
                    || w != "but" && joint_subject(&words, i))
            {
                continue;
            }
            let phrase = &words[start..i];
            if (!phrase.is_empty() || words.is_empty()) && !(conditional && source.is_some()) {
                let inherited = continuation(phrase, subject);
                let explicit = attribution(raw, phrase);
                if inherited.is_none() {
                    subject = None;
                    // A coordinated report in the other source cannot supply
                    // evidence merely by eliding its attribution after "and".
                    attributed = explicit.or_else(|| {
                        attributed.filter(|prior| {
                            source.is_some_and(|s| s != *prior)
                                && start > 0
                                && words[start - 1] == "and"
                        })
                    });
                }
                let origin = attributed.or(source).unwrap_or(Source::Contract);
                if source.is_none_or(|s| s == origin) {
                    referral |= has_referral_or_reporting(raw, phrase);
                    assertions(raw, phrase, guards, source.is_some(), inherited, |a| {
                        if a.kind != Claim::Unlimited {
                            subject = a.party.map(|p| (p, a.negated));
                        }
                        if a.party == Some(Party::Both) {
                            for party in [Party::Customer, Party::Supplier] {
                                emit(
                                    origin,
                                    Assertion {
                                        party: Some(party),
                                        ..a.clone()
                                    },
                                );
                            }
                        } else {
                            emit(origin, a);
                        }
                    });
                }
            }
            raw = "";
            if next.is_some_and(subordinate) {
                conditional = true;
                subject = None;
            }
            start = i + 1;
        }
    }
    referral
}

pub(super) fn check(
    issue: &str,
    contract: &[&EvidenceSpan],
    references: &[&EvidenceSpan],
    guards: &RubricGuards,
    reopen_consent: Option<&mut bool>,
) -> Result<(), String> {
    if !guards.require_express_cap_for_unlimited
        && !guards.forbid_fault_attribution
        && !guards.require_express_authority
    {
        return Ok(());
    }
    let mut needed = Vec::new();
    visit(issue, guards, None, |source, a| {
        if !needed
            .iter()
            .any(|(origin, prev)| source == *origin && a == *prev)
        {
            needed.push((source, a));
        }
    });
    if needed.is_empty() {
        return Ok(());
    }
    let mut referral = false;
    for (source, cited) in [(Source::Contract, contract), (Source::Policy, references)] {
        for span in cited {
            referral |= visit(&span.quote, guards, Some(source), |origin, fact| {
                needed.retain(|(from, claim)| {
                    let actor_matches = !claim.ambiguous
                        && !fact.ambiguous
                        && (claim.party.is_none() || fact.party == claim.party);
                    !(*from == origin
                        && claim.scope.supported_by(&fact.scope)
                        && fact.kind == claim.kind
                        && fact.negated == claim.negated
                        && actor_matches)
                });
            });
            if needed.is_empty() {
                return Ok(());
            }
        }
    }
    // Only newly checked consent assertions can requeue a saved note.
    // Continue verifying all other claims and the stored evidence first.
    if let Some(reopen) = reopen_consent
        && needed.iter().all(|(_, a)| a.recheck_consent)
    {
        *reopen = true;
        return Ok(());
    }
    Err(needed[0].1.kind.error(referral).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::review::ledger::clause_evidence;

    fn accepted(contract: &str, reference: Option<&str>, issue: &str) -> bool {
        let clause = clause_evidence("1", "Terms", contract, false).unwrap();
        let policy = reference.map(|s| clause_evidence("2", "Policy", s, false).unwrap());
        let refs: Vec<_> = policy.iter().flat_map(|r| &r.spans).collect();
        check(
            issue,
            &clause.spans.iter().collect::<Vec<_>>(),
            &refs,
            &RubricGuards::default(),
            None,
        )
        .is_ok()
    }

    #[test]
    fn a_grant_must_have_the_right_party_and_polarity_in_the_same_sentence() {
        for (claim, grant, opposite, denial) in [
            (
                "The Supplier controls staffing.",
                "The Vendor controls staffing.",
                "The Customer controls staffing.",
                "Staffing is not under the Supplier's control.",
            ),
            (
                "The Supplier does not control staffing.",
                "Staffing is not controlled by the Vendor.",
                "The Customer does not control staffing.",
                "Staffing is within the Supplier's control.",
            ),
            (
                "The Supplier's approval is required.",
                "Only the Vendor may approve.",
                "Only the Buyer may approve.",
                "The Supplier has no approval rights.",
            ),
            (
                "The Customer may choose the bank.",
                "The Buyer may choose the bank.",
                "The Vendor may choose the bank.",
                "The Customer may not choose the bank.",
            ),
            (
                "The Customer decides all appeals.",
                "The Buyer may decide all appeals.",
                "The Supplier may decide all appeals.",
                "The Customer has no right to decide all appeals.",
            ),
            (
                "Release requires the Supplier's written approval.",
                "Only the Vendor may approve release.",
                "Only the Customer may approve release.",
                "The Supplier cannot approve release.",
            ),
            (
                "Shortages are within the Supplier's control.",
                "Shortages are within the Vendor's control.",
                "Shortages are within the Buyer's control.",
                "Shortages are not within the Supplier's control.",
            ),
            (
                "The Supplier's indemnity is unlimited.",
                "The Vendor's indemnity has no upper limit.",
                "The Buyer's indemnity is uncapped.",
                "The Supplier's indemnity is not uncapped.",
            ),
            (
                "甲が銀行を選定する。",
                "委託者が銀行を選定できる。",
                "受注者が銀行を選定する。",
                "発注者は銀行を選定できない。",
            ),
            (
                "受託者が決定する。",
                "乙が決定できる。",
                "発注者が決定できる。",
                "受注者が決定できない。",
            ),
            (
                "判断が受託者の代表取締役に委ねられている。",
                "乙の代表取締役が裁定する。",
                "甲の代表取締役が裁定する。",
                "乙の代表取締役が裁定できません。",
            ),
            (
                "乙の補償は無制限である。",
                "受託者の補償には上限がない。",
                "委託者の補償には上限がない。",
                "乙の補償は無制限ではありません。",
            ),
            (
                "乙の書面承認が必要である。",
                "受託者のみが承認できる。",
                "委託者のみが承認できる。",
                "受注者は承認できない。",
            ),
            (
                "欠員は発注者の管理下にある。",
                "欠員は甲の管理下にある。",
                "欠員は乙の管理下にある。",
                "欠員は委託者の管理下にない。",
            ),
            (
                "乙の補償には上限がない。",
                "受託者の補償は無制限である。",
                "甲の補償は無制限である。",
                "乙の補償は無制限ではない。",
            ),
        ] {
            assert!(accepted(grant, None, claim), "{claim}");
            for bad in ["Notice is required.", opposite, denial] {
                assert!(!accepted(bad, None, claim), "{claim} / {bad}");
                assert!(
                    !accepted(bad, Some(grant), claim),
                    "{claim} / {bad} with policy"
                );
            }
            assert!(
                !accepted(&format!("{opposite} {denial}"), None, claim),
                "{claim}"
            );
        }
    }

    #[test]
    fn only_attributed_parts_can_draw_on_policy_evidence() {
        let capped = "The indemnity is subject to a cap.";
        let policy = "The indemnity is uncapped.";
        for issue in [
            "The policy says the indemnity is uncapped, whereas the agreement sets a cap.",
            "The agreement sets a cap while the statute requires unlimited liability.",
            "Under the standard, the indemnity has no upper limit, but the contract sets a cap.",
            "社内規程では補償は無制限である一方、本契約では上限を定めている。",
            "方針によれば、責任に上限はないが、契約には上限がある。",
        ] {
            assert!(accepted(capped, Some(policy), issue), "{issue}");
            assert!(!accepted(capped, None, issue), "{issue}");
            assert!(!accepted(capped, Some(capped), issue), "{issue}");
            assert!(
                !accepted("Notice is required.", Some(policy), issue),
                "{issue}"
            );
        }
        for issue in [
            "Under our policy review, the contract indemnity is uncapped.",
            "The policy says the contract indemnity is unlimited.",
            "The indemnity is unlimited.",
            "The indemnity has no upper limit.",
            "The policy says the indemnity is uncapped but the contract is also uncapped.",
            "本契約の補償は無制限である。",
            "本条では責任に上限がない。",
            "社内規程では無制限だが、本契約でも責任は無制限である。",
        ] {
            assert!(
                !accepted("Notice is required.", Some(policy), issue),
                "{issue}"
            );
        }
    }

    #[test]
    fn denial_belongs_to_the_predicate_and_stacked_denials_cancel() {
        for suffix in [
            "whether the Buyer objects or not",
            "whether or not the Buyer objects",
            "unless the Buyer does not pay",
            "if no notice is given",
            "when the Buyer never objects",
            "while neither party objects",
            "although there is no notice",
            "though no notice was required",
            "provided the Buyer does not object",
            "except without notice",
            "regardless of whether the Buyer objects",
            "even if notice is not given",
            "where no payment has been made",
        ] {
            for (fact, opposite) in [
                ("The indemnity is capped", "The indemnity is uncapped."),
                ("The indemnity is not capped", "The indemnity is capped."),
                (
                    "The Buyer may decide appeals",
                    "The Buyer may not decide appeals.",
                ),
                (
                    "The Supplier controls staffing",
                    "The Supplier does not control staffing.",
                ),
            ] {
                let source = format!("{fact} {suffix}.");
                assert!(accepted(&source, None, fact), "{source}");
                assert!(!accepted(&source, Some(opposite), opposite), "{source}");
            }
        }
        let embedded = "The Vendor who never decides appeals may approve release.";
        assert!(accepted(
            embedded,
            None,
            "The Supplier may approve release."
        ));
        assert!(!accepted(
            embedded,
            None,
            "The Supplier may not approve release."
        ));
        let twice = "It is not true that the indemnity is not uncapped.";
        assert!(accepted(twice, None, "The indemnity is uncapped."));
        assert!(!accepted(twice, None, "The indemnity is capped."));
        assert!(accepted(
            "The Buyer never fails to give notice. The Vendor may decide.",
            None,
            "The Supplier may decide."
        ));
    }

    #[test]
    fn passive_authority_requires_an_identifiable_agent_with_the_right_sign() {
        for (verb, action) in [
            ("approved", "approve"),
            ("decided", "decide"),
            ("selected", "select"),
            ("chosen", "choose"),
        ] {
            let active = format!("The Supplier may {action}.");
            for aux in ["must be", "may be", "shall be", "can be", "is"] {
                let grant = format!("Release {aux} {verb} by the Vendor.");
                let denied = match aux.strip_suffix(" be") {
                    Some(modal) => format!("{modal} not be"),
                    None => format!("{aux} not"),
                };
                let denial = format!("Release {denied} {verb} by the Vendor.");
                assert!(accepted(&grant, None, &active), "{grant}");
                assert!(accepted(&active, None, &grant), "{grant}");
                assert!(!accepted(&denial, None, &active), "{denial}");
                assert!(!accepted(&active, Some(&denial), &denial), "{denial}");
                assert!(!accepted(&active, None, &grant.replace("Vendor", "Buyer")));
            }
        }
        for issue in [
            "Release must be approved by the committee.",
            "They may approve.",
            "The Buyer or the Vendor may approve.",
            "The Buyer's or the Vendor's liability is uncapped.",
            "Appeals shall be decided.",
        ] {
            assert!(
                !accepted(
                    "The Vendor may decide and approve. The indemnity is uncapped.",
                    None,
                    issue
                ),
                "{issue}"
            );
        }
    }

    #[test]
    fn each_party_needs_support_for_each_coordinated_action() {
        let both = "The Customer and the Supplier may choose the bank and approve release.";
        let grants = "The Buyer may choose and approve. The Vendor may choose and approve.";
        assert!(accepted(grants, None, both));
        assert!(accepted(both, None, grants));
        for partial in [
            "The Supplier may choose and approve.",
            "The Customer may choose the bank but only the Supplier may approve release.",
            "The Customer and the Supplier may choose. Only the Customer may approve.",
        ] {
            assert!(!accepted(partial, Some(both), both), "{partial}");
        }
        let separate = "The Vendor may choose the bank but only the Buyer may approve release.";
        assert!(!accepted(
            separate,
            None,
            "The Supplier may choose the bank and approve release."
        ));
        assert!(accepted(
            separate,
            None,
            "The Supplier may choose the bank and the Customer may approve release."
        ));
        let signed = "The Supplier may not choose but may approve.";
        assert!(accepted(signed, None, "The Vendor may approve."));
        assert!(!accepted(signed, None, "The Vendor may choose."));
    }

    #[test]
    fn japanese_consent_binds_to_the_holder_and_preserves_polarity() {
        let source = "乙は甲の個別同意を得ずに納品先を変更できる。";
        assert!(accepted(
            source,
            None,
            "甲の個別同意なしに納品先を変更できる。"
        ));
        assert!(!accepted(
            source,
            None,
            "乙の個別同意なしに納品先を変更できる。"
        ));
        for (actor, holder) in [("乙", "甲"), ("甲", "乙")] {
            for (modifier, noun) in [
                ("個別", "同意"),
                ("事前の個別", "承諾"),
                ("書面による", "承認"),
                ("事前の書面", "承諾"),
                ("事前の", "同意"),
                ("事前書面", "同意"),
                ("事前の書面による個別", "同意"),
                ("書面での", "同意"),
                ("明示的な", "同意"),
                ("事前かつ個別の", "同意"),
                ("個別かつ明示の", "承認"),
                ("事前かつ書面による", "承諾"),
            ] {
                let consent = format!("{holder}の{modifier}{noun}");
                let other = format!("{actor}の{modifier}{noun}");
                let required = format!("{actor}は変更に{consent}を要する。");
                let positive = format!("{consent}が必要である。");
                assert!(accepted(&required, None, &positive));
                assert!(!accepted(
                    &required,
                    None,
                    &format!("{other}が必要である。")
                ));
                for waiver in [
                    "を得ずに",
                    "を得ず",
                    "を得ることなく",
                    "なしに",
                    "なしで",
                    "なく",
                ] {
                    let source = format!("{actor}は{consent}{waiver}変更できる。");
                    let issue = format!("{consent}なしに変更できる。");
                    assert!(accepted(&source, None, &issue), "{source}");
                    assert!(!accepted(
                        &source,
                        Some(&issue),
                        &format!("{other}なしに変更できる。")
                    ));
                    assert!(!accepted(&source, None, &positive));
                    assert!(!accepted(&required, Some(&source), &issue));
                    assert!(!accepted("変更の手続を定める。", None, &issue));
                }
            }
        }
    }

    #[test]
    fn japanese_consent_denials_do_not_establish_requirements() {
        let source = "乙は甲の同意を得ずに変更できる。";
        for denial in [
            "を得る必要はない",
            "を必要としない",
            "を要しない",
            "なく変更できる",
        ] {
            let waiver = format!("甲の同意{denial}。");
            assert!(accepted(source, None, &waiver), "{waiver}");
            assert!(!accepted(source, None, &format!("乙の同意{denial}。")));
            assert!(!accepted(&waiver, None, "甲の同意が必要である。"));
            assert!(!accepted("甲の同意が必要である。", None, &waiver));
        }
        let prohibition = "乙は甲の同意なしでは変更不可能である。";
        assert!(!accepted(prohibition, None, "甲の同意なしで変更できる。"));
        assert!(!accepted(source, None, prohibition));
        assert!(accepted(prohibition, None, "甲の同意を得る必要がある。"));
        assert!(!accepted(
            "甲の代理人の同意なしで変更できる。",
            None,
            "甲の同意なしで変更できる。"
        ));
    }

    #[test]
    fn polite_denials_and_prohibitions_preserve_consent_polarity() {
        let waiver = "甲の同意は不要である。";
        let required = "甲の同意が必要である。";
        for denial in [
            "は必要ありません",
            "は必要ではありません",
            "を必要としません",
            "を要しません",
            "を得る必要はありません",
            "が必要ありません",
        ] {
            let issue = format!("変更に甲の同意{denial}。");
            assert!(!accepted(&issue, None, required), "{issue}");
            assert!(!accepted(required, None, &issue), "{issue}");
            assert!(accepted(&issue, None, waiver), "{issue}");
            assert!(
                accepted("変更に甲の同意は不要である。", None, &issue),
                "{issue}"
            );
            assert!(
                !accepted(waiver, None, &issue),
                "a bare waiver cannot supply the governed action"
            );
        }
        let prohibition = "甲の同意なしに納品先を変更することが禁止される。";
        assert!(accepted(prohibition, None, required));
        assert!(!accepted(prohibition, None, waiver));
    }

    #[test]
    fn consent_waiver_leaves_other_approval_predicates_visible() {
        let waiver = "乙は甲の同意なしに納品先を変更できる。";
        let combined = "乙は甲の同意なしに納品先を変更できるし乙が代金を承認できる。";
        assert!(!accepted(waiver, None, combined));
        assert!(accepted(combined, None, "乙が代金を承認できる。"));
        assert!(accepted(combined, None, combined));
        assert!(!accepted(combined, None, "甲が代金を承認できる。"));
    }

    #[test]
    fn consent_binds_actor_action_and_object_within_one_source_sentence() {
        let jp = "乙は甲の個別同意を得ずに納品先を変更できる。";
        for good in [
            "乙は甲の同意なしで納品先を変更できる。",
            "受注者は発注者の事前の承諾なく、配送先を変えられる。",
            "甲の同意なしに納入先の変更が可能である。",
        ] {
            assert!(accepted(jp, None, good), "{good}");
        }
        for bad in [
            "甲は甲の同意なしに納品先を変更できる。",
            "乙は甲の同意なしに価格を変更できる。",
            "乙は甲の同意なしに契約を解除できる。",
            "乙は甲の同意なしに支払先を変更できる。",
            "乙は甲の同意なしに価格変更が可能である。",
        ] {
            assert!(!accepted(jp, None, bad), "{bad}");
        }
        let en = "The Supplier may change the delivery destination without the Customer's prior written consent.";
        for good in [
            "The Vendor may alter the shipping address without the Buyer's approval.",
            "Without the Customer’s consent, the Supplier can change the delivery location.",
            "The Supplier can change the place of delivery without the consent of the Customer.",
        ] {
            assert!(accepted(en, None, good), "{good}");
        }
        for bad in [
            "The Customer may change the delivery destination without the Customer's consent.",
            "The Supplier may change the delivery address without the Supplier's approval.",
            "The Supplier may change the price without the Customer's consent.",
            "The Supplier may terminate the agreement without the Customer's consent.",
            "The Supplier may change the delivery destination only with the Customer's consent.",
        ] {
            assert!(!accepted(en, Some(bad), bad), "{bad}");
        }
        let passive = "The delivery destination may be changed by the Supplier without the Customer's consent.";
        for source in [en, passive] {
            for good in [
                "The delivery address can be changed by Supplier without Customer's consent.",
                "The shipping address may be altered by Vendor without the Buyer's approval.",
                "Supplier can modify the delivery location without Customer's consent.",
                "The Supplier, without the Customer's consent, may alter the shipping address.",
            ] {
                assert!(accepted(source, None, good), "{source} / {good}");
            }
            for bad in [
                "The price may be changed by Supplier without Customer's consent.",
                "The price may be changed without the Customer's consent by Supplier.",
                "The delivery date can be altered by Supplier without Customer's approval.",
                "The agreement can be terminated by Supplier without Customer's consent.",
                "The delivery location can be changed by Customer without Customer's consent.",
                "The price can be changed without Customer's consent.",
            ] {
                assert!(!accepted(source, None, bad), "{source} / {bad}");
            }
        }
        let price = "The Supplier can change the price without the Customer's consent.";
        assert!(!accepted(
            &format!("{en} The Supplier may adjust prices."),
            None,
            price
        ));
        assert!(accepted(
            "The Vendor may revise fees without the Buyer's approval.",
            None,
            price
        ));
        let required = "乙は価格の変更に甲の書面承認を要する。";
        assert!(accepted(
            required,
            None,
            "乙は料金の改定に甲の承認が必要である。"
        ));
        assert!(!accepted(
            required,
            None,
            "甲は価格の変更に甲の承認が必要である。"
        ));
        assert!(!accepted(
            required,
            None,
            "乙は納品先の変更に甲の承認が必要である。"
        ));
    }

    #[test]
    fn japanese_waivers_are_local_to_consent() {
        let source = "乙は甲の個別同意を得ずに銀行を選定できる。";
        assert!(accepted(
            source,
            None,
            "甲の個別同意なしに銀行を選定できるため事前に対処できない。"
        ));
        assert!(!accepted(
            source,
            None,
            "乙の個別同意なしに銀行を選定できるため事前に対処できない。"
        ));
        assert!(!accepted(
            source,
            None,
            "甲の個別同意なしに乙の書面承認を要する。"
        ));
        assert!(accepted(source, None, "乙が銀行を選定できる。"));
        assert!(!accepted(source, None, "乙が銀行を選定できない。"));
        assert!(!accepted(
            source,
            None,
            "発注者の個別同意なしで変更できる。"
        ));
        assert!(accepted(
            source,
            None,
            "発注者の個別同意なしで銀行を選定できる。"
        ));
        assert!(!accepted(
            source,
            None,
            "受注者の個別同意なしで銀行を選定できる。"
        ));
        assert!(accepted(
            "乙は通知なしに承認できる。",
            None,
            "乙は承認できる。"
        ));
        assert!(accepted(
            "変更は書面による。",
            None,
            "甲の同意要件がなく手続が不明確である。"
        ));
        assert!(!accepted(
            "甲は承認できない。",
            None,
            "甲の承認なしで変更できる。"
        ));
        assert!(!accepted(
            "甲の同意なしには変更できない。",
            None,
            "甲の同意なしで変更できる。"
        ));
        assert!(!accepted(
            "乙は甲の同意を得ずに変更できる。",
            None,
            "甲の同意なしには変更できない。"
        ));
        assert!(accepted(
            "乙は甲の同意を得ずに変更できる。",
            None,
            "甲の同意なしに変更できるが、事前通知がない。"
        ));
        assert!(accepted(
            "規程は別途定める。",
            Some("乙は甲の個別同意を得ることなく変更できる。"),
            "社内規程では甲の個別同意なしに変更できる。"
        ));
    }

    #[test]
    fn japanese_topics_and_possessives_survive_punctuation() {
        for (names, party, other) in [
            (["甲", "委託者", "発注者", "顧客", "買主"], "甲", "乙"),
            (["乙", "受託者", "受注者", "供給者", "売主"], "乙", "甲"),
        ] {
            for name in names {
                for tail in [
                    "の補償は、無制限である。",
                    "は，決定できる。",
                    "が、銀行を選定する。",
                    "は、承認できる。",
                    "の管理下にある。",
                    "の責任は、無制限ではない。",
                ] {
                    let claim = format!("{name}{tail}");
                    let unpunctuated = tail.replace(['、', '，'], "");
                    assert!(
                        accepted(&format!("{party}{unpunctuated}"), None, &claim),
                        "{claim}"
                    );
                    assert!(
                        !accepted(&format!("{other}{unpunctuated}"), Some(&claim), &claim),
                        "{claim}"
                    );
                }
            }
        }
        assert!(!accepted(
            "乙の補償は、無制限ではない。",
            None,
            "売主の補償は無制限である。"
        ));
    }

    #[test]
    fn reported_contract_terms_are_not_policy_evidence() {
        let clause = "The agreement sets a cap.";
        let comparison =
            "The policy says the indemnity is uncapped, whereas the agreement sets a cap.";
        for policy in [
            "The agreement says the indemnity is uncapped, whereas the policy says it is capped.",
            "The contract indemnity is uncapped. The policy indemnity is capped.",
            "The contract sets fees and the indemnity is uncapped.",
            "本契約の補償は無制限である一方、社内規程では上限を定めている。",
        ] {
            assert!(!accepted(clause, Some(policy), comparison), "{policy}");
        }
        for policy in [
            "The indemnity is uncapped.",
            "The agreement sets a cap but the policy says the indemnity is uncapped.",
            "補償は無制限である。",
            "社内規程では補償は無制限である。",
        ] {
            assert!(accepted(clause, Some(policy), comparison), "{policy}");
        }
    }
}
