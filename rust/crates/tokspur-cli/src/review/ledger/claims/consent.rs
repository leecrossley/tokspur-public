//! Keep the consent holder separate from the party exercising a permission.
//! Match the local action, including its object when stated, on the same fact.
use super::{Assertion, Claim, Party, english_party};

#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Scope {
    actor: Option<Party>,
    verb: Option<String>,
    object: Option<String>,
}

impl Scope {
    pub(super) fn supported_by(&self, fact: &Self) -> bool {
        self.actor.is_none_or(|p| fact.actor == Some(p))
            && (self.verb.is_none() || self.verb == fact.verb)
            && (self.object.is_none() || self.object == fact.object)
    }
}

fn object_name(noun: &str) -> &str {
    match noun {
        "納品先"
        | "納入先"
        | "配送先"
        | "送付先"
        | "届先"
        | "届け先"
        | "引渡場所"
        | "納品場所"
        | "納入場所"
        | "配送場所"
        | "配送先住所"
        | "納品先住所"
        | "delivery location"
        | "delivery address"
        | "delivery destination"
        | "shipping address"
        | "shipping destination"
        | "place of delivery"
        | "destination"
        | "delivery point"
        | "ship to address" => "destination",
        "価格" | "代金" | "料金" | "利用料" | "単価" | "金額" | "price" | "prices" | "fee"
        | "fees" | "pricing" | "charges" => "price",
        "契約" | "本契約" | "agreement" | "contract" => "contract",
        "銀行" | "bank" => "bank",
        _ if noun.ends_with("機種") => "model",
        _ if noun.ends_with("閾値") => "threshold",
        _ => noun,
    }
}

pub(super) fn japanese(text: &str, consent_end: Option<usize>) -> Scope {
    let text = text.split("ため").next().unwrap_or(text);
    let actor = if consent_end.is_some() {
        text.match_indices(['甲', '乙']).find_map(|(i, p)| {
            text[i + p.len()..]
                .starts_with(['が', 'は'])
                .then_some(if p == "甲" {
                    Party::Customer
                } else {
                    Party::Supplier
                })
        })
    } else {
        None
    };
    let mut scope = Scope {
        actor,
        ..Scope::default()
    };
    let action = [
        ("変更", "change"),
        ("変え", "change"),
        ("改定", "change"),
        ("改訂", "change"),
        ("切替", "change"),
        ("切り替え", "change"),
        ("更新", "change"),
        ("解除", "terminate"),
        ("解約", "terminate"),
        ("終了", "terminate"),
        ("廃止", "discontinue"),
        ("中止", "discontinue"),
        ("停止", "suspend"),
        ("選定", "select"),
        ("選択", "select"),
        ("譲渡", "assign"),
        ("交付", "release"),
        ("開示", "disclose"),
        ("再委託", "subcontract"),
    ]
    .into_iter()
    .filter_map(|(term, verb)| text.find(term).map(|pos| (pos, verb)))
    .min();
    if let Some((pos, verb)) = action {
        scope.verb = Some(verb.into());
        let start = consent_end.filter(|at| *at <= pos).unwrap_or(0);
        let before = &text[start..pos];
        if let Some(obj) = before.strip_suffix(['を', 'の', 'が', 'は']) {
            let name = obj
                .rsplit(['が', 'は', 'に', 'で', 'の', 'を', '、', ' '])
                .next()
                .unwrap_or("");
            if !name.is_empty() && !matches!(name, "甲" | "乙" | "本") {
                scope.object = Some(object_name(name).into());
            }
        } else if let Some(noun) = ["納品先", "納入先", "配送先", "価格", "料金", "代金", "契約"]
            .into_iter()
            .find(|n| before.ends_with(n))
        {
            // Noun compounds such as 価格変更 have no case particle.
            scope.object = Some(object_name(noun).into());
        }
    } else if let Some((obj, verb)) = text.rsplit_once('を') {
        // Keep an unrecognised object/verb pair literal. Do not mistake the
        // consent-taking verb itself for the action it governs.
        let name = obj
            .rsplit(['が', 'は', 'に', 'で', 'の', 'を', '、', ' '])
            .next()
            .unwrap_or("");
        let stem: String = verb
            .chars()
            .take_while(|c| matches!(c, '一'..='鿿'))
            .collect();
        if !name.is_empty()
            && !stem.is_empty()
            && !stem.starts_with('得')
            && !["同意", "承諾", "承認", "許可", "認可"]
                .iter()
                .any(|n| name.ends_with(n))
        {
            scope.verb = Some(stem);
            scope.object = Some(object_name(name).into());
        }
    }
    scope
}

// Use the same noun normalisation on both sides of a passive transformation.
// The object precedes the modal in "the address may be changed by Supplier".
fn english_object(words: &[&str]) -> Option<String> {
    let &first = words.first()?;
    for n in (2..=words.len().min(3)).rev() {
        let phrase = words[..n].join(" ");
        let normalized = object_name(&phrase);
        if normalized != phrase {
            return Some(normalized.to_owned());
        }
    }
    if matches!(first, "delivery" | "shipping") && words.len() >= 2 {
        return Some(words[..2].join(" "));
    }
    Some(object_name(first).to_owned())
}

fn passive_object(words: &[&str]) -> Option<String> {
    let mut subject = words;
    while let Some((&last, rest)) = subject.split_last()
        && matches!(
            last,
            "may"
                | "can"
                | "could"
                | "will"
                | "must"
                | "shall"
                | "not"
                | "cannot"
                | "has"
                | "have"
                | "be"
                | "been"
                | "is"
                | "are"
                | "was"
                | "were"
        )
    {
        subject = rest;
    }
    let start = subject
        .iter()
        .rposition(|w| {
            matches!(
                *w,
                "the" | "a" | "an" | "this" | "its" | "consent" | "permission" | "approval"
            )
        })
        .map_or(0, |i| i + 1);
    english_object(&subject[start..])
}

pub(super) fn english(words: &[&str], actor: Option<Party>) -> Scope {
    let mut scope = Scope {
        actor,
        ..Scope::default()
    };
    for (i, &word) in words.iter().enumerate() {
        let passive = matches!(
            words[..i].last().copied(),
            Some("be" | "been" | "is" | "are" | "was" | "were")
        );
        let verb = match word {
            "change" | "changes" | "changing" | "alter" | "altering" | "modify" | "modifying"
            | "adjust" | "revise" | "update" | "switch" | "amend" | "changed" | "altered"
            | "modified" | "adjusted" | "revised" | "updated" | "switched" | "amended" => "change",
            "terminate" | "terminating" | "termination" | "end" | "cancel" | "rescind"
            | "terminated" | "ended" | "cancelled" | "canceled" | "rescinded" => "terminate",
            "release" | "released" | "releasing" => "release",
            "obtain" if words[i + 1..].contains(&"deposit") => "release",
            "select" | "choose" | "selected" | "chosen" => "select",
            "assign" | "transfer" | "assigned" | "transferred" => "assign",
            "disclose" | "disclosure" | "disclosed" => "disclose",
            "suspend" | "suspended" => "suspend",
            "discontinue" | "discontinued" => "discontinue",
            "subcontract" | "subcontracted" => "subcontract",
            _ if passive
                && word.ends_with("ed")
                && !matches!(
                    word,
                    "required"
                        | "authorised"
                        | "authorized"
                        | "permitted"
                        | "allowed"
                        | "needed"
                        | "approved"
                ) =>
            {
                word
            }
            _ if i > 0
                && matches!(words[i - 1], "may" | "can" | "must")
                && !matches!(
                    word,
                    "not"
                        | "only"
                        | "obtain"
                        | "get"
                        | "need"
                        | "require"
                        | "approve"
                        | "consent"
                        | "act"
                        | "do"
                        | "be"
                        | "have"
                ) =>
            {
                word
            }
            _ => continue,
        };
        scope.verb = Some(verb.into());
        if passive && (word.ends_with("ed") || word == "chosen") {
            scope.actor = words[i + 1..]
                .iter()
                .position(|w| *w == "by")
                .and_then(|j| {
                    words[i + 2 + j..]
                        .iter()
                        .take(2)
                        .find_map(|w| english_party(w))
                });
            scope.object = passive_object(&words[..i]);
            break;
        }
        let direct: Vec<_> = words[i + 1..]
            .iter()
            .copied()
            .skip_while(|s| matches!(*s, "the" | "a" | "an" | "its" | "of" | "this"))
            .take_while(|s| {
                !matches!(
                    *s,
                    "without"
                        | "must"
                        | "may"
                        | "shall"
                        | "can"
                        | "with"
                        | "requires"
                        | "only"
                        | "subject"
                        | "unless"
                        | "is"
                        | "by"
                        | "to"
                        | "at"
                        | "in"
                        | "for"
                )
            })
            .take(3)
            .collect();
        if !direct.is_empty() {
            scope.object = english_object(&direct);
        } else if i > 0
            && matches!(word, "change" | "changes" | "termination")
            && !matches!(words[i - 1], "may" | "can" | "to" | "a" | "the")
        {
            scope.object = Some(object_name(words[i - 1]).into());
        }
        break;
    }
    scope
}

// Resolve "without the Buyer's consent" and "without the consent of
// the Buyer" independently of the nearest subject of the main verb.
pub(super) fn english_consent(words: &[&str]) -> Option<Assertion> {
    let noun = words
        .iter()
        .position(|w| matches!(*w, "consent" | "approval" | "permission"))?;
    let before = &words[..noun];
    let after = &words[noun + 1..];
    let owner = before
        .iter()
        .rposition(|w| english_party(w).is_some() && w.ends_with("'s"))
        .or_else(|| {
            before
                .iter()
                .rposition(|w| *w == "without" || *w == "with")
                .and_then(|i| {
                    before[i..]
                        .iter()
                        .position(|w| english_party(w).is_some())
                        .map(|j| i + j)
                })
        })
        .or_else(|| {
            after.strip_prefix(&["of"]).and_then(|rest| {
                rest.iter()
                    .take(2)
                    .position(|w| english_party(w).is_some())
                    .map(|i| noun + 2 + i)
            })
        })?;
    let holder = english_party(words[owner])?;
    let without = before.iter().rposition(|w| *w == "without");
    let negative = before
        .iter()
        .any(|w| matches!(*w, "cannot" | "can't" | "not" | "never"));
    let waived = if without.is_some() {
        !negative
    } else if after.starts_with(&["is", "not", "required"])
        || after.starts_with(&["is", "unnecessary"])
    {
        true
    } else if before.iter().any(|w| {
        matches!(
            *w,
            "requires" | "require" | "needs" | "need" | "obtain" | "with"
        )
    }) || after.starts_with(&["is", "required"])
        || before.ends_with(&["subject", "to"])
    {
        negative
    } else {
        return None;
    };
    let actor = words.iter().enumerate().find_map(|(i, w)| {
        (i != owner && !w.ends_with("'s"))
            .then(|| english_party(w))
            .flatten()
    });
    Some(Assertion {
        kind: if waived {
            Claim::ConsentWaiver
        } else {
            Claim::Approval
        },
        party: Some(holder),
        scope: english(words, actor),
        recheck_consent: true,
        negated: false,
        ambiguous: false,
    })
}
