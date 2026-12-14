//! Canonical comparison keys. Never rewrite the original source, quotations or offsets.
use super::{ingest::parse_japanese_numeral, ledger::fold_fullwidth_ascii_pub};
use std::collections::BTreeSet;
use std::sync::OnceLock;

pub fn simplified(c: char, schema: u64) -> bool {
    // The 107-codepoint difference is frozen from 239e4b6. An existing
    // Japanese session must still validate on resume under its own filter.
    if schema == 1 && include_str!("simplified_v1_exempt.txt").contains(c) {
        return false;
    }
    static TABLE: OnceLock<BTreeSet<char>> = OnceLock::new();
    TABLE
        .get_or_init(|| include_str!("simplified.txt").trim().chars().collect())
        .contains(&c)
}
fn digit(c: char) -> bool {
    c.is_ascii_digit() || "０１２３４５６７８９〇零一二三四五六七八九十百千万".contains(c)
}
fn num(s: &str) -> Option<(&str, u32)> {
    let n = s.find(|c| !digit(c)).unwrap_or(s.len());
    Some((&s[n..], parse_japanese_numeral(&s[..n])?))
}
fn japanese(s: &str) -> Option<(usize, String)> {
    japanese_with(s, num)
}

fn japanese_with(s: &str, num: fn(&str) -> Option<(&str, u32)>) -> Option<(usize, String)> {
    let (tail, n) = num(s.strip_prefix('第')?)?;
    let unit = tail.chars().next()?;
    if !matches!(unit, '条' | '項' | '号') {
        return None;
    }
    let mut rest = &tail[unit.len_utf8()..];
    let mut result = format!("第{n}{unit}");
    if unit == '条' {
        while let Some((after, sub)) = rest.strip_prefix('の').and_then(num) {
            result.push_str(&format!("の{sub}"));
            rest = after;
        }
        if let Some((after, p)) = rest.strip_prefix('第').and_then(num)
            && let Some(after) = after.strip_prefix('項')
        {
            result.push_str(&format!("第{p}項"));
            rest = after;
        }
    }
    Some((s.len() - rest.len(), result))
}
// Compare a complete article, including chained subarticles. Paragraphs
// still refer to the enclosing article. Inputs have already been folded.
pub(super) fn article(text: &str) -> Option<&str> {
    let (tail, _) = num(text.strip_prefix('第')?)?;
    let mut rest = tail.strip_prefix('条')?;
    while let Some((next, _)) = rest.strip_prefix('の').and_then(num) {
        rest = next;
    }
    Some(&text[..text.len() - rest.len()])
}

fn statute_before(text: &str) -> Option<&str> {
    let name = text
        .trim_end_matches(|c: char| {
            c.is_whitespace()
                || c.is_ascii_punctuation()
                || "・、。「」『』【】（）〔〕：，／－—‐".contains(c)
        })
        .rsplit(|c: char| !matches!(c, '一'..='鿿'))
        .next()?;
    name.ends_with('法').then_some(name)
}

// Earlier receipts kept only the last digit of a run like 四一五.
// Reproduce that behaviour only when verifying the old attachment list.
fn legacy_num(s: &str) -> Option<(&str, u32)> {
    let (tail, parsed) = num(s)?;
    let digits = &s[..s.len() - tail.len()];
    if digits.chars().all(|c| "一二三四五六七八九".contains(c)) {
        return Some((tail, parsed % 10));
    }
    Some((tail, parsed))
}

pub fn normalise(raw: &str) -> String {
    normalise_links(raw, false)
}

pub(super) fn normalise_links(raw: &str, legacy: bool) -> String {
    let folded = fold_fullwidth_ascii_pub(raw);
    let mut s = folded.as_str();
    let mut out = String::new();
    while let Some(c) = s.chars().next() {
        if let Some((n, v)) = japanese_with(s, if legacy { legacy_num } else { num }) {
            out.push_str(&v);
            s = &s[n..]
        } else {
            out.push(c);
            s = &s[c.len_utf8()..]
        }
    }
    out
}
pub fn heading(text: &str) -> Option<&str> {
    let s = text.trim_start();
    if let Some((n, _)) = japanese(s) {
        return Some(&s[..n]);
    }
    let mut parts = s.split_whitespace();
    let prefix = parts.next()?;
    if matches!(
        prefix.to_ascii_lowercase().as_str(),
        "article" | "section" | "clause"
    ) {
        let id = parts.next()?;
        if id.starts_with(|c: char| c.is_ascii_digit()) {
            return Some(&s[..s.find(id)? + id.len()]);
        }
    }
    None
}

// Remove only complete, unambiguous locators backed by a cited source.
pub fn authorised(text: &str, sources: &[&str]) -> String {
    let normal = normalise(text);
    let evidence: Vec<_> = sources
        .iter()
        .map(|v| normalise(v).to_ascii_lowercase())
        .collect();
    let mut s = normal.as_str();
    let mut out = String::new();
    while let Some(c) = s.chars().next() {
        let length = if let Some((len, _)) = japanese(s) {
            Some(len)
        } else if matches!(c, 'A' | 'a' | 'S' | 's' | 'C' | 'c')
            && !out.ends_with(|v: char| v.is_ascii_alphanumeric())
        {
            let lower = s.get(..s.len().min(7)).unwrap_or("").to_ascii_lowercase();
            if ["article", "clause ", "section"]
                .iter()
                .any(|p| lower.starts_with(p))
            {
                let digits = s[7..].trim_start();
                let n = digits
                    .bytes()
                    .take_while(|b| b.is_ascii_digit() || *b == b'.')
                    .count();
                (n > 0).then(|| s.len() - digits.len() + digits[..n].trim_end_matches('.').len())
            } else {
                None
            }
        } else {
            None
        };
        if let Some(n) = length
            && n > 0
        {
            let key = s[..n].to_ascii_lowercase();
            let statute = statute_before(&out);
            if evidence.iter().any(|src| {
                src.match_indices(&key).any(|(i, _)| {
                    let tail = &src[i + key.len()..];
                    statute.is_none_or(|name| statute_before(&src[..i]) == Some(name))
                        && !tail.starts_with(|c: char| c.is_ascii_digit())
                        && tail.strip_prefix('の').and_then(num).is_none()
                        && !tail
                            .strip_prefix('.')
                            .is_some_and(|r| r.starts_with(|v: char| v.is_ascii_digit()))
                })
            }) {
                out.push(' ');
                s = &s[n..];
                continue;
            }
        }
        out.push(c);
        s = &s[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn statute_keys() {
        assert_eq!(
            normalise("民法第四百十五条 第二十三条第一項 第三条の二"),
            "民法第415条 第23条第1項 第3条の2"
        );
        assert_eq!(normalise("第２３条第１項"), "第23条第1項");
        assert_eq!(
            normalise("第四一五条 第四〇五条 第四零五条"),
            "第415条 第405条 第405条"
        );
        assert_eq!(parse_japanese_numeral("一二十"), None);
        for join in ["", " ", "　", "・", "（", "： ", "、"] {
            let key = format!("民法{join}第四一五条");
            assert!(!authorised(&key, &["民法 第四百十五条"]).contains('第'));
            assert!(authorised(&key, &["他法第415条", "民法第五条"]).contains('第'));
            assert!(authorised(&key, &["民法第5条、他法第415条"]).contains('第'));
        }
        assert_eq!(article("第3条の2の3第4項"), Some("第3条の2の3"));
        assert!(!authorised("民法第415条", &["民法 第四百十五条"]).contains('第'));
        assert!(authorised("民法第415条", &["他法 第四百十五条"]).contains('第'));
        assert!(authorised("第23条第2項", &["第二十三条第一項"]).contains('第'));
        assert!("国体会証拠机異".chars().all(|c| !simplified(c, 2)));
        assert!(simplified('异', 2));
        assert!(!simplified('异', 1));
    }
}
