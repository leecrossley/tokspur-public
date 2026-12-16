//! Integration tests for `v0.12.0` native Word `.docx` review & redline export (`#144`)
//! and local zero-egress `stdio` MCP server (`#145`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use tokspur_cli::VERSION;
use tokspur_cli::layout::{CheckoutLayout, ModelProfile, RuntimeLayout, StagedLayout};
use tokspur_cli::mcp::{McpOptions, run_mcp_stdio};
use tokspur_cli::review::deflate::deflate_raw_fixed;
use tokspur_cli::review::docx_export::{DocxExportOptions, export_reviewed_docx, read_docx_parts};
use tokspur_cli::review::ingest::{crc32_ieee, ingest_document_file};
use tokspur_cli::review::ledger::{json_str, sha256_hex};
use tokspur_cli::state::format_pretty_sorted_json;
use tokspur_json::{Json, Kind, parse_json};

static NEXT_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempWorkspace {
    dir: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        let base = fs::canonicalize(std::env::temp_dir()).unwrap();
        let seq = NEXT_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!(
            "tokspur-v012-test-{label}-{}-{seq}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.dir));
    }
}

fn repo_root() -> PathBuf {
    fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(3)
            .unwrap(),
    )
    .unwrap()
}

fn checkout_layout_at(state_root: &Path) -> RuntimeLayout {
    let root = repo_root();
    RuntimeLayout::Checkout(CheckoutLayout {
        model: ModelProfile::FlashNext,
        root: root.clone(),
        state_root: state_root.to_path_buf(),
        state_root_overridden: state_root != root,
    })
}

/// Builds a multi-entry PKZIP `.docx` archive with optional DEFLATE compression and optional
/// bit-3 streaming data descriptors so both stored and streaming Word packages are exercised.
fn build_multi_part_docx(
    parts: &[(&str, &[u8])],
    use_deflate: bool,
    use_bit3_descriptor: bool,
) -> Vec<u8> {
    let mut zip = Vec::new();
    let mut cd_entries: Vec<(String, u16, u16, u32, u32, u32, u32)> = Vec::new();

    for &(name, raw) in parts {
        let local_offset = zip.len() as u32;
        let crc = crc32_ieee(raw);
        let payload = if use_deflate {
            deflate_raw_fixed(raw)
        } else {
            raw.to_vec()
        };
        let method: u16 = if use_deflate { 8 } else { 0 };
        let flags: u16 = if use_bit3_descriptor { 0x0808 } else { 0x0800 };
        let comp_size = payload.len() as u32;
        let uncomp_size = raw.len() as u32;
        let name_bytes = name.as_bytes();

        zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&flags.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        if use_bit3_descriptor {
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
        } else {
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&comp_size.to_le_bytes());
            zip.extend_from_slice(&uncomp_size.to_le_bytes());
        }
        zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(name_bytes);
        zip.extend_from_slice(&payload);

        if use_bit3_descriptor {
            zip.extend_from_slice(&[0x50, 0x4b, 0x07, 0x08]);
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&comp_size.to_le_bytes());
            zip.extend_from_slice(&uncomp_size.to_le_bytes());
        }

        cd_entries.push((
            name.to_owned(),
            flags,
            method,
            crc,
            comp_size,
            uncomp_size,
            local_offset,
        ));
    }

    let cd_offset = zip.len() as u32;
    for (name, flags, method, crc, comp_size, uncomp_size, local_offset) in &cd_entries {
        let name_bytes = name.as_bytes();
        zip.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&flags.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&comp_size.to_le_bytes());
        zip.extend_from_slice(&uncomp_size.to_le_bytes());
        zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&local_offset.to_le_bytes());
        zip.extend_from_slice(name_bytes);
    }
    let cd_size = (zip.len() as u32) - cd_offset;
    let count = cd_entries.len() as u16;

    zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&count.to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip
}

/// Validates well-formed XML tag nesting across any generated/patched OOXML document.
fn assert_well_formed_xml_nesting(xml: &str, label: &str) {
    let mut stack: Vec<String> = Vec::new();
    let bytes = xml.as_bytes();
    let mut pos = 0usize;

    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--") {
                let end = xml[pos + 4..].find("-->").expect("closed XML comment");
                pos += 4 + end + 3;
                continue;
            }
            if xml[pos..].starts_with("<![CDATA[") {
                let end = xml[pos + 9..].find("]]>").expect("closed CDATA");
                pos += 9 + end + 3;
                continue;
            }
            if xml[pos..].starts_with("<?") {
                let end = xml[pos + 2..].find("?>").expect("closed PI");
                pos += 2 + end + 2;
                continue;
            }
            let mut end = pos + 1;
            let mut quote: Option<u8> = None;
            while end < bytes.len() {
                let b = bytes[end];
                if let Some(q) = quote {
                    if b == q {
                        quote = None;
                    }
                } else if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    break;
                }
                end += 1;
            }
            assert!(end < bytes.len(), "{label}: unterminated tag");
            let inside = xml[pos + 1..end].trim();
            pos = end + 1;
            if inside.is_empty() || inside.starts_with('!') {
                continue;
            }
            if let Some(after_slash) = inside.strip_prefix('/') {
                let name = after_slash
                    .trim()
                    .split(char::is_whitespace)
                    .next()
                    .unwrap();
                let open = stack
                    .pop()
                    .unwrap_or_else(|| panic!("{label}: unexpected closing </{name}>"));
                assert_eq!(
                    open, name,
                    "{label}: mismatched XML tag: opened <{open}>, closed </{name}>"
                );
            } else if !inside.ends_with('/') {
                let name = inside
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap();
                stack.push(name.to_owned());
            }
        } else {
            let next_lt = xml[pos..].find('<').map_or(bytes.len(), |rel| pos + rel);
            let text_chunk = &xml[pos..next_lt];
            assert!(
                !text_chunk.contains('<') && !text_chunk.contains('>'),
                "{label}: unescaped angle bracket in text node"
            );
            pos = next_lt;
        }
    }
    assert!(
        stack.is_empty(),
        "{label}: unclosed XML elements remaining on stack: {stack:?}"
    );
}

/// Extracts all `w:id="..."` values for a given self-closing or opening OOXML element name.
fn collect_element_w_ids(xml: &str, element_name: &str) -> Vec<u64> {
    let mut ids = Vec::new();
    let needle = format!("<{element_name}");
    let mut search = xml;
    while let Some(pos) = search.find(&needle) {
        let after = &search[pos + needle.len()..];
        if after
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_whitespace() || c == '/' || c == '>')
            && let Some(end) = after.find('>')
        {
            let attrs = &after[..end];
            if let Some(id_pos) = attrs.find("w:id=\"") {
                let rest = &attrs[id_pos + 6..];
                if let Some(q_end) = rest.find('"') {
                    let id_num = rest[..q_end].parse::<u64>().unwrap();
                    ids.push(id_num);
                }
            }
        }
        search = &search[pos + needle.len()..];
    }
    ids
}

fn sample_styles_xml() -> &'static [u8] {
    br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
  </w:style>
</w:styles>"#
}

fn sample_content_types_xml() -> &'static [u8] {
    br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"#
}

fn sample_rels_with_collision_xml() -> &'static [u8] {
    br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rIdTokspurComments" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/customXml" Target="../customXml/item1.xml"/>
</Relationships>"#
}

fn english_contract_document_xml() -> &'static str {
    r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Clause 1: Definitions</w:t></w:r></w:p>
    <w:p><w:r><w:t>Confidential Information means all proprietary technical &amp; commercial data disclosed under &lt;Schedule A&gt; &gt; Tier 1.</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Clause 2: Payment and Fees</w:t></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Introductory lead-in. Customer shall pay all invoices within 15 days &amp; waives set-off rights. Late balances accrue interest.</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Clause 3: Limitation of Liability</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t> Pursuant to Clause 1, Supplier aggregate </w:t></w:r>
      <w:r><w:rPr><w:i/></w:rPr><w:t>liability is capped at £1,000.</w:t></w:r>
    </w:p>
    <w:bookmarkStart w:id="7" w:name="ExistingAnchor"/>
    <w:bookmarkEnd w:id="7"/>
  </w:body>
</w:document>"#
}

fn japanese_contract_document_xml() -> &'static str {
    r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>第1条（定義）</w:t></w:r></w:p>
    <w:p><w:r><w:t>秘密情報とは、甲又は乙が開示した技術上&amp;営業上の情報をいう。</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>第2条（検査及び支払）</w:t></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>前文の定め。検査期間は&#x35;暦日とし、&lt;書面&gt;で通知しない限り合格とみなす。甲は翌月末に支払う。</w:t></w:r></w:p>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>第3条（損害賠償及び責任制限）</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t>第1条に基づき、乙の賠償責任は</w:t></w:r>
      <w:r><w:rPr><w:u w:val="single"/></w:rPr><w:t>委託料の1か月分を上限とする。</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"#
}

fn write_json_pretty(path: &Path, doc: &Json) {
    let bytes = format_pretty_sorted_json(doc).unwrap();
    fs::write(path, bytes).unwrap();
}

// ============================================================================
// PART 1: `.docx` Review & Redline Export Integration Tests
// ============================================================================

#[test]
fn exports_english_schema2_docx_with_comments_track_changes_top3_and_clean_reingest() {
    let ws = TempWorkspace::new("en-schema2");
    let source_docx = ws.path().join("english_contract.docx");
    let docx_bytes = build_multi_part_docx(
        &[
            ("[Content_Types].xml", sample_content_types_xml()),
            ("word/styles.xml", sample_styles_xml()),
            (
                "word/_rels/document.xml.rels",
                sample_rels_with_collision_xml(),
            ),
            (
                "word/document.xml",
                english_contract_document_xml().as_bytes(),
            ),
        ],
        true,
        true,
    );
    fs::write(&source_docx, &docx_bytes).unwrap();

    let ingested = ingest_document_file(&source_docx).unwrap();
    assert_eq!(ingested.clauses.len(), 3);

    let session_dir = ws.path().join("session");
    fs::create_dir_all(&session_dir).unwrap();

    // Persist session.json recording exact provenance SHA-256.
    let session_json = Json::new_object([
        ("schema", Json::integer(1)),
        ("mode", Json::from("evidence_ledger")),
        ("language", Json::from("english")),
        ("clauses", ingested.to_extracted_clauses_json()),
    ]);
    write_json_pretty(&session_dir.join("session.json"), &session_json);

    let quote_c2 = "Customer shall pay all invoices within 15 days & waives set-off rights.";
    let quote_c3 = "Pursuant to Clause 1, Supplier aggregate liability is capped at £1,000.";

    let f_c2_express = Json::new_object([
        ("id", Json::from("C02.F1")),
        ("priority_rank", Json::integer(1)),
        ("severity", Json::from("high")),
        ("category", Json::from("payment_and_pricing")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C02.S2")])),
        (
            "reference_span_ids",
            Json::Array(vec![Json::from("S01.P1")]),
        ),
        (
            "issue",
            Json::from(
                "Fifteen-day payment term and set-off waiver expose Customer to billing disputes.\u{0007}",
            ),
        ),
        (
            "replacement",
            Json::from(
                "Customer shall pay undisputed invoices within 45 days & retains set-off rights.",
            ),
        ),
        (
            "verification",
            Json::new_object([("status", Json::from("supported")), ("reason", Json::Null)]),
        ),
    ]);
    let f_c2_omission = Json::new_object([
        ("id", Json::from("C02.F2")),
        ("priority_rank", Json::integer(2)),
        ("severity", Json::from("high")),
        ("category", Json::from("regulatory_compliance")),
        ("contract_posture", Json::from("omission")),
        ("contract_span_ids", Json::Array(vec![Json::from("C02.S1")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        (
            "issue",
            Json::from("Clause omits a requirement for valid VAT tax invoices prior to payment."),
        ),
        (
            "replacement",
            Json::from(
                "Add a condition requiring a compliant VAT invoice before the payment period begins.",
            ),
        ),
        (
            "verification",
            Json::new_object([
                ("status", Json::from("inconclusive")),
                ("reason", Json::Null),
            ]),
        ),
    ]);
    let f_c3_express = Json::new_object([
        ("id", Json::from("C03.F1")),
        ("priority_rank", Json::integer(3)),
        ("severity", Json::from("medium")),
        ("category", Json::from("liability_and_indemnity")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C03.S1")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        (
            "issue",
            Json::from(
                "Nominal £1,000 cap across multi-run sentence leaves material losses uncovered.",
            ),
        ),
        (
            "replacement",
            Json::from(
                "Pursuant to Clause 1, Supplier aggregate liability is capped at 100% of annual fees.",
            ),
        ),
        (
            "verification",
            Json::new_object([("status", Json::from("supported")), ("reason", Json::Null)]),
        ),
    ]);
    let f_c1_disputed = Json::new_object([
        ("id", Json::from("C01.F1")),
        ("priority_rank", Json::Null),
        ("severity", Json::from("high")),
        ("category", Json::from("ip_and_confidentiality")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C01.S1")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        (
            "issue",
            Json::from("Disputed claim about perpetual confidentiality without carve-outs."),
        ),
        (
            "replacement",
            Json::from("THIS DISPUTED REPLACEMENT MUST NEVER BE APPLIED AS TRACKED CHANGE."),
        ),
        (
            "verification",
            Json::new_object([
                ("status", Json::from("disputed")),
                ("reason", Json::from("Unsupported extrapolation")),
            ]),
        ),
    ]);

    let notes_json = Json::new_object([
        ("schema", Json::integer(2)),
        ("mode", Json::from("evidence_ledger")),
        ("language", Json::from("english")),
        (
            "verification",
            Json::new_object([
                ("schedule", Json::from("inline")),
                (
                    "counts",
                    Json::new_object([
                        ("supported", Json::integer(2)),
                        ("inconclusive", Json::integer(1)),
                        ("disputed", Json::integer(1)),
                    ]),
                ),
            ]),
        ),
        (
            "priorities",
            Json::Array(vec![
                f_c2_express.clone(),
                f_c2_omission.clone(),
                f_c3_express.clone(),
            ]),
        ),
        (
            "clauses",
            Json::Array(vec![
                Json::new_object([
                    ("clause_id", Json::from("1")),
                    ("risk", Json::from("high")),
                    (
                        "verification",
                        Json::new_object([("status", Json::from("disputed"))]),
                    ),
                    ("findings", Json::Array(vec![f_c1_disputed])),
                    (
                        "citations",
                        Json::Array(vec![Json::new_object([
                            ("id", Json::from("C01.S1")),
                            ("source_id", Json::from("1")),
                            ("label", Json::from("Clause 1 — Definitions")),
                            (
                                "quote",
                                Json::from(
                                    "Confidential Information means all proprietary technical & commercial data disclosed under <Schedule A> > Tier 1.",
                                ),
                            ),
                        ])]),
                    ),
                ]),
                Json::new_object([
                    ("clause_id", Json::from("2")),
                    ("risk", Json::from("high")),
                    (
                        "verification",
                        Json::new_object([("status", Json::from("supported"))]),
                    ),
                    ("findings", Json::Array(vec![f_c2_express, f_c2_omission])),
                    (
                        "citations",
                        Json::Array(vec![
                            Json::new_object([
                                ("id", Json::from("C02.S1")),
                                ("source_id", Json::from("2")),
                                ("label", Json::from("Clause 2 — Payment and Fees")),
                                ("quote", Json::from("Introductory lead-in.")),
                            ]),
                            Json::new_object([
                                ("id", Json::from("C02.S2")),
                                ("source_id", Json::from("2")),
                                ("label", Json::from("Clause 2 — Payment and Fees")),
                                ("quote", Json::from(quote_c2)),
                            ]),
                            Json::new_object([
                                ("id", Json::from("S01.P1")),
                                ("source_id", Json::from("S01")),
                                ("label", Json::from("S01 — Procurement Policy")),
                                (
                                    "quote",
                                    Json::from("Standard payment terms require 45 days net."),
                                ),
                            ]),
                        ]),
                    ),
                ]),
                Json::new_object([
                    ("clause_id", Json::from("3")),
                    ("risk", Json::from("medium")),
                    (
                        "verification",
                        Json::new_object([("status", Json::from("supported"))]),
                    ),
                    ("findings", Json::Array(vec![f_c3_express])),
                    (
                        "citations",
                        Json::Array(vec![Json::new_object([
                            ("id", Json::from("C03.S1")),
                            ("source_id", Json::from("3")),
                            ("label", Json::from("Clause 3 — Limitation of Liability")),
                            ("quote", Json::from(quote_c3)),
                        ])]),
                    ),
                ]),
            ]),
        ),
    ]);
    write_json_pretty(&session_dir.join("notes.json"), &notes_json);

    // 1. Export WITHOUT track_changes (`track_changes = false`).
    let out_comments_only = ws.path().join("reviewed_comments_only.docx");
    export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &session_dir,
        output_docx: &out_comments_only,
        track_changes: false,
    })
    .unwrap();

    let parts_no_tc = read_docx_parts(&fs::read(&out_comments_only).unwrap()).unwrap();
    assert_eq!(
        parts_no_tc.get("word/styles.xml").unwrap().as_slice(),
        sample_styles_xml(),
        "unchanged styles.xml must be copied verbatim"
    );

    let doc_xml_no_tc = std::str::from_utf8(parts_no_tc.get("word/document.xml").unwrap()).unwrap();
    let comments_xml = std::str::from_utf8(parts_no_tc.get("word/comments.xml").unwrap()).unwrap();
    let ct_xml = std::str::from_utf8(parts_no_tc.get("[Content_Types].xml").unwrap()).unwrap();
    let rels_xml =
        std::str::from_utf8(parts_no_tc.get("word/_rels/document.xml.rels").unwrap()).unwrap();

    assert_well_formed_xml_nesting(doc_xml_no_tc, "document.xml (track_changes=false)");
    assert_well_formed_xml_nesting(comments_xml, "comments.xml");
    assert_well_formed_xml_nesting(ct_xml, "[Content_Types].xml");
    assert_well_formed_xml_nesting(rels_xml, "document.xml.rels");

    assert!(ct_xml.contains("/word/comments.xml"));
    assert!(
        rels_xml.contains("Id=\"rIdTokspurComments2\""),
        "must pick collision-free relationship Id when rIdTokspurComments exists: {rels_xml}"
    );
    assert!(doc_xml_no_tc.contains("Top priorities"));
    assert!(doc_xml_no_tc.contains("<w:tbl>"));
    assert!(!doc_xml_no_tc.contains("<w:del "));
    assert!(!doc_xml_no_tc.contains("<w:ins "));

    // Existing bookmark had w:id="7", so all comment IDs must be strictly > 7!
    let mut starts = collect_element_w_ids(doc_xml_no_tc, "w:commentRangeStart");
    let mut ends = collect_element_w_ids(doc_xml_no_tc, "w:commentRangeEnd");
    let mut refs = collect_element_w_ids(doc_xml_no_tc, "w:commentReference");
    let mut comment_defs = collect_element_w_ids(comments_xml, "w:comment");
    assert_eq!(starts.len(), 4);
    for &cid in &starts {
        let pos_s = doc_xml_no_tc
            .find(&format!("<w:commentRangeStart w:id=\"{cid}\"/>"))
            .unwrap();
        let pos_e = doc_xml_no_tc
            .find(&format!("<w:commentRangeEnd w:id=\"{cid}\"/>"))
            .unwrap();
        let pos_r = doc_xml_no_tc
            .find(&format!("<w:commentReference w:id=\"{cid}\"/>"))
            .unwrap();
        assert!(pos_s < pos_e && pos_e < pos_r);
    }
    starts.sort_unstable();
    ends.sort_unstable();
    refs.sort_unstable();
    comment_defs.sort_unstable();
    assert_eq!(starts, vec![8, 9, 10, 11]);
    assert_eq!(starts, ends);
    assert_eq!(starts, refs);
    assert_eq!(starts, comment_defs);

    // Check comments.xml content, sanitisation (BEL 0x07 stripped), badges, and citations.
    assert!(!comments_xml.contains('\u{0007}'));
    assert!(comments_xml.contains("w:author=\"tokspur\""));
    assert!(comments_xml.contains("w:initials=\"TS\""));
    assert!(comments_xml.contains(
        "[C02.F1] Top Priority #1 · HIGH · payment_and_pricing · express_term · Supported"
    ));
    assert!(
        comments_xml
            .contains("[C01.F1] HIGH · ip_and_confidentiality · express_term · [要確認] Disputed")
    );
    assert!(comments_xml.contains(
        "[S01.P1] (S01 — Procurement Policy) Standard payment terms require 45 days net."
    ));
    assert!(comments_xml.contains("&lt;Schedule A&gt; &gt; Tier 1."));

    let reingested_no_tc = ingest_document_file(&out_comments_only).unwrap();
    assert_eq!(reingested_no_tc.clauses.len(), 3);
    assert!(
        reingested_no_tc.clauses[1]
            .text
            .contains("within 15 days & waives set-off rights.")
    );

    // 2. Export WITH track_changes (`track_changes = true`).
    let out_tc = ws.path().join("reviewed_track_changes.docx");
    export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &session_dir,
        output_docx: &out_tc,
        track_changes: true,
    })
    .unwrap();

    let parts_tc = read_docx_parts(&fs::read(&out_tc).unwrap()).unwrap();
    let doc_xml_tc = std::str::from_utf8(parts_tc.get("word/document.xml").unwrap()).unwrap();
    let comments_xml_tc = std::str::from_utf8(parts_tc.get("word/comments.xml").unwrap()).unwrap();
    assert_well_formed_xml_nesting(doc_xml_tc, "document.xml (track_changes=true)");
    assert_well_formed_xml_nesting(comments_xml_tc, "comments.xml (track_changes=true)");

    let mut starts_tc = collect_element_w_ids(doc_xml_tc, "w:commentRangeStart");
    let mut ends_tc = collect_element_w_ids(doc_xml_tc, "w:commentRangeEnd");
    let mut refs_tc = collect_element_w_ids(doc_xml_tc, "w:commentReference");
    let dels_tc = collect_element_w_ids(doc_xml_tc, "w:del");
    let ins_tc = collect_element_w_ids(doc_xml_tc, "w:ins");
    assert_eq!(starts_tc.len(), 4);
    for &cid in &starts_tc {
        let pos_s = doc_xml_tc
            .find(&format!("<w:commentRangeStart w:id=\"{cid}\"/>"))
            .unwrap();
        let pos_e = doc_xml_tc
            .find(&format!("<w:commentRangeEnd w:id=\"{cid}\"/>"))
            .unwrap();
        let pos_r = doc_xml_tc
            .find(&format!("<w:commentReference w:id=\"{cid}\"/>"))
            .unwrap();
        assert!(pos_s < pos_e && pos_e < pos_r);
    }
    starts_tc.sort_unstable();
    ends_tc.sort_unstable();
    refs_tc.sort_unstable();
    assert_eq!(starts_tc, ends_tc);
    assert_eq!(starts_tc, refs_tc);
    // Only C02.F1 (mid-run express_term) and C03.F1 (multi-run express_term) are redlined!
    // C02.F2 (omission) and C01.F1 (disputed) MUST NOT be redlined!
    assert_eq!(
        dels_tc.len(),
        2,
        "expected 2 <w:del> blocks, got {dels_tc:?}"
    );
    assert_eq!(ins_tc.len(), 2, "expected 2 <w:ins> blocks, got {ins_tc:?}");
    assert!(doc_xml_tc.contains("<w:delText xml:space=\"preserve\">Customer shall pay all invoices within 15 days &amp; waives set-off rights.</w:delText>"));
    assert!(
        !doc_xml_tc.contains("THIS DISPUTED REPLACEMENT MUST NEVER BE APPLIED AS TRACKED CHANGE.")
    );

    // Re-ingesting the tracked-changes DOCX must cleanly read the new <w:ins> text and skip <w:del>!
    let reingested_tc = ingest_document_file(&out_tc).unwrap();
    assert_eq!(reingested_tc.clauses.len(), 3);
    assert!(
        reingested_tc.clauses[1]
            .text
            .contains("Introductory lead-in. Customer shall pay undisputed invoices within 45 days & retains set-off rights. Late balances accrue interest."),
        "clause 2 text after tracked changes: {}",
        reingested_tc.clauses[1].text
    );
    assert!(
        reingested_tc.clauses[2].text.contains(
            "Pursuant to Clause 1, Supplier aggregate liability is capped at 100% of annual fees."
        ),
        "clause 3 text after tracked changes: {}",
        reingested_tc.clauses[2].text
    );
}

#[test]
fn exports_japanese_schema2_and_stock_docx_and_enforces_security_refusals() {
    let ws = TempWorkspace::new("ja-and-stock");
    let source_docx = ws.path().join("japanese_contract.docx");
    let pre_existing_comments = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:comment w:id="12" w:author="counsel"><w:p><w:r><w:t>既存コメント</w:t></w:r></w:p></w:comment></w:comments>"#.as_bytes();

    let docx_bytes = build_multi_part_docx(
        &[
            ("[Content_Types].xml", sample_content_types_xml()),
            ("word/styles.xml", sample_styles_xml()),
            ("word/comments.xml", pre_existing_comments),
            (
                "word/document.xml",
                japanese_contract_document_xml().as_bytes(),
            ),
        ],
        true,
        false,
    );
    fs::write(&source_docx, &docx_bytes).unwrap();
    let ingested_ja = ingest_document_file(&source_docx).unwrap();
    assert_eq!(ingested_ja.clauses.len(), 3);

    // Japanese Schema-2 session
    let ja_session = ws.path().join("ja_session");
    fs::create_dir_all(&ja_session).unwrap();
    write_json_pretty(
        &ja_session.join("session.json"),
        &Json::new_object([
            ("schema", Json::integer(1)),
            ("mode", Json::from("evidence_ledger")),
            ("language", Json::from("japanese")),
            ("clauses", ingested_ja.to_extracted_clauses_json()),
        ]),
    );

    let ja_f1 = Json::new_object([
        ("id", Json::from("C02.F1")),
        ("priority_rank", Json::integer(1)),
        ("severity", Json::from("high")),
        ("category", Json::from("operations_and_governance")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C02.S2")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        (
            "issue",
            Json::from("5暦日のみなし合格規定は甲の検査期間として著しく短い。"),
        ),
        (
            "replacement",
            Json::from("検査期間は10営業日とし、<書面>による合格通知をもって合格とする。"),
        ),
        (
            "verification",
            Json::new_object([("status", Json::from("supported")), ("reason", Json::Null)]),
        ),
    ]);
    let ja_f2 = Json::new_object([
        ("id", Json::from("C03.F1")),
        ("priority_rank", Json::integer(2)),
        ("severity", Json::from("high")),
        ("category", Json::from("liability_and_indemnity")),
        ("contract_posture", Json::from("omission")),
        ("contract_span_ids", Json::Array(vec![Json::from("C03.S1")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        (
            "issue",
            Json::from("故意又は重過失による損害を責任制限の適用除外とする定めがない。"),
        ),
        (
            "replacement",
            Json::from(
                "ただし、故意又は重過失による損害については本条の上限を適用しない旨を追記する。",
            ),
        ),
        (
            "verification",
            Json::new_object([("status", Json::from("supported")), ("reason", Json::Null)]),
        ),
    ]);
    let ja_f3_disputed = Json::new_object([
        ("id", Json::from("C01.F1")),
        ("priority_rank", Json::Null),
        ("severity", Json::from("medium")),
        ("category", Json::from("ip_and_confidentiality")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C01.S1")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        ("issue", Json::from("要確認の指摘事項。")),
        ("replacement", Json::from("適用されない修正案。")),
        (
            "verification",
            Json::new_object([
                ("status", Json::from("disputed")),
                ("reason", Json::from("条文上の根拠不足")),
            ]),
        ),
    ]);

    let ja_notes = Json::new_object([
        ("schema", Json::integer(2)),
        ("mode", Json::from("evidence_ledger")),
        ("language", Json::from("japanese")),
        (
            "priorities",
            Json::Array(vec![ja_f1.clone(), ja_f2.clone()]),
        ),
        (
            "clauses",
            Json::Array(vec![
                Json::new_object([
                    ("clause_id", Json::from("1")),
                    ("risk", Json::from("medium")),
                    ("findings", Json::Array(vec![ja_f3_disputed])),
                    ("citations", Json::Array(Vec::new())),
                ]),
                Json::new_object([
                    ("clause_id", Json::from("2")),
                    ("risk", Json::from("high")),
                    ("findings", Json::Array(vec![ja_f1])),
                    (
                        "citations",
                        Json::Array(vec![Json::new_object([
                            ("id", Json::from("C02.S2")),
                            ("source_id", Json::from("2")),
                            ("label", Json::from("第2条 — 検査及び支払")),
                            (
                                "quote",
                                Json::from(
                                    "検査期間は5暦日とし、<書面>で通知しない限り合格とみなす。",
                                ),
                            ),
                        ])]),
                    ),
                ]),
                Json::new_object([
                    ("clause_id", Json::from("3")),
                    ("risk", Json::from("high")),
                    ("findings", Json::Array(vec![ja_f2])),
                    ("citations", Json::Array(Vec::new())),
                ]),
            ]),
        ),
    ]);
    write_json_pretty(&ja_session.join("notes.json"), &ja_notes);

    let out_ja = ws.path().join("japanese_reviewed.docx");
    export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &ja_session,
        output_docx: &out_ja,
        track_changes: true,
    })
    .unwrap();

    let ja_parts = read_docx_parts(&fs::read(&out_ja).unwrap()).unwrap();
    let ja_doc_xml = std::str::from_utf8(ja_parts.get("word/document.xml").unwrap()).unwrap();
    let ja_comments_xml = std::str::from_utf8(ja_parts.get("word/comments.xml").unwrap()).unwrap();
    assert_well_formed_xml_nesting(ja_doc_xml, "Japanese document.xml");
    assert_well_formed_xml_nesting(ja_comments_xml, "Japanese comments.xml");

    assert!(ja_doc_xml.contains("最優先修正事項"));
    assert!(
        ja_comments_xml.contains("既存コメント"),
        "must preserve pre-existing Word comments"
    );
    assert!(ja_comments_xml.contains("[最優先 #1]"));
    assert!(ja_comments_xml.contains("指摘事項: "));
    assert!(ja_comments_xml.contains("修正案: "));
    assert!(ja_comments_xml.contains("[要確認] Disputed"));

    let new_starts = collect_element_w_ids(ja_doc_xml, "w:commentRangeStart");
    assert_eq!(new_starts.len(), 3);
    assert!(
        new_starts.iter().all(|&id| id > 12),
        "new comment IDs must be strictly > existing comment w:id=12: {new_starts:?}"
    );
    assert_eq!(collect_element_w_ids(ja_doc_xml, "w:del").len(), 1);
    assert_eq!(collect_element_w_ids(ja_doc_xml, "w:ins").len(), 1);

    let reingested_ja = ingest_document_file(&out_ja).unwrap();
    assert_eq!(reingested_ja.clauses.len(), 3);
    assert!(
        reingested_ja.clauses[1]
            .text
            .contains("前文の定め。検査期間は10営業日とし、<書面>による合格通知をもって合格とする。甲は翌月末に支払う。"),
        "Japanese mid-run split + entity tracked change failed: {}",
        reingested_ja.clauses[1].text
    );

    // Stock mode `notes.json` (bare JSON array with `body` and `note` fields, no session.json!)
    let stock_session = ws.path().join("stock_session");
    fs::create_dir_all(&stock_session).unwrap();
    let stock_notes = Json::Array(vec![
        Json::new_object([
            ("clause_id", Json::from("1")),
            ("risk", Json::from("low")),
            (
                "body",
                Json::from("## 第1条 — 定義\n\n秘密情報の定義範囲を明確化することを推奨します。"),
            ),
        ]),
        Json::new_object([
            ("clause_id", Json::from("2")),
            ("risk", Json::from("high")),
            (
                "note",
                Json::from(
                    "## 第2条 — 検査及び支払\n\nみなし合格条項を削除し、<書面>承諾を要件としてください。",
                ),
            ),
        ]),
    ]);
    write_json_pretty(&stock_session.join("notes.json"), &stock_notes);

    let out_stock = ws.path().join("stock_reviewed.docx");
    export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &stock_session,
        output_docx: &out_stock,
        track_changes: true, // Stock prose notes must never emit <w:del>/<w:ins>
    })
    .unwrap();

    let stock_parts = read_docx_parts(&fs::read(&out_stock).unwrap()).unwrap();
    let stock_doc_xml = std::str::from_utf8(stock_parts.get("word/document.xml").unwrap()).unwrap();
    let stock_comments_xml =
        std::str::from_utf8(stock_parts.get("word/comments.xml").unwrap()).unwrap();
    assert_well_formed_xml_nesting(stock_doc_xml, "Stock document.xml");
    assert_well_formed_xml_nesting(stock_comments_xml, "Stock comments.xml");
    assert!(!stock_doc_xml.contains("<w:tbl>"));
    assert!(!stock_doc_xml.contains("<w:del "));
    assert_eq!(
        collect_element_w_ids(stock_doc_xml, "w:commentRangeStart").len(),
        2
    );
    assert!(
        stock_comments_xml
            .contains("みなし合格条項を削除し、&lt;書面&gt;承諾を要件としてください。")
    );
    assert_eq!(ingest_document_file(&out_stock).unwrap().clauses.len(), 3);

    // Refusal 1: `source_docx == output_docx` must fail without touching `source_docx`!
    let err_same = export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &ja_session,
        output_docx: &source_docx,
        track_changes: false,
    })
    .unwrap_err();
    assert!(
        err_same.to_string().contains("differ"),
        "expected same-path refusal, got: {err_same}"
    );
    assert_eq!(fs::read(&source_docx).unwrap(), docx_bytes);

    // Refusal 2: `source_sha256` mismatch against `session.json`!
    let bad_sha_session = ws.path().join("bad_sha_session");
    fs::create_dir_all(&bad_sha_session).unwrap();
    write_json_pretty(
        &bad_sha_session.join("session.json"),
        &Json::new_object([
            ("schema", Json::integer(1)),
            ("mode", Json::from("stock")),
            ("language", Json::from("japanese")),
            ("source_document_sha256", Json::from("0".repeat(64))),
            ("clauses", Json::Array(Vec::new())),
        ]),
    );
    write_json_pretty(&bad_sha_session.join("notes.json"), &stock_notes);
    let err_sha = export_reviewed_docx(&DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &bad_sha_session,
        output_docx: &ws.path().join("never_written.docx"),
        track_changes: false,
    })
    .unwrap_err();
    assert!(
        err_sha.to_string().contains("SHA-256"),
        "expected SHA-256 mismatch error, got: {err_sha}"
    );
    assert!(!ws.path().join("never_written.docx").exists());
}

#[test]
fn exports_legacy_schema1_ledger_docx_and_redacts_debug_representations() {
    let ws = TempWorkspace::new("schema1");
    let source_docx = ws.path().join("secret_client_contract.docx");
    let docx_bytes = build_multi_part_docx(
        &[(
            "word/document.xml",
            english_contract_document_xml().as_bytes(),
        )],
        true,
        false,
    );
    fs::write(&source_docx, &docx_bytes).unwrap();

    let session_dir = ws.path().join("schema1_session");
    fs::create_dir_all(&session_dir).unwrap();
    let schema1_notes = Json::Array(vec![Json::new_object([
        ("clause_id", Json::from("2")),
        ("risk", Json::from("high")),
        (
            "findings",
            Json::Array(vec![Json::new_object([
                ("issue", Json::from("Payment period is too short.")),
                (
                    "replacement",
                    Json::from(
                        "Customer shall pay all invoices within 30 days & preserves set-off rights.",
                    ),
                ),
                ("evidence_ids", Json::Array(vec![Json::from("C02.S2")])),
            ])]),
        ),
        (
            "citations",
            Json::Array(vec![Json::new_object([
                ("id", Json::from("C02.S2")),
                ("source_id", Json::from("2")),
                ("label", Json::from("Clause 2 — Payment and Fees")),
                (
                    "quote",
                    Json::from(
                        "Customer shall pay all invoices within 15 days & waives set-off rights.",
                    ),
                ),
            ])]),
        ),
    ])]);
    write_json_pretty(&session_dir.join("notes.json"), &schema1_notes);

    let out_docx = ws.path().join("schema1_out.docx");
    let opts = DocxExportOptions {
        source_docx: &source_docx,
        session_dir: &session_dir,
        output_docx: &out_docx,
        track_changes: true,
    };
    let debug_opts = format!("{opts:?}");
    assert!(!debug_opts.contains("secret_client_contract"));
    assert!(debug_opts.contains("[redacted]"));

    let mcp_opts = McpOptions {
        port: Some(18081),
        api_key_file: Some(ws.path().join("secret_api_key.txt")),
    };
    let debug_mcp = format!("{mcp_opts:?}");
    assert!(!debug_mcp.contains("secret_api_key"));
    assert!(debug_mcp.contains("[redacted]"));

    export_reviewed_docx(&opts).unwrap();
    let reingested = ingest_document_file(&out_docx).unwrap();
    assert!(
        reingested.clauses[1]
            .text
            .contains("within 30 days & preserves set-off rights.")
    );
}

// ============================================================================
// PART 2: Local Zero-Egress `tokspur mcp` Server Integration Tests
// ============================================================================

fn parse_content_length_responses(mut raw: &[u8]) -> Vec<Json> {
    let mut responses = Vec::new();
    while !raw.is_empty() {
        let sep_pos = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("Content-Length header separator \\r\\n\\r\\n");
        let header_str = std::str::from_utf8(&raw[..sep_pos]).unwrap();
        let len_str = header_str
            .strip_prefix("Content-Length: ")
            .expect("Content-Length header prefix");
        let body_len = len_str.trim().parse::<usize>().unwrap();
        let body_start = sep_pos + 4;
        let body_end = body_start + body_len;
        let parsed = parse_json(&raw[body_start..body_end]).unwrap();
        responses.push(parsed);
        raw = &raw[body_end..];
    }
    responses
}

fn encode_content_length_frame(msg: &Json) -> Vec<u8> {
    let body = msg.dump().unwrap();
    let mut frame = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
    frame.extend_from_slice(&body);
    frame
}

#[test]
fn mcp_stdio_newline_framing_end_to_end_lifecycle_and_all_offline_tools() {
    let ws = TempWorkspace::new("mcp-jsonl");
    let layout = checkout_layout_at(ws.path());

    // Prepare sample .docx agreement, reference corpus, and completed Schema-2 session.
    let contract_docx = ws.path().join("agreement.docx");
    fs::write(
        &contract_docx,
        build_multi_part_docx(
            &[
                ("[Content_Types].xml", sample_content_types_xml()),
                ("word/styles.xml", sample_styles_xml()),
                (
                    "word/document.xml",
                    english_contract_document_xml().as_bytes(),
                ),
            ],
            true,
            false,
        ),
    )
    .unwrap();
    let expected_doc_sha = sha256_hex(&fs::read(&contract_docx).unwrap());

    let corpus_dir = ws.path().join("corpus");
    fs::create_dir_all(&corpus_dir).unwrap();
    fs::write(
        corpus_dir.join("01_payment_policy.md"),
        "# Group Procurement Policy\n\nAll supplier invoices must allow 45 days net payment and preserve set-off rights.\n",
    )
    .unwrap();
    fs::write(
        corpus_dir.join("02_civil_code.txt"),
        "民法第415条（債務不履行による損害賠償）債務者がその債務の本旨に従った履行をしないときは、債権者は損害賠償を請求することができる。\n",
    )
    .unwrap();

    let session_dir = ws.path().join("completed_session");
    fs::create_dir_all(&session_dir).unwrap();
    let ingested = ingest_document_file(&contract_docx).unwrap();
    write_json_pretty(
        &session_dir.join("session.json"),
        &Json::new_object([
            ("schema", Json::integer(1)),
            ("mode", Json::from("evidence_ledger")),
            ("language", Json::from("english")),
            ("clauses", ingested.to_extracted_clauses_json()),
            (
                "notes",
                Json::Array(vec![
                    Json::new_object([("clause_id", Json::from("1"))]),
                    Json::new_object([("clause_id", Json::from("2"))]),
                    Json::new_object([("clause_id", Json::from("3"))]),
                ]),
            ),
        ]),
    );
    let prio_item = Json::new_object([
        ("id", Json::from("C02.F1")),
        ("priority_rank", Json::integer(1)),
        ("severity", Json::from("high")),
        ("category", Json::from("payment_and_pricing")),
        ("contract_posture", Json::from("express_term")),
        ("contract_span_ids", Json::Array(vec![Json::from("C02.S2")])),
        ("reference_span_ids", Json::Array(Vec::new())),
        ("issue", Json::from("Short 15-day invoice payment period.")),
        (
            "replacement",
            Json::from("Customer shall pay all invoices within 45 days & retains set-off rights."),
        ),
        (
            "verification",
            Json::new_object([("status", Json::from("supported")), ("reason", Json::Null)]),
        ),
    ]);
    write_json_pretty(
        &session_dir.join("notes.json"),
        &Json::new_object([
            ("schema", Json::integer(2)),
            ("mode", Json::from("evidence_ledger")),
            ("language", Json::from("english")),
            (
                "verification",
                Json::new_object([
                    ("schedule", Json::from("inline")),
                    (
                        "counts",
                        Json::new_object([("supported", Json::integer(1))]),
                    ),
                ]),
            ),
            ("priorities", Json::Array(vec![prio_item.clone()])),
            (
                "clauses",
                Json::Array(vec![Json::new_object([
                    ("clause_id", Json::from("2")),
                    ("risk", Json::from("high")),
                    ("findings", Json::Array(vec![prio_item])),
                    ("citations", Json::Array(Vec::new())),
                ])]),
            ),
        ]),
    );

    let symlink_path = ws.path().join("evil_link.docx");
    symlink(&contract_docx, &symlink_path).unwrap();

    let exported_out = ws.path().join("mcp_exported.docx");

    let requests = vec![
        // 1. initialize (2025-06-18 echoed)
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(1)),
            ("method", Json::from("initialize")),
            (
                "params",
                Json::new_object([("protocolVersion", Json::from("2025-06-18"))]),
            ),
        ]),
        // Notification 1: notifications/initialized (NO response frame!)
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("method", Json::from("notifications/initialized")),
        ]),
        // 2. ping
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(2)),
            ("method", Json::from("ping")),
        ]),
        // 3. tools/list #1
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(3)),
            ("method", Json::from("tools/list")),
        ]),
        // 4. tools/list #2 (stability check)
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(4)),
            ("method", Json::from("tools/list")),
        ]),
        // 5. inspect_document
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(5)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("inspect_document")),
                    (
                        "arguments",
                        Json::new_object([("path", Json::from(contract_docx.to_str().unwrap()))]),
                    ),
                ]),
            ),
        ]),
        // 6. inspect_clause (Clause 3 references Clause 1 Definitions!)
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(6)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("inspect_clause")),
                    (
                        "arguments",
                        Json::new_object([
                            ("path", Json::from(contract_docx.to_str().unwrap())),
                            ("clause_id", Json::from("3")),
                        ]),
                    ),
                ]),
            ),
        ]),
        // 7. search_corpus (CJK query + limit clamping > 20)
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(7)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("search_corpus")),
                    (
                        "arguments",
                        Json::new_object([
                            ("corpus_path", Json::from(corpus_dir.to_str().unwrap())),
                            ("query", Json::from("債務不履行 損害賠償")),
                            ("limit", Json::integer(99)),
                        ]),
                    ),
                ]),
            ),
        ]),
        // 8. review_status
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(8)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("review_status")),
                    (
                        "arguments",
                        Json::new_object([(
                            "session_dir",
                            Json::from(session_dir.to_str().unwrap()),
                        )]),
                    ),
                ]),
            ),
        ]),
        // 9. export_docx
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(9)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("export_docx")),
                    (
                        "arguments",
                        Json::new_object([
                            ("source_docx", Json::from(contract_docx.to_str().unwrap())),
                            ("session_dir", Json::from(session_dir.to_str().unwrap())),
                            ("output_docx", Json::from(exported_out.to_str().unwrap())),
                            ("track_changes", Json::from(true)),
                        ]),
                    ),
                ]),
            ),
        ]),
        // 10. Symlink path -> isError: true
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(10)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("inspect_document")),
                    (
                        "arguments",
                        Json::new_object([("path", Json::from(symlink_path.to_str().unwrap()))]),
                    ),
                ]),
            ),
        ]),
        // 11. Remote URI -> isError: true
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(11)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("inspect_document")),
                    (
                        "arguments",
                        Json::new_object([("path", Json::from("https://example.com/evil.docx"))]),
                    ),
                ]),
            ),
        ]),
        // 12. Unknown tool -> JSON-RPC -32602
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(12)),
            ("method", Json::from("tools/call")),
            (
                "params",
                Json::new_object([
                    ("name", Json::from("nonexistent_tool")),
                    ("arguments", Json::Object(Vec::new())),
                ]),
            ),
        ]),
        // 13. Unknown method -> JSON-RPC -32601
        Json::new_object([
            ("jsonrpc", Json::from("2.0")),
            ("id", Json::integer(13)),
            ("method", Json::from("resources/list")),
        ]),
    ];

    let mut input_bytes = Vec::new();
    input_bytes.extend_from_slice(b"\n  \n"); // leading blank lines skipped cleanly
    for req in &requests {
        input_bytes.extend_from_slice(&req.dump().unwrap());
        input_bytes.extend_from_slice(b"\n\n");
    }
    input_bytes.extend_from_slice(b"{malformed json\n");
    input_bytes.extend_from_slice(b"{\"jsonrpc\":\"1.0\",\"id\":15,\"method\":\"ping\"}\n");

    let mut reader = Cursor::new(input_bytes);
    let mut output_bytes = Vec::new();
    let exit_code = run_mcp_stdio(
        &McpOptions::default(),
        Some(ws.path()),
        &layout,
        &mut reader,
        &mut output_bytes,
    )
    .unwrap();
    assert_eq!(exit_code, 0);

    let out_str = String::from_utf8(output_bytes).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    // 14 requests with `id` (13 in `requests` + 1 malformed + 1 invalid envelope = 15, minus 1 notification = 15 responses!)
    // Wait: requests has 14 entries total: 13 with `id` + 1 notification = 13 responses + 2 raw error lines = 15 responses.
    assert_eq!(lines.len(), 15, "notifications must emit zero lines");

    let responses: Vec<Json> = lines
        .iter()
        .map(|l| parse_json(l.as_bytes()).unwrap())
        .collect();

    // 1. initialize
    let init_res = responses[0].find("result").unwrap().unwrap();
    assert_eq!(
        json_str(init_res.find("protocolVersion").unwrap().unwrap()),
        Some("2025-06-18")
    );
    assert_eq!(
        json_str(
            init_res
                .find("serverInfo")
                .unwrap()
                .unwrap()
                .find("name")
                .unwrap()
                .unwrap()
        ),
        Some("tokspur")
    );
    assert_eq!(
        json_str(
            init_res
                .find("serverInfo")
                .unwrap()
                .unwrap()
                .find("version")
                .unwrap()
                .unwrap()
        ),
        Some(VERSION)
    );

    // 2. ping
    assert_eq!(
        responses[1]
            .find("result")
            .unwrap()
            .unwrap()
            .object()
            .unwrap()
            .len(),
        0
    );

    // 3 & 4. tools/list frozen order and byte-exact stability
    let tools_1 = responses[2]
        .find("result")
        .unwrap()
        .unwrap()
        .find("tools")
        .unwrap()
        .unwrap();
    let tools_2 = responses[3]
        .find("result")
        .unwrap()
        .unwrap()
        .find("tools")
        .unwrap()
        .unwrap();
    assert_eq!(tools_1.dump().unwrap(), tools_2.dump().unwrap());
    let tool_names: Vec<&str> = tools_1
        .array()
        .unwrap()
        .iter()
        .map(|t| json_str(t.find("name").unwrap().unwrap()).unwrap())
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "inspect_document",
            "inspect_clause",
            "search_corpus",
            "review_status",
            "export_docx",
            "run_review"
        ]
    );

    // 5. inspect_document
    let doc_res = responses[4].find("result").unwrap().unwrap();
    assert!(!doc_res.find("isError").unwrap().unwrap().boolean().unwrap());
    let doc_sc = doc_res.find("structuredContent").unwrap().unwrap();
    assert_eq!(
        json_str(doc_sc.find("source_sha256").unwrap().unwrap()),
        Some(expected_doc_sha.as_str())
    );
    assert_eq!(
        json_str(doc_sc.find("format").unwrap().unwrap()),
        Some("docx")
    );
    assert_eq!(
        doc_sc
            .find("clause_count")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        3
    );

    // 6. inspect_clause (Clause 3 -> primary C03.S1 + related C01.S1 Definitions!)
    let cl_sc = responses[5]
        .find("result")
        .unwrap()
        .unwrap()
        .find("structuredContent")
        .unwrap()
        .unwrap();
    assert_eq!(json_str(cl_sc.find("id").unwrap().unwrap()), Some("3"));
    let primary_spans = cl_sc.find("spans").unwrap().unwrap().array().unwrap();
    assert_eq!(primary_spans.len(), 1);
    assert_eq!(
        json_str(primary_spans[0].find("id").unwrap().unwrap()),
        Some("C03.S1")
    );
    let related_spans = cl_sc
        .find("related_spans")
        .unwrap()
        .unwrap()
        .array()
        .unwrap();
    assert_eq!(related_spans.len(), 1);
    assert_eq!(
        json_str(related_spans[0].find("id").unwrap().unwrap()),
        Some("C01.S1")
    );

    // 7. search_corpus
    let search_sc = responses[6]
        .find("result")
        .unwrap()
        .unwrap()
        .find("structuredContent")
        .unwrap()
        .unwrap();
    let matches = search_sc.find("matches").unwrap().unwrap().array().unwrap();
    assert!(!matches.is_empty());
    assert!(
        json_str(matches[0].find("text").unwrap().unwrap())
            .unwrap()
            .contains("民法第415条")
    );
    assert!(matches[0].find("sha256").unwrap().is_some());

    // 8. review_status
    let status_sc = responses[7]
        .find("result")
        .unwrap()
        .unwrap()
        .find("structuredContent")
        .unwrap()
        .unwrap();
    assert_eq!(
        json_str(status_sc.find("mode").unwrap().unwrap()),
        Some("evidence_ledger")
    );
    assert_eq!(
        status_sc
            .find("completed_clauses")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        3
    );
    assert_eq!(
        status_sc
            .find("total_clauses")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        3
    );
    assert_eq!(
        status_sc
            .find("priorities")
            .unwrap()
            .unwrap()
            .array()
            .unwrap()
            .len(),
        1
    );

    // 9. export_docx
    let exp_sc = responses[8]
        .find("result")
        .unwrap()
        .unwrap()
        .find("structuredContent")
        .unwrap()
        .unwrap();
    assert!(
        exp_sc
            .find("bytes")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap()
            > 100
    );
    let reingested_mcp = ingest_document_file(&exported_out).unwrap();
    assert!(
        reingested_mcp.clauses[1]
            .text
            .contains("within 45 days & retains set-off rights.")
    );

    // 10 & 11. Tool validation errors (`isError: true`)
    for idx in [9usize, 10usize] {
        let err_tool = responses[idx].find("result").unwrap().unwrap();
        assert!(
            err_tool
                .find("isError")
                .unwrap()
                .unwrap()
                .boolean()
                .unwrap()
        );
    }

    // 12. Unknown tool -> -32602
    assert_eq!(
        responses[11]
            .find("error")
            .unwrap()
            .unwrap()
            .find("code")
            .unwrap()
            .unwrap()
            .number_lexeme()
            .unwrap(),
        "-32602"
    );

    // 13. Unknown method -> -32601
    assert_eq!(
        responses[12]
            .find("error")
            .unwrap()
            .unwrap()
            .find("code")
            .unwrap()
            .unwrap()
            .number_lexeme()
            .unwrap(),
        "-32601"
    );

    // 14. Malformed JSON -> -32700
    assert_eq!(
        responses[13]
            .find("error")
            .unwrap()
            .unwrap()
            .find("code")
            .unwrap()
            .unwrap()
            .number_lexeme()
            .unwrap(),
        "-32700"
    );

    // 15. Invalid envelope -> -32600
    assert_eq!(
        responses[14]
            .find("error")
            .unwrap()
            .unwrap()
            .find("code")
            .unwrap()
            .unwrap()
            .number_lexeme()
            .unwrap(),
        "-32600"
    );
}

struct LoopbackMockServer {
    port: u16,
    handle: Option<thread::JoinHandle<()>>,
}

impl LoopbackMockServer {
    fn start(tool_calls: Vec<(&'static str, &'static str, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let queue = Arc::new(Mutex::new(VecDeque::from(tool_calls)));
        let q_clone = Arc::clone(&queue);

        let handle = thread::spawn(move || {
            for incoming in listener.incoming() {
                let Ok(mut stream) = incoming else {
                    break;
                };
                let next_call = {
                    let mut g = q_clone.lock().unwrap();
                    g.pop_front()
                };
                let Some((call_id, fn_name, arguments)) = next_call else {
                    break;
                };

                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; content_len];
                reader.read_exact(&mut body).unwrap();

                let tc = Json::new_object([
                    ("index", Json::integer(0)),
                    ("id", Json::from(call_id)),
                    ("type", Json::from("function")),
                    (
                        "function",
                        Json::new_object([
                            ("name", Json::from(fn_name)),
                            ("arguments", Json::from(arguments)),
                        ]),
                    ),
                ]);
                let f1 = Json::new_object([(
                    "choices",
                    Json::Array(vec![Json::new_object([
                        ("index", Json::integer(0)),
                        (
                            "delta",
                            Json::new_object([
                                ("role", Json::from("assistant")),
                                ("tool_calls", Json::Array(vec![tc])),
                            ]),
                        ),
                        ("finish_reason", Json::Null),
                    ])]),
                )]);
                let f2 = Json::new_object([
                    (
                        "choices",
                        Json::Array(vec![Json::new_object([
                            ("index", Json::integer(0)),
                            ("delta", Json::Object(Vec::new())),
                            ("finish_reason", Json::from("tool_calls")),
                        ])]),
                    ),
                    (
                        "usage",
                        Json::new_object([
                            ("prompt_tokens", Json::integer(120)),
                            ("completion_tokens", Json::integer(40)),
                            ("total_tokens", Json::integer(160)),
                        ]),
                    ),
                ]);
                let s1 = String::from_utf8(f1.dump().unwrap()).unwrap();
                let s2 = String::from_utf8(f2.dump().unwrap()).unwrap();
                let sse = format!("data: {s1}\n\ndata: {s2}\n\ndata: [DONE]\n\n");
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });

        Self {
            port,
            handle: Some(handle),
        }
    }
}

impl Drop for LoopbackMockServer {
    fn drop(&mut self) {
        drop(std::net::TcpStream::connect(("127.0.0.1", self.port)));
        if let Some(h) = self.handle.take() {
            drop(h.join());
        }
    }
}

#[test]
fn mcp_stdio_content_length_framing_and_run_review_with_staged_package_exclusion() {
    let ws = TempWorkspace::new("mcp-cl-framing");
    let pkg_dir = ws.path().join("immutable_pkg");
    let state_dir = ws.path().join("mutable_state");
    fs::create_dir_all(&pkg_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();

    let staged_layout = RuntimeLayout::Staged(StagedLayout {
        model: ModelProfile::FlashNext,
        package_dir: pkg_dir.clone(),
        state_root: Some(state_dir.clone()),
    });

    // Build a 1-clause .docx contract for live loopback `run_review` + `export_docx_path`!
    let one_clause_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Clause 1: Payment Terms</w:t></w:r></w:p>
    <w:p><w:r><w:t>Customer pays all invoices within 7 days of receipt.</w:t></w:r></w:p>
  </w:body>
</w:document>"#;
    let contract_docx = ws.path().join("live_review.docx");
    fs::write(
        &contract_docx,
        build_multi_part_docx(
            &[("word/document.xml", one_clause_xml.as_bytes())],
            true,
            false,
        ),
    )
    .unwrap();

    let api_key_file = ws.path().join("api.key");
    fs::write(&api_key_file, "test-loopback-bearer-key\n").unwrap();

    let save_args = Json::new_object([
        ("clause_id", Json::from("1")),
        (
            "findings",
            Json::Array(vec![Json::new_object([
                ("severity", Json::from("high")),
                ("category", Json::from("payment_and_pricing")),
                ("contract_posture", Json::from("express_term")),
                ("contract_span_ids", Json::Array(vec![Json::from("C01.S1")])),
                ("reference_span_ids", Json::Array(Vec::new())),
                (
                    "issue",
                    Json::from(
                        "Seven-day payment deadline creates immediate late-payment risk for Customer.",
                    ),
                ),
                (
                    "replacement",
                    Json::from("Customer pays undisputed invoices within 30 days of receipt."),
                ),
            ])]),
        ),
    ]);
    let mock = LoopbackMockServer::start(vec![(
        "call_save_1",
        "save_note",
        String::from_utf8(save_args.dump().unwrap()).unwrap(),
    )]);

    let live_session_dir = ws.path().join("live_session");
    let live_exported_docx = ws.path().join("live_exported.docx");
    let forbidden_in_pkg = pkg_dir.join("inside_pkg.docx");

    let mut wire_in = Vec::new();
    // 1. initialize with unknown future version -> falls back to 2025-03-26 (case-insensitive header!)
    let init_body = Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", Json::from("req-init")),
        ("method", Json::from("initialize")),
        (
            "params",
            Json::new_object([("protocolVersion", Json::from("2099-01-01"))]),
        ),
    ])
    .dump()
    .unwrap();
    wire_in.extend_from_slice(format!("content-length: {}\r\n\r\n", init_body.len()).as_bytes());
    wire_in.extend_from_slice(&init_body);

    // Notification: notifications/cancelled (must emit NO frame!)
    wire_in.extend_from_slice(&encode_content_length_frame(&Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("method", Json::from("notifications/cancelled")),
        (
            "params",
            Json::new_object([("requestId", Json::from("none"))]),
        ),
    ])));

    // 2. Staged package exclusion refusal -> isError: true
    wire_in.extend_from_slice(&encode_content_length_frame(&Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", Json::from("req-pkg-guard")),
        ("method", Json::from("tools/call")),
        (
            "params",
            Json::new_object([
                ("name", Json::from("inspect_document")),
                (
                    "arguments",
                    Json::new_object([("path", Json::from(forbidden_in_pkg.to_str().unwrap()))]),
                ),
            ]),
        ),
    ])));

    // 3. run_review end-to-end against loopback MockServer with automatic .docx redline export!
    wire_in.extend_from_slice(&encode_content_length_frame(&Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", Json::from("req-run-review")),
        ("method", Json::from("tools/call")),
        (
            "params",
            Json::new_object([
                ("name", Json::from("run_review")),
                (
                    "arguments",
                    Json::new_object([
                        (
                            "session_dir",
                            Json::from(live_session_dir.to_str().unwrap()),
                        ),
                        ("document_path", Json::from(contract_docx.to_str().unwrap())),
                        ("evidence_ledger", Json::from(true)),
                        ("language", Json::from("english")),
                        (
                            "export_docx_path",
                            Json::from(live_exported_docx.to_str().unwrap()),
                        ),
                        ("track_changes", Json::from(true)),
                        ("port", Json::integer(u64::from(mock.port))),
                    ]),
                ),
            ]),
        ),
    ])));

    let mut reader = Cursor::new(wire_in);
    let mut wire_out = Vec::new();
    let code = run_mcp_stdio(
        &McpOptions {
            port: None,
            api_key_file: Some(api_key_file),
        },
        Some(&state_dir),
        &staged_layout,
        &mut reader,
        &mut wire_out,
    )
    .unwrap();
    assert_eq!(code, 0);

    let frames = parse_content_length_responses(&wire_out);
    assert_eq!(frames.len(), 3, "expected 3 Content-Length responses");

    // Frame 0: protocol version fallback to 2025-03-26
    assert_eq!(
        json_str(
            frames[0]
                .find("result")
                .unwrap()
                .unwrap()
                .find("protocolVersion")
                .unwrap()
                .unwrap()
        ),
        Some("2025-03-26")
    );

    // Frame 1: staged package directory exclusion
    let pkg_res = frames[1].find("result").unwrap().unwrap();
    assert!(pkg_res.find("isError").unwrap().unwrap().boolean().unwrap());
    let pkg_err_txt = json_str(
        pkg_res.find("content").unwrap().unwrap().array().unwrap()[0]
            .find("text")
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert!(
        pkg_err_txt.contains("immutable package directory"),
        "unexpected error: {pkg_err_txt}"
    );

    // Frame 2: live run_review + export_docx_path completion
    let run_res = frames[2].find("result").unwrap().unwrap();
    assert!(
        !run_res.find("isError").unwrap().unwrap().boolean().unwrap(),
        "run_review failed: {:?}",
        run_res
            .find("content")
            .ok()
            .flatten()
            .and_then(|c| c.array().ok())
            .and_then(|a| a.first())
            .and_then(|o| o.find("text").ok().flatten())
            .and_then(json_str)
    );
    let run_sc = run_res.find("structuredContent").unwrap().unwrap();
    assert_eq!(
        run_sc
            .find("completed_clauses")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        1
    );
    assert!(run_sc.find("complete").unwrap().unwrap().boolean().unwrap());
    assert!(run_sc.find("priorities").unwrap().unwrap().kind() == Kind::Array);
    assert!(live_exported_docx.is_file());

    let reingested_live = ingest_document_file(&live_exported_docx).unwrap();
    assert_eq!(reingested_live.clauses.len(), 1);
    assert!(
        reingested_live.clauses[0]
            .text
            .contains("Customer pays undisputed invoices within 30 days of receipt."),
        "live exported DOCX text: {}",
        reingested_live.clauses[0].text
    );
}

#[test]
fn docx_extension_refusals_and_mcp_lf_header_framing_with_partial_session_status() {
    let ws = TempWorkspace::new("edge-refusals");
    let layout = checkout_layout_at(ws.path());

    let txt_file = ws.path().join("plain.txt");
    fs::write(&txt_file, "1. Scope\nHosting services.\n").unwrap();
    let valid_docx = ws.path().join("valid.docx");
    fs::write(
        &valid_docx,
        build_multi_part_docx(
            &[(
                "word/document.xml",
                english_contract_document_xml().as_bytes(),
            )],
            true,
            false,
        ),
    )
    .unwrap();

    let sess = ws.path().join("partial_session");
    fs::create_dir_all(&sess).unwrap();
    let ingested = ingest_document_file(&valid_docx).unwrap();
    write_json_pretty(
        &sess.join("session.json"),
        &Json::new_object([
            ("schema", Json::integer(1)),
            ("mode", Json::from("stock")),
            ("language", Json::from("english")),
            ("clauses", ingested.to_extracted_clauses_json()),
            (
                "notes",
                Json::Array(vec![Json::new_object([
                    ("clause_id", Json::from("1")),
                    ("risk", Json::from("low")),
                    ("body", Json::from("Clause 1 note.")),
                ])]),
            ),
        ]),
    );
    write_json_pretty(
        &sess.join("notes.json"),
        &Json::Array(vec![Json::new_object([
            ("clause_id", Json::from("1")),
            ("risk", Json::from("low")),
            ("body", Json::from("Clause 1 note.")),
        ])]),
    );

    // Non-.docx source extension refused
    assert!(
        export_reviewed_docx(&DocxExportOptions {
            source_docx: &txt_file,
            session_dir: &sess,
            output_docx: &ws.path().join("out.docx"),
            track_changes: false,
        })
        .is_err()
    );

    // Non-.docx output extension refused
    assert!(
        export_reviewed_docx(&DocxExportOptions {
            source_docx: &valid_docx,
            session_dir: &sess,
            output_docx: &ws.path().join("out.pdf"),
            track_changes: false,
        })
        .is_err()
    );

    // LF-only `\n\n` Content-Length header framing + `2024-11-05` protocol version + partial `review_status`
    let init_req = Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", Json::integer(1)),
        ("method", Json::from("initialize")),
        (
            "params",
            Json::new_object([("protocolVersion", Json::from("2024-11-05"))]),
        ),
    ])
    .dump()
    .unwrap();
    let status_req = Json::new_object([
        ("jsonrpc", Json::from("2.0")),
        ("id", Json::integer(2)),
        ("method", Json::from("tools/call")),
        (
            "params",
            Json::new_object([
                ("name", Json::from("review_status")),
                (
                    "arguments",
                    Json::new_object([("session_dir", Json::from(sess.to_str().unwrap()))]),
                ),
            ]),
        ),
    ])
    .dump()
    .unwrap();

    let mut lf_wire = Vec::new();
    lf_wire.extend_from_slice(format!("Content-Length: {}\n\n", init_req.len()).as_bytes());
    lf_wire.extend_from_slice(&init_req);
    lf_wire.extend_from_slice(
        format!(
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\nContent-Length: {}\n\n",
            status_req.len()
        )
        .as_bytes(),
    );
    lf_wire.extend_from_slice(&status_req);

    let mut reader = Cursor::new(lf_wire);
    let mut wire_out = Vec::new();
    let exit_code = run_mcp_stdio(
        &McpOptions::default(),
        Some(ws.path()),
        &layout,
        &mut reader,
        &mut wire_out,
    )
    .unwrap();
    assert_eq!(exit_code, 0);

    let responses = parse_content_length_responses(&wire_out);
    assert_eq!(responses.len(), 2);
    assert_eq!(
        json_str(
            responses[0]
                .find("result")
                .unwrap()
                .unwrap()
                .find("protocolVersion")
                .unwrap()
                .unwrap()
        ),
        Some("2024-11-05")
    );

    let partial_sc = responses[1]
        .find("result")
        .unwrap()
        .unwrap()
        .find("structuredContent")
        .unwrap()
        .unwrap();
    assert_eq!(
        partial_sc
            .find("completed_clauses")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        1
    );
    assert_eq!(
        partial_sc
            .find("total_clauses")
            .unwrap()
            .unwrap()
            .unsigned_integer()
            .unwrap(),
        3
    );
    assert!(
        !partial_sc
            .find("complete")
            .unwrap()
            .unwrap()
            .boolean()
            .unwrap()
    );
}
