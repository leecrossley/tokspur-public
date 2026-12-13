//! Deterministic multi-format agreement ingestion (`.md`, `.txt`, `.docx`, `.pdf`),
//! clause segmentation, and provenance tracking (`--document <file>`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use tokspur_json::Json;

use crate::error::CliError;
use crate::layout::ensure_no_symlink_components;
use crate::review::deflate::{DEFAULT_MAX_DECOMPRESSED_BYTES, inflate_raw, inflate_zlib};
use crate::review::ledger::{clause_evidence, contains_japanese, json_str, sha256_hex};
use crate::review::session::ClauseInput;

/// Maximum raw input document file size accepted for ingestion (64 MiB).
const MAX_DOCUMENT_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Supported input formats for review agreements and corpus documents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocumentFormat {
    ClausesJson,
    Markdown,
    Text,
    Docx,
    Pdf,
}

impl DocumentFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClausesJson => "clauses_json",
            Self::Markdown => "markdown",
            Self::Text => "text",
            Self::Docx => "docx",
            Self::Pdf => "pdf",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "clauses_json" => Some(Self::ClausesJson),
            "markdown" => Some(Self::Markdown),
            "text" => Some(Self::Text),
            "docx" => Some(Self::Docx),
            "pdf" => Some(Self::Pdf),
            _ => None,
        }
    }

    pub fn from_document_path(path: &Path) -> Result<Self, CliError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "md" | "markdown" => Ok(Self::Markdown),
            "txt" | "text" => Ok(Self::Text),
            "docx" => Ok(Self::Docx),
            "pdf" => Ok(Self::Pdf),
            "json" => Err(CliError::Validation(
                "JSON clause lists should be passed via --clauses <file.json>; --document accepts .md, .markdown, .txt, .text, .docx or .pdf"
                    .to_owned(),
            )),
            other => Err(CliError::Validation(format!(
                "unsupported document extension '.{other}'; expected .md, .markdown, .txt, .text, .docx or .pdf"
            ))),
        }
    }
}

/// The digest covers the raw file. Byte and paragraph offsets address
/// the normalised, extracted UTF-8 text, with page numbers for PDFs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClauseProvenance {
    pub source_format: String,
    pub source_sha256: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub page_start: Option<u32>,
    pub page_end: Option<u32>,
    pub paragraph_start: Option<u32>,
    pub paragraph_end: Option<u32>,
}

impl ClauseProvenance {
    pub fn to_json(&self) -> Json {
        Json::Object(vec![
            (
                b"source_format".to_vec(),
                Json::from(self.source_format.as_str()),
            ),
            (
                b"source_sha256".to_vec(),
                Json::from(self.source_sha256.as_str()),
            ),
            (
                b"byte_start".to_vec(),
                Json::integer(self.byte_start as u64),
            ),
            (b"byte_end".to_vec(), Json::integer(self.byte_end as u64)),
            (
                b"page_start".to_vec(),
                self.page_start
                    .map_or(Json::Null, |p| Json::integer(u64::from(p))),
            ),
            (
                b"page_end".to_vec(),
                self.page_end
                    .map_or(Json::Null, |p| Json::integer(u64::from(p))),
            ),
            (
                b"paragraph_start".to_vec(),
                self.paragraph_start
                    .map_or(Json::Null, |p| Json::integer(u64::from(p))),
            ),
            (
                b"paragraph_end".to_vec(),
                self.paragraph_end
                    .map_or(Json::Null, |p| Json::integer(u64::from(p))),
            ),
        ])
    }

    pub fn from_json(obj: &Json) -> Result<Self, CliError> {
        let source_format = req_str(obj, "source_format")?;
        if DocumentFormat::parse(&source_format).is_none() {
            return Err(CliError::Validation(format!(
                "invalid provenance source_format '{source_format}'"
            )));
        }
        let source_sha256 = req_str(obj, "source_sha256")?;
        let byte_start = req_usize(obj, "byte_start")?;
        let byte_end = req_usize(obj, "byte_end")?;
        let page_start = opt_u32(obj, "page_start")?;
        let page_end = opt_u32(obj, "page_end")?;
        let paragraph_start = opt_u32(obj, "paragraph_start")?;
        let paragraph_end = opt_u32(obj, "paragraph_end")?;
        Ok(Self {
            source_format,
            source_sha256,
            byte_start,
            byte_end,
            page_start,
            page_end,
            paragraph_start,
            paragraph_end,
        })
    }
}

/// Complete result of ingesting and segmenting an agreement document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestedDocument {
    pub format: DocumentFormat,
    pub source_sha256: String,
    pub canonical_text: String,
    pub clauses: Vec<ClauseInput>,
}

impl IngestedDocument {
    /// Serialises `clauses.extracted.json` with `{id, title, text, text_sha256, provenance}` entries.
    pub fn to_extracted_clauses_json(&self) -> Json {
        let items: Vec<Json> = self
            .clauses
            .iter()
            .map(ClauseInput::to_clause_json)
            .collect();
        Json::Array(items)
    }
}

#[derive(Clone, Debug)]
struct DocLine {
    text: String,
    byte_start: usize,
    byte_end: usize,
    page: Option<u32>,
    paragraph: Option<u32>,
    starts_paragraph: bool,
}

/// Reads and normalises a `.md`, `.markdown`, `.txt`, `.text`, `.docx`, or `.pdf` file into
/// `(format, source_sha256, canonical_text)`.
pub fn extract_document_text(path: &Path) -> Result<(DocumentFormat, String, String), CliError> {
    let (format, source_sha256, canonical_text, _) = read_and_extract_lines(path, true)?;
    Ok((format, source_sha256, canonical_text))
}

/// Ingests an agreement file (`.md`, `.markdown`, `.txt`, `.text`, `.docx`, `.pdf`) and segments it
/// deterministically into sequential clauses `"1".."N"` with exact provenance.
pub fn ingest_document_file(path: &Path) -> Result<IngestedDocument, CliError> {
    ingest_versioned(path, 2)
}
pub(super) fn ingest_versioned(path: &Path, schema: u64) -> Result<IngestedDocument, CliError> {
    let (format, source_sha256, canonical_text, lines) = read_and_extract_lines(path, schema >= 2)?;
    let clauses = segment_lines_into_clauses(format, &source_sha256, &canonical_text, &lines)?;
    Ok(IngestedDocument {
        format,
        source_sha256,
        canonical_text,
        clauses,
    })
}

/// Ingests raw document bytes directly for a known `DocumentFormat` (used by unit tests and helpers).
pub fn ingest_document_bytes(
    format: DocumentFormat,
    raw_bytes: &[u8],
) -> Result<IngestedDocument, CliError> {
    let source_sha256 = sha256_hex(raw_bytes);
    let (canonical_text, lines) = extract_lines_from_bytes(format, raw_bytes, true)?;
    let clauses = segment_lines_into_clauses(format, &source_sha256, &canonical_text, &lines)?;
    Ok(IngestedDocument {
        format,
        source_sha256,
        canonical_text,
        clauses,
    })
}

fn read_and_extract_lines(
    path: &Path,
    spatial: bool,
) -> Result<(DocumentFormat, String, String, Vec<DocLine>), CliError> {
    let format = DocumentFormat::from_document_path(path)?;
    ensure_no_symlink_components(path, "document file")?;
    let meta = fs::symlink_metadata(path).map_err(|source| CliError::Io {
        context: "cannot inspect document file".to_owned(),
        source,
    })?;
    if meta.file_type().is_symlink() || !meta.file_type().is_file() {
        return Err(CliError::Validation(
            "document path must be a regular file".to_owned(),
        ));
    }
    if meta.len() > MAX_DOCUMENT_FILE_BYTES {
        return Err(CliError::Validation(format!(
            "document file exceeds maximum supported size of {} MiB",
            MAX_DOCUMENT_FILE_BYTES / (1024 * 1024)
        )));
    }
    let raw_bytes = crate::state::read_bounded(path, MAX_DOCUMENT_FILE_BYTES as usize)?;
    let source_sha256 = sha256_hex(&raw_bytes);
    let (canonical_text, lines) = extract_lines_from_bytes(format, &raw_bytes, spatial)?;
    Ok((format, source_sha256, canonical_text, lines))
}

fn extract_lines_from_bytes(
    format: DocumentFormat,
    raw_bytes: &[u8],
    spatial: bool,
) -> Result<(String, Vec<DocLine>), CliError> {
    match format {
        DocumentFormat::Markdown | DocumentFormat::Text => extract_utf8_text_lines(raw_bytes),
        DocumentFormat::Docx => extract_docx_lines(raw_bytes),
        DocumentFormat::Pdf => extract_pdf_lines(raw_bytes, spatial),
        DocumentFormat::ClausesJson => Err(CliError::Validation(
            "clauses_json should be loaded with load_clauses_file".to_owned(),
        )),
    }
}

// ============================================================================
// 1. Markdown & Plain Text Extractor
// ============================================================================

fn normalise_newlines_and_bom(raw_utf8: &str) -> String {
    let without_bom = raw_utf8.strip_prefix('\u{feff}').unwrap_or(raw_utf8);
    let mut out = String::with_capacity(without_bom.len());
    let mut chars = without_bom.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else if ch != '\0' {
            out.push(ch);
        }
    }
    out
}

fn extract_utf8_text_lines(raw_bytes: &[u8]) -> Result<(String, Vec<DocLine>), CliError> {
    let raw_str = std::str::from_utf8(raw_bytes).map_err(|_| {
        CliError::Validation("text/Markdown document must be valid UTF-8".to_owned())
    })?;
    let normalised = normalise_newlines_and_bom(raw_str);

    // Group non-blank lines into paragraphs 1..=N.
    let mut paragraphs: Vec<Vec<String>> = Vec::new();
    let mut current_para: Vec<String> = Vec::new();
    for raw_line in normalised.split('\n') {
        let trimmed_end = raw_line.trim_end_matches([' ', '\t']);
        if trimmed_end.trim().is_empty() {
            if !current_para.is_empty() {
                paragraphs.push(std::mem::take(&mut current_para));
            }
        } else {
            current_para.push(trimmed_end.to_owned());
        }
    }
    if !current_para.is_empty() {
        paragraphs.push(current_para);
    }

    if paragraphs.is_empty() {
        return Err(CliError::Validation(
            "document contains no extractable text".to_owned(),
        ));
    }

    build_canonical_from_paragraphs(&paragraphs)
}

fn build_canonical_from_paragraphs(
    paragraphs: &[Vec<String>],
) -> Result<(String, Vec<DocLine>), CliError> {
    let mut canonical = String::new();
    let mut lines = Vec::new();

    for (p_idx, para_lines) in paragraphs.iter().enumerate() {
        let para_num = u32::try_from(p_idx + 1)
            .map_err(|_| CliError::Validation("paragraph index overflow".to_owned()))?;
        if p_idx > 0 {
            canonical.push_str("\n\n");
        }
        for (l_idx, line_str) in para_lines.iter().enumerate() {
            if l_idx > 0 {
                canonical.push('\n');
            }
            let clean = line_str.trim();
            let byte_start = canonical.len();
            canonical.push_str(clean);
            let byte_end = canonical.len();
            lines.push(DocLine {
                text: clean.to_owned(),
                byte_start,
                byte_end,
                page: None,
                paragraph: Some(para_num),
                starts_paragraph: l_idx == 0,
            });
        }
    }

    if lines.is_empty() {
        return Err(CliError::Validation(
            "document contains no extractable text".to_owned(),
        ));
    }
    Ok((canonical, lines))
}

// ============================================================================
// 2. DOCX (ZIP Central Directory + WordprocessingML) Extractor
// ============================================================================

/// Computes the IEEE 802.3 CRC-32 checksum used by PKZIP archives.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let slice = buf.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let slice = buf.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn extract_zip_entry(zip_bytes: &[u8], target_name: &[u8]) -> Result<Vec<u8>, CliError> {
    if zip_bytes.len() < 22 {
        return Err(CliError::Validation(
            "invalid DOCX file: truncated ZIP archive".to_owned(),
        ));
    }
    let min_eocd = zip_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_offset = None;
    for pos in (min_eocd..=zip_bytes.len() - 22).rev() {
        if zip_bytes.get(pos..pos + 4) == Some(&[0x50, 0x4b, 0x05, 0x06])
            && let Some(comment_len) = read_u16_le(zip_bytes, pos + 20)
            && pos + 22 + usize::from(comment_len) == zip_bytes.len()
        {
            eocd_offset = Some(pos);
            break;
        }
    }
    // Fallback if trailing zero padding exists after EOCD comment.
    if eocd_offset.is_none() {
        for pos in (min_eocd..=zip_bytes.len() - 22).rev() {
            if zip_bytes.get(pos..pos + 4) == Some(&[0x50, 0x4b, 0x05, 0x06]) {
                eocd_offset = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_offset.ok_or_else(|| {
        CliError::Validation(
            "invalid DOCX file: ZIP End of Central Directory signature not found".to_owned(),
        )
    })?;

    let total_entries = usize::from(read_u16_le(zip_bytes, eocd + 10).unwrap_or(0));
    let cd_size_u32 = read_u32_le(zip_bytes, eocd + 12).unwrap_or(0);
    let cd_offset_u32 = read_u32_le(zip_bytes, eocd + 16).unwrap_or(0);
    if cd_size_u32 == u32::MAX || cd_offset_u32 == u32::MAX {
        return Err(CliError::Validation(
            "ZIP64 DOCX archives are not supported".to_owned(),
        ));
    }
    let cd_offset = cd_offset_u32 as usize;
    let cd_end = cd_offset.checked_add(cd_size_u32 as usize).ok_or_else(|| {
        CliError::Validation("invalid DOCX file: Central Directory size overflow".to_owned())
    })?;
    if cd_end > eocd {
        return Err(CliError::Validation(
            "invalid DOCX file: Central Directory extends past EOCD".to_owned(),
        ));
    }

    let before_directory = &zip_bytes[..cd_offset];
    let mut extents = Vec::new();
    let mut cursor = cd_offset;
    let mut inspected = 0usize;
    let mut document = None;
    while cursor < cd_end && inspected < total_entries {
        if zip_bytes.get(cursor..cursor + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err(CliError::Validation(
                "invalid DOCX file: corrupt Central Directory entry header".to_owned(),
            ));
        }
        let flags = read_u16_le(zip_bytes, cursor + 8).ok_or_else(|| {
            CliError::Validation("truncated DOCX Central Directory header".to_owned())
        })?;
        let method = read_u16_le(zip_bytes, cursor + 10).unwrap_or(0);
        let expected_crc = read_u32_le(zip_bytes, cursor + 16).unwrap_or(0);
        let comp_size = read_u32_le(zip_bytes, cursor + 20).unwrap_or(0) as usize;
        let uncomp_size = read_u32_le(zip_bytes, cursor + 24).unwrap_or(0) as usize;
        let name_len = usize::from(read_u16_le(zip_bytes, cursor + 28).unwrap_or(0));
        let extra_len = usize::from(read_u16_le(zip_bytes, cursor + 30).unwrap_or(0));
        let comment_len = usize::from(read_u16_le(zip_bytes, cursor + 32).unwrap_or(0));
        let local_offset = read_u32_le(zip_bytes, cursor + 42).unwrap_or(0) as usize;

        let name_start = cursor + 46;
        let name_end = name_start.checked_add(name_len).ok_or_else(|| {
            CliError::Validation("DOCX Central Directory filename overflow".to_owned())
        })?;
        let next_cursor = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| {
                CliError::Validation("DOCX Central Directory entry overflow".to_owned())
            })?;
        if next_cursor > cd_end {
            return Err(CliError::Validation(
                "DOCX Central Directory entry exceeds directory bounds".to_owned(),
            ));
        }
        let entry_name = &zip_bytes[name_start..name_end];
        if flags & 1 != 0 {
            return Err(CliError::Validation(
                "encrypted DOCX archives are not supported".to_owned(),
            ));
        }
        if method == 0 && comp_size != uncomp_size {
            return Err(CliError::Validation(
                "invalid stored DOCX entry sizes".to_owned(),
            ));
        }
        if before_directory
            .get(local_offset..local_offset + 30)
            .is_none()
        {
            return Err(CliError::Validation(
                "truncated DOCX Local File Header".to_owned(),
            ));
        }
        if zip_bytes.get(local_offset..local_offset + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(CliError::Validation(
                "invalid DOCX file: missing Local File Header".to_owned(),
            ));
        }
        let local_name_len =
            usize::from(read_u16_le(zip_bytes, local_offset + 26).ok_or_else(|| {
                CliError::Validation("truncated DOCX Local File Header".to_owned())
            })?);
        let local_extra_len = usize::from(read_u16_le(zip_bytes, local_offset + 28).unwrap_or(0));
        let local_name_start = local_offset + 30;
        if read_u16_le(zip_bytes, local_offset + 6) != Some(flags)
            || read_u16_le(zip_bytes, local_offset + 8) != Some(method)
            || zip_bytes.get(local_name_start..local_name_start + local_name_len)
                != Some(entry_name)
        {
            return Err(CliError::Validation(
                "DOCX local name, flags or method disagree with Central Directory".to_owned(),
            ));
        }
        let data_start = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(|| CliError::Validation("DOCX local data offset overflow".to_owned()))?;
        let data_end = data_start.checked_add(comp_size).ok_or_else(|| {
            CliError::Validation("DOCX compressed payload size overflow".to_owned())
        })?;
        // The central record supplies authoritative sizes for streaming writers.
        // With bit 3 set, local fields can be deferred and the descriptor can
        // have a signature or start immediately with the CRC.
        let metadata = &zip_bytes[cursor + 16..cursor + 28];
        let local = &zip_bytes[local_offset + 14..local_offset + 26];
        let deferred = flags & 8 != 0;
        for (field, expected) in local
            .as_chunks::<4>()
            .0
            .iter()
            .zip(metadata.as_chunks::<4>().0)
        {
            if field != expected && !(deferred && *field == [0; 4]) {
                return Err(CliError::Validation(
                    "DOCX local CRC or sizes disagree with Central Directory".to_owned(),
                ));
            }
        }
        let Some(payload) = before_directory.get(data_start..data_end) else {
            return Err(CliError::Validation(
                "DOCX compressed payload overlaps or exceeds Central Directory".to_owned(),
            ));
        };
        let descriptor_len = if deferred {
            let descriptor = &before_directory[data_end..];
            if descriptor
                .strip_prefix(b"PK\x07\x08")
                .is_some_and(|d| d.starts_with(metadata))
            {
                16
            } else if descriptor.starts_with(metadata) {
                12
            } else {
                return Err(CliError::Validation(
                    "invalid DOCX data descriptor".to_owned(),
                ));
            }
        } else {
            0
        };
        // The matched descriptor is wholly within before_directory.
        extents.push((local_offset, data_end + descriptor_len));
        if entry_name == target_name
            && document
                .replace((method, payload, uncomp_size, expected_crc))
                .is_some()
        {
            return Err(CliError::Validation(
                "duplicate DOCX word/document.xml entry".to_owned(),
            ));
        }
        cursor = next_cursor;
        inspected += 1;
    }

    if inspected != total_entries || cursor != cd_end {
        return Err(CliError::Validation(
            "inconsistent DOCX Central Directory count".to_owned(),
        ));
    }
    // Central Directory order need not match local header order. Validate the
    // entire layout before inflating even the selected part.
    extents.sort_unstable();
    if extents.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(CliError::Validation(
            "overlapping DOCX ZIP members".to_owned(),
        ));
    }
    let (method, comp_slice, uncomp_size, expected_crc) = document.ok_or_else(|| {
        CliError::Validation(
            "invalid DOCX file: word/document.xml not found in ZIP Central Directory".to_owned(),
        )
    })?;
    if uncomp_size > DEFAULT_MAX_DECOMPRESSED_BYTES {
        return Err(CliError::Validation(
            "DOCX document.xml exceeds maximum decompressed size limit".to_owned(),
        ));
    }
    let decompressed = match method {
        0 => comp_slice.to_vec(),
        8 => inflate_raw(comp_slice, uncomp_size)
            .map_err(|err| CliError::Validation(format!("failed to inflate DOCX entry: {err}")))?,
        other => {
            return Err(CliError::Validation(format!(
                "unsupported DOCX ZIP compression method {other} (expected 0 stored or 8 deflate)"
            )));
        }
    };
    if decompressed.len() != uncomp_size {
        return Err(CliError::Validation(
            "DOCX entry decompressed size does not match Central Directory".to_owned(),
        ));
    }
    if crc32_ieee(&decompressed) != expected_crc {
        return Err(CliError::Validation(
            "DOCX entry CRC-32 checksum mismatch".to_owned(),
        ));
    }
    Ok(decompressed)
}

fn decode_xml_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp_pos) = rest.find('&') {
        out.push_str(&rest[..amp_pos]);
        let after_amp = &rest[amp_pos + 1..];
        if let Some(semi_pos) = after_amp.find(';') {
            let entity = &after_amp[..semi_pos];
            let decoded_char = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => {
                    entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                }
                _ => None,
            };
            if let Some(ch) = decoded_char {
                if ch != '\0' {
                    out.push(ch);
                }
                rest = &after_amp[semi_pos + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

fn is_word_tag(qualified: &str, local: &str) -> bool {
    qualified == local
        || (qualified.len() == local.len() + 2
            && qualified.starts_with("w:")
            && &qualified[2..] == local)
}

fn extract_docx_lines(raw_bytes: &[u8]) -> Result<(String, Vec<DocLine>), CliError> {
    let xml_bytes = extract_zip_entry(raw_bytes, b"word/document.xml")?;
    let xml = std::str::from_utf8(&xml_bytes).map_err(|_| {
        CliError::Validation("DOCX word/document.xml is not valid UTF-8".to_owned())
    })?;

    let mut paragraphs: Vec<Vec<String>> = Vec::new();
    let mut p_depth = 0usize;
    let mut excluded_depth = 0usize;
    let mut in_t = false;
    let mut cur_para = String::new();

    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--") {
                if let Some(end_rel) = xml[pos + 4..].find("-->") {
                    pos += 4 + end_rel + 3;
                    continue;
                }
                break;
            }
            if xml[pos..].starts_with("<![CDATA[") {
                if let Some(end_rel) = xml[pos + 9..].find("]]>") {
                    if p_depth > 0 && in_t && excluded_depth == 0 {
                        cur_para.push_str(&xml[pos + 9..pos + 9 + end_rel]);
                    }
                    pos += 9 + end_rel + 3;
                    continue;
                }
                break;
            }
            if xml[pos..].starts_with("<?") {
                if let Some(end_rel) = xml[pos + 2..].find("?>") {
                    pos += 2 + end_rel + 2;
                    continue;
                }
                break;
            }

            // Scan to closing `>`, respecting quoted attribute values.
            let mut end = pos + 1;
            let mut quote_byte: Option<u8> = None;
            while end < bytes.len() {
                let b = bytes[end];
                if let Some(q) = quote_byte {
                    if b == q {
                        quote_byte = None;
                    }
                } else if b == b'"' || b == b'\'' {
                    quote_byte = Some(b);
                } else if b == b'>' {
                    break;
                }
                end += 1;
            }
            if end >= bytes.len() {
                break;
            }

            let raw_inside = xml[pos + 1..end].trim();
            pos = end + 1;

            if raw_inside.is_empty() || raw_inside.starts_with('!') {
                continue;
            }
            let is_closing = raw_inside.starts_with('/');
            let is_self_closing = !is_closing && raw_inside.ends_with('/');
            let body = if is_closing {
                raw_inside[1..].trim_start()
            } else if is_self_closing {
                raw_inside[..raw_inside.len() - 1].trim_end()
            } else {
                raw_inside
            };
            let tag_name = body
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("");

            let is_excluded_tag = is_word_tag(tag_name, "del")
                || is_word_tag(tag_name, "delText")
                || is_word_tag(tag_name, "instrText")
                || is_word_tag(tag_name, "delInstrText")
                || is_word_tag(tag_name, "moveFrom");

            if is_word_tag(tag_name, "p") {
                if is_closing {
                    if p_depth > 0 {
                        p_depth -= 1;
                        if p_depth == 0 {
                            in_t = false;
                            flush_docx_paragraph(&mut cur_para, &mut paragraphs);
                        }
                    }
                } else if !is_self_closing {
                    if p_depth == 0 {
                        cur_para.clear();
                    }
                    p_depth += 1;
                }
            } else if is_excluded_tag {
                if is_closing {
                    excluded_depth = excluded_depth.saturating_sub(1);
                } else if !is_self_closing {
                    excluded_depth += 1;
                }
            } else if is_word_tag(tag_name, "t") {
                if is_closing {
                    in_t = false;
                } else if !is_self_closing {
                    in_t = true;
                }
            } else if !is_closing
                && p_depth > 0
                && excluded_depth == 0
                && is_word_tag(tag_name, "tab")
            {
                cur_para.push('\t');
            } else if !is_closing
                && p_depth > 0
                && excluded_depth == 0
                && (is_word_tag(tag_name, "br") || is_word_tag(tag_name, "cr"))
            {
                cur_para.push('\n');
            }
        } else {
            let next_lt = xml[pos..].find('<').map_or(bytes.len(), |rel| pos + rel);
            if p_depth > 0 && in_t && excluded_depth == 0 {
                let decoded = decode_xml_entities(&xml[pos..next_lt]);
                cur_para.push_str(&decoded);
            }
            pos = next_lt;
        }
    }

    if !cur_para.is_empty() {
        flush_docx_paragraph(&mut cur_para, &mut paragraphs);
    }
    if paragraphs.is_empty() {
        return Err(CliError::Validation(
            "DOCX document contains no extractable paragraph text".to_owned(),
        ));
    }
    build_canonical_from_paragraphs(&paragraphs)
}

fn flush_docx_paragraph(cur_para: &mut String, paragraphs: &mut Vec<Vec<String>>) {
    let normalised = normalise_newlines_and_bom(cur_para);
    cur_para.clear();
    let mut para_lines = Vec::new();
    for raw_line in normalised.split('\n') {
        let trimmed = raw_line.trim();
        if !trimmed.is_empty() {
            para_lines.push(trimmed.to_owned());
        }
    }
    if !para_lines.is_empty() {
        paragraphs.push(para_lines);
    }
}

// ============================================================================
// 3. Text-Layer PDF 1.x / 2.0 Pure-Rust Extractor
// ============================================================================

type PdfDict = Vec<(Vec<u8>, PdfVal)>;
type PdfPageEntry = (PdfDict, Option<PdfDict>);

#[derive(Clone, Debug)]
enum PdfVal {
    Null,
    Bool,
    Int(i64),
    Real(f64),
    Name(Vec<u8>),
    Str(Vec<u8>),
    Array(Vec<PdfVal>),
    Dict(PdfDict),
    Stream { dict: PdfDict, raw_data: Vec<u8> },
    Ref(u32),
}

impl PdfVal {
    fn as_dict(&self) -> Option<&[(Vec<u8>, PdfVal)]> {
        match self {
            Self::Dict(d) | Self::Stream { dict: d, .. } => Some(d),
            _ => None,
        }
    }

    fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(n) => Some(*n as f64),
            Self::Real(r) => Some(*r),
            _ => None,
        }
    }

    fn as_name(&self) -> Option<&[u8]> {
        match self {
            Self::Name(n) => Some(n),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[PdfVal]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

fn dict_get<'a>(dict: &'a [(Vec<u8>, PdfVal)], key: &[u8]) -> Option<&'a PdfVal> {
    dict.iter()
        .find(|(k, _)| k.as_slice() == key)
        .map(|(_, v)| v)
}

fn is_pdf_ws(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0a | 0x0c | 0x0d | 0x20)
}

fn is_pdf_delim(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

struct PdfLexer<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[derive(Clone, Debug)]
enum PdfTok {
    Val(PdfVal),
    Keyword(Vec<u8>),
    ArrayEnd,
    DictEnd,
}

impl<'a> PdfLexer<'a> {
    const fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            if is_pdf_ws(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < self.buf.len() && !matches!(self.buf[self.pos], b'\r' | b'\n') {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self, depth: usize) -> Result<Option<PdfTok>, CliError> {
        if depth > 64 {
            return Err(CliError::Validation(
                "PDF object nesting depth exceeded safety limit".to_owned(),
            ));
        }
        self.skip_ws_and_comments();
        let Some(&b) = self.buf.get(self.pos) else {
            return Ok(None);
        };

        match b {
            b'/' => {
                self.pos += 1;
                let mut name = Vec::new();
                while let Some(&ch) = self.buf.get(self.pos) {
                    if is_pdf_ws(ch) || is_pdf_delim(ch) {
                        break;
                    }
                    if ch == b'#'
                        && let Some(hex_pair) = self.buf.get(self.pos + 1..self.pos + 3)
                        && let (Some(hi), Some(lo)) =
                            (hex_nibble(hex_pair[0]), hex_nibble(hex_pair[1]))
                    {
                        name.push((hi << 4) | lo);
                        self.pos += 3;
                        continue;
                    }
                    name.push(ch);
                    self.pos += 1;
                }
                Ok(Some(PdfTok::Val(PdfVal::Name(name))))
            }
            b'(' => {
                let s = self.read_literal_string()?;
                Ok(Some(PdfTok::Val(PdfVal::Str(s))))
            }
            b'<' => {
                if self.buf.get(self.pos + 1) == Some(&b'<') {
                    self.pos += 2;
                    let dict = self.read_dict(depth + 1)?;
                    Ok(Some(PdfTok::Val(PdfVal::Dict(dict))))
                } else {
                    let s = self.read_hex_string()?;
                    Ok(Some(PdfTok::Val(PdfVal::Str(s))))
                }
            }
            b'>' => {
                if self.buf.get(self.pos + 1) == Some(&b'>') {
                    self.pos += 2;
                    Ok(Some(PdfTok::DictEnd))
                } else {
                    self.pos += 1;
                    Ok(Some(PdfTok::Keyword(vec![b'>'])))
                }
            }
            b'[' => {
                self.pos += 1;
                let arr = self.read_array(depth + 1)?;
                Ok(Some(PdfTok::Val(PdfVal::Array(arr))))
            }
            b']' => {
                self.pos += 1;
                Ok(Some(PdfTok::ArrayEnd))
            }
            _ => {
                let start = self.pos;
                while let Some(&ch) = self.buf.get(self.pos) {
                    if is_pdf_ws(ch) || is_pdf_delim(ch) {
                        break;
                    }
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(CliError::Validation("unexpected PDF delimiter".to_owned()));
                }
                let word = &self.buf[start..self.pos];
                if word == b"true" || word == b"false" {
                    return Ok(Some(PdfTok::Val(PdfVal::Bool)));
                }
                if word == b"null" {
                    return Ok(Some(PdfTok::Val(PdfVal::Null)));
                }
                if let Ok(word_str) = std::str::from_utf8(word) {
                    if let Ok(int_v) = word_str.parse::<i64>() {
                        return Ok(Some(PdfTok::Val(PdfVal::Int(int_v))));
                    }
                    if word_str.contains('.')
                        && word_str.bytes().any(|c| c.is_ascii_digit())
                        && let Ok(real_v) = word_str.parse::<f64>()
                        && real_v.is_finite()
                    {
                        return Ok(Some(PdfTok::Val(PdfVal::Real(real_v))));
                    }
                }
                Ok(Some(PdfTok::Keyword(word.to_vec())))
            }
        }
    }

    fn read_literal_string(&mut self) -> Result<Vec<u8>, CliError> {
        self.pos += 1; // skip '('
        let mut out = Vec::new();
        let mut paren_depth = 1u32;
        while let Some(&b) = self.buf.get(self.pos) {
            self.pos += 1;
            match b {
                b'(' => {
                    paren_depth += 1;
                    out.push(b'(');
                }
                b')' => {
                    paren_depth -= 1;
                    if paren_depth == 0 {
                        return Ok(out);
                    }
                    out.push(b')');
                }
                b'\\' => {
                    let Some(&esc) = self.buf.get(self.pos) else {
                        break;
                    };
                    self.pos += 1;
                    match esc {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'(' => out.push(b'('),
                        b')' => out.push(b')'),
                        b'\\' => out.push(b'\\'),
                        b'\r' => {
                            if self.buf.get(self.pos) == Some(&b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut val = u16::from(esc - b'0');
                            for _ in 0..2 {
                                if let Some(&d) = self.buf.get(self.pos)
                                    && matches!(d, b'0'..=b'7')
                                {
                                    self.pos += 1;
                                    val = (val << 3) | u16::from(d - b'0');
                                } else {
                                    break;
                                }
                            }
                            out.push((val & 0xff) as u8);
                        }
                        other => out.push(other),
                    }
                }
                b'\r' => {
                    if self.buf.get(self.pos) == Some(&b'\n') {
                        self.pos += 1;
                    }
                    out.push(b'\n');
                }
                other => out.push(other),
            }
        }
        Err(CliError::Validation(
            "unterminated PDF literal string".to_owned(),
        ))
    }

    fn read_hex_string(&mut self) -> Result<Vec<u8>, CliError> {
        self.pos += 1; // skip '<'
        let mut nibbles = Vec::new();
        while let Some(&b) = self.buf.get(self.pos) {
            self.pos += 1;
            if b == b'>' {
                let mut out = Vec::with_capacity(nibbles.len().div_ceil(2));
                for pair in nibbles.chunks(2) {
                    let hi = pair[0];
                    let lo = pair.get(1).copied().unwrap_or(0);
                    out.push((hi << 4) | lo);
                }
                return Ok(out);
            }
            if is_pdf_ws(b) {
                continue;
            }
            let Some(n) = hex_nibble(b) else {
                return Err(CliError::Validation(
                    "invalid hexadecimal digit in PDF hex string".to_owned(),
                ));
            };
            nibbles.push(n);
        }
        Err(CliError::Validation(
            "unterminated PDF hexadecimal string".to_owned(),
        ))
    }

    fn read_array(&mut self, depth: usize) -> Result<Vec<PdfVal>, CliError> {
        let mut items: Vec<PdfVal> = Vec::new();
        while let Some(tok) = self.next_token(depth)? {
            match tok {
                PdfTok::ArrayEnd => return Ok(items),
                PdfTok::Keyword(kw) if kw == b"R" => {
                    if items.len() >= 2
                        && let (Some(PdfVal::Int(n)), Some(PdfVal::Int(g))) =
                            (items.get(items.len() - 2), items.last())
                        && let (Ok(obj_id), Ok(_gen_id)) = (u32::try_from(*n), u16::try_from(*g))
                    {
                        let _ = items.pop();
                        let _ = items.pop();
                        items.push(PdfVal::Ref(obj_id));
                        continue;
                    }
                    items.push(PdfVal::Null);
                }
                PdfTok::Val(v) => items.push(v),
                PdfTok::Keyword(_) | PdfTok::DictEnd => {}
            }
        }
        Ok(items)
    }

    fn read_dict(&mut self, depth: usize) -> Result<PdfDict, CliError> {
        let mut tokens: Vec<PdfTok> = Vec::new();
        while let Some(tok) = self.next_token(depth)? {
            match tok {
                PdfTok::DictEnd => break,
                PdfTok::Keyword(kw) if kw == b"R" => {
                    if tokens.len() >= 2
                        && let (
                            Some(PdfTok::Val(PdfVal::Int(n))),
                            Some(PdfTok::Val(PdfVal::Int(g))),
                        ) = (tokens.get(tokens.len() - 2), tokens.last())
                        && let (Ok(obj_id), Ok(_gen_id)) = (u32::try_from(*n), u16::try_from(*g))
                    {
                        let _ = tokens.pop();
                        let _ = tokens.pop();
                        tokens.push(PdfTok::Val(PdfVal::Ref(obj_id)));
                        continue;
                    }
                    tokens.push(PdfTok::Keyword(kw));
                }
                other => tokens.push(other),
            }
        }
        let mut entries = Vec::new();
        let mut idx = 0usize;
        while idx < tokens.len() {
            if let PdfTok::Val(PdfVal::Name(key)) = &tokens[idx]
                && let Some(PdfTok::Val(val)) = tokens.get(idx + 1)
            {
                entries.push((key.clone(), val.clone()));
                idx += 2;
                continue;
            }
            idx += 1;
        }
        Ok(entries)
    }

    fn read_object_value(&mut self) -> Result<Option<PdfVal>, CliError> {
        let Some(first) = self.next_token(0)? else {
            return Ok(None);
        };
        match first {
            PdfTok::Val(PdfVal::Dict(dict)) => {
                let saved = self.pos;
                if let Ok(Some(PdfTok::Keyword(kw))) = self.next_token(0)
                    && kw == b"stream"
                {
                    if self.buf.get(self.pos) == Some(&b'\r') {
                        self.pos += 1;
                    }
                    if self.buf.get(self.pos) == Some(&b'\n') {
                        self.pos += 1;
                    }
                    let data_start = self.pos;
                    let data_end = locate_stream_end(self.buf, data_start, &dict)?;
                    let raw_data = self.buf[data_start..data_end].to_vec();
                    self.pos = advance_past_endstream(self.buf, data_end);
                    return Ok(Some(PdfVal::Stream { dict, raw_data }));
                }
                self.pos = saved;
                Ok(Some(PdfVal::Dict(dict)))
            }
            PdfTok::Val(PdfVal::Int(n)) => {
                let saved = self.pos;
                if let Ok(Some(PdfTok::Val(PdfVal::Int(g)))) = self.next_token(0)
                    && let Ok(Some(PdfTok::Keyword(kw))) = self.next_token(0)
                    && kw == b"R"
                    && let (Ok(obj_id), Ok(_gen_id)) = (u32::try_from(n), u16::try_from(g))
                {
                    return Ok(Some(PdfVal::Ref(obj_id)));
                }
                self.pos = saved;
                Ok(Some(PdfVal::Int(n)))
            }
            PdfTok::Val(other) => Ok(Some(other)),
            PdfTok::Keyword(_) | PdfTok::ArrayEnd | PdfTok::DictEnd => Ok(None),
        }
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn locate_stream_end(
    buf: &[u8],
    data_start: usize,
    dict: &[(Vec<u8>, PdfVal)],
) -> Result<usize, CliError> {
    if let Some(PdfVal::Int(direct_len)) = dict_get(dict, b"Length")
        && *direct_len >= 0
        && let Ok(len_usize) = usize::try_from(*direct_len)
        && let Some(cand_end) = data_start.checked_add(len_usize)
        && cand_end <= buf.len()
    {
        let mut probe = cand_end;
        while probe < buf.len() && is_pdf_ws(buf[probe]) {
            probe += 1;
        }
        if buf.get(probe..probe + 9) == Some(b"endstream") {
            return Ok(cand_end);
        }
    }

    // Fallback scan for `endstream` (when `/Length` is an indirect `N 0 R` reference).
    let mut cursor = data_start;
    while cursor + 9 <= buf.len() {
        if &buf[cursor..cursor + 9] == b"endstream" {
            let after_ok = buf
                .get(cursor + 9)
                .is_none_or(|&b| is_pdf_ws(b) || is_pdf_delim(b));
            if after_ok {
                let mut end = cursor;
                if end > data_start && buf[end - 1] == b'\n' {
                    end -= 1;
                    if end > data_start && buf[end - 1] == b'\r' {
                        end -= 1;
                    }
                } else if end > data_start && buf[end - 1] == b'\r' {
                    end -= 1;
                }
                return Ok(end);
            }
        }
        cursor += 1;
    }
    Err(CliError::Validation(
        "unterminated PDF stream (missing endstream)".to_owned(),
    ))
}

fn advance_past_endstream(buf: &[u8], data_end: usize) -> usize {
    let mut p = data_end;
    while p < buf.len() && is_pdf_ws(buf[p]) {
        p += 1;
    }
    if buf.get(p..p + 9) == Some(b"endstream") {
        p + 9
    } else {
        data_end
    }
}

const MAX_PAGE_TREE_DEPTH: usize = 64;

// All pages, fonts and nested forms share these allowances. Repeated mappings
// count even when a later insertion replaces an existing code.
struct PdfBudget {
    streams: usize,
    mappings: usize,
    expanded: usize,
    text: usize,
}

impl Default for PdfBudget {
    fn default() -> Self {
        Self {
            streams: DEFAULT_MAX_DECOMPRESSED_BYTES,
            mappings: 1_048_576,
            expanded: DEFAULT_MAX_DECOMPRESSED_BYTES,
            text: DEFAULT_MAX_DECOMPRESSED_BYTES,
        }
    }
}

impl PdfBudget {
    fn charge(remaining: &mut usize, bytes: usize) -> Result<(), CliError> {
        *remaining = remaining
            .checked_sub(bytes)
            .ok_or_else(|| CliError::Validation("PDF expansion budget exceeded".to_owned()))?;
        Ok(())
    }

    fn mapping(&mut self, key_len: usize, target_len: usize) -> Result<(), CliError> {
        Self::charge(&mut self.mappings, 1)?;
        Self::charge(&mut self.expanded, key_len)?;
        // Pre-charge the target before copying it, including each bfrange step.
        Self::charge(&mut self.expanded, target_len)
    }
}

struct PdfDocument {
    objects: BTreeMap<u32, PdfVal>,
    root_id: u32,
}

impl PdfDocument {
    fn parse(pdf: &[u8], budget: &mut PdfBudget) -> Result<Self, CliError> {
        let header_window = &pdf[..pdf.len().min(1024)];
        if !header_window.windows(5).any(|w| w == b"%PDF-") {
            return Err(CliError::Validation(
                "invalid PDF file: missing %PDF- header".to_owned(),
            ));
        }

        let mut objects: BTreeMap<u32, PdfVal> = BTreeMap::new();
        let mut root_id: Option<u32> = None;

        // 1. Parse standard xref tables via `startxref` if available, plus trailer `/Encrypt` and `/Root`.
        if let Some(sx_pos) = find_last_subslice(pdf, b"startxref") {
            let mut lex = PdfLexer::new(pdf, sx_pos + 9);
            if let Ok(Some(PdfTok::Val(PdfVal::Int(xref_off)))) = lex.next_token(0)
                && xref_off >= 0
                && let Ok(off_usize) = usize::try_from(xref_off)
            {
                parse_xref_chain(pdf, off_usize, &mut objects, &mut root_id)?;
            }
        }

        // 2. Linear top-level scan across the PDF (handles XRef streams, broken xref offsets,
        // incremental updates, and trailer dictionaries).
        let mut pos = 0usize;
        while pos < pdf.len() {
            if is_pdf_ws(pdf[pos]) {
                pos += 1;
                continue;
            }
            if pdf[pos] == b'%' {
                pos += 1;
                while pos < pdf.len() && !matches!(pdf[pos], b'\r' | b'\n') {
                    pos += 1;
                }
                continue;
            }

            // Check top-level `trailer << ... >>`
            if pdf[pos..].starts_with(b"trailer")
                && (pos == 0 || is_pdf_ws(pdf[pos - 1]) || is_pdf_delim(pdf[pos - 1]))
                && pdf.get(pos + 7).is_some_and(|&b| is_pdf_ws(b) || b == b'<')
            {
                let mut lex = PdfLexer::new(pdf, pos + 7);
                if let Ok(Some(PdfVal::Dict(tdict))) = lex.read_object_value() {
                    check_not_encrypted(&tdict)?;
                    if let Some(PdfVal::Ref(rid)) = dict_get(&tdict, b"Root") {
                        root_id = Some(*rid);
                    }
                    pos = lex.pos;
                    continue;
                }
            }

            // Check `<obj_num> <gen_num> obj`
            if pdf[pos].is_ascii_digit()
                && (pos == 0 || is_pdf_ws(pdf[pos - 1]) || is_pdf_delim(pdf[pos - 1]))
                && let Some((obj_id, after_obj)) = match_obj_header(pdf, pos)
            {
                let mut lex = PdfLexer::new(pdf, after_obj);
                if let Ok(Some(val)) = lex.read_object_value() {
                    if let Some(dict) = val.as_dict()
                        && dict_get(dict, b"Type").and_then(PdfVal::as_name) == Some(b"XRef")
                    {
                        check_not_encrypted(dict)?;
                        if let Some(PdfVal::Ref(rid)) = dict_get(dict, b"Root") {
                            root_id = Some(*rid);
                        }
                    }
                    objects.insert(obj_id, val);
                    pos = lex.pos;
                    continue;
                }
            }

            // Advance past current token (skipping strings cleanly so inner bytes aren't misread).
            if pdf[pos] == b'(' {
                let mut lex = PdfLexer::new(pdf, pos);
                if lex.read_literal_string().is_ok() {
                    pos = lex.pos;
                    continue;
                }
            }
            while pos < pdf.len() && !is_pdf_ws(pdf[pos]) && !is_pdf_delim(pdf[pos]) {
                pos += 1;
            }
            if pos < pdf.len() && is_pdf_delim(pdf[pos]) {
                pos += 1;
            }
        }

        // 3. Trim indirect `/Length N 0 R` streams now that direct integer objects are loaded.
        let int_lengths: BTreeMap<u32, usize> = objects
            .iter()
            .filter_map(|(&id, v)| {
                v.as_int()
                    .and_then(|n| usize::try_from(n).ok())
                    .map(|len| (id, len))
            })
            .collect();
        for val in objects.values_mut() {
            if let PdfVal::Stream { dict, raw_data } = val
                && let Some(PdfVal::Ref(len_id)) = dict_get(dict, b"Length")
                && let Some(&exact_len) = int_lengths.get(len_id)
                && exact_len <= raw_data.len()
            {
                raw_data.truncate(exact_len);
            }
        }

        // 4. Expand `/Type /ObjStm` compressed object streams (PDF 1.5+).
        let mut obj_streams = Vec::new();
        for (&id, val) in &objects {
            if let PdfVal::Stream { dict, raw_data } = val
                && dict_get(dict, b"Type").and_then(PdfVal::as_name) == Some(b"ObjStm")
            {
                obj_streams.push((id, dict.clone(), raw_data.clone()));
            }
        }

        for (_, dict, raw_data) in obj_streams {
            let decoded = decode_pdf_stream(&dict, &raw_data, &objects, &mut budget.streams)?;
            let count = dict_get(&dict, b"N")
                .and_then(PdfVal::as_int)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0);
            let first = dict_get(&dict, b"First")
                .and_then(PdfVal::as_int)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0);
            if count == 0 || first > decoded.len() {
                continue;
            }
            let mut header_lex = PdfLexer::new(&decoded[..first], 0);
            let mut pairs = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                let Ok(Some(PdfTok::Val(PdfVal::Int(onum)))) = header_lex.next_token(0) else {
                    break;
                };
                let Ok(Some(PdfTok::Val(PdfVal::Int(roff)))) = header_lex.next_token(0) else {
                    break;
                };
                if let (Ok(oid), Ok(rel)) = (u32::try_from(onum), usize::try_from(roff)) {
                    pairs.push((oid, rel));
                }
            }
            for (idx, &(oid, rel)) in pairs.iter().enumerate() {
                let Some(start) = first.checked_add(rel) else {
                    continue;
                };
                if start >= decoded.len() {
                    continue;
                }
                let end = pairs
                    .get(idx + 1)
                    .and_then(|&(_, next_rel)| first.checked_add(next_rel))
                    .unwrap_or(decoded.len())
                    .min(decoded.len());
                if start >= end {
                    continue;
                }
                let mut val_lex = PdfLexer::new(&decoded[..end], start);
                if let Ok(Some(inner_val)) = val_lex.read_object_value() {
                    objects.entry(oid).or_insert(inner_val);
                }
            }
        }

        // 5. Locate Catalog `/Root` if not already recorded from trailer/XRef.
        if root_id.is_none() {
            for (&oid, val) in &objects {
                if let Some(dict) = val.as_dict()
                    && dict_get(dict, b"Type").and_then(PdfVal::as_name) == Some(b"Catalog")
                {
                    root_id = Some(oid);
                    break;
                }
            }
        }

        let resolved_root = root_id.ok_or_else(|| {
            CliError::Validation("invalid PDF file: missing Catalog /Root object".to_owned())
        })?;

        Ok(Self {
            objects,
            root_id: resolved_root,
        })
    }

    fn resolve<'a>(&'a self, val: &'a PdfVal) -> Option<&'a PdfVal> {
        let mut cur = val;
        for _ in 0..16 {
            match cur {
                PdfVal::Ref(id) => cur = self.objects.get(id)?,
                other => return Some(other),
            }
        }
        None
    }

    fn get_obj(&self, id: u32) -> Option<&PdfVal> {
        self.objects.get(&id).and_then(|v| self.resolve(v))
    }
}

fn check_not_encrypted(dict: &[(Vec<u8>, PdfVal)]) -> Result<(), CliError> {
    if let Some(enc) = dict_get(dict, b"Encrypt")
        && !matches!(enc, PdfVal::Null)
    {
        return Err(CliError::Validation(
            "encrypted PDF documents are not supported; decrypt the PDF before running tokspur review"
                .to_owned(),
        ));
    }
    Ok(())
}

fn find_last_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (0..=haystack.len() - needle.len())
        .rev()
        .find(|&i| &haystack[i..i + needle.len()] == needle)
}

fn match_obj_header(pdf: &[u8], start: usize) -> Option<(u32, usize)> {
    let mut i = start;
    while i < pdf.len() && pdf[i].is_ascii_digit() {
        i += 1;
    }
    if i == start || i >= pdf.len() || !is_pdf_ws(pdf[i]) {
        return None;
    }
    let obj_id = std::str::from_utf8(&pdf[start..i])
        .ok()?
        .parse::<u32>()
        .ok()?;
    while i < pdf.len() && is_pdf_ws(pdf[i]) {
        i += 1;
    }
    let gen_start = i;
    while i < pdf.len() && pdf[i].is_ascii_digit() {
        i += 1;
    }
    if i == gen_start || i >= pdf.len() || !is_pdf_ws(pdf[i]) {
        return None;
    }
    let _gen_id = std::str::from_utf8(&pdf[gen_start..i])
        .ok()?
        .parse::<u16>()
        .ok()?;
    while i < pdf.len() && is_pdf_ws(pdf[i]) {
        i += 1;
    }
    if pdf.get(i..i + 3) != Some(b"obj") {
        return None;
    }
    let after = i + 3;
    if pdf
        .get(after)
        .is_some_and(|&b| !is_pdf_ws(b) && !is_pdf_delim(b))
    {
        return None;
    }
    Some((obj_id, after))
}

fn parse_xref_chain(
    pdf: &[u8],
    start_offset: usize,
    objects: &mut BTreeMap<u32, PdfVal>,
    root_id: &mut Option<u32>,
) -> Result<(), CliError> {
    let mut visited = BTreeSet::new();
    let mut cur_off = start_offset;
    while cur_off < pdf.len() && visited.insert(cur_off) {
        let mut lex = PdfLexer::new(pdf, cur_off);
        lex.skip_ws_and_comments();
        if pdf.get(lex.pos..lex.pos + 4) != Some(b"xref") {
            break;
        }
        lex.pos += 4;
        loop {
            lex.skip_ws_and_comments();
            if pdf.get(lex.pos..lex.pos + 7) == Some(b"trailer") {
                lex.pos += 7;
                break;
            }
            // A digit sequence outside i64 is a keyword to the general lexer.
            // Only a trailer may end this table without another integer pair.
            let Some(PdfTok::Val(PdfVal::Int(first_id))) = lex.next_token(0)? else {
                return Err(CliError::Validation(
                    "invalid PDF xref subsection start".to_owned(),
                ));
            };
            let Some(PdfTok::Val(PdfVal::Int(count))) = lex.next_token(0)? else {
                return Err(CliError::Validation(
                    "invalid PDF xref subsection count".to_owned(),
                ));
            };
            if first_id < 0 || count < 0 {
                return Err(CliError::Validation(
                    "negative PDF xref interval".to_owned(),
                ));
            }
            let first_id = u32::try_from(first_id)
                .map_err(|_| CliError::Validation("PDF xref object ID overflow".to_owned()))?;
            let count = u32::try_from(count)
                .map_err(|_| CliError::Validation("PDF xref count overflow".to_owned()))?;
            if count > 0 && first_id.checked_add(count - 1).is_none() {
                return Err(CliError::Validation(
                    "PDF xref interval overflow".to_owned(),
                ));
            }
            for idx in 0..count {
                let Ok(Some(PdfTok::Val(PdfVal::Int(byte_off)))) = lex.next_token(0) else {
                    break;
                };
                let Ok(Some(PdfTok::Val(PdfVal::Int(_gen)))) = lex.next_token(0) else {
                    break;
                };
                let Ok(Some(PdfTok::Keyword(flag))) = lex.next_token(0) else {
                    break;
                };
                if flag == b"n"
                    && byte_off > 0
                    && let Some(oid) = first_id.checked_add(idx)
                    && let Ok(off) = usize::try_from(byte_off)
                    && !objects.contains_key(&oid)
                    && let Some((parsed_id, after_hdr)) = match_obj_header(pdf, off)
                    && parsed_id == oid
                {
                    let mut obj_lex = PdfLexer::new(pdf, after_hdr);
                    if let Ok(Some(val)) = obj_lex.read_object_value() {
                        objects.insert(oid, val);
                    }
                }
            }
        }
        if let Ok(Some(PdfVal::Dict(tdict))) = lex.read_object_value() {
            check_not_encrypted(&tdict)?;
            if root_id.is_none()
                && let Some(PdfVal::Ref(rid)) = dict_get(&tdict, b"Root")
            {
                *root_id = Some(*rid);
            }
            if let Some(PdfVal::Int(prev)) = dict_get(&tdict, b"Prev")
                && *prev >= 0
                && let Ok(prev_usize) = usize::try_from(*prev)
            {
                cur_off = prev_usize;
                continue;
            }
        }
        break;
    }
    Ok(())
}

fn decode_pdf_stream(
    dict: &[(Vec<u8>, PdfVal)],
    raw_data: &[u8],
    objects: &BTreeMap<u32, PdfVal>,
    remaining_budget: &mut usize,
) -> Result<Vec<u8>, CliError> {
    let resolve_local = |v: &PdfVal| -> Option<PdfVal> {
        match v {
            PdfVal::Ref(id) => objects.get(id).cloned(),
            other => Some(other.clone()),
        }
    };

    let filters: Vec<Vec<u8>> = match dict_get(dict, b"Filter").and_then(resolve_local) {
        None | Some(PdfVal::Null) => Vec::new(),
        Some(PdfVal::Name(n)) => vec![n],
        Some(PdfVal::Array(arr)) => arr
            .iter()
            .filter_map(|item| resolve_local(item).and_then(|v| v.as_name().map(<[u8]>::to_vec)))
            .collect(),
        _ => Vec::new(),
    };

    let parms_list: Vec<Option<PdfDict>> =
        match dict_get(dict, b"DecodeParms").and_then(resolve_local) {
            None | Some(PdfVal::Null) => Vec::new(),
            Some(PdfVal::Dict(d)) => vec![Some(d)],
            Some(PdfVal::Array(arr)) => arr
                .iter()
                .map(|item| resolve_local(item).and_then(|v| v.as_dict().map(<[_]>::to_vec)))
                .collect(),
            _ => Vec::new(),
        };

    if filters.is_empty() {
        if raw_data.len() > *remaining_budget {
            return Err(CliError::Validation(
                "PDF stream exceeds maximum decompressed memory budget".to_owned(),
            ));
        }
        *remaining_budget -= raw_data.len();
        return Ok(raw_data.to_vec());
    }

    let mut current = raw_data.to_vec();
    for (idx, filter) in filters.iter().enumerate() {
        let parms = parms_list.get(idx).and_then(Option::as_ref);
        match filter.as_slice() {
            b"FlateDecode" | b"Fl" => {
                let inflated = inflate_zlib(&current, *remaining_budget)
                    .or_else(|_| inflate_raw(&current, *remaining_budget))
                    .map_err(|err| {
                        CliError::Validation(format!("PDF FlateDecode stream error: {err}"))
                    })?;
                *remaining_budget = remaining_budget.saturating_sub(inflated.len());
                current = if let Some(pdict) = parms {
                    apply_pdf_predictor(&inflated, pdict)?
                } else {
                    inflated
                };
            }
            b"ASCIIHexDecode" | b"AHx" => {
                current = decode_ascii_hex(&current, *remaining_budget)?;
                *remaining_budget = remaining_budget.saturating_sub(current.len());
            }
            b"ASCII85Decode" | b"A85" => {
                current = decode_ascii85(&current, *remaining_budget)?;
                *remaining_budget = remaining_budget.saturating_sub(current.len());
            }
            other => {
                let name = String::from_utf8_lossy(other);
                return Err(CliError::Validation(format!(
                    "unsupported PDF stream filter '/{name}'"
                )));
            }
        }
    }
    Ok(current)
}

fn apply_pdf_predictor(data: &[u8], parms: &[(Vec<u8>, PdfVal)]) -> Result<Vec<u8>, CliError> {
    const MAX_ROW_BYTES: usize = 8 * 1024 * 1024;
    let invalid = || CliError::Validation("invalid or incomplete PDF predictor row".to_owned());
    let component = |key: &[u8], default| match dict_get(parms, key) {
        None => Ok(default),
        Some(v) => v
            .as_int()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(invalid),
    };
    let predictor = component(b"Predictor", 1)?;
    if predictor == 1 {
        return Ok(data.to_vec());
    }
    let columns = component(b"Columns", 1)?;
    let colors = component(b"Colors", 1)?;
    let bpc = component(b"BitsPerComponent", 8)?;
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) || !matches!(predictor, 2 | 10..=15) {
        return Err(invalid());
    }
    let bits = colors.checked_mul(bpc).ok_or_else(invalid)?;
    let bpp = bits.div_ceil(8);
    let row_bytes = columns.checked_mul(bits).ok_or_else(invalid)?.div_ceil(8);
    let stride = row_bytes
        .checked_add(usize::from(predictor >= 10))
        .ok_or_else(invalid)?;
    if row_bytes > MAX_ROW_BYTES || data.len() < stride || !data.len().is_multiple_of(stride) {
        return Err(invalid());
    }

    if predictor == 2 {
        // TIFF Predictor 2 (horizontal differencing without filter byte)
        let mut out = data.to_vec();
        for row in out.chunks_mut(row_bytes) {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        return Ok(out);
    }

    // PNG predictors use one filter byte per complete scanline. Read
    // neighbours directly from the decoded rows to avoid per-row allocations.
    let mut out = Vec::with_capacity(data.len() - data.len() / stride);
    for raw_line in data.chunks_exact(stride) {
        for (i, &byte) in raw_line[1..].iter().enumerate() {
            let pos = out.len();
            let left = if i >= bpp { out[pos - bpp] } else { 0 };
            let up = if pos >= row_bytes {
                out[pos - row_bytes]
            } else {
                0
            };
            let up_left = if pos >= row_bytes && i >= bpp {
                out[pos - row_bytes - bpp]
            } else {
                0
            };
            let delta = match raw_line[0] {
                0 => 0,
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                4 => paeth_predictor(left, up, up_left),
                other => {
                    return Err(CliError::Validation(format!(
                        "unsupported PNG predictor row filter {other} in PDF stream"
                    )));
                }
            };
            out.push(byte.wrapping_add(delta));
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn decode_ascii_hex(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, CliError> {
    let mut nibbles = Vec::new();
    for &b in input {
        if b == b'>' {
            break;
        }
        if is_pdf_ws(b) {
            continue;
        }
        let Some(n) = hex_nibble(b) else {
            return Err(CliError::Validation(
                "invalid digit in PDF ASCIIHexDecode stream".to_owned(),
            ));
        };
        nibbles.push(n);
    }
    let out_len = nibbles.len().div_ceil(2);
    if out_len > max_bytes {
        return Err(CliError::Validation(
            "PDF ASCIIHexDecode stream exceeds size limit".to_owned(),
        ));
    }
    let mut out = Vec::with_capacity(out_len);
    for pair in nibbles.chunks(2) {
        let hi = pair[0];
        let lo = pair.get(1).copied().unwrap_or(0);
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn decode_ascii85(input: &[u8], max_bytes: usize) -> Result<Vec<u8>, CliError> {
    let mut out = Vec::new();
    let mut group = [0u8; 5];
    let mut count = 0usize;
    let mut idx = 0usize;
    while idx < input.len() {
        let b = input[idx];
        idx += 1;
        if is_pdf_ws(b) {
            continue;
        }
        if b == b'~' && input.get(idx) == Some(&b'>') {
            break;
        }
        if b == b'z' {
            if count != 0 {
                return Err(CliError::Validation(
                    "invalid 'z' inside PDF ASCII85Decode group".to_owned(),
                ));
            }
            if out.len() + 4 > max_bytes {
                return Err(CliError::Validation(
                    "PDF ASCII85Decode stream exceeds size limit".to_owned(),
                ));
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            return Err(CliError::Validation(
                "invalid byte in PDF ASCII85Decode stream".to_owned(),
            ));
        }
        group[count] = b - b'!';
        count += 1;
        if count == 5 {
            let mut acc = 0u64;
            for &digit in &group {
                acc = acc * 85 + u64::from(digit);
            }
            let val = u32::try_from(acc).map_err(|_| {
                CliError::Validation("PDF ASCII85Decode 5-tuple overflow".to_owned())
            })?;
            if out.len() + 4 > max_bytes {
                return Err(CliError::Validation(
                    "PDF ASCII85Decode stream exceeds size limit".to_owned(),
                ));
            }
            out.extend_from_slice(&val.to_be_bytes());
            count = 0;
        }
    }
    if count == 1 {
        return Err(CliError::Validation(
            "truncated 1-byte group in PDF ASCII85Decode stream".to_owned(),
        ));
    }
    if count >= 2 {
        for slot in &mut group[count..5] {
            *slot = 84; // pad with 'u'
        }
        let mut acc = 0u64;
        for &digit in &group {
            acc = acc * 85 + u64::from(digit);
        }
        let val = u32::try_from(acc).map_err(|_| {
            CliError::Validation("PDF ASCII85Decode final group overflow".to_owned())
        })?;
        let bytes = val.to_be_bytes();
        let emit = count - 1;
        if out.len() + emit > max_bytes {
            return Err(CliError::Validation(
                "PDF ASCII85Decode stream exceeds size limit".to_owned(),
            ));
        }
        out.extend_from_slice(&bytes[..emit]);
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseLatinEncoding {
    WinAnsi,
    MacRoman,
}

struct FontDecoder {
    cmap: BTreeMap<Vec<u8>, String>,
    code_lengths: Vec<usize>,
    is_two_byte_cid: bool,
    base_encoding: BaseLatinEncoding,
    differences: BTreeMap<u8, String>,
}

impl Default for FontDecoder {
    fn default() -> Self {
        Self {
            cmap: BTreeMap::new(),
            code_lengths: Vec::new(),
            is_two_byte_cid: false,
            base_encoding: BaseLatinEncoding::WinAnsi,
            differences: BTreeMap::new(),
        }
    }
}

impl FontDecoder {
    fn from_font_dict(
        font_dict: &[(Vec<u8>, PdfVal)],
        doc: &PdfDocument,
        budget: &mut PdfBudget,
    ) -> Result<Self, CliError> {
        let mut decoder = Self::default();
        let subtype = dict_get(font_dict, b"Subtype").and_then(PdfVal::as_name);
        if matches!(subtype, Some(b"Type0" | b"CIDFontType0" | b"CIDFontType2")) {
            decoder.is_two_byte_cid = true;
        }

        if let Some(enc_val) = dict_get(font_dict, b"Encoding").and_then(|v| doc.resolve(v)) {
            match enc_val {
                PdfVal::Name(name) => {
                    if name == b"MacRomanEncoding" {
                        decoder.base_encoding = BaseLatinEncoding::MacRoman;
                    } else if name == b"Identity-H" || name == b"Identity-V" {
                        decoder.is_two_byte_cid = true;
                    }
                }
                PdfVal::Dict(edict) => {
                    if dict_get(edict, b"BaseEncoding").and_then(PdfVal::as_name)
                        == Some(b"MacRomanEncoding")
                    {
                        decoder.base_encoding = BaseLatinEncoding::MacRoman;
                    }
                    if let Some(diffs) = dict_get(edict, b"Differences")
                        .and_then(|v| doc.resolve(v))
                        .and_then(PdfVal::as_array)
                    {
                        let mut cur_code = 0i64;
                        for item in diffs {
                            match item {
                                PdfVal::Int(code) => cur_code = *code,
                                PdfVal::Name(glyph_name) => {
                                    if let Ok(byte_code) = u8::try_from(cur_code)
                                        && let Some(mapped) = decode_glyph_name(glyph_name)
                                    {
                                        decoder.differences.insert(byte_code, mapped);
                                    }
                                    cur_code = cur_code.saturating_add(1);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(PdfVal::Stream { dict, raw_data }) =
            dict_get(font_dict, b"ToUnicode").and_then(|v| doc.resolve(v))
        {
            let cmap_bytes = decode_pdf_stream(dict, raw_data, &doc.objects, &mut budget.streams)?;
            parse_tounicode_cmap(
                &cmap_bytes,
                &mut decoder.cmap,
                &mut decoder.code_lengths,
                budget,
            )?;
        }

        Ok(decoder)
    }

    fn decode_bytes(&self, bytes: &[u8], budget: &mut PdfBudget) -> Result<String, CliError> {
        if !self.cmap.is_empty() {
            let mut out = String::new();
            let mut pos = 0usize;
            while pos < bytes.len() {
                let mut matched = false;
                for &len in &self.code_lengths {
                    if let Some(key) = bytes.get(pos..pos + len)
                        && let Some(mapped) = self.cmap.get(key)
                    {
                        PdfBudget::charge(&mut budget.text, mapped.len())?;
                        out.push_str(mapped);
                        pos += len;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    if self.is_two_byte_cid && pos + 2 <= bytes.len() {
                        let code = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]);
                        if let Some(ch) = char::from_u32(u32::from(code))
                            && !ch.is_control()
                        {
                            PdfBudget::charge(&mut budget.text, ch.len_utf8())?;
                            out.push(ch);
                        }
                        pos += 2;
                    } else {
                        let mapped = self.decode_single_latin_byte(bytes[pos]);
                        PdfBudget::charge(&mut budget.text, mapped.len())?;
                        out.push_str(&mapped);
                        pos += 1;
                    }
                }
            }
            return Ok(out);
        }

        if self.is_two_byte_cid && bytes.len().is_multiple_of(2) {
            let mut units = Vec::with_capacity(bytes.len() / 2);
            for &[hi, lo] in bytes.as_chunks::<2>().0 {
                units.push(u16::from_be_bytes([hi, lo]));
            }
            let mut out = String::new();
            for decoded in char::decode_utf16(units) {
                if let Ok(ch) = decoded
                    && ch != '\0'
                {
                    PdfBudget::charge(&mut budget.text, ch.len_utf8())?;
                    out.push(ch);
                }
            }
            return Ok(out);
        }

        let mut out = String::with_capacity(bytes.len());
        for &b in bytes {
            let mapped = self.decode_single_latin_byte(b);
            PdfBudget::charge(&mut budget.text, mapped.len())?;
            out.push_str(&mapped);
        }
        Ok(out)
    }

    fn decode_single_latin_byte(&self, b: u8) -> String {
        if let Some(diff) = self.differences.get(&b) {
            return diff.clone();
        }
        let ch = match self.base_encoding {
            BaseLatinEncoding::WinAnsi => decode_win_ansi_byte(b),
            BaseLatinEncoding::MacRoman => decode_mac_roman_byte(b),
        };
        if ch == '\0' {
            String::new()
        } else {
            ch.to_string()
        }
    }
}

fn parse_tounicode_cmap(
    cmap_bytes: &[u8],
    cmap: &mut BTreeMap<Vec<u8>, String>,
    code_lengths: &mut Vec<usize>,
    budget: &mut PdfBudget,
) -> Result<(), CliError> {
    let mut lex = PdfLexer::new(cmap_bytes, 0);
    let mut lengths_set = BTreeSet::new();
    let mut insert = |key, decoded: String, budget: &mut PdfBudget| -> Result<(), CliError> {
        PdfBudget::charge(&mut budget.expanded, decoded.len())?;
        cmap.insert(key, decoded);
        Ok(())
    };

    while let Some(tok) = lex.next_token(0)? {
        let PdfTok::Keyword(kw) = tok else {
            continue;
        };
        if kw == b"begincodespacerange" {
            while let Some(inner) = lex.next_token(0)? {
                match inner {
                    PdfTok::Keyword(end_kw) if end_kw == b"endcodespacerange" => break,
                    PdfTok::Val(PdfVal::Str(lo)) => {
                        if !lo.is_empty() && lo.len() <= 4 {
                            lengths_set.insert(lo.len());
                        }
                        if let Some(PdfTok::Val(PdfVal::Str(hi))) = lex.next_token(0)?
                            && !hi.is_empty()
                            && hi.len() <= 4
                        {
                            lengths_set.insert(hi.len());
                        }
                    }
                    _ => {}
                }
            }
        } else if kw == b"beginbfchar" {
            while let Some(inner) = lex.next_token(0)? {
                match inner {
                    PdfTok::Keyword(end_kw) if end_kw == b"endbfchar" => break,
                    PdfTok::Val(PdfVal::Str(src)) => {
                        if src.is_empty() || src.len() > 4 {
                            continue;
                        }
                        match lex.next_token(0)? {
                            Some(PdfTok::Val(PdfVal::Str(dst))) => {
                                budget.mapping(src.len(), dst.len())?;
                                let decoded = decode_cmap_utf16be(&dst);
                                lengths_set.insert(src.len());
                                insert(src, decoded, budget)?;
                            }
                            Some(PdfTok::Val(PdfVal::Name(gname))) => {
                                if let Some(decoded) = decode_glyph_name(&gname) {
                                    budget.mapping(src.len(), gname.len())?;
                                    lengths_set.insert(src.len());
                                    insert(src, decoded, budget)?;
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        } else if kw == b"beginbfrange" {
            while let Some(inner) = lex.next_token(0)? {
                match inner {
                    PdfTok::Keyword(end_kw) if end_kw == b"endbfrange" => break,
                    PdfTok::Val(PdfVal::Str(start_bytes)) => {
                        let Some(PdfTok::Val(PdfVal::Str(end_bytes))) = lex.next_token(0)? else {
                            break;
                        };
                        let Some(target_tok) = lex.next_token(0)? else {
                            break;
                        };
                        if start_bytes.is_empty()
                            || start_bytes.len() > 4
                            || start_bytes.len() != end_bytes.len()
                        {
                            continue;
                        }
                        let key_len = start_bytes.len();
                        let start_code = bytes_to_u32_be(&start_bytes);
                        let end_code = bytes_to_u32_be(&end_bytes);
                        if end_code < start_code {
                            continue;
                        }
                        let span = (end_code - start_code).min(65_535);
                        lengths_set.insert(key_len);

                        match target_tok {
                            PdfTok::Val(PdfVal::Str(dst_base)) => {
                                for delta in 0..=span {
                                    let key = u32_to_be_len(start_code + delta, key_len);
                                    budget.mapping(key_len, dst_base.len())?;
                                    let dst_shifted = increment_cmap_target(&dst_base, delta);
                                    insert(key, decode_cmap_utf16be(&dst_shifted), budget)?;
                                }
                            }
                            PdfTok::Val(PdfVal::Array(arr)) => {
                                for (offset, item) in arr.iter().enumerate() {
                                    let Ok(delta) = u32::try_from(offset) else {
                                        break;
                                    };
                                    if delta > span {
                                        break;
                                    }
                                    if let PdfVal::Str(dst_item) = item {
                                        let key = u32_to_be_len(start_code + delta, key_len);
                                        budget.mapping(key_len, dst_item.len())?;
                                        insert(key, decode_cmap_utf16be(dst_item), budget)?;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Try longest code length first for unambiguous greedy prefix matching.
    code_lengths.clear();
    for len in lengths_set.into_iter().rev() {
        code_lengths.push(len);
    }
    Ok(())
}

fn bytes_to_u32_be(bytes: &[u8]) -> u32 {
    let mut val = 0u32;
    for &b in bytes {
        val = (val << 8) | u32::from(b);
    }
    val
}

fn u32_to_be_len(val: u32, len: usize) -> Vec<u8> {
    let all = val.to_be_bytes();
    all[4 - len..].to_vec()
}

fn increment_cmap_target(base: &[u8], delta: u32) -> Vec<u8> {
    if base.is_empty() {
        return Vec::new();
    }
    let mut out = base.to_vec();
    if out.len() == 1 {
        out[0] = out[0].wrapping_add(delta as u8);
    } else if out.len() >= 2 {
        let n = out.len();
        let last_u16 = u16::from_be_bytes([out[n - 2], out[n - 1]]);
        let sum = u32::from(last_u16).wrapping_add(delta);
        if out.len() == 4 && sum > 0xffff {
            let full = bytes_to_u32_be(&out).wrapping_add(delta);
            out.copy_from_slice(&full.to_be_bytes());
        } else {
            let low = (sum as u16).to_be_bytes();
            out[n - 2] = low[0];
            out[n - 1] = low[1];
        }
    }
    out
}

fn decode_cmap_utf16be(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if bytes.len() == 1 {
        let ch = decode_win_ansi_byte(bytes[0]);
        return if ch == '\0' {
            String::new()
        } else {
            ch.to_string()
        };
    }
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for &[hi, lo] in bytes.as_chunks::<2>().0 {
        units.push(u16::from_be_bytes([hi, lo]));
    }
    let mut out = String::new();
    for item in char::decode_utf16(units) {
        let ch = item.unwrap_or('\u{fffd}');
        if ch != '\0' {
            out.push(ch);
        }
    }
    out
}

fn decode_win_ansi_byte(b: u8) -> char {
    match b {
        0x00..=0x7f => b as char,
        0x80 => '€',
        0x82 => '‚',
        0x83 => 'ƒ',
        0x84 => '„',
        0x85 => '…',
        0x86 => '†',
        0x87 => '‡',
        0x88 => 'ˆ',
        0x89 => '‰',
        0x8a => 'Š',
        0x8b => '‹',
        0x8c => 'Œ',
        0x8e => 'Ž',
        0x91 => '‘',
        0x92 => '’',
        0x93 => '“',
        0x94 => '”',
        0x95 => '•',
        0x96 => '–',
        0x97 => '—',
        0x98 => '˜',
        0x99 => '™',
        0x9a => 'š',
        0x9b => '›',
        0x9c => 'œ',
        0x9e => 'ž',
        0x9f => 'Ÿ',
        0xa0..=0xff => char::from(b),
        _ => '\0',
    }
}

fn decode_mac_roman_byte(b: u8) -> char {
    match b {
        0x00..=0x7f => b as char,
        0xa0 => '†',
        0xa1 => '°',
        0xa2 => '¢',
        0xa3 => '£',
        0xa4 => '§',
        0xa5 => '•',
        0xa6 => '¶',
        0xa7 => 'ß',
        0xa8 => '®',
        0xa9 => '©',
        0xb4 => '¥',
        0xca => ' ',
        0xd0 => '–',
        0xd1 => '—',
        0xd2 => '“',
        0xd3 => '”',
        0xd4 => '‘',
        0xd5 => '’',
        0xde => 'ﬁ',
        0xdf => 'ﬂ',
        other => decode_win_ansi_byte(other),
    }
}

fn decode_glyph_name(name: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(name).ok()?;
    if s.len() == 1 {
        return Some(s.to_owned());
    }
    if let Some(hex) = s.strip_prefix("uni")
        && hex.len() == 4
        && let Ok(code) = u32::from_str_radix(hex, 16)
        && let Some(ch) = char::from_u32(code)
    {
        return Some(ch.to_string());
    }
    let mapped = match s {
        "space" | "nbspace" => " ",
        "period" => ".",
        "comma" => ",",
        "colon" => ":",
        "semicolon" => ";",
        "hyphen" | "minus" => "-",
        "endash" => "–",
        "emdash" => "—",
        "parenleft" => "(",
        "parenright" => ")",
        "bracketleft" => "[",
        "bracketright" => "]",
        "slash" => "/",
        "quoteleft" => "‘",
        "quoteright" | "apostrophe" => "’",
        "quotedbl" => "\"",
        "quotedblleft" => "“",
        "quotedblright" => "”",
        "section" => "§",
        "sterling" => "£",
        "yen" => "¥",
        "dollar" => "$",
        "euro" => "€",
        "percent" => "%",
        "ampersand" => "&",
        "bullet" => "•",
        "fi" => "fi",
        "fl" => "fl",
        "ff" => "ff",
        "ffi" => "ffi",
        "ffl" => "ffl",
        "zero" => "0",
        "one" => "1",
        "two" => "2",
        "three" => "3",
        "four" => "4",
        "five" => "5",
        "six" => "6",
        "seven" => "7",
        "eight" => "8",
        "nine" => "9",
        _ => return None,
    };
    Some(mapped.to_owned())
}

#[derive(Clone)]
struct GraphicsState {
    ctm: [f64; 6],
    font_name: Option<Vec<u8>>,
    font_size: f64,
    leading: f64,
    char_space: f64,
    word_space: f64,
    horiz_scale: f64,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            font_name: None,
            font_size: 12.0,
            leading: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            horiz_scale: 100.0,
        }
    }
}

fn mat_mul(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
        a[4] * b[0] + a[5] * b[2] + b[4],
        a[4] * b[1] + a[5] * b[3] + b[5],
    ]
}

fn extract_pdf_lines(raw_bytes: &[u8], spatial: bool) -> Result<(String, Vec<DocLine>), CliError> {
    let mut budget = PdfBudget::default();
    let doc = PdfDocument::parse(raw_bytes, &mut budget)?;
    let catalog = doc
        .get_obj(doc.root_id)
        .and_then(PdfVal::as_dict)
        .ok_or_else(|| CliError::Validation("PDF Catalog object is not a dictionary".to_owned()))?;
    let pages_ref = dict_get(catalog, b"Pages").ok_or_else(|| {
        CliError::Validation("PDF Catalog dictionary is missing /Pages".to_owned())
    })?;

    let mut page_dicts: Vec<PdfPageEntry> = Vec::new();
    let mut visited = BTreeSet::new();
    collect_pdf_pages(&doc, pages_ref, None, &mut visited, &mut page_dicts, 0)?;
    if page_dicts.is_empty() {
        return Err(CliError::Validation(
            "PDF document contains zero pages".to_owned(),
        ));
    }

    let mut canonical = String::new();
    let mut all_lines = Vec::new();

    let mut pages = Vec::new();
    let mut output_budget = DEFAULT_MAX_DECOMPRESSED_BYTES;
    for (idx, (page_dict, inherited_res)) in page_dicts.iter().enumerate() {
        let page_num = u32::try_from(idx + 1)
            .map_err(|_| CliError::Validation("PDF page count overflow".to_owned()))?;
        let effective_res = resolve_merged_resources(&doc, page_dict, inherited_res.as_deref());
        let page_lines = extract_single_page_lines(
            &doc,
            page_dict,
            effective_res.as_deref(),
            &mut budget,
            spatial,
        )?;
        for line in &page_lines {
            output_budget = output_budget.checked_sub(line.text.len()).ok_or_else(|| {
                CliError::Validation("PDF extracted text exceeds byte limit".into())
            })?;
        }
        pages.push((page_num, page_lines));
    }
    if spatial {
        arrange_pages(&mut pages);
    }
    for (page_num, page_lines) in pages {
        if page_lines.is_empty() {
            continue;
        }
        if !canonical.is_empty() {
            canonical.push_str("\n\n");
        }
        for (
            l_idx,
            PositionedLine {
                text: line_text,
                paragraph: new_para,
                ..
            },
        ) in page_lines.into_iter().enumerate()
        {
            if l_idx > 0 {
                if new_para {
                    canonical.push_str("\n\n");
                } else {
                    canonical.push('\n');
                }
            }
            if line_text.len() > DEFAULT_MAX_DECOMPRESSED_BYTES.saturating_sub(canonical.len()) {
                return Err(CliError::Validation(
                    "PDF extracted text exceeds byte limit".to_owned(),
                ));
            }
            let byte_start = canonical.len();
            canonical.push_str(&line_text);
            let byte_end = canonical.len();
            all_lines.push(DocLine {
                text: line_text,
                byte_start,
                byte_end,
                page: Some(page_num),
                paragraph: None,
                starts_paragraph: l_idx == 0 || new_para,
            });
        }
    }

    if all_lines.is_empty() {
        return Err(CliError::Validation(
            "PDF contains no extractable text layer (scanned or image-only PDF); run OCR or supply a text-based PDF, DOCX, Markdown, text or --clauses JSON file"
                .to_owned(),
        ));
    }

    Ok((canonical, all_lines))
}

fn collect_pdf_pages(
    doc: &PdfDocument,
    node_val: &PdfVal,
    inherited_resources: Option<&[(Vec<u8>, PdfVal)]>,
    visited: &mut BTreeSet<u32>,
    out: &mut Vec<PdfPageEntry>,
    depth: usize,
) -> Result<(), CliError> {
    if depth > MAX_PAGE_TREE_DEPTH {
        return Err(CliError::Validation(
            "PDF page tree depth exceeded".to_owned(),
        ));
    }
    if let PdfVal::Ref(oid) = node_val
        && !visited.insert(*oid)
    {
        return Err(CliError::Validation(
            "cycle detected in PDF /Pages tree".to_owned(),
        ));
    }
    let Some(resolved) = doc.resolve(node_val).and_then(PdfVal::as_dict) else {
        return Ok(());
    };
    let node_res = resolve_merged_resources(doc, resolved, inherited_resources);
    let node_type = dict_get(resolved, b"Type").and_then(PdfVal::as_name);

    if let Some(kids) = dict_get(resolved, b"Kids")
        .and_then(|v| doc.resolve(v))
        .and_then(PdfVal::as_array)
        && node_type != Some(b"Page")
    {
        for kid in kids {
            let start = out.len();
            collect_pdf_pages(doc, kid, node_res.as_deref(), visited, out, depth + 1)?;
            for (page, _) in &mut out[start..] {
                for key in [b"MediaBox".as_slice(), b"CropBox", b"Rotate"] {
                    if dict_get(page, key).is_none()
                        && let Some(item) = dict_get(resolved, key)
                    {
                        page.push((key.to_vec(), item.clone()));
                    }
                }
            }
        }
        return Ok(());
    }

    if node_type == Some(b"Page") || dict_get(resolved, b"Contents").is_some() {
        out.push((resolved.to_vec(), node_res));
    }
    Ok(())
}

fn resolve_merged_resources(
    doc: &PdfDocument,
    dict: &[(Vec<u8>, PdfVal)],
    inherited: Option<&[(Vec<u8>, PdfVal)]>,
) -> Option<Vec<(Vec<u8>, PdfVal)>> {
    let own = dict_get(dict, b"Resources")
        .and_then(|v| doc.resolve(v))
        .and_then(PdfVal::as_dict);
    match (inherited, own) {
        (None, None) => None,
        (Some(inh), None) => Some(inh.to_vec()),
        (None, Some(o)) => Some(o.to_vec()),
        (Some(inh), Some(o)) => {
            let mut merged = inh.to_vec();
            for (k, v) in o {
                if let Some(existing) = merged.iter_mut().find(|(ek, _)| ek == k) {
                    // Merge nested `/Font` or `/XObject` dictionaries when both exist.
                    if (k == b"Font" || k == b"XObject")
                        && let (Some(inh_sub), Some(own_sub)) = (
                            doc.resolve(&existing.1).and_then(PdfVal::as_dict),
                            doc.resolve(v).and_then(PdfVal::as_dict),
                        )
                    {
                        let mut sub = inh_sub.to_vec();
                        for (sk, sv) in own_sub {
                            if let Some(es) = sub.iter_mut().find(|(esk, _)| esk == sk) {
                                es.1 = sv.clone();
                            } else {
                                sub.push((sk.clone(), sv.clone()));
                            }
                        }
                        existing.1 = PdfVal::Dict(sub);
                    } else {
                        existing.1 = v.clone();
                    }
                } else {
                    merged.push((k.clone(), v.clone()));
                }
            }
            Some(merged)
        }
    }
}

fn build_font_table(
    doc: &PdfDocument,
    resources: Option<&[(Vec<u8>, PdfVal)]>,
    budget: &mut PdfBudget,
) -> Result<BTreeMap<Vec<u8>, FontDecoder>, CliError> {
    let mut fonts = BTreeMap::new();
    let Some(res) = resources else {
        return Ok(fonts);
    };
    let Some(font_map) = dict_get(res, b"Font")
        .and_then(|v| doc.resolve(v))
        .and_then(PdfVal::as_dict)
    else {
        return Ok(fonts);
    };
    for (fname, fval) in font_map {
        if let Some(fdict) = doc.resolve(fval).and_then(PdfVal::as_dict) {
            let decoder = FontDecoder::from_font_dict(fdict, doc, budget)?;
            fonts.insert(fname.clone(), decoder);
        }
    }
    Ok(fonts)
}

#[derive(Clone, Copy)]
struct PageBox {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    rotation: i32,
}
impl PageBox {
    fn from_dict(doc: &PdfDocument, d: &[(Vec<u8>, PdfVal)]) -> Option<Self> {
        let bounds = |name: &[u8]| -> Option<[f64; 4]> {
            let [x, y, a, b] = doc.resolve(dict_get(d, name)?)?.as_array()? else {
                return None;
            };
            Some([x.as_f64()?, y.as_f64()?, a.as_f64()?, b.as_f64()?])
        };
        let media = bounds(b"MediaBox").or_else(|| bounds(b"CropBox"))?;
        let crop = bounds(b"CropBox").unwrap_or(media);
        let (x, y) = (media[0].max(crop[0]), media[1].max(crop[1]));
        let (w, h) = (media[2].min(crop[2]) - x, media[3].min(crop[3]) - y);
        let rotation = (dict_get(d, b"Rotate")
            .and_then(|v| doc.resolve(v))
            .and_then(PdfVal::as_f64)
            .unwrap_or_default() as i32)
            .rem_euclid(360);
        (w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite() && rotation % 90 == 0).then_some(
            Self {
                x,
                y,
                w,
                h,
                rotation,
            },
        )
    }
    fn point(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v) = (x - self.x, y - self.y);
        match self.rotation {
            90 => (v, self.w - u),
            180 => (self.w - u, self.h - v),
            270 => (self.h - v, u),
            _ => (u, v),
        }
    }
    fn size(&self) -> (f64, f64) {
        if self.rotation % 180 == 0 {
            (self.w, self.h)
        } else {
            (self.h, self.w)
        }
    }
}
struct PositionedLine {
    text: String,
    paragraph: bool,
    point: Option<(f64, f64)>,
}
fn margin(line: &PositionedLine) -> Option<(bool, String)> {
    let (x, y) = line.point?;
    if !(0.0..=1.0).contains(&x)
        || !(0.0..=1.0).contains(&y)
        || (0.075..=0.925).contains(&y)
        || line.text.len() > 256
    {
        return None;
    }
    let mut key = line
        .text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    // Do not collapse ordinary numbered contractual terms to a common header.
    if key.contains("page ")
        || key.contains("ページ")
        || key.starts_with("bates")
        || key.chars().all(|c| c.is_ascii_digit() || " -/".contains(c))
    {
        key = key
            .split(|c: char| c.is_ascii_digit())
            .filter(|v| !v.is_empty())
            .collect::<Vec<_>>()
            .join("#");
    }
    Some((y > 0.5, key))
}
fn arrange_pages(pages: &mut [(u32, Vec<PositionedLine>)]) {
    let mut margins = BTreeMap::<_, BTreeSet<u32>>::new();
    for (page, lines) in pages.iter() {
        for key in lines.iter().filter_map(margin) {
            margins.entry(key).or_default().insert(*page);
        }
    }
    for (_, lines) in pages {
        lines.retain(|l| margin(l).is_none_or(|k| margins[&k].len() < 3));
        let mut seen = [[0usize; 2]; 2];
        let mut ys = [(1.0f64, 0.0f64); 2];
        let clear = lines.iter().all(|l| {
            let Some((x, y)) = l.point else { return false };
            if !(0.0..=1.0).contains(&y) || !(0.0..=1.0).contains(&x) || (0.43..0.50).contains(&x) {
                return false;
            }
            let col = usize::from(x >= 0.5);
            let ja = l.text.chars().any(is_cjk_wide);
            seen[col][usize::from(ja)] += 1;
            ys[col].0 = ys[col].0.min(y);
            ys[col].1 = ys[col].1.max(y);
            true
        });
        if clear
            && ys[0].1 >= ys[1].0
            && ys[1].1 >= ys[0].0
            && (0..2).any(|i| {
                seen[0][i] >= 3
                    && seen[1][1 - i] >= 3
                    && seen[0][i] > 2 * seen[0][1 - i]
                    && seen[1][1 - i] > 2 * seen[1][i]
            })
        {
            lines.sort_by(|a, b| {
                let (x, y) = a.point.unwrap_or_default();
                let (u, v) = b.point.unwrap_or_default();
                (x >= 0.5)
                    .cmp(&(u >= 0.5))
                    .then_with(|| v.total_cmp(&y))
                    .then_with(|| x.total_cmp(&u))
            });
        }
    }
}

fn extract_single_page_lines(
    doc: &PdfDocument,
    page_dict: &[(Vec<u8>, PdfVal)],
    resources: Option<&[(Vec<u8>, PdfVal)]>,
    budget: &mut PdfBudget,
    spatial: bool,
) -> Result<Vec<PositionedLine>, CliError> {
    let Some(contents_val) = dict_get(page_dict, b"Contents").and_then(|v| doc.resolve(v)) else {
        return Ok(Vec::new());
    };

    let streams = match contents_val {
        PdfVal::Stream { .. } => std::slice::from_ref(contents_val),
        PdfVal::Array(streams) => streams.as_slice(),
        _ => return Ok(Vec::new()),
    };

    let fonts = build_font_table(doc, resources, budget)?;
    let mut collector = PageTextCollector {
        bounds: if spatial {
            PageBox::from_dict(doc, page_dict)
        } else {
            None
        },
        ..Default::default()
    };
    interpret_content_streams(doc, streams, resources, &fonts, budget, 0, &mut collector)?;
    Ok(collector.finish())
}

#[derive(Default)]
struct PageTextCollector {
    lines: Vec<PositionedLine>,
    start: Option<(f64, f64)>,
    bounds: Option<PageBox>,
    current_line: String,
    pending_para_break: bool,
    last_pos: Option<(f64, f64, f64)>, // (end_x, baseline_y, font_height)
}

impl PageTextCollector {
    fn break_line(&mut self, para_break: bool) {
        let trimmed = self.current_line.trim();
        if !trimmed.is_empty() {
            self.lines.push(PositionedLine {
                text: trimmed.to_owned(),
                paragraph: self.pending_para_break,
                point: self.start.take(),
            });
            self.pending_para_break = para_break;
        } else if para_break && !self.lines.is_empty() {
            self.pending_para_break = true;
        }
        self.current_line.clear();
    }

    fn place_text(&mut self, text: &str, x: f64, y: f64, font_height: f64) -> f64 {
        let (x, y) = self.bounds.map_or((x, y), |b| b.point(x, y));
        let eff_h = font_height.abs().max(8.0);
        if let Some((prev_end_x, prev_y, prev_h)) = self.last_pos {
            let ref_h = eff_h.max(prev_h).max(8.0);
            let dy = (y - prev_y).abs();
            if dy > 0.35 * ref_h {
                self.break_line(dy > 1.85 * ref_h);
            } else if self
                .bounds
                .is_some_and(|b| (x - prev_end_x).abs() > b.size().0 * 0.18)
            {
                self.break_line(false);
            } else {
                let dx = x - prev_end_x;
                if should_insert_space(&self.current_line, text, dx / ref_h) {
                    self.current_line.push(' ');
                }
            }
        }

        if self.current_line.trim().is_empty() {
            self.start = self.bounds.map(|b| (x / b.size().0, y / b.size().1));
        }
        let mut advance_em = 0.0f64;
        for ch in text.chars() {
            if ch == '\n' {
                self.break_line(false);
            } else if ch == '\r' || (ch.is_control() && ch != '\t') {
                // Skip control bytes.
            } else {
                self.current_line.push(ch);
                advance_em += if is_cjk_wide(ch) { 1.0 } else { 0.52 };
            }
        }
        let end_x = x + advance_em * eff_h;
        self.last_pos = Some((end_x, y, eff_h));
        advance_em * eff_h
    }

    fn adjust_kerning(&mut self, next_hint: Option<&str>, em_advance: f64, font_height: f64) {
        let eff_h = font_height.abs().max(8.0);
        if let Some((prev_end_x, prev_y, prev_h)) = self.last_pos {
            self.last_pos = Some((prev_end_x + em_advance * eff_h, prev_y, prev_h));
        }
        if let Some(next_s) = next_hint
            && should_insert_space(&self.current_line, next_s, em_advance)
        {
            self.current_line.push(' ');
        }
    }

    fn finish(mut self) -> Vec<PositionedLine> {
        self.break_line(false);
        self.lines
    }
}

fn is_cjk_wide(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{30ff}'
            | '\u{3400}'..='\u{9fff}'
            | '\u{f900}'..='\u{faff}'
            | '\u{ff01}'..='\u{ff60}'
            | '\u{20000}'..='\u{2fa1f}'
    )
}

fn should_insert_space(before: &str, after: &str, gap_em: f64) -> bool {
    let Some(prev_ch) = before.chars().next_back() else {
        return false;
    };
    let Some(next_ch) = after.chars().next() else {
        return false;
    };
    if prev_ch.is_whitespace() || next_ch.is_whitespace() {
        return false;
    }
    if is_cjk_wide(prev_ch) || is_cjk_wide(next_ch) {
        gap_em > 0.65
    } else {
        gap_em > 0.18
    }
}

fn interpret_content_streams(
    doc: &PdfDocument,
    streams: &[PdfVal],
    resources: Option<&[(Vec<u8>, PdfVal)]>,
    fonts: &BTreeMap<Vec<u8>, FontDecoder>,
    budget: &mut PdfBudget,
    form_depth: usize,
    collector: &mut PageTextCollector,
) -> Result<(), CliError> {
    let default_font = FontDecoder::default();
    let mut state = GraphicsState::default();
    let mut state_stack: Vec<GraphicsState> = Vec::new();
    let mut tm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut tlm = tm;
    enum TextObject {
        Outside,
        Open,
    }
    let mut text_object = TextObject::Outside;
    let mut operands: Vec<PdfVal> = Vec::new();

    // Page graphics, text objects and operands survive a stream boundary.
    // Tokens do not. Finish each lexer before decoding the next stream so
    // truncated literals fail and the page needs only one decoded buffer.
    let mut streams = streams.iter();
    let mut decoded;
    let mut lex = PdfLexer::new(&[], 0);
    loop {
        let Some(tok) = lex.next_token(0)? else {
            let Some(item) = streams.next() else { break };
            let Some(PdfVal::Stream { dict, raw_data }) = doc.resolve(item) else {
                continue;
            };
            decoded = decode_pdf_stream(dict, raw_data, &doc.objects, &mut budget.streams)?;
            lex = PdfLexer::new(&decoded, 0);
            continue;
        };
        match tok {
            PdfTok::Val(v) => {
                if operands.len() >= 128 {
                    operands.drain(..64);
                }
                operands.push(v);
            }
            PdfTok::ArrayEnd | PdfTok::DictEnd => {}
            PdfTok::Keyword(op) => {
                match op.as_slice() {
                    b"BI" => {
                        skip_inline_image(&mut lex);
                    }
                    b"q" => {
                        if state_stack.len() < 64 {
                            state_stack.push(state.clone());
                        }
                    }
                    b"Q" => {
                        if let Some(prev) = state_stack.pop() {
                            state = prev;
                        }
                    }
                    b"cm" => {
                        if let Some(m) = pop_matrix6(&operands) {
                            state.ctm = mat_mul(m, state.ctm);
                        }
                    }
                    b"BT" => {
                        if matches!(text_object, TextObject::Open) {
                            return Err(CliError::Validation("nested PDF BT".to_owned()));
                        }
                        text_object = TextObject::Open;
                        tm = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
                        tlm = tm;
                    }
                    b"ET" => {
                        if matches!(text_object, TextObject::Outside) {
                            return Err(CliError::Validation("unmatched PDF ET".to_owned()));
                        }
                        text_object = TextObject::Outside;
                    }
                    b"Tj" | b"TJ" | b"'" | b"\"" if matches!(text_object, TextObject::Outside) => {
                        return Err(CliError::Validation("PDF text outside BT/ET".to_owned()));
                    }
                    b"Tf" => {
                        if operands.len() >= 2 {
                            let size = operands[operands.len() - 1].as_f64().unwrap_or(12.0);
                            if let Some(fname) = operands[operands.len() - 2].as_name() {
                                state.font_name = Some(fname.to_vec());
                            }
                            state.font_size = size;
                        }
                    }
                    b"TL" => {
                        if let Some(tl) = operands.last().and_then(PdfVal::as_f64) {
                            state.leading = tl;
                        }
                    }
                    b"Tc" => {
                        if let Some(tc) = operands.last().and_then(PdfVal::as_f64) {
                            state.char_space = tc;
                        }
                    }
                    b"Tw" => {
                        if let Some(tw) = operands.last().and_then(PdfVal::as_f64) {
                            state.word_space = tw;
                        }
                    }
                    b"Tz" => {
                        if let Some(tz) = operands.last().and_then(PdfVal::as_f64) {
                            state.horiz_scale = tz;
                        }
                    }
                    b"Td" => {
                        if operands.len() >= 2 {
                            let tx = operands[operands.len() - 2].as_f64().unwrap_or(0.0);
                            let ty = operands[operands.len() - 1].as_f64().unwrap_or(0.0);
                            tlm = mat_mul([1.0, 0.0, 0.0, 1.0, tx, ty], tlm);
                            tm = tlm;
                        }
                    }
                    b"TD" => {
                        if operands.len() >= 2 {
                            let tx = operands[operands.len() - 2].as_f64().unwrap_or(0.0);
                            let ty = operands[operands.len() - 1].as_f64().unwrap_or(0.0);
                            state.leading = -ty;
                            tlm = mat_mul([1.0, 0.0, 0.0, 1.0, tx, ty], tlm);
                            tm = tlm;
                        }
                    }
                    b"Tm" => {
                        if let Some(m) = pop_matrix6(&operands) {
                            tlm = m;
                            tm = m;
                        }
                    }
                    b"T*" => {
                        let tl = if state.leading.abs() > 1e-6 {
                            state.leading
                        } else {
                            state.font_size.abs().max(10.0) * 1.2
                        };
                        tlm = mat_mul([1.0, 0.0, 0.0, 1.0, 0.0, -tl], tlm);
                        tm = tlm;
                        collector.break_line(false);
                    }
                    b"Tj" => {
                        if let Some(PdfVal::Str(raw_s)) = operands.last() {
                            let font = active_font(&state, fonts, &default_font);
                            let decoded = font.decode_bytes(raw_s, budget)?;
                            if !decoded.is_empty() {
                                let (x, y, h) =
                                    effective_text_coords(tm, state.ctm, state.font_size);
                                let adv = collector.place_text(&decoded, x, y, h);
                                if collector.bounds.is_some() {
                                    let delta = (adv / h.max(8.0) * state.font_size.abs()
                                        + decoded.chars().count() as f64 * state.char_space
                                        + decoded.matches(' ').count() as f64 * state.word_space)
                                        * state.horiz_scale
                                        / 100.0;
                                    tm = mat_mul([1.0, 0.0, 0.0, 1.0, delta, 0.0], tm);
                                } else {
                                    tm[4] += adv;
                                }
                            }
                        }
                    }
                    b"'" => {
                        let tl = if state.leading.abs() > 1e-6 {
                            state.leading
                        } else {
                            state.font_size.abs().max(10.0) * 1.2
                        };
                        tlm = mat_mul([1.0, 0.0, 0.0, 1.0, 0.0, -tl], tlm);
                        tm = tlm;
                        collector.break_line(false);
                        if let Some(PdfVal::Str(raw_s)) = operands.last() {
                            let font = active_font(&state, fonts, &default_font);
                            let decoded = font.decode_bytes(raw_s, budget)?;
                            if !decoded.is_empty() {
                                let (x, y, h) =
                                    effective_text_coords(tm, state.ctm, state.font_size);
                                let adv = collector.place_text(&decoded, x, y, h);
                                if collector.bounds.is_some() {
                                    let delta = (adv / h.max(8.0) * state.font_size.abs()
                                        + decoded.chars().count() as f64 * state.char_space
                                        + decoded.matches(' ').count() as f64 * state.word_space)
                                        * state.horiz_scale
                                        / 100.0;
                                    tm = mat_mul([1.0, 0.0, 0.0, 1.0, delta, 0.0], tm);
                                } else {
                                    tm[4] += adv;
                                }
                            }
                        }
                    }
                    b"\"" => {
                        if operands.len() >= 3 {
                            state.word_space = operands[operands.len() - 3]
                                .as_f64()
                                .unwrap_or(state.word_space);
                            state.char_space = operands[operands.len() - 2]
                                .as_f64()
                                .unwrap_or(state.char_space);
                        }
                        let tl = if state.leading.abs() > 1e-6 {
                            state.leading
                        } else {
                            state.font_size.abs().max(10.0) * 1.2
                        };
                        tlm = mat_mul([1.0, 0.0, 0.0, 1.0, 0.0, -tl], tlm);
                        tm = tlm;
                        collector.break_line(false);
                        if let Some(PdfVal::Str(raw_s)) = operands.last() {
                            let font = active_font(&state, fonts, &default_font);
                            let decoded = font.decode_bytes(raw_s, budget)?;
                            if !decoded.is_empty() {
                                let (x, y, h) =
                                    effective_text_coords(tm, state.ctm, state.font_size);
                                let adv = collector.place_text(&decoded, x, y, h);
                                if collector.bounds.is_some() {
                                    let delta = (adv / h.max(8.0) * state.font_size.abs()
                                        + decoded.chars().count() as f64 * state.char_space
                                        + decoded.matches(' ').count() as f64 * state.word_space)
                                        * state.horiz_scale
                                        / 100.0;
                                    tm = mat_mul([1.0, 0.0, 0.0, 1.0, delta, 0.0], tm);
                                } else {
                                    tm[4] += adv;
                                }
                            }
                        }
                    }
                    b"TJ" => {
                        if let Some(PdfVal::Array(items)) = operands.last() {
                            let font = active_font(&state, fonts, &default_font);
                            let (_, _, eff_h) =
                                effective_text_coords(tm, state.ctm, state.font_size);
                            let scale = state.horiz_scale / 100.0;
                            let mut pending_adj_em = 0.0f64;

                            for item in items {
                                match item {
                                    PdfVal::Str(raw_s) => {
                                        let decoded = font.decode_bytes(raw_s, budget)?;
                                        if pending_adj_em.abs() > 1e-6 {
                                            collector.adjust_kerning(
                                                Some(&decoded),
                                                pending_adj_em,
                                                eff_h,
                                            );
                                            pending_adj_em = 0.0;
                                        }
                                        if !decoded.is_empty() {
                                            let (x, y, h) = effective_text_coords(
                                                tm,
                                                state.ctm,
                                                state.font_size,
                                            );
                                            let adv = collector.place_text(&decoded, x, y, h);
                                            if collector.bounds.is_some() {
                                                let delta = (adv / h.max(8.0)
                                                    * state.font_size.abs()
                                                    + decoded.chars().count() as f64
                                                        * state.char_space
                                                    + decoded.matches(' ').count() as f64
                                                        * state.word_space)
                                                    * state.horiz_scale
                                                    / 100.0;
                                                tm = mat_mul([1.0, 0.0, 0.0, 1.0, delta, 0.0], tm);
                                            } else {
                                                tm[4] += adv;
                                            }
                                        }
                                    }
                                    other => {
                                        if let Some(num) = other.as_f64() {
                                            let em = (-num / 1000.0) * scale;
                                            pending_adj_em += em;
                                            let delta = em * state.font_size.abs().max(1.0);
                                            if collector.bounds.is_some() {
                                                tm = mat_mul([1.0, 0.0, 0.0, 1.0, delta, 0.0], tm)
                                            } else {
                                                tm[4] += delta;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    b"Do" => {
                        if form_depth < 4
                            && let Some(xobj_name) = operands.last().and_then(PdfVal::as_name)
                            && let Some(res) = resources
                            && let Some(xobjs) = dict_get(res, b"XObject")
                                .and_then(|v| doc.resolve(v))
                                .and_then(PdfVal::as_dict)
                            && let Some(form @ PdfVal::Stream { dict, .. }) =
                                dict_get(xobjs, xobj_name).and_then(|v| doc.resolve(v))
                            && dict_get(dict, b"Subtype").and_then(PdfVal::as_name) == Some(b"Form")
                        {
                            let form_res = resolve_merged_resources(doc, dict, Some(res));
                            let form_fonts = build_font_table(doc, form_res.as_deref(), budget)?;
                            let active_fonts = if form_fonts.is_empty() {
                                fonts
                            } else {
                                &form_fonts
                            };
                            interpret_content_streams(
                                doc,
                                std::slice::from_ref(form),
                                form_res.as_deref(),
                                active_fonts,
                                budget,
                                form_depth + 1,
                                collector,
                            )?;
                        }
                    }
                    _ => {}
                }
                operands.clear();
            }
        }
    }
    if matches!(text_object, TextObject::Open) {
        return Err(CliError::Validation("unclosed PDF BT".to_owned()));
    }
    Ok(())
}

fn active_font<'a>(
    state: &GraphicsState,
    fonts: &'a BTreeMap<Vec<u8>, FontDecoder>,
    fallback: &'a FontDecoder,
) -> &'a FontDecoder {
    state
        .font_name
        .as_ref()
        .and_then(|name| fonts.get(name))
        .unwrap_or(fallback)
}

fn pop_matrix6(operands: &[PdfVal]) -> Option<[f64; 6]> {
    if operands.len() < 6 {
        return None;
    }
    let base = operands.len() - 6;
    Some([
        operands[base].as_f64()?,
        operands[base + 1].as_f64()?,
        operands[base + 2].as_f64()?,
        operands[base + 3].as_f64()?,
        operands[base + 4].as_f64()?,
        operands[base + 5].as_f64()?,
    ])
}

fn effective_text_coords(tm: [f64; 6], ctm: [f64; 6], font_size: f64) -> (f64, f64, f64) {
    let m = mat_mul(tm, ctm);
    let scale_y = (m[2] * m[2] + m[3] * m[3]).sqrt();
    let eff_height = (font_size.abs() * scale_y).max(1.0);
    (m[4], m[5], eff_height)
}

fn skip_inline_image(lex: &mut PdfLexer<'_>) {
    while lex.pos + 2 < lex.buf.len() {
        if &lex.buf[lex.pos..lex.pos + 2] == b"EI"
            && lex.pos > 0
            && is_pdf_ws(lex.buf[lex.pos - 1])
            && lex
                .buf
                .get(lex.pos + 2)
                .is_none_or(|&b| is_pdf_ws(b) || is_pdf_delim(b))
        {
            lex.pos += 2;
            return;
        }
        lex.pos += 1;
    }
    lex.pos = lex.buf.len();
}

// ============================================================================
// 4. Deterministic Clause Segmentation & Provenance
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadingTier {
    /// Explicit `第N条`, `Article/Clause/Section N`, or Markdown `#`/`##`/`###`.
    NamedOrMarkdown,
    /// Top-level `1. Title` or `1) Title` (never `1.1` or `(1)`).
    TopNumbered,
}

#[derive(Clone, Debug)]
struct ParsedHeading {
    tier: HeadingTier,
    explicit_num: Option<u32>,
    raw_heading: String,
    subtitle: Option<String>,
    inline_body: Option<String>,
    markdown_level: Option<u8>,
}

fn segment_lines_into_clauses(
    format: DocumentFormat,
    source_sha256: &str,
    canonical_text: &str,
    lines: &[DocLine],
) -> Result<Vec<ClauseInput>, CliError> {
    if lines.is_empty() {
        return Err(CliError::Validation(
            "document contains no extractable text".to_owned(),
        ));
    }

    let parsed_headings: Vec<Option<ParsedHeading>> =
        lines.iter().map(|l| detect_heading(&l.text)).collect();

    let tier1_indices: Vec<usize> = parsed_headings
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            h.as_ref()
                .filter(|ph| ph.tier == HeadingTier::NamedOrMarkdown)
                .map(|_| i)
        })
        .collect();
    let tier2_indices: Vec<usize> = parsed_headings
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            h.as_ref()
                .filter(|ph| ph.tier == HeadingTier::TopNumbered)
                .map(|_| i)
        })
        .collect();

    // If the only Tier 1 heading is a single leading `# Title` document banner and Tier 2
    // numbered clauses (`1. ...`, `2. ...`) exist below it, use Tier 2 for the clauses.
    let single_doc_banner_with_numbered = tier1_indices.len() == 1
        && tier1_indices[0] == 0
        && parsed_headings[0]
            .as_ref()
            .is_some_and(|ph| ph.markdown_level == Some(1) && ph.explicit_num.is_none())
        && !tier2_indices.is_empty();

    let mut active_heading_indices: Vec<usize> = if single_doc_banner_with_numbered {
        tier2_indices
    } else if !tier1_indices.is_empty() {
        tier1_indices
    } else {
        tier2_indices
    };

    // If the document begins with a single unnumbered H1 `# Document Title` banner followed by
    // H2/H3 or explicitly numbered clauses (`## 1. Scope`, `## Scope`, `第1条`, `Article 1`),
    // treat line 0 as the document header rather than Clause 1.
    if active_heading_indices.len() >= 2
        && active_heading_indices[0] == 0
        && parsed_headings[0]
            .as_ref()
            .is_some_and(|ph| ph.markdown_level == Some(1) && ph.explicit_num.is_none())
        && active_heading_indices[1..].iter().all(|&idx| {
            parsed_headings[idx]
                .as_ref()
                .is_some_and(|ph| ph.markdown_level != Some(1) || ph.explicit_num.is_some())
        })
    {
        active_heading_indices.remove(0);
    }

    if active_heading_indices.is_empty() {
        return segment_unheaded_lines(format, source_sha256, canonical_text, lines);
    }

    struct RawSection {
        heading: Option<ParsedHeading>,
        first_line_idx: usize,
        last_line_idx: usize,
        body_text: String,
    }

    let mut sections: Vec<RawSection> = Vec::new();
    let first_h_idx = active_heading_indices[0];

    // Collect leading lines before the first active heading (excluding bare title banners).
    let mut preamble_lines: Vec<usize> = Vec::new();
    for (idx, line) in lines.iter().enumerate().take(first_h_idx) {
        // Skip a single leading document title banner (e.g. `# Master Services Agreement` or `業務委託契約書`).
        if idx == 0 && is_bare_document_title_line(&line.text) {
            continue;
        }
        preamble_lines.push(idx);
    }

    for (pos_in_h, &h_line_idx) in active_heading_indices.iter().enumerate() {
        let next_h_idx = active_heading_indices
            .get(pos_in_h + 1)
            .copied()
            .unwrap_or(lines.len());
        let Some(mut ph) = parsed_headings[h_line_idx].clone() else {
            continue;
        };

        let mut body_start_idx = h_line_idx + 1;

        // Check next-short-line subtitle (e.g. `第1条` on line 1, `（目的）` on line 2, body on line 3+).
        if ph.subtitle.is_none()
            && ph.inline_body.is_none()
            && body_start_idx < next_h_idx
            && next_h_idx - body_start_idx >= 2
            && let Some(next_title) = extract_next_short_line_title(&lines[body_start_idx].text)
        {
            ph.subtitle = Some(next_title);
            body_start_idx += 1;
        }

        let mut body_parts: Vec<String> = Vec::new();
        if let Some(inline) = ph.inline_body.take() {
            let trimmed = inline.trim();
            if !trimmed.is_empty() {
                body_parts.push(trimmed.to_owned());
            }
        }
        if body_start_idx < next_h_idx {
            body_parts.push(join_doc_lines(&lines[body_start_idx..next_h_idx]));
        } else if body_parts.is_empty() {
            // Single-line heading without body lines below: check if `subtitle` was actually inline prose!
            if let Some(sub) = ph.subtitle.take()
                && sub.chars().count() >= 8
            {
                body_parts.push(sub);
            }
        }

        let joined_body = body_parts.join("\n").trim().to_owned();
        if joined_body.is_empty() {
            // Bare section/part banner (e.g. `# Master Services Agreement` before `## Article 1`); skip.
            continue;
        }

        sections.push(RawSection {
            heading: Some(ph),
            first_line_idx: h_line_idx,
            last_line_idx: (next_h_idx - 1).max(h_line_idx),
            body_text: joined_body,
        });
    }

    if sections.is_empty() {
        return segment_unheaded_lines(format, source_sha256, canonical_text, lines);
    }

    // Attach or preserve leading preamble text cleanly:
    // - If sections start with explicit number `1` (`第1条`, `Article 1`, `1.`), prepend preamble prose
    //   to Clause 1 so explicit article numbers `1..=N` never shift unexpectedly!
    // - Otherwise, emit Preamble as Clause 1.
    if !preamble_lines.is_empty() {
        let p_first = preamble_lines[0];
        let p_last = preamble_lines[preamble_lines.len() - 1];
        let p_text = join_doc_lines(&lines[p_first..=p_last]);
        if !p_text.trim().is_empty() {
            let first_is_explicit_one =
                sections[0].heading.as_ref().and_then(|h| h.explicit_num) == Some(1);
            if first_is_explicit_one {
                sections[0].body_text = format!("{}\n\n{}", p_text.trim(), sections[0].body_text);
                sections[0].first_line_idx = p_first;
            } else {
                let p_title = if contains_japanese(&p_text) {
                    "前文".to_owned()
                } else {
                    "Preamble".to_owned()
                };
                sections.insert(
                    0,
                    RawSection {
                        heading: Some(ParsedHeading {
                            tier: HeadingTier::NamedOrMarkdown,
                            explicit_num: None,
                            raw_heading: p_title.clone(),
                            subtitle: Some(p_title),
                            inline_body: None,
                            markdown_level: None,
                        }),
                        first_line_idx: p_first,
                        last_line_idx: p_last,
                        body_text: p_text,
                    },
                );
            }
        }
    }

    let mut clauses = Vec::with_capacity(sections.len());
    for (idx, sec) in sections.into_iter().enumerate() {
        let seq_num = u32::try_from(idx + 1)
            .map_err(|_| CliError::Validation("clause count overflow".to_owned()))?;
        let id = seq_num.to_string();

        let title = match sec.heading {
            None => default_clause_title(seq_num, &sec.body_text),
            Some(ph) => format_section_title(&ph, seq_num),
        };

        let provenance = build_provenance_for_range(
            format,
            source_sha256,
            canonical_text,
            &lines[sec.first_line_idx..=sec.last_line_idx],
        )?;

        clause_evidence(&id, &title, &sec.body_text, false).map_err(|err| {
            CliError::Validation(format!(
                "segmented clause {id} failed evidence validation: {err}"
            ))
        })?;

        let text_sha256 = sha256_hex(sec.body_text.as_bytes());
        clauses.push(ClauseInput {
            id,
            title,
            text: sec.body_text,
            text_sha256,
            provenance: Some(provenance),
        });
    }

    Ok(clauses)
}

fn segment_unheaded_lines(
    format: DocumentFormat,
    source_sha256: &str,
    canonical_text: &str,
    lines: &[DocLine],
) -> Result<Vec<ClauseInput>, CliError> {
    // Group contiguous lines by paragraph break (`starts_paragraph`).
    let mut groups: Vec<&[DocLine]> = Vec::new();
    let mut start = 0usize;
    for i in 1..lines.len() {
        if lines[i].starts_paragraph {
            groups.push(&lines[start..i]);
            start = i;
        }
    }
    groups.push(&lines[start..]);

    let mut clauses = Vec::with_capacity(groups.len());
    for (idx, group) in groups.into_iter().enumerate() {
        let seq_num = u32::try_from(idx + 1)
            .map_err(|_| CliError::Validation("clause count overflow".to_owned()))?;
        let id = seq_num.to_string();
        let text = join_doc_lines(group);
        let title = default_clause_title(seq_num, &text);
        let provenance = build_provenance_for_range(format, source_sha256, canonical_text, group)?;
        clause_evidence(&id, &title, &text, false).map_err(|err| {
            CliError::Validation(format!(
                "segmented clause {id} failed evidence validation: {err}"
            ))
        })?;
        let text_sha256 = sha256_hex(text.as_bytes());
        clauses.push(ClauseInput {
            id,
            title,
            text,
            text_sha256,
            provenance: Some(provenance),
        });
    }
    Ok(clauses)
}

fn join_doc_lines(slice: &[DocLine]) -> String {
    let mut out = String::new();
    for (idx, line) in slice.iter().enumerate() {
        if idx > 0 {
            if line.starts_paragraph {
                out.push_str("\n\n");
            } else {
                out.push('\n');
            }
        }
        out.push_str(&line.text);
    }
    out
}

fn build_provenance_for_range(
    format: DocumentFormat,
    source_sha256: &str,
    canonical_text: &str,
    slice: &[DocLine],
) -> Result<ClauseProvenance, CliError> {
    let first = slice
        .first()
        .ok_or_else(|| CliError::Validation("empty provenance line range".to_owned()))?;
    let last = slice.last().unwrap_or(first);
    let byte_start = first.byte_start;
    let byte_end = last.byte_end;
    if byte_start >= byte_end || canonical_text.get(byte_start..byte_end).is_none() {
        return Err(CliError::Validation(
            "clause provenance byte offsets fell outside canonical UTF-8 boundaries".to_owned(),
        ));
    }

    let page_start = slice.iter().filter_map(|l| l.page).min();
    let page_end = slice.iter().filter_map(|l| l.page).max();
    let paragraph_start = slice.iter().filter_map(|l| l.paragraph).min();
    let paragraph_end = slice.iter().filter_map(|l| l.paragraph).max();

    Ok(ClauseProvenance {
        source_format: format.as_str().to_owned(),
        source_sha256: source_sha256.to_owned(),
        byte_start,
        byte_end,
        page_start,
        page_end,
        paragraph_start,
        paragraph_end,
    })
}

fn default_clause_title(seq_num: u32, body: &str) -> String {
    if contains_japanese(body) {
        format!("第{seq_num}項")
    } else {
        format!("Paragraph {seq_num}")
    }
}

fn format_section_title(ph: &ParsedHeading, seq_num: u32) -> String {
    if let Some(exp) = ph.explicit_num {
        if exp == seq_num {
            return ph
                .subtitle
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| ph.raw_heading.clone());
        }
        // Explicit article number differs from sequential ID: preserve original heading in title!
        if let Some(sub) = ph.subtitle.as_ref().filter(|s| !s.trim().is_empty()) {
            if ph.raw_heading.contains(sub) {
                return ph.raw_heading.clone();
            }
            if contains_japanese(&ph.raw_heading) {
                return format!("{}（{sub}）", ph.raw_heading);
            }
            return format!("{} — {sub}", ph.raw_heading);
        }
        return ph.raw_heading.clone();
    }
    ph.subtitle
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| ph.raw_heading.clone())
}

fn is_bare_document_title_line(line: &str) -> bool {
    let stripped = strip_markdown_hashes(line)
        .map_or(line, |(_, inner)| inner)
        .trim();
    let char_count = stripped.chars().count();
    char_count > 0
        && char_count <= 60
        && !stripped.ends_with('。')
        && !stripped.ends_with('.')
        && detect_japanese_article_heading(stripped, None).is_none()
        && detect_english_keyword_heading(stripped, None).is_none()
        && detect_top_numbered_heading(stripped).is_none()
}

fn extract_next_short_line_title(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || detect_heading(trimmed).is_some() {
        return None;
    }
    // Do not consume numbered or parenthesised sub-items like `(1)`, `（1）`, `(a)`.
    if trimmed.starts_with('(') || trimmed.starts_with('（') {
        for (open, close) in [('(', ')'), ('（', '）'), ('【', '】'), ('〔', '〕')] {
            if let Some(inner) = trimmed
                .strip_prefix(open)
                .and_then(|s| s.strip_suffix(close))
            {
                let inner_t = inner.trim();
                if !inner_t.is_empty()
                    && inner_t.chars().count() <= 40
                    && !inner_t
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '０'..='９'))
                {
                    return Some(inner_t.to_owned());
                }
            }
        }
        return None;
    }
    if trimmed.chars().count() <= 36
        && !trimmed.ends_with('。')
        && !trimmed.ends_with('.')
        && !trimmed.ends_with(':')
    {
        return Some(trimmed.to_owned());
    }
    None
}

fn strip_markdown_hashes(line: &str) -> Option<(u8, &str)> {
    let trimmed = line.trim();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=3).contains(&hashes) {
        return None;
    }
    let after = &trimmed[hashes..];
    if !after.starts_with([' ', '\t']) {
        return None;
    }
    let inner = after.trim().trim_end_matches('#').trim();
    if inner.is_empty() {
        return None;
    }
    Some((hashes as u8, inner))
}

fn detect_heading(line: &str) -> Option<ParsedHeading> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some((md_lvl, inner)) = strip_markdown_hashes(trimmed) {
        if let Some(mut ja) = detect_japanese_article_heading(inner, Some(md_lvl)) {
            ja.tier = HeadingTier::NamedOrMarkdown;
            return Some(ja);
        }
        if let Some(mut en) = detect_english_keyword_heading(inner, Some(md_lvl)) {
            en.tier = HeadingTier::NamedOrMarkdown;
            return Some(en);
        }
        if let Some(mut num) = detect_top_numbered_heading(inner) {
            num.tier = HeadingTier::NamedOrMarkdown;
            num.markdown_level = Some(md_lvl);
            return Some(num);
        }
        return Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num: None,
            raw_heading: inner.to_owned(),
            subtitle: Some(inner.to_owned()),
            inline_body: None,
            markdown_level: Some(md_lvl),
        });
    }

    if let Some(ja) = detect_japanese_article_heading(trimmed, None) {
        return Some(ja);
    }
    if let Some(en) = detect_english_keyword_heading(trimmed, None) {
        return Some(en);
    }
    detect_top_numbered_heading(trimmed)
}

fn detect_japanese_article_heading(
    text: &str,
    markdown_level: Option<u8>,
) -> Option<ParsedHeading> {
    let after_dai = text.strip_prefix('第')?.trim_start();
    let mut num_chars = String::new();
    let mut consumed = 0usize;
    for ch in after_dai.chars() {
        if is_japanese_heading_numeral(ch) {
            num_chars.push(ch);
            consumed += ch.len_utf8();
        } else {
            break;
        }
    }
    if num_chars.is_empty() {
        return None;
    }
    let parsed_num = parse_japanese_numeral(&num_chars)?;
    let after_num = after_dai[consumed..].trim_start();
    let after_jo = after_num.strip_prefix('条')?;

    // Handle optional branch article suffix (`の2`, `の二`), keeping `explicit_num = None` so the
    // full branch label (`第10条の2`) is preserved in `title`.
    let (explicit_num, raw_heading, rest) = if let Some(after_no) = after_jo.strip_prefix('の') {
        let mut branch = String::new();
        let mut b_len = 0usize;
        for ch in after_no.chars() {
            if is_japanese_heading_numeral(ch) {
                branch.push(ch);
                b_len += ch.len_utf8();
            } else {
                break;
            }
        }
        if !branch.is_empty() {
            (
                None,
                format!("第{num_chars}条の{branch}"),
                after_no[b_len..].trim_start(),
            )
        } else {
            // `第1条の定め...` is an inline cross-reference sentence, NOT a heading!
            return None;
        }
    } else {
        // Reject cross-references at start of a sentence (`第1条に定める...`, `第1条は...`, `第1条及び...`).
        if let Some(first_after) = after_jo.chars().next()
            && matches!(
                first_after,
                'に' | 'の'
                    | 'は'
                    | 'が'
                    | 'を'
                    | 'と'
                    | 'で'
                    | 'よ'
                    | '及'
                    | '並'
                    | '又'
                    | 'ま'
                    | 'か'
                    | '、'
            )
        {
            return None;
        }
        (
            Some(parsed_num),
            format!("第{parsed_num}条"),
            after_jo.trim_start(),
        )
    };

    if rest.is_empty() {
        return Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num,
            raw_heading,
            subtitle: None,
            inline_body: None,
            markdown_level,
        });
    }

    // Bracketed title: `（目的）`, `(目的)`, `【目的】`, `〔目的〕`, optionally followed by inline body!
    for (open, close) in [('（', '）'), ('(', ')'), ('【', '】'), ('〔', '〕')] {
        if let Some(after_open) = rest.strip_prefix(open)
            && let Some(close_pos) = after_open.find(close)
        {
            let sub = after_open[..close_pos].trim();
            let tail = after_open[close_pos + close.len_utf8()..].trim();
            let subtitle = if sub.is_empty() {
                None
            } else {
                Some(sub.to_owned())
            };
            let inline_body = if tail.is_empty() {
                None
            } else {
                Some(tail.to_owned())
            };
            return Some(ParsedHeading {
                tier: HeadingTier::NamedOrMarkdown,
                explicit_num,
                raw_heading,
                subtitle,
                inline_body,
                markdown_level,
            });
        }
    }

    // Unbracketed remainder after separator (`:`, `：`, `—`, `-`, whitespace)
    let cleaned_rest = rest
        .trim_start_matches([':', '：', '-', '–', '—', '・', ' ', '\t', '\u{3000}'])
        .trim();
    if cleaned_rest.is_empty() {
        return Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num,
            raw_heading,
            subtitle: None,
            inline_body: None,
            markdown_level,
        });
    }

    // Distinguish short inline subtitle (`第1条 目的`) from full inline body sentence (`第1条 本契約は...定める。`).
    if cleaned_rest.chars().count() <= 32 && !cleaned_rest.contains('。') {
        Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num,
            raw_heading,
            subtitle: Some(cleaned_rest.to_owned()),
            inline_body: None,
            markdown_level,
        })
    } else {
        Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num,
            raw_heading,
            subtitle: None,
            inline_body: Some(cleaned_rest.to_owned()),
            markdown_level,
        })
    }
}

fn is_japanese_heading_numeral(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(ch, '０'..='９')
        || matches!(
            ch,
            '一' | '二'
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
                | '〇'
                | '零'
        )
}

/// Plain digits (including 四一五) are positional. With place markers,
/// require descending powers so malformed input cannot lose a digit.
pub fn parse_japanese_numeral(input: &str) -> Option<u32> {
    let digit = |c: char| match c {
        '０'..='９' => Some(c as u32 - '０' as u32),
        '零' => Some(0),
        _ => c.to_digit(10).or_else(|| {
            "〇一二三四五六七八九"
                .chars()
                .position(|d| d == c)
                .map(|i| i as u32)
        }),
    };
    if !input.contains(['千', '百', '十']) {
        return input
            .chars()
            .try_fold(0u32, |n, c| n.checked_mul(10)?.checked_add(digit(c)?))
            .filter(|n| *n > 0);
    }
    let mut value = 0;
    let mut previous = 10000;
    let mut pending = None;
    for c in input.chars() {
        let unit = match c {
            '千' => 1000,
            '百' => 100,
            '十' => 10,
            _ => {
                if pending.is_some() {
                    return None;
                }
                pending = Some(digit(c).filter(|d| *d > 0)?);
                continue;
            }
        };
        if unit >= previous {
            return None;
        }
        value += pending.take().unwrap_or(1) * unit;
        previous = unit;
    }
    Some(value + pending.unwrap_or(0))
}

fn parse_roman_numeral(token: &str) -> Option<u32> {
    if token.is_empty() || token.len() > 12 {
        return None;
    }
    let upper = token.to_ascii_uppercase();
    let vals: Vec<u32> = upper
        .bytes()
        .map(|b| match b {
            b'I' => Some(1),
            b'V' => Some(5),
            b'X' => Some(10),
            b'L' => Some(50),
            b'C' => Some(100),
            _ => None,
        })
        .collect::<Option<Vec<u32>>>()?;
    let mut total = 0u32;
    for i in 0..vals.len() {
        if i + 1 < vals.len() && vals[i] < vals[i + 1] {
            if vals[i + 1] > vals[i] * 10 {
                return None;
            }
            total = total.checked_sub(vals[i]).or(Some(0))?;
            // Actually handle subtraction by accumulating `vals[i+1] - vals[i]` directly:
        }
        // Recompute cleanly in one pass below.
        let _ = total;
    }
    let mut sum = 0i32;
    for i in 0..vals.len() {
        let cur = vals[i] as i32;
        let next = vals.get(i + 1).copied().unwrap_or(0) as i32;
        if cur < next {
            sum -= cur;
        } else {
            sum += cur;
        }
    }
    u32::try_from(sum).ok().filter(|&n| (1..=200).contains(&n))
}

fn detect_english_keyword_heading(text: &str, markdown_level: Option<u8>) -> Option<ParsedHeading> {
    let mut split_ws = text.splitn(2, char::is_whitespace);
    let first_word = split_ws.next()?;
    let canon_kw = if first_word.eq_ignore_ascii_case("article") {
        "Article"
    } else if first_word.eq_ignore_ascii_case("clause") {
        "Clause"
    } else if first_word.eq_ignore_ascii_case("section") {
        "Section"
    } else {
        return None;
    };

    let after_kw = split_ws.next()?.trim_start();
    if after_kw.is_empty() {
        return None;
    }

    // Read number token up to whitespace or punctuation (`.`, `:`, `-`, `–`, `—`, `)`).
    let num_end = after_kw
        .find(|c: char| c.is_whitespace() || matches!(c, '.' | ':' | '-' | '–' | '—' | ')' | '('))
        .unwrap_or(after_kw.len());
    if num_end == 0 {
        return None;
    }
    let num_tok = &after_kw[..num_end];
    // Do not split sub-sections like `Section 1.1`!
    if after_kw[num_end..].starts_with('.')
        && after_kw[num_end + 1..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        return None;
    }

    let parsed_num = num_tok.parse::<u32>().ok().filter(|&n| n > 0).or_else(|| {
        // Only accept uppercase Roman numerals (`Article I`, `ARTICLE IV`) so words aren't misread.
        if num_tok.bytes().all(|b| b.is_ascii_uppercase()) {
            parse_roman_numeral(num_tok)
        } else {
            None
        }
    })?;

    let raw_heading = format!("{canon_kw} {num_tok}");
    let after_num = &after_kw[num_end..];
    if after_num.trim().is_empty() {
        return Some(ParsedHeading {
            tier: HeadingTier::NamedOrMarkdown,
            explicit_num: Some(parsed_num),
            raw_heading,
            subtitle: None,
            inline_body: None,
            markdown_level,
        });
    }

    let has_punct_sep = after_num
        .trim_start()
        .starts_with(['.', ':', '-', '–', '—', '(']);
    let rest = after_num
        .trim_start()
        .trim_start_matches(['.', ':', '-', '–', '—', ' '])
        .trim();

    if !has_punct_sep && markdown_level.is_none() {
        // Guard against prose cross-references at the start of a wrapped line (`Section 1 of this Agreement...`).
        let first_after_word = rest.split_whitespace().next().unwrap_or("");
        if matches!(
            first_after_word.to_ascii_lowercase().as_str(),
            "of" | "in"
                | "to"
                | "for"
                | "shall"
                | "will"
                | "may"
                | "must"
                | "applies"
                | "governs"
                | "sets"
                | "above"
                | "below"
                | "hereof"
                | "and"
                | "or"
        ) || rest.ends_with('.')
        {
            return None;
        }
    }

    let (subtitle, inline_body) = split_heading_rest(rest);
    Some(ParsedHeading {
        tier: HeadingTier::NamedOrMarkdown,
        explicit_num: Some(parsed_num),
        raw_heading,
        subtitle,
        inline_body,
        markdown_level,
    })
}

fn detect_top_numbered_heading(text: &str) -> Option<ParsedHeading> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == 0 || i > 4 || i >= bytes.len() {
        return None;
    }
    let delim = bytes[i];
    if !matches!(delim, b'.' | b')') {
        return None;
    }
    // Reject `1.1` / `1.2.3` nested sub-clauses!
    let after_delim = &text[i + 1..];
    if !after_delim.starts_with(char::is_whitespace) {
        return None;
    }
    let num = text[..i].parse::<u32>().ok().filter(|&n| n > 0)?;
    let rest = after_delim.trim();
    if rest.is_empty() {
        return None;
    }
    let (subtitle, inline_body) = split_heading_rest(rest);
    Some(ParsedHeading {
        tier: HeadingTier::TopNumbered,
        explicit_num: Some(num),
        raw_heading: format!("Clause {num}"),
        subtitle,
        inline_body,
        markdown_level: None,
    })
}

fn split_heading_rest(rest: &str) -> (Option<String>, Option<String>) {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    if let Some(inner) = trimmed
        .strip_prefix('(')
        .and_then(|s| s.find(')').map(|p| (s, p)))
    {
        let (s, pos) = inner;
        let sub = s[..pos].trim();
        let tail = s[pos + 1..].trim();
        if !sub.is_empty() {
            return (
                Some(sub.to_owned()),
                if tail.is_empty() {
                    None
                } else {
                    Some(tail.to_owned())
                },
            );
        }
    }

    // Check inline title + body pattern (`Scope: The Supplier shall...` or `Scope — The Supplier shall...` or `Scope. The Supplier shall...`).
    for sep in [": ", " — ", " – ", " - ", ". "] {
        if let Some((left, right)) = trimmed.split_once(sep) {
            let l = left.trim();
            let r = right.trim();
            if !l.is_empty()
                && l.chars().count() <= 56
                && !r.is_empty()
                && (sep != " - " || r.chars().count() > 24)
            {
                return (Some(l.to_owned()), Some(r.to_owned()));
            }
        }
    }

    if trimmed.chars().count() <= 72 && !trimmed.ends_with('.') && !trimmed.ends_with('。') {
        (Some(trimmed.to_owned()), None)
    } else {
        (None, Some(trimmed.to_owned()))
    }
}

fn req_str(obj: &Json, key: &str) -> Result<String, CliError> {
    obj.find(key)
        .ok()
        .flatten()
        .and_then(json_str)
        .map(str::to_owned)
        .ok_or_else(|| CliError::Validation(format!("missing string field '{key}'")))
}

fn req_usize(obj: &Json, key: &str) -> Result<usize, CliError> {
    let n = obj
        .find(key)
        .ok()
        .flatten()
        .and_then(|v| v.unsigned_integer().ok())
        .ok_or_else(|| CliError::Validation(format!("missing integer field '{key}'")))?;
    usize::try_from(n)
        .map_err(|_| CliError::Validation(format!("integer field '{key}' overflows usize")))
}

fn opt_u32(obj: &Json, key: &str) -> Result<Option<u32>, CliError> {
    match obj.find(key).ok().flatten() {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let n = v.unsigned_integer().map_err(|_| {
                CliError::Validation(format!("field '{key}' must be an unsigned integer"))
            })?;
            let val = u32::try_from(n)
                .map_err(|_| CliError::Validation(format!("field '{key}' overflows u32")))?;
            Ok(Some(val))
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::review::deflate::{compress_zlib_fixed, deflate_raw_fixed};

    use super::*;

    fn build_docx_zip(xml: &str, use_deflate: bool, use_bit3_descriptor: bool) -> Vec<u8> {
        let name = b"word/document.xml";
        let raw = xml.as_bytes();
        let crc = crc32_ieee(raw);
        let payload = if use_deflate {
            deflate_raw_fixed(raw)
        } else {
            raw.to_vec()
        };
        let method: u16 = if use_deflate { 8 } else { 0 };
        let flags: u16 = if use_bit3_descriptor { 0x0008 } else { 0x0000 };

        let mut zip = Vec::new();
        // Local File Header (with zeroed sizes/CRC when bit-3 data descriptor is active)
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
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        }
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&4u16.to_le_bytes()); // local extra field (differs from CD extra!)
        zip.extend_from_slice(name);
        zip.extend_from_slice(&[0xaa, 0xbb, 0x00, 0x00]);
        zip.extend_from_slice(&payload);
        if use_bit3_descriptor {
            zip.extend_from_slice(&[0x50, 0x4b, 0x07, 0x08]);
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        }

        let cd_offset = zip.len() as u32;
        // Central Directory Header
        zip.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&flags.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset 0
        zip.extend_from_slice(name);
        let cd_size = (zip.len() as u32) - cd_offset;

        // End of Central Directory
        zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn parses_japanese_numerals_through_ninety_nine_and_beyond() {
        assert_eq!(parse_japanese_numeral("1"), Some(1));
        assert_eq!(parse_japanese_numeral("１２"), Some(12));
        assert_eq!(parse_japanese_numeral("一"), Some(1));
        assert_eq!(parse_japanese_numeral("十"), Some(10));
        assert_eq!(parse_japanese_numeral("十一"), Some(11));
        assert_eq!(parse_japanese_numeral("二十"), Some(20));
        assert_eq!(parse_japanese_numeral("三十五"), Some(35));
        assert_eq!(parse_japanese_numeral("九十九"), Some(99));
        assert_eq!(parse_japanese_numeral("百二十三"), Some(123));
    }

    #[test]
    fn segments_markdown_and_text_without_splitting_nested_subclauses() {
        let md = "\u{feff}# Master Services Agreement\r\n\r\n\
This Agreement is made between Customer and Supplier.\r\n\r\n\
## 1. Scope of Services\r\n\
1.1 The Supplier shall provide cloud hosting.\r\n\
(1) Availability target is 99.9%.\r\n\r\n\
## 2. Fees and Invoicing\r\n\
2.1 Customer pays within 30 days.\r\n";

        let ingested = ingest_document_bytes(DocumentFormat::Markdown, md.as_bytes()).unwrap();
        assert_eq!(ingested.clauses.len(), 2);
        assert_eq!(ingested.clauses[0].id, "1");
        assert_eq!(ingested.clauses[0].title, "Scope of Services");
        assert!(ingested.clauses[0].text.contains("This Agreement is made"));
        assert!(ingested.clauses[0].text.contains("1.1 The Supplier"));
        assert!(ingested.clauses[0].text.contains("(1) Availability"));
        assert_eq!(ingested.clauses[1].id, "2");
        assert_eq!(ingested.clauses[1].title, "Fees and Invoicing");

        for clause in &ingested.clauses {
            let prov = clause.provenance.as_ref().unwrap();
            assert_eq!(prov.source_format, "markdown");
            assert!(prov.paragraph_start.is_some());
            assert!(prov.page_start.is_none());
            assert!(
                ingested
                    .canonical_text
                    .get(prov.byte_start..prov.byte_end)
                    .is_some()
            );
        }

        // Plain text with top-level `1. Title` / `2. Title` and nested `1.1` + `(1)`
        let txt = "1. Definitions\n1.1 Confidential Information means data.\n(1) Includes source code.\n\n2. Term\nThe term is twelve months.\n";
        let txt_doc = ingest_document_bytes(DocumentFormat::Text, txt.as_bytes()).unwrap();
        assert_eq!(txt_doc.clauses.len(), 2);
        assert_eq!(txt_doc.clauses[0].id, "1");
        assert_eq!(txt_doc.clauses[0].title, "Definitions");
        assert!(txt_doc.clauses[0].text.contains("1.1 Confidential"));
        assert_eq!(txt_doc.clauses[1].id, "2");
        assert_eq!(txt_doc.clauses[1].title, "Term");
    }

    #[test]
    fn ingests_deflated_docx_with_bit3_descriptors_entities_and_excludes_deleted_text() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>第一条（目的）</w:t></w:r></w:p>
    <w:p>
      <w:r><w:t>甲及び乙は&amp;クラウド業務の委託条件を定める。</w:t></w:r>
      <w:del><w:r><w:delText>旧契約の削除済み文言は除外する。</w:delText></w:r></w:del>
      <w:r><w:instrText> MERGEFIELD IgnoredCode </w:instrText></w:r>
    </w:p>
    <w:p><w:r><w:t>第２条</w:t></w:r></w:p>
    <w:p><w:r><w:t>（検査及び受入）</w:t></w:r></w:p>
    <w:p><w:r><w:t>検査期間は&#x35;暦日とし、&lt;書面&gt;で通知する。</w:t></w:r></w:p>
  </w:body>
</w:document>"#;

        let docx_bytes = build_docx_zip(xml, true, true);
        let doc = ingest_document_bytes(DocumentFormat::Docx, &docx_bytes).unwrap();
        assert_eq!(doc.clauses.len(), 2);
        assert_eq!(doc.clauses[0].id, "1");
        assert_eq!(doc.clauses[0].title, "目的");
        assert_eq!(
            doc.clauses[0].text,
            "甲及び乙は&クラウド業務の委託条件を定める。"
        );
        assert!(!doc.clauses[0].text.contains("削除済み"));
        assert!(!doc.clauses[0].text.contains("MERGEFIELD"));

        assert_eq!(doc.clauses[1].id, "2");
        assert_eq!(doc.clauses[1].title, "検査及び受入");
        assert_eq!(
            doc.clauses[1].text,
            "検査期間は5暦日とし、<書面>で通知する。"
        );
        let p2 = doc.clauses[1].provenance.as_ref().unwrap();
        assert_eq!(p2.source_sha256, sha256_hex(&docx_bytes));
        assert_eq!(p2.paragraph_start, Some(3));
        assert_eq!(p2.paragraph_end, Some(5));
        assert!(doc.canonical_text[p2.byte_start..p2.byte_end].contains(&doc.clauses[1].text));
    }

    #[test]
    fn ingests_multipage_flate_tounicode_pdf_with_objstm_and_rejects_encrypted_or_empty_pdf() {
        // Font /F1: Latin Type1 WinAnsi
        // Font /F2: Japanese CIDFont with 2-byte ToUnicode CMap (`bfchar` + `bfrange` + surrogate pair)
        // Put Page 1 & Page 2 dictionaries inside an `/ObjStm` compressed object stream!
        let cmap_stream = b"/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
6 beginbfchar
<0001> <7B2C>
<0002> <6761>
<0003> <FF08>
<0004> <76EE>
<0005> <7684>
<0006> <FF09>
endbfchar
2 beginbfrange
<0010> <0011> <0031>
<0020> <0023> [<691C> <67FB> <3002> <D842DFB7>]
endbfrange
endcmap";
        let cmap_z = compress_zlib_fixed(cmap_stream);

        // Page 1 content stream: `第1条（目的）` in /F2 + English body in /F1
        let p1_content = b"BT
/F2 12 Tf
1 0 0 1 72 720 Tm
<0001001000020003000400050006> Tj
/F1 11 Tf
0 -18 Td
[(The) -250 (Supplier) -250 (performs) -250 (hosting) -250 (services.)] TJ
ET";
        let p1_z = compress_zlib_fixed(p1_content);

        // Page 2 content stream (using PNG Up Predictor=12!): `第2条` + Japanese/English body
        let p2_raw =
            b"BT\n/F2 12 Tf\n72 720 Td\n<000100110002> Tj\n0 -18 Td\n<0020002100230022> Tj\nET\n";
        // Wrap p2_raw with PNG filter 0 (None) per 15-byte row (`Columns = 15`)
        let cols = 15usize;
        let mut png_rows = Vec::new();
        for chunk in p2_raw.chunks(cols) {
            png_rows.push(0u8); // PNG None filter byte
            png_rows.extend_from_slice(chunk);
            if chunk.len() < cols {
                png_rows.resize(png_rows.len() + (cols - chunk.len()), b' ');
            }
        }
        let p2_z = compress_zlib_fixed(&png_rows);

        // Build `/ObjStm` containing objects 3 (Page 1) and 4 (Page 2), inheriting `/Resources` from `/Pages` (obj 2)!
        let obj3_str = "<< /Type /Page /Parent 2 0 R /Contents 7 0 R >>";
        let obj4_str = "<< /Type /Page /Parent 2 0 R /Contents 8 0 R >>";
        let header_str = format!("3 0 4 {} ", obj3_str.len() + 1);
        let objstm_plain = format!("{header_str}{obj3_str}\n{obj4_str}");
        let objstm_z = compress_zlib_fixed(objstm_plain.as_bytes());

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.6\n");
        pdf.extend_from_slice(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n");
        pdf.extend_from_slice(
            b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >> endobj\n",
        );
        pdf.extend_from_slice(
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n",
        );
        pdf.extend_from_slice(
            b"6 0 obj << /Type /Font /Subtype /Type0 /BaseFont /KozMinPro /Encoding /Identity-H /ToUnicode 9 0 R >> endobj\n",
        );
        pdf.extend_from_slice(
            format!(
                "7 0 obj << /Filter /FlateDecode /Length {} >>\nstream\n",
                p1_z.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&p1_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        pdf.extend_from_slice(
            format!(
                "8 0 obj << /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns {cols} >> /Length {} >>\nstream\n",
                p2_z.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&p2_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        pdf.extend_from_slice(
            format!(
                "9 0 obj << /Filter /FlateDecode /Length {} >>\nstream\n",
                cmap_z.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&cmap_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        pdf.extend_from_slice(
            format!(
                "10 0 obj << /Type /ObjStm /N 2 /First {} /Filter /FlateDecode /Length {} >>\nstream\n",
                header_str.len(),
                objstm_z.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&objstm_z);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(b"trailer << /Root 1 0 R >>\n%%EOF\n");

        let ingested = ingest_document_bytes(DocumentFormat::Pdf, &pdf).unwrap();
        assert_eq!(ingested.clauses.len(), 2);
        assert_eq!(ingested.clauses[0].id, "1");
        assert_eq!(ingested.clauses[0].title, "目的");
        assert_eq!(
            ingested.clauses[0].text,
            "The Supplier performs hosting services."
        );
        assert_eq!(
            ingested.clauses[0].provenance.as_ref().unwrap().page_start,
            Some(1)
        );

        assert_eq!(ingested.clauses[1].id, "2");
        assert_eq!(ingested.clauses[1].title, "第2条");
        assert_eq!(ingested.clauses[1].text, "検査𠮷。");
        assert_eq!(
            ingested.clauses[1].provenance.as_ref().unwrap().page_start,
            Some(2)
        );

        // Encrypted PDF must be refused clearly.
        let enc_pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj\ntrailer << /Root 1 0 R /Encrypt 99 0 R >>\n%%EOF\n";
        let enc_err = ingest_document_bytes(DocumentFormat::Pdf, enc_pdf)
            .unwrap_err()
            .to_string();
        assert!(enc_err.contains("encrypted PDF"), "err={enc_err}");

        // Scanned / zero-text PDF must be refused clearly.
        let empty_pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n";
        let empty_err = ingest_document_bytes(DocumentFormat::Pdf, empty_pdf)
            .unwrap_err()
            .to_string();
        assert!(empty_err.contains("no extractable text"), "err={empty_err}");
    }

    #[test]
    fn raw_digest_and_normalised_offsets_are_distinct() {
        let bytes = b"  Terms. \r\n\r\n  Notice is due.\r\n";
        let doc = ingest_document_bytes(DocumentFormat::Text, bytes).unwrap();
        let clause = &doc.clauses[1];
        let source = clause.provenance.as_ref().unwrap();
        assert_eq!(source.source_sha256, sha256_hex(bytes));
        assert_eq!(clause.id, "2");
        assert_eq!(source.paragraph_start, Some(2));
        assert_eq!(
            &doc.canonical_text[source.byte_start..source.byte_end],
            "Notice is due."
        );
        assert_ne!(
            &bytes[source.byte_start..source.byte_end],
            b"Notice is due."
        );
    }

    #[test]
    fn pdf_tokens_advance_and_unmatched_delimiters_fail() {
        for first in 0..=u8::MAX {
            let input = [first];
            let mut lex = PdfLexer::new(&input, 0);
            if let Ok(Some(_)) = lex.next_token(0) {
                assert!(lex.pos > 0, "lexer stalled at byte {first}");
            }
        }

        for (content, reason) in [
            ("BT (Delivery is due.) Tj ET )", "unexpected PDF delimiter"),
            ("BT BT (nested) Tj ET ET", "nested PDF BT"),
            ("ET BT (extra) Tj ET", "unmatched PDF ET"),
            ("BT (open) Tj", "unclosed PDF BT"),
            ("(Delivery is due.) Tj", "outside BT/ET"),
            ("BT ET [(Delivery)] TJ", "outside BT/ET"),
        ] {
            let pdf = format!(
                "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Contents 4 0 R >> endobj\n4 0 obj << /Length {} >>\nstream\n{content}\nendstream\nendobj\ntrailer << /Root 1 0 R >>\n%%EOF\n",
                content.len()
            );
            let err = ingest_document_bytes(DocumentFormat::Pdf, pdf.as_bytes()).unwrap_err();
            assert!(err.to_string().contains(reason), "{err}");
        }
    }

    #[test]
    fn page_streams_share_operands_and_text_state_but_never_partial_tokens() {
        fn page(parts: &[&str]) -> Result<String, CliError> {
            let mut pdf = String::from(
                "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R /Contents [",
            );
            for i in 0..parts.len() {
                pdf.push_str(&format!("{} 0 R ", i + 4));
            }
            pdf.push_str("] >> endobj\n");
            for (i, part) in parts.iter().enumerate() {
                pdf.push_str(&format!(
                    "{} 0 obj << /Length {} >>\nstream\n{part}\nendstream\nendobj\n",
                    i + 4,
                    part.len()
                ));
            }
            pdf.push_str("trailer << /Root 1 0 R >>\n%%EOF\n");
            ingest_document_bytes(DocumentFormat::Pdf, pdf.as_bytes()).map(|doc| doc.canonical_text)
        }
        assert_eq!(page(&["BT (Hello)", "", "Tj", "ET"]).unwrap(), "Hello");
        assert_eq!(
            page(&["BT (One) Tj ET", "BT (Two) Tj ET"]).unwrap(),
            "OneTwo"
        );
        for (a, b, reason) in [
            ("BT (Hello", "World) Tj ET", "unterminated PDF literal"),
            ("BT (One) Tj", "BT (Two) Tj ET ET", "nested PDF BT"),
            ("BT (One)", "Tj", "unclosed PDF BT"),
            ("BT (One) Tj ET", "ET", "unmatched PDF ET"),
            ("BT (One) Tj ET", "(Two) Tj", "outside BT/ET"),
        ] {
            let error = page(&[a, b]).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    fn classic_xref_requires_two_representable_integer_tokens() {
        for value in [
            "-9223372036854775809",
            "9223372036854775808",
            "3.5",
            "invalid",
        ] {
            for pair in [format!("{value} 1"), format!("0 {value}")] {
                let data = format!("xref\n0 1\n0000000000 65535 f \n{pair}\ntrailer\n<<>>");
                let err = parse_xref_chain(data.as_bytes(), 0, &mut BTreeMap::new(), &mut None)
                    .unwrap_err();
                assert!(
                    err.to_string().contains("invalid PDF xref subsection"),
                    "{pair}: {err}"
                );
            }
        }
    }

    #[test]
    fn predictor_requires_whole_bounded_rows() {
        let mut params = vec![
            (b"Predictor".to_vec(), PdfVal::Int(12)),
            (b"Columns".to_vec(), PdfVal::Int(2)),
        ];
        assert_eq!(apply_pdf_predictor(&[0, 1, 2], &params).unwrap(), [1, 2]);
        assert_eq!(
            apply_pdf_predictor(&[0, 1, 2, 1, 2, 3, 2, 1, 1, 3, 1, 1, 4, 2, 1], &params).unwrap(),
            [1, 2, 2, 5, 3, 6, 2, 5, 4, 6]
        );
        for partial in [&[][..], &[0, 1], &[0, 1, 2, 0]] {
            assert!(apply_pdf_predictor(partial, &params).is_err());
        }
        params[0].1 = PdfVal::Int(2);
        assert!(apply_pdf_predictor(&[0], &params).is_err());
        params[1].1 = PdfVal::Int(i64::MAX);
        assert!(apply_pdf_predictor(&[0, 1], &params).is_err());
    }

    #[test]
    fn cmap_and_output_budgets_accumulate_across_fonts_and_strings() {
        let mut budget = PdfBudget {
            mappings: 2,
            text: 2,
            ..PdfBudget::default()
        };
        let mut font = FontDecoder::default();
        let range = b"1 beginbfrange <01> <02> <0041> endbfrange";
        parse_tounicode_cmap(range, &mut font.cmap, &mut font.code_lengths, &mut budget).unwrap();
        assert!(
            parse_tounicode_cmap(
                b"1 beginbfchar <03> <0043> endbfchar",
                &mut BTreeMap::new(),
                &mut Vec::new(),
                &mut budget
            )
            .is_err()
        );
        assert_eq!(font.decode_bytes(&[1, 2], &mut budget).unwrap(), "AB");
        assert!(font.decode_bytes(&[1], &mut budget).is_err());
        let mut budget = PdfBudget {
            expanded: 7,
            ..PdfBudget::default()
        };
        assert!(
            parse_tounicode_cmap(range, &mut BTreeMap::new(), &mut Vec::new(), &mut budget)
                .is_err()
        );
    }

    #[test]
    fn xref_intervals_and_acyclic_page_depth_are_bounded() {
        for (first, count) in [(i64::MAX, 2), (i64::from(u32::MAX), 2), (-1, 1), (0, -1)] {
            let xref = format!("xref\n{first} {count}\n");
            assert!(parse_xref_chain(xref.as_bytes(), 0, &mut BTreeMap::new(), &mut None).is_err());
        }
        let mut doc = PdfDocument {
            objects: BTreeMap::new(),
            root_id: 1,
        };
        for id in 1..=MAX_PAGE_TREE_DEPTH as u32 + 1 {
            doc.objects.insert(
                id,
                PdfVal::Dict(vec![(
                    b"Kids".to_vec(),
                    PdfVal::Array(vec![PdfVal::Ref(id + 1)]),
                )]),
            );
        }
        assert!(
            collect_pdf_pages(
                &doc,
                &PdfVal::Ref(1),
                None,
                &mut BTreeSet::new(),
                &mut Vec::new(),
                0
            )
            .is_err()
        );
    }

    #[test]
    fn docx_checks_other_members_even_when_the_document_is_listed_first() {
        let name = b"word/document.xml";
        let mut aux = build_docx_zip("other", false, false);
        let split = aux.len() - 22 - 46 - name.len();
        aux[30] = b'x';
        aux[split + 46] = b'x';
        let doc = build_docx_zip("terms", true, true);
        let cd = doc.len() - 22 - 46 - name.len();
        let mut zip = aux[..split].to_vec();
        zip.extend_from_slice(&doc[..cd]);
        let start = zip.len();
        zip.extend_from_slice(&doc[cd..doc.len() - 22]);
        zip[start + 42..start + 46].copy_from_slice(&(split as u32).to_le_bytes());
        let other = zip.len();
        zip.extend_from_slice(&aux[split..aux.len() - 22]);
        let end = zip.len();
        zip.extend_from_slice(&doc[doc.len() - 22..]);
        zip[end + 8..end + 12].copy_from_slice(&[2, 0, 2, 0]);
        zip[end + 12..end + 16].copy_from_slice(&((end - start) as u32).to_le_bytes());
        zip[end + 16..end + 20].copy_from_slice(&(start as u32).to_le_bytes());
        assert_eq!(extract_zip_entry(&zip, name).unwrap(), b"terms");
        for idx in [6, 8, 14, 30] {
            let mut bad = zip.clone();
            bad[idx] ^= 1;
            assert!(extract_zip_entry(&bad, name).is_err());
        }
        // Include the next header's first byte in an otherwise coherent member.
        let crc = crc32_ieee(&zip[split - 5..=split]);
        for pos in [14, other + 16] {
            zip[pos..pos + 4].copy_from_slice(&crc.to_le_bytes());
            zip[pos + 4..pos + 12].copy_from_slice(&[6, 0, 0, 0, 6, 0, 0, 0]);
        }
        assert!(
            extract_zip_entry(&zip, name)
                .unwrap_err()
                .to_string()
                .contains("overlapping")
        );
    }

    #[test]
    fn docx_requires_consistent_headers_descriptor_and_unique_document() {
        let zip = build_docx_zip("terms", true, true);
        let name = b"word/document.xml";
        let end = zip.len() - 22;
        let cd = read_u32_le(&zip, end + 16).unwrap() as usize;
        for idx in [6, 8, 14, 18, 22, 30, cd - 1, cd - 12] {
            let mut bad = zip.clone();
            bad[idx] ^= 1;
            assert!(extract_zip_entry(&bad, name).is_err(), "offset {idx}");
        }
        let mut unsigned = zip.clone();
        unsigned.drain(cd - 16..cd - 12);
        unsigned[end + 12..end + 16].copy_from_slice(&((cd - 4) as u32).to_le_bytes());
        assert_eq!(extract_zip_entry(&unsigned, name).unwrap(), b"terms");

        let mut duplicate = zip[..end].to_vec();
        duplicate.extend_from_slice(&zip[cd..end]);
        let offset = duplicate.len();
        duplicate.extend_from_slice(&zip[end..]);
        duplicate[offset + 8..offset + 12].copy_from_slice(&[2, 0, 2, 0]);
        duplicate[offset + 12..offset + 16].copy_from_slice(&((offset - cd) as u32).to_le_bytes());
        assert!(
            extract_zip_entry(&duplicate, name)
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn page_space_handles_offset_crop_and_quarter_turns() {
        for (rotation, expected) in [
            (0, (20., 30.)),
            (90, (30., 80.)),
            (180, (80., 170.)),
            (270, (170., 20.)),
        ] {
            let b = PageBox {
                x: 10.,
                y: 40.,
                w: 100.,
                h: 200.,
                rotation,
            };
            assert_eq!(b.point(30., 70.), expected);
            assert_eq!(
                b.size(),
                if rotation % 180 == 0 {
                    (100., 200.)
                } else {
                    (200., 100.)
                }
            );
        }
    }

    fn at(text: &str, x: f64, y: f64) -> PositionedLine {
        PositionedLine {
            text: text.into(),
            paragraph: false,
            point: Some((x, y)),
        }
    }

    #[test]
    fn strip_distinct_page_margins_and_sort_only_consistent_bilingual_columns() {
        let mut pages: Vec<_> = (1..=3)
            .map(|n| {
                (
                    n,
                    vec![
                        at(&format!("Execution Copy — Page {n} of 3"), 0.1, 0.98),
                        at("い", 0.55, 0.6),
                        at("B", 0.1, 0.6),
                        at("あ", 0.55, 0.7),
                        at("A", 0.1, 0.7),
                        at("C", 0.1, 0.5),
                        at("う", 0.55, 0.5),
                        at(&format!("Bates {n:05}"), 0.1, 0.02),
                    ],
                )
            })
            .collect();
        arrange_pages(&mut pages);
        for (_, lines) in &pages {
            assert_eq!(
                lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(),
                ["A", "B", "C", "あ", "い", "う"]
            );
        }
        let mut short = vec![
            (1, vec![at("Keep", 0.1, 0.99), at("Keep", 0.1, 0.99)]),
            (2, vec![at("Keep", 0.1, 0.99)]),
        ];
        arrange_pages(&mut short);
        assert_eq!(short[0].1.len(), 2);
    }
}
