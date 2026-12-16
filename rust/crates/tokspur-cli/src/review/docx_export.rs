//! Pure safe Rust OOXML `.docx` margin-comment and tracked-change exporter (`--export-docx`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use tokspur_json::{Json, Kind};

use crate::error::CliError;
use crate::layout::{
    RuntimeLayout, at_or_below_directory, ensure_no_symlink_components,
    validate_clean_absolute_path,
};
use crate::review::deflate::{DEFAULT_MAX_DECOMPRESSED_BYTES, deflate_raw_fixed, inflate_raw};
use crate::review::ingest::{DocumentFormat, crc32_ieee, ingest_document_bytes};
use crate::review::ledger::{
    ReviewLanguage, clause_evidence, contains_japanese, json_str, parse_positive_clause_number,
    sha256_hex,
};
use crate::review::session::{ClauseInput, write_private_atomic};
use crate::state::{read_bounded, read_json_file};

/// Maximum raw `.docx` archive size accepted for export (64 MiB).
const MAX_DOCX_FILE_BYTES: usize = 64 * 1024 * 1024;

/// Maximum aggregate decompressed bytes across all entries of a `.docx` archive (256 MiB).
const MAX_TOTAL_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

const WORD_MAIN_NS: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const CONTENT_TYPES_NS: &str = "http://schemas.openxmlformats.org/package/2006/content-types";
const PACKAGE_RELS_NS: &str = "http://schemas.openxmlformats.org/package/2006/relationships";
const COMMENTS_CONTENT_TYPE: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml";
const COMMENTS_REL_TYPE: &str =
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments";
const DOCUMENT_CONTENT_TYPE: &str =
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml";
const TOKSPUR_AUTHOR: &str = "tokspur";
const TOKSPUR_INITIALS: &str = "TS";
const TOKSPUR_DATE_UTC: &str = "2026-12-15T00:00:00Z";

/// Inputs for exporting an annotated review `.docx` from a review session directory.
#[derive(Clone, Copy)]
pub struct DocxExportOptions<'a> {
    pub source_docx: &'a Path,
    pub session_dir: &'a Path,
    pub output_docx: &'a Path,
    pub track_changes: bool,
}

impl fmt::Debug for DocxExportOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DocxExportOptions")
            .field("source_docx", &"[redacted]")
            .field("session_dir", &"[redacted]")
            .field("output_docx", &"[redacted]")
            .field("track_changes", &self.track_changes)
            .finish()
    }
}

/// Validated PKZIP member inside a `.docx` package.
#[derive(Clone)]
struct ZipMember {
    name: String,
    flags: u16,
    method: u16,
    mod_time: u16,
    mod_date: u16,
    crc32: u32,
    compressed: Vec<u8>,
    decompressed: Vec<u8>,
}

#[derive(Clone)]
struct CitationEntry {
    id: String,
    source_id: String,
    label: String,
    quote: String,
}

#[derive(Clone)]
struct PrioritySummaryRow {
    rank: u64,
    id: String,
    severity: String,
    category: String,
    verification_status: Option<String>,
    issue: String,
    replacement: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FindingKind {
    Schema2,
    Schema1,
    StockNote,
}

#[derive(Clone)]
struct ExportFinding {
    clause_id: String,
    id: String,
    kind: FindingKind,
    priority_rank: Option<u64>,
    severity: Option<String>,
    category: Option<String>,
    posture: Option<String>,
    verification_status: Option<String>,
    verification_reason: Option<String>,
    issue: String,
    replacement: String,
    primary_quote: Option<String>,
    citations: Vec<CitationEntry>,
}

struct ParsedReviewNotes {
    language: ReviewLanguage,
    is_schema2: bool,
    priorities: Vec<PrioritySummaryRow>,
    findings: Vec<ExportFinding>,
}

/// Export an annotated `.docx` containing anchored margin comments, optional tracked-change
/// replacements, and a Top 3 priority summary table from `session_dir` and `source_docx`.
pub fn export_reviewed_docx(opts: &DocxExportOptions<'_>) -> Result<(), CliError> {
    let source_abs = resolve_clean_path(opts.source_docx, "source DOCX file")?;
    let session_abs = resolve_clean_path(opts.session_dir, "review session directory")?;
    let output_abs = resolve_clean_path(opts.output_docx, "output DOCX file")?;

    ensure_no_symlink_components(&source_abs, "source DOCX file")?;
    ensure_no_symlink_components(&session_abs, "review session directory")?;
    ensure_no_symlink_components(&output_abs, "output DOCX file")?;
    reject_staged_package_destination(&output_abs, "output DOCX file")?;

    if !has_docx_extension(&source_abs) {
        return Err(CliError::Validation(
            "source document for --export-docx must have a .docx extension".to_owned(),
        ));
    }
    if !has_docx_extension(&output_abs) {
        return Err(CliError::Validation(
            "output path for --export-docx must have a .docx extension".to_owned(),
        ));
    }
    if source_abs == output_abs {
        return Err(CliError::Validation(
            "output DOCX path must differ from source DOCX path so source contracts are never overwritten in place"
                .to_owned(),
        ));
    }

    let source_meta = fs::symlink_metadata(&source_abs).map_err(|source| CliError::Io {
        context: "cannot inspect source DOCX file".to_owned(),
        source,
    })?;
    if source_meta.file_type().is_symlink() || !source_meta.file_type().is_file() {
        return Err(CliError::Validation(
            "source DOCX path must be a regular file".to_owned(),
        ));
    }
    if source_meta.len() > MAX_DOCX_FILE_BYTES as u64 {
        return Err(CliError::Validation(format!(
            "source DOCX file exceeds maximum supported size of {} MiB",
            MAX_DOCX_FILE_BYTES / (1024 * 1024)
        )));
    }

    if let Ok(out_meta) = fs::symlink_metadata(&output_abs) {
        if out_meta.file_type().is_symlink() || !out_meta.file_type().is_file() {
            return Err(CliError::Validation(
                "output DOCX destination must not be a symlink or directory".to_owned(),
            ));
        }
        if (out_meta.dev(), out_meta.ino()) == (source_meta.dev(), source_meta.ino()) {
            return Err(CliError::Validation(
                "output DOCX path resolves to the same underlying file as source DOCX".to_owned(),
            ));
        }
    }

    let session_meta = fs::symlink_metadata(&session_abs).map_err(|source| CliError::Io {
        context: "cannot inspect review session directory".to_owned(),
        source,
    })?;
    if session_meta.file_type().is_symlink() || !session_meta.file_type().is_dir() {
        return Err(CliError::Validation(
            "review session path must be a directory and not a symlink".to_owned(),
        ));
    }

    let raw_docx = read_bounded(&source_abs, MAX_DOCX_FILE_BYTES)?;
    let source_sha256 = sha256_hex(&raw_docx);
    let members = parse_and_validate_docx_zip(&raw_docx)?;

    let ingested = ingest_document_bytes(DocumentFormat::Docx, &raw_docx)?;

    // Validate session.json provenance if present.
    let session_json_path = session_abs.join("session.json");
    let session_doc = if fs::symlink_metadata(&session_json_path).is_ok() {
        ensure_no_symlink_components(&session_json_path, "review session.json")?;
        let meta = fs::symlink_metadata(&session_json_path).map_err(|source| CliError::Io {
            context: "cannot inspect session.json".to_owned(),
            source,
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(CliError::Validation(
                "session.json must be a regular file".to_owned(),
            ));
        }
        let doc = read_json_file(&session_json_path)?;
        verify_session_source_sha256(&doc, &source_sha256)?;
        Some(doc)
    } else {
        None
    };

    let notes_json_path = session_abs.join("notes.json");
    ensure_no_symlink_components(&notes_json_path, "review notes.json")?;
    let notes_meta = fs::symlink_metadata(&notes_json_path).map_err(|source| CliError::Io {
        context: "cannot inspect notes.json in session directory".to_owned(),
        source,
    })?;
    if notes_meta.file_type().is_symlink() || !notes_meta.file_type().is_file() {
        return Err(CliError::Validation(
            "notes.json not found or not a regular file in session directory".to_owned(),
        ));
    }
    let notes_doc = read_json_file(&notes_json_path)?;

    let clauses_meta = merge_clause_metadata(session_doc.as_ref(), &ingested.clauses)?;
    let parsed_notes = parse_notes_document(&notes_doc, session_doc.as_ref(), &clauses_meta)?;

    let doc_member = members
        .iter()
        .find(|m| m.name == "word/document.xml")
        .ok_or_else(|| {
            CliError::Validation(
                "invalid DOCX file: word/document.xml not found in ZIP Central Directory"
                    .to_owned(),
            )
        })?;
    let document_xml = std::str::from_utf8(&doc_member.decompressed).map_err(|_| {
        CliError::Validation("DOCX word/document.xml is not valid UTF-8".to_owned())
    })?;

    let existing_comments_xml = match members.iter().find(|m| m.name == "word/comments.xml") {
        Some(m) => Some(
            std::str::from_utf8(&m.decompressed)
                .map_err(|_| {
                    CliError::Validation("DOCX word/comments.xml is not valid UTF-8".to_owned())
                })?
                .to_owned(),
        ),
        None => None,
    };

    let max_doc_id = max_existing_w_id(document_xml);
    let max_comment_id = existing_comments_xml.as_deref().and_then(max_existing_w_id);
    let mut next_w_id = match (max_doc_id, max_comment_id) {
        (Some(a), Some(b)) => a.max(b).saturating_add(1).max(1),
        (Some(a), None) => a.saturating_add(1).max(1),
        (None, Some(b)) => b.saturating_add(1).max(1),
        (None, None) => 1,
    };

    let (updated_document_xml, comment_records) = transform_document_xml(
        document_xml,
        &clauses_meta,
        &parsed_notes,
        opts.track_changes,
        &mut next_w_id,
    )?;

    let updated_comments_xml = build_or_append_comments_xml(
        existing_comments_xml.as_deref(),
        &comment_records,
        parsed_notes.language,
    )?;

    let existing_content_types = match members.iter().find(|m| m.name == "[Content_Types].xml") {
        Some(m) => Some(std::str::from_utf8(&m.decompressed).map_err(|_| {
            CliError::Validation("DOCX [Content_Types].xml is not valid UTF-8".to_owned())
        })?),
        None => None,
    };
    let updated_content_types = patch_content_types_xml(existing_content_types)?;

    let existing_rels = match members
        .iter()
        .find(|m| m.name == "word/_rels/document.xml.rels")
    {
        Some(m) => Some(std::str::from_utf8(&m.decompressed).map_err(|_| {
            CliError::Validation("DOCX word/_rels/document.xml.rels is not valid UTF-8".to_owned())
        })?),
        None => None,
    };
    let updated_rels = patch_document_rels_xml(existing_rels)?;

    let output_zip_bytes = assemble_output_docx_zip(
        &members,
        updated_document_xml.as_bytes(),
        updated_comments_xml.as_bytes(),
        updated_content_types.as_bytes(),
        updated_rels.as_bytes(),
    )?;

    let output_parent = output_abs.parent().ok_or_else(|| {
        CliError::Validation("output DOCX path has no parent directory".to_owned())
    })?;
    let output_filename = output_abs
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| CliError::Validation("output DOCX filename is invalid UTF-8".to_owned()))?;

    ensure_no_symlink_components(output_parent, "output DOCX parent directory")?;
    if !output_parent.exists() {
        fs::create_dir_all(output_parent).map_err(|source| CliError::Io {
            context: "cannot create parent directory for output DOCX".to_owned(),
            source,
        })?;
    }
    ensure_no_symlink_components(output_parent, "output DOCX parent directory")?;
    write_private_atomic(output_parent, output_filename, &output_zip_bytes)
}

/// Reads and strictly validates all entries of a `.docx` PKZIP archive, returning a map from
/// archive member name to decompressed bytes.
pub fn read_docx_parts(zip_bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, CliError> {
    let members = parse_and_validate_docx_zip(zip_bytes)?;
    let mut map = BTreeMap::new();
    for member in members {
        map.insert(member.name, member.decompressed);
    }
    Ok(map)
}

// ============================================================================
// 1. Path, Provenance & PKZIP Archive Validation
// ============================================================================

fn has_docx_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("docx"))
}

fn resolve_clean_path(input: &Path, label: &str) -> Result<PathBuf, CliError> {
    let abs = if input.is_absolute() {
        input.to_path_buf()
    } else {
        let cwd = std::env::current_dir().map_err(|source| CliError::Io {
            context: format!("cannot resolve working directory for {label}"),
            source,
        })?;
        cwd.join(input)
    };
    let mut normalised = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(CliError::Validation(format!(
                    "{label} must not contain '..' parent traversal"
                )));
            }
            other => normalised.push(other.as_os_str()),
        }
    }
    validate_clean_absolute_path(&normalised, label)
}

fn reject_staged_package_destination(path: &Path, label: &str) -> Result<(), CliError> {
    if let Some(pkg_os) = std::env::var_os("TOKSPUR_PACKAGE_DIR").filter(|v| !v.is_empty()) {
        let pkg_dir = validate_clean_absolute_path(&PathBuf::from(pkg_os), "TOKSPUR_PACKAGE_DIR")?;
        if at_or_below_directory(path, &pkg_dir)? {
            return Err(CliError::Validation(format!(
                "{label} must be outside the immutable package directory"
            )));
        }
    }
    if let Ok(RuntimeLayout::Staged(staged)) = RuntimeLayout::detect(None)
        && at_or_below_directory(path, &staged.package_dir)?
    {
        return Err(CliError::Validation(format!(
            "{label} must be outside the immutable package directory"
        )));
    }
    Ok(())
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let slice = buf.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let slice = buf.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn parse_and_validate_docx_zip(zip_bytes: &[u8]) -> Result<Vec<ZipMember>, CliError> {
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

    struct RawCdRecord<'a> {
        name: String,
        flags: u16,
        method: u16,
        mod_time: u16,
        mod_date: u16,
        crc32: u32,
        uncomp_size: usize,
        payload: &'a [u8],
    }

    let before_directory = &zip_bytes[..cd_offset];
    let mut extents = Vec::with_capacity(total_entries);
    let mut raw_records = Vec::with_capacity(total_entries);
    let mut seen_names = BTreeSet::new();
    let mut cursor = cd_offset;
    let mut inspected = 0usize;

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
        let mod_time = read_u16_le(zip_bytes, cursor + 12).unwrap_or(0);
        let mod_date = read_u16_le(zip_bytes, cursor + 14).unwrap_or(0);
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
        let entry_name_bytes = &zip_bytes[name_start..name_end];
        let entry_name = std::str::from_utf8(entry_name_bytes)
            .map_err(|_| {
                CliError::Validation("DOCX ZIP entry filename is not valid UTF-8".to_owned())
            })?
            .to_owned();
        if entry_name.is_empty() || entry_name.contains('\0') {
            return Err(CliError::Validation(
                "DOCX ZIP entry filename must be non-empty without NUL bytes".to_owned(),
            ));
        }
        if !seen_names.insert(entry_name.clone()) {
            return Err(CliError::Validation(format!(
                "duplicate DOCX ZIP entry '{entry_name}'"
            )));
        }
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
            .get(local_offset..local_offset.saturating_add(30))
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
        let local_name_end = local_name_start
            .checked_add(local_name_len)
            .ok_or_else(|| {
                CliError::Validation("DOCX Local File Header name overflow".to_owned())
            })?;
        if read_u16_le(zip_bytes, local_offset + 6) != Some(flags)
            || read_u16_le(zip_bytes, local_offset + 8) != Some(method)
            || zip_bytes.get(local_name_start..local_name_end) != Some(entry_name_bytes)
        {
            return Err(CliError::Validation(
                "DOCX local name, flags or method disagree with Central Directory".to_owned(),
            ));
        }
        let data_start = local_name_end
            .checked_add(local_extra_len)
            .ok_or_else(|| CliError::Validation("DOCX local data offset overflow".to_owned()))?;
        let data_end = data_start.checked_add(comp_size).ok_or_else(|| {
            CliError::Validation("DOCX compressed payload size overflow".to_owned())
        })?;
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
        extents.push((local_offset, data_end + descriptor_len));
        raw_records.push(RawCdRecord {
            name: entry_name,
            flags,
            method,
            mod_time,
            mod_date,
            crc32: expected_crc,
            uncomp_size,
            payload,
        });
        cursor = next_cursor;
        inspected += 1;
    }

    if inspected != total_entries || cursor != cd_end {
        return Err(CliError::Validation(
            "inconsistent DOCX Central Directory count".to_owned(),
        ));
    }
    extents.sort_unstable();
    if extents.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(CliError::Validation(
            "overlapping DOCX ZIP members".to_owned(),
        ));
    }
    if !seen_names.contains("word/document.xml") {
        return Err(CliError::Validation(
            "invalid DOCX file: word/document.xml not found in ZIP Central Directory".to_owned(),
        ));
    }

    let mut total_decompressed = 0usize;
    let mut members = Vec::with_capacity(raw_records.len());
    for rec in raw_records {
        if rec.uncomp_size > DEFAULT_MAX_DECOMPRESSED_BYTES {
            return Err(CliError::Validation(format!(
                "DOCX entry '{}' exceeds maximum decompressed size limit",
                rec.name
            )));
        }
        total_decompressed = total_decompressed
            .checked_add(rec.uncomp_size)
            .filter(|&sum| sum <= MAX_TOTAL_DECOMPRESSED_BYTES)
            .ok_or_else(|| {
                CliError::Validation(
                    "DOCX archive exceeds aggregate decompressed byte budget".to_owned(),
                )
            })?;
        let decompressed = match rec.method {
            0 => rec.payload.to_vec(),
            8 => inflate_raw(rec.payload, rec.uncomp_size).map_err(|err| {
                CliError::Validation(format!(
                    "failed to inflate DOCX entry '{}': {err}",
                    rec.name
                ))
            })?,
            other => {
                return Err(CliError::Validation(format!(
                    "unsupported DOCX ZIP compression method {other} on '{}' (expected 0 stored or 8 deflate)",
                    rec.name
                )));
            }
        };
        if decompressed.len() != rec.uncomp_size {
            return Err(CliError::Validation(format!(
                "DOCX entry '{}' decompressed size does not match Central Directory",
                rec.name
            )));
        }
        if crc32_ieee(&decompressed) != rec.crc32 {
            return Err(CliError::Validation(format!(
                "DOCX entry '{}' CRC-32 checksum mismatch",
                rec.name
            )));
        }
        members.push(ZipMember {
            name: rec.name,
            flags: rec.flags,
            method: rec.method,
            mod_time: rec.mod_time,
            mod_date: rec.mod_date,
            crc32: rec.crc32,
            compressed: rec.payload.to_vec(),
            decompressed,
        });
    }
    Ok(members)
}

fn verify_session_source_sha256(session_doc: &Json, source_sha256: &str) -> Result<(), CliError> {
    for key in ["source_document_sha256", "source_sha256"] {
        if let Some(recorded) = session_doc
            .find(key)
            .ok()
            .flatten()
            .and_then(json_str)
            .filter(|s| !s.is_empty())
            && recorded != source_sha256
        {
            return Err(CliError::Validation(format!(
                "source DOCX SHA-256 ({source_sha256}) does not match session {key} ({recorded})"
            )));
        }
    }
    if let Some(clauses) = session_doc
        .find("clauses")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
    {
        for clause in clauses {
            if let Some(prov) = clause.find("provenance").ok().flatten()
                && let Some(recorded) = prov
                    .find("source_sha256")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .filter(|s| !s.is_empty())
                && recorded != source_sha256
            {
                return Err(CliError::Validation(format!(
                    "source DOCX SHA-256 ({source_sha256}) does not match session clause provenance ({recorded})"
                )));
            }
        }
    }
    Ok(())
}

fn merge_clause_metadata(
    session_doc: Option<&Json>,
    ingested_clauses: &[ClauseInput],
) -> Result<BTreeMap<String, ClauseInput>, CliError> {
    let mut map: BTreeMap<String, ClauseInput> = ingested_clauses
        .iter()
        .map(|c| (c.id.clone(), c.clone()))
        .collect();

    if let Some(doc) = session_doc
        && let Some(arr) = doc
            .find("clauses")
            .ok()
            .flatten()
            .and_then(|v| v.array().ok())
    {
        for item in arr {
            let Some(id) = item.find("id").ok().flatten().and_then(json_str) else {
                continue;
            };
            let title = item
                .find("title")
                .ok()
                .flatten()
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            let text = item
                .find("text")
                .ok()
                .flatten()
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            let text_sha256 = sha256_hex(text.as_bytes());
            let session_prov = match item.find("provenance").ok().flatten() {
                Some(p) if p.kind() == Kind::Object => {
                    crate::review::ingest::ClauseProvenance::from_json(p).ok()
                }
                _ => None,
            };
            let fallback_prov = map.get(id).and_then(|c| c.provenance.clone());
            map.insert(
                id.to_owned(),
                ClauseInput {
                    id: id.to_owned(),
                    title: if title.is_empty() {
                        map.get(id).map_or_else(String::new, |c| c.title.clone())
                    } else {
                        title
                    },
                    text: if text.is_empty() {
                        map.get(id).map_or_else(String::new, |c| c.text.clone())
                    } else {
                        text
                    },
                    text_sha256,
                    provenance: session_prov.or(fallback_prov),
                },
            );
        }
    }
    Ok(map)
}

// ============================================================================
// 2. Parsing Schema 2, Legacy Schema 1 & Stock `notes.json`
// ============================================================================

fn parse_notes_document(
    notes_doc: &Json,
    session_doc: Option<&Json>,
    clauses_meta: &BTreeMap<String, ClauseInput>,
) -> Result<ParsedReviewNotes, CliError> {
    let session_lang = session_doc
        .and_then(|d| d.find("language").ok().flatten())
        .and_then(json_str)
        .and_then(ReviewLanguage::parse);

    let inferred_lang = || {
        let all_ja = !clauses_meta.is_empty()
            && clauses_meta
                .values()
                .all(|c| contains_japanese(&c.text) || contains_japanese(&c.title));
        if all_ja {
            ReviewLanguage::Japanese
        } else {
            ReviewLanguage::English
        }
    };

    match notes_doc.kind() {
        Kind::Object => {
            let schema = notes_doc
                .find("schema")
                .ok()
                .flatten()
                .and_then(|v| v.unsigned_integer().ok())
                .ok_or_else(|| {
                    CliError::Validation("notes.json object is missing integer 'schema'".to_owned())
                })?;
            if schema != 2 {
                return Err(CliError::Validation(format!(
                    "unsupported notes.json schema {schema} (expected 2)"
                )));
            }
            let language = notes_doc
                .find("language")
                .ok()
                .flatten()
                .and_then(json_str)
                .and_then(ReviewLanguage::parse)
                .or(session_lang)
                .unwrap_or_else(inferred_lang);

            let mut priorities = Vec::new();
            let mut rank_by_id = BTreeMap::new();
            if let Some(prio_arr) = notes_doc
                .find("priorities")
                .ok()
                .flatten()
                .and_then(|v| v.array().ok())
            {
                for (idx, item) in prio_arr.iter().enumerate() {
                    let rank = item
                        .find("priority_rank")
                        .ok()
                        .flatten()
                        .and_then(|v| v.unsigned_integer().ok())
                        .unwrap_or(idx as u64 + 1);
                    let id = item
                        .find("id")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("")
                        .to_owned();
                    if !id.is_empty() {
                        rank_by_id.insert(id.clone(), rank);
                    }
                    let severity = item
                        .find("severity")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("medium")
                        .to_owned();
                    let category = item
                        .find("category")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("operations_and_governance")
                        .to_owned();
                    let verification_status = item
                        .find("verification")
                        .ok()
                        .flatten()
                        .and_then(|v| v.find("status").ok().flatten())
                        .and_then(json_str)
                        .map(str::to_owned);
                    let issue = item
                        .find("issue")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("")
                        .to_owned();
                    let replacement = item
                        .find("replacement")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("")
                        .to_owned();
                    priorities.push(PrioritySummaryRow {
                        rank,
                        id,
                        severity,
                        category,
                        verification_status,
                        issue,
                        replacement,
                    });
                }
            }

            let clauses_arr = notes_doc
                .find("clauses")
                .ok()
                .flatten()
                .and_then(|v| v.array().ok())
                .ok_or_else(|| {
                    CliError::Validation("schema-2 notes.json missing 'clauses' array".to_owned())
                })?;

            let mut findings = Vec::new();
            for clause_obj in clauses_arr {
                let clause_id = req_json_str(clause_obj, "clause_id", "notes.json clause")?;
                let citation_map =
                    build_clause_citation_map(clause_obj, &clause_id, clauses_meta, language);
                let clause_verif = clause_obj
                    .find("verification")
                    .ok()
                    .flatten()
                    .and_then(|v| v.find("status").ok().flatten())
                    .and_then(json_str);
                let findings_arr = clause_obj
                    .find("findings")
                    .ok()
                    .flatten()
                    .and_then(|v| v.array().ok())
                    .ok_or_else(|| {
                        CliError::Validation(format!(
                            "schema-2 clause '{clause_id}' missing 'findings' array"
                        ))
                    })?;

                for (f_idx, f_obj) in findings_arr.iter().enumerate() {
                    let id = f_obj
                        .find("id")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format_finding_id(&clause_id, f_idx + 1));
                    let priority_rank = f_obj
                        .find("priority_rank")
                        .ok()
                        .flatten()
                        .and_then(|v| v.unsigned_integer().ok())
                        .or_else(|| rank_by_id.get(&id).copied());
                    let severity = f_obj
                        .find("severity")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .or_else(|| clause_obj.find("risk").ok().flatten().and_then(json_str))
                        .map(str::to_owned);
                    let category = f_obj
                        .find("category")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .map(str::to_owned);
                    let posture = f_obj
                        .find("contract_posture")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .map(str::to_owned);
                    let verification_status = f_obj
                        .find("verification")
                        .ok()
                        .flatten()
                        .and_then(|v| v.find("status").ok().flatten())
                        .and_then(json_str)
                        .or(clause_verif)
                        .map(str::to_owned);
                    let verification_reason = f_obj
                        .find("verification")
                        .ok()
                        .flatten()
                        .and_then(|v| v.find("reason").ok().flatten())
                        .and_then(json_str)
                        .filter(|s| !s.trim().is_empty())
                        .map(str::to_owned);
                    let issue = req_json_str(f_obj, "issue", "schema-2 finding")?;
                    let replacement = f_obj
                        .find("replacement")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .unwrap_or("")
                        .to_owned();

                    let contract_ids = extract_str_array(f_obj, "contract_span_ids");
                    let reference_ids = extract_str_array(f_obj, "reference_span_ids");

                    let primary_quote =
                        select_primary_quote(&clause_id, &contract_ids, &citation_map);
                    let mut citations = Vec::new();
                    let mut seen_cits = BTreeSet::new();
                    for cid in contract_ids.iter().chain(reference_ids.iter()) {
                        if seen_cits.insert(cid.as_str())
                            && let Some(entry) = citation_map.get(cid.as_str())
                        {
                            citations.push(entry.clone());
                        }
                    }

                    findings.push(ExportFinding {
                        clause_id: clause_id.clone(),
                        id,
                        kind: FindingKind::Schema2,
                        priority_rank,
                        severity,
                        category,
                        posture,
                        verification_status,
                        verification_reason,
                        issue,
                        replacement,
                        primary_quote,
                        citations,
                    });
                }
            }

            Ok(ParsedReviewNotes {
                language,
                is_schema2: true,
                priorities,
                findings,
            })
        }
        Kind::Array => {
            let clauses_arr = notes_doc.array().map_err(|source| CliError::Json {
                context: "notes.json array",
                source,
            })?;
            let language = session_lang.unwrap_or_else(inferred_lang);
            let mut findings = Vec::new();

            for clause_obj in clauses_arr {
                let clause_id = req_json_str(clause_obj, "clause_id", "notes.json element")?;
                let risk = clause_obj
                    .find("risk")
                    .ok()
                    .flatten()
                    .and_then(json_str)
                    .map(str::to_owned);
                let citation_map =
                    build_clause_citation_map(clause_obj, &clause_id, clauses_meta, language);

                if let Some(findings_arr) = clause_obj
                    .find("findings")
                    .ok()
                    .flatten()
                    .and_then(|v| v.array().ok())
                {
                    for (f_idx, f_obj) in findings_arr.iter().enumerate() {
                        let issue = req_json_str(f_obj, "issue", "schema-1 finding")?;
                        let replacement = f_obj
                            .find("replacement")
                            .ok()
                            .flatten()
                            .and_then(json_str)
                            .unwrap_or("")
                            .to_owned();
                        let evidence_ids = extract_str_array(f_obj, "evidence_ids");
                        let primary_quote =
                            select_primary_quote(&clause_id, &evidence_ids, &citation_map);
                        let mut citations = Vec::new();
                        let mut seen_cits = BTreeSet::new();
                        for eid in &evidence_ids {
                            if seen_cits.insert(eid.as_str())
                                && let Some(entry) = citation_map.get(eid.as_str())
                            {
                                citations.push(entry.clone());
                            }
                        }
                        findings.push(ExportFinding {
                            clause_id: clause_id.clone(),
                            id: format_finding_id(&clause_id, f_idx + 1),
                            kind: FindingKind::Schema1,
                            priority_rank: None,
                            severity: risk.clone(),
                            category: None,
                            posture: None,
                            verification_status: None,
                            verification_reason: None,
                            issue,
                            replacement,
                            primary_quote,
                            citations,
                        });
                    }
                } else {
                    let prose = clause_obj
                        .find("body")
                        .ok()
                        .flatten()
                        .and_then(json_str)
                        .or_else(|| clause_obj.find("note").ok().flatten().and_then(json_str))
                        .unwrap_or("")
                        .trim();
                    if !prose.is_empty() {
                        let id = match parse_positive_clause_number(&clause_id) {
                            Some(n) => format!("C{n:02}"),
                            None => format!("C{clause_id}"),
                        };
                        findings.push(ExportFinding {
                            clause_id: clause_id.clone(),
                            id,
                            kind: FindingKind::StockNote,
                            priority_rank: None,
                            severity: risk,
                            category: None,
                            posture: None,
                            verification_status: None,
                            verification_reason: None,
                            issue: prose.to_owned(),
                            replacement: String::new(),
                            primary_quote: None,
                            citations: Vec::new(),
                        });
                    }
                }
            }

            Ok(ParsedReviewNotes {
                language,
                is_schema2: false,
                priorities: Vec::new(),
                findings,
            })
        }
        _ => Err(CliError::Validation(
            "notes.json must be a schema-2 JSON object or an array of clause notes".to_owned(),
        )),
    }
}

fn req_json_str(obj: &Json, key: &str, context: &str) -> Result<String, CliError> {
    obj.find(key)
        .ok()
        .flatten()
        .and_then(json_str)
        .map(str::to_owned)
        .ok_or_else(|| CliError::Validation(format!("{context} is missing string field '{key}'")))
}

fn extract_str_array(obj: &Json, key: &str) -> Vec<String> {
    let Some(arr) = obj.find(key).ok().flatten().and_then(|v| v.array().ok()) else {
        return Vec::new();
    };
    arr.iter().filter_map(json_str).map(str::to_owned).collect()
}

fn format_finding_id(clause_id: &str, ordinal: usize) -> String {
    match parse_positive_clause_number(clause_id) {
        Some(n) => format!("C{n:02}.F{ordinal}"),
        None => format!("C{clause_id}.F{ordinal}"),
    }
}

fn build_clause_citation_map(
    clause_obj: &Json,
    clause_id: &str,
    clauses_meta: &BTreeMap<String, ClauseInput>,
    language: ReviewLanguage,
) -> BTreeMap<String, CitationEntry> {
    let mut map = BTreeMap::new();
    // Seed canonical contract spans from ingested/session clause text as fallback if citations[] omitted them.
    if let Some(clause) = clauses_meta.get(clause_id)
        && let Ok(reg) = clause_evidence(
            &clause.id,
            &clause.title,
            &clause.text,
            language.japanese_labels(),
        )
    {
        for sp in reg.spans {
            map.insert(
                sp.id.clone(),
                CitationEntry {
                    id: sp.id,
                    source_id: sp.clause_id,
                    label: sp.label,
                    quote: sp.quote,
                },
            );
        }
    }

    if let Some(cits) = clause_obj
        .find("citations")
        .ok()
        .flatten()
        .and_then(|v| v.array().ok())
    {
        for cit in cits {
            let Some(id) = cit.find("id").ok().flatten().and_then(json_str) else {
                continue;
            };
            let Some(quote) = cit.find("quote").ok().flatten().and_then(json_str) else {
                continue;
            };
            let source_id = cit
                .find("source_id")
                .ok()
                .flatten()
                .and_then(json_str)
                .unwrap_or_else(|| {
                    if let Some(num_str) = id
                        .strip_prefix('C')
                        .and_then(|s| s.split_once('.'))
                        .map(|(n, _)| n.trim_start_matches('0'))
                        && !num_str.is_empty()
                        && num_str.bytes().all(|b| b.is_ascii_digit())
                    {
                        num_str
                    } else {
                        ""
                    }
                })
                .to_owned();
            let label = cit
                .find("label")
                .ok()
                .flatten()
                .and_then(json_str)
                .unwrap_or("")
                .to_owned();
            map.insert(
                id.to_owned(),
                CitationEntry {
                    id: id.to_owned(),
                    source_id,
                    label,
                    quote: quote.to_owned(),
                },
            );
        }
    }
    map
}

fn select_primary_quote(
    clause_id: &str,
    span_ids: &[String],
    citation_map: &BTreeMap<String, CitationEntry>,
) -> Option<String> {
    let expected_prefix = parse_positive_clause_number(clause_id).map(|n| format!("C{n:02}."));
    for sid in span_ids {
        if let Some(cit) = citation_map.get(sid.as_str()) {
            let is_primary = cit.source_id == clause_id
                || expected_prefix
                    .as_deref()
                    .is_some_and(|pref| cit.id.starts_with(pref));
            if is_primary && !cit.quote.trim().is_empty() {
                return Some(cit.quote.clone());
            }
        }
    }
    for sid in span_ids {
        if let Some(cit) = citation_map.get(sid.as_str())
            && !cit.quote.trim().is_empty()
        {
            return Some(cit.quote.clone());
        }
    }
    None
}

// ============================================================================
// 3. OOXML `word/document.xml` Scanner, Run Splitter & Transformer
// ============================================================================

#[derive(Clone)]
enum RunPiece {
    Text {
        decoded: String,
        para_byte_start: usize,
        para_byte_end: usize,
    },
    Tab {
        raw_xml: String,
        para_byte_start: usize,
    },
    Break {
        raw_xml: String,
        para_byte_start: usize,
    },
    Other {
        raw_xml: String,
    },
}

#[derive(Clone)]
struct ParsedRun {
    run_start: usize,
    run_end: usize,
    open_tag: String,
    rpr_xml: Option<String>,
    pieces: Vec<RunPiece>,
    text_start: usize,
    text_end: usize,
    in_container: bool,
}

struct ParsedParagraph {
    p_open_start: usize,
    p_close_end: usize,
    after_ppr_offset: usize,
    ingest_para_num: Option<u32>,
    decoded_text: String,
    runs: Vec<ParsedRun>,
    has_nested_p: bool,
}

struct CommentRecord {
    comment_id: u64,
    finding: ExportFinding,
}

#[derive(Clone)]
struct ParagraphAnnotation {
    comment_id: u64,
    byte_start: usize,
    byte_end: usize,
    is_fallback: bool,
    is_unique_in_clause: bool,
    redline: Option<RedlineEdit>,
    eligible_for_redline: bool,
    proposed_replacement: String,
}

#[derive(Clone)]
struct RedlineEdit {
    del_id: u64,
    ins_id: u64,
    replacement: String,
}

struct AtomicRun {
    orig_run_idx: usize,
    text_start: usize,
    text_end: usize,
    normal_xml: String,
    deleted_xml: String,
    rpr_xml: Option<String>,
    in_container: bool,
    has_other_pieces: bool,
}

fn is_word_tag(qualified: &str, local: &str) -> bool {
    qualified == local
        || (qualified.len() == local.len() + 2
            && qualified.starts_with("w:")
            && &qualified[2..] == local)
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

fn sanitize_xml_chars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let code = ch as u32;
        let allowed = code == 0x09
            || code == 0x0A
            || code == 0x0D
            || (0x20..=0xD7FF).contains(&code)
            || (0xE000..=0xFFFD).contains(&code)
            || (0x10000..=0x10FFFF).contains(&code);
        if allowed {
            out.push(ch);
        }
    }
    out
}

fn sanitize_and_escape_xml(input: &str) -> String {
    let clean = sanitize_xml_chars(input);
    let mut out = String::with_capacity(clean.len() + 16);
    for ch in clean.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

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

fn paragraph_is_ingest_non_empty(decoded_para: &str) -> bool {
    let normalised = normalise_newlines_and_bom(decoded_para);
    normalised.split('\n').any(|line| !line.trim().is_empty())
}

fn scan_tag_end(xml: &str, start: usize) -> Option<usize> {
    let bytes = xml.as_bytes();
    let mut end = start + 1;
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
            return Some(end);
        }
        end += 1;
    }
    None
}

fn max_existing_w_id(xml: &str) -> Option<u64> {
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    let mut max_val: Option<u64> = None;

    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--") {
                let Some(rel) = xml[pos + 4..].find("-->") else {
                    break;
                };
                pos += 4 + rel + 3;
                continue;
            }
            if xml[pos..].starts_with("<![CDATA[") {
                let Some(rel) = xml[pos + 9..].find("]]>") else {
                    break;
                };
                pos += 9 + rel + 3;
                continue;
            }
            let Some(end) = scan_tag_end(xml, pos) else {
                break;
            };
            let inside = &xml[pos + 1..end];
            for needle in ["w:id=", " id="] {
                let mut search = inside;
                while let Some(idx) = search.find(needle) {
                    let after = search[idx + needle.len()..].trim_start();
                    if let Some(&q) = after.as_bytes().first()
                        && (q == b'"' || q == b'\'')
                        && let Some(close_q) = after[1..].find(q as char)
                    {
                        let val_str = after[1..1 + close_q].trim();
                        if let Ok(parsed) = val_str.parse::<u64>() {
                            max_val = Some(max_val.map_or(parsed, |cur| cur.max(parsed)));
                        }
                        search = &after[1 + close_q + 1..];
                        continue;
                    }
                    search = &search[idx + needle.len()..];
                }
            }
            pos = end + 1;
        } else {
            pos = xml[pos..].find('<').map_or(bytes.len(), |rel| pos + rel);
        }
    }
    max_val
}

struct ActiveRunBuilder {
    run_start: usize,
    open_tag: String,
    rpr_xml: Option<String>,
    rpr_start: Option<usize>,
    rpr_depth: usize,
    in_t: bool,
    cur_t_decoded: String,
    cur_t_para_start: usize,
    other_start: Option<usize>,
    other_depth: usize,
    pieces: Vec<RunPiece>,
    text_start: usize,
    in_container: bool,
}

struct ActiveParagraphBuilder {
    p_open_start: usize,
    after_ppr_offset: usize,
    ppr_depth: usize,
    container_depth: usize,
    decoded_text: String,
    runs: Vec<ParsedRun>,
    active_run: Option<ActiveRunBuilder>,
    has_nested_p: bool,
}

fn parse_document_paragraphs(xml: &str) -> Result<Vec<ParsedParagraph>, CliError> {
    let mut paragraphs = Vec::new();
    let mut p_depth = 0usize;
    let mut excluded_depth = 0usize;
    let mut active_p: Option<ActiveParagraphBuilder> = None;
    let mut next_ingest_num = 1u32;

    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--") {
                let end_rel = xml[pos + 4..].find("-->").ok_or_else(|| {
                    CliError::Validation("unterminated XML comment in word/document.xml".to_owned())
                })?;
                pos += 4 + end_rel + 3;
                continue;
            }
            if xml[pos..].starts_with("<![CDATA[") {
                let end_rel = xml[pos + 9..].find("]]>").ok_or_else(|| {
                    CliError::Validation("unterminated CDATA block in word/document.xml".to_owned())
                })?;
                let cdata = &xml[pos + 9..pos + 9 + end_rel];
                if p_depth == 1
                    && excluded_depth == 0
                    && let Some(pb) = active_p.as_mut()
                    && let Some(rb) = pb.active_run.as_mut()
                    && rb.in_t
                {
                    pb.decoded_text.push_str(cdata);
                    rb.cur_t_decoded.push_str(cdata);
                }
                pos += 9 + end_rel + 3;
                continue;
            }
            if xml[pos..].starts_with("<?") {
                let end_rel = xml[pos + 2..].find("?>").ok_or_else(|| {
                    CliError::Validation(
                        "unterminated XML processing instruction in word/document.xml".to_owned(),
                    )
                })?;
                pos += 2 + end_rel + 2;
                continue;
            }

            let tag_start = pos;
            let end = scan_tag_end(xml, pos).ok_or_else(|| {
                CliError::Validation("unterminated XML tag in word/document.xml".to_owned())
            })?;
            let tag_end = end + 1;
            let raw_inside = xml[pos + 1..end].trim();
            pos = tag_end;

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
                        if p_depth == 0
                            && let Some(pb) = active_p.take()
                        {
                            let ingest_para_num = if paragraph_is_ingest_non_empty(&pb.decoded_text)
                            {
                                let n = next_ingest_num;
                                next_ingest_num = next_ingest_num.saturating_add(1);
                                Some(n)
                            } else {
                                None
                            };
                            paragraphs.push(ParsedParagraph {
                                p_open_start: pb.p_open_start,
                                p_close_end: tag_end,
                                after_ppr_offset: pb.after_ppr_offset,
                                ingest_para_num,
                                decoded_text: pb.decoded_text,
                                runs: pb.runs,
                                has_nested_p: pb.has_nested_p,
                            });
                        }
                    }
                } else if !is_self_closing {
                    if p_depth == 0 {
                        active_p = Some(ActiveParagraphBuilder {
                            p_open_start: tag_start,
                            after_ppr_offset: tag_end,
                            ppr_depth: 0,
                            container_depth: 0,
                            decoded_text: String::new(),
                            runs: Vec::new(),
                            active_run: None,
                            has_nested_p: false,
                        });
                    } else if let Some(pb) = active_p.as_mut() {
                        pb.has_nested_p = true;
                    }
                    p_depth += 1;
                }
                continue;
            }

            if p_depth != 1 {
                // Still track excluded depth if inside nested textbox paragraph so ingest counts align.
                if p_depth > 1 && is_excluded_tag {
                    if is_closing {
                        excluded_depth = excluded_depth.saturating_sub(1);
                    } else if !is_self_closing {
                        excluded_depth += 1;
                    }
                }
                continue;
            }

            let Some(pb) = active_p.as_mut() else {
                continue;
            };

            // If we are inside an active <w:r>, handle its children first.
            if let Some(rb) = pb.active_run.as_mut() {
                if rb.rpr_depth > 0 {
                    if is_word_tag(tag_name, "rPr") {
                        if is_closing {
                            rb.rpr_depth -= 1;
                            if rb.rpr_depth == 0
                                && let Some(s) = rb.rpr_start.take()
                            {
                                rb.rpr_xml = Some(xml[s..tag_end].to_owned());
                            }
                        } else if !is_self_closing {
                            rb.rpr_depth += 1;
                        }
                    }
                    continue;
                }

                if rb.other_depth > 0 {
                    if is_excluded_tag {
                        if is_closing {
                            excluded_depth = excluded_depth.saturating_sub(1);
                        } else if !is_self_closing {
                            excluded_depth += 1;
                        }
                    }
                    if is_closing {
                        rb.other_depth -= 1;
                        if rb.other_depth == 0
                            && let Some(s) = rb.other_start.take()
                        {
                            rb.pieces.push(RunPiece::Other {
                                raw_xml: xml[s..tag_end].to_owned(),
                            });
                        }
                    } else if !is_self_closing {
                        rb.other_depth += 1;
                    }
                    continue;
                }

                if is_word_tag(tag_name, "r") && is_closing {
                    if rb.in_t {
                        let end_b = pb.decoded_text.len();
                        if end_b > rb.cur_t_para_start {
                            rb.pieces.push(RunPiece::Text {
                                decoded: std::mem::take(&mut rb.cur_t_decoded),
                                para_byte_start: rb.cur_t_para_start,
                                para_byte_end: end_b,
                            });
                        }
                        rb.in_t = false;
                    }
                    if let Some(finished) = pb.active_run.take() {
                        let text_end = pb.decoded_text.len();
                        pb.runs.push(ParsedRun {
                            run_start: finished.run_start,
                            run_end: tag_end,
                            open_tag: finished.open_tag,
                            rpr_xml: finished.rpr_xml,
                            pieces: finished.pieces,
                            text_start: finished.text_start,
                            text_end,
                            in_container: finished.in_container,
                        });
                    }
                    continue;
                }

                if is_word_tag(tag_name, "rPr") {
                    if is_self_closing {
                        rb.rpr_xml = Some(xml[tag_start..tag_end].to_owned());
                    } else if !is_closing {
                        rb.rpr_start = Some(tag_start);
                        rb.rpr_depth = 1;
                    }
                    continue;
                }

                if is_word_tag(tag_name, "t") && excluded_depth == 0 {
                    if is_closing {
                        if rb.in_t {
                            let end_b = pb.decoded_text.len();
                            rb.pieces.push(RunPiece::Text {
                                decoded: std::mem::take(&mut rb.cur_t_decoded),
                                para_byte_start: rb.cur_t_para_start,
                                para_byte_end: end_b,
                            });
                            rb.in_t = false;
                        }
                    } else if !is_self_closing {
                        rb.in_t = true;
                        rb.cur_t_decoded.clear();
                        rb.cur_t_para_start = pb.decoded_text.len();
                    }
                    continue;
                }

                if is_word_tag(tag_name, "tab") && excluded_depth == 0 {
                    if !is_closing {
                        let start_b = pb.decoded_text.len();
                        pb.decoded_text.push('\t');
                        rb.pieces.push(RunPiece::Tab {
                            raw_xml: if is_self_closing {
                                xml[tag_start..tag_end].to_owned()
                            } else {
                                "<w:tab/>".to_owned()
                            },
                            para_byte_start: start_b,
                        });
                    }
                    continue;
                }

                if (is_word_tag(tag_name, "br") || is_word_tag(tag_name, "cr"))
                    && excluded_depth == 0
                {
                    if !is_closing {
                        let start_b = pb.decoded_text.len();
                        pb.decoded_text.push('\n');
                        rb.pieces.push(RunPiece::Break {
                            raw_xml: if is_self_closing {
                                xml[tag_start..tag_end].to_owned()
                            } else {
                                format!("<{tag_name}/>")
                            },
                            para_byte_start: start_b,
                        });
                    }
                    continue;
                }

                // Any other element inside <w:r> (e.g. w:instrText, w:drawing, w:fldChar, w:commentReference).
                if is_excluded_tag && !is_self_closing && !is_closing {
                    excluded_depth += 1;
                }
                if is_self_closing {
                    rb.pieces.push(RunPiece::Other {
                        raw_xml: xml[tag_start..tag_end].to_owned(),
                    });
                } else if !is_closing {
                    rb.other_start = Some(tag_start);
                    rb.other_depth = 1;
                }
                continue;
            }

            // Outside <w:r>, directly inside <w:p> (p_depth == 1).
            if is_excluded_tag {
                if is_closing {
                    excluded_depth = excluded_depth.saturating_sub(1);
                } else if !is_self_closing {
                    excluded_depth += 1;
                }
                continue;
            }

            if excluded_depth > 0 {
                continue;
            }

            if is_word_tag(tag_name, "pPr") {
                if is_self_closing {
                    if pb.ppr_depth == 0 && pb.runs.is_empty() {
                        pb.after_ppr_offset = tag_end;
                    }
                } else if is_closing {
                    if pb.ppr_depth > 0 {
                        pb.ppr_depth -= 1;
                        if pb.ppr_depth == 0 && pb.runs.is_empty() {
                            pb.after_ppr_offset = tag_end;
                        }
                    }
                } else {
                    pb.ppr_depth += 1;
                }
                continue;
            }

            if pb.ppr_depth > 0 {
                continue;
            }

            if is_word_tag(tag_name, "r") {
                if !is_closing && !is_self_closing {
                    let cur_len = pb.decoded_text.len();
                    pb.active_run = Some(ActiveRunBuilder {
                        run_start: tag_start,
                        open_tag: xml[tag_start..tag_end].to_owned(),
                        rpr_xml: None,
                        rpr_start: None,
                        rpr_depth: 0,
                        in_t: false,
                        cur_t_decoded: String::new(),
                        cur_t_para_start: cur_len,
                        other_start: None,
                        other_depth: 0,
                        pieces: Vec::new(),
                        text_start: cur_len,
                        in_container: pb.container_depth > 0,
                    });
                }
                continue;
            }

            // Other paragraph-level wrapper elements (e.g. w:hyperlink, w:ins, w:sdtContent).
            if is_closing {
                pb.container_depth = pb.container_depth.saturating_sub(1);
            } else if !is_self_closing {
                pb.container_depth += 1;
            }
        } else {
            let next_lt = xml[pos..].find('<').map_or(bytes.len(), |rel| pos + rel);
            if p_depth == 1
                && excluded_depth == 0
                && let Some(pb) = active_p.as_mut()
                && let Some(rb) = pb.active_run.as_mut()
                && rb.in_t
            {
                let decoded = decode_xml_entities(&xml[pos..next_lt]);
                pb.decoded_text.push_str(&decoded);
                rb.cur_t_decoded.push_str(&decoded);
            }
            pos = next_lt;
        }
    }

    Ok(paragraphs)
}

fn collapse_whitespace_with_map(text: &str) -> (String, Vec<usize>, Vec<usize>) {
    let mut norm = String::with_capacity(text.len());
    let mut start_map = Vec::with_capacity(text.len());
    let mut end_map = Vec::with_capacity(text.len());
    let mut in_ws = false;
    let mut ws_start = 0usize;
    let mut ws_end = 0usize;

    for (byte_idx, ch) in text.char_indices() {
        let ch_end = byte_idx + ch.len_utf8();
        if ch.is_whitespace() {
            if !in_ws {
                in_ws = true;
                ws_start = byte_idx;
            }
            ws_end = ch_end;
        } else {
            if in_ws && !norm.is_empty() {
                norm.push(' ');
                start_map.push(ws_start);
                end_map.push(ws_end);
            }
            in_ws = false;
            for _ in 0..ch.len_utf8() {
                start_map.push(byte_idx);
                end_map.push(ch_end);
            }
            norm.push(ch);
        }
    }
    (norm, start_map, end_map)
}

fn find_quote_in_paragraph(para_text: &str, quote: &str) -> Option<(usize, usize, usize)> {
    let trimmed_q = quote.trim();
    if trimmed_q.is_empty() {
        return None;
    }
    if let Some(first_pos) = para_text.find(trimmed_q) {
        let end_pos = first_pos + trimmed_q.len();
        let count = para_text.matches(trimmed_q).count();
        return Some((first_pos, end_pos, count));
    }

    let (norm_para, start_map, end_map) = collapse_whitespace_with_map(para_text);
    let (norm_quote, _, _) = collapse_whitespace_with_map(trimmed_q);
    if norm_quote.is_empty() {
        return None;
    }
    let norm_pos = norm_para.find(&norm_quote)?;
    let norm_end = norm_pos + norm_quote.len();
    let orig_start = *start_map.get(norm_pos)?;
    let orig_end = *end_map.get(norm_end.checked_sub(1)?)?;
    if orig_start < orig_end
        && para_text.is_char_boundary(orig_start)
        && para_text.is_char_boundary(orig_end)
    {
        let count = norm_para.matches(&norm_quote).count();
        Some((orig_start, orig_end, count))
    } else {
        None
    }
}

fn clause_paragraph_indices(
    paragraphs: &[ParsedParagraph],
    clause: Option<&ClauseInput>,
) -> Vec<usize> {
    if let Some(c) = clause {
        if let Some(prov) = &c.provenance
            && let (Some(ps), Some(pe)) = (prov.paragraph_start, prov.paragraph_end)
        {
            let indices: Vec<usize> = paragraphs
                .iter()
                .enumerate()
                .filter(|(_, p)| p.ingest_para_num.is_some_and(|n| (ps..=pe).contains(&n)))
                .map(|(idx, _)| idx)
                .collect();
            if !indices.is_empty() {
                return indices;
            }
        }
        // Fallback by matching clause text or title lines.
        let first_text_line = c
            .text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        let mut matched = Vec::new();
        for (idx, p) in paragraphs.iter().enumerate() {
            if p.ingest_para_num.is_none() {
                continue;
            }
            if (!first_text_line.is_empty() && p.decoded_text.contains(first_text_line))
                || (!c.title.trim().is_empty() && p.decoded_text.contains(c.title.trim()))
            {
                matched.push(idx);
            }
        }
        if !matched.is_empty() {
            return matched;
        }
    }
    Vec::new()
}

fn resolve_finding_target(
    paragraphs: &[ParsedParagraph],
    clause: Option<&ClauseInput>,
    finding: &ExportFinding,
) -> Option<(usize, usize, usize, bool, bool)> {
    let clause_p_indices = clause_paragraph_indices(paragraphs, clause);
    let is_omission = finding.posture.as_deref() == Some("omission");

    // 1. Primary quote search (skipping Stock notes and clause-anchored omissions when clause paragraphs exist).
    if finding.kind != FindingKind::StockNote
        && !(is_omission && !clause_p_indices.is_empty())
        && let Some(quote) = finding.primary_quote.as_deref()
        && !quote.trim().is_empty()
    {
        let mut clause_matches = Vec::new();
        let mut total_occurrences_in_clause = 0usize;
        for &p_idx in &clause_p_indices {
            if let Some((s, e, occ)) =
                find_quote_in_paragraph(&paragraphs[p_idx].decoded_text, quote)
            {
                total_occurrences_in_clause += occ;
                clause_matches.push((p_idx, s, e));
            }
        }
        if let Some(&(p_idx, s, e)) = clause_matches.first() {
            return Some((p_idx, s, e, false, total_occurrences_in_clause == 1));
        }

        // Broaden to all non-empty paragraphs if provenance indices were unavailable or shifted.
        let mut doc_matches = Vec::new();
        let mut total_occurrences_in_doc = 0usize;
        for (p_idx, p) in paragraphs.iter().enumerate() {
            if p.ingest_para_num.is_none() {
                continue;
            }
            if let Some((s, e, occ)) = find_quote_in_paragraph(&p.decoded_text, quote) {
                total_occurrences_in_doc += occ;
                doc_matches.push((p_idx, s, e));
            }
        }
        if let Some(&(p_idx, s, e)) = doc_matches.first() {
            return Some((p_idx, s, e, false, total_occurrences_in_doc == 1));
        }
    }

    // 2. Fallback: clause's opening non-empty body paragraph (or heading paragraph if single-paragraph clause).
    if !clause_p_indices.is_empty() {
        let mut chosen = clause_p_indices[0];
        if clause_p_indices.len() >= 2
            && let Some(c) = clause
        {
            let first_body_line = c
                .text
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("");
            if !first_body_line.is_empty()
                && !paragraphs[chosen].decoded_text.contains(first_body_line)
            {
                for &cand_idx in &clause_p_indices[1..] {
                    if paragraphs[cand_idx].decoded_text.contains(first_body_line) {
                        chosen = cand_idx;
                        break;
                    }
                }
            }
        }
        let len = paragraphs[chosen].decoded_text.len();
        return Some((chosen, 0, len, true, false));
    }

    // Ultimate fallback: first non-empty paragraph in document.
    if let Some((p_idx, p)) = paragraphs
        .iter()
        .enumerate()
        .find(|(_, p)| p.ingest_para_num.is_some())
    {
        return Some((p_idx, 0, p.decoded_text.len(), true, false));
    }
    if let Some(first) = paragraphs.first() {
        return Some((0, 0, first.decoded_text.len(), true, false));
    }
    None
}

fn transform_document_xml(
    document_xml: &str,
    clauses_meta: &BTreeMap<String, ClauseInput>,
    parsed_notes: &ParsedReviewNotes,
    track_changes: bool,
    next_w_id: &mut u64,
) -> Result<(String, Vec<CommentRecord>), CliError> {
    let ensured_xml = ensure_word_namespace_on_root(document_xml);
    let paragraphs = parse_document_paragraphs(&ensured_xml)?;

    let mut annotations_by_para: BTreeMap<usize, Vec<ParagraphAnnotation>> = BTreeMap::new();
    let mut comment_records = Vec::with_capacity(parsed_notes.findings.len());

    for finding in &parsed_notes.findings {
        let clause = clauses_meta.get(&finding.clause_id);
        let Some((p_idx, byte_start, byte_end, is_fallback, is_unique)) =
            resolve_finding_target(&paragraphs, clause, finding)
        else {
            continue;
        };

        let comment_id = *next_w_id;
        *next_w_id = next_w_id.saturating_add(1);

        let posture_eligible = match finding.kind {
            FindingKind::Schema2 => finding.posture.as_deref() == Some("express_term"),
            FindingKind::Schema1 => true,
            FindingKind::StockNote => false,
        };
        let status_eligible = finding.verification_status.as_deref() != Some("disputed");
        let has_replacement = !finding.replacement.trim().is_empty();
        let eligible_for_redline = track_changes
            && posture_eligible
            && status_eligible
            && has_replacement
            && !is_fallback
            && is_unique
            && byte_start < byte_end
            && !paragraphs[p_idx].has_nested_p;

        annotations_by_para
            .entry(p_idx)
            .or_default()
            .push(ParagraphAnnotation {
                comment_id,
                byte_start,
                byte_end,
                is_fallback,
                is_unique_in_clause: is_unique,
                redline: None,
                eligible_for_redline,
                proposed_replacement: finding.replacement.clone(),
            });

        comment_records.push(CommentRecord {
            comment_id,
            finding: finding.clone(),
        });
    }

    // Assign tracked-change revision IDs to non-overlapping eligible annotations in each paragraph.
    for (&p_idx, anns) in &mut annotations_by_para {
        let para = &paragraphs[p_idx];
        let mut accepted_ranges: Vec<(usize, usize)> = Vec::new();
        for i in 0..anns.len() {
            if !anns[i].eligible_for_redline || !anns[i].is_unique_in_clause || anns[i].is_fallback
            {
                continue;
            }
            let s = anns[i].byte_start;
            let e = anns[i].byte_end;
            let overlaps_other_eligible = anns.iter().enumerate().any(|(j, other)| {
                j != i && other.eligible_for_redline && s < other.byte_end && other.byte_start < e
            });
            let overlaps_accepted = accepted_ranges.iter().any(|&(as_, ae)| s < ae && as_ < e);
            if overlaps_other_eligible || overlaps_accepted {
                continue;
            }
            if !can_redline_paragraph_range(para, &ensured_xml, s, e) {
                continue;
            }
            let del_id = *next_w_id;
            *next_w_id = next_w_id.saturating_add(1);
            let ins_id = *next_w_id;
            *next_w_id = next_w_id.saturating_add(1);
            anns[i].redline = Some(RedlineEdit {
                del_id,
                ins_id,
                replacement: anns[i].proposed_replacement.clone(),
            });
            accepted_ranges.push((s, e));
        }
    }

    // Rewrite annotated paragraphs from bottom to top so earlier byte offsets remain exact.
    let mut output_xml = ensured_xml.clone();
    for (&p_idx, anns) in annotations_by_para.iter().rev() {
        let para = &paragraphs[p_idx];
        let rebuilt = rebuild_annotated_paragraph(para, &ensured_xml, anns)?;
        output_xml.replace_range(para.p_open_start..para.p_close_end, &rebuilt);
    }

    // Prepend Top 3 Executive Summary Table at the start of <w:body> when Schema 2 priorities[] is non-empty.
    if parsed_notes.is_schema2 && !parsed_notes.priorities.is_empty() {
        let summary_xml =
            render_top_priorities_ooxml(&parsed_notes.priorities, parsed_notes.language);
        if let Some(insert_pos) = find_body_open_end(&output_xml) {
            output_xml.insert_str(insert_pos, &summary_xml);
        }
    }

    Ok((output_xml, comment_records))
}

fn ensure_word_namespace_on_root(xml: &str) -> String {
    if xml.contains("xmlns:w=") {
        return xml.to_owned();
    }
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--")
                || xml[pos..].starts_with("<?")
                || xml[pos..].starts_with("<!")
            {
                let Some(end) = scan_tag_end(xml, pos) else {
                    break;
                };
                pos = end + 1;
                continue;
            }
            if let Some(end) = scan_tag_end(xml, pos) {
                let tag_inside = &xml[pos + 1..end];
                if is_word_tag(
                    tag_inside.split(char::is_whitespace).next().unwrap_or(""),
                    "document",
                ) {
                    let mut patched = String::with_capacity(xml.len() + 80);
                    patched.push_str(&xml[..end]);
                    patched.push_str(&format!(" xmlns:w=\"{WORD_MAIN_NS}\""));
                    patched.push_str(&xml[end..]);
                    return patched;
                }
            }
            break;
        }
        pos += 1;
    }
    xml.to_owned()
}

fn find_body_open_end(xml: &str) -> Option<usize> {
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--") {
                let rel = xml[pos + 4..].find("-->")?;
                pos += 4 + rel + 3;
                continue;
            }
            if xml[pos..].starts_with("<?") {
                let rel = xml[pos + 2..].find("?>")?;
                pos += 2 + rel + 2;
                continue;
            }
            let end = scan_tag_end(xml, pos)?;
            let raw_inside = xml[pos + 1..end].trim();
            if !raw_inside.starts_with('/') && !raw_inside.ends_with('/') {
                let name = raw_inside
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap_or("");
                if is_word_tag(name, "body") {
                    return Some(end + 1);
                }
            }
            pos = end + 1;
        } else {
            pos = xml[pos..].find('<').map_or(bytes.len(), |rel| pos + rel);
        }
    }
    None
}

fn can_redline_paragraph_range(
    para: &ParsedParagraph,
    orig_xml: &str,
    start: usize,
    end: usize,
) -> bool {
    let overlapping: Vec<(usize, &ParsedRun)> = para
        .runs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.text_start < end && r.text_end > start)
        .collect();
    if overlapping.is_empty() {
        return false;
    }
    for &(_, run) in &overlapping {
        if run.in_container {
            return false;
        }
        if run
            .pieces
            .iter()
            .any(|p| matches!(p, RunPiece::Other { .. }))
        {
            return false;
        }
    }
    for pair in overlapping.windows(2) {
        let prev_idx = pair[0].0;
        let next_idx = pair[1].0;
        if next_idx != prev_idx + 1 {
            return false;
        }
        let gap = &orig_xml[pair[0].1.run_end..pair[1].1.run_start];
        if !gap.trim().is_empty() {
            return false;
        }
    }
    true
}

fn split_run_at_points(
    orig_run_idx: usize,
    run: &ParsedRun,
    orig_xml: &str,
    split_points: &BTreeSet<usize>,
) -> Result<Vec<AtomicRun>, CliError> {
    let has_other_pieces = run
        .pieces
        .iter()
        .any(|p| matches!(p, RunPiece::Other { .. }));
    let internal: Vec<usize> = split_points
        .iter()
        .copied()
        .filter(|&b| run.text_start < b && b < run.text_end)
        .collect();

    if internal.is_empty() {
        let normal_xml = orig_xml
            .get(run.run_start..run.run_end)
            .ok_or_else(|| {
                CliError::Validation("run byte offsets out of bounds in document.xml".to_owned())
            })?
            .to_owned();
        let deleted_xml = render_run_from_pieces(run, run.text_start, run.text_end, true, true)?;
        return Ok(vec![AtomicRun {
            orig_run_idx,
            text_start: run.text_start,
            text_end: run.text_end,
            normal_xml,
            deleted_xml,
            rpr_xml: run.rpr_xml.clone(),
            in_container: run.in_container,
            has_other_pieces,
        }]);
    }

    let mut boundaries = Vec::with_capacity(internal.len() + 2);
    boundaries.push(run.text_start);
    boundaries.extend(internal);
    boundaries.push(run.text_end);

    let mut out = Vec::with_capacity(boundaries.len() - 1);
    for (seg_idx, pair) in boundaries.windows(2).enumerate() {
        let seg_start = pair[0];
        let seg_end = pair[1];
        let include_other = seg_idx == 0;
        let normal_xml = render_run_from_pieces(run, seg_start, seg_end, false, include_other)?;
        let deleted_xml = render_run_from_pieces(run, seg_start, seg_end, true, include_other)?;
        out.push(AtomicRun {
            orig_run_idx,
            text_start: seg_start,
            text_end: seg_end,
            normal_xml,
            deleted_xml,
            rpr_xml: run.rpr_xml.clone(),
            in_container: run.in_container,
            has_other_pieces: include_other && has_other_pieces,
        });
    }
    Ok(out)
}

fn render_run_from_pieces(
    run: &ParsedRun,
    seg_start: usize,
    seg_end: usize,
    as_deleted: bool,
    include_other: bool,
) -> Result<String, CliError> {
    let mut xml = String::new();
    xml.push_str(&run.open_tag);
    if let Some(rpr) = &run.rpr_xml {
        xml.push_str(rpr);
    }
    for piece in &run.pieces {
        match piece {
            RunPiece::Text {
                decoded,
                para_byte_start,
                para_byte_end,
            } => {
                let ov_s = seg_start.max(*para_byte_start);
                let ov_e = seg_end.min(*para_byte_end);
                if ov_s < ov_e {
                    let rel_s = ov_s - *para_byte_start;
                    let rel_e = ov_e - *para_byte_start;
                    let slice = decoded.get(rel_s..rel_e).ok_or_else(|| {
                        CliError::Validation(
                            "UTF-8 boundary mismatch while splitting WordprocessingML run"
                                .to_owned(),
                        )
                    })?;
                    let escaped = sanitize_and_escape_xml(slice);
                    if as_deleted {
                        xml.push_str("<w:delText xml:space=\"preserve\">");
                        xml.push_str(&escaped);
                        xml.push_str("</w:delText>");
                    } else {
                        xml.push_str("<w:t xml:space=\"preserve\">");
                        xml.push_str(&escaped);
                        xml.push_str("</w:t>");
                    }
                }
            }
            RunPiece::Tab {
                raw_xml,
                para_byte_start,
            } => {
                if seg_start <= *para_byte_start && *para_byte_start < seg_end {
                    xml.push_str(raw_xml);
                }
            }
            RunPiece::Break {
                raw_xml,
                para_byte_start,
            } => {
                if seg_start <= *para_byte_start && *para_byte_start < seg_end {
                    xml.push_str(raw_xml);
                }
            }
            RunPiece::Other { raw_xml } => {
                if include_other {
                    xml.push_str(raw_xml);
                }
            }
        }
    }
    xml.push_str("</w:r>");
    Ok(xml)
}

fn render_replacement_runs(rpr_xml: Option<&str>, replacement: &str) -> String {
    let clean = sanitize_xml_chars(replacement);
    let rpr = rpr_xml.unwrap_or("");
    let mut inner = String::new();
    let lines: Vec<&str> = clean.split('\n').collect();
    for (l_idx, line) in lines.iter().enumerate() {
        if l_idx > 0 {
            inner.push_str("<w:br/>");
        }
        let line_clean = line.trim_end_matches('\r');
        let tab_parts: Vec<&str> = line_clean.split('\t').collect();
        for (t_idx, part) in tab_parts.iter().enumerate() {
            if t_idx > 0 {
                inner.push_str("<w:tab/>");
            }
            if !part.is_empty() || (lines.len() == 1 && tab_parts.len() == 1) {
                inner.push_str("<w:t xml:space=\"preserve\">");
                inner.push_str(&sanitize_and_escape_xml(part));
                inner.push_str("</w:t>");
            }
        }
    }
    format!("<w:r>{rpr}{inner}</w:r>")
}

fn rebuild_annotated_paragraph(
    para: &ParsedParagraph,
    orig_xml: &str,
    anns: &[ParagraphAnnotation],
) -> Result<String, CliError> {
    if para.runs.is_empty() {
        let mut out = String::new();
        out.push_str(&orig_xml[para.p_open_start..para.after_ppr_offset]);
        for ann in anns {
            out.push_str(&format!(
                "<w:commentRangeStart w:id=\"{}\"/><w:commentRangeEnd w:id=\"{}\"/><w:r><w:commentReference w:id=\"{}\"/></w:r>",
                ann.comment_id, ann.comment_id, ann.comment_id
            ));
        }
        out.push_str(&orig_xml[para.after_ppr_offset..para.p_close_end]);
        return Ok(out);
    }

    let mut split_points = BTreeSet::new();
    for ann in anns {
        split_points.insert(ann.byte_start);
        split_points.insert(ann.byte_end);
    }

    let mut atomic_runs = Vec::new();
    for (r_idx, run) in para.runs.iter().enumerate() {
        let parts = split_run_at_points(r_idx, run, orig_xml, &split_points)?;
        atomic_runs.extend(parts);
    }

    struct ResolvedSpan<'a> {
        ann: &'a ParagraphAnnotation,
        first_seg: usize,
        last_seg: usize,
    }

    let mut resolved = Vec::with_capacity(anns.len());
    for ann in anns {
        let matching: Vec<usize> = atomic_runs
            .iter()
            .enumerate()
            .filter(|(_, seg)| {
                seg.text_start < seg.text_end
                    && seg.text_start >= ann.byte_start
                    && seg.text_end <= ann.byte_end
            })
            .map(|(idx, _)| idx)
            .collect();
        if let (Some(&first_seg), Some(&last_seg)) = (matching.first(), matching.last()) {
            resolved.push(ResolvedSpan {
                ann,
                first_seg,
                last_seg,
            });
        } else {
            let last_seg = atomic_runs.len() - 1;
            resolved.push(ResolvedSpan {
                ann,
                first_seg: 0,
                last_seg,
            });
        }
    }

    // Ensure no non-redline comment boundary lands strictly inside an active <w:del>...</w:del> block.
    let redline_spans: Vec<(usize, usize)> = resolved
        .iter()
        .filter(|sp| sp.ann.redline.is_some())
        .map(|sp| (sp.first_seg, sp.last_seg))
        .collect();
    for sp in &mut resolved {
        if sp.ann.redline.is_none() {
            for &(rf, rl) in &redline_spans {
                if sp.first_seg <= rl && rf <= sp.last_seg {
                    sp.first_seg = sp.first_seg.min(rf);
                    sp.last_seg = sp.last_seg.max(rl);
                }
            }
        }
    }

    let mut out = String::new();
    let first_orig_start = para.runs[0].run_start;
    out.push_str(&orig_xml[para.p_open_start..first_orig_start]);

    let mut active_redline_end: Option<usize> = None;

    for (seg_idx, seg) in atomic_runs.iter().enumerate() {
        if seg_idx > 0 {
            let prev_orig = atomic_runs[seg_idx - 1].orig_run_idx;
            if seg.orig_run_idx > prev_orig {
                let gap =
                    &orig_xml[para.runs[prev_orig].run_end..para.runs[seg.orig_run_idx].run_start];
                out.push_str(gap);
            }
        }

        // Open comment ranges starting at seg_idx (outer/non-redline comments first, then redline comment).
        for sp in &resolved {
            if sp.first_seg == seg_idx && sp.ann.redline.is_none() {
                out.push_str(&format!(
                    "<w:commentRangeStart w:id=\"{}\"/>",
                    sp.ann.comment_id
                ));
            }
        }
        for sp in &resolved {
            if sp.first_seg == seg_idx
                && let Some(red) = &sp.ann.redline
                && !seg.in_container
                && !seg.has_other_pieces
            {
                out.push_str(&format!(
                    "<w:commentRangeStart w:id=\"{}\"/>",
                    sp.ann.comment_id
                ));
                out.push_str(&format!(
                    "<w:del w:id=\"{}\" w:author=\"{TOKSPUR_AUTHOR}\" w:date=\"{TOKSPUR_DATE_UTC}\">",
                    red.del_id
                ));
                active_redline_end = Some(sp.last_seg);
            } else if sp.first_seg == seg_idx && sp.ann.redline.is_some() {
                out.push_str(&format!(
                    "<w:commentRangeStart w:id=\"{}\"/>",
                    sp.ann.comment_id
                ));
            }
        }

        if active_redline_end.is_some() {
            out.push_str(&seg.deleted_xml);
        } else {
            out.push_str(&seg.normal_xml);
        }

        // Close active redline if ending at seg_idx, emitting <w:ins> before commentRangeEnd.
        if active_redline_end == Some(seg_idx) {
            out.push_str("</w:del>");
            active_redline_end = None;
            for sp in &resolved {
                if sp.last_seg == seg_idx
                    && let Some(red) = &sp.ann.redline
                {
                    let preserved_rpr = atomic_runs[sp.first_seg].rpr_xml.as_deref();
                    let ins_run = render_replacement_runs(preserved_rpr, &red.replacement);
                    out.push_str(&format!(
                        "<w:ins w:id=\"{}\" w:author=\"{TOKSPUR_AUTHOR}\" w:date=\"{TOKSPUR_DATE_UTC}\">{ins_run}</w:ins>",
                        red.ins_id
                    ));
                    out.push_str(&format!(
                        "<w:commentRangeEnd w:id=\"{}\"/><w:r><w:commentReference w:id=\"{}\"/></w:r>",
                        sp.ann.comment_id, sp.ann.comment_id
                    ));
                }
            }
        } else {
            for sp in &resolved {
                if sp.last_seg == seg_idx && sp.ann.redline.is_some() {
                    out.push_str(&format!(
                        "<w:commentRangeEnd w:id=\"{}\"/><w:r><w:commentReference w:id=\"{}\"/></w:r>",
                        sp.ann.comment_id, sp.ann.comment_id
                    ));
                }
            }
        }

        // Close non-redline comment ranges ending at seg_idx.
        for sp in &resolved {
            if sp.last_seg == seg_idx && sp.ann.redline.is_none() {
                out.push_str(&format!(
                    "<w:commentRangeEnd w:id=\"{}\"/><w:r><w:commentReference w:id=\"{}\"/></w:r>",
                    sp.ann.comment_id, sp.ann.comment_id
                ));
            }
        }
    }

    let last_orig_end = para.runs[para.runs.len() - 1].run_end;
    out.push_str(&orig_xml[last_orig_end..para.p_close_end]);
    Ok(out)
}

fn render_top_priorities_ooxml(
    priorities: &[PrioritySummaryRow],
    language: ReviewLanguage,
) -> String {
    let ja = language == ReviewLanguage::Japanese;
    let heading = if ja {
        "最優先修正事項"
    } else {
        "Top priorities"
    };
    let cols = if ja {
        ["順位", "指摘ID", "重要度 / 分類", "指摘事項", "修正案"]
    } else {
        [
            "Rank",
            "Finding",
            "Severity / Category",
            "Issue",
            "Proposed Replacement",
        ]
    };

    let mut xml = String::new();
    xml.push_str("<w:p><w:pPr><w:spacing w:before=\"120\" w:after=\"120\"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val=\"28\"/></w:rPr><w:t>");
    xml.push_str(&sanitize_and_escape_xml(heading));
    xml.push_str("</w:t></w:r></w:p>");

    xml.push_str(
        "<w:tbl><w:tblPr><w:tblW w:w=\"5000\" w:type=\"pct\"/><w:tblBorders>\
         <w:top w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"444444\"/>\
         <w:left w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"444444\"/>\
         <w:bottom w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"444444\"/>\
         <w:right w:val=\"single\" w:sz=\"6\" w:space=\"0\" w:color=\"444444\"/>\
         <w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BBBBBB\"/>\
         <w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"BBBBBB\"/>\
         </w:tblBorders></w:tblPr>",
    );

    xml.push_str("<w:tr>");
    for col in cols {
        xml.push_str(
            "<w:tc><w:tcPr><w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"EDEDED\"/></w:tcPr>\
             <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>",
        );
        xml.push_str(&sanitize_and_escape_xml(col));
        xml.push_str("</w:t></w:r></w:p></w:tc>");
    }
    xml.push_str("</w:tr>");

    for row in priorities {
        let rank_label = format!("#{}", row.rank);
        let finding_label = if row.verification_status.as_deref() == Some("inconclusive") {
            format!("{} [inconclusive]", row.id)
        } else {
            row.id.clone()
        };
        let sev_cat = format!("{} / {}", row.severity.to_ascii_uppercase(), row.category);

        xml.push_str("<w:tr>");
        for cell_text in [
            rank_label.as_str(),
            finding_label.as_str(),
            sev_cat.as_str(),
            row.issue.as_str(),
            row.replacement.as_str(),
        ] {
            xml.push_str("<w:tc><w:p><w:r><w:t xml:space=\"preserve\">");
            xml.push_str(&sanitize_and_escape_xml(cell_text));
            xml.push_str("</w:t></w:r></w:p></w:tc>");
        }
        xml.push_str("</w:tr>");
    }

    xml.push_str("</w:tbl><w:p/>");
    xml
}

// ============================================================================
// 4. `word/comments.xml`, `[Content_Types].xml`, `document.xml.rels` & ZIP Writer
// ============================================================================

fn format_verification_badge(status: &str) -> Option<&'static str> {
    match status {
        "supported" => Some("Supported"),
        "inconclusive" => Some("Inconclusive"),
        "disputed" => Some("[要確認] Disputed"),
        "pending" => Some("Pending"),
        _ => None,
    }
}

fn render_single_comment_xml(rec: &CommentRecord, language: ReviewLanguage) -> String {
    let ja = language == ReviewLanguage::Japanese;
    let f = &rec.finding;

    let mut header_parts = Vec::new();
    if let Some(rank) = f.priority_rank.filter(|&r| (1..=3).contains(&r)) {
        if ja {
            header_parts.push(format!("[最優先 #{rank}]"));
        } else {
            header_parts.push(format!("Top Priority #{rank}"));
        }
    }
    if let Some(sev) = &f.severity {
        header_parts.push(sev.to_ascii_uppercase());
    }
    if let Some(cat) = &f.category {
        header_parts.push(cat.clone());
    }
    if let Some(posture) = &f.posture {
        header_parts.push(posture.clone());
    }
    if let Some(v_status) = f.verification_status.as_deref()
        && let Some(badge) = format_verification_badge(v_status)
    {
        header_parts.push(badge.to_owned());
    }

    let header_line = if header_parts.is_empty() {
        format!("[{}]", f.id)
    } else {
        format!("[{}] {}", f.id, header_parts.join(" · "))
    };

    let mut xml = format!(
        "<w:comment w:id=\"{}\" w:author=\"{TOKSPUR_AUTHOR}\" w:date=\"{TOKSPUR_DATE_UTC}\" w:initials=\"{TOKSPUR_INITIALS}\">",
        rec.comment_id
    );

    xml.push_str("<w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">");
    xml.push_str(&sanitize_and_escape_xml(&header_line));
    xml.push_str("</w:t></w:r></w:p>");

    if f.kind == FindingKind::StockNote {
        for raw_line in f.issue.lines() {
            let line = raw_line.trim_end();
            if line.is_empty() {
                continue;
            }
            xml.push_str("<w:p><w:r><w:t xml:space=\"preserve\">");
            xml.push_str(&sanitize_and_escape_xml(line));
            xml.push_str("</w:t></w:r></w:p>");
        }
    } else {
        let issue_label = if ja { "指摘事項: " } else { "Issue: " };
        xml.push_str("<w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">");
        xml.push_str(issue_label);
        xml.push_str("</w:t></w:r><w:r><w:t xml:space=\"preserve\">");
        xml.push_str(&sanitize_and_escape_xml(&f.issue));
        xml.push_str("</w:t></w:r></w:p>");

        if !f.replacement.trim().is_empty() {
            let rep_label = if ja { "修正案: " } else { "Replacement: " };
            xml.push_str("<w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">");
            xml.push_str(rep_label);
            xml.push_str("</w:t></w:r><w:r><w:t xml:space=\"preserve\">");
            xml.push_str(&sanitize_and_escape_xml(&f.replacement));
            xml.push_str("</w:t></w:r></w:p>");
        }

        if let Some(reason) = &f.verification_reason
            && f.verification_status.as_deref() == Some("disputed")
        {
            let reason_label = if ja {
                "確認理由: "
            } else {
                "Verifier note: "
            };
            xml.push_str("<w:p><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">");
            xml.push_str(reason_label);
            xml.push_str("</w:t></w:r><w:r><w:t xml:space=\"preserve\">");
            xml.push_str(&sanitize_and_escape_xml(reason));
            xml.push_str("</w:t></w:r></w:p>");
        }

        for cit in &f.citations {
            let line = if cit.label.trim().is_empty() {
                format!("[{}] {}", cit.id, cit.quote)
            } else {
                format!("[{}] ({}) {}", cit.id, cit.label, cit.quote)
            };
            xml.push_str("<w:p><w:r><w:t xml:space=\"preserve\">");
            xml.push_str(&sanitize_and_escape_xml(&line));
            xml.push_str("</w:t></w:r></w:p>");
        }
    }

    xml.push_str("</w:comment>");
    xml
}

fn build_or_append_comments_xml(
    existing_xml: Option<&str>,
    records: &[CommentRecord],
    language: ReviewLanguage,
) -> Result<String, CliError> {
    let mut rendered_entries = String::new();
    for rec in records {
        rendered_entries.push_str(&render_single_comment_xml(rec, language));
    }

    if let Some(existing) = existing_xml {
        let ensured = ensure_word_namespace_comments(existing);
        if let Some(close_pos) = ensured
            .rfind("</w:comments>")
            .or_else(|| ensured.rfind("</comments>"))
        {
            let mut out = String::with_capacity(ensured.len() + rendered_entries.len());
            out.push_str(&ensured[..close_pos]);
            out.push_str(&rendered_entries);
            out.push_str(&ensured[close_pos..]);
            return Ok(out);
        }
        if let Some(self_close) = find_self_closing_root(&ensured, "comments") {
            let (tag_end, close_name) = self_close;
            let mut out = String::with_capacity(ensured.len() + rendered_entries.len() + 32);
            out.push_str(&ensured[..tag_end - 2]);
            out.push('>');
            out.push_str(&rendered_entries);
            out.push_str(&format!("</{close_name}>"));
            out.push_str(&ensured[tag_end..]);
            return Ok(out);
        }
        return Err(CliError::Validation(
            "existing word/comments.xml lacks a closing </w:comments> element".to_owned(),
        ));
    }

    Ok(format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <w:comments xmlns:w=\"{WORD_MAIN_NS}\">{rendered_entries}</w:comments>"
    ))
}

fn ensure_word_namespace_comments(xml: &str) -> String {
    if xml.contains("xmlns:w=") {
        return xml.to_owned();
    }
    if let Some(pos) = xml.find("<comments")
        && let Some(end) = scan_tag_end(xml, pos)
    {
        let mut out = String::with_capacity(xml.len() + 80);
        out.push_str(&xml[..end]);
        out.push_str(&format!(" xmlns:w=\"{WORD_MAIN_NS}\""));
        out.push_str(&xml[end..]);
        return out;
    }
    xml.to_owned()
}

fn find_self_closing_root(xml: &str, local_name: &str) -> Option<(usize, String)> {
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            if xml[pos..].starts_with("<!--")
                || xml[pos..].starts_with("<?")
                || xml[pos..].starts_with("<!")
            {
                let end = scan_tag_end(xml, pos)?;
                pos = end + 1;
                continue;
            }
            let end = scan_tag_end(xml, pos)?;
            let inside = xml[pos + 1..end].trim();
            if let Some(stripped) = inside.strip_suffix('/') {
                let name = stripped.split(char::is_whitespace).next().unwrap_or("");
                if name == local_name || is_word_tag(name, local_name) {
                    return Some((end + 1, name.to_owned()));
                }
            }
            break;
        }
        pos += 1;
    }
    None
}

fn patch_content_types_xml(existing: Option<&str>) -> Result<String, CliError> {
    let override_el = format!(
        "<Override PartName=\"/word/comments.xml\" ContentType=\"{COMMENTS_CONTENT_TYPE}\"/>"
    );
    let Some(xml) = existing else {
        return Ok(format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
             <Types xmlns=\"{CONTENT_TYPES_NS}\">\
             <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
             <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
             <Override PartName=\"/word/document.xml\" ContentType=\"{DOCUMENT_CONTENT_TYPE}\"/>\
             {override_el}</Types>"
        ));
    };

    if xml.to_ascii_lowercase().contains("/word/comments.xml") {
        return Ok(xml.to_owned());
    }

    if let Some(close_pos) = xml.rfind("</Types>") {
        let mut out = String::with_capacity(xml.len() + override_el.len());
        out.push_str(&xml[..close_pos]);
        out.push_str(&override_el);
        out.push_str(&xml[close_pos..]);
        return Ok(out);
    }
    if let Some((tag_end, close_name)) = find_self_closing_root(xml, "Types") {
        let mut out = String::with_capacity(xml.len() + override_el.len() + 16);
        out.push_str(&xml[..tag_end - 2]);
        out.push('>');
        out.push_str(&override_el);
        out.push_str(&format!("</{close_name}>"));
        out.push_str(&xml[tag_end..]);
        return Ok(out);
    }

    Err(CliError::Validation(
        "DOCX [Content_Types].xml lacks a closing </Types> element".to_owned(),
    ))
}

fn patch_document_rels_xml(existing: Option<&str>) -> Result<String, CliError> {
    let Some(xml) = existing else {
        return Ok(format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
             <Relationships xmlns=\"{PACKAGE_RELS_NS}\">\
             <Relationship Id=\"rIdTokspurComments\" Type=\"{COMMENTS_REL_TYPE}\" Target=\"comments.xml\"/>\
             </Relationships>"
        ));
    };

    if xml.contains(COMMENTS_REL_TYPE) {
        return Ok(xml.to_owned());
    }

    let mut rel_id = "rIdTokspurComments".to_owned();
    let mut suffix = 2u32;
    while xml.contains(&format!("\"{rel_id}\"")) || xml.contains(&format!("'{rel_id}'")) {
        rel_id = format!("rIdTokspurComments{suffix}");
        suffix = suffix.saturating_add(1);
    }
    let rel_el = format!(
        "<Relationship Id=\"{rel_id}\" Type=\"{COMMENTS_REL_TYPE}\" Target=\"comments.xml\"/>"
    );

    if let Some(close_pos) = xml.rfind("</Relationships>") {
        let mut out = String::with_capacity(xml.len() + rel_el.len());
        out.push_str(&xml[..close_pos]);
        out.push_str(&rel_el);
        out.push_str(&xml[close_pos..]);
        return Ok(out);
    }
    if let Some((tag_end, close_name)) = find_self_closing_root(xml, "Relationships") {
        let mut out = String::with_capacity(xml.len() + rel_el.len() + 24);
        out.push_str(&xml[..tag_end - 2]);
        out.push('>');
        out.push_str(&rel_el);
        out.push_str(&format!("</{close_name}>"));
        out.push_str(&xml[tag_end..]);
        return Ok(out);
    }

    Err(CliError::Validation(
        "DOCX word/_rels/document.xml.rels lacks a closing </Relationships> element".to_owned(),
    ))
}

struct OutgoingEntry {
    name: String,
    flags: u16,
    method: u16,
    mod_time: u16,
    mod_date: u16,
    crc32: u32,
    uncomp_size: u32,
    compressed: Vec<u8>,
}

impl OutgoingEntry {
    fn from_xml(
        name: &str,
        xml_bytes: &[u8],
        mod_time: u16,
        mod_date: u16,
    ) -> Result<Self, CliError> {
        let uncomp_size = u32::try_from(xml_bytes.len()).map_err(|_| {
            CliError::Validation(format!("generated DOCX part '{name}' overflows ZIP32 size"))
        })?;
        let compressed = deflate_raw_fixed(xml_bytes);
        let _comp_size = u32::try_from(compressed.len()).map_err(|_| {
            CliError::Validation(format!(
                "compressed DOCX part '{name}' overflows ZIP32 size"
            ))
        })?;
        Ok(Self {
            name: name.to_owned(),
            flags: 0x0800, // UTF-8 filename flag; bit 3 cleared
            method: 8,
            mod_time,
            mod_date,
            crc32: crc32_ieee(xml_bytes),
            uncomp_size,
            compressed,
        })
    }
}

fn assemble_output_docx_zip(
    source_members: &[ZipMember],
    document_xml: &[u8],
    comments_xml: &[u8],
    content_types_xml: &[u8],
    rels_xml: &[u8],
) -> Result<Vec<u8>, CliError> {
    let mut entries = Vec::with_capacity(source_members.len() + 3);
    let mut saw_content_types = false;
    let mut saw_comments = false;
    let mut saw_rels = false;

    // Ensure `[Content_Types].xml` appears first if we are synthesising it for a bare archive.
    if !source_members
        .iter()
        .any(|m| m.name == "[Content_Types].xml")
    {
        entries.push(OutgoingEntry::from_xml(
            "[Content_Types].xml",
            content_types_xml,
            0,
            0,
        )?);
        saw_content_types = true;
    }

    for m in source_members {
        match m.name.as_str() {
            "[Content_Types].xml" => {
                entries.push(OutgoingEntry::from_xml(
                    "[Content_Types].xml",
                    content_types_xml,
                    m.mod_time,
                    m.mod_date,
                )?);
                saw_content_types = true;
            }
            "word/document.xml" => {
                entries.push(OutgoingEntry::from_xml(
                    "word/document.xml",
                    document_xml,
                    m.mod_time,
                    m.mod_date,
                )?);
            }
            "word/comments.xml" => {
                entries.push(OutgoingEntry::from_xml(
                    "word/comments.xml",
                    comments_xml,
                    m.mod_time,
                    m.mod_date,
                )?);
                saw_comments = true;
            }
            "word/_rels/document.xml.rels" => {
                entries.push(OutgoingEntry::from_xml(
                    "word/_rels/document.xml.rels",
                    rels_xml,
                    m.mod_time,
                    m.mod_date,
                )?);
                saw_rels = true;
            }
            _ => {
                let uncomp_size = u32::try_from(m.decompressed.len()).map_err(|_| {
                    CliError::Validation("DOCX member uncompressed size overflows u32".to_owned())
                })?;
                entries.push(OutgoingEntry {
                    name: m.name.clone(),
                    flags: m.flags & !0x0008, // clear bit-3 deferred descriptor flag
                    method: m.method,
                    mod_time: m.mod_time,
                    mod_date: m.mod_date,
                    crc32: m.crc32,
                    uncomp_size,
                    compressed: m.compressed.clone(),
                });
            }
        }
    }

    if !saw_content_types {
        entries.push(OutgoingEntry::from_xml(
            "[Content_Types].xml",
            content_types_xml,
            0,
            0,
        )?);
    }
    if !saw_rels {
        entries.push(OutgoingEntry::from_xml(
            "word/_rels/document.xml.rels",
            rels_xml,
            0,
            0,
        )?);
    }
    if !saw_comments {
        entries.push(OutgoingEntry::from_xml(
            "word/comments.xml",
            comments_xml,
            0,
            0,
        )?);
    }

    let entry_count = u16::try_from(entries.len()).map_err(|_| {
        CliError::Validation("DOCX ZIP entry count exceeds 65535 ZIP32 limit".to_owned())
    })?;

    let mut zip = Vec::new();
    let mut local_offsets = Vec::with_capacity(entries.len());

    for entry in &entries {
        let local_offset = u32::try_from(zip.len()).map_err(|_| {
            CliError::Validation("output DOCX archive exceeds ZIP32 offset limit".to_owned())
        })?;
        local_offsets.push(local_offset);

        let name_bytes = entry.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            CliError::Validation("DOCX entry filename exceeds 65535 bytes".to_owned())
        })?;
        let comp_size = u32::try_from(entry.compressed.len()).map_err(|_| {
            CliError::Validation("DOCX compressed entry exceeds ZIP32 limit".to_owned())
        })?;

        // Clean 30-byte Local File Header
        zip.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed 2.0
        zip.extend_from_slice(&entry.flags.to_le_bytes());
        zip.extend_from_slice(&entry.method.to_le_bytes());
        zip.extend_from_slice(&entry.mod_time.to_le_bytes());
        zip.extend_from_slice(&entry.mod_date.to_le_bytes());
        zip.extend_from_slice(&entry.crc32.to_le_bytes());
        zip.extend_from_slice(&comp_size.to_le_bytes());
        zip.extend_from_slice(&entry.uncomp_size.to_le_bytes());
        zip.extend_from_slice(&name_len.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // local extra length = 0
        zip.extend_from_slice(name_bytes);
        zip.extend_from_slice(&entry.compressed);
    }

    let cd_offset = u32::try_from(zip.len()).map_err(|_| {
        CliError::Validation("output DOCX Central Directory offset exceeds ZIP32 limit".to_owned())
    })?;

    for (entry, &local_offset) in entries.iter().zip(&local_offsets) {
        let name_bytes = entry.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            CliError::Validation("DOCX entry filename exceeds 65535 bytes".to_owned())
        })?;
        let comp_size = u32::try_from(entry.compressed.len()).map_err(|_| {
            CliError::Validation("DOCX compressed entry exceeds ZIP32 limit".to_owned())
        })?;

        // 46-byte Central Directory Header
        zip.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
        zip.extend_from_slice(&20u16.to_le_bytes()); // version made by 2.0
        zip.extend_from_slice(&20u16.to_le_bytes()); // version needed 2.0
        zip.extend_from_slice(&entry.flags.to_le_bytes());
        zip.extend_from_slice(&entry.method.to_le_bytes());
        zip.extend_from_slice(&entry.mod_time.to_le_bytes());
        zip.extend_from_slice(&entry.mod_date.to_le_bytes());
        zip.extend_from_slice(&entry.crc32.to_le_bytes());
        zip.extend_from_slice(&comp_size.to_le_bytes());
        zip.extend_from_slice(&entry.uncomp_size.to_le_bytes());
        zip.extend_from_slice(&name_len.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes()); // extra len
        zip.extend_from_slice(&0u16.to_le_bytes()); // comment len
        zip.extend_from_slice(&0u16.to_le_bytes()); // disk number
        zip.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        zip.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        zip.extend_from_slice(&local_offset.to_le_bytes());
        zip.extend_from_slice(name_bytes);
    }

    let cd_end = u32::try_from(zip.len()).map_err(|_| {
        CliError::Validation("output DOCX EOCD offset exceeds ZIP32 limit".to_owned())
    })?;
    let cd_size = cd_end - cd_offset;

    // 22-byte End of Central Directory Record
    zip.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
    zip.extend_from_slice(&0u16.to_le_bytes()); // disk number
    zip.extend_from_slice(&0u16.to_le_bytes()); // CD start disk
    zip.extend_from_slice(&entry_count.to_le_bytes());
    zip.extend_from_slice(&entry_count.to_le_bytes());
    zip.extend_from_slice(&cd_size.to_le_bytes());
    zip.extend_from_slice(&cd_offset.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes()); // archive comment len = 0

    Ok(zip)
}
