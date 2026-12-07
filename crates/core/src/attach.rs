//! Text extraction from attached documents (PDF, DOCX, PPTX, XLSX) so a chat
//! can hand their content to a model. Text only: no OCR, no embedded images,
//! no formula evaluation.

use quick_xml::events::{BytesStart, Event};
use quick_xml::{Reader, XmlVersion};
use serde::Serialize;
use std::collections::HashMap;
use std::io::{Cursor, Read};
use zip::{result::ZipError, ZipArchive};

/// Largest file accepted.
pub const MAX_FILE_BYTES: usize = 32 * 1024 * 1024;
/// Extracted text is cut here and marked `truncated`.
pub const MAX_TEXT_CHARS: usize = 200_000;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Pdf,
    Docx,
    Pptx,
    Xlsx,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Extracted {
    pub name: String,
    pub kind: Kind,
    pub text: String,
    /// Characters in `text`.
    pub chars: usize,
    pub truncated: bool,
}

/// Displays as `<code>: <detail>`; the frontend translates by the code.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum AttachError {
    #[error("too_large: {0}")]
    TooLarge(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("no_text: {0}")]
    NoText(String),
    #[error("bad_file: {0}")]
    BadFile(String),
}

/// Cap on one zip entry and on the whole archive, measured on bytes actually
/// inflated: the sizes in a zip header are attacker-controlled.
const ZIP_CAP: u64 = 256 * 1024 * 1024;
/// Excel's last column (XFD); a cell reference beyond it is ignored.
const MAX_COL: usize = 16_384;

fn bad(m: impl Into<String>) -> AttachError {
    AttachError::BadFile(m.into())
}

/// Pull the text out of a PDF, DOCX, PPTX or XLSX file held in memory.
/// Synchronous and possibly slow: call it from a blocking thread.
pub fn extract(name: &str, bytes: &[u8]) -> Result<Extracted, AttachError> {
    extract_capped(name, bytes, ZIP_CAP)
}

fn extract_capped(name: &str, bytes: &[u8], cap: u64) -> Result<Extracted, AttachError> {
    if bytes.len() > MAX_FILE_BYTES {
        return Err(AttachError::TooLarge(format!("{} bytes, limit {MAX_FILE_BYTES}", bytes.len())));
    }
    let file_name = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let ext = file_name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
    let kind = match ext.as_str() {
        "pdf" => Kind::Pdf,
        "docx" => Kind::Docx,
        "pptx" => Kind::Pptx,
        "xlsx" => Kind::Xlsx,
        _ => return Err(AttachError::Unsupported(file_name.to_string())),
    };
    // Trust the content, not the extension alone.
    let magic_ok = match kind {
        Kind::Pdf => bytes[..bytes.len().min(1024)].windows(5).any(|w| w == b"%PDF-"),
        _ => bytes.starts_with(b"PK\x03\x04"),
    };
    if !magic_ok {
        return Err(bad(format!("{file_name} is not a valid {ext} file")));
    }
    let raw = if kind == Kind::Pdf {
        pdf_text(bytes)?
    } else {
        let mut z = Zip::open(bytes, cap)?;
        match kind {
            Kind::Docx => docx_text(&mut z)?,
            Kind::Pptx => pptx_text(&mut z)?,
            _ => xlsx_text(&mut z)?,
        }
    };
    finish(file_name, kind, &raw)
}

/// Tidy line endings and blank runs, reject empty results, enforce the length cap.
fn finish(name: &str, kind: Kind, raw: &str) -> Result<Extracted, AttachError> {
    let mut text = normalize(raw);
    if text.is_empty() {
        return Err(AttachError::NoText(name.to_string()));
    }
    let mut truncated = false;
    if let Some((i, _)) = text.char_indices().nth(MAX_TEXT_CHARS) {
        text.truncate(i);
        text.truncate(text.trim_end().len());
        truncated = true;
    }
    let chars = text.chars().count();
    Ok(Extracted { name: name.to_string(), kind, text, chars, truncated })
}

fn normalize(raw: &str) -> String {
    // A form feed separates pages in some extractors; other control characters are noise.
    let s: String = raw
        .replace("\r\n", "\n")
        .chars()
        .map(|c| if c == '\r' || c == '\x0c' { '\n' } else { c })
        .filter(|&c| !c.is_control() || c == '\n' || c == '\t')
        .collect();
    let mut out = String::with_capacity(s.len());
    let mut blanks = 0;
    for line in s.split('\n') {
        let l = line.trim_end();
        if l.is_empty() {
            blanks += 1;
            if blanks <= 2 {
                out.push('\n');
            }
        } else {
            blanks = 0;
            out.push_str(l);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

// ---------------------------------------------------------------- PDF

fn pdf_text(bytes: &[u8]) -> Result<String, AttachError> {
    // pdf-extract can panic on malformed input; a bad attachment must not take the app down.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pdf_extract::extract_text_from_mem_by_pages(bytes))) {
        // The whole-document call glues pages together; keep a blank line between them.
        // Fonts often map common characters to radical code points; put the ordinary ones back.
        Ok(Ok(pages)) => Ok(pages.join("\n\n").chars().map(crate::radicals::unify).collect()),
        Ok(Err(e)) => Err(bad(format!("pdf: {e}"))),
        Err(_) => Err(bad("pdf: could not be parsed")),
    }
}

// ---------------------------------------------------------------- zip + XML plumbing

/// A zip held in memory with a shared budget of inflated bytes. Nothing touches the disk.
struct Zip<'a> {
    z: ZipArchive<Cursor<&'a [u8]>>,
    cap: u64,
    left: u64,
}

impl<'a> Zip<'a> {
    fn open(bytes: &'a [u8], cap: u64) -> Result<Self, AttachError> {
        let z = ZipArchive::new(Cursor::new(bytes)).map_err(|e| bad(format!("zip: {e}")))?;
        Ok(Self { z, cap, left: cap })
    }

    fn names(&self) -> Vec<String> {
        self.z.file_names().filter_map(Result::ok).map(|n| n.into_owned()).collect()
    }

    /// `None` when the entry does not exist.
    fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, AttachError> {
        let e = match self.z.by_name(path) {
            Ok(e) => e,
            Err(ZipError::FileNotFound) => return Ok(None),
            Err(e) => return Err(bad(format!("{path}: {e}"))),
        };
        if e.size() > self.cap {
            return Err(bad(format!("{path}: entry too large")));
        }
        let mut buf = Vec::new();
        // One byte past the budget is enough to tell that it ran out.
        e.take(self.left + 1).read_to_end(&mut buf).map_err(|e| bad(format!("{path}: {e}")))?;
        if buf.len() as u64 > self.left {
            return Err(bad("archive expands beyond the size limit"));
        }
        self.left -= buf.len() as u64;
        Ok(Some(buf))
    }

    fn need(&mut self, path: &str) -> Result<Vec<u8>, AttachError> {
        self.read(path)?.ok_or_else(|| bad(format!("{path} is missing")))
    }
}

/// What the walker hands over; names are local (prefix removed).
enum Tok<'a> {
    Open(&'a BytesStart<'a>),
    Close(&'a str),
    Text(&'a str),
}

/// Stream an XML part as `Tok`s. Entities arrive already decoded; DTDs are never expanded.
fn walk(xml: &[u8], mut f: impl FnMut(Tok<'_>)) -> Result<(), AttachError> {
    let xml = xml.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(xml);
    let s = std::str::from_utf8(xml).map_err(|_| bad("xml is not UTF-8"))?;
    let mut r = Reader::from_str(s);
    loop {
        match r.read_event().map_err(|e| bad(format!("xml: {e}")))? {
            Event::Start(e) => f(Tok::Open(&e)),
            Event::Empty(e) => {
                f(Tok::Open(&e));
                f(Tok::Close(e.local_name().into_inner()));
            }
            Event::End(e) => f(Tok::Close(e.local_name().into_inner())),
            Event::Text(t) => f(Tok::Text(&t.xml10_content())),
            Event::CData(c) => f(Tok::Text(&c)),
            Event::GeneralRef(g) => {
                if let Ok(Some(c)) = g.resolve_char_ref() {
                    f(Tok::Text(c.encode_utf8(&mut [0; 4])));
                } else if let Some(s) = quick_xml::escape::resolve_predefined_entity(&g) {
                    f(Tok::Text(s));
                }
            }
            Event::Eof => return Ok(()),
            _ => {}
        }
    }
}

/// Attribute value by local name (`r:id` matches `id`).
fn attr(e: &BytesStart, key: &str) -> Option<String> {
    let a = e.attributes().flatten().find(|a| a.key.local_name().into_inner() == key)?;
    a.normalized_value(XmlVersion::Implicit1_0).ok().map(|v| v.into_owned())
}

// ---------------------------------------------------------------- DOCX

#[derive(Default)]
struct Docx {
    out: Vec<String>,
    /// Open paragraphs (a text box nests one inside another).
    paras: Vec<String>,
    /// Lines of each open table cell.
    cells: Vec<Vec<String>>,
    /// Cells of each open table row.
    rows: Vec<Vec<String>>,
    in_t: bool,
    /// Inside paragraph properties, where `w:tab` is a tab stop, not a tab character.
    ppr: u32,
    /// Inside `mc:Fallback`, which repeats what `mc:Choice` already said.
    skip: u32,
}

impl Docx {
    /// A finished line goes to the enclosing cell, or to the output at top level.
    fn line(&mut self, s: String) {
        match self.cells.last_mut() {
            Some(c) => c.push(s),
            None => self.out.push(s),
        }
    }

    fn push(&mut self, s: &str) {
        if let Some(p) = self.paras.last_mut() {
            p.push_str(s);
        }
    }

    fn tok(&mut self, t: Tok) {
        if self.skip > 0 {
            match t {
                Tok::Open(_) => self.skip += 1,
                Tok::Close(_) => self.skip -= 1,
                Tok::Text(_) => {}
            }
            return;
        }
        match t {
            Tok::Open(e) => match e.local_name().into_inner() {
                "Fallback" => self.skip = 1,
                "p" => self.paras.push(String::new()),
                "pPr" => self.ppr += 1,
                "t" => self.in_t = true,
                "tab" if self.ppr == 0 => self.push("\t"),
                "br" | "cr" => self.push("\n"),
                "tc" => self.cells.push(Vec::new()),
                "tr" => self.rows.push(Vec::new()),
                _ => {}
            },
            Tok::Close(n) => match n {
                "p" => {
                    if let Some(p) = self.paras.pop() {
                        self.line(p);
                    }
                }
                "pPr" => self.ppr = self.ppr.saturating_sub(1),
                "t" => self.in_t = false,
                "tc" => {
                    if let Some(c) = self.cells.pop() {
                        let s = c.iter().filter(|l| !l.trim().is_empty()).cloned().collect::<Vec<_>>().join(" ");
                        if let Some(r) = self.rows.last_mut() {
                            r.push(s.replace('\n', " "));
                        }
                    }
                }
                "tr" => {
                    if let Some(r) = self.rows.pop() {
                        self.line(r.join("\t"));
                    }
                }
                _ => {}
            },
            Tok::Text(s) => {
                if self.in_t {
                    self.push(s);
                }
            }
        }
    }
}

fn docx_text(z: &mut Zip) -> Result<String, AttachError> {
    let xml = z.need("word/document.xml")?;
    let mut d = Docx::default();
    walk(&xml, |t| d.tok(t))?;
    Ok(d.out.join("\n"))
}

// ---------------------------------------------------------------- PPTX

fn pptx_text(z: &mut Zip) -> Result<String, AttachError> {
    let mut slides: Vec<(u32, String)> = z
        .names()
        .into_iter()
        .filter_map(|n| {
            let i = n.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?.parse().ok()?;
            Some((i, n))
        })
        .collect();
    if slides.is_empty() {
        return Err(bad("no slides found"));
    }
    slides.sort();
    let (mut out, mut any) = (String::new(), false);
    for (n, path) in slides {
        let xml = z.need(&path)?;
        let (mut lines, mut cur, mut in_t, mut skip) = (Vec::<String>::new(), String::new(), false, 0u32);
        walk(&xml, |t| {
            if skip > 0 {
                match t {
                    Tok::Open(_) => skip += 1,
                    Tok::Close(_) => skip -= 1,
                    Tok::Text(_) => {}
                }
                return;
            }
            match t {
                Tok::Open(e) => match e.local_name().into_inner() {
                    "Fallback" => skip = 1,
                    "p" => cur.clear(),
                    "t" => in_t = true,
                    "br" => cur.push('\n'),
                    _ => {}
                },
                Tok::Close("p") => lines.push(std::mem::take(&mut cur)),
                Tok::Close("t") => in_t = false,
                Tok::Text(s) if in_t => cur.push_str(s),
                _ => {}
            }
        })?;
        any |= lines.iter().any(|l| !l.trim().is_empty());
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("## Slide {n}\n{}", lines.join("\n")));
    }
    // Headers alone are not content.
    Ok(if any { out } else { String::new() })
}

// ---------------------------------------------------------------- XLSX

/// Join all text runs of each `<si>` (rich text included), leaving out phonetic guides.
fn shared_strings(xml: &[u8]) -> Result<Vec<String>, AttachError> {
    let (mut out, mut cur, mut in_t, mut rph) = (Vec::new(), String::new(), false, 0u32);
    walk(xml, |t| match t {
        Tok::Open(e) => match e.local_name().into_inner() {
            "si" => cur.clear(),
            "t" => in_t = true,
            "rPh" => rph += 1,
            _ => {}
        },
        Tok::Close("si") => out.push(std::mem::take(&mut cur)),
        Tok::Close("t") => in_t = false,
        Tok::Close("rPh") => rph = rph.saturating_sub(1),
        Tok::Text(s) if in_t && rph == 0 => cur.push_str(s),
        _ => {}
    })?;
    Ok(out)
}

/// Resolve a relationship target against the part that holds it, collapsing `.` and `..`.
fn resolve(base: &str, target: &str) -> String {
    let joined = match target.strip_prefix('/') {
        Some(t) => t.to_string(),
        None => format!("{base}/{target}"),
    };
    let mut parts: Vec<&str> = Vec::new();
    for p in joined.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// Sheets as (name, part path) in workbook order.
fn sheet_list(z: &mut Zip) -> Result<Vec<(String, String)>, AttachError> {
    let names = z.names();
    let mut out = Vec::new();
    if let (Some(wb), Some(rels)) = (z.read("xl/workbook.xml")?, z.read("xl/_rels/workbook.xml.rels")?) {
        let mut sheets = Vec::new();
        walk(&wb, |t| {
            if let Tok::Open(e) = t {
                if e.local_name().into_inner() == "sheet" {
                    sheets.push((attr(e, "name"), attr(e, "id")));
                }
            }
        })?;
        let mut targets = HashMap::new();
        walk(&rels, |t| {
            if let Tok::Open(e) = t {
                if e.local_name().into_inner() == "Relationship" {
                    // Chart sheets and the like are not worksheets.
                    let is_sheet = attr(e, "Type").is_none_or(|t| t.ends_with("/worksheet"));
                    if let (true, Some(id), Some(tg)) = (is_sheet, attr(e, "Id"), attr(e, "Target")) {
                        targets.insert(id, tg);
                    }
                }
            }
        })?;
        for (i, (name, rid)) in sheets.into_iter().enumerate() {
            let Some(path) = rid.and_then(|r| targets.get(&r)).map(|t| resolve("xl", t)) else { continue };
            if names.contains(&path) {
                out.push((name.unwrap_or_else(|| format!("Sheet {}", i + 1)), path));
            }
        }
    }
    if out.is_empty() {
        let mut found: Vec<(u32, String)> = names
            .into_iter()
            .filter_map(|n| {
                let i = n.strip_prefix("xl/worksheets/sheet")?.strip_suffix(".xml")?.parse().ok()?;
                Some((i, n))
            })
            .collect();
        found.sort();
        out = found.into_iter().map(|(i, p)| (format!("Sheet {i}"), p)).collect();
    }
    if out.is_empty() {
        return Err(bad("no worksheets found"));
    }
    Ok(out)
}

/// `C5` / `AB12` to a zero-based column; `None` when it is not a plausible reference.
fn col_index(r: &str) -> Option<usize> {
    let letters: Vec<u8> = r.bytes().take_while(u8::is_ascii_alphabetic).collect();
    if letters.is_empty() || letters.len() > 3 {
        return None;
    }
    let n = letters.iter().fold(0usize, |a, c| a * 26 + (c.to_ascii_uppercase() - b'A') as usize + 1);
    (n <= MAX_COL).then(|| n - 1)
}

/// Tabs and line breaks would shift the columns of a text table.
fn flat(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

#[derive(Default)]
struct Sheet {
    lines: Vec<String>,
    row: Vec<String>,
    /// Column of the next cell without a usable reference.
    next: usize,
    col: usize,
    ty: String,
    v: String,
    is: String,
    in_v: bool,
    in_t: bool,
    rph: u32,
}

impl Sheet {
    fn tok(&mut self, t: Tok, shared: &[String]) {
        match t {
            Tok::Open(e) => match e.local_name().into_inner() {
                "row" => {
                    self.row.clear();
                    self.next = 0;
                }
                "c" => {
                    self.col = attr(e, "r").and_then(|r| col_index(&r)).unwrap_or(self.next);
                    self.ty = attr(e, "t").unwrap_or_default();
                    self.v.clear();
                    self.is.clear();
                }
                "v" => self.in_v = true,
                "t" => self.in_t = true,
                "rPh" => self.rph += 1,
                _ => {}
            },
            Tok::Close(n) => match n {
                "v" => self.in_v = false,
                "t" => self.in_t = false,
                "rPh" => self.rph = self.rph.saturating_sub(1),
                "c" => {
                    let val = match self.ty.as_str() {
                        "s" => self.v.trim().parse::<usize>().ok().and_then(|i| shared.get(i)).cloned().unwrap_or_default(),
                        "inlineStr" => self.is.clone(),
                        "b" => match self.v.trim() {
                            "1" => "TRUE".to_string(),
                            "0" => "FALSE".to_string(),
                            o => o.to_string(),
                        },
                        _ => self.v.clone(),
                    };
                    if self.col < MAX_COL {
                        if self.row.len() <= self.col {
                            self.row.resize(self.col + 1, String::new());
                        }
                        self.row[self.col] = flat(&val);
                    }
                    self.next = self.col + 1;
                }
                "row" => {
                    while self.row.last().is_some_and(|c| c.trim().is_empty()) {
                        self.row.pop();
                    }
                    if !self.row.is_empty() {
                        self.lines.push(self.row.join("\t"));
                    }
                }
                _ => {}
            },
            Tok::Text(s) => {
                if self.in_v {
                    self.v.push_str(s);
                } else if self.in_t && self.rph == 0 {
                    self.is.push_str(s);
                }
            }
        }
    }
}

fn xlsx_text(z: &mut Zip) -> Result<String, AttachError> {
    let shared = match z.read("xl/sharedStrings.xml")? {
        Some(x) => shared_strings(&x)?,
        None => Vec::new(),
    };
    let (mut out, mut any) = (String::new(), false);
    for (name, path) in sheet_list(z)? {
        let xml = z.need(&path)?;
        let mut s = Sheet::default();
        walk(&xml, |t| s.tok(t, &shared))?;
        any |= !s.lines.is_empty();
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("## {}\n{}", flat(&name), s.lines.join("\n")));
    }
    // Headers alone are not content.
    Ok(if any { out } else { String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const W: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;
    const A: &str = r#"xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main""#;
    const S: &str = r#"xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships""#;

    fn zipf(files: &[(&str, &str)]) -> Vec<u8> {
        let mut w = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let o = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (n, c) in files {
            w.start_file(*n, o).unwrap();
            w.write_all(c.as_bytes()).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    fn docx(body: &str) -> Vec<u8> {
        zipf(&[("word/document.xml", &format!(r#"<?xml version="1.0"?><w:document {W}><w:body>{body}</w:body></w:document>"#))])
    }

    fn slide(paras: &[&str]) -> String {
        let ps: String = paras.iter().map(|p| format!("<a:p><a:r><a:t>{p}</a:t></a:r></a:p>")).collect();
        format!(r#"<p:sld {A} xmlns:p="x"><p:cSld><p:spTree><p:sp><p:txBody>{ps}</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#)
    }

    /// One-page-per-string PDF with a correct xref table.
    fn pdf(pages: &[&str]) -> Vec<u8> {
        let n = pages.len();
        let kids = (0..n).map(|i| format!("{} 0 R", 4 + 2 * i)).collect::<Vec<_>>().join(" ");
        let mut objs = vec![
            "<</Type/Catalog/Pages 2 0 R>>".to_string(),
            format!("<</Type/Pages/Kids[{kids}]/Count {n}>>"),
            "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_string(),
        ];
        for (i, t) in pages.iter().enumerate() {
            objs.push(format!("<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {} 0 R/Resources<</Font<</F1 3 0 R>>>>>>", 5 + 2 * i));
            let s = format!("BT /F1 24 Tf 72 700 Td ({t}) Tj ET");
            objs.push(format!("<</Length {}>>\nstream\n{s}\nendstream", s.len()));
        }
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offs = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offs.push(out.len());
            out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
        for o in offs {
            out.extend(format!("{o:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
        out
    }

    /// Workbook with sheets listed in the opposite order of their file numbers; `pad` bloats parts.
    fn xlsx(pad: usize) -> Vec<u8> {
        let pad = format!("<!--{}-->", "x".repeat(pad));
        let wb = format!(
            r#"<workbook {S}><sheets><sheet name="Data" sheetId="1" r:id="rId2"/><sheet name="Extra &amp; More" sheetId="2" r:id="rId1"/></sheets>{pad}</workbook>"#
        );
        let rels = r#"<Relationships xmlns="r"><Relationship Id="rId1" Type="http://x/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://x/relationships/worksheet" Target="/xl/worksheets/sheet2.xml"/><Relationship Id="rId3" Type="http://x/relationships/styles" Target="styles.xml"/></Relationships>"#;
        let sst = format!(
            r#"<sst {S}><si><t>Name</t></si><si><r><t>Al</t></r><r><t>ice</t></r><rPh sb="0" eb="1"><t>IGNORED</t></rPh></si></sst>"#
        );
        let s1 = format!(r#"<worksheet {S}><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>x</t></is></c></row></sheetData>{pad}</worksheet>"#);
        let s2 = format!(
            r#"<worksheet {S}><sheetData>
<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
<row r="2"><c r="A2"><v>42</v></c><c r="C2" t="inlineStr"><is><r><t>in</t></r><r><t>line</t></r></is></c></row>
<row r="3"/>
<row r="4"><c r="A4" t="b"><v>1</v></c><c r="B4" t="b"><v>0</v></c></row>
<row r="5"><c r="A5"/><c r="B5" t="str"><v></v></c></row>
</sheetData></worksheet>"#
        );
        zipf(&[("xl/workbook.xml", &wb), ("xl/_rels/workbook.xml.rels", rels), ("xl/sharedStrings.xml", &sst), ("xl/worksheets/sheet1.xml", &s1), ("xl/worksheets/sheet2.xml", &s2)])
    }

    fn is_bad<T: std::fmt::Debug>(r: Result<T, AttachError>) -> bool {
        matches!(r, Err(AttachError::BadFile(_)))
    }

    #[test]
    fn docx_paragraphs_table_entities() {
        let body = r#"<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr><w:r><w:t>Tom &amp; Jerry</w:t></w:r><w:r><w:tab/><w:t xml:space="preserve"> x</w:t></w:r><w:r><w:br/><w:t>next &#x4E2D;</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>B1</w:t></w:r></w:p><w:p><w:r><w:t>B1b</w:t></w:r></w:p></w:tc></w:tr>
<w:tr><w:tc><w:p><w:r><w:t>A2</w:t></w:r></w:p></w:tc><w:tc><w:p/></w:tc><w:tc><w:p><w:r><w:t>C2</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
<mc:AlternateContent xmlns:mc="m"><mc:Choice><w:p><w:r><w:t>box</w:t></w:r></w:p></mc:Choice><mc:Fallback><w:p><w:r><w:t>box</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent>
<w:p><w:r><w:t>after</w:t></w:r></w:p>"#;
        let r = extract("report.DOCX", &docx(body)).unwrap();
        assert_eq!(r.kind, Kind::Docx);
        assert_eq!(r.text, "Tom & Jerry\t x\nnext 中\nA1\tB1 B1b\nA2\t\tC2\nbox\nafter");
        assert_eq!(r.chars, r.text.chars().count());
        assert!(!r.truncated);
    }

    #[test]
    fn pptx_slides_in_numeric_order() {
        let z = zipf(&[
            ("ppt/slides/slide10.xml", &slide(&["Ten"])),
            ("ppt/slides/slide1.xml", &slide(&["One"])),
            ("ppt/slides/slide2.xml", &slide(&["Two A", "Two B"])),
            ("ppt/slides/_rels/slide1.xml.rels", "<x/>"),
            ("ppt/notesSlides/notesSlide1.xml", &slide(&["Notes"])),
        ]);
        let r = extract("deck.pptx", &z).unwrap();
        assert_eq!(r.kind, Kind::Pptx);
        assert_eq!(r.text, "## Slide 1\nOne\n\n## Slide 2\nTwo A\nTwo B\n\n## Slide 10\nTen");
    }

    #[test]
    fn xlsx_sheets_columns_and_values() {
        let r = extract("book.xlsx", &xlsx(0)).unwrap();
        assert_eq!(r.kind, Kind::Xlsx);
        assert_eq!(r.text, "## Data\nName\tAlice\n42\t\tinline\nTRUE\tFALSE\n\n## Extra & More\nx");
    }

    #[test]
    fn xlsx_without_rels_falls_back_to_file_order() {
        let sheet = |v: &str| format!(r#"<worksheet {S}><sheetData><row><c><v>{v}</v></c><c><v>2</v></c></row></sheetData></worksheet>"#);
        let z = zipf(&[("xl/worksheets/sheet10.xml", &sheet("ten")), ("xl/worksheets/sheet2.xml", &sheet("two"))]);
        let r = extract("a.xlsx", &z).unwrap();
        assert_eq!(r.text, "## Sheet 2\ntwo\t2\n\n## Sheet 10\nten\t2");
    }

    #[test]
    fn pdf_text_and_pages() {
        let r = extract("a.pdf", &pdf(&["Hello OpenModel"])).unwrap();
        assert_eq!(r.kind, Kind::Pdf);
        assert!(r.text.contains("Hello OpenModel"), "{:?}", r.text);
        let r = extract("a.pdf", &pdf(&["First page", "Second page"])).unwrap();
        let (a, b) = (r.text.find("First page").unwrap(), r.text.find("Second page").unwrap());
        assert!(a < b && r.text[a..b].contains("\n\n"), "{:?}", r.text);
    }

    #[test]
    fn rejects_by_extension_magic_and_corruption() {
        assert!(matches!(extract("a.txt", b"hello"), Err(AttachError::Unsupported(_))));
        assert!(matches!(extract("noext", b"hello"), Err(AttachError::Unsupported(_))));
        assert!(matches!(extract("a.doc", &docx("")), Err(AttachError::Unsupported(_))));
        // Right extension, wrong content.
        assert!(is_bad(extract("a.docx", &pdf(&["x"]))));
        assert!(is_bad(extract("a.pdf", &docx(""))));
        assert!(is_bad(extract("a.xlsx", b"")));
        // Magic fine, archive broken.
        assert!(is_bad(extract("a.pptx", b"PK\x03\x04 not really a zip")));
        let mut cut = docx("<w:p><w:r><w:t>hi</w:t></w:r></w:p>");
        cut.truncate(cut.len() / 2);
        assert!(is_bad(extract("a.docx", &cut)));
        // A zip that is not an Office document.
        assert!(is_bad(extract("a.docx", &zipf(&[("x.txt", "hi")]))));
        assert!(is_bad(extract("a.pptx", &zipf(&[("x.txt", "hi")]))));
        assert!(is_bad(extract("a.xlsx", &zipf(&[("x.txt", "hi")]))));
        // Malformed XML inside.
        assert!(is_bad(extract("a.docx", &zipf(&[("word/document.xml", "<w:p><w:t>oops</w:p>")]))));
    }

    #[test]
    fn garbage_pdf_is_bad_file() {
        assert!(is_bad(extract("a.pdf", b"%PDF-1.7\nthis is not a pdf at all")));
        let mut broken = pdf(&["Hello"]);
        let n = broken.len();
        broken.truncate(n / 2);
        broken.extend(std::iter::repeat_n(0xFFu8, 300));
        // Either outcome is fine; what matters is that it returns instead of panicking.
        let _ = extract("a.pdf", &broken);
    }

    #[test]
    fn too_large() {
        let big = vec![0u8; MAX_FILE_BYTES + 1];
        assert!(matches!(extract("a.pdf", &big), Err(AttachError::TooLarge(_))));
        // The size check comes before the extension check.
        assert!(matches!(extract("a.txt", &big), Err(AttachError::TooLarge(_))));
    }

    #[test]
    fn no_text() {
        assert!(matches!(extract("a.docx", &docx("<w:p/><w:p><w:r><w:t>  </w:t></w:r></w:p>")), Err(AttachError::NoText(_))));
        assert!(matches!(extract("a.pptx", &zipf(&[("ppt/slides/slide1.xml", &slide(&[]))])), Err(AttachError::NoText(_))));
        assert!(matches!(extract("a.pdf", &pdf(&[""])), Err(AttachError::NoText(_))));
        let z = zipf(&[("xl/worksheets/sheet1.xml", &format!(r#"<worksheet {S}><sheetData><row><c r="A1"/></row></sheetData></worksheet>"#))]);
        assert!(matches!(extract("a.xlsx", &z), Err(AttachError::NoText(_))));
    }

    #[test]
    fn truncates_on_char_boundary() {
        // Three bytes per char: a byte-based cut would split one.
        let body = format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "漢".repeat(MAX_TEXT_CHARS + 50));
        let r = extract("a.docx", &docx(&body)).unwrap();
        assert!(r.truncated);
        assert_eq!(r.chars, MAX_TEXT_CHARS);
        assert_eq!(r.text.chars().count(), MAX_TEXT_CHARS);
        // Exactly at the limit is not truncated.
        let body = format!("<w:p><w:r><w:t>{}</w:t></w:r></w:p>", "漢".repeat(MAX_TEXT_CHARS));
        let r = extract("a.docx", &docx(&body)).unwrap();
        assert!(!r.truncated && r.chars == MAX_TEXT_CHARS);
    }

    #[test]
    fn zip_budget_is_enforced() {
        // One entry whose declared size is already over the cap.
        let big = docx(&format!("<w:p><w:r><w:t>a</w:t></w:r></w:p><!--{}-->", "x".repeat(50_000)));
        assert!(is_bad(extract_capped("a.docx", &big, 10_000)));
        assert!(extract_capped("a.docx", &big, 100_000).is_ok());
        // Each part fits the cap, but together they inflate past the shared budget.
        let x = xlsx(6_000);
        assert!(is_bad(extract_capped("a.xlsx", &x, 10_000)));
        assert!(extract_capped("a.xlsx", &x, 100_000).is_ok());
    }

    #[test]
    fn name_is_file_name_only() {
        let r = extract(r"C:\Users\me\docs/Plan.docx", &docx("<w:p><w:r><w:t>x</w:t></w:r></w:p>")).unwrap();
        assert_eq!(r.name, "Plan.docx");
    }

    #[test]
    fn normalizes_whitespace() {
        assert_eq!(normalize("a  \r\nb\r\n\r\n\r\n\r\n\r\nc\x00\x0cd\n"), "a\nb\n\n\nc\nd");
    }

    #[test]
    fn error_display_starts_with_code() {
        assert!(AttachError::TooLarge("x".into()).to_string().starts_with("too_large: "));
        assert!(AttachError::Unsupported("x".into()).to_string().starts_with("unsupported: "));
        assert!(AttachError::NoText("x".into()).to_string().starts_with("no_text: "));
        assert!(AttachError::BadFile("x".into()).to_string().starts_with("bad_file: "));
    }
}
