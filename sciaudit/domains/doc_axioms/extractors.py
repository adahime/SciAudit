"""Document & Static Appendix Extractors (`sciaudit_doc_axioms.extractors`).

Extracts column-isolated, footnote-cleaned `TextSegment` units from:
  - `.pdf`: Column-projected `pdftotext -layout` (fast C++ Poppler) with pure-Python
    `pdfplumber` (bounding-box `x0/x1` + superscript font-size filter) and `pypdf` fallbacks.
  - `.xml` / `.nxml` / `.jats`: PubMed / PMC / JATS XML with `<sup>` & `<xref>` footnote
    stripping and per-column `<table-wrap>` header projection.
  - `.docx`: Word manuscripts & NIHMS supplementary eTables via stdlib `zipfile` + OpenXML
    (`<w:vertAlign w:val="superscript"/>` stripped cleanly).
  - `.html` / `.htm`: Publisher full-text HTML paragraphs & `<table>` cells via stdlib `html.parser`.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import importlib
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import xml.etree.ElementTree as ET
import zipfile

SUPPORTED_DOC_EXTS: frozenset[str] = frozenset(
    {".pdf", ".xml", ".nxml", ".jats", ".docx", ".html", ".htm"}
)

_TABLE_TITLE_RE = re.compile(
    r"^(?:e?Table\s+[A-Za-z0-9.\-]+|Supplementary\s+Table\s+[A-Za-z0-9.\-]+|Table\s+S[0-9A-Za-z.\-]+)",
    re.I,
)
_HEADER_CUE_RE = re.compile(
    r"\b(9[059](?:\.\d+)?%\s*(?:CI|CrI|UI)s?|confidence\s+intervals?|AUROC|AUC|C[- ]statistic|C[- ]index|"
    r"Sensitivity|Specificity|PPV|NPV|predictive\s+value|Hazard\s+ratio|Odds\s+ratio|"
    r"Risk\s+ratio|Relative\s+risk|\bHR\b|\bOR\b|\bRR\b|No\.\s*\(%\)|n\s*\(%\)|Observed\s+risk)\b",
    re.I,
)
_DATA_VALUE_CUE_RE = re.compile(r"-?\d+[.·]\d+%?\s*[\(\[]|\d+\s*/\s*\d+(?:\s+[A-Za-z\-]+){0,3}\s*[\(\[]")


@dataclass(slots=True)
class TextSegment:
    """Single isolated prose paragraph or table cell with its vertically projected header context."""

    location: str
    text: str
    header_context: str = ""
    row_stub: str = ""


def normalize_medical_typography(text: str) -> str:
    """Normalize publisher typography without corrupting range separators or signs."""
    if not text:
        return ""
    # 1. The Lancet midline decimal dot: `0·84` -> `0.84`
    s = re.sub(r"(?<=\d)[·⋅‧∙](?=\d)", ".", text)
    # 2. Thin / figure / non-breaking spaces used as thousand separators (`14\u2009200` -> `14,200`)
    s = re.sub(r"(?<=\d)[\u00a0\u2000-\u200b\u202f](?=\d{3}(?!\d))", ",", s)
    # 3. Unicode minus `\u2212` -> ASCII `-`
    s = s.replace("\u2212", "-")
    return s


# =============================================================================
# 1. JATS / PMC / PUBMED XML EXTRACTOR (`.xml`, `.nxml`, `.jats`)
# =============================================================================

def _strip_xml_superscripts(elem: ET.Element) -> None:
    """Remove `<sup>` and footnote/citation `<xref>` elements in-place before text extraction."""
    for parent in elem.iter():
        to_remove = []
        for child in list(parent):
            tag = child.tag.split("}")[-1].lower()
            rtype = (child.attrib.get("ref-type") or "").lower()
            if tag == "sup" or (tag == "xref" and rtype in {"fn", "table-fn", "bibr", "aff"}):
                to_remove.append(child)
        for child in to_remove:
            tail = child.tail or ""
            children_now = list(parent)
            idx = children_now.index(child)
            if idx > 0:
                prev = children_now[idx - 1]
                prev.tail = (prev.tail or "") + (" " + tail if tail else "")
            else:
                parent.text = (parent.text or "") + (" " + tail if tail else "")
            parent.remove(child)


def _expand_xml_header_row(tr: ET.Element) -> list[str]:
    cols: list[str] = []
    for cell in list(tr):
        txt = re.sub(r"\s+", " ", "".join(cell.itertext())).strip()
        try:
            span = max(1, int(cell.attrib.get("colspan") or 1))
        except ValueError:
            span = 1
        cols.extend([txt] * span)
    return cols


def extract_xml_segments(path: Path) -> list[TextSegment]:
    segments: list[TextSegment] = []
    raw_txt = path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(raw_txt)
    _strip_xml_superscripts(root)

    # Abstract paragraphs
    for idx, ab in enumerate(root.findall(".//abstract//p") + root.findall(".//AbstractText"), 1):
        txt = re.sub(r"\s+", " ", "".join(ab.itertext())).strip()
        if len(txt) >= 12:
            segments.append(TextSegment(location=f"abstract_p{idx}", text=txt))

    # Body paragraphs
    for idx, p_el in enumerate(root.findall(".//body//p"), 1):
        txt = re.sub(r"\s+", " ", "".join(p_el.itertext())).strip()
        if len(txt) >= 12:
            segments.append(TextSegment(location=f"body_p{idx}", text=txt))

    # Structured `<table-wrap>` tables (strict per-column header projection!)
    for t_idx, tw in enumerate(root.findall(".//table-wrap"), 1):
        lbl_el = tw.find("label")
        cap_el = tw.find("caption")
        lbl = re.sub(r"\s+", " ", "".join(lbl_el.itertext())).strip() if lbl_el is not None else f"Table_{t_idx}"
        cap = re.sub(r"\s+", " ", "".join(cap_el.itertext())).strip()[:220] if cap_el is not None else ""

        hdr_rows = [_expand_xml_header_row(tr) for tr in tw.findall(".//thead/tr")]
        max_cols = max((len(r) for r in hdr_rows), default=0)
        col_headers: list[str] = []
        for c_i in range(max_cols):
            parts = []
            for r in hdr_rows:
                if c_i < len(r) and r[c_i] and (not parts or parts[-1] != r[c_i]):
                    parts.append(r[c_i])
            col_headers.append(" / ".join(parts))

        active_section_stub = ""
        for r_idx, tr in enumerate(tw.findall(".//tbody/tr"), 1):
            cells = _expand_xml_header_row(tr)
            non_empty = [c for c in cells if c]
            if not non_empty:
                continue
            # Single-cell section subheader row inside tbody (e.g. `C statistic`, `D statistic`, `Observed/Expected`)
            if len(non_empty) == 1 and not _DATA_VALUE_CUE_RE.search(non_empty[0]):
                active_section_stub = non_empty[0]
                continue
            row_stub = cells[0] if cells else ""
            if active_section_stub and active_section_stub.lower() not in row_stub.lower():
                eff_stub = f"{active_section_stub} | {row_stub}".strip(" |")
            else:
                eff_stub = row_stub

            for c_idx, cell_txt in enumerate(cells):
                if c_idx == 0 or not cell_txt:
                    continue
                col_hdr = col_headers[c_idx] if c_idx < len(col_headers) else f"Col_{c_idx + 1}"
                segments.append(
                    TextSegment(
                        location=f"{lbl} row {r_idx} col {c_idx + 1}",
                        text=cell_txt,
                        header_context=f"{lbl}: {cap} | Column: {col_hdr}",
                        row_stub=eff_stub,
                    )
                )
    return segments


# =============================================================================
# 2. WORD OPENXML EXTRACTOR (`.docx`, PURE STDLIB)
# =============================================================================

def extract_docx_segments(path: Path) -> list[TextSegment]:
    segments: list[TextSegment] = []
    with zipfile.ZipFile(path) as zf:
        if "word/document.xml" not in zf.namelist():
            return segments
        root = ET.fromstring(zf.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    # Blank out superscript runs so `0.85¹` never merges into `0.851`
    for r_el in root.findall(".//w:r", ns):
        va = r_el.find(".//w:vertAlign", ns)
        if va is not None and va.attrib.get(f"{{{ns['w']}}}val") == "superscript":
            for t_el in r_el.findall(".//w:t", ns):
                t_el.text = " "

    for p_idx, p_el in enumerate(root.findall(".//w:body/w:p", ns), 1):
        txt = re.sub(r"\s+", " ", "".join(p_el.itertext())).strip()
        if len(txt) >= 12:
            segments.append(TextSegment(location=f"docx_p{p_idx}", text=txt))

    for t_idx, tbl in enumerate(root.findall(".//w:tbl", ns), 1):
        headers: list[str] = []
        active_sub = ""
        for r_idx, tr in enumerate(tbl.findall("./w:tr", ns), 1):
            cells = [re.sub(r"\s+", " ", "".join(tc.itertext())).strip() for tc in tr.findall("./w:tc", ns)]
            non_empty = [c for c in cells if c]
            if not non_empty:
                continue
            if r_idx == 1:
                headers = cells
                continue
            if len(non_empty) == 1 and not _DATA_VALUE_CUE_RE.search(non_empty[0]):
                active_sub = non_empty[0]
                continue
            stub = f"{active_sub} | {cells[0]}".strip(" |") if active_sub else (cells[0] if cells else "")
            for c_idx, c_txt in enumerate(cells):
                if c_idx == 0 or not c_txt:
                    continue
                col_h = headers[c_idx] if c_idx < len(headers) else f"Col_{c_idx + 1}"
                segments.append(
                    TextSegment(
                        location=f"docx_table_{t_idx} row {r_idx} col {c_idx + 1}",
                        text=c_txt,
                        header_context=f"Table {t_idx} | Column: {col_h}",
                        row_stub=stub,
                    )
                )
    return segments


# =============================================================================
# 3. HTML FULL-TEXT EXTRACTOR (`.html`, `.htm`, PURE STDLIB)
# =============================================================================

class _CleanHTMLTableAndParaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_sup = 0
        self.in_p = False
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.cell_is_header = False
        self.p_buf: list[str] = []
        self.cell_buf: list[str] = []
        self.cur_row: list[tuple[bool, str]] = []
        self.cur_table: list[list[tuple[bool, str]]] = []
        self.paras: list[str] = []
        self.tables: list[list[list[tuple[bool, str]]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "sup":
            self.in_sup += 1
        elif t == "p" and not self.in_table:
            self.in_p = True
            self.p_buf = []
        elif t == "table":
            self.in_table = True
            self.cur_table = []
        elif t == "tr" and self.in_table:
            self.in_row = True
            self.cur_row = []
        elif t in ("td", "th") and self.in_row:
            self.in_cell = True
            self.cell_is_header = t == "th"
            self.cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "sup" and self.in_sup > 0:
            self.in_sup -= 1
        elif t == "p" and self.in_p:
            self.in_p = False
            txt = re.sub(r"\s+", " ", "".join(self.p_buf)).strip()
            if len(txt) >= 12:
                self.paras.append(txt)
        elif t in ("td", "th") and self.in_cell:
            self.in_cell = False
            txt = re.sub(r"\s+", " ", "".join(self.cell_buf)).strip()
            self.cur_row.append((self.cell_is_header, txt))
        elif t == "tr" and self.in_row:
            self.in_row = False
            if self.cur_row:
                self.cur_table.append(self.cur_row)
        elif t == "table" and self.in_table:
            self.in_table = False
            if self.cur_table:
                self.tables.append(self.cur_table)

    def handle_data(self, data: str) -> None:
        if self.in_sup > 0:
            return
        if self.in_cell:
            self.cell_buf.append(data)
        elif self.in_p:
            self.p_buf.append(data)


def extract_html_segments(path: Path) -> list[TextSegment]:
    parser = _CleanHTMLTableAndParaParser()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    segments: list[TextSegment] = []
    for idx, p in enumerate(parser.paras, 1):
        segments.append(TextSegment(location=f"html_p{idx}", text=p))
    for t_idx, tbl in enumerate(parser.tables, 1):
        hdrs: list[str] = []
        for r_idx, row in enumerate(tbl, 1):
            if all(is_h for is_h, _ in row) or r_idx == 1:
                if not hdrs:
                    hdrs = [txt for _, txt in row]
                else:
                    hdrs = [f"{hdrs[i]} / {txt}".strip(" /") if i < len(hdrs) else txt for i, (_, txt) in enumerate(row)]
                continue
            vals = [txt for _, txt in row]
            stub = vals[0] if vals else ""
            for c_idx, v in enumerate(vals):
                if c_idx == 0 or not v:
                    continue
                ch = hdrs[c_idx] if c_idx < len(hdrs) else f"Col_{c_idx + 1}"
                segments.append(
                    TextSegment(
                        location=f"html_table_{t_idx} row {r_idx} col {c_idx + 1}",
                        text=v,
                        header_context=f"HTML Table {t_idx} | Column: {ch}",
                        row_stub=stub,
                    )
                )
    return segments


# =============================================================================
# 4. STATIC PDF EXTRACTOR WITH COLUMN-SPAN PROJECTION & GUTTER ISOLATION (`.pdf`)
# =============================================================================

_COL_SPLIT_RE = re.compile(r"\s{3,}")


def _split_line_into_column_spans(line: str) -> list[tuple[int, int, str]]:
    """Split a layout-preserved line on >=3-space horizontal gaps into `(start_col, end_col, text)` spans."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    n = len(line)
    while pos < n:
        while pos < n and line[pos] == " ":
            pos += 1
        if pos >= n:
            break
        m = _COL_SPLIT_RE.search(line, pos)
        end = m.start() if m else n
        chunk = line[pos:end].strip()
        if chunk:
            spans.append((pos, end, chunk))
        pos = m.end() if m else n
    return spans


def _project_header_for_span(
    c_start: int,
    c_end: int,
    header_lines_spans: list[list[tuple[int, int, str]]],
) -> str:
    """Project a cell's horizontal character span `[c_start, c_end]` vertically onto the table header lines!
    Prevents adjacent columns (e.g. `Observed risk (%)` vs `Sensitivity`, or right-column prose vs Figure 4 `HR`)
    from bleeding headers horizontally across a page.
    """
    matched_tokens: list[str] = []
    for h_spans in header_lines_spans:
        best_tok = ""
        best_overlap = 0
        for hs, he, htxt in h_spans:
            # Allow +-6 char margin for centered headers above narrow numeric cells
            ov = min(c_end + 6, he + 6) - max(c_start - 6, hs - 6)
            if ov > best_overlap:
                best_overlap = ov
                best_tok = htxt
        if best_tok and (not matched_tokens or matched_tokens[-1] != best_tok):
            matched_tokens.append(best_tok)
    return " ".join(matched_tokens)


def _parse_layout_pages_to_segments(pages: list[str]) -> list[TextSegment]:
    segments: list[TextSegment] = []
    for pg_num, pg_txt in enumerate(pages, 1):
        lines = pg_txt.splitlines()
        table_title = ""
        header_band: list[list[tuple[int, int, str]]] = []
        active_section_stub = ""
        in_header_zone = False
        prev_prose_line = ""

        for ln_num, raw_ln in enumerate(lines, 1):
            stripped = raw_ln.strip()
            if not stripped:
                in_header_zone = False
                continue

            spans = _split_line_into_column_spans(raw_ln)
            if not spans:
                continue

            # Detect new Table / eTable / Supplementary Table caption
            if _TABLE_TITLE_RE.match(stripped):
                table_title = re.sub(r"\s+", " ", stripped)[:200]
                header_band = []
                active_section_stub = ""
                in_header_zone = True
                continue

            has_data_triple = bool(_DATA_VALUE_CUE_RE.search(stripped))
            has_hdr_cue = bool(_HEADER_CUE_RE.search(stripped))

            if (in_header_zone or has_hdr_cue) and not has_data_triple:
                header_band.append(spans)
                header_band = header_band[-6:]
                in_header_zone = True
                continue

            in_header_zone = False

            # Single-span section subheader inside a table (e.g., `C statistic`, `D statistic`, `Observed/Expected`)
            if len(spans) == 1 and not has_data_triple and len(spans[0][2]) <= 48:
                s0 = spans[0][2]
                if re.match(r"^(?:[CD]\s+statistic|D\b|Dxy\b|R2D\b|Observed/Expected|Calibration|Males?|Females?|Men|Women|Model\s+\d)", s0, re.I):
                    active_section_stub = s0
                    continue

            # If no multi-column spans or no header band, emit each span independently so 2-column prose never merges!
            row_stub = spans[0][2] if (len(spans) >= 2 and spans[0][0] < 24 and not _DATA_VALUE_CUE_RE.search(spans[0][2])) else ""
            eff_stub = f"{active_section_stub} | {row_stub}".strip(" |") if active_section_stub else row_stub

            # Detect table footnote / prose note lines below a table (single full-width span > 72 chars)
            if len(spans) == 1 and len(spans[0][2]) >= 72 and spans[0][0] < 20:
                if re.search(r"(?:=|Note\s+that|Calibration\s+slope|Abbreviations|Differences\s+in)", spans[0][2], re.I):
                    header_band = []
                    table_title = ""
                    active_section_stub = ""
                merged_prose = f"{prev_prose_line} {spans[0][2]}".strip() if prev_prose_line else spans[0][2]
                prev_prose_line = spans[0][2]
                segments.append(TextSegment(location=f"page {pg_num} line {ln_num}", text=merged_prose))
                continue
            prev_prose_line = ""

            for sp_idx, (cs, ce, ctxt) in enumerate(spans, 1):
                if row_stub and sp_idx == 1:
                    continue
                col_hdr = _project_header_for_span(cs, ce, header_band) if header_band else ""
                hdr_ctx = f"{table_title} | Column: {col_hdr}".strip(" |")
                segments.append(
                    TextSegment(
                        location=f"page {pg_num} line {ln_num} col {sp_idx}",
                        text=ctxt,
                        header_context=hdr_ctx,
                        row_stub=eff_stub if cs < 115 else "",
                    )
                )
    return segments


def _extract_pdf_via_pdfplumber(path: Path) -> list[TextSegment]:
    pdfplumber = importlib.import_module("pdfplumber")

    pages_layout: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(extra_attrs=["size", "top", "bottom"]) or []
            if not words:
                pages_layout.append("")
                continue
            sizes = [float(w.get("size") or 10.0) for w in words]
            med_sz = statistics.median(sizes) if sizes else 10.0
            # Filter out superscript footnote markers (short tokens with font size < 0.78 * median)
            clean_words = [
                w for w in words
                if not (len(w["text"]) <= 2 and float(w.get("size") or med_sz) < 0.78 * med_sz)
            ]
            # Group into horizontal lines by `top` (within 3.2 pt) and reconstruct layout-spaced string
            clean_words.sort(key=lambda w: (round(float(w["top"]) / 3.2), float(w["x0"])))
            lines_out: list[str] = []
            cur_y = None
            cur_line_chars: list[str] = []
            cur_x_char = 0
            scale = 0.22  # ~4.5 pt per character column
            for w in clean_words:
                yb = round(float(w["top"]) / 3.2)
                if cur_y is None or yb != cur_y:
                    if cur_line_chars:
                        lines_out.append("".join(cur_line_chars))
                    cur_y = yb
                    cur_line_chars = []
                    cur_x_char = 0
                target_col = max(cur_x_char + (1 if cur_x_char > 0 else 0), int(float(w["x0"]) * scale))
                pad = max(0, target_col - cur_x_char)
                cur_line_chars.append((" " * pad) + w["text"])
                cur_x_char += pad + len(w["text"])
            if cur_line_chars:
                lines_out.append("".join(cur_line_chars))
            pages_layout.append("\n".join(lines_out))
    return _parse_layout_pages_to_segments(pages_layout)


def extract_pdf_segments(path: Path) -> list[TextSegment]:
    """Extract column-projected segments from PDF via Poppler `pdftotext -layout`, `pdfplumber`, or `pypdf`."""
    backend_errors: list[str] = []
    any_backend_available = False

    # Tier 1: C++ Poppler `pdftotext -layout` (fastest, preserves exact visual column coordinates)
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        any_backend_available = True
        proc = subprocess.run(
            [pdftotext_bin, "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode == 0:
            if not proc.stdout.strip():
                return []
            pages = proc.stdout.split("\x0c")
            if pages and not pages[-1].strip():
                pages = pages[:-1]
            return _parse_layout_pages_to_segments(pages)
        err_txt = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        backend_errors.append(f"pdftotext: {err_txt}")

    # Tier 2: `pdfplumber` geometric word-box reconstruction + superscript font filter
    try:
        return _extract_pdf_via_pdfplumber(path)
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        any_backend_available = True
        backend_errors.append(f"pdfplumber: {type(exc).__name__}: {exc}")

    # Tier 3: `pypdf` fallback
    try:
        pypdf = importlib.import_module("pypdf")
        any_backend_available = True
        reader = pypdf.PdfReader(str(path))
        pages = [(pg.extract_text() or "") for pg in reader.pages]
        return _parse_layout_pages_to_segments(pages)
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        any_backend_available = True
        backend_errors.append(f"pypdf: {type(exc).__name__}: {exc}")

    if not any_backend_available:
        raise RuntimeError(
            "No PDF text extractor available (run `pip install pdfplumber pypdf` or install Poppler `pdftotext`)"
        )
    raise RuntimeError("Failed to parse PDF (" + "; ".join(backend_errors) + ")")


def extract_document_segments(path: Path) -> list[TextSegment]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_segments(path)
    if ext in {".xml", ".nxml", ".jats"}:
        return extract_xml_segments(path)
    if ext == ".docx":
        return extract_docx_segments(path)
    if ext in {".html", ".htm"}:
        return extract_html_segments(path)
    return []
