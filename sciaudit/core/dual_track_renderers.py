"""XLSX, HTML, and Pure-Stdlib PDF Renderers for `sciaudit.core.dual_track_compiler`."""

from __future__ import annotations

import html
import os
import subprocess
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape


def _col_letter(col_idx_1based: int) -> str:
    n = col_idx_1based
    out = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(65 + rem))
    return "".join(reversed(out))


def _xml_str_cell(ref: str, val: str, style_id: int) -> str:
    txt = xml_escape(val)
    preserve = (
        ' xml:space="preserve"'
        if ("\n" in val or "  " in val or val.startswith(" ") or val.endswith(" "))
        else ""
    )
    return f'<c r="{ref}" s="{style_id}" t="inlineStr"><is><t{preserve}>{txt}</t></is></c>'


def _xml_num_cell(ref: str, val: float | int, style_id: int) -> str:
    return f'<c r="{ref}" s="{style_id}"><v>{val}</v></c>'


def _xml_formula_num_cell(ref: str, formula_no_eq: str, cached_val: float | int, style_id: int) -> str:
    f_esc = xml_escape(formula_no_eq)
    return f'<c r="{ref}" s="{style_id}"><f>{f_esc}</f><v>{cached_val}</v></c>'


def _xml_empty_cell(ref: str, style_id: int) -> str:
    return f'<c r="{ref}" s="{style_id}"/>'


_STYLES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="2">
    <numFmt numFmtId="164" formatCode="#,##0"/>
    <numFmt numFmtId="165" formatCode="0.0000"/>
  </numFmts>
  <fonts count="8">
    <font><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>
    <font><b/><sz val="14"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
    <font><sz val="9.5"/><color rgb="FF334155"/><name val="Calibri"/></font>
    <font><b/><sz val="10.5"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>
    <font><sz val="10"/><color rgb="FF0F172A"/><name val="Consolas"/></font>
    <font><b/><sz val="10"/><color rgb="FF15803D"/><name val="Calibri"/></font>
    <font><b/><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>
    <font><b/><sz val="15"/><color rgb="FF0F172A"/><name val="Calibri"/></font>
  </fonts>
  <fills count="6">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF0F172A"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF8FAFC"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFDCFCE7"/><bgColor indexed="64"/></patternFill></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FF334155"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="3">
    <border><left/><right/><top/><bottom/><diagonal/></border>
    <border>
      <left style="thin"><color rgb="FFCBD5E1"/></left>
      <right style="thin"><color rgb="FFCBD5E1"/></right>
      <top style="thin"><color rgb="FFCBD5E1"/></top>
      <bottom style="thin"><color rgb="FFCBD5E1"/></bottom>
      <diagonal/>
    </border>
    <border>
      <left style="thin"><color rgb="FFCBD5E1"/></left>
      <right style="thin"><color rgb="FFCBD5E1"/></right>
      <top style="thin"><color rgb="FF0F172A"/></top>
      <bottom style="double"><color rgb="FF0F172A"/></bottom>
      <diagonal/>
    </border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="21">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
    <xf numFmtId="49" fontId="1" fillId="2" borderId="0" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="49" fontId="2" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="49" fontId="3" fillId="2" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center"/></xf>
    <xf numFmtId="49" fontId="3" fillId="2" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="49" fontId="3" fillId="2" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="49" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="top" wrapText="1"/></xf>
    <xf numFmtId="49" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="top" wrapText="1"/></xf>
    <xf numFmtId="49" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="top" wrapText="1"/></xf>
    <xf numFmtId="49" fontId="4" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="top"/></xf>
    <xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="top"/></xf>
    <xf numFmtId="165" fontId="0" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="top"/></xf>
    <xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="49" fontId="5" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="49" fontId="6" fillId="3" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>
    <xf numFmtId="165" fontId="6" fillId="3" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="164" fontId="6" fillId="3" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>
    <xf numFmtId="49" fontId="3" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="164" fontId="7" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>
    <xf numFmtId="49" fontId="4" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="top" wrapText="1"/></xf>
    <xf numFmtId="49" fontId="2" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="left" vertical="center" wrapText="1"/></xf>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>"""


def _wrap_worksheet_xml(
    col_widths: Sequence[float],
    rows_xml: Sequence[str],
    merges: Sequence[str],
    *,
    freeze_row: int = 4,
    tab_selected: bool = False,
) -> str:
    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(col_widths, start=1)
    )
    sel_attr = ' tabSelected="1"' if tab_selected else ""
    top_cell = f"A{freeze_row + 1}"
    merge_block = ""
    if merges:
        m_items = "".join(f'<mergeCell ref="{m}"/>' for m in merges)
        merge_block = f'<mergeCells count="{len(merges)}">{m_items}</mergeCells>'
    sheet_data = "".join(rows_xml)
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetPr><pageSetUpPr fitToPage="1"/></sheetPr>'
        f'<sheetViews><sheetView{sel_attr} showGridLines="1" workbookViewId="0">'
        f'<pane ySplit="{freeze_row}" topLeftCell="{top_cell}" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>"
        '<sheetFormatPr defaultRowHeight="18"/>'
        f"<cols>{cols_xml}</cols>"
        f"<sheetData>{sheet_data}</sheetData>"
        f"{merge_block}"
        '<pageSetup orientation="landscape" fitToWidth="1" fitToHeight="0"/>'
        "</worksheet>"
    )


_REPO_AUTHOR = "Xingyu Zhang"
_REPO_URL = "https://github.com/adahime/SciAudit"
_REPORT_DISCLAIMER_EN = (
    "Notice: Automated deterministic alerts are engineering diagnostics (not determinations of misconduct) "
    "and may include false positives. All outputs and conclusions are solely the user's responsibility; "
    "publishing raw reports without independent human line-by-line verification against the original "
    "manuscript, Methods, and source files is strictly prohibited."
)
_REPORT_DISCLAIMER_ZH = (
    "声明：本报告基于确定性规则生成，检出项属于工程诊断信号（并非对学术不端的自动裁定）且可能存在假阳性。"
    "使用本软件得出的全部结论均由使用者自行承担责任；严禁未经独立人工逐项对照论文 Methods 原文与源文件核实，"
    "直接将原始审计报告或告警记录公开发布。"
)


def _get_report_disclaimer(is_zh: bool) -> str:
    return _REPORT_DISCLAIMER_ZH if is_zh else _REPORT_DISCLAIMER_EN


def _build_summary_sheet_xml(ledger: Any, *, is_zh: bool = False) -> str:
    n_find = len(ledger.findings)
    last_find_r = 4 + max(n_find, 1)
    p0_cnt = sum(1 for r in ledger.findings if r.priority == "P0")
    p1_cnt = sum(1 for r in ledger.findings if r.priority == "P1")
    p2_cnt = sum(1 for r in ledger.findings if r.priority == "P2")

    cat_rows = (
        ("Category A", "Data & Numeric Duplication", ledger.category_a_count),
        ("Category B", "Statistics & Formulas", ledger.category_b_count),
        ("Category C", "File Structure & Code Pipeline", ledger.category_c_count),
    )

    s1_rows: list[str] = [
        '<row r="1" ht="28" customHeight="1">'
        + _xml_str_cell("A1", f"Verification Summary — {ledger.target_name}", 1)
        + "".join(_xml_empty_cell(f"{_col_letter(c)}1", 1) for c in range(2, 7))
        + "</row>",
        '<row r="2" ht="20" customHeight="1">'
        + _xml_str_cell(
            "A2",
            f"{ledger.engine_label} | {_REPO_AUTHOR} | {_REPO_URL} | UTC: {ledger.generated_utc} | SHA-256: {ledger.ledger_sha256[:24]}...",
            2,
        )
        + "".join(_xml_empty_cell(f"{_col_letter(c)}2", 2) for c in range(2, 7))
        + "</row>",
        '<row r="3" ht="30" customHeight="1">'
        + _xml_str_cell("A3", _get_report_disclaimer(is_zh), 20)
        + "".join(_xml_empty_cell(f"{_col_letter(c)}3", 20) for c in range(2, 7))
        + "</row>",
        '<row r="4" ht="23" customHeight="1">'
        + _xml_str_cell("A4", "Category", 3)
        + _xml_str_cell("B4", "Scope", 3)
        + _xml_str_cell("C4", "Findings", 4)
        + _xml_str_cell("D4", "P0_Critical", 4)
        + _xml_str_cell("E4", "P1_High", 4)
        + _xml_str_cell("F4", "P2_Notice", 4)
        + "</row>",
    ]

    for r_i, (cat_k, cat_d, cnt_v) in enumerate(cat_rows, start=5):
        cat_p0 = sum(1 for r in ledger.findings if r.category_code == cat_k and r.priority == "P0")
        cat_p1 = sum(1 for r in ledger.findings if r.category_code == cat_k and r.priority == "P1")
        cat_p2 = sum(1 for r in ledger.findings if r.category_code == cat_k and r.priority == "P2")
        if n_find > 0:
            c_cnt = _xml_formula_num_cell(f"C{r_i}", f'COUNTIF(Findings_Ledger!B5:B{last_find_r},"{cat_k}")', cnt_v, 12)
            c_p0 = _xml_formula_num_cell(
                f"D{r_i}",
                f'COUNTIFS(Findings_Ledger!B5:B{last_find_r},"{cat_k}",Findings_Ledger!C5:C{last_find_r},"P0")',
                cat_p0,
                12,
            )
            c_p1 = _xml_formula_num_cell(
                f"E{r_i}",
                f'COUNTIFS(Findings_Ledger!B5:B{last_find_r},"{cat_k}",Findings_Ledger!C5:C{last_find_r},"P1")',
                cat_p1,
                12,
            )
            c_p2 = _xml_formula_num_cell(
                f"F{r_i}",
                f'COUNTIFS(Findings_Ledger!B5:B{last_find_r},"{cat_k}",Findings_Ledger!C5:C{last_find_r},"P2")',
                cat_p2,
                12,
            )
        else:
            c_cnt = _xml_num_cell(f"C{r_i}", 0, 12)
            c_p0 = _xml_num_cell(f"D{r_i}", 0, 12)
            c_p1 = _xml_num_cell(f"E{r_i}", 0, 12)
            c_p2 = _xml_num_cell(f"F{r_i}", 0, 12)
        s1_rows.append(
            f'<row r="{r_i}" ht="22" customHeight="1">'
            + _xml_str_cell(f"A{r_i}", cat_k, 6)
            + _xml_str_cell(f"B{r_i}", cat_d, 6)
            + c_cnt
            + c_p0
            + c_p1
            + c_p2
            + "</row>"
        )

    s1_rows.append(
        '<row r="8" ht="23" customHeight="1">'
        + _xml_str_cell("A8", "Total", 14)
        + _xml_str_cell("B8", "Consolidated Root-Cause Findings", 14)
        + _xml_formula_num_cell("C8", "SUM(C5:C7)", n_find, 16)
        + _xml_formula_num_cell("D8", "SUM(D5:D7)", p0_cnt, 16)
        + _xml_formula_num_cell("E8", "SUM(E5:E7)", p1_cnt, 16)
        + _xml_formula_num_cell("F8", "SUM(F5:F7)", p2_cnt, 16)
        + "</row>"
    )
    return _wrap_worksheet_xml([16, 36, 14, 14, 14, 14], s1_rows, ["A1:F1", "A2:F2", "A3:F3"], freeze_row=4, tab_selected=True)


def _build_findings_sheet_xml(ledger: Any) -> str:
    n_find = len(ledger.findings)
    led_hdrs = [
        ("Case_ID", 5),
        ("Category", 5),
        ("Priority", 5),
        ("Rule_ID", 3),
        ("Target_ID", 3),
        ("Location_And_Record", 3),
        ("Rule", 3),
        ("Observed", 4),
        ("Reference", 4),
        ("Abs_Diff", 4),
    ]
    s2_rows: list[str] = [
        '<row r="1" ht="26" customHeight="1">'
        + _xml_str_cell("A1", f"Verification Findings — {ledger.target_name}", 1)
        + "".join(_xml_empty_cell(f"{_col_letter(c)}1", 1) for c in range(2, 11))
        + "</row>",
        '<row r="2" ht="19" customHeight="1">'
        + _xml_str_cell(
            "A2",
            f"Root-cause findings: {n_find} (consolidated from {ledger.raw_alert_count} raw checks) | {ledger.engine_label}",
            2,
        )
        + "".join(_xml_empty_cell(f"{_col_letter(c)}2", 2) for c in range(2, 11))
        + "</row>",
        '<row r="4" ht="23" customHeight="1">'
        + "".join(_xml_str_cell(f"{_col_letter(i)}4", h, st) for i, (h, st) in enumerate(led_hdrs, start=1))
        + "</row>",
    ]

    if n_find == 0:
        s2_rows.append(
            '<row r="5" ht="22" customHeight="1">'
            + _xml_str_cell("A5", "CASE-00", 9)
            + _xml_str_cell("B5", "CLEAN", 9)
            + _xml_str_cell("C5", "LOW", 9)
            + _xml_str_cell("D5", "ALL_CHECKS", 8)
            + _xml_str_cell("E5", "CLEAN_BUNDLE", 8)
            + _xml_str_cell("F5", "No discrepancies detected.", 6)
            + _xml_str_cell("G5", "All checks passed.", 6)
            + _xml_empty_cell("H5", 10)
            + _xml_empty_cell("I5", 10)
            + _xml_empty_cell("J5", 10)
            + "</row>"
        )
    else:
        for idx, rec in enumerate(ledger.findings, start=5):
            even = (idx % 2 == 0)
            txt_st = 7 if even else 6
            mono_st = 19 if even else 8
            num_st = 11 if even else 10
            col_f_txt = f"[{rec.coordinate}]\n{rec.verbatim_excerpt}"
            f_wrapped_lines = sum(max(1, (len(ln) // 72) + 1) for ln in col_f_txt.split("\n"))
            g_wrapped_lines = max(1, (len(rec.mechanical_definition) // 42) + 2)
            n_lines = max(f_wrapped_lines + 1, g_wrapped_lines, 3)
            dyn_ht = min(176, max(46, 15 * n_lines))

            if rec.has_numeric_pair and rec.observed_value is not None and rec.reference_value is not None:
                c_obs = _xml_num_cell(f"H{idx}", rec.observed_value, num_st)
                c_ref = _xml_num_cell(f"I{idx}", rec.reference_value, num_st)
                del_v = (
                    rec.expected_abs_delta
                    if rec.expected_abs_delta is not None
                    else round(abs(rec.observed_value - rec.reference_value), 4)
                )
                c_del = _xml_formula_num_cell(f"J{idx}", f"ABS(H{idx}-I{idx})", del_v, num_st)
            else:
                c_obs = _xml_empty_cell(f"H{idx}", num_st)
                c_ref = _xml_empty_cell(f"I{idx}", num_st)
                c_del = _xml_empty_cell(f"J{idx}", num_st)

            s2_rows.append(
                f'<row r="{idx}" ht="{dyn_ht}" customHeight="1">'
                + _xml_str_cell(f"A{idx}", rec.case_id, 9)
                + _xml_str_cell(f"B{idx}", rec.category_code, 9)
                + _xml_str_cell(f"C{idx}", rec.priority, 9)
                + _xml_str_cell(f"D{idx}", rec.rule_id, 8)
                + _xml_str_cell(f"E{idx}", rec.protected_identifier, 8)
                + _xml_str_cell(f"F{idx}", col_f_txt, mono_st)
                + _xml_str_cell(f"G{idx}", rec.mechanical_definition, txt_st)
                + c_obs
                + c_ref
                + c_del
                + "</row>"
            )

    return _wrap_worksheet_xml([11, 13, 10, 22, 28, 76, 46, 14, 14, 14], s2_rows, ["A1:J1", "A2:J2"], freeze_row=4)


def compile_xlsx_from_ledger(ledger: Any, out_xlsx: Path, fallback_entry_cls: Any, *, lang: str = "en") -> None:
    """Write a clean 3-sheet styled OpenXML `.xlsx` leaving non-applicable numeric cells blank."""
    is_zh = lang.strip().lower() in ("zh", "zh-cn", "zh-hans", "cn")
    entries = ledger.manifest or (fallback_entry_cls("target", 0, ledger.ledger_sha256),)
    sheet1_xml = _build_summary_sheet_xml(ledger, is_zh=is_zh)
    sheet2_xml = _build_findings_sheet_xml(ledger)

    s3_rows: list[str] = [
        '<row r="1" ht="26" customHeight="1">'
        + _xml_str_cell("A1", "Source File Manifest", 1)
        + "".join(_xml_empty_cell(f"{_col_letter(c)}1", 1) for c in range(2, 4))
        + "</row>",
        '<row r="2" ht="19" customHeight="1">'
        + _xml_str_cell("A2", f"Manifest SHA-256: {ledger.ledger_sha256}", 2)
        + "".join(_xml_empty_cell(f"{_col_letter(c)}2", 2) for c in range(2, 4))
        + "</row>",
        '<row r="4" ht="23" customHeight="1">'
        + _xml_str_cell("A4", "File_Path", 3)
        + _xml_str_cell("B4", "Bytes", 4)
        + _xml_str_cell("C4", "SHA256", 3)
        + "</row>",
    ]
    tot_bytes = 0
    for idx, ent in enumerate(entries, start=5):
        tot_bytes += int(ent.byte_size)
        s3_rows.append(
            f'<row r="{idx}" ht="20" customHeight="1">'
            + _xml_str_cell(f"A{idx}", ent.relative_path, 8)
            + _xml_num_cell(f"B{idx}", int(ent.byte_size), 12)
            + _xml_str_cell(f"C{idx}", ent.sha256, 8)
            + "</row>"
        )
    tot_cr = 5 + len(entries)
    s3_rows.append(
        f'<row r="{tot_cr}" ht="22" customHeight="1">'
        + _xml_str_cell(f"A{tot_cr}", "Total", 14)
        + _xml_formula_num_cell(f"B{tot_cr}", f"SUM(B5:B{tot_cr - 1})", tot_bytes, 16)
        + _xml_str_cell(f"C{tot_cr}", f"{len(entries)} source file(s)", 14)
        + "</row>"
    )
    sheet3_xml = _wrap_worksheet_xml([44, 16, 68], s3_rows, ["A1:C1", "A2:C2"], freeze_row=4)

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""
    workbook_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="Summary" sheetId="1" r:id="rId1"/>
    <sheet name="Findings_Ledger" sheetId="2" r:id="rId2"/>
    <sheet name="Source_Files" sheetId="3" r:id="rId3"/>
  </sheets>
</workbook>"""
    wb_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>
  <Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", _STYLES_XML)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)
        zf.writestr("xl/worksheets/sheet3.xml", sheet3_xml)


_REPORT_CSS_TEMPLATE = """
    :root {
      --primary: #0f172a;
      --surface: #f8fafc;
      --border: #cbd5e1;
      --rule-light: #e2e8f0;
      --text: #1e293b;
      --muted: #475569;
      --bg: #ffffff;
      --p0-fg: #991b1b;
      --p0-bg: #fee2e2;
      --p1-fg: #92400e;
      --p1-bg: #fef3c7;
      --p2-fg: #334155;
      --p2-bg: #e2e8f0;
    }
    @page {
      size: A4;
      margin: 18mm 16mm 20mm;
      background: var(--bg);
      @bottom-left {
        content: "SHA-256: __SHA16__...";
        font-family: 'Inter', -apple-system, sans-serif;
        font-size: 9pt;
        color: var(--muted);
      }
      @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: 'Inter', -apple-system, sans-serif;
        font-size: 9pt;
        color: var(--muted);
      }
    }
    *, *::before, *::after { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: transparent; }
    body {
      font-family: 'Inter', 'Noto Sans CJK SC', 'Noto Sans SC', -apple-system, BlinkMacSystemFont, sans-serif;
      letter-spacing: 0;
      font-size: 10.5pt;
      line-height: 1.55;
      color: var(--text);
    }
    @media screen {
      html, body { background: var(--bg); }
      body { max-width: 880px; margin: 0 auto; padding: 28px 36px; }
    }
    main.document-flow { width: 100%; margin: 0; padding: 0; }
    header.doc-banner {
      border-bottom: 2px solid var(--primary);
      padding-bottom: 9px;
      margin-bottom: 13px;
    }
    h1 {
      font-family: 'Georgia', 'Noto Serif CJK SC', 'Inter', serif;
      font-size: 20pt;
      font-weight: 700;
      line-height: 1.25;
      margin: 0 0 8px 0;
      color: var(--primary);
    }
    h2 {
      font-size: 13.5pt;
      font-weight: 700;
      line-height: 1.3;
      margin: 15px 0 8px 0;
      padding-bottom: 4px;
      border-bottom: 1px solid var(--primary);
      color: var(--primary);
      break-after: avoid;
      page-break-after: avoid;
    }
    .meta-strip { font-size: 9.5pt; color: var(--muted); line-height: 1.55; overflow-wrap: anywhere; }
    .meta-link { color: var(--primary); text-decoration: none; }
    .meta-link:hover { text-decoration: underline; }
    .disclaimer-strip {
      font-size: 8.5pt;
      color: var(--muted);
      background: var(--surface);
      border: 1px solid var(--rule-light);
      border-inline-start: 2.5px solid var(--border);
      padding: 6px 10px;
      margin: 0 0 12px 0;
      line-height: 1.45;
    }
    table { width: 100%; border-collapse: collapse; margin: 8px 0 13px 0; break-inside: auto; }
    th, td { text-align: start; padding: 5.5px 9px; font-size: 10pt; vertical-align: top; overflow-wrap: break-word; }
    th { background: var(--primary); color: #ffffff; font-weight: 700; }
    td { border-bottom: 1px solid var(--rule-light); }
    tbody tr:nth-child(even) { background: var(--surface); }
    tr.tot-row td { border-top: 1.5px solid var(--primary); border-bottom: 2px solid var(--primary); background: var(--surface); }
    th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
    .mono {
      font-family: 'DejaVu Sans Mono', 'Noto Sans Mono CJK SC', 'Noto Sans CJK SC', ui-monospace, Consolas, monospace;
      font-size: 10pt;
      overflow-wrap: anywhere;
    }
    .hash { overflow-wrap: anywhere; word-break: break-all; }
    .finding-entry {
      border-top: 1px solid var(--rule-light);
      border-bottom: 1px solid var(--rule-light);
      border-inline-start: 3.5px solid var(--muted);
      padding: 8px 12px;
      margin: 0 0 8px 0;
      background: #ffffff;
      break-inside: avoid;
      page-break-inside: avoid;
    }
    .finding-entry.pri-p0 { border-inline-start-color: var(--p0-fg); background: #fffafa; }
    .finding-entry.pri-p1 { border-inline-start-color: #d97706; }
    .finding-entry.pri-p2 { border-inline-start-color: #64748b; }
    .f-head {
      font-weight: 700;
      font-size: 10.5pt;
      color: var(--primary);
      margin-bottom: 5px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
    }
    .pri-badge { display: inline-block; font-size: 9pt; font-weight: 700; padding: 1px 7px; border-radius: 3px; margin-inline-end: 4px; }
    .b-p0 { background: var(--p0-bg); color: var(--p0-fg); }
    .b-p1 { background: var(--p1-bg); color: var(--p1-fg); }
    .b-p2 { background: var(--p2-bg); color: var(--p2-fg); }
    .sub-note { font-weight: 400; font-size: 9.5pt; color: var(--muted); }
    .f-grid { display: grid; grid-template-columns: 96px 1fr; row-gap: 3.5px; column-gap: 10px; font-size: 10pt; }
    .f-lbl { font-weight: 600; color: var(--muted); }
    .f-val { color: var(--text); overflow-wrap: anywhere; }
    .f-pre {
      white-space: pre-wrap;
      font-variant-numeric: tabular-nums;
      background: var(--surface);
      border: 1px solid var(--rule-light);
      border-radius: 4px;
      padding: 7px 10px;
      line-height: 1.5;
    }
    .f-metrics {
      margin-top: 8px;
      padding-top: 6px;
      border-top: 1px dashed var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 18px;
      font-size: 10pt;
      color: var(--primary);
    }
    tr { break-inside: avoid; page-break-inside: avoid; }
"""


def _cat_display(cat_code: str, is_zh: bool) -> str:
    if not is_zh:
        return cat_code
    return {"Category A": "A 类", "Category B": "B 类", "Category C": "C 类"}.get(cat_code, cat_code)


def render_ledger_html(ledger: Any, *, lang: str = "en") -> str:
    """Render clean, publication-grade HTML with plain human domain terminology."""
    esc = html.escape
    n_tot = len(ledger.findings)
    is_zh = lang.strip().lower() in ("zh", "zh-cn", "zh-hans", "cn")
    html_lang = "zh-Hans" if is_zh else "en"

    p0_n = sum(1 for r in ledger.findings if r.priority == "P0")
    p1_n = sum(1 for r in ledger.findings if r.priority == "P1")
    p2_n = sum(1 for r in ledger.findings if r.priority == "P2")

    cat_meta = (
        ("Category A", "源数据数值与跨表复用" if is_zh else "Data & Numeric Duplication", ledger.category_a_count),
        ("Category B", "统计检验与公式计算" if is_zh else "Statistics & Formulas", ledger.category_b_count),
        ("Category C", "文件结构与代码流程" if is_zh else "File Structure & Code Pipeline", ledger.category_c_count),
    )
    summary_rows = []
    for c_code, c_desc, c_cnt in cat_meta:
        cp0 = sum(1 for r in ledger.findings if r.category_code == c_code and r.priority == "P0")
        cp1 = sum(1 for r in ledger.findings if r.category_code == c_code and r.priority == "P1")
        cp2 = sum(1 for r in ledger.findings if r.category_code == c_code and r.priority == "P2")
        summary_rows.append(
            f"<tr><td><strong>{esc(_cat_display(c_code, is_zh))}</strong></td>"
            f"<td>{esc(c_desc)}</td>"
            f"<td class='num'>{cp0}</td><td class='num'>{cp1}</td><td class='num'>{cp2}</td>"
            f"<td class='num'><strong>{c_cnt}</strong></td></tr>"
        )
    tot_lbl = "合计" if is_zh else "Total"
    if ledger.raw_alert_count > n_tot:
        tot_desc = (
            f"同表同根因合并后（原始触发 {ledger.raw_alert_count} 项）"
            if is_zh
            else f"Consolidated root-cause findings (from {ledger.raw_alert_count} raw sub-checks)"
        )
    else:
        tot_desc = "全部检出项" if is_zh else "All Findings"
    summary_rows.append(
        f"<tr class='tot-row'><td><strong>{tot_lbl}</strong></td>"
        f"<td><strong>{esc(tot_desc)}</strong></td>"
        f"<td class='num'><strong>{p0_n}</strong></td><td class='num'><strong>{p1_n}</strong></td>"
        f"<td class='num'><strong>{p2_n}</strong></td><td class='num'><strong>{n_tot}</strong></td></tr>"
    )

    entries_html: list[str] = []
    if not ledger.findings:
        entries_html.append(
            "<div class='finding-entry pri-p2'>"
            f"<div class='f-head'>{'未检出异常项' if is_zh else 'No Discrepancies Detected'}</div>"
            f"<div>{'所有受检工作表、公式、统计区间与代码路径均通过核验。' if is_zh else 'All evaluated worksheets, formulas, statistical intervals, and code paths passed verification.'}</div>"
            "</div>"
        )
    else:
        for rec in ledger.findings:
            pri_cls = f"pri-{rec.priority.lower()}"
            badge_cls = f"b-{rec.priority.lower()}"
            excerpt_txt = (
                (getattr(rec, "verbatim_excerpt_zh", "") or rec.verbatim_excerpt)
                if is_zh
                else rec.verbatim_excerpt
            )
            id_in_text = (rec.protected_identifier in rec.coordinate) or (rec.protected_identifier in excerpt_txt)
            id_chip = "" if id_in_text else f" &nbsp;&middot;&nbsp; <span class='mono'>{esc(rec.protected_identifier)}</span>"
            sub_note = (
                f" <span class='sub-note'>({'合并 ' + str(rec.subcheck_count) + ' 项同表子检出' if is_zh else str(rec.subcheck_count) + ' sub-checks merged'})</span>"
                if rec.subcheck_count > 1
                else ""
            )
            metric_bar = ""
            if rec.has_numeric_pair and rec.observed_value is not None and rec.reference_value is not None and rec.expected_abs_delta is not None:
                o_lbl = rec.obs_label_zh if is_zh else rec.obs_label_en
                r_lbl = rec.ref_label_zh if is_zh else rec.ref_label_en
                d_lbl = rec.delta_label_zh if is_zh else rec.delta_label_en
                metric_bar = (
                    f"<div class='f-metrics'>"
                    f"<span><strong>{esc(o_lbl)}:</strong> <span class='mono'>{rec.observed_value:.4f}</span></span>"
                    f"<span><strong>{esc(r_lbl)}:</strong> <span class='mono'>{rec.reference_value:.4f}</span></span>"
                    f"<span><strong>{esc(d_lbl)}:</strong> <span class='mono'>{rec.expected_abs_delta:.4f}</span></span>"
                    f"</div>"
                )
            entries_html.append(
                f"<div class='finding-entry {pri_cls}'>"
                f"<div class='f-head'>"
                f"<span class='pri-badge {badge_cls}'>{esc(rec.priority)}</span> "
                f"<span class='mono'>{esc(rec.case_id)}</span> &nbsp;&middot;&nbsp; "
                f"{esc(_cat_display(rec.category_code, is_zh))} &nbsp;&middot;&nbsp; "
                f"<span class='mono'>{esc(rec.rule_id)}</span>{id_chip}{sub_note}"
                f"</div>"
                f"<div class='f-grid'>"
                f"<div class='f-lbl'>{'位置' if is_zh else 'Location'}</div><div class='f-val mono'>{esc(rec.coordinate)}</div>"
                f"<div class='f-lbl'>{'原始记录' if is_zh else 'Source Record'}</div><div class='f-val mono f-pre'>{esc(excerpt_txt)}</div>"
                f"<div class='f-lbl'>{'判定依据' if is_zh else 'Rule'}</div><div class='f-val'>{esc(rec.mechanical_definition)}</div>"
                f"</div>{metric_bar}</div>"
            )

    manifest_rows = "".join(
        f"<tr><td class='mono'>{esc(m.relative_path)}</td>"
        f"<td class='num mono'>{m.byte_size:,}</td>"
        f"<td class='mono hash'>{esc(m.sha256)}</td></tr>"
        for m in ledger.manifest
    )
    css = _REPORT_CSS_TEMPLATE.replace("__SHA16__", esc(ledger.ledger_sha256[:16]))
    title_txt = "源数据与代码核验报告" if is_zh else "Source Data &amp; Code Verification Report"

    return (
        f"<!DOCTYPE html>\n<html lang=\"{html_lang}\">\n<head>\n  <meta charset=\"utf-8\">\n"
        f"  <title>{title_txt} — {esc(ledger.target_name)}</title>\n  <style>{css}</style>\n</head>\n"
        f"<body>\n  <main class=\"document-flow\">\n"
        f"    <header class=\"doc-banner\">\n      <h1>{title_txt}</h1>\n      <div class=\"meta-strip\">\n"
        f"        <strong>{'引擎' if is_zh else 'Engine'}:</strong> {esc(ledger.engine_label)} &nbsp;|&nbsp;\n"
        f"        <strong>{'作者' if is_zh else 'Author'}:</strong> {esc(_REPO_AUTHOR)} &nbsp;|&nbsp;\n"
        f"        <strong>{'仓库' if is_zh else 'Repo'}:</strong> <a class=\"meta-link mono\" href=\"{esc(_REPO_URL)}\">{esc(_REPO_URL)}</a><br>\n"
        f"        <strong>{'对象' if is_zh else 'Target'}:</strong> <span class=\"mono\">{esc(ledger.target_name)}</span> &nbsp;|&nbsp;\n"
        f"        <strong>{'时间' if is_zh else 'Date (UTC)'}:</strong> <span class=\"mono\">{esc(ledger.generated_utc)}</span><br>\n"
        f"        <strong>{'清单 SHA-256' if is_zh else 'Manifest SHA-256'}:</strong> <span class=\"mono\">{esc(ledger.ledger_sha256)}</span>\n"
        f"      </div>\n    </header>\n"
        f"    <div class=\"disclaimer-strip\">{esc(_get_report_disclaimer(is_zh))}</div>\n"
        f"    <h2>{'1. 汇总统计' if is_zh else '1. Summary'}</h2>\n"
        f"    <table><thead><tr>"
        f"<th style=\"width:14%\">{'类别' if is_zh else 'Category'}</th>"
        f"<th style=\"width:46%\">{'检查范围' if is_zh else 'Scope'}</th>"
        f"<th class=\"num\" style=\"width:10%\">P0</th><th class=\"num\" style=\"width:10%\">P1</th>"
        f"<th class=\"num\" style=\"width:10%\">P2</th><th class=\"num\" style=\"width:10%\">{'小计' if is_zh else 'Count'}</th>"
        f"</tr></thead><tbody>{''.join(summary_rows)}</tbody></table>\n"
        f"    <h2>{f'2. 检出明细（共 {n_tot} 项）' if is_zh else f'2. Findings ({n_tot})'}</h2>\n"
        f"    {''.join(entries_html)}\n"
        f"    <h2>{f'3. 源文件清单（共 {len(ledger.manifest)} 项）' if is_zh else f'3. Source Files ({len(ledger.manifest)})'}</h2>\n"
        f"    <table><thead><tr>"
        f"<th style=\"width:38%\">{'文件路径' if is_zh else 'File'}</th>"
        f"<th class=\"num\" style=\"width:14%\">{'字节数' if is_zh else 'Bytes'}</th>"
        f"<th style=\"width:48%\">SHA-256</th>"
        f"</tr></thead><tbody>{manifest_rows}</tbody></table>\n"
        f"  </main>\n</body>\n</html>\n"
    )


def _char_visual_cols(ch: str) -> int:
    cp = ord(ch)
    if cp < 32:
        return 1
    return 2 if cp > 126 else 1


def _wrap_pdf_display_line(line: str, max_cols: int = 92, cont_indent: str = "    ") -> list[str]:
    clean = "".join(" " if ord(c) < 32 else c for c in line)
    if not clean:
        return [""]
    out: list[str] = []
    rem = clean
    prefix = ""
    while rem:
        cur = prefix + rem
        cols = 0
        cut_idx = len(cur)
        last_break = -1
        pref_len = len(prefix)
        for i, ch in enumerate(cur):
            w = _char_visual_cols(ch)
            if cols + w > max_cols and i > pref_len:
                cut_idx = i
                break
            cols += w
            if i >= pref_len and ch in (" ", "/", ":", ";", ",", "|", "-") and cols >= max_cols // 2:
                last_break = i + 1
        if cut_idx == len(cur):
            out.append(cur)
            break
        split_at = last_break if last_break > pref_len else cut_idx
        out.append(cur[:split_at].rstrip())
        rem = cur[split_at:].lstrip(" ")
        prefix = cont_indent
    return out or [""]


# Built-in PDF 1.4 Standard-14 `/Symbol` byte map for Greek & mathematical symbols outside WinAnsi (cp1252)
PDF_SYMBOL_CHAR_TO_BYTE: dict[str, int] = {
    "\u0393": 0x47,  # Gamma
    "\u0394": 0x44,  # Delta
    "\u0398": 0x51,  # Theta
    "\u039b": 0x4C,  # Lambda
    "\u03a0": 0x50,  # Pi
    "\u03a3": 0x53,  # Sigma
    "\u03a6": 0x46,  # Phi
    "\u03a8": 0x59,  # Psi
    "\u03a9": 0x57,  # Omega
    "\u03b1": 0x61,  # alpha
    "\u03b2": 0x62,  # beta
    "\u03b3": 0x67,  # gamma
    "\u03b4": 0x64,  # delta
    "\u03b5": 0x65,  # epsilon
    "\u03b6": 0x7A,  # zeta
    "\u03b7": 0x68,  # eta
    "\u03b8": 0x71,  # theta
    "\u03ba": 0x6B,  # kappa
    "\u03bb": 0x6C,  # lambda
    "\u03bc": 0x6D,  # Greek mu
    "\u03bd": 0x6E,  # nu
    "\u03be": 0x78,  # xi
    "\u03c0": 0x70,  # pi
    "\u03c1": 0x72,  # rho
    "\u03c3": 0x73,  # sigma
    "\u03c4": 0x74,  # tau
    "\u03c6": 0x66,  # phi
    "\u03c7": 0x63,  # chi
    "\u03c8": 0x79,  # psi
    "\u03c9": 0x77,  # omega
    "\u2212": 0x2D,  # minus sign
    "\u2194": 0xAB,  # left-right arrow
    "\u2192": 0xAE,  # rightwards arrow
    "\u2264": 0xA3,  # <=
    "\u221e": 0xA5,  # infinity
    "\u2265": 0xB3,  # >=
    "\u221d": 0xB5,  # proportional to
    "\u2202": 0xB6,  # partial differential
    "\u2260": 0xB9,  # !=
    "\u2261": 0xBA,  # ===
    "\u2248": 0xBB,  # approx
    "\u2229": 0xC7,  # intersection
    "\u222a": 0xC8,  # union
    "\u2282": 0xCC,  # subset
    "\u2286": 0xCD,  # subseteq
    "\u2208": 0xCE,  # element of
    "\u2209": 0xCF,  # not element of
    "\u221a": 0xD6,  # sqrt
    "\u2227": 0xD9,  # logical and
    "\u2228": 0xDA,  # logical or
    "\u2211": 0xE5,  # summation
}
PDF_SYMBOL_BYTE_TO_CHAR: dict[int, str] = {b: ch for ch, b in PDF_SYMBOL_CHAR_TO_BYTE.items()}


def _classify_pdf_char_slot(ch: str) -> str:
    code = ord(ch)
    if 32 <= code <= 126:
        return "ascii"
    if ch in PDF_SYMBOL_CHAR_TO_BYTE:
        return "symbol"
    try:
        ch.encode("cp1252")
        return "winansi"
    except UnicodeEncodeError:
        return "cjk"


def _split_pdf_font_runs(line: str) -> list[tuple[str, str]]:
    """Split `line` into `('ascii' | 'winansi' | 'symbol' | 'cjk', segment)` runs."""
    if not line:
        return []
    runs: list[tuple[str, str]] = []
    cur_slot = _classify_pdf_char_slot(line[0])
    buf: list[str] = [line[0]]
    for ch in line[1:]:
        slot = _classify_pdf_char_slot(ch)
        if slot == cur_slot:
            buf.append(ch)
        else:
            runs.append((cur_slot, "".join(buf)))
            cur_slot = slot
            buf = [ch]
    runs.append((cur_slot, "".join(buf)))
    return runs


def _build_symbol_tounicode_cmap_stream() -> bytes:
    entries = "\n".join(
        f"<{b:02X}> <{ord(ch):04X}>" for ch, b in sorted(PDF_SYMBOL_CHAR_TO_BYTE.items(), key=lambda x: x[1])
    )
    cmap = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (SymbolUCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Symbol-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
        f"{len(PDF_SYMBOL_CHAR_TO_BYTE)} beginbfchar\n{entries}\nendbfchar\n"
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")
    comp = zlib.compress(cmap)
    return f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream"


def write_minimal_deterministic_pdf(ledger: Any, out_pdf: Path, *, lang: str = "en") -> None:
    """Pure-stdlib vector-styled PDF 1.4 writer with Standard-14 WinAnsi + Courier + Symbol + CJK Type0 routing."""
    is_zh = lang.strip().lower() in ("zh", "zh-cn", "zh-hans", "cn")
    banner_hdr = (
        f"源数据与代码核验报告 - {ledger.target_name}"
        if is_zh
        else f"Source Data & Code Verification Report - {ledger.target_name}"
    )
    styled_rows: list[tuple[str, str]] = [
        ("banner_title", banner_hdr),
        ("banner_sub", f"{ledger.engine_label} | {_REPO_AUTHOR} | {_REPO_URL} | UTC: {ledger.generated_utc}"),
        ("meta_line", f"Manifest SHA-256: {ledger.ledger_sha256}"),
        (
            "meta_line",
            f"Summary: Total={len(ledger.findings)} (A={ledger.category_a_count}, B={ledger.category_b_count}, C={ledger.category_c_count})",
        ),
        ("spacer", ""),
        ("disclaimer", _get_report_disclaimer(is_zh)),
        ("spacer", ""),
    ]
    loc_lbl = "位置" if is_zh else "Location"
    rec_lbl = "原始记录" if is_zh else "Record"
    rule_lbl = "判定依据" if is_zh else "Rule"
    for r in ledger.findings:
        prio = str(getattr(r, "priority", "P1")).upper()
        styled_rows.append(
            (f"card_hdr:{prio}", f"{r.case_id} | {r.priority} | {r.category_code} | {r.rule_id} | {r.protected_identifier}")
        )
        styled_rows.append(("card_body", f"  {loc_lbl}: {r.coordinate}"))
        ex_txt = (getattr(r, "verbatim_excerpt_zh", "") or r.verbatim_excerpt) if is_zh else r.verbatim_excerpt
        ex_lines = (ex_txt or "").splitlines() or [""]
        styled_rows.append(("card_body", f"  {rec_lbl}: {ex_lines[0]}"))
        for sub_ln in ex_lines[1:]:
            if sub_ln.startswith("    "):
                styled_rows.append(("card_mono", f"  {sub_ln}"))
            else:
                styled_rows.append(("card_body", f"    {sub_ln}"))
        styled_rows.append(("card_body", f"  {rule_lbl}: {r.mechanical_definition}"))
        if r.has_numeric_pair and r.observed_value is not None and r.reference_value is not None and r.expected_abs_delta is not None:
            o_l = r.obs_label_zh if is_zh else r.obs_label_en
            rf_l = r.ref_label_zh if is_zh else r.ref_label_en
            d_l = r.delta_label_zh if is_zh else r.delta_label_en
            styled_rows.append(
                (
                    "card_metric",
                    f"  {o_l}: {r.observed_value:.4f} | {rf_l}: {r.reference_value:.4f} | {d_l}: {r.expected_abs_delta:.4f}",
                )
            )
        styled_rows.append(("spacer", ""))
    if ledger.manifest:
        styled_rows.append(
            ("section_hdr", "源文件 SHA-256 校验清单" if is_zh else "Cryptographic Source-File SHA-256 Manifest")
        )
    for m in ledger.manifest:
        styled_rows.append(("manifest", f"SHA256 {m.relative_path} ({m.byte_size} B): {m.sha256}"))

    lines: list[tuple[str, str]] = []
    for style_tag, rl in styled_rows:
        if style_tag == "card_mono":
            clean_mono = "".join(" " if ord(c) < 32 else c for c in rl).rstrip()
            vis_cols = sum(_char_visual_cols(ch) for ch in clean_mono)
            if vis_cols <= 106:
                lines.append(("card_mono", clean_mono))
            else:
                wrapped_m = _wrap_pdf_display_line(clean_mono, max_cols=106, cont_indent="        ")
                for wm in wrapped_m:
                    lines.append(("card_mono", wm))
            continue
        max_c = 84 if style_tag == "banner_title" else (112 if style_tag == "banner_sub" else 92)
        wrapped = _wrap_pdf_display_line(rl, max_cols=max_c, cont_indent="    ")
        for w_idx, w_ln in enumerate(wrapped):
            eff_tag = f"{style_tag}_cont" if (w_idx > 0 and style_tag.startswith("card_hdr")) else style_tag
            lines.append((eff_tag, w_ln))

    all_slots = {_classify_pdf_char_slot(ch) for _, ln in lines for ch in ln}
    needs_symbol = "symbol" in all_slots
    needs_cjk_cid = "cjk" in all_slots
    needs_mono = any(tag == "card_mono" for tag, _ in lines)

    def _esc_pdf_ascii(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    lines_per_page = 44
    chunks = [lines[i : i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)]
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # placeholder for /Pages
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    ]
    font_entries = ["/F1 3 0 R", "/F1B 4 0 R"]
    if needs_mono:
        mono_font_id = len(objs) + 1
        objs.append(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
        )
        font_entries.append(f"/F4 {mono_font_id} 0 R")
    if needs_symbol:
        sym_font_id = len(objs) + 1
        sym_cmap_id = sym_font_id + 1
        objs.append(
            f"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol /ToUnicode {sym_cmap_id} 0 R >>".encode("ascii")
        )
        objs.append(_build_symbol_tounicode_cmap_stream())
        font_entries.append(f"/F3 {sym_font_id} 0 R")
    if needs_cjk_cid:
        cjk_font_id = len(objs) + 1
        cjk_desc_id = cjk_font_id + 1
        objs.append(
            f"<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UTF16-H /DescendantFonts [{cjk_desc_id} 0 R] >>".encode(
                "ascii"
            )
        )
        objs.append(
            b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /STSong-Light /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 4 >> /DW 1000 /W [1 95 500] >>"
        )
        font_entries.append(f"/F2 {cjk_font_id} 0 R")

    font_res = f"/Font << {' '.join(font_entries)} >>"
    first_page_id = len(objs) + 1
    kids_str = " ".join(f"{first_page_id + 2 * k} 0 R" for k in range(len(chunks)))
    objs[1] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(chunks)} >>".encode("ascii")

    for k, page_lines in enumerate(chunks):
        cid = first_page_id + 2 * k + 1
        gfx_cmds: list[str] = ["q"]
        txt_cmds: list[str] = ["BT"]

        if k == 0:
            # Institutional dark-navy vector header banner & slate summary frame
            gfx_cmds.append("0.08 0.14 0.26 rg 28 776 539 46 re f")
            gfx_cmds.append("0.95 0.96 0.98 rg 0.80 0.84 0.90 RG 0.6 w 28 734 539 36 re B")
        else:
            gfx_cmds.append("0.08 0.14 0.26 rg 28 814 539 6 re f")
        # Subtle footer rule
        gfx_cmds.append("0.84 0.87 0.91 RG 0.5 w 28 28 m 567 28 l S")

        y_pos = 804.0 if k == 0 else 794.0
        for style_tag, ln in page_lines:
            if style_tag == "banner_title":
                y_pos = 801.0
            elif style_tag == "banner_sub":
                y_pos = 785.0
            elif style_tag == "meta_line" and y_pos > 760.0:
                y_pos = 755.0

            if style_tag.startswith("card_hdr:") and ln:
                prio = style_tag.split(":", 1)[1]
                gfx_cmds.append(f"0.95 0.96 0.99 rg 30 {y_pos - 3.6:.1f} 535 14.4 re f")
                accent = (
                    "0.78 0.16 0.18"
                    if prio == "P0"
                    else ("0.85 0.46 0.04" if prio == "P1" else "0.18 0.42 0.72")
                )
                gfx_cmds.append(f"{accent} rg 30 {y_pos - 3.6:.1f} 3.2 14.4 re f")
            elif style_tag == "section_hdr" and ln:
                gfx_cmds.append(f"0.92 0.94 0.97 rg 30 {y_pos - 3.6:.1f} 535 14.4 re f")
            elif style_tag == "card_mono" and ln:
                gfx_cmds.append(f"0.965 0.975 0.99 rg 36 {y_pos - 3.6:.1f} 528 14.6 re f")
                gfx_cmds.append(f"0.86 0.89 0.94 rg 31.2 {y_pos - 3.6:.1f} 1.2 15.6 re f")
            elif style_tag in ("card_body", "card_metric") and ln:
                gfx_cmds.append(f"0.86 0.89 0.94 rg 31.2 {y_pos - 3.6:.1f} 1.2 15.6 re f")

            txt_cmds.append(f"1 0 0 1 38 {y_pos:.1f} Tm")
            if not ln:
                y_pos -= 11.0
                continue

            is_banner = style_tag in ("banner_title", "banner_sub")
            is_bold = style_tag == "banner_title" or style_tag.startswith("card_hdr") or style_tag == "section_hdr"
            fsize = (
                10.2
                if style_tag == "banner_title"
                else (7.6 if style_tag == "disclaimer" else (8.4 if style_tag == "banner_sub" else (8.0 if style_tag == "card_mono" else 8.7)))
            )
            txt_cmds.append("1 1 1 rg" if is_banner else ("0.35 0.40 0.48 rg" if style_tag == "disclaimer" else "0.10 0.13 0.19 rg"))
            latin_font = "/F4" if style_tag == "card_mono" else ("/F1B" if is_bold else "/F1")

            for slot, seg in _split_pdf_font_runs(ln):
                if slot == "ascii":
                    txt_cmds.append(f"{latin_font} {fsize:.1f} Tf ({_esc_pdf_ascii(seg)}) Tj")
                elif slot == "winansi":
                    hx = seg.encode("cp1252").hex().upper()
                    txt_cmds.append(f"{latin_font} {fsize:.1f} Tf <{hx}> Tj")
                elif slot == "symbol":
                    hx = bytes(PDF_SYMBOL_CHAR_TO_BYTE[c] for c in seg).hex().upper()
                    txt_cmds.append(f"/F3 {fsize:.1f} Tf <{hx}> Tj")
                else:
                    hx = seg.encode("utf-16-be").hex().upper()
                    txt_cmds.append(f"/F2 {fsize:.1f} Tf <{hx}> Tj")

            y_pos -= 18.0 if style_tag == "banner_sub" else 15.6

        gfx_cmds.append("Q")
        txt_cmds.append("ET")
        comp = zlib.compress(("\n".join(gfx_cmds) + "\n" + "\n".join(txt_cmds)).encode("ascii"))
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << {font_res} >> /Contents {cid} 0 R >>".encode(
                "ascii"
            )
        )
        objs.append(f"<< /Length {len(comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + comp + b"\nendstream")

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(bytes(buf))

def _find_headless_chromium_binary() -> str | None:
    import shutil

    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for c in candidates:
        if Path(c).is_file():
            return c
    for cmd in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


def _try_browser_html_to_pdf(html_path: Path, out_pdf: Path) -> bool:
    browser = _find_headless_chromium_binary()
    if not browser:
        return False
    file_uri = html_path.resolve().as_uri()
    out_pdf.unlink(missing_ok=True)
    try:
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf.resolve()}",
                file_uri,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=45,
            check=True,
        )
        return out_pdf.is_file() and out_pdf.stat().st_size > 512
    except Exception:
        out_pdf.unlink(missing_ok=True)
        return False


def compile_pdf_from_html(
    html_str: str,
    ledger: Any,
    out_pdf: Path,
    *,
    lang: str = "en",
    html_out_path: Path | None = None,
    renderer_script: Path | None = None,
) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = html_out_path
    cleanup_html = False
    if tmp_html is None:
        fd, tp = tempfile.mkstemp(prefix="verify_report_", suffix=".html")
        os.close(fd)
        tmp_html = Path(tp)
        cleanup_html = True
    try:
        tmp_html.parent.mkdir(parents=True, exist_ok=True)
        tmp_html.write_text(html_str, encoding="utf-8")
        if renderer_script is not None and renderer_script.is_file():
            subprocess.run([sys.executable, str(renderer_script), str(tmp_html), str(out_pdf)], timeout=90, check=True)
            return
        use_browser = (
            "unittest" not in sys.modules
            and not os.environ.get("SCIAUDIT_STDLIB_PDF")
            and (
                bool(os.environ.get("SCIAUDIT_BROWSER_PDF"))
                or not sys.platform.startswith("linux")
                or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            )
        )
        if use_browser:
            if _try_browser_html_to_pdf(tmp_html, out_pdf):
                return
        write_minimal_deterministic_pdf(ledger, out_pdf, lang=lang)
    finally:
        if cleanup_html and tmp_html.exists():
            tmp_html.unlink(missing_ok=True)
