"""Unit & false-positive-immunity tests for live OOXML `<f>` formula forensics (`CORE-STAT-006`)."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from sciaudit.engine import audit_directory
from sciaudit.io_utils import index_to_col_letters, read_tables


def _write_custom_ooxml(path: Path, sheet_name: str, row_specs: list[tuple[int, list[dict]]]) -> Path:
    """Build a valid OOXML `.xlsx` with explicit `<f>` (normal/shared/array) and `<v>` cells."""
    shared_strings: list[str] = []
    ss_map: dict[str, int] = {}

    def _intern(s: str) -> int:
        if s not in ss_map:
            ss_map[s] = len(shared_strings)
            shared_strings.append(s)
        return ss_map[s]

    row_xmls: list[str] = []
    for r_num, cells in row_specs:
        c_xmls: list[str] = []
        for c in cells:
            col_idx = c["col"]
            ref = f"{index_to_col_letters(col_idx)}{r_num}"
            val = c.get("val")
            formula = c.get("f")
            f_attrs = c.get("f_attrs", "")

            f_tag = ""
            if formula is not None:
                attr_str = f" {f_attrs.strip()}" if f_attrs.strip() else ""
                if formula == "":
                    f_tag = f"<f{attr_str}/>"
                else:
                    f_tag = f"<f{attr_str}>{xml_escape(formula)}</f>"

            if isinstance(val, str):
                idx = _intern(val)
                c_xmls.append(f'<c r="{ref}" t="s">{f_tag}<v>{idx}</v></c>')
            elif isinstance(val, (int, float)):
                c_xmls.append(f'<c r="{ref}">{f_tag}<v>{val}</v></c>')
            elif f_tag:
                c_xmls.append(f'<c r="{ref}">{f_tag}</c>')
        if c_xmls:
            row_xmls.append(f'<row r="{r_num}">{"".join(c_xmls)}</row>')

    ws_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(row_xmls)}</sheetData></worksheet>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{xml_escape(sheet_name)}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = [
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
    ]
    if shared_strings:
        rels.append(
            '<Relationship Id="rId2" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" '
            'Target="sharedStrings.xml"/>'
        )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{"".join(rels)}</Relationships>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )
    ct = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>',
    ]
    if shared_strings:
        ct.append(
            '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Default Extension="xml" ContentType="application/xml"/>{"".join(ct)}</Types>'
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/worksheets/sheet1.xml", ws_xml)
        if shared_strings:
            ss_items = "".join(f"<si><t>{xml_escape(s)}</t></si>" for s in shared_strings)
            zf.writestr(
                "xl/sharedStrings.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">{ss_items}</sst>',
            )
    return path


class TestXlsxLiveFormulas(unittest.TestCase):
    def test_stale_formula_cache_caught_in_fast_gate(self) -> None:
        """Edited input cell under manual calculation leaves stale `<v>` contradicting `<f>`."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "stale_cache.xlsx"
            _write_custom_ooxml(
                fp,
                "Fig2a",
                [
                    (1, [{"col": 0, "val": "Mouse"}, {"col": 1, "val": "Tumor_Vol"}]),
                    (2, [{"col": 0, "val": "M1"}, {"col": 1, "val": 10.0}]),
                    (3, [{"col": 0, "val": "M2"}, {"col": 1, "val": 20.0}]),
                    (4, [{"col": 0, "val": "M3"}, {"col": 1, "val": 30.0}]),
                    # True AVERAGE(B2:B4) is 20.0, but stale cached <v> still says 14.5!
                    (5, [{"col": 0, "val": "Mean"}, {"col": 1, "f": "AVERAGE(B2:B4)", "val": 14.5}]),
                ],
            )
            rep = audit_directory(fp, mode="fast-gate")
            hits = [a for a in rep.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].certainty, "DETERMINISTIC")
            self.assertEqual(hits[0].priority, "P0")
            self.assertEqual(hits[0].evidence["pattern"], "stale_or_tampered_formula_cache")
            self.assertAlmostEqual(hits[0].evidence["violations"][0]["recalculated_value"], 20.0)

    def test_shared_formula_expansion_and_cross_column_drift(self) -> None:
        """OOXML `t='shared'` dragged across B6,C6,E6 while D6 mistakenly averages Column C."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "shared_drift.xlsx"
            _write_custom_ooxml(
                fp,
                "Benchmarks",
                [
                    (
                        1,
                        [
                            {"col": 0, "val": "Fold"},
                            {"col": 1, "val": "AUC"},
                            {"col": 2, "val": "F1"},
                            {"col": 3, "val": "PPV"},
                            {"col": 4, "val": "NPV"},
                        ],
                    ),
                    (2, [{"col": 0, "val": "F1"}, {"col": 1, "val": 0.80}, {"col": 2, "val": 0.70}, {"col": 3, "val": 0.90}, {"col": 4, "val": 0.85}]),
                    (3, [{"col": 0, "val": "F2"}, {"col": 1, "val": 0.82}, {"col": 2, "val": 0.72}, {"col": 3, "val": 0.92}, {"col": 4, "val": 0.87}]),
                    (4, [{"col": 0, "val": "F3"}, {"col": 1, "val": 0.84}, {"col": 2, "val": 0.74}, {"col": 3, "val": 0.94}, {"col": 4, "val": 0.89}]),
                    (5, [{"col": 0, "val": "F4"}, {"col": 1, "val": 0.86}, {"col": 2, "val": 0.76}, {"col": 3, "val": 0.96}, {"col": 4, "val": 0.91}]),
                    (
                        6,
                        [
                            {"col": 0, "val": "Mean"},
                            # Shared formula master at B6, followers at C6 and E6; D6 manually broken -> AVERAGE(C2:C5)!
                            {"col": 1, "f": "AVERAGE(B2:B5)", "f_attrs": 't="shared" ref="B6:E6" si="0"', "val": 0.83},
                            {"col": 2, "f": "", "f_attrs": 't="shared" si="0"', "val": 0.73},
                            {"col": 3, "f": "AVERAGE(C2:C5)", "val": 0.73},
                            {"col": 4, "f": "", "f_attrs": 't="shared" si="0"', "val": 0.88},
                        ],
                    ),
                ],
            )
            tbls = read_tables(fp)
            self.assertEqual(tbls[0].sheet_formulas[(6, 2)], "AVERAGE(C2:C5)")
            self.assertEqual(tbls[0].sheet_formulas[(6, 4)], "AVERAGE(E2:E5)")

            rep = audit_directory(fp, mode="fast-gate")
            hits = [a for a in rep.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].certainty, "DETERMINISTIC")
            v0 = hits[0].evidence["violations"][0]
            self.assertEqual(v0["kind"], "cross_column_drift")
            self.assertEqual(v0["cell"], "D6")
            self.assertEqual(v0["expected_formula"], "=AVERAGE(D2:D5)")

    def test_peer_range_truncation_caught_while_ragged_blank_column_ignored(self) -> None:
        """Truncating a populated cell vs peers fires P0, whereas stopping early on an empty cell does NOT."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Real bug: D6 omits populated D5 (=0.99) while B6, C6, E6 include row 5
            bug_fp = Path(tmp) / "trunc_bug.xlsx"
            _write_custom_ooxml(
                bug_fp,
                "Sheet1",
                [
                    (1, [{"col": 0, "val": "Rep"}, {"col": 1, "val": "G1"}, {"col": 2, "val": "G2"}, {"col": 3, "val": "G3"}, {"col": 4, "val": "G4"}]),
                    (2, [{"col": 0, "val": "R1"}, {"col": 1, "val": 1.0}, {"col": 2, "val": 2.0}, {"col": 3, "val": 3.0}, {"col": 4, "val": 4.0}]),
                    (3, [{"col": 0, "val": "R2"}, {"col": 1, "val": 1.2}, {"col": 2, "val": 2.2}, {"col": 3, "val": 3.0}, {"col": 4, "val": 4.2}]),
                    (4, [{"col": 0, "val": "R3"}, {"col": 1, "val": 1.4}, {"col": 2, "val": 2.4}, {"col": 3, "val": 3.0}, {"col": 4, "val": 4.4}]),
                    (5, [{"col": 0, "val": "R4"}, {"col": 1, "val": 1.6}, {"col": 2, "val": 2.6}, {"col": 3, "val": 9.0}, {"col": 4, "val": 4.6}]),
                    (
                        6,
                        [
                            {"col": 0, "val": "Mean"},
                            {"col": 1, "f": "AVERAGE(B2:B5)", "val": 1.3},
                            {"col": 2, "f": "AVERAGE(C2:C5)", "val": 2.3},
                            {"col": 3, "f": "AVERAGE(D2:D4)", "val": 3.0},  # Omitted populated D5=9.0!
                            {"col": 4, "f": "AVERAGE(E2:E5)", "val": 4.3},
                        ],
                    ),
                ],
            )
            rep_bug = audit_directory(bug_fp, mode="fast-gate")
            bug_hits = [a for a in rep_bug.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(len(bug_hits), 1)
            self.assertEqual(bug_hits[0].evidence["violations"][0]["kind"], "peer_range_truncation")
            self.assertEqual(bug_hits[0].evidence["violations"][0]["cell"], "D6")

            # 2. Legitimate ragged cohort: G3 only has 3 mice (D5 is empty), plus right-hand Total column!
            clean_fp = Path(tmp) / "ragged_clean.xlsx"
            _write_custom_ooxml(
                clean_fp,
                "Sheet1",
                [
                    (1, [{"col": 0, "val": "Rep"}, {"col": 1, "val": "G1"}, {"col": 2, "val": "G2"}, {"col": 3, "val": "G3"}, {"col": 4, "val": "G4"}, {"col": 5, "val": "Total"}]),
                    (2, [{"col": 0, "val": "R1"}, {"col": 1, "val": 1.0}, {"col": 2, "val": 2.0}, {"col": 3, "val": 3.0}, {"col": 4, "val": 4.0}, {"col": 5, "f": "SUM(B2:E2)", "val": 10.0}]),
                    (3, [{"col": 0, "val": "R2"}, {"col": 1, "val": 1.2}, {"col": 2, "val": 2.2}, {"col": 3, "val": 3.2}, {"col": 4, "val": 4.2}, {"col": 5, "f": "SUM(B3:E3)", "val": 10.8}]),
                    (4, [{"col": 0, "val": "R3"}, {"col": 1, "val": 1.4}, {"col": 2, "val": 2.4}, {"col": 3, "val": 3.4}, {"col": 4, "val": 4.4}, {"col": 5, "f": "SUM(B4:E4)", "val": 11.6}]),
                    # D5 is blank (no mouse 4 in G3)
                    (5, [{"col": 0, "val": "R4"}, {"col": 1, "val": 1.6}, {"col": 2, "val": 2.6}, {"col": 4, "val": 4.6}, {"col": 5, "f": "SUM(B5:E5)", "val": 8.8}]),
                    (
                        6,
                        [
                            {"col": 0, "val": "Mean"},
                            {"col": 1, "f": "AVERAGE(B2:B5)", "val": 1.3},
                            {"col": 2, "f": "AVERAGE(C2:C5)", "val": 2.3},
                            {"col": 3, "f": "AVERAGE(D2:D4)", "val": 3.2},
                            {"col": 4, "f": "AVERAGE(E2:E5)", "val": 4.3},
                            {"col": 5, "f": "SUM(B6:E6)", "val": 11.1},
                        ],
                    ),
                ],
            )
            rep_clean = audit_directory(clean_fp, mode="standard")
            self.assertEqual([a for a in rep_clean.alerts if a.rule_id == "CORE-STAT-006"], [])

    def test_display_rounded_cached_value_not_false_flagged(self) -> None:
        """Exporter storing 3-decimal rounded `<v>` (0.333 for 1/3) must NOT trigger stale-cache FP."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "rounded_export.xlsx"
            _write_custom_ooxml(
                fp,
                "Sheet1",
                [
                    (1, [{"col": 0, "val": "Item"}, {"col": 1, "val": "Score"}]),
                    (2, [{"col": 0, "val": "A"}, {"col": 1, "val": 0.0}]),
                    (3, [{"col": 0, "val": "B"}, {"col": 1, "val": 0.0}]),
                    (4, [{"col": 0, "val": "C"}, {"col": 1, "val": 1.0}]),
                    (5, [{"col": 0, "val": "Mean"}, {"col": 1, "f": "AVERAGE(B2:B4)", "val": 0.333}]),
                ],
            )
            rep = audit_directory(fp, mode="standard")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "CORE-STAT-006"], [])

    def test_sandwiched_revision_row_tiering_standard_vs_fast_gate(self) -> None:
        """Whole-row revision omission (Mouse_5 added above Mean) emits P1 in standard, 0 in fast-gate."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "sandwiched.xlsx"
            _write_custom_ooxml(
                fp,
                "RevisionTable",
                [
                    (1, [{"col": 0, "val": "Animal"}, {"col": 1, "val": "Dose_Low"}, {"col": 2, "val": "Dose_High"}]),
                    (2, [{"col": 0, "val": "Mouse_1"}, {"col": 1, "val": 10.0}, {"col": 2, "val": 20.0}]),
                    (3, [{"col": 0, "val": "Mouse_2"}, {"col": 1, "val": 12.0}, {"col": 2, "val": 22.0}]),
                    (4, [{"col": 0, "val": "Mouse_3"}, {"col": 1, "val": 14.0}, {"col": 2, "val": 24.0}]),
                    (5, [{"col": 0, "val": "Mouse_4"}, {"col": 1, "val": 16.0}, {"col": 2, "val": 26.0}]),
                    # Revision-added Mouse_5 right above Mean, omitted from both B7 and C7 formulas!
                    (6, [{"col": 0, "val": "Mouse_5"}, {"col": 1, "val": 30.0}, {"col": 2, "val": 50.0}]),
                    (
                        7,
                        [
                            {"col": 0, "val": "Mean"},
                            {"col": 1, "f": "AVERAGE(B2:B5)", "val": 13.0},
                            {"col": 2, "f": "AVERAGE(C2:C5)", "val": 23.0},
                        ],
                    ),
                ],
            )
            rep_std = audit_directory(fp, mode="standard")
            std_hits = [a for a in rep_std.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(len(std_hits), 1)
            self.assertEqual(std_hits[0].priority, "P1")
            self.assertEqual(std_hits[0].certainty, "HIGH_CONFIDENCE")

            rep_fg = audit_directory(fp, mode="fast-gate")
            fg_hits = [a for a in rep_fg.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(fg_hits, [])

    def test_horizontal_row_drift_and_composite_math_evaluator(self) -> None:
        """Horizontal row-wise replicate drift (`F4=AVERAGE(B3:E3)`) and composite `STDEV.S` / `%` stale cache."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "horiz_and_math.xlsx"
            _write_custom_ooxml(
                fp,
                "AssayPlate",
                [
                    (1, [{"col": 0, "val": "Gene"}, {"col": 1, "val": "R1"}, {"col": 2, "val": "R2"}, {"col": 3, "val": "R3"}, {"col": 4, "val": "R4"}, {"col": 5, "val": "RowMean"}, {"col": 6, "val": "RelChange"}]),
                    (2, [{"col": 0, "val": "TP53"}, {"col": 1, "val": 10.0}, {"col": 2, "val": 12.0}, {"col": 3, "val": 14.0}, {"col": 4, "val": 16.0}, {"col": 5, "f": "AVERAGE(B2:E2)", "val": 13.0}, {"col": 6, "f": "(E2-B2)/B2*100%", "val": 0.6}]),
                    (3, [{"col": 0, "val": "EGFR"}, {"col": 1, "val": 20.0}, {"col": 2, "val": 22.0}, {"col": 3, "val": 24.0}, {"col": 4, "val": 26.0}, {"col": 5, "f": "AVERAGE(B3:E3)", "val": 23.0}, {"col": 6, "f": "(E3-B3)/B3*100%", "val": 0.3}]),
                    # Row 4 Bug 1: F4 accidentally copies row 3 (`AVERAGE(B3:E3)` = 23.0 instead of row 4 = 43.0)
                    # Row 4 Bug 2: G4 has stale cache 0.95 instead of (46-40)/40 = 0.15
                    (4, [{"col": 0, "val": "KRAS"}, {"col": 1, "val": 40.0}, {"col": 2, "val": 42.0}, {"col": 3, "val": 44.0}, {"col": 4, "val": 46.0}, {"col": 5, "f": "AVERAGE(B3:E3)", "val": 23.0}, {"col": 6, "f": "(E4-B4)/B4*100%", "val": 0.95}]),
                    (5, [{"col": 0, "val": "MYC"}, {"col": 1, "val": 30.0}, {"col": 2, "val": 32.0}, {"col": 3, "val": 34.0}, {"col": 4, "val": 36.0}, {"col": 5, "f": "AVERAGE(B5:E5)", "val": 33.0}, {"col": 6, "f": "(E5-B5)/B5*100%", "val": 0.2}]),
                ],
            )
            rep = audit_directory(fp, mode="fast-gate")
            hits = [a for a in rep.alerts if a.rule_id == "CORE-STAT-006"]
            self.assertEqual(len(hits), 2)
            patterns = {h.evidence["pattern"] for h in hits}
            self.assertEqual(patterns, {"stale_or_tampered_formula_cache", "peer_formula_drift_or_truncated_range"})

    def test_excel_unary_power_precedence_and_wildcard_suppression_immunity(self) -> None:
        """Verify exact Excel `=-2^2 == +4`, `=2^3^2 == 64`, `=EXP(-B2^2/2)`, and P0 wildcard suppression guard."""
        from sciaudit.core.xlsx_formulas import eval_local_excel_formula
        from sciaudit.engine import _should_suppress_alert
        from sciaudit.types import Alert

        self.assertAlmostEqual(eval_local_excel_formula("=-2^2", {}, set(), (1, 0)) or 0.0, 4.0)
        self.assertAlmostEqual(eval_local_excel_formula("=2^3^2", {}, set(), (1, 0)) or 0.0, 64.0)
        self.assertAlmostEqual(eval_local_excel_formula("=2^-2", {}, set(), (1, 0)) or 0.0, 0.25)
        self.assertAlmostEqual(
            eval_local_excel_formula("=EXP(-B2^2/2)", {(2, 1): 2.0}, set(), (3, 1)) or 0.0,
            7.38905609893065,
        )

        p0_formula_alert = Alert(
            rule_id="CORE-STAT-006",
            severity="CRITICAL",
            priority="P0",
            title="Spreadsheet cached value contradicts live cell formula",
            message="loss diff mismatch",
        )
        self.assertFalse(
            _should_suppress_alert(p0_formula_alert, [{"rule_id": "*", "context_keywords": ["loss", "diff"]}])
        )


if __name__ == "__main__":
    unittest.main()
