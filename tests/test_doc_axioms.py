"""Unit & end-to-end integration tests for native `sciaudit.domains.doc_axioms`."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import sciaudit
from sciaudit.cli import _UNCLE_SAM_ASCII, _select_uncle_sam_banner
from sciaudit.cli import main as cli_main
from sciaudit.domains.doc_axioms import audit_document_file, normalize_medical_typography


class TestNativeDocAxioms(unittest.TestCase):
    def test_lancet_typography_normalization(self) -> None:
        raw = "Men 6·4 (1·2, 2·6) in 14\u2009200 patients; diff −0·04"
        self.assertEqual(
            normalize_medical_typography(raw),
            "Men 6.4 (1.2, 2.6) in 14,200 patients; diff -0.04",
        )

    def test_jats_xml_catches_all_five_rules_via_native_audit_directory_and_cli(self) -> None:
        jats_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <article>
          <front><article-meta><abstract>
            <p>Model AUROC was 0.94<sup>1</sup> (95% CI, 0.89 to 0.97) in validation, whereas PPV was 0.97 (95% CI, 0.82 to 1.13).</p>
            <p>Nephrotoxic exposure occurred in 1978/11,158 (8.8%) patients.</p>
          </abstract></article-meta></front>
          <body>
            <p>Pairwise sensitivity difference Se: -43.5 (-58.3, 28.8), p&lt;0.001.</p>
            <table-wrap>
              <label>Table S4</label>
              <caption>Time-dependent hazard ratios and performance</caption>
              <table>
                <thead>
                  <tr><th>Variable</th><th>HR (95% CI)</th><th>Observed 90 day risk (%)</th></tr>
                </thead>
                <tbody>
                  <tr><td>Non-HDL high</td><td>6·4 (1·2, 2·6)</td><td>1.241 (1.132 to 1.360)</td></tr>
                  <tr><td>CAC Density</td><td>0.98 (0.68-1.11)</td><td>0.886 (0.809 to 0.972)</td></tr>
                  <tr><td>D statistic</td></tr>
                  <tr><td>Pooled effect</td><td>1.234 (1.133 to 1.336)</td><td>0.520 (0.480 to 0.560)</td></tr>
                </tbody>
              </table>
            </table-wrap>
          </body>
        </article>
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manuscript.xml"
            p.write_text(jats_xml, encoding="utf-8")

            # Direct unit call
            fds_std, _ = audit_document_file(p, mode="standard")
            self.assertEqual(
                {f.rule_id for f in fds_std},
                {"DOC-STAT-001", "DOC-STAT-002", "DOC-STAT-003", "DOC-STAT-004", "DOC-STAT-005"},
            )
            self.assertEqual(len(fds_std), 5)

            # Native `audit_directory` standard vs fast-gate
            rep_std = sciaudit.audit_directory(p, mode="standard")
            self.assertIn("doc_axioms", rep_std.active_profiles)
            self.assertEqual(len(rep_std.files_scanned), 1)
            self.assertEqual(
                {a.rule_id for a in rep_std.alerts},
                {"DOC-STAT-001", "DOC-STAT-002", "DOC-STAT-003", "DOC-STAT-004", "DOC-STAT-005"},
            )

            rep_fg = sciaudit.audit_directory(p, mode="fast-gate")
            self.assertEqual(
                {a.rule_id for a in rep_fg.alerts},
                {"DOC-STAT-001", "DOC-STAT-002", "DOC-STAT-004", "DOC-STAT-005"},
            )

            # CLI scan exits 0 cleanly and prints DOC-STAT alerts
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["scan", str(p), "--mode", "fast-gate"])
            self.assertEqual(rc, 0)
            self.assertIn("DOC-STAT-001", buf.getvalue())
            self.assertIn("DOC-STAT-005", buf.getvalue())

            # Opt-out environment variable cleanly disables doc_axioms
            with mock.patch.dict(os.environ, {"SCIAUDIT_DISABLE_DOC_AXIOMS": "1"}):
                rep_off = sciaudit.audit_directory(p, mode="standard")
                self.assertEqual(rep_off.alerts, [])
                self.assertEqual(rep_off.files_scanned, [])

    def test_docx_and_html_extraction_with_superscript_stripping(self) -> None:
        doc_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p>
              <w:r><w:t>Clean AUROC was 0.91</w:t></w:r>
              <w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>2</w:t></w:r>
              <w:r><w:t> (95% CI, 0.87 to 0.95) and Sensitivity was 1.18 (95% CI, 0.92 to 1.24).</w:t></w:r>
            </w:p>
          </w:body>
        </w:document>
        """
        html_src = (
            "<html><body>"
            "<p>External validation yielded AUROC 0.88<sup>a</sup> (95% CI, 0.83-0.93), "
            "while specificity reached 0.95 (95% CI, 0.89 to 1.07).</p>"
            "</body></html>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docx_p = root / "supplement.docx"
            with zipfile.ZipFile(docx_p, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)
            html_p = root / "fulltext.html"
            html_p.write_text(html_src, encoding="utf-8")

            rep_docx = sciaudit.audit_directory(docx_p, mode="fast-gate")
            self.assertTrue(any(a.rule_id == "DOC-STAT-002" for a in rep_docx.alerts))
            self.assertEqual(len(rep_docx.alerts), 1)

            rep_html = sciaudit.audit_directory(html_p, mode="fast-gate")
            self.assertTrue(any(a.rule_id == "DOC-STAT-002" for a in rep_html.alerts))
            self.assertEqual(len(rep_html.alerts), 1)

    def test_uncle_sam_classic_windows_conhost_uses_ascii_fallback(self) -> None:
        clean_env = {k: v for k, v in os.environ.items() if k not in ("WT_SESSION", "TERM_PROGRAM")}
        with mock.patch.object(sys, "platform", "win32"), mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertEqual(_select_uncle_sam_banner(), _UNCLE_SAM_ASCII)



    def test_percentage_table_rows_plural_cis_cross_col_pvalue_and_pdf_folder_no_backend(self) -> None:
        import importlib.util
        import shutil
        from contextlib import redirect_stderr

        from sciaudit.domains.doc_axioms.axioms import audit_segments
        from sciaudit.domains.doc_axioms.extractors import _parse_layout_pages_to_segments
        from sciaudit.io_utils import read_delimited_with_raw

        # 1. Percentage-bearing intervals under `Table S4` + plural `95% CIs` stub (Lancet #001 pattern)
        page_s4 = "\n".join([
            "Table S4 Sensitivity analyses for primary endpoint",
            "                                                    SOF/DCV                           SOF/VEL",
            " SVR12                                              294 (97.4%)                       292 (95%)",
            " 90% CrIs, uninformative priors                     2.2% (-0.2%, 4.8%) P=0.93         Reference",
            " 95% CIs                                            2.2% (-0.7%, -5.2%) p=0.14        Reference",
        ])
        segs = _parse_layout_pages_to_segments([page_s4])
        fds, _ = audit_segments("supplement.pdf", segs)
        self.assertEqual(len(fds), 1)
        self.assertEqual(fds[0].rule_id, "DOC-STAT-001")
        self.assertIn("2.2% (-0.7%, -5.2%)", fds[0].message)

        # 2. Adjacent-column `p=0.001 (-0.32, -0.06)` from pdfplumber must NOT false-fire as point estimate 0.001
        glued_page = "\n".join([
            "Table S2 Subgroup treatment differences (95% CI)",
            " Regimen   (0.08, 0.33) p=0.001 (-0.32, -0.06) p=0.005",
        ])
        segs_glued = _parse_layout_pages_to_segments([glued_page])
        fds_glued, _ = audit_segments("glued.pdf", segs_glued)
        self.assertEqual(fds_glued, [])

        # 3. Clause splitter after `, whereas` (verifying \b word boundary without control char)
        jats_clause = "<article><body><p>Calibration slope was 1.12 (0.95 to 1.31), whereas AUROC was 0.96 (0.88 to 1.09).</p></body></article>"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xp = root / "clause.xml"
            xp.write_text(jats_clause, encoding="utf-8")
            fds_c, _ = audit_document_file(xp, mode="fast-gate")
            self.assertEqual([f.rule_id for f in fds_c], ["DOC-STAT-002"])

            # 4. PDF-only folder without any PDF backend must surface [PARSE_ERROR] and exit 1
            pdf_dir = root / "pdf_only"
            pdf_dir.mkdir()
            (pdf_dir / "supp.pdf").write_bytes(b"%PDF-1.4\n" + b"0" * 128)
            orig_find = importlib.util.find_spec
            with (
                mock.patch.object(shutil, "which", return_value=None),
                mock.patch.object(
                    importlib.util,
                    "find_spec",
                    side_effect=lambda name, *a, **k: None if name in ("pdfplumber", "pypdf") else orig_find(name, *a, **k),
                ),
                mock.patch.dict(sys.modules, {"pdfplumber": None, "pypdf": None}),
            ):
                out_b, err_b = io.StringIO(), io.StringIO()
                with redirect_stdout(out_b), redirect_stderr(err_b):
                    rc_folder = cli_main(["scan", str(pdf_dir)])
                self.assertEqual(rc_folder, 1)
                self.assertIn("[PARSE_ERROR]", out_b.getvalue())
                self.assertIn("pip install pdfplumber pypdf", out_b.getvalue())

            # 5. UTF-16 BOM delimited export + shorthand missing-file clean error
            u16 = root / "unicode_excel.tsv"
            u16.write_bytes("Model\tp_value\nA\t1.40\n".encode("utf-16"))
            rows_u16, _ = read_delimited_with_raw(u16)
            self.assertEqual(rows_u16[0], ["Model", "p_value"])

            out_s, err_s = io.StringIO(), io.StringIO()
            with redirect_stdout(out_s), redirect_stderr(err_s):
                rc_typo = cli_main([str(root / "typo_missing.xlsx")])
            self.assertEqual(rc_typo, 1)
            self.assertIn("Error: Audit target does not exist", err_s.getvalue())


if __name__ == "__main__":
    unittest.main()
