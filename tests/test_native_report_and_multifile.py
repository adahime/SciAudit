"""Unit tests for native report compilation, multi-file staging, TUI console, and stacked-sheet topology."""

from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from sciaudit import (
    VERSION,
    audit_targets,
    compile_verified_dual_track_pack,
    write_xlsx,
)
from sciaudit.cli import main as cli_main
from sciaudit.core.tui_console import (
    complete_line_candidates,
    format_retro_banner,
    run_drop_batch_export,
    run_interactive_console,
    strip_dragged_quotes,
)


class TestNativeReportsMultifileAndStackedTopology(unittest.TestCase):
    def test_column_footprint_closure_splits_narrow_above_wide_stacked_sheets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wb_path = Path(td) / "stacked_panels.xlsx"
            rows = [
                ["Tukey Multiple Comparisons", "p value", None, None, None, None],
                ["Ctrl vs Cohort_A", 0.0012, None, None, None, None],
                ["Ctrl vs Cohort_B", 0.4821, None, None, None, None],
                [None, None, None, None, None, None],
                ["Duration of investigations", "Phase_I", None, "Phase_II", None, None],
                [None, "Strain_Alpha", "Strain_Beta", "Strain_Alpha", "Strain_Beta", "Strain_Gamma"],
                [None, 1.24102, 0.73456, 3.43823, 0.78970, 3.96113],
                [None, 0.80024, 0.84180, 2.94792, 1.47512, 1.63814],
            ]
            write_xlsx(wb_path, {"Fig_Panel": rows})
            rep = audit_targets([wb_path])
            self.assertEqual(len(rep.alerts), 0, f"Expected 0 false positives, got: {rep.alerts}")

            bad_wb = Path(td) / "stacked_bad_p.xlsx"
            bad_rows = [list(r) for r in rows]
            bad_rows[2][1] = 1.35
            write_xlsx(bad_wb, {"Fig_Panel": bad_rows})
            rep_bad = audit_targets([bad_wb])
            self.assertTrue(any(a.rule_id == "STAT-006" for a in rep_bad.alerts))

    def test_multifile_drag_and_drop_cross_modal_and_targz_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ms_xml = root / "manuscript.xml"
            ms_xml.write_text(
                "<article><body>"
                "<sec><title>Methods</title>"
                "<p>Data were split at the patient level and features were standardized within each training fold.</p>"
                "</sec>"
                "<sec><title>Results</title>"
                "<p>Primary comparison yielded t(24) = 0.50, p = 0.0012.</p>"
                "</sec>"
                "</body></article>",
                encoding="utf-8",
            )
            script_py = root / "train_pipeline.py"
            script_py.write_text(
                "\n".join(
                    [
                        "import numpy as np",
                        "from sklearn.preprocessing import StandardScaler",
                        "from sklearn.model_selection import train_test_split",
                        "X = np.random.randn(100, 5)",
                        "y = np.random.randint(0, 2, 100)",
                        "X_scaled = StandardScaler().fit_transform(X)",
                        "X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([str(ms_xml), str(script_py), "--fail-on", "CRITICAL"])
            self.assertEqual(rc, 2)
            out_txt = buf.getvalue()
            self.assertIn("DOC-STAT-006", out_txt)
            self.assertIn("CORE-TAINT-001", out_txt)
            self.assertIn("CONTRACT-VIOLATION", out_txt)

            tgz_path = root / "bundle.tar.gz"
            with tarfile.open(tgz_path, "w:gz") as tf:
                tf.add(ms_xml, arcname="manuscript.xml")
                tf.add(script_py, arcname="train_pipeline.py")
            rep_tgz = audit_targets([tgz_path])
            rids = {a.rule_id for a in rep_tgz.alerts}
            self.assertIn("DOC-STAT-006", rids)
            self.assertIn("CORE-TAINT-001", rids)

    def test_native_dual_track_reports_en_zh_and_clean_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gene_tbl = root / "gene_table.xlsx"
            write_xlsx(
                gene_tbl,
                {
                    "MARCH1": [
                        ["gene_symbol", "hr", "ci_low", "ci_high", "p_value"],
                        ["MARCH1", 2.40, 1.10, 1.90, 0.012],
                        ["SEPT2", 1.25, 0.95, 1.60, 0.180],
                    ]
                },
            )
            doc_xml = root / "study.xml"
            doc_xml.write_text(
                "<article><body><p>Group test gave t(30) = 0.60, p = 0.0020.</p></body></article>",
                encoding="utf-8",
            )

            for lg in ("en", "zh"):
                out_x = root / f"ledger_{lg}.xlsx"
                out_p = root / f"dossier_{lg}.pdf"
                out_h = root / f"report_{lg}.html"
                res = compile_verified_dual_track_pack(
                    [gene_tbl, doc_xml],
                    out_xlsx=out_x,
                    out_pdf=out_p,
                    html_intermediate_path=out_h,
                    lang=lg,
                )
                self.assertTrue(res["proof"]["roundtrip_verified"])
                self.assertGreaterEqual(res["proof"]["findings_verified_3way"], 2)
                self.assertTrue(out_x.is_file() and out_x.stat().st_size > 1000)
                self.assertTrue(out_p.is_file() and out_p.stat().st_size > 500)
                self.assertTrue(out_h.is_file())
                html_txt = out_h.read_text(encoding="utf-8")
                self.assertIn("MARCH1", html_txt)
                if lg == "en":
                    self.assertIn("may include false positives", html_txt)
                else:
                    self.assertIn("可能存在假阳性", html_txt)

            clean_csv = root / "clean.csv"
            clean_csv.write_text(
                "metric,estimate,ci_low,ci_high\nAUC,0.85,0.80,0.90\n",
                encoding="utf-8",
            )
            res_clean = compile_verified_dual_track_pack(
                clean_csv,
                out_xlsx=root / "clean.xlsx",
                out_pdf=root / "clean.pdf",
                html_intermediate_path=root / "clean.html",
                lang="zh",
            )
            self.assertTrue(res_clean["proof"]["roundtrip_verified"])
            self.assertEqual(res_clean["proof"]["findings_verified_3way"], 0)

    def test_tui_console_banner_tab_completion_and_drop_batch_export(self) -> None:
        banner = format_retro_banner(use_utf8=True, use_ansi=False)
        self.assertIn(f"SciAudit v{VERSION}", banner)
        self.assertIn("export-pack", banner)

        pref, cands = complete_line_candidates("ex")
        self.assertEqual(pref, "")
        self.assertIn("export-pack", cands)
        self.assertEqual(
            strip_dragged_quotes('"D:\\Paper\\Table1.xlsx"'),
            "D:\\Paper\\Table1.xlsx",
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f1 = root / "doc.xml"
            f1.write_text(
                "<article><body><p>Test t(20) = 0.40, p = 0.0005.</p></body></article>",
                encoding="utf-8",
            )
            f2 = root / "table.csv"
            f2.write_text(
                "metric,estimate,ci_low,ci_high\nHR,2.50,1.10,1.80\n",
                encoding="utf-8",
            )
            out_dir = root / "exports"

            buf = io.StringIO()
            batch_res = run_drop_batch_export([f1, f2], out_dir=out_dir, out_stream=buf)
            for key in (
                "ledger_xlsx_en",
                "ledger_xlsx_zh",
                "report_html_en",
                "report_html_zh",
                "dossier_pdf_en",
                "dossier_pdf_zh",
                "scan_json",
                "scan_sarif",
            ):
                p = Path(batch_res["files"][key])
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing {key}: {p}")

            repl_in = io.StringIO(f'"{f1}" "{f2}"\nexit\n')
            repl_out = io.StringIO()
            rc = run_interactive_console(cli_main, in_stream=repl_in, out_stream=repl_out)
            self.assertEqual(rc, 0)
            self.assertIn("CONSOLIDATED NATIVE REPORTS EXPORTED", repl_out.getvalue())

    def test_apa_leading_dot_zh_excerpt_doc_multitest_and_tounicode_pdf_roundtrip(self) -> None:
        import sys
        import zlib
        from unittest.mock import patch

        from sciaudit.core.dual_track_compiler import (
            _compile_xlsx_from_ledger,
            _extract_pdf_text_roundtrip,
            _extract_pdf_text_stdlib_objects,
            build_frozen_audit_ledger,
            localize_frozen_ledger_via_vault,
            verify_dual_track_roundtrip,
        )
        from sciaudit.core.dual_track_renderers import (
            _find_headless_chromium_binary,
            _try_browser_html_to_pdf,
            render_ledger_html,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. APA leading-dot `p = .0012` & non-multitest `p = .041`: metric bar populated, Chinese excerpt clean, zero backticks
            apa_xml = root / "apa_stats.xml"
            apa_xml.write_text(
                "<article><body>"
                "<p>Primary test gave t(24) = 0.50, p = .0012 and secondary t(22) = 2.50, p = .041.</p>"
                "</body></article>",
                encoding="utf-8",
            )
            base_ledger = build_frozen_audit_ledger(apa_xml)
            zh_ledger, _ = localize_frozen_ledger_via_vault(base_ledger, lang="zh")
            self.assertEqual(len(zh_ledger.findings), 2)
            for rec in zh_ledger.findings:
                self.assertTrue(rec.has_numeric_pair, f"Missing numeric pair on {rec}")
                self.assertIsNotNone(rec.observed_value)
                self.assertIsNotNone(rec.reference_value)
                self.assertIn("原文报告:", rec.verbatim_excerpt)
                self.assertNotIn("`", rec.verbatim_excerpt)

            # 2. Methods-level Holm-Bonferroni suppresses conservative larger p (.041 > .0204)
            #    but STILL flags impossible smaller p (.0012 << .6216) as P0!
            holm_xml = root / "holm_methods.xml"
            holm_xml.write_text(
                "<article><body>"
                "<sec><title>Methods</title><p>Pairwise comparisons used Holm-Bonferroni correction.</p></sec>"
                "<sec><title>Results</title>"
                "<p>Adjusted comparison t(22) = 2.50, p = .041 was preserved.</p>"
                "<p>Impossible smaller p-value t(24) = 0.50, p = .0012 must still fail P0.</p>"
                "</sec></body></article>",
                encoding="utf-8",
            )
            rep_holm = audit_targets([holm_xml])
            d006 = [a for a in rep_holm.alerts if a.rule_id == "DOC-STAT-006"]
            self.assertEqual(len(d006), 1)
            self.assertEqual(d006[0].priority, "P0")
            self.assertIn("0.50", d006[0].message)

            # 3. Synthetic Chromium-style /ToUnicode CMap PDF decoded purely with stdlib (zero pypdf)
            cmap_raw = (
                b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
                b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
                b"2 beginbfchar\n<0001> <6E90>\n<0002> <0041>\nendbfchar\n"
                b"1 beginbfrange\n<0010> <0012> <0031>\nendbfrange\n"
                b"endcmap\nend\nend\n"
            )
            c_comp = zlib.compress(cmap_raw)
            st_comp = zlib.compress(b"BT\n/F4 12 Tf\n<00010002> Tj\n[<0010> -5 <00110012>] TJ\nET\n")
            fake_pdf = (
                b"%PDF-1.4\n"
                b"1 0 obj\n<< /Type /Page /Resources << /Font << /F4 2 0 R >> >> /Contents 4 0 R >>\nendobj\n"
                b"2 0 obj\n<< /Type /Font /Subtype /Type0 /ToUnicode 3 0 R >>\nendobj\n"
                b"3 0 obj\n<< /Length " + str(len(c_comp)).encode() + b" /Filter /FlateDecode >>\nstream\n"
                + c_comp + b"\nendstream\nendobj\n"
                b"4 0 obj\n<< /Length " + str(len(st_comp)).encode() + b" /Filter /FlateDecode >>\nstream\n"
                + st_comp + b"\nendstream\nendobj\n%%EOF\n"
            )
            extracted = _extract_pdf_text_stdlib_objects(fake_pdf)
            self.assertIn("源A123", extracted)
            self.assertNotIn("\ufffd", extracted)

            # 3b. Trailing 0x0D (\r) byte in a FlateDecode zlib checksum + literal "ET" inside PDF text must never truncate!
            pad_txt = b"BT\n/F1 9 Tf (Smith ET al. CASE-01) Tj\nET\n"
            comp_0d = b""
            for pad_n in range(512):
                cand = zlib.compress(pad_txt + (b"A" * pad_n))
                if cand.endswith(b"\r"):
                    comp_0d = cand
                    break
            self.assertTrue(comp_0d.endswith(b"\r"), "Failed to craft trailing-0x0D zlib stream")
            pdf_0d = (
                b"%PDF-1.4\n"
                b"1 0 obj\n<< /Type /Page /Resources << /Font << /F1 2 0 R >> >> /Contents 3 0 R >>\nendobj\n"
                b"2 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n"
                b"3 0 obj\n<< /Length " + str(len(comp_0d)).encode() + b" /Filter /FlateDecode >>\nstream\n"
                + comp_0d + b"\nendstream\nendobj\n%%EOF\n"
            )
            extracted_0d = _extract_pdf_text_stdlib_objects(pdf_0d)
            self.assertIn("Smith ET al. CASE-01", extracted_0d)

            # 4. If Edge/Chrome is present locally, verify real Chromium HTML-to-PDF round-trip with pypdf disabled
            if _find_headless_chromium_binary():
                hp_en = root / "apa_en.html"
                pp_en = root / "apa_en_browser.pdf"
                xp_en = root / "apa_en_browser.xlsx"
                hp_en.write_text(render_ledger_html(base_ledger, lang="en"), encoding="utf-8")
                _compile_xlsx_from_ledger(base_ledger, xp_en, lang="en")
                if _try_browser_html_to_pdf(hp_en, pp_en):
                    with patch.dict("sys.modules", {"pypdf": None}):
                        txt_en = _extract_pdf_text_roundtrip(pp_en)
                        self.assertIn("Source Data & Code Verification Report", txt_en)
                        self.assertNotIn("\ufffd", txt_en)
                        proof_en = verify_dual_track_roundtrip(base_ledger, xp_en, pp_en)
                        self.assertTrue(proof_en["roundtrip_verified"])
                        self.assertEqual(proof_en["findings_verified_3way"], 2)

                # Verify CJK Chromium PDF round-trip where desktop system CJK fonts are available
                if not sys.platform.startswith("linux"):
                    hp_zh = root / "apa_zh.html"
                    pp_zh = root / "apa_zh_browser.pdf"
                    xp_zh = root / "apa_zh_browser.xlsx"
                    hp_zh.write_text(render_ledger_html(zh_ledger, lang="zh"), encoding="utf-8")
                    _compile_xlsx_from_ledger(zh_ledger, xp_zh, lang="zh")
                    if _try_browser_html_to_pdf(hp_zh, pp_zh):
                        with patch.dict("sys.modules", {"pypdf": None}):
                            txt_zh = _extract_pdf_text_roundtrip(pp_zh)
                            self.assertIn("源数据与代码核验报告", txt_zh)
                            self.assertNotIn("\ufffd", txt_zh)
                            proof_zh = verify_dual_track_roundtrip(zh_ledger, xp_zh, pp_zh)
                            self.assertTrue(proof_zh["roundtrip_verified"])
                            self.assertEqual(proof_zh["findings_verified_3way"], 2)

    def test_v120_structural_fixes_subarticle_cross_table_file_and_definitions(self) -> None:
        from sciaudit import TableData, audit_cross_table_ci_consistency
        from sciaudit.core.dual_track_compiler import (
            _lookup_mechanical_definition,
            build_frozen_audit_ledger,
            localize_frozen_ledger_via_vault,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. JATS <sub-article> peer-review decision letters must NOT trigger alerts on main article
            jats_p = root / "peer_review_article.xml"
            jats_p.write_text(
                "<article><body>"
                "<p>Final published estimate was 1.62 (95% CI: 0.92-2.87).</p>"
                "</body>"
                '<sub-article article-type="aggregated-review-documents" specific-use="decision-letter">'
                '<body><p>Reviewer 1: the draft wrote an impossible "3.12 (95% CI: 0.92-2.87)".</p></body>'
                "</sub-article></article>",
                encoding="utf-8",
            )
            rep_jats = audit_targets([jats_p])
            self.assertEqual(rep_jats.alerts, [], f"Expected 0 alerts on <sub-article>, got: {rep_jats.alerts}")

            # 2. CORE-STAT-003 attributes Alert.file to the actual offending file (not tables[0])
            #    and isolates separate paper directories in multi-directory batch scans
            dir_a = root / "paper_clean"
            dir_b = root / "paper_shrinkage"
            dir_a.mkdir()
            dir_b.mkdir()
            write_xlsx(
                dir_a / "s001_clean.xlsx",
                {"CohortA": [["Model", "AUC", "95% CI lower", "95% CI upper"], ["NetA", 0.850, 0.800, 0.900]]},
            )
            write_xlsx(
                dir_b / "s002_bad.xlsx",
                {
                    "MainTable": [["Model", "AUC", "95% CI lower", "95% CI upper"], ["DeepModel", 0.850, 0.800, 0.900]],
                    "SuppTable": [["Model", "AUC", "95% CI lower", "95% CI upper"], ["DeepModel", 0.850, 0.84842, 0.85158]],
                },
            )
            rep_multi = audit_targets([dir_a, dir_b])
            c3 = [a for a in rep_multi.alerts if a.rule_id == "CORE-STAT-003"]
            self.assertEqual(len(c3), 1)
            self.assertIn("s002_bad.xlsx", str(c3[0].file))
            self.assertNotIn("s001_clean.xlsx", str(c3[0].file))

            # Cross-directory isolation: same model name across two unrelated paper dirs must NOT cross-fire
            dir_c = root / "paper_unrelated_wide"
            dir_d = root / "paper_unrelated_narrow"
            dir_c.mkdir()
            dir_d.mkdir()
            write_xlsx(
                dir_c / "tab_c.xlsx",
                {"TabC": [["Model", "AUC", "95% CI lower", "95% CI upper"], ["SharedName", 0.850, 0.800, 0.900]]},
            )
            write_xlsx(
                dir_d / "tab_d.xlsx",
                {"TabD": [["Model", "AUC", "95% CI lower", "95% CI upper"], ["SharedName", 0.850, 0.84842, 0.85158]]},
            )
            rep_iso = audit_targets([dir_c, dir_d])
            self.assertEqual([a for a in rep_iso.alerts if a.rule_id == "CORE-STAT-003"], [])

            # 3. CORE-STAT-003 CI-only midpoint scale invariant rejects Z-score vs cm cross-scale mismatch
            t_z = TableData(
                name="Fig2_Zscore",
                headers=["Outcome", "Height 95% CI lower", "Height 95% CI upper"],
                rows=[["Height", 0.095, 0.201]],  # mid = 0.148, width = 0.106
            )
            t_cm = TableData(
                name="FigS7_cm",
                headers=["Outcome", "Height 95% CI lower", "Height 95% CI upper"],
                rows=[["Height", 0.455, 1.615]],  # mid = 1.035, width = 1.160 (10.9x wider, completely different scale)
            )
            self.assertEqual(audit_cross_table_ci_consistency([t_z, t_cm])[0], [])

            # 4. Accurate EN & ZH mechanical definitions for CORE-STAT-003 / 004 / 005 (no mis-pasted domain wording)
            self.assertIn("widths", _lookup_mechanical_definition("CORE-STAT-003").lower())
            self.assertIn("machine epsilon", _lookup_mechanical_definition("CORE-STAT-004").lower())
            self.assertIn("p-value", _lookup_mechanical_definition("CORE-STAT-005").lower())
            led_c3 = build_frozen_audit_ledger(dir_b)
            zh_c3, _ = localize_frozen_ledger_via_vault(led_c3, lang="zh")
            c3_recs = [r for r in zh_c3.findings if r.rule_id == "CORE-STAT-003"]
            self.assertEqual(len(c3_recs), 1)
            self.assertIn("置信区间宽度", c3_recs[0].mechanical_definition)

            # 5. Unicode superscript scientific notation (`1.23 × 10⁻⁵`), GraphPad Prism `F (DFn, DFd)`, and boxplot whiskers
            sup_xml = root / "unicode_sup_sci.xml"
            sup_xml.write_text(
                "<article><body>"
                "<p>Valid chi-square test gave χ²(1) = 19.12, p = 1.23 × 10⁻⁵ and χ²(1) = 87.52, p = 8.35 × 10⁻²¹.</p>"
                "<p>False significant test t(20) = 0.50, p = 1.23 × 10⁻⁵ must still fire P0.</p>"
                "</body></article>",
                encoding="utf-8",
            )
            rep_sup = audit_targets([sup_xml])
            d006_sup = [a for a in rep_sup.alerts if a.rule_id == "DOC-STAT-006"]
            self.assertEqual(len(d006_sup), 1)
            self.assertEqual(d006_sup[0].priority, "P0")
            self.assertIn("0.50", d006_sup[0].message)

            prism_whisker_wb = root / "prism_and_boxplot.xlsx"
            write_xlsx(
                prism_whisker_wb,
                {
                    "PrismANOVA": [
                        ["ANOVA summary", "Value"],
                        ["F (DFn, DFd)", "2.241 (3, 163)"],
                        ["F* (DFn, DFd)", "51.18 (3.000, 13.76)"],
                    ],
                    "BoxplotStats": [
                        ["Group", "Lower_whisker", "Q1", "Median", "Q3", "Upper_whisker"],
                        ["1 kb", 0, 0, 0, 0, 0],
                        ["5 kb", 0, 0, 0, 1, 2],
                    ],
                },
            )
            rep_pw = audit_targets([prism_whisker_wb])
            self.assertEqual(rep_pw.alerts, [], f"Expected 0 alerts on Prism/boxplot, got: {rep_pw.alerts}")

    def test_outsider_cli_ux_and_cloned_self_guard(self) -> None:
        """Verify cloned-repo self-guard, precheck filename formatting, --help shell listing, and typo paths."""
        import contextlib
        import io

        from sciaudit.cli import _build_parser, _normalize_argv
        from sciaudit.cli import main as cli_main
        from sciaudit.engine import is_sciaudit_self_target

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Separate cloned SciAudit source tree triggers self-guard even outside _SCIAUDIT_PKG_DIR
            fake_clone = root / "SciAudit_Clone"
            (fake_clone / "sciaudit" / "core").mkdir(parents=True)
            (fake_clone / "sciaudit" / "engine.py").write_text("# engine\n", encoding="utf-8")
            (fake_clone / "sciaudit" / "core" / "taint_ast.py").write_text("# taint\n", encoding="utf-8")
            (fake_clone / "sciaudit" / "core" / "statcheck.py").write_text("# stat\n", encoding="utf-8")
            sibling_data = fake_clone / "benchmarks"
            sibling_data.mkdir()
            self.assertTrue(is_sciaudit_self_target(fake_clone))
            self.assertTrue(is_sciaudit_self_target(fake_clone / "sciaudit"))
            self.assertTrue(is_sciaudit_self_target(fake_clone / "sciaudit" / "core" / "statcheck.py"))
            self.assertFalse(is_sciaudit_self_target(sibling_data))

            # 2. --help includes `shell` subcommand
            help_text = _build_parser().format_help()
            self.assertIn("shell", help_text)

            # 3. Bare nonexistent folder routes to scan with clean FileNotFoundError instead of argparse invalid choice
            self.assertEqual(_normalize_argv(["nonexistent_folder_xyz"]), ["scan", "nonexistent_folder_xyz"])
            self.assertEqual(
                _normalize_argv(["nonexistent_folder_xyz", "--mode", "fast-gate"]),
                ["scan", "nonexistent_folder_xyz", "--mode", "fast-gate"],
            )
            self.assertEqual(_normalize_argv(["scna", "./foo"]), ["scna", "./foo"])

            # 4. `precheck` output includes BOTH filename and location (never swallows filename)
            sub_dir = root / "paper_precheck"
            sub_dir.mkdir()
            (sub_dir / "paper.xml").write_text(
                "<article><body><p>Test: t(24) = 0.50, P = 0.0012.</p></body></article>",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["precheck", str(sub_dir)])
            self.assertEqual(rc, 2)
            out_txt = buf.getvalue()
            self.assertIn("paper.xml", out_txt)
            self.assertIn("body_p1", out_txt)

    def test_rescan_after_batch_export_never_flags_self_generated_reports(self) -> None:
        """Fixing a manuscript after `batch --out-dir ./reports` must PASS without rescanning SciAudit reports."""
        import shutil

        from sciaudit.core.tui_console import run_drop_batch_export

        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp) / "My_Submission"
            paper_dir.mkdir()
            ms = paper_dir / "manuscript.xml"
            ms.write_text(
                "<article><body><p>Outcome differed (t(73) = -0.84, P = 0.0403).</p></body></article>",
                encoding="utf-8",
            )

            # 1. Run batch export into BOTH ./reports and ./SciAudit_Reports inside the submission folder
            rep_dir = paper_dir / "reports"
            batch_res = run_drop_batch_export([paper_dir], out_dir=rep_dir, lang="both")
            self.assertEqual(len(batch_res["report"].alerts), 1)
            default_rep_dir = paper_dir / "SciAudit_Reports" / "My_Submission"
            shutil.copytree(rep_dir, default_rep_dir)
            # Also drop custom-named copies of HTML, batch PDF, and pure-stdlib EN/ZH PDFs in the root folder
            from sciaudit.core.dual_track_compiler import build_frozen_audit_ledger
            from sciaudit.core.dual_track_renderers import write_minimal_deterministic_pdf

            shutil.copy2(batch_res["files"]["report_html_en"], paper_dir / "custom_saved_report.html")
            shutil.copy2(batch_res["files"]["dossier_pdf_en"], paper_dir / "custom_saved_dossier.pdf")
            led_orig = build_frozen_audit_ledger([paper_dir], report=batch_res["report"])
            write_minimal_deterministic_pdf(led_orig, paper_dir / "custom_stdlib_en.pdf", lang="en")
            write_minimal_deterministic_pdf(led_orig, paper_dir / "custom_stdlib_zh.pdf", lang="zh")

            # 2. Author fixes the original manuscript P-value
            ms.write_text(
                "<article><body><p>Outcome did not differ (t(73) = -0.84, P = 0.4037).</p></body></article>",
                encoding="utf-8",
            )

            # 3. Re-scanning the submission folder must cleanly PASS with 0 self-report P0 alerts
            rep_after = audit_targets([paper_dir])
            self.assertEqual(rep_after.alerts, [], f"Self-generated reports leaked alerts: {rep_after.alerts}")
            self.assertEqual(rep_after.to_gate_decision()["decision"], "PASS")

    def test_office_lock_and_os_junk_files_ignored_everywhere(self) -> None:
        """Open Excel/Word `~$` lock files, LibreOffice locks, and macOS `._` junk must never trigger BadZipFile."""
        from sciaudit.core.dual_track_compiler import build_frozen_audit_ledger

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub_dir = root / "Live_Office_Folder"
            sub_dir.mkdir()
            (sub_dir / "Source_Data.csv").write_text(
                "metric,estimate,ci_low,ci_high\nAUC,0.82,0.75,0.89\n",
                encoding="utf-8",
            )
            (sub_dir / "manuscript.xml").write_text(
                "<article><body><p>Outcome did not differ (t(73) = -0.84, P = 0.4037).</p></body></article>",
                encoding="utf-8",
            )
            # Simulate active Microsoft Office / LibreOffice lock files + macOS Finder junk
            fake_lock = b"\x05Author\x00" + b"\x00" * 158
            (sub_dir / "~$Source_Data.xlsx").write_bytes(fake_lock)
            (sub_dir / "~$Manuscript_v2.docx").write_bytes(fake_lock)
            (sub_dir / ".~lock.Source_Data.xlsx#").write_text("Author,host,2027-01-01;", encoding="utf-8")
            (sub_dir / "._Source_Data.xlsx").write_bytes(b"\x00\x05\x16\x07Mac OS X")
            mac_dir = sub_dir / "__MACOSX"
            mac_dir.mkdir()
            (mac_dir / "._Source_Data.xlsx").write_bytes(b"\x00\x05\x16\x07Mac OS X")

            rep = audit_targets([sub_dir])
            self.assertEqual(rep.parse_errors, [], f"Office lock files caused parse errors: {rep.parse_errors}")
            self.assertEqual(rep.alerts, [])
            self.assertEqual(rep.to_gate_decision()["decision"], "PASS")

            # CLI exit code must be 0 (not 1 from BadZipFile)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["scan", str(sub_dir)])
            self.assertEqual(rc, 0)

            # Frozen ledger manifest must also exclude lock/junk files
            ledger = build_frozen_audit_ledger([sub_dir], report=rep)
            manifest_paths = [e.relative_path for e in ledger.manifest]
            self.assertEqual(len(manifest_paths), 2, manifest_paths)
            self.assertFalse(any("~$" in p or "._" in p or "__MACOSX" in p for p in manifest_paths), manifest_paths)

            # Same guarantee when zipped while Office is open
            zpath = root / "Zipped_While_Open.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("paper/manuscript.xml", "<article><body><p>Result: t(73) = -0.84, P = 0.4037.</p></body></article>")
                zf.writestr("paper/~$Source_Data.xlsx", fake_lock)
                zf.writestr("paper/~$Manuscript_v2.docx", fake_lock)
                zf.writestr("__MACOSX/paper/._Source_Data.xlsx", b"\x00\x05\x16\x07Mac OS X")
            rep_zip = audit_targets([zpath])
            self.assertEqual(rep_zip.parse_errors, [], f"Zipped Office lock files caused errors: {rep_zip.parse_errors}")
            self.assertEqual(rep_zip.alerts, [])
            self.assertEqual(rep_zip.to_gate_decision()["decision"], "PASS")

    def test_docx_track_changes_deleted_revisions_ignored(self) -> None:
        """Word Track Changes `<w:del>` / `<w:moveFrom>` old errors must be stripped while `<w:ins>` stays audited."""
        from sciaudit.domains.doc_axioms.extractors import extract_docx_segments

        w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Revised .docx: old wrong P-value & impossible CIs are in <w:del> / <w:moveFrom>, fixed values in <w:ins> / <w:moveTo>
            fixed_docx = root / "manuscript_track_changes_fixed.docx"
            doc_xml_fixed = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{w_ns}">
  <w:body>
    <w:p>
      <w:r><w:t>Primary outcome did not differ (t(73) = -0.84, P = </w:t></w:r>
      <w:del w:id="1" w:author="Reviewer"><w:r><w:delText>0.0403</w:delText></w:r></w:del>
      <w:ins w:id="2" w:author="Author"><w:r><w:t>0.4037</w:t></w:r></w:ins>
      <w:r><w:t>).</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>Secondary hazard ratio was </w:t></w:r>
      <w:moveFrom w:id="3"><w:r><w:t>3.12 (95% CI: 0.92-2.87)</w:t></w:r></w:moveFrom>
      <w:moveTo w:id="4"><w:r><w:t>1.82 (95% CI: 0.92-2.87)</w:t></w:r></w:moveTo>
      <w:r><w:t>.</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Endpoint</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>OR (95% CI)</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Mortality</w:t></w:r></w:p></w:tc>
        <w:tc><w:p>
          <w:del w:id="5"><w:r><w:delText>4.50 (1.10-2.90)</w:delText></w:r></w:del>
          <w:ins w:id="6"><w:r><w:t>1.95 (1.10-2.90)</w:t></w:r></w:ins>
        </w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
            with zipfile.ZipFile(fixed_docx, "w") as zf:
                zf.writestr("word/document.xml", doc_xml_fixed)

            segs = extract_docx_segments(fixed_docx)
            joined = " ".join(s.text for s in segs)
            self.assertIn("0.4037", joined)
            self.assertNotIn("0.0403", joined)
            self.assertIn("1.82", joined)
            self.assertNotIn("3.12", joined)
            self.assertIn("1.95", joined)
            self.assertNotIn("4.50", joined)

            rep_fixed = audit_targets([fixed_docx])
            self.assertEqual(rep_fixed.parse_errors, [])
            self.assertEqual(rep_fixed.alerts, [], f"Deleted Track Changes text triggered alerts: {rep_fixed.alerts}")
            self.assertEqual(rep_fixed.to_gate_decision()["decision"], "PASS")

            # 2. Negative control: an active wrong P-value inside <w:ins> must still be flagged!
            bad_ins_docx = root / "manuscript_active_ins_error.docx"
            doc_xml_bad = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{w_ns}">
  <w:body>
    <w:p>
      <w:r><w:t>Primary outcome differed (t(73) = -0.84, P = </w:t></w:r>
      <w:ins w:id="7" w:author="Author"><w:r><w:t>0.0403</w:t></w:r></w:ins>
      <w:r><w:t>).</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"""
            with zipfile.ZipFile(bad_ins_docx, "w") as zf:
                zf.writestr("word/document.xml", doc_xml_bad)

            rep_bad = audit_targets([bad_ins_docx])
            rule_ids = {a.rule_id for a in rep_bad.alerts}
            self.assertIn("DOC-STAT-006", rule_ids)


if __name__ == "__main__":
    unittest.main()
