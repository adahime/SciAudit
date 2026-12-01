"""Regression Suite for SciAudit v1.0.1 Stat-Recalculation, Tri-Modal & Zip Engine:

  1. Exact pure-stdlib `stat_distributions` (`t`, `F`, `chi2`, `Z`, `r`, `Q` without `scipy`).
  2. Inline prose test-statistic recalculation (`DOC-STAT-006`) including Nature consciousness
     case (`t(73) = -0.84, P = 0.0403`), APA leading-dot decimals (`t(73) = -.84, P = .0403`),
     integer atomic/charge `Z = 2` guard, one-tailed tests, and Bonferroni-adjusted p-values.
  3. Falsification-only Tri-Modal cross-verification across Manuscript + Code + Source Data
     with strict Table-number locking (`Table 2` <-> `Table 2` point-estimate & CI checks;
     zero false positives on `Table 2` vs `Table 3` or unnumbered secondary cohort CSVs).
  4. Direct `.zip` archive scanning (`archive_scan.py`) with remapped paths and `self_guard`.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
import zipfile

from sciaudit import audit_directory
from sciaudit.cli import main as cli_main
from sciaudit.core.stat_distributions import (
    chi2_upper_p,
    f_upper_p,
    pearson_r_two_sided_p,
    student_t_two_sided_p,
    z_two_sided_p,
)


class TestV101StatRecalcAndTriModal(unittest.TestCase):
    def test_exact_pure_math_stat_distributions(self) -> None:
        """Verify <1e-5..1e-10 agreement with standard NIST / statistical-table critical values."""
        self.assertAlmostEqual(z_two_sided_p(1.959963984540054), 0.05, places=10)
        self.assertAlmostEqual(student_t_two_sided_p(2.0859634472658364, 20.0), 0.05, places=10)
        self.assertAlmostEqual(student_t_two_sided_p(2.01574823, 43.7), 0.05, places=5)
        self.assertAlmostEqual(f_upper_p(3.150411310582729, 2.0, 60.0), 0.05, places=10)
        self.assertAlmostEqual(chi2_upper_p(9.487729036781154, 4.0), 0.05, places=10)
        self.assertAlmostEqual(pearson_r_two_sided_p(0.3610069, 28.0), 0.05, places=5)

    def test_doc_stat_006_inline_recalculation_leading_dot_and_integer_z_guard(self) -> None:
        """Catch gross `t/F/chi2/Z/r/Q` & APA leading-dot errors while passing rounded/integer-Z/adjusted cases."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_xml = root / "bad_stats.xml"
            bad_xml.write_text(
                "<article><body>"
                "<p>Nature-style error t(73) = -0.84, P = 0.0403 and APA leading-dot t(73) = -.84, P = .0403.</p>"
                "<p>ANOVA showed main effect F(2, 87) = 1.15, p = 0.004 and negative F(1, 40) = -2.10, p = 0.20.</p>"
                "<p>Categorical association chi2(1, N = 120) = .40, p = 0.01; Z = 0.85, p = 0.001.</p>"
                "<p>Correlation r(30) = 0.12, p = 0.001 and heterogeneity Q(8) = 2.10, p = 0.002.</p>"
                "</body></article>",
                encoding="utf-8",
            )
            rep_bad = audit_directory(bad_xml, mode="fast-gate")
            d006 = [a for a in rep_bad.alerts if a.rule_id == "DOC-STAT-006"]
            self.assertEqual(len(d006), 8, f"Expected 8 DOC-STAT-006 alerts, got {len(d006)}: {d006}")
            self.assertTrue(all(a.priority == "P0" and a.certainty == "DETERMINISTIC" for a in d006))

            clean_xml = root / "clean_stats.xml"
            clean_xml.write_text(
                "<article><body>"
                "<p>Borderline two-sided result t(20) = 2.09, p = 0.050 and F(2, 60) = 3.15, p = 0.050.</p>"
                "<p>Using a pre-specified one-tailed test, t(20) = 1.73, p = 0.05.</p>"
                "<p>After multiple-testing correction, t(30) = 2.45, Bonferroni-adjusted p = 0.18.</p>"
                "<p>For doubly charged ions with charge state Z = 2, p = 0.014 in mass spectrometry.</p>"
                "</body></article>",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_xml, mode="standard")
            self.assertEqual([a for a in rep_clean.alerts if a.rule_id == "DOC-STAT-006"], [])

    def test_strict_table_locked_tri_modal_audit(self) -> None:
        """Cross-verify number-locked manuscript tables & Methods violations with zero unnumbered FPs."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Contradictory submission bundle (manuscript claims within-fold + patient split, code leaks + Table 2 differs)
            bad_bundle = root / "contradictory_submission"
            bad_bundle.mkdir()
            (bad_bundle / "manuscript.xml").write_text(
                "<article><body>"
                "<sec><title>Methods</title>"
                "<p>Patients were randomly split at the patient level into training and test cohorts. "
                "Missing-value imputation was fitted strictly within each training fold.</p>"
                "</sec>"
                "<table-wrap><label>Table 2</label>"
                "<table><thead><tr><th>Model</th><th>AUROC (95% CI)</th></tr></thead>"
                "<tbody><tr><td>XGBoost</td><td>0.940 (0.910-0.970)</td></tr></tbody></table>"
                "</table-wrap>"
                "</body></article>",
                encoding="utf-8",
            )
            (bad_bundle / "train.py").write_text(
                "from sklearn.impute import SimpleImputer\n"
                "from sklearn.model_selection import KFold\n"
                "X_imp = SimpleImputer().fit_transform(X)\n"
                "kf = KFold(n_splits=5, shuffle=True, random_state=42)\n"
                "for tr, te in kf.split(X_imp):\n"
                "    pass\n",
                encoding="utf-8",
            )
            (bad_bundle / "Source_Data_Table2.csv").write_text(
                "Model,AUROC,ci_lower,ci_upper\nXGBoost,0.820,0.780,0.860\n",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([str(bad_bundle), "--fail-on", "CRITICAL"])
            self.assertEqual(rc, 2)
            cli_out = buf.getvalue()
            self.assertIn("[auto-extracted from manuscript]", cli_out)
            self.assertIn("TRI-MODAL-002", cli_out)
            self.assertIn("CONTRACT-VIOLATION", cli_out)

            # 2. Same-numbered Table 2 with matching point estimate (0.940) but contradictory CI -> caught as P0!
            ci_dir = root / "ci_mismatch_submission"
            ci_dir.mkdir()
            (ci_dir / "manuscript.xml").write_text(
                "<article><body><table-wrap><label>Table 2</label>"
                "<table><thead><tr><th>Model</th><th>AUROC (95% CI)</th></tr></thead>"
                "<tbody><tr><td>XGBoost</td><td>0.940 (0.910-0.970)</td></tr></tbody></table>"
                "</table-wrap></body></article>",
                encoding="utf-8",
            )
            (ci_dir / "Source_Data_Table2.csv").write_text(
                "Model,AUROC,ci_lower,ci_upper\nXGBoost,0.940,0.720,0.995\n",
                encoding="utf-8",
            )
            rep_ci = audit_directory(ci_dir, mode="fast-gate")
            self.assertEqual([a.rule_id for a in rep_ci.alerts], ["TRI-MODAL-002"])

            # 3. Clean multi-table + unnumbered secondary cohort CSV -> ZERO false positives, ZERO unsolicited contract chatter!
            ok_bundle = root / "clean_multi_table_submission"
            ok_bundle.mkdir()
            (ok_bundle / "manuscript.xml").write_text(
                "<article><body>"
                "<sec><title>Methods</title>"
                "<p>Patients were randomly split at the patient level into folds. "
                "Imputation was fitted strictly within each training fold.</p>"
                "</sec>"
                "<table-wrap><label>Table 2</label>"
                "<table><thead><tr><th>Model</th><th>AUROC (95% CI)</th></tr></thead>"
                "<tbody><tr><td>XGBoost</td><td>0.940 (0.910-0.970)</td></tr></tbody></table>"
                "</table-wrap>"
                "</body></article>",
                encoding="utf-8",
            )
            (ok_bundle / "train.py").write_text(
                "from sklearn.impute import SimpleImputer\n"
                "from sklearn.model_selection import GroupKFold\n"
                "from sklearn.pipeline import make_pipeline\n"
                "gkf = GroupKFold(n_splits=5)\n"
                "pipe = make_pipeline(SimpleImputer())\n"
                "for tr, va in gkf.split(X, y, groups=patient_ids):\n"
                "    pipe.fit(X[tr], y[tr])\n",
                encoding="utf-8",
            )
            (ok_bundle / "Source_Data_Table2.csv").write_text(
                "Model,AUROC,ci_lower,ci_upper\nXGBoost,0.940,0.910,0.970\n",
                encoding="utf-8",
            )
            (ok_bundle / "Source_Data_Table3.csv").write_text(
                "Model,AUROC,ci_lower,ci_upper\nXGBoost,0.820,0.780,0.860\n",
                encoding="utf-8",
            )
            (ok_bundle / "unnumbered_external_cohort.csv").write_text(
                "Model,AUROC,ci_lower,ci_upper\nXGBoost,0.750,0.700,0.800\n",
                encoding="utf-8",
            )
            rep_ok = audit_directory(ok_bundle)
            self.assertEqual(rep_ok.alerts, [])
            self.assertIsNone(rep_ok.contract_verification)

    def test_direct_zip_archive_scan_and_self_guard(self) -> None:
        """Unextracted `.zip` bundles scan directly with remapped paths and zip `self_guard`."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            leaky_zip = root / "supplement_bundle.zip"
            with zipfile.ZipFile(leaky_zip, "w") as zf:
                zf.writestr(
                    "paper-main/train.py",
                    "from sklearn.preprocessing import StandardScaler\n"
                    "from sklearn.model_selection import train_test_split\n"
                    "X_s = StandardScaler().fit_transform(X)\n"
                    "X_tr, X_te, y_tr, y_te = train_test_split(X_s, y)\n",
                )
            out_l = io.StringIO()
            with redirect_stdout(out_l):
                rc_l = cli_main([str(leaky_zip), "--fail-on", "CRITICAL"])
            self.assertEqual(rc_l, 2)
            self.assertIn("supplement_bundle.zip::train.py", out_l.getvalue())

            self_zip = root / "SciAudit_source.zip"
            with zipfile.ZipFile(self_zip, "w") as zf:
                zf.writestr("SciAudit/pyproject.toml", '[project]\nname = "sciaudit"\n')
                zf.writestr("SciAudit/sciaudit/engine.py", "VERSION = '1.0.1'\n")
            rep_self = audit_directory(self_zip)
            self.assertEqual(rep_self.active_profiles, ["self_guard"])
            self.assertEqual(rep_self.alerts, [])

    def test_v101_edge_case_hardening(self) -> None:
        """Verify encrypted .zip handling, profile .zip support, fast-gate tri-modal contract, and P1 filtering."""
        from sciaudit.profiler import profile_directory

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Password-encrypted .zip -> graceful parse_error (exit code 1), never uncaught RuntimeError
            enc_zip = root / "encrypted_supplement.zip"
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as zf:
                zf.writestr("secret.py", b"x = 1\n")
            raw_zip = bytearray(zbuf.getvalue())
            raw_zip[6] |= 0x1
            cd_off = raw_zip.find(b"PK\x01\x02")
            raw_zip[cd_off + 8] |= 0x1
            enc_zip.write_bytes(bytes(raw_zip))
            rep_enc = audit_directory(enc_zip)
            self.assertEqual(rep_enc.alerts, [])
            self.assertEqual(len(rep_enc.parse_errors), 1)
            self.assertIn("password-encrypted", rep_enc.parse_errors[0]["error"])
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            from contextlib import redirect_stderr
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_enc = cli_main(["scan", str(enc_zip)])
                rc_prof_enc = cli_main(["profile", str(enc_zip)])
            self.assertEqual(rc_enc, 1)
            self.assertEqual(rc_prof_enc, 1)

            # 2. `sciaudit profile xxx.zip` detects domain inside .zip archive
            clin_zip = root / "clinical_bundle.zip"
            with zipfile.ZipFile(clin_zip, "w") as zf:
                zf.writestr(
                    "study/survival.py",
                    "from lifelines import CoxPHFitter\ncph = CoxPHFitter()\n",
                )
            prof_res = profile_directory(clin_zip)
            self.assertIn("clinical", prof_res.active_profiles)
            self.assertEqual(prof_res.target, str(clin_zip))

            # 3. `--mode fast-gate` on Tri-Modal bundle catches BOTH split_level AND preprocessing_scope violations
            fg_bundle = root / "fastgate_trimodal"
            fg_bundle.mkdir()
            (fg_bundle / "manuscript.xml").write_text(
                "<article><body><sec><title>Methods</title>"
                "<p>Patients were randomly split at the patient level into training and test cohorts. "
                "Normalization was fitted strictly within each training fold.</p>"
                "</sec></body></article>",
                encoding="utf-8",
            )
            (fg_bundle / "train.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import KFold\n"
                "X_s = StandardScaler().fit_transform(X)\n"
                "kf = KFold(n_splits=5, shuffle=True, random_state=0)\n"
                "for tr, te in kf.split(X_s):\n"
                "    pass\n",
                encoding="utf-8",
            )
            rep_fg = audit_directory(fg_bundle, mode="fast-gate")
            cv_clauses = {
                a.evidence.get("clause")
                for a in rep_fg.alerts
                if a.rule_id == "CONTRACT-VIOLATION"
            }
            self.assertEqual(cv_clauses, {"split_level", "preprocessing_scope"})

            # 4. Non-threshold P1 DOC-STAT-006 (e.g. t(10) = 1.21, p = 0.36 vs 0.254) is filtered out in fast-gate
            p1_xml = root / "minor_p1_stat.xml"
            p1_xml.write_text(
                "<article><body><p>Non-significant comparison t(10) = 1.21, p = 0.36.</p></body></article>",
                encoding="utf-8",
            )
            rep_p1_std = audit_directory(p1_xml, mode="standard")
            self.assertEqual(len(rep_p1_std.alerts), 1)
            self.assertEqual(rep_p1_std.alerts[0].priority, "P1")
            self.assertEqual(rep_p1_std.alerts[0].certainty, "HIGH_CONFIDENCE")
            rep_p1_fg = audit_directory(p1_xml, mode="fast-gate")
            self.assertEqual(rep_p1_fg.alerts, [])


if __name__ == "__main__":
    unittest.main()
