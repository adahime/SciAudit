"""Architecture & Multi-Language Parser Overhaul Regression Suite.

Locks down:
  1. Package-wide modularity invariants (<1,600 LOC per file across ALL of `sciaudit/`,
     including `core/`, and elimination of >800-LOC monster functions).
  2. Transpose-safe, block-comment-aware, multi-line `script_ast` parsing for R, MATLAB,
     and Stata (including string-interior false-positive immunity and lexical function-scope
     `source_sink` dataflow isolation).
  3. OASIS SARIF 2.1.0 output (`AuditReport.to_sarif()` and CLI `--sarif`).
  4. Modern packaging & CI infrastructure (`py.typed`, `action.yml`, `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sciaudit import audit_directory
from sciaudit.cli import main as cli_main
from sciaudit.core.script_ast import parse_script_program
from sciaudit.profiles.loader import parse_yaml_subset

REPO_ROOT = Path(__file__).resolve().parents[1]
SCIAUDIT_PKG = REPO_ROOT / "sciaudit"


class TestV11ArchitectureOverhaul(unittest.TestCase):
    def test_package_wide_file_size_and_function_modularity(self) -> None:
        """Every `.py` file in `sciaudit/` (including `core/`) stays < 1,600 LOC with zero >750-LOC functions."""
        py_files = sorted(SCIAUDIT_PKG.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 60)

        strict_refactored = {
            "core/taint_ast.py",
            "core/taint_helpers.py",
            "core/statcheck.py",
            "core/statcheck_extract.py",
            "core/script_ast.py",
            "domains/ai_cv_nlp/aicv002_eval.py",
            "domains/ai_cv_nlp/aicv002_helpers.py",
            "domains/physics_compmath/phy002_pinn.py",
            "domains/physics_compmath/phy002_helpers.py",
            "domains/ai_cv_nlp/aicv001_presplit.py",
        }

        for py_path in py_files:
            rel = py_path.relative_to(SCIAUDIT_PKG).as_posix()
            src = py_path.read_text(encoding="utf-8")
            n_lines = len(src.splitlines())
            self.assertLess(n_lines, 1600, f"{rel} grew to {n_lines} LOC (must stay < 1,600 LOC)")

            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_loc = (node.end_lineno or node.lineno) - node.lineno + 1
                    self.assertLessEqual(
                        fn_loc,
                        750,
                        f"Function `{node.name}` in {rel} is {fn_loc} LOC (must stay <= 750 LOC)",
                    )
                    if rel in strict_refactored:
                        self.assertLessEqual(
                            fn_loc,
                            550,
                            f"Refactored function `{node.name}` in {rel} is {fn_loc} LOC (must stay <= 550 LOC)",
                        )

    def test_multiline_r_statement_and_string_literal_immunity(self) -> None:
        """Multi-line R calls fire cleanly while identical code inside string literals does not."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Multi-line `ComBat(...)` and `cor.test(order(x), order(y))` across lines
            (root / "multiline_bug.R").write_text(
                "library(sva)\n"
                "adj <- ComBat(\n"
                "  dat = expr_mat,\n"
                "  batch = batch_id,\n"
                "  mod = model.matrix(~ disease_label)\n"
                ")\n"
                "res <- cor.test(\n"
                "  order(expr_a),\n"
                "  order(expr_b),\n"
                '  method = "pearson"\n'
                ")\n",
                encoding="utf-8",
            )
            rep_tp = audit_directory(root, profiles="omics_bio")
            fired_ids = {a.rule_id for a in rep_tp.alerts}
            self.assertIn("OMICS-002", fired_ids)
            self.assertIn("CORE-STAT-004", fired_ids)

        with tempfile.TemporaryDirectory() as td2:
            root2 = Path(td2)
            # 2. String-literal mention of `ComBat(..., mod = model.matrix(~ disease_label))` -> 0 alerts
            (root2 / "clean_msg.R").write_text(
                "library(sva)\n"
                'message("Never run ComBat(dat, batch, mod = model.matrix(~ disease_label)) before CV!")\n'
                "ok <- cor.test(expr_a, expr_b, method = 'spearman')\n",
                encoding="utf-8",
            )
            rep_tn = audit_directory(root2, profiles="omics_bio")
            self.assertEqual(
                [a.rule_id for a in rep_tn.alerts if a.rule_id in ("OMICS-002", "CORE-STAT-004")],
                [],
                f"Unexpected string-literal FP: {rep_tn.alerts}",
            )

    def test_matlab_transpose_block_comments_and_ellipsis_continuation(self) -> None:
        """MATLAB `A'` transpose must not open a string literal, and `...` joins multi-line calls."""
        matlab_src = (
            "%{\n"
            "  Block comment: fit_pca(full_X) and cvpartition(N, 'KFold', 5)\n"
            "%}\n"
            "C = A' * B'; % matrix transpose followed by comment with 'apostrophe'\n"
            "X_norm = zscore( ...\n"
            "    raw_features ...\n"
            ");\n"
            "cv = cvpartition(size(X_norm, 1), 'KFold', 5);\n"
        )
        prog = parse_script_program(matlab_src, "matlab")
        # Block comment lines are ignored; C = A' * B', X_norm = zscore(...), cv = cvpartition(...) are parsed
        joined_codes = [st.code for st in prog.statements]
        self.assertTrue(any("X_norm = zscore(" in c and "raw_features" in c for c in joined_codes))
        self.assertFalse(any("fit_pca" in c for c in joined_codes))

        # Verify Stata `/* ... */` block comments and `///` line continuations
        stata_src = (
            "/* Stata block comment\n"
            "   regress y x_leak\n"
            "*/\n"
            "regress outcome treatment ///\n"
            "    age sex, vce(robust)\n"
        )
        stata_prog = parse_script_program(stata_src, "stata")
        self.assertEqual(len(stata_prog.statements), 1)
        self.assertIn("vce(robust)", stata_prog.statements[0].code)

    def test_r_and_matlab_scope_isolated_source_sink_dsl(self) -> None:
        """Declarative `source_sink` rules track R pipes & MATLAB calls with lexical function-scope isolation."""
        rule_yaml = """
domain: custom

rule_custom_script_leak:
  id: CUSTOM-SCRIPT-LEAK-001
  kind: source_sink
  domain: custom
  severity: CRITICAL
  priority: P0
  certainty: DETERMINISTIC
  confidence: 0.98
  title: "Pre-split global scaling in R/MATLAB script"
  message: "`{source}()` taints `{var}` at line {src_line} before split sink `{sink}()` at line {sink_line}."
  languages:
    - r
    - matlab
  sources:
    - scale
    - zscore
  sinks:
    - initial_split
    - cvpartition
  sanitizers:
    - recipe
"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rules_path = root / "custom_rules.yaml"
            rules_path.write_text(rule_yaml, encoding="utf-8")

            # Case A: R pipe `raw_df %>% scale() -> scaled_df` (or `scaled_df <- raw_df |> scale()`) before `initial_split(scaled_df)` -> FIRES
            (root / "leak_pipe.R").write_text(
                "run_pipeline <- function(raw_df) {\n"
                "  scaled_df <- raw_df %>%\n"
                "    scale()\n"
                "  sp <- initial_split(scaled_df, prop = 0.8)\n"
                "  return(sp)\n"
                "}\n",
                encoding="utf-8",
            )
            rep_a = audit_directory(root, custom_rules=[rules_path])
            self.assertTrue(
                any(a.rule_id == "CUSTOM-SCRIPT-LEAK-001" for a in rep_a.alerts),
                f"Expected CUSTOM-SCRIPT-LEAK-001 on R pipe source->sink, got {rep_a.alerts}",
            )

        with tempfile.TemporaryDirectory() as td_clean:
            root_c = Path(td_clean)
            rules_path_c = root_c / "custom_rules.yaml"
            rules_path_c.write_text(rule_yaml, encoding="utf-8")

            # Case B: Same variable name `X_proc` scaled in `helper_plot()` and split in unrelated `run_cv()` -> 0 FP!
            (root_c / "scoped_clean.R").write_text(
                "helper_plot <- function(mat) {\n"
                "  X_proc <- scale(mat)\n"
                "  return(X_proc)\n"
                "}\n\n"
                "run_cv <- function(X_proc) {\n"
                "  sp <- initial_split(X_proc, prop = 0.8)\n"
                "  return(sp)\n"
                "}\n",
                encoding="utf-8",
            )
            rep_b = audit_directory(root_c, custom_rules=[rules_path_c])
            self.assertEqual(
                [a for a in rep_b.alerts if a.rule_id == "CUSTOM-SCRIPT-LEAK-001"],
                [],
                f"Function scope isolation failed: {rep_b.alerts}",
            )

    def test_sarif_210_output_and_cli_sarif_flag(self) -> None:
        """`AuditReport.to_sarif()` and CLI `--sarif` emit valid OASIS SARIF 2.1.0 JSON."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "leak_demo.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "X_scaled = StandardScaler().fit_transform(X)\n"
                "X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)\n",
                encoding="utf-8",
            )
            sarif_file = root / "audit.sarif"
            with redirect_stdout(io.StringIO()):
                rc = cli_main(["scan", str(root), "--sarif", str(sarif_file), "--fail-on", "CRITICAL"])
            self.assertEqual(rc, 2)
            self.assertTrue(sarif_file.is_file())

            sarif = json.loads(sarif_file.read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertIn("sarif-2.1.0.json", sarif["$schema"])
            runs = sarif["runs"]
            self.assertEqual(len(runs), 1)
            driver = runs[0]["tool"]["driver"]
            self.assertEqual(driver["name"], "SciAudit")
            self.assertGreaterEqual(len(driver["rules"]), 1)

            results = runs[0]["results"]
            self.assertGreaterEqual(len(results), 1)
            taint_res = next((r for r in results if r["ruleId"] == "CORE-TAINT-001"), results[0])
            self.assertEqual(taint_res["level"], "error")
            phys = taint_res["locations"][0]["physicalLocation"]
            self.assertEqual(phys["artifactLocation"]["uri"], "leak_demo.py")
            self.assertEqual(phys["region"]["startLine"], 4)

    def test_modern_packaging_and_ci_files_exist(self) -> None:
        """Verify PEP 561 `py.typed`, `action.yml`, `.github/workflows/ci.yml`, and `pyproject.toml` tool configs."""
        self.assertTrue((SCIAUDIT_PKG / "py.typed").is_file())
        action_yml = REPO_ROOT / "action.yml"
        ci_yml = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        pyproject = REPO_ROOT / "pyproject.toml"

        self.assertTrue(action_yml.is_file())
        self.assertTrue(ci_yml.is_file())
        action_parsed = parse_yaml_subset(action_yml.read_text(encoding="utf-8"))
        self.assertIn("inputs", action_parsed)
        self.assertIn("runs", action_parsed)

        pyproj_txt = pyproject.read_text(encoding="utf-8")
        self.assertIn("[tool.ruff]", pyproj_txt)
        self.assertIn("[tool.mypy]", pyproj_txt)
        self.assertIn("py.typed", pyproj_txt)


if __name__ == "__main__":
    unittest.main()
