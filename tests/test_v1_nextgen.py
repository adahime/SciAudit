"""Unit tests for SciAudit v1.0.0-alpha next-generation PL/SE architecture:
1. Declarative YAML Rule Engine / DSL (`sciaudit.core.rule_dsl`)
2. Cross-File Symbol Table, Import Scope Resolution & Inter-Procedural Summaries (`sciaudit.core.symbol_table`)
   - Cross-file `returns_presplit_scaled` & `returns_split_tuple` catching disguised `data_b` leakage!
   - Inter-procedural `PROVEN_VAL` disambiguation (`def eval_fn(test_loader)` called only with `val_loader`)
   - Nested vendored subrepo dead-file pruning (`src/pkg/models/VendorRepo/...`)
   - YAML disabled flag (`TEST.EVAL: False`) & val-backed test loader config (`split: val`)
3. Deterministic Three-Tier Certainty Gating (`--mode strict-ci | standard | full`)
4. Modular domain subpackages (max domain file < 2,000 LOC) & strict Python stdlib + NumPy only invariant
5. Surgical empirical FP guards (CamelCase `TestDataset`, chemical R1/R2/R3 substituents, paired-zero CI,
   median vs sibling mean CI, helper MCMC burn-in, 2D plotting-only PCA, non-ML `.shift(-1)` / `lead()`)
"""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

import sciaudit
from sciaudit.core.rule_dsl import load_rule_file


class TestV1NextGenArchitecture(unittest.TestCase):
    def test_version_is_v1_alpha(self) -> None:
        self.assertTrue(sciaudit.VERSION.startswith(("1.0.", "1.1.", "1.2.")))

    def test_modular_domain_files_under_2000_loc_and_zero_heavy_deps(self) -> None:
        pkg_root = Path(sciaudit.__file__).resolve().parent
        dom_dir = pkg_root / "domains"
        # Ensure all 6 non-clinical domains are modular subpackages, not 4,500-5,300L monoliths
        for sub in ("materials_chem", "omics_bio", "geo_env_ts", "neuro_psych_econ", "ai_cv_nlp", "physics_compmath"):
            self.assertTrue((dom_dir / sub / "__init__.py").is_file(), f"Missing modular subpackage: {sub}")
            self.assertFalse((dom_dir / f"{sub}.py").exists(), f"Legacy monolith still exists: {sub}.py")

        # Every domain submodule must be well under 2,000 LOC (previously up to 5,295 LOC)
        oversized = []
        for py in sorted(dom_dir.rglob("*.py")):
            n_lines = len(py.read_text(encoding="utf-8").splitlines())
            if n_lines >= 2000:
                oversized.append((str(py.relative_to(dom_dir)), n_lines))
        self.assertEqual(oversized, [], f"Domain modules >= 2000 LOC: {oversized}")

        # Verify ZERO third-party imports other than `numpy` across the entire `sciaudit` package
        stdlib = set(sys.stdlib_module_names) | {"sciaudit", "numpy"}
        heavy: list[tuple[str, str]] = []
        for py in sorted(pkg_root.rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        top = a.name.split(".", 1)[0]
                        if top not in stdlib:
                            heavy.append((str(py.relative_to(pkg_root)), top))
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    if top not in stdlib:
                        heavy.append((str(py.relative_to(pkg_root)), top))
        self.assertEqual(heavy, [], f"Disallowed non-stdlib/non-NumPy imports: {heavy}")

    def test_declarative_yaml_rule_dsl_all_four_kinds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rules_yaml = root / "custom_rules.yaml"
            rules_yaml.write_text(
                "domain: custom\n"
                "rule_tab:\n"
                "  id: DSL-TAB-001\n"
                "  kind: tabular_bound\n"
                "  severity: CRITICAL\n"
                "  priority: P0\n"
                "  certainty: DETERMINISTIC\n"
                "  title: Impossible custom metric > 1\n"
                "  column_regex: '^custom_prob$'\n"
                "  bound_kind: range\n"
                "  min: 0.0\n"
                "  max: 1.0\n"
                "rule_ast:\n"
                "  id: DSL-AST-001\n"
                "  kind: ast_call\n"
                "  severity: HIGH\n"
                "  priority: P1\n"
                "  title: Forbidden unsafe eval call\n"
                "  call_names:\n"
                "    - dangerous_leak_fn\n"
                "  require_kwargs:\n"
                "    - leak\n"
                "rule_flow:\n"
                "  id: DSL-FLOW-001\n"
                "  kind: source_sink\n"
                "  severity: CRITICAL\n"
                "  priority: P0\n"
                "  certainty: DETERMINISTIC\n"
                "  title: Custom pre-split source flows into sink\n"
                "  sources:\n"
                "    - global_norm\n"
                "  sinks:\n"
                "    - split_dataset\n"
                "rule_lang:\n"
                "  id: DSL-LANG-001\n"
                "  kind: lang_pattern\n"
                "  languages:\n"
                "    - r\n"
                "  severity: HIGH\n"
                "  priority: P1\n"
                "  title: Custom R banned pattern\n"
                "  match_regex: 'bad_r_leak\\s*\\('\n",
                encoding="utf-8",
            )
            (root / "metrics.csv").write_text("model,custom_prob\nA,1.25\n", encoding="utf-8")
            (root / "pipe.py").write_text(
                "dangerous_leak_fn(x, leak=True)\n"
                "z = global_norm(X)\n"
                "tr, te = split_dataset(z)\n",
                encoding="utf-8",
            )
            (root / "script.R").write_text("res <- bad_r_leak(df)\n", encoding="utf-8")

            rules = load_rule_file(rules_yaml)
            self.assertEqual(len(rules), 4)
            rep = sciaudit.audit_directory(root, profiles="general_ml", custom_rules=[rules_yaml])
            ids = {a.rule_id for a in rep.alerts}
            self.assertTrue({"DSL-TAB-001", "DSL-AST-001", "DSL-FLOW-001", "DSL-LANG-001"} <= ids)

    def test_cross_file_symbol_table_catches_disguised_data_b_and_presplit_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Cross-file helper that splits and returns (a, b) AND helper that pre-scales
            (root / "prep.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "def normalize_all(mat):\n"
                "    return StandardScaler().fit_transform(mat)\n"
                "def make_two_parts(mat, labels):\n"
                "    return train_test_split(mat, labels, test_size=0.2)\n",
                encoding="utf-8",
            )
            # Main script names the held-out split `data_b` (NO `test` in variable name!)
            # and fits a scaler on `data_b` + passes `normalize_all` into split!
            (root / "main.py").write_text(
                "from sklearn.preprocessing import MinMaxScaler\n"
                "from prep import normalize_all, make_two_parts\n"
                "if __name__ == '__main__':\n"
                "    cleaned = normalize_all(raw_X)\n"
                "    data_a, data_b, lbl_a, lbl_b = make_two_parts(cleaned, raw_y)\n"
                "    s2 = MinMaxScaler().fit_transform(data_b)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="general_ml")
            rids = {a.rule_id for a in rep.alerts}
            self.assertIn("CORE-TAINT-001", rids, "Cross-file pre-split helper `normalize_all` should fire CORE-TAINT-001")
            self.assertIn("CORE-TAINT-002", rids, "Structurally held-out `data_b` fit should fire CORE-TAINT-002")

    def test_interprocedural_proven_val_disambiguates_misnamed_test_param(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "eval_mod.py").write_text(
                "import torch\n"
                "def eval_epoch(model, test_loader, best_acc):\n"
                "    acc = sum(model(x) for x in test_loader)\n"
                "    if acc > best_acc:\n"
                "        torch.save(model.state_dict(), 'best.pt')\n"
                "    return acc\n",
                encoding="utf-8",
            )
            # Every call site in the repo passes `val_loader` to `test_loader`!
            (root / "train.py").write_text(
                "from eval_mod import eval_epoch\n"
                "if __name__ == '__main__':\n"
                "    val_loader = [1, 2, 3]\n"
                "    eval_epoch(model, val_loader, 0.0)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="ai_cv_nlp")
            bad = [a for a in rep.alerts if a.rule_id in ("CORE-TAINT-003", "AICV-002")]
            self.assertEqual(bad, [], f"PROVEN_VAL misnamed parameter should not fire: {bad}")

    def test_nested_vendored_subrepo_pruned_and_yaml_disabled_flag_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "train.py").write_text(
                "import torch\n"
                "def main(cfg, test_acc, best_acc, model):\n"
                "    if cfg.TEST.EVAL:\n"
                "        if test_acc > best_acc:\n"
                "            torch.save(model.state_dict(), 'ckpt.pt')\n"
                "if __name__ == '__main__':\n"
                "    main(cfg, 0.5, 0.4, model)\n",
                encoding="utf-8",
            )
            (root / "config.yaml").write_text("TEST:\n  EVAL: False\n", encoding="utf-8")
            # Embedded third-party subrepo >=2 levels deep, never imported by host `train.py`
            vroot = root / "src" / "models" / "PointMAE"
            (vroot / "tools").mkdir(parents=True)
            (vroot / "cfgs").mkdir(parents=True)
            (vroot / "README.md").write_text("# Point-MAE upstream repo\n", encoding="utf-8")
            (vroot / "requirements.txt").write_text("torch\n", encoding="utf-8")
            (vroot / "tools" / "runner.py").write_text(
                "import torch\n"
                "if test_acc > best_acc:\n"
                "    torch.save(model.state_dict(), 'bad.pt')\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="ai_cv_nlp")
            self.assertEqual(
                [a for a in rep.alerts if a.rule_id in ("CORE-TAINT-003", "AICV-002")],
                [],
            )
            sym_info = rep.observed_facts.get("symbol_table", {})
            self.assertGreaterEqual(sym_info.get("vendored_dead_files", 0), 1)

    def test_certainty_tiering_strict_ci_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Definite P0 axiom error + Heuristic P1 alert in same repo
            (root / "bad_table.csv").write_text("model,AUC,p_value\nRF,0.85,0.03\nXGB,0.88,1.42\n", encoding="utf-8")
            (root / "loop.py").write_text(
                "import torch\n"
                "def run(test_acc, best_acc, opt, model):\n"
                "    for ep in range(3):\n"
                "        opt.step()\n"
                "        best_acc = max(best_acc, test_acc)\n",
                encoding="utf-8",
            )
            rep_std = sciaudit.audit_directory(root, profiles="ai_cv_nlp", mode="standard")
            rep_strict = sciaudit.audit_directory(root, profiles="ai_cv_nlp", mode="strict-ci")
            self.assertTrue(any(a.rule_id == "STAT-006" for a in rep_std.alerts))
            self.assertTrue(any(a.rule_id == "STAT-006" and a.certainty == "DETERMINISTIC" for a in rep_strict.alerts))
            self.assertTrue(all(a.certainty == "DETERMINISTIC" for a in rep_strict.alerts))
            self.assertLessEqual(len(rep_strict.alerts), len(rep_std.alerts))

    def test_v1_precision_guards_camelcase_substituents_stat_mcmc_pca_etl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. CamelCase constructor `TestDataset(valid_queries)`
            (root / "data.py").write_text(
                "def build(valid_queries):\n"
                "    valid_dataset = TestDataset(valid_queries)\n"
                "    return valid_dataset\n",
                encoding="utf-8",
            )
            # 2. Chemical substituent R1/R2/R3 table (NOT R^2!)
            (root / "substituents.csv").write_text(
                "compound,R1,R2,R3\nA,1.5,2.4,0.8\nB,0.9,3.1,1.2\n",
                encoding="utf-8",
            )
            # 3. Paired-difference zero-width CI [0, 0] + median beside sibling mean CI
            (root / "diff_stats.csv").write_text(
                "comparison,diff_score,diff_ci_low,diff_ci_high\nM1 vs M2,0.0,0.0,0.0\n",
                encoding="utf-8",
            )
            (root / "mean_med.csv").write_text(
                "task,mean_val,median_val,ci_low,ci_high\nT1,0.50,0.10,0.45,0.55\n",
                encoding="utf-8",
            )
            # 4. emcee helper burn-in call before get_chain
            (root / "mcmc.py").write_text(
                "import emcee\n"
                "def run(sampler, p0):\n"
                "    p1 = emcee_burn_in(sampler, p0, nburn=500)\n"
                "    sampler.run_mcmc(p1, 2000)\n"
                "    s = sampler.get_chain(flat=True)\n"
                "    return s\n",
                encoding="utf-8",
            )
            # 5. Pure non-ML ETL `.shift(-1)` and R `lead()`
            (root / "etl.py").write_text(
                "import pandas as pd\n"
                "def bouts(df):\n"
                "    df['next_state'] = df['state'].shift(-1)\n"
                "    return df\n",
                encoding="utf-8",
            )
            (root / "etl.R").write_text(
                "library(dplyr)\n"
                "df$next_event <- dplyr::lead(df$event, 1)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(
                root,
                profiles=["ai_cv_nlp", "materials_chem", "physics_compmath", "geo_env_ts"],
            )
            self.assertEqual(rep.alerts, [], f"Expected zero FP alerts, got: {[a.to_dict() for a in rep.alerts]}")

    def test_v1_beta_dsl_bugfixes_builtin_packs_fast_gate_bool_valid_and_ast_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. DSL sanitizer bugfix: comment mentioning "make_pipeline" must NOT silence source_sink,
            #    and multiple sinks in same file must ALL emit (no premature break!)
            rules_yaml = root / "multi.yaml"
            rules_yaml.write_text(
                "domain: custom\n"
                "rule_ss:\n"
                "  id: DSL-SS-MULTI\n"
                "  kind: source_sink\n"
                "  severity: CRITICAL\n"
                "  priority: P0\n"
                "  certainty: DETERMINISTIC\n"
                "  sources:\n"
                "    - fit_transform\n"
                "  sanitizers:\n"
                "    - Pipeline\n"
                "    - make_pipeline\n"
                "  sinks:\n"
                "    - train_test_split\n",
                encoding="utf-8",
            )
            (root / "leak_two.py").write_text(
                "# Note: we should probably use make_pipeline someday\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "Xs1 = StandardScaler().fit_transform(X1)\n"
                "tr1, te1 = train_test_split(Xs1)\n"
                "Xs2 = StandardScaler().fit_transform(X2)\n"
                "tr2, te2 = train_test_split(Xs2)\n",
                encoding="utf-8",
            )
            rep_dsl = sciaudit.audit_directory(root, profiles="general_ml", custom_rules=[rules_yaml])
            ss_hits = [a for a in rep_dsl.alerts if a.rule_id == "DSL-SS-MULTI"]
            self.assertEqual(len(ss_hits), 2, f"Expected 2 DSL-SS-MULTI hits (not silenced by comment, no break), got: {ss_hits}")
            self.assertGreaterEqual(rep_dsl.observed_facts.get("rule_dsl", {}).get("builtin_rules_loaded", 0), 6)

            # 2. Fast-gate strictly emits DETERMINISTIC only (no HIGH_CONFIDENCE CORE-TAINT-001 leak!)
            rep_fg = sciaudit.audit_directory(root, profiles="general_ml", mode="fast-gate")
            self.assertTrue(all(a.certainty == "DETERMINISTIC" for a in rep_fg.alerts))
            self.assertFalse(any(a.rule_id == "CORE-TAINT-001" for a in rep_fg.alerts))

        # 3. Boolean validity masks must NOT trigger val=test, while real `val_set = subsets['test']` MUST!
        with tempfile.TemporaryDirectory() as td2:
            r2 = Path(td2)
            (r2 / "clean_masks.py").write_text(
                "def check(idx, n_snp, mask, all_anns, test_smiles, organism_ids, pd):\n"
                "    valid = (idx >= 0) & (idx < n_snp)\n"
                "    valid_idx = mask.astype(bool)\n"
                "    valid = all(ann is not None for ann in all_anns)\n"
                "    valid_ids = [int(x) for x in organism_ids if pd.notna(x)]\n"
                "    valid_smiles = [test_smiles[i] for i in valid]\n"
                "    return valid_smiles, valid_ids, valid_idx\n",
                encoding="utf-8",
            )
            rep_clean = sciaudit.audit_directory(r2, profiles=["ai_cv_nlp", "materials_chem"])
            self.assertEqual(
                [a for a in rep_clean.alerts if a.rule_id in ("CORE-TAINT-003", "AICV-002", "MAT-003")],
                [],
            )
            # Genuine `val_set = subsets['test']` & `validation_loader = test_loader` MUST still fire!
            (r2 / "real_bug.py").write_text(
                "def train(subsets, validation_loader, test_loader):\n"
                "    train_set, val_set = subsets['train'], subsets['test']\n"
                "    if validation_loader is None:\n"
                "        validation_loader = test_loader\n"
                "    return train_set, val_set, validation_loader\n",
                encoding="utf-8",
            )
            rep_bug = sciaudit.audit_directory(r2, profiles="ai_cv_nlp")
            self.assertTrue(any(a.rule_id in ("AICV-002", "CORE-TAINT-003") for a in rep_bug.alerts))

        # 4. CodeDocument AST cache identity test
        doc = sciaudit.CodeDocument(path="a.py", language="python", source="x = 1 + 2\n")
        t1 = doc.parsed_ast()
        t2 = doc.parsed_ast()
        self.assertIsNotNone(t1)
        self.assertIs(t1, t2)

    def test_v1_beta_dsl_function_scope_isolation_fast_gate_short_circuit_and_license(self) -> None:
        # 1. rule_dsl `source_sink` must isolate FunctionDef scopes (no sibling cross-contamination!)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rules_yaml = root / "scope.yaml"
            rules_yaml.write_text(
                "domain: custom\n"
                "rule_ss:\n"
                "  id: DSL-SS-SCOPE\n"
                "  kind: source_sink\n"
                "  severity: CRITICAL\n"
                "  priority: P0\n"
                "  certainty: DETERMINISTIC\n"
                "  sources:\n"
                "    - fit_transform\n"
                "  sinks:\n"
                "    - train_test_split\n",
                encoding="utf-8",
            )
            # Sibling functions reusing `X`: func_a scales `X`, func_b takes parameter `X` -> MUST NOT fire!
            (root / "sibling_clean.py").write_text(
                "def func_a(raw):\n"
                "    X = scaler.fit_transform(raw)\n"
                "    return X\n"
                "def func_b(X):\n"
                "    return train_test_split(X)\n",
                encoding="utf-8",
            )
            rep_clean = sciaudit.audit_directory(root, profiles="general_ml", custom_rules=[rules_yaml])
            self.assertEqual(
                [a for a in rep_clean.alerts if a.rule_id == "DSL-SS-SCOPE"],
                [],
                "Sibling functions sharing variable name `X` must not cross-contaminate source_sink!",
            )

            # Intra-function leak MUST still fire!
            (root / "intra_leak.py").write_text(
                "def leaky(raw):\n"
                "    X = scaler.fit_transform(raw)\n"
                "    return train_test_split(X)\n",
                encoding="utf-8",
            )
            rep_leak = sciaudit.audit_directory(root, profiles="general_ml", custom_rules=[rules_yaml])
            self.assertEqual(len([a for a in rep_leak.alerts if a.rule_id == "DSL-SS-SCOPE"]), 1)

        # 2. True pre-execution `fast-gate` short-circuit skips `leakage`, `clinical`, and `reachability` (on 0 hits)
        with tempfile.TemporaryDirectory() as td2:
            r2 = Path(td2)
            (r2 / "clean.csv").write_text("id,AUC\n1,0.82\n2,0.85\n", encoding="utf-8")
            (r2 / "clean.py").write_text("x = 1 + 2\n", encoding="utf-8")
            rep_fg = sciaudit.audit_directory(r2, profiles="clinical", mode="fast-gate")
            self.assertEqual(rep_fg.alerts, [])
            self.assertNotIn("leakage", rep_fg.module_runtimes_ms)
            self.assertNotIn("domain:clinical", rep_fg.module_runtimes_ms)
            self.assertNotIn("reachability", rep_fg.module_runtimes_ms)
            self.assertTrue(rep_fg.observed_facts.get("reachability", {}).get("skipped_fast_gate_zero_alerts"))

        # 3. Repository root ships official Apache-2.0 LICENSE
        repo_root = Path(sciaudit.__file__).resolve().parent.parent
        lic = repo_root / "LICENSE"
        self.assertTrue(lic.is_file(), "Missing Apache-2.0 LICENSE file in repo root")
        lic_head = lic.read_text(encoding="utf-8")[:200]
        self.assertIn("Apache License", lic_head)
        self.assertIn("Version 2.0", lic_head)

    def test_builtin_r_deterministic_rules_and_pipe_safety(self) -> None:
        """Verify built-in R deterministic rules fire cleanly in fast-gate even across `%>%` pipes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "r_bugs.R").write_text(
                "ord.a <- order(x, decreasing = TRUE)\n"
                "ord.b <- order(y, decreasing = TRUE)\n"
                "res <- cor.test(ord.a, ord.b, method = 'spearman')\n"
                "for (i in runif(100, 1, 100)) { set.seed(i) }\n"
                "df %>% summarise(rmse = exp(sqrt(mean((y - pred)^2))) - 0.1)\n"
                "Jan_ch4_sd = Jan_ch4_sd - get_eq(temp)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="auto", mode="fast-gate")
            rids = {a.rule_id for a in rep.alerts}
            self.assertIn("CORE-STAT-004", rids)
            self.assertIn("OMICS-004", rids)
            self.assertIn("CORE-STAT-005", rids)
            self.assertGreaterEqual(len(rep.alerts), 4)

            # Clean R script using rank() and proper delta method MUST yield 0 alerts in fast-gate
            clean_dir = root / "clean_sub"
            clean_dir.mkdir()
            (clean_dir / "clean.R").write_text(
                "r.a <- rank(x)\n"
                "r.b <- rank(y)\n"
                "res <- cor.test(r.a, r.b, method = 'spearman')\n"
                "set.seed(42)\n"
                "df %>% summarise(rmse = sqrt(mean((y - pred)^2)))\n",
                encoding="utf-8",
            )
            rep_clean = sciaudit.audit_directory(clean_dir, profiles="auto", mode="fast-gate")
            self.assertEqual(rep_clean.alerts, [])

    def test_r_lang_binding_variable_agnostic_and_safe_negatives(self) -> None:
        """Verify `lang_binding` R dataflow tracks arbitrary variable names without overfitting prefixes."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Completely arbitrary variable names (no `ord.` prefix, `sample()` loop, arbitrary LHS)
            pos_dir = root / "pos"
            pos_dir.mkdir()
            (pos_dir / "arbitrary_names.R").write_text(
                "foo_perm <- order(cases_vec, decreasing = TRUE)\n"
                "bar_perm <- order(mob_vec, decreasing = TRUE)\n"
                "rho <- cor.test(foo_perm, bar_perm, method = 'spearman')\n"
                "for (k in sample(1:9999, 250)) {\n"
                "  set.seed(k)\n"
                "  fit <- train_rf()\n"
                "}\n"
                "out_err <- exp(model_pred$se) - 0.1\n"
                "sd_flux <- sd_flux - 0.25\n",
                encoding="utf-8",
            )
            rep_pos = sciaudit.audit_directory(pos_dir, profiles="auto", mode="fast-gate")
            rids = {a.rule_id for a in rep_pos.alerts}
            self.assertIn("CORE-STAT-004", rids)
            self.assertIn("OMICS-004", rids)
            self.assertIn("CORE-STAT-005", rids)
            self.assertGreaterEqual(len(rep_pos.alerts), 4)

            # 2. Safe negative controls: sorting values via x[order(x)], x[idx], benign 5-repeat CV, exp(log_beta)
            neg_dir = root / "neg"
            neg_dir.mkdir()
            (neg_dir / "legit_r.R").write_text(
                "idx <- order(x)\n"
                "x_sorted <- x[order(x)]\n"
                "y_sorted <- y[order(x)]\n"
                "c1 <- cor(x[idx], y[idx])\n"
                "c2 <- cor.test(x_sorted, y_sorted, method = 'spearman')\n"
                "for (rep in 1:5) {\n"
                "  set.seed(rep)\n"
                "  cv_fit <- run_cv()\n"
                "}\n"
                "est <- exp(log_beta)\n"
                "sd_flux <- sd_flux - sd_baseline\n",
                encoding="utf-8",
            )
            rep_neg = sciaudit.audit_directory(neg_dir, profiles="auto", mode="fast-gate")
            self.assertEqual(rep_neg.alerts, [], f"Unexpected FP on legit R code: {rep_neg.alerts}")

    def test_archive_wrapper_unwrapping_and_multilang_leakage_rules(self) -> None:
        """Verify single-folder zip wrapper unwrapping and R/MATLAB/Python joint-scaling rules."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Single-directory archive wrapper (e.g. extracted GitHub zip) must NOT drop top-level subprojects
            subproj = root / "myrepo-main" / "object_level"
            (subproj / "tools").mkdir(parents=True)
            (subproj / "cfgs").mkdir(parents=True)
            (subproj / "README.md").write_text("# Object Level Subproject\n", encoding="utf-8")
            (subproj / "tools" / "runner.py").write_text(
                "def train(model, test_loader, best_acc):\n"
                "    for epoch in range(10):\n"
                "        acc = evaluate(model, test_loader)\n"
                "        if acc > best_acc:\n"
                "            best_acc = acc\n"
                "            torch.save(model.state_dict(), 'best.pt')\n",
                encoding="utf-8",
            )
            rep_wrap = sciaudit.audit_directory(root, profiles="ai_cv_nlp", mode="standard")
            self.assertTrue(
                any(a.rule_id in ("CORE-TAINT-003", "AICV-002") for a in rep_wrap.alerts),
                "Single-dir zip wrapper must not cause top-level subproject to be pruned as vendored dead code",
            )

        with tempfile.TemporaryDirectory() as td2:
            r2 = Path(td2)
            # 2. Supervised ComBat (non-null covariate), MATLAB [train; test] rescale, Python concat + combined scaler
            (r2 / "combat_leak.R").write_text(
                "d <- ComBat(expr, batch, mod = model.matrix(~outcome_class))\n",
                encoding="utf-8",
            )
            (r2 / "combat_clean.R").write_text(
                "d <- ComBat(expr, batch, mod = model.matrix(~1))\n",
                encoding="utf-8",
            )
            (r2 / "joint_scale.m").write_text(
                "tmp = [train_mat; test_mat];\n"
                "tmp = rescale(tmp);\n",
                encoding="utf-8",
            )
            (r2 / "concat_scale.py").write_text(
                "import pandas as pd\n"
                "all_df = pd.concat([test_df, train_df])\n"
                "m = all_df['x'].max()\n"
                "train_df['x'] = train_df['x'] / m\n",
                encoding="utf-8",
            )
            (r2 / "combined_scaler.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "combined_df['z'] = StandardScaler().fit_transform(combined_df[['x']])\n"
                "tr = combined_df.loc[idx_tr]\n"
                "te = combined_df.loc[idx_te]\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(r2, profiles="auto", mode="standard")
            hit_files = {Path(a.file).name for a in rep.alerts if a.file}
            self.assertIn("combat_leak.R", hit_files)
            self.assertNotIn("combat_clean.R", hit_files)
            self.assertIn("joint_scale.m", hit_files)
            self.assertIn("concat_scale.py", hit_files)
            self.assertIn("combined_scaler.py", hit_files)

            # 3. 1-hop propagation of abs(coef_vec) -> weights_norm -> score in R clinical scoring
            (r2 / "risk_score.R").write_text(
                "coef_vec <- coef(cox_fit)\n"
                "weights <- abs(coef_vec)\n"
                "weights_norm <- weights / max(weights, na.rm = TRUE)\n"
                "risk_score <- as.vector(X %*% weights_norm)\n",
                encoding="utf-8",
            )
            rep_clin = sciaudit.audit_directory(r2, profiles="clinical", mode="standard")
            self.assertTrue(any(a.rule_id == "CLIN-DEPLOY-004" for a in rep_clin.alerts))

            # 4. Self-scan guard + Uncle Sam CLI banner on SciAudit's own package directory
            pkg_dir = Path(sciaudit.__file__).resolve().parent
            rep_self = sciaudit.audit_directory(pkg_dir, mode="fast-gate")
            self.assertEqual(len(rep_self.alerts), 0)
            self.assertTrue((rep_self.observed_facts or {}).get("self_scan_guard"))
            import io
            from contextlib import redirect_stdout

            from sciaudit.cli import main as cli_main

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_self = cli_main(["scan", str(pkg_dir), "--mode", "fast-gate"])
            self.assertEqual(rc_self, 0)
            self.assertIn("I WANT YOU", buf.getvalue())

    def test_cli_encoding_safety_gbk_csv_parse_warnings_and_friendly_errors(self) -> None:
        """Verify GBK/CP1252 stdout safety, GB18030 CSV decoding, no silent false greens, and clean errors."""
        import io
        import os
        import subprocess
        from contextlib import redirect_stderr, redirect_stdout

        from sciaudit.cli import main as cli_main
        from sciaudit.io_utils import peek_table_headers, read_delimited_with_raw

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Chinese Excel/WPS GB18030 CSV must decode cleanly (no latin-1 mojibake!)
            gbk_csv = root / "wps_gbk.csv"
            gbk_csv.write_bytes("患者编号,敏感度,特异度,p_value\n1,0.85,0.92,1.45\n".encode("gb18030"))
            rows, _ = read_delimited_with_raw(gbk_csv)
            self.assertEqual(rows[0][:3], ["患者编号", "敏感度", "特异度"])
            hdrs = peek_table_headers(gbk_csv)
            self.assertIn("患者编号", hdrs)

            # 2. Windows GBK & CP1252 console must NEVER crash with UnicodeEncodeError on R², †, •, 中文, Δ, ≤
            sym_csv = root / "table_R\xb2_\u2020_\u2022.csv"
            sym_csv.write_text(
                "Model,p_value,CI_low,CI_high\nA,1.50,0.90,0.70\nB,0.03,0.80,0.90\n",
                encoding="utf-8",
            )
            env_gbk = os.environ.copy()
            env_gbk["PYTHONUTF8"] = "0"
            env_gbk["PYTHONIOENCODING"] = "gbk"
            p_gbk = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(sym_csv)],
                cwd=str(repo_root),
                env=env_gbk,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_gbk.returncode, 0, msg=p_gbk.stderr.decode("gbk", errors="replace"))
            self.assertNotIn(b"UnicodeEncodeError", p_gbk.stderr)
            self.assertIn(b"CORE-STAT-001", p_gbk.stdout)

            cp_csv = root / "临床数据_\u0394_\u2264.csv"
            cp_csv.write_text(
                "Model,p_value,CI_low,CI_high\nA,1.50,0.90,0.70\nB,0.03,0.80,0.90\n",
                encoding="utf-8",
            )
            env_cp = os.environ.copy()
            env_cp["PYTHONUTF8"] = "0"
            env_cp["PYTHONIOENCODING"] = "cp1252"
            p_cp = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(cp_csv)],
                cwd=str(repo_root),
                env=env_cp,
                capture_output=True,
                check=False,
            )
            self.assertEqual(p_cp.returncode, 0, msg=p_cp.stderr.decode("cp1252", errors="replace"))
            self.assertNotIn(b"UnicodeEncodeError", p_cp.stderr)

            # 3. Corrupted .xlsx single file -> displays Parse warnings AND exits 1 (no silent false green!)
            bad_xlsx = root / "corrupted.xlsx"
            bad_xlsx.write_bytes(b"NOT A VALID ZIP / ENCRYPTED OLE2 HEADER")
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_bad = cli_main(["scan", str(bad_xlsx)])
            self.assertEqual(rc_bad, 1)
            self.assertIn("Parse warnings", out_buf.getvalue())
            self.assertIn("[PARSE_ERROR]", out_buf.getvalue())

            # 4. Unsupported legacy .xls single file -> displays unsupported format warning AND exits 1
            xls_f = root / "legacy_table.xls"
            xls_f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1FAKE_BIFF8")
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_xls = cli_main(["scan", str(xls_f)])
            self.assertEqual(rc_xls, 1)
            self.assertIn("No supported files were scanned", out_buf.getvalue())

            # 4b. Corrupt .pdf single file -> fails cleanly via doc_axioms parse_errors AND exits 1
            pdf_f = root / "corrupt.pdf"
            pdf_f.write_bytes(b"%PDF-1.4 truncated_not_a_real_pdf")
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc_pdf = cli_main(["scan", str(pdf_f)])
            self.assertEqual(rc_pdf, 1)
            self.assertIn("Parse warnings", out_buf.getvalue())

            # 5. Friendly 1-line errors (no Traceback!) for missing path, typo profile, bad contract, missing --rules
            for bad_argv in (
                ["scan", str(root / "does_not_exist")],
                ["scan", str(sym_csv), "--profiles", "clincal"],
                ["scan", str(sym_csv), "--contract", str(root / "no_contract.json")],
                ["scan", str(sym_csv), "--rules", str(root / "no_rules.yaml")],
            ):
                out_buf, err_buf = io.StringIO(), io.StringIO()
                with redirect_stdout(out_buf), redirect_stderr(err_buf):
                    rc_err = cli_main(bad_argv)
                self.assertEqual(rc_err, 1, msg=f"Expected rc=1 for {bad_argv}")
                self.assertIn("Error:", err_buf.getvalue())
                self.assertNotIn("Traceback", err_buf.getvalue())

            # 6. Shorthand `sciaudit <existing_file>` works without typing `scan`
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_short = cli_main([str(sym_csv)])
            self.assertEqual(rc_short, 0)
            self.assertIn("CORE-STAT-001", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
