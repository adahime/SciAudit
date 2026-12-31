"""Unit tests for SciAudit v0.6.0 upgrades:
- Shared sciaudit.core.ast_utils (and zero >=3-file duplicate helper invariant)
- Conservative cross-file call-graph reachability pruner (sciaudit.core.reachability)
- Rmd HTML-comment & eval=FALSE chunk skipping
- Profiler README/manifest routing calibration (#04, #05, #07)
- Surgical live-FP precision guards derived from Wave-2/Wave-3 empirical audits
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import sciaudit
from sciaudit.core import ast_utils
from sciaudit.profiler import profile_directory


class TestV060Upgrade(unittest.TestCase):
    def test_version_is_060(self) -> None:
        self.assertTrue(
            sciaudit.VERSION.startswith(("0.6.", "1.0.", "1.1.", "1.2.")),
            f"Unexpected SciAudit version: {sciaudit.VERSION}",
        )

    def test_zero_triplicated_domain_helpers(self) -> None:
        dom_dir = Path(sciaudit.__file__).resolve().parent / "domains"
        func_files: dict[str, list[str]] = defaultdict(list)
        for p in sorted(dom_dir.rglob("*.py")):
            if p.name in ("__init__.py", "common.py"):
                continue
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    func_files[node.name].append(str(p.relative_to(dom_dir)))
        dups = {k: v for k, v in func_files.items() if len(v) >= 3}
        self.assertEqual(dups, {}, f"Found duplicated helpers in >=3 domain files: {dups}")

    def test_ast_utils_pure_stdlib_and_core_ops(self) -> None:
        tree = ast.parse("if False:\n    x = a.b.c(1)\nelse:\n    y = foo(2)\n")
        live = ast_utils.walk_live_nodes(tree)
        calls = [ast_utils.get_call_name(n) for n in live if isinstance(n, ast.Call)]
        self.assertEqual(calls, ["foo"])
        self.assertEqual(ast_utils.norm_header("Mean_AUC (%)"), "mean_auc")
        self.assertEqual(ast_utils.to_float_scalar("92.5%"), 92.5)
        self.assertIsNone(ast_utils.to_float_scalar("#DIV/0!"))

    def test_reachability_prunes_dead_helper_but_preserves_live_caller(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Active script that never calls `legacy_dead_fn`
            (root / "train.py").write_text(
                "from helpers import active_clean_fn\n"
                "if __name__ == '__main__':\n"
                "    active_clean_fn()\n",
                encoding="utf-8",
            )
            (root / "helpers.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "def active_clean_fn():\n"
                "    return 42\n"
                "def legacy_dead_fn(X, y):\n"
                "    X_s = StandardScaler().fit_transform(X)\n"
                "    return train_test_split(X_s, y)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="general_ml")
            reach = rep.observed_facts.get("reachability", {})
            self.assertTrue(reach.get("enabled"))
            self.assertGreaterEqual(reach.get("pruned_alerts", 0), 1)
            self.assertEqual([a for a in rep.alerts if a.rule_id == "CORE-TAINT-001"], [])

            # Now reference legacy_dead_fn from train.py -> alert MUST reappear!
            (root / "train.py").write_text(
                "from helpers import legacy_dead_fn\n"
                "if __name__ == '__main__':\n"
                "    legacy_dead_fn(X, y)\n",
                encoding="utf-8",
            )
            rep2 = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertTrue(any(a.rule_id == "CORE-TAINT-001" for a in rep2.alerts))

    def test_rmd_skips_html_commented_and_eval_false_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "analysis.Rmd").write_text(
                "---\ntitle: test\n---\n"
                "<!--\n"
                "```{r}\n"
                "library(limma)\n"
                "fit <- eBayes(lmFit(expr, design))\n"
                "cv.glmnet(X, y)\n"
                "```\n"
                "-->\n"
                "```{r disabled, eval=FALSE}\n"
                "library(limma)\n"
                "fit2 <- eBayes(lmFit(expr, design))\n"
                "cv.glmnet(X, y)\n"
                "```\n"
                "```{r live}\n"
                "x <- 1 + 1\n"
                "```\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="omics_bio")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "OMICS-003"], [])

    def test_profiler_readme_routing_for_physics_neuro_geo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "train.py").write_text("import torch\nimport numpy as np\nx = torch.zeros(4)\n", encoding="utf-8")
            (root / "README.md").write_text(
                "# Neural Operator for Navier-Stokes PDEs\n"
                "Physics-informed Fourier neural operator benchmark.\n",
                encoding="utf-8",
            )
            det = profile_directory(root)
            self.assertIn("physics_compmath", det.active_profiles)
            self.assertNotIn("neuro_psych_econ", det.active_profiles)
            self.assertNotIn("geo_env_ts", det.active_profiles)

    def test_fp_guards_spatial_shift_f_interpolate_and_explanatory_r_lmer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pde_gradcam.py").write_text(
                "import torch\n"
                "import torch.nn.functional as F\n"
                "def step(u, cam):\n"
                "    c_left = u.shift(-1, dim=2)\n"
                "    up = F.interpolate(cam, scale_factor=2, mode='bilinear')\n"
                "    return c_left, up\n",
                encoding="utf-8",
            )
            (root / "meta.R").write_text(
                "library(lme4)\n"
                "m1 <- lmer(RR ~ scale(MAP) + scale(MAT) + (1|Site), data=df)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="geo_env_ts")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "GEO-002"], [])

    def test_mat003_non_hpo_params_and_scalar_len_test_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "graph_util.py").write_text(
                "def single_graph(params, len_test_mask):\n"
                "    return params['dim'] + len_test_mask\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="materials_chem")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "MAT-003"], [])

    def test_core_leak_001_disjoint_smiles_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_rows = ["smiles,activity,cliff\n"] + [f"C{'C'*i}O,{i % 2},{i % 3}\n" for i in range(1, 25)]
            te_rows = ["smiles,activity,cliff\n"] + [f"N{'C'*i}N,{i % 2},{i % 3}\n" for i in range(1, 25)]
            (root / "mol_train.csv").write_text("".join(tr_rows), encoding="utf-8")
            (root / "mol_test.csv").write_text("".join(te_rows), encoding="utf-8")
            rep = sciaudit.audit_directory(root, profiles="materials_chem")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "CORE-LEAK-001"], [])

    def test_stat006_skips_blank_template_div0_but_flags_populated_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "blank_template.csv").write_text(
                "Model,AUC,P_value\n"
                "RF,0.85,0.01\n"
                ",0,#DIV/0!\n"
                ",0.0,#DIV/0!\n",
                encoding="utf-8",
            )
            rep_clean = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertEqual([a for a in rep_clean.alerts if a.rule_id == "STAT-006"], [])

            (root / "populated_bug.csv").write_text(
                "Model,AUC,P_value\n"
                "RF,0.85,#DIV/0!\n",
                encoding="utf-8",
            )
            rep_bug = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertTrue(any(a.rule_id == "STAT-006" for a in rep_bug.alerts))

    def test_taint_val_labels_split_factory_len_scalar_and_post_train_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "clean_train.py").write_text(
                "from sklearn.model_selection import train_test_split\n"
                "def run_clean(seqs, labels, val_test_data, trainer, test_set, args):\n"
                "    train_data, val_data, train_labels, val_labels = train_test_split(seqs, labels, test_size=0.2)\n"
                "    val_loader = DataLoader(MyDataset(val_data, val_labels))\n"
                "    n_valid = len(val_test_data) // 2\n"
                "    valid_idx = list(range(n_valid))\n"
                "    train_loader, v_loader, test_loader = get_train_val_test_loader(val_ratio=0.1, test_ratio=0.1, return_test=True)\n"
                "    mae = validate(v_loader)\n"
                "    is_best = mae < best_mae\n"
                "    save_checkpoint({'state_dict': model.state_dict()}, is_best)\n"
                "    trainer.train()\n"
                "    metrics = trainer.evaluate(eval_dataset=test_set)\n"
                "    return val_loader, valid_idx, metrics\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="materials_chem")
            self.assertEqual(
                [a for a in rep.alerts if a.rule_id in ("CORE-TAINT-003", "MAT-003")],
                [],
            )

    def test_r_write_csv_unnamed_rowname_header_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # R write.csv omits column 0 header name -> 4 headers for 5 data columns
            (root / "limma_res.csv").write_text(
                '"logFC","AveExpr","F","P.Value"\n'
                '"GeneA",-1.2,-4.85,12.4,0.002\n'
                '"GeneB",0.9,-3.10,8.7,0.014\n'
                '"GeneC",-0.4,-2.50,5.2,0.041\n',
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="neuro_psych_econ")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "NPE-003"], [])

    def test_stat006_atomic_shells_and_chi2_sigma_not_estimate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "atomprop_shell.csv").write_text(
                "atom,K,L,M,N,O,P,Q\n"
                "H,1,0,0,0,0,0,0\n"
                "Ca,2,8,8,2,0,0,0\n"
                "Fe,2,8,14,2,0,0,0\n",
                encoding="utf-8",
            )
            (root / "glmm.csv").write_text(
                "term,chi2_main,beta,ci_low,ci_high\n"
                "A,14.5,0.42,0.10,0.74\n"
                "B,9.2,-0.15,-0.50,0.20\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="materials_chem")
            self.assertEqual([a for a in rep.alerts if a.rule_id in ("STAT-006", "CORE-STAT-001")], [])

    def test_aicv002_ignores_torch_save_pred_and_dataloader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "predict_and_cache.py").write_text(
                "import torch\n"
                "def dump_outputs(test_loader, pred, save_preds):\n"
                "    if test_loader is not None:\n"
                "        torch.save(test_loader, 'test_loader.pt')\n"
                "    if save_preds:\n"
                "        torch.save(pred, 'pred.pt')\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="ai_cv_nlp")
            self.assertEqual([a for a in rep.alerts if a.rule_id == "AICV-002"], [])

    def test_geo_positional_spatial_shift_timestamp_dedup_and_modis_int16_ndvi(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "advect_and_etl.py").write_text(
                "def step(c, dim, df):\n"
                "    c_left = c.shift(-1, dim)\n"
                "    df = df[df['time'] != df['time'].shift(-1)]\n"
                "    return c_left, df\n",
                encoding="utf-8",
            )
            (root / "modis_ndvi.csv").write_text(
                "site,ndvi\n"
                "S1,4520\nS2,6180\nS3,7310\nS4,2890\nS5,5400\nS6,8120\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="geo_env_ts")
            self.assertEqual([a for a in rep.alerts if a.rule_id in ("GEO-002", "GEO-004")], [])

    def test_reachability_preserves_notebook_helpers_and_prunes_dead_method(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "nb1.ipynb").write_text('{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}', encoding="utf-8")
            (root / "nb2.ipynb").write_text('{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}', encoding="utf-8")
            (root / "nb3.ipynb").write_text('{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}', encoding="utf-8")
            (root / "const.py").write_text("A = 1\n", encoding="utf-8")
            (root / "utils.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "def helper_used_in_nb(X, y):\n"
                "    Xs = StandardScaler().fit_transform(X)\n"
                "    return train_test_split(Xs, y)\n",
                encoding="utf-8",
            )
            rep_nb = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertFalse(rep_nb.observed_facts.get("reachability", {}).get("enabled", True))
            self.assertTrue(any(a.rule_id == "CORE-TAINT-001" for a in rep_nb.alerts))

        with tempfile.TemporaryDirectory() as td2:
            root2 = Path(td2)
            (root2 / "main.py").write_text(
                "from models import BaseModel\n"
                "if __name__ == '__main__':\n"
                "    BaseModel().run_live()\n",
                encoding="utf-8",
            )
            (root2 / "models.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "class BaseModel:\n"
                "    def run_live(self):\n"
                "        return 1\n"
                "    def run_dead_legacy_cv(self, X, y):\n"
                "        Xs = StandardScaler().fit_transform(X)\n"
                "        return train_test_split(Xs, y)\n",
                encoding="utf-8",
            )
            rep_m = sciaudit.audit_directory(root2, profiles="general_ml")
            self.assertEqual([a for a in rep_m.alerts if a.rule_id == "CORE-TAINT-001"], [])

    def test_reachability_zero_reachable_library_disables_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pyproject.toml").write_text("[project]\nname='pkg'\n", encoding="utf-8")
            (root / "mod_a.py").write_text(
                "class HelperA:\n"
                "    def run_x(self):\n"
                "        return 1\n",
                encoding="utf-8",
            )
            (root / "mod_b.py").write_text(
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.model_selection import train_test_split\n"
                "class ClassifierB:\n"
                "    def evaluate_cv(self, X, y):\n"
                "        Xs = StandardScaler().fit_transform(X)\n"
                "        return train_test_split(Xs, y)\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertFalse(rep.observed_facts.get("reachability", {}).get("enabled", True))
            self.assertTrue(any(a.rule_id == "CORE-TAINT-001" for a in rep.alerts))

    def test_profiler_doc_only_repo_fallback_vs_normal_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "doc" / "src").mkdir(parents=True)
            (root / "doc" / "src" / "stats.py").write_text(
                "from sklearn.impute import SimpleImputer\n"
                "def leak(X_test):\n"
                "    return SimpleImputer().fit_transform(X_test)\n",
                encoding="utf-8",
            )
            rep_doc_only = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertTrue(any(a.rule_id == "CORE-TAINT-002" for a in rep_doc_only.alerts))

            # Once real code exists outside doc/, doc/ is cleanly skipped again
            (root / "main.py").write_text("x = 1\n", encoding="utf-8")
            rep_normal = sciaudit.audit_directory(root, profiles="general_ml")
            self.assertEqual([a for a in rep_normal.alerts if a.rule_id == "CORE-TAINT-002"], [])

    def test_taint_or_branch_min_val_loss_and_tst_alias(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "or_leak.py").write_text(
                "import torch\n"
                "for epoch in range(10):\n"
                "    if val_auc_history[-1] >= max(val_auc_history) or test_auc_history[-1] >= max(test_auc_history):\n"
                "        torch.save(model.state_dict(), 'ckpt.pth')\n",
                encoding="utf-8",
            )
            (root / "min_val_leak.py").write_text(
                "import torch\n"
                "min_val_loss = float('inf')\n"
                "for epoch in range(10):\n"
                "    if test_loss < min_val_loss:\n"
                "        min_val_loss = test_loss\n"
                "        torch.save(model.state_dict(), 'best.pt')\n",
                encoding="utf-8",
            )
            (root / "tst_alias.py").write_text(
                "validation_dataset_loader = DataLoader(tst_havo_dataset)\n",
                encoding="utf-8",
            )
            (root / "clean_and.py").write_text(
                "import torch\n"
                "for epoch in range(10):\n"
                "    if val_auc > best_val_auc and test_auc > 0:\n"
                "        best_val_auc = val_auc\n"
                "        torch.save(model.state_dict(), 'clean.pth')\n",
                encoding="utf-8",
            )
            rep = sciaudit.audit_directory(root, profiles="general_ml")
            flagged_files = {Path(a.file).name for a in rep.alerts if a.rule_id == "CORE-TAINT-003" and a.file}
            self.assertIn("or_leak.py", flagged_files)
            self.assertIn("min_val_leak.py", flagged_files)
            self.assertIn("tst_alias.py", flagged_files)
            self.assertNotIn("clean_and.py", flagged_files)


if __name__ == "__main__":
    unittest.main()
