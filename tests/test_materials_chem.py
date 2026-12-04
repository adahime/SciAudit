"""Comprehensive unit & integration tests for the `materials_chem` domain pack."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sciaudit import audit_directory, profile_directory
from sciaudit.domains.materials_chem import (
    audit_matchem_split_tables,
    canonicalize_formula,
    canonicalize_smiles,
    check_mat001_code,
    check_mat001_tabular,
    check_mat002_code,
    check_mat003_code,
    check_mat004_code,
    check_mat004_tabular,
)
from sciaudit.io_utils import write_xlsx
from sciaudit.profiles.loader import discover_builtin_profiles, load_profile_by_name
from sciaudit.types import CodeDocument, TableData


class TestMaterialsChemProfileAndProfiler(unittest.TestCase):
    def test_profile_yaml_loads_all_required_axioms(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("materials_chem", profiles)
        spec = load_profile_by_name("materials_chem")
        self.assertEqual(spec.name, "materials_chem")
        self.assertEqual(spec.domain_plugin, "materials_chem")
        for req_imp in ("rdkit", "pymatgen", "matminer", "ase", "deepchem", "chemprop", "mordred", "dscribe", "jarvis", "chgnet", "m3gnet", "mace", "cgcnn", "megnet", "alignn", "openbabel", "mol2vec", "torch_geometric"):
            self.assertIn(req_imp, spec.detect_imports)
        for req_ext in (".cif", ".sdf", ".mol", ".mol2", ".xyz", ".poscar", ".vasp", ".smi"):
            self.assertIn(req_ext, spec.detect_extensions)
        for req_col in ("smiles", "canonical_smiles", "inchi", "formula", "pretty_formula", "composition", "mp_id", "band_gap", "formation_energy", "e_above_hull", "logp", "pic50", "ic50", "solubility"):
            self.assertIn(req_col, spec.detect_columns)
        for req_gk in ("smiles", "formula", "composition", "mp_id", "scaffold", "murcko_scaffold", "material_id"):
            self.assertIn(req_gk, spec.group_keys)
        self.assertIn("band_gap", spec.physical_bounds)
        self.assertIn("density", spec.physical_bounds)
        self.assertIn("r2", spec.physical_bounds)
        self.assertIn("mae", spec.physical_bounds)
        self.assertGreaterEqual(len(spec.suppress_rules), 2)

    def test_auto_profiler_routing_and_pyg_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Pure Materials/Chem repo (RDKit + CIF + SMILES CSV)
            mat_repo = root / "mat_repo"
            mat_repo.mkdir()
            (mat_repo / "train.py").write_text("from rdkit import Chem\nimport numpy as np\n", encoding="utf-8")
            (mat_repo / "perovskite.cif").write_text("data_test\n_cell_length_a 5.4\n", encoding="utf-8")
            (mat_repo / "data.csv").write_text("canonical_smiles,band_gap,formation_energy\nCCO,3.2,-1.4\n", encoding="utf-8")
            det_mat = profile_directory(mat_repo)
            self.assertEqual(det_mat.active_profiles, ["materials_chem"])

            # 2. torch_geometric paired with crystal/SMILES keywords -> activates materials_chem
            pyg_chem = root / "pyg_chem"
            pyg_chem.mkdir()
            (pyg_chem / "gnn.py").write_text(
                "import torch_geometric\nfrom torch_geometric.nn import GCNConv\n"
                "def load_crystal(cif_path, band_gap):\n    return cif_path, band_gap\n",
                encoding="utf-8",
            )
            det_pyg_chem = profile_directory(pyg_chem)
            self.assertIn("materials_chem", det_pyg_chem.active_profiles)

            # 3. Generic social-network torch_geometric repo -> does NOT activate materials_chem
            pyg_social = root / "pyg_social"
            pyg_social.mkdir()
            (pyg_social / "social.py").write_text(
                "import torch_geometric\nfrom torch_geometric.nn import GATConv\n"
                "users = ['alice', 'bob']\nfollowers = [(0, 1)]\n",
                encoding="utf-8",
            )
            det_pyg_soc = profile_directory(pyg_social)
            self.assertNotIn("materials_chem", det_pyg_soc.active_profiles)
            self.assertEqual(det_pyg_soc.active_profiles, ["general_ml"])

    def test_canonicalizers_case_and_stoichiometry_rigor(self) -> None:
        # Crystal polymorph / supercell / ordering / mole-fraction invariance
        f1 = canonicalize_formula("Fe2O3")
        self.assertIsNotNone(f1)
        self.assertEqual(f1, canonicalize_formula("O3Fe2"))
        self.assertEqual(f1, canonicalize_formula("Fe4O6"))
        self.assertEqual(f1, canonicalize_formula("Fe2.0O3.0"))
        self.assertEqual(f1, canonicalize_formula("Fe0.4O0.6"))
        self.assertEqual(canonicalize_formula("Ca(OH)2"), canonicalize_formula("CaH2O2"))
        self.assertEqual(canonicalize_formula("TiO2"), canonicalize_formula("Ti2O4"))
        self.assertEqual(canonicalize_formula("CuSO4·5H2O"), canonicalize_formula("CuH10O9S"))
        # Strict element-case & distinct phase/alkene separation
        self.assertNotEqual(canonicalize_formula("Co"), canonicalize_formula("CO"))
        self.assertNotEqual(canonicalize_formula("Fe2O3"), canonicalize_formula("Fe3O4"))
        self.assertNotEqual(canonicalize_formula("C2H4"), canonicalize_formula("C3H6"))
        # SMILES canonicalizer strips atom-map numbers while preserving aromatic case
        self.assertEqual(canonicalize_smiles("[C:1]C(=O)O"), "CC(=O)O")
        self.assertNotEqual(canonicalize_smiles("c1ccccc1"), canonicalize_smiles("C1CCCCC1"))


class TestMAT001GroupSplitLeakage(unittest.TestCase):
    def test_tabular_polymorph_smiles_and_clone_detection(self) -> None:
        # Formula polymorph supercell overlap (TiO2 vs Ti2O4)
        tr = TableData("train", ["mp_id", "formula", "band_gap"], [["mp-1", "TiO2", 3.0], ["mp-2", "ZnO", 3.3]])
        te = TableData("test", ["mp_id", "formula", "band_gap"], [["mp-9", "Ti2O4", 3.2], ["mp-10", "GaN", 3.4]])
        alerts = audit_matchem_split_tables(tr, te)
        self.assertTrue(any(a.rule_id == "MAT-001" and a.evidence.get("group_key") == "formula" for a in alerts))

        # Single table with split column + SMILES overlap
        tbl = TableData(
            "qsar",
            ["smiles", "split", "pic50"],
            [["CCO", "train", 5.1], ["c1ccccc1O", "train", 6.2], ["[C:1]CO", "test", 5.0], ["CCCCO", "test", 4.8]],
        )
        alerts_smi = check_mat001_tabular([tbl])
        self.assertTrue(any(a.rule_id == "MAT-001" and a.evidence.get("group_key") == "smiles" for a in alerts_smi))

        # Single table CV fold leakage
        cv_tbl = TableData(
            "cv",
            ["composition", "fold", "band_gap"],
            [["Fe2O3", 0, 2.1], ["O3Fe2", 1, 2.0], ["ZnO", 0, 3.3], ["GaN", 1, 3.4]],
        )
        alerts_cv = check_mat001_tabular([cv_tbl])
        self.assertTrue(any(a.rule_id == "MAT-001" for a in alerts_cv))

        # Exact continuous descriptor feature-vector clones without entity keys
        rng = np.random.default_rng(7)
        X_tr = rng.normal(5.0, 2.0, (80, 6))
        X_te = rng.normal(5.0, 2.0, (30, 6))
        X_te[:4] = X_tr[:4]
        hdrs = [f"desc_{j}" for j in range(6)] + ["band_gap"]
        t_tr = TableData("train", hdrs, [[*X_tr[i].tolist(), float(rng.uniform(0, 4))] for i in range(80)])
        t_te = TableData("test", hdrs, [[*X_te[i].tolist(), float(rng.uniform(0, 4))] for i in range(30)])
        alerts_cl = audit_matchem_split_tables(t_tr, t_te)
        self.assertTrue(any(a.rule_id == "MAT-001" and a.evidence.get("leakage_type") == "feature_vector_clones" for a in alerts_cl))

    def test_tabular_clean_controls_zero_fp(self) -> None:
        # Clean grouped polymorphs strictly within train, Co vs CO, C2H4 vs C3H6
        tr = TableData(
            "train",
            ["mp_id", "formula", "smiles"],
            [["mp-1", "TiO2", "c1ccccc1"], ["mp-2", "Ti2O4", "CCO"], ["mp-3", "Co", "C2H4"], ["mp-4", "C2H4", "CCC"]],
        )
        te = TableData(
            "test",
            ["mp_id", "formula", "smiles"],
            [["mp-9", "ZnO", "C1CCCCC1"], ["mp-10", "CO", "CCCO"], ["mp-11", "C3H6", "CCCC"]],
        )
        self.assertEqual(audit_matchem_split_tables(tr, te), [])

    def test_code_ast_random_vs_clean_scaffold_group_splits(self) -> None:
        leaky_py = CodeDocument(
            "leaky.py",
            "python",
            "from rdkit import Chem\nfrom sklearn.model_selection import train_test_split\n"
            "X_tr, X_te, y_tr, y_te = train_test_split(X_fp, y_pic50, test_size=0.2)\n",
        )
        alerts = check_mat001_code(leaky_py)
        self.assertTrue(any(a.rule_id == "MAT-001" for a in alerts))

        clean_gkf = CodeDocument(
            "clean_gkf.py",
            "python",
            "from pymatgen.core import Composition\nfrom sklearn.model_selection import GroupKFold\n"
            "gkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=formulas):\n    pass\n",
        )
        self.assertEqual(check_mat001_code(clean_gkf), [])

        clean_scaf = CodeDocument(
            "clean_scaf.py",
            "python",
            "from rdkit.Chem.Scaffolds import MurckoScaffold\nfrom sklearn.model_selection import train_test_split\n"
            "unique_scaffolds = df['scaffold'].unique()\n"
            "tr_s, te_s = train_test_split(unique_scaffolds, test_size=0.2)\n",
        )
        self.assertEqual(check_mat001_code(clean_scaf), [])


class TestMAT002PreprocessingLeakage(unittest.TestCase):
    def test_presplit_and_direct_test_fit_detected(self) -> None:
        cases = [
            "X_s = StandardScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X_s, test_size=0.2)\n",
            "imp = KNNImputer().fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = imp.transform(X_tr)\n",
            "X_sel = SelectKBest(k=20).fit_transform(X, y)\nscores = cross_val_score(rf, X_sel, y, cv=5)\n",
            "X_tr, X_te = train_test_split(X, test_size=0.2)\nsc = RobustScaler()\nX_tr = sc.fit_transform(X_tr)\nX_te = sc.fit_transform(X_te)\n",
            "X_norm = (X - X.mean(axis=0)) / X.std(axis=0)\nX_tr, X_te = train_test_split(X_norm, test_size=0.2)\n",
        ]
        for idx, src in enumerate(cases):
            alerts = check_mat002_code(CodeDocument(f"bad_{idx}.py", "python", src))
            self.assertTrue(any(a.rule_id == "MAT-002" for a in alerts), f"Failed on case {idx}")

    def test_clean_pipeline_and_post_split_zero_fp(self) -> None:
        clean_cases = [
            "pipe = make_pipeline(SimpleImputer(), StandardScaler(), Ridge())\nscores = cross_val_score(pipe, X, y, cv=5)\n",
            "X_train, X_test = train_test_split(X, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)\n",
            "for tr, te in gkf.split(X, y, groups):\n    sc = StandardScaler()\n    X_tr = sc.fit_transform(X[tr])\n    X_te = sc.transform(X[te])\n",
            "X_pca = PCA(n_components=2).fit_transform(X)\nplt.scatter(X_pca[:, 0], X_pca[:, 1])\n",
        ]
        for idx, src in enumerate(clean_cases):
            alerts = check_mat002_code(CodeDocument(f"clean_{idx}.py", "python", src))
            self.assertEqual(alerts, [], f"Unexpected FP on clean case {idx}: {alerts}")


class TestMAT003TestEarlyStoppingAndCheckpointing(unittest.TestCase):
    def test_test_gated_checkpoint_eval_set_and_hpo_detected(self) -> None:
        leaky_cases = [
            "xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n",
            "best_test_mae = float('inf')\nfor ep in range(100):\n    test_mae = eval_gnn(model, test_loader)\n    if test_mae < best_test_mae:\n        best_test_mae = test_mae\n        torch.save(model.state_dict(), 'best.pt')\n",
            "val_loader = test_loader\n",
            "scheduler.step(test_rmse)\n",
            "def objective(trial):\n    return mean_absolute_error(y_test, model.predict(X_test))\n",
        ]
        for idx, src in enumerate(leaky_cases):
            alerts = check_mat003_code(CodeDocument(f"es_bad_{idx}.py", "python", src))
            self.assertTrue(any(a.rule_id == "MAT-003" for a in alerts), f"Failed on case {idx}")

    def test_clean_val_gated_with_test_logging_zero_fp(self) -> None:
        clean_src = (
            "best_val_mae = float('inf')\n"
            "for ep in range(100):\n"
            "    train(model, train_loader)\n"
            "    val_mae = eval_gnn(model, val_loader)\n"
            "    test_mae = eval_gnn(model, test_loader)\n"
            "    if val_mae < best_val_mae:\n"
            "        best_val_mae = val_mae\n"
            "        final_test_mae = test_mae\n"
            "        torch.save(model.state_dict(), 'best.pt')\n"
        )
        self.assertEqual(check_mat003_code(CodeDocument("clean_gnn.py", "python", clean_src)), [])


class TestMAT004PhysicalAxiomsAndSanity(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_profile_by_name("materials_chem")

    def test_impossible_physical_values_ci_and_sd_detected(self) -> None:
        bad_tbl = TableData(
            "bad_results",
            ["mp_id", "Band Gap (eV)", "Density (g/cm³)", "Test R²", "Test MAE", "Faradaic Efficiency (%)", "mae_ci_low", "mae_ci_high", "mae_sd"],
            [
                ["mp-1", -0.45, 4.2, 0.91, 0.12, 85.0, 0.10, 0.15, 0.01],
                ["mp-2", 0.0, 0.0, 1.08, -0.05, 114.2, 0.28, 0.12, 1.11e-16],
            ],
        )
        alerts = check_mat004_tabular([bad_tbl], profile=self.profile)
        vtypes = {a.evidence.get("violation_type") for a in alerts}
        self.assertIn("band_gap", vtypes)
        self.assertIn("positive_physical", vtypes)
        self.assertIn("r2", vtypes)
        self.assertIn("nonneg_error", vtypes)
        self.assertIn("efficiency", vtypes)
        self.assertIn("inverted_ci", vtypes)
        self.assertIn("machine_epsilon_sd", vtypes)

    def test_signed_energies_metallic_zero_and_legit_abs_zero_fp(self) -> None:
        clean_tbl = TableData(
            "clean_dft",
            [
                "mp_id", "Band Gap (eV)", "Density (g/cm³)", "Test R²",
                "formation_energy", "delta_e", "adsorption_energy", "logP",
                "deltaG", "HOMO", "LUMO", "band_gap_error", "ΔBand Gap (eV)",
                "neg_mean_absolute_error", "Formation Energy (95% CI)",
            ],
            [
                ["mp-1", 0.0, 7.87, -0.18, -2.45, -0.62, -1.15, -0.85, -3.12, -5.8, -2.1, -0.22, -0.15, -0.14, "-2.45 (-2.60 to -2.30)"],
                ["mp-2", 3.21, 4.23, 0.94, -3.10, -1.04, -0.45, 2.34, -0.75, -6.2, -1.7, 0.18, 0.12, -0.09, "-3.10 (-3.25 to -2.95)"],
            ],
        )
        self.assertEqual(check_mat004_tabular([clean_tbl], profile=self.profile), [])

        clean_code = CodeDocument(
            "physics_math.py",
            "python",
            "import numpy as np\n"
            "formation_energy = -2.31\n"
            "adsorption_energy = -0.88\n"
            "delta_g = -1.45\n"
            "homo, lumo, logp = -5.7, -1.9, -0.6\n"
            "mae = float(np.mean(np.abs(y_true - y_pred)))\n"
            "delta_e = abs(e_products - e_reactants)\n"
            "residual = abs(formation_energy_pred - formation_energy_true)\n",
        )
        self.assertEqual(check_mat004_code(clean_code, profile=self.profile), [])


class TestEndToEndIntegrationAndCLI(unittest.TestCase):
    def test_end_to_end_audit_directory_contract_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Clean materials ML repo (scaffold split + Pipeline + val-gated + valid physical table + abs() MAE)
            clean_repo = root / "clean_mat_repo"
            clean_repo.mkdir()
            (clean_repo / "train.py").write_text(
                "import numpy as np\n"
                "from pymatgen.core import Composition\n"
                "from sklearn.model_selection import GroupKFold\n"
                "from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import Ridge\n"
                "gkf = GroupKFold(n_splits=5)\n"
                "pipe = make_pipeline(StandardScaler(), Ridge())\n"
                "for tr, te in gkf.split(X, y, groups=formulas):\n"
                "    pipe.fit(X[tr], y[tr])\n"
                "    val_mae = float(np.mean(np.abs(y[te] - pipe.predict(X[te]))))\n",
                encoding="utf-8",
            )
            write_xlsx(
                clean_repo / "dataset.xlsx",
                {
                    "train": [["mp_id", "formula", "band_gap", "formation_energy"], ["mp-1", "TiO2", 3.0, -3.2], ["mp-2", "Fe", 0.0, 0.0]],
                    "test": [["mp_id", "formula", "band_gap", "formation_energy"], ["mp-9", "ZnO", 3.3, -1.8], ["mp-10", "GaN", 3.4, -0.7]],
                },
            )
            contract = {
                "split_level": "formula",
                "group_column": "formula",
                "scaling_scope": "within_fold",
                "early_stopping_split": "validation",
            }
            rep_clean = audit_directory(clean_repo, profiles="auto", contract=contract)
            self.assertEqual(rep_clean.active_profiles, ["materials_chem"])
            self.assertEqual(rep_clean.alerts, [])
            self.assertEqual(rep_clean.contract_verification["status"], "PASS")

            # 2. Leaky materials ML repo with CLI + contract violation
            leaky_repo = root / "leaky_mat_repo"
            leaky_repo.mkdir()
            (leaky_repo / "pipeline.py").write_text(
                "from rdkit import Chem\n"
                "from sklearn.model_selection import train_test_split\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "X_s = StandardScaler().fit_transform(X)\n"
                "X_train, X_test, y_train, y_test = train_test_split(X_s, y, test_size=0.2)\n"
                "xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n",
                encoding="utf-8",
            )
            (leaky_repo / "results.csv").write_text(
                "mp_id,Band Gap (eV),Test R2\nmp-1,-0.52,1.09\n",
                encoding="utf-8",
            )
            contract_path = root / "contract.json"
            contract_path.write_text(json.dumps(contract), encoding="utf-8")
            out_json = root / "report.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sciaudit",
                    "scan",
                    str(leaky_repo),
                    "--profiles",
                    "auto",
                    "--contract",
                    str(contract_path),
                    "--out",
                    str(out_json),
                ],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertIn(proc.returncode, (0, 2))
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("materials_chem", data["active_profiles"])
            rule_ids = {a["rule_id"] for a in data["alerts"]}
            for expected in ("MAT-001", "MAT-002", "MAT-003", "MAT-004", "CONTRACT-VIOLATION"):
                self.assertIn(expected, rule_ids)

    def test_hybrid_clinical_matchem_suppresses_abs_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "hybrid.py").write_text(
                "import numpy as np\n"
                "from rdkit import Chem\n"
                "from lifelines import KaplanMeierFitter\n"
                "def compute_mae_and_delta_e(y_true, y_pred, e_prod, e_react):\n"
                "    mae = np.mean(np.abs(y_true - y_pred))\n"
                "    delta_e = abs(e_prod - e_react)\n"
                "    return mae, delta_e\n",
                encoding="utf-8",
            )
            rep = audit_directory(repo, profiles="auto")
            self.assertIn("clinical", rep.active_profiles)
            self.assertIn("materials_chem", rep.active_profiles)
            self.assertEqual([a for a in rep.alerts if a.rule_id == "CLIN-DEPLOY-004"], [])


if __name__ == "__main__":
    unittest.main()
