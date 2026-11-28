"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `materials_chem`.

Generates 400 realistic Materials Science & Cheminformatics ML audit cases
(100 per rule `MAT-001`..`MAT-004`: 50 realistic tricky clean negative controls +
50 mild/moderate/severe injected faults) with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/matchem_benchmark_results.json
  - benchmarks/matchem_benchmark_summary.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sciaudit.domains.materials_chem import (  # noqa: E402
    audit_matchem_split_tables,
    check_mat001_code,
    check_mat001_tabular,
    check_mat002_code,
    check_mat003_code,
    check_mat004_code,
    check_mat004_tabular,
)
from sciaudit.profiles.loader import load_profile_by_name  # noqa: E402
from sciaudit.types import CodeDocument, ProfileSpec, TableData  # noqa: E402

SEED = 2026

_BASE_SMILES_POOL: tuple[str, ...] = (
    "CCO", "CCCO", "CCCCO", "CC(=O)O", "CCC(=O)O", "c1ccccc1", "c1ccccc1O",
    "c1ccccc1N", "c1ccccc1C", "c1ccc(cc1)O", "c1ccc(cc1)Cl", "c1ccc(cc1)F",
    "c1ccc(cc1)Br", "c1ccc(cc1)N", "c1ccc(cc1)C(=O)O", "CC(=O)Nc1ccc(O)cc1",
    "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCN(CC)CC",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "COc1ccc2cc(ccc2c1)C(C)C(=O)O",
    "c1ccncc1", "c1ccoc1", "c1ccsc1", "C1CCCCC1", "C1CCCC1", "CC(C)O",
    "CC(C)(C)O", "CCOC(=O)C", "CC(=O)C", "CCC(=O)CC", "CC#N", "CCC#N",
    "c1ccc2ccccc2c1", "c1ccc2c(c1)ccc3ccccc23", "Nc1ncnc2c1ncn2",
    "O=C(O)c1ccncc1", "FC(F)(F)c1ccccc1", "CS(=O)(=O)c1ccccc1",
    "COc1ccccc1", "CCOc1ccccc1", "Cc1ccc(C)cc1", "Cc1cccc(C)c1",
    "Clc1ccc(Cl)cc1", "Brc1ccc(Br)cc1", "Nc1ccc(N)cc1", "Oc1ccc(O)cc1",
    "O=Cc1ccccc1", "CC(=O)c1ccccc1", "CCOC(=O)c1ccccc1",
)

_ELEMENTS_INORG: tuple[str, ...] = (
    "Li", "Na", "K", "Mg", "Ca", "Sr", "Ba", "Ti", "Zr", "Hf", "V", "Nb",
    "Ta", "Cr", "Mo", "W", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Al", "Ga",
    "In", "Si", "Ge", "Sn", "Pb", "La", "Ce", "Y", "Sc", "Bi",
)
_ANIONS_INORG: tuple[str, ...] = ("O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "P")


def _make_smiles_list(rng: np.random.Generator, n: int, prefix: str = "") -> list[str]:
    out: list[str] = []
    for idx in range(n):
        base = _BASE_SMILES_POOL[idx % len(_BASE_SMILES_POOL)]
        chain = "C" * (1 + (idx // len(_BASE_SMILES_POOL)))
        if prefix:
            out.append(f"{prefix}{chain}{base}")
        else:
            out.append(f"{chain}{base}")
    rng.shuffle(out)
    return out


def _make_inorganic_formulas(rng: np.random.Generator, n: int, offset: int = 0) -> list[str]:
    formulas: list[str] = []
    seen: set[str] = set()
    idx = offset
    while len(formulas) < n:
        c1 = _ELEMENTS_INORG[idx % len(_ELEMENTS_INORG)]
        c2 = _ELEMENTS_INORG[(idx * 7 + 3) % len(_ELEMENTS_INORG)]
        an = _ANIONS_INORG[(idx // len(_ELEMENTS_INORG)) % len(_ANIONS_INORG)]
        s1 = 1 + (idx % 3)
        s2 = 1 + ((idx // 3) % 4)
        s3 = 2 + ((idx // 7) % 5)
        if c1 == c2:
            f = f"{c1}{s1}{an}{s3}"
        else:
            f = f"{c1}{s1}{c2}{s2}{an}{s3}"
        idx += 1
        if f not in seen:
            seen.add(f)
            formulas.append(f)
    rng.shuffle(formulas)
    return formulas


def _make_descriptors(rng: np.random.Generator, n: int, d: int = 8) -> np.ndarray:
    scales = [
        (320.0, 85.0),
        (2.4, 1.3),
        (68.0, 24.0),
        (5.2, 2.1),
        (1.8, 0.9),
        (14.5, 4.2),
        (0.45, 0.18),
        (4.8, 1.6),
    ]
    cols = [rng.normal(scales[j % len(scales)][0], scales[j % len(scales)][1], size=n) for j in range(d)]
    return np.column_stack(cols)


# =============================================================================
# RULE 1: MAT-001 (Scaffold / Formula / Polymorph Group-Split Leakage)
# =============================================================================
def run_mat001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        mat_alerts = [a for a in alerts if a.rule_id == "MAT-001"]
        records.append(
            {
                "module": "MAT-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(mat_alerts) > 0,
                "n_alerts": len(mat_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 10 disjoint SMILES train/test splits (including aromatic vs aliphatic case contrast)
    for i in range(10):
        n_tr = int(rng.integers(60, 140))
        n_te = int(rng.integers(25, 50))
        tr_smi = _make_smiles_list(rng, n_tr, prefix="C")
        te_smi = _make_smiles_list(rng, n_te, prefix="O")
        if i == 0:
            tr_smi[0] = "c1ccccc1"
            te_smi[0] = "C1CCCCC1"
        X_tr = _make_descriptors(rng, n_tr, d=6)
        X_te = _make_descriptors(rng, n_te, d=6)
        hdrs = ["canonical_smiles"] + [f"desc_{j}" for j in range(6)] + ["pic50"]
        t_tr = TableData("train", hdrs, [[tr_smi[r], *X_tr[r].tolist(), float(rng.uniform(4, 9))] for r in range(n_tr)])
        t_te = TableData("test", hdrs, [[te_smi[r], *X_te[r].tolist(), float(rng.uniform(4, 9))] for r in range(n_te)])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_clean_smiles_{i:02d}", False, "clean", "disjoint_smiles_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 disjoint crystal formulas (including polymorphs strictly inside train, Co vs CO, C2H4 vs C3H6)
    for i in range(10):
        n_tr = int(rng.integers(50, 110))
        n_te = int(rng.integers(20, 45))
        tr_f = _make_inorganic_formulas(rng, n_tr, offset=i * 300)
        te_f = _make_inorganic_formulas(rng, n_te, offset=i * 300 + 5000)
        # Keep genuine polymorph duplicates strictly INSIDE train (proper grouped split!)
        tr_f.append(tr_f[0])
        tr_f.append(tr_f[1])
        if i == 1:
            tr_f[0] = "Co"
            te_f[0] = "CO"
        elif i == 2:
            tr_f[0] = "C2H4"
            te_f[0] = "C3H6"
        hdrs = ["mp_id", "pretty_formula", "band_gap", "density"]
        t_tr = TableData("train", hdrs, [[f"mp-tr-{r}", f, float(rng.uniform(0, 5)), float(rng.uniform(2, 9))] for r, f in enumerate(tr_f)])
        t_te = TableData("test", hdrs, [[f"mp-te-{r}", f, float(rng.uniform(0, 5)), float(rng.uniform(2, 9))] for r, f in enumerate(te_f)])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_clean_formula_{i:02d}", False, "clean", "disjoint_formula_polymorph_grouped", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 clean single-table split-column & GroupKFold fold-column tables
    for i in range(8):
        if i < 4:
            tr_f = _make_inorganic_formulas(rng, 45, offset=i * 200)
            te_f = _make_inorganic_formulas(rng, 20, offset=i * 200 + 8000)
            rows = [[f, "train", float(rng.uniform(0, 4))] for f in tr_f] + [[f, "test", float(rng.uniform(0, 4))] for f in te_f]
            tbl = TableData("materials_dataset", ["formula", "split", "band_gap"], rows)
        else:
            # 5-fold GroupKFold: each formula belongs strictly to ONE fold (even with multiple polymorphs per fold!)
            rows = []
            for fold in range(5):
                f_list = _make_inorganic_formulas(rng, 12, offset=i * 1000 + fold * 100)
                for f in f_list:
                    rows.append([f, fold, float(rng.uniform(0, 5))])
                    rows.append([f, fold, float(rng.uniform(0, 5))])
            tbl = TableData("cv_table", ["composition", "fold", "band_gap"], rows)
        t0 = time.perf_counter()
        alerts = check_mat001_tabular([tbl])
        _rec(f"MAT001_clean_singletbl_{i:02d}", False, "clean", "clean_single_table_split_or_fold", alerts, (time.perf_counter() - t0) * 1000.0)

    # 7 binary fingerprint / low-cardinality feature matrices (natural collisions, no entity leak)
    for i in range(7):
        n_tr, n_te = 120, 45
        X_tr = rng.binomial(1, 0.35, size=(n_tr, 8)).astype(float)
        X_te = rng.binomial(1, 0.35, size=(n_te, 8)).astype(float)
        hdrs = [f"fp_bit_{j}" for j in range(8)] + ["target"]
        t_tr = TableData("train", hdrs, [[*X_tr[r].tolist(), float(rng.binomial(1, 0.4))] for r in range(n_tr)])
        t_te = TableData("test", hdrs, [[*X_te[r].tolist(), float(rng.binomial(1, 0.4))] for r in range(n_te)])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_clean_binfp_{i:02d}", False, "clean", "low_cardinality_binary_fp", alerts, (time.perf_counter() - t0) * 1000.0)

    # 15 clean Python chem/mat scripts with scaffold/group/temporal splitting
    clean_mat001_codes = [
        ("group_kfold_pymatgen", "from pymatgen.core import Composition\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=formulas):\n    pass\n"),
        ("group_shuffle_rdkit", "from rdkit import Chem\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=1, test_size=0.2)\ntr, te = next(gss.split(X, y, groups=scaffolds))\n"),
        ("stratified_group_kf", "from rdkit.Chem.Scaffolds import MurckoScaffold\nfrom sklearn.model_selection import StratifiedGroupKFold\ncv = StratifiedGroupKFold(n_splits=5)\nfor tr, te in cv.split(X, y, groups=scaffolds):\n    pass\n"),
        ("deepchem_scaffold", "import deepchem as dc\nsplitter = dc.splits.ScaffoldSplitter()\ntrain_ds, val_ds, test_ds = splitter.train_valid_test_split(dataset)\n"),
        ("murcko_custom_split", "from rdkit.Chem.Scaffolds import MurckoScaffold\ndef scaffold_split(smiles_list):\n    scaffs = [MurckoScaffold.MurckoScaffoldSmiles(s) for s in smiles_list]\n    return scaffs\n"),
        ("leave_one_group_out", "import matminer\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(X, y, groups=chemsys):\n    pass\n"),
        ("unique_scaffold_tts", "from rdkit import Chem\nfrom sklearn.model_selection import train_test_split\nunique_scaffolds = df['murcko_scaffold'].unique()\ntr_s, te_s = train_test_split(unique_scaffolds, test_size=0.2, random_state=42)\ntrain_df = df[df['murcko_scaffold'].isin(tr_s)]\n"),
        ("unique_formula_tts", "from pymatgen.core import Structure\nfrom sklearn.model_selection import train_test_split\nunique_formulas = df['reduced_formula'].unique()\ntr_f, te_f = train_test_split(unique_formulas, test_size=0.2)\n"),
        ("temporal_shuffle_false", "from rdkit import Chem\nfrom sklearn.model_selection import train_test_split\ndf = df.sort_values('year')\ntrain_df, test_df = train_test_split(df, test_size=0.2, shuffle=False)\n"),
        ("time_series_split", "import matminer\nfrom sklearn.model_selection import TimeSeriesSplit\ntscv = TimeSeriesSplit(n_splits=5)\nfor tr, te in tscv.split(X):\n    pass\n"),
        ("cv_with_groups_kw", "from rdkit import Chem\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nscores = cross_val_score(model, X, y, cv=GroupKFold(5), groups=scaffolds)\n"),
        ("butina_splitter", "import deepchem as dc\nsplitter = dc.splits.ButinaSplitter()\ntrain_ds, test_ds = splitter.train_test_split(dataset)\n"),
        ("presplit_files_no_tts", "import pandas as pd\nfrom rdkit import Chem\ntrain_df = pd.read_csv('scaffold_train.csv')\ntest_df = pd.read_csv('scaffold_test.csv')\nmodel.fit(train_df[feats], train_df['pic50'])\n"),
        ("dead_code_random_split", "from rdkit import Chem\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_tr, X_te = train_test_split(X, test_size=0.2)\n"),
        ("non_chem_generic_formula", "import statsmodels.api as sm\nfrom sklearn.model_selection import train_test_split\nformula = 'y ~ x1 + x2'\nX_tr, X_te = train_test_split(X, test_size=0.2)\n"),
    ]
    for i, (st, src) in enumerate(clean_mat001_codes):
        doc = CodeDocument(path=f"clean_mat001_{i:02d}.py", language="python", source=src)
        t0 = time.perf_counter()
        alerts = check_mat001_code(doc)
        _rec(f"MAT001_clean_code_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 12 SMILES / InChI / mp_id overlaps (4 mild, 4 moderate, 4 severe)
    smi_specs = [("mild", 0.03)] * 4 + [("moderate", 0.22)] * 4 + [("severe", 0.65)] * 4
    for i, (inten, frac) in enumerate(smi_specs):
        n_tr, n_te = 100, 40
        tr_smi = _make_smiles_list(rng, n_tr, prefix="C")
        te_smi = _make_smiles_list(rng, n_te, prefix="O")
        k = max(1, int(round(n_te * frac)))
        for j in range(k):
            # Include atom-mapping perturbation on every 3rd case
            te_smi[j] = tr_smi[j].replace("C", "[C:1]", 1) if (i % 3 == 0 and "C" in tr_smi[j]) else tr_smi[j]
        hdrs = ["smiles", "logp", "solubility"]
        t_tr = TableData("train", hdrs, [[s, float(rng.normal(2, 1)), float(rng.normal(-3, 1))] for s in tr_smi])
        t_te = TableData("test", hdrs, [[s, float(rng.normal(2, 1)), float(rng.normal(-3, 1))] for s in te_smi])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_fault_smi_{i:02d}", True, inten, "smiles_overlap", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 crystal formula / polymorph / supercell overlaps (4 mild, 4 moderate, 4 severe)
    poly_pairs = [
        ("TiO2", "Ti2O4"),
        ("Fe2O3", "O3Fe2"),
        ("Fe2O3", "Fe0.4O0.6"),
        ("Ca(OH)2", "CaH2O2"),
        ("Al2O3", "Al4O6"),
        ("BaTiO3", "O3TiBa"),
    ]
    form_specs = [("mild", 1)] * 4 + [("moderate", 6)] * 4 + [("severe", 18)] * 4
    for i, (inten, k_ov) in enumerate(form_specs):
        tr_f = _make_inorganic_formulas(rng, 80, offset=i * 400 + 20000)
        te_f = _make_inorganic_formulas(rng, 35, offset=i * 400 + 30000)
        p_tr, p_te = poly_pairs[i % len(poly_pairs)]
        tr_f[0] = p_tr
        te_f[0] = p_te
        for j in range(1, min(k_ov, len(te_f))):
            te_f[j] = tr_f[j]
        hdrs = ["material_id", "formula", "band_gap"]
        t_tr = TableData("train", hdrs, [[f"mp-a-{r}", f, float(rng.uniform(0, 4))] for r, f in enumerate(tr_f)])
        t_te = TableData("test", hdrs, [[f"mp-b-{r}", f, float(rng.uniform(0, 4))] for r, f in enumerate(te_f)])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_fault_poly_{i:02d}", True, inten, "formula_polymorph_supercell_overlap", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 single-table split/fold leakage (3 mild, 3 moderate, 2 severe)
    st_specs = [("mild", 1)] * 3 + [("moderate", 5)] * 3 + [("severe", 14)] * 2
    for i, (inten, k_ov) in enumerate(st_specs):
        if i % 2 == 0:
            tr_ids = [f"mp-{1000 + r}" for r in range(60)]
            te_ids = [f"mp-{5000 + r}" for r in range(25)]
            for j in range(k_ov):
                te_ids[j] = tr_ids[j]
            rows = [[mid, "train", float(rng.uniform(0, 3))] for mid in tr_ids] + [[mid, "test", float(rng.uniform(0, 3))] for mid in te_ids]
            tbl = TableData("matbench_split", ["mp_id", "split", "band_gap"], rows)
        else:
            rows = []
            shared = _make_inorganic_formulas(rng, k_ov, offset=i * 900 + 50000)
            for f in shared:
                rows.append([f, 0, float(rng.uniform(0, 3))])
                rows.append([f, 2, float(rng.uniform(0, 3))])
            for fold in range(5):
                for f in _make_inorganic_formulas(rng, 10, offset=i * 900 + 60000 + fold * 50):
                    rows.append([f, fold, float(rng.uniform(0, 3))])
            tbl = TableData("cv_leaked", ["composition", "fold", "band_gap"], rows)
        t0 = time.perf_counter()
        alerts = check_mat001_tabular([tbl])
        _rec(f"MAT001_fault_single_{i:02d}", True, inten, "single_table_split_or_fold_leak", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 exact continuous descriptor clones without entity keys (2 mild, 2 moderate, 2 severe)
    cl_specs = [("mild", 4), ("mild", 5), ("moderate", 12), ("moderate", 16), ("severe", 25), ("severe", 35)]
    for i, (inten, k_cl) in enumerate(cl_specs):
        X_tr = _make_descriptors(rng, 120, d=8)
        X_te = _make_descriptors(rng, 50, d=8)
        X_te[:k_cl] = X_tr[:k_cl] + rng.uniform(-1e-11, 1e-11, size=(k_cl, 8))
        hdrs = [f"magpie_feat_{j}" for j in range(8)] + ["band_gap"]
        t_tr = TableData("train", hdrs, [[*X_tr[r].tolist(), float(rng.uniform(0, 4))] for r in range(120)])
        t_te = TableData("test", hdrs, [[*X_te[r].tolist(), float(rng.uniform(0, 4))] for r in range(50)])
        t0 = time.perf_counter()
        alerts = audit_matchem_split_tables(t_tr, t_te)
        _rec(f"MAT001_fault_clone_{i:02d}", True, inten, "descriptor_feature_clones", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 AST random-split chem/materials scripts (4 mild, 4 moderate, 4 severe)
    fault_mat001_codes = [
        ("mild", "unused_gkf_import", "from rdkit import Chem\nfrom sklearn.model_selection import GroupKFold, train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(X_morgan, y_pic50, test_size=0.2)\n"),
        ("mild", "cv_int_no_groups", "from pymatgen.core import Composition\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(rf, X_magpie, y_band_gap, cv=5)\n"),
        ("mild", "stratified_smiles_tts", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\nsmiles = df['canonical_smiles']\nX_tr, X_te = train_test_split(X, stratify=y, test_size=0.2)\n"),
        ("mild", "shuffle_split_cif", "from ase.io import read\nfrom sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(structures):\n    pass\n"),
        ("moderate", "rdkit_tts", "from rdkit.Chem import AllChem\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(fps, y, test_size=0.2, random_state=42)\n"),
        ("moderate", "pymatgen_kfold", "from pymatgen.core import Structure\nfrom sklearn.model_selection import KFold\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(X):\n    pass\n"),
        ("moderate", "matminer_tts", "from matminer.featurizers.composition import ElementProperty\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(X, y_formation_energy, test_size=0.2)\n"),
        ("moderate", "chemprop_smiles_kf", "import pandas as pd\nfrom sklearn.model_selection import StratifiedKFold\ndf = pd.read_csv('molecules.csv')\nsmiles = df['smiles']\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X, y):\n    pass\n"),
        ("severe", "deepchem_random_splitter", "import deepchem as dc\nsplitter = dc.splits.RandomSplitter()\ntrain_ds, test_ds = splitter.train_test_split(dataset)\n"),
        ("severe", "torch_random_split_pyg", "import torch\nfrom torch.utils.data import random_split\nfrom torch_geometric.datasets import QM9\nds = QM9(root='data')\ntrain_ds, test_ds = random_split(ds, [10000, 2000])\n"),
        ("severe", "repeated_kfold_polymorph", "from pymatgen.core import Composition\nfrom sklearn.model_selection import RepeatedKFold\nrkf = RepeatedKFold(n_splits=10, n_repeats=5)\nfor tr, te in rkf.split(X_composition, y_bandgap):\n    pass\n"),
        ("severe", "mordred_tts_kfold", "from mordred import Calculator\nfrom sklearn.model_selection import train_test_split, KFold\nX_tr, X_te = train_test_split(X_desc, test_size=0.2)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_mat001_codes):
        doc = CodeDocument(path=f"fault_mat001_{i:02d}.py", language="python", source=src)
        t0 = time.perf_counter()
        alerts = check_mat001_code(doc)
        _rec(f"MAT001_fault_code_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 2: MAT-002 (Pre-Split Descriptor Scaling / Imputation / Feature Selection)
# =============================================================================
def run_mat002_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    _ = rng

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str) -> None:
        doc = CodeDocument(path=f"{case_id}.py", language="python", source=src)
        t0 = time.perf_counter()
        alerts = check_mat002_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        mat_alerts = [a for a in alerts if a.rule_id == "MAT-002"]
        records.append(
            {
                "module": "MAT-002",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(mat_alerts) > 0,
                "n_alerts": len(mat_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    preps = ["StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "SimpleImputer", "KNNImputer", "PCA", "SelectKBest", "VarianceThreshold", "PowerTransformer", "QuantileTransformer", "IterativeImputer"]
    # 12 Pipeline / make_pipeline / ColumnTransformer wrapped
    for i, prep in enumerate(preps):
        if i % 3 == 0:
            src = f"from sklearn.pipeline import Pipeline\npipe = Pipeline([('prep', {prep}()), ('reg', Ridge())])\nscores = cross_val_score(pipe, X_desc, y, cv=gkf, groups=formulas)\n"
        elif i % 3 == 1:
            src = f"from sklearn.pipeline import make_pipeline\npipe = make_pipeline({prep}(), RandomForestRegressor())\npipe.fit(X_train, y_train)\npreds = pipe.predict(X_test)\n"
        else:
            src = f"from sklearn.compose import ColumnTransformer\nct = ColumnTransformer([('num', {prep}(), desc_cols)])\npipe = Pipeline([('ct', ct), ('svr', SVR())])\nscores = cross_validate(pipe, df, y, cv=5)\n"
        _eval(f"MAT002_clean_pipe_{i:02d}", False, "clean", f"pipeline_{prep}", src)

    # 12 Post-split fit on X_train, transform on X_test / X_val
    for i, prep in enumerate(preps):
        if i % 2 == 0:
            src = f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nprep = {prep}()\nX_train = prep.fit_transform(X_train)\nX_test = prep.transform(X_test)\n"
        else:
            src = f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nprep = {prep}()\nprep.fit(X_train)\nX_train_s = prep.transform(X_train)\nX_test_s = prep.transform(X_test)\n"
        _eval(f"MAT002_clean_postsplit_{i:02d}", False, "clean", f"post_split_{prep}", src)

    # 10 Inside-CV-fold fit on X[train_idx], transform on X[test_idx]
    for i in range(10):
        prep = preps[i % len(preps)]
        if i % 2 == 0:
            src = f"for train_idx, test_idx in gkf.split(X, y, groups):\n    p = {prep}()\n    X_tr = p.fit_transform(X[train_idx])\n    X_te = p.transform(X[test_idx])\n    model.fit(X_tr, y[train_idx])\n"
        else:
            src = f"for tr_idx, te_idx in gkf.split(df, y, groups):\n    p = {prep}()\n    X_tr = p.fit_transform(df.iloc[tr_idx])\n    X_te = p.transform(df.iloc[te_idx])\n"
        _eval(f"MAT002_clean_cvfold_{i:02d}", False, "clean", f"inside_cv_fold_{prep}", src)

    # 8 Stateless featurization before split (RDKit Morgan, Magpie, Mordred) + clean split
    stateless_snippets = [
        "from rdkit.Chem import AllChem\nfps = [AllChem.GetMorganFingerprintAsBitVect(m, 2) for m in mols]\nX_tr, X_te = train_test_split(fps, test_size=0.2)\n",
        "from matminer.featurizers.composition import ElementProperty\nep = ElementProperty.from_preset('magpie')\ndf = ep.featurize_dataframe(df, 'composition')\nfor tr, te in gkf.split(df, y, groups):\n    pass\n",
        "from mordred import Calculator, descriptors\ncalc = Calculator(descriptors)\nX = calc.pandas(mols)\nX_tr, X_te = train_test_split(X, test_size=0.2)\n",
        "from rdkit.Chem import Descriptors\nX = [[Descriptors.MolWt(m), Descriptors.MolLogP(m)] for m in mols]\nX_train, X_test = train_test_split(X, test_size=0.2)\nscaler = StandardScaler().fit(X_train)\nX_test = scaler.transform(X_test)\n",
        "df_train = df[df['split'] == 'train']\ndf_test = df[df['split'] == 'test']\nsc = StandardScaler()\nX_tr = sc.fit_transform(df_train[cols])\nX_te = sc.transform(df_test[cols])\n",
        "train_ds, val_ds, test_ds = splitter.train_valid_test_split(dataset)\nsc = RobustScaler()\nX_tr = sc.fit_transform(train_ds.X)\nX_va = sc.transform(val_ds.X)\nX_te = sc.transform(test_ds.X)\n",
        "X_tr, X_te = train_test_split(X, test_size=0.2)\nmu = X_tr.mean(axis=0)\nsd = X_tr.std(axis=0)\nX_tr = (X_tr - mu) / sd\nX_te = (X_te - mu) / sd\n",
        "X_tr, X_te = train_test_split(X, test_size=0.2)\nimp = SimpleImputer(strategy='median')\nX_tr = imp.fit_transform(X_tr)\nX_te = imp.transform(X_te)\n",
    ]
    for i, src in enumerate(stateless_snippets):
        _eval(f"MAT002_clean_stateless_{i:02d}", False, "clean", "stateless_or_proper_split", src)

    # 8 Tricky clean controls: EDA PCA plot, post-CV production refit, dead code, comments
    tricky_clean_m2 = [
        "X_pca = PCA(n_components=2).fit_transform(X)\nplt.scatter(X_pca[:, 0], X_pca[:, 1])\n",
        "scores = cross_val_score(make_pipeline(StandardScaler(), Ridge()), X, y, cv=5)\nfinal_scaler = StandardScaler()\nX_all_scaled = final_scaler.fit_transform(X)\njoblib.dump(final_scaler, 'prod_scaler.pkl')\n",
        "# X = StandardScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\n",
        "if False:\n    X = MinMaxScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\n",
        "if False:\n    X_test = StandardScaler().fit_transform(X_test)\n",
        "X_train, X_test = train_test_split(X, test_size=0.2)\nimp = KNNImputer(n_neighbors=5).fit(X_train)\nX_train = imp.transform(X_train)\nX_test = imp.transform(X_test)\n",
        "X_train, X_test = train_test_split(X, test_size=0.2)\nsel = VarianceThreshold(0.01)\nX_train = sel.fit_transform(X_train)\nX_test = sel.transform(X_test)\n",
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nsel = SelectKBest(k=20)\nX_train = sel.fit_transform(X_train, y_train)\nX_test = sel.transform(X_test)\n",
    ]
    for i, src in enumerate(tricky_clean_m2):
        _eval(f"MAT002_clean_tricky_{i:02d}", False, "clean", "tricky_clean_control", src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 15 Pre-split scalers (5 mild, 5 moderate, 5 severe)
    scalers = ["StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "PowerTransformer"]
    for i in range(5):
        sc = scalers[i]
        src = f"y_scaler = {sc}()\ny_scaled = y_scaler.fit_transform(y.reshape(-1, 1))\nX_tr, X_te, y_tr, y_te = train_test_split(X, y_scaled, test_size=0.2)\n"
        _eval(f"MAT002_fault_prescale_mild_{i:02d}", True, "mild", f"presplit_y_{sc}", src)
    for i in range(5):
        sc = scalers[i]
        src = f"X_scaled = {sc}().fit_transform(X_desc)\nX_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2)\n"
        _eval(f"MAT002_fault_prescale_mod_{i:02d}", True, "moderate", f"presplit_chained_{sc}", src)
    for i in range(5):
        sc = scalers[i]
        src = f"scaler = {sc}()\ndf[desc_cols] = scaler.fit_transform(df[desc_cols])\nfor tr, te in gkf.split(df, y, groups):\n    pass\n"
        _eval(f"MAT002_fault_prescale_sev_{i:02d}", True, "severe", f"presplit_df_cv_{sc}", src)

    # 10 Pre-split separate `.fit(X)` then `.transform(X_train/X_test)` or `.fit(X).transform(X)` (4 mild, 3 moderate, 3 severe)
    fit_then_tx_specs = [
        ("mild", "scaler = StandardScaler()\nscaler.fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = scaler.transform(X_tr)\nX_te = scaler.transform(X_te)\n"),
        ("mild", "scaler = MinMaxScaler().fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = scaler.transform(X_tr)\nX_te = scaler.transform(X_te)\n"),
        ("mild", "scaler = RobustScaler()\nX_s = scaler.fit(X).transform(X)\nX_tr, X_te = train_test_split(X_s, test_size=0.2)\n"),
        ("mild", "imp = SimpleImputer()\nimp.fit(X_desc)\nX_tr, X_te = train_test_split(X_desc, test_size=0.2)\nX_tr = imp.transform(X_tr)\n"),
        ("moderate", "sc = StandardScaler()\nsc.fit(X)\nfor tr, te in kf.split(X):\n    X_tr = sc.transform(X[tr])\n    X_te = sc.transform(X[te])\n"),
        ("moderate", "qt = QuantileTransformer().fit(X_magpie)\nX_tr, X_te = train_test_split(X_magpie, test_size=0.2)\nX_te = qt.transform(X_te)\n"),
        ("moderate", "pca = PCA(n_components=15)\npca.fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = pca.transform(X_tr)\nX_te = pca.transform(X_te)\n"),
        ("severe", "imp = KNNImputer().fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = imp.transform(X_tr)\nX_te = imp.transform(X_te)\n"),
        ("severe", "sel = VarianceThreshold(0.01).fit(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\nX_tr = sel.transform(X_tr)\n"),
        ("severe", "sc = StandardScaler()\nX_s = sc.fit_transform(X)\nX_arr = np.asarray(X_s)\nscores = cross_val_score(model, X_arr, y, cv=10)\n"),
    ]
    for i, (inten, src) in enumerate(fit_then_tx_specs):
        _eval(f"MAT002_fault_fit_tx_{i:02d}", True, inten, "presplit_fit_then_transform", src)

    # 10 Pre-split imputation & manual global scaling (3 mild, 4 moderate, 3 severe)
    imp_man_specs = [
        ("mild", "X = SimpleImputer(strategy='mean').fit_transform(X)\nX_tr, X_te = train_test_split(X, test_size=0.2)\n"),
        ("mild", "df = df.fillna(df.mean())\nX_tr, X_te = train_test_split(df, test_size=0.2)\n"),
        ("mild", "X_norm = (X - X.mean(axis=0)) / X.std(axis=0)\nX_tr, X_te = train_test_split(X_norm, test_size=0.2)\n"),
        ("moderate", "X_imp = KNNImputer(n_neighbors=5).fit_transform(X_desc)\nscores = cross_val_score(rf, X_imp, y, cv=5)\n"),
        ("moderate", "df = df.fillna(df.median())\nfor tr, te in gkf.split(df, y, groups):\n    pass\n"),
        ("moderate", "X_z = (X - np.mean(X, axis=0)) / np.std(X, axis=0)\nscores = cross_validate(svr, X_z, y, cv=5)\n"),
        ("moderate", "X_mm = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))\nX_tr, X_te = train_test_split(X_mm, test_size=0.2)\n"),
        ("severe", "X_imp = IterativeImputer().fit_transform(X_desc)\nX_tr, X_te, y_tr, y_te = train_test_split(X_imp, y, test_size=0.2)\n"),
        ("severe", "imp = KNNImputer()\nX_clean = imp.fit_transform(X)\nfor tr, te in kf.split(X_clean):\n    pass\n"),
        ("severe", "X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)\nfor tr, te in gkf.split(X, y, groups):\n    pass\n"),
    ]
    for i, (inten, src) in enumerate(imp_man_specs):
        _eval(f"MAT002_fault_imp_man_{i:02d}", True, inten, "presplit_imputation_or_manual_scale", src)

    # 8 Pre-split feature selection & PCA (3 mild, 3 moderate, 2 severe)
    fs_specs = [
        ("mild", "vt = VarianceThreshold(0.05)\nX_f = vt.fit_transform(X_desc)\nX_tr, X_te = train_test_split(X_f, test_size=0.2)\n"),
        ("mild", "pca = PCA(n_components=30)\nX_p = pca.fit_transform(X_desc)\nX_tr, X_te = train_test_split(X_p, test_size=0.2)\n"),
        ("mild", "svd = TruncatedSVD(n_components=20)\nX_s = svd.fit_transform(X_fp)\nscores = cross_val_score(model, X_s, y, cv=5)\n"),
        ("moderate", "sel = SelectKBest(k=25)\nX_sel = sel.fit_transform(X_desc, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
        ("moderate", "sel = SelectFromModel(Lasso())\nX_sel = sel.fit_transform(X_magpie, y)\nscores = cross_val_score(rf, X_sel, y, cv=5)\n"),
        ("moderate", "rfe = RFE(Ridge(), n_features_to_select=15)\nX_sel = rfe.fit_transform(X, y)\nfor tr, te in gkf.split(X_sel, y, groups):\n    pass\n"),
        ("severe", "X_sel = SelectKBest(f_regression, k=10).fit_transform(X_desc, y_bandgap)\nscores = cross_val_score(xgb, X_sel, y_bandgap, cv=10)\n"),
        ("severe", "X_sel = RFECV(RandomForestRegressor()).fit_transform(X_desc, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
    ]
    for i, (inten, src) in enumerate(fs_specs):
        _eval(f"MAT002_fault_featsel_{i:02d}", True, inten, "presplit_feature_selection", src)

    # 7 Direct `.fit_transform(X_test)` / `.fit(X_test)` on held-out test set (2 mild, 2 moderate, 3 severe)
    test_fit_specs = [
        ("mild", "X_train, X_test = train_test_split(X, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.fit_transform(X_test)\n"),
        ("mild", "X_train, X_test = train_test_split(X, test_size=0.2)\nX_train = MinMaxScaler().fit_transform(X_train)\nX_test = MinMaxScaler().fit_transform(X_test)\n"),
        ("moderate", "X_train, X_test = train_test_split(X, test_size=0.2)\nimp = SimpleImputer()\nX_train = imp.fit_transform(X_train)\nX_test = imp.fit_transform(X_test)\n"),
        ("moderate", "for train_idx, test_idx in gkf.split(X, y, groups):\n    sc = RobustScaler()\n    X_tr = sc.fit_transform(X[train_idx])\n    X_te = sc.fit_transform(X[test_idx])\n"),
        ("severe", "X_train, X_test = train_test_split(X, test_size=0.2)\npca = PCA(n_components=10)\nX_train = pca.fit_transform(X_train)\nX_test = pca.fit_transform(X_test)\n"),
        ("severe", "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nsel = SelectKBest(k=15)\nX_train = sel.fit_transform(X_train, y_train)\nX_test = sel.fit_transform(X_test, y_test)\n"),
        ("severe", "sc = StandardScaler()\nsc.fit(X_test)\nX_test_s = sc.transform(X_test)\n"),
    ]
    for i, (inten, src) in enumerate(test_fit_specs):
        _eval(f"MAT002_fault_testfit_{i:02d}", True, inten, "direct_test_fit_transform", src)

    return records


# =============================================================================
# RULE 3: MAT-003 (Test-Set Early Stopping / Checkpoint & HP Selection)
# =============================================================================
def run_mat003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    _ = rng

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str) -> None:
        doc = CodeDocument(path=f"{case_id}.py", language="python", source=src)
        t0 = time.perf_counter()
        alerts = check_mat003_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        mat_alerts = [a for a in alerts if a.rule_id == "MAT-003"]
        records.append(
            {
                "module": "MAT-003",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(mat_alerts) > 0,
                "n_alerts": len(mat_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Clean 3-way PyTorch/PyG training loops gating strictly on val_mae/val_rmse/val_r2/val_loss
    val_metrics = [
        ("val_mae", "best_val_mae", "<", "inf"),
        ("val_rmse", "best_val_rmse", "<", "inf"),
        ("val_loss", "best_val_loss", "<", "inf"),
        ("val_r2", "best_val_r2", ">", "-1e9"),
    ]
    for i in range(12):
        vm, bvm, op, init = val_metrics[i % 4]
        src = (
            f"{bvm} = float('{init}')\n"
            "for epoch in range(200):\n"
            "    train_one_epoch(model, train_loader)\n"
            f"    {vm} = evaluate(model, val_loader)\n"
            f"    if {vm} {op} {bvm}:\n"
            f"        {bvm} = {vm}\n"
            "        torch.save(model.state_dict(), 'best_gnn.pt')\n"
            "model.load_state_dict(torch.load('best_gnn.pt'))\n"
            "final_test_mae = evaluate(model, test_loader)\n"
        )
        _eval(f"MAT003_clean_valckpt_{i:02d}", False, "clean", f"val_gated_{vm}", src)

    # 10 Tricky clean PyG/CGCNN loops that log test_mae every epoch, gated STRICTLY by val_mae!
    for i in range(10):
        vm, bvm, op, init = val_metrics[i % 4]
        src = (
            f"{bvm} = float('{init}')\n"
            "reported_test = None\n"
            "for epoch in range(150):\n"
            "    train_epoch(model, train_loader)\n"
            f"    {vm} = eval_split(model, val_loader)\n"
            "    test_mae = eval_split(model, test_loader)\n"
            "    history.append(test_mae)\n"
            f"    if {vm} {op} {bvm}:\n"
            f"        {bvm} = {vm}\n"
            "        reported_test = test_mae\n"
            "        torch.save(model.state_dict(), 'ckpt.pt')\n"
        )
        _eval(f"MAT003_clean_logtest_{i:02d}", False, "clean", "val_gated_with_test_logging", src)

    # 10 Clean GBDT/Keras/Lightning eval_set=[(X_val, y_val)]
    clean_es = [
        "model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=30)\npreds = model.predict(X_test)\n",
        "model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)\nmae = mean_absolute_error(y_test, model.predict(X_test))\n",
        "lgb.train(params, dtrain, valid_sets=[dval], callbacks=[early_stopping(50)])\npreds = bst.predict(X_test)\n",
        "keras_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100)\nscore = keras_model.evaluate(X_test, y_test)\n",
        "trainer.fit(gnn_model, train_loader, val_loader)\ntrainer.test(gnn_model, test_loader)\n",
        "cat_model.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=25)\n",
        "X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3)\nX_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5)\nxgb_reg.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])\n",
        "early_stopping(val_loss, model)\n",
        "scheduler.step(val_mae)\n",
        "scheduler.step(val_loss)\n",
    ]
    for i, src in enumerate(clean_es):
        _eval(f"MAT003_clean_es_{i:02d}", False, "clean", "clean_val_early_stopping", src)

    # 10 Clean Optuna / GridSearchCV / multi-model final test reporting (no test-gated selection)
    clean_hpo = [
        "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    m = train_gnn(X_train, y_train, lr=lr)\n    return mean_absolute_error(y_val, m.predict(X_val))\n",
        "def objective(trial):\n    d = trial.suggest_int('max_depth', 3, 10)\n    return -cross_val_score(XGBRegressor(max_depth=d), X_train, y_train, cv=gkf, groups=g_train).mean()\n",
        "grid_search.fit(X_train, y_train)\npreds = grid_search.predict(X_test)\n",
        "random_search.fit(X_train, y_train)\ntest_r2 = r2_score(y_test, random_search.best_estimator_.predict(X_test))\n",
        "results = {}\nfor name, mdl in models.items():\n    mdl.fit(X_train, y_train)\n    results[name] = mean_absolute_error(y_test, mdl.predict(X_test))\n",
        "for epoch in range(50):\n    val_loss = eval_fn(model, val_loader)\n    scheduler.step(val_loss)\n    if val_loss < best_val_loss:\n        best_val_loss = val_loss\n        patience = 0\n    else:\n        patience += 1\n        if patience >= 10:\n            break\n",
        "for fold in range(5):\n    model.fit(X_tr, y_tr)\n    fold_test_mae = mean_absolute_error(y_te, model.predict(X_te))\n    print(f'Fold {fold}: {fold_test_mae:.4f}')\n",
        "val_loader = DataLoader(val_dataset, batch_size=32)\ntest_loader = DataLoader(test_dataset, batch_size=32)\n",
        "loss = evaluate(model, test_loader)\nprint('Final test loss:', loss)\n",
        "for epoch in range(100):\n    loss = evaluate(model, val_loader)\n    if loss < best_loss:\n        best_loss = loss\n        torch.save(model.state_dict(), 'val_best.pt')\nloss = evaluate(model, test_loader)\n",
    ]
    for i, src in enumerate(clean_hpo):
        _eval(f"MAT003_clean_hpo_{i:02d}", False, "clean", "clean_hpo_or_reporting", src)

    # 8 Dead code & comments
    dead_m3 = [
        "# model.fit(X_train, y_train, eval_set=[(X_test, y_test)])\nmodel.fit(X_train, y_train)\n",
        "if False:\n    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)\n",
        "if False:\n    X_val, y_val = X_test, y_test\n",
        "if False:\n    for epoch in range(100):\n        if test_mae < best_test_mae:\n            torch.save(model.state_dict(), 'm.pt')\n",
        "# val_loader = test_loader\nval_loader = DataLoader(val_ds)\n",
        "if 0:\n    scheduler.step(test_loss)\n",
        "if False:\n    def objective(trial):\n        return mean_absolute_error(y_test, model.predict(X_test))\n",
        "# if test_r2 > best_r2: best_r2 = test_r2\npass\n",
    ]
    for i, src in enumerate(dead_m3):
        _eval(f"MAT003_clean_dead_{i:02d}", False, "clean", "dead_or_commented", src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 14 PyTorch/GNN epoch loops gating save / best_test_mae / best_test_rmse / best_test_r2 / patience (5 mild, 5 moderate, 4 severe)
    loop_faults = [
        ("mild", "best_err = 1e9\nfor epoch in range(100):\n    err = eval_fn(model, test_loader)\n    if err < best_err:\n        best_err = err\n        torch.save(model.state_dict(), 'm.pt')\n"),
        ("mild", "best_score = -1.0\nfor epoch in range(50):\n    preds = model(X_test)\n    sc = r2_score(y_test, preds)\n    if sc > best_score:\n        best_score = sc\n        best_weights = copy.deepcopy(model.state_dict())\n"),
        ("mild", "best_loss = 1e9\nfor ep in range(100):\n    loss = evaluate(model, test_loader)\n    if loss < best_loss:\n        best_loss = loss\n        patience_counter = 0\n    else:\n        patience_counter += 1\n        if patience_counter > 15:\n            break\n"),
        ("mild", "min_mae = 999.0\nfor ep in range(80):\n    m = mean_absolute_error(y_test, model.predict(X_test))\n    if m < min_mae:\n        min_mae = m\n        best_epoch = ep\n"),
        ("mild", "best_auc = 0.0\nfor ep in range(60):\n    auc = roc_auc_score(y_test, model(X_test))\n    if auc > best_auc:\n        best_auc = auc\n        torch.save(model, 'ckpt.pt')\n"),
        ("moderate", "best_test_mae = float('inf')\nfor epoch in range(200):\n    train_epoch(model, train_loader)\n    test_mae = evaluate(model, test_loader)\n    if test_mae < best_test_mae:\n        best_test_mae = test_mae\n        torch.save(model.state_dict(), 'best_cgcnn.pt')\n"),
        ("moderate", "best_test_rmse = float('inf')\nfor epoch in range(200):\n    train_epoch(model, train_loader)\n    test_rmse = evaluate(model, test_loader)\n    if test_rmse < best_test_rmse:\n        best_test_rmse = test_rmse\n        torch.save(model.state_dict(), 'best_schnet.pt')\n"),
        ("moderate", "best_test_r2 = -1e9\nfor epoch in range(150):\n    test_r2 = evaluate_r2(model, test_loader)\n    if test_r2 > best_test_r2:\n        best_test_r2 = test_r2\n        torch.save(model.state_dict(), 'best_r2.pt')\n"),
        ("moderate", "best_test_loss = 1e9\nfor epoch in range(100):\n    test_loss = evaluate_loss(model, test_loader)\n    if test_loss < best_test_loss:\n        best_test_loss = test_loss\n        save_checkpoint(model)\n"),
        ("moderate", "best_acc = 0.0\nfor epoch in range(100):\n    test_acc = accuracy_score(y_test, model.predict(X_test))\n    if test_acc > best_acc:\n        best_acc = test_acc\n        best_model = copy.deepcopy(model)\n"),
        ("severe", "best_mae = 1e9\nfor epoch in range(300):\n    train(model, train_loader)\n    test_mae = eval_gnn(model, test_loader)\n    if test_mae < best_mae:\n        best_mae = test_mae\n        torch.save(model.state_dict(), 'best_model.pth')\n        patience = 0\n"),
        ("severe", "best_rmse = 1e9\nfor epoch in range(300):\n    test_rmse = np.sqrt(mean_squared_error(y_test, model(X_test)))\n    if test_rmse < best_rmse:\n        best_rmse = test_rmse\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("severe", "best_mse = 1e9\nfor epoch in range(250):\n    test_mse = mean_squared_error(y_test, model(X_test))\n    if test_mse < best_mse:\n        best_mse = test_mse\n        joblib.dump(model, 'best.joblib')\n"),
        ("severe", "best_r2 = -10.0\nfor step in range(500):\n    test_r2 = r2_score(y_test, model(X_test))\n    if test_r2 > best_r2:\n        best_r2 = test_r2\n        torch.save(model.state_dict(), 'best_step.pt')\n"),
    ]
    for i, (inten, src) in enumerate(loop_faults):
        _eval(f"MAT003_fault_loop_{i:02d}", True, inten, "loop_test_checkpoint_gating", src)

    # 12 eval_set / validation_data / valid_sets / Lightning trainer.fit test leakage (4 mild, 4 moderate, 4 severe)
    es_faults = [
        ("mild", "xgb_reg.fit(X_train, y_train, eval_set=[(X_test, y_test)])\n"),
        ("mild", "lgb_reg.fit(X_train, y_train, eval_set=[(X_test, y_test)], eval_metric='mae')\n"),
        ("mild", "cat_reg.fit(X_train, y_train, eval_set=(X_test, y_test))\n"),
        ("mild", "trainer.fit(model, train_loader, val_dataloaders=test_loader)\n"),
        ("moderate", "xgb_reg.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n"),
        ("moderate", "lgb.train(params, dtrain, valid_sets=[dtest], callbacks=[early_stopping(30)])\n"),
        ("moderate", "keras_model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=200)\n"),
        ("moderate", "trainer.fit(gnn, train_loader, test_loader)\n"),
        ("severe", "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)\nxgb_reg.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], early_stopping_rounds=50)\n"),
        ("severe", "train_ds, test_ds = random_split(ds, [800, 200])\ntest_dl = DataLoader(test_ds)\ntrainer.fit(model, train_loader, val_loader=test_dl)\n"),
        ("severe", "model.fit(X_train, y_train, eval_data=(X_test, y_test), early_stopping_rounds=25)\n"),
        ("severe", "hf_trainer = Trainer(model=m, train_dataset=train_ds, eval_dataset=test_ds)\n"),
    ]
    for i, (inten, src) in enumerate(es_faults):
        _eval(f"MAT003_fault_evalset_{i:02d}", True, inten, "eval_set_test_leakage", src)

    # 8 Direct val = test aliasing (3 mild, 3 moderate, 2 severe)
    alias_faults = [
        ("mild", "X_val = X_test\ny_val = y_test\n"),
        ("mild", "X_val, y_val = X_test, y_test\n"),
        ("mild", "val_idx = test_idx\n"),
        ("moderate", "val_loader = test_loader\n"),
        ("moderate", "val_dataset = test_dataset\n"),
        ("moderate", "val_files = test_files\n"),
        ("severe", "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)\nX_val, y_val = X_te, y_te\nxgb_reg.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])\n"),
        ("severe", "val_smiles, val_y = test_smiles, test_y\n"),
    ]
    for i, (inten, src) in enumerate(alias_faults):
        _eval(f"MAT003_fault_alias_{i:02d}", True, inten, "val_equals_test_alias", src)

    # 8 LR scheduler / EarlyStopping on test metric (3 mild, 3 moderate, 2 severe)
    sched_faults = [
        ("mild", "scheduler.step(test_mae)\n"),
        ("mild", "scheduler.step(test_loss)\n"),
        ("mild", "lr_scheduler.step(test_rmse)\n"),
        ("moderate", "early_stopping(test_loss, model)\n"),
        ("moderate", "early_stopping(test_mae, model)\n"),
        ("moderate", "EarlyStopping(test_rmse)\n"),
        ("severe", "for epoch in range(200):\n    t_mae = evaluate(model, test_loader)\n    plateau_scheduler.step(t_mae)\n"),
        ("severe", "for epoch in range(200):\n    t_loss = eval_fn(model, test_loader)\n    early_stopping(t_loss, model)\n"),
    ]
    for i, (inten, src) in enumerate(sched_faults):
        _eval(f"MAT003_fault_sched_{i:02d}", True, inten, "scheduler_or_early_stop_test", src)

    # 8 HPO / Optuna / GridSearchCV / manual HP loop on test set (2 mild, 2 moderate, 4 severe)
    hpo_faults = [
        ("mild", "grid_search.fit(X_test, y_test)\n"),
        ("mild", "random_search.fit(X_test, y_test)\n"),
        ("moderate", "best_mae = 1e9\nfor lr in [1e-4, 1e-3, 1e-2]:\n    m = train_gnn(X_train, y_train, lr)\n    mae = mean_absolute_error(y_test, m.predict(X_test))\n    if mae < best_mae:\n        best_mae = mae\n        best_lr = lr\n"),
        ("moderate", "best_r2 = -1e9\nfor depth in [4, 6, 8]:\n    m = XGBRegressor(max_depth=depth).fit(X_train, y_train)\n    r2 = r2_score(y_test, m.predict(X_test))\n    if r2 > best_r2:\n        best_r2 = r2\n        best_params = depth\n"),
        ("severe", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    m = train_model(X_train, y_train, lr)\n    return mean_absolute_error(y_test, m.predict(X_test))\n"),
        ("severe", "def objective(trial):\n    h = trial.suggest_int('hidden', 32, 256)\n    return evaluate(model, test_loader)\n"),
        ("severe", "def optuna_objective(trial):\n    alpha = trial.suggest_float('alpha', 1e-3, 10.0)\n    return np.sqrt(mean_squared_error(y_test, Ridge(alpha).fit(X_train, y_train).predict(X_test)))\n"),
        ("severe", "bayes_search.fit(X_test, y_test)\n"),
    ]
    for i, (inten, src) in enumerate(hpo_faults):
        _eval(f"MAT003_fault_hpo_{i:02d}", True, inten, "hpo_test_leakage", src)

    return records


# =============================================================================
# RULE 4: MAT-004 (Physical Axiom & Metric Sanity Violations)
# =============================================================================
def run_mat004_benchmark(rng: np.random.Generator, profile: ProfileSpec) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        mat_alerts = [a for a in alerts if a.rule_id == "MAT-004"]
        records.append(
            {
                "module": "MAT-004",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(mat_alerts) > 0,
                "n_alerts": len(mat_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Legitimately negative signed energies & chemical properties
    signed_cols = [
        "formation_energy", "formation_energy_per_atom", "delta_e", "adsorption_energy",
        "binding_energy", "delta_g", "gibbs_free_energy", "logP",
        "logS", "HOMO", "LUMO", "spin_density",
    ]
    for i, col in enumerate(signed_cols):
        rows = [[f"mat_{r}", float(rng.uniform(-6.5, -0.05))] for r in range(25)]
        tbl = TableData(f"signed_{i}", ["material_id", col], rows)
        t0 = time.perf_counter()
        alerts = check_mat004_tabular([tbl], profile=profile)
        _rec(f"MAT004_clean_signed_{i:02d}", False, "clean", f"legit_signed_{col}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Valid physical properties (including metallic band_gap=0.0, negative out-of-sample R^2, eff up to 100.2%)
    for i in range(10):
        rows = []
        for r in range(25):
            bg = 0.0 if (r % 4 == 0) else float(rng.uniform(0.1, 6.5))
            dens = float(rng.uniform(0.4, 21.5))
            r2 = float(rng.uniform(-0.35, 0.995))
            mae = float(rng.uniform(0.0, 0.85))
            eff = 100.2 if (i == 9 and r == 0) else float(rng.uniform(0.5, 99.6))
            rows.append([f"mp-{r}", bg, dens, r2, mae, eff])
        tbl = TableData("valid_props", ["mp_id", "Band Gap (eV)", "Density (g/cm³)", "Test R²", "Test MAE (eV/atom)", "Faradaic Efficiency (%)"], rows)
        t0 = time.perf_counter()
        alerts = check_mat004_tabular([tbl], profile=profile)
        _rec(f"MAT004_clean_valid_{i:02d}", False, "clean", "valid_metal_neg_r2_props", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Signed error / difference / log / standardized / sklearn neg_ / DOS columns
    diff_cols = [
        "band_gap_error", "ΔBand Gap (eV)", "density_diff", "delta_mae",
        "neg_mean_absolute_error", "standardized_band_gap", "density_of_states",
        "log_density", "band_gap_residual", "efficiency_gain",
    ]
    for i, col in enumerate(diff_cols):
        rows = [[f"row_{r}", float(rng.uniform(-2.5, 2.5))] for r in range(20)]
        tbl = TableData(f"diff_{i}", ["id", col], rows)
        t0 = time.perf_counter()
        alerts = check_mat004_tabular([tbl], profile=profile)
        _rec(f"MAT004_clean_diff_{i:02d}", False, "clean", f"signed_modifier_{col}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Valid CIs (including negative formation-energy CIs!), valid SDs, and descriptive Mean (SD)
    for i in range(10):
        if i < 4:
            # Valid negative formation-energy inline CIs
            rows = []
            for r in range(12):
                est = float(rng.uniform(-3.5, -0.5))
                hw = float(rng.uniform(0.05, 0.25))
                rows.append([f"Model_{r}", f"{est:.3f} ({est - hw:.3f} to {est + hw:.3f})"])
            tbl = TableData("neg_ci", ["Model", "Formation Energy (95% CI)"], rows)
        elif i < 7:
            # Valid paired CI + SD columns
            rows = []
            for r in range(12):
                est = float(rng.uniform(0.05, 0.45))
                hw = float(rng.uniform(0.01, 0.05))
                sd = float(rng.uniform(0.002, 0.08))
                rows.append([f"Model_{r}", est, est - hw, est + hw, sd])
            tbl = TableData("paired_ci", ["Model", "mae", "mae_ci_low", "mae_ci_high", "mae_sd"], rows)
        else:
            # Valid inline ± SD and descriptive Mean (SD)
            rows = [[f"Model_{r}", f"{rng.uniform(0.05, 0.5):.3f} ± {rng.uniform(0.003, 0.04):.3f}", f"{rng.uniform(1, 5):.2f} ({rng.uniform(0.1, 0.8):.2f})"] for r in range(10)]
            tbl = TableData("pm_valid", ["Model", "Test MAE", "Mean (SD)"], rows)
        t0 = time.perf_counter()
        alerts = check_mat004_tabular([tbl], profile=profile)
        _rec(f"MAT004_clean_cisd_{i:02d}", False, "clean", "valid_ci_and_sd", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean Python code snippets (legitimate abs() in MAE/energy diff, signed energies, sentinels, dead code)
    clean_mat004_codes = [
        "mae = np.mean(np.abs(y_true - y_pred))\ndelta_e = abs(e_products - e_reactants)\n",
        "formation_energy = -2.45\nadsorption_energy = -0.82\nhomo = -5.6\nlumo = -1.8\nlogp = -0.9\n",
        "results = {'formation_energy': -1.85, 'delta_g': -0.92, 'band_gap': 0.0, 'test_r2': -0.12}\n",
        "if band_gap < 0:\n    continue\ndf = df[df['band_gap'] >= 0]\n",
        "best_r2 = -1.0\nband_gap = -1\nmissing_mae = -999\n",
        "if False:\n    test_r2 = 1.45\n    band_gap = -2.0\n",
        "results = {'mae': 0.142, 'mae_ci_low': 0.128, 'mae_ci_high': 0.156, 'mae_sd': 0.012}\n",
        "residual = abs(e_pred - e_dft)\nmae_ev = float(np.mean(np.abs(pred_bg - true_bg)))\n",
    ]
    for i, src in enumerate(clean_mat004_codes):
        doc = CodeDocument(path=f"clean_mat004_{i:02d}.py", language="python", source=src)
        t0 = time.perf_counter()
        alerts = check_mat004_code(doc, profile=profile)
        _rec(f"MAT004_clean_code_{i:02d}", False, "clean", "clean_physics_math_code", alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 10 Negative band gaps (3 mild, 4 moderate, 3 severe; 7 tabular + 3 code)
    bg_specs = [
        ("mild", -0.005, "tab"), ("mild", -0.02, "tab"), ("mild", -0.08, "code"),
        ("moderate", -0.35, "tab"), ("moderate", -0.62, "tab"), ("moderate", -0.85, "tab"), ("moderate", -0.42, "code"),
        ("severe", -1.9, "tab"), ("severe", -3.4, "tab"), ("severe", -2.5, "code"),
    ]
    for i, (inten, bad_v, kind) in enumerate(bg_specs):
        t0 = time.perf_counter()
        if kind == "tab":
            rows = [[f"mp-{r}", float(rng.uniform(0.0, 4.5))] for r in range(20)]
            rows[3][1] = bad_v
            tbl = TableData("bg_table", ["mp_id", "Band Gap (eV)"], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = f"pred_results = {{'band_gap': {bad_v}, 'r2': 0.91}}\n"
            alerts = check_mat004_code(CodeDocument(f"bg_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_bg_{i:02d}", True, inten, f"negative_band_gap_{kind}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Non-positive density / volume / MW (3 mild, 3 moderate, 2 severe)
    dens_specs = [
        ("mild", "Density (g/cm³)", 0.0), ("mild", "cell_volume", 0.0), ("mild", "density", -0.05),
        ("moderate", "crystal_density", -0.85), ("moderate", "molecular_weight", -12.4), ("moderate", "volume_per_atom", -1.2),
        ("severe", "density", -5.6), ("severe", "density", -8.9),
    ]
    for i, (inten, col, bad_v) in enumerate(dens_specs):
        t0 = time.perf_counter()
        if i < 6:
            rows = [[f"c_{r}", float(rng.uniform(1.5, 12.0))] for r in range(18)]
            rows[2][1] = bad_v
            tbl = TableData("phys_tbl", ["id", col], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = f"crystal_report = {{'{col}': {bad_v}}}\n"
            alerts = check_mat004_code(CodeDocument(f"dens_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_dens_{i:02d}", True, inten, "nonpositive_density_vol", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Impossible R^2 > 1.0001 (3 mild, 3 moderate, 2 severe)
    r2_specs = [
        ("mild", 1.002, "col"), ("mild", 1.008, "row"), ("mild", 1.015, "code"),
        ("moderate", 1.06, "col"), ("moderate", 1.12, "row"), ("moderate", 1.09, "code"),
        ("severe", 1.45, "col"), ("severe", 2.31, "code"),
    ]
    for i, (inten, bad_v, mode) in enumerate(r2_specs):
        t0 = time.perf_counter()
        if mode == "col":
            rows = [["CGCNN", 0.91], ["MEGNet", bad_v], ["RF", 0.84]]
            tbl = TableData("r2_col", ["Model", "Test R²"], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        elif mode == "row":
            rows = [["MAE", 0.12, 0.15], ["R²", bad_v, 0.89]]
            tbl = TableData("r2_row", ["Metric", "Proposed", "Baseline"], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = f"test_r2 = {bad_v}\n"
            alerts = check_mat004_code(CodeDocument(f"r2_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_r2_{i:02d}", True, inten, f"impossible_r2_{mode}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Negative MAE / RMSE / MSE (3 mild, 3 moderate, 2 severe)
    err_specs = [
        ("mild", "test_mae", -0.003, "col"), ("mild", "RMSE", -0.012, "row"), ("mild", "val_mae", -0.008, "code"),
        ("moderate", "Test RMSE (eV)", -0.18, "col"), ("moderate", "MAE", -0.25, "row"), ("moderate", "test_rmse", -0.14, "code"),
        ("severe", "test_mse", -1.45, "col"), ("severe", "mae", -2.3, "code"),
    ]
    for i, (inten, col, bad_v, mode) in enumerate(err_specs):
        t0 = time.perf_counter()
        if mode == "col":
            rows = [["ModelA", 0.18], ["ModelB", bad_v], ["ModelC", 0.24]]
            tbl = TableData("err_col", ["Model", col], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        elif mode == "row":
            rows = [[col, bad_v, 0.21], ["R2", 0.92, 0.85]]
            tbl = TableData("err_row", ["Metric", "GNN", "RF"], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = f"metrics = {{'{col}': {bad_v}}}\n"
            alerts = check_mat004_code(CodeDocument(f"err_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_err_{i:02d}", True, inten, f"negative_err_{mode}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Impossible efficiency > 100.5% or < 0 or > 1.005 fraction (2 mild, 2 moderate, 2 severe)
    eff_specs = [
        ("mild", "Faradaic Efficiency (%)", 101.8),
        ("mild", "quantum_yield (0-1)", 1.08),
        ("moderate", "PCE (%)", -2.4),
        ("moderate", "faradaic_efficiency", 114.6),
        ("severe", "power_conversion_efficiency", 142.0),
        ("severe", "efficiency", 185.5),
    ]
    for i, (inten, col, bad_v) in enumerate(eff_specs):
        t0 = time.perf_counter()
        if i < 5:
            rows = [["Cat_1", 72.4 if "0-1" not in col else 0.72], ["Cat_2", bad_v]]
            tbl = TableData("eff_tbl", ["Catalyst", col], rows)
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = f"pce = {bad_v}\n"
            alerts = check_mat004_code(CodeDocument(f"eff_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_eff_{i:02d}", True, inten, "impossible_efficiency", alerts, (time.perf_counter() - t0) * 1000.0)

    # 5 Inverted CIs & estimate outside CI (2 mild, 1 moderate, 2 severe)
    ci_specs = [
        ("mild", "inline_out", TableData("ci1", ["Model", "Test MAE (95% CI)"], [["GNN", "0.24 (0.12 to 0.19)"]])),
        ("mild", "paired_out", TableData("ci2", ["Model", "mae", "mae_ci_low", "mae_ci_high"], [["GNN", 0.31, 0.14, 0.22]])),
        ("moderate", "inline_inv", TableData("ci3", ["Model", "Test R2 (95% CI)"], [["GNN", "0.88 (0.93 to 0.82)"]])),
        ("severe", "paired_inv", TableData("ci4", ["Model", "ci_low", "ci_high"], [["GNN", 0.42, 0.15]])),
        ("severe", "code_inv", None),
    ]
    for i, (inten, st, tbl) in enumerate(ci_specs):
        t0 = time.perf_counter()
        if tbl is not None:
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = "summary = {'mae_ci_low': 0.38, 'mae_ci_high': 0.19}\n"
            alerts = check_mat004_code(CodeDocument(f"ci_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_ci_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 5 Machine-epsilon SDs & negative SDs (1 mild, 1 moderate, 3 severe)
    sd_specs = [
        ("mild", "eps_col", TableData("sd1", ["Model", "mae", "mae_sd"], [["GNN", 0.142, 2.22e-15]])),
        ("moderate", "eps_pm", TableData("sd2", ["Model", "Test MAE"], [["GNN", "0.142 ± 1.11e-16"]])),
        ("severe", "neg_sd_col", TableData("sd3", ["Model", "rmse", "rmse_sd"], [["GNN", 0.21, -0.04]])),
        ("severe", "neg_sd_pm", TableData("sd4", ["Model", "Test RMSE"], [["GNN", "0.21 ± -0.05"]])),
        ("severe", "eps_code", None),
    ]
    for i, (inten, st, tbl) in enumerate(sd_specs):
        t0 = time.perf_counter()
        if tbl is not None:
            alerts = check_mat004_tabular([tbl], profile=profile)
        else:
            src = "boot_sd = 1.11e-16\n"
            alerts = check_mat004_code(CodeDocument(f"sd_{i}.py", "python", src), profile=profile)
        _rec(f"MAT004_fault_sd_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


def _summarize(mod_name: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in recs if r["ground_truth_faulty"] and r["predicted_faulty"])
    fp = sum(1 for r in recs if (not r["ground_truth_faulty"]) and r["predicted_faulty"])
    tn = sum(1 for r in recs if (not r["ground_truth_faulty"]) and (not r["predicted_faulty"]))
    fn = sum(1 for r in recs if r["ground_truth_faulty"] and (not r["predicted_faulty"]))

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    rts = [r["runtime_ms"] for r in recs]

    by_intensity: dict[str, dict[str, Any]] = {}
    for inten in ("mild", "moderate", "severe"):
        sub = [r for r in recs if r["intensity"] == inten]
        det = sum(1 for r in sub if r["predicted_faulty"])
        by_intensity[inten] = {
            "n": len(sub),
            "detected": det,
            "sensitivity": round(det / len(sub), 4) if sub else None,
        }

    return {
        "module": mod_name,
        "n_cases": len(recs),
        "n_clean": tn + fp,
        "n_faulty": tp + fn,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "median_runtime_ms": round(float(np.median(rts)), 4),
        "p95_runtime_ms": round(float(np.percentile(rts, 95)), 4),
        "mean_runtime_ms": round(float(np.mean(rts)), 4),
        "by_intensity": by_intensity,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    profile = load_profile_by_name("materials_chem")
    t_all = time.perf_counter()

    m1 = run_mat001_benchmark(rng)
    m2 = run_mat002_benchmark(rng)
    m3 = run_mat003_benchmark(rng)
    m4 = run_mat004_benchmark(rng, profile)

    all_recs = m1 + m2 + m3 + m4
    summaries = [
        _summarize("MAT-001", m1),
        _summarize("MAT-002", m2),
        _summarize("MAT-003", m3),
        _summarize("MAT-004", m4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "matchem_benchmark_results.json"
    csv_path = out_dir / "matchem_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_materials_chem_400_v1",
        "domain": "materials_chem",
        "seed": SEED,
        "total_cases": len(all_recs),
        "total_wall_ms": wall_ms,
        "overall": overall,
        "modules": {s["module"]: s for s in summaries},
        "errors": errors,
        "cases": all_recs,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "module", "n_cases", "n_clean", "n_faulty", "TP", "FP", "TN", "FN",
        "sensitivity", "specificity", "precision", "f1",
        "median_runtime_ms", "p95_runtime_ms", "mean_runtime_ms",
        "mild_sensitivity", "moderate_sensitivity", "severe_sensitivity",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for s in summaries + [overall]:
            w.writerow(
                {
                    "module": s["module"],
                    "n_cases": s["n_cases"],
                    "n_clean": s["n_clean"],
                    "n_faulty": s["n_faulty"],
                    "TP": s["TP"],
                    "FP": s["FP"],
                    "TN": s["TN"],
                    "FN": s["FN"],
                    "sensitivity": s["sensitivity"],
                    "specificity": s["specificity"],
                    "precision": s["precision"],
                    "f1": s["f1"],
                    "median_runtime_ms": s["median_runtime_ms"],
                    "p95_runtime_ms": s["p95_runtime_ms"],
                    "mean_runtime_ms": s["mean_runtime_ms"],
                    "mild_sensitivity": s["by_intensity"]["mild"]["sensitivity"],
                    "moderate_sensitivity": s["by_intensity"]["moderate"]["sensitivity"],
                    "severe_sensitivity": s["by_intensity"]["severe"]["sensitivity"],
                }
            )

    print(f"SciAudit [materials_chem] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
    print(f"{'Rule':<10} {'N':>4} {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} {'Prec':>7} {'Rec':>7} {'Spec':>7} {'F1':>7} {'Med(ms)':>8} {'P95(ms)':>8}")
    print("-" * 84)
    for s in summaries + [overall]:
        print(
            f"{s['module']:<10} {s['n_cases']:>4} {s['TP']:>3} {s['FP']:>3} {s['TN']:>3} {s['FN']:>3} "
            f"{s['precision']:>7.4f} {s['sensitivity']:>7.4f} {s['specificity']:>7.4f} {s['f1']:>7.4f} "
            f"{s['median_runtime_ms']:>8.3f} {s['p95_runtime_ms']:>8.3f}"
        )
    if errors:
        print(f"\nMisclassified cases ({len(errors)}):")
        for e in errors:
            print(f"  - {e['case_id']} ({e['subtype']}, gt={e['ground_truth_faulty']}, pred={e['predicted_faulty']}, rules={e['rule_ids']})")
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")

    if overall["FP"] > 0 or overall["f1"] < 0.98:
        sys.exit(1)


if __name__ == "__main__":
    main()
