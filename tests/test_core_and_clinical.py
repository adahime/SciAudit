"""Comprehensive unit tests for SciAudit decoupled core primitives & clinical domain pack."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from sciaudit import (
    CodeDocument,
    ProfileSpec,
    TableData,
    audit_cross_table_ci_consistency,
    audit_directory,
    audit_group_isolation_tables,
    audit_single_table_split_column,
    audit_table_stats,
    discover_builtin_profiles,
    parse_yaml_subset,
    profile_directory,
    scan_python_taint,
    verify_contract,
)
from sciaudit.domains.clinical import (
    audit_linear_coefficients,
    audit_risk_calculator,
    check_dca_curve,
)
from sciaudit.io_utils import write_xlsx


def _make_doc(source: str, path: str = "pipeline.py") -> CodeDocument:
    return CodeDocument(path=path, language="python", source=source)


class TestZeroHeavyDependencies(unittest.TestCase):
    def test_sciaudit_imports_only_stdlib_and_numpy(self) -> None:
        forbidden = {
            "yaml",
            "pyyaml",
            "pandas",
            "scipy",
            "sklearn",
            "scikit_learn",
            "openpyxl",
            "xlrd",
            "torch",
            "rdkit",
            "pymatgen",
            "matminer",
            "lifelines",
        }
        pkg_root = Path(__file__).resolve().parent.parent / "sciaudit"
        offenders: list[tuple[str, str]] = []
        for py_file in pkg_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0].lower()
                        if top in forbidden:
                            offenders.append((str(py_file), alias.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0].lower()
                    if top in forbidden:
                        offenders.append((str(py_file), node.module))
        self.assertEqual(offenders, [], f"Forbidden heavy imports detected: {offenders}")


class TestProfileLoaderAndAutoProfiler(unittest.TestCase):
    def test_yaml_subset_parser_nested_structures(self) -> None:
        sample = """
        # Sample declarative axiom card
        name: demo_chem
        display_name: "Demo Chem"
        detect_imports: [rdkit, pymatgen]
        detect_extensions:
          - .cif
          - .sdf
        suppress_rules:
          - rule_id: CORE-STAT-005
            pattern: "gwas|snp"
            reason: "GWAS extreme p-values"
        physical_bounds:
          band_gap:
            min: 0.0
            inclusive_min: true
          density: {min: 0.0, inclusive_min: false}
        """
        parsed = parse_yaml_subset(sample)
        self.assertEqual(parsed["name"], "demo_chem")
        self.assertEqual(parsed["detect_imports"], ["rdkit", "pymatgen"])
        self.assertEqual(parsed["detect_extensions"], [".cif", ".sdf"])
        self.assertEqual(parsed["suppress_rules"][0]["rule_id"], "CORE-STAT-005")
        self.assertEqual(parsed["physical_bounds"]["band_gap"]["min"], 0.0)
        self.assertIs(parsed["physical_bounds"]["band_gap"]["inclusive_min"], True)
        self.assertIs(parsed["physical_bounds"]["density"]["inclusive_min"], False)

    def test_builtin_clinical_profile_loads(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("clinical", profiles)
        self.assertIn("general_ml", profiles)
        clin = profiles["clinical"]
        self.assertIn("lifelines", clin.detect_imports)
        self.assertIn("patient_id", clin.group_keys)
        self.assertEqual(clin.domain_plugin, "clinical")

    def test_auto_profiler_routing_and_dir_filtering(self) -> None:
        mock_profiles = {
            "clinical": discover_builtin_profiles()["clinical"],
            "materials_chem": ProfileSpec(
                name="materials_chem",
                display_name="Materials & Chem",
                detect_imports=["rdkit", "pymatgen", "torch_geometric"],
                detect_extensions=[".cif", ".sdf"],
                detect_columns=["smiles", "band_gap", "formation_energy", "mp_id"],
                group_keys=["smiles", "formula", "mp_id"],
                domain_plugin="materials_chem",
            ),
            "general_ml": discover_builtin_profiles()["general_ml"],
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Pure clinical repo
            clin_dir = root / "pure_clinical"
            clin_dir.mkdir()
            (clin_dir / "survival.py").write_text("from lifelines import CoxPHFitter\n", encoding="utf-8")
            res_clin = profile_directory(clin_dir, available_profiles=mock_profiles)
            self.assertEqual(res_clin.active_profiles, ["clinical"])
            self.assertLess(res_clin.runtime_ms, 500.0)

            # 2. Pure materials/chem repo
            mat_dir = root / "pure_matchem"
            mat_dir.mkdir()
            (mat_dir / "train.py").write_text("import pymatgen\n", encoding="utf-8")
            (mat_dir / "data.csv").write_text("mp_id,band_gap,formation_energy\nmp-1,1.2,-0.8\n", encoding="utf-8")
            res_mat = profile_directory(mat_dir, available_profiles=mock_profiles)
            self.assertEqual(res_mat.active_profiles, ["materials_chem"])

            # 3. Mixed clinical + materials_chem repo (preceded by `import numpy as np` to guard newline greediness!)
            mix_dir = root / "mixed"
            mix_dir.mkdir()
            (mix_dir / "drug_surv.py").write_text(
                "import numpy as np\nfrom rdkit import Chem\nfrom lifelines import KaplanMeierFitter\n",
                encoding="utf-8",
            )
            res_mix = profile_directory(mix_dir, available_profiles=mock_profiles)
            self.assertEqual(set(res_mix.active_profiles), {"clinical", "materials_chem"})

            # 4. Clean generic ML repo (including un-gated torch_geometric on non-chem graph)
            gen_dir = root / "generic_ml"
            gen_dir.mkdir()
            (gen_dir / "model.py").write_text(
                "import numpy as np\nimport torch_geometric\n# social network citation graph\n",
                encoding="utf-8",
            )
            (gen_dir / "table.csv").write_text("f1,f2,y\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
            res_gen = profile_directory(gen_dir, available_profiles=mock_profiles)
            self.assertEqual(res_gen.active_profiles, ["general_ml"])

            # 5. Ignored directories (vendored/third_party/tests/examples/docs) never pollute DNA or alerts
            hygiene_dir = root / "hygiene"
            (hygiene_dir / "third_party").mkdir(parents=True)
            (hygiene_dir / "tests").mkdir(parents=True)
            (hygiene_dir / "docs").mkdir(parents=True)
            (hygiene_dir / "examples").mkdir(parents=True)
            (hygiene_dir / "main.py").write_text("import numpy as np\nx = np.arange(10)\n", encoding="utf-8")
            (hygiene_dir / "third_party" / "lib.py").write_text(
                "import lifelines\nfrom sklearn.preprocessing import StandardScaler\n"
                "X_s = StandardScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X_s)\n",
                encoding="utf-8",
            )
            (hygiene_dir / "tests" / "test_leak.py").write_text(
                "X_s = StandardScaler().fit_transform(X)\nX_tr, X_te = train_test_split(X_s)\n",
                encoding="utf-8",
            )
            res_hyg = profile_directory(hygiene_dir, available_profiles=mock_profiles)
            self.assertEqual(res_hyg.active_profiles, ["general_ml"])
            self.assertTrue({"third_party", "tests", "docs", "examples"}.issubset(set(res_hyg.ignored_dirs)))
            rep_hyg = audit_directory(hygiene_dir, profiles="auto")
            self.assertEqual(rep_hyg.alerts, [])


class TestASTTaintEngine(unittest.TestCase):
    def test_pre_split_fit_transform_detected(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
dataset_name = "data/train.csv".split("/")[-1]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts})

    def test_pre_split_separate_fit_then_transform_detected(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
scaler = StandardScaler()
scaler.fit(X)
X_train, X_test, y_train, y_test = train_test_split(X, y)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts})

    def test_clean_pipeline_and_post_split_scaling_zero_fp(self) -> None:
        code = """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression

y = LabelEncoder().fit_transform(y_raw)
pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression())])
scores = cross_val_score(pipe, X, y, cv=5)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
sc = StandardScaler()
X_train_sc = sc.fit_transform(X_train)
X_test_sc = sc.transform(X_test)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertEqual(alerts, [])

    def test_direct_fit_transform_on_test_detected(self) -> None:
        code = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
X_tr, X_holdout, y_tr, y_holdout = train_test_split(X, y, test_size=0.2)
sc = StandardScaler()
X_tr = sc.fit_transform(X_tr)
X_holdout = sc.fit_transform(X_holdout)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-002", {a.rule_id for a in alerts})

    def test_eval_set_test_leakage_detected(self) -> None:
        code = """
from xgboost import XGBClassifier
model = XGBClassifier()
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-003", {a.rule_id for a in alerts})

    def test_val_files_equals_test_files_alias_detected(self) -> None:
        code = """
train_files = all_files[:80]
test_files = all_files[80:]
val_files = test_files
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-003", {a.rule_id for a in alerts})

    def test_pytorch_test_loader_gating_torch_save_detected(self) -> None:
        code = """
import torch
best_loss = 1e9
for epoch in range(20):
    for xb, yb in test_loader:
        preds = model(xb)
        loss = criterion(preds, yb)
    if loss < best_loss:
        best_loss = loss
        torch.save(model.state_dict(), "best.pt")
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertIn("CORE-TAINT-003", {a.rule_id for a in alerts})

    def test_clean_val_loader_checkpoint_zero_fp(self) -> None:
        code = """
import torch
best_loss = 1e9
for epoch in range(20):
    for xb, yb in val_loader:
        val_preds = model(xb)
        val_loss = criterion(val_preds, yb)
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "best.pt")
model.load_state_dict(torch.load("best.pt"))
test_preds = model(X_test)
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertEqual(alerts, [])

    def test_np_delete_positional_deletion_trap_detected_and_clean_alternatives_pass(self) -> None:
        buggy = """
import numpy as np
indices = np.random.permutation(len(X))
test_indices = indices[:50]
train_indices = np.delete(indices, test_indices)
"""
        alerts, _ = scan_python_taint(_make_doc(buggy))
        self.assertIn("CORE-TAINT-004", {a.rule_id for a in alerts})

        clean = """
import numpy as np
indices = np.random.permutation(len(X))
test_indices = indices[:50]
train_a = np.setdiff1d(indices, test_indices)
train_b = np.delete(indices, np.arange(0, 50))
train_c = np.delete(np.arange(len(X)), test_indices)
"""
        clean_alerts, _ = scan_python_taint(_make_doc(clean))
        self.assertEqual(clean_alerts, [])

    def test_fixed_seed_bootstrap_loop_detected_and_clean_loop_passes(self) -> None:
        buggy = """
import numpy as np
aucs = []
for b in range(1000):
    np.random.seed(42)
    idx = np.random.choice(len(y), size=len(y), replace=True)
    aucs.append(idx.mean())
"""
        alerts, _ = scan_python_taint(_make_doc(buggy))
        self.assertIn("CORE-TAINT-005", {a.rule_id for a in alerts})

        clean = """
import numpy as np
aucs = []
for b in range(1000):
    rng = np.random.default_rng(42 + b)
    idx = rng.choice(len(y), size=len(y), replace=True)
    aucs.append(idx.mean())
for model_name in ["rf", "xgb", "lr"]:
    np.random.seed(42)
    idx = np.random.permutation(100)
"""
        clean_alerts, _ = scan_python_taint(_make_doc(clean))
        self.assertEqual(clean_alerts, [])

    def test_comments_and_dead_code_ignored(self) -> None:
        code = """
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
# train_idx = np.delete(indices, test_idx)
if False:
    X_s = StandardScaler().fit_transform(X)
    X_tr, X_te = train_test_split(X_s, y)
    val_files = test_files
"""
        alerts, _ = scan_python_taint(_make_doc(code))
        self.assertEqual(alerts, [])

    def test_cross_class_dataset_init_and_helper_presplit_leakage_detected(self) -> None:
        # 1. Synthetic CNN Dataset.__init__ pre-split scaling pattern (Dataset.__init__ self.scaler.fit_transform before train_test_split)
        pmc_pattern = """
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class SOCDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        data = pd.read_csv(csv_file)
        self.labels = data.iloc[:, 0].values.astype(np.float32)
        features = data.iloc[:, 1:18].values.astype(np.float32)
        self.scaler = StandardScaler()
        flattened = features.reshape(features.shape[0], -1)
        self.features = self.scaler.fit_transform(flattened)
        self.label_scaler = StandardScaler()
        self.labels = self.label_scaler.fit_transform(self.labels.reshape(-1, 1)).flatten()

def main():
    full_dataset = SOCDataset("Data.csv")
    train_idx, test_idx = train_test_split(range(len(full_dataset)), test_size=0.2, random_state=42)
    test_loss, r2, rmse = evaluate_model(model, test_loader)
    torch.save({'state': model.state_dict(), 'r2': r2, 'rmse': rmse}, 'soc_cnn_model.pth')
"""
        alerts_pmc, _ = scan_python_taint(_make_doc(pmc_pattern))
        self.assertEqual([a.rule_id for a in alerts_pmc], ["CORE-TAINT-001"])
        self.assertEqual(alerts_pmc[0].priority, "P0")
        self.assertEqual(alerts_pmc[0].evidence.get("callable"), "SOCDataset")

        # 2. Dataset.__init__ before torch.utils.data.random_split
        random_split_code = """
import torch
from sklearn.preprocessing import MinMaxScaler

class TabularDataset:
    def __init__(self, df):
        self.X = MinMaxScaler().fit_transform(df.values)

full_ds = TabularDataset(all_df)
train_ds, val_ds, test_ds = torch.utils.data.random_split(full_ds, [700, 150, 150])
"""
        alerts_rs, _ = scan_python_taint(_make_doc(random_split_code))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts_rs})

        # 3. Dataset.__init__ before StratifiedKFold.split (even when skf declared before dataset!)
        kfold_code = """
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import KNNImputer

class GeneDataset:
    def __init__(self, path):
        raw = load_raw(path)
        self.imputer = KNNImputer(n_neighbors=5)
        self.X = self.imputer.fit_transform(raw)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
dataset = GeneDataset("cohort.npy")
for tr_idx, va_idx in skf.split(dataset, labels):
    pass
"""
        alerts_kf, _ = scan_python_taint(_make_doc(kfold_code))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts_kf})

        # 4. Module-level helper function + indirect length derivation before train_test_split
        helper_code = """
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

def load_and_scale(path):
    X, y = read_table(path)
    X = RobustScaler().fit_transform(X)
    return X, y

X_all, y_all = load_and_scale("all.csv")
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2)

class SensorDataset:
    def __init__(self, arr):
        self.raw = arr
        self._normalize()
    def _normalize(self):
        self.pca = PCA(n_components=8)
        self.pca.fit(self.raw)
        self.X = self.pca.transform(self.raw)

def run():
    ds = SensorDataset(all_sensors)
    n_total = len(ds)
    tr_i, te_i = train_test_split(range(n_total), test_size=0.2)
"""
        alerts_helper, _ = scan_python_taint(_make_doc(helper_code))
        t001 = [a for a in alerts_helper if a.rule_id == "CORE-TAINT-001"]
        self.assertEqual(len(t001), 2)

    def test_cross_class_dataset_init_clean_guards_zero_fp(self) -> None:
        # 1. Guarded Dataset.__init__ with is_train / train / fit_scaler / scaler is None
        clean_guarded = """
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import random_split

class GuardedByFlag:
    def __init__(self, X, scaler=None, is_train=True):
        if is_train:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(X)
        else:
            self.X = scaler.transform(X)

class GuardedByScalerNone:
    def __init__(self, X, scaler=None):
        if scaler is None:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(X)
        else:
            self.scaler = scaler
            self.X = self.scaler.transform(X)

class GuardedByFitScaler:
    def __init__(self, X, fit_scaler=False, scaler=None):
        if fit_scaler:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(X)
        elif scaler is not None:
            self.X = scaler.transform(X)

ds1 = GuardedByFlag(X_raw, is_train=True)
a1, b1 = random_split(ds1, [80, 20])
ds2 = GuardedByScalerNone(X_raw)
a2, b2 = train_test_split(range(len(ds2)))
ds3 = GuardedByFitScaler(X_raw, fit_scaler=False, scaler=fitted_sc)
a3, b3 = random_split(ds3, [80, 20])
"""
        self.assertEqual(scan_python_taint(_make_doc(clean_guarded))[0], [])

        # 2. Call-site guards: train_* var, train=True, split='train', fit=True, post-split, inside fold loop, LabelEncoder, internal split
        clean_callsites = """
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, KFold
from torch.utils.data import random_split

class PlainScalingDataset:
    def __init__(self, X, train=False, split="all", fit=False, normalize=True):
        if normalize:
            self.scaler = StandardScaler()
            self.X = self.scaler.fit_transform(X)

class LabelOnlyDataset:
    def __init__(self, df):
        self.X = df.drop(columns=["y"]).values
        self.y = LabelEncoder().fit_transform(df["y"])

def safe_internal_split(path):
    df = load_csv(path)
    tr_df, te_df = train_test_split(df, test_size=0.2)
    sc = StandardScaler()
    return sc.fit_transform(tr_df), sc.transform(te_df)

def case_train_var():
    tr_ds = PlainScalingDataset(X_train)
    t1, v1 = random_split(tr_ds, [80, 20])

def case_train_kw():
    ds_tr = PlainScalingDataset(raw_data, train=True)
    t1, v1 = random_split(ds_tr, [80, 20])
    ds_sp = PlainScalingDataset(raw_data, split="train")
    t2, v2 = random_split(ds_sp, [80, 20])
    ds_ft = PlainScalingDataset(raw_data, fit=True)
    t3, v3 = random_split(ds_ft, [80, 20])
    ds_no = PlainScalingDataset(raw_data, normalize=False)
    t4, v4 = random_split(ds_no, [80, 20])

def case_post_split():
    tr_df, te_df = train_test_split(full_df, test_size=0.2)
    tr_ds = PlainScalingDataset(tr_df)

def case_inside_fold():
    kf = KFold(n_splits=5)
    for tr_idx, va_idx in kf.split(X_full):
        fold_ds = PlainScalingDataset(X_full[tr_idx])
        sub_tr, sub_va = random_split(fold_ds, [70, 10])

def case_label_encoder_and_internal_split():
    lds = LabelOnlyDataset(full_df)
    a, b = random_split(lds, [80, 20])
    X_tr, X_te = safe_internal_split("data.csv")
    X_tr2, X_va = train_test_split(X_tr, test_size=0.1)
"""
        self.assertEqual(scan_python_taint(_make_doc(clean_callsites))[0], [])

    def test_eval_split_literal_and_two_step_is_best_checkpoint_leakage_detected(self) -> None:
        # 1. Exact arXiv:2605.07140 (REASON/main.py:578-587) pattern
        reason_code = """
class Trainer:
    def train(self, num_epochs, save_interval):
        for epoch in range(num_epochs):
            action_acc, overall_exact = self.evaluate(epoch, split='test')
            is_best = action_acc > self.best_acc
            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best)
"""
        alerts_reason, _ = scan_python_taint(_make_doc(reason_code, path="REASON/main.py"))
        self.assertEqual([a.rule_id for a in alerts_reason], ["CORE-TAINT-003"])
        self.assertEqual(alerts_reason[0].severity, "CRITICAL")
        self.assertEqual(alerts_reason[0].priority, "P0")

        # 2. All split keyword/positional literals + branch-only and direct-arg sinks + all 7 checkpoint sinks
        sinks_and_modes = [
            ("mode='test'", "save_checkpoint(epoch, is_best=is_best)", False),
            ("phase='test'", "save_best(model)", True),
            ("subset='test'", "save_ckpt(state, is_best)", False),
            ("'test'", "save_model(model, 'best.bin')", True),
            ("split='test'", "save_weights('best.h5')", True),
            ("split='test'", "model.save_pretrained('./best')", True),
            ("mode='test'", "torch.save(model.state_dict(), 'best.pt')", True),
        ]
        for arg_txt, sink_call, wrap_if in sinks_and_modes:
            if wrap_if:
                snippet = f"""
import torch
for epoch in range(10):
    acc = evaluate_model(model, {arg_txt})
    is_best = acc > best_acc
    if is_best:
        {sink_call}
"""
            else:
                snippet = f"""
import torch
for epoch in range(10):
    acc = evaluate_model(model, {arg_txt})
    is_best = acc > best_acc
    {sink_call}
"""
            alerts_s, _ = scan_python_taint(_make_doc(snippet))
            self.assertIn(
                "CORE-TAINT-003",
                {a.rule_id for a in alerts_s},
                msg=f"Missed CORE-TAINT-003 for ({arg_txt}, {sink_call})",
            )

        # 3. Two-step if/else setting is_best = True / False before save_checkpoint
        branch_assign_code = """
class Runner:
    def step(self, epoch):
        metric = self.validate(epoch, split='test')
        if metric > self.best_score:
            self.best_score = metric
            is_best = True
        else:
            is_best = False
        self.save_checkpoint(epoch, is_best=is_best)
"""
        alerts_ba, _ = scan_python_taint(_make_doc(branch_assign_code))
        self.assertIn("CORE-TAINT-003", {a.rule_id for a in alerts_ba})

    def test_eval_split_literal_and_val_gated_is_best_zero_fp(self) -> None:
        # 1. Exact prompt clean pattern + outside-if save_checkpoint + val/test variable reuse + logging-only flag
        clean_code = """
import torch

class CleanTrainer:
    def train(self, num_epochs, save_interval):
        for epoch in range(num_epochs):
            val_acc = self.evaluate(epoch, split='val')
            test_acc = self.evaluate(epoch, split='test')
            is_best = False
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                is_best = True
                best_test_acc = test_acc
                self.save_checkpoint(epoch, is_best=is_best)

    def train_outside_save(self, num_epochs, save_interval):
        for epoch in range(num_epochs):
            val_acc = self.evaluate(epoch, mode='valid')
            test_acc = self.evaluate(epoch, mode='test')
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                best_test_acc = test_acc
            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best, test_acc=test_acc)

    def train_reused_var(self, num_epochs):
        for epoch in range(num_epochs):
            acc = self.evaluate(epoch, phase='val')
            is_best = acc > self.best_val_acc
            if is_best:
                self.save_checkpoint(epoch, is_best=is_best)
            acc = self.evaluate(epoch, phase='test')
            print("Observed test acc:", acc)

    def train_val_and_test_guard_and_log_only(self, num_epochs):
        for epoch in range(num_epochs):
            val_acc = self.evaluate(epoch, split='val')
            test_acc = self.evaluate(epoch, split='test')
            is_best = (val_acc > self.best_val_acc) and (test_acc >= 0.0)
            if is_best:
                self.save_checkpoint(epoch, is_best=is_best)
            logged_high = test_acc > self.logged_test_high
            if logged_high:
                print("Test log:", test_acc)
            has_data = len(test_loader) > 0
            if has_data:
                self.save_model("periodic.pt")
"""
        alerts, _ = scan_python_taint(_make_doc(clean_code))
        self.assertEqual(alerts, [])


class TestUniversalGroupIsolationAndStats(unittest.TestCase):
    def test_universal_group_isolation_clinical_and_matchem_case_safety(self) -> None:
        # Clinical patient_id overlap
        tr_clin = TableData(
            name="train",
            headers=["patient_id", "age", "egfr"],
            rows=[["P001", 60, 72.1], ["P002", 55, 88.4], ["P003", 71, 51.0]],
        )
        te_clin = TableData(
            name="test",
            headers=["patient_id", "age", "egfr"],
            rows=[["P002", 56, 86.0], ["P004", 62, 65.2]],
        )
        alerts_clin, _ = audit_group_isolation_tables(tr_clin, te_clin, group_keys=["patient_id"])
        self.assertIn("CORE-LEAK-004", {a.rule_id for a in alerts_clin})

        # SMILES case sensitivity: 'c1ccccc1' (benzene) != 'C1CCCCC1' (cyclohexane)
        tr_clean_mol = TableData(
            name="train",
            headers=["smiles", "band_gap"],
            rows=[["c1ccccc1", 4.5], ["CCO", 6.1]],
        )
        te_clean_mol = TableData(
            name="test",
            headers=["smiles", "band_gap"],
            rows=[["C1CCCCC1", 7.2], ["CCN", 5.8]],
        )
        alerts_mol_clean, _ = audit_group_isolation_tables(tr_clean_mol, te_clean_mol, group_keys=["smiles"])
        self.assertEqual(alerts_mol_clean, [])

        # Single-table split-indicator column with formula whitespace normalization (Fe2 O3 == Fe2O3)
        split_tbl = TableData(
            name="materials_dataset",
            headers=["formula", "split", "f1", "f2"],
            rows=[
                ["Fe2 O3", "train", 1.1, 2.2],
                ["TiO2", "train", 3.3, 4.4],
                ["SiO2", "train", 5.5, 6.6],
                ["Fe2O3", "test", 1.2, 2.3],
                ["Al2O3", "test", 7.7, 8.8],
            ],
        )
        sp_alerts, _ = audit_single_table_split_column(split_tbl, group_keys=["formula"])
        self.assertIn("CORE-LEAK-004", {a.rule_id for a in sp_alerts})

    def test_statcheck_inverted_zero_width_sqrtB_machine_eps_and_gwas_suppression(self) -> None:
        # 1. Inverted CI + zero-width CI + machine-epsilon SD
        bad_tbl = TableData(
            name="metrics",
            headers=["Model", "AUC", "CI_low", "CI_high", "SD"],
            rows=[
                ["ModelA", 0.850, 0.880, 0.820, 0.012],       # inverted CI
                ["ModelB", 0.812, 0.812, 0.812, 0.015],       # zero-width interior CI
                ["ModelC", 0.790, 0.760, 0.820, 1.11e-16],    # machine-epsilon SD
            ],
        )
        alerts, _ = audit_table_stats(bad_tbl)
        rids = {a.rule_id for a in alerts}
        self.assertIn("CORE-STAT-001", rids)
        self.assertIn("CORE-STAT-002", rids)
        self.assertIn("CORE-STAT-004", rids)

        # 2. Cross-table sqrt(B) shrinkage (B = 1000 -> ~31.6x)
        t1 = TableData(
            name="MainTable",
            headers=["Model", "AUC", "95% CI lower", "95% CI upper"],
            rows=[["DeepModel", 0.850, 0.800, 0.900]],  # width = 0.100
        )
        t2 = TableData(
            name="SuppTable",
            headers=["Model", "AUC", "95% CI lower", "95% CI upper"],
            rows=[["DeepModel", 0.850, 0.84842, 0.85158]],  # width = 0.00316 -> ratio ~31.6x = sqrt(1000)
        )
        cross_alerts, _ = audit_cross_table_ci_consistency([t1, t2])
        self.assertIn("CORE-STAT-003", {a.rule_id for a in cross_alerts})
        self.assertEqual(cross_alerts[0].evidence["contradictions"][0]["matched_sqrt_B"], 1000)

        # 3. Profile-aware GWAS microscopic p-value suppression (legitimate 1e-85 suppressed, negative FDR still caught!)
        gwas_clean = TableData(
            name="GWAS_summary",
            headers=["rsid", "chr", "beta", "p_value"],
            rows=[["rs12345", 1, 0.42, 1e-85], ["rs67890", 2, -0.31, 3.2e-40]],
        )
        gwas_alerts, diag = audit_table_stats(gwas_clean, suppress_rules=["gwas_microscopic_p"])
        self.assertTrue(diag["gwas_suppressed"])
        self.assertEqual(gwas_alerts, [])

        gwas_bad_fdr = TableData(
            name="GWAS_summary",
            headers=["rsid", "chr", "p_value", "fdr"],
            rows=[["rs1", 1, 1e-20, 0.01], ["rs2", 1, 0.02, -0.05], ["rs3", 2, 0.5, 0.8]],
        )
        bad_fdr_alerts, _ = audit_table_stats(gwas_bad_fdr, suppress_rules=["gwas_microscopic_p"])
        self.assertIn("STAT-006", {a.rule_id for a in bad_fdr_alerts})


class TestMethodsContractAndClinicalDomain(unittest.TestCase):
    def test_contract_verifier_catches_violations_and_passes_clean_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "bad_clinical_repo"
            bad_dir.mkdir()
            (bad_dir / "train.py").write_text(
                "from lifelines import CoxPHFitter\n"
                "from sklearn.preprocessing import SimpleImputer\n"
                "from sklearn.model_selection import train_test_split\n"
                "X_imp = SimpleImputer().fit_transform(X)\n"
                "X_train, X_test, y_train, y_test = train_test_split(X_imp, y)\n"
                "model.fit(X_train, y_train, eval_set=[(X_test, y_test)])\n",
                encoding="utf-8",
            )
            (bad_dir / "train.csv").write_text("patient_id,egfr,creatinine\nP1,65,1.1\nP2,70,1.0\n", encoding="utf-8")
            (bad_dir / "test.csv").write_text("patient_id,egfr,creatinine\nP2,68,1.1\nP3,80,0.9\n", encoding="utf-8")

            contract = {
                "split_level": "patient",
                "group_column": "patient_id",
                "imputation_scope": "train_only",
                "early_stopping_split": "validation",
            }
            rep = audit_directory(bad_dir, profiles="auto", contract=contract)
            self.assertIn("clinical", rep.active_profiles)
            self.assertEqual(rep.contract_verification["status"], "VIOLATED")
            self.assertEqual(rep.contract_verification["n_violations"], 4)
            contract_alerts = [a for a in rep.alerts if a.rule_id == "CONTRACT-VIOLATION"]
            self.assertEqual(len(contract_alerts), 4)

            # Clean repo passes same contract
            clean_dir = Path(tmp) / "clean_clinical_repo"
            clean_dir.mkdir()
            (clean_dir / "train.py").write_text(
                "from sklearn.model_selection import GroupKFold\n"
                "from sklearn.pipeline import Pipeline\n"
                "from sklearn.impute import SimpleImputer\n"
                "gkf = GroupKFold(n_splits=5)\n"
                "pipe = Pipeline([('imp', SimpleImputer())])\n"
                "for tr, va in gkf.split(X, y, groups=patient_ids):\n"
                "    pipe.fit(X[tr], y[tr])\n"
                "    val_auc = pipe.score(X[va], y[va])\n",
                encoding="utf-8",
            )
            (clean_dir / "train.csv").write_text("patient_id,egfr,creatinine\nP1,65,1.1\nP2,70,1.0\n", encoding="utf-8")
            (clean_dir / "test.csv").write_text("patient_id,egfr,creatinine\nP3,68,1.1\nP4,80,0.9\n", encoding="utf-8")
            rep_clean = audit_directory(clean_dir, profiles="clinical", contract=contract)
            self.assertEqual(rep_clean.contract_verification["status"], "PASS")
            self.assertEqual(rep_clean.alerts, [])

    def test_clinical_survival_dca_monotonicity_and_sign_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "clin_bugs"
            repo.mkdir()
            (repo / "analysis.py").write_text(
                "from lifelines import KaplanMeierFitter\n"
                "from sklearn.metrics import roc_auc_score, brier_score_loss\n"
                "import numpy as np\n"
                "kmf = KaplanMeierFitter()\n"
                "kmf.fit(df['time'], df['event'], label=df['received_chemo'])\n"
                "cha2ds2_bin = (cha2ds2_vasc >= 2).astype(int)\n"
                "auc = roc_auc_score(y_true, cha2ds2_bin)\n"
                "y_hat = clf.predict(X_test)\n"
                "brier = brier_score_loss(y_test, y_hat)\n"
                "nb_curve = np.full(100, 0.25)\n"
                "risk_score = np.dot(np.abs(cox_coefs), X.T)\n",
                encoding="utf-8",
            )
            rep = audit_directory(repo, profiles="auto")
            self.assertEqual(rep.active_profiles, ["clinical"])
            rids = {a.rule_id for a in rep.alerts}
            self.assertIn("CLIN-EVAL-001", rids)
            self.assertIn("CLIN-EVAL-002", rids)
            self.assertIn("CLIN-EVAL-003", rids)
            self.assertIn("CLIN-EVAL-005", rids)
            self.assertIn("CLIN-DEPLOY-004", rids)

        # Tabular DCA + coefficient & risk calculator checks
        pts = np.linspace(0.05, 0.80, 20)
        dca_alerts, _ = check_dca_curve(pts, np.full_like(pts, 0.18))
        self.assertIn("CLIN-EVAL-002", {a.rule_id for a in dca_alerts})

        coef_alerts, _ = audit_linear_coefficients({"age": 0.05, "egfr": +0.03, "albumin": +0.40})
        self.assertIn("CLIN-DEPLOY-003", {a.rule_id for a in coef_alerts})

        X_grid = np.column_stack([np.linspace(30, 85, 30), np.linspace(20, 110, 30)])
        calc_alerts, _ = audit_risk_calculator(
            models={
                "cv_death": lambda X: np.clip(0.4 + 0.002 * X[:, 0], 0.0, 1.0),
                "all_cause": lambda X: np.clip(0.2 + 0.001 * X[:, 0], 0.0, 1.0),
            },
            feature_names=["age", "egfr"],
            X_grid=X_grid,
            hierarchy_pairs=[("cv_death", "all_cause")],
        )
        self.assertIn("CLIN-DEPLOY-001", {a.rule_id for a in calc_alerts})

    def test_cli_end_to_end_scan_and_xlsx_support(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "cli_repo"
            repo.mkdir()
            write_xlsx(
                repo / "splits.xlsx",
                {
                    "Train": [["patient_id", "egfr", "x2"], ["P1", 60.1, 1.2], ["P2", 75.3, 2.4]],
                    "Test": [["patient_id", "egfr", "x2"], ["P2", 75.3, 2.4], ["P3", 81.0, 3.1]],
                },
            )
            contract_path = Path(tmp) / "contract.json"
            contract_path.write_text(json.dumps({"split_level": "patient", "group_column": "patient_id"}), encoding="utf-8")
            out_path = Path(tmp) / "report.json"

            cmd = [
                sys.executable,
                "-m",
                "sciaudit",
                "scan",
                str(repo),
                "--profiles",
                "auto",
                "--contract",
                str(contract_path),
                "--out",
                str(out_path),
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(out_path.is_file())
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("clinical", payload["active_profiles"])
            rids = {a["rule_id"] for a in payload["alerts"]}
            self.assertIn("CORE-LEAK-004", rids)
            self.assertIn("CONTRACT-VIOLATION", rids)


if __name__ == "__main__":
    unittest.main()
