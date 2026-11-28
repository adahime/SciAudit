"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `neuro_psych_econ`.

Generates 400 realistic Neuroscience, Neuroimaging, Psychology & Econometrics audit cases
(100 per rule `NPE-001`..`NPE-004`: 50 hard clean negative controls + 50 mild/moderate/severe
Python, R, Stata `.do`, MATLAB `.m`, and CSV/XLSX faults) with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/npe_benchmark_results.json
  - benchmarks/npe_benchmark_summary.csv
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sciaudit.domains.neuro_psych_econ import (  # noqa: E402
    audit_npe_split_tables,
    audit_npe_table_arithmetic,
    check_npe001_code,
    check_npe001_tabular,
    check_npe002_code,
    check_npe003_tabular,
    check_npe004_code,
    pvalue_from_chi2,
    pvalue_from_f,
    pvalue_from_r,
    pvalue_from_t,
    pvalue_from_z,
)
from sciaudit.io_utils import read_tables, write_xlsx  # noqa: E402
from sciaudit.types import CodeDocument, TableData  # noqa: E402

SEED = 2026


def _make_neuro_matrix(rng: np.random.Generator, n: int, d: int = 8) -> np.ndarray:
    cols = [rng.normal(loc=float(j + 1.5), scale=0.8 + 0.2 * j, size=n) for j in range(d)]
    return np.column_stack(cols)


# =============================================================================
# RULE 1: NPE-001 (Subject / EEG-Window / fMRI-TR / Trial-Slice Leakage)
# =============================================================================
def run_npe001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        r_alerts = [a for a in alerts if a.rule_id == "NPE-001"]
        records.append(
            {
                "module": "NPE-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(r_alerts) > 0,
                "n_alerts": len(r_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in r_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Hard Clean Negative Controls ---
    # 10 Disjoint subject/participant/BIDS/recording paired tables
    subj_cols = ["subject_id", "participant_id", "bids_id", "recording_id", "sub_id"]
    for i in range(10):
        scol = subj_cols[i % len(subj_cols)]
        tr_rows: list[list[Any]] = []
        te_rows: list[list[Any]] = []
        ep = 0
        for s in range(1, 7):
            sid = f"sub-{s:02d}_ses-01" if scol == "bids_id" else f"S_TR_{i}_{s}"
            for _ in range(10):
                ep += 1
                tr_rows.append([f"EP_{ep:04d}", sid, *[float(v) for v in rng.normal(0.0, 1.0, size=5)], int(s % 2)])
        for s in range(7, 10):
            sid = f"sub-{s:02d}_ses-01" if scol == "bids_id" else f"S_TE_{i}_{s}"
            for _ in range(10):
                ep += 1
                te_rows.append([f"EP_{ep:04d}", sid, *[float(v) for v in rng.normal(0.0, 1.0, size=5)], int(s % 2)])
        hdrs = ["epoch_id", scol, "alpha_cz", "theta_fz", "beta_c3", "gamma_o1", "erp_p300", "label"]
        t0 = time.perf_counter()
        alerts = audit_npe_split_tables(TableData("train", hdrs, tr_rows), TableData("test", hdrs, te_rows))
        _rec(f"NPE001_clean_tab_{i:02d}", False, "clean", f"disjoint_{scol}_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Single-table clean grouped split/fold + single-subject disjoint-run splits
    for i in range(6):
        if i < 2:
            rows = []
            for s in range(1, 9):
                sp = "train" if s <= 6 else "test"
                for w in range(6):
                    rows.append([f"W_{s}_{w}", f"sub-{s:02d}", sp, float(rng.normal(0, 1))])
            tbl = TableData("eeg_split", ["window_id", "subject_id", "split", "alpha_power"], rows)
        elif i < 4:
            rows = []
            for fold in range(5):
                for s in range(2):
                    for w in range(5):
                        rows.append([f"TR_{fold}_{s}_{w}", f"P_{fold}_{s}", fold, float(rng.normal(0, 1))])
            tbl = TableData("fmri_cv", ["tr_idx", "participant_id", "fold", "bold_signal"], rows)
        else:
            # Explicit single-subject within-subject run-grouped holdout (sub-01 only, disjoint runs!)
            rows = []
            for run in range(1, 7):
                sp = "train" if run <= 4 else "test"
                for tr in range(8):
                    rows.append([f"TR_{run}_{tr}", "sub-01", f"run-{run:02d}", sp, float(rng.normal(0, 1))])
            tbl = TableData("single_subj_runs", ["tr_idx", "subject_id", "run_id", "split", "bold_signal"], rows)
        t0 = time.perf_counter()
        alerts = check_npe001_tabular([tbl])
        _rec(f"NPE001_clean_singletbl_{i:02d}", False, "clean", "clean_single_table_or_single_subj_run", alerts, (time.perf_counter() - t0) * 1000.0)

    # 5 Discrete Likert 1-5 survey tables (natural integer ties must NOT trigger clone alert!)
    for i in range(5):
        X_tr = rng.integers(1, 6, size=(80, 6)).astype(float)
        X_te = rng.integers(1, 6, size=(30, 6)).astype(float)
        hdrs = [f"item_{j}" for j in range(6)] + ["label"]
        t_tr = TableData("train_likert", hdrs, [[*X_tr[r].tolist(), int(rng.integers(0, 2))] for r in range(80)])
        t_te = TableData("test_likert", hdrs, [[*X_te[r].tolist(), int(rng.integers(0, 2))] for r in range(30)])
        t0 = time.perf_counter()
        alerts = audit_npe_split_tables(t_tr, t_te)
        _rec(f"NPE001_clean_likert_{i:02d}", False, "clean", "discrete_likert_ties", alerts, (time.perf_counter() - t0) * 1000.0)

    # 11 Clean Python neuro/psych scripts
    clean_n1_py = [
        ("group_kfold_mne", "import mne\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X_epochs, y, groups=subject_ids):\n    pass\n"),
        ("strat_group_kfold_fmri", "import nilearn\nfrom sklearn.model_selection import StratifiedGroupKFold\ncv = StratifiedGroupKFold(n_splits=5)\nfor tr, te in cv.split(X_bold, y, groups=participant_id):\n    pass\n"),
        ("leave_one_subject_out", "import mne\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(X_eeg, y, groups=subjects):\n    pass\n"),
        ("leave_p_groups_out", "import braindecode\nfrom sklearn.model_selection import LeavePGroupsOut\nlpgo = LeavePGroupsOut(n_groups=2)\nfor tr, te in lpgo.split(windows, y, groups=sub_id):\n    pass\n"),
        ("group_shuffle_split", "import mne\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=5, test_size=0.2)\ntr, te = next(gss.split(X_eeg, y, groups=recording_id))\n"),
        ("unique_subject_tts", "import mne\nfrom sklearn.model_selection import train_test_split\nunique_subs = df['subject_id'].unique()\ntr_subs, te_subs = train_test_split(unique_subs, test_size=0.2, random_state=42)\ntrain_df = df[df['subject_id'].isin(tr_subs)]\n"),
        ("np_unique_participant_tts", "import nilearn\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\ntr_p, te_p = train_test_split(np.unique(participant_id), test_size=0.25)\n"),
        ("cv_score_with_gkf", "import mne\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nscores = cross_val_score(pipe, X_epochs, y, cv=GroupKFold(5), groups=subject_id)\n"),
        ("unsupervised_mne_erp", "import mne\nraw = mne.io.read_raw_fif('sub01_raw.fif', preload=True)\nraw.filter(1., 40.)\nepochs = mne.Epochs(raw, events, tmin=-0.2, tmax=0.8)\nevoked = epochs.average()\nevoked.plot()\n"),
        ("cross_sectional_survey_tts", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('bfi_survey.csv')\nX_tr, X_te, y_tr, y_te = train_test_split(df[['openness', 'neuroticism']], df['phq9'], test_size=0.2)\n"),
        ("dead_code_mne_split", "import mne\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_tr, X_te = train_test_split(epochs.get_data(), test_size=0.2)\n"),
    ]
    for i, (st, src) in enumerate(clean_n1_py):
        doc = CodeDocument(f"clean_n1_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 9 Clean R neuro/psych scripts
    clean_n1_r = [
        ("r_group_kfold", "library(eegUtils)\nlibrary(caret)\nfolds <- groupKFold(eeg_df$subject_id, k = 5)\nfit <- train(x = X_eeg, y = y, method = 'rf', trControl = trainControl(index = folds))\n"),
        ("r_group_initial_split", "library(rsample)\nsp <- group_initial_split(fmri_df, group = participant_id, prop = 0.8)\ntrain_df <- training(sp)\ntest_df <- testing(sp)\n"),
        ("r_group_vfold_cv", "library(rsample)\nfolds <- group_vfold_cv(erp_trials, group = subject_id, v = 5)\n"),
        ("r_unique_subject_sample", "library(eegUtils)\nsubs <- unique(eeg_df$subject_id)\ntrain_subs <- sample(subs, size = floor(0.8 * length(subs)))\ntrain_df <- subset(eeg_df, subject_id %in% train_subs)\n"),
        ("r_unique_participant_caret", "library(caret)\npts <- unique(bold_df$participant_id)\nidx <- createDataPartition(pts, p = 0.8, list = FALSE)\ntr_pts <- pts[idx]\n"),
        ("r_unsupervised_eeg_plot", "library(eegUtils)\neeg_dat <- import_raw('sub01.bdf')\neeg_dat <- eeg_filter(eeg_dat, low_freq = 1, high_freq = 40)\nplot_butterfly(eeg_dat)\n"),
        ("r_permutation_test_sample", "library(eegUtils)\nnull_stats <- replicate(1000, mean(eeg_amp[sample(length(cond)) == 1]))\n"),
        ("r_cross_sectional_survey", "library(caret)\ndf <- read.csv('questionnaire.csv')\nidx <- createDataPartition(df$outcome, p = 0.8, list = FALSE)\n"),
        ("r_dead_code_split", "library(eegUtils)\nlibrary(caret)\nif (FALSE) {\n  idx <- createDataPartition(eeg_df$label, p = 0.8, list = FALSE)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_n1_r):
        doc = CodeDocument(f"clean_n1_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 9 Clean MATLAB `.m` neuro scripts
    clean_n1_m = [
        ("m_unsupervised_eeglab", "EEG = pop_loadset('sub01.set');\nEEG = pop_eegfiltnew(EEG, 1, 40);\nEEG = pop_epoch(EEG, {'S1'}, [-0.2 0.8]);\npop_erpimage(EEG);\n"),
        ("m_unsupervised_fieldtrip", "cfg = []; cfg.bpfilter = 'yes'; cfg.bpfreq = [1 40];\ndata = ft_preprocessing(cfg, raw_eeg);\ntimelock = ft_timelockanalysis([], data);\n"),
        ("m_unsupervised_spm_glm", "spm('defaults', 'FMRI');\nmatlabbatch{1}.spm.stats.fmri_spec.timing.RT = 2.0;\nspm_jobman('run', matlabbatch);\n"),
        ("m_loso_subject_loop", "subs = unique(subject_id);\nfor s = 1:length(subs)\n  test_idx = (subject_id == subs(s));\n  mdl = fitcsvm(X_eeg(~test_idx, :), y(~test_idx));\n  yhat = predict(mdl, X_eeg(test_idx, :));\nend\n"),
        ("m_cvpart_unique_subjects", "unique_subs = unique(subject_id);\ncv = cvpartition(length(unique_subs), 'HoldOut', 0.2);\ntrain_subs = unique_subs(training(cv));\ntr_mask = ismember(subject_id, train_subs);\nmdl = fitcsvm(X_eeg(tr_mask, :), y(tr_mask));\n"),
        ("m_randperm_n_subjects", "subs = unique(participant_id);\norder = randperm(n_subjects);\ntrain_subs = subs(order(1:16));\ntr_idx = ismember(participant_id, train_subs);\nmdl = fitcdiscr(X_fmri(tr_idx, :), y(tr_idx));\n"),
        ("m_commented_cvpart", "% EEG decoding clean script\n% cv = cvpartition(y, 'HoldOut', 0.2);\nEEG = pop_loadset('sub01.set');\n"),
        ("m_block_comment_cvpart", "%{\ncv = cvpartition(size(X_eeg, 1), 'KFold', 5);\nmdl = fitcsvm(X_eeg, y);\n%}\ndata = ft_preprocessing(cfg, raw_eeg);\n"),
        ("m_dead_if_false", "if false\n  cv = cvpartition(y, 'KFold', 5);\n  mdl = fitcsvm(X_eeg, y);\nend\nEEG = pop_loadset('sub01.set');\n"),
    ]
    for i, (st, src) in enumerate(clean_n1_m):
        doc = CodeDocument(f"clean_n1_{i:02d}.m", "matlab", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_clean_m_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Defective Cases (17 mild, 17 moderate, 16 severe) ---
    # 10 Tabular paired subject/BIDS overlaps (including XLSX round-trip on last 2)
    tab_specs = [("mild", 1)] * 3 + [("moderate", 3)] * 4 + [("severe", 6)] * 3
    with tempfile.TemporaryDirectory() as tmp:
        for i, (inten, k_ov) in enumerate(tab_specs):
            scol = subj_cols[i % len(subj_cols)]
            tr_rows, te_rows = [], []
            ep = 0
            for s in range(1, 9):
                sid = f"sub-{s:02d}_ses-01" if scol == "bids_id" else f"Subj_{s}"
                for _ in range(8):
                    ep += 1
                    tr_rows.append([f"EP_TR_{ep:04d}", sid, *[float(v) for v in rng.normal(0, 1, size=4)]])
            for s in range(1, 9):
                if s <= k_ov:
                    sid = f"sub-{s:02d}_ses-02" if scol == "bids_id" else f"Subj_{s}"
                else:
                    sid = f"sub-{50 + s:02d}_ses-01" if scol == "bids_id" else f"Subj_EXT_{s}"
                for _ in range(4):
                    ep += 1
                    te_rows.append([f"EP_TE_{ep:04d}", sid, *[float(v) for v in rng.normal(0, 1, size=4)]])
            hdrs = ["epoch_id", scol, "f1", "f2", "f3", "f4"]
            t0 = time.perf_counter()
            if i >= 8:
                xp = Path(tmp) / f"npe001_leak_{i}.xlsx"
                write_xlsx(xp, {"Train_Epochs": [hdrs, *tr_rows], "Test_Epochs": [hdrs, *te_rows]})
                tbls = read_tables(xp)
                alerts = check_npe001_tabular(tbls)
            else:
                alerts = audit_npe_split_tables(TableData("train_epochs", hdrs, tr_rows), TableData("test_epochs", hdrs, te_rows))
            _rec(f"NPE001_fault_tab_{i:02d}", True, inten, f"subject_overlap_{scol}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Single-table split/fold overlaps
    st_specs = [("mild", 1), ("mild", 1), ("moderate", 3), ("moderate", 3), ("severe", 5), ("severe", 6)]
    for i, (inten, k_ov) in enumerate(st_specs):
        if i % 2 == 0:
            rows = []
            for s in range(1, 9):
                for w in range(5):
                    rows.append([f"W_TR_{s}_{w}", f"sub-{s:02d}", "train", float(rng.normal(0, 1))])
            for s in range(1, 9):
                sid = f"sub-{s:02d}" if s <= k_ov else f"sub-{40 + s:02d}"
                for w in range(3):
                    rows.append([f"W_TE_{s}_{w}", sid, "test", float(rng.normal(0, 1))])
            tbl = TableData("eeg_windows", ["window_id", "subject_id", "split", "alpha_power"], rows)
        else:
            rows = []
            for s in range(1, k_ov + 1):
                rows.append([f"TR_A_{s}", f"P_{s}", 0, float(rng.normal(0, 1))])
                rows.append([f"TR_B_{s}", f"P_{s}", 2, float(rng.normal(0, 1))])
            for fold in range(5):
                for s in range(2):
                    rows.append([f"TR_F{fold}_{s}", f"P_F{fold}_{s}", fold, float(rng.normal(0, 1))])
            tbl = TableData("fmri_folds", ["tr_idx", "participant_id", "fold", "bold_signal"], rows)
        t0 = time.perf_counter()
        alerts = check_npe001_tabular([tbl])
        _rec(f"NPE001_fault_singletbl_{i:02d}", True, inten, "single_table_subject_leak", alerts, (time.perf_counter() - t0) * 1000.0)

    # 4 Continuous neuro feature-vector clones
    for i, (inten, k_cl) in enumerate([("mild", 3), ("moderate", 8), ("moderate", 14), ("severe", 22)]):
        X_tr = _make_neuro_matrix(rng, 90, d=8)
        X_te = _make_neuro_matrix(rng, 40, d=8)
        X_te[:k_cl] = X_tr[:k_cl] + rng.uniform(-1e-11, 1e-11, size=(k_cl, 8))
        hdrs = [f"psd_ch{j}" for j in range(8)] + ["label"]
        t_tr = TableData("train_psd", hdrs, [[*X_tr[r].tolist(), int(rng.integers(0, 2))] for r in range(90)])
        t_te = TableData("test_psd", hdrs, [[*X_te[r].tolist(), int(rng.integers(0, 2))] for r in range(40)])
        t0 = time.perf_counter()
        alerts = audit_npe_split_tables(t_tr, t_te)
        _rec(f"NPE001_fault_clone_{i:02d}", True, inten, "neuro_feature_clones", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Python AST faults
    fault_n1_py = [
        ("mild", "unused_gkf_import", "import mne\nfrom sklearn.model_selection import GroupKFold, train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(epochs.get_data(), y, test_size=0.2)\n"),
        ("mild", "cv_int_no_groups", "import mne\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(clf, X_epochs, y, cv=5)\n"),
        ("mild", "shuffle_split_eeg", "import mne\nfrom sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(X_eeg, y):\n    pass\n"),
        ("mild", "gridsearch_cv_int_fmri", "import nilearn\nfrom sklearn.model_selection import GridSearchCV\ngs = GridSearchCV(clf, param_grid, cv=5)\ngs.fit(X_bold, y)\n"),
        ("moderate", "mne_tts_epochs", "import mne\nfrom sklearn.model_selection import train_test_split\nsubject_id = meta['subject_id']\nX_tr, X_te, y_tr, y_te = train_test_split(X_epochs, y, test_size=0.2)\n"),
        ("moderate", "braindecode_kfold_windows", "import braindecode\nfrom sklearn.model_selection import KFold\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(windows_ds, y):\n    pass\n"),
        ("moderate", "nilearn_skf_trs", "import nilearn\nfrom sklearn.model_selection import StratifiedKFold\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(fmri_trs, labels):\n    pass\n"),
        ("moderate", "psych_trials_sss", "import pandas as pd\nfrom sklearn.model_selection import StratifiedShuffleSplit\nsub_id = df['subject_id']\ntrial_id = df['trial_id']\nsss = StratifiedShuffleSplit(n_splits=5)\nfor tr, te in sss.split(X, y):\n    pass\n"),
        ("severe", "stratify_by_subject_bug", "import mne\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(X_eeg, y, stratify=df['subject_id'], test_size=0.2)\n"),
        ("severe", "torch_random_split_eeg", "import braindecode\nfrom torch.utils.data import random_split\nsubject_id = meta['subject_id']\ntr_ds, te_ds = random_split(eeg_windows_dataset, [800, 200])\n"),
        ("severe", "repeated_skf_bold", "import nibabel as nib\nfrom sklearn.model_selection import RepeatedStratifiedKFold\nparticipant_id = df['participant_id']\nrskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3)\nfor tr, te in rskf.split(bold_trs, y):\n    pass\n"),
        ("severe", "session_window_kfold", "import pandas as pd\nfrom sklearn.model_selection import KFold\nsub_id = df['sub_id']\nsession_id = df['session_id']\nkf = KFold(n_splits=10)\nfor tr, te in kf.split(df[feats]):\n    pass\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n1_py):
        doc = CodeDocument(f"fault_n1_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_fault_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 9 R faults
    fault_n1_r = [
        ("mild", "r_createDataPartition_eeg", "library(eegUtils)\nlibrary(caret)\nidx <- createDataPartition(eeg_df$label, p = 0.8, list = FALSE)\n"),
        ("mild", "r_createFolds_fmri", "library(caret)\nsubject_id <- fmri_df$subject_id\nfolds <- createFolds(fmri_df$condition, k = 5)\n"),
        ("mild", "r_mc_cv_bold", "library(rsample)\nparticipant_id <- bold_df$participant_id\nsplits <- mc_cv(bold_df, prop = 0.8)\n"),
        ("moderate", "r_initial_split_trials", "library(rsample)\nsubject_id <- trials_df$subject_id\ntrial_id <- trials_df$trial_id\nsp <- initial_split(trials_df, prop = 0.8)\n"),
        ("moderate", "r_vfold_cv_epochs", "library(rsample)\nsubject_id <- eeg_epochs$subject_id\nfolds <- vfold_cv(eeg_epochs, v = 5)\n"),
        ("moderate", "r_sample_nrow_eeg", "library(eegUtils)\nsubject_id <- eeg_df$subject_id\ntrain_idx <- sample(1:nrow(eeg_df), 0.8 * nrow(eeg_df))\ntrain_df <- eeg_df[train_idx, ]\n"),
        ("severe", "r_sample_split_erp", "library(caTools)\nsubject_id <- erp_df$subject_id\nepoch_id <- erp_df$epoch_id\nspl <- sample.split(erp_df$label, SplitRatio = 0.8)\n"),
        ("severe", "r_createMultiFolds_eeg", "library(eegUtils)\nlibrary(caret)\nparticipant_id <- eeg_df$participant_id\nfolds <- createMultiFolds(eeg_df$class, k = 10, times = 5)\n"),
        ("severe", "r_sample_int_windows", "library(randomForest)\nsubject_id <- win_df$subject_id\nwindow_id <- win_df$window_id\ntr_idx <- sample.int(nrow(win_df), size = 400)\nfit <- randomForest(label ~ ., data = win_df[tr_idx, ])\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n1_r):
        doc = CodeDocument(f"fault_n1_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 9 MATLAB `.m` faults
    fault_n1_m = [
        ("mild", "m_cvpart_holdout_eeg", "EEG = pop_loadset('all_subs.set');\ncv = cvpartition(y_labels, 'HoldOut', 0.2);\nmdl = fitcsvm(X_eeg(training(cv), :), y_labels(training(cv)));\n"),
        ("mild", "m_cvpart_kfold_ft", "data = ft_preprocessing(cfg, raw_eeg);\ncv = cvpartition(size(X_trials, 1), 'KFold', 5);\nmdl = fitcdiscr(X_trials, y, 'CVPartition', cv);\n"),
        ("mild", "m_cvpart_leaveout_tr", "spm('defaults', 'FMRI');\ncv = cvpartition(n_trs, 'LeaveOut');\nmdl = fitcsvm(bold_mat, y, 'CVPartition', cv);\n"),
        ("moderate", "m_crossvalind_kfold", "subject_id = meta.subject_id;\nindices = crossvalind('Kfold', y_eeg, 5);\nmdl = fitcensemble(X_eeg(indices~=1, :), y_eeg(indices~=1));\n"),
        ("moderate", "m_crossvalind_holdout", "participant_id = meta.participant_id;\n[train, test] = crossvalind('HoldOut', n_epochs, 0.2);\nmdl = fitcsvm(X_eeg(train, :), y(train));\n"),
        ("moderate", "m_randperm_epochs", "EEG = pop_loadset('motor_imagery.set');\nsubject_id = meta.subject_id;\nidx = randperm(size(X_eeg, 1));\nX_train = X_eeg(idx(1:400), :);\nmdl = fitcsvm(X_train, y(idx(1:400)));\n"),
        ("severe", "m_randperm_n_trials", "subject_id = subj_vec;\norder = randperm(n_trials);\nX_train = X_erp(order(1:300), :);\nX_test = X_erp(order(301:end), :);\nmdl = fitcdiscr(X_train, y_train);\n"),
        ("severe", "m_spm_cvpart_multiline", "spm('defaults', 'FMRI');\nsubject_id = run_table.subject_id;\ncv = cvpartition(y_bold, ...\n  'KFold', 10);\nmdl = fitcsvm(X_bold, y_bold, 'CVPartition', cv);\n"),
        ("severe", "m_bci_cvpart_holdout", "subject_id = bci_data.subject_id;\ncv = cvpartition(y_bci, 'HoldOut', 0.25);\nmdl = fitcsvm(X_bci(training(cv), :), y_bci(training(cv)));\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n1_m):
        doc = CodeDocument(f"fault_n1_{i:02d}.m", "matlab", src)
        t0 = time.perf_counter()
        alerts = check_npe001_code(doc)
        _rec(f"NPE001_fault_m_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 2: NPE-002 (Pre-Split Global Preprocessing / CSP·ICA·PCA·FA & Test Early Stopping)
# =============================================================================
def run_npe002_benchmark() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        r_alerts = [a for a in alerts if a.rule_id == "NPE-002"]
        records.append(
            {
                "module": "NPE-002",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(r_alerts) > 0,
                "n_alerts": len(r_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in r_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Hard Clean Negative Controls ---
    clean_n2_py = [
        ("pipeline_csp_lda", "from mne.decoding import CSP\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.discriminant_analysis import LinearDiscriminantAnalysis\nfrom sklearn.model_selection import cross_val_score, GroupKFold\npipe = Pipeline([('csp', CSP(n_components=4)), ('lda', LinearDiscriminantAnalysis())])\nscores = cross_val_score(pipe, X_eeg, y, cv=GroupKFold(5), groups=subs)\n"),
        ("make_pipeline_scaler_pca", "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.decomposition import PCA\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import cross_val_score\npipe = make_pipeline(StandardScaler(), PCA(15), LogisticRegression())\nscores = cross_val_score(pipe, X_fmri, y, cv=5)\n"),
        ("column_transformer_clean", "from sklearn.compose import ColumnTransformer\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.pipeline import Pipeline\nct = ColumnTransformer([('num', Pipeline([('imp', SimpleImputer()), ('sc', StandardScaler())]), cols)])\npipe = Pipeline([('prep', ct), ('clf', clf)])\n"),
        ("fold_internal_csp", "from mne.decoding import CSP\nfrom sklearn.model_selection import GroupKFold\nfor tr, te in GroupKFold(5).split(X_eeg, y, groups=subs):\n    csp = CSP(n_components=6)\n    X_tr = csp.fit_transform(X_eeg[tr], y[tr])\n    X_te = csp.transform(X_eeg[te])\n"),
        ("fold_internal_pca_scaler", "from sklearn.preprocessing import StandardScaler\nfrom sklearn.decomposition import PCA\nfor tr, te in gkf.split(X, y, groups=subs):\n    sc = StandardScaler()\n    X_tr = sc.fit_transform(X[tr])\n    X_te = sc.transform(X[te])\n    pca = PCA(10)\n    X_tr = pca.fit_transform(X_tr)\n    X_te = pca.transform(X_te)\n"),
        ("fold_internal_factor_analysis", "from sklearn.decomposition import FactorAnalysis\nfor tr, te in gkf.split(X_items, y, groups=subs):\n    fa = FactorAnalysis(n_components=5)\n    F_tr = fa.fit_transform(X_items[tr])\n    F_te = fa.transform(X_items[te])\n"),
        ("fold_internal_selectkbest", "from sklearn.feature_selection import SelectKBest\nfor tr, te in gkf.split(X_bold, y, groups=subs):\n    sel = SelectKBest(k=50)\n    X_tr = sel.fit_transform(X_bold[tr], y[tr])\n    X_te = sel.transform(X_bold[te])\n"),
        ("post_split_scaler_transform", "from sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import train_test_split\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)\n"),
        ("post_split_ica_transform", "from sklearn.decomposition import FastICA\nX_train, X_test, y_train, y_test = train_test_split(X_fmri, y, test_size=0.2)\nica = FastICA(n_components=20)\nX_train = ica.fit_transform(X_train)\nX_test = ica.transform(X_test)\n"),
        ("unsupervised_mne_filter_ica", "import mne\nraw = mne.io.read_raw_fif('sub01_raw.fif', preload=True)\nraw.filter(1., 40.)\nraw.notch_filter(50.)\nica = mne.preprocessing.ICA(n_components=15)\nica.fit(raw)\neog_inds, _ = ica.find_bads_eog(raw)\nica.exclude = eog_inds\nica.apply(raw)\n"),
        ("per_subject_loop_ica_clean", "import mne\nfrom sklearn.model_selection import GroupKFold\nfor sub in subjects:\n    raw = mne.io.read_raw_fif(f'{sub}_raw.fif', preload=True)\n    raw.filter(1., 40.)\n    ica = mne.preprocessing.ICA(n_components=15)\n    ica.fit(raw)\n    ica.apply(raw)\nfor tr, te in GroupKFold(5).split(X_epochs, y, groups=subs):\n    pass\n"),
        ("single_rec_eog_ica_then_split", "import mne\nfrom sklearn.model_selection import GroupKFold\nraw = mne.io.read_raw_fif('rec.fif', preload=True)\nraw.filter(1., 40.)\nica = mne.preprocessing.ICA(n_components=15)\nica.fit(raw)\neog_idx, _ = ica.find_bads_eog(raw)\nica.exclude = eog_idx\nica.apply(raw)\nfor tr, te in GroupKFold(5).split(X_epochs, y, groups=runs):\n    pass\n"),
        ("unsupervised_exploratory_efa", "from sklearn.decomposition import FactorAnalysis\nfa = FactorAnalysis(n_components=5)\nscores = fa.fit_transform(X_likert)\nprint(fa.components_)\n"),
        ("unsupervised_pca_plot", "from sklearn.decomposition import PCA\nimport matplotlib.pyplot as plt\nZ = PCA(n_components=2).fit_transform(X_bold)\nplt.scatter(Z[:, 0], Z[:, 1])\n"),
        ("deterministic_bandpass_baseline", "import mne\nfrom sklearn.model_selection import GroupKFold\nraw.filter(8., 30.)\nepochs = mne.Epochs(raw, events, baseline=(-0.2, 0.0))\nfor tr, te in GroupKFold(5).split(epochs.get_data(), y, groups=subs):\n    pass\n"),
        ("clean_keras_val_data", "model.fit(X_train, y_train, validation_data=(X_val, y_val), callbacks=[EarlyStopping(patience=5)])\n"),
        ("clean_xgb_val_eval_set", "clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=15)\n"),
        ("clean_val_gated_loop_logging_test", "best_val_acc = 0.0\nfor ep in range(50):\n    val_acc = evaluate(model, val_loader)\n    test_acc = evaluate(model, test_loader)\n    if val_acc > best_val_acc:\n        best_val_acc = val_acc\n        reported_test = test_acc\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("clean_optuna_val_objective", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return accuracy_score(y_val, train_eegnet(X_train, y_train, lr).predict(X_val))\n"),
        ("dead_code_presplit_csp", "from mne.decoding import CSP\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_c = CSP(4).fit_transform(X, y)\n    X_tr, X_te = train_test_split(X_c)\n"),
    ]
    for i, (st, src) in enumerate(clean_n2_py):
        doc = CodeDocument(f"clean_n2_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    clean_n2_r = [
        ("r_unsupervised_efa", "library(psych)\nres <- psych::fa(bfi_items, nfactors = 5, rotate = 'oblimin')\nprint(res$loadings)\n"),
        ("r_unsupervised_factanal", "res <- factanal(survey_mat, factors = 3, scores = 'regression')\nsummary(res)\n"),
        ("r_unsupervised_prcomp", "pc <- prcomp(fmri_roi, scale. = TRUE)\nbiplot(pc)\n"),
        ("r_recipes_workflow", "library(recipes)\nlibrary(rsample)\nrec <- recipe(label ~ ., data = train_df) %>% step_normalize(all_predictors()) %>% step_pca(all_predictors(), num_comp = 10)\n"),
        ("r_caret_train_preprocess", "library(caret)\nfit <- train(label ~ ., data = eeg_df, method = 'lda', preProcess = c('center', 'scale', 'pca'), trControl = trainControl(method = 'cv'))\n"),
        ("r_post_split_preprocess", "library(caret)\nidx <- groupKFold(df$subject_id, k = 5)\npp <- preProcess(train_df, method = c('center', 'scale'))\ntrain_s <- predict(pp, train_df)\ntest_s <- predict(pp, test_df)\n"),
        ("r_scale_test_with_train_attrs", "X_train_s <- scale(X_train)\nX_test_s <- scale(X_test, center = attr(X_train_s, 'scaled:center'), scale = attr(X_train_s, 'scaled:scale'))\n"),
        ("r_inside_fold_prcomp", "library(caret)\nfor (fold in 1:5) {\n  pc <- prcomp(X[tr_idx, ])\n  X_te_pc <- predict(pc, X[te_idx, ])\n}\n"),
        ("r_inside_fold_preprocess", "for (k in seq_along(folds)) {\n  pp <- preProcess(df[folds[[k]], ])\n  tr <- predict(pp, df[folds[[k]], ])\n}\n"),
        ("r_clean_keras_val", "library(keras)\nhist <- fit(model, X_train, y_train, epochs = 30, validation_data = list(X_val, y_val))\n"),
        ("r_clean_xgb_val", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 100, watchlist = list(val = dval), early_stopping_rounds = 10)\n"),
        ("r_clean_val_gated_loop", "best_val_acc <- 0\nfor (ep in 1:40) {\n  if (val_acc > best_val_acc) {\n    best_val_acc <- val_acc\n    saveRDS(model, 'best.rds')\n  }\n}\n"),
        ("r_ggplot_scale_color", "library(ggplot2)\nggplot(df, aes(x, y, col = g)) + geom_point() + scale_color_viridis_d()\n"),
        ("r_commented_presplit", "# X_s <- scale(X)\n# idx <- createDataPartition(y, p = 0.8)\nprint('clean')\n"),
        ("r_dead_if_false", "library(caret)\nif (FALSE) {\n  X_pc <- prcomp(X)$x\n  idx <- createDataPartition(y, p = 0.8)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_n2_r):
        doc = CodeDocument(f"clean_n2_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    clean_n2_m = [
        ("m_unsupervised_eeglab_ica", "EEG = pop_loadset('sub01.set');\nEEG = pop_eegfiltnew(EEG, 1, 40);\nEEG = pop_runica(EEG, 'icatype', 'runica');\nEEG = pop_iclabel(EEG, 'default');\n"),
        ("m_unsupervised_fieldtrip_ica", "cfg = []; cfg.method = 'runica';\ncomp = ft_componentanalysis(cfg, data_eeg);\nft_topoplotIC(cfg, comp);\n"),
        ("m_unsupervised_pca_eda", "[coeff, score] = pca(X_bold);\nscatter(score(:,1), score(:,2));\n"),
        ("m_unsupervised_factoran", "[loadings, specVar] = factoran(X_likert, 4);\n"),
        ("m_per_subject_loop_pop_runica", "for s = 1:length(subjects)\n  EEG = pop_loadset(subjects{s});\n  EEG = pop_runica(EEG, 'icatype', 'runica');\nend\ncv = cvpartition(length(subjects), 'HoldOut', 0.2);\n"),
        ("m_inside_cv_fold_pca", "cv = cvpartition(length(unique_subs), 'KFold', 5);\nfor k = 1:cv.NumTestSets\n  X_tr = X(training(cv, k), :);\n  [coeff, score_tr, ~, ~, ~, mu] = pca(X_tr);\n  score_te = (X(test(cv, k), :) - mu) * coeff;\n  mdl = fitcsvm(score_tr, y(training(cv, k)));\nend\n"),
        ("m_inside_cv_fold_normalize", "for k = 1:cv.NumTestSets\n  [X_tr, C, S] = normalize(X(training(cv, k), :));\n  X_te = normalize(X(test(cv, k), :), 'center', C, 'scale', S);\n  mdl = fitcdiscr(X_tr, y(training(cv, k)));\nend\n"),
        ("m_post_split_normalize_train_stats", "[X_train, C, S] = normalize(X_train);\nX_test = normalize(X_test, 'center', C, 'scale', S);\nmdl = fitcsvm(X_train, y_train);\n"),
        ("m_post_split_pca_train_only", "[coeff, score_tr, ~, ~, ~, mu] = pca(X_train);\nscore_te = (X_test - mu) * coeff;\nmdl = fitcsvm(score_tr, y_train);\n"),
        ("m_clean_training_options_val", "opts = trainingOptions('adam', 'MaxEpochs', 30, 'ValidationData', {X_val, y_val});\nnet = trainNetwork(X_train, y_train, layers, opts);\n"),
        ("m_clean_training_options_valds", "opts = trainingOptions('sgdm', 'ValidationData', valDS, 'ValidationPatience', 5);\nnet = trainNetwork(trainDS, layers, opts);\n"),
        ("m_deterministic_filter_only", "EEG = pop_eegfiltnew(EEG, 8, 30);\ncv = cvpartition(length(unique_subs), 'HoldOut', 0.2);\nmdl = fitcsvm(X_train, y_train);\n"),
        ("m_commented_presplit_pca", "% [coeff, X_pca] = pca(X);\n% mdl = fitcsvm(X_pca, y);\nEEG = pop_loadset('s1.set');\n"),
        ("m_block_comment_runica", "%{\nX_ica = runica(X);\nmdl = fitcsvm(X_ica, y);\n%}\nEEG = pop_loadset('s1.set');\n"),
        ("m_dead_if_false_pca", "if false\n  X_pca = pca(X);\n  mdl = fitcsvm(X_pca, y);\nend\n"),
    ]
    for i, (st, src) in enumerate(clean_n2_m):
        doc = CodeDocument(f"clean_n2_{i:02d}.m", "matlab", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_clean_m_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Defective Cases (17 mild, 17 moderate, 16 severe) ---
    fault_n2_py = [
        ("mild", "presplit_standard_scaler", "from sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import GroupKFold\nX_s = StandardScaler().fit_transform(X_eeg)\nfor tr, te in GroupKFold(5).split(X_s, y, groups=subs):\n    pass\n"),
        ("mild", "presplit_minmax_separate_fit", "from sklearn.preprocessing import MinMaxScaler\nfrom sklearn.model_selection import train_test_split\nsc = MinMaxScaler()\nsc.fit(X_bold)\nX_tr, X_te = train_test_split(X_bold, test_size=0.2)\nX_tr = sc.transform(X_tr)\n"),
        ("mild", "presplit_robust_scaler", "from sklearn.preprocessing import RobustScaler\nfrom sklearn.model_selection import cross_val_score\nX_r = RobustScaler().fit_transform(X_psych)\nscores = cross_val_score(clf, X_r, y, cv=5)\n"),
        ("mild", "presplit_simple_imputer", "from sklearn.impute import SimpleImputer\nfrom sklearn.model_selection import train_test_split\nX_imp = SimpleImputer().fit_transform(X_survey)\nX_tr, X_te = train_test_split(X_imp, test_size=0.2)\n"),
        ("mild", "presplit_manual_zscore", "from sklearn.model_selection import GroupKFold\nX_norm = (X_eeg - X_eeg.mean(axis=0)) / X_eeg.std(axis=0)\nfor tr, te in GroupKFold(5).split(X_norm, y, groups=subs):\n    pass\n"),
        ("mild", "presplit_pca_full", "from sklearn.decomposition import PCA\nfrom sklearn.model_selection import GroupKFold\nX_pca = PCA(n_components=15).fit_transform(X_fmri)\nfor tr, te in GroupKFold(5).split(X_pca, y, groups=subs):\n    pass\n"),
        ("moderate", "presplit_csp_full", "from mne.decoding import CSP\nfrom sklearn.model_selection import cross_val_score, GroupKFold\ncsp = CSP(n_components=4)\nX_csp = csp.fit_transform(X_eeg, y)\nscores = cross_val_score(lda, X_csp, y, cv=GroupKFold(5), groups=subs)\n"),
        ("moderate", "presplit_fastica_full", "from sklearn.decomposition import FastICA\nfrom sklearn.model_selection import GroupKFold\nica = FastICA(n_components=20)\nX_ica = ica.fit_transform(X_bold)\nfor tr, te in GroupKFold(5).split(X_ica, y, groups=subs):\n    pass\n"),
        ("moderate", "presplit_mne_ica_pooled", "import mne\nfrom sklearn.model_selection import GroupKFold\nica = mne.preprocessing.ICA(n_components=15)\nica.fit(all_epochs)\nX_tr, X_te = train_test_split(all_epochs, test_size=0.2)\nX_tr = ica.transform(X_tr)\n"),
        ("moderate", "presplit_factor_analysis", "from sklearn.decomposition import FactorAnalysis\nfrom sklearn.model_selection import train_test_split\nfa = FactorAnalysis(n_components=5)\nF_scores = fa.fit_transform(X_items)\nX_tr, X_te, y_tr, y_te = train_test_split(F_scores, y, test_size=0.2)\n"),
        ("moderate", "presplit_factor_analyzer", "from factor_analyzer import FactorAnalyzer\nfrom sklearn.model_selection import cross_val_score\nfa = FactorAnalyzer(n_factors=4)\nX_f = fa.fit_transform(X_likert)\nscores = cross_val_score(clf, X_f, y, cv=5)\n"),
        ("moderate", "presplit_selectkbest", "from sklearn.feature_selection import SelectKBest\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nX_sel = SelectKBest(k=30).fit_transform(X_voxels, y)\nscores = cross_val_score(svm, X_sel, y, cv=GroupKFold(5), groups=subs)\n"),
        ("moderate", "presplit_selectfrommodel", "from sklearn.feature_selection import SelectFromModel\nfrom sklearn.model_selection import GroupKFold\nX_sel = SelectFromModel(lasso).fit_transform(X_conn, y)\nfor tr, te in GroupKFold(5).split(X_sel, y, groups=subs):\n    pass\n"),
        ("moderate", "presplit_rfe", "from sklearn.feature_selection import RFE\nfrom sklearn.model_selection import cross_val_score\nX_rfe = RFE(svc, n_features_to_select=20).fit_transform(X_eeg, y)\nscores = cross_val_score(svc, X_rfe, y, cv=5)\n"),
        ("moderate", "presplit_canica_nilearn", "from nilearn.decomposition import CanICA\nfrom sklearn.model_selection import GroupKFold\nX_ica = CanICA(n_components=20).fit_transform(fmri_imgs)\nfor tr, te in GroupKFold(5).split(X_ica, y, groups=subs):\n    pass\n"),
        ("severe", "direct_scaler_fit_test", "from sklearn.preprocessing import StandardScaler\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.fit_transform(X_test)\n"),
        ("severe", "direct_csp_fit_test", "from mne.decoding import CSP\ncsp = CSP(n_components=4)\nX_tr = csp.fit_transform(X_train, y_train)\nX_te = csp.fit_transform(X_test, y_test)\n"),
        ("severe", "keras_validation_data_test", "model.fit(X_train, y_train, validation_data=(X_test, y_test), callbacks=[EarlyStopping(patience=10)])\n"),
        ("severe", "xgb_eval_set_test", "clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n"),
        ("severe", "val_equals_test_alias", "X_val = X_test\ny_val = y_test\n"),
        ("severe", "test_gated_checkpoint_loop", "best_test_acc = 0.0\nfor ep in range(80):\n    test_acc = evaluate(eegnet, test_loader)\n    if test_acc > best_test_acc:\n        best_test_acc = test_acc\n        torch.save(eegnet.state_dict(), 'best_eegnet.pt')\n"),
        ("severe", "optuna_test_objective", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return accuracy_score(y_test, fit_eeg(X_train, y_train, lr).predict(X_test))\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n2_py):
        doc = CodeDocument(f"fault_n2_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_fault_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    fault_n2_r = [
        ("mild", "r_presplit_prcomp", "library(caret)\nX_pc <- prcomp(X_eeg, scale. = TRUE)$x\nidx <- groupKFold(subs, k = 5)\nfit <- train(X_pc, y, method = 'lda')\n"),
        ("mild", "r_presplit_scale", "library(glmnet)\nX_s <- scale(X_fmri)\ncv_fit <- cv.glmnet(X_s, y, family = 'binomial')\n"),
        ("mild", "r_presplit_preprocess", "library(caret)\nlibrary(rsample)\npp <- preProcess(df_psych, method = c('center', 'scale'))\ndf_s <- predict(pp, df_psych)\nsp <- group_initial_split(df_s, group = subject_id)\n"),
        ("mild", "r_presplit_princomp", "library(caret)\npc <- princomp(X_bold)$scores\nfolds <- groupKFold(subs, k = 5)\nfit <- train(pc, y, method = 'rf')\n"),
        ("moderate", "r_presplit_psych_fa", "library(psych)\nlibrary(caret)\nf_res <- psych::fa(items_df, nfactors = 5, scores = 'regression')\nidx <- createDataPartition(y, p = 0.8)\nfit <- train(f_res$scores[idx, ], y[idx])\n"),
        ("moderate", "r_presplit_factanal", "library(rsample)\nfa_out <- factanal(likert_mat, factors = 3, scores = 'regression')\nsp <- initial_split(data.frame(fa_out$scores, y))\n"),
        ("moderate", "r_presplit_fastica", "library(fastICA)\nlibrary(caret)\nica_out <- fastICA(X_eeg, n.comp = 10)\nfolds <- groupKFold(subs, k = 5)\nfit <- train(ica_out$S, y, method = 'svmLinear')\n"),
        ("moderate", "r_direct_prcomp_test", "pc_tr <- prcomp(X_train)\npc_te <- prcomp(X_test)\n"),
        ("moderate", "r_direct_preprocess_test", "library(caret)\npp_tr <- preProcess(train_df)\npp_te <- preProcess(test_df)\n"),
        ("severe", "r_direct_scale_test", "X_train <- scale(X_train)\nX_test <- scale(X_test)\n"),
        ("severe", "r_keras_val_test", "library(keras)\nhist <- fit(model, X_train, y_train, epochs = 50, validation_data = list(X_test, y_test))\n"),
        ("severe", "r_xgb_watchlist_test", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 200, watchlist = list(test = dtest), early_stopping_rounds = 20)\n"),
        ("severe", "r_val_equals_test", "X_val <- X_test\ny_val <- y_test\n"),
        ("severe", "r_test_gated_loop", "best_test_acc <- 0\nfor (ep in 1:50) {\n  if (test_acc > best_test_acc) {\n    best_test_acc <- test_acc\n    saveRDS(model, 'best_eeg.rds')\n  }\n}\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n2_r):
        doc = CodeDocument(f"fault_n2_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    fault_n2_m = [
        ("mild", "m_presplit_pca", "[coeff, score] = pca(X_eeg);\ncv = cvpartition(length(unique_subs), 'HoldOut', 0.2);\nmdl = fitcsvm(score(tr_idx, :), y(tr_idx));\n"),
        ("mild", "m_presplit_zscore", "X_z = zscore(X_fmri);\ncv = cvpartition(length(unique_subs), 'KFold', 5);\nmdl = fitcsvm(X_z, y, 'CVPartition', cv);\n"),
        ("mild", "m_presplit_normalize", "X_n = normalize(X_erp);\nmdl = crossval(fitcdiscr(X_n, y));\n"),
        ("mild", "m_presplit_factoran", "[L, psi, T, stats, F] = factoran(X_psych, 4);\ncv = cvpartition(y, 'HoldOut', 0.2);\nmdl = fitcdiscr(F(training(cv), :), y(training(cv)));\n"),
        ("moderate", "m_presplit_runica", "[weights, sphere] = runica(X_eeg');\nX_ic = weights * sphere * X_eeg';\ncv = cvpartition(length(unique_subs), 'KFold', 5);\nmdl = fitcsvm(X_ic', y);\n"),
        ("moderate", "m_presplit_pop_runica", "ALL_EEG = pop_runica(ALL_EEG, 'icatype', 'runica');\nmdl = fitcdiscr(ALL_EEG.icaact', y);\n"),
        ("moderate", "m_presplit_fastica", "icasig = fastica(X_bold');\ncv = cvpartition(y, 'KFold', 5);\nmdl = fitcensemble(icasig', y);\n"),
        ("moderate", "m_presplit_csp", "W = train_csp(X_eeg, y);\nX_csp = apply_csp(W, X_eeg);\ncv = cvpartition(y, 'KFold', 5);\nmdl = fitcdiscr(X_csp, y);\n"),
        ("moderate", "m_direct_pca_test", "[~, score_tr] = pca(X_train);\n[~, score_te] = pca(X_test);\n"),
        ("severe", "m_direct_zscore_test", "X_train = zscore(X_train);\nX_test = zscore(X_test);\n"),
        ("severe", "m_direct_normalize_test", "X_train = normalize(X_train);\nX_test = normalize(X_test);\n"),
        ("severe", "m_direct_runica_test", "W_tr = runica(X_train');\nW_te = runica(X_test');\n"),
        ("severe", "m_valdata_test_cell", "opts = trainingOptions('adam', 'MaxEpochs', 40, 'ValidationData', {X_test, y_test});\nnet = trainNetwork(X_train, y_train, layers, opts);\n"),
        ("severe", "m_valdata_test_ds", "opts = trainingOptions('adam', 'ValidationData', testDS, 'ValidationPatience', 5);\nnet = trainNetwork(trainDS, layers, opts);\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n2_m):
        doc = CodeDocument(f"fault_n2_{i:02d}.m", "matlab", src)
        t0 = time.perf_counter()
        alerts = check_npe002_code(doc)
        _rec(f"NPE002_fault_m_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 3: NPE-003 (Psych & Social Science Statistical Arithmetic: GRIM/GRIMMER/statcheck)
# =============================================================================
def run_npe003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        r_alerts = [a for a in alerts if a.rule_id == "NPE-003"]
        records.append(
            {
                "module": "NPE-003",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(r_alerts) > 0,
                "n_alerts": len(r_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in r_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Hard Clean Negative Controls ---
    # 12 True integer Likert/count GRIM+GRIMMER tables (sample N-1 SD, pop N SD, half-up & half-to-even ties!)
    for i in range(12):
        if i < 5:
            # Sample SD (ddof=1) from genuine integer Likert 1-7 data
            n_val = int(rng.integers(8, 65))
            vals = rng.integers(1, 8, size=n_val)
            m_str = f"{float(np.mean(vals)):.2f}"
            sd_str = f"{float(np.std(vals, ddof=1)):.2f}"
            tbl = TableData(
                f"likert_sample_sd_{i}",
                ["condition", "n", "likert_mean", "sd"],
                [["Treatment", n_val, float(m_str), float(sd_str)]],
                raw_rows=[["Treatment", str(n_val), m_str, sd_str]],
            )
            st = "valid_likert_sample_sd"
        elif i < 9:
            # Population SD (ddof=0) from genuine integer 1-5 counts
            n_val = int(rng.integers(6, 50))
            vals = rng.integers(1, 6, size=n_val)
            m_str = f"{float(np.mean(vals)):.2f}"
            sd_str = f"{float(np.std(vals, ddof=0)):.2f}"
            tbl = TableData(
                f"likert_pop_sd_{i}",
                ["group", "n", "rating_mean", "sd"],
                [["Control", n_val, float(m_str), float(sd_str)]],
                raw_rows=[["Control", str(n_val), m_str, sd_str]],
            )
            st = "valid_likert_population_sd"
        elif i == 9:
            # Exact half-to-even tie: N=40, S=137 => 3.425 rounded to 3.42
            tbl = TableData("tie_even", ["n", "likert_mean"], [[40, 3.42]], raw_rows=[["40", "3.42"]])
            st = "grim_half_to_even_tie"
        elif i == 10:
            # Exact half-up tie: N=40, S=137 => 3.425 rounded to 3.43
            tbl = TableData("tie_up", ["n", "likert_mean"], [[40, 3.43]], raw_rows=[["40", "3.43"]])
            st = "grim_half_up_tie"
        else:
            # N=10, M=3.00, pop SD = sqrt(2/10) = 0.4472 -> 0.45 (valid under N denominator!)
            tbl = TableData("pop_sd_edge", ["n", "likert_mean", "sd"], [[10, 3.00, 0.45]], raw_rows=[["10", "3.00", "0.45"]])
            st = "grimmer_pop_sd_boundary"
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_clean_grim_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Continuous / RT / EEG / fMRI / multi-item composite / weighted tables (impossible if treated as single-item int!)
    non_int_tables = [
        ("rt_continuous", TableData("rt_results", ["measure", "n", "mean", "sd"], [["Reaction Time (ms)", 12, 3.45, 0.35]], raw_rows=[["Reaction Time (ms)", "12", "3.45", "0.35"]])),
        ("eeg_alpha_power", TableData("eeg_bandpower", ["variable", "n", "mean", "sd"], [["EEG Alpha Power (uV)", 12, 3.45, 0.35]], raw_rows=[["EEG Alpha Power (uV)", "12", "3.45", "0.35"]])),
        ("fmri_bold_psc", TableData("fmri_bold", ["measure", "n", "mean", "sd"], [["BOLD signal change", 15, 4.17, 0.21]], raw_rows=[["BOLD signal change", "15", "4.17", "0.21"]])),
        ("multi_item_col", TableData("subscale", ["n", "n_items", "likert_mean", "sd"], [[12, 5, 3.45, 0.35]], raw_rows=[["12", "5", "3.45", "0.35"]])),
        ("multi_item_caption", TableData("bfi_subscale", ["n", "likert_mean", "sd"], [[12, 3.45, 0.35]], raw_rows=[["12", "3.45", "0.35"]], caption_lines=["Table 1. Multi-item 5-item composite Likert averages."])),
        ("weighted_mean_caption", TableData("survey_weighted", ["n", "likert_mean"], [[12, 3.45]], raw_rows=[["12", "3.45"]], caption_lines=["Post-stratification weighted survey Likert scores."])),
        ("emmean_adjusted", TableData("ancova_emmeans", ["measure", "n", "mean"], [["Estimated marginal mean (Likert)", 12, 3.45]], raw_rows=[["Estimated marginal mean (Likert)", "12", "3.45"]])),
        ("cohens_d_mean", TableData("meta_effects", ["n", "effect_size", "sd"], [[12, 3.45, 0.35]], raw_rows=[["12", "3.45", "0.35"]])),
        ("generic_mean_no_int_ctx", TableData("behavioral_summary", ["n", "mean", "sd"], [[12, 3.45, 0.35]], raw_rows=[["12", "3.45", "0.35"]])),
        ("large_n_over_100", TableData("large_likert", ["n", "likert_mean", "sd"], [[150, 3.45, 0.87]], raw_rows=[["150", "3.45", "0.87"]])),
    ]
    for i, (st, tbl) in enumerate(non_int_tables):
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_clean_nonint_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 14 Exact statcheck-consistent tables (t, F, chi2, r, z, inequalities, 0.000, CSV/XLSX)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(14):
            if i < 3:
                tv = float(np.round(rng.uniform(0.5, 4.0), 2))
                dfv = int(rng.integers(15, 80))
                pv = pvalue_from_t(tv, dfv)
                p_str = f"{pv:.3f}"
                tbl = TableData(f"clean_t_{i}", ["t_stat", "df", "p_value"], [[tv, dfv, float(p_str)]], raw_rows=[[f"{tv:.2f}", str(dfv), p_str]])
                st = "clean_statcheck_t"
            elif i < 6:
                fv = float(np.round(rng.uniform(0.5, 8.0), 2))
                d1, d2 = int(rng.integers(1, 5)), int(rng.integers(20, 90))
                pv = pvalue_from_f(fv, d1, d2)
                p_str = "< 0.001" if pv < 0.001 else f"{pv:.3f}"
                tbl = TableData(f"clean_f_{i}", ["f_stat", "df1", "df2", "p_value"], [[fv, d1, d2, p_str if p_str.startswith("<") else float(p_str)]], raw_rows=[[f"{fv:.2f}", str(d1), str(d2), p_str]])
                st = "clean_statcheck_F"
            elif i < 9:
                cv = float(np.round(rng.uniform(0.3, 12.0), 2))
                dfv = int(rng.integers(1, 6))
                pv = pvalue_from_chi2(cv, dfv)
                p_str = f"{pv:.3f}"
                tbl = TableData(f"clean_chi2_{i}", ["chi2", "df", "p_value"], [[cv, dfv, float(p_str)]], raw_rows=[[f"{cv:.2f}", str(dfv), p_str]])
                st = "clean_statcheck_chi2"
            elif i < 11:
                rv = float(np.round(rng.uniform(-0.7, 0.7), 2))
                n_v = int(rng.integers(25, 90))
                pv = pvalue_from_r(rv, n_v - 2)
                p_str = f"{pv:.3f}"
                tbl = TableData(f"clean_r_{i}", ["pearson_r", "n", "p_value"], [[rv, n_v, float(p_str)]], raw_rows=[[f"{rv:.2f}", str(n_v), p_str]])
                st = "clean_statcheck_r"
            elif i == 11:
                # Valid inequality `< 0.001` when true p = 0.00001
                tbl = TableData("clean_lt", ["t_stat", "df", "p_value"], [[5.20, 40, "< 0.001"]], raw_rows=[["5.20", "40", "< 0.001"]])
                st = "clean_inequality_lt_001"
            elif i == 12:
                # Valid SPSS fixed-decimal `0.000` when true p < 0.0005
                tbl = TableData("clean_spss_zero", ["z_stat", "p_value"], [[4.25, 0.000]], raw_rows=[["4.25", "0.000"]])
                st = "clean_spss_fixed_zero"
            else:
                # XLSX round-trip clean table
                xp = Path(tmp) / "clean_stats.xlsx"
                write_xlsx(xp, {"Results": [["t_stat", "df", "p_value"], [2.23, 10, 0.050], [3.10, 30, 0.004]]})
                tbl = read_tables(xp)[0]
                st = "clean_xlsx_statcheck"
            t0 = time.perf_counter()
            alerts = audit_npe_table_arithmetic(tbl)
            _rec(f"NPE003_clean_sc_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Multiplicity-adjusted & permutation/bootstrap/nonparametric controls (0 FP!)
    adj_tables = [
        ("padj_col", TableData("adj1", ["t_stat", "df", "p_adj"], [[2.50, 30, 0.180]], raw_rows=[["2.50", "30", "0.180"]])),
        ("fdr_col", TableData("adj2", ["t_stat", "df", "fdr"], [[3.10, 40, 0.095]], raw_rows=[["3.10", "40", "0.095"]])),
        ("q_value_col", TableData("adj3", ["f_stat", "df1", "df2", "q_value"], [[5.20, 2, 40, 0.120]], raw_rows=[["5.20", "2", "40", "0.120"]])),
        ("bonferroni_col", TableData("adj4", ["t_stat", "df", "bonferroni_p"], [[2.80, 25, 0.196]], raw_rows=[["2.80", "25", "0.196"]])),
        ("holm_caption", TableData("adj5", ["t_stat", "df", "p_value"], [[2.90, 35, 0.088]], raw_rows=[["2.90", "35", "0.088"]], caption_lines=["P-values are Holm-Bonferroni adjusted for 15 comparisons."])),
        ("permutation_p_col", TableData("perm1", ["t_stat", "df", "perm_p"], [[1.20, 20, 0.012]], raw_rows=[["1.20", "20", "0.012"]])),
        ("bootstrap_method_row", TableData("boot1", ["method", "t_stat", "df", "p_value"], [["Bootstrap (5000 resamples)", 1.30, 20, 0.032]], raw_rows=[["Bootstrap (5000 resamples)", "1.30", "20", "0.032"]])),
        ("spearman_nonparam", TableData("spear1", ["test", "r", "n", "p_value"], [["Spearman rank", 0.35, 14, 0.041]], raw_rows=[["Spearman rank", "0.35", "14", "0.041"]])),
    ]
    for i, (st, tbl) in enumerate(adj_tables):
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_clean_adj_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 One-tailed compatible & clean inline APA strings
    one_tail_tables = [
        ("labeled_one_tailed_t", TableData("ot1", ["test", "t_stat", "df", "p_value"], [["t-test (one-tailed)", 1.725, 20, 0.050]], raw_rows=[["t-test (one-tailed)", "1.725", "20", "0.050"]])),
        ("unlabeled_one_tailed_t", TableData("ot2", ["t_stat", "df", "p_value"], [[1.725, 20, 0.050]], raw_rows=[["1.725", "20", "0.050"]])),
        ("one_tailed_z", TableData("ot3", ["z_stat", "p_value"], [[1.645, 0.050]], raw_rows=[["1.645", "0.050"]])),
        ("one_tailed_r", TableData("ot4", ["pearson_r", "df", "p_value"], [[0.378, 18, 0.050]], raw_rows=[["0.378", "18", "0.050"]])),
        ("inline_apa_clean_t", TableData("apa1", ["study", "result"], [["Exp 1", "t(28) = 2.05, p = 0.050"]])),
        ("inline_apa_clean_f", TableData("apa2", ["study", "result"], [["Exp 2", "F(2, 45) = 3.20, p = 0.050"]])),
    ]
    for i, (st, tbl) in enumerate(one_tail_tables):
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_clean_ot_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Defective Cases (17 mild, 17 moderate, 16 severe) ---
    # 14 GRIM impossible integer-scale / Likert means (incl. XLSX round-trip)
    grim_bad_specs = [
        ("mild", "grim_n12_345", 12, "3.45", "likert_mean", []),
        ("mild", "grim_n15_417", 15, "4.17", "likert_mean", []),
        ("mild", "grim_n25_301", 25, "3.01", "rating_mean", []),
        ("mild", "grim_n20_212", 20, "2.12", "item_mean", []),
        ("mild", "grim_n10_255", 10, "2.55", "count_mean", []),
        ("moderate", "grim_n8_319", 8, "3.19", "likert_mean", []),
        ("moderate", "grim_n16_422", 16, "4.22", "likert_score_mean", []),
        ("moderate", "grim_n18_253", 18, "2.53", "rating_mean", []),
        ("moderate", "grim_n14_333", 14, "3.33", "integer_mean", []),
        ("moderate", "grim_caption_generic_mean", 12, "3.45", "mean", ["Table 2. Single-item 1-7 Likert rating scale."]),
        ("severe", "grim_n5_231", 5, "2.31", "likert_mean", []),
        ("severe", "grim_n4_312", 4, "3.12", "likert_mean", []),
        ("severe", "grim_n7_450", 7, "4.50", "count_mean", []),
        ("severe", "grim_xlsx_roundtrip", 12, "3.45", "likert_mean", []),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for i, (inten, st, nv, m_s, col_n, caps) in enumerate(grim_bad_specs):
            t0 = time.perf_counter()
            if st == "grim_xlsx_roundtrip":
                xp = Path(tmp) / "grim_bad.xlsx"
                write_xlsx(xp, {"Likert": [["condition", "n", "likert_mean"], ["A", nv, float(m_s)]]})
                tbl = read_tables(xp)[0]
            else:
                tbl = TableData(st, ["n", col_n], [[nv, float(m_s)]], raw_rows=[[str(nv), m_s]], caption_lines=caps)
            alerts = audit_npe_table_arithmetic(tbl)
            _rec(f"NPE003_fault_grim_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 GRIMMER impossible SDs (where GRIM passes!)
    grimmer_bad_specs = [
        ("mild", "grimmer_parity_n10_033", 10, "3.00", "0.33"),
        ("mild", "grimmer_gap_n10_035", 10, "3.00", "0.35"),
        ("mild", "grimmer_gap_n12_025", 12, "3.00", "0.25"),
        ("moderate", "grimmer_parity_n8_036", 8, "4.00", "0.36"),
        ("moderate", "grimmer_below_min_n10_010", 10, "3.10", "0.10"),
        ("moderate", "grimmer_below_min_n12_012", 12, "3.25", "0.12"),
        ("moderate", "grimmer_n2_non_square", 2, "3.00", "0.75"),
        ("severe", "grimmer_zero_sd_nonint_mean", 10, "3.10", "0.00"),
        ("severe", "grimmer_zero_sd_n8_350", 8, "3.50", "0.00"),
        ("severe", "grimmer_tiny_sd_n6_350", 6, "3.50", "0.15"),
    ]
    for i, (inten, st, nv, m_s, sd_s) in enumerate(grimmer_bad_specs):
        tbl = TableData(st, ["n", "likert_mean", "sd"], [[nv, float(m_s), float(sd_s)]], raw_rows=[[str(nv), m_s, sd_s]])
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_fault_grimmer_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 20 statcheck severe contradictions (t, F, chi2, r, z, inequalities, inline APA)
    sc_bad_tables = [
        ("mild", "sc_t_mag_err", TableData("sc1", ["t_stat", "df", "p_value"], [[2.10, 30, 0.004]], raw_rows=[["2.10", "30", "0.004"]])),
        ("mild", "sc_f_mag_err", TableData("sc2", ["f_stat", "df1", "df2", "p_value"], [[2.90, 2, 40, 0.008]], raw_rows=[["2.90", "2", "40", "0.008"]])),
        ("mild", "sc_chi2_mag_err", TableData("sc3", ["chi2", "df", "p_value"], [[3.50, 1, 0.005]], raw_rows=[["3.50", "1", "0.005"]])),
        ("mild", "sc_r_mag_err", TableData("sc4", ["pearson_r", "df", "p_value"], [[0.28, 38, 0.006]], raw_rows=[["0.28", "38", "0.006"]])),
        ("mild", "sc_z_mag_err", TableData("sc5", ["z_stat", "p_value"], [[1.85, 0.004]], raw_rows=[["1.85", "0.004"]])),
        ("mild", "sc_two_tailed_explicit_t", TableData("sc6", ["t_stat", "df", "two_tailed_p"], [[1.72, 20, 0.049]], raw_rows=[["1.72", "20", "0.049"]])),
        ("moderate", "sc_t_decision_false_sig", TableData("sc7", ["t_stat", "df", "p_value"], [[1.15, 30, 0.012]], raw_rows=[["1.15", "30", "0.012"]])),
        ("moderate", "sc_t_decision_false_nonsig", TableData("sc8", ["t_stat", "df", "p_value"], [[3.80, 30, 0.240]], raw_rows=[["3.80", "30", "0.240"]])),
        ("moderate", "sc_f_decision_false_sig", TableData("sc9", ["f_stat", "df1", "df2", "p_value"], [[1.20, 2, 45, 0.009]], raw_rows=[["1.20", "2", "45", "0.009"]])),
        ("moderate", "sc_f_df_pair_col", TableData("sc10", ["f_stat", "df", "p_value"], [[0.85, "3, 50", 0.015]], raw_rows=[["0.85", "3, 50", "0.015"]])),
        ("moderate", "sc_chi2_decision_err", TableData("sc11", ["chi2", "df", "p_value"], [[1.10, 2, 0.018]], raw_rows=[["1.10", "2", "0.018"]])),
        ("moderate", "sc_r_decision_err", TableData("sc12", ["pearson_r", "n", "p_value"], [[0.14, 42, 0.008]], raw_rows=[["0.14", "42", "0.008"]])),
        ("moderate", "sc_z_decision_err", TableData("sc13", ["z_stat", "p_value"], [[0.95, 0.011]], raw_rows=[["0.95", "0.011"]])),
        ("severe", "sc_ineq_lt_001_impossible", TableData("sc14", ["t_stat", "df", "p_value"], [[1.05, 25, "< 0.001"]], raw_rows=[["1.05", "25", "< 0.001"]])),
        ("severe", "sc_ineq_gt_05_impossible", TableData("sc15", ["t_stat", "df", "p_value"], [[4.80, 35, "> 0.05"]], raw_rows=[["4.80", "35", "> 0.05"]])),
        ("severe", "sc_inline_apa_t", TableData("sc16", ["study", "result"], [["Exp 1", "t(28) = 0.85, p = 0.002"]])),
        ("severe", "sc_inline_apa_f", TableData("sc17", ["study", "result"], [["Exp 2", "F(2, 45) = 0.60, p = 0.004"]])),
        ("severe", "sc_inline_apa_r", TableData("sc18", ["study", "result"], [["Exp 3", "r(40) = 0.11, p = 0.001"]])),
        ("severe", "sc_inline_apa_chi2", TableData("sc19", ["study", "result"], [["Exp 4", "chi2(1) = 0.50, p = 0.003"]])),
        ("severe", "sc_inline_apa_z", TableData("sc20", ["study", "result"], [["Exp 5", "z = 0.90, p = 0.002"]])),
    ]
    for i, (inten, st, tbl) in enumerate(sc_bad_tables):
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_fault_sc_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Impossible statistical domain values (|r| > 1, F < 0, chi2 < 0, SD < 0)
    dom_bad_tables = [
        ("mild", "r_gt_1", TableData("d1", ["pearson_r", "n", "p_value"], [[1.15, 30, 0.001]])),
        ("mild", "r_lt_neg1", TableData("d2", ["pearson_r", "n", "p_value"], [[-1.08, 40, 0.001]])),
        ("moderate", "f_negative", TableData("d3", ["f_stat", "df1", "df2", "p_value"], [[-2.30, 2, 40, 0.01]])),
        ("moderate", "chi2_negative", TableData("d4", ["chi2", "df", "p_value"], [[-1.50, 2, 0.05]])),
        ("severe", "sd_negative_likert", TableData("d5", ["n", "likert_mean", "sd"], [[20, 3.50, -0.45]])),
        ("severe", "sd_negative_generic", TableData("d6", ["condition", "mean", "sd"], [["A", 12.4, -1.20]])),
    ]
    for i, (inten, st, tbl) in enumerate(dom_bad_tables):
        t0 = time.perf_counter()
        alerts = audit_npe_table_arithmetic(tbl)
        _rec(f"NPE003_fault_dom_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 4: NPE-004 (Econometrics & Causal Inference Script Flaws)
# =============================================================================
def run_npe004_benchmark() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        r_alerts = [a for a in alerts if a.rule_id == "NPE-004"]
        records.append(
            {
                "module": "NPE-004",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(r_alerts) > 0,
                "n_alerts": len(r_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in r_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Hard Clean Negative Controls ---
    clean_n4_stata = [
        ("st_reghdfe_cluster", "reghdfe wage treated age, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("st_reghdfe_twoway_cluster", "reghdfe y x1 x2, absorb(state_id year) vce(cluster state_id industry)\n"),
        ("st_reghdfe_dkraay", "reghdfe y x, absorb(id year) vce(dkraay 2)\n"),
        ("st_reghdfe_bootstrap_cluster", "reghdfe y x, absorb(firm_id year) vce(bootstrap, reps(200) cluster(firm_id))\n"),
        ("st_reghdfe_boottest", "reghdfe y treated, absorb(state_id year)\nboottest treated, cluster(state_id)\n"),
        ("st_xtreg_fe_robust_auto_cluster", "xtset firm_id year\nxtreg investment cashflow, fe robust\n"),
        ("st_xtreg_fe_vce_cluster", "xtset state_id year\nxtreg gdp policy, fe vce(cluster state_id)\n"),
        ("st_areg_cluster", "areg wage treated educ, absorb(worker_id) vce(cluster worker_id)\n"),
        ("st_lsdv_reg_cluster", "reg wage treated i.firm_id i.year, vce(cluster firm_id)\n"),
        ("st_lhs_lead_outcome_clean", "xtset firm_id year\nreghdfe F.sales rd_spend controls, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("st_past_lag_rhs_clean", "xtset firm_id year\nreghdfe sales L.rd_spend L2.rd_spend, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("st_placebo_pretrend_comment", "* Placebo pre-trend falsification test\nreghdfe wage F.treated controls, absorb(state_id year) vce(cluster state_id)\n"),
        ("st_eventdd_clean", "eventdd wage controls, timevar(rel_time) method(hdfe, absorb(state_id year) cluster(state_id))\n"),
        ("st_csdid_clean", "csdid wage controls, ivar(firm_id) time(year) gvar(first_treat)\n"),
        ("st_synth_clean_preperiod", "synth gdp gdp(1985(1)1999) invest(1990(1)1999), trunit(1) trperiod(2000) resultsperiod(1985(1)2010)\n"),
        ("st_psmatch2_clean_pre", "psmatch2 treated pre_y age educ, outcome(y)\n"),
        ("st_cross_section_reg_robust", "reg wage educ exper, robust\n"),
        ("st_commented_out_bugs", "* reghdfe y F.x, absorb(id year)\n// xtreg y x, fe\n/* synth gdp gdp(1990(1)2005), trunit(1) trperiod(2000) */\nif 0 {\n  reghdfe y x, absorb(id)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_n4_stata):
        doc = CodeDocument(f"clean_n4_{i:02d}.do", "stata", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_clean_do_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    clean_n4_r = [
        ("r_feols_default_fe_cluster", "library(fixest)\nmod <- feols(wage ~ treated + age | firm_id + year, data = panel_df)\n"),
        ("r_feols_explicit_cluster", "library(fixest)\nmod <- feols(y ~ x | firm_id + year, data = df, cluster = ~state_id)\n"),
        ("r_feols_dk_vcov", "library(fixest)\nmod <- feols(y ~ x | id + year, data = df, vcov = 'DK')\n"),
        ("r_feols_cross_section_iid", "library(fixest)\nmod <- feols(y ~ x1 + x2, data = cs_df, vcov = 'iid')\n"),
        ("r_plm_with_vcovhc_cluster", "library(plm)\nlibrary(lmtest)\nm <- plm(y ~ x, data = pdf, model = 'within', effect = 'twoways')\ncoeftest(m, vcov = vcovHC(m, type = 'HC1', cluster = 'group'))\n"),
        ("r_plm_with_vcovscc", "library(plm)\nlibrary(lmtest)\nm <- plm(y ~ x, data = pdf, model = 'within')\ncoeftest(m, vcov = vcovSCC(m))\n"),
        ("r_felm_with_cluster_slot", "library(lfe)\nm <- felm(y ~ x | firm_id + year | 0 | firm_id, data = df)\n"),
        ("r_lm_twfe_with_vcovcl", "library(sandwich)\nlibrary(lmtest)\nm <- lm(y ~ x + factor(firm_id) + factor(year), data = df)\ncoeftest(m, vcov = vcovCL(m, cluster = ~firm_id))\n"),
        ("r_lm_robust_with_clusters", "library(estimatr)\nm <- lm_robust(y ~ treated, data = df, fixed_effects = ~firm_id + year, clusters = firm_id)\n"),
        ("r_lhs_lead_clean", "library(fixest)\nlibrary(dplyr)\ndf <- df %>% group_by(firm_id) %>% mutate(y_next = lead(y))\nmod <- feols(y_next ~ x | firm_id + year, data = df)\n"),
        ("r_sunab_event_study", "library(fixest)\nmod <- feols(y ~ sunab(cohort, year) + x | firm_id + year, data = df)\n"),
        ("r_placebo_lead_comment", "library(fixest)\n# Placebo pre-trend anticipation test\nmod <- feols(y ~ lead(treated) + treated | state_id + year, data = df)\n"),
        ("r_synth_dataprep_clean", "library(Synth)\ntreat_year <- 2000\ndp <- dataprep(foo = df, time.predictors.prior = 1985:1999, time.optimize.ssr = 1985:1999, time.plot = 1985:2010)\n"),
        ("r_tidysynth_clean", "library(tidysynth)\ntreat_year <- 2000\nsc <- generate_predictor(sc, time_window = 1985:1999, mean_gdp = mean(gdp))\n"),
        ("r_matchit_clean_baseline", "library(MatchIt)\nm_out <- matchit(treated ~ baseline_y + age + income, data = df, method = 'nearest')\n"),
        ("r_weightit_clean_pre", "library(WeightIt)\nw_out <- weightit(treated ~ pre_y + educ, data = df, method = 'ps')\n"),
        ("r_dead_if_false", "library(fixest)\nif (FALSE) {\n  feols(y ~ lead(x) | firm_id + year, data = df, vcov = 'iid')\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_n4_r):
        doc = CodeDocument(f"clean_n4_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    clean_n4_py = [
        ("py_panelols_clustered_entity", "from linearmodels.panel import PanelOLS\nres = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("py_panelols_twoway_clustered", "from linearmodels.panel import PanelOLS\nmod = PanelOLS.from_formula('y ~ x + EntityEffects + TimeEffects', data=df)\nres = mod.fit(cov_type='clustered', cluster_entity=True, cluster_time=True)\n"),
        ("py_panelols_dk_kernel", "from linearmodels.panel import PanelOLS\nres = PanelOLS(y, X, entity_effects=True).fit(cov_type='kernel')\n"),
        ("py_pyfixest_default_cluster", "import pyfixest as pf\nfit = pf.feols('y ~ treated + x | firm_id + year', data=df)\n"),
        ("py_pyfixest_explicit_cluster", "import pyfixest as pf\nfit = pf.feols('y ~ treated | firm_id + year', data=df, vcov={'CRV1': 'state_id'})\n"),
        ("py_smf_twfe_clustered", "import statsmodels.formula.api as smf\nres = smf.ols('y ~ x + C(firm_id) + C(year)', data=df).fit(cov_type='cluster', cov_kwds={'groups': df['firm_id']})\n"),
        ("py_smf_cross_section_clean", "import statsmodels.formula.api as smf\nres = smf.ols('y ~ x1 + x2', data=df).fit(cov_type='HC1')\n"),
        ("py_target_shift_neg_clean", "from linearmodels.panel import PanelOLS\ndf['y_next'] = df.groupby('firm_id')['y'].shift(-1)\nres = PanelOLS(df['y_next'], df[['x1', 'x2']], entity_effects=True).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("py_past_lag_shift_pos_clean", "from linearmodels.panel import PanelOLS\ndf['x_lag'] = df.groupby('firm_id')['x'].shift(1)\nres = PanelOLS(df['y'], df[['x_lag']], entity_effects=True).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("py_placebo_shift_neg_clean", "import pyfixest as pf\n# Placebo pre-trend falsification test\ndf['lead_treat'] = df.groupby('state_id')['treated'].shift(-1)\nfit = pf.feols('y ~ lead_treat + treated | state_id + year', data=df)  # placebo\n"),
        ("py_dataprep_clean_range", "from pysyncon import Dataprep\ntreat_year = 2000\ndp = Dataprep(foo=df, time_predictors_prior=range(1985, 2000), time_optimize_ssr=range(1985, 2000))\n"),
        ("py_ps_clean_pre_y", "from sklearn.linear_model import LogisticRegression\nX_ps = df[['pre_y', 'age', 'income']]\nLogisticRegression().fit(X_ps, df['treated'])\n"),
        ("py_panelols_lhs_inline_shift", "from linearmodels.panel import PanelOLS\nres = PanelOLS(df['y'].shift(-1), df[['x1', 'x2']], entity_effects=True).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("py_commented_shift_neg", "# df['x_lead'] = df['x'].shift(-1)\n# PanelOLS(y, X).fit()\nprint('clean')\n"),
        ("py_dead_if_false", "from linearmodels.panel import PanelOLS\nif False:\n    PanelOLS(y, X, entity_effects=True).fit()\n"),
    ]
    for i, (st, src) in enumerate(clean_n4_py):
        doc = CodeDocument(f"clean_n4_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Defective Cases (17 mild, 17 moderate, 16 severe) ---
    fault_n4_stata = [
        ("mild", "st_reghdfe_no_vce", "reghdfe wage treated age, absorb(firm_id year)\n"),
        ("mild", "st_reghdfe_vce_robust_only", "reghdfe wage treated age, absorb(firm_id year) vce(robust)\n"),
        ("mild", "st_xtreg_fe_no_se", "xtset firm_id year\nxtreg investment cashflow, fe\n"),
        ("mild", "st_areg_robust_no_cluster", "areg wage treated educ, absorb(worker_id) robust\n"),
        ("mild", "st_lsdv_reg_no_cluster", "reg wage treated i.firm_id i.year, robust\n"),
        ("mild", "st_delimit_semi_unclustered", "#delimit ;\nreghdfe wage treated\n  age,\n  absorb(firm_id year) ;\n#delimit cr\n"),
        ("moderate", "st_reghdfe_rhs_F_lead", "xtset firm_id year\nreghdfe wage treated F.sales, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("moderate", "st_xtreg_rhs_F1_lead", "xtset state_id year\nxtreg gdp F1.invest, fe robust\n"),
        ("moderate", "st_reg_rhs_F2_lead", "tsset firm_id year\nreg y x F2.cashflow, robust\n"),
        ("moderate", "st_reghdfe_rhs_L_neg1", "xtset firm_id year\nreghdfe y x L(-1).profit, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("moderate", "st_gen_lead_n_plus_1", "bysort firm_id (year): gen fut_sales = sales[_n+1]\nreghdfe y fut_sales, absorb(firm_id year) vce(cluster firm_id)\n"),
        ("moderate", "st_gen_F_var_into_xtreg", "xtset firm_id year\ngen lead_rd = F.rd_spend\nxtreg profits lead_rd, fe robust\n"),
        ("moderate", "st_ivregress_rhs_F_lead", "xtset county_id year\nivregress 2sls wage F.gdp (treated = instrument), robust\n"),
        ("severe", "st_synth_post_outcome_period", "synth gdp gdp(1990(1)2005) invest(1990(1)1999), trunit(1) trperiod(2000)\n"),
        ("severe", "st_synth_post_pred_period", "synth y x1(1995(1)2002) x2(1990(1)1999), trunit(7) trperiod(2000)\n"),
        ("severe", "st_synth_post_mspeperiod", "synth gdp gdp(1990(1)1999), trunit(1) trperiod(2000) mspeperiod(1990(1)2004)\n"),
        ("severe", "st_psmatch2_y_post", "psmatch2 treated age educ y_post, outcome(y)\n"),
        ("severe", "st_teffects_psmatch_post", "teffects psmatch (y) (treated post_outcome age)\n"),
        ("severe", "st_ebalance_post_y", "ebalance treated post_y age income\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n4_stata):
        doc = CodeDocument(f"fault_n4_{i:02d}.do", "stata", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_fault_do_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    fault_n4_r = [
        ("mild", "r_feols_vcov_iid", "library(fixest)\nmod <- feols(y ~ treated | firm_id + year, data = df, vcov = 'iid')\n"),
        ("mild", "r_feols_se_standard", "library(fixest)\nmod <- feols(y ~ treated | firm_id + year, data = df, se = 'standard')\n"),
        ("mild", "r_feols_vcov_hetero", "library(fixest)\nmod <- feols(y ~ treated | firm_id + year, data = df, vcov = 'hetero')\n"),
        ("mild", "r_feols_summary_iid", "library(fixest)\nmod <- feols(y ~ treated | firm_id + year, data = df)\nsummary(mod, vcov = 'iid')\n"),
        ("mild", "r_plm_no_cluster_vcov", "library(plm)\nm <- plm(wage ~ treated + exper, data = pdf, model = 'within', effect = 'twoways')\nsummary(m)\n"),
        ("mild", "r_felm_zero_cluster_slot", "library(lfe)\nm <- felm(y ~ x | firm_id + year | 0 | 0, data = df)\n"),
        ("moderate", "r_felm_missing_cluster_slot", "library(lfe)\nm <- felm(y ~ x | firm_id + year, data = df)\n"),
        ("moderate", "r_lm_twfe_no_cluster", "m <- lm(wage ~ treated + factor(firm_id) + factor(year), data = df)\nsummary(m)\n"),
        ("moderate", "r_lm_robust_fe_no_clusters", "library(estimatr)\nm <- lm_robust(y ~ treated, data = df, fixed_effects = ~firm_id + year)\n"),
        ("moderate", "r_feols_inline_lead_rhs", "library(fixest)\nmod <- feols(y ~ x + lead(x) | firm_id + year, data = df)\n"),
        ("moderate", "r_mutate_lead_into_feols", "library(dplyr)\nlibrary(fixest)\ndf <- df %>% group_by(firm_id) %>% mutate(x_fut = lead(x))\nmod <- feols(y ~ x_fut | firm_id + year, data = df)\n"),
        ("moderate", "r_dt_shift_lead_into_lm", "library(data.table)\ndf[, x_lead := shift(x, n = 1, type = 'lead'), by = firm_id]\nm <- lm(y ~ x_lead + age, data = df)\n"),
        ("severe", "r_synth_dataprep_post_ssr", "library(Synth)\ntreat_year <- 2000\ndp <- dataprep(foo = df, time.predictors.prior = 1985:1999, time.optimize.ssr = 1985:2005, time.plot = 1985:2010)\n"),
        ("severe", "r_tidysynth_post_window", "library(tidysynth)\ntreat_year <- 2000\nsc <- generate_predictor(sc, time_window = 1995:2003, mean_y = mean(gdp))\n"),
        ("severe", "r_matchit_y_post", "library(MatchIt)\nm_out <- matchit(treated ~ age + y_post, data = df)\n"),
        ("severe", "r_weightit_post_outcome", "library(WeightIt)\nw_out <- weightit(treated ~ income + post_outcome, data = df)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n4_r):
        doc = CodeDocument(f"fault_n4_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    fault_n4_py = [
        ("mild", "py_panelols_default_unclustered", "from linearmodels.panel import PanelOLS\nres = PanelOLS(y, X, entity_effects=True, time_effects=True).fit()\n"),
        ("mild", "py_panelols_robust_unclustered", "from linearmodels.panel import PanelOLS\nmod = PanelOLS(y, X, entity_effects=True)\nres = mod.fit(cov_type='robust')\n"),
        ("mild", "py_panelols_formula_unadjusted", "from linearmodels.panel import PanelOLS\nres = PanelOLS.from_formula('y ~ x + EntityEffects', data=df).fit(cov_type='unadjusted')\n"),
        ("mild", "py_pyfixest_vcov_iid", "import pyfixest as pf\nfit = pf.feols('y ~ treated | firm_id + year', data=df, vcov='iid')\n"),
        ("mild", "py_pyfixest_vcov_hc1", "import pyfixest as pf\nfit = pf.feols('y ~ treated | firm_id + year', data=df, vcov='HC1')\n"),
        ("moderate", "py_smf_twfe_unclustered", "import statsmodels.formula.api as smf\nres = smf.ols('y ~ x + C(firm_id) + C(year)', data=df).fit()\n"),
        ("moderate", "py_shift_neg1_into_X", "df['x_lead'] = df.groupby('firm_id')['x'].shift(-1)\nX = df[['x', 'x_lead']]\n"),
        ("moderate", "py_shift_neg2_into_panelols_formula", "from linearmodels.panel import PanelOLS\ndf['fut_rev'] = df.groupby('firm_id')['rev'].shift(-2)\nres = PanelOLS.from_formula('y ~ fut_rev + EntityEffects', data=df).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("moderate", "py_inline_shift_neg_sm_ols", "import statsmodels.api as sm\nres = sm.OLS(df['y'], df['x'].shift(-1)).fit()\n"),
        ("moderate", "py_shift_periods_neg1_into_fit", "df['x_next'] = df['x'].shift(periods=-1)\nclf.fit(df[['x', 'x_next']], y)\n"),
        ("severe", "py_shift_neg_var_into_panelols", "from linearmodels.panel import PanelOLS\nlead_feat = df['sales'].shift(-1)\nres = PanelOLS(y, lead_feat, entity_effects=True).fit(cov_type='clustered', cluster_entity=True)\n"),
        ("severe", "py_ps_fit_y_post", "from sklearn.linear_model import LogisticRegression\nLogisticRegression().fit(df[['age', 'y_post']], df['treated'])\n"),
        ("severe", "py_ps_matrix_post_outcome", "X_ps = df[['income', 'post_outcome', 'educ']]\n"),
        ("severe", "py_dataprep_post_range", "from pysyncon import Dataprep\ntreat_year = 2000\ndp = Dataprep(foo=df, time_predictors_prior=range(1990, 2000), time_optimize_ssr=range(1990, 2006))\n"),
        ("severe", "py_synth_post_list", "t0 = 2000\nsc = SyntheticControl(time_predictors_prior=[1995, 1998, 2002])\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_n4_py):
        doc = CodeDocument(f"fault_n4_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_npe004_code(doc)
        _rec(f"NPE004_fault_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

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
    t_all = time.perf_counter()

    n1 = run_npe001_benchmark(rng)
    n2 = run_npe002_benchmark()
    n3 = run_npe003_benchmark(rng)
    n4 = run_npe004_benchmark()

    all_recs = n1 + n2 + n3 + n4
    summaries = [
        _summarize("NPE-001", n1),
        _summarize("NPE-002", n2),
        _summarize("NPE-003", n3),
        _summarize("NPE-004", n4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "npe_benchmark_results.json"
    csv_path = out_dir / "npe_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_neuro_psych_econ_400_v1",
        "domain": "neuro_psych_econ",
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

    print(f"SciAudit [neuro_psych_econ] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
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

    if overall["FP"] > 0 or overall["f1"] < 0.99:
        sys.exit(1)


if __name__ == "__main__":
    main()
