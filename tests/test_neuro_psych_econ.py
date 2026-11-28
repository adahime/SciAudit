"""Comprehensive unit & integration tests for Discipline #5 (`neuro_psych_econ`).

Covers:
  - Declarative `neuro_psych_econ.yaml` axiom card loading & strict zero heavy dependencies
  - Repo DNA Auto-Profiler routing & ZERO crosstalk across all 7 profiles
    (Python EEG/fMRI, R psych/econ `.R`/`.Rmd`, Stata `.do`, MATLAB `.m`,
     clinical radiology BraTS `.nii.gz` + `nibabel` isolation, generic MATLAB isolation,
     clinical/materials_chem/omics_bio/geo_env_ts/ai_cv_nlp/general_ml isolation)
  - Exact pure-stdlib special functions (regularized incomplete beta & gamma -> t, F, chi2, r, z p-values)
  - NPE-001: Subject / EEG-window / fMRI-TR / trial-slice leakage (Python AST, R, MATLAB `.m`, CSV/XLSX, BIDS)
  - NPE-002: Pre-split global CSP/ICA/PCA/FactorAnalysis/Scaler, test fit, & test-gated early stopping
  - NPE-003: GRIM, GRIMMER (N-1 vs N, half-up vs half-to-even), statcheck (t/F/chi2/r/z + inline APA) + STAT-006 synergy
  - NPE-004: Econometrics & causal inference flaws (Stata `.do`, R `fixest`/`plm`/`felm`/`Synth`/`MatchIt`, Python `PanelOLS`/`.shift(-k)`)
  - End-to-end `audit_directory(..., profiles="auto")` and CLI `python -m sciaudit scan`
"""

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
    TableData,
    audit_directory,
    audit_table_stats,
    discover_builtin_profiles,
    list_registered_domains,
    profile_directory,
    read_code_file,
)
from sciaudit.domains.neuro_psych_econ import (
    audit_npe_split_tables,
    audit_npe_table_arithmetic,
    betainc_reg,
    canonicalize_subject_id,
    check_npe001_code,
    check_npe001_tabular,
    check_npe002_code,
    check_npe003_tabular,
    check_npe004_code,
    gammaincc_reg,
    grim_check,
    grimmer_check,
    pvalue_from_chi2,
    pvalue_from_f,
    pvalue_from_r,
    pvalue_from_t,
    pvalue_from_z,
)
from sciaudit.io_utils import write_xlsx


class TestNpeProfileZeroDepsAndProfiler(unittest.TestCase):
    def test_strict_zero_heavy_dependencies(self) -> None:
        engine_root = Path(__file__).resolve().parent.parent
        files_to_check = [
            *sorted((engine_root / "sciaudit" / "domains" / "neuro_psych_econ").glob("*.py")),
            engine_root / "benchmarks" / "run_npe_benchmark.py",
            engine_root / "tests" / "test_neuro_psych_econ.py",
        ]
        stdlib_names = set(getattr(sys, "stdlib_module_names", set())) | {
            "__future__", "ast", "csv", "dataclasses", "json", "math",
            "pathlib", "re", "subprocess", "sys", "tempfile", "time",
            "typing", "unittest",
        }
        allowed = stdlib_names | {"numpy", "sciaudit"}
        offenders: list[tuple[str, str]] = []
        for fpath in files_to_check:
            tree = ast.parse(fpath.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in allowed:
                            offenders.append((str(fpath.name), alias.name))
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top not in allowed:
                        offenders.append((str(fpath.name), node.module))
        self.assertEqual(offenders, [], f"Disallowed non-stdlib/numpy imports: {offenders}")

    def test_npe_profile_yaml_loads_all_required_axioms(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("neuro_psych_econ", profiles)
        p = profiles["neuro_psych_econ"]
        self.assertEqual(p.domain_plugin, "neuro_psych_econ")
        for imp in ("mne", "nilearn", "braindecode", "linearmodels", "pyfixest", "fixest", "plm", "lfe", "Synth", "MatchIt", "psych", "lavaan"):
            self.assertIn(imp, p.detect_imports)
        for cimp in ("nibabel", "statsmodels", "pingouin", "lme4", "brms", "glmnet", "torch"):
            self.assertIn(cimp, p.conditional_imports)
        cond_exts = p.extra.get("conditional_extensions", {})
        for ext in (".m", ".do", ".nii", ".nii.gz", ".edf"):
            self.assertIn(ext, cond_exts)
        for sc in ("t_stat", "z_score", "beta", "coef", "estimate", "effect_size", "cohens_d", "hedges_g", "erp", "bold", "psc", "log_odds", "att", "ate", "did", "diff", "residual"):
            self.assertIn(sc, p.signed_unbounded_columns)
        self.assertIn("neuro_psych_econ", list_registered_domains())

    def test_auto_profiler_routing_and_zero_cross_discipline_crosstalk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Python EEG/fMRI neuroimaging repo -> strictly ["neuro_psych_econ"]
            d_py = root / "py_eeg"
            d_py.mkdir()
            (d_py / "decode.py").write_text("import mne\nfrom mne.decoding import CSP\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_py).active_profiles, ["neuro_psych_econ"])

            # 2. R econometrics/psych repo -> strictly ["neuro_psych_econ"]
            d_r = root / "r_econ"
            d_r.mkdir()
            (d_r / "did.R").write_text("library(fixest)\nlibrary(did)\nmod <- feols(wage ~ treated | firm_id + year, data = df)\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_r).active_profiles, ["neuro_psych_econ"])

            # 3. Stata .do econometrics repo -> strictly ["neuro_psych_econ"]
            d_do = root / "stata_econ"
            d_do.mkdir()
            (d_do / "analysis.do").write_text("xtset firm_id year\nreghdfe wage treated, absorb(firm_id year) vce(cluster firm_id)\n", encoding="utf-8")
            det_do = profile_directory(d_do)
            self.assertEqual(det_do.active_profiles, ["neuro_psych_econ"])
            self.assertIn(".do", det_do.evidence["neuro_psych_econ"]["extensions"])

            # 4. MATLAB .m EEGLAB repo -> strictly ["neuro_psych_econ"]
            d_m = root / "matlab_eeg"
            d_m.mkdir()
            (d_m / "preproc.m").write_text("EEG = pop_loadset('sub01.set');\nEEG = pop_eegfiltnew(EEG, 1, 40);\n", encoding="utf-8")
            det_m = profile_directory(d_m)
            self.assertEqual(det_m.active_profiles, ["neuro_psych_econ"])
            self.assertIn(".m", det_m.evidence["neuro_psych_econ"]["extensions"])

            # 5. Clinical radiology BraTS brain-tumor repo (monai + nibabel + brain_tumor.nii.gz) -> strictly ["clinical"]!
            d_rad = root / "clinical_brats"
            d_rad.mkdir()
            (d_rad / "seg.py").write_text(
                "import monai\nimport nibabel as nib\nimport pydicom\n"
                "img = nib.load('brain_tumor_flair.nii.gz')\n# clinical tumor segmentation\n",
                encoding="utf-8",
            )
            (d_rad / "brain_tumor_flair.nii.gz").write_bytes(b"NII_STUB")
            det_rad = profile_directory(d_rad)
            self.assertEqual(det_rad.active_profiles, ["clinical"])
            self.assertNotIn("neuro_psych_econ", det_rad.active_profiles)

            # 6. Non-NPE MATLAB engineering/numerical script -> does NOT activate neuro_psych_econ!
            d_m_eng = root / "matlab_eng"
            d_m_eng.mkdir()
            (d_m_eng / "solver.m").write_text("A = rand(10, 10);\nb = ones(10, 1);\nx = A \\ b;\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_m_eng).active_profiles, ["general_ml"])

            # 7. Pure clinical survival repo (even with event_time & subject_id) -> strictly ["clinical"]
            d_clin = root / "pure_clin"
            d_clin.mkdir()
            (d_clin / "cox.py").write_text("from lifelines import CoxPHFitter\n", encoding="utf-8")
            (d_clin / "cohort.csv").write_text("patient_id,subject_id,event_time,egfr,creatinine\nP1,S1,120,75,1.0\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_clin).active_profiles, ["clinical"])

            # 8. Pure omics_bio repo (even with t_stat column) -> strictly ["omics_bio"]
            d_om = root / "pure_omics"
            d_om.mkdir()
            (d_om / "deg.py").write_text("import scanpy as sc\n", encoding="utf-8")
            (d_om / "deg.csv").write_text("gene_symbol,log2fc,t_stat,p_value,padj\nTP53,-2.5,-4.1,1e-5,1e-4\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_om).active_profiles, ["omics_bio"])

            # 9. Pure materials_chem repo -> strictly ["materials_chem"]
            d_mat = root / "pure_mat"
            d_mat.mkdir()
            (d_mat / "qsar.py").write_text("from rdkit import Chem\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_mat).active_profiles, ["materials_chem"])

            # 10. Pure geo_env_ts repo (with statsmodels + streamflow) -> strictly ["geo_env_ts"]
            d_geo = root / "pure_geo"
            d_geo.mkdir()
            (d_geo / "hydro.py").write_text("import rasterio\nimport statsmodels.api as sm\n# streamflow forecast\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_geo).active_profiles, ["geo_env_ts"])

            # 11. Pure ai_cv_nlp repo (with torch + transformers) -> strictly ["ai_cv_nlp"]
            d_ai = root / "pure_ai"
            d_ai.mkdir()
            (d_ai / "llm.py").write_text("import torch\nimport transformers\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_ai).active_profiles, ["ai_cv_nlp"])

            # 12. Generic ML repo (ambiguous statsmodels + torch + glmnet + subject_id + matplotlib bold + DL epochs + tr_idx) -> strictly ["general_ml"]
            d_gen = root / "generic_ml"
            d_gen.mkdir()
            (d_gen / "train.py").write_text(
                "import torch\nimport statsmodels.api as sm\nfrom sklearn.model_selection import KFold\n"
                "plt.title('Loss', fontweight='bold')\n"
                "kf = KFold(n_splits=5)\n"
                "for tr_idx, te_idx in kf.split(X):\n"
                "    for epoch in range(epochs):\n"
                "        pass\n",
                encoding="utf-8",
            )
            (d_gen / "data.csv").write_text("subject_id,f1,f2,y\nS1,1.0,2.0,0\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_gen).active_profiles, ["general_ml"])

            # 13. Clinical R repo using survival + sandwich + lmtest + emmeans -> strictly ["clinical"] (zero crosstalk!)
            d_clin_r = root / "clin_r_lmtest"
            d_clin_r.mkdir()
            (d_clin_r / "surv_reg.R").write_text(
                "library(survival)\nlibrary(sandwich)\nlibrary(lmtest)\nlibrary(emmeans)\n"
                "fit <- coxph(Surv(time, status) ~ age + egfr, data = df)\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(d_clin_r).active_profiles, ["clinical"])

            # 14. Materials crystal repo with hcp phase + torch + fontweight='bold' -> strictly ["materials_chem"]!
            d_mat_hcp = root / "mat_hcp"
            d_mat_hcp.mkdir()
            (d_mat_hcp / "train_gnn.py").write_text(
                "import pymatgen\nimport torch\nphase = 'hcp'\nplt.xlabel('Band Gap', fontweight='bold')\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(d_mat_hcp).active_profiles, ["materials_chem"])

            # 15. v0.4.1 Multi-language NPE routing boost: FieldTrip, EEGLAB/ERPLAB, SPM, CoSMoMVPA, Psychtoolbox, R psych, PyBIDS
            boost_cases = {
                "m_fieldtrip": ("pipe.m", "cfg = []; data = ft_preprocessing(cfg, raw);\ntl = ft_timelockanalysis([], data);\ntfr = ft_freqanalysis(cfg, data);\n"),
                "m_eeglab_erplab": ("erp.m", "EEG = pop_loadset('s01.set');\nEEG = pop_eegfiltnew(EEG, 0.1, 30);\nEEG = eeg_checkset(EEG);\n% erplab\n"),
                "m_spm_vols": ("glm.m", "V = spm_vol('beta_0001.nii');\nY = spm_read_vols(V);\nspm_jobman('run', matlabbatch);\n"),
                "m_cosmo": ("mvpa.m", "ds = cosmo_fmri_dataset('glm.nii');\nres = cosmo_searchlight(ds, nbrhood, @cosmo_crossvalidate);\n"),
                "m_psychtoolbox": ("task.m", "PsychDefaultSetup(2);\n"),
                "r_rstatix_psych": ("stats.R", "library(rstatix)\nres <- anova_test(df, dv = rt_ms, wid = participant_id, within = cond)\n"),
                "r_ez_ggstats_bf": ("psych_viz.R", "library(ez)\nlibrary(ggstatsplot)\nlibrary(BayesFactor)\nres <- ezANOVA(data = df, dv = rt, wid = sub)\n"),
                "py_bids_import": ("load_bids.py", "import bids\nlayout = bids.BIDSLayout('/data/study')\n"),
                "py_neuro_ids": ("conn.py", "import numpy as np\n# fmriprep + freesurfer\nroi_ts = np.load('connectome.npy')\n"),
            }
            for cname, (fname, content) in boost_cases.items():
                d_b = root / cname
                d_b.mkdir()
                (d_b / fname).write_text(content, encoding="utf-8")
                det_b = profile_directory(d_b)
                self.assertEqual(det_b.active_profiles, ["neuro_psych_econ"], f"{cname} routed to {det_b.active_profiles}")

            # 16. Zero cross-talk guard: Omics R repo using DESeq2 + rstatix (no psych/neuro context) -> strictly ["omics_bio"]!
            d_om_rstatix = root / "omics_rstatix"
            d_om_rstatix.mkdir()
            (d_om_rstatix / "deg_stats.R").write_text(
                "library(DESeq2)\nlibrary(rstatix)\nres <- wilcox_test(gene_counts, expr ~ condition)\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(d_om_rstatix).active_profiles, ["omics_bio"])

            # 17. Zero cross-talk guard: Geo MATLAB repo with bIDs (`bids`) + ncread + streamflow -> NOT neuro_psych_econ!
            d_geo_m = root / "geo_matlab_bids"
            d_geo_m.mkdir()
            (d_geo_m / "basin_flow.m").write_text(
                "bIDs = [101 102 103];\nstreamflow = ncread('runoff.nc', 'discharge');\n",
                encoding="utf-8",
            )
            self.assertNotIn("neuro_psych_econ", profile_directory(d_geo_m).active_profiles)


class TestSpecialFunctionsAndExactMath(unittest.TestCase):
    def test_exact_special_functions_and_pvalues(self) -> None:
        # Exact critical values at alpha = 0.05 and alpha = 0.01
        self.assertAlmostEqual(pvalue_from_t(2.2281389, 10), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_t(3.1692727, 10), 0.01, places=5)
        self.assertAlmostEqual(pvalue_from_t(1.984217, 99), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_f(3.492828, 2, 20), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_f(5.848932, 2, 20), 0.01, places=5)
        self.assertAlmostEqual(pvalue_from_chi2(3.8414588, 1), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_chi2(11.070498, 5), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_chi2(20.090235, 8), 0.01, places=5)
        self.assertAlmostEqual(pvalue_from_r(0.443763, 18), 0.05, places=5)
        self.assertAlmostEqual(pvalue_from_z(1.95996398), 0.05, places=6)
        self.assertAlmostEqual(pvalue_from_z(2.57582930), 0.01, places=6)
        self.assertAlmostEqual(betainc_reg(2.0, 3.0, 0.5), 0.6875, places=6)
        self.assertAlmostEqual(gammaincc_reg(1.0, 2.0), float(np.exp(-2.0)), places=6)

    def test_grim_and_grimmer_exact_rounding_and_denominators(self) -> None:
        # Impossible GRIM: N=12, mean=3.45 (41/12=3.4167, 42/12=3.5000)
        self.assertFalse(grim_check(3.45, 12, 2)[0])
        self.assertTrue(grim_check(3.42, 12, 2)[0])
        # Half-up vs half-to-even tie: N=40, S=137 => 3.425 -> both 3.42 & 3.43 MUST pass!
        self.assertTrue(grim_check(3.42, 40, 2)[0])
        self.assertTrue(grim_check(3.43, 40, 2)[0])
        # GRIMMER parity violation: N=10, M=3.00 (S=30 even), SD=0.33 => Q=91 (odd!) -> False
        self.assertFalse(grimmer_check(3.00, 0.33, 10, 2, 2)[0])
        # GRIMMER gap violation: N=10, M=3.00, SD=0.35 -> False under both N-1 and N
        self.assertFalse(grimmer_check(3.00, 0.35, 10, 2, 2)[0])
        # GRIMMER valid under population N denominator: N=10, M=3.00, SD=0.45 (sqrt(2/10)=0.4472) -> True!
        self.assertTrue(grimmer_check(3.00, 0.45, 10, 2, 2)[0])
        # GRIMMER valid under sample N-1 denominator: N=10, M=3.00, SD=0.47 (sqrt(2/9)=0.4714) -> True!
        self.assertTrue(grimmer_check(3.00, 0.47, 10, 2, 2)[0])


class TestNpeAllFourRulesAndIntegration(unittest.TestCase):
    def test_npe001_bids_canonicalizer_tables_python_r_matlab(self) -> None:
        self.assertEqual(
            canonicalize_subject_id("sub-01_ses-01_task-rest"),
            canonicalize_subject_id("sub-01_ses-02_run-03"),
        )
        tr = TableData("train", ["epoch_id", "bids_id", "alpha"], [["E1", "sub-01_ses-01", 1.2], ["E2", "sub-02_ses-01", 0.9]])
        te = TableData("test", ["epoch_id", "bids_id", "alpha"], [["E3", "sub-01_ses-02", 1.1], ["E4", "sub-03_ses-01", 0.7]])
        a_tab = audit_npe_split_tables(tr, te)
        self.assertTrue(any(a.rule_id == "NPE-001" and a.priority == "P0" for a in a_tab))

        # Single-subject within-subject disjoint run split -> ZERO FP
        s1_tbl = TableData(
            "within_sub",
            ["tr_idx", "subject_id", "run_id", "split", "bold"],
            [
                ["TR1", "sub-01", "run-01", "train", 0.5],
                ["TR2", "sub-01", "run-02", "train", 0.6],
                ["TR3", "sub-01", "run-03", "test", 0.4],
                ["TR4", "sub-01", "run-04", "test", 0.7],
            ],
        )
        self.assertEqual(check_npe001_tabular([s1_tbl]), [])

        # MATLAB cvpartition with nested comma `size(X_trials, 1)`
        bad_m = CodeDocument("eeg.m", "matlab", "EEG = pop_loadset('all.set');\ncv = cvpartition(size(X_trials, 1), 'KFold', 5);\nmdl = fitcsvm(X_trials, y, 'CVPartition', cv);\n")
        self.assertTrue(any(a.rule_id == "NPE-001" for a in check_npe001_code(bad_m)))

        # Zero-FP guard: generic PyTorch training loop with `epoch`/`epochs`/`tr_idx`/`fontweight='bold'` must NOT fire NPE-001!
        clean_dl_py = CodeDocument(
            "train_dl.py",
            "python",
            "import torch\nfrom sklearn.model_selection import KFold\n"
            "plt.title('ROC', fontweight='bold')\n"
            "kf = KFold(n_splits=5)\n"
            "for tr_idx, val_idx in kf.split(X):\n"
            "    for epoch in range(epochs):\n"
            "        pass\n",
        )
        self.assertEqual(check_npe001_code(clean_dl_py), [])

        # Zero-FP guards from live blind NPE scan: subject-index arange, groupby-aggregated 1-row/subj, MNIST, 1-scan sMRI
        clean_live_guards = [
            "import mne\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nsubj_train, subj_test = train_test_split(np.arange(n_subjects), test_size=0.2)\n",
            "import pandas as pd\nfrom sklearn.model_selection import KFold\nsubj_df = df.groupby('participantID').mean().reset_index()\nfor tr, te in KFold(5).split(subj_df):\n    pass\n",
            "import torchvision\nfrom sklearn.model_selection import train_test_split\ndataset = 'EMNIST'\nX_tr, X_te = train_test_split(X_emnist, test_size=0.2)\n",
            "from nilearn.plotting import plot_stat_map\nfrom sklearn.model_selection import KFold\n# Cross-sectional T1w structural MRI brain_age prediction\nfor tr, te in KFold(5).split(t1w_cortical_thickness):\n    pass\n",
        ]
        for idx, src in enumerate(clean_live_guards):
            self.assertEqual(check_npe001_code(CodeDocument(f"clean_live_{idx}.py", "python", src)), [])

        # Longitudinal multi-timepoint ABCD split MUST STILL trigger NPE-001!
        bad_long = CodeDocument(
            "abcd_long.py",
            "python",
            "import pandas as pd\nfrom sklearn.model_selection import KFold\n"
            "subject_id = abcd_df['subject_id']\ntimepoints = 3\n"
            "for tr, te in KFold(5).split(abcd_df):\n    pass\n",
        )
        self.assertTrue(any(a.rule_id == "NPE-001" for a in check_npe001_code(bad_long)))

    def test_npe001_r_and_matlab_cv_recall_boost_and_zero_fp_guards(self) -> None:
        # --- R NPE-001 Positives: xgb.cv(nfold=), cv.glmnet(), caret::trainControl(method='cv'|'repeatedcv') ---
        bad_r_cases = [
            (
                "r_xgb_cv_nfold",
                "library(xgboost)\nsubject_id <- eeg_epochs$subject_id\n"
                "cv <- xgb.cv(params = list(objective = 'binary:logistic'), data = dtrain, nrounds = 50, nfold = 5)\n",
            ),
            (
                "r_cv_glmnet_fmri",
                "library(glmnet)\nsubject_id <- fmri_df$subject_id\nfmri_tr <- fmri_df$fmri_tr\n"
                "fit <- cv.glmnet(X_fmri, y_cond, family = 'binomial', nfolds = 10)\n",
            ),
            (
                "r_caret_traincontrol_cv",
                "library(caret)\nsubject_id <- erp_trials$subject_id\ntrial_id <- erp_trials$trial_id\n"
                "ctrl <- caret::trainControl(method = 'cv', number = 5)\n"
                "fit <- train(label ~ ., data = erp_trials, method = 'rf', trControl = ctrl)\n",
            ),
            (
                "r_caret_traincontrol_repeatedcv",
                "library(caret)\nlibrary(eegUtils)\nsubject_id <- eeg_df$subject_id\n"
                "ctrl <- trainControl(method = 'repeatedcv', number = 10, repeats = 3)\n"
                "fit <- train(class ~ ., data = eeg_df, method = 'svmRadial', trControl = ctrl)\n",
            ),
        ]
        for name, src in bad_r_cases:
            alerts = check_npe001_code(CodeDocument(f"{name}.R", "r", src))
            self.assertTrue(any(a.rule_id == "NPE-001" and a.priority == "P0" for a in alerts), f"Missed {name}")

        # --- R NPE-001 Tricky-Clean Zero-FP Guards ---
        clean_r_cases = [
            # Grouped xgb.cv(folds = subject_folds)
            "library(xgboost)\nsubject_id <- eeg_epochs$subject_id\n"
            "cv <- xgb.cv(params = params, data = dtrain, nrounds = 50, folds = subject_folds)\n",
            # Grouped cv.glmnet(foldid = subject_foldid)
            "library(glmnet)\nsubject_id <- fmri_df$subject_id\nfmri_tr <- fmri_df$fmri_tr\n"
            "fit <- cv.glmnet(X_fmri, y_cond, family = 'binomial', foldid = subject_foldid)\n",
            # Grouped caret::trainControl(index = group_folds)
            "library(caret)\nsubject_id <- erp_trials$subject_id\ntrial_id <- erp_trials$trial_id\n"
            "folds <- groupKFold(erp_trials$subject_id, k = 5)\n"
            "ctrl <- trainControl(method = 'cv', number = 5, index = folds)\n",
            # Post-assigned ctrl$index <- groupKFold(...)
            "library(caret)\nsubject_id <- erp_trials$subject_id\ntrial_id <- erp_trials$trial_id\n"
            "ctrl <- trainControl(method = 'cv', number = 5)\n"
            "ctrl$index <- groupKFold(erp_trials$subject_id, k = 5)\n",
            # 1-row-per-subject cross-sectional biomarker study (no multi-epoch/trial markers)
            "library(caret)\nlibrary(glmnet)\n"
            "ctrl <- trainControl(method = 'cv', number = 10)\n"
            "fit <- train(vineland_diff ~ fc_mean + age, data = subj_df, method = 'lm', trControl = ctrl)\n"
            "cv_fit <- cv.glmnet(X_scales, y_score, nfolds = 10)\n",
            # Cross-sectional structural MRI T1w cortical thickness
            "library(glmnet)\n# Cross-sectional T1w cortical_thickness brain_age\n"
            "subject_id <- freesurfer_df$subject_id\n"
            "fit <- cv.glmnet(t1w_cortical_thickness, brain_age, nfolds = 5)\n",
            # Subject-aggregated 1-row-per-subject summary via group_by %>% summarise
            "library(dplyr)\nlibrary(caret)\n"
            "subj_df <- eeg_df %>% group_by(subject_id) %>% summarise(alpha = mean(alpha_power), label = first(label))\n"
            "ctrl <- trainControl(method = 'cv', number = 5)\n"
            "fit <- train(label ~ alpha, data = subj_df, method = 'rf', trControl = ctrl)\n",
        ]
        for idx, src in enumerate(clean_r_cases):
            self.assertEqual(check_npe001_code(CodeDocument(f"clean_r_cv_{idx}.R", "r", src)), [], f"FP on clean R case {idx}")

        # --- MATLAB NPE-001 Positives: fitcecoc/fitcsvm/fitcdiscr/fitcnb/fitctree/fitcensemble/fitrensemble ---
        bad_m_cases = [
            ("m_fitcecoc_crossval", "EEG = pop_loadset('all_subs.set');\nsubject_id = meta.subject_id;\nmdl = fitcecoc(X_eeg, y_cond, 'CrossVal', 'on');\n"),
            ("m_fitcsvm_kfold", "data = ft_preprocessing(cfg, raw_meg);\nsubject_id = meta.subject_id;\nmdl = fitcsvm(X_trials, y_label, 'KFold', 5);\n"),
            ("m_fitcdiscr_kfold", "V = spm_vol('bold.nii');\nsubject_id = run_info.subject_id;\nmdl = fitcdiscr(X_fmri, y_task, 'KFold', 10);\n"),
            ("m_fitcnb_crossval", "EEG = pop_eegfiltnew(EEG, 1, 40);\nmdl = fitcnb(X_epochs, y, 'CrossVal', 'on');\n"),
            ("m_fitctree_kfold", "subject_id = erp_meta.subject_id;\nmdl = fitctree(X_erp, y_erp, 'KFold', 5);\n"),
            ("m_fitcensemble_crossval", "subject_id = bci_meta.subject_id;\nmdl = fitcensemble(X_eeg, y_bci, 'Method', 'Bag', 'CrossVal', 'on');\n"),
            ("m_fitrensemble_kfold", "subject_id = fmri_meta.subject_id;\nmdl = fitrensemble(X_fmri, y_rt, 'KFold', 5);\n"),
        ]
        for name, src in bad_m_cases:
            alerts = check_npe001_code(CodeDocument(f"{name}.m", "matlab", src))
            self.assertTrue(any(a.rule_id == "NPE-001" for a in alerts), f"Missed {name}")

        # --- MATLAB NPE-001 Tricky-Clean Zero-FP Guards ---
        clean_m_cases = [
            # Custom subject-grouped / LOSO CVPartition passed to fitcsvm
            "EEG = pop_loadset('all_subs.set');\n"
            "cv_loso = cvpartition('CustomPartition', subject_id);\n"
            "mdl = fitcsvm(X_eeg, y_cond, 'CVPartition', cv_loso);\n",
            # Subject-grouped CVPartition built on unique subjects
            "unique_subs = unique(subject_id);\n"
            "cv_subj = cvpartition(length(unique_subs), 'KFold', 5);\n"
            "mdl = fitcecoc(X_eeg, y_cond, 'CVPartition', cv_subj);\n",
            # Per-subject within-subject decoding loop (not cross-subject pooled)
            "EEG = pop_loadset('study.set');\n"
            "for s = 1:length(subjects)\n"
            "  mdl = fitcsvm(X_sub{s}, y_sub{s}, 'KFold', 5);\n"
            "end\n",
            # Cross-sectional 1-row-per-subject structural MRI (no EEG/MEG/fMRI/epoch/trial)
            "subject_id = freesurfer_tbl.subject_id;\n"
            "mdl = fitcsvm(t1w_cortical_thickness, y_diag, 'KFold', 5);\n",
            # Cross-sectional 1-row-per-subject aggregated matrix
            "subject_id = meta.subject_id;\n"
            "subj_mean = groupsummary(eeg_tbl, 'subject_id', 'mean');\n"
            "mdl = fitrensemble(subj_mean, y_age, 'CrossVal', 'on');\n",
        ]
        for idx, src in enumerate(clean_m_cases):
            self.assertEqual(check_npe001_code(CodeDocument(f"clean_m_cv_{idx}.m", "matlab", src)), [], f"FP on clean MATLAB case {idx}")

    def test_npe002_neuro_dl_split_test_is_best_and_dataset_init_scaling(self) -> None:
        # 1. Positive: evaluate(..., split='test') + is_best = test_acc > best_acc -> save_checkpoint
        bad_split_test_1 = CodeDocument(
            "train_eegnet.py",
            "python",
            "best_acc = 0.0\n"
            "for epoch in range(50):\n"
            "    train_one_epoch(model, train_loader)\n"
            "    action_acc, overall_exact = self.evaluate(epoch, split='test')\n"
            "    is_best = action_acc > self.best_acc\n"
            "    if is_best:\n"
            "        self.best_acc = action_acc\n"
            "    if (epoch + 1) % save_interval == 0 or is_best:\n"
            "        self.save_checkpoint(epoch, is_best=is_best)\n",
        )
        a1 = check_npe002_code(bad_split_test_1)
        self.assertTrue(any(a.rule_id == "NPE-002" and a.priority == "P0" for a in a1))

        # 2. Positive: direct save_checkpoint(..., is_best=is_best) without if-wrapper
        bad_split_test_2 = CodeDocument(
            "train_fmri_cnn.py",
            "python",
            "best_acc = 0.0\n"
            "for epoch in range(40):\n"
            "    test_acc = evaluate(model, loader, split='test')\n"
            "    is_best = test_acc > best_acc\n"
            "    best_acc = max(best_acc, test_acc)\n"
            "    save_checkpoint(model, epoch, is_best=is_best)\n",
        )
        a2 = check_npe002_code(bad_split_test_2)
        self.assertTrue(any(a.rule_id == "NPE-002" and a.priority == "P0" for a in a2))

        # 3. Tricky-clean 0-FP guard: val gates is_best while test is only logged!
        clean_val_is_best = CodeDocument(
            "train_eegnet_clean.py",
            "python",
            "best_val_acc = 0.0\n"
            "for epoch in range(50):\n"
            "    val_acc = evaluate(model, loader, split='val')\n"
            "    test_acc = evaluate(model, loader, split='test')\n"
            "    is_best = val_acc > best_val_acc\n"
            "    if is_best:\n"
            "        best_val_acc = val_acc\n"
            "        reported_test_acc = test_acc\n"
            "        save_checkpoint(model, epoch, is_best=is_best)\n",
        )
        self.assertEqual(check_npe002_code(clean_val_is_best), [])

        # 4. Positive: Cross-Dataset.__init__ StandardScaler.fit_transform before random_split
        bad_ds_scaler = CodeDocument(
            "eeg_dataset_leak.py",
            "python",
            "import numpy as np\nfrom torch.utils.data import Dataset, random_split\nfrom sklearn.preprocessing import StandardScaler\n"
            "class EEGDataset(Dataset):\n"
            "    def __init__(self, path):\n"
            "        raw = np.load(path)\n"
            "        self.scaler = StandardScaler()\n"
            "        self.X = self.scaler.fit_transform(raw)\n"
            "    def __len__(self):\n"
            "        return len(self.X)\n"
            "full_ds = EEGDataset('all_subjects_eeg.npy')\n"
            "train_ds, test_ds = random_split(full_ds, [800, 200])\n",
        )
        a4 = check_npe002_code(bad_ds_scaler)
        self.assertTrue(any(a.rule_id == "NPE-002" and a.evidence.get("leakage_type") == "dataset_init_presplit_scaling" for a in a4))

        # 5. Positive: Cross-Dataset.__init__ manual global z-score before GroupKFold split
        bad_ds_zscore = CodeDocument(
            "fmri_dataset_leak.py",
            "python",
            "from torch.utils.data import Dataset\nfrom sklearn.model_selection import GroupKFold\n"
            "class FMRIDataset(Dataset):\n"
            "    def __init__(self, bold_arr, labels):\n"
            "        self.X = (bold_arr - bold_arr.mean(axis=0)) / bold_arr.std(axis=0)\n"
            "        self.y = labels\n"
            "dataset = FMRIDataset(X_bold, y)\n"
            "for tr, te in GroupKFold(5).split(dataset.X, dataset.y, groups=subs):\n"
            "    pass\n",
        )
        a5 = check_npe002_code(bad_ds_zscore)
        self.assertTrue(any(a.rule_id == "NPE-002" and a.evidence.get("leakage_type") == "dataset_init_presplit_scaling" for a in a5))

        # 6. Tricky-clean 0-FP guard: Dataset.__init__ gated by is_train=True fits ONLY on train!
        clean_ds_train_guard_1 = CodeDocument(
            "eeg_dataset_clean1.py",
            "python",
            "from torch.utils.data import Dataset\nfrom sklearn.model_selection import GroupShuffleSplit\nfrom sklearn.preprocessing import StandardScaler\n"
            "class EEGDataset(Dataset):\n"
            "    def __init__(self, X, y, is_train=True, scaler=None):\n"
            "        if is_train:\n"
            "            self.scaler = StandardScaler()\n"
            "            self.X = self.scaler.fit_transform(X)\n"
            "        else:\n"
            "            self.X = scaler.transform(X)\n"
            "        self.y = y\n"
            "tr_idx, te_idx = next(GroupShuffleSplit(1).split(X_eeg, y, groups=subs))\n"
            "train_ds = EEGDataset(X_eeg[tr_idx], y[tr_idx], is_train=True)\n"
            "test_ds = EEGDataset(X_eeg[te_idx], y[te_idx], is_train=False, scaler=train_ds.scaler)\n",
        )
        self.assertEqual(check_npe002_code(clean_ds_train_guard_1), [])

        # 7. Tricky-clean 0-FP guard: Dataset.__init__ with is_train=True instantiated before val random_split
        clean_ds_train_guard_2 = CodeDocument(
            "eeg_dataset_clean2.py",
            "python",
            "from torch.utils.data import Dataset, random_split\nfrom sklearn.preprocessing import StandardScaler\n"
            "class EEGDataset(Dataset):\n"
            "    def __init__(self, root, is_train=True, scaler=None):\n"
            "        X = load_partition(root, is_train)\n"
            "        if is_train:\n"
            "            self.scaler = StandardScaler()\n"
            "            self.X = self.scaler.fit_transform(X)\n"
            "        else:\n"
            "            self.X = scaler.transform(X)\n"
            "train_ds = EEGDataset('/data/eeg', is_train=True)\n"
            "test_ds = EEGDataset('/data/eeg', is_train=False, scaler=train_ds.scaler)\n"
            "tr_sub, val_sub = random_split(train_ds, [800, 200])\n",
        )
        self.assertEqual(check_npe002_code(clean_ds_train_guard_2), [])

        # 8. Tricky-clean 0-FP guard: per-epoch time-axis normalization (axis=-1) inside Dataset.__init__
        clean_ds_per_epoch_norm = CodeDocument(
            "eeg_dataset_per_epoch.py",
            "python",
            "from torch.utils.data import Dataset, random_split\n"
            "class EpochDataset(Dataset):\n"
            "    def __init__(self, X_3d):\n"
            "        self.X = (X_3d - X_3d.mean(axis=-1, keepdims=True)) / X_3d.std(axis=-1, keepdims=True)\n"
            "ds = EpochDataset(X_epochs)\n"
            "tr_ds, te_ds = random_split(ds, [800, 200])\n",
        )
        self.assertEqual(check_npe002_code(clean_ds_per_epoch_norm), [])

    def test_npe002_presplit_csp_ica_fa_and_guards(self) -> None:
        bad_csp = CodeDocument(
            "csp.py",
            "python",
            "from mne.decoding import CSP\nfrom sklearn.model_selection import GroupKFold, cross_val_score\n"
            "X_csp = CSP(n_components=4).fit_transform(X_eeg, y)\n"
            "scores = cross_val_score(lda, X_csp, y, cv=GroupKFold(5), groups=subs)\n",
        )
        self.assertTrue(any(a.rule_id == "NPE-002" and a.priority == "P0" for a in check_npe002_code(bad_csp)))

        clean_pipe = CodeDocument(
            "clean.py",
            "python",
            "from mne.decoding import CSP\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.model_selection import GroupKFold, cross_val_score\n"
            "pipe = Pipeline([('csp', CSP(4)), ('lda', lda)])\n"
            "scores = cross_val_score(pipe, X_eeg, y, cv=GroupKFold(5), groups=subs)\n",
        )
        self.assertEqual(check_npe002_code(clean_pipe), [])

        # Zero-FP guards: R scale() inside lm()/lmer() formula & unpenalized OLS method="lm"
        clean_r_ols = CodeDocument(
            "clean_ols.R",
            "r",
            "library(caret)\nlibrary(lme4)\n"
            "m1 <- lmer(rt ~ scale(age) + (1 | subject_id), data = df)\n"
            "df$x_z <- scale(df$x)\n"
            "fit <- train(y ~ x_z, data = df, method = 'lm', trControl = trainControl(method = 'cv'))\n",
        )
        self.assertEqual(check_npe002_code(clean_r_ols), [])

    def test_npe003_statcheck_grim_grimmer_and_stat006_synergy(self) -> None:
        bad_tbl = TableData(
            "psych_study",
            ["n", "likert_mean", "sd", "t_stat", "df", "p_value"],
            [[12, 3.45, 0.80, 1.05, 25, "< 0.001"]],
            raw_rows=[["12", "3.45", "0.80", "1.05", "25", "< 0.001"]],
        )
        alerts = check_npe003_tabular([bad_tbl])
        types = {a.evidence.get("check_type") for a in alerts}
        self.assertIn("GRIM", types)
        self.assertIn("statcheck", types)

        # STAT-006 must ALWAYS remain active under neuro_psych_econ profile!
        corrupt_p = TableData("bad_p", ["study", "t_stat", "df", "p_value"], [["S1", 2.1, 30, -0.02], ["S2", 1.5, 30, 0.14]])
        prof = discover_builtin_profiles()["neuro_psych_econ"]
        st_alerts, _ = audit_table_stats(corrupt_p, suppress_rules=prof.suppress_rules, signed_unbounded_columns=prof.signed_unbounded_columns)
        self.assertTrue(any(a.rule_id == "STAT-006" and a.priority == "P0" for a in st_alerts))

        # Zero-FP guard: RGB color palette CSV (`r`, `g`, `b` = 120, 45, 200) must NOT trigger |r|>1!
        rgb_tbl = TableData(
            "RBG_code_7networks",
            ["network", "r", "g", "b"],
            [["Visual", 120, 18, 134], ["SomMot", 70, 130, 180]],
            source_file="RBG_code_7networks.csv",
        )
        self.assertEqual(check_npe003_tabular([rgb_tbl]), [])

    def test_npe004_stata_r_python_and_zero_fp_guards(self) -> None:
        # Stata: xtreg, fe robust is auto-clustered (0 FP); residualization & e(sample) non-inference also 0 FP!
        clean_do = CodeDocument(
            "clean.do",
            "stata",
            "xtset firm_id year\n"
            "xtreg y x, fe robust\n"
            "* placebo pre-trend\n"
            "reghdfe y F.treat, absorb(firm_id year) vce(cluster firm_id)\n"
            "reghdfe y x, absorb(firm_id year) res(resid_y)\n"
            "areg y x, absorb(firm_id)\n"
            "predict r_hat, resid\n"
            "xtreg y x, fe\n"
            "gen in_samp = e(sample)\n",
        )
        self.assertEqual(check_npe004_code(clean_do), [])

        bad_do = CodeDocument("bad.do", "stata", "reghdfe y F.x, absorb(firm_id year) vce(robust)\nsynth gdp gdp(1990(1)2005), trunit(1) trperiod(2000)\n")
        a_do = check_npe004_code(bad_do)
        self.assertEqual(len(a_do), 2)
        self.assertTrue(all(a.rule_id == "NPE-004" and a.priority == "P0" for a in a_do))

        # R: feols clusters on 1st FE by default (0 FP), only flagged when vcov="iid" / se="standard"
        clean_r = CodeDocument("clean.R", "r", "library(fixest)\nm <- feols(y ~ x | firm_id + year, data = df)\n")
        self.assertEqual(check_npe004_code(clean_r), [])

        bad_r = CodeDocument("bad.R", "r", "library(fixest)\nm <- feols(y ~ x | firm_id + year, data = df, vcov = 'iid')\n")
        self.assertTrue(any(a.rule_id == "NPE-004" for a in check_npe004_code(bad_r)))

    def test_end_to_end_clean_zero_fp_and_cli_faulty_npe_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Clean multi-language NPE repo -> ZERO alerts!
            clean_repo = Path(tmp) / "clean_npe"
            clean_repo.mkdir()
            (clean_repo / "eeg_clean.py").write_text(
                "import mne\nimport numpy as np\n"
                "from mne.decoding import CSP\n"
                "from sklearn.pipeline import Pipeline\n"
                "from sklearn.model_selection import GroupKFold, cross_val_score\n"
                "raw = mne.io.read_raw_fif('sub01.fif', preload=True)\n"
                "raw.filter(8., 30.)\n"
                "pipe = Pipeline([('csp', CSP(4)), ('clf', clf)])\n"
                "scores = cross_val_score(pipe, X_eeg, y, cv=GroupKFold(5), groups=subject_id)\n"
                "effect_mag = np.abs(t_stat)\n",
                encoding="utf-8",
            )
            (clean_repo / "panel.do").write_text(
                "xtset firm_id year\n"
                "reghdfe wage treated age, absorb(firm_id year) vce(cluster firm_id)\n",
                encoding="utf-8",
            )
            (clean_repo / "study_stats.csv").write_text(
                "condition,n,likert_mean,sd,t_stat,df,cohens_d,p_value\n"
                "Exp,10,3.00,0.47,-2.23,10,-0.65,0.050\n"
                "Ctrl,10,3.20,0.63,1.50,10,0.42,0.164\n",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_repo, profiles="auto")
            self.assertEqual(rep_clean.active_profiles, ["neuro_psych_econ"])
            self.assertEqual(rep_clean.alerts, [], f"Unexpected FPs on clean NPE repo: {[a.to_dict() for a in rep_clean.alerts]}")

            # 2. Faulty multi-language NPE repo via CLI `python -m sciaudit scan`
            bad_repo = Path(tmp) / "faulty_npe"
            bad_repo.mkdir()
            (bad_repo / "eeg_leak.py").write_text(
                "import mne\nfrom mne.decoding import CSP\nfrom sklearn.model_selection import train_test_split\n"
                "X_csp = CSP(n_components=4).fit_transform(X_eeg, y)\n"
                "X_tr, X_te, y_tr, y_te = train_test_split(X_csp, y, stratify=df['subject_id'], test_size=0.2)\n",
                encoding="utf-8",
            )
            (bad_repo / "panel_flaw.do").write_text(
                "xtset firm_id year\n"
                "reghdfe wage F.sales, absorb(firm_id year)\n",
                encoding="utf-8",
            )
            write_xlsx(
                bad_repo / "psych_results.xlsx",
                {
                    "Summary": [
                        ["condition", "n", "likert_mean", "t_stat", "df", "p_value"],
                        ["Treat", 12, 3.45, 0.90, 25, 0.002],
                    ]
                },
            )
            out_json = Path(tmp) / "npe_report.json"
            proc = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(bad_repo), "--profiles", "auto", "--out", str(out_json)],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Priority triage", proc.stdout)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["active_profiles"], ["neuro_psych_econ"])
            rids = {a["rule_id"] for a in payload["alerts"]}
            self.assertTrue({"NPE-001", "NPE-002", "NPE-003", "NPE-004"}.issubset(rids), f"Missing rules: {rids}")


if __name__ == "__main__":
    unittest.main()
