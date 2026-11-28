"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `omics_bio`.

Generates 400 realistic Multi-Omics, Single-Cell & Bioinformatics ML audit cases
(100 per rule `OMICS-001`..`OMICS-004`: 50 tricky realistic clean negative controls
+ 50 mild/moderate/severe Python/R/tabular/FASTA faults) with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/omics_benchmark_results.json
  - benchmarks/omics_benchmark_summary.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sciaudit.core.statcheck import audit_table_stats  # noqa: E402
from sciaudit.domains.omics_bio import (  # noqa: E402
    audit_omics_split_tables,
    audit_sequence_split_tables,
    check_omics001_code,
    check_omics001_tabular,
    check_omics002_code,
    check_omics003_code,
    check_omics004_code,
    check_omics004_tabular,
)
from sciaudit.profiles.loader import load_profile_by_name  # noqa: E402
from sciaudit.types import CodeDocument, ProfileSpec, TableData  # noqa: E402

SEED = 2026

_AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
_DNA_ALPHABET = list("ACGT")
_CELL_TYPES = ("CD4_T", "CD8_T", "B_cell", "NK_cell", "Monocyte", "Macrophage", "DC", "Epithelial")


def _rand_aa_seqs(rng: np.random.Generator, n: int, min_len: int = 12, max_len: int = 35, prefix: str = "") -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        L = int(rng.integers(min_len, max_len + 1))
        s = prefix + "".join(_AA_ALPHABET[int(i)] for i in rng.integers(0, len(_AA_ALPHABET), size=L))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _rand_dna_seqs(rng: np.random.Generator, n: int, length: int = 24, prefix: str = "") -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        s = prefix + "".join(_DNA_ALPHABET[int(i)] for i in rng.integers(0, 4, size=length))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _make_expr_matrix(rng: np.random.Generator, n: int, d: int = 8) -> np.ndarray:
    cols = [rng.normal(loc=float(j + 2.5), scale=1.2 + 0.15 * j, size=n) for j in range(d)]
    return np.column_stack(cols)


# =============================================================================
# RULE 1: OMICS-001 (Cell-Level / Donor-Unaware Split Leakage)
# =============================================================================
def run_omics001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        om_alerts = [a for a in alerts if a.rule_id == "OMICS-001"]
        records.append(
            {
                "module": "OMICS-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(om_alerts) > 0,
                "n_alerts": len(om_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in om_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 10 Disjoint donor/patient/orig.ident/TCGA tabular splits (many cells per donor, shared cell_types!)
    donor_cols = ["donor_id", "patient_id", "orig.ident", "sample_id", "tcga_id"]
    for i in range(10):
        dcol = donor_cols[i % len(donor_cols)]
        tr_rows: list[list[Any]] = []
        te_rows: list[list[Any]] = []
        cell_i = 0
        for d in range(1, 7):
            did = f"TCGA-AB-{1000 + d}-01A" if dcol == "tcga_id" else f"D_TR_{i}_{d}"
            for _ in range(12):
                cell_i += 1
                tr_rows.append([
                    f"BARCODE_{cell_i:05d}-1",
                    did,
                    _CELL_TYPES[cell_i % len(_CELL_TYPES)],
                    *[float(v) for v in rng.normal(3.0, 1.5, size=5)],
                    int(d % 2),
                ])
        for d in range(7, 10):
            did = f"TCGA-CD-{2000 + d}-01A" if dcol == "tcga_id" else f"D_TE_{i}_{d}"
            for _ in range(12):
                cell_i += 1
                te_rows.append([
                    f"BARCODE_{cell_i:05d}-1",
                    did,
                    _CELL_TYPES[cell_i % len(_CELL_TYPES)],
                    *[float(v) for v in rng.normal(3.0, 1.5, size=5)],
                    int(d % 2),
                ])
        hdrs = ["cell_id", dcol, "cell_type", "GENE1", "GENE2", "GENE3", "GENE4", "GENE5", "label"]
        t0 = time.perf_counter()
        alerts = audit_omics_split_tables(TableData("train", hdrs, tr_rows), TableData("test", hdrs, te_rows))
        _rec(f"OMICS001_clean_tab_{i:02d}", False, "clean", f"disjoint_{dcol}_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean single-table split & GroupKFold donor-isolated fold tables
    for i in range(8):
        if i < 4:
            rows = []
            for d in range(1, 9):
                sp = "train" if d <= 6 else "test"
                for c in range(8):
                    rows.append([f"C_{d}_{c}", f"Donor_{d}", sp, _CELL_TYPES[c % len(_CELL_TYPES)], float(rng.normal(2, 1))])
            tbl = TableData("scrna_split", ["barcode", "donor_id", "split", "cell_type", "CD3D"], rows)
        else:
            rows = []
            for fold in range(5):
                for d in range(2):
                    did = f"Patient_F{fold}_{d}"
                    for c in range(6):
                        rows.append([f"BC_{fold}_{d}_{c}", did, fold, _CELL_TYPES[c % len(_CELL_TYPES)], float(rng.normal(2, 1))])
            tbl = TableData("scrna_cv", ["cell_id", "patient_id", "fold", "cell_type", "MS4A1"], rows)
        t0 = time.perf_counter()
        alerts = check_omics001_tabular([tbl])
        _rec(f"OMICS001_clean_singletbl_{i:02d}", False, "clean", "clean_single_table_donor_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 7 Sparse low-cardinality integer UMI count matrices (natural zero/integer ties -> 0 FP!)
    for i in range(7):
        X_tr = rng.poisson(0.4, size=(90, 6)).astype(float)
        X_te = rng.poisson(0.4, size=(35, 6)).astype(float)
        hdrs = [f"UMI_G{j}" for j in range(6)] + ["label"]
        t_tr = TableData("train_umi", hdrs, [[*X_tr[r].tolist(), int(rng.integers(0, 2))] for r in range(90)])
        t_te = TableData("test_umi", hdrs, [[*X_te[r].tolist(), int(rng.integers(0, 2))] for r in range(35)])
        t0 = time.perf_counter()
        alerts = audit_omics_split_tables(t_tr, t_te)
        _rec(f"OMICS001_clean_umi_{i:02d}", False, "clean", "sparse_integer_umi_counts", alerts, (time.perf_counter() - t0) * 1000.0)

    # 13 Clean Python scRNA-seq scripts (unsupervised atlases, donor-grouped splits, external cohorts, bulk, dead code)
    clean_o1_py = [
        ("unsupervised_scanpy_atlas", "import scanpy as sc\nadata = sc.read_h5ad('atlas.h5ad')\nsc.pp.normalize_total(adata, target_sum=1e4)\nsc.pp.log1p(adata)\nsc.pp.highly_variable_genes(adata)\nsc.tl.pca(adata)\nsc.pp.neighbors(adata)\nsc.tl.umap(adata)\nsc.tl.leiden(adata)\n"),
        ("unsupervised_scvi_atlas", "import scanpy as sc\nimport scvi\nadata = sc.read_h5ad('pbmc.h5ad')\nscvi.model.SCVI.setup_anndata(adata, batch_key='donor_id')\nvae = scvi.model.SCVI(adata)\nvae.train()\nadata.obsm['X_scVI'] = vae.get_latent_representation()\n"),
        ("unsupervised_scvelo_traj", "import scvelo as scv\nadata = scv.read('pancreas.h5ad')\nscv.pp.filter_and_normalize(adata)\nscv.tl.velocity(adata)\nscv.pl.velocity_embedding_stream(adata)\n"),
        ("group_kfold_scanpy", "import scanpy as sc\nfrom sklearn.model_selection import GroupKFold\nadata = sc.read_h5ad('pbmc.h5ad')\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(adata.X, adata.obs['disease'], groups=adata.obs['donor_id']):\n    pass\n"),
        ("strat_group_kfold_sc", "import scanpy as sc\nfrom sklearn.model_selection import StratifiedGroupKFold\ncv = StratifiedGroupKFold(n_splits=5)\nfor tr, te in cv.split(adata.X, y, groups=adata.obs['patient_id']):\n    pass\n"),
        ("group_shuffle_split_sc", "import anndata as ad\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=1, test_size=0.2)\ntr, te = next(gss.split(adata.X, y, groups=adata.obs['donor_id']))\n"),
        ("leave_one_donor_out", "import scanpy as sc\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(adata.X, y, groups=adata.obs['sample_id']):\n    pass\n"),
        ("unique_donors_tts", "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\nunique_donors = adata.obs['donor_id'].unique()\ntr_d, te_d = train_test_split(unique_donors, test_size=0.2, random_state=42)\nadata_tr = adata[adata.obs['donor_id'].isin(tr_d)]\n"),
        ("inline_unique_donors_tts", "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\ntr_p, te_p = train_test_split(adata.obs['patient_id'].unique(), test_size=0.2)\n"),
        ("cv_with_groups_kw", "import scanpy as sc\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nscores = cross_val_score(clf, adata.X, y, cv=GroupKFold(5), groups=adata.obs['donor_id'])\n"),
        ("external_cohort_files", "import scanpy as sc\nadata_train = sc.read_h5ad('cohort_a_train.h5ad')\nadata_test = sc.read_h5ad('cohort_b_external.h5ad')\nclf.fit(adata_train.X, adata_train.obs['label'])\n"),
        ("bulk_one_patient_per_row", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('bulk_rnaseq_counts.csv')\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)\n"),
        ("dead_code_sc_split", "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_tr, X_te = train_test_split(adata.X, test_size=0.2)\n"),
    ]
    for i, (st, src) in enumerate(clean_o1_py):
        doc = CodeDocument(f"clean_o1_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_omics001_code(doc)
        _rec(f"OMICS001_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Clean R single-cell scripts (unsupervised Seurat/SCE/Monocle3, donor-grouped splits, downsampling heatmap, dead code)
    clean_o1_r = [
        ("unsupervised_seurat_atlas", "library(Seurat)\nseu <- CreateSeuratObject(counts)\nseu <- NormalizeData(seu)\nseu <- FindVariableFeatures(seu)\nseu <- ScaleData(seu)\nseu <- RunPCA(seu)\nseu <- FindNeighbors(seu)\nseu <- FindClusters(seu)\nseu <- RunUMAP(seu, dims = 1:20)\n"),
        ("unsupervised_seurat_harmony", "library(Seurat)\nlibrary(harmony)\nseu <- RunHarmony(seu, 'orig.ident')\nseu <- RunUMAP(seu, reduction = 'harmony', dims = 1:30)\nmarkers <- FindAllMarkers(seu)\n"),
        ("unsupervised_sce_scran", "library(SingleCellExperiment)\nlibrary(scran)\nlibrary(scater)\nsce <- logNormCounts(sce)\nsce <- runPCA(sce)\nsce <- runUMAP(sce)\n"),
        ("unsupervised_monocle3", "library(monocle3)\ncds <- preprocess_cds(cds, num_dim = 50)\ncds <- reduce_dimension(cds)\ncds <- cluster_cells(cds)\ncds <- learn_graph(cds)\n"),
        ("seurat_downsample_heatmap", "library(Seurat)\nplot_cells <- sample(colnames(seu), 2000)\nDoHeatmap(subset(seu, cells = plot_cells), features = top10$gene)\n"),
        ("r_group_kfold", "library(Seurat)\nlibrary(caret)\nfolds <- groupKFold(seu$donor_id, k = 5)\nfit <- train(x = mat, y = y, method = 'rf', trControl = trainControl(index = folds))\n"),
        ("r_group_initial_split", "library(Seurat)\nlibrary(rsample)\nsp <- group_initial_split(meta_df, group = donor_id, prop = 0.8)\ntrain_df <- training(sp)\ntest_df <- testing(sp)\n"),
        ("r_group_vfold_cv", "library(SingleCellExperiment)\nlibrary(rsample)\nfolds <- group_vfold_cv(cell_df, group = patient_id, v = 5)\n"),
        ("r_unique_donor_sample", "library(Seurat)\ndonors <- unique(seu@meta.data$orig.ident)\ntrain_donors <- sample(donors, size = floor(0.8 * length(donors)))\nseu_train <- subset(seu, orig.ident %in% train_donors)\nseu_test <- subset(seu, !(orig.ident %in% train_donors))\n"),
        ("r_unique_patient_partition", "library(Seurat)\nlibrary(caret)\npts <- unique(seu$patient_id)\ntr_idx <- createDataPartition(pts, p = 0.8, list = FALSE)\ntrain_patients <- pts[tr_idx]\nseu_tr <- subset(seu, patient_id %in% train_patients)\n"),
        ("r_external_cohort_rds", "library(Seurat)\nlibrary(randomForest)\nseu_train <- readRDS('cohortA_seurat.rds')\nseu_test <- readRDS('cohortB_external.rds')\nrf <- randomForest(t(GetAssayData(seu_train)), seu_train$label)\n"),
        ("r_dead_code_split", "library(Seurat)\nlibrary(caret)\nif (FALSE) {\n  idx <- createDataPartition(seu$cell_type, p = 0.8, list = FALSE)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_o1_r):
        doc = CodeDocument(f"clean_o1_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_omics001_code(doc)
        _rec(f"OMICS001_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 12 Tabular donor/patient/orig.ident/TCGA aliquot overlap with disjoint cell barcodes (4 mild, 4 moderate, 4 severe)
    tab_specs = [("mild", 1)] * 4 + [("moderate", 3)] * 4 + [("severe", 6)] * 4
    for i, (inten, k_ov) in enumerate(tab_specs):
        dcol = donor_cols[i % len(donor_cols)]
        tr_rows = []
        te_rows = []
        cid = 0
        for d in range(1, 9):
            did = f"TCGA-AA-{3000 + d}-01A" if dcol == "tcga_id" else f"Donor_{d}"
            for _ in range(10):
                cid += 1
                tr_rows.append([f"CELL_TR_{cid:05d}", did, _CELL_TYPES[cid % len(_CELL_TYPES)], *[float(v) for v in rng.normal(2, 1, size=4)]])
        for d in range(1, 9):
            if d <= k_ov:
                # For TCGA, test tumor vs matched normal (-11A) or replicate aliquot (-01B) from SAME patient!
                did = f"TCGA-AA-{3000 + d}-11A" if dcol == "tcga_id" else f"Donor_{d}"
            else:
                did = f"TCGA-ZZ-{9000 + d}-01A" if dcol == "tcga_id" else f"Donor_EXT_{d}"
            for _ in range(5):
                cid += 1
                te_rows.append([f"CELL_TE_{cid:05d}", did, _CELL_TYPES[cid % len(_CELL_TYPES)], *[float(v) for v in rng.normal(2, 1, size=4)]])
        hdrs = ["cell_id", dcol, "cell_type", "G1", "G2", "G3", "G4"]
        t0 = time.perf_counter()
        alerts = audit_omics_split_tables(TableData("train_cells", hdrs, tr_rows), TableData("test_cells", hdrs, te_rows))
        _rec(f"OMICS001_fault_tab_{i:02d}", True, inten, f"donor_overlap_{dcol}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Single-table split/fold donor overlap (3 mild, 3 moderate, 2 severe)
    st_specs = [("mild", 1)] * 3 + [("moderate", 3)] * 3 + [("severe", 6)] * 2
    for i, (inten, k_ov) in enumerate(st_specs):
        if i % 2 == 0:
            rows = []
            for d in range(1, 9):
                for c in range(6):
                    rows.append([f"BC_TR_{d}_{c}", f"OrigSample_{d}", "train", float(rng.normal(2, 1))])
            for d in range(1, 9):
                did = f"OrigSample_{d}" if d <= k_ov else f"OrigSample_NEW_{d}"
                for c in range(4):
                    rows.append([f"BC_TE_{d}_{c}", did, "test", float(rng.normal(2, 1))])
            tbl = TableData("cells_meta", ["barcode", "orig.ident", "split", "CD3E"], rows)
        else:
            rows = []
            for d in range(1, k_ov + 1):
                rows.append([f"C_A_{d}", f"Subj_{d}", 0, float(rng.normal(2, 1))])
                rows.append([f"C_B_{d}", f"Subj_{d}", 3, float(rng.normal(2, 1))])
            for fold in range(5):
                for d in range(2):
                    rows.append([f"C_F{fold}_{d}", f"Subj_F{fold}_{d}", fold, float(rng.normal(2, 1))])
            tbl = TableData("cells_cv", ["cell_id", "subject_id", "fold", "NKG7"], rows)
        t0 = time.perf_counter()
        alerts = check_omics001_tabular([tbl])
        _rec(f"OMICS001_fault_singletbl_{i:02d}", True, inten, "single_table_donor_leak", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Exact continuous multi-omics expression clones (2 mild, 2 moderate, 2 severe)
    cl_specs = [("mild", 3), ("mild", 4), ("moderate", 10), ("moderate", 15), ("severe", 22), ("severe", 30)]
    for i, (inten, k_cl) in enumerate(cl_specs):
        X_tr = _make_expr_matrix(rng, 100, d=8)
        X_te = _make_expr_matrix(rng, 45, d=8)
        X_te[:k_cl] = X_tr[:k_cl] + rng.uniform(-1e-11, 1e-11, size=(k_cl, 8))
        hdrs = [f"ENSG0000{j:04d}" for j in range(8)] + ["label"]
        t_tr = TableData("train_expr", hdrs, [[*X_tr[r].tolist(), int(rng.integers(0, 2))] for r in range(100)])
        t_te = TableData("test_expr", hdrs, [[*X_te[r].tolist(), int(rng.integers(0, 2))] for r in range(45)])
        t0 = time.perf_counter()
        alerts = audit_omics_split_tables(t_tr, t_te)
        _rec(f"OMICS001_fault_clone_{i:02d}", True, inten, "omics_feature_clones", alerts, (time.perf_counter() - t0) * 1000.0)

    # 14 Python AST cell-level random splits (5 mild, 5 moderate, 4 severe)
    fault_o1_py = [
        ("mild", "unused_gkf_import", "import scanpy as sc\nfrom sklearn.model_selection import GroupKFold, train_test_split\nadata = sc.read_h5ad('pbmc.h5ad')\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, adata.obs['cell_type'], test_size=0.2)\n"),
        ("mild", "cv_int_no_groups", "import scanpy as sc\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(clf, adata.X, adata.obs['disease'], cv=5)\n"),
        ("mild", "shuffle_split_sc", "import anndata\nfrom sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(adata.X):\n    pass\n"),
        ("mild", "multisample_biopsy_tts", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('spatial_spots.csv')\nspots = df['spot']\ndonor_id = df['donor_id']\nX_tr, X_te = train_test_split(df[genes], test_size=0.2)\n"),
        ("mild", "gridsearch_cv_int_sc", "import scanpy as sc\nfrom sklearn.model_selection import GridSearchCV\ngs = GridSearchCV(clf, param_grid, cv=5)\ngs.fit(adata.X, y)\n"),
        ("moderate", "scanpy_tts_basic", "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\nadata = sc.read_h5ad('tumor.h5ad')\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, adata.obs['response'], test_size=0.2, random_state=42)\n"),
        ("moderate", "scanpy_stratified_kf", "import scanpy as sc\nfrom sklearn.model_selection import StratifiedKFold\nskf = StratifiedKFold(n_splits=5, shuffle=True)\nfor tr, te in skf.split(adata.obsm['X_pca'], adata.obs['disease']):\n    pass\n"),
        ("moderate", "scvi_kfold_cells", "import scvi\nfrom sklearn.model_selection import KFold\nkf = KFold(n_splits=5)\nfor tr, te in kf.split(latent_cells):\n    pass\n"),
        ("moderate", "cell_barcode_df_tts", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('cells.csv')\ncell_id = df['cell_barcode']\nX_tr, X_te = train_test_split(df[genes], test_size=0.2)\n"),
        ("moderate", "squidpy_spatial_skf", "import squidpy as sq\nfrom sklearn.model_selection import StratifiedKFold\nadata = sq.datasets.visium_hne_adata()\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(adata.X, adata.obs['cluster']):\n    pass\n"),
        ("severe", "stratify_by_donor_bug", "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\nadata = sc.read_h5ad('pbmc.h5ad')\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, adata.obs['disease'], stratify=adata.obs['donor_id'], test_size=0.2)\n"),
        ("severe", "torch_random_split_sc", "import scanpy as sc\nfrom torch.utils.data import random_split\nadata = sc.read_h5ad('cells.h5ad')\ndonor_id = adata.obs['donor_id']\ntrain_ds, test_ds = random_split(cell_dataset, [8000, 2000])\n"),
        ("severe", "repeated_skf_cells", "import scanpy as sc\nfrom sklearn.model_selection import RepeatedStratifiedKFold\nrskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=5)\nfor tr, te in rskf.split(adata.X, adata.obs['label']):\n    pass\n"),
        ("severe", "celltypist_tts_donor_ignored", "import scanpy as sc\nimport celltypist\nfrom sklearn.model_selection import train_test_split\nadata = sc.read_h5ad('cohort.h5ad')\ndonors = adata.obs['patient_id']\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, adata.obs['cell_type'], test_size=0.25)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_o1_py):
        doc = CodeDocument(f"fault_o1_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_omics001_code(doc)
        _rec(f"OMICS001_fault_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 R single-cell cell-level random splits (3 mild, 3 moderate, 4 severe)
    fault_o1_r = [
        ("mild", "r_caret_create_folds", "library(Seurat)\nlibrary(caret)\nfolds <- createFolds(seu$cell_type, k = 5)\n"),
        ("mild", "r_rsample_vfold", "library(SingleCellExperiment)\nlibrary(rsample)\nfolds <- vfold_cv(as.data.frame(t(logcounts(sce))), v = 5)\n"),
        ("mild", "r_mlr3_cv", "library(Seurat)\nlibrary(mlr3)\nresampling <- rsmp('cv', folds = 5)\n"),
        ("moderate", "r_seurat_create_data_partition", "library(Seurat)\nlibrary(caret)\nidx <- createDataPartition(seu$disease, p = 0.8, list = FALSE)\nmat <- t(as.matrix(GetAssayData(seu)))\nfit <- train(mat[idx, ], seu$disease[idx], method = 'rf')\n"),
        ("moderate", "r_rsample_initial_split", "library(Seurat)\nlibrary(rsample)\nexpr_df <- as.data.frame(t(GetAssayData(seu)))\nsp <- initial_split(expr_df, prop = 0.8)\ntrain_df <- training(sp)\ntest_df <- testing(sp)\n"),
        ("moderate", "r_catools_sample_split", "library(SingleCellExperiment)\nlibrary(caTools)\nsplit <- sample.split(sce$label, SplitRatio = 0.75)\ntrain_x <- t(logcounts(sce))[, split]\ntest_x <- t(logcounts(sce))[, !split]\n"),
        ("severe", "r_sample_ncol_seurat", "library(Seurat)\nlibrary(randomForest)\nmat <- t(as.matrix(GetAssayData(seu)))\ndonor <- seu@meta.data$orig.ident\ntrain_idx <- sample(1:nrow(mat), size = floor(0.8 * nrow(mat)))\nrf <- randomForest(mat[train_idx, ], seu$disease[train_idx])\npred <- predict(rf, mat[-train_idx, ])\n"),
        ("severe", "r_sample_colnames_seurat", "library(Seurat)\nlibrary(glmnet)\ntrain_cells <- sample(colnames(seu), size = 0.7 * ncol(seu))\ntest_cells <- setdiff(colnames(seu), train_cells)\nfit <- cv.glmnet(t(GetAssayData(seu[, train_cells])), seu[, train_cells]$status)\n"),
        ("severe", "r_create_multi_folds_donor_present", "library(Seurat)\nlibrary(caret)\ndonor_id <- seu$donor_id\nfolds <- createMultiFolds(seu$status, k = 5, times = 3)\nfit <- train(t(GetAssayData(seu)), seu$status, method = 'xgbTree')\n"),
        ("severe", "r_sample_int_sce", "library(SingleCellExperiment)\nlibrary(ranger)\npatient_id <- colData(sce)$patient_id\ntrain_idx <- sample.int(ncol(sce), size = floor(0.8 * ncol(sce)))\nmod <- ranger(y ~ ., data = df[train_idx, ])\npreds <- predict(mod, df[-train_idx, ])\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_o1_r):
        doc = CodeDocument(f"fault_o1_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_omics001_code(doc)
        _rec(f"OMICS001_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 2: OMICS-002 (Pre-Split Global Batch Correction, Normalization & HVG Leakage)
# =============================================================================
def run_omics002_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    _ = rng

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str, lang: str = "python") -> None:
        ext = "py" if lang == "python" else "R"
        doc = CodeDocument(f"{case_id}.{ext}", lang, src)
        t0 = time.perf_counter()
        alerts = check_omics002_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        om_alerts = [a for a in alerts if a.rule_id == "OMICS-002"]
        records.append(
            {
                "module": "OMICS-002",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(om_alerts) > 0,
                "n_alerts": len(om_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in om_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Pure unsupervised Python Scanpy/ComBat/Harmony/scVI biology atlases (NO supervised split!)
    unsupervised_py = [
        "import scanpy as sc\nadata = sc.read_h5ad('pbmc.h5ad')\nsc.pp.normalize_total(adata)\nsc.pp.log1p(adata)\nsc.pp.highly_variable_genes(adata, n_top_genes=2000)\nsc.pp.scale(adata)\nsc.tl.pca(adata)\nsc.pp.neighbors(adata)\nsc.tl.umap(adata)\nsc.tl.leiden(adata)\n",
        "import scanpy as sc\nadata = sc.read_h5ad('multi_batch.h5ad')\nsc.pp.combat(adata, key='batch')\nsc.pp.pca(adata)\nsc.pp.neighbors(adata)\nsc.tl.umap(adata)\nsc.pl.umap(adata, color='cell_type')\n",
        "import scanpy as sc\nimport scanpy.external as sce\nadata = sc.read_h5ad('atlas.h5ad')\nsc.pp.highly_variable_genes(adata)\nsc.pp.scale(adata)\nsc.tl.pca(adata)\nsce.pp.harmony_integrate(adata, 'donor_id')\nsc.pp.neighbors(adata, use_rep='X_pca_harmony')\nsc.tl.umap(adata)\n",
        "import harmonypy as hm\nimport scanpy as sc\nsc.tl.pca(adata)\nho = hm.run_harmony(adata.obsm['X_pca'], adata.obs, 'batch')\nadata.obsm['X_harmony'] = ho.Z_corr.T\nsc.pp.neighbors(adata, use_rep='X_harmony')\n",
        "from inmoose.pycombat import pycombat_norm\nexpr_corr = pycombat_norm(expr_df, batch_vec)\nplt.scatter(expr_corr.iloc[0], expr_corr.iloc[1])\n",
        "import scvi\nimport scanpy as sc\nscvi.model.SCVI.setup_anndata(adata, batch_key='batch')\nvae = scvi.model.SCVI(adata)\nvae.train()\nadata.obsm['X_scVI'] = vae.get_latent_representation()\nsc.tl.umap(adata)\n",
        "import scanpy as sc\nsc.pp.regress_out(adata, ['total_counts', 'pct_counts_mt'])\nsc.pp.scale(adata, max_value=10)\nsc.tl.pca(adata)\nsc.pl.pca_variance_ratio(adata)\n",
        "from sklearn.decomposition import PCA\nfrom sklearn.preprocessing import StandardScaler\nX_s = StandardScaler().fit_transform(expr_mat)\nX_p = PCA(n_components=2).fit_transform(X_s)\nplt.scatter(X_p[:, 0], X_p[:, 1])\n",
        "import scanpy as sc\nimport bbknn\nsc.pp.highly_variable_genes(adata)\nsc.tl.pca(adata)\nbbknn.bbknn(adata, batch_key='batch')\nsc.tl.umap(adata)\n",
        "import squidpy as sq\nimport scanpy as sc\nsc.pp.highly_variable_genes(adata)\nsc.pp.pca(adata)\nsq.gr.spatial_neighbors(adata)\nsq.gr.spatial_autocorr(adata)\n",
        "import scanpy as sc\nimport cellrank as cr\nsc.pp.pca(adata)\nsc.pp.neighbors(adata)\nsc.tl.diffmap(adata)\n",
        "import scanpy as sc\nsc.pp.scale(adata)\nsc.tl.tsne(adata)\nsc.pl.tsne(adata, color='leiden')\n",
    ]
    for i, src in enumerate(unsupervised_py):
        _eval(f"OMICS002_clean_unsup_py_{i:02d}", False, "clean", "unsupervised_python_atlas", src, "python")

    # 10 Pure unsupervised R Seurat/ComBat/limma/DESeq2 biology scripts (NO supervised split!)
    unsupervised_r = [
        "library(Seurat)\nseu <- NormalizeData(seu)\nseu <- FindVariableFeatures(seu)\nseu <- ScaleData(seu)\nseu <- RunPCA(seu)\nseu <- RunUMAP(seu, dims = 1:20)\nDimPlot(seu)\n",
        "library(Seurat)\nlibrary(harmony)\nseu <- FindVariableFeatures(seu)\nseu <- ScaleData(seu)\nseu <- RunPCA(seu)\nseu <- RunHarmony(seu, 'batch')\nseu <- RunUMAP(seu, reduction = 'harmony', dims = 1:20)\n",
        "library(sva)\ncombat_expr <- ComBat(dat = expr_mat, batch = batch_vec, mod = mod)\npca_res <- prcomp(t(combat_expr))\nplot(pca_res$x[, 1], pca_res$x[, 2])\n",
        "library(limma)\nclean_expr <- removeBatchEffect(expr_mat, batch = meta$batch)\nfit <- lmFit(clean_expr, design)\nfit <- eBayes(fit)\ntopTable(fit)\n",
        "library(DESeq2)\ndds <- DESeqDataSetFromMatrix(counts, colData, design = ~ condition)\nvsd <- vst(dds, blind = TRUE)\nplotPCA(vsd, intgroup = 'condition')\n",
        "library(DESeq2)\nrld <- rlog(dds, blind = FALSE)\npheatmap(assay(rld)[top50, ], scale = 'row')\n",
        "library(Seurat)\nseu <- SCTransform(seu, verbose = FALSE)\nseu <- RunPCA(seu)\nseu <- FindClusters(seu)\n",
        "library(Seurat)\nanchors <- FindIntegrationAnchors(object.list = obj_list)\nseu_int <- IntegrateData(anchorset = anchors)\n",
        "library(batchelor)\nsce_mnn <- fastMNN(sce1, sce2)\n",
        "library(preprocessCore)\nnorm_mat <- normalize.quantiles(raw_mat)\nhclust(dist(t(norm_mat)))\n",
    ]
    for i, src in enumerate(unsupervised_r):
        _eval(f"OMICS002_clean_unsup_r_{i:02d}", False, "clean", "unsupervised_r_biology", src, "r")

    # 12 Clean Python ML pipelines (Pipeline, post-split train-only, stateless normalize_total/log1p, inside CV fold, post-CV refit)
    clean_ml_py = [
        "from sklearn.pipeline import Pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\npipe = Pipeline([('sc', StandardScaler()), ('clf', LogisticRegression())])\nscores = cross_val_score(pipe, X_genes, y, cv=gkf, groups=donors)\n",
        "from sklearn.pipeline import make_pipeline\nfrom sklearn.impute import KNNImputer\nfrom sklearn.decomposition import PCA\npipe = make_pipeline(KNNImputer(), StandardScaler(), PCA(20), RandomForestClassifier())\nscores = cross_validate(pipe, X_expr, y, cv=5)\n",
        "import scanpy as sc\nsc.pp.normalize_total(adata, target_sum=1e4)\nsc.pp.log1p(adata)\nunique_d = adata.obs['donor_id'].unique()\ntr_d, te_d = train_test_split(unique_d, test_size=0.2)\nadata_train = adata[adata.obs['donor_id'].isin(tr_d)].copy()\nadata_test = adata[adata.obs['donor_id'].isin(te_d)].copy()\nsc.pp.highly_variable_genes(adata_train, n_top_genes=2000)\nhvgs = adata_train.var_names[adata_train.var['highly_variable']]\nadata_train = adata_train[:, hvgs]\nadata_test = adata_test[:, hvgs]\n",
        "X_train, X_test, y_train, y_test = train_test_split(X_expr, y, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)\n",
        "X_train, X_test, y_train, y_test = train_test_split(X_expr, y, test_size=0.2)\nimp = SimpleImputer(strategy='median').fit(X_train)\nX_train = imp.transform(X_train)\nX_test = imp.transform(X_test)\n",
        "for tr_idx, te_idx in gkf.split(adata.X, y, groups=donors):\n    ad_tr = adata[tr_idx].copy()\n    sc.pp.highly_variable_genes(ad_tr, n_top_genes=1500)\n    sc.pp.scale(ad_tr)\n    sc.tl.pca(ad_tr)\n",
        "for tr_idx, te_idx in skf.split(X_expr, y):\n    sc = StandardScaler()\n    X_tr = sc.fit_transform(X_expr[tr_idx])\n    X_te = sc.transform(X_expr[te_idx])\n    clf.fit(X_tr, y[tr_idx])\n",
        "scores = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X_expr, y, cv=5)\nprod_scaler = StandardScaler().fit(X_expr)\n",
        "import scanpy as sc\nadata_train = sc.read_h5ad('train.h5ad')\nadata_test = sc.read_h5ad('test.h5ad')\nsc.pp.highly_variable_genes(adata_train)\nsc.pp.pca(adata_train)\nsc.tl.ingest(adata_test, adata_train, obs='cell_type')\n",
        "X_train, X_test, y_train, y_test = train_test_split(X_expr, y, test_size=0.2)\nmu = X_train.mean(axis=0)\nsd = X_train.std(axis=0)\nX_train = (X_train - mu) / sd\nX_test = (X_test - mu) / sd\n",
        "from sklearn.impute import KNNImputer\nX_train, X_test = train_test_split(X_expr, test_size=0.2)\nimp = KNNImputer(n_neighbors=5)\nX_train = imp.fit_transform(X_train)\nX_test = imp.transform(X_test)\n",
        "from sklearn.decomposition import PCA\nX_train, X_test = train_test_split(X_expr, test_size=0.2)\npca = PCA(n_components=30).fit(X_train)\nX_train = pca.transform(X_train)\nX_test = pca.transform(X_test)\n",
    ]
    for i, src in enumerate(clean_ml_py):
        _eval(f"OMICS002_clean_ml_py_{i:02d}", False, "clean", "clean_python_ml_prep", src, "python")

    # 10 Clean R ML pipelines (caret preProcess inside train, recipes, post-split train-only, inside CV fold, stateless NormalizeData)
    clean_ml_r = [
        "library(caret)\nfit <- caret::train(X_expr, y, method = 'glmnet', preProcess = c('center', 'scale'), trControl = trainControl(method = 'cv', number = 5))\n",
        "library(recipes)\nlibrary(rsample)\nsp <- initial_split(gene_df, prop = 0.8)\nrec <- recipe(label ~ ., data = training(sp)) %>% step_normalize(all_predictors())\n",
        "library(caret)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\ntrain_df <- expr_df[idx, ]\ntest_df <- expr_df[-idx, ]\npp <- preProcess(train_df, method = c('center', 'scale'))\ntrain_s <- predict(pp, train_df)\ntest_s <- predict(pp, test_df)\n",
        "library(Seurat)\nseu <- NormalizeData(seu)\ndonors <- unique(seu$donor_id)\ntrain_donors <- sample(donors, 8)\nseu_train <- subset(seu, donor_id %in% train_donors)\nseu_test <- subset(seu, !(donor_id %in% train_donors))\nseu_train <- FindVariableFeatures(seu_train)\nseu_train <- ScaleData(seu_train)\n",
        "library(sva)\nlibrary(glmnet)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\ntrain_mat <- expr[, idx]\ntest_mat <- expr[, -idx]\ntrain_bc <- ComBat(train_mat, batch = batch[idx])\n",
        "library(caret)\nlibrary(sva)\nfolds <- groupKFold(donors, k = 5)\nfor (k in seq_along(folds)) {\n  tr <- folds[[k]]\n  expr_tr <- ComBat(expr[, tr], batch = batch[tr])\n  fit <- cv.glmnet(t(expr_tr), y[tr])\n}\n",
        "library(DESeq2)\nlibrary(randomForest)\ntrain_counts <- read.csv('train_counts.csv')\ntest_counts <- read.csv('test_counts.csv')\ndds_train <- DESeqDataSetFromMatrix(train_counts, meta_tr, design = ~ label)\nvsd_train <- vst(dds_train)\n",
        "library(caret)\nlibrary(pheatmap)\nfit <- caret::train(X_expr, y, method = 'rf', trControl = trainControl(method = 'cv'))\npheatmap(X_expr, scale = 'row')\n",
        "library(Seurat)\nlibrary(rsample)\nfolds <- group_vfold_cv(meta, group = donor_id, v = 5)\nfor (fold in 1:5) {\n  seu_tr <- FindVariableFeatures(seu_tr)\n  seu_tr <- ScaleData(seu_tr)\n  seu_tr <- RunPCA(seu_tr)\n}\n",
        "library(caret)\nfit <- train(X, y, method = 'rf', trControl = trainControl(method = 'cv'))\nX_prod <- scale(X)\n",
    ]
    for i, src in enumerate(clean_ml_r):
        _eval(f"OMICS002_clean_ml_r_{i:02d}", False, "clean", "clean_r_ml_prep", src, "r")

    # 6 Dead code / comments (Python + R)
    dead_o2 = [
        ("python", "# sc.pp.combat(adata, key='batch')\nX_tr, X_te = train_test_split(adata.X, test_size=0.2)\n"),
        ("python", "if False:\n    sc.pp.highly_variable_genes(adata)\n    sc.pp.scale(adata)\nX_tr, X_te = train_test_split(adata.X, test_size=0.2)\n"),
        ("python", "if False:\n    X_test = StandardScaler().fit_transform(X_test)\n"),
        ("r", "# expr <- sva::ComBat(expr, batch)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("r", "if (FALSE) {\n  seu <- FindVariableFeatures(seu)\n  seu <- ScaleData(seu)\n}\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("r", "if (FALSE) {\n  X_test <- scale(X_test)\n}\n"),
    ]
    for i, (lang, src) in enumerate(dead_o2):
        _eval(f"OMICS002_clean_dead_{i:02d}", False, "clean", "dead_or_commented", src, lang)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 14 Python pre-split Scanpy/ComBat/Harmony/scVI (5 mild, 5 moderate, 4 severe)
    fault_py_sc = [
        ("mild", "import scanpy as sc\nsc.pp.highly_variable_genes(adata, n_top_genes=2000)\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, y, test_size=0.2)\n"),
        ("mild", "import scanpy as sc\nsc.pp.scale(adata, max_value=10)\nscores = cross_val_score(clf, adata.X, y, cv=gkf, groups=donors)\n"),
        ("mild", "import scanpy as sc\nsc.tl.pca(adata, n_comps=50)\nfor tr, te in gkf.split(adata.obsm['X_pca'], y, groups=donors):\n    pass\n"),
        ("mild", "import scanpy as sc\nsc.pp.regress_out(adata, ['total_counts'])\nX_tr, X_te = train_test_split(adata.X, test_size=0.2)\n"),
        ("mild", "import scanpy as sc\nsc.pp.neighbors(adata)\nsc.tl.umap(adata)\nX_tr, X_te = train_test_split(adata.obsm['X_umap'], test_size=0.2)\n"),
        ("moderate", "import scanpy as sc\nsc.pp.combat(adata, key='batch')\nX_tr, X_te, y_tr, y_te = train_test_split(adata.X, y, test_size=0.2)\n"),
        ("moderate", "from inmoose.pycombat import pycombat_norm\nexpr_bc = pycombat_norm(expr_df, batch)\nX_tr, X_te, y_tr, y_te = train_test_split(expr_bc.T, y, test_size=0.2)\n"),
        ("moderate", "import pycombat\nX_bc = pycombat.pycombat(X_expr, batch)\nscores = cross_val_score(clf, X_bc, y, cv=5)\n"),
        ("moderate", "import harmonypy as hm\nho = hm.run_harmony(X_pca, meta, 'batch')\nZ = ho.Z_corr.T\nfor tr, te in gkf.split(Z, y, groups=donors):\n    pass\n"),
        ("moderate", "import scanpy.external as sce\nsce.pp.harmony_integrate(adata, 'donor_id')\nX_tr, X_te = train_test_split(adata.obsm['X_pca_harmony'], test_size=0.2)\n"),
        ("severe", "import scanpy as sc\nfrom sklearn.ensemble import RandomForestClassifier\nsc.pp.combat(adata, key='batch')\nsc.pp.highly_variable_genes(adata)\nX_train = adata[train_mask].X\nX_test = adata[test_mask].X\nclf = RandomForestClassifier().fit(X_train, y_train)\n"),
        ("severe", "import scvi\nvae = scvi.model.SCVI(adata)\nvae.train()\nZ = vae.get_latent_representation()\nX_tr, X_te, y_tr, y_te = train_test_split(Z, y, test_size=0.2)\n"),
        ("severe", "import scanpy as sc\nimport bbknn\nsc.pp.highly_variable_genes(adata)\nsc.tl.pca(adata)\nbbknn.bbknn(adata, batch_key='batch')\nscores = cross_val_score(clf, adata.obsm['X_pca'], y, cv=5)\n"),
        ("severe", "import scanpy as sc\nsc.pp.combat(adata, key='batch')\nadata_hvg = adata[:, adata.var['highly_variable']]\nX_mat = adata_hvg.X\nfor tr, te in gkf.split(X_mat, y, groups=donors):\n    pass\n"),
    ]
    for i, (inten, src) in enumerate(fault_py_sc):
        _eval(f"OMICS002_fault_py_sc_{i:02d}", True, inten, "presplit_python_omics_batch_hvg", src, "python")

    # 10 Python pre-split sklearn/manual (3 mild, 4 moderate, 3 severe)
    fault_py_sk = [
        ("mild", "X_s = StandardScaler().fit_transform(X_genes)\nX_tr, X_te, y_tr, y_te = train_test_split(X_s, y, test_size=0.2)\n"),
        ("mild", "df_expr = df_expr.fillna(df_expr.mean())\nX_tr, X_te = train_test_split(df_expr, test_size=0.2)\n"),
        ("mild", "X_z = (X_expr - X_expr.mean(axis=0)) / X_expr.std(axis=0)\nscores = cross_val_score(clf, X_z, y, cv=5)\n"),
        ("moderate", "imp = KNNImputer(n_neighbors=5)\nX_imp = imp.fit_transform(X_prot)\nX_tr, X_te, y_tr, y_te = train_test_split(X_imp, y, test_size=0.2)\n"),
        ("moderate", "sc = RobustScaler()\nsc.fit(X_expr)\nX_tr, X_te = train_test_split(X_expr, test_size=0.2)\nX_tr = sc.transform(X_tr)\nX_te = sc.transform(X_te)\n"),
        ("moderate", "X_imp = SimpleImputer(strategy='median').fit_transform(X_metab)\nfor tr, te in skf.split(X_imp, y):\n    pass\n"),
        ("moderate", "X_p = PCA(n_components=30).fit_transform(X_expr)\nscores = cross_validate(clf, X_p, y, cv=5)\n"),
        ("severe", "X_q = QuantileTransformer().fit_transform(X_expr)\nX_tr, X_te = train_test_split(X_q, test_size=0.2)\n"),
        ("severe", "X_imp = IterativeImputer().fit_transform(X_prot)\nscores = cross_val_score(clf, X_imp, y, cv=10)\n"),
        ("severe", "X_res, y_res = SMOTE().fit_resample(X_expr, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res, test_size=0.2)\n"),
    ]
    for i, (inten, src) in enumerate(fault_py_sk):
        _eval(f"OMICS002_fault_py_sk_{i:02d}", True, inten, "presplit_python_sklearn_prep", src, "python")

    # 8 Python direct test fit (3 mild, 2 moderate, 3 severe)
    fault_py_test = [
        ("mild", "X_train, X_test = train_test_split(X_expr, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.fit_transform(X_test)\n"),
        ("mild", "X_train, X_test = train_test_split(X_expr, test_size=0.2)\nimp = SimpleImputer()\nX_train = imp.fit_transform(X_train)\nX_test = imp.fit_transform(X_test)\n"),
        ("mild", "X_train, X_test = train_test_split(X_expr, test_size=0.2)\nX_test = MinMaxScaler().fit_transform(X_test)\n"),
        ("moderate", "X_train, X_test = train_test_split(X_expr, test_size=0.2)\nX_test = KNNImputer().fit_transform(X_test)\n"),
        ("moderate", "sc = StandardScaler()\nsc.fit(X_test)\nX_test = sc.transform(X_test)\n"),
        ("severe", "import scanpy as sc\nsc.pp.scale(adata_train)\nsc.pp.scale(adata_test)\n"),
        ("severe", "import scanpy as sc\nsc.pp.highly_variable_genes(adata_train)\nsc.pp.highly_variable_genes(adata_test)\n"),
        ("severe", "import scanpy as sc\nsc.pp.combat(adata_test, key='batch')\n"),
    ]
    for i, (inten, src) in enumerate(fault_py_test):
        _eval(f"OMICS002_fault_py_te_{i:02d}", True, inten, "direct_test_fit_python", src, "python")

    # 14 R pre-split global ComBat/Harmony/removeBatchEffect/HVG/ScaleData/PCA/vst/rlog (4 mild, 5 moderate, 5 severe)
    fault_r_pre = [
        ("mild", "library(Seurat)\nlibrary(caret)\nseu <- FindVariableFeatures(seu)\nidx <- createDataPartition(seu$status, p = 0.8, list = FALSE)\n"),
        ("mild", "library(Seurat)\nlibrary(caret)\nseu <- ScaleData(seu)\nidx <- createDataPartition(seu$status, p = 0.8, list = FALSE)\n"),
        ("mild", "library(Seurat)\nlibrary(caret)\nseu <- RunPCA(seu)\nfolds <- groupKFold(seu$donor_id, k = 5)\n"),
        ("mild", "library(caret)\nexpr_s <- scale(expr_mat)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(sva)\nlibrary(glmnet)\nexpr_bc <- sva::ComBat(expr_mat, batch = batch)\nfit <- cv.glmnet(t(expr_bc), y, family = 'binomial')\n"),
        ("moderate", "library(sva)\nlibrary(caret)\ncounts_bc <- ComBat_seq(counts, batch = batch)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(harmony)\nlibrary(Seurat)\nlibrary(caret)\nseu <- RunHarmony(seu, 'donor_id')\nidx <- createDataPartition(seu$disease, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(limma)\nlibrary(glmnet)\nexpr_clean <- limma::removeBatchEffect(expr_mat, batch = batch)\nfit <- cv.glmnet(t(expr_clean), y)\n"),
        ("moderate", "library(DESeq2)\nlibrary(caret)\nvsd <- vst(dds)\nidx <- createDataPartition(colData$condition, p = 0.8, list = FALSE)\n"),
        ("severe", "library(DESeq2)\nlibrary(glmnet)\nrld <- rlog(dds)\nfit <- cv.glmnet(t(assay(rld)), y)\n"),
        ("severe", "library(preprocessCore)\nlibrary(caret)\nqmat <- normalize.quantiles(raw_expr)\nfit <- caret::train(t(qmat), y, method = 'rf', trControl = trainControl(method = 'cv'))\n"),
        ("severe", "library(caret)\npp <- preProcess(expr_df, method = c('center', 'scale'))\nexpr_s <- predict(pp, expr_df)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("severe", "library(impute)\nlibrary(glmnet)\nimp_mat <- impute.knn(expr_mat)$data\nfit <- cv.glmnet(t(imp_mat), y)\n"),
        ("severe", "library(sva)\nlibrary(randomForest)\nexpr_bc <- ComBat(expr_mat, batch = batch)\nfor (k in 1:5) {\n  rf <- randomForest(t(expr_bc[, folds != k]), y[folds != k])\n}\n"),
    ]
    for i, (inten, src) in enumerate(fault_r_pre):
        _eval(f"OMICS002_fault_r_pre_{i:02d}", True, inten, "presplit_r_omics_prep", src, "r")

    # 4 R direct test fit (2 mild, 1 moderate, 1 severe)
    fault_r_te = [
        ("mild", "library(Seurat)\nseu_train <- ScaleData(seu_train)\nseu_test <- ScaleData(seu_test)\n"),
        ("mild", "library(caret)\nX_train <- scale(X_train)\nX_test <- scale(X_test)\n"),
        ("moderate", "library(sva)\nexpr_train <- ComBat(expr_train, batch_tr)\nexpr_test <- ComBat(expr_test, batch_te)\n"),
        ("severe", "library(caret)\npp_tr <- preProcess(train_df)\npp_te <- preProcess(test_df)\n"),
    ]
    for i, (inten, src) in enumerate(fault_r_te):
        _eval(f"OMICS002_fault_r_te_{i:02d}", True, inten, "direct_test_fit_r", src, "r")

    return records


# =============================================================================
# RULE 3: OMICS-003 (CV-External DEG / Supervised Feature Selection — P0 CRITICAL)
# =============================================================================
def run_omics003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    _ = rng

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str, lang: str = "python") -> None:
        ext = "py" if lang == "python" else "R"
        doc = CodeDocument(f"{case_id}.{ext}", lang, src)
        t0 = time.perf_counter()
        alerts = check_omics003_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        om_alerts = [a for a in alerts if a.rule_id == "OMICS-003"]
        # Verify P0 priority lock on every OMICS-003 alert!
        all_p0 = all(a.priority == "P0" for a in om_alerts)
        records.append(
            {
                "module": "OMICS-003",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": (len(om_alerts) > 0 and all_p0),
                "n_alerts": len(om_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in om_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 12 Pure exploratory Python DEG / marker / volcano / enrichment scripts (NO ML split!)
    clean_exp_py = [
        "from pydeseq2.dds import DeseqDataSet\nfrom pydeseq2.ds import DeseqStats\ndds = DeseqDataSet(counts=counts_df, metadata=meta, design_factors='condition')\ndds.deseq2()\nstat_res = DeseqStats(dds)\nstat_res.summary()\nstat_res.results_df.to_csv('degs.csv')\n",
        "import scanpy as sc\nsc.tl.rank_genes_groups(adata, groupby='leiden', method='wilcoxon')\nsc.pl.rank_genes_groups(adata, n_genes=20)\n",
        "import scanpy as sc\nsc.tl.rank_genes_groups(adata, groupby='condition', method='t-test')\ndf = sc.get.rank_genes_groups_df(adata, group='treated')\n",
        "from scipy.stats import ttest_ind\nres = [ttest_ind(cases[g], ctrls[g]).pvalue for g in genes]\nvolcano_df['pval'] = res\nvolcano_df['abs_lfc'] = np.abs(volcano_df['log2fc'])\n",
        "from scipy.stats import mannwhitneyu\npvals = [mannwhitneyu(g1[g], g2[g]).pvalue for g in gene_list]\nplt.scatter(log2fc, -np.log10(pvals))\n",
        "import gseapy as gp\nfrom scipy.stats import ranksums\nstat = [ranksums(a[g], b[g]) for g in genes]\ngp.enrichr(gene_list=top_genes, gene_sets='KEGG_2021_Human')\n",
        "from sklearn.feature_selection import f_classif\nF, p = f_classif(X_expr, y_subtype)\nplt.bar(gene_names[:10], F[:10])\n",
        "from sklearn.feature_selection import mutual_info_classif\nmi = mutual_info_classif(X_expr, y_cluster)\npd.Series(mi, index=genes).sort_values().plot.barh()\n",
        "from scipy.stats import kruskal\npvals = [kruskal(*groups[g]).pvalue for g in genes]\n",
        "from scipy.stats import fisher_exact\nodds, p = fisher_exact([[12, 3], [4, 25]])\n",
        "from pydeseq2.dds import DeseqDataSet\ndds = DeseqDataSet(counts=counts, metadata=meta)\ndds.deseq2()\n",
        "from sklearn.linear_model import LassoCV\nlasso = LassoCV(cv=5).fit(X_expr, y)\ncoef_df = pd.DataFrame({'gene': genes, 'abs_coef': np.abs(lasso.coef_)})\n",
    ]
    for i, src in enumerate(clean_exp_py):
        _eval(f"OMICS003_clean_exp_py_{i:02d}", False, "clean", "exploratory_python_deg", src, "python")

    # 12 Pure exploratory R DEG / volcano / WGCNA / clusterProfiler scripts (NO ML split!)
    clean_exp_r = [
        "library(DESeq2)\ndds <- DESeqDataSetFromMatrix(counts, colData, design = ~ condition)\ndds <- DESeq(dds)\nres <- results(dds)\nwrite.csv(as.data.frame(res), 'deseq2_results.csv')\n",
        "library(edgeR)\ny_dge <- DGEList(counts = counts, group = group)\ny_dge <- calcNormFactors(y_dge)\nfit <- glmQLFit(y_dge, design)\nqlf <- glmQLFTest(fit, coef = 2)\ntopTags(qlf, n = 50)\n",
        "library(limma)\nfit <- lmFit(expr_mat, design)\nfit <- eBayes(fit)\ntab <- topTable(fit, number = Inf)\ndegs <- subset(tab, abs(logFC) > 1 & adj.P.Val < 0.05)\n",
        "library(Seurat)\nmarkers <- FindAllMarkers(seu, only.pos = TRUE)\nDoHeatmap(seu, features = markers$gene[1:20])\n",
        "library(Seurat)\ndeg <- FindMarkers(seu, ident.1 = 'Tumor', ident.2 = 'Normal')\nEnhancedVolcano(deg, lab = rownames(deg), x = 'avg_log2FC', y = 'p_val_adj')\n",
        "library(WGCNA)\nnet <- blockwiseModules(datExpr, power = 6)\nmoduleTraitCor <- cor(net$MEs, datTraits)\nmoduleTraitPvalue <- corPvalueStudent(moduleTraitCor, nrow(datExpr))\n",
        "library(clusterProfiler)\nlibrary(DESeq2)\ndds <- DESeq(dds)\nres <- results(dds)\nego <- enrichGO(rownames(subset(res, padj < 0.05)), OrgDb = org.Hs.eg.db)\n",
        "library(edgeR)\net <- exactTest(y_dge)\ntopTags(et)\n",
        "library(limma)\nfit <- eBayes(lmFit(expr, design))\ndt <- decideTests(fit)\nvennDiagram(dt)\n",
        "pvals <- apply(expr_mat, 1, function(x) wilcox.test(x[grp == 1], x[grp == 0])$p.value)\nplot(log2fc, -log10(pvals))\n",
        "pvals <- apply(expr_mat, 1, function(x) t.test(x ~ condition)$p.value)\n",
        "library(glmnet)\ncv_fit <- cv.glmnet(X_expr, y, alpha = 1, family = 'binomial', nfolds = 10)\nprint(min(cv_fit$cvm))\n",
    ]
    for i, src in enumerate(clean_exp_r):
        _eval(f"OMICS003_clean_exp_r_{i:02d}", False, "clean", "exploratory_r_deg", src, "r")

    # 10 Clean Python ML scripts (post-split train-only DEG/FS, Pipeline, inside CV fold, post-ML descriptive DEG)
    clean_ml_o3_py = [
        "from sklearn.pipeline import Pipeline\nfrom sklearn.feature_selection import SelectKBest, f_classif\npipe = Pipeline([('sel', SelectKBest(f_classif, k=50)), ('clf', LogisticRegression())])\nscores = cross_val_score(pipe, X_expr, y, cv=5)\n",
        "from sklearn.pipeline import make_pipeline\nfrom sklearn.feature_selection import RFE\npipe = make_pipeline(RFE(LogisticRegression(), n_features_to_select=20), RandomForestClassifier())\nscores = cross_val_score(pipe, X_expr, y, cv=5)\n",
        "X_train, X_test, y_train, y_test = train_test_split(X_expr, y, test_size=0.2)\nsel = SelectKBest(f_classif, k=50)\nX_train = sel.fit_transform(X_train, y_train)\nX_test = sel.transform(X_test)\n",
        "X_train, X_test, y_train, y_test = train_test_split(X_expr, y, test_size=0.2)\nlasso = LassoCV(cv=5).fit(X_train, y_train)\npreds = lasso.predict(X_test)\n",
        "for tr_idx, te_idx in skf.split(X_expr, y):\n    sel = SelectKBest(f_classif, k=30)\n    X_tr = sel.fit_transform(X_expr[tr_idx], y[tr_idx])\n    X_te = sel.transform(X_expr[te_idx])\n    clf.fit(X_tr, y[tr_idx])\n",
        "for tr_idx, te_idx in gkf.split(X_expr, y, groups=donors):\n    pvals = [ttest_ind(X_expr[tr_idx][y[tr_idx]==1, j], X_expr[tr_idx][y[tr_idx]==0, j]).pvalue for j in range(X_expr.shape[1])]\n    top = np.argsort(pvals)[:25]\n    clf.fit(X_expr[tr_idx][:, top], y[tr_idx])\n",
        "for tr_idx, te_idx in gkf.split(adata.X, y, groups=donors):\n    ad_tr = adata[tr_idx].copy()\n    sc.tl.rank_genes_groups(ad_tr, groupby='disease')\n",
        "unique_d = adata.obs['donor_id'].unique()\ntr_d, te_d = train_test_split(unique_d, test_size=0.2)\nadata_train = adata[adata.obs['donor_id'].isin(tr_d)].copy()\nsc.tl.rank_genes_groups(adata_train, groupby='disease')\n",
        "X_train, X_test, y_train, y_test = train_test_split(counts_df, y, test_size=0.2)\ndds = DeseqDataSet(counts=X_train, metadata=meta_train)\ndds.deseq2()\n",
        "scores = cross_val_score(LogisticRegression(), X_expr, y, cv=5)\nsc.tl.rank_genes_groups(adata, groupby='disease')\nsc.pl.rank_genes_groups(adata)\n",
    ]
    for i, src in enumerate(clean_ml_o3_py):
        _eval(f"OMICS003_clean_ml_py_{i:02d}", False, "clean", "clean_python_inside_or_postsplit_deg", src, "python")

    # 10 Clean R ML scripts (post-split train-only DESeq2/limma/FindMarkers/cv.glmnet, inside CV fold, AUC comparison wilcox.test)
    clean_ml_o3_r = [
        "library(DESeq2)\nlibrary(caret)\nidx <- createDataPartition(meta$label, p = 0.8, list = FALSE)\ndds_train <- DESeqDataSetFromMatrix(counts[, idx], meta[idx, ], design = ~ label)\ndds_train <- DESeq(dds_train)\nres <- results(dds_train)\n",
        "library(limma)\nlibrary(glmnet)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\nfit <- eBayes(lmFit(expr[, idx], design[idx, ]))\ntop_genes <- rownames(topTable(fit, number = 30))\nmod <- cv.glmnet(t(expr[top_genes, idx]), y[idx])\n",
        "library(Seurat)\nlibrary(caret)\ndonors <- unique(seu$donor_id)\ntrain_donors <- sample(donors, 8)\nseu_train <- subset(seu, donor_id %in% train_donors)\nmarkers <- FindMarkers(seu_train, ident.1 = 'Case', ident.2 = 'Ctrl')\n",
        "library(DESeq2)\nlibrary(randomForest)\nfolds <- createFolds(y, k = 5)\nfor (k in seq_along(folds)) {\n  tr <- -folds[[k]]\n  dds_f <- DESeq(DESeqDataSetFromMatrix(counts[, tr], meta[tr, ], design = ~ y))\n  top_g <- rownames(head(results(dds_f), 20))\n  rf <- randomForest(t(counts[top_g, tr]), y[tr])\n}\n",
        "library(limma)\nlibrary(glmnet)\nfor (fold in 1:5) {\n  fit <- eBayes(lmFit(expr[, folds != fold], design[folds != fold, ]))\n  genes_k <- rownames(topTable(fit, number = 25))\n  m <- cv.glmnet(t(expr[genes_k, folds != fold]), y[folds != fold])\n}\n",
        "library(glmnet)\nlibrary(caret)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\ncv_fit <- cv.glmnet(X[idx, ], y[idx], alpha = 1)\npreds <- predict(cv_fit, newx = X[-idx, ])\n",
        "library(edgeR)\nlibrary(caret)\ntrain_counts <- read.csv('train_counts.csv')\ntest_counts <- read.csv('test_counts.csv')\ny_dge <- DGEList(counts = train_counts)\net <- exactTest(y_dge)\ntop_g <- rownames(topTags(et, n = 20))\n",
        "library(caret)\nfit1 <- train(X, y, method = 'rf', trControl = trainControl(method = 'cv'))\nfit2 <- train(X, y, method = 'glmnet', trControl = trainControl(method = 'cv'))\nwilcox.test(auc_model1, auc_model2)\n",
        "library(Boruta)\nlibrary(caret)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\nb <- Boruta(X[idx, ], y[idx])\n",
        "library(caret)\nfit <- train(X, y, method = 'rf', trControl = trainControl(method = 'cv'))\nres <- results(DESeq(dds_full))\n",
    ]
    for i, src in enumerate(clean_ml_o3_r):
        _eval(f"OMICS003_clean_ml_r_{i:02d}", False, "clean", "clean_r_inside_or_postsplit_deg", src, "r")

    # 6 Dead code & comments
    dead_o3 = [
        ("python", "# X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)\nX_tr, X_te = train_test_split(X, test_size=0.2)\n"),
        ("python", "if False:\n    sc.tl.rank_genes_groups(adata, groupby='disease')\nX_tr, X_te = train_test_split(adata.X, test_size=0.2)\n"),
        ("python", "if False:\n    dds = DeseqDataSet(counts=counts, metadata=meta)\nscores = cross_val_score(clf, X, y, cv=5)\n"),
        ("r", "# res <- results(DESeq(dds))\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("r", "if (FALSE) {\n  tab <- topTable(eBayes(fit))\n}\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("r", "if (FALSE) {\n  markers <- FindAllMarkers(seu)\n}\nfolds <- createFolds(y, k = 5)\n"),
    ]
    for i, (lang, src) in enumerate(dead_o3):
        _eval(f"OMICS003_clean_dead_{i:02d}", False, "clean", "dead_or_commented", src, lang)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) — ALL P0 CRITICAL ---
    # 25 Python CV-external DEG / supervised FS before split/CV (9 mild, 8 moderate, 8 severe)
    fault_o3_py = [
        ("mild", "sel = SelectKBest(f_classif, k=50)\nX_sel = sel.fit_transform(X_expr, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
        ("mild", "X_sel = SelectPercentile(mutual_info_classif, percentile=10).fit_transform(X_expr, y)\nscores = cross_val_score(clf, X_sel, y, cv=5)\n"),
        ("mild", "F, p = f_classif(X_expr, y)\ntop_genes = np.where(p < 0.01)[0]\nX_tr, X_te = train_test_split(X_expr[:, top_genes], test_size=0.2)\n"),
        ("mild", "mi = mutual_info_classif(X_expr, y)\ntop = np.argsort(mi)[-30:]\nscores = cross_validate(clf, X_expr[:, top], y, cv=5)\n"),
        ("mild", "sel = SelectFdr(f_classif, alpha=0.05)\nX_sel = sel.fit_transform(X_expr, y)\nfor tr, te in skf.split(X_sel, y):\n    pass\n"),
        ("mild", "rfe = RFE(LogisticRegression(), n_features_to_select=20)\nX_sel = rfe.fit_transform(X_expr, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
        ("mild", "sfm = SelectFromModel(RandomForestClassifier())\nX_sel = sfm.fit_transform(X_expr, y)\nscores = cross_val_score(clf, X_sel, y, cv=5)\n"),
        ("mild", "lasso = LassoCV(cv=5)\nlasso.fit(X_expr, y)\nX_sel = X_expr[:, lasso.coef_ != 0]\nscores = cross_val_score(LogisticRegression(), X_sel, y, cv=5)\n"),
        ("mild", "enet = ElasticNetCV(cv=5).fit(X_expr, y)\nX_sel = X_expr[:, enet.coef_ != 0]\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
        ("moderate", "from scipy.stats import ttest_ind\nsig = []\nfor g in df.columns:\n    if ttest_ind(df.loc[y==1, g], df.loc[y==0, g]).pvalue < 0.01:\n        sig.append(g)\nscores = cross_val_score(LogisticRegression(), df[sig], y, cv=5)\n"),
        ("moderate", "from scipy.stats import mannwhitneyu\npvals = [mannwhitneyu(X[y==1, j], X[y==0, j]).pvalue for j in range(X.shape[1])]\ntop = np.argsort(pvals)[:20]\nX_tr, X_te, y_tr, y_te = train_test_split(X[:, top], y, test_size=0.2)\n"),
        ("moderate", "from scipy.stats import ranksums\npvals = [ranksums(X[y==1, j], X[y==0, j]).pvalue for j in range(X.shape[1])]\nfor tr, te in gkf.split(X[:, pvals < 0.05], y, groups=donors):\n    pass\n"),
        ("moderate", "from scipy.stats import kruskal\nsig = [g for g in genes if kruskal(g0[g], g1[g], g2[g]).pvalue < 0.01]\nX_tr, X_te = train_test_split(df[sig], test_size=0.2)\n"),
        ("moderate", "from boruta import BorutaPy\nboruta = BorutaPy(rf)\nX_sel = boruta.fit_transform(X_expr, y)\nscores = cross_val_score(rf, X_sel, y, cv=5)\n"),
        ("moderate", "rfecv = RFECV(LogisticRegression(), cv=5)\nX_sel = rfecv.fit_transform(X_expr, y)\nX_tr, X_te, y_tr, y_te = train_test_split(X_sel, y, test_size=0.2)\n"),
        ("moderate", "from sklearn.feature_selection import SequentialFeatureSelector\nsfs = SequentialFeatureSelector(clf, n_features_to_select=15)\nX_sel = sfs.fit_transform(X_expr, y)\nscores = cross_val_score(clf, X_sel, y, cv=5)\n"),
        ("moderate", "sel = SelectKBest(chi2, k=40).fit_transform(X_counts, y)\nfor tr, te in skf.split(sel, y):\n    pass\n"),
        ("severe", "import scanpy as sc\nsc.tl.rank_genes_groups(adata, groupby='disease', method='wilcoxon')\ndegs = adata.uns['rank_genes_groups']['names']['case'][:50]\nX_tr, X_te, y_tr, y_te = train_test_split(adata[:, degs].X, y, test_size=0.2)\n"),
        ("severe", "import scanpy as sc\nsc.tl.rank_genes_groups(adata, groupby='response')\nfor tr, te in gkf.split(adata.X, y, groups=donors):\n    pass\n"),
        ("severe", "from pydeseq2.dds import DeseqDataSet\nfrom pydeseq2.ds import DeseqStats\ndds = DeseqDataSet(counts=counts_df, metadata=meta_df, design_factors='disease')\ndds.deseq2()\nstat_res = DeseqStats(dds)\nstat_res.summary()\ndegs = stat_res.results_df[stat_res.results_df['padj'] < 0.05].index\nscores = cross_val_score(clf, counts_df[degs], y, cv=5)\n"),
        ("severe", "from pydeseq2.dds import DeseqDataSet\ndds = DeseqDataSet(counts=counts_df, metadata=meta_df)\ndds.deseq2()\nX_tr, X_te, y_tr, y_te = train_test_split(counts_df[top_degs], y, test_size=0.2)\n"),
        ("severe", "import scanpy as sc\nfrom sklearn.ensemble import RandomForestClassifier\nsc.tl.rank_genes_groups(adata, groupby='status')\nX_train = adata[train_mask].X\nX_test = adata[test_mask].X\nRandomForestClassifier().fit(X_train, y_train)\n"),
        ("severe", "from scipy.stats import ttest_ind\nfor g in genes:\n    _, p = ttest_ind(cases[g], controls[g])\nfor fold in range(5):\n    clf.fit(X_sel[tr], y[tr])\n"),
        ("severe", "sel = SelectKBest(f_classif, k=15).fit_transform(X_expr, y)\nscores = cross_val_score(XGBClassifier(), sel, y, cv=10)\n"),
        ("severe", "from mrmr import mrmr_classif\ntop_g = mrmr_classif(X_df, y, K=20)\nscores = cross_val_score(clf, X_df[top_g], y, cv=5)\n"),
    ]
    for i, (inten, src) in enumerate(fault_o3_py):
        _eval(f"OMICS003_fault_py_{i:02d}", True, inten, "cv_external_deg_fs_python", src, "python")

    # 25 R CV-external DEG / supervised FS before split/CV (8 mild, 9 moderate, 8 severe)
    fault_o3_r = [
        ("mild", "library(limma)\nlibrary(caret)\nfit <- eBayes(lmFit(expr, design))\ntop_g <- rownames(topTable(fit, number = 30))\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("mild", "library(limma)\nlibrary(glmnet)\nfit <- eBayes(lmFit(expr, design))\ndegs <- rownames(subset(topTable(fit, number = Inf), adj.P.Val < 0.05))\ncv_fit <- cv.glmnet(t(expr[degs, ]), y, family = 'binomial')\n"),
        ("mild", "library(edgeR)\nlibrary(caret)\nqlf <- glmQLFTest(fit, coef = 2)\ndegs <- rownames(topTags(qlf, n = 40))\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("mild", "library(edgeR)\nlibrary(glmnet)\net <- exactTest(y_dge)\ntop_g <- rownames(topTags(et, n = 25))\ncv_fit <- cv.glmnet(t(counts[top_g, ]), y)\n"),
        ("mild", "library(edgeR)\nlibrary(caret)\nlrt <- glmLRT(fit)\ntop_g <- rownames(topTags(lrt, n = 30))\nfit_rf <- caret::train(t(counts[top_g, ]), y, method = 'rf', trControl = trainControl(method = 'cv'))\n"),
        ("mild", "library(caret)\npvals <- apply(expr, 1, function(x) t.test(x[y == 1], x[y == 0])$p.value)\ntop_g <- names(sort(pvals))[1:20]\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("mild", "library(caret)\npvals <- apply(expr, 1, function(x) wilcox.test(x[y == 1], x[y == 0])$p.value)\ntop_g <- names(which(pvals < 0.01))\nfit <- caret::train(t(expr[top_g, ]), y, method = 'rf', trControl = trainControl(method = 'cv'))\n"),
        ("mild", "library(caret)\npvals <- apply(expr, 1, function(x) kruskal.test(x ~ subtype)$p.value)\nidx <- createDataPartition(subtype, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(DESeq2)\nlibrary(caret)\ndds <- DESeqDataSetFromMatrix(counts, colData, design = ~ condition)\ndds <- DESeq(dds)\nres <- results(dds)\ndegs <- rownames(subset(res, padj < 0.05))\nidx <- createDataPartition(colData$condition, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(DESeq2)\nlibrary(glmnet)\ndds <- DESeq(dds)\nres <- results(dds)\nsig <- rownames(subset(res, padj < 0.01))\ncv_fit <- cv.glmnet(t(counts[sig, ]), y, family = 'binomial')\n"),
        ("moderate", "library(DESeq2)\nlibrary(randomForest)\ndds <- DESeq(dds)\nres <- results(dds)\ntop_g <- rownames(subset(res, padj < 0.05))\nfor (k in 1:5) {\n  rf <- randomForest(t(counts[top_g, folds != k]), y[folds != k])\n}\n"),
        ("moderate", "library(Seurat)\nlibrary(caret)\nmarkers <- FindMarkers(seu, ident.1 = 'Case', ident.2 = 'Ctrl')\ntop_g <- rownames(markers)[1:50]\nidx <- createDataPartition(seu$disease, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(Seurat)\nlibrary(glmnet)\nmarkers <- FindAllMarkers(seu)\ntop_g <- unique(markers$gene)\ncv_fit <- cv.glmnet(t(GetAssayData(seu)[top_g, ]), seu$label)\n"),
        ("moderate", "library(glmnet)\nlibrary(caret)\nlasso_full <- cv.glmnet(X_expr, y, alpha = 1, family = 'binomial')\nsel_genes <- rownames(coef(lasso_full))[which(coef(lasso_full) != 0)]\nfit <- caret::train(X_expr[, sel_genes], y, method = 'rf', trControl = trainControl(method = 'cv'))\n"),
        ("moderate", "library(glmnet)\nlibrary(rsample)\nlasso_full <- cv.glmnet(X_expr, y, alpha = 1)\nsel <- which(as.numeric(coef(lasso_full)) != 0)\nsp <- initial_split(df[, sel], prop = 0.8)\n"),
        ("moderate", "library(Boruta)\nlibrary(caret)\nb_out <- Boruta(X_expr, y)\nsel <- getSelectedAttributes(b_out)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("moderate", "library(caret)\nrfe_res <- caret::rfe(X_expr, y, sizes = c(10, 20), rfeControl = rfeControl())\nsel <- predictors(rfe_res)\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("severe", "library(WGCNA)\nlibrary(caret)\nnet <- blockwiseModules(datExpr, power = 6)\nmoduleTraitCor <- cor(net$MEs, y)\nhub_genes <- colnames(datExpr)[net$colors == 'turquoise']\nidx <- createDataPartition(y, p = 0.8, list = FALSE)\n"),
        ("severe", "library(WGCNA)\nlibrary(glmnet)\ngeneTraitSignificance <- cor(datExpr, y)\nhub <- names(which(abs(geneTraitSignificance) > 0.5))\ncv_fit <- cv.glmnet(datExpr[, hub], y, family = 'binomial')\n"),
        ("severe", "library(WGCNA)\nlibrary(randomForest)\nmodP <- corPvalueStudent(cor(MEs, y), nrow(datExpr))\nfor (fold in 1:5) {\n  rf <- randomForest(datExpr[folds != fold, hub_genes], y[folds != fold])\n}\n"),
        ("severe", "library(DESeq2)\nlibrary(rsample)\ndds <- DESeq(dds)\nres <- results(dds)\nsp <- initial_split(df_degs, prop = 0.8)\n"),
        ("severe", "library(limma)\nlibrary(randomForest)\nfit <- eBayes(lmFit(expr, design))\ndegs <- rownames(topTable(fit, n = 25))\nfor (k in 1:5) {\n  rf <- randomForest(t(expr[degs, folds != k]), y[folds != k])\n}\n"),
        ("severe", "library(glmnet)\nlibrary(randomForest)\nlasso <- cv.glmnet(X_expr, y, alpha = 1)\nfor (k in 1:5) {\n  rf <- randomForest(X_expr[folds != k, sel_g], y[folds != k])\n}\n"),
        ("severe", "library(Seurat)\nlibrary(randomForest)\nmarkers <- FindAllMarkers(seu)\ntrain_idx <- sample(1:ncol(seu), 500)\nrf <- randomForest(t(GetAssayData(seu)[markers$gene, train_idx]), y[train_idx])\n"),
        ("severe", "library(Boruta)\nlibrary(glmnet)\nb <- Boruta(X_expr, y)\nsel <- getSelectedAttributes(b)\nfit <- cv.glmnet(X_expr[, sel], y)\n"),
    ]
    for i, (inten, src) in enumerate(fault_o3_r):
        _eval(f"OMICS003_fault_r_{i:02d}", True, inten, "cv_external_deg_fs_r", src, "r")

    return records


# =============================================================================
# RULE 4: OMICS-004 (Biological Sequence Homology Split Leakage + Test-Gated Eval)
# =============================================================================
def run_omics004_benchmark(rng: np.random.Generator, profile: ProfileSpec) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        om_alerts = [a for a in alerts if a.rule_id == "OMICS-004"]
        records.append(
            {
                "module": "OMICS-004",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(om_alerts) > 0,
                "n_alerts": len(om_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in om_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 10 Clean disjoint sequence tables (AA, peptide, CDR3, DNA, cluster_id, plus numeric `seq` index guard!)
    seq_cols = ["aa_seq", "protein_seq", "peptide", "cdr3", "dna_seq", "cdhit_cluster", "sequence"]
    for i in range(10):
        scol = seq_cols[i % len(seq_cols)]
        if i == 9:
            # Numeric `seq` column (1, 2, 3...) is NOT a biological sequence -> 0 FP!
            t_tr = TableData("train", ["seq", "val"], [[r, float(rng.normal())] for r in range(1, 40)])
            t_te = TableData("test", ["seq", "val"], [[r, float(rng.normal())] for r in range(1, 20)])
        elif scol == "cdhit_cluster":
            t_tr = TableData("train", [scol, "label"], [[f"CLUST_TR_{r}", int(r % 2)] for r in range(40)])
            t_te = TableData("test", [scol, "label"], [[f"CLUST_TE_{r}", int(r % 2)] for r in range(20)])
        elif scol == "dna_seq":
            s_tr = _rand_dna_seqs(rng, 40, prefix="AAA")
            s_te = _rand_dna_seqs(rng, 20, prefix="TTT")
            t_tr = TableData("train", [scol, "label"], [[s, int(rng.integers(0, 2))] for s in s_tr])
            t_te = TableData("test", [scol, "label"], [[s, int(rng.integers(0, 2))] for s in s_te])
        else:
            s_tr = _rand_aa_seqs(rng, 40, prefix="MKK")
            s_te = _rand_aa_seqs(rng, 20, prefix="WYY")
            t_tr = TableData("train", [scol, "label"], [[s, int(rng.integers(0, 2))] for s in s_tr])
            t_te = TableData("test", [scol, "label"], [[s, int(rng.integers(0, 2))] for s in s_te])
        t0 = time.perf_counter()
        alerts = audit_sequence_split_tables(t_tr, t_te)
        _rec(f"OMICS004_clean_seqtab_{i:02d}", False, "clean", f"disjoint_seq_{scol}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean disjoint FASTA train/test split files
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in range(6):
            d = root / f"clean_fa_{i}"
            d.mkdir()
            tr_fa = d / "proteins_train.fasta"
            te_fa = d / "proteins_test.fasta"
            s_tr = _rand_aa_seqs(rng, 30, prefix="MAAA")
            s_te = _rand_aa_seqs(rng, 15, prefix="MGGG")
            tr_fa.write_text("\n".join(f">tr_{j}\n{s}" for j, s in enumerate(s_tr)) + "\n", encoding="utf-8")
            te_fa.write_text("\n".join(f">te_{j}\n{s}" for j, s in enumerate(s_te)) + "\n", encoding="utf-8")
            t0 = time.perf_counter()
            alerts = check_omics004_tabular([], all_files=[tr_fa, te_fa])
            _rec(f"OMICS004_clean_fasta_{i:02d}", False, "clean", "disjoint_fasta_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Clean Python homology-clustered sequence scripts & non-bio sequence guard
    clean_seq_py = [
        ("cdhit_cluster_gkf", "from Bio import SeqIO\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=df['cdhit_cluster']):\n    pass\n"),
        ("mmseqs2_split", "import esm\nfrom sklearn.model_selection import train_test_split\n# Clustered at 30% sequence identity via MMseqs2\nclusters = df['mmseqs_cluster'].unique()\ntr_c, te_c = train_test_split(clusters, test_size=0.2)\n"),
        ("blast_homology_split", "from Bio import SeqIO\ndef homology_split(seqs):\n    run_blastp(seqs)\n    return train_seqs, test_seqs\n"),
        ("diamond_group_shuffle", "import esm\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=1, test_size=0.2)\ntr, te = next(gss.split(X, y, groups=diamond_clusters))\n"),
        ("graphpart_peptides", "import pandas as pd\n# Split peptides with GraphPart at 30% identity\ndf = pd.read_csv('peptides_graphpart.csv')\ntrain_df = df[df['split'] == 'train']\ntest_df = df[df['split'] == 'test']\n"),
        ("uniref50_presplit", "import esm\ntrain_seqs = load_fasta('uniref50_train.fasta')\ntest_seqs = load_fasta('uniref50_test.fasta')\n"),
        ("pfam_family_cv", "import biotite\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nscores = cross_val_score(clf, X_emb, y, cv=GroupKFold(5), groups=pfam_family)\n"),
        ("cath_superfamily_logo", "import esm\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(X_prot, y, groups=cath_superfamily):\n    pass\n"),
        ("pure_fasta_esm_embed", "from Bio import SeqIO\nimport esm\nmodel, alphabet = esm.pretrained.esm2_t33_650M_UR50D()\nrecs = list(SeqIO.parse('proteins.fasta', 'fasta'))\n"),
        ("generic_nlp_sequence", "from sklearn.model_selection import train_test_split\nsequence_texts = df['sequence']\nX_tr, X_te = train_test_split(sequence_texts, test_size=0.2)\n"),
        ("dead_code_seq_split", "from Bio import SeqIO\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_tr, X_te = train_test_split(protein_seq, test_size=0.2)\n"),
        ("unique_cluster_tts", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\nunique_clusters = df['cluster_id'].unique()\ntr_c, te_c = train_test_split(unique_clusters, test_size=0.2)\n"),
    ]
    for i, (st, src) in enumerate(clean_seq_py):
        doc = CodeDocument(f"clean_o4_py_{i:02d}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_omics004_code(doc)
        _rec(f"OMICS004_clean_seqpy_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean R homology-grouped sequence scripts & pure FASTA parsing
    clean_seq_r = [
        ("r_biostrings_parse", "library(Biostrings)\nseqs <- readAAStringSet('proteins.fasta')\nwidths <- width(seqs)\n"),
        ("r_biostrings_group_kf", "library(Biostrings)\nlibrary(caret)\nseqs <- readAAStringSet('peptides.fasta')\nfolds <- groupKFold(df$cdhit_cluster, k = 5)\n"),
        ("r_mmseqs_group_split", "library(seqinr)\nlibrary(rsample)\nsp <- group_initial_split(seq_df, group = mmseqs_cluster, prop = 0.8)\n"),
        ("r_immunarch_presplit", "library(immunarch)\ntrain_cdr3 <- read.csv('cdr3_train_clustered.csv')\ntest_cdr3 <- read.csv('cdr3_test_clustered.csv')\n"),
        ("r_dead_seq_split", "library(Biostrings)\nlibrary(caret)\nif (FALSE) {\n  idx <- createDataPartition(df$label, p = 0.8, list = FALSE)\n}\n"),
        ("r_clean_val_watchlist", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 100, watchlist = list(val = dval), early_stopping_rounds = 15)\npreds <- predict(bst, dtest)\n"),
    ]
    for i, (st, src) in enumerate(clean_seq_r):
        doc = CodeDocument(f"clean_o4_r_{i:02d}.R", "r", src)
        t0 = time.perf_counter()
        alerts = check_omics004_code(doc)
        _rec(f"OMICS004_clean_seqr_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Clean validation-gated DL/GBDT training loops (including logging test_auc under val_auc gate!)
    clean_eval_codes = [
        ("python", "best_val_auc = 0.0\nfor epoch in range(50):\n    train_epoch(model, train_loader)\n    val_auc = eval_fn(model, val_loader)\n    if val_auc > best_val_auc:\n        best_val_auc = val_auc\n        torch.save(model.state_dict(), 'best.pt')\nfinal_test_auc = eval_fn(model, test_loader)\n"),
        ("python", "best_val_auc = 0.0\nfor epoch in range(50):\n    val_auc = eval_fn(model, val_loader)\n    test_auc = eval_fn(model, test_loader)\n    history.append(test_auc)\n    if val_auc > best_val_auc:\n        best_val_auc = val_auc\n        reported_test = test_auc\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("python", "model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20)\npreds = model.predict_proba(X_test)\n"),
        ("python", "keras_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30)\nscore = keras_model.evaluate(X_test, y_test)\n"),
        ("python", "lgb.train(params, dtrain, valid_sets=[dval])\npreds = bst.predict(X_test)\n"),
        ("python", "for epoch in range(30):\n    val_loss = eval_fn(model, val_loader)\n    scheduler.step(val_loss)\n    early_stopping(val_loss, model)\n"),
        ("python", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return eval_fn(train_model(X_train, y_train, lr), val_loader)\n"),
        ("python", "if False:\n    model.fit(X_train, y_train, eval_set=[(X_test, y_test)])\n"),
        ("r", "best_val_auc <- 0\nfor (epoch in 1:50) {\n  if (val_auc > best_val_auc) {\n    best_val_auc <- val_auc\n    saveRDS(model, 'best.rds')\n  }\n}\n"),
        ("r", "if (FALSE) {\n  bst <- xgb.train(params, dtrain, watchlist = list(test = dtest), early_stopping_rounds = 10)\n}\n"),
    ]
    for i, (lang, src) in enumerate(clean_eval_codes):
        ext = "py" if lang == "python" else "R"
        doc = CodeDocument(f"clean_o4_eval_{i:02d}.{ext}", lang, src)
        t0 = time.perf_counter()
        alerts = check_omics004_code(doc)
        _rec(f"OMICS004_clean_eval_{i:02d}", False, "clean", "clean_val_gated_eval", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean v0.3.1 GWAS/EWAS/DEG extreme p-values (p=1e-50) & signed log2FC/NES/delta_beta exemptions!
    gwas_clean_tables = [
        TableData("GWAS_summary", ["rsid", "chr", "beta", "p_value"], [["rs1001", 1, 0.45, 1e-50], ["rs1002", 2, -0.32, 2.5e-85]]),
        TableData("EWAS_cpg", ["cpg", "delta_beta", "p_value", "fdr"], [["cg0001", -0.28, 3.1e-35, 1e-30], ["cg0002", 0.19, 1e-18, 1e-14]]),
        TableData("DESeq2_DEGs", ["gene_symbol", "log2FoldChange", "pvalue", "padj"], [["TP53", -4.2, 1e-45, 1e-41], ["BRCA1", 3.1, 1e-22, 1e-19]]),
        TableData("GSEA_Hallmark", ["Gene Set", "N", "ES", "NES", "p-value", "FDR"], [["HALLMARK_EMT", 195, -0.78, -2.45, 0.0, 0.0]]),
        TableData("eQTL_cis", ["snp", "gene_id", "beta", "p_value"], [["rs777", "ENSG000001", -0.61, 1e-62], ["rs888", "ENSG000002", 0.54, 4e-38]]),
        TableData("Volcano_abs_lfc", ["gene", "log2fc", "abs_log2fc", "padj"], [["MYC", -2.8, 2.8, 1e-30], ["EGFR", 3.5, 3.5, 1e-48]]),
    ]
    for i, tbl in enumerate(gwas_clean_tables):
        t0 = time.perf_counter()
        s_alerts, _ = audit_table_stats(
            tbl,
            suppress_rules=profile.suppress_rules,
            signed_unbounded_columns=profile.signed_unbounded_columns,
        )
        # Verify ZERO false alarms from statcheck under omics_bio profile!
        _rec(f"OMICS004_clean_gwas_{i:02d}", False, "clean", "gwas_ewas_deg_p_suppression", s_alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 12 Tabular exact/canonical biological sequence duplicates (4 mild, 4 moderate, 4 severe)
    seq_fault_specs = [("mild", 1)] * 4 + [("moderate", 4)] * 4 + [("severe", 10)] * 4
    for i, (inten, k_ov) in enumerate(seq_fault_specs):
        scol = seq_cols[i % 6]
        if i % 3 == 0:
            # Single-table `split` column with gap/case perturbation
            s_tr = _rand_aa_seqs(rng, 35, prefix="MKK")
            s_te = _rand_aa_seqs(rng, 18, prefix="WYY")
            for j in range(k_ov):
                s_te[j] = s_tr[j].lower()[:6] + "-" + s_tr[j].lower()[6:] + "*"
            rows = [[s, "train", 1] for s in s_tr] + [[s, "test", 0] for s in s_te]
            tbl = TableData("seq_split", ["aa_seq", "split", "label"], rows)
            t0 = time.perf_counter()
            alerts = check_omics004_tabular([tbl])
        elif i % 3 == 1:
            # Single-table CV `fold` column with shared CDR3/peptide across folds
            rows = []
            shared = _rand_aa_seqs(rng, k_ov, min_len=10, max_len=16, prefix="CASS")
            for s in shared:
                rows.append([s, 0, 1])
                rows.append([s.lower(), 2, 1])
            for fold in range(5):
                for s in _rand_aa_seqs(rng, 6, min_len=10, max_len=16, prefix=f"C{chr(65 + fold)}"):
                    rows.append([s, fold, 0])
            tbl = TableData("cdr3_cv", ["cdr3", "fold", "label"], rows)
            t0 = time.perf_counter()
            alerts = check_omics004_tabular([tbl])
        else:
            # Paired train/test tables (DNA / protein / cluster_id)
            if scol == "cdhit_cluster":
                tr_vals = [f"CL_{r}" for r in range(35)]
                te_vals = [f"CL_TE_{r}" for r in range(18)]
                for j in range(k_ov):
                    te_vals[j] = tr_vals[j]
            elif scol == "dna_seq":
                tr_vals = _rand_dna_seqs(rng, 35, prefix="AAA")
                te_vals = _rand_dna_seqs(rng, 18, prefix="TTT")
                for j in range(k_ov):
                    te_vals[j] = tr_vals[j].lower()
            else:
                tr_vals = _rand_aa_seqs(rng, 35, prefix="MKK")
                te_vals = _rand_aa_seqs(rng, 18, prefix="WYY")
                for j in range(k_ov):
                    te_vals[j] = " " + tr_vals[j] + " "
            t0 = time.perf_counter()
            alerts = audit_sequence_split_tables(
                TableData("train_seq", [scol, "label"], [[v, 1] for v in tr_vals]),
                TableData("test_seq", [scol, "label"], [[v, 0] for v in te_vals]),
            )
        _rec(f"OMICS004_fault_seqtab_{i:02d}", True, inten, f"seq_duplicate_{scol}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 FASTA train/test duplicate splits (2 mild, 2 moderate, 2 severe)
    fa_specs = [("mild", 1), ("mild", 2), ("moderate", 4), ("moderate", 6), ("severe", 10), ("severe", 12)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i, (inten, k_ov) in enumerate(fa_specs):
            d = root / f"fault_fa_{i}"
            d.mkdir()
            tr_fa = d / "train_seqs.fasta"
            te_fa = d / "test_seqs.fasta"
            s_tr = _rand_aa_seqs(rng, 30, prefix="MAAA")
            s_te = _rand_aa_seqs(rng, 15, prefix="MGGG")
            for j in range(k_ov):
                s_te[j] = s_tr[j]
            tr_fa.write_text("\n".join(f">tr_{j}\n{s}" for j, s in enumerate(s_tr)) + "\n", encoding="utf-8")
            te_fa.write_text("\n".join(f">te_{j}\n{s}" for j, s in enumerate(s_te)) + "\n", encoding="utf-8")
            t0 = time.perf_counter()
            alerts = check_omics004_tabular([], all_files=[tr_fa, te_fa])
            _rec(f"OMICS004_fault_fasta_{i:02d}", True, inten, "fasta_duplicate_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 14 Python & R random splits on biological sequences without homology clustering (5 mild, 5 moderate, 4 severe)
    fault_seq_code = [
        ("mild", "python", "from Bio import SeqIO\nfrom sklearn.model_selection import train_test_split\nrecs = list(SeqIO.parse('enzymes.fasta', 'fasta'))\ntr, te = train_test_split(recs, test_size=0.2)\n"),
        ("mild", "python", "import esm\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(clf, esm_embs, y_activity, cv=5)\n"),
        ("mild", "python", "import biotite.sequence as seq\nfrom sklearn.model_selection import KFold\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(X_prot):\n    pass\n"),
        ("mild", "r", "library(Biostrings)\nlibrary(caret)\nseqs <- readAAStringSet('amp.fasta')\nidx <- createDataPartition(labels, p = 0.8, list = FALSE)\n"),
        ("mild", "r", "library(seqinr)\nlibrary(rsample)\nseqs <- read.fasta('proteins.fa')\nsp <- initial_split(df, prop = 0.8)\n"),
        ("moderate", "python", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('peptides.csv')\nseqs = df['aa_seq']\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)\n"),
        ("moderate", "python", "import pandas as pd\nfrom sklearn.model_selection import StratifiedKFold\ncdr3 = df['cdr3_aa']\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X_tcr, y):\n    pass\n"),
        ("moderate", "python", "from Bio.Seq import Seq\nfrom sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(dna_seq_matrix):\n    pass\n"),
        ("moderate", "python", "import esm\nfrom torch.utils.data import random_split\ntrain_ds, test_ds = random_split(protein_dataset, [8000, 2000])\n"),
        ("moderate", "r", "library(Biostrings)\nlibrary(randomForest)\nseqs <- readDNAStringSet('promoters.fasta')\ntrain_idx <- sample(1:nrow(feat_df), 0.8 * nrow(feat_df))\nrf <- randomForest(feat_df[train_idx, ], y[train_idx])\npred <- predict(rf, feat_df[-train_idx, ])\n"),
        ("severe", "python", "import pandas as pd\nfrom sklearn.model_selection import RepeatedStratifiedKFold\nepitope = df['epitope']\nrskf = RepeatedStratifiedKFold(n_splits=10, n_repeats=3)\nfor tr, te in rskf.split(X_ep, y):\n    pass\n"),
        ("severe", "python", "import esm\nfrom sklearn.model_selection import train_test_split\n# Fine-tuning ESM2 on UniProt proteins\nX_tr, X_te, y_tr, y_te = train_test_split(protein_seq, labels, test_size=0.2)\n"),
        ("severe", "python", "from Bio import SeqIO\nfrom sklearn.model_selection import KFold\nseqs = list(SeqIO.parse('antibodies.faa', 'fasta'))\nkf = KFold(n_splits=10)\nfor tr, te in kf.split(seqs):\n    pass\n"),
        ("severe", "r", "library(immunarch)\nlibrary(caret)\nfolds <- createFolds(tcr_df$label, k = 5)\nfit <- train(X_cdr3, tcr_df$label, method = 'rf')\n"),
    ]
    for i, (inten, lang, src) in enumerate(fault_seq_code):
        ext = "py" if lang == "python" else "R"
        doc = CodeDocument(f"fault_o4_seq_{i:02d}.{ext}", lang, src)
        t0 = time.perf_counter()
        alerts = check_omics004_code(doc)
        _rec(f"OMICS004_fault_seqcode_{i:02d}", True, inten, f"random_seq_split_{lang}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 18 Python & R omics test-gated early stopping / val=test / checkpoint gating (6 mild, 6 moderate, 6 severe)
    fault_eval_code = [
        ("mild", "python", "model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n"),
        ("mild", "python", "keras_model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50)\n"),
        ("mild", "python", "lgb.train(params, dtrain, valid_sets=[dtest])\n"),
        ("mild", "python", "trainer.fit(sc_model, train_loader, val_dataloaders=test_loader)\n"),
        ("mild", "python", "early_stopping(test_loss, model)\n"),
        ("mild", "python", "scheduler.step(test_loss)\n"),
        ("moderate", "python", "val_loader = test_loader\n"),
        ("moderate", "python", "X_val, y_val = X_test, y_test\n"),
        ("moderate", "python", "val_adata = test_adata\n"),
        ("moderate", "python", "best_test_auc = 0.0\nfor epoch in range(100):\n    test_auc = eval_model(model, test_loader)\n    if test_auc > best_test_auc:\n        best_test_auc = test_auc\n        torch.save(model.state_dict(), 'best_omics.pt')\n"),
        ("moderate", "python", "best_test_f1 = 0.0\nfor epoch in range(80):\n    test_f1 = f1_score(y_test, model.predict(X_test))\n    if test_f1 > best_test_f1:\n        best_test_f1 = test_f1\n        best_weights = copy.deepcopy(model.state_dict())\n"),
        ("moderate", "python", "best_test_acc = 0.0\nfor ep in range(50):\n    acc = accuracy_score(y_test, model.predict(X_test))\n    if acc > best_test_acc:\n        best_test_acc = acc\n        torch.save(model.state_dict(), 'ckpt.pt')\n"),
        ("severe", "python", "best_loss = 1e9\nfor epoch in range(60):\n    for xb, yb in test_loader:\n        loss = crit(model(xb), yb)\n    if loss < best_loss:\n        best_loss = loss\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("severe", "python", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return roc_auc_score(y_test, train_esm(X_train, y_train, lr).predict(X_test))\n"),
        ("severe", "r", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 200, watchlist = list(test = dtest), early_stopping_rounds = 20)\n"),
        ("severe", "r", "library(keras)\nhist <- fit(model, X_train, y_train, epochs = 50, validation_data = list(X_test, y_test))\n"),
        ("severe", "r", "X_val <- X_test\ny_val <- y_test\n"),
        ("severe", "r", "best_test_auc <- 0\nfor (epoch in 1:50) {\n  if (test_auc > best_test_auc) {\n    best_test_auc <- test_auc\n    saveRDS(model, 'best_omics.rds')\n  }\n}\n"),
    ]
    for i, (inten, lang, src) in enumerate(fault_eval_code):
        ext = "py" if lang == "python" else "R"
        doc = CodeDocument(f"fault_o4_eval_{i:02d}.{ext}", lang, src)
        t0 = time.perf_counter()
        alerts = check_omics004_code(doc)
        _rec(f"OMICS004_fault_eval_{i:02d}", True, inten, f"test_gated_eval_{lang}", alerts, (time.perf_counter() - t0) * 1000.0)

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
    profile = load_profile_by_name("omics_bio")
    t_all = time.perf_counter()

    o1 = run_omics001_benchmark(rng)
    o2 = run_omics002_benchmark(rng)
    o3 = run_omics003_benchmark(rng)
    o4 = run_omics004_benchmark(rng, profile)

    all_recs = o1 + o2 + o3 + o4
    summaries = [
        _summarize("OMICS-001", o1),
        _summarize("OMICS-002", o2),
        _summarize("OMICS-003", o3),
        _summarize("OMICS-004", o4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "omics_benchmark_results.json"
    csv_path = out_dir / "omics_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_omics_bio_400_v1",
        "domain": "omics_bio",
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

    print(f"SciAudit [omics_bio] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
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
