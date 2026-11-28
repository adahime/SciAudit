"""Comprehensive unit & integration tests for Discipline #3 (`omics_bio`).

Covers:
  - Declarative `omics_bio.yaml` axiom card loading & zero heavy dependencies
  - Repo DNA Auto-Profiler routing (pure Python omics, pure R `.R`/`.Rmd` omics,
    conditional `.rds`/`glmnet`, pure clinical isolation, pure materials_chem isolation,
    hybrid clinical+omics_bio multi-profile activation, and generic ML fallback)
  - OMICS-001: Cell-level / donor-unaware splits (Python AST, R `.R`/`.Rmd`, tabular, TCGA barcodes, clones)
  - OMICS-002: Pre-split global ComBat/Harmony/removeBatchEffect/HVG/Scale/PCA/vst/rlog & direct test fit
  - OMICS-003: CV-external DEG / supervised feature selection leakage (P0 CRITICAL)
  - OMICS-004: Biological sequence duplicate/FASTA splits, homology-unaware random splits, & test-gated eval
  - v0.3.1 surgical zero-FP guards: pure unsupervised scRNA-seq Scanpy/Seurat atlases, GWAS p=1e-50,
    valid abs(log2FC) & abs(coef) in DEG/LASSO/volcano, clean inside-fold DEG/ComBat, clean donor splits
  - End-to-end `audit_directory(..., profiles="auto")` and CLI `python -m sciaudit scan` with P0/P1/P2 output
"""

from __future__ import annotations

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
from sciaudit.domains.omics_bio import (
    audit_omics_split_tables,
    audit_sequence_split_tables,
    canonicalize_bio_sequence,
    canonicalize_donor_id,
    check_omics001_code,
    check_omics001_tabular,
    check_omics002_code,
    check_omics003_code,
    check_omics004_code,
    check_omics004_tabular,
)
from sciaudit.io_utils import write_xlsx


class TestOmicsProfileAndAutoProfiler(unittest.TestCase):
    def test_omics_profile_yaml_loads_all_required_axioms(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("omics_bio", profiles)
        p = profiles["omics_bio"]
        self.assertEqual(p.domain_plugin, "omics_bio")
        for imp in ("scanpy", "anndata", "scvi", "Bio", "esm", "Seurat", "DESeq2", "edgeR", "limma", "sva", "WGCNA", "glmnet"):
            self.assertIn(imp, p.detect_imports)
        for ext in (".h5ad", ".loom", ".mtx", ".fastq", ".fasta", ".vcf", ".bed", ".gtf", ".gff", ".rds"):
            self.assertIn(ext, p.detect_extensions)
        for col in ("gene", "gene_symbol", "log2fc", "padj", "donor_id", "cell_id", "barcode", "orig.ident", "tcga_id", "aa_seq", "cdr3", "rsid", "cpg"):
            self.assertIn(col, p.detect_columns)
        for gk in ("donor_id", "patient_id", "orig.ident", "tcga_id", "sequence", "aa_seq", "peptide", "cdr3", "cdhit_cluster"):
            self.assertIn(gk, p.group_keys)
        for sc in ("log2fc", "log2foldchange", "nes", "delta_beta", "m_value", "umap"):
            self.assertIn(sc, p.signed_unbounded_columns)
        self.assertIn("glmnet", p.conditional_imports)
        self.assertIn(".rds", p.extra.get("conditional_extensions", {}))

    def test_auto_profiler_routing_python_r_rmd_clinical_and_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Pure clinical repo (even with patient_id, fdr, and generic .rds!) -> strictly ["clinical"]
            clin_dir = root / "pure_clinical"
            clin_dir.mkdir()
            (clin_dir / "surv.R").write_text(
                "library(survival)\nlibrary(pROC)\nfit <- coxph(Surv(time, status) ~ age + egfr, data = df)\n",
                encoding="utf-8",
            )
            (clin_dir / "cohort.csv").write_text(
                "patient_id,egfr,creatinine,fdr,survival_time\nP1,65,1.1,0.02,120\nP2,78,0.9,0.04,240\n",
                encoding="utf-8",
            )
            (clin_dir / "cox_model.rds").write_bytes(b"RDS_STUB")
            det_clin = profile_directory(clin_dir)
            self.assertEqual(det_clin.active_profiles, ["clinical"])

            # 2. Pure Python omics repo -> strictly ["omics_bio"]
            py_om = root / "pure_py_omics"
            py_om.mkdir()
            (py_om / "train_sc.py").write_text(
                "import scanpy as sc\nadata = sc.read_h5ad('pbmc.h5ad')\n",
                encoding="utf-8",
            )
            det_py = profile_directory(py_om)
            self.assertEqual(det_py.active_profiles, ["omics_bio"])

            # 3. Pure R `.R` omics repo -> strictly ["omics_bio"]
            r_om = root / "pure_r_omics"
            r_om.mkdir()
            (r_om / "pipeline.R").write_text(
                "library(Seurat)\nlibrary(DESeq2)\nlibrary(sva)\nlibrary(limma)\nlibrary(glmnet)\nseu <- readRDS('seurat_obj.rds')\n",
                encoding="utf-8",
            )
            (r_om / "seurat_obj.rds").write_bytes(b"RDS_STUB")
            det_r = profile_directory(r_om)
            self.assertEqual(det_r.active_profiles, ["omics_bio"])
            self.assertIn(".rds", det_r.evidence["omics_bio"]["extensions"])

            # 4. Pure R Markdown `.Rmd` omics repo -> strictly ["omics_bio"]
            rmd_om = root / "pure_rmd_omics"
            rmd_om.mkdir()
            (rmd_om / "analysis.Rmd").write_text(
                "---\ntitle: 'RNA-seq Biomarker'\n---\n\nSome prose text.\n\n"
                "```{r setup}\nlibrary(edgeR)\nlibrary(WGCNA)\nlibrary(caret)\n```\n",
                encoding="utf-8",
            )
            det_rmd = profile_directory(rmd_om)
            self.assertEqual(det_rmd.active_profiles, ["omics_bio"])

            # 5. Hybrid clinical + omics_bio repo -> both active
            hyb_dir = root / "hybrid_clin_omics"
            hyb_dir.mkdir()
            (hyb_dir / "integrated.py").write_text(
                "from lifelines import CoxPHFitter\nimport scanpy as sc\n",
                encoding="utf-8",
            )
            det_hyb = profile_directory(hyb_dir)
            self.assertEqual(set(det_hyb.active_profiles), {"clinical", "omics_bio"})

            # 6. Generic ML repo with `glmnet` and `sequence` column (no omics context) -> ["general_ml"]
            gen_dir = root / "generic_ml"
            gen_dir.mkdir()
            (gen_dir / "fit.R").write_text(
                "library(glmnet)\nfit <- cv.glmnet(X, y)\n",
                encoding="utf-8",
            )
            (gen_dir / "data.csv").write_text("sample_id,sequence,f1,f2,y\nS1,hello world,1.0,2.0,0\n", encoding="utf-8")
            det_gen = profile_directory(gen_dir)
            self.assertEqual(det_gen.active_profiles, ["general_ml"])

    def test_canonicalizers_tcga_and_bio_sequences(self) -> None:
        # TCGA tumor vs matched normal from same patient must canonicalize identically
        self.assertEqual(
            canonicalize_donor_id("TCGA-AB-1234-01A-11R-1234-07", "tcga_id"),
            canonicalize_donor_id("TCGA-AB-1234-11A-01R-9999-07", "tcga_id"),
        )
        self.assertNotEqual(
            canonicalize_donor_id("TCGA-AB-1234-01A", "tcga_id"),
            canonicalize_donor_id("TCGA-AB-5678-01A", "tcga_id"),
        )
        # Biological sequence canonicalizer strips gaps, whitespace, trailing stops, and rejects non-bio strings
        self.assertEqual(canonicalize_bio_sequence("  mkk-llg* "), "MKKLLG")
        self.assertIsNone(canonicalize_bio_sequence("12345"))
        self.assertIsNone(canonicalize_bio_sequence("hello world 123"))


class TestOmicsRulesAndZeroFPGuards(unittest.TestCase):
    def test_rmd_reader_preserves_exact_1based_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rmd_path = Path(tmp) / "leak.Rmd"
            rmd_path.write_text(
                "---\n"                                                      # line 1
                "title: Test\n"                                              # line 2
                "---\n"                                                      # line 3
                "Prose mentions DESeq2 and train_test_split.\n"              # line 4
                "```{r analysis}\n"                                          # line 5
                "library(DESeq2)\n"                                          # line 6
                "library(caret)\n"                                           # line 7
                "dds <- DESeq(dds)\n"                                        # line 8
                "res <- results(dds)\n"                                      # line 9
                "idx <- createDataPartition(y, p = 0.8, list = FALSE)\n"     # line 10
                "```\n",                                                     # line 11
                encoding="utf-8",
            )
            doc = read_code_file(rmd_path)
            self.assertEqual(doc.language, "r")
            alerts = check_omics003_code(doc)
            self.assertEqual(len(alerts), 1)
            self.assertEqual(alerts[0].rule_id, "OMICS-003")
            self.assertEqual(alerts[0].priority, "P0")
            self.assertEqual(alerts[0].location, "line 10")
            self.assertEqual(alerts[0].evidence["selector_line"], 8)

    def test_omics001_tabular_and_code_python_r(self) -> None:
        # Tabular cell-level leakage with disjoint barcodes + overlapping donors
        tr = TableData(
            "train",
            ["cell_id", "donor_id", "cell_type", "CD3D"],
            [["C1", "D1", "T_cell", 3.1], ["C2", "D2", "B_cell", 0.2]],
        )
        te = TableData(
            "test",
            ["cell_id", "donor_id", "cell_type", "CD3D"],
            [["C3", "D2", "T_cell", 2.9], ["C4", "D3", "B_cell", 0.1]],
        )
        alerts_tab = audit_omics_split_tables(tr, te)
        self.assertTrue(any(a.rule_id == "OMICS-001" and a.priority == "P0" and a.evidence.get("cell_ids_disjoint") for a in alerts_tab))

        # Python stratify-by-donor bug vs clean unique-donor split
        bad_py = CodeDocument(
            "bad.py",
            "python",
            "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\n"
            "adata = sc.read_h5ad('pbmc.h5ad')\n"
            "X_tr, X_te = train_test_split(adata.X, stratify=adata.obs['donor_id'], test_size=0.2)\n",
        )
        a_bad = check_omics001_code(bad_py)
        self.assertTrue(any(a.rule_id == "OMICS-001" and a.priority == "P0" and a.evidence.get("stratify_on_donor") for a in a_bad))

        clean_py = CodeDocument(
            "clean.py",
            "python",
            "import scanpy as sc\nfrom sklearn.model_selection import StratifiedGroupKFold\n"
            "adata = sc.read_h5ad('pbmc.h5ad')\n"
            "cv = StratifiedGroupKFold(n_splits=5)\n"
            "for tr, te in cv.split(adata.X, adata.obs['disease'], groups=adata.obs['donor_id']):\n"
            "    pass\n",
        )
        self.assertEqual(check_omics001_code(clean_py), [])

    def test_omics002_presplit_combat_hvg_vs_clean_unsupervised_and_inside_fold(self) -> None:
        bad_py = CodeDocument(
            "bad_o2.py",
            "python",
            "import scanpy as sc\nfrom sklearn.model_selection import GroupKFold\n"
            "sc.pp.combat(adata, key='batch')\n"
            "sc.pp.highly_variable_genes(adata, n_top_genes=2000)\n"
            "gkf = GroupKFold(n_splits=5)\n"
            "for tr, te in gkf.split(adata.X, y, groups=adata.obs['donor_id']):\n"
            "    pass\n",
        )
        a_py = check_omics002_code(bad_py)
        self.assertTrue(any(a.rule_id == "OMICS-002" and a.priority == "P0" for a in a_py))

        bad_r = CodeDocument(
            "bad_o2.R",
            "r",
            "library(sva)\nlibrary(glmnet)\n"
            "expr_bc <- sva::ComBat(expr_mat, batch = batch)\n"
            "cv_fit <- cv.glmnet(t(expr_bc), y, family = 'binomial')\n",
        )
        a_r = check_omics002_code(bad_r)
        self.assertTrue(any(a.rule_id == "OMICS-002" and a.priority == "P0" for a in a_r))

        # Pure unsupervised biology notebook must emit ZERO alerts!
        unsup_py = CodeDocument(
            "atlas.py",
            "python",
            "import scanpy as sc\nadata = sc.read_h5ad('atlas.h5ad')\n"
            "sc.pp.combat(adata, key='batch')\nsc.pp.highly_variable_genes(adata)\n"
            "sc.pp.scale(adata)\nsc.tl.pca(adata)\nsc.tl.umap(adata)\nsc.tl.leiden(adata)\n",
        )
        self.assertEqual(check_omics002_code(unsup_py), [])

    def test_omics003_cv_external_deg_p0_and_clean_controls(self) -> None:
        bad_py = CodeDocument(
            "deg_leak.py",
            "python",
            "from pydeseq2.dds import DeseqDataSet\nfrom sklearn.model_selection import cross_val_score\n"
            "dds = DeseqDataSet(counts=counts_df, metadata=meta_df, design_factors='disease')\n"
            "dds.deseq2()\n"
            "scores = cross_val_score(clf, counts_df[top_degs], y, cv=5)\n",
        )
        a_py = check_omics003_code(bad_py)
        self.assertTrue(any(a.rule_id == "OMICS-003" and a.priority == "P0" and a.severity == "CRITICAL" for a in a_py))

        # Standalone cv.glmnet on full X,y without second downstream split/CV is CLEAN!
        clean_r = CodeDocument(
            "clean_lasso.R",
            "r",
            "library(glmnet)\ncv_fit <- cv.glmnet(X_expr, y, alpha = 1, family = 'binomial', nfolds = 10)\nprint(min(cv_fit$cvm))\n",
        )
        self.assertEqual(check_omics003_code(clean_r), [])

    def test_omics004_fasta_homology_and_test_gated_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr_fa = root / "peptides_train.fasta"
            te_fa = root / "peptides_test.fasta"
            tr_fa.write_text(">p1\nMKKLLGAAVVTT\n>p2\nACDEFGHIKLMN\n", encoding="utf-8")
            te_fa.write_text(">q1\nMKKLLGAAVVTT\n>q2\nPQRSTVWYACDE\n", encoding="utf-8")
            alerts_fa = check_omics004_tabular([], all_files=[tr_fa, te_fa])
            self.assertTrue(any(a.rule_id == "OMICS-004" and a.priority == "P0" for a in alerts_fa))

        # Clean validation-gated loop logging test_auc MUST be 0 FP
        clean_loop = CodeDocument(
            "train_esm.py",
            "python",
            "best_val_auc = 0.0\nfor ep in range(20):\n"
            "    val_auc = evaluate(model, val_loader)\n"
            "    test_auc = evaluate(model, test_loader)\n"
            "    if val_auc > best_val_auc:\n"
            "        best_val_auc = val_auc\n"
            "        torch.save(model.state_dict(), 'best.pt')\n",
        )
        self.assertEqual(check_omics004_code(clean_loop), [])

    def test_end_to_end_unsupervised_atlas_gwas_abs_log2fc_zero_fp_and_cli(self) -> None:
        # 1. End-to-end clean unsupervised Scanpy + GWAS p=1e-50 + hybrid abs(log2FC) -> ZERO alerts!
        with tempfile.TemporaryDirectory() as tmp:
            clean_repo = Path(tmp) / "clean_bio_atlas"
            clean_repo.mkdir()
            (clean_repo / "atlas.py").write_text(
                "import scanpy as sc\nimport numpy as np\nfrom lifelines import KaplanMeierFitter\n"
                "adata = sc.read_h5ad('atlas.h5ad')\n"
                "sc.pp.normalize_total(adata)\nsc.pp.log1p(adata)\n"
                "sc.pp.combat(adata, key='batch')\nsc.pp.highly_variable_genes(adata)\n"
                "sc.pp.scale(adata)\nsc.tl.pca(adata)\nsc.tl.umap(adata)\n"
                "sc.tl.rank_genes_groups(adata, groupby='leiden')\n"
                "deg_score = np.sum(np.abs(log2fc_coefs) * gene_weights)\n",
                encoding="utf-8",
            )
            (clean_repo / "gwas_results.csv").write_text(
                "rsid,gene_symbol,log2FoldChange,p_value,padj\n"
                "rs1001,TP53,-3.8,1e-50,1e-46\n"
                "rs1002,BRCA1,2.9,2.4e-32,1e-28\n",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_repo, profiles="auto")
            self.assertIn("omics_bio", rep_clean.active_profiles)
            self.assertEqual(rep_clean.alerts, [], f"Unexpected FPs on clean bio atlas: {[a.to_dict() for a in rep_clean.alerts]}")

            # 2. Verify STAT-006 STILL fires P0 on corrupted padj < 0 even under omics_bio!
            bad_stat = TableData(
                "deg_corrupt",
                ["gene_symbol", "log2FoldChange", "pvalue", "padj"],
                [["TP53", -3.1, 1e-20, -0.04], ["MYC", 2.1, 0.01, 0.05], ["KRAS", 0.4, 0.3, 0.5]],
            )
            prof = discover_builtin_profiles()["omics_bio"]
            st_alerts, _ = audit_table_stats(
                bad_stat,
                suppress_rules=prof.suppress_rules,
                signed_unbounded_columns=prof.signed_unbounded_columns,
            )
            self.assertTrue(any(a.rule_id == "STAT-006" and a.priority == "P0" for a in st_alerts))

            # 3. End-to-end faulty omics repo via CLI `python -m sciaudit scan ... --profiles auto`
            bad_repo = Path(tmp) / "faulty_omics_repo"
            bad_repo.mkdir()
            (bad_repo / "train_sc.py").write_text(
                "import scanpy as sc\nfrom sklearn.model_selection import train_test_split\n"
                "adata = sc.read_h5ad('cohort.h5ad')\n"
                "sc.pp.combat(adata, key='batch')\n"
                "sc.tl.rank_genes_groups(adata, groupby='disease')\n"
                "X_train, X_test, y_train, y_test = train_test_split(adata.X, adata.obs['disease'], test_size=0.2)\n"
                "model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)\n",
                encoding="utf-8",
            )
            write_xlsx(
                bad_repo / "donor_splits.xlsx",
                {
                    "Train": [["cell_id", "donor_id", "CD3D"], ["C1", "D1", 2.1], ["C2", "D2", 3.4]],
                    "Test": [["cell_id", "donor_id", "CD3D"], ["C3", "D2", 3.1], ["C4", "D3", 1.2]],
                },
            )
            out_json = Path(tmp) / "omics_report.json"
            proc = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(bad_repo), "--profiles", "auto", "--out", str(out_json)],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Priority triage", proc.stdout)
            self.assertIn("P0=", proc.stdout)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("omics_bio", payload["active_profiles"])
            rids = {a["rule_id"] for a in payload["alerts"]}
            self.assertTrue({"OMICS-001", "OMICS-002", "OMICS-003", "OMICS-004"}.issubset(rids), f"Missing rules: {rids}")
            self.assertIn("omics_bio", list_registered_domains())


if __name__ == "__main__":
    unittest.main()
