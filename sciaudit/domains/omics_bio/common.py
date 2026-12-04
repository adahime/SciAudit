"""Multi-Omics, Single-Cell & Bioinformatics ML Forensic Checker (`omics_bio`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.
Follows the ClinAudit v0.3.1 precision standard (P0/P1/P2 triage + surgical zero-FP
guards across Python AST, R `.R`/`.Rmd`/R-`.ipynb`, CSV/TSV/XLSX tables, and FASTA).

Implements 4 deterministic forensic rules:
  - OMICS-001: Cell-Level / Donor-Unaware Split Leakage (Single-Cell & Multi-Sample)
  - OMICS-002: Pre-Split Global Batch Correction, Normalization & HVG Selection Leakage
  - OMICS-003: CV-External Differential Expression / Supervised Feature Selection Leakage (P0)
  - OMICS-004: Biological Sequence Homology / Identity Split Leakage & Omics Test-Gated Eval
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
)
from ...core.ast_utils import (
    collect_names as _collect_names,
)
from ...core.ast_utils import (
    collect_names_and_attrs as _collect_names_and_attrs,
)
from ...core.ast_utils import (
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
)
from ...core.ast_utils import (
    direct_calls_in_stmt as _direct_calls_in_stmt,
)
from ...core.ast_utils import (
    extract_assign_targets as _ast_extract_assign_targets,
)
from ...core.ast_utils import (
    get_call_name as _get_call_name,
)
from ...core.ast_utils import (
    get_full_attr_name as _get_full_attr_name,
)
from ...core.ast_utils import (
    is_constant_false as _is_constant_false,
)
from ...core.ast_utils import (
    is_constant_true as _is_constant_true,
)
from ...core.ast_utils import (
    is_inside_pipeline as _ast_is_inside_pipeline,
)
from ...core.ast_utils import (
    norm_header as _norm_header,
)
from ...core.ast_utils import (
    pair_train_test_tables as _ast_pair_train_test_tables,
)
from ...core.ast_utils import (
    parse_r_statements as _ast_parse_r_statements,
)
from ...core.ast_utils import (
    stem_key as _ast_stem_key,
)
from ...core.ast_utils import (
    walk_live_nodes as _walk_live_nodes,
)
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, TableData

DOMAIN_NAME = "omics_bio"
MODULE_NAME = "omics_bio"

_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing"}
)


# =============================================================================
# 1. Pure-Stdlib Biological ID & Sequence Canonicalizers
# =============================================================================

_TCGA_PATIENT_RE = re.compile(
    r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})(?:-[A-Z0-9]{2,4}.*)?$",
    re.IGNORECASE,
)
_BIO_SEQ_ALLOWED_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBZXUOJ]+$")

_DONOR_GROUP_KEYS: tuple[str, ...] = (
    "donor_id",
    "donor",
    "patient_id",
    "patient",
    "subject_id",
    "subject",
    "sample_id",
    "sample",
    "orig_ident",
    "individual_id",
    "individual",
    "mouse_id",
    "animal_id",
    "tcga_id",
    "case_id",
    "specimen_id",
    "biopsy_id",
    "donor_name",
    "patient_barcode",
    "tcga_barcode",
)

_CELL_ID_KEYS: frozenset[str] = frozenset(
    {"cell_id", "cell", "barcode", "cell_barcode", "spot_id", "spot_barcode", "obs_names"}
)

_SEQ_GROUP_KEYS: tuple[str, ...] = (
    "sequence",
    "aa_seq",
    "protein_seq",
    "peptide",
    "peptide_seq",
    "cdr3",
    "cdr3_aa",
    "cdr3_nt",
    "dna_seq",
    "rna_seq",
    "nt_seq",
    "nucleotide_seq",
    "epitope",
    "epitope_seq",
    "antigen_seq",
    "vh_seq",
    "vl_seq",
    "heavy_chain",
    "light_chain",
    "antibody_seq",
    "oligo_seq",
    "sgrna",
    "grna",
    "mirna_seq",
    "seq",
)

_SEQ_CLUSTER_KEYS: frozenset[str] = frozenset(
    {"cluster_id", "cdhit_cluster", "mmseqs_cluster", "seq_cluster", "uniprot_id", "uniprot"}
)

_OMICS_TARGET_COLS: frozenset[str] = frozenset(
    {
        "y",
        "target",
        "label",
        "outcome",
        "class",
        "status",
        "disease",
        "diagnosis",
        "response",
        "responder",
        "cell_type",
        "celltype",
        "cluster",
        "leiden",
        "louvain",
        "phenotype",
        "condition",
        "treatment",
        "subtype",
        "stage",
        "grade",
        "survival_time",
        "os_time",
        "os_event",
        "event",
        "activity",
        "affinity",
        "binding",
        "ic50",
        "kd",
        "tm",
        "stability",
        "ddg",
        "fitness",
    }
)


def canonicalize_donor_id(val: Any, col_norm: str) -> str | None:
    """Canonicalize a donor/patient/sample/TCGA identifier for cross-split isolation."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    # Canonicalize TCGA aliquot/sample barcodes to 12-char TCGA patient barcode
    # (catches tumor -01A vs normal -11A or replicate aliquot -01B from the SAME patient!)
    m_tcga = _TCGA_PATIENT_RE.match(s)
    if m_tcga:
        return m_tcga.group(1).upper()
    return re.sub(r"\s+", "_", s.lower())


def canonicalize_bio_sequence(val: Any, min_len: int = 5) -> str | None:
    """Canonicalize a biological amino-acid or nucleotide sequence (pure stdlib).

    Returns uppercase gap-stripped sequence if it resembles a genuine biological
    sequence (length >= min_len and strictly valid IUPAC AA/NT letters), else None.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return None
    s = str(val).strip().strip('"').strip("'")
    if not s or s.lower() in _NA_TOKENS:
        return None
    # Strip whitespace, alignment gaps ('-', '.'), and trailing stop markers ('*')
    cleaned = re.sub(r"[\s\-.]+", "", s).rstrip("*").upper()
    if len(cleaned) < min_len:
        return None
    if not _BIO_SEQ_ALLOWED_RE.match(cleaned):
        return None
    return cleaned


def _parse_fasta_sequences(path: Path, max_bytes: int = 20 * 1024 * 1024) -> dict[str, str]:
    """Parse a FASTA file into {canonical_seq: header_id} using pure stdlib."""
    try:
        if path.stat().st_size > max_bytes:
            return {}
        raw = path.read_bytes().decode("utf-8-sig", errors="ignore")
    except Exception:
        return {}

    seqs: dict[str, str] = {}
    cur_hdr: str | None = None
    cur_parts: list[str] = []

    def _flush() -> None:
        if cur_hdr is not None and cur_parts:
            canon = canonicalize_bio_sequence("".join(cur_parts))
            if canon is not None and canon not in seqs:
                seqs[canon] = cur_hdr

    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            _flush()
            cur_hdr = s[1:].strip().split()[0] if len(s) > 1 else f"seq_{len(seqs)}"
            cur_parts = []
        elif cur_hdr is not None:
            cur_parts.append(s)
    _flush()
    return seqs


# =============================================================================
# 2. Shared Table Split-Pairing & Clone Utilities
# =============================================================================

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|discovery)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|prospective)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train|cohort_?split)$",
    re.IGNORECASE,
)
_FOLD_COL_RE = re.compile(r"^(?:fold|cv_?fold|kfold|split_?fold)$", re.IGNORECASE)
_TRAIN_VAL_TOKENS = frozenset({"train", "training", "tr", "dev", "development", "fit"})
_TEST_VAL_TOKENS = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"})
_VAL_VAL_TOKENS = frozenset({"val", "valid", "validation"})


_classify_split_label = partial(_ast_classify_split_label, train_tokens=_TRAIN_VAL_TOKENS, test_tokens=_TEST_VAL_TOKENS, val_tokens=_VAL_VAL_TOKENS)


_stem_key = partial(_ast_stem_key, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


_pair_train_test_tables = partial(_ast_pair_train_test_tables, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


def _pair_train_test_fasta_files(all_files: Sequence[Path]) -> list[tuple[Path, Path]]:
    fasta_exts = {".fasta", ".fa", ".faa", ".fna"}
    fastas = [p for p in all_files if p.suffix.lower() in fasta_exts]
    trains: list[Path] = []
    tests: list[Path] = []
    for p in fastas:
        is_tr = bool(_TRAIN_NAME_RE.search(p.stem))
        is_te = bool(_TEST_NAME_RE.search(p.stem))
        if is_tr and not is_te:
            trains.append(p)
        elif is_te and not is_tr:
            tests.append(p)
    pairs: list[tuple[Path, Path]] = []
    used: set[tuple[int, int]] = set()
    for i, tr in enumerate(trains):
        tr_key = _stem_key(tr.stem)
        matched = False
        for j, te in enumerate(tests):
            if tr.parent == te.parent and tr_key == _stem_key(te.stem):
                if (i, j) not in used:
                    pairs.append((tr, te))
                    used.add((i, j))
                    matched = True
        if not matched and len(trains) == 1:
            for j, te in enumerate(tests):
                if tr.parent == te.parent and (i, j) not in used:
                    pairs.append((tr, te))
                    used.add((i, j))
    return pairs


def _check_omics_feature_clones(
    train_table: TableData,
    test_table: TableData,
    *,
    exclude_cols: set[str],
    tol: float = 1e-10,
    file_label: str | None = None,
) -> list[Alert]:
    """Detect exact continuous multi-omics expression/feature vector clones across train & test."""
    tr_hdr_map = {_norm_header(h): h for h in train_table.headers}
    te_hdr_map = {_norm_header(h): h for h in test_table.headers}
    shared_all = [k for k in tr_hdr_map if k in te_hdr_map and k not in exclude_cols]
    shared_no_target = [k for k in shared_all if k not in _OMICS_TARGET_COLS]
    shared_norms = shared_no_target if len(shared_no_target) >= 4 else shared_all
    if len(shared_norms) < 4:
        return []

    eff_exclude = set(exclude_cols) | (
        _OMICS_TARGET_COLS if len(shared_no_target) >= 4 else set()
    )
    X_tr, _, tr_feats, _ = extract_numeric_matrix(train_table, exclude_cols=eff_exclude)
    X_te, _, te_feats, _ = extract_numeric_matrix(test_table, exclude_cols=eff_exclude)
    if X_tr.size == 0 or X_te.size == 0:
        return []

    tr_idx_map = {_norm_header(f): i for i, f in enumerate(tr_feats)}
    te_idx_map = {_norm_header(f): i for i, f in enumerate(te_feats)}
    common = [k for k in shared_norms if k in tr_idx_map and k in te_idx_map]
    if len(common) < 4:
        return []

    A = X_tr[:, [tr_idx_map[k] for k in common]]
    B = X_te[:, [te_idx_map[k] for k in common]]

    A = A[np.all(np.isfinite(A), axis=1)]
    B = B[np.all(np.isfinite(B), axis=1)]
    if A.shape[0] < 5 or B.shape[0] < 3:
        return []

    # High-cardinality continuous guard: ignore sparse binary/low-integer UMI count matrices
    col_uniques = [int(np.unique(np.round(A[:, j], 6)).size) for j in range(A.shape[1])]
    n_high_card = sum(1 for u in col_uniques if u >= 10)
    if n_high_card < 4:
        return []

    high_prec_cols = 0
    for j in range(A.shape[1]):
        if np.any(np.abs(A[:, j] - np.round(A[:, j], 2)) > 1e-4):
            high_prec_cols += 1
    if high_prec_cols < 3:
        return []

    order = np.argsort(A[:, 0], kind="mergesort")
    A_sorted = A[order]
    col0 = A_sorted[:, 0]
    n_clones = 0
    for row in B:
        v0 = row[0]
        lo = int(np.searchsorted(col0, v0 - tol, side="left"))
        hi = int(np.searchsorted(col0, v0 + tol, side="right"))
        if lo < hi:
            cand = A_sorted[lo:hi]
            if np.any(np.all(np.abs(cand - row) <= tol, axis=1)):
                n_clones += 1

    min_clones = 2 if high_prec_cols >= 5 else 4
    clone_frac = n_clones / max(B.shape[0], 1)
    if n_clones >= min_clones and (clone_frac >= 0.02 or n_clones >= 4):
        return [
            Alert(
                rule_id="OMICS-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="Exact multi-omics feature-vector clones across train and test splits",
                message=(
                    f"{n_clones}/{B.shape[0]} ({clone_frac * 100:.1f}%) test rows share exact "
                    f"{len(common)}-dimensional continuous omics profiles with training rows "
                    f"(`{train_table.name}` vs `{test_table.name}`)."
                ),
                file=file_label or test_table.source_file or train_table.source_file,
                location=f"{train_table.name} vs {test_table.name}",
                evidence={
                    "leakage_type": "omics_feature_vector_clones",
                    "group_key": "feature_vector",
                    "n_clones": n_clones,
                    "n_test_rows": int(B.shape[0]),
                    "n_features": len(common),
                    "clone_fraction": round(clone_frac, 4),
                },
            )
        ]
    return []


# =============================================================================
# 3. Shared Python AST & R Parsing Helpers
# =============================================================================

_collect_names_attrs_strings = partial(_ast_collect_names_attrs_strings, max_str_len=160)


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=True, include_attrs=True, full_attr_name=False)


_PIPELINE_WRAPPERS: frozenset[str] = frozenset(
    {
        "Pipeline",
        "make_pipeline",
        "ImbPipeline",
        "ColumnTransformer",
        "make_column_transformer",
        "FeatureUnion",
        "make_union",
    }
)


_is_inside_pipeline = partial(_ast_is_inside_pipeline, pipeline_names=_PIPELINE_WRAPPERS)


# --- Pure-Stdlib R Preprocessor & Statement Extractor ---

@dataclass(slots=True)
class RStatement:
    """Single logical R statement with exact 1-based start line and CV-loop context."""

    lineno: int
    text: str
    in_cv_loop: bool
    in_any_loop: bool
    brace_depth: int


_R_DEAD_IF_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s*(?:\{)?\s*$")
_R_DEAD_IF_INLINE_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s+\S")
_R_CV_LOOP_HDR_RE = re.compile(
    r"(?:\bfor\s*\(\s*(?:k|f|fold|cv|i|idx|split|s|rep|iter|donor|patient|p|subj)\b\s+in\b.*"
    r"(?:fold|folds|cv|k|splits?|1\s*:\s*(?:5|10|k|n_?folds|nfolds|K)|seq_along\s*\(\s*\w*fold|unique\s*\(.*(?:donor|patient|sample))|"
    r"\bfor\s*\(\s*(?:fold|k_?fold|cv_?fold|split_?idx)\b\s+in\b|"
    r"\b(?:lapply|sapply|map|purrr::map|future_lapply)\s*\(\s*(?:\w*folds?\w*|\w*splits?\w*|1\s*:\s*(?:5|10|K|n_?folds))\s*,)",
    re.IGNORECASE,
)
_R_ANY_LOOP_HDR_RE = re.compile(r"\b(?:for|while)\s*\(|\b(?:lapply|sapply|map)\s*\(", re.IGNORECASE)
_R_CONTINUATION_END_RE = re.compile(r"(?:%>%|\|>|<-|=|,|\+|&|\||\*|/)\s*$")


_parse_r_statements = partial(_ast_parse_r_statements, cv_loop_hdr_re=_R_CV_LOOP_HDR_RE, any_loop_hdr_re=_R_ANY_LOOP_HDR_RE, dead_if_re=_R_DEAD_IF_RE, dead_if_inline_re=_R_DEAD_IF_INLINE_RE, continuation_end_re=_R_CONTINUATION_END_RE)

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "Path",
    "RStatement",
    "Sequence",
    "TableData",
    "_FOLD_COL_RE",
    "_SPLIT_COL_RE",
    "_check_omics_feature_clones",
    "_classify_split_label",
    "_collect_names",
    "_collect_names_and_attrs",
    "_collect_names_attrs_strings",
    "_direct_calls_in_stmt",
    "_extract_assign_targets",
    "_get_call_name",
    "_get_full_attr_name",
    "_is_constant_false",
    "_is_constant_true",
    "_is_inside_pipeline",
    "_norm_header",
    "_pair_train_test_fasta_files",
    "_pair_train_test_tables",
    "_parse_fasta_sequences",
    "_parse_r_statements",
    "_walk_live_nodes",
    "ast",
    "canonicalize_bio_sequence",
    "canonicalize_donor_id",
    "re",
]
