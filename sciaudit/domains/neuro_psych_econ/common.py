"""Neuroscience, Neuroimaging, Psychology & Econometrics Forensic Checker (`neuro_psych_econ`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.
Follows the ClinAudit v0.3.1 precision standard (P0/P1/P2 triage + surgical zero-FP
guards across Python AST, R `.R`/`.Rmd`/R-`.ipynb`, Stata `.do`, MATLAB `.m`,
and CSV/TSV/XLSX tables).

Implements 4 deterministic forensic rules:
  - NPE-001: Subject / EEG-Window / fMRI-TR / Trial-Slice Leakage
  - NPE-002: Pre-Split Global Preprocessing / Filtering / PCA·ICA·CSP / Factor-Score
             Leakage & Test-Gated Early Stopping / Selection
  - NPE-003: Psych & Social Science Statistical Arithmetic Iron Laws
             (Integer-granularity mean/SD + test-statistic p-value recalculation + STAT-006 synergy)
  - NPE-004: Econometrics & Causal Inference Script Flaws
             (Missing Clustered SEs, Lookahead Lead Leakage, Post-Treatment Weight Contamination)
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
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
    raw_cell as _ast_raw_cell,
)
from ...core.ast_utils import (
    stem_key as _ast_stem_key,
)
from ...core.ast_utils import (
    walk_live_nodes as _walk_live_nodes,
)
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, TableData

DOMAIN_NAME = "neuro_psych_econ"
MODULE_NAME = "neuro_psych_econ"

_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing"}
)


# =============================================================================
# 1. Subject / BIDS Canonicalizers & Shared Table Split / Clone Utilities
# =============================================================================

_BIDS_SUB_RE = re.compile(r"(?:^|[_\-/\\])(sub-[A-Za-z0-9]+)(?:$|[_\-/\\.])", re.IGNORECASE)

_SUBJECT_GROUP_KEYS: tuple[str, ...] = (
    "subject_id",
    "sub_id",
    "subj_id",
    "subject",
    "participant_id",
    "participant",
    "bids_id",
    "patient_id",
    "donor_id",
    "recording_id",
    "individual_id",
    "respondent_id",
    "worker_id",
    "household_id",
    "hh_id",
    "firm_id",
    "gvkey",
    "permno",
    "school_id",
    "student_id",
)

_FINE_SLICE_KEYS: frozenset[str] = frozenset(
    {
        "epoch_id",
        "epoch",
        "window_id",
        "window",
        "trial_id",
        "trial",
        "tr_idx",
        "tr_id",
        "tr",
        "segment_id",
        "slice_id",
        "frame_id",
        "sample_idx",
        "obs_id",
    }
)

_RUN_SESSION_KEYS: frozenset[str] = frozenset(
    {"run_id", "run", "fmri_run", "session_id", "session", "ses_id", "block_id", "block"}
)

_NPE_TARGET_COLS: frozenset[str] = frozenset(
    {
        "y",
        "label",
        "target",
        "outcome",
        "class",
        "status",
        "condition",
        "diagnosis",
        "disease",
        "group",
        "sleep_stage",
        "stage",
        "stimulus",
        "emotion",
        "valence",
        "arousal",
        "response",
        "choice",
        "treated",
        "treatment",
        "score",
        "accuracy",
        "correct",
    }
)


def canonicalize_subject_id(val: Any, col_norm: str = "") -> str | None:
    """Canonicalize subject / participant / BIDS identifiers for cross-split isolation."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    # Canonicalize BIDS compound IDs (e.g., sub-01_ses-02_run-01 -> sub-01)
    m_bids = _BIDS_SUB_RE.search(s)
    if m_bids:
        return m_bids.group(1).lower()
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return re.sub(r"\s+", "_", s.lower())


_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|discovery)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|eval)(?:$|[_\-\s/\\.])",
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


def _check_npe_feature_clones(
    train_table: TableData,
    test_table: TableData,
    *,
    exclude_cols: set[str],
    tol: float = 1e-10,
    file_label: str | None = None,
) -> list[Alert]:
    """Detect exact continuous neuroimaging/EEG/fMRI feature-vector clones across train & test."""
    tr_hdr_map = {_norm_header(h): h for h in train_table.headers}
    te_hdr_map = {_norm_header(h): h for h in test_table.headers}
    shared_all = [k for k in tr_hdr_map if k in te_hdr_map and k not in exclude_cols]
    shared_no_target = [k for k in shared_all if k not in _NPE_TARGET_COLS]
    shared_norms = shared_no_target if len(shared_no_target) >= 4 else shared_all
    if len(shared_norms) < 4:
        return []

    eff_exclude = set(exclude_cols) | (
        _NPE_TARGET_COLS if len(shared_no_target) >= 4 else set()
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

    # High-cardinality continuous guard: ignore Likert 1-7 / discrete survey / integer matrices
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
                rule_id="NPE-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="Exact continuous neuro feature-vector clones across train and test splits",
                message=(
                    f"{n_clones}/{B.shape[0]} ({clone_frac * 100:.1f}%) test rows share exact "
                    f"{len(common)}-dimensional continuous feature profiles with training rows "
                    f"(`{train_table.name}` vs `{test_table.name}`)."
                ),
                file=file_label or test_table.source_file or train_table.source_file,
                location=f"{train_table.name} vs {test_table.name}",
                evidence={
                    "leakage_type": "neuro_feature_vector_clones",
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
# 2. Pure-Stdlib Multi-Language Preprocessors (Python AST, R, MATLAB, Stata)
# =============================================================================

_collect_names_attrs_strings = partial(_ast_collect_names_attrs_strings, max_str_len=160)


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=True, include_attrs=True, full_attr_name=False)


def _build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent
    return parent_map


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


def _is_inside_loop(parent_map: dict[ast.AST, ast.AST], node: ast.AST) -> ast.AST | None:
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, (ast.For, ast.AsyncFor, ast.While)):
            return cur
        cur = parent_map.get(cur)
    return None


# --- R Statement Parser ---

@dataclass(slots=True)
class RStatement:
    lineno: int
    text: str
    in_cv_loop: bool
    in_any_loop: bool
    brace_depth: int
    nearby_comment: str = ""


_R_DEAD_IF_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s*(?:\{)?\s*$")
_R_DEAD_IF_INLINE_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s+\S")
_R_CV_LOOP_HDR_RE = re.compile(
    r"(?:\bfor\s*\(\s*(?:k|f|fold|cv|i|idx|split|s|sub|subj|subject|p|rep|iter)\b\s+in\b.*"
    r"(?:fold|folds|cv|splits?|1\s*:\s*(?:5|10|k|n_?folds|nfolds|K)|seq_along\s*\(\s*\w*fold|unique\s*\(.*(?:sub|subj|subject|participant|run|session))|"
    r"\bfor\s*\(\s*(?:fold|k_?fold|cv_?fold|split_?idx)\b\s+in\b|"
    r"\b(?:lapply|sapply|map|purrr::map|future_lapply)\s*\(\s*(?:\w*folds?\w*|\w*splits?\w*|1\s*:\s*(?:5|10|K|n_?folds))\s*,)",
    re.IGNORECASE,
)
_R_ANY_LOOP_HDR_RE = re.compile(r"\b(?:for|while)\s*\(|\b(?:lapply|sapply|map)\s*\(", re.IGNORECASE)
_R_CONTINUATION_END_RE = re.compile(r"(?:%>%|\|>|<-|=|,|\+|&|\||\*|/|~)\s*$")


_parse_r_statements = partial(_ast_parse_r_statements, cv_loop_hdr_re=_R_CV_LOOP_HDR_RE, any_loop_hdr_re=_R_ANY_LOOP_HDR_RE, dead_if_re=_R_DEAD_IF_RE, dead_if_inline_re=_R_DEAD_IF_INLINE_RE, continuation_end_re=_R_CONTINUATION_END_RE, track_comments=True)


# --- MATLAB (.m) Statement Parser ---

@dataclass(slots=True)
class MatlabStatement:
    lineno: int
    text: str
    in_cv_loop: bool
    in_subject_loop: bool
    in_any_loop: bool
    block_depth: int


def _strip_matlab_comment(line: str) -> str:
    """Strip `% ...` MATLAB line comment respecting strings and transpose `'`."""
    in_s = False
    in_d = False
    prev_nonspace = ""
    for idx, ch in enumerate(line):
        if in_s:
            if ch == "'":
                # Doubled '' is escaped quote inside single-quoted char vector
                if idx + 1 < len(line) and line[idx + 1] == "'":
                    continue
                if idx > 0 and line[idx - 1] == "'" and idx >= 2 and line[idx - 2] != "'":
                    # Handled paired ''
                    pass
                in_s = False
            continue
        if in_d:
            if ch == '"':
                in_d = False
            continue
        if ch == "%":
            return line[:idx]
        if ch == '"':
            in_d = True
        elif ch == "'":
            # In MATLAB, `'` immediately after identifier/digit/closing-delim/dot is transpose!
            prev = line[idx - 1] if idx > 0 else ""
            if not (prev.isalnum() or prev in "_)]}."):
                in_s = True
        if not ch.isspace():
            prev_nonspace = ch
    _ = prev_nonspace
    return line


_MATLAB_BLOCK_OPEN_RE = re.compile(
    r"^\s*(?:for|parfor|while|if|switch|try|function|classdef|methods|properties)\b",
    re.IGNORECASE,
)
_MATLAB_END_RE = re.compile(r"^\s*end\b", re.IGNORECASE)
_MATLAB_DEAD_IF_RE = re.compile(r"^\s*if\s*(?:\(\s*)?(?:false|0)(?:\s*\))?\s*$", re.IGNORECASE)
_MATLAB_CV_LOOP_RE = re.compile(
    r"^\s*(?:for|parfor)\s+\w+\s*=\s*.*(?:NumTestSets|k_?folds?|n_?folds?|folds?|cv|1\s*:\s*(?:5|10|K|nFolds))",
    re.IGNORECASE,
)
_MATLAB_SUBJ_LOOP_RE = re.compile(
    r"^\s*(?:for|parfor)\s+(?:s|sub|subj|subject|iSub|iSubj|p|part|file|f|idx)\b\s*=\s*.*"
    r"(?:sub|subj|subject|participant|recording|file|files|dir|nSub|nSubjects|length\s*\(\s*\w*(?:sub|part|file))",
    re.IGNORECASE,
)
_MATLAB_ANY_LOOP_RE = re.compile(r"^\s*(?:for|parfor|while)\b", re.IGNORECASE)


def _parse_matlab_statements(source: str) -> list[MatlabStatement]:
    """Parse MATLAB `.m` source into live statements, handling `%`, `%{...%}`, `...`, and `if false`."""
    raw_lines = source.splitlines()
    stmts: list[MatlabStatement] = []

    in_block_comment = False
    block_depth = 0
    dead_depth: int | None = None
    cv_depths: list[int] = []
    subj_depths: list[int] = []
    loop_depths: list[int] = []

    buf: list[str] = []
    buf_line: int | None = None
    buf_in_cv = False
    buf_in_subj = False
    buf_in_loop = False

    def _flush() -> None:
        nonlocal buf, buf_line
        if buf and buf_line is not None:
            joined = " ".join(p.strip() for p in buf if p.strip())
            if joined:
                stmts.append(
                    MatlabStatement(
                        lineno=buf_line,
                        text=joined,
                        in_cv_loop=buf_in_cv,
                        in_subject_loop=buf_in_subj,
                        in_any_loop=buf_in_loop,
                        block_depth=block_depth,
                    )
                )
        buf = []
        buf_line = None

    for lineno, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if in_block_comment:
            if stripped.startswith("%}"):
                in_block_comment = False
            continue
        if stripped.startswith("%{"):
            in_block_comment = True
            continue

        code = _strip_matlab_comment(raw).strip()
        if not code:
            continue

        # Continuation `...`
        is_cont = code.endswith("...")
        if is_cont:
            code_piece = code[:-3].strip()
        else:
            code_piece = code

        if dead_depth is not None:
            if _MATLAB_BLOCK_OPEN_RE.match(code_piece):
                block_depth += 1
            elif _MATLAB_END_RE.match(code_piece):
                block_depth = max(0, block_depth - 1)
                if block_depth <= dead_depth:
                    dead_depth = None
            continue

        if not buf and _MATLAB_DEAD_IF_RE.match(code_piece):
            dead_depth = block_depth
            block_depth += 1
            continue

        if buf_line is None:
            buf_line = lineno
            buf_in_cv = bool(cv_depths)
            buf_in_subj = bool(subj_depths)
            buf_in_loop = bool(loop_depths)

        if code_piece:
            buf.append(code_piece)

        if is_cont:
            continue

        full_stmt = " ".join(buf).strip()
        # Update block tracking
        if _MATLAB_END_RE.match(full_stmt):
            block_depth = max(0, block_depth - 1)
            while cv_depths and block_depth < cv_depths[-1]:
                cv_depths.pop()
            while subj_depths and block_depth < subj_depths[-1]:
                subj_depths.pop()
            while loop_depths and block_depth < loop_depths[-1]:
                loop_depths.pop()
            _flush()
            continue

        is_open = bool(_MATLAB_BLOCK_OPEN_RE.match(full_stmt))
        if is_open:
            # Guard against single-line `if cond, stmt; end`
            ends_inline = bool(re.search(r"(?:^|[;,\s])end\s*;?\s*$", full_stmt))
            if not ends_inline:
                block_depth += 1
                if _MATLAB_CV_LOOP_RE.match(full_stmt):
                    cv_depths.append(block_depth)
                if _MATLAB_SUBJ_LOOP_RE.match(full_stmt):
                    subj_depths.append(block_depth)
                if _MATLAB_ANY_LOOP_RE.match(full_stmt):
                    loop_depths.append(block_depth)

        _flush()

    _flush()
    return stmts


# --- Stata (.do) Statement Parser ---

@dataclass(slots=True)
class StataStatement:
    lineno: int
    text: str
    nearby_comment: str = ""


def _strip_stata_block_comments_and_extract(source: str) -> list[StataStatement]:
    """Parse Stata `.do` source into live logical statements.

    Properly handles:
      - Full-line `* ...` comments
      - Inline/full-line `// ...` comments (outside double quotes)
      - Multi-line & inline `/* ... */` block comments
      - Line continuations `/// ...`
      - `#delimit ;` / `#delimit cr`
      - Dead `if 0 { ... }` blocks
    Preserves nearby comment text strictly for placebo/pre-trend zero-FP guards.
    """
    raw_lines = source.splitlines()
    stmts: list[StataStatement] = []

    in_block = False
    delimit_semi = False
    dead_brace_depth: int | None = None
    brace_depth = 0

    buf_parts: list[str] = []
    buf_line: int | None = None
    pending_comments: list[str] = []
    buf_comments: list[str] = []

    def _emit(text: str, lineno: int, cmts: list[str]) -> None:
        cleaned = " ".join(text.split()).strip()
        if cleaned:
            stmts.append(
                StataStatement(
                    lineno=lineno,
                    text=cleaned,
                    nearby_comment=" ".join(cmts).strip(),
                )
            )

    def _flush() -> None:
        nonlocal buf_parts, buf_line, buf_comments
        if buf_parts and buf_line is not None:
            _emit(" ".join(buf_parts), buf_line, buf_comments)
        buf_parts = []
        buf_line = None
        buf_comments = []

    for lineno, raw in enumerate(raw_lines, start=1):
        # 1. Strip /* ... */ block comments while collecting comment text
        i = 0
        n = len(raw)
        in_d = False
        out_chars: list[str] = []
        cmt_parts: list[str] = []
        is_continued = False

        while i < n:
            if in_block:
                end_pos = raw.find("*/", i)
                if end_pos == -1:
                    cmt_parts.append(raw[i:])
                    i = n
                else:
                    cmt_parts.append(raw[i:end_pos])
                    in_block = False
                    i = end_pos + 2
                continue

            ch = raw[i]
            if ch == '"':
                in_d = not in_d
                out_chars.append(ch)
                i += 1
                continue
            if not in_d:
                if raw[i : i + 2] == "/*":
                    in_block = True
                    i += 2
                    continue
                if raw[i : i + 3] == "///":
                    # Stata line continuation (must be at start or preceded by whitespace)
                    if i == 0 or raw[i - 1].isspace():
                        is_continued = True
                        cmt_parts.append(raw[i + 3 :])
                        break
                if raw[i : i + 2] == "//":
                    if i == 0 or raw[i - 1].isspace():
                        cmt_parts.append(raw[i + 2 :])
                        break
            out_chars.append(ch)
            i += 1

        code = "".join(out_chars).strip()
        cmt_str = " ".join(c.strip() for c in cmt_parts if c.strip())

        # Full-line `*` comment (only valid at statement start when not continuing)
        if not buf_parts and code.startswith("*"):
            star_cmt = code.lstrip("*").strip()
            if star_cmt:
                pending_comments.append(star_cmt)
                pending_comments = pending_comments[-3:]
            continue

        # `#delimit` directive
        m_del = re.match(r"^#delimit\s+(\S+)", code, re.IGNORECASE)
        if m_del:
            _flush()
            arg = m_del.group(1).strip().lower()
            delimit_semi = arg == ";"
            continue

        if not code:
            if cmt_str:
                pending_comments.append(cmt_str)
                pending_comments = pending_comments[-3:]
            elif not buf_parts:
                pending_comments = []
            continue

        # Handle dead `if 0 { ... }` blocks
        open_br = code.count("{")
        close_br = code.count("}")
        if dead_brace_depth is not None:
            brace_depth = max(0, brace_depth + open_br - close_br)
            if brace_depth <= dead_brace_depth:
                dead_brace_depth = None
            pending_comments = []
            continue

        if not buf_parts and re.match(r"^if\s+0\s*\{", code):
            dead_brace_depth = brace_depth
            brace_depth += open_br - close_br
            if brace_depth <= dead_brace_depth:
                dead_brace_depth = None
            pending_comments = []
            continue

        brace_depth = max(0, brace_depth + open_br - close_br)

        if buf_line is None:
            buf_line = lineno
            buf_comments = list(pending_comments)
            pending_comments = []
        if cmt_str:
            buf_comments.append(cmt_str)

        if delimit_semi:
            # Split on semicolons outside quotes
            cur: list[str] = []
            q = False
            for ch in code:
                if ch == '"':
                    q = not q
                    cur.append(ch)
                elif ch == ";" and not q:
                    seg = "".join(cur).strip()
                    if seg:
                        buf_parts.append(seg)
                    _flush()
                    cur = []
                else:
                    cur.append(ch)
            rem = "".join(cur).strip()
            if rem:
                if buf_line is None:
                    buf_line = lineno
                buf_parts.append(rem)
        else:
            buf_parts.append(code)
            if not is_continued:
                _flush()

    _flush()
    return stmts

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "MatlabStatement",
    "RStatement",
    "Sequence",
    "StataStatement",
    "TableData",
    "_FOLD_COL_RE",
    "_SPLIT_COL_RE",
    "_ast_raw_cell",
    "_build_parent_map",
    "_check_npe_feature_clones",
    "_classify_split_label",
    "_collect_names",
    "_collect_names_and_attrs",
    "_collect_names_attrs_strings",
    "_extract_assign_targets",
    "_get_call_name",
    "_get_full_attr_name",
    "_is_constant_false",
    "_is_constant_true",
    "_is_inside_loop",
    "_is_inside_pipeline",
    "_norm_header",
    "_pair_train_test_tables",
    "_parse_matlab_statements",
    "_parse_r_statements",
    "_strip_stata_block_comments_and_extract",
    "_walk_live_nodes",
    "ast",
    "canonicalize_subject_id",
    "math",
    "partial",
    "re",
]
