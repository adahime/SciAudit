"""Pure CS AI, Computer Vision, NLP, GNN & Speech ML Forensic Checker (`ai_cv_nlp`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.
Follows the ClinAudit v0.3.1 high-precision, zero-false-positive standard (P0/P1/P2
triage + surgical shields across Python AST and CSV/TSV/XLSX/JSONL benchmark tables).

Implements 4 deterministic forensic rules:
  - AICV-001: Pre-Split Augmentation, Oversampling & Vectorizer/Tokenizer Leakage
  - AICV-002: Test-Set Checkpoint/Model Selection, `val=test` Alias, Dataset Mixing &
              Missing `model.eval()` / Grad Leakage (PyTorch, Lightning, HuggingFace)
  - AICV-003: Cross-Split Sample/Text/Image-Path Duplicates & Conflicting-Label Clones
              (CSV/TSV/XLSX + JSONL/NDJSON)
  - AICV-004: AI Benchmark Metric Identity (P/R/F1 with Macro-F1 Jensen Guard) &
              Bounded Metric Axiom Violations (P0 CRITICAL)
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from ...core.ast_utils import (
    collect_names as _collect_names,
)
from ...core.ast_utils import (
    collect_names_and_attrs as _collect_names_and_attrs,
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
    raw_cell as _ast_raw_cell,
)
from ...core.ast_utils import (
    stem_key as _ast_stem_key,
)
from ...core.ast_utils import (
    walk_live_nodes as _walk_live_nodes,
)
from ...types import Alert, CodeDocument, ProfileSpec, TableData

DOMAIN_NAME = "ai_cv_nlp"
MODULE_NAME = "ai_cv_nlp"

_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing"}
)


# =============================================================================
# 1. Shared Python AST Helpers
# =============================================================================

_PIPELINE_CONTAINERS: frozenset[str] = frozenset(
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

_SPLIT_FUNCS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "TimeSeriesSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "random_split",
        "SubsetRandomSampler",
    }
)

_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|train_?(?:x|y|df|data|dataset|ds|set|"
    r"loader|dl|dataloader|idx|indices|texts?|corpus|docs?|sentences?|imgs?|images?|"
    r"samples?|files?|paths?|split|fold|audio|wavs?|feats?|features?|vecs?|tokens?)|"
    r"tr_?(?:x|y|df|data|dataset|ds|texts?|corpus|imgs?|images?|idx|indices|fold)|"
    r"df_?train|texts?_?train|docs?_?train|images?_?train|imgs?_?train|dtrain)(?:$|_)",
    re.IGNORECASE,
)

_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|dataset|ds|set|"
    r"loader|dl|dataloader|idx|indices|texts?|corpus|docs?|sentences?|imgs?|images?|"
    r"samples?|files?|paths?|split|auc|auroc|auprc|acc|accuracy|top1|top5|f1|loss|"
    r"mae|rmse|mse|r2|iou|miou|map|ap|dice|bleu|rouge|meteor|wer|cer|em|ppl|perplexity|"
    r"score|scores|prob|probs|pred|preds|metric|metrics|res|result|results)|"
    r"te_?(?:x|y|df|data|dataset|ds|loader|dl|acc|loss|f1|auc|score|metric)|"
    r"df_?test|texts?_?test|docs?_?test|images?_?test|dtest|"
    r"holdout_?(?:x|y|df|data|dataset|ds|set|loader|dl|files?|acc|loss|f1|score)|"
    r"heldout_?(?:x|y|df|data|dataset|ds|set|loader|dl|acc|loss|f1|score))(?:$|_)",
    re.IGNORECASE,
)

_VAL_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|ds|set|"
    r"loader|dl|dataloader|idx|indices|files?|paths?|split|auc|auroc|auprc|acc|accuracy|"
    r"top1|top5|f1|loss|losses|mae|rmse|mse|r2|iou|miou|map|ap|dice|bleu|rouge|wer|cer|"
    r"em|exact|ppl|perplexity|psnr|ssim|prec|precision|recall|err|error|mrr|ndcg|"
    r"score|scores|metric|metrics|dict|res|result|results|avg|mean|best)|"
    r"valid_?(?:x|y|df|data|dataset|ds|set|loader|dl|dataloader|acc|accuracy|loss|f1|auc|score|metric|metrics|top1|top5|dict|res|result)|"
    r"validation_?(?:x|y|df|data|dataset|ds|set|loader|dl|dataloader|acc|accuracy|loss|f1|auc|score|metric|metrics|top1|top5)|"
    r"dev_?(?:x|y|df|data|dataset|ds|set|loader|dl|acc|accuracy|loss|f1|auc|score|metric|metrics|top1|top5)|"
    r"(?:acc|accuracy|loss|f1|auc|auroc|score|metric|top1|top5|best|max|min)_?(?:val|valid|validation|dev))(?:$|_)",
    re.IGNORECASE,
)

_VAL_ALIAS_TARGET_RE = re.compile(
    r"^(?:val|valid|validation|dev|x_?val|y_?val|x_?valid|y_?valid|"
    r"val_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"valid_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"dev_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices))$",
    re.IGNORECASE,
)

_EVAL_ALIAS_TARGET_RE = re.compile(
    r"^(?:eval_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader))$",
    re.IGNORECASE,
)

_TEST_ALIAS_SOURCE_RE = re.compile(
    r"^(?:test|x_?test|y_?test|x_?te|y_?te|"
    r"test_?(?:x|y|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"holdout_?(?:x|y|df|data|dataset|ds|set|loader|dl|files?))$",
    re.IGNORECASE,
)

_TEST_LOADER_RE = re.compile(
    r"(?:^|_)(?:test_?(?:loader|dataloader|dl|iter)|loader_?test|dl_?test|testloader)(?:$|_)",
    re.IGNORECASE,
)

_TEST_COUNT_OR_INDEX_RE = re.compile(
    r"^(?:num_?test\w*|n_?test\w*|test_?(?:size|len|length|count|cnt|num|n|samples_?num))$",
    re.IGNORECASE,
)

_NON_METRIC_COND_VAR_RE = re.compile(
    r"^(?:i|j|k|idx|index|step|batch_?idx|batch_?i|iter|itr|count|cnt|n|num_?\w*|.*_?(?:path|file|dir|fname|filename))$",
    re.IGNORECASE,
)

_DICT_KEY_LOOP_VAR_RE = re.compile(
    r"^(?:k|key|keys|metric|metric_?name|name|col|field|attr|item|param|tag)$",
    re.IGNORECASE,
)

_PURE_TEST_FN_NAME_RE = re.compile(
    r"(?:^|_)(?:test|tests|testing|eval|evaluate|evaluation|infer|inference|predict|prediction|"
    r"on_test_end|on_test_epoch_end|test_epoch_end|on_test_batch_end)(?:$|_)",
    re.IGNORECASE,
)

_TEST_END_HOOK_RE = re.compile(
    r"(?:^|_)(?:on_test_end|on_test_epoch_end|test_epoch_end|on_test_batch_end|test_step|"
    r"log_test|report_test|summarize_test|print_test)(?:$|_)",
    re.IGNORECASE,
)

_NON_CKPT_SAVE_RECEIVERS: frozenset[str] = frozenset(
    {"np", "numpy", "plt", "matplotlib", "img", "image", "pil", "im", "fig", "figure", "df", "pd", "scipy", "cv2", "sf", "soundfile", "torchaudio", "imageio"}
)

_CKPT_SAVE_RECEIVERS: frozenset[str] = frozenset(
    {"torch", "trainer", "self.trainer", "accelerator", "fabric", "deepspeed", "model", "self.model", "net", "self.net"}
)

_CKPT_ARG_HINT_RE = re.compile(
    r"(?:state_?dict|model|weights|wts|ckpt|checkpoint|params|net|module|backbone)",
    re.IGNORECASE,
)

_TRAIN_LOADER_RE = re.compile(
    r"(?:^|_)(?:train_?(?:loader|dataloader|dl|iter)|loader_?train|dl_?train|trainloader)(?:$|_)",
    re.IGNORECASE,
)


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=False, include_attrs=True, full_attr_name=True)


_is_inside_pipeline = partial(_ast_is_inside_pipeline, pipeline_names=_PIPELINE_CONTAINERS)


def _collect_names_outside_slices(node: ast.AST) -> set[str]:
    """Collect ast.Name identifiers while skipping ast.Slice bounds (lower/upper/step)."""
    names: set[str] = set()

    def _visit(n: ast.AST) -> None:
        if isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Name):
            names.add(n.id)
        for ch in ast.iter_child_nodes(n):
            _visit(ch)

    _visit(node)
    return names


def _expr_has_split_subscript(
    node: ast.AST,
    split_token: str,
    *,
    ignore_bases: set[str] | None = None,
) -> bool:
    """Detect `dataset['test']`, `raw_datasets['train']`, etc., ignoring HF train->(train,val) carved splits."""
    st = split_token.lower()
    ign = ignore_bases or set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            sl = sub.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                sv = sl.value.strip().lower()
                if st == "test" and sv in ("test", "testing", "holdout", "heldout"):
                    # Guard 6: skip `ds['test']` when `ds` came from `train_dataset.train_test_split(...)`
                    if isinstance(sub.value, ast.Name) and sub.value.id in ign:
                        continue
                    if isinstance(sub.value, ast.Call) and _get_call_name(sub.value) == "train_test_split":
                        if isinstance(sub.value.func, ast.Attribute):
                            recv_names = _collect_names(sub.value.func.value)
                            if not any(_TEST_VAR_RE.search(rn) for rn in recv_names):
                                continue
                    return True
                if st == "train" and sv in ("train", "training"):
                    return True
                if st == "val" and sv in ("val", "valid", "validation", "dev"):
                    return True
    return False


_EVAL_SPLIT_CALL_NAME_RE = re.compile(
    r"^(?:(?:run|do)_)?(?:eval\w*|validate\w*|val_[a-z0-9_]+|test\w*|infer\w*)$",
    re.IGNORECASE,
)
_SPLIT_KW_NAMES: frozenset[str] = frozenset(
    {"split", "mode", "phase", "subset", "partition", "stage", "data_split", "dataset_split", "eval_split"}
)
_TEST_SPLIT_LITERALS: frozenset[str] = frozenset({"test", "testing", "holdout", "heldout", "held_out"})
_VAL_SPLIT_LITERALS: frozenset[str] = frozenset({"val", "valid", "validation", "dev"})
_TRAIN_SPLIT_LITERALS: frozenset[str] = frozenset({"train", "training"})


def _call_eval_split(call: ast.Call) -> str:
    """Return 'test'/'val'/'train' if an eval/validate/test/inference call passes an explicit literal split."""
    cname = _get_call_name(call)
    if not cname or not _EVAL_SPLIT_CALL_NAME_RE.match(cname):
        return ""
    for kw in call.keywords:
        if kw.arg in _SPLIT_KW_NAMES and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            sv = kw.value.value.strip().lower()
            if sv in _TEST_SPLIT_LITERALS:
                return "test"
            if sv in _VAL_SPLIT_LITERALS:
                return "val"
            if sv in _TRAIN_SPLIT_LITERALS:
                return "train"
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            sv = arg.value.strip().lower()
            if sv in _TEST_SPLIT_LITERALS:
                return "test"
            if sv in _VAL_SPLIT_LITERALS:
                return "val"
            if sv in _TRAIN_SPLIT_LITERALS:
                return "train"
    return ""


def _collect_attrs(node: ast.AST, *, ignore_slice_bounds: bool = False) -> list[tuple[str, str]]:
    """Collect (full_attr_path, attr_name) pairs, optionally skipping ast.Slice bounds."""
    attrs: list[tuple[str, str]] = []

    def _visit(n: ast.AST) -> None:
        if ignore_slice_bounds and isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Attribute):
            full = _get_full_attr_name(n)
            if full:
                attrs.append((full, n.attr))
        for ch in ast.iter_child_nodes(n):
            _visit(ch)

    _visit(node)
    return attrs


def _expr_references_train(node: ast.AST, train_vars: set[str]) -> bool:
    if _expr_has_split_subscript(node, "train"):
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_eval_split(sub) == "train":
            return True
    for n in _collect_names(node):
        if n in train_vars or _TRAIN_VAR_RE.search(n):
            return True
    for full, attr in _collect_attrs(node):
        if full in train_vars or (full.startswith("self.") and _TRAIN_VAR_RE.search(attr)):
            return True
    return False


def _expr_references_val(
    node: ast.AST,
    val_vars: set[str],
    test_vars: dict[str, str] | None = None,
    *,
    ignore_slice_bounds: bool = False,
) -> bool:
    if _expr_has_split_subscript(node, "val"):
        return True
    tv = test_vars or {}
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_eval_split(sub) == "val":
            return True
    names = _collect_names_outside_slices(node) if ignore_slice_bounds else _collect_names(node)
    for n in names:
        if n in val_vars:
            return True
        if _VAL_VAR_RE.search(n) and n not in tv:
            return True
    for full, attr in _collect_attrs(node, ignore_slice_bounds=ignore_slice_bounds):
        if full in val_vars:
            return True
        if _VAL_VAR_RE.search(attr) and full not in tv:
            return True
    return False


def _expr_references_test(
    node: ast.AST,
    test_vars: dict[str, str],
    train_vars: set[str],
    val_vars: set[str],
    *,
    ignore_slice_bounds: bool = False,
    ignore_split_bases: set[str] | None = None,
) -> list[str]:
    hits: list[str] = []
    if _expr_has_split_subscript(node, "test", ignore_bases=ignore_split_bases):
        hits.append("dataset['test']")
    names = _collect_names_outside_slices(node) if ignore_slice_bounds else _collect_names(node)
    for n in names:
        if _TEST_COUNT_OR_INDEX_RE.match(n):
            continue
        if n in test_vars:
            hits.append(n)
        elif _TEST_VAR_RE.search(n) and n not in train_vars and n not in val_vars:
            hits.append(n)
    for full, attr in _collect_attrs(node, ignore_slice_bounds=ignore_slice_bounds):
        if _TEST_COUNT_OR_INDEX_RE.match(attr):
            continue
        if full in test_vars:
            hits.append(full)
        elif full.startswith("self.") and _TEST_VAR_RE.search(attr) and full not in train_vars and full not in val_vars:
            hits.append(full)

    def _visit_calls(n: ast.AST) -> None:
        if ignore_slice_bounds and isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Call) and _call_eval_split(n) == "test":
            if not _expr_references_train(n, train_vars) and not _expr_references_val(n, val_vars, test_vars):
                hits.append(f"{_get_call_name(n)}(split='test')")
        for ch in ast.iter_child_nodes(n):
            _visit_calls(ch)

    _visit_calls(node)
    return sorted(set(hits))


def _is_dataset_class(cls_node: ast.ClassDef) -> bool:
    for b in cls_node.bases:
        bname = _get_full_attr_name(b).lower()
        if any(k in bname for k in ("dataset", "iterabledataset", "datamodule")):
            return True
    for stmt in cls_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getitem__":
            return True
    return False


def _is_cv_split_loop(stmt: ast.For, splitter_vars: set[str]) -> bool:
    it = stmt.iter
    if isinstance(it, ast.Call):
        cname = _get_call_name(it)
        if cname == "enumerate" and it.args and isinstance(it.args[0], ast.Call):
            it = it.args[0]
            cname = _get_call_name(it)
        if cname == "split":
            recv = _get_full_attr_name(it.func.value) if isinstance(it.func, ast.Attribute) else ""
            if recv in splitter_vars or re.search(
                r"(?:kf|kfold|skf|gkf|sgkf|cv|splitter|sss|gss|rkf|rskf|tscv|logo)",
                recv,
                re.IGNORECASE,
            ):
                return True
        if cname in _SPLIT_FUNCS:
            return True
    tgt_names = {n.lower() for n in _collect_names(stmt.target)}
    if any(k in tgt_names for k in ("tr_idx", "train_idx", "train_index", "train_indices")) and any(
        k in tgt_names for k in ("te_idx", "test_idx", "val_idx", "test_index", "val_index")
    ):
        return True
    return False

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "Path",
    "ProfileSpec",
    "Sequence",
    "TableData",
    "_CKPT_ARG_HINT_RE",
    "_DICT_KEY_LOOP_VAR_RE",
    "_EVAL_ALIAS_TARGET_RE",
    "_NON_METRIC_COND_VAR_RE",
    "_PURE_TEST_FN_NAME_RE",
    "_TEST_ALIAS_SOURCE_RE",
    "_TEST_COUNT_OR_INDEX_RE",
    "_TEST_END_HOOK_RE",
    "_TEST_LOADER_RE",
    "_TEST_VAR_RE",
    "_TRAIN_LOADER_RE",
    "_TRAIN_VAR_RE",
    "_VAL_ALIAS_TARGET_RE",
    "_VAL_VAR_RE",
    "_ast_pair_train_test_tables",
    "_ast_raw_cell",
    "_ast_stem_key",
    "_collect_names",
    "_collect_names_and_attrs",
    "_collect_names_outside_slices",
    "_direct_calls_in_stmt",
    "_expr_has_split_subscript",
    "_expr_references_test",
    "_expr_references_train",
    "_expr_references_val",
    "_extract_assign_targets",
    "_get_call_name",
    "_get_full_attr_name",
    "_is_constant_false",
    "_is_constant_true",
    "_is_cv_split_loop",
    "_is_dataset_class",
    "_is_inside_pipeline",
    "_norm_header",
    "_walk_live_nodes",
    "ast",
    "json",
    "math",
    "partial",
    "re",
]
