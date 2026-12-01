"""Modular domain submodule `physics_compmath.phy002_pinn` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    raw_cell as _ast_raw_cell,
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    Sequence,
    _ALL_SPLIT_FUNCS,
    _collect_attrs,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_outside_slices,
    _direct_calls_in_stmt,
    _eval_real_literal,
    _extract_assign_target_labels,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _get_self_attr_key,
    _is_constant_false,
    _is_constant_true,
    _is_inside_pipeline,
    _walk_live_nodes,
    ast,
    dataclass,
    re,
)


# =============================================================================
# 3. PHY-002: PINN / Neural Operator / QML Test Selection, Pre-Split Physics
#             Pipeline Leakage & Narrow, Strict 0-FP Inverse Crime (Python AST)
# =============================================================================

_PHYS_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|u_?test|v_?test|p_?test|f_?test|a_?test|sol_?test|phi_?test|psi_?test|"
    r"field_?test|pde_?test|x_?te|y_?te|u_?te|rel_?l2_?test|l2_?test|err_?test|error_?test|loss_?test|"
    r"test_?(?:x|y|u|v|sol|field|pde|df|data|dataset|ds|set|loader|dl|dataloader|idx|indices|split|"
    r"l2|rel_?l2|mse|mae|rmse|r2|loss|err|error|res|residual|acc|accuracy|f1|auc|score|scores|"
    r"metric|metrics|fidelity|energy|pred|preds|results?)|"
    r"dtest|holdout_?(?:x|y|u|data|dataset|ds|set|loader|loss|err|l2|mse|rmse)|"
    r"heldout_?(?:x|y|u|data|dataset|ds|set|loader|loss|err|l2))(?:$|_)",
    re.IGNORECASE,
)

_PHYS_TEST_EXCLUDE_RE = re.compile(
    r"^(?:t_?test(?:_?(?:stat|p|pval|res|result))?|num_?test\w*|n_?test\w*|"
    r"test_?(?:size|len|length|count|cnt|num|n|path|dir|file|fname|filename|name))$",
    re.IGNORECASE,
)

_PHYS_VAL_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|u_?val|v_?val|sol_?val|field_?val|x_?valid|y_?valid|u_?valid|"
    r"val_?(?:x|y|u|v|sol|field|df|data|dataset|ds|set|loader|dl|dataloader|idx|indices|split|"
    r"l2|rel_?l2|mse|mae|rmse|r2|loss|losses|err|error|res|residual|acc|accuracy|f1|auc|score|scores|"
    r"metric|metrics|fidelity|energy|pred|preds|results?|dict|avg|mean|best)|"
    r"valid_?(?:x|y|u|df|data|dataset|ds|set|loader|dl|dataloader|l2|mse|mae|rmse|loss|err|acc|score|metric)|"
    r"dev_?(?:x|y|u|data|dataset|ds|set|loader|loss|err|acc|score)|"
    r"(?:l2|rel_?l2|mse|mae|rmse|loss|err|error|acc|score|metric|best|min|max)_?(?:val|valid|validation|dev))(?:$|_)",
    re.IGNORECASE,
)

_PHYS_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|u_?train|v_?train|sol_?train|field_?train|x_?tr|y_?tr|u_?tr|"
    r"train_?(?:x|y|u|v|sol|field|df|data|dataset|ds|set|loader|dl|dataloader|idx|indices|split|"
    r"l2|mse|mae|rmse|loss|err|acc|score|features|labels|samples|snapshots|spectra|flux)|"
    r"tr_?(?:x|y|u|df|data|dataset|ds|idx|indices|snapshots)|dtrain)(?:$|_)",
    re.IGNORECASE,
)

_VAL_ALIAS_TARGET_RE = re.compile(
    r"^(?:val|valid|validation|dev|x_?val|y_?val|u_?val|x_?valid|y_?valid|u_?valid|"
    r"val_?(?:x|y|u|sol|field|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"valid_?(?:x|y|u|sol|field|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"dev_?(?:x|y|u|df|data|dataset|ds|set|loader|dl|dataloader))$",
    re.IGNORECASE,
)

_TEST_ALIAS_SOURCE_RE = re.compile(
    r"^(?:test|x_?test|y_?test|u_?test|x_?te|y_?te|u_?te|"
    r"test_?(?:x|y|u|sol|field|df|data|dataset|ds|set|files?|paths?|split|loader|dl|dataloader|idx|indices)|"
    r"holdout_?(?:x|y|u|df|data|dataset|ds|set|loader|dl|files?))$",
    re.IGNORECASE,
)

_EVAL_SPLIT_CALL_NAME_RE = re.compile(
    r"^(?:(?:run|do)_)?(?:eval\w*|validate\w*|val_[a-z0-9_]+|test\w*|infer\w*|predict\w*|compute_?(?:error|loss|l2|metrics?))$",
    re.IGNORECASE,
)
_SPLIT_KW_NAMES: frozenset[str] = frozenset(
    {"split", "mode", "phase", "subset", "partition", "stage", "data_split", "dataset_split", "eval_split"}
)
_TEST_SPLIT_LITERALS: frozenset[str] = frozenset({"test", "testing", "holdout", "heldout", "held_out"})
_VAL_SPLIT_LITERALS: frozenset[str] = frozenset({"val", "valid", "validation", "dev"})
_TRAIN_SPLIT_LITERALS: frozenset[str] = frozenset({"train", "training"})

_EXPLICIT_CKPT_SAVE_CALLS: frozenset[str] = frozenset(
    {
        "save_checkpoint",
        "save_best",
        "save_ckpt",
        "save_model",
        "save_weights",
        "save_pretrained",
        "save_state",
        "save_best_model",
        "save_best_checkpoint",
        "write_checkpoint",
        "tree_serialise_leaves",
        "deepcopy",
        "state_dict",
    }
)
_SAVE_CALLS: frozenset[str] = _EXPLICIT_CKPT_SAVE_CALLS | frozenset({"save", "savez", "dump"})
_NON_CKPT_SAVE_RECEIVERS: frozenset[str] = frozenset({"plt", "matplotlib", "fig", "figure", "img", "image", "pil", "im"})
_CKPT_SAVE_RECEIVERS: frozenset[str] = frozenset(
    {"torch", "trainer", "self.trainer", "accelerator", "model", "self.model", "net", "self.net", "checkpoints", "orbax", "eqx"}
)
_CKPT_ARG_HINT_RE = re.compile(
    r"(?:state_?dict|model|weights|wts|ckpt|checkpoint|params|theta|net|module|pinn|fno|vqc)",
    re.IGNORECASE,
)

_IS_BEST_VAR_RE = re.compile(r"(?:^|[._])(?:is_?best(?:_[a-z0-9]+)?|save_?best|best_?flag|improved)$", re.IGNORECASE)
_IS_BEST_KW_RE = re.compile(r"^(?:is_?best|save_?best|best|is_?best_?model|best_?only)$", re.IGNORECASE)

_BEST_MODEL_TARGET_RE = re.compile(
    r"(?:^|[._])(?:best_?(?:model|weights|wts|state|state_dict|ckpt|checkpoint|params|theta|net|pinn|fno|vqc)|"
    r"opt_?(?:params|theta|weights)|patience|early_?stop\w*|no_?improve\w*|counter)$",
    re.IGNORECASE,
)
_PINN_LOSS_WEIGHT_RE = re.compile(
    r"(?:^|[._])(?:lambda_?(?:pde|bc|ic|data|phys|res|u|f)|w_?(?:pde|bc|ic|data|phys|res)|"
    r"loss_?weights?|pde_?weight|bc_?weight|ic_?weight|phys_?weight|alpha_?pde|beta_?bc)$",
    re.IGNORECASE,
)
_BEST_SCALAR_TARGET_RE = re.compile(
    r"(?:^|[._])(?:(?:best|min|max|lowest|highest)(?:_[a-z0-9]+){0,2}_?"
    r"(?:l2|rel_?l2|mse|mae|rmse|r2|loss|err|error|res|residual|acc|accuracy|f1|auc|score|metric|fidelity|energy|test|te)|"
    r"(?:test_?|te_?)?(?:l2|rel_?l2|mse|mae|rmse|loss|err|error|acc|score|metric|fidelity)_?(?:best|min|max)|"
    r"best_?(?:test|te)(?:_?[a-z0-9]+)?)$",
    re.IGNORECASE,
)
_BEST_SCALAR_DISQUALIFY_RE = re.compile(
    r"(?:^|[._])(?:val|valid|validation|dev|train|tr|epoch|ep|step|iter|idx|index)(?:$|[._])",
    re.IGNORECASE,
)
_MAX_MIN_FUNCS: frozenset[str] = frozenset({"max", "min", "maximum", "minimum", "fmax", "fmin"})
_SCHEDULER_OBJ_RE = re.compile(r"(?:sched|scheduler|lr_?sched)", re.IGNORECASE)
_EARLY_STOP_CALL_RE = re.compile(r"(?:early_?stop\w*)", re.IGNORECASE)
_TRAIN_CALL_RE = re.compile(r"^(?:train|train_?epoch|train_?step|train_?one_?epoch|fit_?epoch|update_?step|pinn_?step)$", re.IGNORECASE)
_NON_METRIC_COND_VAR_RE = re.compile(
    r"^(?:i|j|k|idx|index|step|batch_?idx|iter|count|cnt|n|num_?\w*|.*_?(?:path|file|dir|fname|filename))$",
    re.IGNORECASE,
)
_DICT_KEY_LOOP_VAR_RE = re.compile(r"^(?:k|key|keys|metric|metric_?name|name|col|field|tag)$", re.IGNORECASE)


def _call_eval_split(call: ast.Call) -> str:
    cname = _get_call_name(call)
    if not cname or cname in _ALL_SPLIT_FUNCS or not _EVAL_SPLIT_CALL_NAME_RE.match(cname):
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


_NON_DATA_SUBSCRIPT_BASE_RE = re.compile(
    r"(?:^|[._])(?:stats?_?(?:file|dict|log)?|saver|log|logs|logger|history|hist|cfg|config|"
    r"args|opts|options|summary|report|record|records|tracker|meter|metrics?_?(?:dict|file|log)?|"
    r"results?_?(?:dict|file|log)?|json|file|files|path|paths|dir|dirs|folder|plot|fig|color|"
    r"label|labels|name|names|title|header|column|env|agent)(?:$|[._])",
    re.IGNORECASE,
)


def _expr_has_split_subscript(node: ast.AST, split_token: str) -> bool:
    st = split_token.lower()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
            sv = sub.slice.value.strip().lower()
            base_full = _get_full_attr_name(sub.value)
            if base_full and _NON_DATA_SUBSCRIPT_BASE_RE.search(base_full):
                continue
            if st == "test" and sv in _TEST_SPLIT_LITERALS:
                return True
            if st == "val" and sv in _VAL_SPLIT_LITERALS:
                return True
            if st == "train" and sv in _TRAIN_SPLIT_LITERALS:
                return True
    return False


def _is_string_format_expr(node: ast.AST) -> bool:
    if isinstance(node, (ast.JoinedStr, ast.Constant)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            return True
    if isinstance(node, ast.Call) and _get_call_name(node) in ("format", "join", "str", "repr"):
        return True
    return False


def _expr_refs_train(node: ast.AST, train_vars: set[str]) -> bool:
    if _expr_has_split_subscript(node, "train"):
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_eval_split(sub) == "train":
            return True
    for n in _collect_names(node):
        if n in train_vars or _PHYS_TRAIN_VAR_RE.search(n):
            return True
    for full, attr in _collect_attrs(node):
        if full in train_vars or (full.startswith("self.") and _PHYS_TRAIN_VAR_RE.search(attr)):
            return True
    return False


def _expr_refs_val(
    node: ast.AST,
    val_vars: set[str],
    test_vars: dict[str, str],
    *,
    ignore_slice_bounds: bool = False,
) -> bool:
    if _expr_has_split_subscript(node, "val"):
        return True
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _call_eval_split(sub) == "val":
            return True
    names = _collect_names_outside_slices(node) if ignore_slice_bounds else _collect_names(node)
    for n in names:
        if n in val_vars:
            return True
        if _PHYS_VAL_VAR_RE.search(n) and n not in test_vars:
            return True
    for full, attr in _collect_attrs(node, ignore_slice_bounds=ignore_slice_bounds):
        if full in val_vars:
            return True
        if _PHYS_VAL_VAR_RE.search(attr) and full not in test_vars:
            return True
    return False


def _expr_refs_test(
    node: ast.AST,
    test_vars: dict[str, str],
    train_vars: set[str],
    val_vars: set[str],
    *,
    ignore_slice_bounds: bool = False,
) -> list[str]:
    hits: list[str] = []
    if _expr_has_split_subscript(node, "test"):
        hits.append("data['test']")
    names = _collect_names_outside_slices(node) if ignore_slice_bounds else _collect_names(node)
    for n in names:
        if _PHYS_TEST_EXCLUDE_RE.match(n):
            continue
        if n in test_vars:
            hits.append(n)
        elif _PHYS_TEST_VAR_RE.search(n) and n not in train_vars and n not in val_vars:
            hits.append(n)
    for full, attr in _collect_attrs(node, ignore_slice_bounds=ignore_slice_bounds):
        if _PHYS_TEST_EXCLUDE_RE.match(attr):
            continue
        if full in test_vars:
            hits.append(full)
        elif full.startswith("self.") and _PHYS_TEST_VAR_RE.search(attr) and full not in train_vars and full not in val_vars:
            hits.append(full)

    def _visit_calls(n: ast.AST) -> None:
        if ignore_slice_bounds and isinstance(n, ast.Slice):
            return
        if isinstance(n, ast.Call) and _call_eval_split(n) == "test":
            if not _expr_refs_train(n, train_vars) and not _expr_refs_val(n, val_vars, test_vars):
                hits.append(f"{_get_call_name(n)}(split='test')")
        for ch in ast.iter_child_nodes(n):
            _visit_calls(ch)

    _visit_calls(node)
    return sorted(set(hits))


def _is_ckpt_save_call(call: ast.Call) -> bool:
    cn = _get_call_name(call)
    if cn in _EXPLICIT_CKPT_SAVE_CALLS:
        return True
    if cn not in ("save", "savez", "dump"):
        return False
    rv = _get_full_attr_name(call.func.value).lower() if isinstance(call.func, ast.Attribute) else ""
    rv_top = rv.split(".", 1)[0] if rv else ""
    if rv in _NON_CKPT_SAVE_RECEIVERS or rv_top in _NON_CKPT_SAVE_RECEIVERS:
        return False
    if cn == "dump" and any(k in rv for k in ("json", "yaml", "toml")):
        return False
    if rv in _CKPT_SAVE_RECEIVERS or rv_top in ("torch", "trainer", "accelerator", "orbax", "eqx", "flax"):
        return True
    arg_toks = _collect_names_and_attrs(call)
    return any(_CKPT_ARG_HINT_RE.search(t) for t in arg_toks)


def _is_best_scalar_target(name: str) -> bool:
    if not name:
        return False
    if _BEST_MODEL_TARGET_RE.search(name):
        return False
    if _PHYS_VAL_VAR_RE.search(name) or _PHYS_TRAIN_VAR_RE.search(name):
        return False
    if _BEST_SCALAR_DISQUALIFY_RE.search(name):
        return False
    return bool(_BEST_SCALAR_TARGET_RE.search(name))


def _non_best_test_refs(
    node: ast.AST,
    test_tainted: dict[str, str],
    train_tainted: set[str],
    val_tainted: set[str],
    test_best_flags: set[str],
    *,
    exclude_targets: set[str] | None = None,
) -> list[str]:
    excl = exclude_targets or set()
    hits = _expr_refs_test(node, test_tainted, train_tainted, val_tainted, ignore_slice_bounds=True)
    out: list[str] = []
    for h in hits:
        if h in excl or _NON_METRIC_COND_VAR_RE.match(h):
            continue
        if h not in test_best_flags and _is_best_scalar_target(h):
            continue
        out.append(h)
    return out


def _cond_is_numeric_metric_cmp(cond_node: ast.AST, cond_test_vars: Sequence[str]) -> bool:
    for sub in ast.walk(cond_node):
        if isinstance(sub, ast.Call) and _get_call_name(sub) in (
            "exists",
            "isfile",
            "isdir",
            "is_file",
            "is_dir",
            "endswith",
            "startswith",
        ):
            return False
    metric_vars = [v for v in cond_test_vars if not _NON_METRIC_COND_VAR_RE.match(v)]
    if not metric_vars:
        return False
    for sub in ast.walk(cond_node):
        if isinstance(sub, ast.Compare):
            if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
                if not any(isinstance(c, ast.Constant) and isinstance(c.value, str) for c in sub.comparators):
                    return True
    return False


def _stmts_have_training_activity(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, ast.If):
            if _is_constant_false(st.test):
                if _stmts_have_training_activity(st.orelse):
                    return True
                continue
            if _is_constant_true(st.test):
                if _stmts_have_training_activity(st.body):
                    return True
                continue
            if _stmts_have_training_activity(st.body) or _stmts_have_training_activity(st.orelse):
                return True
        elif isinstance(st, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            if _stmts_have_training_activity(st.body):
                return True
        for call in _direct_calls_in_stmt(st):
            cn = _get_call_name(call)
            if cn in ("backward", "zero_grad", "step_and_cost", "apply_updates", "value_and_grad", "grad"):
                return True
            if cn in ("step", "update") and isinstance(call.func, ast.Attribute):
                rv = _get_full_attr_name(call.func.value).lower()
                if any(k in rv for k in ("opt", "optimizer", "scaler", "adam", "sgd", "lbfgs", "tx")):
                    return True
            if cn == "train" and not (call.args and _is_constant_false(call.args[0])):
                return True
            if _TRAIN_CALL_RE.match(cn):
                return True
    return False


def _body_does_model_or_weight_selection(
    stmts: list[ast.stmt],
    *,
    cond_node: ast.AST | None = None,
    cond_test_vars: Sequence[str] = (),
) -> tuple[bool, str]:
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Call):
                cn = _get_call_name(sub)
                if cn in _SAVE_CALLS:
                    if cn in ("save", "savez", "dump") and not _is_ckpt_save_call(sub):
                        continue
                    return True, f"{_get_full_attr_name(sub.func) or cn}()"
                if _EARLY_STOP_CALL_RE.search(cn):
                    return True, f"{cn}()"
            elif isinstance(sub, ast.Assign):
                for t in _extract_assign_targets(sub.targets):
                    if _BEST_MODEL_TARGET_RE.search(t):
                        return True, f"assign:{t}"
                    if _PINN_LOSS_WEIGHT_RE.search(t):
                        return True, f"pinn_weight_tune:{t}"
            elif isinstance(sub, ast.AugAssign):
                t_lbl = _get_full_attr_name(sub.target)
                if _BEST_MODEL_TARGET_RE.search(t_lbl):
                    return True, f"update:{t_lbl}"
                if _PINN_LOSS_WEIGHT_RE.search(t_lbl):
                    return True, f"pinn_weight_tune:{t_lbl}"
            elif isinstance(sub, ast.Break):
                if cond_node is None or _cond_is_numeric_metric_cmp(cond_node, cond_test_vars):
                    return True, "early_stop_break"
    return False, ""


# --- PHY-002 Part B: Pre-Split Scaling / Background / SVD-POD / Dataset.__init__ ---

_PHYS_STATEFUL_PREPROCS: frozenset[str] = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "UnitGaussianNormalizer",
        "GaussianNormalizer",
        "RangeNormalizer",
        "PCA",
        "TruncatedSVD",
        "IncrementalPCA",
        "KernelPCA",
        "FastICA",
        "NMF",
    }
)
_SVD_FUNCS: frozenset[str] = frozenset({"svd", "svds", "randomized_svd"})
_BG_SUB_FUNCS: frozenset[str] = frozenset(
    {
        "subtract_background",
        "background_subtract",
        "continuum_normalize",
        "normalize_continuum",
        "global_normalize",
        "normalize_dataset",
        "remove_continuum",
    }
)
_FIT_GUARD_VAR_RE = re.compile(
    r"^(?:is_?train(?:ing)?|train(?:ing)?|is_?fit|fit_?scaler|do_?fit|split|mode|phase|subset|stage|scaler|normalizer|pca)$",
    re.IGNORECASE,
)


def _call_is_per_sample_axis(call: ast.Call) -> bool:
    """Return True if a reduction call (`mean`/`std`/`min`/`max`/`median`) explicitly reduces ONLY
    non-sample axes (e.g., `axis=-1`, `axis=1`, `axis=(1, 2)`, `dim=-1`) so it does NOT leak across samples!"""
    axis_node: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg in ("axis", "dim"):
            axis_node = kw.value
            break
    if axis_node is None and len(call.args) >= 2:
        # Handle `np.mean(u, -1)` or `u.mean(1)`? Wait: for method `u.mean(1)`, args[0] is axis!
        if isinstance(call.func, ast.Attribute) and _get_call_name(call) in ("mean", "nanmean", "std", "nanstd", "min", "nanmin", "max", "nanmax", "median", "nanmedian"):
            rv = _get_full_attr_name(call.func.value).lower()
            if rv in ("np", "numpy", "jnp", "jax.numpy", "torch"):
                axis_node = call.args[1]
    elif axis_node is None and len(call.args) == 1 and isinstance(call.func, ast.Attribute):
        rv = _get_full_attr_name(call.func.value).lower()
        if rv not in ("np", "numpy", "jnp", "jax.numpy", "torch"):
            axis_node = call.args[0]

    if axis_node is None:
        return False

    def _axis_val(n: ast.AST) -> int | None:
        v = _eval_real_literal(n)
        if v is not None and v == int(v):
            return int(v)
        return None

    av = _axis_val(axis_node)
    if av is not None:
        return av != 0
    if isinstance(axis_node, (ast.Tuple, ast.List)) and axis_node.elts:
        vals = [_axis_val(e) for e in axis_node.elts]
        if all(v is not None for v in vals) and 0 not in vals:
            return True
    return False


def _is_global_stat_call(call: ast.Call, names_set: frozenset[str]) -> bool:
    cn = _get_call_name(call).lower()
    if cn not in names_set:
        return False
    return not _call_is_per_sample_axis(call)


def _detect_manual_global_physics_norm(
    expr: ast.AST,
    global_stat_vars: dict[str, tuple[str, int]],
) -> tuple[bool, str, set[str]]:
    """Detect global z-score, min-max, or median/mean background subtraction across full dataset."""
    # 1. `(u - u.mean()) / u.std()` or `(u - mu) / sigma` or `(u - u.min()) / (u.max() - u.min())`
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        l_calls = [n for n in ast.walk(expr.left) if isinstance(n, ast.Call)]
        r_calls = [n for n in ast.walk(expr.right) if isinstance(n, ast.Call)]
        l_has_mean = any(_is_global_stat_call(c, frozenset({"mean", "nanmean", "median", "nanmedian"})) for c in l_calls)
        r_has_std = any(_is_global_stat_call(c, frozenset({"std", "nanstd"})) for c in r_calls)
        if l_has_mean and r_has_std:
            return True, "manual_global_zscore", _collect_names(expr)
        l_has_min = any(_is_global_stat_call(c, frozenset({"min", "nanmin"})) for c in l_calls)
        r_has_max = any(_is_global_stat_call(c, frozenset({"max", "nanmax"})) for c in r_calls)
        r_has_min = any(_is_global_stat_call(c, frozenset({"min", "nanmin"})) for c in r_calls)
        if l_has_min and r_has_max and r_has_min:
            return True, "manual_global_minmax", _collect_names(expr)
        # Two-step `mu = u.mean(axis=0); sigma = u.std(axis=0); u_norm = (u - mu) / sigma`
        l_names = _collect_names(expr.left)
        r_names = _collect_names(expr.right)
        l_stat = any(global_stat_vars.get(n, ("", 0))[0] in ("mean", "min", "median") for n in l_names)
        r_stat = any(global_stat_vars.get(n, ("", 0))[0] in ("std", "max", "range") for n in r_names)
        if l_stat and r_stat:
            return True, "manual_global_scaling_vars", l_names | r_names

    # 2. Global background / continuum subtraction: `flux = flux - np.median(flux, axis=0)` or `flux / np.median(flux, axis=0)`
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Sub, ast.Div)):
        r_calls = [n for n in ast.walk(expr.right) if isinstance(n, ast.Call)]
        if any(_is_global_stat_call(c, frozenset({"median", "nanmedian", "mean", "nanmean"})) for c in r_calls):
            # Require `axis=0` or explicit background/continuum/spectrum/flux/field context to avoid scalar centering FPs
            has_axis0 = False
            for c in r_calls:
                for kw in c.keywords:
                    if kw.arg in ("axis", "dim") and _eval_real_literal(kw.value) == 0.0:
                        has_axis0 = True
            names_low = {n.lower() for n in _collect_names(expr)}
            has_bg_ctx = any(
                any(k in n for k in ("flux", "spec", "spectra", "bg", "background", "continuum", "signal", "field", "u_", "snapshot"))
                for n in names_low
            )
            if has_axis0 or has_bg_ctx:
                return True, "global_background_or_continuum_norm", _collect_names(expr)

    return False, "", set()


@dataclass(frozen=True)
class _PresplitCallableLeak:
    name: str
    kind: str  # "class" or "function"
    mechanism: str
    fit_line: int


def _scan_callable_for_presplit_phys_leak(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    parent_map: dict[ast.AST, ast.AST],
) -> tuple[str, int] | None:
    """Detect unconditional pre-split scaling / SVD / background norm inside `Dataset.__init__` or loader helper."""
    local_preprocs: dict[str, str] = {}
    local_stats: dict[str, tuple[str, int]] = {}
    found: tuple[str, int] | None = None
    split_seen = False

    def _is_guard_if(st: ast.If) -> bool:
        for sub in ast.walk(st.test):
            if isinstance(sub, ast.Name) and _FIT_GUARD_VAR_RE.match(sub.id):
                return True
            if isinstance(sub, ast.Attribute) and _FIT_GUARD_VAR_RE.match(sub.attr):
                return True
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value.strip().lower() in (_TRAIN_SPLIT_LITERALS | _VAL_SPLIT_LITERALS | _TEST_SPLIT_LITERALS):
                    return True
        return False

    def _walk(stmts: list[ast.stmt], *, guarded: bool) -> None:
        nonlocal found, split_seen
        for st in stmts:
            if found is not None or split_seen:
                return
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.If):
                if _is_constant_false(st.test):
                    _walk(st.orelse, guarded=guarded)
                    continue
                if _is_constant_true(st.test):
                    _walk(st.body, guarded=guarded)
                    continue

            lineno = getattr(st, "lineno", 1)
            for call in _direct_calls_in_stmt(st):
                cn = _get_call_name(call)
                if cn in _ALL_SPLIT_FUNCS:
                    split_seen = True
                    return
                if not guarded and not _is_inside_pipeline(parent_map, call):
                    if cn in ("fit", "fit_transform") and isinstance(call.func, ast.Attribute):
                        recv = call.func.value
                        t_cls = ""
                        if isinstance(recv, ast.Call) and _get_call_name(recv) in _PHYS_STATEFUL_PREPROCS:
                            t_cls = _get_call_name(recv)
                        elif isinstance(recv, ast.Name):
                            t_cls = local_preprocs.get(recv.id, "")
                        else:
                            t_cls = local_preprocs.get(_get_self_attr_key(recv), "")
                        if t_cls and call.args:
                            a0_names = _collect_names_and_attrs(call.args[0])
                            if not any(_PHYS_TRAIN_VAR_RE.search(n) for n in a0_names):
                                found = (t_cls, getattr(call, "lineno", lineno))
                                return
                    elif cn in _SVD_FUNCS and call.args:
                        a0_names = _collect_names_and_attrs(call.args[0])
                        if not any(_PHYS_TRAIN_VAR_RE.search(n) for n in a0_names):
                            found = (f"SVD/POD ({cn})", getattr(call, "lineno", lineno))
                            return
                    elif cn in _BG_SUB_FUNCS and call.args:
                        a0_names = _collect_names_and_attrs(call.args[0])
                        if not any(_PHYS_TRAIN_VAR_RE.search(n) for n in a0_names):
                            found = (cn, getattr(call, "lineno", lineno))
                            return

            if isinstance(st, ast.Assign):
                tgts = _extract_assign_targets(list(st.targets))
                if isinstance(st.value, ast.Call):
                    vc = _get_call_name(st.value)
                    if vc in _PHYS_STATEFUL_PREPROCS and not _is_inside_pipeline(parent_map, st.value):
                        for t in tgts:
                            local_preprocs[t] = vc
                    elif not guarded and _is_global_stat_call(st.value, frozenset({"mean", "nanmean"})):
                        for t in tgts:
                            local_stats[t] = ("mean", lineno)
                    elif not guarded and _is_global_stat_call(st.value, frozenset({"std", "nanstd"})):
                        for t in tgts:
                            local_stats[t] = ("std", lineno)
                    elif not guarded and _is_global_stat_call(st.value, frozenset({"min", "nanmin"})):
                        for t in tgts:
                            local_stats[t] = ("min", lineno)
                    elif not guarded and _is_global_stat_call(st.value, frozenset({"max", "nanmax"})):
                        for t in tgts:
                            local_stats[t] = ("max", lineno)
                if not guarded:
                    is_mn, mech, used_names = _detect_manual_global_physics_norm(st.value, local_stats)
                    if is_mn and not any(_PHYS_TRAIN_VAR_RE.search(n) for n in used_names):
                        found = (mech, lineno)
                        return

            if isinstance(st, ast.If):
                ng = guarded or _is_guard_if(st)
                _walk(st.body, guarded=ng)
                if found is not None or split_seen:
                    return
                _walk(st.orelse, guarded=ng)
            elif isinstance(st, (ast.For, ast.While, ast.With)):
                _walk(st.body, guarded=guarded)

    _walk(fn_node.body, guarded=False)
    return found


def _collect_presplit_callables(tree: ast.Module, parent_map: dict[ast.AST, ast.AST]) -> dict[str, _PresplitCallableLeak]:
    out: dict[str, _PresplitCallableLeak] = {}
    for st in tree.body:
        if isinstance(st, ast.ClassDef):
            for item in st.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    hit = _scan_callable_for_presplit_phys_leak(item, parent_map)
                    if hit is not None:
                        out[st.name] = _PresplitCallableLeak(st.name, "class", hit[0], hit[1])
        elif isinstance(st, ast.FunctionDef):
            hit = _scan_callable_for_presplit_phys_leak(st, parent_map)
            if hit is not None:
                out[st.name] = _PresplitCallableLeak(st.name, "function", hit[0], hit[1])
    return out


def _call_site_is_train_scoped(call: ast.Call, train_vars: set[str]) -> bool:
    for arg in call.args:
        if _expr_refs_train(arg, train_vars):
            return True
    for kw in call.keywords:
        if _expr_refs_train(kw.value, train_vars):
            return True
        ka = (kw.arg or "").lower()
        if ka in ("train", "is_train", "training", "fit", "fit_scaler") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            return True
        if ka in ("normalize", "scale", "standardize") and _is_constant_false(kw.value):
            return True
        if ka in _SPLIT_KW_NAMES and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            if kw.value.value.strip().lower() in (_TRAIN_SPLIT_LITERALS | _VAL_SPLIT_LITERALS | _TEST_SPLIT_LITERALS):
                return True
        if ka in ("scaler", "normalizer", "mean", "std") and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
            return True
    return False


# --- PHY-002 Part C: Narrow, Strict 0-FP Inverse Crime ---

_INVERSE_SCRIPT_CTX_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:inverse|inverse_?problem|inverse_?solve\w*|reconstruct\w*|tomograph\w*|"
    r"deconvolv\w*|deconvolution|data_?assimilation|tikhonov|landweber|fwi|adjoint_?solve\w*|invert_?field)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_INVERSE_EXEMPT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:mms|manufactured_?solution\w*|manufactured|convergence_?order|convergence_?rate|"
    r"convergence_?test|order_?of_?accuracy|analytic_?verif\w*|analytical_?solution|exact_?solution_?test|"
    r"unit_?test|unittest|pytest|verify_?adjoint|adjoint_?test|dot_?product_?test|grad_?check|gradcheck|"
    r"finite_?diff_?check|noiseless_?sanity|sanity_?check|exact_?recovery_?test)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_NOISE_PRESENT_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:normal|randn|poisson|laplace|multivariate_?normal|add_?noise|corrupt\w*|perturb\w*|"
    r"noise|noise_?level|sigma_?noise|snr|snr_?db|awgn|gaussian_?noise|shot_?noise|measurement_?error|"
    r"obs_?err|obs_?sigma|obs_?noise|noisy|white_?noise)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_DIFF_GRID_OR_OP_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:fine_?grid|coarse_?grid|grid_?fine|grid_?coarse|mesh_?fine|mesh_?coarse|"
    r"fine_?mesh|coarse_?mesh|n_?fine|n_?coarse|forward_?fine|forward_?coarse|forward_?exact|"
    r"exact_?forward|high_?res|low_?res|downsample|coarsen|subgrid|interp1d|interpn|griddata)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_FORWARD_OP_NAME_RE = re.compile(
    r"(?:forward|fwd|simulate|sim_?obs|observe|measure|project|radon|convolve|pde_?solve|solve_?forward|apply_?op|forward_?model|forward_?op)",
    re.IGNORECASE,
)
_TRUE_STATE_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?true|u_?true|m_?true|f_?true|k_?true|q_?true|rho_?true|vel_?true|true_?(?:x|u|m|model|field|image|signal|state|param|source)|"
    r"gt|ground_?truth|phantom|exact_?(?:x|u|sol|source|field|model))(?:$|_)",
    re.IGNORECASE,
)
_INVERSE_SOLVER_NAME_RE = re.compile(
    r"(?:inverse|invert|reconstruct|deconvolve|tikhonov|landweber|lstsq|least_?squares|minimize|"
    r"cg|gmres|lbfgs|assimilate|kalman|enks|map_?estimate|solve_?inverse|tomo_?solve|fwi_?solve)",
    re.IGNORECASE,
)


def _check_narrow_inverse_crime(tree: ast.Module, doc: CodeDocument, emit_fn: Any) -> None:
    """Narrow, strictly 0-FP Inverse Crime detector (P1 HIGH)."""
    fname = Path(doc.path).name
    haystack = f"{fname}\n{doc.source}"
    if not _INVERSE_SCRIPT_CTX_RE.search(haystack):
        return
    if _INVERSE_EXEMPT_RE.search(haystack):
        return
    if _NOISE_PRESENT_RE.search(doc.source):
        return
    if _DIFF_GRID_OR_OP_RE.search(doc.source):
        return

    live_nodes = _walk_live_nodes(tree)

    # Track synthetic noiseless observations: `y_obs = forward_model(x_true, grid)` or `y_obs = A @ x_true`
    # Maps obs_var -> (op_name, grid_or_extra_args, lineno)
    synth_obs: dict[str, tuple[str, set[str], int]] = {}

    for node in live_nodes:
        if not isinstance(node, ast.Assign):
            continue
        tgts = _extract_assign_targets(list(node.targets))
        if not tgts:
            continue
        val = node.value
        lineno = getattr(node, "lineno", 1)

        if isinstance(val, ast.Call):
            fn_name = _get_full_attr_name(val.func) or _get_call_name(val)
            arg_names = _collect_names(val)
            if _FORWARD_OP_NAME_RE.search(fn_name) and any(_TRUE_STATE_VAR_RE.search(n) for n in arg_names):
                extra_args = {n for n in arg_names if not _TRUE_STATE_VAR_RE.search(n)}
                for t in tgts:
                    synth_obs[t] = (fn_name, extra_args, lineno)
            elif _get_call_name(val) in ("dot", "matmul") and len(val.args) >= 2:
                a0_names = _collect_names(val.args[0])
                a1_names = _collect_names(val.args[1])
                if any(_TRUE_STATE_VAR_RE.search(n) for n in a1_names) and a0_names:
                    op = sorted(a0_names)[0]
                    for t in tgts:
                        synth_obs[t] = (op, set(), lineno)
        elif isinstance(val, ast.BinOp) and isinstance(val.op, ast.MatMult):
            l_names = _collect_names(val.left)
            r_names = _collect_names(val.right)
            if l_names and any(_TRUE_STATE_VAR_RE.search(n) for n in r_names):
                op = sorted(l_names)[0]
                for t in tgts:
                    synth_obs[t] = (op, set(), lineno)

    if not synth_obs:
        return

    # Track helper objective / inverse-solver functions that invoke the exact same `op_name`
    obs_referencing_funcs: dict[str, tuple[str, str, int]] = {}
    op_calling_funcs: dict[str, set[str]] = {}
    for node in live_nodes:
        if isinstance(node, ast.FunctionDef):
            fn_names = _collect_names_and_attrs(node)
            for obs_var, (op_name, extra_args, obs_line) in synth_obs.items():
                op_leaf = op_name.split(".")[-1]
                if op_leaf in fn_names:
                    op_calling_funcs.setdefault(node.name, set()).add(op_leaf)
                if obs_var in fn_names and op_leaf in fn_names:
                    if not extra_args or bool(extra_args & fn_names):
                        obs_referencing_funcs[node.name] = (obs_var, op_name, obs_line)

    # Check inverse solver calls receiving both `y_obs` AND identical `op_name` (or objective/helper using both)
    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        cn = _get_call_name(node)
        full_cn = _get_full_attr_name(node.func)
        if not (_INVERSE_SOLVER_NAME_RE.search(cn) or _INVERSE_SOLVER_NAME_RE.search(full_cn)):
            continue
        call_names = _collect_names_and_attrs(node)
        cline = getattr(node, "lineno", 1)

        # Direct call: `solve_inverse(y_obs, forward_model, grid)`, `lstsq(A, y_obs)`, or helper `reconstruct(y_obs, grid)` calling `forward_model`
        for obs_var, (op_name, extra_args, obs_line) in synth_obs.items():
            op_leaf = op_name.split(".")[-1]
            same_op = (op_leaf in call_names) or (op_leaf in op_calling_funcs.get(cn, set()))
            if obs_var in call_names and same_op:
                if not extra_args or bool(extra_args & call_names):
                    emit_fn(
                        "HIGH",
                        "P1",
                        "Inverse crime: noiseless synthetic data inverted with identical forward operator/grid",
                        (
                            f"Observation `{obs_var}` generated noiselessly via `{op_name}` at "
                            f"{doc.format_location(obs_line)} is passed directly with the identical "
                            f"operator/grid into `{full_cn or cn}()` at {doc.format_location(cline)}."
                        ),
                        cline,
                        {
                            "pattern": "inverse_crime_noiseless_same_operator",
                            "obs_var": obs_var,
                            "operator": op_name,
                            "solver": full_cn or cn,
                            "obs_line": obs_line,
                        },
                    )
                    return

        # Indirect via objective function or lambda: `minimize(loss_fn, x0)` or `minimize(lambda x: norm(fwd(x, grid) - y_obs), x0)`
        for fn_ref, (obs_var, op_name, obs_line) in obs_referencing_funcs.items():
            if fn_ref in call_names:
                emit_fn(
                    "HIGH",
                    "P1",
                    "Inverse crime: noiseless synthetic data inverted via objective using identical forward model",
                    (
                        f"Inverse solver `{full_cn or cn}()` at {doc.format_location(cline)} minimizes "
                        f"`{fn_ref}` using noiseless `{obs_var}` and the identical forward operator `{op_name}`."
                    ),
                    cline,
                    {
                        "pattern": "inverse_crime_noiseless_same_operator",
                        "obs_var": obs_var,
                        "operator": op_name,
                        "solver": full_cn or cn,
                        "objective": fn_ref,
                        "obs_line": obs_line,
                    },
                )
                return


