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


def check_phy002_code(doc: CodeDocument) -> list[Alert]:
    """PHY-002 Code AST check:
      - Part A: PINN / Neural Operator / QML test-set model/checkpoint/weight selection & cherry-picking
      - Part B: Pre-split global scaling, background subtraction, SVD/PCA/POD, and Dataset.__init__ leakage
      - Part C: Narrow, strict 0-FP Inverse Crime
    """
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(
        severity: str,
        priority: str,
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
    ) -> None:
        pat = str(evidence.get("pattern", ""))
        key = ("PHY-002", lineno, pat)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="PHY-002",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    presplit_callables = _collect_presplit_callables(tree, parent_map)
    live_nodes_all = _walk_live_nodes(tree)
    splitter_vars: set[str] = set()
    has_rl_env_reset = False
    has_rl_env_step = False
    has_rl_agent_cue = False
    has_supervised_split_or_loader = False

    for n in live_nodes_all:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            if _get_call_name(n.value) in _ALL_SPLIT_FUNCS:
                splitter_vars.update(_extract_assign_targets(list(n.targets)))
        if isinstance(n, ast.Call):
            cn = _get_call_name(n)
            full_c = _get_full_attr_name(n.func).lower()
            if cn in _ALL_SPLIT_FUNCS or cn in ("DataLoader", "TensorDataset", "ConcatDataset", "Subset"):
                has_supervised_split_or_loader = True
            if cn == "reset" and ("env" in full_c):
                has_rl_env_reset = True
            elif cn == "step" and ("env" in full_c):
                has_rl_env_step = True
            elif cn in ("act", "select_action", "choose_action", "remember", "replay") and any(
                k in full_c for k in ("agent", "policy", "dqn", "ppo", "buffer", "memory")
            ):
                has_rl_agent_cue = True
        elif isinstance(n, ast.Name):
            if re.match(
                r"^(?:x_?test|y_?test|u_?test|test_?(?:loader|dataloader|dl|dataset|ds|data|set|x|y|u)|val_?loader|train_?loader)$",
                n.id,
                re.IGNORECASE,
            ):
                has_supervised_split_or_loader = True
        elif isinstance(n, ast.Attribute) and n.attr in ("epsilon", "replay_buffer", "action_space", "observation_space"):
            has_rl_agent_cue = True

    # Pure RL environment rollout script (e.g. RL-QAS / VQSD / SYK optimizing a fixed Hamiltonian
    # via env.reset()/env.step() with NO supervised dataset/DataLoader/split) -> shield Part A!
    is_pure_rl_env_rollout = (
        has_rl_env_reset
        and has_rl_env_step
        and (has_rl_agent_cue or bool(re.search(r"\b(?:gym|gymnasium|dqn|ppo|reinforce|q_?learning|replay_?buffer|agent_?test)\b", doc.source, re.IGNORECASE)))
        and not has_supervised_split_or_loader
    )

    # Track whether P0 checkpoint selection fired inside a given scope so we can collapse redundant P1 cherry-picks
    p0_ckpt_scopes: set[int] = set()

    def _is_actual_split_call(call: ast.Call) -> bool:
        cn = _get_call_name(call)
        if cn in ("train_test_split", "random_split", "cross_val_score", "cross_validate", "cross_val_predict", "train_valid_test_split"):
            return True
        if cn == "split" and isinstance(call.func, ast.Attribute):
            rv = _get_full_attr_name(call.func.value).split(".", 1)[0]
            if rv in splitter_vars or re.search(r"(?:kf|kfold|skf|gkf|cv|splitter|gss|sss|tscv)", rv, re.IGNORECASE):
                return True
        return False

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        test_best_flags: set[str],
        preprocessors: dict[str, str],
        fitted_presplit_objs: dict[str, tuple[str, int]],
        presplit_vars: dict[str, tuple[str, int]],
        global_stat_vars: dict[str, tuple[str, int]],
        split_seen_line: int | None,
        in_loop: bool = False,
        in_train_epoch_loop: bool = False,
        in_val_gated_if: bool = False,
        in_flagged_test_if: bool = False,
        in_dict_key_loop: bool = False,
        scope_id: int = 0,
    ) -> int | None:
        def _resolve_preproc(call: ast.Call) -> str:
            if not isinstance(call.func, ast.Attribute):
                return ""
            recv = call.func.value
            if isinstance(recv, ast.Call) and _get_call_name(recv) in _PHYS_STATEFUL_PREPROCS:
                return _get_call_name(recv)
            if isinstance(recv, ast.Name):
                return preprocessors.get(recv.id, "")
            return preprocessors.get(_get_self_attr_key(recv), "")

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        test_best_flags=test_best_flags,
                        preprocessors=preprocessors,
                        fitted_presplit_objs=fitted_presplit_objs,
                        presplit_vars=presplit_vars,
                        global_stat_vars=global_stat_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                        in_dict_key_loop=in_dict_key_loop,
                        scope_id=scope_id,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        test_best_flags=test_best_flags,
                        preprocessors=preprocessors,
                        fitted_presplit_objs=fitted_presplit_objs,
                        presplit_vars=presplit_vars,
                        global_stat_vars=global_stat_vars,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        in_train_epoch_loop=in_train_epoch_loop,
                        in_val_gated_if=in_val_gated_if,
                        in_flagged_test_if=in_flagged_test_if,
                        in_dict_key_loop=in_dict_key_loop,
                        scope_id=scope_id,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_low = stmt.name.lower()
                fn_test = dict(test_tainted)
                fn_val = set(val_tainted)
                fn_train = set(train_tainted)
                for a in stmt.args.args:
                    if _PHYS_TEST_VAR_RE.search(a.arg) and not _PHYS_TEST_EXCLUDE_RE.match(a.arg):
                        fn_test[a.arg] = f"arg:{a.arg}"
                    elif _PHYS_TRAIN_VAR_RE.search(a.arg):
                        fn_train.add(a.arg)
                    elif _PHYS_VAL_VAR_RE.search(a.arg):
                        fn_val.add(a.arg)

                # HPO / PINN weight-tuning / Optuna objective evaluating test split
                is_hpo = any(a.arg == "trial" for a in stmt.args.args) or fn_low in (
                    "objective",
                    "hpo_objective",
                    "tune_objective",
                    "tune_pinn",
                    "loss_weight_objective",
                )
                if is_hpo:
                    fn_hits = _expr_refs_test(stmt, fn_test, fn_train, fn_val)
                    if fn_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test split evaluated inside hyperparameter / PINN weight optimization objective",
                            (
                                f"Optimization objective `{stmt.name}()` at {doc.format_location(stmt.lineno)} "
                                f"evaluates test-tainted variable(s) ({', '.join(fn_hits)}), leaking test data into tuning."
                            ),
                            stmt.lineno,
                            {"pattern": "hpo_test_leakage", "function": stmt.name, "test_vars": fn_hits},
                        )

                _analyze_block(
                    stmt.body,
                    test_tainted=fn_test,
                    val_tainted=fn_val,
                    train_tainted=fn_train,
                    test_best_flags=set(),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=None,
                    in_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                    in_dict_key_loop=False,
                    scope_id=id(stmt),
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=None,
                    in_loop=False,
                    in_train_epoch_loop=False,
                    in_val_gated_if=False,
                    in_flagged_test_if=False,
                    in_dict_key_loop=False,
                    scope_id=id(stmt),
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # --- Assignments ---
            raw_targets: list[ast.expr] = []
            assign_targets: list[str] = []
            assign_value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                raw_targets = list(stmt.targets)
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raw_targets = [stmt.target]
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value

            if assign_value is not None:
                # Part A1: `val = test` / `u_val = u_test` / `val_loader = test_loader` aliasing
                def _check_val_alias(tgt_name: str, rhs: ast.expr) -> None:
                    if _is_string_format_expr(rhs):
                        return
                    src_names = _collect_names_outside_slices(rhs)
                    if _expr_refs_train(rhs, train_tainted):
                        return
                    src_te = [
                        n
                        for n in src_names
                        if not _PHYS_TEST_EXCLUDE_RE.match(n)
                        and (n in test_tainted or _TEST_ALIAS_SOURCE_RE.match(n))
                    ]
                    if _expr_has_split_subscript(rhs, "test"):
                        src_te.append("data['test']")
                    if not src_te:
                        return
                    if tgt_name.lower() == "val":
                        if in_dict_key_loop:
                            return
                        is_direct = (
                            (isinstance(rhs, ast.Name) and (rhs.id in test_tainted or bool(_TEST_ALIAS_SOURCE_RE.match(rhs.id))))
                            or _expr_has_split_subscript(rhs, "test")
                        )
                        if not is_direct:
                            return
                    test_tainted[tgt_name] = f"alias_of:{src_te[0]}"
                    val_tainted.discard(tgt_name)
                    _emit(
                        "CRITICAL",
                        "P0",
                        "Validation split aliased directly to test split (`val = test`)",
                        (
                            f"Validation variable `{tgt_name}` is assigned directly from test split "
                            f"`{src_te[0]}` at {doc.format_location(lineno)}, collapsing validation and test."
                        ),
                        lineno,
                        {"pattern": "val_equals_test_alias", "target": tgt_name, "source": src_te[0]},
                    )

                if len(raw_targets) == 1 and isinstance(raw_targets[0], ast.Name):
                    if _VAL_ALIAS_TARGET_RE.match(raw_targets[0].id):
                        _check_val_alias(raw_targets[0].id, assign_value)
                elif (
                    len(raw_targets) == 1
                    and isinstance(raw_targets[0], (ast.Tuple, ast.List))
                    and isinstance(assign_value, (ast.Tuple, ast.List))
                ):
                    for te_n, ve_n in zip(raw_targets[0].elts, assign_value.elts):
                        if isinstance(te_n, ast.Name) and _VAL_ALIAS_TARGET_RE.match(te_n.id):
                            _check_val_alias(te_n.id, ve_n)

                # Part B1: Manual train/test slicing of a pre-split normalized/SVD variable (`u_train = u_norm[:n]; u_test = u_norm[n:]`)
                if any(_PHYS_TRAIN_VAR_RE.search(t) or _PHYS_TEST_VAR_RE.search(t) for t in assign_targets):
                    has_slice = any(isinstance(sub, ast.Slice) for sub in ast.walk(assign_value))
                    if has_slice:
                        rhs_names = _collect_names_outside_slices(assign_value)
                        for pv in sorted(rhs_names & set(presplit_vars.keys())):
                            mech, pline = presplit_vars[pv]
                            _emit(
                                "CRITICAL",
                                "P0",
                                f"Pre-split physics preprocessing (`{mech}`) leaks into train/test slice",
                                (
                                    f"Globally processed `{pv}` (from `{mech}` at {doc.format_location(pline)}) "
                                    f"is sliced into `{', '.join(assign_targets)}` at {doc.format_location(lineno)}, "
                                    "leaking test statistics/modes into training."
                                ),
                                lineno,
                                {"pattern": "presplit_physics_preprocessing", "mechanism": mech, "var": pv, "fit_line": pline},
                            )
                        if split_seen_line is None:
                            split_seen_line = lineno

                # Part B2: Track preprocessors, global stats, SVD/POD, background norm, Dataset.__init__
                if isinstance(assign_value, ast.Call):
                    vc = _get_call_name(assign_value)
                    if vc in _PHYS_STATEFUL_PREPROCS and not _is_inside_pipeline(parent_map, assign_value):
                        for t in assign_targets:
                            preprocessors[t] = vc
                    elif vc in presplit_callables and split_seen_line is None and not in_loop and not _call_site_is_train_scoped(assign_value, train_tainted):
                        fc = presplit_callables[vc]
                        for t in assign_targets:
                            presplit_vars[t] = (f"{fc.name}.__init__ ({fc.mechanism})" if fc.kind == "class" else f"{fc.name}() ({fc.mechanism})", lineno)
                    elif vc in _SVD_FUNCS and split_seen_line is None and not in_loop and assign_value.args:
                        a0 = assign_value.args[0]
                        if not _expr_refs_train(a0, train_tainted):
                            for t in assign_targets:
                                presplit_vars[t] = (f"SVD/POD ({vc})", lineno)
                            for base_n in _collect_names(a0):
                                if not _PHYS_TRAIN_VAR_RE.search(base_n):
                                    presplit_vars.setdefault(base_n, (f"SVD/POD ({vc})", lineno))
                    elif vc in _BG_SUB_FUNCS and split_seen_line is None and not in_loop and assign_value.args:
                        if not _expr_refs_train(assign_value.args[0], train_tainted):
                            for t in assign_targets:
                                presplit_vars[t] = (vc, lineno)
                    elif split_seen_line is None and not in_loop:
                        if _is_global_stat_call(assign_value, frozenset({"mean", "nanmean"})) and not _expr_refs_train(assign_value, train_tainted):
                            for t in assign_targets:
                                global_stat_vars[t] = ("mean", lineno)
                        elif _is_global_stat_call(assign_value, frozenset({"median", "nanmedian"})) and not _expr_refs_train(assign_value, train_tainted):
                            for t in assign_targets:
                                global_stat_vars[t] = ("median", lineno)
                        elif _is_global_stat_call(assign_value, frozenset({"std", "nanstd"})) and not _expr_refs_train(assign_value, train_tainted):
                            for t in assign_targets:
                                global_stat_vars[t] = ("std", lineno)
                        elif _is_global_stat_call(assign_value, frozenset({"min", "nanmin"})) and not _expr_refs_train(assign_value, train_tainted):
                            for t in assign_targets:
                                global_stat_vars[t] = ("min", lineno)
                        elif _is_global_stat_call(assign_value, frozenset({"max", "nanmax"})) and not _expr_refs_train(assign_value, train_tainted):
                            for t in assign_targets:
                                global_stat_vars[t] = ("max", lineno)

                # Track `range = u_max - u_min` for two-step min-max
                if isinstance(assign_value, ast.BinOp) and isinstance(assign_value.op, ast.Sub) and split_seen_line is None:
                    rnames = _collect_names(assign_value)
                    if any(global_stat_vars.get(n, ("", 0))[0] == "max" for n in rnames) and any(
                        global_stat_vars.get(n, ("", 0))[0] == "min" for n in rnames
                    ):
                        for t in assign_targets:
                            global_stat_vars[t] = ("range", lineno)

                # Track manual global scaling / background subtraction before split
                if split_seen_line is None and not in_loop:
                    is_mn, mech, used_names = _detect_manual_global_physics_norm(assign_value, global_stat_vars)
                    if is_mn and not any(_PHYS_TRAIN_VAR_RE.search(n) or n in train_tainted for n in used_names):
                        for t in assign_targets:
                            presplit_vars[t] = (mech, lineno)

                # Propagate `presplit_vars` through projections/wrappers (`coeffs = U @ Vh`, `ds = TensorDataset(u_norm, y)`)
                if split_seen_line is None and presplit_vars:
                    rhs_n = _collect_names(assign_value)
                    for pv in rhs_n & set(presplit_vars.keys()):
                        for t in assign_targets:
                            if not _PHYS_TRAIN_VAR_RE.search(t) and not _PHYS_TEST_VAR_RE.search(t):
                                presplit_vars.setdefault(t, presplit_vars[pv])
                        break

                # Part A2: Pure best-epoch test error cherry-picking via `best_test_l2 = min(best_test_l2, test_l2)`
                if (
                    in_train_epoch_loop
                    and not in_val_gated_if
                    and isinstance(assign_value, ast.Call)
                    and _get_call_name(assign_value) in _MAX_MIN_FUNCS
                ):
                    t_labels = _extract_assign_target_labels(raw_targets)
                    best_tgts = [t for t in t_labels if _is_best_scalar_target(t)]
                    if best_tgts:
                        if not _expr_refs_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True) and not _expr_refs_train(assign_value, train_tainted):
                            nb_te = _non_best_test_refs(
                                assign_value,
                                test_tainted,
                                train_tainted,
                                val_tainted,
                                test_best_flags,
                                exclude_targets=set(best_tgts),
                            )
                            if nb_te:
                                fn_lbl = _get_full_attr_name(assign_value.func) or _get_call_name(assign_value)
                                _emit(
                                    "HIGH",
                                    "P1",
                                    "Best-epoch test error cherry-picked inside physics training loop",
                                    (
                                        f"`{best_tgts[0]} = {fn_lbl}(...)` at {doc.format_location(lineno)} "
                                        f"tracks the best epoch directly on test error/metric ({', '.join(nb_te)}) "
                                        "without validation gating."
                                    ),
                                    lineno,
                                    {
                                        "pattern": "best_epoch_test_cherry_pick",
                                        "target": best_tgts[0],
                                        "test_vars": nb_te,
                                        "scope_id": scope_id,
                                    },
                                )

                # Part A3: Propagate test / val / train taint and two-step `is_best` flags
                is_split_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _ALL_SPLIT_FUNCS
                if isinstance(assign_value, ast.Constant):
                    for t in assign_targets:
                        if t in test_best_flags:
                            test_best_flags.discard(t)
                            test_tainted.pop(t, None)
                elif not is_split_rhs and not _is_string_format_expr(assign_value):
                    rhs_te = _expr_refs_test(assign_value, test_tainted, train_tainted, val_tainted, ignore_slice_bounds=True)
                    rhs_tr = _expr_refs_train(assign_value, train_tainted)
                    rhs_va = _expr_refs_val(assign_value, val_tainted, test_tainted, ignore_slice_bounds=True)
                    is_cmp_flag = isinstance(assign_value, (ast.Compare, ast.BoolOp, ast.IfExp)) or (
                        isinstance(assign_value, ast.Name) and assign_value.id in test_best_flags
                    )
                    if rhs_te and not rhs_tr and not rhs_va:
                        eff_te = (
                            _non_best_test_refs(assign_value, test_tainted, train_tainted, val_tainted, test_best_flags)
                            if is_cmp_flag
                            else rhs_te
                        )
                        if eff_te:
                            for t in assign_targets:
                                if not _PHYS_TRAIN_VAR_RE.search(t) and not _PHYS_VAL_VAR_RE.search(t) and not _PHYS_TEST_EXCLUDE_RE.match(t):
                                    if is_cmp_flag or _IS_BEST_VAR_RE.match(t):
                                        test_tainted[t] = f"best_flag_from:{eff_te[0]}"
                                        test_best_flags.add(t)
                                    else:
                                        test_tainted[t] = f"derived_from:{rhs_te[0]}"
                                        test_best_flags.discard(t)
                                    val_tainted.discard(t)
                    elif rhs_va:
                        for t in assign_targets:
                            test_tainted.pop(t, None)
                            test_best_flags.discard(t)
                            if not rhs_te:
                                val_tainted.add(t)
                    elif rhs_tr and not rhs_te:
                        for t in assign_targets:
                            test_tainted.pop(t, None)
                            test_best_flags.discard(t)
                            train_tainted.add(t)

            # --- Inspect direct calls in statement ---
            for call in _direct_calls_in_stmt(stmt):
                cn = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # B3. Stateful preprocessor `.fit` / `.fit_transform` / `.transform`
                if cn in ("fit", "fit_transform", "transform") and not _is_inside_pipeline(parent_map, call):
                    t_cls = _resolve_preproc(call)
                    recv_key = ""
                    if isinstance(call.func, ast.Attribute):
                        if isinstance(call.func.value, ast.Name):
                            recv_key = call.func.value.id
                        else:
                            recv_key = _get_self_attr_key(call.func.value)
                    arg0 = call.args[0] if call.args else None
                    arg0_tr = _expr_refs_train(arg0, train_tainted) if arg0 is not None else False
                    arg0_te = _expr_refs_test(arg0, test_tainted, train_tainted, val_tainted) if arg0 is not None else []

                    if t_cls and cn in ("fit", "fit_transform"):
                        if arg0_te and not arg0_tr:
                            _emit(
                                "CRITICAL",
                                "P0",
                                f"Preprocessor `{t_cls}` fitted directly on test data",
                                f"`{t_cls}.{cn}()` at {doc.format_location(cline)} fits on test-tainted {', '.join(arg0_te)}.",
                                cline,
                                {"pattern": "direct_test_fit", "transformer": t_cls, "test_vars": arg0_te},
                            )
                        elif split_seen_line is None and not arg0_tr and not in_loop:
                            for t in assign_targets:
                                presplit_vars[t] = (t_cls, cline)
                                if cn == "fit":
                                    fitted_presplit_objs[t] = (t_cls, cline)
                            if cn == "fit" and recv_key:
                                fitted_presplit_objs[recv_key] = (t_cls, cline)
                    elif cn == "transform" and recv_key in fitted_presplit_objs and (arg0_tr or arg0_te):
                        f_cls, f_line = fitted_presplit_objs[recv_key]
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Pre-split `{f_cls}` fitted on full dataset before train/test split",
                            (
                                f"`{f_cls}.fit()` at {doc.format_location(f_line)} was fitted on the full dataset "
                                f"prior to splitting and then applied to split data at {doc.format_location(cline)}."
                            ),
                            cline,
                            {"pattern": "presplit_physics_preprocessing", "mechanism": f_cls, "fit_line": f_line},
                        )

                # B4. Actual split boundary check against `presplit_vars`!
                if _is_actual_split_call(call):
                    if split_seen_line is None:
                        split_seen_line = cline
                    call_names = _collect_names(call)
                    for pv in sorted(call_names & set(presplit_vars.keys())):
                        mech, pline = presplit_vars[pv]
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Pre-split physics preprocessing (`{mech}`) leaks across `{cn}()`",
                            (
                                f"Variable `{pv}` underwent global `{mech}` at {doc.format_location(pline)} "
                                f"BEFORE `{cn}()` at {doc.format_location(cline)}, leaking test statistics/modes into training."
                            ),
                            cline,
                            {"pattern": "presplit_physics_preprocessing", "mechanism": mech, "var": pv, "fit_line": pline, "splitter": cn},
                        )

                # A4. ConcatDataset mixing train & test
                if cn in ("ConcatDataset", "ChainDataset", "concatenate_datasets"):
                    if _expr_refs_train(call, train_tainted):
                        te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
                        if te_h:
                            _emit(
                                "CRITICAL",
                                "P0",
                                f"`{cn}` mixes test dataset into training dataset",
                                f"`{cn}()` at {doc.format_location(cline)} combines train and test splits ({', '.join(te_h)}).",
                                cline,
                                {"pattern": "concat_dataset_train_test", "test_vars": te_h},
                            )

                # A5. `.fit(..., eval_set/validation_data/val_dataloaders=test)` / Lightning callbacks
                if cn == "fit":
                    for kw in call.keywords:
                        if kw.arg in ("val_dataloaders", "eval_set", "validation_data", "valid_sets"):
                            te_h = _expr_refs_test(kw.value, test_tainted, train_tainted, val_tainted)
                            if te_h:
                                _emit(
                                    "CRITICAL",
                                    "P0",
                                    f"Test split passed to `{kw.arg}` in `.fit()`",
                                    f"Test-tainted {', '.join(te_h)} passed to `{kw.arg}=` at {doc.format_location(cline)}.",
                                    cline,
                                    {"pattern": f"fit_{kw.arg}_test", "test_vars": te_h},
                                )
                elif cn in ("ModelCheckpoint", "EarlyStopping"):
                    for kw in call.keywords:
                        if kw.arg == "monitor" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mon = kw.value.value.strip().lower()
                            if re.match(r"^test(?:[/_.\-]|$)", mon) or "/test" in mon or "_test" in mon:
                                _emit(
                                    "CRITICAL",
                                    "P0",
                                    f"`{cn}` monitors test metric `{kw.value.value}`",
                                    f"`{cn}(monitor='{kw.value.value}')` at {doc.format_location(cline)} selects models on test.",
                                    cline,
                                    {"pattern": "monitor_test_metric", "monitor": kw.value.value},
                                )
                elif cn == "step" and isinstance(call.func, ast.Attribute) and call.args:
                    rv = _get_full_attr_name(call.func.value)
                    if _SCHEDULER_OBJ_RE.search(rv):
                        te_h = _expr_refs_test(call.args[0], test_tainted, train_tainted, val_tainted)
                        if te_h:
                            _emit(
                                "CRITICAL",
                                "P0",
                                f"LR scheduler stepped on test metric (`{rv}.step()`)",
                                f"`{rv}.step()` uses test-tainted {', '.join(te_h)} at {doc.format_location(cline)}.",
                                cline,
                                {"pattern": "scheduler_step_test", "test_vars": te_h},
                            )
                elif _EARLY_STOP_CALL_RE.search(cn) and (call.args or call.keywords):
                    te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
                    if te_h:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Early stopping driven by test metric (`{cn}()`)",
                            f"`{cn}()` receives test-tainted {', '.join(te_h)} at {doc.format_location(cline)}.",
                            cline,
                            {"pattern": "early_stopping_test", "test_vars": te_h},
                        )

                # A6. Direct optimization (`minimize(..., args=(X_test, ...))`, `opt.step(lambda p: loss(p, u_test), p)`, `value_and_grad`)
                if cn in ("minimize", "least_squares", "step_and_cost") or (
                    cn == "step"
                    and isinstance(call.func, ast.Attribute)
                    and call.args
                    and not _SCHEDULER_OBJ_RE.search(_get_full_attr_name(call.func.value))
                    and any(k in _get_full_attr_name(call.func.value).lower() for k in ("opt", "optimizer", "adam", "gd", "qng", "spsa"))
                ):
                    te_h = _expr_refs_test(call, test_tainted, train_tainted, val_tainted)
                    if te_h and not _expr_refs_train(call, train_tainted) and not _expr_refs_val(call, val_tainted, test_tainted):
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Optimizer `{cn}()` optimizes parameters directly on test split",
                            f"`{cn}()` at {doc.format_location(cline)} directly evaluates test-tainted {', '.join(te_h)} during parameter optimization.",
                            cline,
                            {"pattern": "direct_optimize_on_test", "func": cn, "test_vars": te_h},
                        )

                # A7. Unwrapped `save_checkpoint(..., is_best=is_best)` / `save_checkpoint(state, is_best)`
                if not in_flagged_test_if and not in_val_gated_if and _is_ckpt_save_call(call):
                    sel_hits: list[str] = []
                    sel_desc = ""
                    for kw in call.keywords:
                        if kw.arg and _IS_BEST_KW_RE.match(kw.arg):
                            if not _expr_refs_val(kw.value, val_tainted, test_tainted, ignore_slice_bounds=True):
                                kw_te = _non_best_test_refs(kw.value, test_tainted, train_tainted, val_tainted, test_best_flags)
                                if kw_te:
                                    sel_hits = kw_te
                                    sel_desc = f"{kw.arg}={_get_full_attr_name(kw.value) or 'test_cmp'}"
                                    break
                    if not sel_hits:
                        for arg in call.args:
                            is_fl = (
                                (isinstance(arg, ast.Name) and arg.id in test_best_flags)
                                or (isinstance(arg, ast.Attribute) and _get_full_attr_name(arg) in test_best_flags)
                                or isinstance(arg, ast.Compare)
                            )
                            if is_fl and not _expr_refs_val(arg, val_tainted, test_tainted, ignore_slice_bounds=True):
                                arg_te = _non_best_test_refs(arg, test_tainted, train_tainted, val_tainted, test_best_flags)
                                if arg_te:
                                    sel_hits = arg_te
                                    sel_desc = _get_full_attr_name(arg) or "test_cmp"
                                    break
                    if sel_hits:
                        p0_ckpt_scopes.add(scope_id)
                        clbl = _get_full_attr_name(call.func) or cn
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test metric gates checkpoint saving / model selection",
                            (
                                f"`{clbl}({sel_desc})` at {doc.format_location(cline)} saves best "
                                f"model/parameters using test-tainted selection flag ({', '.join(sel_hits)})."
                            ),
                            cline,
                            {"pattern": "test_gated_checkpoint", "test_vars": sel_hits, "selection_action": f"{clbl}({sel_desc})"},
                        )

            # --- Check `if <test_metric_cond>:` ---
            if isinstance(stmt, ast.If):
                cond_te = _expr_refs_test(stmt.test, test_tainted, train_tainted, val_tainted)
                cond_va = _expr_refs_val(stmt.test, val_tainted, test_tainted)
                does_sel = False
                if cond_te and not cond_va:
                    does_sel, sel_reason = _body_does_model_or_weight_selection(
                        stmt.body, cond_node=stmt.test, cond_test_vars=cond_te
                    )
                    if does_sel:
                        p0_ckpt_scopes.add(scope_id)
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test metric gates model/checkpoint selection or PINN loss-weight tuning",
                            (
                                f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                                f"metric(s) ({', '.join(cond_te)}) to trigger `{sel_reason}`."
                            ),
                            lineno,
                            {"pattern": "test_gated_checkpoint", "test_vars": cond_te, "selection_action": sel_reason},
                        )
                    else:
                        nb_cond = _non_best_test_refs(stmt.test, test_tainted, train_tainted, val_tainted, test_best_flags)
                        is_valid_cmp = bool(nb_cond) and (
                            any(v in test_best_flags for v in nb_cond) or _cond_is_numeric_metric_cmp(stmt.test, nb_cond)
                        )
                        if is_valid_cmp:
                            # Propagate conditional `if test_l2 < best_l2: is_best = True`
                            for bs in stmt.body:
                                if isinstance(bs, ast.Assign) and _is_constant_true(bs.value):
                                    for bt in _extract_assign_targets(list(bs.targets)):
                                        if _IS_BEST_VAR_RE.match(bt):
                                            test_tainted[bt] = f"cond_best_flag:{nb_cond[0]}"
                                            test_best_flags.add(bt)
                            # Pure best-epoch test error cherry-picking inside training loop (P1 HIGH)
                            if in_train_epoch_loop and not in_val_gated_if:
                                cherry_tgt = ""
                                cherry_rhs: list[str] = []
                                for bs in stmt.body:
                                    b_tgts: list[str] = []
                                    b_val: ast.expr | None = None
                                    if isinstance(bs, ast.Assign):
                                        b_tgts = _extract_assign_target_labels(list(bs.targets))
                                        b_val = bs.value
                                    elif isinstance(bs, ast.AnnAssign) and bs.value is not None:
                                        b_tgts = _extract_assign_target_labels([bs.target])
                                        b_val = bs.value
                                    if b_val is None:
                                        continue
                                    best_bt = [t for t in b_tgts if _is_best_scalar_target(t)]
                                    if not best_bt or _expr_refs_val(b_val, val_tainted, test_tainted, ignore_slice_bounds=True):
                                        continue
                                    rhs_t = _non_best_test_refs(
                                        b_val,
                                        test_tainted,
                                        train_tainted,
                                        val_tainted,
                                        test_best_flags,
                                        exclude_targets=set(best_bt),
                                    )
                                    if rhs_t:
                                        cherry_tgt = best_bt[0]
                                        cherry_rhs = rhs_t
                                        break
                                if cherry_tgt:
                                    _emit(
                                        "HIGH",
                                        "P1",
                                        "Best-epoch test error cherry-picked inside physics training loop",
                                        (
                                            f"Conditional at {doc.format_location(lineno)} evaluates test-tainted "
                                            f"metric(s) ({', '.join(nb_cond)}) to update `{cherry_tgt}` without validation gating."
                                        ),
                                        lineno,
                                        {
                                            "pattern": "best_epoch_test_cherry_pick",
                                            "target": cherry_tgt,
                                            "test_vars": sorted(set(nb_cond) | set(cherry_rhs)),
                                            "scope_id": scope_id,
                                        },
                                    )

                body_val_gated = in_val_gated_if or (cond_va and not cond_te)
                body_flagged = in_flagged_test_if or (bool(cond_te) and not cond_va and does_sel)
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=body_val_gated,
                    in_flagged_test_if=body_flagged,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=scope_id,
                )
                _analyze_block(
                    stmt.orelse,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=scope_id,
                )
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                is_train_loop = in_train_epoch_loop or _stmts_have_training_activity(stmt.body)
                tgt_names = _collect_names(stmt.target)
                is_dk_loop = in_dict_key_loop or (len(tgt_names) == 1 and bool(_DICT_KEY_LOOP_VAR_RE.match(next(iter(tgt_names)))))
                loop_test = dict(test_tainted)
                iter_te = _expr_refs_test(stmt.iter, test_tainted, train_tainted, val_tainted)
                if iter_te and not _expr_refs_train(stmt.iter, train_tainted) and not _expr_refs_val(stmt.iter, val_tainted, test_tainted):
                    for tn in tgt_names:
                        if not _NON_METRIC_COND_VAR_RE.match(tn) and not _DICT_KEY_LOOP_VAR_RE.match(tn):
                            loop_test[tn] = f"iter:{iter_te[0]}"
                _analyze_block(
                    stmt.body,
                    test_tainted=loop_test,
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=True,
                    in_train_epoch_loop=is_train_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=is_dk_loop,
                    scope_id=id(stmt) if is_train_loop else scope_id,
                )
                continue

            if isinstance(stmt, (ast.While, ast.With, ast.AsyncWith)):
                is_tl = in_train_epoch_loop or (isinstance(stmt, ast.While) and _stmts_have_training_activity(stmt.body))
                _analyze_block(
                    stmt.body,
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    test_best_flags=set(test_best_flags),
                    preprocessors=dict(preprocessors),
                    fitted_presplit_objs=dict(fitted_presplit_objs),
                    presplit_vars=dict(presplit_vars),
                    global_stat_vars=dict(global_stat_vars),
                    split_seen_line=split_seen_line,
                    in_loop=in_loop or isinstance(stmt, ast.While),
                    in_train_epoch_loop=is_tl,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=id(stmt) if isinstance(stmt, ast.While) and is_tl else scope_id,
                )
                continue

            if isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    test_best_flags=test_best_flags,
                    preprocessors=preprocessors,
                    fitted_presplit_objs=fitted_presplit_objs,
                    presplit_vars=presplit_vars,
                    global_stat_vars=global_stat_vars,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    in_train_epoch_loop=in_train_epoch_loop,
                    in_val_gated_if=in_val_gated_if,
                    in_flagged_test_if=in_flagged_test_if,
                    in_dict_key_loop=in_dict_key_loop,
                    scope_id=scope_id,
                )
                continue

        return split_seen_line

    _analyze_block(
        tree.body,
        test_tainted={},
        val_tainted=set(),
        train_tainted=set(),
        test_best_flags=set(),
        preprocessors={},
        fitted_presplit_objs={},
        presplit_vars={},
        global_stat_vars={},
        split_seen_line=None,
        scope_id=0,
    )

    # Collapse redundant P1 cherry-pick when P0 checkpoint selection already fired in the same training loop scope
    if p0_ckpt_scopes:
        alerts = [
            a
            for a in alerts
            if not (
                a.evidence.get("pattern") == "best_epoch_test_cherry_pick"
                and a.evidence.get("scope_id") in p0_ckpt_scopes
            )
        ]

    # Shield pure RL environment rollout scripts (no supervised dataset/DataLoader/split) from Part A test-selection FPs
    if is_pure_rl_env_rollout:
        rl_part_a_patterns = {
            "test_gated_checkpoint",
            "best_epoch_test_cherry_pick",
            "val_equals_test_alias",
            "scheduler_step_test",
            "early_stopping_test",
            "hpo_test_leakage",
        }
        alerts = [a for a in alerts if a.evidence.get("pattern") not in rl_part_a_patterns]

    # Part C: Narrow, strict 0-FP Inverse Crime
    _check_narrow_inverse_crime(tree, doc, _emit)

    return alerts
