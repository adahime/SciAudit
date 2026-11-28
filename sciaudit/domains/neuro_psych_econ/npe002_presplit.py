"""Modular domain submodule `neuro_psych_econ.npe002_presplit` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_delims_outside_quotes,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    raw_cell as _ast_raw_cell,
    split_r_comment as _split_r_comment,
    stem_key as _ast_stem_key,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    _build_parent_map,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_attrs_strings,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_inside_loop,
    _is_inside_pipeline,
    _parse_matlab_statements,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    re,
)
from .npe001_splits import (
    _PY_CV_WRAPPERS,
    _PY_GROUPED_SPLITTERS,
    _PY_UNGROUPED_SPLITTERS,
    _R_SUPERVISED_HINT_RE,
)


# =============================================================================
# 5. NPE-002: Pre-Split Global Preprocessing / Filtering / PCA·ICA·CSP /
#             Factor-Score Leakage & Test-Gated Early Stopping / Selection
# =============================================================================

_NPE_SUPERVISED_PREPROCESSORS: frozenset[str] = frozenset(
    {
        "CSP",
        "SPoC",
        "Xdawn",
        "EMS",
        "SelectKBest",
        "SelectPercentile",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "TargetEncoder",
        "LinearDiscriminantAnalysis",
        "PLSRegression",
    }
)

_NPE_GLOBAL_PREPROCESSORS: frozenset[str] = _NPE_SUPERVISED_PREPROCESSORS | frozenset(
    {
        "ICA",
        "FastICA",
        "CanICA",
        "DictLearning",
        "PCA",
        "TruncatedSVD",
        "NMF",
        "FactorAnalysis",
        "FactorAnalyzer",
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "VarianceThreshold",
        "Scaler",
        "TangentSpace",
        "UnsupervisedSpatialFilter",
        "MultiNiftiMasker",
        "NiftiMapsMasker",
        "NiftiLabelsMasker",
    }
)

_PY_ALL_SPLIT_OR_CV_CALLS: frozenset[str] = _PY_UNGROUPED_SPLITTERS | _PY_GROUPED_SPLITTERS | _PY_CV_WRAPPERS

_PY_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|epochs?|ds|dataset|set|loader|dl|"
    r"auc|auroc|acc|accuracy|f1|loss|rmse|mae|r2|score|err|error|metric)|epochs?_?test|dtest|"
    r"holdout_?(?:x|y|df|data|epochs?|set|loader))(?:$|_)",
    re.IGNORECASE,
)
_PY_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|train_?(?:x|y|df|data|epochs?|ds|dataset|set|loader|dl)|"
    r"epochs?_?train|dtrain)(?:$|_)",
    re.IGNORECASE,
)
_PY_VAL_ALIAS_RE = re.compile(
    r"^(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|epochs?|ds|dataset|set|loader|dl)|"
    r"valid_?(?:x|y|df|data|epochs?|ds|dataset|set|loader|dl))$",
    re.IGNORECASE,
)
_PY_TEST_ALIAS_SRC_RE = re.compile(
    r"^(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|epochs?|ds|dataset|set|loader|dl)|"
    r"epochs?_?test|holdout_?(?:x|y|df|data|epochs?|set|loader))$",
    re.IGNORECASE,
)
_PY_BEST_VAR_RE = re.compile(
    r"(?:^|_)(?:best_?(?:score|auc|auroc|acc|accuracy|loss|f1|mae|rmse|r2|metric|model|weights|"
    r"state|ckpt|checkpoint|epoch|perf|test|val|exact|kappa)|min_?loss|max_?acc|max_?auc|max_?f1)(?:$|_)",
    re.IGNORECASE,
)
_PY_BEST_FLAG_VAR_RE = re.compile(
    r"(?:^|_)(?:is_?best|new_?best|best_?flag|improved|is_?better|should_?save|save_?best)(?:$|_)",
    re.IGNORECASE,
)
_PY_SAVE_OR_STOP_FUNCS: frozenset[str] = frozenset(
    {
        "save",
        "save_weights",
        "save_model",
        "save_checkpoint",
        "save_best",
        "save_ckpt",
        "save_pretrained",
        "save_state",
        "write_checkpoint",
        "dump",
        "deepcopy",
        "state_dict",
    }
)
_PY_EVAL_CALL_RE = re.compile(
    r"(?:^|_)(?:eval|evaluate|validate|val|test|infer|inference|score|compute_?metrics?|"
    r"eval_?epoch|test_?epoch|run_?eval|evaluate_?model|test_?model)(?:$|_)",
    re.IGNORECASE,
)
_PY_NON_METRIC_RET_RE = re.compile(
    r"^(?:_|preds?|y_?pred|y_?true|y_?hat|labels?|targets?|logits?|probs?|probabilities|"
    r"embeddings?|features?|cm|conf_?mat|confusion_?matrix|logs?|outputs?|hidden)$",
    re.IGNORECASE,
)
_PY_PER_REC_LOOP_RE = re.compile(
    r"\b(?:sub|subj|subject|part|participant|rec|recording|file|fname|path|session|run|raw)\b",
    re.IGNORECASE,
)
_PY_INIT_TRAIN_GUARD_RE = re.compile(
    r"(?:^|_)(?:is_?train|train|training|fit|fit_?scaler|fit_?transform|split|mode|phase|subset|"
    r"scaler|normalizer|transformer|stats|mean|std)(?:$|_)",
    re.IGNORECASE,
)


def _extract_assign_targets_with_attrs(targets: list[ast.expr]) -> list[str]:
    names = _extract_assign_targets(targets)
    for t in targets:
        if isinstance(t, ast.Attribute):
            names.append(t.attr)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                if isinstance(elt, ast.Attribute):
                    names.append(elt.attr)
    return names


def _eval_call_split_kind(call: ast.Call) -> str | None:
    """Return 'test' or 'val' if `call` is an evaluation helper invoked with split/mode/phase literal."""
    cn = _get_call_name(call)
    if not cn or not _PY_EVAL_CALL_RE.search(cn):
        return None
    if re.search(r"dataset|dataloader|split|subset", cn, re.I):
        return None
    for kw in call.keywords:
        if kw.arg in ("split", "mode", "phase", "subset", "stage", "partition", "eval_split", "dataset_split"):
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                v = kw.value.value.strip().lower()
                if v in ("test", "testing", "holdout", "heldout", "held_out", "eval_test"):
                    return "test"
                if v in ("val", "valid", "validation", "dev"):
                    return "val"
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            v = arg.value.strip().lower()
            if v in ("test", "testing", "holdout"):
                return "test"
            if v in ("val", "valid", "validation", "dev"):
                return "val"
    return None


def _enclosing_class_init(parent_map: dict[ast.AST, ast.AST], node: ast.AST) -> ast.ClassDef | None:
    """Return enclosing ClassDef if `node` lives inside a class `__init__` method, else None."""
    cur = parent_map.get(node)
    in_init = False
    while cur is not None:
        if isinstance(cur, ast.FunctionDef) and cur.name == "__init__":
            in_init = True
        elif isinstance(cur, ast.ClassDef) and in_init:
            return cur
        elif isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)) and not in_init:
            return None
        cur = parent_map.get(cur)
    return None


def _is_last_axis_only_norm(expr: ast.AST) -> bool:
    """Return True if all mean/std calls inside `expr` explicitly normalize along the last/time axis (-1 or 2)."""
    stat_calls = [c for c in ast.walk(expr) if isinstance(c, ast.Call) and _get_call_name(c) in ("mean", "std")]
    if not stat_calls:
        return False
    for c in stat_calls:
        axis_node: ast.expr | None = None
        for kw in c.keywords:
            if kw.arg in ("axis", "dim"):
                axis_node = kw.value
                break
        if axis_node is None and len(c.args) >= 2:
            axis_node = c.args[1]
        if axis_node is None:
            return False
        is_last = False
        if isinstance(axis_node, ast.UnaryOp) and isinstance(axis_node.op, ast.USub):
            if isinstance(axis_node.operand, ast.Constant) and axis_node.operand.value == 1:
                is_last = True
        elif isinstance(axis_node, ast.Constant) and axis_node.value in (-1, 2):
            is_last = True
        if not is_last:
            return False
    return True


def _analyze_dataset_init_scalers(
    tree: ast.AST,
    parent_map: dict[ast.AST, ast.AST],
) -> dict[str, dict[str, Any]]:
    """Inspect class `__init__` methods for stateful preprocessing or global scaling."""
    scaling_classes: dict[str, dict[str, Any]] = {}

    for node in _walk_live_nodes(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        init_fn = next(
            (st for st in node.body if isinstance(st, ast.FunctionDef) and st.name == "__init__"),
            None,
        )
        if init_fn is None:
            continue

        init_nodes = _walk_live_nodes(init_fn)
        local_trs: dict[str, str] = {}
        self_trs: dict[str, str] = {}

        for sub in init_nodes:
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                cn = _get_call_name(sub.value)
                if cn in _NPE_GLOBAL_PREPROCESSORS and not _is_inside_pipeline(parent_map, sub.value):
                    for t in sub.targets:
                        if isinstance(t, ast.Name):
                            local_trs[t.id] = cn
                        elif isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            self_trs[f"self.{t.attr}"] = cn

        def _is_init_train_guarded(target_n: ast.AST) -> bool:
            cur = parent_map.get(target_n)
            while cur is not None and cur is not init_fn:
                if isinstance(cur, ast.If):
                    test_toks = _collect_names_attrs_strings(cur.test)
                    if any(_PY_INIT_TRAIN_GUARD_RE.search(t) for t in test_toks):
                        return True
                cur = parent_map.get(cur)
            return False

        def _in_init_loop(target_n: ast.AST) -> bool:
            cur = parent_map.get(target_n)
            while cur is not None and cur is not init_fn:
                if isinstance(cur, (ast.For, ast.AsyncFor, ast.While)):
                    return True
                cur = parent_map.get(cur)
            return False

        found: dict[str, Any] | None = None
        for sub in init_nodes:
            if _is_inside_pipeline(parent_map, sub) or _in_init_loop(sub):
                continue
            fit_line = getattr(sub, "lineno", getattr(init_fn, "lineno", 1))

            # Pattern 1: Stateful preprocessor .fit() / .fit_transform()
            if isinstance(sub, ast.Call) and _get_call_name(sub) in ("fit", "fit_transform") and isinstance(sub.func, ast.Attribute):
                recv = sub.func.value
                tr_cls: str | None = None
                if isinstance(recv, ast.Name) and recv.id in local_trs:
                    tr_cls = local_trs[recv.id]
                elif isinstance(recv, ast.Attribute) and isinstance(recv.value, ast.Name) and recv.value.id == "self":
                    tr_cls = self_trs.get(f"self.{recv.attr}")
                elif isinstance(recv, ast.Call) and _get_call_name(recv) in _NPE_GLOBAL_PREPROCESSORS:
                    tr_cls = _get_call_name(recv)
                if tr_cls is not None and sub.args and not _arg_looks_like_train_slice(sub.args[0]):
                    guarded = _is_init_train_guarded(sub)
                    is_sup = tr_cls in _NPE_SUPERVISED_PREPROCESSORS or tr_cls in (
                        "ICA", "FastICA", "CanICA", "FactorAnalysis", "FactorAnalyzer", "TangentSpace",
                    )
                    cand = {"init_fit_line": fit_line, "transformer": tr_cls, "train_guarded": guarded, "is_sup_tr": is_sup}
                    if found is None or (found["train_guarded"] and not guarded):
                        found = cand

            # Pattern 2: Manual global z-score inside __init__: (X - X.mean(axis=0)) / X.std(axis=0) or zscore(X)
            elif isinstance(sub, ast.Assign):
                if isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, ast.Div):
                    calls_in_val = [_get_call_name(c) for c in ast.walk(sub.value) if isinstance(c, ast.Call)]
                    if "mean" in calls_in_val and "std" in calls_in_val and not _is_last_axis_only_norm(sub.value):
                        val_toks = _collect_names_and_attrs(sub.value)
                        if not any(_PY_TRAIN_VAR_RE.search(t) for t in val_toks):
                            guarded = _is_init_train_guarded(sub)
                            cand = {"init_fit_line": fit_line, "transformer": "manual_zscore", "train_guarded": guarded, "is_sup_tr": False}
                            if found is None or (found["train_guarded"] and not guarded):
                                found = cand
                elif isinstance(sub.value, ast.Call) and _get_call_name(sub.value) == "zscore":
                    if sub.value.args and not _arg_looks_like_train_slice(sub.value.args[0]):
                        guarded = _is_init_train_guarded(sub)
                        cand = {"init_fit_line": fit_line, "transformer": "zscore", "train_guarded": guarded, "is_sup_tr": False}
                        if found is None or (found["train_guarded"] and not guarded):
                            found = cand

        if found is not None:
            scaling_classes[node.name] = found

    return scaling_classes


def _arg_looks_like_train_slice(arg: ast.AST) -> bool:
    if isinstance(arg, ast.Subscript):
        sl_toks = _collect_names(arg.slice)
        if any(re.search(r"(?:^|_)(?:tr|train|train_?idx|tr_?idx)(?:$|_)", t, re.I) for t in sl_toks):
            return True
    toks = _collect_names(arg)
    return any(_PY_TRAIN_VAR_RE.search(t) for t in toks)


def _arg_looks_like_test_var(arg: ast.AST) -> bool:
    if isinstance(arg, ast.Subscript):
        sl_toks = _collect_names(arg.slice)
        if any(re.search(r"(?:^|_)(?:te|test|test_?idx|te_?idx|holdout)(?:$|_)", t, re.I) for t in sl_toks):
            return True
    toks = _collect_names(arg)
    if any(_PY_TRAIN_VAR_RE.search(t) for t in toks):
        return False
    return any(_PY_TEST_VAR_RE.search(t) for t in toks)


def _is_in_cv_or_per_recording_loop(parent_map: dict[ast.AST, ast.AST], node: ast.AST) -> tuple[bool, bool]:
    """Return (in_cv_loop, in_per_recording_loop)."""
    in_cv = False
    in_rec = False
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, ast.For):
            iter_toks = _collect_names_attrs_strings(cur.iter)
            tgt_toks = _collect_names(cur.target)
            if "split" in iter_toks or any(
                re.search(r"fold|cv|split|gkf|skf|kf|logo", t, re.I) for t in (iter_toks | tgt_toks)
            ):
                in_cv = True
            if any(_PY_PER_REC_LOOP_RE.search(t) for t in tgt_toks) and not in_cv:
                in_rec = True
        cur = parent_map.get(cur)
    return in_cv, in_rec


def check_npe002_python(doc: CodeDocument) -> list[Alert]:
    """NPE-002 Python AST: pre-split global CSP/ICA/PCA/FactorAnalysis/Scaler, Dataset.__init__ scaling, test fit, & test early stopping."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    parent_map = _build_parent_map(tree)
    dataset_scaling_classes = _analyze_dataset_init_scalers(tree, parent_map)

    # First pass: collect transformer instances, split/CV line numbers, and supervised signals
    transformer_vars: dict[str, str] = {}
    split_cv_lines: list[int] = []
    split_cv_arg_names: set[str] = set()
    has_supervised_ml = False
    has_eog_ecg_artifact_clean = bool(
        re.search(r"\b(?:find_bads_eog|find_bads_ecg|find_bads_muscle|ica\.exclude)\b", doc.source)
    )
    test_metric_vars: set[str] = set()
    val_metric_vars: set[str] = set()

    for n in live_nodes:
        if isinstance(n, ast.Assign):
            targets = _extract_assign_targets(n.targets)
            targets_with_attrs = _extract_assign_targets_with_attrs(n.targets)
            if isinstance(n.value, ast.Call):
                cn = _get_call_name(n.value)
                if cn in _NPE_GLOBAL_PREPROCESSORS and not _is_inside_pipeline(parent_map, n.value):
                    if _enclosing_class_init(parent_map, n) is None:
                        for t in targets:
                            transformer_vars[t] = cn
                # Track metrics computed from explicit split='test' / split='val' eval calls
                eval_split = _eval_call_split_kind(n.value)
                if eval_split == "test":
                    for t in targets_with_attrs:
                        if t != "self" and not _PY_NON_METRIC_RET_RE.match(t):
                            test_metric_vars.add(t)
                elif eval_split == "val":
                    for t in targets_with_attrs:
                        if t != "self" and not _PY_NON_METRIC_RET_RE.match(t):
                            val_metric_vars.add(t)
                else:
                    # Track metrics computed from test_loader / X_test vs val_loader / X_val
                    val_toks = _collect_names_and_attrs(n.value)
                    if any(_PY_TEST_VAR_RE.search(t) for t in val_toks) and not any(
                        re.search(r"(?:^|_)val(?:id)?(?:$|_)", t, re.I) for t in val_toks
                    ):
                        for t in targets_with_attrs:
                            if re.search(r"acc|auc|f1|loss|err|score|mae|rmse|r2|metric|exact|kappa", t, re.I):
                                test_metric_vars.add(t)
                    elif any(re.search(r"(?:^|_)val(?:id)?(?:$|_)", t, re.I) for t in val_toks):
                        for t in targets_with_attrs:
                            if re.search(r"acc|auc|f1|loss|err|score|mae|rmse|r2|metric|exact|kappa", t, re.I):
                                val_metric_vars.add(t)

        if isinstance(n, ast.Call):
            cn = _get_call_name(n)
            lineno = getattr(n, "lineno", 1)
            if cn in _PY_ALL_SPLIT_OR_CV_CALLS:
                split_cv_lines.append(lineno)
                has_supervised_ml = True
                for a in n.args:
                    split_cv_arg_names.update(_collect_names(a))
                for kw in n.keywords:
                    split_cv_arg_names.update(_collect_names(kw.value))
            elif cn == "split" and isinstance(n.func, ast.Attribute):
                base_n = _get_full_attr_name(n.func.value)
                if re.search(r"(?:kf|skf|gkf|sgkf|cv|logo|lpgo|gss|sss|splitter|KFold|GroupKFold|LeaveOneGroupOut|ShuffleSplit)", base_n, re.I):
                    split_cv_lines.append(lineno)
                    has_supervised_ml = True
                    for a in n.args:
                        split_cv_arg_names.update(_collect_names(a))
            elif cn == "fit" and len(n.args) >= 2:
                # Supervised estimator.fit(X, y)
                recv = _get_full_attr_name(n.func.value) if isinstance(n.func, ast.Attribute) else ""
                if recv not in transformer_vars:
                    has_supervised_ml = True

    # Second pass (boolean flag tracking): is_best = test_acc > best_acc vs is_best = val_acc > best_val_acc
    test_best_flag_vars: set[str] = set()
    val_best_flag_vars: set[str] = set()
    for n in live_nodes:
        if isinstance(n, ast.Assign) and _is_inside_loop(parent_map, n) is not None:
            has_cmp = isinstance(n.value, ast.Compare) or (
                isinstance(n.value, ast.BoolOp) and any(isinstance(v, ast.Compare) for v in n.value.values)
            )
            if not has_cmp:
                continue
            targets_all = [t for t in _extract_assign_targets_with_attrs(n.targets) if t != "self"]
            rhs_toks = _collect_names_and_attrs(n.value)
            rhs_has_val = any(re.search(r"(?:^|_)val(?:id)?(?:$|_)", t, re.I) for t in rhs_toks) or bool(
                rhs_toks & val_metric_vars
            )
            rhs_has_test = any(_PY_TEST_VAR_RE.search(t) for t in rhs_toks) or bool(rhs_toks & test_metric_vars)
            rhs_has_best = any(_PY_BEST_VAR_RE.search(t) for t in rhs_toks) or any(
                _PY_BEST_FLAG_VAR_RE.search(t) for t in targets_all
            )
            if rhs_has_val:
                for t in targets_all:
                    val_best_flag_vars.add(t)
                    test_best_flag_vars.discard(t)
            elif rhs_has_test and rhs_has_best:
                for t in targets_all:
                    if t not in val_best_flag_vars:
                        test_best_flag_vars.add(t)

    max_split_line = max(split_cv_lines) if split_cv_lines else -1
    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    # Track transformed variables produced by pre-split fit_transform or manual global z-scoring
    presplit_candidates: list[tuple[int, str, str, set[str], bool]] = []
    # (lineno, transformer_name, kind, target_vars, is_supervised_tr)
    fitted_before_split_objs: dict[str, tuple[int, str]] = {}

    for n in live_nodes:
        lineno = getattr(n, "lineno", 1)
        if _is_inside_pipeline(parent_map, n):
            continue

        # --- Sub-pattern C1: val = test aliasing ---
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t0 = n.targets[0]
            if isinstance(t0, ast.Name) and _PY_VAL_ALIAS_RE.match(t0.id):
                if isinstance(n.value, ast.Name) and _PY_TEST_ALIAS_SRC_RE.match(n.value.id):
                    if lineno not in seen_lines:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-002",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Validation data aliased directly to held-out test data",
                                message=f"`{t0.id} = {n.value.id}` at {doc.format_location(lineno)} leaks the test set into validation/early stopping.",
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "leakage_type": "val_equals_test_alias", "target": t0.id, "source": n.value.id},
                            )
                        )
                    continue

        # --- Sub-pattern A (manual global z-scoring before split): (X - X.mean(...)) / X.std(...) ---
        if isinstance(n, ast.Assign) and has_supervised_ml and max_split_line > lineno:
            if _enclosing_class_init(parent_map, n) is None:
                in_cv, in_rec = _is_in_cv_or_per_recording_loop(parent_map, n)
                if not in_cv and not in_rec:
                    if isinstance(n.value, ast.BinOp) and isinstance(n.value.op, ast.Div):
                        calls_in_val = [_get_call_name(c) for c in ast.walk(n.value) if isinstance(c, ast.Call)]
                        if "mean" in calls_in_val and "std" in calls_in_val and not _is_last_axis_only_norm(n.value):
                            val_toks = _collect_names(n.value)
                            if not any(_PY_TRAIN_VAR_RE.search(t) for t in val_toks):
                                tgts = set(_extract_assign_targets(n.targets))
                                presplit_candidates.append((lineno, "manual_zscore", "pre_split_global_zscore", tgts, False))
                    elif isinstance(n.value, ast.Call) and _get_call_name(n.value) == "zscore":
                        if n.value.args and not _arg_looks_like_train_slice(n.value.args[0]):
                            tgts = set(_extract_assign_targets(n.targets))
                            presplit_candidates.append((lineno, "zscore", "pre_split_global_zscore", tgts, False))

        if not isinstance(n, ast.Call):
            continue

        cname = _get_call_name(n)
        in_cv, in_rec = _is_in_cv_or_per_recording_loop(parent_map, n)

        # --- Sub-pattern A2: Cross-`Dataset.__init__` Global Scaling Before Subject/Window Splitting ---
        if cname in dataset_scaling_classes and _enclosing_class_init(parent_map, n) is None:
            ds_info = dataset_scaling_classes[cname]
            train_guarded = bool(ds_info["train_guarded"])
            tr_name = str(ds_info["transformer"])
            is_sup_tr = bool(ds_info["is_sup_tr"])
            init_fit_line = int(ds_info["init_fit_line"])

            # Check instantiation kwargs for train-only / pre-fitted scaler guards
            has_split_kw_guard = False
            has_prefit_scaler_kw = False
            for kw in n.keywords:
                if kw.arg in ("is_train", "train", "training", "fit", "fit_scaler"):
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
                        has_split_kw_guard = True
                elif kw.arg in ("split", "mode", "phase", "subset", "stage"):
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        if kw.value.value.strip().lower() in ("train", "training", "val", "valid", "validation", "test", "testing"):
                            has_split_kw_guard = True
                elif kw.arg in ("scaler", "normalizer", "transformer", "mean", "std", "stats"):
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        has_prefit_scaler_kw = True

            any_arg_is_train = any(_arg_looks_like_train_slice(a) for a in n.args) or any(
                _arg_looks_like_train_slice(kw.value) for kw in n.keywords
            )
            any_arg_is_test = any(_arg_looks_like_test_var(a) for a in n.args) or any(
                _arg_looks_like_test_var(kw.value) for kw in n.keywords
            )

            # Check if instantiation is inline inside a split/CV call (e.g. random_split(EEGDataset(X), [800, 200]))
            inline_in_split = False
            cur_p = parent_map.get(n)
            while cur_p is not None:
                if isinstance(cur_p, ast.Call) and _get_call_name(cur_p) in _PY_ALL_SPLIT_OR_CV_CALLS:
                    inline_in_split = True
                    break
                cur_p = parent_map.get(cur_p)

            par = parent_map.get(n)
            lhs_tgts = set(_extract_assign_targets(par.targets)) if isinstance(par, ast.Assign) else set()
            lhs_looks_train = any(_PY_TRAIN_VAR_RE.search(t) for t in lhs_tgts)

            # Case 1: Unguarded scaling Dataset instantiated directly on test data (post-split independent refit)
            if (not train_guarded) and any_arg_is_test and not any_arg_is_train and not has_prefit_scaler_kw:
                if lineno not in seen_lines:
                    seen_lines.add(lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title=f"Dataset `{cname}.__init__` fits `{tr_name}` independently on held-out test data",
                            message=(
                                f"`{cname}(...)` at {doc.format_location(lineno)} runs unguarded `{tr_name}` fitting "
                                f"(defined at line {init_fit_line}) directly on held-out test data."
                            ),
                            file=doc.path,
                            location=doc.format_location(lineno),
                            evidence={
                                "language": "python",
                                "leakage_type": "dataset_init_direct_test_fit",
                                "dataset_class": cname,
                                "transformer": tr_name,
                                "init_fit_line": init_fit_line,
                            },
                        )
                    )
            # Case 2: Scaling Dataset instantiated on full unsplit data BEFORE split/CV!
            elif (
                has_supervised_ml
                and max_split_line > 0
                and (lineno < max_split_line or inline_in_split)
                and not in_cv
                and not in_rec
                and not any_arg_is_train
                and not lhs_looks_train
                and not has_split_kw_guard
                and not has_prefit_scaler_kw
            ):
                flows_to_split = inline_in_split or bool(lhs_tgts & split_cv_arg_names) or any(
                    re.search(r"(?:^|_)(?:full|all|raw|eeg|fmri|bold|neuro|whole)?_?(?:ds|dataset|data)$", t, re.I)
                    for t in lhs_tgts
                )
                if (not train_guarded) or flows_to_split:
                    if lineno not in seen_lines:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-002",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL" if is_sup_tr else "HIGH",
                                priority="P0" if is_sup_tr else "P1",
                                title=f"Pre-split global `{tr_name}` inside `{cname}.__init__` leaks full dataset across splits",
                                message=(
                                    f"`{cname}(...)` at {doc.format_location(lineno)} fits global `{tr_name}` inside "
                                    f"`__init__` (line {init_fit_line}) on unsplit data before train/test splitting or CV."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={
                                    "language": "python",
                                    "leakage_type": "dataset_init_presplit_scaling",
                                    "dataset_class": cname,
                                    "transformer": tr_name,
                                    "init_fit_line": init_fit_line,
                                },
                            )
                        )

        # --- Sub-pattern A & B: Transformer .fit() / .fit_transform() ---
        if cname in ("fit", "fit_transform") and isinstance(n.func, ast.Attribute):
            # Delegate class `__init__` scalers exclusively to the instantiation-aware Dataset analyzer above!
            if _enclosing_class_init(parent_map, n) is not None:
                continue
            recv = n.func.value
            tr_cls: str | None = None
            recv_name = ""
            if isinstance(recv, ast.Name) and recv.id in transformer_vars:
                tr_cls = transformer_vars[recv.id]
                recv_name = recv.id
            elif isinstance(recv, ast.Call) and _get_call_name(recv) in _NPE_GLOBAL_PREPROCESSORS:
                tr_cls = _get_call_name(recv)

            if tr_cls is not None and n.args:
                arg0 = n.args[0]

                # Sub-pattern B: Direct fit / fit_transform on X_test!
                if _arg_looks_like_test_var(arg0):
                    if lineno not in seen_lines:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-002",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Direct `{tr_cls}.{cname}()` fitted on held-out test set",
                                message=(
                                    f"`{tr_cls}.{cname}()` at {doc.format_location(lineno)} fits preprocessing/decomposition "
                                    "parameters directly on held-out test data instead of applying `.transform()` from training."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "leakage_type": "direct_test_fit", "transformer": tr_cls, "method": cname},
                            )
                        )
                    continue

                # Sub-pattern A: Pre-split global fit / fit_transform on full matrix
                if not has_supervised_ml or max_split_line <= 0:
                    continue
                if in_cv or in_rec:
                    continue
                if _arg_looks_like_train_slice(arg0):
                    continue
                # Zero-FP guard: single-recording MNE ICA artifact removal (raw.filter + ica.fit(raw) + find_bads_eog)
                arg0_names = _collect_names(arg0)
                if tr_cls == "ICA" and has_eog_ecg_artifact_clean and any(
                    re.search(r"^(?:raw|raw_\w+)$", a, re.I) for a in arg0_names
                ):
                    continue
                if lineno < max_split_line:
                    is_sup_tr = tr_cls in _NPE_SUPERVISED_PREPROCESSORS or (tr_cls in ("ICA", "FastICA", "CanICA", "FactorAnalysis", "FactorAnalyzer", "TangentSpace"))
                    if cname == "fit_transform":
                        par = parent_map.get(n)
                        tgts = set(_extract_assign_targets(par.targets)) if isinstance(par, ast.Assign) else set()
                        # Check if inline inside split call (e.g. train_test_split(PCA().fit_transform(X), y))
                        cur_p = par
                        inline_in_split = False
                        while cur_p is not None:
                            if isinstance(cur_p, ast.Call) and _get_call_name(cur_p) in _PY_ALL_SPLIT_OR_CV_CALLS:
                                inline_in_split = True
                                break
                            cur_p = parent_map.get(cur_p)
                        if inline_in_split:
                            if lineno not in seen_lines:
                                seen_lines.add(lineno)
                                alerts.append(
                                    Alert(
                                        rule_id="NPE-002",
                                        domain=DOMAIN_NAME,
                                        module=MODULE_NAME,
                                        severity="CRITICAL" if is_sup_tr else "HIGH",
                                        priority="P0" if is_sup_tr else "P1",
                                        title=f"Pre-split global `{tr_cls}.fit_transform()` leaks full dataset into CV/split",
                                        message=(
                                            f"`{tr_cls}.fit_transform()` at {doc.format_location(lineno)} fits global parameters "
                                            "on the entire dataset prior to train/test splitting or CV."
                                        ),
                                        file=doc.path,
                                        location=doc.format_location(lineno),
                                        evidence={"language": "python", "leakage_type": "presplit_global_preprocessing", "transformer": tr_cls},
                                    )
                                )
                        else:
                            presplit_candidates.append((lineno, tr_cls, "presplit_global_preprocessing", tgts, is_sup_tr))
                    else:
                        # Separate .fit(X) before split; confirm if transformed or recv_name used later
                        if recv_name:
                            fitted_before_split_objs[recv_name] = (lineno, tr_cls)
                        else:
                            # Chained `StandardScaler().fit(X)`
                            par = parent_map.get(n)
                            if isinstance(par, ast.Assign):
                                for t in _extract_assign_targets(par.targets):
                                    fitted_before_split_objs[t] = (lineno, tr_cls)

        # Separate `.transform(...)` of an object fitted before split
        if cname == "transform" and isinstance(n.func, ast.Attribute):
            if isinstance(n.func.value, ast.Name) and n.func.value.id in fitted_before_split_objs:
                fit_line, tr_cls = fitted_before_split_objs[n.func.value.id]
                if fit_line not in seen_lines and max_split_line > fit_line:
                    seen_lines.add(fit_line)
                    is_sup_tr = tr_cls in _NPE_SUPERVISED_PREPROCESSORS or tr_cls in ("ICA", "FastICA", "CanICA", "FactorAnalysis", "FactorAnalyzer", "TangentSpace")
                    alerts.append(
                        Alert(
                            rule_id="NPE-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL" if is_sup_tr else "HIGH",
                            priority="P0" if is_sup_tr else "P1",
                            title=f"Pre-split global `{tr_cls}.fit()` transformed across train/test splits",
                            message=(
                                f"`{tr_cls}.fit()` at {doc.format_location(fit_line)} was fitted on the full dataset "
                                f"before train/test split and later applied via `.transform()` at {doc.format_location(lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(fit_line),
                            evidence={"language": "python", "leakage_type": "presplit_separate_fit", "transformer": tr_cls, "transform_line": lineno},
                        )
                    )

        # --- Sub-pattern C2: validation_data=(X_test, y_test) / eval_set=[(X_test, y_test)] / valid_set=test_ds ---
        for kw in n.keywords:
            if kw.arg in ("validation_data", "eval_set", "valid_set", "valid_data", "val_data"):
                kw_toks = _collect_names(kw.value)
                if any(_PY_TEST_VAR_RE.search(t) for t in kw_toks) and not any(
                    re.search(r"(?:^|_)val(?:id)?(?:$|_)", t, re.I) for t in kw_toks
                ):
                    if lineno not in seen_lines:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-002",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Held-out test set passed to `{kw.arg}=` for validation / early stopping",
                                message=(
                                    f"`{cname}(..., {kw.arg}=...)` at {doc.format_location(lineno)} feeds held-out test data "
                                    "into training validation / early stopping / checkpoint selection."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "leakage_type": "test_validation_early_stopping", "kwarg": kw.arg},
                            )
                        )

        # --- Sub-pattern C3: scheduler.step(test_loss) / early_stopping(test_loss) ---
        if cname == "step" and isinstance(n.func, ast.Attribute):
            recv_s = _get_full_attr_name(n.func.value)
            if re.search(r"sched|lr_?sched|plateau", recv_s, re.I) and n.args:
                arg_toks = _collect_names_and_attrs(n.args[0])
                if ((arg_toks & test_metric_vars) or any(_PY_TEST_VAR_RE.search(t) for t in arg_toks)) and not (
                    (arg_toks & val_metric_vars) or any(re.search(r"(?:^|_)val(?:id)?(?:$|_)", t, re.I) for t in arg_toks)
                ):
                    if lineno not in seen_lines:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-002",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="LR scheduler stepped using held-out test metric",
                                message=f"`{recv_s}.step(...)` at {doc.format_location(lineno)} adapts learning rate using held-out test performance.",
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "leakage_type": "test_gated_scheduler"},
                            )
                        )

    # Resolve pre-split candidates: emit if their output flows into split/CV OR supervised fit
    for fit_line, tr_cls, ltype, tgts, is_sup_tr in presplit_candidates:
        if fit_line in seen_lines:
            continue
        if not tgts or (tgts & split_cv_arg_names) or any(
            re.search(r"^(?:X|X_\w+|features|data|epochs_?data|bold|eeg|factors?|scores)$", t, re.I)
            for t in tgts
        ):
            seen_lines.add(fit_line)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if is_sup_tr else "HIGH",
                    priority="P0" if is_sup_tr else "P1",
                    title=f"Pre-split global `{tr_cls}` fitted on full dataset before train/test split or CV",
                    message=(
                        f"`{tr_cls}` at {doc.format_location(fit_line)} fits global parameters across the entire dataset "
                        "before splitting or cross-validation (wrap inside `Pipeline` or fit strictly inside training folds)."
                    ),
                    file=doc.path,
                    location=doc.format_location(fit_line),
                    evidence={"language": "python", "leakage_type": ltype, "transformer": tr_cls},
                )
            )

    # --- Sub-pattern C4: Training loop test-metric-gated checkpoint / early stopping ---
    for n in live_nodes:
        if isinstance(n, ast.If):
            loop_anc = _is_inside_loop(parent_map, n)
            if loop_anc is None:
                continue
            lineno = getattr(n, "lineno", 1)
            if lineno in seen_lines:
                continue
            cond_toks = _collect_names_and_attrs(n.test)
            # Clean guard: if condition checks a validation metric or val-derived is_best flag, ALLOW!
            if (
                any(re.search(r"(?:^|_)val(?:id)?_", t, re.I) for t in cond_toks)
                or (cond_toks & val_metric_vars)
                or (cond_toks & val_best_flag_vars)
            ):
                continue
            cond_has_test_flag = bool(cond_toks & test_best_flag_vars)
            cond_has_test = any(_PY_TEST_VAR_RE.search(t) for t in cond_toks) or bool(cond_toks & test_metric_vars)
            cond_has_best = any(_PY_BEST_VAR_RE.search(t) for t in cond_toks)
            if not (cond_has_test_flag or (cond_has_test and cond_has_best)):
                continue
            # Check body performs model saving, best-weight copy, best-epoch update, or early stopping break
            body_has_action = False
            for sub in ast.walk(n):
                if isinstance(sub, ast.Call) and _get_call_name(sub) in _PY_SAVE_OR_STOP_FUNCS:
                    body_has_action = True
                    break
                if isinstance(sub, ast.Break):
                    body_has_action = True
                    break
                if isinstance(sub, ast.Assign):
                    for t in _extract_assign_targets_with_attrs(sub.targets):
                        if _PY_BEST_VAR_RE.search(t):
                            body_has_action = True
                            break
            if body_has_action:
                seen_lines.add(lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Test-set metric gates best-model checkpointing or early stopping",
                        message=(
                            f"Training-loop branch at {doc.format_location(lineno)} selects best weights / stops training "
                            "directly based on a held-out test-set metric."
                        ),
                        file=doc.path,
                        location=doc.format_location(lineno),
                        evidence={
                            "language": "python",
                            "leakage_type": "test_gated_checkpoint_flag" if cond_has_test_flag else "test_gated_checkpoint",
                            "cond_vars": sorted(cond_toks),
                        },
                    )
                )

    # --- Sub-pattern C4b: Direct save_checkpoint(..., is_best=<test_flag>) inside training loop ---
    for n in live_nodes:
        if isinstance(n, ast.Call) and _get_call_name(n) in _PY_SAVE_OR_STOP_FUNCS:
            if _is_inside_loop(parent_map, n) is None:
                continue
            lineno = getattr(n, "lineno", 1)
            if lineno in seen_lines:
                continue
            # Skip if an enclosing `if` branch already emitted an alert
            encl_if_flagged = False
            cur_p = parent_map.get(n)
            while cur_p is not None:
                if isinstance(cur_p, ast.If) and getattr(cur_p, "lineno", -1) in seen_lines:
                    encl_if_flagged = True
                    break
                cur_p = parent_map.get(cur_p)
            if encl_if_flagged:
                continue
            for kw in n.keywords:
                if kw.arg not in ("is_best", "save_best", "best", "overwrite_best"):
                    continue
                kw_toks = _collect_names_and_attrs(kw.value)
                if (
                    any(re.search(r"(?:^|_)val(?:id)?_", t, re.I) for t in kw_toks)
                    or (kw_toks & val_metric_vars)
                    or (kw_toks & val_best_flag_vars)
                ):
                    continue
                inline_test_cmp = (
                    isinstance(kw.value, ast.Compare)
                    and (any(_PY_TEST_VAR_RE.search(t) for t in kw_toks) or bool(kw_toks & test_metric_vars))
                    and any(_PY_BEST_VAR_RE.search(t) for t in kw_toks)
                )
                if (kw_toks & test_best_flag_vars) or inline_test_cmp:
                    seen_lines.add(lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Test-set `is_best` flag gates best-model checkpoint selection",
                            message=(
                                f"`{_get_call_name(n)}(..., {kw.arg}=...)` at {doc.format_location(lineno)} passes a "
                                "held-out test-derived best-model flag into checkpoint saving."
                            ),
                            file=doc.path,
                            location=doc.format_location(lineno),
                            evidence={
                                "language": "python",
                                "leakage_type": "test_gated_checkpoint_flag",
                                "func": _get_call_name(n),
                                "kwarg": kw.arg,
                                "flag_vars": sorted(kw_toks),
                            },
                        )
                    )
                    break

    # --- Sub-pattern C5: Optuna objective(trial) evaluating directly on X_test/y_test ---
    for n in live_nodes:
        if isinstance(n, ast.FunctionDef):
            arg_names = [a.arg for a in n.args.args]
            if not (n.name.lower() == "objective" or "trial" in arg_names):
                continue
            lineno = getattr(n, "lineno", 1)
            if lineno in seen_lines:
                continue
            fn_toks = _collect_names(n)
            if any(_PY_TEST_VAR_RE.search(t) for t in fn_toks) and not any(
                re.search(r"(?:^|_)val(?:id)?_", t, re.I) for t in fn_toks
            ):
                seen_lines.add(lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Hyperparameter optimization objective evaluates directly on held-out test set",
                        message=(
                            f"Objective function `{n.name}` at {doc.format_location(lineno)} optimizes hyperparameters "
                            "directly against held-out test data."
                        ),
                        file=doc.path,
                        location=doc.format_location(lineno),
                        evidence={"language": "python", "leakage_type": "test_hpo_objective", "func": n.name},
                    )
                )

    return alerts


# --- NPE-002 R ---

_R_GLOBAL_PREP_RE = re.compile(
    r"\b(?:caret::)?(preProcess|prcomp|princomp|scale|fastICA|icafast|factanal|psych::fa|psych::principal|fa)\s*\(",
    re.IGNORECASE,
)
_R_SPLIT_OR_CV_STMT_RE = re.compile(
    r"\b(?:createDataPartition|createFolds|groupKFold|initial_split|group_initial_split|"
    r"vfold_cv|group_vfold_cv|mc_cv|sample\.split|cv\.glmnet|train\s*\(|"
    r"train_?idx\s*(?:<-|=)\s*sample)\b",
    re.IGNORECASE,
)
_R_RECIPE_GUARD_RE = re.compile(r"\b(?:recipe|step_normalize|step_pca|step_scale|step_center|step_impute)\s*\(", re.I)
_R_TEST_ARG_RE = re.compile(r"\b(?:X_?test|test_?(?:df|data|mat|x|set)|te_?df)\b", re.IGNORECASE)
_R_TRAIN_ARG_RE = re.compile(r"\b(?:X_?train|train_?(?:df|data|mat|x|set)|tr_?df|\[train_?idx|\[tr_?idx)\b", re.IGNORECASE)
_R_TEST_WATCHLIST_RE = re.compile(
    r"\b(?:watchlist|valids)\s*=\s*list\s*\([^)]*(?:test|dtest|holdout)[^)]*\)|"
    r"\bvalidation_data\s*=\s*(?:list\s*\([^)]*(?:test|X_test|y_test)|test_?(?:data|df|ds|gen))",
    re.IGNORECASE,
)
_R_TEST_GATED_IF_RE = re.compile(
    r"\bif\s*\([^)]*(?:"
    r"\b(?:test_?(?:auc|auroc|acc|f1|loss|rmse|mae|r2|err|score)|te_?(?:auc|acc|f1|loss))\b[^)]*[<>]=?[^)]*\b(?:best_?\w*|min_?loss|max_?auc|max_?acc|max_?f1)\b|"
    r"\b(?:best_?\w*|min_?loss|max_?auc|max_?acc|max_?f1)\b[^)]*[<>]=?[^)]*\b(?:test_?(?:auc|auroc|acc|f1|loss|rmse|mae|r2|err|score)|te_?(?:auc|acc|f1|loss))\b"
    r")",
    re.IGNORECASE,
)
_R_VAL_EQ_TEST_RE = re.compile(
    r"^\s*(?:X_?val|y_?val|val_?(?:data|df|mat|x|y|set))\s*(?:<-|=)\s*(?:X_?test|y_?test|test_?(?:data|df|mat|x|y|set))\b",
    re.IGNORECASE,
)


def check_npe002_r(doc: CodeDocument) -> list[Alert]:
    """NPE-002 R: pre-split global prcomp/scale/preProcess/fa, direct test fit, & test early stopping."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    split_lines = [s.lineno for s in stmts if _R_SPLIT_OR_CV_STMT_RE.search(s.text)]
    max_split_line = max(split_lines) if split_lines else -1
    has_supervised = bool(split_lines) and bool(_R_SUPERVISED_HINT_RE.search(full_live))

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for st in stmts:
        if st.lineno in seen_lines:
            continue

        # Test-gated eval / val=test
        if _R_VAL_EQ_TEST_RE.search(st.text):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Validation split aliased directly to test split in R",
                    message=f"Validation object assigned directly from test data at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "val_equals_test_alias"},
                )
            )
            continue

        if _R_TEST_WATCHLIST_RE.search(st.text) and re.search(r"validation_data|early_stopping_rounds", st.text, re.I):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test set passed to R validation / early stopping",
                    message=f"Held-out test set passed to validation/early stopping at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "test_validation_early_stopping"},
                )
            )
            continue

        if st.in_any_loop and _R_TEST_GATED_IF_RE.search(st.text):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test-set metric gates R best-model selection / early stopping",
                    message=f"R loop conditional at {doc.format_location(st.lineno)} gates model checkpointing on a test metric.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "test_gated_checkpoint"},
                )
            )
            continue

        # Skip recipes / caret::train(..., preProcess=...)
        if _R_RECIPE_GUARD_RE.search(st.text) or re.search(r"\btrain\s*\([^)]*preProcess\s*=", st.text):
            continue

        m_prep = _R_GLOBAL_PREP_RE.search(st.text)
        if not m_prep:
            continue
        fn_name = m_prep.group(1)

        # Avoid false matching `fa()` inside unrelated words, `scale_color_*`, or `scale()` inside lm/glm/lmer formulas!
        if fn_name.lower() == "scale":
            if re.search(r"\bscale_[a-z]+\s*\(", st.text, re.I):
                continue
            # Zero-FP guard: standardized regression `lm(y ~ scale(x))` / `lmer(y ~ scale(x) + (1|id))`
            if "~" in st.text or re.search(r"\b(?:lm|glm|lmer|glmer|brm|feols|plm|felm|aov|gls|lme)\s*\(", st.text):
                continue
            # Zero-FP guard: unpenalized OLS (`method = "lm"` / `lm()`) is affine-invariant to scaling!
            has_scale_sensitive_ml = bool(
                re.search(
                    r"\b(?:glmnet|cv\.glmnet|ridge|lasso|enet|svm|knn|nnet|keras|randomForest|ranger|"
                    r"xgboost|xgb\.train|lightgbm|lda|qda|pls|pcr|rpart|gbm|e1071)\b|"
                    r"method\s*=\s*['\"](?!(?:lm|cv|repeatedcv|loocv|lgocv|boot|boot632|oob|none|"
                    r"timeslice|adaptive_cv|pearson|spearman|kendall|bh|fdr|holm|bonferroni)['\"])[a-zA-Z0-9_]+['\"]",
                    full_live,
                    re.I,
                )
            )
            has_unpenalized_ols_only = bool(
                re.search(r"method\s*=\s*['\"]lm['\"]|\blm\s*\(", full_live)
            ) and not has_scale_sensitive_ml
            if has_unpenalized_ols_only:
                continue
        if fn_name.lower() == "fa" and not re.search(r"\b(?:psych|nfactors|rotate|fm\s*=|scores\s*=|factor|likert|item)", full_live, re.I):
            continue

        # Direct test fit (e.g. prcomp(X_test), preProcess(test_df), un-parameterized scale(X_test))
        if _R_TEST_ARG_RE.search(st.text) and not _R_TRAIN_ARG_RE.search(st.text):
            # Clean guard: `scale(X_test, center = attr(..., 'scaled:center'), scale = ...)` is CLEAN!
            if fn_name.lower() == "scale" and re.search(r"\bcenter\s*=", st.text, re.I) and re.search(r"\bscale\s*=", st.text, re.I):
                continue
            if re.search(r"\bpredict\s*\(", st.text, re.I):
                continue
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"R `{fn_name}()` fitted independently on held-out test set",
                    message=f"`{fn_name}()` at {doc.format_location(st.lineno)} fits preprocessing parameters directly on test data.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "direct_test_fit_r", "func": fn_name},
                )
            )
            continue

        # Pre-split global fit on full matrix
        if has_supervised and not st.in_cv_loop and st.lineno < max_split_line:
            if _R_TRAIN_ARG_RE.search(st.text):
                continue
            seen_lines.add(st.lineno)
            is_p0 = fn_name.lower() in ("fa", "psych::fa", "factanal", "fastica", "icafast", "preprocess")
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if is_p0 else "HIGH",
                    priority="P0" if is_p0 else "P1",
                    title=f"Pre-split global R `{fn_name}()` fitted on full dataset before train/test split or CV",
                    message=(
                        f"`{fn_name}()` at {doc.format_location(st.lineno)} computes global scaling/PCA/ICA/factor scores "
                        "prior to splitting or cross-validation (fit inside folds or use `recipes`/`caret::train(preProcess=...)`)."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "presplit_global_preprocessing_r", "func": fn_name},
                )
            )

    return alerts


# --- NPE-002 MATLAB ---

_MATLAB_PREP_RE = re.compile(
    r"\b(pca|zscore|normalize|runica|pop_runica|fastica|factoran|csp_?train|train_?csp)\s*\(",
    re.IGNORECASE,
)
_MATLAB_SPLIT_FIT_RE = re.compile(
    r"\b(?:cvpartition|crossval|crossvalind|fitcsvm|fitcdiscr|fitcensemble|fitclinear|fitcknn|"
    r"fitctree|fitrsvm|fitrensemble|trainNetwork|patternnet|svmtrain|classify)\s*\(",
    re.IGNORECASE,
)
_MATLAB_TEST_VALDATA_RE = re.compile(
    r"['\"]ValidationData['\"]\s*,\s*(?:\{[^}]*(?:test|X_?test|y_?test|te_?x)[^}]*\}|\w*(?:test|Test)\w*)",
    re.IGNORECASE,
)
_MATLAB_TEST_ARG_RE = re.compile(r"\b(?:X_?test|test_?(?:data|x|epochs|mat)|Xte)\b", re.IGNORECASE)
_MATLAB_TRAIN_ARG_RE = re.compile(r"\b(?:X_?train|train_?(?:data|x|epochs|mat)|Xtr|training\s*\()\b", re.IGNORECASE)


def check_npe002_matlab(doc: CodeDocument) -> list[Alert]:
    """NPE-002 MATLAB `.m`: pre-split global pca/runica/pop_runica/zscore/CSP & test ValidationData."""
    if doc.language != "matlab":
        return []
    stmts = _parse_matlab_statements(doc.source)
    if not stmts:
        return []

    split_fit_lines = [s.lineno for s in stmts if _MATLAB_SPLIT_FIT_RE.search(s.text)]
    max_sf_line = max(split_fit_lines) if split_fit_lines else -1
    has_supervised = bool(split_fit_lines)

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for st in stmts:
        if st.lineno in seen_lines:
            continue

        # Test-set ValidationData in trainingOptions
        if _MATLAB_TEST_VALDATA_RE.search(st.text):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Held-out test data passed to MATLAB `trainingOptions(..., 'ValidationData', ...)`",
                    message=f"MATLAB `ValidationData` at {doc.format_location(st.lineno)} uses held-out test data for early stopping/model selection.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "leakage_type": "matlab_test_validation_data"},
                )
            )
            continue

        m_prep = _MATLAB_PREP_RE.search(st.text)
        if not m_prep:
            continue
        fn_name = m_prep.group(1)

        # Direct test fit: pca(X_test) / zscore(X_test) / runica(X_test)
        if _MATLAB_TEST_ARG_RE.search(st.text) and not _MATLAB_TRAIN_ARG_RE.search(st.text):
            # Clean guard: `normalize(X_test, 'center', C, 'scale', S)` applies train stats!
            if fn_name.lower() == "normalize" and re.search(r"['\"]center['\"]", st.text, re.I):
                continue
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"MATLAB `{fn_name}()` fitted independently on held-out test matrix",
                    message=f"`{fn_name}()` at {doc.format_location(st.lineno)} fits parameters directly on test data.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "leakage_type": "matlab_direct_test_fit", "func": fn_name},
                )
            )
            continue

        # Pre-split global fit
        if has_supervised and not st.in_cv_loop and not st.in_subject_loop and st.lineno < max_sf_line:
            if _MATLAB_TRAIN_ARG_RE.search(st.text):
                continue
            seen_lines.add(st.lineno)
            is_p0 = fn_name.lower() in ("runica", "pop_runica", "fastica", "factoran", "csp_train", "train_csp")
            alerts.append(
                Alert(
                    rule_id="NPE-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL" if is_p0 else "HIGH",
                    priority="P0" if is_p0 else "P1",
                    title=f"Pre-split global MATLAB `{fn_name}()` fitted before supervised split/CV",
                    message=(
                        f"`{fn_name}()` at {doc.format_location(st.lineno)} fits global decomposition/scaling "
                        "parameters on the full matrix prior to `cvpartition`/cross-validation."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "leakage_type": "matlab_presplit_global", "func": fn_name},
                )
            )

    return alerts


def check_npe002_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_npe002_python(doc)
    if doc.language == "r":
        return check_npe002_r(doc)
    if doc.language == "matlab":
        return check_npe002_matlab(doc)
    return []
