"""Column-Level Reductions, Concat-Slice Provenance & Splitting Helper Summaries.

Pure Python Standard Library ONLY (`sciaudit.core.taint_column_flow`).

Implements lightweight flow-sensitive AST accounting rules that capture fine-grained
single-file Python preprocessing leakage using pure standard-library AST dataflow tracking:
  1. Column/Subscript Statistical Reduction Write-Back (`df[col] = df[col].fillna(df[col].mean())`,
     `preprocessing.scale(X)`, `pd.qcut(df[col], q)`, `(X - mean) / std`).
  2. Concat-Then-Slice Provenance (`data = pd.concat([train, test])` -> reduction -> `data[:n]`).
  3. Same-File Splitting Callable & Method Summaries (`def eval_fn(X, y): train_test_split(X, y)`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from typing import Any

from .taint_helpers import (
    _GROUP_OR_SCAFFOLD_SPLITTERS,
    _PIPELINE_CONTAINERS,
    _SPLIT_FUNCS,
    _STATEFUL_PREPROCESSORS,
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _call_site_is_train_or_disabled,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_and_self_attrs,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_actual_split_call,
    _is_constant_true,
    _is_inside_pipeline,
)

_STAT_REDUCTION_METHODS: frozenset[str] = frozenset(
    {
        "mean",
        "nanmean",
        "median",
        "nanmedian",
        "std",
        "nanstd",
        "var",
        "nanvar",
        "quantile",
        "nanquantile",
        "percentile",
        "nanpercentile",
        "corrwith",
    }
)

_NON_DATA_RECEIVERS: frozenset[str] = frozenset(
    {"plt", "sns", "ax", "fig", "matplotlib", "seaborn", "os", "sys", "time", "math", "random"}
)


def _extract_container_target_keys(targets: list[ast.expr]) -> list[str]:
    """Extract root DataFrame/array variable names mutated via subscript or attribute assignment."""
    keys: list[str] = []

    def _root_name(node: ast.AST) -> str:
        cur = node
        while True:
            if isinstance(cur, ast.Subscript):
                cur = cur.value
            elif isinstance(cur, ast.Attribute):
                if isinstance(cur.value, ast.Name) and cur.value.id == "self":
                    return f"self.{cur.attr}"
                cur = cur.value
            else:
                break
        if isinstance(cur, ast.Name) and cur.id not in ("self", "cls"):
            return cur.id
        return ""

    for t in targets:
        if isinstance(t, ast.Subscript):
            rk = _root_name(t)
            if rk:
                keys.append(rk)
        elif isinstance(t, ast.Attribute):
            if not (isinstance(t.value, ast.Name) and t.value.id == "self"):
                rk = _root_name(t)
                if rk:
                    keys.append(rk)
        elif isinstance(t, (ast.Tuple, ast.List)):
            keys.extend(_extract_container_target_keys(t.elts))
    return keys


def _has_row_axis_one(call: ast.Call) -> bool:
    """Return True when `axis=1` or `axis='columns'` is specified (row-independent operation)."""
    for kw in call.keywords:
        if kw.arg == "axis":
            if isinstance(kw.value, ast.Constant) and kw.value.value in (1, "columns"):
                return True
    cname = _get_call_name(call)
    if cname in ("apply", "concat", "concatenate") and len(call.args) >= 2:
        a1 = call.args[1]
        if isinstance(a1, ast.Constant) and a1.value in (1, "columns"):
            return True
    return False


def _is_functional_preproc_call(call: ast.Call) -> str:
    """Detect functional whole-dataset preprocessors (`preprocessing.scale`, `pd.qcut`, etc.)."""
    if _has_row_axis_one(call):
        return ""
    cname = _get_call_name(call)
    full = _get_full_attr_name(call.func)
    root = full.split(".")[0] if full else ""
    if root in _NON_DATA_RECEIVERS:
        return ""
    if cname in ("scale", "minmax_scale", "maxabs_scale", "robust_scale", "quantile_transform", "power_transform"):
        if isinstance(call.func, ast.Name) or any(p in full.lower() for p in ("preprocessing", "sklearn")):
            return f"preprocessing.{cname}"
    if cname == "qcut" and (isinstance(call.func, ast.Name) or root in ("pd", "pandas")):
        return "pandas.qcut"
    if cname == "cut" and (isinstance(call.func, ast.Name) or root in ("pd", "pandas")):
        if len(call.args) >= 2 and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, int):
            return "pandas.cut(equal_width)"
    return ""


def _expr_reduction_sources(expr: ast.AST) -> tuple[str, set[str]] | None:
    """Return `(reduction_method, referenced_dataset_vars)` if `expr` computes a cross-row sample statistic."""
    for sub in ast.walk(expr):
        if not isinstance(sub, ast.Call):
            continue
        if _has_row_axis_one(sub):
            continue
        cname = _get_call_name(sub)
        if cname not in _STAT_REDUCTION_METHODS:
            continue
        full = _get_full_attr_name(sub.func)
        root = full.split(".")[0] if full else ""
        if root in _NON_DATA_RECEIVERS:
            continue
        srcs: set[str] = set()
        if isinstance(sub.func, ast.Attribute):
            if root in ("np", "numpy", "pd", "pandas", "scipy", "stats", "torch"):
                if sub.args:
                    srcs |= _collect_names(sub.args[0])
            else:
                srcs |= _collect_names(sub.func.value)
                if cname == "corrwith" and sub.args:
                    srcs |= _collect_names(sub.args[0])
        else:
            if sub.args:
                srcs |= _collect_names(sub.args[0])
        srcs -= _NON_DATA_RECEIVERS | {"np", "pd", "numpy", "pandas", "x", "row"}
        if srcs:
            return cname, srcs
    return None


@dataclass(frozen=True)
class _SplittingCallableInfo:
    name: str
    split_func: str
    split_line: int
    returns_split: bool = False


def _collect_splitting_callables(
    tree: ast.Module,
    splitter_vars: set[str],
) -> tuple[dict[str, _SplittingCallableInfo], dict[tuple[str, str], _SplittingCallableInfo]]:
    """Identify same-file helper functions and class methods that unconditionally execute a train/test split."""
    func_map: dict[str, _SplittingCallableInfo] = {}
    method_map: dict[tuple[str, str], _SplittingCallableInfo] = {}

    def _scan_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> _SplittingCallableInfo | None:
        params = {
            a.arg
            for a in (list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs))
        }
        if not params:
            return None
        local_splitters = set(splitter_vars)
        split_hit: tuple[str, int] | None = None
        returns_sp = False
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                vcn = _get_call_name(node.value)
                if vcn in _SPLIT_FUNCS or vcn in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    local_splitters.update(_extract_assign_targets(node.targets))
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
                rcn = _get_call_name(node.value)
                if rcn in ("train_test_split", "random_split") or _is_actual_split_call(node.value, local_splitters):
                    returns_sp = True
                    if split_hit is None:
                        split_hit = (rcn, getattr(node, "lineno", fn.lineno))
            if isinstance(node, ast.Call) and split_hit is None:
                cn = _get_call_name(node)
                if _is_actual_split_call(node, local_splitters) or cn in ("KFold", "StratifiedKFold"):
                    split_hit = (cn, getattr(node, "lineno", fn.lineno))
        if split_hit is not None:
            return _SplittingCallableInfo(
                name=fn.name,
                split_func=split_hit[0],
                split_line=split_hit[1],
                returns_split=returns_sp,
            )
        return None

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info = _scan_fn(stmt)
            if info is not None:
                func_map[stmt.name] = info
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info = _scan_fn(item)
                    if info is not None:
                        method_map[(stmt.name, item.name)] = info

    return func_map, method_map


def apply_column_and_concat_assignment_rules(
    scanner: Any,
    raw_targets: list[ast.expr],
    assign_target_keys: list[str],
    effective_targets: list[str],
    assign_value: ast.expr,
    lineno: int,
    state: Any,
    is_actual_split_rhs: bool,
) -> None:
    """Apply Rules 1–3 on assignment statements (`fillna`, functional scale, `pd.concat`, helper `.apply`)."""
    rhs_all_refs = _collect_names_and_self_attrs(assign_value)

    # Track standalone statistical reduction variables (`m = np.mean(X, axis=0)`, `corr = df.corrwith(y)`)
    is_pure_stat_assign = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _STAT_REDUCTION_METHODS
    red_info = _expr_reduction_sources(assign_value) if is_pure_stat_assign else None
    if red_info is not None and assign_target_keys:
        rmeth, rsrcs = red_info
        if not any(n in state.train_tainted or _TRAIN_VAR_RE.search(n) for n in rsrcs):
            for tkey in assign_target_keys:
                state.reduction_stats[tkey] = (rmeth, rsrcs, lineno)

    if isinstance(assign_value, ast.Call):
        cname = _get_call_name(assign_value)
        if cname in _PIPELINE_CONTAINERS:
            for tkey in assign_target_keys:
                state.pipeline_objs[tkey] = cname
                state.fitted_pre_split_objs.pop(tkey, None)
        elif cname in ("GridSearchCV", "RandomizedSearchCV", "BayesSearchCV", "HalvingGridSearchCV"):
            for tkey in assign_target_keys:
                state.search_cv_objs.add(tkey)
        elif cname in scanner.splitting_classes:
            for tkey in assign_target_keys:
                state.custom_class_objs[tkey] = cname

        # Detect train.csv / test.csv file loads for Rule 2 (`pd.concat([train, test])`)
        if cname in ("read_csv", "read_table", "read_excel", "read_parquet", "read_feather") and assign_value.args:
            a0 = assign_value.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                s_low = a0.value.lower()
                if re.search(r"(?:^|[/\\_.-])train(?:[/\\_.-]|$)", s_low):
                    for tkey in assign_target_keys:
                        state.train_tainted.add(tkey)
                elif re.search(r"(?:^|[/\\_.-])test(?:[/\\_.-]|$)", s_low):
                    for tkey in assign_target_keys:
                        state.file_test_vars.add(tkey)

        # Rule 2: Row-wise concatenation of train + test (`data = pd.concat([train, test])`)
        if cname in ("concat", "concatenate", "vstack", "row_stack") and not _has_row_axis_one(assign_value):
            cat_names = _collect_names(assign_value.args[0]) if assign_value.args else set()
            has_tr_part = any(
                n in state.train_tainted or _TRAIN_VAR_RE.search(n) or n.lower() == "train"
                for n in cat_names
            )
            has_te_part = any(
                n in state.test_tainted
                or n in state.file_test_vars
                or _TEST_VAR_RE.search(n)
                or n.lower() == "test"
                for n in cat_names
            )
            if has_tr_part and has_te_part:
                for tkey in effective_targets:
                    state.combined_train_test_vars.add(tkey)

        # Rule 3a: Higher-order `.apply(fitting_fn, axis=0)`
        if (
            cname == "apply"
            and not _has_row_axis_one(assign_value)
            and assign_value.args
            and isinstance(assign_value.args[0], ast.Name)
            and assign_value.args[0].id in scanner.fitting_callables
            and not _is_inside_pipeline(scanner.parent_map, assign_value)
            and not _call_site_is_train_or_disabled(assign_value, state.train_tainted)
        ):
            fn_id = assign_value.args[0].id
            recv_names = _collect_names(assign_value) - {fn_id}
            if not any(
                n in state.train_tainted or n in state.cv_fold_idx_vars or _TRAIN_VAR_RE.search(n)
                for n in recv_names
            ):
                fc = scanner.fitting_callables[fn_id]
                for tkey in effective_targets:
                    state.pre_split_vars[tkey] = (f"{fc.name}() ({fc.transformer})", lineno)
                    state.pre_split_meta[tkey] = {
                        "callable": fc.name,
                        "callable_kind": fc.kind,
                        "callable_fit_line": fc.fit_line,
                        "inner_transformer": fc.transformer,
                    }

        # Rule 1b: Functional preprocessors (`preprocessing.scale(X)`, `pd.qcut(df['col'], 4)`)
        fn_preproc = _is_functional_preproc_call(assign_value)
        if fn_preproc and assign_value.args and not _is_inside_pipeline(scanner.parent_map, assign_value):
            f_arg0 = assign_value.args[0]
            f_names = _collect_names(f_arg0)
            f_test = scanner._expr_is_test_tainted(f_arg0, state)
            f_is_train = any(
                n in state.train_tainted or n in state.cv_fold_idx_vars or _TRAIN_VAR_RE.search(n)
                for n in f_names
            )
            if f_test and not f_is_train:
                scanner._emit(
                    "CORE-TAINT-002",
                    "HIGH",
                    "P1",
                    "Functional preprocessor applied directly to test data",
                    f"`{fn_preproc}()` is applied directly to test-tainted variable(s) {', '.join(f_test)}, "
                    "fitting sample statistics on the test split.",
                    lineno,
                    {"transformer": fn_preproc, "test_vars": f_test},
                )
            elif any(n in state.combined_train_test_vars for n in f_names):
                for tkey in effective_targets:
                    state.contaminated_combined_vars[tkey] = (fn_preproc, lineno)
            elif not f_is_train:
                for tkey in effective_targets:
                    state.pre_split_vars[tkey] = (fn_preproc, lineno)

        # Rule 1a: Column/table `.fillna(mean/median/...)` across pre-split, test-self, and parent-to-train
        if cname == "fillna":
            red_f = _expr_reduction_sources(assign_value)
            stat_var_hits = [n for n in _collect_names(assign_value) if n in state.reduction_stats]
            has_stat_fill = (
                red_f is not None
                or bool(stat_var_hits)
                or bool(_collect_names_and_attrs(assign_value) & {"mean", "nanmean", "median", "nanmedian", "mode"})
            )
            if has_stat_fill:
                recv_names = (
                    _collect_names(assign_value.func.value)
                    if isinstance(assign_value.func, ast.Attribute)
                    else set()
                )
                stat_srcs = set(red_f[1]) if red_f is not None else set()
                for sv in stat_var_hits:
                    stat_srcs |= state.reduction_stats[sv][1]
                tgt_is_test = any(
                    n in state.test_tainted or _TEST_VAR_RE.search(n)
                    for n in (set(effective_targets) | recv_names)
                )
                tgt_is_train = any(
                    n in state.train_tainted or _TRAIN_VAR_RE.search(n)
                    for n in (set(effective_targets) | recv_names)
                )
                src_is_test = any(n in state.test_tainted or _TEST_VAR_RE.search(n) for n in stat_srcs)
                src_is_parent = any(n in state.split_source_vars for n in stat_srcs)
                if any(
                    n in state.combined_train_test_vars
                    for n in (set(effective_targets) | recv_names | stat_srcs)
                ):
                    for tkey in effective_targets:
                        state.contaminated_combined_vars[tkey] = ("DataFrame.fillna(combined_stat)", lineno)
                elif tgt_is_test and src_is_test and not tgt_is_train:
                    scanner._emit(
                        "CORE-TAINT-002",
                        "HIGH",
                        "P1",
                        "Test split imputed using test-set sample statistic",
                        f"`fillna()` at {scanner.doc.format_location(lineno)} imputes test data using a statistic "
                        "computed on the test set itself instead of training-set parameters.",
                        lineno,
                        {"transformer": "DataFrame.fillna(test_stat)", "test_vars": sorted(stat_srcs)},
                    )
                elif tgt_is_train and src_is_parent:
                    scanner._emit(
                        "CORE-TAINT-001",
                        "HIGH",
                        "P1",
                        "Training split imputed using pre-split full-dataset statistic",
                        f"`fillna()` at {scanner.doc.format_location(lineno)} imputes training data using a statistic "
                        f"computed on pre-split dataset {', '.join(sorted(stat_srcs))}.",
                        lineno,
                        {"transformer": "DataFrame.fillna(presplit_stat)", "source_vars": sorted(stat_srcs)},
                    )
                elif not tgt_is_train and not tgt_is_test:
                    for tkey in effective_targets:
                        state.pre_split_vars[tkey] = ("DataFrame.fillna(mean/median)", lineno)

    # Rule 1c: Arithmetic standardization / thresholding / feature sorting using whole-dataset reduction stats
    if not is_actual_split_rhs and effective_targets:
        used_red_vars = [n for n in rhs_all_refs if n in state.reduction_stats]
        inline_red = _expr_reduction_sources(assign_value)
        is_transform_shape = isinstance(assign_value, (ast.BinOp, ast.Subscript)) or (
            isinstance(assign_value, ast.Call)
            and _get_call_name(assign_value) in ("apply", "map", "where", "clip")
        )
        if is_transform_shape and (used_red_vars or inline_red is not None):
            rhs_non_stat = rhs_all_refs - set(used_red_vars)
            if inline_red is not None:
                r_meth, r_srcs = inline_red
                if not any(n in state.train_tainted or _TRAIN_VAR_RE.search(n) for n in r_srcs):
                    for tkey in effective_targets:
                        if tkey not in state.reduction_stats and not _TEST_VAR_RE.search(tkey):
                            state.pre_split_vars[tkey] = (f"inline_{r_meth}_transform", lineno)
            elif used_red_vars and rhs_non_stat:
                rv0 = used_red_vars[0]
                rmeth, rsrcs, rline = state.reduction_stats[rv0]
                if rhs_non_stat & rsrcs:
                    for tkey in effective_targets:
                        if tkey not in state.reduction_stats and not _TEST_VAR_RE.search(tkey):
                            state.pre_split_vars[tkey] = (f"global_{rmeth}_transform", rline)

    # Propagate contaminated_combined_vars across slice/drop/column derivations
    if not is_actual_split_rhs and effective_targets and state.contaminated_combined_vars:
        comb_hits = [k for k in sorted(rhs_all_refs) if k in state.contaminated_combined_vars]
        if comb_hits and not (isinstance(assign_value, ast.Call) and _get_call_name(assign_value) == "len"):
            c_src = comb_hits[0]
            for tkey in effective_targets:
                if not _TEST_VAR_RE.search(tkey) and tkey.lower() != "test":
                    state.contaminated_combined_vars[tkey] = state.contaminated_combined_vars[c_src]
