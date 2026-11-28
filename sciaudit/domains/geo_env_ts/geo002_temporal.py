"""Modular domain submodule `geo_env_ts.geo002_temporal` (SciAudit v1.0)."""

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
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_r_delims,
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Sequence,
    TableData,
    _GEO_GROUP_KEYS,
    _canonicalize_station_id,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_attrs_strings,
    _direct_calls_in_stmt,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _is_inside_pipeline,
    _is_strictly_chronological_pair,
    _norm_header,
    _pair_train_test_tables,
    _parse_matlab_statements,
    _parse_r_statements,
    _split_single_table,
    _walk_live_nodes,
    ast,
    re,
)
from .geo001_spatial import (
    _GEO_GROUP_VAR_RE,
    _M_RANDOM_SPLIT_RE,
    _PY_CV_EVAL_FUNCS,
    _PY_RANDOM_SPLITTERS,
    _R_RANDOM_SPLIT_RE,
    _R_SAMPLE_SPLIT_RE,
    _UNIQUE_GEO_VAR_RE,
)


# =============================================================================
# 4. GEO-002 (P0 CRITICAL): Temporal Look-Ahead & Pre-Split Decomposition Leakage
# =============================================================================

_PY_DECOMP_FUNCS: frozenset[str] = frozenset(
    {
        "VMD",
        "vmd",
        "MVMD",
        "mvmd",
        "EMD",
        "emd",
        "EEMD",
        "eemd",
        "CEEMDAN",
        "ceemdan",
        "ICEEMDAN",
        "iceemdan",
        "MEMD",
        "memd",
        "EWT1D",
        "ewt",
        "SSA",
        "ssa",
        "wavedec",
        "wavedec2",
        "swt",
        "dwt",
        "modwt",
        "wpt",
        "WaveletPacket",
        "denoise_wavelet",
        "seasonal_decompose",
        "STL",
        "MSTL",
        "hpfilter",
        "bkfilter",
        "cffilter",
        "x13_arima_analysis",
        "savgol_filter",
        "filtfilt",
        "sosfiltfilt",
        "gaussian_filter1d",
        "medfilt",
    }
)
_PY_DECOMP_CLASSES: frozenset[str] = frozenset({"EMD", "EEMD", "CEEMDAN", "ICEEMDAN", "STL", "MSTL", "SSA"})
_PY_STATEFUL_SCALERS: frozenset[str] = frozenset(
    {
        "MinMaxScaler",
        "StandardScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "PCA",
        "TruncatedSVD",
        "SelectKBest",
        "SelectFromModel",
    }
)
_PY_TS_IMPORTS: frozenset[str] = frozenset(
    {
        "vmdpy",
        "pyemd",
        "emd",
        "prophet",
        "fbprophet",
        "darts",
        "sktime",
        "tsfresh",
        "pmdarima",
        "arch",
        "hydroeval",
        "neuralhydrology",
        "statsmodels",
        "pywt",
    }
)
_PY_TS_STRONG_TOKENS: frozenset[str] = frozenset(
    {
        "time_series",
        "timeseries",
        "forecast",
        "forecasting",
        "lookback",
        "seq_len",
        "sequence_length",
        "forecast_horizon",
        "pred_len",
        "create_sequences",
        "sliding_window",
        "make_lags",
        "lag_1",
        "lag1",
        "datetimeindex",
        "to_datetime",
        "parse_dates",
        "lstm",
        "gru",
        "tcn",
        "informer",
        "autoformer",
        "patchtst",
        "nbeats",
        "n_beats",
        "tft",
        "temporal_fusion",
        "timeseriesdataset",
        "timeseriessplit",
        "arima",
        "sarima",
        "sarimax",
        "seasonal_decompose",
        "vmd",
        "eemd",
        "ceemdan",
        "wavedec",
        "savgol_filter",
        "filtfilt",
    }
)
_PY_TS_GEO_SERIES_TOKENS: frozenset[str] = frozenset(
    {
        "streamflow",
        "runoff",
        "discharge",
        "precipitation",
        "precip",
        "rainfall",
        "pm25",
        "pm10",
        "aqi",
        "soil_moisture",
        "wind_speed",
        "solar_irradiance",
        "temperature",
        "t2m",
        "sst",
        "water_level",
        "ndvi",
        "evi",
        "evapotranspiration",
        "spei",
        "spi",
    }
)
_PY_TS_TIME_CUES: frozenset[str] = frozenset(
    {
        "date",
        "datetime",
        "timestamp",
        "time",
        "daily",
        "hourly",
        "monthly",
        "weekly",
        "shift",
        "rolling",
        "resample",
        "lag",
        "lags",
        "horizon",
        "window",
        "window_size",
        "steps",
        "timestep",
        "timesteps",
        "series",
    }
)
_PY_CLEAN_TEMPORAL_SPLITTERS: frozenset[str] = frozenset(
    {
        "TimeSeriesSplit",
        "ExpandingWindowSplitter",
        "SlidingWindowSplitter",
        "TemporalTrainTestSplitter",
        "PurgedKFold",
        "CombinatorialPurgedKFold",
        "BlockedTimeSeriesSplit",
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "PredefinedSplit",
        "split_before",
        "split_after",
        "temporal_train_test_split",
    }
)
_PY_CLEAN_TEMPORAL_FUNC_RE = re.compile(
    r"(?:time_?series|temporal|chronolog|rolling_?origin|expanding_?window|walk_?forward|purged|"
    r"spatial|block|group|station|basin).*(?:split|fold|cv)|"
    r"(?:split|fold|cv).*(?:time_?series|temporal|chronolog|rolling|expanding|walk_?forward|spatial|block|group|station|basin)",
    re.IGNORECASE,
)

_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|train_?(?:x|y|df|data|ts|series|set|ds|idx|indices|mask|loader|dl|split|vals?|seq|arr|imfs?)|"
    r"tr_?(?:x|y|df|ts|series|idx|indices|mask|data)|dtrain|df_?train|ts_?train|series_?train|data_?train|train)(?:$|_)",
    re.IGNORECASE,
)
_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|test_?(?:x|y|df|data|ts|series|set|ds|idx|indices|mask|loader|dl|split|vals?|seq|arr|imfs?|"
    r"rmse|mae|mse|r2|nse|kge|pbias|mape|loss|auc|acc|f1|iou|miou|crps|err|error|score|metric|metrics|pred|preds)|"
    r"te_?(?:x|y|df|ts|series|idx|indices|mask|data|rmse|mae|nse|kge|r2|loss)|"
    r"dtest|df_?test|ts_?test|series_?test|data_?test|holdout_?(?:x|y|df|data|ts|series|set|loader|idx|rmse|mae|nse|kge|r2|loss)|"
    r"external_?(?:x|y|df|data|ts|series|set|loader|idx|rmse|mae|nse|kge|r2|loss)|test)(?:$|_)",
    re.IGNORECASE,
)
_VAL_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|ts|series|set|ds|idx|indices|mask|loader|dl|split|"
    r"rmse|mae|mse|r2|nse|kge|pbias|mape|loss|auc|acc|f1|iou|miou|crps|err|error|score|metric|metrics|pred|preds)|"
    r"valid_?(?:x|y|df|data|ts|series|set|idx|loader|rmse|mae|nse|kge|r2|loss|score)|"
    r"dval|df_?val|ts_?val|series_?val|data_?val|dev_?(?:x|y|df|data|set|loader|rmse|mae|nse|kge|r2|loss)|val)(?:$|_)",
    re.IGNORECASE,
)
_TARGET_COL_NAME_RE = re.compile(
    r"^(?:y(?:_[a-z0-9+]+)?|target(?:_[a-z0-9+]+)?|label(?:_[a-z0-9+]+)?|outcome|response)$|"
    r"(?:^|_)(?:y_?true|y_?next|y_?fut(?:ure)?|y_?target|y_?hat|target|label|outcome|response|"
    r"next_?(?:y|val|value|step|day|hour|flow|streamflow|runoff|pm25|temp|precip|load|aqi)|"
    r"future_?(?:y|target|label|flow|streamflow|runoff|pm25|temp|precip|load|aqi)|"
    r"(?:streamflow|runoff|pm25|pm10|aqi|precip|temp|load|flow)_?(?:target|label|y|t_?plus_?\d+|t\+\d+|next|fut(?:ure)?))(?:$|_)",
    re.IGNORECASE,
)


def _has_temporal_py_context(live_nodes: Sequence[ast.AST]) -> tuple[bool, list[str]]:
    strong: set[str] = set()
    geo_series: set[str] = set()
    time_cues: set[str] = set()

    for node in live_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                if top in _PY_TS_IMPORTS:
                    strong.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            if top in _PY_TS_IMPORTS or "tsa" in node.module.lower():
                strong.add(f"import:{top}")
        elif isinstance(node, (ast.Name, ast.Attribute)):
            low = (node.id if isinstance(node, ast.Name) else node.attr).lower()
            if low in _PY_TS_STRONG_TOKENS or any(
                k in low for k in ("forecast", "timeseries", "time_series", "lookback", "seq_len", "sliding_window", "timeseriessplit")
            ):
                strong.add(f"ident:{low}")
            elif low in _PY_TS_GEO_SERIES_TOKENS:
                geo_series.add(low)
            elif low in _PY_TS_TIME_CUES:
                time_cues.add(low)
            else:
                for tok in re.split(r"[^a-z0-9]+", low):
                    if tok in _PY_TS_STRONG_TOKENS:
                        strong.add(f"ident:{tok}")
                    elif tok in _PY_TS_GEO_SERIES_TOKENS:
                        geo_series.add(tok)
                    elif tok in _PY_TS_TIME_CUES:
                        time_cues.add(tok)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 120:
            vlow = node.value.lower()
            for tok in re.split(r"[^a-z0-9_]+", vlow):
                if tok in _PY_TS_STRONG_TOKENS:
                    strong.add(f"str:{tok}")
                elif tok in _PY_TS_GEO_SERIES_TOKENS:
                    geo_series.add(tok)
                elif tok in _PY_TS_TIME_CUES:
                    time_cues.add(tok)

    if strong:
        return True, sorted(strong)[:8]
    if geo_series and time_cues:
        return True, sorted(geo_series)[:3] + sorted(time_cues)[:3]
    if len(time_cues) >= 3:
        return True, sorted(time_cues)[:6]
    return False, []


def _is_chronological_slice_assign(stmt: ast.stmt) -> tuple[bool, set[str], set[str]]:
    """Detect manual train/test slicing like `train = X[:split]`, `test = df.iloc[n_train:]`, `df[df['date'] < ...]`."""
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        return False, set(), set()
    targets = _extract_assign_targets(list(stmt.targets) if isinstance(stmt, ast.Assign) else [stmt.target])
    val = stmt.value
    if val is None or not targets:
        return False, set(), set()

    has_slice_or_cmp = False
    for sub in ast.walk(val):
        if isinstance(sub, ast.Slice):
            has_slice_or_cmp = True
            break
        if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
            has_slice_or_cmp = True
            break
        if isinstance(sub, ast.Call) and _get_call_name(sub) in ("split_before", "split_after", "temporal_train_test_split"):
            has_slice_or_cmp = True
            break

    if not has_slice_or_cmp:
        return False, set(), set()

    tr_t = {t for t in targets if _TRAIN_VAR_RE.search(t)}
    te_t = {t for t in targets if _TEST_VAR_RE.search(t)}
    va_t = {t for t in targets if _VAL_VAR_RE.search(t)}
    if tr_t or te_t or va_t:
        return True, tr_t, te_t
    return False, set(), set()


def _is_causal_loop_slice(expr: ast.AST, loop_vars: set[str]) -> bool:
    """Return True if `expr` slices strictly up to a loop cursor (e.g. `series[:t]`, `y[t-w:t]`)."""
    if not loop_vars:
        return False
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Slice) and sub.upper is not None:
            if _collect_names(sub.upper) & loop_vars:
                return True
    return False


def _is_negative_shift_arg(node: ast.expr, neg_loop_vars: set[str]) -> tuple[bool, str]:
    """Return (True, repr) if `shift(arg)` shifts backward by a negative offset (future look-ahead)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if node.value < 0:
            return True, str(node.value)
        return False, ""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = node.operand
        if isinstance(inner, ast.Constant) and isinstance(inner.value, (int, float)) and inner.value > 0:
            return True, f"-{inner.value}"
        if isinstance(inner, (ast.Name, ast.Attribute, ast.BinOp)):
            txt = ast.unparse(node) if hasattr(ast, "unparse") else "-k"
            return True, txt
    if isinstance(node, ast.Name) and node.id in neg_loop_vars:
        return True, f"{node.id} (negative range)"
    return False, ""


def _extract_target_colname(stmt: ast.stmt) -> tuple[bool, str]:
    """Check if an assignment writes to a target variable/column (e.g. `df['target'] = ...` or `y = ...`)."""
    raw_targets = list(stmt.targets) if isinstance(stmt, ast.Assign) else ([stmt.target] if isinstance(stmt, ast.AnnAssign) else [])
    if not raw_targets:
        return False, ""
    t0 = raw_targets[0]
    if isinstance(t0, ast.Name):
        return bool(_TARGET_COL_NAME_RE.search(t0.id)), t0.id
    if isinstance(t0, ast.Subscript):
        sl = t0.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            return bool(_TARGET_COL_NAME_RE.search(sl.value)), sl.value
        # e.g. df.loc[:, 'target']
        if isinstance(sl, ast.Tuple) and sl.elts:
            last = sl.elts[-1]
            if isinstance(last, ast.Constant) and isinstance(last.value, str):
                return bool(_TARGET_COL_NAME_RE.search(last.value)), last.value
    return False, ""


def check_geo002_python(doc: CodeDocument) -> list[Alert]:
    """GEO-002 Python AST check (P0 CRITICAL): pre-split decomposition, shuffled TS split, pre-split scaling/interp, future shift(-k)."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    live_nodes = _walk_live_nodes(tree)
    has_ts_ctx, ts_ctx_ev = _has_temporal_py_context(live_nodes)

    # First pass: determine whether the script has ANY split boundary, CV evaluation, or supervised ML training
    has_any_split_or_cv = False
    has_clean_ts_split = False
    unique_geo_vars: set[str] = set()

    for node in live_nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            is_cs, _, _ = _is_chronological_slice_assign(node)
            if is_cs:
                has_any_split_or_cv = True
            if isinstance(node, ast.Assign):
                targets = _extract_assign_targets(list(node.targets))
                if isinstance(node.value, ast.Call) and _get_call_name(node.value) in ("unique", "set", "drop_duplicates"):
                    toks = {t.lower() for t in _collect_names_attrs_strings(node.value)}
                    if any(_GEO_GROUP_VAR_RE.search(t) for t in toks) or any(_UNIQUE_GEO_VAR_RE.search(t) for t in targets):
                        unique_geo_vars.update(targets)
                for t in targets:
                    if _UNIQUE_GEO_VAR_RE.search(t):
                        unique_geo_vars.add(t)
        elif isinstance(node, ast.Call):
            cname = _get_call_name(node)
            full_name = _get_full_attr_name(node.func)
            if cname in _PY_RANDOM_SPLITTERS or cname in _PY_CV_EVAL_FUNCS or cname in _PY_CLEAN_TEMPORAL_SPLITTERS:
                has_any_split_or_cv = True
            if cname in _PY_CLEAN_TEMPORAL_SPLITTERS or _PY_CLEAN_TEMPORAL_FUNC_RE.search(cname) or _PY_CLEAN_TEMPORAL_FUNC_RE.search(full_name):
                has_clean_ts_split = True
            if cname == "train_test_split":
                if any(kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False for kw in node.keywords):
                    has_clean_ts_split = True
                if node.args:
                    a0_names = _collect_names(node.args[0])
                    if (a0_names & unique_geo_vars) or any(_UNIQUE_GEO_VAR_RE.search(n) for n in a0_names):
                        has_clean_ts_split = True
            if cname in _PY_CV_EVAL_FUNCS or cname in ("split", "fit"):
                if any(kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None) for kw in node.keywords):
                    has_clean_ts_split = True
        elif isinstance(node, ast.FunctionDef) and _PY_CLEAN_TEMPORAL_FUNC_RE.search(node.name):
            has_clean_ts_split = True

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
        *,
        severity: str = "CRITICAL",
        priority: str = "P0",
    ) -> None:
        key = (evidence.get("leakage_type", title), lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="GEO-002",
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

    # Track target columns created via `shift(-k)` so we catch if they leak into `X` later!
    target_shift_cols: dict[str, int] = {}

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        decomposers: dict[str, str],
        scalers: dict[str, str],
        fitted_scalers_pre: dict[str, tuple[str, int]],
        train_vars: set[str],
        test_vars: set[str],
        val_vars: set[str],
        split_seen_line: int | None,
        loop_vars: set[str],
        neg_loop_vars: set[str],
        in_cv_loop: bool,
    ) -> int | None:
        def _is_train_expr(expr: ast.AST) -> bool:
            names = _collect_names(expr)
            return any(n in train_vars or _TRAIN_VAR_RE.search(n) for n in names)

        def _test_hits(expr: ast.AST) -> list[str]:
            names = _collect_names(expr)
            return sorted(
                {
                    n
                    for n in names
                    if (n in test_vars) or (_TEST_VAR_RE.search(n) and n not in train_vars and n not in val_vars)
                }
            )

        def _resolve_scaler(call: ast.Call) -> str:
            if not isinstance(call.func, ast.Attribute):
                return ""
            recv = call.func.value
            if isinstance(recv, ast.Call):
                inner = _get_call_name(recv)
                if inner in _PY_STATEFUL_SCALERS:
                    return inner
                if inner == "fit":
                    return _resolve_scaler(recv)
            elif isinstance(recv, ast.Name):
                return scalers.get(recv.id, "")
            return ""

        def _is_decomp_call(call: ast.Call) -> str:
            cname = _get_call_name(call)
            # Instantiating `EMD()` / `EEMD()` / `CEEMDAN()` with NO data positional arg is just constructor
            if cname in _PY_DECOMP_CLASSES and not call.args and not any(
                kw.arg in ("endog", "x", "signal", "data", "S", "y") for kw in call.keywords
            ):
                return ""
            if cname in _PY_DECOMP_FUNCS:
                # Guard against generic `.emd` / `STL` calls with no args
                if not call.args and not call.keywords:
                    return ""
                return cname
            # Calling an instantiated decomposer object directly: `emd_obj(series)` or `ceemdan(y)`
            if isinstance(call.func, ast.Name) and call.func.id in decomposers and call.args:
                return decomposers[call.func.id]
            return ""

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        decomposers=decomposers,
                        scalers=scalers,
                        fitted_scalers_pre=fitted_scalers_pre,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        loop_vars=loop_vars,
                        neg_loop_vars=neg_loop_vars,
                        in_cv_loop=in_cv_loop,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        decomposers=decomposers,
                        scalers=scalers,
                        fitted_scalers_pre=fitted_scalers_pre,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        loop_vars=loop_vars,
                        neg_loop_vars=neg_loop_vars,
                        in_cv_loop=in_cv_loop,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_tr = set(train_vars)
                fn_te = set(test_vars)
                fn_va = set(val_vars)
                for a in stmt.args.args:
                    if _TRAIN_VAR_RE.search(a.arg):
                        fn_tr.add(a.arg)
                    elif _TEST_VAR_RE.search(a.arg):
                        fn_te.add(a.arg)
                    elif _VAL_VAR_RE.search(a.arg):
                        fn_va.add(a.arg)
                _analyze_block(
                    stmt.body,
                    decomposers=dict(decomposers),
                    scalers=dict(scalers),
                    fitted_scalers_pre=dict(fitted_scalers_pre),
                    train_vars=fn_tr,
                    test_vars=fn_te,
                    val_vars=fn_va,
                    split_seen_line=None,
                    loop_vars=set(),
                    neg_loop_vars=set(),
                    in_cv_loop=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    decomposers=dict(decomposers),
                    scalers=dict(scalers),
                    fitted_scalers_pre=dict(fitted_scalers_pre),
                    train_vars=set(train_vars),
                    test_vars=set(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=None,
                    loop_vars=set(),
                    neg_loop_vars=set(),
                    in_cv_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # Check manual chronological slicing split boundary
            is_cs, cs_tr, cs_te = _is_chronological_slice_assign(stmt)
            if is_cs:
                if split_seen_line is None:
                    split_seen_line = lineno
                train_vars.update(cs_tr)
                test_vars.update(cs_te)

            # Track object instantiations & train_test_split unpacking
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                raw_targets = list(stmt.targets) if isinstance(stmt, ast.Assign) else [stmt.target]
                assign_targets = _extract_assign_targets(raw_targets)
                val = stmt.value
                if isinstance(val, ast.Call):
                    cname = _get_call_name(val)
                    if cname in _PY_DECOMP_CLASSES and not val.args:
                        for t in assign_targets:
                            decomposers[t] = cname
                    elif cname in _PY_STATEFUL_SCALERS and not _is_inside_pipeline(parent_map, val):
                        for t in assign_targets:
                            scalers[t] = cname
                    elif cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        for idx_e, elt in enumerate(raw_targets[0].elts):
                            if isinstance(elt, ast.Name):
                                if idx_e % 2 == 0:
                                    train_vars.add(elt.id)
                                elif _VAL_VAR_RE.search(elt.id):
                                    val_vars.add(elt.id)
                                else:
                                    test_vars.add(elt.id)

                # Check if a previously created negative-shift target col is explicitly pulled into feature matrix X!
                if target_shift_cols and any(re.match(r"^(?:x|x_?\w*|feat\w*|features|predictors)$", t, re.I) for t in assign_targets):
                    is_drop_only = isinstance(val, ast.Call) and _get_call_name(val) == "drop"
                    inspect_root: ast.AST = val
                    if isinstance(val, ast.Call) and _get_call_name(val) == "train_test_split" and val.args:
                        # For train_test_split(X_arg, y_arg, ...), inspect ONLY X_arg (args[0]), not y_arg!
                        inspect_root = val.args[0]
                    if not is_drop_only:
                        rhs_strs = {
                            sub.value
                            for sub in ast.walk(inspect_root)
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                        }
                        leaked_tcols = sorted(rhs_strs & set(target_shift_cols.keys()))
                        if leaked_tcols:
                            _emit(
                                "Future-shifted target column included in feature matrix X",
                                f"Feature assignment at {doc.format_location(lineno)} includes future-shifted "
                                f"column(s) {', '.join(leaked_tcols)} created via `shift(-k)`.",
                                lineno,
                                {
                                    "language": "python",
                                    "leakage_type": "future_shift_in_features",
                                    "columns": leaked_tcols,
                                },
                            )

            # Inspect all direct calls in statement
            stmt_calls = _direct_calls_in_stmt(stmt)
            for call in stmt_calls:
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)
                if _is_inside_pipeline(parent_map, call):
                    continue

                # --- 2A: Global Signal Decomposition / Acausal Filtering ---
                decomp_name = _is_decomp_call(call)
                if decomp_name:
                    arg_nodes: list[ast.AST] = list(call.args) + [kw.value for kw in call.keywords]
                    if not arg_nodes:
                        arg_nodes = [call]
                    if any(_is_causal_loop_slice(an, loop_vars) for an in arg_nodes):
                        continue
                    te_hits = sorted({h for an in arg_nodes for h in _test_hits(an)})
                    is_tr = any(_is_train_expr(an) for an in arg_nodes)
                    if te_hits and not is_tr:
                        _emit(
                            f"Acausal full-horizon decomposition `{decomp_name}()` applied to test series",
                            f"`{decomp_name}()` at {doc.format_location(cline)} decomposes test-set variable(s) "
                            f"{', '.join(te_hits)} as a full batch, leaking future test values into earlier steps.",
                            cline,
                            {
                                "language": "python",
                                "leakage_type": "test_batch_decomposition",
                                "method": decomp_name,
                                "test_vars": te_hits,
                            },
                        )
                    elif has_any_split_or_cv and split_seen_line is None and not in_cv_loop and not is_tr:
                        _emit(
                            f"Pre-split full-series decomposition `{decomp_name}()` causes temporal look-ahead leakage",
                            f"`{decomp_name}()` at {doc.format_location(cline)} decomposes the entire time series "
                            "BEFORE train/test splitting, leaking future test-set signal structure into training IMFs/components.",
                            cline,
                            {
                                "language": "python",
                                "leakage_type": "presplit_signal_decomposition",
                                "method": decomp_name,
                            },
                        )
                    continue

                # Centered rolling window `.rolling(..., center=True)`
                if cname == "rolling":
                    is_centered = any(
                        kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                        for kw in call.keywords
                    )
                    if is_centered:
                        recv_expr = call.func.value if isinstance(call.func, ast.Attribute) else call
                        if not _is_causal_loop_slice(recv_expr, loop_vars):
                            if has_any_split_or_cv or _test_hits(recv_expr):
                                _emit(
                                    "Centered rolling window `rolling(center=True)` leaks future observations",
                                    f"Acausal `.rolling(..., center=True)` at {doc.format_location(cline)} uses "
                                    "future observations ahead of timestamp t.",
                                    cline,
                                    {
                                        "language": "python",
                                        "leakage_type": "centered_rolling_lookahead",
                                        "method": "rolling(center=True)",
                                    },
                                )
                    continue

                # --- 2D: Future lag `shift(-k)` leaking into features `X` ---
                if cname == "shift":
                    # Skip spatial/tensor axis shifts (e.g. PDE advection `u.shift(-1, dim=...)` or `c.shift(-1, dim)`)
                    if any(kw.arg in ("dim", "dims", "axis") for kw in call.keywords):
                        continue
                    if len(call.args) >= 2:
                        arg1 = call.args[1]
                        if (
                            (isinstance(arg1, ast.Name) and arg1.id.lower() in ("dim", "dims", "axis", "d", "ax"))
                            or (isinstance(arg1, ast.Constant) and isinstance(arg1.value, int))
                        ):
                            continue
                    # Skip timestamp/date deduplication & inter-event interval arithmetic (`df['time'].shift(-1)`)
                    recv_expr_sh = call.func.value if isinstance(call.func, ast.Attribute) else None
                    if recv_expr_sh is not None:
                        if isinstance(recv_expr_sh, ast.Subscript) and isinstance(recv_expr_sh.slice, ast.Constant) and isinstance(recv_expr_sh.slice.value, str):
                            if re.match(r"^(?:time|timestamp|datetime|date|t|ts|start_?time|end_?time|onset|offset|idx|index)$", recv_expr_sh.slice.value.strip(), re.I):
                                continue
                        recv_names_sh = _collect_names_and_attrs(recv_expr_sh)
                        if recv_names_sh & {"diff", "timestamp", "timestamps", "datetime", "dates"} and not has_any_split_or_cv:
                            continue
                    sh_arg = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg == "periods"), None)
                    if sh_arg is not None:
                        is_neg, arg_repr = _is_negative_shift_arg(sh_arg, neg_loop_vars)
                        if is_neg:
                            is_tgt, col_or_var = _extract_target_colname(stmt)
                            if is_tgt:
                                if col_or_var:
                                    target_shift_cols[col_or_var] = cline
                            else:
                                # Skip pure ETL / ethogram `.shift(-1)` in scripts with ZERO ML/split/forecast/lag context
                                has_shift_ml_or_lag_ctx = (
                                    has_any_split_or_cv
                                    or bool(neg_loop_vars)
                                    or bool(re.search(r"(?:lag|lead|feat|pred|forecast)", col_or_var or "", re.I))
                                    or bool(
                                        re.search(
                                            r"\b(?:sklearn|xgboost|lightgbm|catboost|torch|keras|tensorflow|"
                                            r"fit\s*\(|predict\s*\(|train_test_split|TimeSeriesSplit|KFold|RandomForest|"
                                            r"GradientBoosting|LinearRegression|XGB|LGBM|LSTM|GRU)\b",
                                            doc.source,
                                        )
                                    )
                                )
                                if has_shift_ml_or_lag_ctx:
                                    _emit(
                                        f"Future lag `shift({arg_repr})` leaks future values into feature matrix",
                                        f"Negative shift `.shift({arg_repr})` at {doc.format_location(cline)} writes "
                                        f"future observations into non-target feature `{col_or_var or 'X'}`.",
                                        cline,
                                        {
                                            "language": "python",
                                            "leakage_type": "future_shift_in_features",
                                            "shift_arg": arg_repr,
                                            "target": col_or_var,
                                        },
                                    )
                    continue

                # --- 2C: Pre-split full-timeline `interpolate()` / `bfill()` / `MinMaxScaler`/`StandardScaler` ---
                if cname in ("interpolate", "interp1d"):
                    full_cname = _get_full_attr_name(call.func).lower()
                    # Skip PyTorch spatial tensor/Grad-CAM upsampling (`F.interpolate`, `nn.functional.interpolate`)
                    # and ObsPy seismic waveform resampling (`stream.interpolate(sampling_rate=...)`)
                    kw_names = {kw.arg for kw in call.keywords if kw.arg}
                    if (
                        full_cname in ("f.interpolate", "nn.functional.interpolate", "torch.nn.functional.interpolate", "functional.interpolate")
                        or bool(kw_names & {"scale_factor", "align_corners", "recompute_scale_factor", "antialias", "sampling_rate"})
                        or any(
                            kw.arg == "mode"
                            and isinstance(kw.value, ast.Constant)
                            and str(kw.value.value).lower() in ("bilinear", "bicubic", "trilinear", "nearest", "area", "nearest-exact")
                            for kw in call.keywords
                        )
                    ):
                        continue
                    recv_expr = call.func.value if isinstance(call.func, ast.Attribute) else (call.args[0] if call.args else call)
                    if not _is_causal_loop_slice(recv_expr, loop_vars):
                        is_tr = _is_train_expr(recv_expr)
                        te_hits = _test_hits(recv_expr)
                        if te_hits and not is_tr:
                            _emit(
                                f"Two-sided interpolation `{cname}()` applied directly to test series",
                                f"`{cname}()` at {doc.format_location(cline)} interpolates across future test points "
                                f"in {', '.join(te_hits)}.",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "test_interpolation_lookahead",
                                    "method": cname,
                                },
                            )
                        elif has_any_split_or_cv and split_seen_line is None and not in_cv_loop and not is_tr:
                            _emit(
                                f"Pre-split full-timeline `{cname}()` leaks future values across split boundary",
                                f"Full-series `{cname}()` at {doc.format_location(cline)} runs BEFORE train/test "
                                "splitting, interpolating across the train-test temporal boundary using future observations.",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "presplit_interpolation",
                                    "method": cname,
                                },
                            )
                    continue

                if cname in ("bfill", "backfill") or (
                    cname == "fillna"
                    and any(
                        kw.arg == "method"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                        and kw.value.value.lower() in ("bfill", "backfill")
                        for kw in call.keywords
                    )
                ):
                    if has_any_split_or_cv:
                        _emit(
                            "Backward-fill `bfill()` leaks future observations into past timestamps",
                            f"Acausal backward fill at {doc.format_location(cline)} copies future values "
                            "backwards into earlier timestamps.",
                            cline,
                            {
                                "language": "python",
                                "leakage_type": "backward_fill_lookahead",
                                "method": cname,
                            },
                        )
                    continue

                if cname in ("fit", "fit_transform"):
                    sc_cls = _resolve_scaler(call)
                    if sc_cls and call.args:
                        arg0 = call.args[0]
                        if _is_causal_loop_slice(arg0, loop_vars):
                            continue
                        is_tr = _is_train_expr(arg0)
                        te_hits = _test_hits(arg0)
                        if te_hits and not is_tr:
                            _emit(
                                f"Scaler/preprocessor `{sc_cls}.{cname}()` fitted directly on test series",
                                f"`{sc_cls}.{cname}()` at {doc.format_location(cline)} fits on held-out test "
                                f"data ({', '.join(te_hits)}).",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "direct_test_scaler_fit",
                                    "scaler": sc_cls,
                                    "test_vars": te_hits,
                                },
                            )
                        elif has_any_split_or_cv and split_seen_line is None and not in_cv_loop and not is_tr:
                            _emit(
                                f"Pre-split full-timeline `{sc_cls}.{cname}()` leaks future distribution statistics",
                                f"`{sc_cls}.{cname}()` at {doc.format_location(cline)} fits on the full timeline "
                                "BEFORE train/test splitting, leaking future min/max/mean/std into training.",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "presplit_full_timeline_scaler",
                                    "scaler": sc_cls,
                                },
                            )
                            if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
                                fitted_scalers_pre[call.func.value.id] = (sc_cls, cline)

                # --- 2B: Shuffled Random Split on Time-Ordered Data ---
                if cname in _PY_RANDOM_SPLITTERS or cname in _PY_CV_EVAL_FUNCS or cname in _PY_CLEAN_TEMPORAL_SPLITTERS:
                    if split_seen_line is None:
                        split_seen_line = cline

                if has_ts_ctx and not has_clean_ts_split:
                    if cname == "train_test_split":
                        is_shuffle_false = any(
                            kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                            for kw in call.keywords
                        )
                        if not is_shuffle_false:
                            _emit(
                                "Shuffled `train_test_split()` on time-ordered data causes temporal look-ahead",
                                f"`train_test_split()` at {doc.format_location(cline)} defaults to or sets "
                                "`shuffle=True` on time-series data without `shuffle=False` or `TimeSeriesSplit`.",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "shuffled_temporal_split",
                                    "splitter": "train_test_split",
                                    "context": ts_ctx_ev,
                                },
                            )
                    elif cname in ("KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold", "random_split"):
                        _emit(
                            f"Non-chronological `{cname}()` on time-ordered data causes temporal look-ahead",
                            f"`{cname}()` at {doc.format_location(cline)} places future observations into "
                            "training folds for earlier test periods; use `TimeSeriesSplit` or chronological holdout.",
                            cline,
                            {
                                "language": "python",
                                "leakage_type": "shuffled_temporal_split",
                                "splitter": cname,
                                "context": ts_ctx_ev,
                            },
                        )
                    elif cname in _PY_CV_EVAL_FUNCS:
                        has_groups_kw = any(
                            kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                            for kw in call.keywords
                        )
                        cv_kw = next((kw.value for kw in call.keywords if kw.arg == "cv"), None)
                        is_int_or_default = cv_kw is None or (isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int))
                        if not has_groups_kw and is_int_or_default:
                            _emit(
                                f"Unordered CV `{cname}()` on time-ordered data without `TimeSeriesSplit`",
                                f"`{cname}()` at {doc.format_location(cline)} uses standard K-fold CV on "
                                "time-series data instead of `TimeSeriesSplit`.",
                                cline,
                                {
                                    "language": "python",
                                    "leakage_type": "shuffled_temporal_split",
                                    "splitter": cname,
                                    "context": ts_ctx_ev,
                                },
                            )

            # Compound statements
            if isinstance(stmt, ast.For):
                new_lvars = set(loop_vars)
                new_neg_lvars = set(neg_loop_vars)
                tgt_names = _extract_assign_targets([stmt.target])
                new_lvars.update(tgt_names)
                # Detect `for k in range(-3, 4):` -> `k` takes negative values!
                if isinstance(stmt.iter, ast.Call) and _get_call_name(stmt.iter) == "range" and len(stmt.iter.args) >= 2:
                    a0 = stmt.iter.args[0]
                    is_neg_start, _ = _is_negative_shift_arg(a0, set())
                    if is_neg_start:
                        new_neg_lvars.update(tgt_names)
                elif isinstance(stmt.iter, (ast.List, ast.Tuple)):
                    if any(_is_negative_shift_arg(elt, set())[0] for elt in stmt.iter.elts):
                        new_neg_lvars.update(tgt_names)

                iter_calls = {
                    _get_call_name(sub) for sub in ast.walk(stmt.iter) if isinstance(sub, ast.Call)
                }
                is_cv_for = in_cv_loop or ("split" in iter_calls)
                if is_cv_for and split_seen_line is None:
                    split_seen_line = lineno
                for_tr = set(train_vars)
                for_te = set(test_vars)
                if is_cv_for and isinstance(stmt.target, (ast.Tuple, ast.List)) and len(stmt.target.elts) >= 2:
                    if isinstance(stmt.target.elts[0], ast.Name):
                        for_tr.add(stmt.target.elts[0].id)
                    if isinstance(stmt.target.elts[1], ast.Name):
                        for_te.add(stmt.target.elts[1].id)
                _analyze_block(
                    stmt.body,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=for_tr,
                    test_vars=for_te,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=new_lvars,
                    neg_loop_vars=new_neg_lvars,
                    in_cv_loop=is_cv_for,
                )
            elif isinstance(stmt, ast.While):
                _analyze_block(
                    stmt.body,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=loop_vars,
                    neg_loop_vars=neg_loop_vars,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.If):
                _analyze_block(
                    stmt.body,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=loop_vars,
                    neg_loop_vars=neg_loop_vars,
                    in_cv_loop=in_cv_loop,
                )
                _analyze_block(
                    stmt.orelse,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=loop_vars,
                    neg_loop_vars=neg_loop_vars,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.With):
                _analyze_block(
                    stmt.body,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=loop_vars,
                    neg_loop_vars=neg_loop_vars,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.Try):
                _analyze_block(
                    stmt.body,
                    decomposers=decomposers,
                    scalers=scalers,
                    fitted_scalers_pre=fitted_scalers_pre,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    loop_vars=loop_vars,
                    neg_loop_vars=neg_loop_vars,
                    in_cv_loop=in_cv_loop,
                )

        return split_seen_line

    _analyze_block(
        tree.body,
        decomposers={},
        scalers={},
        fitted_scalers_pre={},
        train_vars=set(),
        test_vars=set(),
        val_vars=set(),
        split_seen_line=None,
        loop_vars=set(),
        neg_loop_vars=set(),
        in_cv_loop=False,
    )
    return alerts


# --- GEO-002 R Checker ---

_R_TS_CTX_RE = re.compile(
    r"\b(?:forecast|tseries|fable|tsibble|xts|zoo|imputeTS|Rlibeemd|EMD|VMDecomp|wavelets|waveslim|"
    r"auto\.arima|ets|nnetar|stl|mstl|decompose|ts\s*\(|as\.Date|as\.POSIXct|rolling_origin|"
    r"createTimeSlices|initial_time_split|time_?series|timeseries|streamflow|runoff|precipitation|"
    r"pm25|pm10|aqi|wind_speed|forecast|lag_?1|horizon)\b",
    re.IGNORECASE,
)
_R_TS_SPLIT_RE = re.compile(
    r"\b(?:initial_time_split|rolling_origin|createTimeSlices|createDataPartition|createFolds|"
    r"initial_split|vfold_cv|sample\.split|window\s*\(|ts_split)\b|"
    r"(?:train|tr|test|te)\w*\s*(?:<-|=)\s*\w+\s*\[\s*(?:1\s*:|\(\s*n_?train|n_?train|\w*split)|"
    r"\b(?:caret::train|train\s*\(|randomForest|ranger|xgboost|xgb\.train|auto\.arima|nnetar|fit\s*\()",
    re.IGNORECASE,
)
_R_CLEAN_TS_SPLIT_RE = re.compile(
    r"\b(?:initial_time_split|rolling_origin|createTimeSlices|timeslice|window\s*\(|ts_split|"
    r"blockCV|spatialsample|groupKFold|group_initial_split|group_vfold_cv)\b|"
    r"(?:train|tr)\w*\s*(?:<-|=)\s*\w+\s*\[\s*1\s*:",
    re.IGNORECASE,
)
_R_DECOMP_RE = re.compile(
    r"\b(stl|mstl|decompose|VMD|vmd|emd|eemd|ceemdan|dwt|modwt|wd|filtfilt|sgolayfilt|savgol)\s*\(|"
    r"\b(?:rollmean|rollapply)\s*\([^)]*align\s*=\s*['\"]center['\"]|"
    r"\bfilter\s*\([^)]*sides\s*=\s*2\b",
    re.IGNORECASE,
)
_R_PRESPLIT_INTERP_SCALE_RE = re.compile(
    r"\b(na\.approx|na\.spline|na\.interp|na_interpolation|preProcess|scale)\s*\(|"
    r"\b(na\.locf)\s*\([^)]*fromLast\s*=\s*(?:TRUE|T)\b",
    re.IGNORECASE,
)
_R_LEAD_FEAT_RE = re.compile(
    r"([A-Za-z0-9_.$]+)\s*(?:<-|=)\s*(?:dplyr::)?lead\s*\(|"
    r"([A-Za-z0-9_.$]+)\s*(?:<-|=)\s*(?:data\.table::)?shift\s*\([^)]*type\s*=\s*['\"]lead['\"]",
    re.IGNORECASE,
)
_R_TRAIN_TOKEN_RE = re.compile(r"\b(?:train|tr_?\w*|\w*_train)\b", re.IGNORECASE)
_R_TEST_TOKEN_RE = re.compile(r"\b(?:test|te_?\w*|\w*_test|holdout\w*)\b", re.IGNORECASE)


def check_geo002_r(doc: CodeDocument) -> list[Alert]:
    """GEO-002 R (`.R`/`.Rmd`) check (P0 CRITICAL): pre-split decomposition/interp/scale, shuffled TS split, future lead()."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)
    has_split_or_ml = bool(_R_TS_SPLIT_RE.search(full_live))
    has_ts_ctx = bool(_R_TS_CTX_RE.search(full_live))
    has_clean_ts = bool(_R_CLEAN_TS_SPLIT_RE.search(full_live))

    alerts: list[Alert] = []
    split_seen = False

    for st in stmts:
        txt = st.text
        is_split_stmt = bool(
            re.search(
                r"\b(?:initial_time_split|rolling_origin|createTimeSlices|createDataPartition|createFolds|"
                r"initial_split|vfold_cv|sample\.split|window\s*\(|ts_split)\b|"
                r"(?:train|tr)\w*\s*(?:<-|=)\s*\w+\s*\[\s*1\s*:",
                txt,
                re.I,
            )
        )
        if is_split_stmt:
            split_seen = True

        # 2D: future `lead()` into non-target feature (require split/ML context so pure ETL scripts do not fire)
        m_lead = _R_LEAD_FEAT_RE.search(txt)
        if m_lead and has_split_or_ml:
            lhs = next((g for g in m_lead.groups() if g), "")
            lhs_col = lhs.split("$")[-1]
            if not _TARGET_COL_NAME_RE.search(lhs_col):
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Future `lead()` look-ahead leaked into R feature column",
                        message=f"R `lead()` at {doc.format_location(st.lineno)} writes future values into non-target `{lhs}`.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "leakage_type": "future_shift_in_features", "target": lhs},
                    )
                )

        # 2A: pre-split global decomposition / centered rolling / filtfilt
        m_dec = _R_DECOMP_RE.search(txt)
        if m_dec and has_split_or_ml:
            meth = next((g for g in m_dec.groups() if g), "acausal_decomp")
            # Causal loop slice check (e.g. `1:t`)
            is_causal_loop = st.in_any_loop and any(re.search(rf"\b1\s*:\s*{re.escape(lv)}\b", txt) for lv in st.loop_vars)
            is_train_arg = bool(_R_TRAIN_TOKEN_RE.search(txt)) and not bool(_R_TEST_TOKEN_RE.search(txt))
            if not is_causal_loop and not is_train_arg and (not split_seen or _R_TEST_TOKEN_RE.search(txt)) and not st.in_cv_loop:
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Pre-split full-series decomposition `{meth}()` in R causes temporal look-ahead",
                        message=f"R `{meth}()` at {doc.format_location(st.lineno)} decomposes across train/test boundaries.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "leakage_type": "presplit_signal_decomposition", "method": meth},
                    )
                )

        # 2C: pre-split interpolation / scaling / backward fill
        m_sc = _R_PRESPLIT_INTERP_SCALE_RE.search(txt)
        if m_sc and has_split_or_ml:
            meth = next((g for g in m_sc.groups() if g), "scale")
            # For generic R `scale()`, require genuine time-series context (GEO-002 is temporal look-ahead!)
            if meth.lower() == "scale" and not has_ts_ctx:
                continue
            # Skip `caret::train(..., preProcess = ...)` which is clean inside CV, `pheatmap()`,
            # and in-formula predictor centering inside purely explanatory mixed/regression models
            # (e.g., `lmer(RR ~ scale(x) + (1|site))` with no train/test split in script).
            is_explanatory_formula_scale = (
                meth.lower() == "scale"
                and "~" in txt
                and bool(re.search(r"\b(?:lm|glm|lmer|glmer|lme|gls|gam|bam|brm|rma|rma\.mv|glmmTMB|clmm)\s*\(", txt))
                and not split_seen
                and not bool(_R_TEST_TOKEN_RE.search(txt))
            )
            if (
                not re.search(r"\b(?:caret::)?train\s*\(", txt, re.I)
                and not re.search(r"\bpheatmap\s*\(", txt, re.I)
                and not is_explanatory_formula_scale
            ):
                is_train_arg = bool(_R_TRAIN_TOKEN_RE.search(txt)) and not bool(_R_TEST_TOKEN_RE.search(txt))
                if not is_train_arg and not st.in_cv_loop and (not split_seen or _R_TEST_TOKEN_RE.search(txt)):
                    alerts.append(
                        Alert(
                            rule_id="GEO-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title=f"Pre-split full-timeline `{meth}()` in R leaks future statistics",
                            message=f"R `{meth}()` at {doc.format_location(st.lineno)} runs before train/test splitting or on test data.",
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "leakage_type": "presplit_full_timeline_scaler", "method": meth},
                        )
                    )

        # 2B: shuffled random split on time-ordered R data
        if has_ts_ctx and not has_clean_ts:
            m_rand = _R_RANDOM_SPLIT_RE.search(txt)
            if m_rand or _R_SAMPLE_SPLIT_RE.search(txt):
                sp_name = next((g for g in m_rand.groups() if g), "sample()") if m_rand else "sample()"
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Shuffled random split on R time-series data causes temporal look-ahead",
                        message=(
                            f"R random splitter `{sp_name}` at {doc.format_location(st.lineno)} shuffles "
                            "time-ordered observations; use `initial_time_split`, `rolling_origin`, or `createTimeSlices`."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "leakage_type": "shuffled_temporal_split", "splitter": sp_name},
                    )
                )

    return alerts


# --- GEO-002 MATLAB Checker ---

_M_TS_CTX_RE = re.compile(
    r"\b(?:timetable|datetime|lstmLayer|gruLayer|sequenceInputLayer|narxnet|timedelaynet|"
    r"vmd|emd|eemd|ceemdan|wavedec|modwt|wdenoise|sgolayfilt|filtfilt|arima|estimate|forecast|"
    r"streamflow|runoff|precipitation|precip|pm25|pm10|aqi|wind_speed|soil_moisture|water_level|"
    r"numTimeStepsTrain|lookback|horizon|lag|lags|time_?series|timeseries)\b",
    re.IGNORECASE,
)
_M_TS_SPLIT_OR_ML_RE = re.compile(
    r"\b(?:cvpartition|dividerand|divideblock|divideind|trainNetwork|trainnet|fitrensemble|fitrsvm|"
    r"fitrgp|fitrnet|fitrtree|TreeBagger|fitlm|crossval|predictAndUpdateState)\b|"
    r"(?:train|tr|test|te)\w*\s*=\s*\w+\s*\(\s*(?:1\s*:|\w*(?:split|n_?train|numTimeStepsTrain))",
    re.IGNORECASE,
)
_M_CLEAN_TS_SPLIT_RE = re.compile(
    r"\b(?:divideblock|divideind|spatial_?block|station_?holdout)\b|"
    r"(?:dataTrain|XTrain|X_?train|yTrain|y_?train|train_?data|train_?x|tr_?data)\s*=\s*\w+\s*\(\s*1\s*:",
    re.IGNORECASE,
)
_M_DECOMP_RE = re.compile(
    r"\b(vmd|emd|eemd|ceemdan|wavedec|modwt|dwt|wdenoise|sgolayfilt|filtfilt)\s*\(",
    re.IGNORECASE,
)
_M_PRESPLIT_SCALE_INTERP_RE = re.compile(
    r"\b(normalize|zscore|mapminmax|rescale|interp1)\s*\(|"
    r"\b(fillmissing)\s*\([^)]*['\"](?:linear|spline|pchip|makima|next|movmean|movmedian)['\"]",
    re.IGNORECASE,
)
_M_TRAIN_TOKEN_RE = re.compile(r"\b(?:dataTrain|XTrain|YTrain|X_?train|y_?train|train_?\w*|\w*_train|tr_?\w*)\b", re.IGNORECASE)
_M_TEST_TOKEN_RE = re.compile(r"\b(?:dataTest|XTest|YTest|X_?test|y_?test|test_?\w*|\w*_test|te_?\w*)\b", re.IGNORECASE)
_M_FUTURE_SHIFT_RE = re.compile(
    r"\b(X\w*|feat\w*|features\w*)\s*(?:\([^)]*\))?\s*=\s*.*?(?:circshift\s*\([^,]+,\s*-\d+|"
    r"\w+\s*\(\s*(?:t|i|idx)\s*\+\s*\d+)",
    re.IGNORECASE,
)


def check_geo002_matlab(doc: CodeDocument) -> list[Alert]:
    """GEO-002 MATLAB (`.m`) check (P0 CRITICAL): pre-split VMD/EMD/wavelet/normalize/fillmissing, shuffled TS split, future lag."""
    if doc.language != "matlab":
        return []
    stmts = _parse_matlab_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)
    has_split_or_ml = bool(_M_TS_SPLIT_OR_ML_RE.search(full_live))
    has_ts_ctx = bool(_M_TS_CTX_RE.search(full_live))
    has_clean_ts = bool(_M_CLEAN_TS_SPLIT_RE.search(full_live))

    alerts: list[Alert] = []
    split_seen = False

    for st in stmts:
        txt = st.text
        is_split_stmt = bool(
            re.search(
                r"\b(?:cvpartition|dividerand|divideblock|divideind)\s*\(|"
                r"(?:dataTrain|XTrain|X_?train|yTrain|y_?train|train_?\w*|XTest|X_?test|dataTest)\s*=\s*\w+\s*\(\s*(?:1\s*:|\w*(?:split|n_?train|numTimeStepsTrain))",
                txt,
                re.I,
            )
        )
        if is_split_stmt:
            split_seen = True

        # 2D: future shift/lead in feature matrix X
        if _M_FUTURE_SHIFT_RE.search(txt):
            alerts.append(
                Alert(
                    rule_id="GEO-002",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Future time-step look-ahead leaked into MATLAB feature matrix",
                    message=f"MATLAB statement at {doc.format_location(st.lineno)} indexes future timestamp (t+k / negative circshift) into features.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "matlab", "leakage_type": "future_shift_in_features"},
                )
            )

        # 2A: pre-split global VMD/EMD/wavelet/filtfilt/sgolayfilt
        m_dec = _M_DECOMP_RE.search(txt)
        if m_dec and has_split_or_ml:
            meth = m_dec.group(1)
            is_causal_loop = st.in_any_loop and any(re.search(rf"\b1\s*:\s*{re.escape(lv)}\b", txt) for lv in st.loop_vars)
            is_train_arg = bool(_M_TRAIN_TOKEN_RE.search(txt)) and not bool(_M_TEST_TOKEN_RE.search(txt))
            if not is_causal_loop and not is_train_arg and not st.in_cv_loop and (not split_seen or _M_TEST_TOKEN_RE.search(txt)):
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Pre-split full-series decomposition `{meth}()` in MATLAB causes temporal look-ahead",
                        message=f"MATLAB `{meth}()` at {doc.format_location(st.lineno)} decomposes the full series across the train/test split.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "matlab", "leakage_type": "presplit_signal_decomposition", "method": meth},
                    )
                )

        # 2C: pre-split normalize/zscore/mapminmax/fillmissing(linear|spline|next)
        m_sc = _M_PRESPLIT_SCALE_INTERP_RE.search(txt)
        if m_sc and has_split_or_ml:
            meth = next((g for g in m_sc.groups() if g), "normalize")
            # Allow `mapminmax('apply', XTest, ps)` which applies training params cleanly!
            if re.search(r"mapminmax\s*\(\s*['\"]apply['\"]", txt, re.I):
                continue
            is_train_arg = bool(_M_TRAIN_TOKEN_RE.search(txt)) and not bool(_M_TEST_TOKEN_RE.search(txt))
            if not is_train_arg and not st.in_cv_loop and (not split_seen or _M_TEST_TOKEN_RE.search(txt)):
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Pre-split full-timeline `{meth}()` in MATLAB leaks future statistics",
                        message=f"MATLAB `{meth}()` at {doc.format_location(st.lineno)} operates on the full series before splitting or directly on test data.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "matlab", "leakage_type": "presplit_full_timeline_scaler", "method": meth},
                    )
                )

        # 2B: shuffled random split on MATLAB time-series data
        if has_ts_ctx and not has_clean_ts:
            m_rand = _M_RANDOM_SPLIT_RE.search(txt)
            if m_rand:
                sp_name = next((g for g in m_rand.groups() if g), "cvpartition")
                alerts.append(
                    Alert(
                        rule_id="GEO-002",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Shuffled random split on MATLAB time-series data causes temporal look-ahead",
                        message=(
                            f"MATLAB random splitter `{sp_name}` at {doc.format_location(st.lineno)} shuffles "
                            "time-ordered observations; use chronological slicing `1:nTrain` or `divideblock`."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "matlab", "leakage_type": "shuffled_temporal_split", "splitter": sp_name},
                    )
                )

    return alerts


def check_geo002_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "python":
        return check_geo002_python(doc)
    if doc.language == "r":
        return check_geo002_r(doc)
    if doc.language == "matlab":
        return check_geo002_matlab(doc)
    return []


def _has_disjoint_spatial_groups(train_table: TableData, test_table: TableData) -> bool:
    """Return True if tables carry a spatial/station group key whose train and test IDs are completely disjoint."""
    tr_norm = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}
    for gk in _GEO_GROUP_KEYS:
        gkn = _norm_header(gk)
        if gkn in tr_norm and gkn in te_norm:
            ti, ej = tr_norm[gkn], te_norm[gkn]
            tr_ids = {cid for r in train_table.rows if ti < len(r) and (cid := _canonicalize_station_id(r[ti])) is not None}
            te_ids = {cid for r in test_table.rows if ej < len(r) and (cid := _canonicalize_station_id(r[ej])) is not None}
            if tr_ids and te_ids and tr_ids.isdisjoint(te_ids):
                return True
    return False


def check_geo002_tabular(tables: Sequence[TableData]) -> list[Alert]:
    """GEO-002 Tabular check: future timestamps leaking into training set on time-series splits."""
    alerts: list[Alert] = []
    pairs: list[tuple[TableData, TableData]] = list(_pair_train_test_tables(tables))
    for tbl in tables:
        sp = _split_single_table(tbl)
        if sp is not None:
            pairs.append((sp[0], sp[1]))

    for tr, te in pairs:
        is_chrono, diag = _is_strictly_chronological_pair(tr, te)
        if is_chrono or not diag or diag.get("n_future_in_train", 0) <= 0:
            continue
        # Clean spatial holdout guard: disjoint stations spanning the same years is valid spatial generalization!
        explicit_temporal_name = bool(
            re.search(r"(?:temporal|prospective|forecast|chronolog|future)", f"{tr.name} {te.name} {te.source_file or ''}", re.I)
        )
        if not explicit_temporal_name and _has_disjoint_spatial_groups(tr, te):
            continue
        alerts.append(
            Alert(
                rule_id="GEO-002",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title=f"Temporal split leakage on `{diag['temporal_col']}` (future rows in train)",
                message=(
                    f"{diag['n_future_in_train']}/{diag['n_train_ts']} training rows in `{tr.name}` have "
                    f"`{diag['temporal_col']}` later than the earliest test timestamp in `{te.name}` "
                    f"(train_max={diag['train_max']} > test_min={diag['test_min']})."
                ),
                file=te.source_file or tr.source_file,
                location=f"{tr.name} vs {te.name} col `{diag['temporal_col']}`",
                evidence={"leakage_type": "tabular_temporal_overlap", **diag},
            )
        )
    return alerts
