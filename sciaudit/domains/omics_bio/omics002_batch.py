"""Modular domain submodule `omics_bio.omics002_batch` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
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
    count_delims_outside_quotes as _count_delims_outside_quotes,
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
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Sequence,
    _collect_names,
    _collect_names_and_attrs,
    _direct_calls_in_stmt,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _is_inside_pipeline,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    re,
)
from .omics001_splits import (
    _PY_CV_EVAL_FUNCS,
    _PY_GROUP_SPLITTERS,
    _PY_RANDOM_SPLITTERS,
    _R_SUPERVISED_ML_HINT_RE,
)


# =============================================================================
# 5. OMICS-002: Pre-Split Global Batch Correction, Normalization & HVG Leakage
# =============================================================================

_PY_OMICS_INPLACE_OR_FUNC_PREPS: frozenset[str] = frozenset(
    {
        "combat",
        "pycombat",
        "pycombat_norm",
        "pycombat_seq",
        "harmony_integrate",
        "run_harmony",
        "integrate_scanpy",
        "bbknn",
        "mnn_correct",
        "highly_variable_genes",
        "scale",
        "regress_out",
        "pca",
        "neighbors",
        "umap",
        "tsne",
        "diffmap",
    }
)
# Exclude cell-wise / sample-independent stateless transforms (`normalize_total`, `log1p`, `filter_cells`)
_PY_STATELESS_OMICS_PREPS: frozenset[str] = frozenset(
    {"normalize_total", "log1p", "filter_cells", "calculate_qc_metrics", "log2"}
)
_PY_SKLEARN_PREPS: frozenset[str] = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "PCA",
        "TruncatedSVD",
        "FastICA",
        "NMF",
        "VarianceThreshold",
        "SMOTE",
        "ADASYN",
        "BorderlineSMOTE",
        "SVMSMOTE",
        "RandomOverSampler",
    }
)
_PY_ALL_SPLIT_FUNCS: frozenset[str] = (
    _PY_RANDOM_SPLITTERS
    | _PY_GROUP_SPLITTERS
    | _PY_CV_EVAL_FUNCS
    | frozenset({"train_valid_test_split", "k_fold_split"})
)

_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|adata_?train|adata_?tr|train_?(?:x|y|df|data|dataset|ds|set|"
    r"adata|mat|matrix|expr|counts|idx|idxs|ind|index|indices|mask|loader|dl|split|donors?|patients?|samples?|seqs?)|"
    r"tr_?(?:x|y|df|adata|idx|idxs|ind|index|indices|mask|data|expr|counts|donors?)|dtrain|seu_?train|sce_?train|dds_?train)(?:$|_)",
    re.IGNORECASE,
)
_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|adata_?test|adata_?te|test_?(?:x|y|df|data|dataset|ds|set|"
    r"adata|mat|matrix|expr|counts|idx|idxs|ind|index|indices|mask|loader|dl|dataloader|split|files?|paths?|"
    r"donors?|patients?|samples?|seqs?|auc|auroc|auprc|acc|accuracy|f1|loss|mae|rmse|mse|r2|pcc|spearman|"
    r"score|prob|probs|pred|preds|err|error|metric|metrics|res|result|results)|"
    r"te_?(?:x|y|df|adata|idx|idxs|ind|index|indices|mask|data|expr|counts|auc|acc|f1|loss|r2|mae)|"
    r"dtest|holdout_?(?:x|y|df|data|dataset|ds|set|adata|loader|idx|expr|auc|acc|f1|loss)|"
    r"external_?(?:x|y|df|data|dataset|ds|set|adata|loader|idx|expr|auc|acc|f1|loss)|seu_?test|sce_?test|dds_?test)(?:$|_)",
    re.IGNORECASE,
)
_VAL_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|adata_?val|val_?(?:x|y|df|data|dataset|ds|set|adata|"
    r"mat|expr|counts|idx|idxs|ind|index|indices|mask|loader|dl|dataloader|split|files?|paths?|seqs?|"
    r"auc|auroc|auprc|acc|accuracy|f1|loss|mae|rmse|mse|r2|pcc|spearman|score|pred|preds|metric|metrics)|"
    r"valid_?(?:x|y|df|data|dataset|set|adata|idx|loader|dl|auc|acc|f1|loss|score)|"
    r"dev_?(?:x|y|df|data|set|adata|loader|auc|acc|loss))(?:$|_)",
    re.IGNORECASE,
)
_SPLITTER_VAR_RE = re.compile(
    r"(?:^|_)(?:kf|kfold|skf|gkf|sgkf|rkf|rskf|cv|splitter|gss|sss|logo|lpgo|tscv)(?:$|_|\d)",
    re.IGNORECASE,
)
_SUPERVISED_MODEL_RE = re.compile(
    r"\b(?:LogisticRegression|RandomForestClassifier|RandomForestRegressor|ExtraTreesClassifier|"
    r"GradientBoostingClassifier|HistGradientBoostingClassifier|XGBClassifier|XGBRegressor|"
    r"LGBMClassifier|LGBMRegressor|CatBoostClassifier|SVC|SVR|LinearSVC|MLPClassifier|MLPRegressor|"
    r"KNeighborsClassifier|GaussianNB|RidgeClassifier|Ridge|Lasso|ElasticNet|SGDClassifier|"
    r"roc_auc_score|accuracy_score|f1_score|balanced_accuracy_score|classification_report|"
    r"cross_val_score|cross_validate|cross_val_predict|GridSearchCV|RandomizedSearchCV|SCANVI)\b"
)


def _is_manual_global_scaling(expr: ast.AST) -> tuple[bool, str]:
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Div):
        return False, ""
    left_attrs = {a.lower() for a in _collect_names_and_attrs(expr.left)}
    right_attrs = {a.lower() for a in _collect_names_and_attrs(expr.right)}
    if ("mean" in left_attrs or "nanmean" in left_attrs) and ("std" in right_attrs or "nanstd" in right_attrs):
        return True, "manual_zscore_scaling"
    if ("min" in left_attrs or "nanmin" in left_attrs) and (
        ("max" in right_attrs or "nanmax" in right_attrs)
        and ("min" in right_attrs or "nanmin" in right_attrs)
    ):
        return True, "manual_minmax_scaling"
    return False, ""


def _is_omics_inplace_prep_call(call: ast.Call) -> str | None:
    """Return canonical name if `call` is a stateful Scanpy/Harmony/ComBat/scVI global preprocessing call."""
    cname = _get_call_name(call)
    full = _get_full_attr_name(call.func).lower()
    if cname in _PY_STATELESS_OMICS_PREPS:
        return None
    if cname in ("combat", "pycombat", "pycombat_norm", "pycombat_seq", "harmony_integrate", "run_harmony", "highly_variable_genes", "regress_out", "bbknn", "mnn_correct", "integrate_scanpy"):
        return full or cname
    if cname in ("scale", "pca", "neighbors", "umap", "tsne", "diffmap"):
        # Require scanpy-style module prefix (`sc.pp.scale`, `sc.tl.pca`, `scanpy.pp.pca`) so generic math/plotting doesn't collide
        if any(k in full for k in ("sc.pp.", "sc.tl.", "scanpy.pp.", "scanpy.tl.", "sc.external.")):
            return full
    return None


def _python_has_supervised_split_or_test(tree: ast.AST, live_nodes: Sequence[ast.AST]) -> bool:
    """v0.3.1 Guard: return True iff script contains a supervised split/CV boundary or explicit test matrix."""
    has_split_call = False
    has_cv_loop = False
    has_fit_call = False
    seen_train = False
    seen_test = False
    has_sup_model = False

    for node in live_nodes:
        if isinstance(node, ast.For) and _is_cv_for_loop(node, set()):
            has_cv_loop = True
        elif isinstance(node, ast.Call):
            cname = _get_call_name(node)
            if cname in _PY_ALL_SPLIT_FUNCS:
                has_split_call = True
            if cname == "split" and isinstance(node.func, ast.Attribute):
                recv = _get_full_attr_name(node.func.value).split(".", 1)[0]
                if _SPLITTER_VAR_RE.search(recv):
                    has_split_call = True
            if cname in ("fit", "predict", "predict_proba", "score"):
                has_fit_call = True
            if _SUPERVISED_MODEL_RE.search(cname):
                has_sup_model = True
        elif isinstance(node, ast.Name):
            if _TRAIN_VAR_RE.search(node.id):
                seen_train = True
            if _TEST_VAR_RE.search(node.id):
                seen_test = True
            if _SUPERVISED_MODEL_RE.search(node.id):
                has_sup_model = True

    has_train_and_test = seen_train and seen_test
    if has_split_call:
        return True
    if has_cv_loop and (has_fit_call or has_sup_model):
        return True
    if has_train_and_test and has_sup_model:
        return True
    # Also catch standalone test-set fit scripts (e.g. `X_test = scaler.fit_transform(X_test)`)
    if seen_test:
        for node in live_nodes:
            if isinstance(node, ast.Call):
                cname = _get_call_name(node)
                if cname in ("fit_transform", "fit", "fit_resample") or _is_omics_inplace_prep_call(node):
                    for a in node.args[:1]:
                        if any(_TEST_VAR_RE.search(n) for n in _collect_names(a)):
                            return True
    return False


def _is_cv_for_loop(loop_node: ast.For, splitter_vars: set[str]) -> bool:
    """Distinguish CV fold loops (`for tr, te in skf.split(...)`) from gene-screening loops (`for g in genes:`)."""
    iter_node = loop_node.iter
    if isinstance(iter_node, ast.Call):
        cname = _get_call_name(iter_node)
        if cname == "split" and isinstance(iter_node.func, ast.Attribute):
            recv = _get_full_attr_name(iter_node.func.value).split(".", 1)[0]
            if recv in splitter_vars or _SPLITTER_VAR_RE.search(recv):
                return True
            if isinstance(iter_node.func.value, ast.Call) and _get_call_name(iter_node.func.value) in _PY_ALL_SPLIT_FUNCS:
                return True
        if cname == "enumerate" and iter_node.args:
            inner = iter_node.args[0]
            if isinstance(inner, ast.Call) and _get_call_name(inner) == "split":
                return True
    tgt_names = {n.lower() for n in _collect_names(loop_node.target)}
    if any(re.search(r"^(?:fold|k_?fold|cv_?fold|tr_?idx|train_?idx|te_?idx|test_?idx)$", n) for n in tgt_names):
        return True
    iter_names = {n.lower() for n in _collect_names(iter_node)}
    if any(re.search(r"(?:folds|splits|cv_splits|n_folds|donor_folds)", n) for n in iter_names):
        return True
    return False


def check_omics002_python(doc: CodeDocument) -> list[Alert]:
    """OMICS-002 Python AST: pre-split global ComBat/Harmony/HVG/scale/PCA/imputation or direct test fit."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    # v0.3.1 Guard: Strictly IGNORE purely exploratory/unsupervised biology scripts!
    if not _python_has_supervised_split_or_test(tree, live_nodes):
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    splitter_vars: set[str] = set()
    viz_only_pca_vars: set[str] = set()
    # Identify 2D/3D visualization-only PCA instances (`PCA(n_components=2)` / `PCA(n_components=3)`)
    # whose projected output is only used for plotting (`plt`/`sns`/`scatter`/`savefig`), not ML modeling!
    _VIZ_PLOT_CALLS = frozenset({"scatter", "scatterplot", "plot", "savefig", "figure", "subplots", "imshow", "jointplot", "pairplot", "lmplot"})
    _ML_SINK_CALLS = _PY_ALL_SPLIT_FUNCS | frozenset({"fit", "predict", "predict_proba", "score", "split", "cross_val_score", "cross_validate"})
    pca_2d_objs: set[str] = set()
    for node in live_nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cn_n = _get_call_name(node.value)
            if cn_n in _PY_ALL_SPLIT_FUNCS:
                splitter_vars.update(_extract_assign_targets(list(node.targets)))
            elif cn_n == "PCA":
                n_comp_val = None
                if node.value.args and isinstance(node.value.args[0], ast.Constant) and isinstance(node.value.args[0].value, int):
                    n_comp_val = node.value.args[0].value
                for kw in node.value.keywords:
                    if kw.arg == "n_components" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                        n_comp_val = kw.value.value
                if n_comp_val in (2, 3):
                    pca_2d_objs.update(_extract_assign_targets(list(node.targets)))

    def _is_viz_only_pca_fit(call: ast.Call, assign_tgts: Sequence[str]) -> bool:
        if not isinstance(call.func, ast.Attribute):
            return False
        recv = call.func.value
        is_2d_pca = False
        if isinstance(recv, ast.Name) and recv.id in pca_2d_objs:
            is_2d_pca = True
        elif isinstance(recv, ast.Call) and _get_call_name(recv) == "PCA":
            n_comp_val = None
            if recv.args and isinstance(recv.args[0], ast.Constant) and isinstance(recv.args[0].value, int):
                n_comp_val = recv.args[0].value
            for kw in recv.keywords:
                if kw.arg == "n_components" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                    n_comp_val = kw.value.value
            if n_comp_val in (2, 3):
                is_2d_pca = True
        if not is_2d_pca or not assign_tgts:
            return False
        tgt_set = set(assign_tgts)
        used_in_plot = False
        used_in_ml = False
        for n in live_nodes:
            if isinstance(n, ast.Call):
                cn_u = _get_call_name(n)
                cnames = _collect_names(n)
                if cnames & tgt_set:
                    if cn_u in _VIZ_PLOT_CALLS:
                        used_in_plot = True
                    elif cn_u in _ML_SINK_CALLS:
                        used_in_ml = True
        return used_in_plot and not used_in_ml

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(title: str, message: str, lineno: int, evidence: dict[str, Any], severity: str = "CRITICAL", priority: str = "P0") -> None:
        key = (title, lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="OMICS-002",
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

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        preprocessors: dict[str, str],
        fitted_pre_split: dict[str, tuple[str, str, int]],
        pre_split_vars: dict[str, tuple[str, int]],
        scvi_full_models: dict[str, int],
        train_vars: set[str],
        test_vars: set[str],
        val_vars: set[str],
        split_seen_line: int | None,
        in_cv_loop: bool = False,
    ) -> int | None:
        def _is_train(expr: ast.AST) -> bool:
            return any(n in train_vars or _TRAIN_VAR_RE.search(n) for n in _collect_names(expr))

        def _test_hits(expr: ast.AST) -> list[str]:
            return sorted(
                {
                    n
                    for n in _collect_names(expr)
                    if (n in test_vars) or (_TEST_VAR_RE.search(n) and n not in train_vars and n not in val_vars)
                }
            )

        def _resolve_prep(call: ast.Call) -> str:
            if not isinstance(call.func, ast.Attribute):
                return ""
            recv = call.func.value
            if isinstance(recv, ast.Call):
                inner = _get_call_name(recv)
                if inner in _PY_SKLEARN_PREPS:
                    return inner
                if inner == "fit":
                    return _resolve_prep(recv)
            elif isinstance(recv, ast.Name):
                return preprocessors.get(recv.id, "")
            return ""

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        scvi_full_models=scvi_full_models,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_cv_loop=in_cv_loop,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        scvi_full_models=scvi_full_models,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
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
                    preprocessors=dict(preprocessors),
                    fitted_pre_split=dict(fitted_pre_split),
                    pre_split_vars=dict(pre_split_vars),
                    scvi_full_models=dict(scvi_full_models),
                    train_vars=fn_tr,
                    test_vars=fn_te,
                    val_vars=fn_va,
                    split_seen_line=None,
                    in_cv_loop=False,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    preprocessors=dict(preprocessors),
                    fitted_pre_split=dict(fitted_pre_split),
                    pre_split_vars=dict(pre_split_vars),
                    scvi_full_models=dict(scvi_full_models),
                    train_vars=set(train_vars),
                    test_vars=set(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=None,
                    in_cv_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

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
                # Propagate explicit train/test subsetting (e.g. `adata_train = adata[mask]`)
                if any(_TRAIN_VAR_RE.search(t) for t in assign_targets) or any(_TEST_VAR_RE.search(t) for t in assign_targets):
                    rhs_names = _collect_names(assign_value)
                    # Check if slicing a globally preprocessed `adata`/`X` into train/test subsets!
                    is_slice_split = isinstance(assign_value, (ast.Subscript, ast.Call, ast.Attribute)) and not (
                        isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in ("read_h5ad", "read_csv", "read_table", "transform")
                    )
                    if is_slice_split:
                        leaked_objs = [(v, pre_split_vars[v]) for v in sorted(rhs_names) if v in pre_split_vars]
                        if leaked_objs and not in_cv_loop:
                            vname, (op_name, op_line) = leaked_objs[0]
                            _emit(
                                "Pre-split global omics batch correction/normalization before train/test subsetting",
                                f"`{op_name}` was applied globally to `{vname}` at {doc.format_location(op_line)} "
                                f"BEFORE slicing into `{assign_targets[0]}` at {doc.format_location(lineno)}, "
                                "leaking test-cohort statistics into training.",
                                lineno,
                                {"preprocessor": op_name, "variable": vname, "prep_line": op_line, "split_target": assign_targets[0]},
                            )
                    for t in assign_targets:
                        if _TRAIN_VAR_RE.search(t):
                            train_vars.add(t)
                        elif _TEST_VAR_RE.search(t):
                            test_vars.add(t)
                        elif _VAL_VAR_RE.search(t):
                            val_vars.add(t)
                    if split_seen_line is None and any(_TEST_VAR_RE.search(t) for t in assign_targets):
                        split_seen_line = lineno

                if isinstance(assign_value, ast.Call):
                    cname = _get_call_name(assign_value)
                    if cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        for idx_e, elt in enumerate(raw_targets[0].elts):
                            if isinstance(elt, ast.Name):
                                if idx_e % 2 == 0:
                                    train_vars.add(elt.id)
                                elif _VAL_VAR_RE.search(elt.id):
                                    val_vars.add(elt.id)
                                else:
                                    test_vars.add(elt.id)

                    if cname in _PY_SKLEARN_PREPS and not _is_inside_pipeline(parent_map, assign_value):
                        for t in assign_targets:
                            preprocessors[t] = cname

                    # Track SCVI(adata) instantiated on full dataset before split
                    if cname == "SCVI" and split_seen_line is None and not in_cv_loop:
                        arg0 = assign_value.args[0] if assign_value.args else None
                        if arg0 is not None and not _is_train(arg0):
                            for t in assign_targets:
                                scvi_full_models[t] = lineno

                    # Track `vae.get_latent_representation()` from full-dataset SCVI
                    if cname == "get_latent_representation" and isinstance(assign_value.func, ast.Attribute):
                        recv_r = _get_full_attr_name(assign_value.func.value).split(".", 1)[0]
                        if recv_r in scvi_full_models and split_seen_line is None and not in_cv_loop:
                            for t in assign_targets:
                                pre_split_vars[t] = ("scvi.SCVI.get_latent_representation", scvi_full_models[recv_r])

                    # Assigned omics global preprocessing (e.g. `expr_bc = pycombat(expr, batch)`, `ho = hm.run_harmony(pca, meta, 'batch')`)
                    omics_op = _is_omics_inplace_prep_call(assign_value)
                    if omics_op and not _is_inside_pipeline(parent_map, assign_value):
                        arg0 = assign_value.args[0] if assign_value.args else None
                        arg0_te = _test_hits(arg0) if arg0 is not None else []
                        arg0_tr = _is_train(arg0) if arg0 is not None else False
                        if arg0_te and not arg0_tr:
                            _emit(
                                "Global omics preprocessing fitted directly on held-out test data",
                                f"`{omics_op}()` is fitted directly on held-out test object(s) {', '.join(arg0_te)} "
                                f"at {doc.format_location(lineno)}.",
                                lineno,
                                {"preprocessor": omics_op, "test_vars": arg0_te},
                            )
                        elif split_seen_line is None and not arg0_tr and not in_cv_loop:
                            for t in assign_targets:
                                pre_split_vars[t] = (omics_op, lineno)
                            if arg0 is not None:
                                for an in _collect_names(arg0):
                                    pre_split_vars[an] = (omics_op, lineno)

                    # Sklearn `.fit_transform()` / `.fit()` / `.transform()`
                    if cname in ("fit_transform", "fit_resample", "fit", "transform") and not _is_inside_pipeline(parent_map, assign_value):
                        t_cls = _resolve_prep(assign_value)
                        recv_name = (
                            assign_value.func.value.id
                            if isinstance(assign_value.func, ast.Attribute) and isinstance(assign_value.func.value, ast.Name)
                            else ""
                        )
                        arg0 = assign_value.args[0] if assign_value.args else None
                        arg0_te = _test_hits(arg0) if arg0 is not None else []
                        arg0_tr = _is_train(arg0) if arg0 is not None else False
                        if t_cls and cname in ("fit_transform", "fit_resample", "fit"):
                            if t_cls == "PCA" and _is_viz_only_pca_fit(assign_value, assign_targets):
                                pass
                            elif arg0_te and not arg0_tr:
                                _emit(
                                    "Stateful preprocessor fitted directly on held-out omics test data",
                                    f"`{t_cls}.{cname}()` is called directly on held-out test variable(s) "
                                    f"{', '.join(arg0_te)} at {doc.format_location(lineno)}, leaking test distribution.",
                                    lineno,
                                    {"preprocessor": t_cls, "method": cname, "test_vars": arg0_te},
                                )
                            elif split_seen_line is None and not arg0_tr and not in_cv_loop:
                                for t in assign_targets:
                                    pre_split_vars[t] = (t_cls, lineno)
                                if cname == "fit" and recv_name:
                                    fitted_pre_split[recv_name] = (
                                        t_cls,
                                        ",".join(sorted(_collect_names(arg0))) if arg0 is not None else "X",
                                        lineno,
                                    )
                        elif cname == "transform" and recv_name in fitted_pre_split:
                            f_cls, f_arg, f_line = fitted_pre_split[recv_name]
                            if arg0_tr or arg0_te:
                                _emit(
                                    "Pre-split preprocessor fitted on full omics dataset before train/test split",
                                    f"`{f_cls}.fit({f_arg})` at {doc.format_location(f_line)} was fitted on the full "
                                    f"dataset before splitting and applied via `.transform()` at {doc.format_location(lineno)}.",
                                    lineno,
                                    {"preprocessor": f_cls, "fit_line": f_line, "fit_arg": f_arg},
                                )
                            else:
                                for t in assign_targets:
                                    pre_split_vars[t] = (f_cls, f_line)

                    # DataFrame.fillna(df.mean() / median()) before split
                    if cname == "fillna" and split_seen_line is None and not in_cv_loop:
                        if _collect_names_and_attrs(assign_value) & {"mean", "median", "mode"}:
                            recv = assign_value.func.value if isinstance(assign_value.func, ast.Attribute) else None
                            if recv is not None and not _is_train(recv):
                                for t in assign_targets:
                                    pre_split_vars[t] = ("DataFrame.fillna(mean/median)", lineno)

                # Manual global z-score / min-max before split
                is_man, man_kind = _is_manual_global_scaling(assign_value)
                if is_man and split_seen_line is None and not in_cv_loop and not _is_train(assign_value):
                    for t in assign_targets:
                        pre_split_vars[t] = (man_kind, lineno)

                # Propagate pre-split taint through derived variables (`X = adata.X`, `X_pca = adata.obsm['X_pca']`, `X = np.asarray(X_scaled)`)
                if split_seen_line is None and not in_cv_loop:
                    rhs_names = _collect_names(assign_value)
                    for rn in sorted(rhs_names):
                        if rn in pre_split_vars:
                            for t in assign_targets:
                                if t not in pre_split_vars and not _TRAIN_VAR_RE.search(t) and not _TEST_VAR_RE.search(t):
                                    pre_split_vars[t] = pre_split_vars[rn]
                            break

            # --- Standalone / Expression Calls ---
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # Standalone in-place Scanpy/ComBat/Harmony calls: `sc.pp.combat(adata)`, `sc.pp.highly_variable_genes(adata)`, `sc.pp.scale(adata)`, `sc.pp.pca(adata)`
                omics_op = _is_omics_inplace_prep_call(call)
                if omics_op and not _is_inside_pipeline(parent_map, call) and call.args:
                    arg0 = call.args[0]
                    arg0_te = _test_hits(arg0)
                    arg0_tr = _is_train(arg0)
                    if arg0_te and not arg0_tr:
                        _emit(
                            "Global omics preprocessing fitted directly on held-out test data",
                            f"`{omics_op}()` is applied directly to held-out test object(s) {', '.join(arg0_te)} "
                            f"at {doc.format_location(cline)}.",
                            cline,
                            {"preprocessor": omics_op, "test_vars": arg0_te},
                        )
                    elif split_seen_line is None and not arg0_tr and not in_cv_loop:
                        for an in _collect_names(arg0):
                            if not _TRAIN_VAR_RE.search(an):
                                pre_split_vars[an] = (omics_op, cline)

                # Standalone sklearn `.fit(X)` / `.fit(X_test)`
                if cname in ("fit", "fit_transform", "fit_resample") and not _is_inside_pipeline(parent_map, call):
                    t_cls = _resolve_prep(call)
                    recv_name = (
                        call.func.value.id
                        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)
                        else ""
                    )
                    if t_cls and call.args:
                        arg0 = call.args[0]
                        arg0_te = _test_hits(arg0)
                        arg0_tr = _is_train(arg0)
                        if arg0_te and not arg0_tr:
                            _emit(
                                "Stateful preprocessor fitted directly on held-out omics test data",
                                f"`{t_cls}.{cname}()` is called directly on held-out test variable(s) "
                                f"{', '.join(arg0_te)} at {doc.format_location(cline)}.",
                                cline,
                                {"preprocessor": t_cls, "method": cname, "test_vars": arg0_te},
                            )
                        elif cname == "fit" and split_seen_line is None and not arg0_tr and not in_cv_loop and recv_name:
                            fitted_pre_split[recv_name] = (t_cls, ",".join(sorted(_collect_names(arg0))), cline)

                # Split boundary check!
                is_cv_split = False
                if cname == "split" and isinstance(call.func, ast.Attribute):
                    recv_root = _get_full_attr_name(call.func.value).split(".", 1)[0]
                    if (
                        recv_root in splitter_vars
                        or _SPLITTER_VAR_RE.search(recv_root)
                        or (isinstance(call.func.value, ast.Call) and _get_call_name(call.func.value) in _PY_ALL_SPLIT_FUNCS)
                    ):
                        is_cv_split = True
                if cname in _PY_ALL_SPLIT_FUNCS or is_cv_split:
                    if split_seen_line is None:
                        split_seen_line = cline
                    used_names: set[str] = set()
                    for a in call.args:
                        used_names |= _collect_names(a)
                    for kw in call.keywords:
                        used_names |= _collect_names(kw.value)
                    leaked = [(v, pre_split_vars[v]) for v in sorted(used_names) if v in pre_split_vars]
                    if leaked:
                        vname, (op_name, op_line) = leaked[0]
                        _emit(
                            "Pre-split global omics batch correction/normalization/HVG leakage",
                            f"`{op_name}` was fitted globally on `{vname}` at {doc.format_location(op_line)} "
                            f"BEFORE `{cname}()` at {doc.format_location(cline)}, leaking held-out statistics into training.",
                            cline,
                            {
                                "preprocessor": op_name,
                                "variable": vname,
                                "prep_line": op_line,
                                "split_func": cname,
                                "split_line": cline,
                            },
                        )

            # Compound statements
            if isinstance(stmt, ast.For):
                loop_is_cv = in_cv_loop or _is_cv_for_loop(stmt, splitter_vars)
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=loop_is_cv,
                )
            elif isinstance(stmt, ast.While):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.If):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                )
                split_seen_line = _analyze_block(
                    stmt.orelse,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.With):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                )
            elif isinstance(stmt, ast.Try):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split=fitted_pre_split,
                    pre_split_vars=pre_split_vars,
                    scvi_full_models=scvi_full_models,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                )
                for h in stmt.handlers:
                    split_seen_line = _analyze_block(
                        h.body,
                        preprocessors=preprocessors,
                        fitted_pre_split=fitted_pre_split,
                        pre_split_vars=pre_split_vars,
                        scvi_full_models=scvi_full_models,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_cv_loop=in_cv_loop,
                    )

        return split_seen_line

    _analyze_block(
        tree.body,
        preprocessors={},
        fitted_pre_split={},
        pre_split_vars={},
        scvi_full_models={},
        train_vars=set(),
        test_vars=set(),
        val_vars=set(),
        split_seen_line=None,
        in_cv_loop=False,
    )
    return alerts


# --- OMICS-002 R Checker ---

_R_GLOBAL_PREP_RE = re.compile(
    r"\b(?:sva::)?(ComBat_seq|ComBat|sva)\s*\(|"
    r"\b(?:harmony::)?(RunHarmony|HarmonyMatrix)\s*\(|"
    r"\b(?:limma::)?(removeBatchEffect|normalizeBetweenArrays)\s*\(|"
    r"\b(?:Seurat::)?(FindVariableFeatures|ScaleData|SCTransform|RunPCA|IntegrateData|FindIntegrationAnchors)\s*\(|"
    r"\b(?:batchelor::)?(fastMNN)\s*\(|"
    r"\b(?:DESeq2::)?(vst|varianceStabilizingTransformation|rlog)\s*\(|"
    r"\b(?:preprocessCore::)?(normalize\.quantiles)\s*\(|"
    r"\b(?:caret::)?(preProcess)\s*\(|"
    r"\b(?:impute::)?(impute\.knn)\s*\(|"
    r"\b(prcomp)\s*\(|"
    r"\b(scale)\s*\(",
    re.IGNORECASE,
)
_R_SPLIT_OR_CV_BOUNDARY_RE = re.compile(
    r"\b(?:caret::)?(?:createDataPartition|createFolds|createMultiFolds|groupKFold)\s*\(|"
    r"\b(?:rsample::)?(?:initial_split|group_initial_split|vfold_cv|group_vfold_cv|mc_cv)\s*\(|"
    r"\b(?:caTools::)?sample\.split\s*\(|"
    r"\b(?:caret::)?train\s*\(.*?(?:trControl|method\s*=)|"
    r"\btrainControl\s*\([^)]*method\s*=\s*['\"](?:cv|repeatedcv|LOOCV|LGOCV|boot)['\"]|"
    r"\b(?:glmnet::)?cv\.glmnet\s*\(|"
    r"\b(?:rsmp)\s*\(\s*['\"](?:cv|repeated_cv|holdout)['\"]|"
    r"\b(?:train_?(?:idx|id|cells?|donors?|samples?)|tr_?idx)\s*(?:<-|=)\s*sample(?:\.int)?\s*\(|"
    r"\b(?:train_?(?:mat|expr|counts|df|data|seu|sce|x)|X_train|seu_train|sce_train)\s*(?:<-|=)",
    re.IGNORECASE,
)
_R_TRAIN_ARG_RE = re.compile(
    r"\b(?:train_?(?:mat|expr|df|data|counts|seu|sce|dds|x|set)|tr_?(?:mat|expr|df|data|counts|seu|sce|x)|"
    r"X_train|X_tr|seu_train|sce_train|dds_train|expr_train|counts_train|dat_train)\b|"
    r"\[\s*,?\s*(?:train_?(?:idx|id|cells?)|tr_?idx)\s*\]",
    re.IGNORECASE,
)
_R_TEST_ARG_RE = re.compile(
    r"\b(?:test_?(?:mat|expr|df|data|counts|seu|sce|dds|x|set)|te_?(?:mat|expr|df|data|counts|seu|sce|x)|"
    r"X_test|X_te|seu_test|sce_test|dds_test|expr_test|counts_test|dat_test|holdout_?(?:mat|expr|df|data|x))\b|"
    r"\[\s*,?\s*(?:test_?(?:idx|id|cells?)|te_?idx|-\s*train_?(?:idx|id|cells?))\s*\]",
    re.IGNORECASE,
)
_R_RECIPE_PIPELINE_RE = re.compile(r"\b(?:recipes::)?recipe\s*\(|\bworkflows::workflow\s*\(", re.IGNORECASE)


def check_omics002_r(doc: CodeDocument) -> list[Alert]:
    """OMICS-002 R (`.R`/`.Rmd`): pre-split global ComBat/Harmony/removeBatchEffect/HVG/ScaleData/PCA/vst or test fit."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    # v0.3.1 Guard: Pure exploratory/unsupervised R script with NO supervised split/CV AND NO test matrix -> 0 FP!
    has_sup_boundary = bool(_R_SPLIT_OR_CV_BOUNDARY_RE.search(full_live)) or any(s.in_cv_loop for s in stmts)
    has_test_arg = bool(_R_TEST_ARG_RE.search(full_live))
    if not has_sup_boundary and not has_test_arg:
        return []
    # Also ensure sample() without supervised ML/test doesn't act as a split boundary
    if not has_test_arg and not _R_SUPERVISED_ML_HINT_RE.search(full_live):
        return []

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    pre_split_preps: list[tuple[str, int]] = []
    split_seen = False

    for st in stmts:
        # Entering a CV loop after pre-split global preprocessing
        if st.in_cv_loop and not split_seen:
            if pre_split_preps:
                op_name, op_line = pre_split_preps[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Pre-split global R batch correction/normalization/HVG leakage",
                            message=(
                                f"Global omics preprocessing `{op_name}()` at {doc.format_location(op_line)} was run on "
                                f"the combined dataset OUTSIDE the CV loop starting at {doc.format_location(st.lineno)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={
                                "language": "r",
                                "preprocessor": op_name,
                                "prep_line": op_line,
                                "split_line": st.lineno,
                            },
                        )
                    )
                pre_split_preps.clear()
            split_seen = True
        # Skip tidymodels recipe step definitions & caret::train(..., preProcess=...)
        if _R_RECIPE_PIPELINE_RE.search(st.text):
            continue

        # Check direct fitting on held-out test set
        m_prep = _R_GLOBAL_PREP_RE.search(st.text)
        if m_prep:
            op_name = next((g for g in m_prep.groups() if g), "prep")
            # Ignore `scale` inside plotting/heatmap aesthetics (`scale_fill_*`, `scale_color_*`, `pheatmap(..., scale = "row")`)
            if op_name.lower() == "scale" and re.search(r"(?:pheatmap|Heatmap|scale\s*=|scale_color|scale_fill|scale_x|scale_y)", st.text, re.I):
                m_prep = None

        if m_prep:
            op_name = next((g for g in m_prep.groups() if g), "prep")
            # Extract arguments inside the call to check train vs test targeting
            call_tail = st.text[m_prep.start():]
            is_test_target = bool(_R_TEST_ARG_RE.search(call_tail)) and not bool(_R_TRAIN_ARG_RE.search(call_tail))
            is_train_target = bool(_R_TRAIN_ARG_RE.search(call_tail))
            if is_test_target:
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Global R omics preprocessing fitted directly on held-out test data",
                            message=(
                                f"R preprocessing call `{op_name}()` at {doc.format_location(st.lineno)} is fitted "
                                "directly on held-out test data instead of applying training-only parameters."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "preprocessor": op_name, "leakage_type": "direct_test_fit"},
                        )
                    )
            elif not split_seen and not st.in_cv_loop and not is_train_target:
                pre_split_preps.append((op_name, st.lineno))

        # Check split / CV boundary
        if _R_SPLIT_OR_CV_BOUNDARY_RE.search(st.text):
            # Ignore standalone `train_mat <- readRDS(...)` / `read.csv(...)` loading pre-split files
            if re.search(r"\b(?:readRDS|read\.csv|read\.delim|read\.table|fread)\s*\(", st.text, re.I):
                split_seen = True
                continue
            if not split_seen:
                split_seen = True
            if pre_split_preps:
                op_name, op_line = pre_split_preps[0]
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-002",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Pre-split global R batch correction/normalization/HVG leakage",
                            message=(
                                f"Global omics preprocessing `{op_name}()` at {doc.format_location(op_line)} was run on "
                                f"the combined dataset BEFORE supervised split/CV at {doc.format_location(st.lineno)}, "
                                "leaking held-out statistics into training."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={
                                "language": "r",
                                "preprocessor": op_name,
                                "prep_line": op_line,
                                "split_line": st.lineno,
                                "all_pre_split_preps": [p[0] for p in pre_split_preps[:5]],
                            },
                        )
                    )
                pre_split_preps.clear()

    return alerts
