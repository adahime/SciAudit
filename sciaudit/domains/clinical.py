"""Decoupled Clinical AI & Biostatistics Domain Plugin (sciaudit.domains.clinical).

Preserves all proven clinical-specific forensic checks from ClinAudit while
running strictly as a decoupled SciAudit domain plugin:

  - CLIN-EVAL-001: Binarized clinical risk score (CHA2DS2-VASc, MELD, SOFA, etc.)
                   passed to discrimination/calibration metric (Python AST + R)
  - CLIN-EVAL-002: Decision Curve Analysis (DCA) hardcoded constant threshold,
                   tiled constant Net Benefit, single-threshold fixed-binary DCA line,
                   or mathematically impossible DCA bounds (Python AST, R, & tabular)
  - CLIN-EVAL-003: Hard class `.predict()` / binary {0,1} predictions passed into
                   probabilistic calibration/Brier score, or constant NRI loops
  - CLIN-EVAL-005: Immortal-time bias in static Kaplan-Meier / CoxPH survival analysis
                   stratifying on post-baseline future exposures (Python AST + R)
  - CLIN-DEPLOY-001: Risk calculator probability bounds [0, 1] & hierarchy P_sub <= P_parent
  - CLIN-DEPLOY-002: Categorical encoding mismatch/contradiction ({0,1} vs {1,2})
  - CLIN-DEPLOY-003: Clinical marker monotonicity / linear coefficient directionality inversion
  - CLIN-DEPLOY-004: Coefficient sign-stripping via `abs(coef)` in clinical risk scoring
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.ast_utils import (
    get_call_name as _get_call_name,
)
from ..core.ast_utils import (
    get_full_attr_name as _get_full_attr_name,
)
from ..engine import register_domain_checker
from ..types import Alert, CodeDocument, DomainCheckContext, TableData

_CLINICAL_SCORE_RE = re.compile(
    r"(?:cha2ds2(?:_?vasc)?|chads2?|chadsvasc|meld(?:_?na)?|sofa|qsofa|"
    r"apache(?:_?ii|_?2)?|framingham|grace|timi|wells|curb_?65|has_?bled|"
    r"ascvd|score2|euroscore|child_?pugh|albi|fib_?4|apri|news2?|mews|"
    r"nihss|gcs|ranson|bisap|glasgow|rockall|aims65|smart_?cop|abcd2|"
    r"heart_score|s?pesi|caprini|padua|charlson|cci_score|"
    r"clinical_?score|risk_?score|baseline_?score|prognostic_?score)",
    re.IGNORECASE,
)

_CONTINUOUS_METRIC_FUNCS = frozenset(
    {
        "roc_auc_score",
        "roc_curve",
        "average_precision_score",
        "precision_recall_curve",
        "brier_score_loss",
        "calibration_curve",
        "log_loss",
        "delong_roc_test",
        "delong_test",
        "delong",
        "concordance_index",
        "c_index",
        "expected_calibration_error",
        "ece_score",
        "from_predictions",
    }
)

_PROB_CALIBRATION_FUNCS = frozenset(
    {
        "brier_score_loss",
        "calibration_curve",
        "log_loss",
        "expected_calibration_error",
        "ece_score",
        "from_predictions",
    }
)

_SKLEARN_CLASSIFIERS = frozenset(
    {
        "LogisticRegression",
        "RandomForestClassifier",
        "ExtraTreesClassifier",
        "GradientBoostingClassifier",
        "HistGradientBoostingClassifier",
        "AdaBoostClassifier",
        "BaggingClassifier",
        "DecisionTreeClassifier",
        "SVC",
        "LinearSVC",
        "KNeighborsClassifier",
        "MLPClassifier",
        "GaussianNB",
        "MultinomialNB",
        "BernoulliNB",
        "XGBClassifier",
        "LGBMClassifier",
        "CatBoostClassifier",
        "CalibratedClassifierCV",
        "VotingClassifier",
        "StackingClassifier",
        "GridSearchCV",
        "RandomizedSearchCV",
        "Pipeline",
        "ImbPipeline",
    }
)

_NON_SKLEARN_PROB_PREDICTORS = frozenset(
    {"Logit", "GLM", "Probit", "MNLogit", "Booster", "Sequential", "Model", "Functional"}
)

_SURVIVAL_FUNCS = frozenset(
    {
        "KaplanMeierFitter",
        "CoxPHFitter",
        "logrank_test",
        "multivariate_logrank_test",
        "pairwise_logrank_test",
        "kaplan_meier_estimator",
        "CoxPHSurvivalAnalysis",
        "RandomSurvivalForest",
    }
)

_FUTURE_EXPOSURE_RE = re.compile(
    r"(?:^|_)(?:post_?(?:op|discharge|baseline|index|diagnosis|admission|treatment|tx)|"
    r"after_?(?:baseline|diagnosis|discharge|index|admission)|"
    r"ever_?treated|received_?(?:chemo|statin|treatment|tx|therapy|drug|surgery|transplant|adjuvant)|"
    r"adjuvant_?(?:chemo|therapy|tx|treatment)?|subsequent_?|follow_?up_?(?:tx|treatment|exposure|drug|visit)|"
    r"(?<!have_)(?<!has_)(?<!is_)(?<!use_)future_?(?:tx|treatment|exposure|drug|use|noac|doac|medication|therapy)|"
    r"noac_?\d+[ym]|doac_?\d+[ym]|statin_?\d+[ym]|"
    r"completed_?(?:cycles|chemo|tx|treatment|therapy)|"
    r"responded|responder(?:_status)?|achieved_?(?:remission|response|cr|pr)|"
    r"eventual_?|any_?(?:chemo|statin|tx|treatment)|"
    r"length_?of_?stay|hospital_?stay|icu_?stay|readmission|rehospitalization|"
    r"cumulative_?dose|total_?cycles|cycles_?completed|days_?on_?treatment|"
    r"treatment_?duration|time_?to_?treatment)(?:$|_)",
    re.IGNORECASE,
)

DEFAULT_CLINICAL_DIRECTIONS: dict[str, int] = {
    "age": 1,
    "sbp": 1,
    "systolic_bp": 1,
    "creatinine": 1,
    "scr": 1,
    "serum_creatinine": 1,
    "bun": 1,
    "glucose": 1,
    "hba1c": 1,
    "uacr": 1,
    "acr": 1,
    "albuminuria": 1,
    "proteinuria": 1,
    "bilirubin": 1,
    "total_bilirubin": 1,
    "lactate": 1,
    "troponin": 1,
    "bnp": 1,
    "nt_probnp": 1,
    "crp": 1,
    "sofa": 1,
    "sofa_score": 1,
    "charlson": 1,
    "cci": 1,
    "smoking": 1,
    "current_smoker": 1,
    "diabetes": 1,
    "hypertension": 1,
    "heart_failure": 1,
    "ckd_stage": 1,
    "tumor_size": 1,
    "metastasis": 1,
    "egfr": -1,
    "gfr": -1,
    "albumin": -1,
    "serum_albumin": -1,
    "alb": -1,
    "hemoglobin": -1,
    "hgb": -1,
    "hb": -1,
    "lvef": -1,
    "ejection_fraction": -1,
    "hdl": -1,
    "spo2": -1,
    "oxygen_saturation": -1,
    "gcs": -1,
    "glasgow_coma_scale": -1,
}

_BINARY_DEMO_NAMES = re.compile(r"^(?:sex|gender|is_?male|male|female)$", re.IGNORECASE)
_COEF_IDENT_RE = re.compile(
    r"(?:coef(?:ficient)?s?|beta(?:s|_vec|_hat)?|weights?|w_?vec|log_?hr|cox_?coef|params|betas)",
    re.IGNORECASE,
)
_IMPORTANCE_SAFE_RE = re.compile(
    r"(?:argsort|sort(?:ed)?|order|rank|nlargest|top_?k|top_?feat|importance|feat_?imp|"
    r"barh|plot|plt\.|sns\.|ggplot|geom_|aes\s*\(|labs\s*\(|filter\s*\(|ifelse\s*\(|"
    r"print|l1_?pen|lasso|reg_?loss|penalty|abs_?diff|mae|residual)",
    re.IGNORECASE,
)
_RISK_USAGE_RE = re.compile(
    r"(?:@|dot|matmul|%\*%|\bsum\b|score|risk|prob|lp\b|linear_?pred|logit|hazard|points|predict|sigmoid|exp\s*\(|\*\s*[xX]\b|[xX]\s*\*)",
    re.IGNORECASE,
)


def _collect_names_and_strings(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            names.add(sub.value)
    return names


def _is_binarizing_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Compare):
        return True
    if isinstance(node, ast.Call):
        cname = _get_call_name(node)
        if cname in ("round", "rint", "argmax", "predict_classes"):
            return True
        if cname == "astype" and isinstance(node.func, ast.Attribute):
            if _is_binarizing_expr(node.func.value):
                return True
            for arg in node.args:
                if isinstance(arg, ast.Name) and arg.id in ("int", "bool"):
                    if isinstance(node.func.value, (ast.Compare, ast.BoolOp)):
                        return True
        if cname == "where" and len(node.args) >= 3:
            c1, c2 = node.args[1], node.args[2]
            if isinstance(c1, ast.Constant) and isinstance(c2, ast.Constant):
                if {c1.value, c2.value} <= {0, 1}:
                    return True
        if cname == "cut":
            for kw in node.keywords:
                if kw.arg == "labels" and isinstance(kw.value, (ast.List, ast.Tuple)) and len(kw.value.elts) == 2:
                    return True
        if cname in ("fit_transform", "transform") and isinstance(node.func, ast.Attribute):
            if "binarizer" in _get_full_attr_name(node.func.value).lower():
                return True
        if cname == "apply" and node.args and isinstance(node.args[0], ast.Lambda):
            if isinstance(node.args[0].body, (ast.IfExp, ast.Compare)):
                return True
        if node.args and any(_is_binarizing_expr(a) for a in node.args):
            if cname in ("array", "asarray", "Series", "int64", "int32", "float64"):
                return True
    if isinstance(node, ast.ListComp) and isinstance(node.elt, (ast.IfExp, ast.Compare)):
        return True
    if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare):
        if isinstance(node.body, ast.Constant) and isinstance(node.orelse, ast.Constant):
            if {node.body.value, node.orelse.value} <= {0, 1}:
                return True
    return False


def _expr_references_clinical_score(node: ast.AST, clinical_vars: set[str]) -> str | None:
    for token in _collect_names_and_strings(node):
        if token in clinical_vars or _CLINICAL_SCORE_RE.search(token):
            return token
    return None


def _normalize_feat(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _lookup_direction(feat_name: str, directions: dict[str, int]) -> int | None:
    norm = _normalize_feat(feat_name)
    if norm in directions:
        return directions[norm]
    for tok in norm.split("_"):
        if tok in directions:
            return directions[tok]
    for key, d in directions.items():
        if key in norm and len(key) >= 4:
            return d
    return None


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.ptp(x)) <= 1e-15 or float(np.ptp(y)) <= 1e-15:
        return 0.0

    def _rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        s = a[order]
        n = a.size
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks

    rx = _rank(x) - np.mean(_rank(x))
    ry = _rank(y) - np.mean(_rank(y))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-15 else 0.0


def scan_clinical_python_code(doc: CodeDocument) -> list[Alert]:
    """Scan Python clinical script for binarized scores, DCA bugs, immortal-time bias, and abs(coef) sign stripping."""
    tree = doc.parsed_ast()
    if tree is None:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()
    lines = doc.source.splitlines()

    def _emit(
        rule_id: str,
        severity: str,
        priority: str,
        title: str,
        message: str,
        lineno: int,
        evidence: dict[str, Any],
    ) -> None:
        key = (rule_id, lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id=rule_id,
                domain="clinical",
                module="clinical",
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    clinical_score_vars: set[str] = set()
    binarized_score_vars: dict[str, tuple[str, int]] = {}
    sklearn_clf_vars: set[str] = set()
    non_sklearn_prob_vars: set[str] = set()
    binary_pred_vars: dict[str, tuple[str, int]] = {}

    has_time_varying_or_landmark = bool(
        re.search(
            r"\b(?:CoxTimeVaryingFitter|landmark\w*|tmerge|time_varying|counting_process)\b",
            doc.source,
            re.IGNORECASE,
        )
    )
    has_survival_context = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and any(k in node.module for k in ("lifelines", "sksurv")):
            has_survival_context = True
        elif isinstance(node, ast.Import) and any(any(k in a.name for k in ("lifelines", "sksurv")) for a in node.names):
            has_survival_context = True
        elif isinstance(node, ast.Call) and _get_call_name(node) in _SURVIVAL_FUNCS:
            has_survival_context = True

    def _inspect_block(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if re.search(r"(?:net_?benefit|^nb_|_dca\b|dca_)", stmt.name, re.I):
                    arg_names = {a.arg.lower() for a in stmt.args.args}
                    if not any(re.search(r"thresh|p_?t|cutoff|prob_?t", a) for a in arg_names):
                        for b_stmt in ast.walk(stmt):
                            if isinstance(b_stmt, ast.Assign) and isinstance(b_stmt.value, ast.Constant) and isinstance(b_stmt.value.value, (int, float)):
                                v = float(b_stmt.value.value)
                                if 0.0 < v < 1.0:
                                    for bt in b_stmt.targets:
                                        if isinstance(bt, ast.Name) and re.search(r"^(?:thresh(?:old)?|p_?t|cutoff)$", bt.id, re.I):
                                            _emit(
                                                "CLIN-EVAL-002",
                                                "CRITICAL",
                                                "P0",
                                                "Hardcoded constant threshold in Decision Curve Analysis function",
                                                f"Function `{stmt.name}()` hardcodes constant `{bt.id} = {v}` instead of varying threshold probability.",
                                                getattr(b_stmt, "lineno", stmt.lineno),
                                                {"function": stmt.name, "threshold_var": bt.id, "hardcoded_value": v},
                                            )
                _inspect_block(stmt.body)
                continue
            if isinstance(stmt, ast.ClassDef):
                _inspect_block(stmt.body)
                continue

            lineno = getattr(stmt, "lineno", 1)

            if isinstance(stmt, ast.Assign):
                target_names: list[str] = []
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        target_names.append(t.id)
                    elif isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
                        target_names.append(t.slice.value)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        for elt in t.elts:
                            if isinstance(elt, ast.Name):
                                target_names.append(elt.id)

                val = stmt.value
                for tname in target_names:
                    if _CLINICAL_SCORE_RE.search(tname):
                        clinical_score_vars.add(tname)

                if isinstance(val, ast.Call):
                    cname = _get_call_name(val)
                    if cname in _SKLEARN_CLASSIFIERS:
                        sklearn_clf_vars.update(target_names)
                    if cname in _NON_SKLEARN_PROB_PREDICTORS:
                        non_sklearn_prob_vars.update(target_names)
                    if cname == "predict" and isinstance(val.func, ast.Attribute):
                        recv = _get_full_attr_name(val.func.value)
                        recv_root = recv.split(".")[0]
                        if recv_root not in non_sklearn_prob_vars and (
                            recv_root in sklearn_clf_vars
                            or re.search(r"(?:clf|classifier|rf|xgb|lgb|svm|svc|knn|dt|et|gb|lr|pipe)", recv_root, re.I)
                        ):
                            for tname in target_names:
                                binary_pred_vars[tname] = (f"{recv}.predict()", lineno)

                if _is_binarizing_expr(val):
                    score_ref = _expr_references_clinical_score(val, clinical_score_vars)
                    if score_ref is not None:
                        for tname in target_names:
                            binarized_score_vars[tname] = (score_ref, lineno)
                    else:
                        for tname in target_names:
                            binary_pred_vars[tname] = ("binarized_threshold_expression", lineno)

                if any(re.search(r"(?:^|_)(?:nb|net_?benefit|dca)", t, re.I) for t in target_names):
                    if isinstance(val, ast.Call) and _get_call_name(val) in ("full", "full_like", "tile", "repeat"):
                        _emit(
                            "CLIN-EVAL-002",
                            "CRITICAL",
                            "P0",
                            "Tiled constant Net Benefit across DCA thresholds",
                            f"Net Benefit array `{target_names[0]}` is built via `{_get_call_name(val)}()`.",
                            lineno,
                            {"target": target_names[0], "func": _get_call_name(val)},
                        )
                    elif isinstance(val, ast.BinOp) and isinstance(val.op, ast.Mult):
                        if isinstance(val.left, ast.List) and len(val.left.elts) == 1:
                            _emit(
                                "CLIN-EVAL-002",
                                "CRITICAL",
                                "P0",
                                "Repeated scalar Net Benefit across DCA thresholds",
                                f"Net Benefit list `{target_names[0]}` repeats a scalar via list multiplication.",
                                lineno,
                                {"target": target_names[0]},
                            )

            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                cname = _get_call_name(sub)
                sub_line = getattr(sub, "lineno", lineno)

                if cname in _CONTINUOUS_METRIC_FUNCS:
                    pred_args: list[ast.AST] = list(sub.args[1:])
                    for kw in sub.keywords:
                        if kw.arg in ("y_score", "y_prob", "y_pred", "y_proba", "score", "scores", "pred"):
                            pred_args.append(kw.value)
                    for pa in pred_args:
                        if _is_binarizing_expr(pa):
                            sref = _expr_references_clinical_score(pa, clinical_score_vars)
                            if sref is not None:
                                _emit(
                                    "CLIN-EVAL-001",
                                    "CRITICAL",
                                    "P0",
                                    "Binarized clinical risk score passed to discrimination/calibration metric",
                                    f"Clinical score `{sref}` is binarized inline inside `{cname}()`.",
                                    sub_line,
                                    {"metric": cname, "clinical_score": sref, "inline": True},
                                )
                        elif isinstance(pa, ast.Name) and pa.id in binarized_score_vars:
                            sref, bline = binarized_score_vars[pa.id]
                            _emit(
                                "CLIN-EVAL-001",
                                "CRITICAL",
                                "P0",
                                "Binarized clinical risk score passed to discrimination/calibration metric",
                                f"Variable `{pa.id}` (binarized from `{sref}` at {doc.format_location(bline)}) is passed to `{cname}()`.",
                                sub_line,
                                {"metric": cname, "variable": pa.id, "clinical_score": sref},
                            )

                if cname in _PROB_CALIBRATION_FUNCS:
                    pred_args = [sub.args[1]] if len(sub.args) >= 2 else []
                    for kw in sub.keywords:
                        if kw.arg in ("y_prob", "y_proba", "y_pred", "prob", "y_score"):
                            pred_args.append(kw.value)
                    for pa in pred_args:
                        if isinstance(pa, ast.Name) and pa.id in binarized_score_vars:
                            continue
                        if _is_binarizing_expr(pa) and _expr_references_clinical_score(pa, clinical_score_vars) is None:
                            _emit(
                                "CLIN-EVAL-003",
                                "HIGH",
                                "P1",
                                "Binary predictions passed to probabilistic calibration/Brier metric",
                                f"Thresholded binary expression passed to `{cname}()` instead of continuous probabilities.",
                                sub_line,
                                {"metric": cname},
                            )
                        elif isinstance(pa, ast.Call) and _get_call_name(pa) == "predict" and isinstance(pa.func, ast.Attribute):
                            recv = _get_full_attr_name(pa.func.value)
                            recv_root = recv.split(".")[0]
                            if recv_root not in non_sklearn_prob_vars and (
                                recv_root in sklearn_clf_vars
                                or re.search(r"(?:clf|classifier|rf|xgb|lgb|svm|svc|knn|dt|et|gb|lr|pipe|model)", recv_root, re.I)
                            ):
                                _emit(
                                    "CLIN-EVAL-003",
                                    "HIGH",
                                    "P1",
                                    "Hard class `.predict()` passed to probabilistic calibration/Brier metric",
                                    f"`{recv}.predict()` passed directly into `{cname}()` instead of `.predict_proba()[:, 1]`.",
                                    sub_line,
                                    {"metric": cname, "receiver": recv},
                                )
                        elif isinstance(pa, ast.Name) and pa.id in binary_pred_vars:
                            reason, bline = binary_pred_vars[pa.id]
                            _emit(
                                "CLIN-EVAL-003",
                                "HIGH",
                                "P1",
                                "Binary {0,1} predictions passed to probabilistic calibration/Brier metric",
                                f"Binary variable `{pa.id}` ({reason} at {doc.format_location(bline)}) passed to `{cname}()`.",
                                sub_line,
                                {"metric": cname, "variable": pa.id},
                            )

            if isinstance(stmt, ast.For):
                _inspect_dca_nri_loop(stmt)
                _inspect_block(stmt.body)
            elif isinstance(stmt, ast.While):
                _inspect_block(stmt.body)
            elif isinstance(stmt, ast.If):
                _inspect_block(stmt.body)
                _inspect_block(stmt.orelse)
            elif isinstance(stmt, ast.With):
                _inspect_block(stmt.body)
            elif isinstance(stmt, ast.Try):
                _inspect_block(stmt.body)
                for h in stmt.handlers:
                    _inspect_block(h.body)

    def _inspect_dca_nri_loop(loop_node: ast.For) -> None:
        loop_line = getattr(loop_node, "lineno", 1)
        loop_names = _collect_names_and_strings(loop_node)
        loop_var = loop_node.target.id if isinstance(loop_node.target, ast.Name) else None
        if not loop_var:
            return
        iter_and_var = _collect_names_and_strings(loop_node.iter) | {loop_var}
        is_dca = any(re.search(r"(?:net_?benefit|dca|^nb$|nb_list|net_benefits)", n, re.I) for n in loop_names) and any(
            re.search(r"(?:thresh|pt|cutoff|prob_?grid|p_?t)", n, re.I) for n in iter_and_var
        )
        if is_dca:
            rethresh = False
            hardcoded = False
            for sub in ast.walk(loop_node):
                if isinstance(sub, ast.Compare):
                    cnames = _collect_names_and_strings(sub)
                    if loop_var in cnames:
                        rethresh = True
                    elif any(
                        isinstance(c, ast.Constant) and isinstance(c.value, (int, float)) and 0.0 < float(c.value) < 1.0
                        for c in sub.comparators
                    ):
                        hardcoded = True
            uses_outer_bin = any(n in binary_pred_vars for n in loop_names)
            if not rethresh and (uses_outer_bin or hardcoded):
                _emit(
                    "CLIN-EVAL-002",
                    "CRITICAL",
                    "P0",
                    "Hardcoded single-threshold Decision Curve Analysis (DCA)",
                    f"DCA loop over `{loop_var}` never re-thresholds predicted probabilities at `{loop_var}`.",
                    loop_line,
                    {"loop_var": loop_var, "uses_outer_binary": uses_outer_bin},
                )

    _inspect_block(tree.body)

    # Immortal-time bias in Python survival analysis
    if has_survival_context and not has_time_varying_or_landmark:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = _get_call_name(node)
                if cname in ("fit", "logrank_test", "multivariate_logrank_test", "pairwise_logrank_test"):
                    is_surv = cname != "fit"
                    if cname == "fit" and isinstance(node.func, ast.Attribute):
                        if re.search(r"(?:kmf?|cox|cph|surv|rsf)", _get_full_attr_name(node.func.value), re.I):
                            is_surv = True
                    if is_surv:
                        tokens = _collect_names_and_strings(node)
                        cur = parent_map.get(node)
                        for _ in range(3):
                            if cur is None:
                                break
                            if isinstance(cur, (ast.For, ast.If, ast.With)):
                                tokens |= _collect_names_and_strings(
                                    cur.iter if isinstance(cur, ast.For) else (cur.test if isinstance(cur, ast.If) else cur)
                                )
                            cur = parent_map.get(cur)
                        future_hits = sorted(t for t in tokens if _FUTURE_EXPOSURE_RE.search(t))
                        if future_hits:
                            _emit(
                                "CLIN-EVAL-005",
                                "HIGH",
                                "P1",
                                "Potential immortal-time bias in static survival analysis",
                                f"Static survival analysis (`{cname}()`) stratifies/adjusts on post-baseline "
                                f"variable(s) {', '.join(future_hits)} without time-varying Cox or landmarking.",
                                getattr(node, "lineno", 1),
                                {"func": cname, "future_exposure_vars": future_hits},
                            )

    # Coefficient sign-stripping via abs(coef) in clinical risk scoring (CLIN-DEPLOY-004)
    abs_coef_vars: dict[str, tuple[int, str]] = {}
    coef_iter_vars: set[str] = set()
    for node in ast.walk(tree):
        gens = []
        if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            gens = list(node.generators)
        elif isinstance(node, ast.For):
            gens = [ast.comprehension(target=node.target, iter=node.iter, ifs=[], is_async=0)]
        for gen in gens:
            iter_node = gen.iter
            if isinstance(iter_node, ast.Call) and isinstance(iter_node.func, ast.Name) and iter_node.func.id == "zip":
                if isinstance(gen.target, (ast.Tuple, ast.List)):
                    for tgt_elt, arg_elt in zip(gen.target.elts, iter_node.args, strict=False):
                        if isinstance(tgt_elt, ast.Name) and _COEF_IDENT_RE.search(ast.unparse(arg_elt)):
                            coef_iter_vars.add(tgt_elt.id)
            elif isinstance(gen.target, ast.Name) and _COEF_IDENT_RE.search(ast.unparse(iter_node)):
                coef_iter_vars.add(gen.target.id)

    def _is_abs_coef_call(node: ast.AST) -> str | None:
        if not isinstance(node, ast.Call):
            return None
        cname = _get_call_name(node)
        if cname not in ("abs", "fabs") or not node.args:
            return None
        arg_src = ast.unparse(node.args[0])
        if _COEF_IDENT_RE.search(arg_src) or (isinstance(node.args[0], ast.Name) and node.args[0].id in coef_iter_vars):
            return arg_src
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            lineno = getattr(node, "lineno", 1)
            line_text = lines[lineno - 1] if 1 <= lineno <= len(lines) else ""
            if _IMPORTANCE_SAFE_RE.search(line_text):
                continue
            for sub in ast.walk(node.value):
                arg_src = _is_abs_coef_call(sub)
                if arg_src is not None:
                    if _RISK_USAGE_RE.search(line_text):
                        _emit(
                            "CLIN-DEPLOY-004",
                            "CRITICAL",
                            "P0",
                            "Coefficient sign destruction via abs() in clinical risk calculation",
                            f"`abs({arg_src})` strips protective negative regression signs inside risk calculation.",
                            lineno,
                            {"expression": f"abs({arg_src})", "line_text": line_text.strip()},
                        )
                    else:
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and not _IMPORTANCE_SAFE_RE.search(tgt.id):
                                abs_coef_vars[tgt.id] = (lineno, arg_src)
                    break
        elif isinstance(node, ast.Return) and node.value is not None:
            lineno = getattr(node, "lineno", 1)
            line_text = lines[lineno - 1] if 1 <= lineno <= len(lines) else ""
            if _IMPORTANCE_SAFE_RE.search(line_text):
                continue
            for sub in ast.walk(node.value):
                arg_src = _is_abs_coef_call(sub)
                if arg_src is not None and _RISK_USAGE_RE.search(line_text):
                    _emit(
                        "CLIN-DEPLOY-004",
                        "CRITICAL",
                        "P0",
                        "Coefficient sign destruction via abs() in returned clinical risk score",
                        f"`abs({arg_src})` is applied to coefficients in risk return expression.",
                        lineno,
                        {"expression": f"abs({arg_src})"},
                    )
                    break

    if abs_coef_vars:
        for lineno, line_text in enumerate(lines, start=1):
            code_part = line_text.split("#", 1)[0]
            if not code_part.strip() or _IMPORTANCE_SAFE_RE.search(code_part):
                continue
            for vname, (def_line, arg_src) in abs_coef_vars.items():
                if lineno > def_line and re.search(rf"\b{re.escape(vname)}\b", code_part) and _RISK_USAGE_RE.search(code_part):
                    _emit(
                        "CLIN-DEPLOY-004",
                        "CRITICAL",
                        "P0",
                        "Sign-destroyed coefficients used in clinical risk scoring",
                        f"Variable `{vname}` (created via `abs({arg_src})` at {doc.format_location(def_line)}) "
                        "is used in linear predictor / risk score calculation.",
                        lineno,
                        {"variable": vname, "def_line": def_line, "source_coef": arg_src},
                    )

    _check_static_encoding_contradictions(doc, _emit)
    return alerts


def _scan_clinical_r_or_js(doc: CodeDocument) -> list[Alert]:
    alerts: list[Alert] = []
    seen: set[tuple[str, int]] = set()
    lines = doc.source.splitlines()

    def _emit(rule_id: str, severity: str, priority: str, title: str, message: str, lineno: int, evidence: dict[str, Any]) -> None:
        key = (rule_id, lineno)
        if key in seen:
            return
        seen.add(key)
        alerts.append(
            Alert(
                rule_id=rule_id,
                domain="clinical",
                module="clinical",
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    has_time_varying = bool(
        re.search(r"(?:Surv\s*\(\s*[^,)]+,\s*[^,)]+,\s*[^,)]+\)|tmerge\s*\(|landmark\w*|time_varying|tt\s*\()", doc.source, re.I)
    )
    abs_pat = re.compile(
        r"(?:\bMath\.abs|\babs)\s*\(\s*([^)]*(?:coef(?:ficient)?s?|beta(?:s)?|weights?|log_?hr|params|fit\$coefficients)[^)]*)\)",
        re.IGNORECASE,
    )
    abs_vars: dict[str, tuple[int, str]] = {}

    for lineno, raw_line in enumerate(lines, start=1):
        code_part = re.split(r"(?:#|//)", raw_line, maxsplit=1)[0]
        if not code_part.strip():
            continue

        if doc.language == "r":
            if not has_time_varying and re.search(r"\b(?:survfit|coxph|survdiff|ggsurvplot)\s*\(", code_part):
                tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", code_part))
                future_hits = sorted(t for t in tokens if _FUTURE_EXPOSURE_RE.search(t))
                if future_hits:
                    _emit(
                        "CLIN-EVAL-005",
                        "HIGH",
                        "P1",
                        "Potential immortal-time bias in R survival model",
                        f"Static survival formula uses post-baseline variable(s) {', '.join(future_hits)}.",
                        lineno,
                        {"future_exposure_vars": future_hits},
                    )
            if re.search(r"\b(?:pROC::)?(?:roc|roc\.test|auc)\s*\(", code_part):
                if re.search(r"(?:ifelse|as\.numeric|as\.integer)\s*\([^)]*[<>]=?", code_part):
                    m_sc = _CLINICAL_SCORE_RE.search(code_part)
                    if m_sc:
                        _emit(
                            "CLIN-EVAL-001",
                            "CRITICAL",
                            "P0",
                            "Binarized clinical risk score in R ROC metric",
                            f"Clinical score `{m_sc.group(0)}` is binarized inline inside ROC call.",
                            lineno,
                            {"clinical_score": m_sc.group(0)},
                        )

        if not _IMPORTANCE_SAFE_RE.search(code_part):
            m = abs_pat.search(code_part)
            if m:
                inner = m.group(1).strip()
                # Skip R/MATLAB non-zero coefficient support counting (`sum(abs(coef.beta) > 0)`, `which(abs(beta) > ...)`)
                is_support_count = bool(
                    re.search(r"(?:sum|which|any|all|length|nnz|count)\s*\(\s*abs\s*\([^)]*\)\s*[><=]", code_part, re.I)
                    or re.search(r"abs\s*\(\s*[^)]*\)\s*[><=]+\s*(?:0|1e-|eps|tol)", code_part, re.I)
                )
                if is_support_count:
                    continue
                if _RISK_USAGE_RE.search(code_part):
                    _emit(
                        "CLIN-DEPLOY-004",
                        "CRITICAL",
                        "P0",
                        "Coefficient sign destruction via abs() in risk scoring",
                        f"`abs({inner})` strips negative regression signs in risk score computation.",
                        lineno,
                        {"expression": m.group(0)},
                    )
                else:
                    m_assign = re.match(r"^\s*(?:const|let|var)?\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*(?:<-|=)", code_part)
                    if m_assign:
                        abs_vars[m_assign.group(1)] = (lineno, inner)
            elif abs_vars:
                for vname, (def_line, inner) in list(abs_vars.items()):
                    if lineno > def_line and re.search(rf"\b{re.escape(vname)}\b", code_part):
                        if _RISK_USAGE_RE.search(code_part):
                            _emit(
                                "CLIN-DEPLOY-004",
                                "CRITICAL",
                                "P0",
                                "Sign-destroyed coefficients used in clinical risk scoring",
                                f"Variable `{vname}` (created via `abs({inner})` at line {def_line}) used in risk computation.",
                                lineno,
                                {"variable": vname, "def_line": def_line},
                            )
                        else:
                            m_prop = re.match(r"^\s*(?:const|let|var)?\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*(?:<-|=)", code_part)
                            if m_prop and m_prop.group(1) not in abs_vars:
                                abs_vars[m_prop.group(1)] = (def_line, inner)

    _check_static_encoding_contradictions(doc, _emit)
    return alerts


def _check_static_encoding_contradictions(doc: CodeDocument, emit_fn: Any) -> None:
    zero_lines: list[int] = []
    two_lines: list[int] = []
    for lineno, raw_line in enumerate(doc.source.splitlines(), start=1):
        code_part = re.split(r"(?:#|//)", raw_line, maxsplit=1)[0]
        if not code_part.strip():
            continue
        if re.search(r"\b(?:sex|gender)\s*===?\s*0\b|['\"](?:female|male)['\"]\s*[:=]\s*0\b", code_part, re.I):
            zero_lines.append(lineno)
        if re.search(r"\b(?:sex|gender)\s*===?\s*2\b|['\"](?:female|male)['\"]\s*[:=]\s*2\b", code_part, re.I):
            two_lines.append(lineno)
    if zero_lines and two_lines:
        emit_fn(
            "CLIN-DEPLOY-002",
            "CRITICAL",
            "P0",
            "Conflicting {0,1} vs {1,2} sex/gender categorical encoding in calculator",
            f"File mixes 0-based (line {zero_lines[0]}) and 2-based (line {two_lines[0]}) sex/gender encodings.",
            two_lines[0],
            {"zero_based_lines": zero_lines[:5], "two_based_lines": two_lines[:5]},
        )


def check_dca_curve(
    thresholds: np.ndarray | list[float],
    net_benefits: np.ndarray | list[float],
    prevalence: float | None = None,
    treat_all: np.ndarray | list[float] | None = None,
    file_label: str | None = None,
    location_label: str | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Audit a tabular Decision Curve Analysis (DCA) curve for mathematical impossibilities."""
    pt = np.asarray(thresholds, dtype=np.float64).ravel()
    nb = np.asarray(net_benefits, dtype=np.float64).ravel()
    if pt.size != nb.size or pt.size < 3:
        return [], {"skipped": True}

    finite = np.isfinite(pt) & np.isfinite(nb)
    ta_arr: np.ndarray | None = None
    if treat_all is not None:
        ta_raw = np.asarray(treat_all, dtype=np.float64).ravel()
        if ta_raw.size == pt.size:
            finite = finite & np.isfinite(ta_raw)
            ta_arr = ta_raw[finite]

    pt, nb = pt[finite], nb[finite]
    if pt.size < 3:
        return [], {"skipped": True}
    if 1.0 < float(np.max(pt)) <= 100.0:
        pt = pt / 100.0

    order = np.argsort(pt)
    pt, nb = pt[order], nb[order]
    if ta_arr is not None:
        ta_arr = ta_arr[order]

    interior = (pt > 1e-6) & (pt < 1.0 - 1e-6)
    pt_i, nb_i = pt[interior], nb[interior]
    ta_i = ta_arr[interior] if ta_arr is not None else None
    if pt_i.size < 3:
        return [], {"skipped": True}

    odds = pt_i / (1.0 - pt_i)
    span = float(pt_i[-1] - pt_i[0])
    nb_ptp = float(np.ptp(nb_i))
    nb_mean = float(np.mean(nb_i))

    inferred_prev = prevalence
    if inferred_prev is None and ta_i is not None and ta_i.size >= 2:
        pi_est = (ta_i + odds) / (1.0 + odds)
        if float(np.std(pi_est)) < 0.02:
            cand = float(np.median(pi_est))
            if 0.0 < cand <= 1.0:
                inferred_prev = cand

    alerts: list[Alert] = []
    n_distinct_pt = int(np.unique(np.round(pt_i, 6)).size)
    is_perfect_low = inferred_prev is not None and abs(nb_mean - inferred_prev) <= 1e-3 and float(pt_i[-1]) < 0.5
    if n_distinct_pt >= 4 and span >= 0.10 and nb_ptp <= 1e-8 and abs(nb_mean) > 1e-4 and not is_perfect_low:
        alerts.append(
            Alert(
                rule_id="CLIN-EVAL-002",
                domain="clinical",
                module="clinical",
                severity="CRITICAL",
                priority="P0",
                title="Constant/flat non-zero Net Benefit curve across DCA thresholds",
                message=f"Net Benefit is constant ({nb_mean:.6f}) across {n_distinct_pt} thresholds.",
                file=file_label,
                location=location_label,
                evidence={"nb_mean": nb_mean, "nb_ptp": nb_ptp},
            )
        )

    if n_distinct_pt >= 8 and span >= 0.30 and float(pt_i[-1]) >= 0.55 and nb_ptp > 1e-5:
        A = np.column_stack([np.ones_like(odds), -odds])
        coef, _, _, _ = np.linalg.lstsq(A, nb_i, rcond=None)
        a_hat, b_hat = float(coef[0]), float(coef[1])
        max_resid = float(np.max(np.abs(nb_i - (a_hat - b_hat * odds))))
        is_ta = (
            (ta_i is not None and float(np.max(np.abs(nb_i - ta_i))) < 1e-4)
            or (inferred_prev is not None and abs(a_hat - inferred_prev) < 2e-3 and abs(b_hat - (1.0 - inferred_prev)) < 2e-3)
            or abs((a_hat + b_hat) - 1.0) < 1e-3
        )
        if max_resid < 1e-7 and b_hat > 1e-3 and a_hat > 1e-3 and not is_ta:
            alerts.append(
                Alert(
                    rule_id="CLIN-EVAL-002",
                    domain="clinical",
                    module="clinical",
                    severity="HIGH",
                    priority="P1",
                    title="Single-threshold fixed-binary DCA curve detected",
                    message=(
                        f"Net Benefit is strictly linear in threshold odds (max_resid={max_resid:.2e}), "
                        "proving predictions were never re-thresholded across cutpoints."
                    ),
                    file=file_label,
                    location=location_label,
                    evidence={"a_hat": a_hat, "b_hat": b_hat, "max_resid": max_resid},
                )
            )

    bound_violations: list[str] = []
    if float(np.max(nb_i)) > 1.0 + 1e-4:
        bound_violations.append(f"max(NB)={float(np.max(nb_i)):.4f} > 1.0")
    if inferred_prev is not None and float(np.max(nb_i)) > inferred_prev + 2e-3:
        bound_violations.append(f"max(NB)={float(np.max(nb_i)):.4f} > prevalence={inferred_prev:.4f}")
    if float(np.max(-odds - nb_i)) > 2e-3:
        bound_violations.append("NB violates theoretical floor -pt/(1-pt)")
    if bound_violations:
        alerts.append(
            Alert(
                rule_id="CLIN-EVAL-002",
                domain="clinical",
                module="clinical",
                severity="CRITICAL",
                priority="P0",
                title="Mathematically impossible Decision Curve Analysis (DCA) values",
                message="; ".join(bound_violations) + ".",
                file=file_label,
                location=location_label,
                evidence={"bound_violations": bound_violations},
            )
        )

    return alerts, {"n_points": int(pt_i.size), "inferred_prevalence": inferred_prev}


def audit_dca_table(table: TableData) -> list[Alert]:
    """Detect DCA columns in a TableData and run `check_dca_curve` on each model NB column."""
    if not table.headers or len(table.rows) < 4:
        return []
    thresh_col = next(
        (
            j
            for j, h in enumerate(table.headers)
            if re.search(r"^(?:p_?t|thresh(?:old)?|threshold_?prob(?:ability)?|cutoff|risk_?threshold)$", h.strip(), re.I)
        ),
        None,
    )
    if thresh_col is None:
        return []

    def _col_floats(idx: int) -> np.ndarray:
        vals = []
        for row in table.rows:
            v = row[idx] if idx < len(row) else None
            try:
                vals.append(float(v) if v is not None else np.nan)
            except (TypeError, ValueError):
                vals.append(np.nan)
        return np.asarray(vals, dtype=np.float64)

    pt = _col_floats(thresh_col)
    if np.sum(np.isfinite(pt)) < 4:
        return []

    treat_all_arr: np.ndarray | None = None
    nb_cols: list[tuple[int, str]] = []
    for j, h in enumerate(table.headers):
        if j == thresh_col:
            continue
        hl = h.strip().lower()
        if re.search(r"(?:treat_?all|all_?patients|nb_?all)", hl):
            treat_all_arr = _col_floats(j)
        elif re.search(r"(?:treat_?none|nb_?none|none)", hl):
            continue
        elif re.search(r"(?:net_?benefit|^nb\b|dca)", hl):
            nb_cols.append((j, h))

    alerts: list[Alert] = []
    for j, h in nb_cols:
        nb = _col_floats(j)
        if np.sum(np.isfinite(nb)) < 4:
            continue
        col_alerts, _ = check_dca_curve(
            pt,
            nb,
            treat_all=treat_all_arr,
            file_label=table.source_file,
            location_label=f"sheet '{table.name}' col '{h}'",
        )
        alerts.extend(col_alerts)
    return alerts


def audit_linear_coefficients(
    coefs: dict[str, float],
    expected_directions: dict[str, int] | None = None,
    file_label: str | None = None,
    location_label: str | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Audit named clinical regression/Cox coefficients against established clinical directionality."""
    dir_map = dict(DEFAULT_CLINICAL_DIRECTIONS)
    if expected_directions:
        dir_map.update({_normalize_feat(k): int(v) for k, v in expected_directions.items()})

    violations: list[dict[str, Any]] = []
    checked: list[str] = []
    for fname, val in coefs.items():
        d = _lookup_direction(fname, dir_map)
        if d is None:
            continue
        checked.append(fname)
        fval = float(val)
        if fval * d < -1e-6:
            violations.append({"feature": fname, "coefficient": fval, "expected_sign": "+" if d > 0 else "-"})

    alerts: list[Alert] = []
    if violations:
        all_nonneg = all(float(v) >= -1e-9 for v in coefs.values()) and any(float(v) > 1e-6 for v in coefs.values())
        sev = "CRITICAL" if (len(violations) >= 2 or all_nonneg) else "HIGH"
        alerts.append(
            Alert(
                rule_id="CLIN-DEPLOY-003",
                domain="clinical",
                module="clinical",
                severity=sev,  # type: ignore[arg-type]
                priority="P0" if sev == "CRITICAL" else "P1",
                title="Clinical coefficient directionality inversion detected",
                message=(
                    f"{len(violations)} clinical risk marker(s) have inverted coefficient signs ("
                    + ", ".join(f"{v['feature']}={v['coefficient']:+.4f}" for v in violations[:5])
                    + ")."
                ),
                file=file_label,
                location=location_label,
                evidence={"violations": violations, "all_coefficients_non_negative": all_nonneg},
            )
        )
    return alerts, {"n_checked": len(checked), "violations": violations}


def audit_risk_calculator(
    models: Callable[[np.ndarray], np.ndarray] | dict[str, Callable[[np.ndarray], np.ndarray]],
    feature_names: list[str],
    X_grid: np.ndarray,
    hierarchy_pairs: list[tuple[str, str]] | None = None,
    expected_directions: dict[str, int] | None = None,
    file_label: str | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Black-box verifier for deployed clinical risk functions (bounds, hierarchy, monotonicity)."""
    model_map = {"risk": models} if callable(models) else dict(models)
    X = np.asarray(X_grid, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    n_samples, n_features = X.shape
    if n_samples == 0 or n_features != len(feature_names):
        return [], {"skipped": True}

    alerts: list[Alert] = []
    preds: dict[str, np.ndarray] = {}

    for mname, fn in model_map.items():
        p = np.asarray(fn(X), dtype=np.float64).ravel()
        preds[mname] = p
        bad = int(np.sum(~np.isfinite(p) | (p < -1e-6) | (p > 1.0 + 1e-6)))
        if bad > 0:
            alerts.append(
                Alert(
                    rule_id="CLIN-DEPLOY-001",
                    domain="clinical",
                    module="clinical",
                    severity="CRITICAL",
                    priority="P0",
                    title="Probability axiom bounds violation ([0, 1] or non-finite output)",
                    message=f"Endpoint '{mname}' produced invalid probabilities on {bad}/{n_samples} profiles.",
                    file=file_label,
                    location=f"endpoint '{mname}'",
                    evidence={"endpoint": mname, "n_invalid": bad},
                )
            )

    for sub_name, par_name in hierarchy_pairs or []:
        if sub_name not in preds or par_name not in preds:
            continue
        p_sub, p_par = preds[sub_name], preds[par_name]
        valid = np.isfinite(p_sub) & np.isfinite(p_par)
        excess = np.where(valid, p_sub - p_par, -np.inf)
        n_viol = int(np.sum(valid & (excess > 1e-4)))
        if n_viol > 0:
            alerts.append(
                Alert(
                    rule_id="CLIN-DEPLOY-001",
                    domain="clinical",
                    module="clinical",
                    severity="CRITICAL",
                    priority="P0",
                    title="Probability hierarchy axiom violation (P_cause > P_all_cause)",
                    message=f"Sub-endpoint '{sub_name}' exceeds parent '{par_name}' on {n_viol} profiles.",
                    file=file_label,
                    location=f"'{sub_name}' vs '{par_name}'",
                    evidence={"n_violations": n_viol, "max_excess": float(np.max(excess))},
                )
            )

    n_ref = min(20, n_samples)
    X_ref = X[np.linspace(0, n_samples - 1, num=n_ref, dtype=int)]
    dir_map = dict(DEFAULT_CLINICAL_DIRECTIONS)
    if expected_directions:
        dir_map.update({_normalize_feat(k): int(v) for k, v in expected_directions.items()})

    for mname, fn in model_map.items():
        viols: list[dict[str, Any]] = []
        for j, fname in enumerate(feature_names):
            exp_d = _lookup_direction(fname, dir_map)
            if exp_d is None:
                continue
            finite = X[:, j][np.isfinite(X[:, j])]
            uniq = np.unique(finite)
            if uniq.size < 2:
                continue
            lo_v, hi_v = (float(uniq[0]), float(uniq[1])) if uniq.size == 2 else (float(np.percentile(finite, 5)), float(np.percentile(finite, 95)))
            if hi_v <= lo_v:
                continue
            sweep = np.array([lo_v, hi_v]) if uniq.size == 2 else np.linspace(lo_v, hi_v, 10)
            X_sw = np.repeat(X_ref, sweep.size, axis=0)
            X_sw[:, j] = np.tile(sweep, n_ref)
            mean_curve = np.nanmean(np.asarray(fn(X_sw), dtype=np.float64).reshape(n_ref, sweep.size), axis=0)
            delta = float(mean_curve[-1] - mean_curve[0])
            rho = _spearman_corr(sweep, mean_curve) if sweep.size >= 4 else (1.0 if exp_d * delta > 0 else -1.0)
            if exp_d * delta < -0.01 and (sweep.size == 2 or rho * exp_d < -0.5):
                viols.append({"feature": fname, "expected_direction": "+" if exp_d > 0 else "-", "delta": round(delta, 5)})
        if viols:
            alerts.append(
                Alert(
                    rule_id="CLIN-DEPLOY-003",
                    domain="clinical",
                    module="clinical",
                    severity="CRITICAL" if len(viols) >= 2 else "HIGH",
                    priority="P0" if len(viols) >= 2 else "P1",
                    title="Clinical directionality / monotonicity violation in risk calculator",
                    message=f"Endpoint '{mname}' moves risk in the opposite clinical direction for {len(viols)} marker(s).",
                    file=file_label,
                    location=f"endpoint '{mname}'",
                    evidence={"endpoint": mname, "violations": viols},
                )
            )

    return alerts, {"n_profiles": n_samples}


def run_clinical_checks(ctx: DomainCheckContext) -> list[Alert]:
    """Entry point registered under the `clinical` domain plugin."""
    alerts: list[Alert] = []
    for doc in ctx.code_docs:
        if doc.language == "python":
            alerts.extend(scan_clinical_python_code(doc))
        elif doc.language in ("r", "javascript"):
            alerts.extend(_scan_clinical_r_or_js(doc))
    for tbl in ctx.tables:
        alerts.extend(audit_dca_table(tbl))
    return alerts


register_domain_checker("clinical", run_clinical_checks)
