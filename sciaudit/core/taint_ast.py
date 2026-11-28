"""Universal Python AST Dataflow & Taint Analyzer (sciaudit.core.taint_ast).

Tracks train/val/test split boundaries and data provenance across Python scripts
and Jupyter notebooks (.ipynb), detecting 5 high-precision ML integrity defects
while automatically ignoring comments, dead code (`if False:`), and Pipeline-wrapped
transformers:

  - CORE-TAINT-001: Pre-split fit / fit_transform / fit_resample on full dataset X
  - CORE-TAINT-002: Direct fit / fit_transform / fit_resample on X_test / test data
  - CORE-TAINT-003: X_test / test_loader (or val=test alias) flowing into eval_set,
                    validation_data, early_stopping, hyperparameter search, or gating
                    torch.save / checkpoint / best-metric selection
  - CORE-TAINT-004: np.delete(permuted_indices, test_indices) positional-deletion bug
  - CORE-TAINT-005: Fixed-seed bootstrap / resampling loop resetting RNG to a constant
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any

from ..types import Alert, CodeDocument
from .ast_utils import is_boolean_or_filter_expr

# Stateful transformers / imputers / scalers / selectors / oversamplers
# Intentionally excludes LabelEncoder (commonly applied cleanly to target y).
_STATEFUL_PREPROCESSORS: frozenset[str] = frozenset(
    {
        "SMOTE",
        "ADASYN",
        "BorderlineSMOTE",
        "SVMSMOTE",
        "SMOTENC",
        "SMOTEN",
        "SMOTETomek",
        "SMOTEENN",
        "RandomOverSampler",
        "RandomUnderSampler",
        "TomekLinks",
        "EditedNearestNeighbours",
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "Normalizer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "PCA",
        "TruncatedSVD",
        "FastICA",
        "NMF",
        "SelectKBest",
        "SelectPercentile",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "LassoCV",
        "VarianceThreshold",
        "KBinsDiscretizer",
        "OneHotEncoder",
        "OrdinalEncoder",
        "TargetEncoder",
        "TfidfVectorizer",
        "CountVectorizer",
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
        "ScaffoldSplitter",
        "RandomSplitter",
        "RandomStratifiedSplitter",
        "FingerprintSplitter",
        "MaxMinSplitter",
        "ButinaSplitter",
        "MolecularWeightSplitter",
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "random_split",
    }
)

_GROUP_OR_SCAFFOLD_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "ScaffoldSplitter",
        "ButinaSplitter",
        "MurckoScaffold",
        "GenerateScaffold",
        "MurckoScaffoldSmiles",
        "MakeScaffoldGeneric",
    }
)

_TEMPORAL_SPLITTERS: frozenset[str] = frozenset({"TimeSeriesSplit"})

_ACTUAL_SPLIT_EXEC_FUNCS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "random_split",
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "train_valid_test_split",
        "k_fold_split",
    }
)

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

_TEST_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|"
    r"(?:test|tst)_?(?:x|y|df|data|dataset|set|files?|paths?|split|"
    r"loader|dl|dataloader|idx|indices|auc|auroc|acc|accuracy|f1|loss|mae|rmse|mse|r2|score|"
    r"prob|probs|pred|preds|metrics?|results?|[a-z0-9]+_dataset|[a-z0-9]+_loader)|"
    r"dtest|holdout_?(?:x|y|df|data|set|loader|files?)|"
    r"external_?(?:x|y|df|data|set|loader|files?))(?:$|_)",
    re.IGNORECASE,
)

_VAL_ALIAS_TARGET_RE = re.compile(
    r"^(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|set|files?|paths?|split|"
    r"loader|dl|dataloader|idx|indices|labels?|targets?|ids?)|"
    r"valid_?(?:x|y|df|data|dataset|set|files?|paths?|split|loader|dl|dataloader|idx|indices|labels?|targets?|ids?)|"
    r"validation_?(?:x|y|df|data|dataset|set|loader|dataset_?loader|dataloader)|"
    r"dev_?(?:x|y|df|data|dataset|set|files?|loader|labels?|targets?|ids?))$",
    re.IGNORECASE,
)

_TEST_ALIAS_SOURCE_RE = re.compile(
    r"^(?:x_?test|y_?test|x_?te|y_?te|"
    r"(?:test|tst)_?(?:x|y|df|data|dataset|set|files?|paths?|split|"
    r"loader|dl|dataloader|idx|indices|[a-z0-9]+_dataset|[a-z0-9]+_loader)|"
    r"holdout_?(?:x|y|df|data|dataset|set|files?|loader))$",
    re.IGNORECASE,
)

_VAL_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|set|files?|paths?|split|"
    r"loader|dl|dataloader|idx|indices|labels?|targets?|ids?|auc|auroc|acc|accuracy|f1|loss|mae|rmse|mse|r2|score|"
    r"prob|probs|pred|preds|metrics?|results?|exact|err|error|ppl|perplexity|bleu|rouge|iou|dice|map|ap|ndcg|mrr)|"
    r"valid_?(?:x|y|df|data|dataset|set|files?|paths?|split|loader|dl|dataloader|idx|indices|labels?|targets?|ids?|"
    r"auc|auroc|acc|accuracy|f1|loss|mae|rmse|mse|r2|score|prob|probs|pred|preds|metrics?|results?)|"
    r"dev_?(?:x|y|df|data|dataset|set|files?|loader|labels?|targets?|ids?|auc|acc|accuracy|f1|loss|score|metrics?|results?)|"
    r"best_?val(?:id)?(?:_[a-z0-9]+)?)(?:$|_)",
    re.IGNORECASE,
)

_SCALAR_SIZE_TEST_RE = re.compile(
    r"^(?:len|n|num|cnt|count|size|shape|dim|idx|index|indices|ratio|frac|split|batch|return)_?test"
    r"|^test_?(?:len|length|size|count|cnt|num|ratio|frac|dim|shape|start|end)$",
    re.IGNORECASE,
)

_SPLIT_FACTORY_FN_RE = re.compile(
    r"(?:train.*test|test.*train)",
    re.IGNORECASE,
)

_POST_TRAIN_EVAL_FUNCS: frozenset[str] = frozenset(
    {"evaluate", "eval", "test", "predict", "score", "infer", "inference"}
)

_TRAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|x_?tr|y_?tr|train_?(?:x|y|df|data|dataset|set|loader|dl|idx|indices)|dtrain)(?:$|_)",
    re.IGNORECASE,
)

_CALL_TRAIN_ARG_RE = re.compile(
    r"(?:^|_)(?:x_?train|y_?train|df_?train|x_?tr|y_?tr|dtrain|"
    r"train_?(?:x|y|df|data|dataset|set|loader|dl|idx|indices|csv|file|files|path|paths|dir|split|features|labels|samples|ids|fold)|"
    r"tr_?(?:x|y|df|data|dataset|set|csv|file|files|path|paths|features|labels|idx|indices))(?:$|_)",
    re.IGNORECASE,
)

_FIT_GUARD_VAR_RE = re.compile(
    r"^(?:is_?train(?:ing)?|train(?:ing)?|is_?fit|fit_?scaler|fit_?transform\w*|do_?fit|"
    r"should_?fit|refit|fit|split|mode|phase|subset|stage|fold_?type|use_?train)$",
    re.IGNORECASE,
)

_SCALER_PARAM_RE = re.compile(
    r"(?:^|_)(?:scaler|label_?scaler|feature_?scaler|preproc(?:essor)?|transformer|imputer|"
    r"encoder|pca|selector|vectorizer|fitted_?(?:scaler|transformer|imputer|preproc\w*))(?:$|_)",
    re.IGNORECASE,
)

_SPLIT_GUARD_LITERALS: frozenset[str] = frozenset(
    {
        "train",
        "training",
        "fit",
        "val",
        "valid",
        "validation",
        "dev",
        "test",
        "testing",
        "eval",
        "evaluation",
        "infer",
        "inference",
    }
)

_EVAL_HELPER_TOKENS: frozenset[str] = frozenset(
    {
        "eval",
        "evaluate",
        "evaluation",
        "val",
        "valid",
        "validate",
        "validation",
        "test",
        "testing",
        "infer",
        "inference",
        "predict",
        "score",
        "assess",
        "benchmark",
    }
)

_NON_EVAL_PREFIXES: frozenset[str] = frozenset(
    {
        "log",
        "print",
        "plot",
        "draw",
        "render",
        "save",
        "write",
        "dump",
        "export",
        "record",
        "display",
        "show",
        "format",
    }
)

_SPLIT_KW_NAMES: frozenset[str] = frozenset(
    {"split", "mode", "phase", "subset", "stage", "partition", "dataset", "set", "eval_split", "data_split"}
)

_TEST_SPLIT_LITERAL_RE = re.compile(
    r"^(?:test|testing|test_?set|test_?split|holdout|held_?out|external|external_?test)$",
    re.IGNORECASE,
)

_VAL_SPLIT_LITERAL_RE = re.compile(
    r"^(?:val|valid|validation|dev|val_?set|valid_?set|dev_?set)$",
    re.IGNORECASE,
)

_TRAIN_SPLIT_LITERAL_RE = re.compile(
    r"^(?:train|training|train_?set|train_?split)$",
    re.IGNORECASE,
)

_BEST_VAR_RE = re.compile(
    r"(?:^|_)(?:best_?(?:score|auc|auroc|acc|accuracy|loss|f1|mae|rmse|mse|r2|metric|model|"
    r"params|weights|state|ckpt|checkpoint|epoch|val|test|perf)|opt_?params|min_?loss|max_?auc|"
    r"max_?acc|min_?mae|min_?rmse|max_?r2)(?:$|_)",
    re.IGNORECASE,
)

_CHECKPOINT_SINK_FUNCS: frozenset[str] = frozenset(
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
    }
)

_SAVE_FUNCS: frozenset[str] = _CHECKPOINT_SINK_FUNCS | frozenset(
    {"save", "dump", "deepcopy", "state_dict"}
)

_BEST_FLAG_KW_NAMES: frozenset[str] = frozenset(
    {"is_best", "best", "save_best", "is_best_model", "best_only"}
)

_SEED_CALLS: frozenset[str] = frozenset(
    {"seed", "manual_seed", "manual_seed_all", "default_rng", "RandomState", "set_seed", "seed_everything"}
)

_RESAMPLE_OR_RAND_CALLS: frozenset[str] = frozenset(
    {
        "resample",
        "choice",
        "randint",
        "integers",
        "permutation",
        "shuffle",
        "rand",
        "randn",
        "normal",
        "uniform",
        "sample",
        "choices",
        "train_test_split",
        "bootstrap",
    }
)

_LOOP_MODEL_ITER_RE = re.compile(
    r"(?:model|clf|classifier|reg|regressor|estimator|algo|method|param|alpha|lambda|"
    r"lr|depth|hidden|layer|config|dataset|cohort|feature|col|task|target|endpoint|fold|"
    r"seed|name|key|file|path|sheet|metric)",
    re.IGNORECASE,
)

_LOOP_BOOT_RE = re.compile(
    r"(?:boot|bootstrap|resample|iter|rep|repeat|trial|mc|monte|perm|permutation|sim|run|sample)",
    re.IGNORECASE,
)

_PERMUTED_IDX_VAR_RE = re.compile(
    r"(?:test|val|valid|holdout|fold|eval)_?(?:idx|idxs|ind|inds|index|indices)",
    re.IGNORECASE,
)

_SPLITTER_OBJ_RE = re.compile(
    r"(?:^|_)(?:kf|kfold|skf|gkf|sgkf|rkf|rskf|cv|splitter|tscv|gss|sss|logo|lpgo|scaffold_?split\w*)(?:$|_|\d)",
    re.IGNORECASE,
)


@dataclass
class TaintAnalysisFacts:
    """Observed code-level split and preprocessing facts for Methods Contract verification."""

    splitters_used: set[str] = field(default_factory=set)
    has_group_or_scaffold_split: bool = False
    has_temporal_split: bool = False
    has_random_split: bool = False
    has_pipeline: bool = False
    preprocessors_used: set[str] = field(default_factory=set)

    def merge(self, other: TaintAnalysisFacts) -> None:
        self.splitters_used |= other.splitters_used
        self.has_group_or_scaffold_split = (
            self.has_group_or_scaffold_split or other.has_group_or_scaffold_split
        )
        self.has_temporal_split = self.has_temporal_split or other.has_temporal_split
        self.has_random_split = self.has_random_split or other.has_random_split
        self.has_pipeline = self.has_pipeline or other.has_pipeline
        self.preprocessors_used |= other.preprocessors_used

    def to_dict(self) -> dict[str, Any]:
        return {
            "splitters_used": sorted(self.splitters_used),
            "has_group_or_scaffold_split": self.has_group_or_scaffold_split,
            "has_temporal_split": self.has_temporal_split,
            "has_random_split": self.has_random_split,
            "has_pipeline": self.has_pipeline,
            "preprocessors_used": sorted(self.preprocessors_used),
        }


def _get_call_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _get_full_attr_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _get_full_attr_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _collect_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _collect_names_and_attrs(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


def _extract_assign_targets(targets: list[ast.expr]) -> list[str]:
    names: list[str] = []
    for t in targets:
        if isinstance(t, ast.Name):
            names.append(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            names.extend(_extract_assign_targets(t.elts))
        elif isinstance(t, ast.Starred) and isinstance(t.value, ast.Name):
            names.append(t.value.id)
    return names


def _is_constant_false(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is False or node.value == 0
    return False


def _is_constant_true(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is True or node.value == 1
    return False


def _is_constant_expr(node: ast.AST) -> bool:
    """Return True if AST expression evaluates strictly from literals / unary ops on literals."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, str, bool))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_constant_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_constant_expr(node.left) and _is_constant_expr(node.right)
    return False


def _is_inside_pipeline(parent_map: dict[ast.AST, ast.AST], node: ast.AST) -> bool:
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, ast.Call) and _get_call_name(cur) in _PIPELINE_CONTAINERS:
            return True
        cur = parent_map.get(cur)
    return False


def _is_positional_index_expr(node: ast.AST) -> bool:
    """Return True if expression represents explicit positions (slice, arange, range, int)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return True
    if isinstance(node, ast.Slice):
        return True
    if isinstance(node, ast.Call):
        cname = _get_call_name(node)
        if cname in ("slice", "range", "arange", "s_"):
            return True
    if isinstance(node, ast.Subscript):
        base = _get_full_attr_name(node.value)
        if base.endswith(".s_") or base == "s_":
            return True
    return False


def _is_permutation_call(node: ast.Call) -> bool:
    cname = _get_call_name(node)
    if cname in ("permutation", "randperm"):
        return True
    if cname == "sample":
        full = _get_full_attr_name(node.func).lower()
        if "random" in full:
            return True
    if cname == "choice":
        for kw in node.keywords:
            if kw.arg == "replace" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                return True
    return False


def _get_self_attr_key(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return f"self.{node.attr}"
    return ""


def _extract_assign_target_keys(targets: list[ast.expr]) -> list[str]:
    """Extract bare Name ids and `self.<attr>` keys from assignment targets."""
    keys: list[str] = []
    for t in targets:
        if isinstance(t, ast.Name):
            keys.append(t.id)
        elif isinstance(t, ast.Attribute):
            skey = _get_self_attr_key(t)
            if skey:
                keys.append(skey)
        elif isinstance(t, (ast.Tuple, ast.List)):
            keys.extend(_extract_assign_target_keys(t.elts))
        elif isinstance(t, ast.Starred):
            if isinstance(t.value, ast.Name):
                keys.append(t.value.id)
            else:
                skey = _get_self_attr_key(t.value)
                if skey:
                    keys.append(skey)
    return keys


def _collect_names_and_self_attrs(node: ast.AST) -> set[str]:
    keys: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            keys.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            skey = _get_self_attr_key(sub)
            if skey:
                keys.add(skey)
    return keys


def _split_ident_tokens(name: str) -> list[str]:
    return [tok.lower() for tok in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[0-9]+", name)]


def _classify_split_literal(val: str) -> str | None:
    s = val.strip()
    if _TEST_SPLIT_LITERAL_RE.match(s):
        return "test"
    if _VAL_SPLIT_LITERAL_RE.match(s):
        return "val"
    if _TRAIN_SPLIT_LITERAL_RE.match(s):
        return "train"
    return None


def _get_eval_split_kind(call: ast.Call) -> str | None:
    """Return 'test'/'val'/'train' if `call` invokes an eval/validate/test helper with a split literal."""
    cname = _get_call_name(call)
    if not cname or cname in _SPLIT_FUNCS:
        return None
    tokens = _split_ident_tokens(cname)
    if not tokens or tokens[0] in _NON_EVAL_PREFIXES:
        return None
    if not any(t in _EVAL_HELPER_TOKENS for t in tokens):
        return None
    for kw in call.keywords:
        if kw.arg in _SPLIT_KW_NAMES and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            kind = _classify_split_literal(kw.value.value)
            if kind is not None:
                return kind
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            kind = _classify_split_literal(arg.value)
            if kind is not None:
                return kind
    return None


def _eval_split_in_assign_rhs(expr: ast.AST) -> tuple[str, str] | None:
    """Check whether assignment RHS directly invokes an eval helper with an explicit split literal."""
    if isinstance(expr, ast.Call):
        kind = _get_eval_split_kind(expr)
        if kind is not None:
            return kind, _get_call_name(expr)
        if isinstance(expr.func, ast.Attribute) and _get_call_name(expr) in (
            "item",
            "get",
            "pop",
            "tolist",
            "numpy",
            "cpu",
            "detach",
            "values",
            "items",
        ):
            return _eval_split_in_assign_rhs(expr.func.value)
        return None
    if isinstance(expr, ast.Subscript):
        return _eval_split_in_assign_rhs(expr.value)
    if isinstance(expr, ast.Attribute):
        return _eval_split_in_assign_rhs(expr.value)
    return None


def _is_checkpoint_sink_call(call: ast.Call) -> bool:
    """Return True if `call` is a model/checkpoint persistence sink."""
    cname = _get_call_name(call)
    if cname in _CHECKPOINT_SINK_FUNCS:
        return True
    full = _get_full_attr_name(call.func).lower()
    if cname == "save":
        if full in ("torch.save", "save"):
            return True
        if any(
            k in full
            for k in (
                "torch",
                "model",
                "net",
                "ckpt",
                "checkpoint",
                "weight",
                "trainer",
                "saver",
                "accelerator",
                "fabric",
                "lightning",
                "module",
                "agent",
                "policy",
            )
        ):
            return True
        return False
    if cname == "dump":
        if any(k in full for k in ("json", "yaml", "toml")):
            return False
        if any(k in full for k in ("joblib", "pickle", "dill", "cloudpickle")):
            return True
    return False


def _collect_non_negated_flag_refs(expr: ast.AST, flag_keys: set[str], *, negated: bool = False) -> list[str]:
    """Collect non-negated references to boolean flag variables/self-attrs inside `expr`."""
    if not flag_keys:
        return []
    hits: list[str] = []
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _collect_non_negated_flag_refs(expr.operand, flag_keys, negated=not negated)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op = expr.ops[0]
        left, right = expr.left, expr.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is)) and _is_constant_false(right):
            return _collect_non_negated_flag_refs(left, flag_keys, negated=not negated)
        if isinstance(op, (ast.Eq, ast.Is)) and _is_constant_false(left):
            return _collect_non_negated_flag_refs(right, flag_keys, negated=not negated)
        if isinstance(op, (ast.NotEq, ast.IsNot)) and _is_constant_true(right):
            return _collect_non_negated_flag_refs(left, flag_keys, negated=not negated)
        if isinstance(op, (ast.NotEq, ast.IsNot)) and _is_constant_true(left):
            return _collect_non_negated_flag_refs(right, flag_keys, negated=not negated)
    if isinstance(expr, ast.Name):
        if not negated and expr.id in flag_keys:
            hits.append(expr.id)
        return hits
    if isinstance(expr, ast.Attribute):
        skey = _get_self_attr_key(expr)
        if skey:
            if not negated and skey in flag_keys:
                hits.append(skey)
            return hits
    for child in ast.iter_child_nodes(expr):
        hits.extend(_collect_non_negated_flag_refs(child, flag_keys, negated=negated))
    return sorted(set(hits))


def _block_checkpoint_sink_status(
    stmts: list[ast.stmt],
    flag_keys: set[str],
) -> tuple[bool, bool]:
    """Inspect a statement block (skipping nested def/class and dead branches) for checkpoint sinks."""
    has_sink = False
    has_sink_passing_flag = False

    def _walk(block: list[ast.stmt]) -> None:
        nonlocal has_sink, has_sink_passing_flag
        for s in block:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.If):
                if _is_constant_false(s.test):
                    _walk(s.orelse)
                    continue
                if _is_constant_true(s.test):
                    _walk(s.body)
                    continue
            for call in _direct_calls_in_stmt(s):
                if _is_checkpoint_sink_call(call):
                    has_sink = True
                    if flag_keys:
                        for arg in call.args:
                            if _collect_non_negated_flag_refs(arg, flag_keys):
                                has_sink_passing_flag = True
                        for kw in call.keywords:
                            if _collect_non_negated_flag_refs(kw.value, flag_keys):
                                has_sink_passing_flag = True
            if isinstance(s, (ast.For, ast.While, ast.With)):
                _walk(s.body)
            elif isinstance(s, ast.If):
                _walk(s.body)
                _walk(s.orelse)
            elif isinstance(s, ast.Try):
                _walk(s.body)
                for h in s.handlers:
                    _walk(h.body)
                _walk(s.finalbody)

    _walk(stmts)
    return has_sink, has_sink_passing_flag


def _is_size_or_shape_context(node: ast.AST, parent_map: dict[ast.AST, ast.AST], root: ast.AST) -> bool:
    """Return True if `node` appears inside `len(...)` or `.shape` inside comparison `root`."""
    cur: ast.AST | None = node
    while cur is not None and cur is not root:
        parent = parent_map.get(cur)
        if isinstance(parent, ast.Call) and _get_call_name(parent) == "len":
            return True
        if isinstance(parent, ast.Attribute) and parent.attr in ("shape", "size", "ndim"):
            return True
        cur = parent
    return False


@dataclass(frozen=True)
class _FittingCallableInfo:
    name: str
    kind: str  # "class" or "function"
    transformer: str
    fit_line: int
    def_line: int


def _branch_fit_vs_transform(stmts: list[ast.stmt]) -> tuple[bool, bool]:
    """Return (has_fit_or_fit_transform, has_transform) within `stmts` (skipping def/class/dead code)."""
    has_fit = False
    has_transform = False

    def _walk(block: list[ast.stmt]) -> None:
        nonlocal has_fit, has_transform
        for s in block:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.If):
                if _is_constant_false(s.test):
                    _walk(s.orelse)
                    continue
                if _is_constant_true(s.test):
                    _walk(s.body)
                    continue
            for call in _direct_calls_in_stmt(s):
                cname = _get_call_name(call)
                if cname in ("fit", "fit_transform", "fit_resample"):
                    has_fit = True
                elif cname == "transform":
                    has_transform = True
            if isinstance(s, (ast.For, ast.While, ast.With)):
                _walk(s.body)
            elif isinstance(s, ast.If):
                _walk(s.body)
                _walk(s.orelse)
            elif isinstance(s, ast.Try):
                _walk(s.body)
                for h in s.handlers:
                    _walk(h.body)
                _walk(s.finalbody)

    _walk(stmts)
    return has_fit, has_transform


def _is_fit_guard_if(stmt: ast.If, param_names: set[str]) -> bool:
    """Return True if `if` guards fitting by train/split/fit mode or optional pre-fitted scaler."""
    test = stmt.test
    # 1. Condition checks a train/split/fit guard variable/attr or split string literal
    for sub in ast.walk(test):
        if isinstance(sub, ast.Name) and _FIT_GUARD_VAR_RE.match(sub.id):
            return True
        if isinstance(sub, ast.Attribute) and _FIT_GUARD_VAR_RE.match(sub.attr):
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if sub.value.strip().lower() in _SPLIT_GUARD_LITERALS:
                return True

    # 2. Condition checks `is None` / `is not None` on a parameter/scaler, or truthiness of a scaler
    for sub in ast.walk(test):
        if isinstance(sub, ast.Compare) and any(isinstance(op, (ast.Is, ast.IsNot)) for op in sub.ops):
            operands = [sub.left, *sub.comparators]
            has_none = any(isinstance(o, ast.Constant) and o.value is None for o in operands)
            if has_none:
                for o in operands:
                    if isinstance(o, ast.Name) and (o.id in param_names or _SCALER_PARAM_RE.search(o.id)):
                        return True
                    if isinstance(o, ast.Attribute) and (o.attr in param_names or _SCALER_PARAM_RE.search(o.attr)):
                        return True
        if isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not):
            op = sub.operand
            if isinstance(op, ast.Name) and _SCALER_PARAM_RE.search(op.id):
                return True
            if isinstance(op, ast.Attribute) and _SCALER_PARAM_RE.search(op.attr):
                return True

    if isinstance(test, ast.Name) and _SCALER_PARAM_RE.search(test.id):
        return True
    if isinstance(test, ast.Attribute) and _SCALER_PARAM_RE.search(test.attr):
        return True
    if isinstance(test, ast.BoolOp):
        for v in test.values:
            if isinstance(v, ast.Name) and _SCALER_PARAM_RE.search(v.id):
                return True
            if isinstance(v, ast.Attribute) and _SCALER_PARAM_RE.search(v.attr):
                return True

    # 3. Asymmetric fit vs transform branches (`if ...: fit_transform(...) else: transform(...)`)
    if stmt.orelse:
        body_fit, body_tr = _branch_fit_vs_transform(stmt.body)
        else_fit, else_tr = _branch_fit_vs_transform(stmt.orelse)
        if (body_fit and else_tr and not else_fit) or (else_fit and body_tr and not body_fit):
            return True

    return False


def _is_actual_split_call(call: ast.Call, splitter_vars: set[str]) -> bool:
    cname = _get_call_name(call)
    if cname in _ACTUAL_SPLIT_EXEC_FUNCS:
        return True
    if cname == "split" and isinstance(call.func, ast.Attribute):
        recv_full = _get_full_attr_name(call.func.value)
        recv_root = recv_full.split(".")[0]
        if (
            recv_root in splitter_vars
            or _SPLITTER_OBJ_RE.search(recv_root)
            or (isinstance(call.func.value, ast.Call) and _get_call_name(call.func.value) in _SPLIT_FUNCS)
        ):
            return True
    return False


def _scan_callable_for_presplit_fit(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    class_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] | None,
    parent_map: dict[ast.AST, ast.AST],
    splitter_vars: set[str],
) -> tuple[str, int] | None:
    """Return `(transformer_cls, fit_line)` if `fn_node` unconditionally fits a stateful preprocessor before any split."""
    param_names = {
        a.arg
        for a in (
            list(fn_node.args.posonlyargs)
            + list(fn_node.args.args)
            + list(fn_node.args.kwonlyargs)
        )
        if a.arg not in ("self", "cls")
    }
    local_preprocs: dict[str, str] = {}
    local_splitters = set(splitter_vars)
    found: tuple[str, int] | None = None
    split_seen = False
    visited_methods: set[str] = {fn_node.name}

    def _resolve_local_preproc(call_node: ast.Call) -> str:
        if not isinstance(call_node.func, ast.Attribute):
            return ""
        recv = call_node.func.value
        if isinstance(recv, ast.Call):
            inner = _get_call_name(recv)
            if inner in _STATEFUL_PREPROCESSORS:
                return inner
        elif isinstance(recv, ast.Name):
            return local_preprocs.get(recv.id, "")
        else:
            skey = _get_self_attr_key(recv)
            if skey:
                return local_preprocs.get(skey, "")
        return ""

    def _walk(stmts: list[ast.stmt], *, guarded: bool) -> None:
        nonlocal found, split_seen
        for stmt in stmts:
            if found is not None or split_seen:
                return
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    _walk(stmt.orelse, guarded=guarded)
                    continue
                if _is_constant_true(stmt.test):
                    _walk(stmt.body, guarded=guarded)
                    continue

            # Track local / self.<attr> preprocessor & splitter assignments
            raw_targets: list[ast.expr] = []
            assign_value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                raw_targets = list(stmt.targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raw_targets = [stmt.target]
                assign_value = stmt.value

            if assign_value is not None and isinstance(assign_value, ast.Call):
                vcname = _get_call_name(assign_value)
                if vcname in _STATEFUL_PREPROCESSORS and not _is_inside_pipeline(parent_map, assign_value):
                    for k in _extract_assign_target_keys(raw_targets):
                        local_preprocs[k] = vcname
                if vcname in _SPLIT_FUNCS or vcname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    local_splitters.update(_extract_assign_targets(raw_targets))

            # Inspect direct calls in statement
            for call in _direct_calls_in_stmt(stmt):
                if _is_actual_split_call(call, local_splitters):
                    split_seen = True
                    return
                cname = _get_call_name(call)
                if (
                    not guarded
                    and cname in ("fit", "fit_transform", "fit_resample")
                    and not _is_inside_pipeline(parent_map, call)
                ):
                    t_cls = _resolve_local_preproc(call)
                    if t_cls and call.args:
                        arg0_names = _collect_names_and_attrs(call.args[0])
                        if not any(
                            _TRAIN_VAR_RE.search(n) or _CALL_TRAIN_ARG_RE.search(n) for n in arg0_names
                        ):
                            found = (t_cls, getattr(call, "lineno", getattr(stmt, "lineno", 1)))
                            return
                # Follow 1-hop unconditional self.<helper>() calls inside __init__
                if (
                    not guarded
                    and class_methods is not None
                    and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "self"
                    and cname in class_methods
                    and cname not in visited_methods
                    and cname not in ("fit", "transform", "__getitem__", "__len__")
                ):
                    visited_methods.add(cname)
                    _walk(class_methods[cname].body, guarded=False)
                    if found is not None or split_seen:
                        return

            if isinstance(stmt, ast.If):
                next_guarded = guarded or _is_fit_guard_if(stmt, param_names)
                _walk(stmt.body, guarded=next_guarded)
                if found is not None or split_seen:
                    return
                _walk(stmt.orelse, guarded=next_guarded)
            elif isinstance(stmt, (ast.For, ast.While, ast.With)):
                _walk(stmt.body, guarded=guarded)
            elif isinstance(stmt, ast.Try):
                _walk(stmt.body, guarded=guarded)
                for h in stmt.handlers:
                    _walk(h.body, guarded=guarded)
                _walk(stmt.finalbody, guarded=guarded)

            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

    _walk(fn_node.body, guarded=False)
    return found


def _collect_fitting_callables(
    tree: ast.Module,
    parent_map: dict[ast.AST, ast.AST],
    splitter_vars: set[str],
) -> dict[str, _FittingCallableInfo]:
    """Collect module-level classes (`__init__`) and helper functions that unconditionally fit preprocessors."""
    result: dict[str, _FittingCallableInfo] = {}
    class_defs: list[ast.ClassDef] = []

    def _collect_defs(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    _collect_defs(stmt.orelse)
                elif _is_constant_true(stmt.test):
                    _collect_defs(stmt.body)
                else:
                    _collect_defs(stmt.body)
                    _collect_defs(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.Try)):
                _collect_defs(stmt.body)
            elif isinstance(stmt, ast.ClassDef):
                class_defs.append(stmt)
                methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods[item.name] = item
                init_fn = methods.get("__init__")
                if init_fn is not None:
                    hit = _scan_callable_for_presplit_fit(
                        init_fn,
                        class_methods=methods,
                        parent_map=parent_map,
                        splitter_vars=splitter_vars,
                    )
                    if hit is not None:
                        t_cls, fit_line = hit
                        result[stmt.name] = _FittingCallableInfo(
                            name=stmt.name,
                            kind="class",
                            transformer=t_cls,
                            fit_line=fit_line,
                            def_line=stmt.lineno,
                        )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                hit = _scan_callable_for_presplit_fit(
                    stmt,
                    class_methods=None,
                    parent_map=parent_map,
                    splitter_vars=splitter_vars,
                )
                if hit is not None:
                    t_cls, fit_line = hit
                    result[stmt.name] = _FittingCallableInfo(
                        name=stmt.name,
                        kind="function",
                        transformer=t_cls,
                        fit_line=fit_line,
                        def_line=stmt.lineno,
                    )

    _collect_defs(tree.body)

    # Propagate to subclasses that inherit __init__ without overriding it
    for cls in class_defs:
        if cls.name in result:
            continue
        has_own_init = any(
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "__init__"
            for item in cls.body
        )
        if not has_own_init:
            for base in cls.bases:
                bname = base.id if isinstance(base, ast.Name) else ""
                if bname in result and result[bname].kind == "class":
                    parent_info = result[bname]
                    result[cls.name] = _FittingCallableInfo(
                        name=cls.name,
                        kind="class",
                        transformer=parent_info.transformer,
                        fit_line=parent_info.fit_line,
                        def_line=cls.lineno,
                    )
                    break

    return result


def _call_site_is_train_or_disabled(call: ast.Call, train_tainted: set[str]) -> bool:
    """Return True if a class/helper instantiation is scoped to train split or disables fitting."""
    for arg in call.args:
        arg_keys = _collect_names_and_self_attrs(arg)
        arg_names = _collect_names_and_attrs(arg)
        if any(k in train_tainted for k in arg_keys):
            return True
        if any(_TRAIN_VAR_RE.search(n) or _CALL_TRAIN_ARG_RE.search(n) for n in arg_names):
            return True

    for kw in call.keywords:
        val = kw.value
        val_keys = _collect_names_and_self_attrs(val)
        val_names = _collect_names_and_attrs(val)
        if any(k in train_tainted for k in val_keys):
            return True
        if any(_TRAIN_VAR_RE.search(n) or _CALL_TRAIN_ARG_RE.search(n) for n in val_names):
            return True

        karg = (kw.arg or "").lower()
        if karg in ("train", "is_train", "training", "is_training"):
            if isinstance(val, ast.Constant) and isinstance(val.value, bool):
                return True
        elif karg in ("fit", "fit_scaler", "do_fit", "should_fit", "refit"):
            if isinstance(val, ast.Constant) and isinstance(val.value, bool):
                return True
        elif karg in ("normalize", "scale", "standardize", "preprocess", "transform_data"):
            if isinstance(val, ast.Constant) and (val.value is False or val.value is None):
                return True
        elif karg in _SPLIT_KW_NAMES:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                if _classify_split_literal(val.value) is not None:
                    return True
        elif _SCALER_PARAM_RE.search(karg):
            if not (isinstance(val, ast.Constant) and val.value is None):
                return True

    return False


def _is_camel_class_name(name: str) -> bool:
    """Return True for CamelCase class names like `TestDataset` (a type, never a data tensor)."""
    return bool(re.match(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$", name))


def scan_python_taint(
    doc: CodeDocument,
    symbol_table: Any | None = None,
) -> tuple[list[Alert], TaintAnalysisFacts]:
    """Run real Python AST & inter-procedural dataflow/taint analysis on a CodeDocument."""
    facts = TaintAnalysisFacts()
    if doc.language != "python":
        return [], facts

    tree = doc.parsed_ast()
    if tree is None:
        return [], facts

    parent_map = doc.parent_map()

    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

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
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                domain="core",
                module="taint_ast",
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    # First pass: collect global splitters/pipeline facts across AST
    splitter_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            vcname = _get_call_name(node.value)
            if vcname in _SPLIT_FUNCS or vcname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                splitter_vars.update(_extract_assign_targets(node.targets))
        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            if cname in _PIPELINE_CONTAINERS:
                facts.has_pipeline = True
            if cname in _STATEFUL_PREPROCESSORS:
                facts.preprocessors_used.add(cname)
            if cname in _SPLIT_FUNCS:
                facts.splitters_used.add(cname)
                if cname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    facts.has_group_or_scaffold_split = True
                elif cname in _TEMPORAL_SPLITTERS:
                    facts.has_temporal_split = True
                elif cname == "train_test_split":
                    shuffle_false = any(
                        kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                        for kw in node.keywords
                    )
                    if shuffle_false:
                        facts.has_temporal_split = True
                    else:
                        facts.has_random_split = True
                elif cname in ("KFold", "StratifiedKFold", "ShuffleSplit", "StratifiedShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold", "RandomSplitter", "random_split"):
                    facts.has_random_split = True
            elif cname in _GROUP_OR_SCAFFOLD_SPLITTERS:
                facts.splitters_used.add(cname)
                facts.has_group_or_scaffold_split = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                if alias.name in _GROUP_OR_SCAFFOLD_SPLITTERS:
                    facts.has_group_or_scaffold_split = True

    # Second pass: summarize module-level classes (`__init__`) and helper functions
    # that unconditionally fit stateful preprocessors before any split.
    fitting_callables = _collect_fitting_callables(tree, parent_map, splitter_vars)

    def _analyze_block(
        stmts: list[ast.stmt],
        *,
        preprocessors: dict[str, str],
        fitted_pre_split_objs: dict[str, tuple[str, str, int]],
        pre_split_vars: dict[str, tuple[str, int]],
        pre_split_meta: dict[str, dict[str, Any]],
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        best_flag_test_tainted: dict[str, tuple[list[str], int]],
        permuted_vars: dict[str, int],
        permuted_subsets: dict[str, tuple[str, int]],
        split_seen_line: int | None,
        in_loop: bool = False,
        loop_depth: int = 0,
        enclosing_test_cmp_vars: tuple[str, ...] = (),
        enclosing_func_name: str = "",
    ) -> int | None:
        # Pre-seed YAML val-backed test loader aliases (e.g. `data_loader_test` configured with `split: val`)
        yaml_val_keys: set[str] = (
            set(symbol_table.yaml_val_backed_test_keys) if symbol_table is not None else set()
        )
        yaml_disabled: set[str] = (
            set(symbol_table.yaml_disabled_flags) if symbol_table is not None else set()
        )

        def _is_disabled_guard_expr(test_expr: ast.AST) -> bool:
            if symbol_table is None:
                return False
            # 1. YAML config flag disabled across ALL repo YAML files (e.g. `if cfg.TEST.EVAL:`)
            if yaml_disabled:
                attr_path = _get_full_attr_name(test_expr)
                if attr_path:
                    parts = attr_path.split(".")
                    for i in range(len(parts) - 1):
                        suffix = ".".join(parts[i:])
                        if suffix in yaml_disabled:
                            return True
            # 2. Function bool parameter with `default=False` never passed `True` anywhere in repo
            if enclosing_func_name and isinstance(test_expr, ast.Name):
                if symbol_table.is_always_false_param(doc.path, enclosing_func_name, test_expr.id):
                    return True
            return False

        for stmt in stmts:
            # Skip dead code branches (`if False: ...`, disabled YAML flags, always-False default params)
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test) or _is_disabled_guard_expr(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=best_flag_test_tainted,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                        enclosing_func_name=enclosing_func_name,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=best_flag_test_tainted,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                        enclosing_func_name=enclosing_func_name,
                    )
                    continue

            # Recurse into function / class definitions with isolated copies of outer scope
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_test = dict(test_tainted)
                fn_train = set(train_tainted)
                fn_val = set(val_tainted)
                for arg in stmt.args.args:
                    aname = arg.arg
                    # Inter-procedural call-site parameter provenance takes precedence over lexical guessing!
                    prov = symbol_table.get_param_role(doc.path, stmt.name, aname) if symbol_table is not None else None
                    if prov == "PROVEN_VAL" or aname.lower() in yaml_val_keys:
                        fn_val.add(aname)
                        fn_test.pop(aname, None)
                    elif prov == "PROVEN_TEST":
                        fn_test[aname] = f"interproc_callsite:{aname}"
                        fn_val.discard(aname)
                    elif _TEST_VAR_RE.search(aname):
                        fn_test[aname] = f"arg:{aname}"
                    elif _TRAIN_VAR_RE.search(aname):
                        fn_train.add(aname)
                    elif _VAL_ALIAS_TARGET_RE.match(aname) or _VAL_VAR_RE.search(aname):
                        fn_val.add(aname)
                # Detect Optuna objective(trial) leaking X_test (require genuine HPO context!)
                has_trial_arg = any(a.arg == "trial" for a in stmt.args.args)
                has_hpo_ctx = bool(
                    re.search(r"\b(?:optuna|hyperopt|skopt|fmin|create_study|study\.optimize|trial\.suggest_)\b", doc.source)
                )
                is_optuna_obj = (has_trial_arg and (has_hpo_ctx or "suggest_" in ast.dump(stmt))) or (
                    "objective" in stmt.name.lower() and (has_trial_arg or has_hpo_ctx)
                )
                if is_optuna_obj:
                    _scalar_size_re = re.compile(
                        r"^(?:len|n|num|cnt|count|size|shape|dim|idx|index|indices|ratio|frac|split|batch)_?test"
                        r"|^test_?(?:len|length|size|count|cnt|num|ratio|frac|dim|shape|idx|indices|ids|start|end)$",
                        re.IGNORECASE,
                    )
                    fn_names = _collect_names(stmt)
                    test_hits = sorted(
                        n for n in fn_names
                        if _TEST_VAR_RE.search(n) and not _scalar_size_re.search(n) and n not in fn_val
                    )
                    if test_hits:
                        _emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test set evaluated inside hyperparameter optimization objective",
                            f"Hyperparameter objective `{stmt.name}()` references test-set variable(s) "
                            f"{', '.join(test_hits)}, leaking test labels into tuning.",
                            stmt.lineno,
                            {"function": stmt.name, "test_vars": test_hits},
                        )

                _analyze_block(
                    stmt.body,
                    preprocessors=dict(preprocessors),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    pre_split_vars=dict(pre_split_vars),
                    pre_split_meta=dict(pre_split_meta),
                    test_tainted=fn_test,
                    val_tainted=fn_val,
                    train_tainted=fn_train,
                    best_flag_test_tainted={},
                    permuted_vars=dict(permuted_vars),
                    permuted_subsets=dict(permuted_subsets),
                    split_seen_line=None,
                    in_loop=False,
                    loop_depth=0,
                    enclosing_test_cmp_vars=(),
                    enclosing_func_name=stmt.name,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                _analyze_block(
                    stmt.body,
                    preprocessors=dict(preprocessors),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    pre_split_vars=dict(pre_split_vars),
                    pre_split_meta=dict(pre_split_meta),
                    test_tainted=dict(test_tainted),
                    val_tainted=set(val_tainted),
                    train_tainted=set(train_tainted),
                    best_flag_test_tainted={},
                    permuted_vars=dict(permuted_vars),
                    permuted_subsets=dict(permuted_subsets),
                    split_seen_line=None,
                    in_loop=False,
                    loop_depth=0,
                    enclosing_test_cmp_vars=(),
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            def _expr_has_val(expr: ast.AST) -> bool:
                for sub in ast.walk(expr):
                    if isinstance(sub, ast.Name):
                        if sub.id in test_tainted:
                            continue
                        if sub.id in val_tainted or _VAL_VAR_RE.search(sub.id):
                            return True
                    elif isinstance(sub, ast.Attribute):
                        skey = _get_self_attr_key(sub)
                        if skey and skey in test_tainted:
                            continue
                        if (skey and skey in val_tainted) or _VAL_VAR_RE.search(sub.attr):
                            return True
                return False

            def _expr_is_test_tainted(expr: ast.AST) -> list[str]:
                hits: list[str] = []
                stack: list[ast.AST] = [expr]
                while stack:
                    sub = stack.pop()
                    # `len(x)` returns a pure integer scalar count, NEVER test sample data
                    if isinstance(sub, ast.Call) and _get_call_name(sub) == "len":
                        continue
                    if isinstance(sub, ast.Name):
                        n = sub.id
                        if _SCALAR_SIZE_TEST_RE.match(n) or _SPLIT_FACTORY_FN_RE.search(n):
                            continue
                        if n in test_tainted:
                            hits.append(n)
                        elif _TEST_VAR_RE.search(n) and n not in train_tainted and n not in val_tainted:
                            hits.append(n)
                    elif isinstance(sub, ast.Attribute):
                        skey = _get_self_attr_key(sub)
                        if skey:
                            if _SCALAR_SIZE_TEST_RE.match(sub.attr) or _SPLIT_FACTORY_FN_RE.search(sub.attr):
                                pass
                            elif skey in test_tainted:
                                hits.append(skey)
                            elif (
                                _TEST_VAR_RE.search(sub.attr)
                                and skey not in train_tainted
                                and skey not in val_tainted
                                and sub.attr not in train_tainted
                                and sub.attr not in val_tainted
                            ):
                                hits.append(skey)
                    stack.extend(ast.iter_child_nodes(sub))
                return sorted(set(hits))

            def _extract_test_tainted_comparison(expr: ast.AST) -> list[str]:
                """Return test-tainted metric vars compared via `<, <=, >, >=`.

                Guards against val-gated `and` expressions while still catching:
                  1. Disjunctive `val_cond or test_cond` (an `or` branch with test comparison fires
                     checkpoint saving even when `val_cond` is False).
                  2. Direct comparison of an explicit test metric against a misnamed threshold tracker
                     such as `test_loss < min_val_loss` or `test_auc > best_val_auc`.
                """
                # Disjunctive `A or B`: check each `or`-branch independently
                if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.Or):
                    or_hits: list[str] = []
                    for br in expr.values:
                        or_hits.extend(_extract_test_tainted_comparison(br))
                    return sorted(set(or_hits))

                def _single_cmp_hits(sub: ast.Compare) -> list[str]:
                    if not any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
                        return []
                    local_hits: list[str] = []
                    for leaf in ast.walk(sub):
                        if _is_size_or_shape_context(leaf, parent_map, sub):
                            continue
                        if isinstance(leaf, ast.Name):
                            n = leaf.id
                            if _SCALAR_SIZE_TEST_RE.match(n) or _SPLIT_FACTORY_FN_RE.search(n):
                                continue
                            if n in test_tainted:
                                local_hits.append(n)
                            elif _TEST_VAR_RE.search(n) and n not in train_tainted and n not in val_tainted:
                                local_hits.append(n)
                        elif isinstance(leaf, ast.Attribute):
                            skey = _get_self_attr_key(leaf)
                            if skey:
                                if _SCALAR_SIZE_TEST_RE.match(leaf.attr) or _SPLIT_FACTORY_FN_RE.search(leaf.attr):
                                    continue
                                if skey in test_tainted:
                                    local_hits.append(skey)
                                elif (
                                    _TEST_VAR_RE.search(leaf.attr)
                                    and skey not in train_tainted
                                    and skey not in val_tainted
                                    and leaf.attr not in train_tainted
                                    and leaf.attr not in val_tainted
                                ):
                                    local_hits.append(skey)
                    return local_hits

                if _expr_has_val(expr):
                    # Special case: direct single comparison like `test_loss < min_val_loss` where the
                    # ONLY val-like identifier is a `min_*/max_*/best_*` threshold tracker!
                    if isinstance(expr, ast.Compare):
                        cmp_names = _collect_names(expr)
                        val_like = [
                            n for n in cmp_names
                            if n not in test_tainted and (n in val_tainted or _VAL_VAR_RE.search(n))
                        ]
                        if val_like and all(
                            re.match(r"^(?:min|max|best)_", n, re.I) for n in val_like
                        ):
                            return sorted(set(_single_cmp_hits(expr)))
                    return []

                hits: list[str] = []
                for sub in ast.walk(expr):
                    if isinstance(sub, ast.Compare):
                        hits.extend(_single_cmp_hits(sub))
                return sorted(set(hits))

            def _resolve_preprocessor(call_node: ast.Call) -> str:
                if not isinstance(call_node.func, ast.Attribute):
                    return ""
                recv = call_node.func.value
                if isinstance(recv, ast.Call):
                    inner = _get_call_name(recv)
                    if inner in _STATEFUL_PREPROCESSORS:
                        return inner
                elif isinstance(recv, ast.Name):
                    return preprocessors.get(recv.id, "")
                else:
                    skey = _get_self_attr_key(recv)
                    if skey:
                        return preprocessors.get(skey, "")
                return ""

            # --- Handle Assignments & Annotated Assignments ---
            assign_targets: list[str] = []
            assign_target_keys: list[str] = []
            assign_value: ast.expr | None = None
            raw_targets: list[ast.expr] = []

            if isinstance(stmt, ast.Assign):
                raw_targets = list(stmt.targets)
                assign_targets = _extract_assign_targets(raw_targets)
                assign_target_keys = _extract_assign_target_keys(raw_targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raw_targets = [stmt.target]
                assign_targets = _extract_assign_targets(raw_targets)
                assign_target_keys = _extract_assign_target_keys(raw_targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AugAssign):
                aug_key = (
                    stmt.target.id
                    if isinstance(stmt.target, ast.Name)
                    else _get_self_attr_key(stmt.target)
                )
                if aug_key and not _TRAIN_VAR_RE.search(aug_key):
                    aug_test = _expr_is_test_tainted(stmt.value)
                    if aug_test and not _expr_has_val(stmt.value):
                        test_tainted[aug_key] = f"derived_from:{aug_test[0]}"
                        val_tainted.discard(aug_key)

            if assign_value is not None:
                # 1. Check direct validation-to-test aliasing (`val_files = test_files`, `X_val = X_test`, `val_loader = test_loader`)
                if (
                    len(raw_targets) == 1
                    and isinstance(raw_targets[0], ast.Name)
                    and not is_boolean_or_filter_expr(assign_value)
                ):
                    tgt_name = raw_targets[0].id
                    src_names = _collect_names(assign_value)
                    # Exclude CamelCase class constructors (`valid_dataset = TestDataset(valid_queries)`)
                    call_ctor_name = (
                        assign_value.func.id
                        if isinstance(assign_value, ast.Call) and isinstance(assign_value.func, ast.Name) and _is_camel_class_name(assign_value.func.id)
                        else ""
                    )
                    if _VAL_ALIAS_TARGET_RE.match(tgt_name) and not (
                        tgt_name.lower() == "valid" and not isinstance(assign_value, (ast.Name, ast.Subscript))
                    ):
                        direct_test_src = [
                            n
                            for n in src_names
                            if n != call_ctor_name
                            and (n in test_tainted or (not _is_camel_class_name(n) and _TEST_ALIAS_SOURCE_RE.match(n)))
                            and n not in val_tainted
                            and n.lower() not in yaml_val_keys
                        ]
                        if direct_test_src and not any(_TRAIN_VAR_RE.search(n) for n in src_names):
                            test_tainted[tgt_name] = f"alias_of:{direct_test_src[0]}"
                            val_tainted.discard(tgt_name)
                            _emit(
                                "CORE-TAINT-003",
                                "CRITICAL",
                                "P0",
                                "Validation split aliased directly to test split",
                                f"Validation variable `{tgt_name}` is assigned directly from test variable "
                                f"`{direct_test_src[0]}` at {doc.format_location(lineno)}, collapsing test and validation.",
                                lineno,
                                {
                                    "target": tgt_name,
                                    "source": direct_test_src[0],
                                    "pattern": "val_equals_test_alias",
                                },
                            )
                elif len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)) and isinstance(assign_value, (ast.Tuple, ast.List)):
                    for t_elt, v_elt in zip(raw_targets[0].elts, assign_value.elts):
                        if isinstance(t_elt, ast.Name) and _VAL_ALIAS_TARGET_RE.match(t_elt.id):
                            v_names = _collect_names(v_elt)
                            direct_test_src = [
                                n for n in v_names if n in test_tainted or _TEST_ALIAS_SOURCE_RE.match(n)
                            ]
                            if direct_test_src:
                                test_tainted[t_elt.id] = f"alias_of:{direct_test_src[0]}"
                                val_tainted.discard(t_elt.id)
                                _emit(
                                    "CORE-TAINT-003",
                                    "CRITICAL",
                                    "P0",
                                    "Validation split aliased directly to test split",
                                    f"Validation variable `{t_elt.id}` is unpacked directly from test variable "
                                    f"`{direct_test_src[0]}` at {doc.format_location(lineno)}.",
                                    lineno,
                                    {
                                        "target": t_elt.id,
                                        "source": direct_test_src[0],
                                        "pattern": "val_equals_test_alias",
                                    },
                                )

                # 2. Track train_test_split / random_split tuple unpacking to taint exact TEST outputs
                if isinstance(assign_value, ast.Call):
                    cname = _get_call_name(assign_value)
                    if cname == "train_test_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        elts = raw_targets[0].elts
                        for idx_e, elt in enumerate(elts):
                            if isinstance(elt, ast.Name):
                                if idx_e % 2 == 0:
                                    train_tainted.add(elt.id)
                                    test_tainted.pop(elt.id, None)
                                else:
                                    # Check if variable looks explicitly like val (e.g. second split of train->train/val)
                                    if _VAL_ALIAS_TARGET_RE.match(elt.id) or _VAL_VAR_RE.search(elt.id):
                                        val_tainted.add(elt.id)
                                        test_tainted.pop(elt.id, None)
                                    else:
                                        test_tainted[elt.id] = f"train_test_split@line{lineno}"
                    elif cname == "random_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                        elts = raw_targets[0].elts
                        if len(elts) == 2 and isinstance(elts[0], ast.Name) and isinstance(elts[1], ast.Name):
                            train_tainted.add(elts[0].id)
                            if _VAL_ALIAS_TARGET_RE.match(elts[1].id):
                                val_tainted.add(elts[1].id)
                            else:
                                test_tainted[elts[1].id] = f"random_split@line{lineno}"
                        elif len(elts) >= 3:
                            if isinstance(elts[0], ast.Name):
                                train_tainted.add(elts[0].id)
                            if isinstance(elts[1], ast.Name):
                                val_tainted.add(elts[1].id)
                            if isinstance(elts[-1], ast.Name):
                                test_tainted[elts[-1].id] = f"random_split@line{lineno}"
                    elif symbol_table is not None:
                        # Inter-procedural cross-file summary propagation!
                        fsum = symbol_table.lookup_summary(doc.path, assign_value)
                        if fsum is not None:
                            if (
                                fsum.returns_presplit_scaled
                                and split_seen_line is None
                                and not in_loop
                                and not _is_inside_pipeline(parent_map, assign_value)
                                and not _call_site_is_train_or_disabled(assign_value, train_tainted)
                            ):
                                for tkey in assign_target_keys:
                                    pre_split_vars[tkey] = (
                                        f"{fsum.name}() ({fsum.returns_presplit_scaled})",
                                        lineno,
                                    )
                            if (
                                fsum.returns_split_tuple
                                and len(raw_targets) == 1
                                and isinstance(raw_targets[0], (ast.Tuple, ast.List))
                            ):
                                elts = raw_targets[0].elts
                                for idx_e, elt in enumerate(elts):
                                    if isinstance(elt, ast.Name):
                                        if idx_e % 2 == 0:
                                            train_tainted.add(elt.id)
                                            test_tainted.pop(elt.id, None)
                                        elif _VAL_ALIAS_TARGET_RE.match(elt.id) or _VAL_VAR_RE.search(elt.id):
                                            val_tainted.add(elt.id)
                                            test_tainted.pop(elt.id, None)
                                        else:
                                            # Structurally held-out split even if named `data_b`!
                                            test_tainted[elt.id] = f"interproc_split:{fsum.name}@line{lineno}"

                    # 3. Track preprocessor instantiation (both bare vars and self.<attr>)
                    if cname in _STATEFUL_PREPROCESSORS and not _is_inside_pipeline(parent_map, assign_value):
                        for tkey in assign_target_keys:
                            preprocessors[tkey] = cname

                    # 3b. Cross-Class / Dataset.__init__ & Helper Function pre-split scaling tracking
                    if (
                        isinstance(assign_value.func, ast.Name)
                        and cname in fitting_callables
                        and split_seen_line is None
                        and not in_loop
                        and not _is_inside_pipeline(parent_map, assign_value)
                        and not _call_site_is_train_or_disabled(assign_value, train_tainted)
                    ):
                        fc = fitting_callables[cname]
                        label = (
                            f"{fc.name}.__init__ ({fc.transformer})"
                            if fc.kind == "class"
                            else f"{fc.name}() ({fc.transformer})"
                        )
                        meta = {
                            "callable": fc.name,
                            "callable_kind": fc.kind,
                            "callable_fit_line": fc.fit_line,
                            "inner_transformer": fc.transformer,
                        }
                        for tkey in assign_target_keys:
                            pre_split_vars[tkey] = (label, lineno)
                            pre_split_meta[tkey] = meta

                    # 4. Track permuted index arrays for CORE-TAINT-004
                    if _is_permutation_call(assign_value):
                        for tname in assign_targets:
                            permuted_vars[tname] = lineno

                    # 5. Track pre-split fit_transform / fit_resample / transform-after-presplit-fit
                    if cname in ("fit_transform", "fit_resample", "fit", "transform") and not _is_inside_pipeline(parent_map, assign_value):
                        t_cls = _resolve_preprocessor(assign_value)
                        recv_name = ""
                        if isinstance(assign_value.func, ast.Attribute):
                            if isinstance(assign_value.func.value, ast.Name):
                                recv_name = assign_value.func.value.id
                            else:
                                recv_name = _get_self_attr_key(assign_value.func.value)
                        arg0 = assign_value.args[0] if assign_value.args else None
                        arg0_names = _collect_names(arg0) if arg0 is not None else set()
                        arg0_test = _expr_is_test_tainted(arg0) if arg0 is not None else []
                        arg0_is_train = any(
                            n in train_tainted or _TRAIN_VAR_RE.search(n) for n in arg0_names
                        )

                        if t_cls and cname in ("fit_transform", "fit_resample", "fit"):
                            if arg0_test and not arg0_is_train:
                                _emit(
                                    "CORE-TAINT-002",
                                    "CRITICAL",
                                    "P0",
                                    "Stateful preprocessor fitted directly on test data",
                                    f"`{t_cls}.{cname}()` is called directly on test-tainted variable(s) "
                                    f"{', '.join(arg0_test)}, leaking test distribution parameters.",
                                    lineno,
                                    {
                                        "transformer": t_cls,
                                        "method": cname,
                                        "test_vars": arg0_test,
                                    },
                                )
                            elif split_seen_line is None and not arg0_is_train and not in_loop:
                                for tkey in assign_target_keys:
                                    pre_split_vars[tkey] = (t_cls, lineno)
                                if cname == "fit" and recv_name:
                                    fitted_pre_split_objs[recv_name] = (t_cls, ",".join(sorted(arg0_names)), lineno)
                            elif cname == "fit_transform" and arg0_is_train:
                                # Track in case train_scaled is subsequently split by CV
                                for tkey in assign_target_keys:
                                    pre_split_vars[tkey] = (t_cls, lineno)
                        elif cname == "transform" and recv_name in fitted_pre_split_objs:
                            f_cls, f_arg, f_line = fitted_pre_split_objs[recv_name]
                            if arg0_is_train or arg0_test:
                                # Fitted before split on full X, now transforming X_train / X_test!
                                _emit(
                                    "CORE-TAINT-001",
                                    "CRITICAL",
                                    "P0",
                                    "Pre-split preprocessor fit on full dataset before train/test split",
                                    f"`{f_cls}.fit({f_arg})` at {doc.format_location(f_line)} was fitted on full data "
                                    f"before splitting and applied via `.transform()` at {doc.format_location(lineno)}.",
                                    lineno,
                                    {
                                        "transformer": f_cls,
                                        "fit_line": f_line,
                                        "fit_arg": f_arg,
                                    },
                                )
                            else:
                                for tkey in assign_target_keys:
                                    pre_split_vars[tkey] = (f_cls, f_line)

                    # 6. DataFrame full-dataset fillna(df.mean() / df.median()) before split
                    if cname == "fillna" and split_seen_line is None and not in_loop:
                        call_attrs = _collect_names_and_attrs(assign_value)
                        if call_attrs & {"mean", "median", "mode"}:
                            recv_names = (
                                _collect_names(assign_value.func.value)
                                if isinstance(assign_value.func, ast.Attribute)
                                else set()
                            )
                            if not any(n in train_tainted or _TRAIN_VAR_RE.search(n) for n in recv_names):
                                for tkey in assign_target_keys:
                                    pre_split_vars[tkey] = ("DataFrame.fillna(mean/median)", lineno)

                # 6b. Propagate pre-split dataset/array taint before any split (e.g. `n = len(full_dataset)`, `idx = np.arange(len(full_dataset))`)
                if split_seen_line is None and not in_loop and pre_split_vars:
                    is_actual_split_rhs = isinstance(assign_value, ast.Call) and _is_actual_split_call(
                        assign_value, splitter_vars
                    )
                    if not is_actual_split_rhs:
                        rhs_keys = _collect_names_and_self_attrs(assign_value)
                        rhs_has_train = any(
                            k in train_tainted or _TRAIN_VAR_RE.search(k) for k in rhs_keys
                        )
                        if not rhs_has_train:
                            pre_hits = [k for k in sorted(rhs_keys) if k in pre_split_vars]
                            if pre_hits:
                                src_k = pre_hits[0]
                                for tkey in assign_target_keys:
                                    if (
                                        tkey not in pre_split_vars
                                        and not _TRAIN_VAR_RE.search(tkey)
                                        and not _TEST_VAR_RE.search(tkey)
                                    ):
                                        pre_split_vars[tkey] = pre_split_vars[src_k]
                                        if src_k in pre_split_meta:
                                            pre_split_meta[tkey] = pre_split_meta[src_k]

                # 7. Track slices of permuted arrays (`test_idx = perm[:n_test]`) for CORE-TAINT-004
                if isinstance(assign_value, ast.Subscript) and isinstance(assign_value.value, ast.Name):
                    base_name = assign_value.value.id
                    if base_name in permuted_vars:
                        for tname in assign_targets:
                            permuted_subsets[tname] = (base_name, lineno)

                # 7b. Authoritative split-literal taint from eval helpers (`self.evaluate(epoch, split='test')`)
                eval_split_info = _eval_split_in_assign_rhs(assign_value)
                if eval_split_info is not None:
                    sp_kind, sp_fn = eval_split_info
                    if sp_kind == "test":
                        for tkey in assign_target_keys:
                            if not _TRAIN_VAR_RE.search(tkey):
                                test_tainted[tkey] = f"eval_split_test:{sp_fn}@line{lineno}"
                                val_tainted.discard(tkey)
                                train_tainted.discard(tkey)
                                best_flag_test_tainted.pop(tkey, None)
                    elif sp_kind == "val":
                        for tkey in assign_target_keys:
                            val_tainted.add(tkey)
                            test_tainted.pop(tkey, None)
                            train_tainted.discard(tkey)
                            best_flag_test_tainted.pop(tkey, None)
                    elif sp_kind == "train":
                        for tkey in assign_target_keys:
                            train_tainted.add(tkey)
                            test_tainted.pop(tkey, None)
                            val_tainted.discard(tkey)
                            best_flag_test_tainted.pop(tkey, None)

                # 7c. Track two-step boolean indirection (`is_best = action_acc > self.best_acc`),
                # strictly guarded so NO val_* comparison ever taints `is_best`.
                is_best_flag_assigned = False
                if eval_split_info is None:
                    cmp_test_hits = _extract_test_tainted_comparison(assign_value)
                    flag_refs = (
                        _collect_non_negated_flag_refs(assign_value, set(best_flag_test_tainted))
                        if not _expr_has_val(assign_value)
                        else []
                    )
                    if cmp_test_hits:
                        for tkey in assign_target_keys:
                            best_flag_test_tainted[tkey] = (cmp_test_hits, lineno)
                        is_best_flag_assigned = True
                    elif flag_refs:
                        src_vars = sorted({v for f in flag_refs for v in best_flag_test_tainted[f][0]})
                        for tkey in assign_target_keys:
                            best_flag_test_tainted[tkey] = (src_vars, lineno)
                        is_best_flag_assigned = True
                    elif enclosing_test_cmp_vars and _is_constant_true(assign_value):
                        for tkey in assign_target_keys:
                            best_flag_test_tainted[tkey] = (list(enclosing_test_cmp_vars), lineno)
                        is_best_flag_assigned = True
                    else:
                        for tkey in assign_target_keys:
                            best_flag_test_tainted.pop(tkey, None)

                # 8. Propagate TEST taint through downstream expressions (`preds = model(X_test)`, `loss = crit(preds, y_test)`, `test_loader = DataLoader(test_ds)`)
                if eval_split_info is None and not is_best_flag_assigned:
                    rhs_test_hits = _expr_is_test_tainted(assign_value)
                    rhs_names = _collect_names_and_self_attrs(assign_value)
                    rhs_uses_train = any(n in train_tainted or _TRAIN_VAR_RE.search(n) for n in rhs_names)
                    rhs_uses_val = _expr_has_val(assign_value)
                    is_split_call = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _SPLIT_FUNCS
                    if rhs_test_hits and not is_split_call and not rhs_uses_train and not rhs_uses_val:
                        is_multi_unpack = len(assign_target_keys) >= 2
                        for tkey in assign_target_keys:
                            if _TRAIN_VAR_RE.search(tkey):
                                continue
                            if is_multi_unpack and (_VAL_VAR_RE.search(tkey) or _VAL_ALIAS_TARGET_RE.match(tkey)):
                                val_tainted.add(tkey)
                                test_tainted.pop(tkey, None)
                                continue
                            if not _TRAIN_VAR_RE.search(tkey):
                                test_tainted[tkey] = f"derived_from:{rhs_test_hits[0]}"
                                val_tainted.discard(tkey)
                    elif rhs_uses_val and not rhs_test_hits:
                        for tkey in assign_target_keys:
                            if _TEST_VAR_RE.search(tkey):
                                continue
                            test_tainted.pop(tkey, None)
                            val_tainted.add(tkey)
                    elif rhs_uses_train and not rhs_test_hits:
                        for tkey in assign_target_keys:
                            test_tainted.pop(tkey, None)
                            train_tainted.add(tkey)

            # --- Inspect all Call nodes in this statement (excluding nested bodies of compound stmts) ---
            stmt_calls = _direct_calls_in_stmt(stmt)
            for call in stmt_calls:
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)

                # In-place shuffle marks variable as permuted for CORE-TAINT-004
                if cname == "shuffle" and call.args and isinstance(call.args[0], ast.Name):
                    permuted_vars[call.args[0].id] = cline

                # Standalone preprocessor `.fit(X)` / `.fit(X_test)` statement (not assigned)
                if cname in ("fit", "fit_transform", "fit_resample") and not _is_inside_pipeline(parent_map, call):
                    t_cls = _resolve_preprocessor(call)
                    recv_name = ""
                    if isinstance(call.func, ast.Attribute):
                        if isinstance(call.func.value, ast.Name):
                            recv_name = call.func.value.id
                        else:
                            recv_name = _get_self_attr_key(call.func.value)
                    if t_cls and call.args:
                        arg0 = call.args[0]
                        arg0_names = _collect_names(arg0)
                        arg0_test = _expr_is_test_tainted(arg0)
                        arg0_is_train = any(
                            n in train_tainted or _TRAIN_VAR_RE.search(n) for n in arg0_names
                        )
                        if arg0_test and not arg0_is_train:
                            _emit(
                                "CORE-TAINT-002",
                                "CRITICAL",
                                "P0",
                                "Stateful preprocessor fitted directly on test data",
                                f"`{t_cls}.{cname}()` is called directly on test-tainted variable(s) "
                                f"{', '.join(arg0_test)}, leaking test distribution parameters.",
                                cline,
                                {"transformer": t_cls, "method": cname, "test_vars": arg0_test},
                            )
                        elif cname == "fit" and split_seen_line is None and not arg0_is_train and not in_loop and recv_name:
                            fitted_pre_split_objs[recv_name] = (t_cls, ",".join(sorted(arg0_names)), cline)

                # CORE-TAINT-004: np.delete(permuted_indices, test_indices) positional-deletion bug!
                if cname == "delete" and len(call.args) >= 2:
                    full_fn = _get_full_attr_name(call.func).lower()
                    if full_fn.endswith("delete") and ("np." in full_fn or "numpy." in full_fn or full_fn == "delete"):
                        arr_arg, obj_arg = call.args[0], call.args[1]
                        if not _is_positional_index_expr(obj_arg):
                            arr_name = arr_arg.id if isinstance(arr_arg, ast.Name) else ""
                            is_arr_perm = arr_name in permuted_vars
                            obj_bug = False
                            obj_desc = ""
                            if is_arr_perm:
                                if isinstance(obj_arg, ast.Name) and obj_arg.id in permuted_subsets:
                                    obj_bug = True
                                    obj_desc = obj_arg.id
                                elif (
                                    isinstance(obj_arg, ast.Subscript)
                                    and isinstance(obj_arg.value, ast.Name)
                                    and obj_arg.value.id == arr_name
                                ):
                                    obj_bug = True
                                    obj_desc = ast.unparse(obj_arg) if hasattr(ast, "unparse") else f"{arr_name}[...]"
                                elif isinstance(obj_arg, ast.Name) and _PERMUTED_IDX_VAR_RE.search(obj_arg.id):
                                    obj_bug = True
                                    obj_desc = obj_arg.id
                            if obj_bug:
                                _emit(
                                    "CORE-TAINT-004",
                                    "CRITICAL",
                                    "P0",
                                    "Positional np.delete() on permuted split indices causes train/test overlap",
                                    f"`np.delete({arr_name}, {obj_desc})` deletes elements by POSITION rather than "
                                    f"by VALUE from shuffled index array `{arr_name}` (created at "
                                    f"{doc.format_location(permuted_vars[arr_name])}), leaving most test indices inside "
                                    "the training split! Use `np.setdiff1d()` or slice positional deletion instead.",
                                    cline,
                                    {
                                        "permuted_array": arr_name,
                                        "permuted_line": permuted_vars[arr_name],
                                        "deleted_arg": obj_desc,
                                    },
                                )

                # CORE-TAINT-001: Split boundary check for pre-split transformed variables
                is_actual_split = _is_actual_split_call(call, splitter_vars)
                if not is_actual_split and symbol_table is not None:
                    _fsum_sp = symbol_table.lookup_summary(doc.path, call)
                    if _fsum_sp is not None and _fsum_sp.returns_split_tuple:
                        is_actual_split = True
                if is_actual_split:
                    if split_seen_line is None:
                        split_seen_line = cline
                    used_keys: set[str] = set()
                    for a in call.args:
                        used_keys |= _collect_names_and_self_attrs(a)
                    for kw in call.keywords:
                        used_keys |= _collect_names_and_self_attrs(kw.value)
                    leaked = [
                        (v, pre_split_vars[v])
                        for v in sorted(used_keys)
                        if v in pre_split_vars
                    ]
                    if leaked:
                        vname, (tname, tline) = leaked[0]
                        ev: dict[str, Any] = {
                            "transformer": tname,
                            "variable": vname,
                            "transform_line": tline,
                            "split_func": cname,
                            "split_line": cline,
                        }
                        if vname in pre_split_meta:
                            ev.update(pre_split_meta[vname])
                        _emit(
                            "CORE-TAINT-001",
                            "CRITICAL",
                            "P0",
                            "Pre-split preprocessing/resampling leakage before split boundary",
                            f"`{tname}` was fitted/applied to `{vname}` at {doc.format_location(tline)} "
                            f"BEFORE `{cname}()` at {doc.format_location(cline)}, leaking held-out statistics into training.",
                            cline,
                            ev,
                        )

                # CORE-TAINT-003 (a): Test set passed to eval_set / validation_data / valid_sets / val_loader
                for kw in call.keywords:
                    if kw.arg in (
                        "eval_set",
                        "validation_data",
                        "valid_sets",
                        "eval_data",
                        "val_dataloaders",
                        "val_loader",
                        "valid_loader",
                        "eval_dataset",
                    ):
                        # Skip one-shot post-training evaluation methods (e.g. `trainer.evaluate(eval_dataset=test_set)`)
                        if kw.arg in ("eval_dataset", "eval_data") and cname.lower() in _POST_TRAIN_EVAL_FUNCS:
                            continue
                        test_hits = _expr_is_test_tainted(kw.value)
                        if test_hits:
                            _emit(
                                "CORE-TAINT-003",
                                "CRITICAL",
                                "P0",
                                "Test set passed into early stopping / validation monitoring",
                                f"Keyword `{kw.arg}` in `{cname}()` receives test-tainted variable(s) "
                                f"{', '.join(test_hits)}, causing test-set model selection leakage.",
                                cline,
                                {
                                    "func": cname,
                                    "keyword": kw.arg,
                                    "test_vars": test_hits,
                                },
                            )

                # CORE-TAINT-003 (b): GridSearchCV / RandomizedSearchCV / tuner fitted on test data
                if cname == "fit" and isinstance(call.func, ast.Attribute):
                    recv = _get_full_attr_name(call.func.value).lower()
                    if any(k in recv for k in ("grid", "random", "search", "tuner", "bayes", "optuna")):
                        test_hits = []
                        for a in call.args:
                            test_hits.extend(_expr_is_test_tainted(a))
                        test_hits = sorted(set(test_hits))
                        if test_hits:
                            _emit(
                                "CORE-TAINT-003",
                                "CRITICAL",
                                "P0",
                                "Hyperparameter search fitted directly on test data",
                                f"`{recv}.fit()` receives test-tainted variable(s) {', '.join(test_hits)}.",
                                cline,
                                {"receiver": recv, "test_vars": test_hits},
                            )

                # CORE-TAINT-003 (c): EarlyStopping(monitor_val) / early_stopping(test_loss, model)
                if "early_stop" in cname.lower() or (
                    isinstance(call.func, ast.Name) and "early_stop" in call.func.id.lower()
                ):
                    es_test_hits: list[str] = []
                    for a in call.args:
                        es_test_hits.extend(_expr_is_test_tainted(a))
                    for kw in call.keywords:
                        es_test_hits.extend(_expr_is_test_tainted(kw.value))
                    es_test_hits = sorted(set(es_test_hits))
                    if es_test_hits:
                        _emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test metric drives early stopping routine",
                            f"`{cname}()` receives test-tainted variable(s) {', '.join(es_test_hits)}.",
                            cline,
                            {"func": cname, "test_vars": es_test_hits},
                        )

                # CORE-TAINT-003 (e): Checkpoint sink receiving test-tainted `is_best` flag or inline test comparison
                if _is_checkpoint_sink_call(call):
                    sink_flag_hits: list[str] = []
                    sink_test_sources: list[str] = []
                    flag_key_set = set(best_flag_test_tainted)
                    for kw in call.keywords:
                        if _expr_has_val(kw.value):
                            continue
                        frefs = _collect_non_negated_flag_refs(kw.value, flag_key_set)
                        if frefs:
                            sink_flag_hits.extend(frefs)
                            for f in frefs:
                                sink_test_sources.extend(best_flag_test_tainted[f][0])
                        elif (kw.arg or "").lower() in _BEST_FLAG_KW_NAMES:
                            inline_cmp = _extract_test_tainted_comparison(kw.value)
                            if inline_cmp:
                                sink_flag_hits.append(kw.arg or "is_best")
                                sink_test_sources.extend(inline_cmp)
                    for arg in call.args:
                        if _expr_has_val(arg):
                            continue
                        frefs = _collect_non_negated_flag_refs(arg, flag_key_set)
                        if frefs:
                            sink_flag_hits.extend(frefs)
                            for f in frefs:
                                sink_test_sources.extend(best_flag_test_tainted[f][0])
                        else:
                            inline_cmp = _extract_test_tainted_comparison(arg)
                            if inline_cmp:
                                sink_test_sources.extend(inline_cmp)
                    sink_flag_hits = sorted(set(sink_flag_hits))
                    sink_test_sources = sorted(set(sink_test_sources))
                    if sink_test_sources:
                        _emit(
                            "CORE-TAINT-003",
                            "CRITICAL",
                            "P0",
                            "Test-set metric gates model checkpointing / best-model selection",
                            f"Checkpoint sink `{cname}()` at {doc.format_location(cline)} receives test-derived "
                            f"best-selection flag(s) {', '.join(sink_flag_hits or sink_test_sources)} "
                            f"(from {', '.join(sink_test_sources)}), causing test-set model selection leakage.",
                            cline,
                            {
                                "func": cname,
                                "flag_vars": sink_flag_hits,
                                "test_vars": sink_test_sources,
                                "pattern": "test_tainted_best_flag_checkpoint",
                            },
                        )

            # --- Handle Compound Statements ---
            if isinstance(stmt, (ast.For, ast.While)):
                # CORE-TAINT-005: Fixed-seed bootstrap/resampling loop check
                if isinstance(stmt, ast.For):
                    _check_fixed_seed_loop(stmt, _emit, doc)
                    # Propagate TEST / VAL / TRAIN taint from iterable (`for x, y in test_loader:`) to loop targets
                    iter_test_hits = _expr_is_test_tainted(stmt.iter)
                    iter_names = _collect_names_and_self_attrs(stmt.iter)
                    for_targets = _extract_assign_targets([stmt.target])
                    if iter_test_hits:
                        for tname in for_targets:
                            test_tainted[tname] = f"iter_of:{iter_test_hits[0]}"
                            val_tainted.discard(tname)
                    elif _expr_has_val(stmt.iter):
                        for tname in for_targets:
                            val_tainted.add(tname)
                            test_tainted.pop(tname, None)
                    elif any(n in train_tainted or _TRAIN_VAR_RE.search(n) for n in iter_names):
                        for tname in for_targets:
                            train_tainted.add(tname)
                            test_tainted.pop(tname, None)

                # Recurse into loop body (propagating taint cleanly inside the loop!)
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    pre_split_vars=pre_split_vars,
                    pre_split_meta=pre_split_meta,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    best_flag_test_tainted=best_flag_test_tainted,
                    permuted_vars=permuted_vars,
                    permuted_subsets=permuted_subsets,
                    split_seen_line=split_seen_line,
                    in_loop=True,
                    loop_depth=loop_depth + 1,
                    enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                )
            elif isinstance(stmt, ast.If):
                cond_has_val = _expr_has_val(stmt.test)
                cond_cmp_test_hits = _extract_test_tainted_comparison(stmt.test)

                # CORE-TAINT-003 (d): Inside a loop, test-tainted metric gating torch.save / best_model update
                if in_loop and (not cond_has_val or bool(cond_cmp_test_hits)):
                    # Never treat pure nullness checks (`if best_test_metric is not None: log[...] = ...`)
                    # as model-selection metric comparisons!
                    is_nullness_check = (
                        isinstance(stmt.test, ast.Compare)
                        and all(isinstance(op, (ast.Is, ast.IsNot)) for op in stmt.test.ops)
                    )
                    cond_test_hits = (
                        []
                        if is_nullness_check
                        else (cond_cmp_test_hits if cond_has_val else (cond_cmp_test_hits or _expr_is_test_tainted(stmt.test)))
                    )
                    if cond_test_hits:
                        cond_names = _collect_names(stmt.test)
                        cond_names_and_attrs = _collect_names_and_attrs(stmt.test)
                        body_mod = ast.Module(body=stmt.body, type_ignores=[])
                        body_names = _collect_names_and_attrs(body_mod)
                        cond_has_best = any(_BEST_VAR_RE.search(n) for n in cond_names_and_attrs)
                        cond_has_order = bool(cond_cmp_test_hits)
                        body_has_real_ckpt = any(
                            n in _SAVE_FUNCS or n in ("break", "early_stop", "patience", "best_model", "best_weights", "best_state")
                            for n in body_names
                        )
                        body_saves = body_has_real_ckpt or any(_BEST_VAR_RE.search(n) for n in body_names)
                        # Require either an actual ordering comparison OR a real checkpoint save inside the branch
                        # (preventing diagnostic-only scalar tracker prints with zero training loop from firing)
                        file_has_training_ops = bool(
                            re.search(r"\b(?:backward|optimizer|torch\.save|save_checkpoint|\.fit\s*\(|state_dict|early_stop)\b", doc.source)
                        )
                        if cond_has_order and (
                            body_has_real_ckpt or (body_saves and file_has_training_ops) or (cond_has_best and file_has_training_ops)
                        ):
                            _emit(
                                "CORE-TAINT-003",
                                "CRITICAL",
                                "P0",
                                "Test-set metric gates model checkpointing / best-model selection",
                                f"Conditional at {doc.format_location(lineno)} compares test-tainted metric(s) "
                                f"{', '.join(cond_test_hits)} to gate model saving or best-checkpoint tracking.",
                                lineno,
                                {
                                    "test_vars": cond_test_hits,
                                    "condition_vars": sorted(cond_names),
                                },
                            )

                # CORE-TAINT-003 (f): Two-step boolean flag (`is_best = test_metric > best`) gating checkpoint sink
                if not cond_has_val and best_flag_test_tainted:
                    cond_flag_hits = _collect_non_negated_flag_refs(stmt.test, set(best_flag_test_tainted))
                    if cond_flag_hits:
                        has_sink, has_sink_passing_flag = _block_checkpoint_sink_status(
                            stmt.body, set(cond_flag_hits)
                        )
                        if has_sink and not has_sink_passing_flag:
                            src_vars = sorted({v for f in cond_flag_hits for v in best_flag_test_tainted[f][0]})
                            _emit(
                                "CORE-TAINT-003",
                                "CRITICAL",
                                "P0",
                                "Test-set metric gates model checkpointing / best-model selection",
                                f"Conditional at {doc.format_location(lineno)} uses test-derived best flag(s) "
                                f"{', '.join(cond_flag_hits)} (from {', '.join(src_vars)}) to gate model checkpointing.",
                                lineno,
                                {
                                    "flag_vars": cond_flag_hits,
                                    "test_vars": src_vars,
                                    "pattern": "test_tainted_best_flag_branch",
                                },
                            )

                child_enclosing_cmp = tuple(cond_cmp_test_hits) if cond_cmp_test_hits else enclosing_test_cmp_vars
                if stmt.orelse:
                    body_flags = dict(best_flag_test_tainted)
                    else_flags = dict(best_flag_test_tainted)
                    split_seen_line = _analyze_block(
                        stmt.body,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=body_flags,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=child_enclosing_cmp,
                    )
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=else_flags,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                    )
                    joined_flags: dict[str, tuple[list[str], int]] = {}
                    for fk in set(body_flags) | set(else_flags):
                        if fk in body_flags and fk in else_flags:
                            merged_vars = sorted(set(body_flags[fk][0]) | set(else_flags[fk][0]))
                            joined_flags[fk] = (merged_vars, body_flags[fk][1])
                        elif fk in body_flags:
                            joined_flags[fk] = body_flags[fk]
                        else:
                            joined_flags[fk] = else_flags[fk]
                    best_flag_test_tainted.clear()
                    best_flag_test_tainted.update(joined_flags)
                else:
                    split_seen_line = _analyze_block(
                        stmt.body,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=best_flag_test_tainted,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=child_enclosing_cmp,
                    )
            elif isinstance(stmt, ast.With):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    pre_split_vars=pre_split_vars,
                    pre_split_meta=pre_split_meta,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    best_flag_test_tainted=best_flag_test_tainted,
                    permuted_vars=permuted_vars,
                    permuted_subsets=permuted_subsets,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    loop_depth=loop_depth,
                    enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                )
            elif isinstance(stmt, ast.Try):
                split_seen_line = _analyze_block(
                    stmt.body,
                    preprocessors=preprocessors,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    pre_split_vars=pre_split_vars,
                    pre_split_meta=pre_split_meta,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    best_flag_test_tainted=best_flag_test_tainted,
                    permuted_vars=permuted_vars,
                    permuted_subsets=permuted_subsets,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    loop_depth=loop_depth,
                    enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                )
                for h in stmt.handlers:
                    split_seen_line = _analyze_block(
                        h.body,
                        preprocessors=preprocessors,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        pre_split_vars=pre_split_vars,
                        pre_split_meta=pre_split_meta,
                        test_tainted=test_tainted,
                        val_tainted=val_tainted,
                        train_tainted=train_tainted,
                        best_flag_test_tainted=best_flag_test_tainted,
                        permuted_vars=permuted_vars,
                        permuted_subsets=permuted_subsets,
                        split_seen_line=split_seen_line,
                        in_loop=in_loop,
                        loop_depth=loop_depth,
                        enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                    )
                split_seen_line = _analyze_block(
                    stmt.finalbody,
                    preprocessors=preprocessors,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    pre_split_vars=pre_split_vars,
                    pre_split_meta=pre_split_meta,
                    test_tainted=test_tainted,
                    val_tainted=val_tainted,
                    train_tainted=train_tainted,
                    best_flag_test_tainted=best_flag_test_tainted,
                    permuted_vars=permuted_vars,
                    permuted_subsets=permuted_subsets,
                    split_seen_line=split_seen_line,
                    in_loop=in_loop,
                    loop_depth=loop_depth,
                    enclosing_test_cmp_vars=enclosing_test_cmp_vars,
                )

            # Stop scanning unreachable statements in same block after unconditional return/raise/break/continue
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break

        return split_seen_line

    _analyze_block(
        tree.body,
        preprocessors={},
        fitted_pre_split_objs={},
        pre_split_vars={},
        pre_split_meta={},
        test_tainted={},
        val_tainted=set(),
        train_tainted=set(),
        best_flag_test_tainted={},
        permuted_vars={},
        permuted_subsets={},
        split_seen_line=None,
    )

    return alerts, facts


def _direct_calls_in_stmt(stmt: ast.stmt) -> list[ast.Call]:
    """Collect Call nodes belonging directly to `stmt` (not nested inside compound child blocks)."""
    roots: list[ast.AST] = []
    if isinstance(stmt, ast.Assign):
        roots.append(stmt.value)
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        roots.append(stmt.value)
    elif isinstance(stmt, ast.AugAssign):
        roots.append(stmt.value)
    elif isinstance(stmt, ast.Expr):
        roots.append(stmt.value)
    elif isinstance(stmt, ast.Return) and stmt.value is not None:
        roots.append(stmt.value)
    elif isinstance(stmt, ast.If):
        roots.append(stmt.test)
    elif isinstance(stmt, ast.For):
        roots.append(stmt.iter)
    elif isinstance(stmt, ast.While):
        roots.append(stmt.test)
    elif isinstance(stmt, ast.With):
        for item in stmt.items:
            roots.append(item.context_expr)

    calls: list[ast.Call] = []
    for r in roots:
        for sub in ast.walk(r):
            if isinstance(sub, ast.Call):
                calls.append(sub)
    return calls


def _check_fixed_seed_loop(
    loop_node: ast.For,
    emit_fn: Any,
    doc: CodeDocument,
) -> None:
    """Detect CORE-TAINT-005: fixed constant RNG seed reset inside a bootstrap/resampling loop."""
    # Check that loop iterates over range(...) or a repetition counter (NOT models/hyperparameters/datasets!)
    iter_node = loop_node.iter
    target_names = _extract_assign_targets([loop_node.target])
    if any(_LOOP_MODEL_ITER_RE.search(t) for t in target_names):
        return

    is_numeric_rep_loop = False
    if isinstance(iter_node, ast.Call):
        icname = _get_call_name(iter_node)
        if icname == "range":
            if len(iter_node.args) == 1:
                a0 = iter_node.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, int) and a0.value >= 5:
                    is_numeric_rep_loop = True
                elif isinstance(a0, ast.Name) and (
                    _LOOP_BOOT_RE.search(a0.id) or a0.id in ("B", "n_boot", "N_BOOT", "n_iter", "n_runs", "n_trials")
                ):
                    is_numeric_rep_loop = True
            elif len(iter_node.args) >= 2:
                if (
                    isinstance(iter_node.args[0], ast.Constant)
                    and isinstance(iter_node.args[1], ast.Constant)
                    and isinstance(iter_node.args[0].value, int)
                    and isinstance(iter_node.args[1].value, int)
                    and (iter_node.args[1].value - iter_node.args[0].value) >= 5
                ):
                    is_numeric_rep_loop = True
                else:
                    iter_names = _collect_names(iter_node)
                    if any(_LOOP_BOOT_RE.search(n) for n in iter_names):
                        is_numeric_rep_loop = True
        elif icname in ("tqdm", "trange"):
            # Handle `for b in tqdm(range(1000)):` or `for b in trange(1000):`
            if icname == "trange":
                is_numeric_rep_loop = True
            elif iter_node.args and isinstance(iter_node.args[0], ast.Call) and _get_call_name(iter_node.args[0]) == "range":
                is_numeric_rep_loop = True

    if not is_numeric_rep_loop:
        return

    # Walk loop body (skipping nested def/class) looking for constant seed reset + random/resample call
    loop_var_set = set(target_names)
    body_mod = ast.Module(body=loop_node.body, type_ignores=[])
    # Detect if loop variable indexes a config/hyperparameter sequence (e.g. dims[i], models[i], alphas[i])
    indexes_config_with_loop_var = False
    for sub in ast.walk(body_mod):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            if (_collect_names(sub.slice) & loop_var_set) and _LOOP_MODEL_ITER_RE.search(sub.value.id):
                indexes_config_with_loop_var = True
                break

    has_random_or_resample = False
    const_seed_hits: list[tuple[str, int, str]] = []

    for sub in ast.walk(body_mod):
        if not isinstance(sub, ast.Call):
            continue
        cname = _get_call_name(sub)
        if cname in _RESAMPLE_OR_RAND_CALLS:
            has_random_or_resample = True
            # Check constant random_state=42 inside resample / train_test_split / bootstrap
            if cname == "train_test_split" and indexes_config_with_loop_var:
                continue
            for kw in sub.keywords:
                if kw.arg in ("random_state", "seed"):
                    kw_names = _collect_names(kw.value)
                    if _is_constant_expr(kw.value) and not (kw_names & loop_var_set):
                        val_txt = ast.unparse(kw.value) if hasattr(ast, "unparse") else "CONST"
                        const_seed_hits.append(
                            (f"{cname}({kw.arg}={val_txt})", getattr(sub, "lineno", loop_node.lineno), val_txt)
                        )
        if cname in _SEED_CALLS:
            if indexes_config_with_loop_var:
                continue
            seed_arg = sub.args[0] if sub.args else None
            if seed_arg is None:
                for kw in sub.keywords:
                    if kw.arg == "seed":
                        seed_arg = kw.value
                        break
            if seed_arg is not None and _is_constant_expr(seed_arg):
                val_txt = ast.unparse(seed_arg) if hasattr(ast, "unparse") else "CONST"
                const_seed_hits.append(
                    (f"{_get_full_attr_name(sub.func)}({val_txt})", getattr(sub, "lineno", loop_node.lineno), val_txt)
                )

    if has_random_or_resample and const_seed_hits:
        expr_txt, hit_line, seed_val = const_seed_hits[0]
        emit_fn(
            "CORE-TAINT-005",
            "CRITICAL",
            "P0",
            "Fixed constant RNG seed inside bootstrap / resampling loop",
            f"Resampling loop at {doc.format_location(loop_node.lineno)} resets RNG to constant seed "
            f"`{expr_txt}` at {doc.format_location(hit_line)}, producing identical resamples across every "
            "iteration (collapsing confidence intervals to zero width / machine epsilon).",
            hit_line,
            {
                "loop_line": loop_node.lineno,
                "seed_call": expr_txt,
                "seed_value": seed_val,
            },
        )
