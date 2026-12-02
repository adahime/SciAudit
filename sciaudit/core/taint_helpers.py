"""AST Vocabularies, Preprocessor Summaries & Loop Helpers (`sciaudit.core.taint_helpers`).

Extracted from `sciaudit.core.taint_ast` so vocabulary tables, callable pre-split
summaries, and statement-level AST utilities remain cleanly separated from the
flow-sensitive taint state machine.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any

from ..types import CodeDocument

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
        "HashingVectorizer",
        "TfidfTransformer",
        "DictVectorizer",
        "Imputer",
        "DataFrameMapper",
        "FeatureAgglomeration",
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
    """Observed code-level split and preprocessing facts for Methods Contract violation checks."""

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
                    and cname in ("fit", "fit_transform", "fit_resample", "fit_sample")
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
                if not guarded and not _is_inside_pipeline(parent_map, call):
                    from .taint_column_flow import _is_functional_preproc_call, _expr_reduction_sources
                    fn_pre = _is_functional_preproc_call(call)
                    if fn_pre and call.args:
                        arg0_names = _collect_names_and_attrs(call.args[0])
                        if not any(_TRAIN_VAR_RE.search(n) or _CALL_TRAIN_ARG_RE.search(n) for n in arg0_names):
                            found = (fn_pre, getattr(call, "lineno", getattr(stmt, "lineno", 1)))
                            return
                    if cname == "fillna":
                        red = _expr_reduction_sources(call)
                        if red is not None:
                            rmeth, rsrcs = red
                            if not any(_TRAIN_VAR_RE.search(n) or _CALL_TRAIN_ARG_RE.search(n) for n in rsrcs):
                                found = (f"fillna({rmeth})", getattr(call, "lineno", getattr(stmt, "lineno", 1)))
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
