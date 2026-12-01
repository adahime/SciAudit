"""Modular domain submodule `ai_cv_nlp.aicv002_eval` (SciAudit v1.0)."""

from __future__ import annotations
import ast
import json
import math
from pathlib import Path
import re
from typing import Any, Sequence
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_boolean_or_filter_expr as _is_boolean_or_filter_expr,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    raw_cell as _ast_raw_cell,
    stem_key as _ast_stem_key,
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
    _CKPT_ARG_HINT_RE,
    _CKPT_SAVE_RECEIVERS,
    _DICT_KEY_LOOP_VAR_RE,
    _EVAL_ALIAS_TARGET_RE,
    _NON_CKPT_SAVE_RECEIVERS,
    _NON_METRIC_COND_VAR_RE,
    _PURE_TEST_FN_NAME_RE,
    _SPLIT_FUNCS,
    _TEST_ALIAS_SOURCE_RE,
    _TEST_COUNT_OR_INDEX_RE,
    _TEST_END_HOOK_RE,
    _TEST_LOADER_RE,
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _VAL_VAR_RE,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_outside_slices,
    _direct_calls_in_stmt,
    _expr_has_split_subscript,
    _expr_references_test,
    _expr_references_train,
    _expr_references_val,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _walk_live_nodes,
    ast,
    re,
)


# =============================================================================
# 3. AICV-002: Test-Set Checkpoint/Model Selection, val=test, Dataset Mixing &
#              Missing model.eval() / Grad Leakage
# =============================================================================

_EXPLICIT_CKPT_SAVE_CALLS: frozenset[str] = frozenset(
    {
        "save_checkpoint",
        "save_weights",
        "save_model",
        "save_pretrained",
        "save_best",
        "save_ckpt",
        "save_state",
        "write_checkpoint",
    }
)

_SAVE_CALLS: frozenset[str] = _EXPLICIT_CKPT_SAVE_CALLS | frozenset(
    {
        "save",
        "dump",
        "deepcopy",
        "state_dict",
    }
)

_IS_BEST_VAR_RE = re.compile(
    r"^(?:(?:self\.)?(?:is_?best\w*|best_?flag|new_?best|is_?better|improved|save_?best|keep_?best|update_?best))$",
    re.IGNORECASE,
)

_IS_BEST_KW_RE = re.compile(
    r"^(?:is_?best|best|save_?best|keep_?best|update_?best|new_?best)$",
    re.IGNORECASE,
)

_TRAIN_CALL_RE = re.compile(
    r"^(?:(?:run|do)_)?(?:train(?:_[a-z0-9_]+)?|finetune(?:_[a-z0-9_]+)?|fit_?(?:epoch|one_?epoch|step)|pretrain(?:_[a-z0-9_]+)?)$",
    re.IGNORECASE,
)

_BEST_SCALAR_TARGET_RE = re.compile(
    r"(?:^|[._])(?:(?:best|max|min|highest|lowest)(?:_[a-z0-9]+){0,2}_?"
    r"(?:acc|accuracy|top1|top5|f1|auc|auroc|auprc|loss|mae|rmse|mse|r2|iou|miou|map|ap|"
    r"dice|bleu|rouge|meteor|wer|cer|em|exact|ppl|perplexity|psnr|ssim|prec|precision|recall|"
    r"err|error|score|scores|metric|metrics|res|result|results|perf|performance|hit|hits|mrr|ndcg|"
    r"reward|return|overall|macro|micro|test|te)|"
    r"(?:test_?|te_?)?(?:acc|accuracy|f1|auc|loss|score|metric|top1|top5)_?(?:best|max|min)|"
    r"best_?(?:test|te)(?:_?[a-z0-9]+)?)$",
    re.IGNORECASE,
)

_BEST_SCALAR_DISQUALIFY_RE = re.compile(
    r"(?:^|[._])(?:val|valid|validation|dev|train|tr|epoch|ep|step|iter|idx|index)(?:$|[._])",
    re.IGNORECASE,
)

_MAX_MIN_FUNCS: frozenset[str] = frozenset({"max", "min", "maximum", "minimum", "fmax", "fmin"})

_BEST_TARGET_RE = re.compile(
    r"(?:^|_)(?:best_?(?:model|weights|wts|state|state_dict|ckpt|checkpoint|params|net)|"
    r"patience|early_?stop\w*|no_?improve\w*|counter)(?:$|_)",
    re.IGNORECASE,
)

_SCHEDULER_OBJ_RE = re.compile(r"(?:sched|scheduler|lr_?sched)", re.IGNORECASE)
_EARLY_STOP_CALL_RE = re.compile(r"(?:early_?stop\w*)", re.IGNORECASE)

_HF_TRAINER_CLASSES: frozenset[str] = frozenset(
    {"Trainer", "Seq2SeqTrainer", "SFTTrainer", "DPOTrainer", "ORPOTrainer", "RewardTrainer"}
)
_HF_ARGS_CLASSES: frozenset[str] = frozenset(
    {"TrainingArguments", "Seq2SeqTrainingArguments", "SFTConfig", "DPOConfig", "ORPOConfig"}
)

_CONCAT_DATASET_FUNCS: frozenset[str] = frozenset(
    {"ConcatDataset", "ChainDataset", "concatenate_datasets"}
)

_BN_DROPOUT_RE = re.compile(
    r"\b(?:BatchNorm(?:1d|2d|3d)?|SyncBatchNorm|LazyBatchNorm(?:1d|2d|3d)?|"
    r"Dropout(?:1d|2d|3d)?|AlphaDropout|FeatureAlphaDropout|batch_norm|dropout)\b"
)

# Token-boundary guarded TTA / MC-Dropout / Adversarial / GradCAM shield (treats `_` as separator!)
_TTA_OR_GRAD_NEEDED_RE = re.compile(
    r"(?:test_?time_?adapt\w*|test_?time_?train\w*|bn_?adapt\w*|ada_?bn|"
    r"mc_?dropout|monte_?carlo_?dropout|enable_?dropout|"
    r"grad_?cam|integrated_?gradients?|saliency|"
    r"(?:^|[^a-z0-9])(?:tta|tent|eata|sar|memo|fgsm|pgd|autoattack|adversarial)(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)

_MODEL_CALL_NAME_RE = re.compile(
    r"(?:^|_)(?:model|net|network|clf|classifier|encoder|decoder|backbone|"
    r"detector|segmentor|student|teacher|predictor|gnn|cnn|vit|bert|llm|asr|module)(?:$|_|\d)",
    re.IGNORECASE,
)


def _doc_has_bn_or_dropout(doc: CodeDocument) -> bool:
    if doc.language != "python":
        return False
    return bool(_BN_DROPOUT_RE.search(doc.source))


def _is_tta_or_grad_script(doc: CodeDocument) -> bool:
    if _TTA_OR_GRAD_NEEDED_RE.search(Path(doc.path).name):
        return True
    if _TTA_OR_GRAD_NEEDED_RE.search(doc.source):
        return True
    return False


def _cond_allows_early_stop_break(cond_node: ast.AST, cond_test_vars: Sequence[str]) -> bool:
    """Guard 1: only treat `if <cond>: break` as early stopping on numeric metric comparisons."""
    # Exclude filesystem existence checks (`path.exists()`, `os.path.isfile(...)`)
    for sub in ast.walk(cond_node):
        if isinstance(sub, ast.Call):
            if _get_call_name(sub) in ("exists", "isfile", "isdir", "is_file", "is_dir", "endswith", "startswith"):
                return False
    # Exclude conditions whose only test-tainted variables are loop counters/paths (`idx`, `test_path`)
    metric_vars = [v for v in cond_test_vars if not _NON_METRIC_COND_VAR_RE.match(v)]
    if not metric_vars:
        return False
    # Require an actual numeric ordering comparison (`<`, `<=`, `>`, `>=`), NOT string equality `== 'reset'`
    has_ordering_cmp = False
    for sub in ast.walk(cond_node):
        if isinstance(sub, ast.Compare):
            if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in sub.ops):
                # Reject comparing a string literal even with ordering, or comparing pure index var
                if not any(isinstance(c, ast.Constant) and isinstance(c.value, str) for c in sub.comparators):
                    has_ordering_cmp = True
                    break
    return has_ordering_cmp


def _is_string_format_expr(node: ast.AST) -> bool:
    """Guard 4: f-strings, string literals, `.format()`, `%`-formatting, `str()` are never dataset aliases."""
    if isinstance(node, (ast.JoinedStr, ast.Constant)):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
            return True
    if isinstance(node, ast.Call):
        cn = _get_call_name(node)
        if cn in ("format", "join", "str", "repr"):
            return True
    return False


def _is_checkpoint_save_call(call: ast.Call) -> bool:
    """Guard 2: distinguish real model checkpointing from `np.save` / `Image.save` prediction dumps."""
    cn = _get_call_name(call)
    if cn in _EXPLICIT_CKPT_SAVE_CALLS:
        return True
    if cn != "save":
        return False
    rv = _get_full_attr_name(call.func.value).lower() if isinstance(call.func, ast.Attribute) else ""
    rv_top = rv.split(".", 1)[0] if rv else ""
    if rv in _NON_CKPT_SAVE_RECEIVERS or rv_top in _NON_CKPT_SAVE_RECEIVERS:
        return False
    if rv in _CKPT_SAVE_RECEIVERS or rv_top in ("torch", "trainer", "accelerator", "fabric"):
        # Distinguish `torch.save(pred, ...)` / `torch.save(test_loader, ...)` prediction/dataloader
        # serialization from model-weight checkpoint saving.
        if rv_top == "torch" and call.args:
            obj_tokens = {t.lower() for t in _collect_names_and_attrs(call.args[0])}
            has_model_tok = any(
                any(k in t for k in ("model", "net", "state_dict", "ckpt", "checkpoint", "weight", "param", "opt", "best", "encoder", "decoder", "backbone", "head", "module"))
                for t in obj_tokens
            )
            is_non_ckpt_obj = bool(obj_tokens) and not has_model_tok and all(
                any(k in t for k in ("loader", "dataloader", "dataset", "pred", "output", "logit", "prob", "embed", "feat", "hidden", "tensor", "data", "arr", "cache", "sample", "batch", "mask"))
                for t in obj_tokens
            )
            if is_non_ckpt_obj:
                return False
        return True
    arg_tokens = _collect_names_and_attrs(call)
    if any(_CKPT_ARG_HINT_RE.search(t) for t in arg_tokens):
        return True
    return False


def _is_best_scalar_target(name: str) -> bool:
    """Return True if `name` is a best-metric scalar tracker (not weights/model/val/train/epoch)."""
    if not name:
        return False
    if _BEST_TARGET_RE.search(name):
        return False
    if _VAL_VAR_RE.search(name) or _TRAIN_VAR_RE.search(name):
        return False
    if _BEST_SCALAR_DISQUALIFY_RE.search(name):
        return False
    return bool(_BEST_SCALAR_TARGET_RE.search(name))


def _extract_assign_target_labels(targets: list[ast.expr]) -> list[str]:
    """Extract target labels including string-keyed subscripts like `best['test_acc']`."""
    labels = _extract_assign_targets(targets)
    for t in targets:
        if isinstance(t, ast.Subscript):
            base = _get_full_attr_name(t.value)
            if base and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
                labels.append(f"{base}.{t.slice.value.strip()}")
    return labels


def _is_best_flag_expr(node: ast.AST, test_best_flags: set[str]) -> bool:
    """Return True if `node` is a comparison/boolean expression suitable for an `is_best` flag."""
    if isinstance(node, (ast.Compare, ast.BoolOp, ast.IfExp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return True
    if isinstance(node, ast.Call) and _get_call_name(node) == "bool":
        return True
    if isinstance(node, ast.Name) and node.id in test_best_flags:
        return True
    if isinstance(node, ast.Attribute) and _get_full_attr_name(node) in test_best_flags:
        return True
    return False


def _cond_is_metric_cmp_or_flag(
    cond_node: ast.AST,
    cond_test_vars: Sequence[str],
    test_best_flags: set[str],
) -> bool:
    """Return True if `cond_node` is a numeric metric ordering comparison or references a test `is_best` flag."""
    if any(v in test_best_flags for v in cond_test_vars):
        return True
    return _cond_allows_early_stop_break(cond_node, cond_test_vars)


def _stmts_have_training_activity(stmts: list[ast.stmt]) -> bool:
    """Return True if a statement block executes training activity (`train*()`, `.backward()`, `optimizer.step()`)."""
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
        elif isinstance(st, ast.Try):
            if _stmts_have_training_activity(st.body):
                return True
            if any(_stmts_have_training_activity(h.body) for h in st.handlers):
                return True

        for call in _direct_calls_in_stmt(st):
            cn = _get_call_name(call)
            if cn in ("backward", "zero_grad"):
                return True
            if cn == "step" and isinstance(call.func, ast.Attribute):
                rv = _get_full_attr_name(call.func.value).lower()
                if any(k in rv for k in ("opt", "optimizer", "scaler")):
                    return True
            if cn == "train":
                if call.args and _is_constant_false(call.args[0]):
                    continue
                return True
            if _TRAIN_CALL_RE.match(cn):
                return True
    return False


def _non_best_test_refs(
    node: ast.AST,
    test_tainted: dict[str, str],
    train_tainted: set[str],
    val_tainted: set[str],
    hf_train_carved: set[str],
    test_best_flags: set[str],
    *,
    exclude_targets: set[str] | None = None,
) -> list[str]:
    """Return test-tainted metric/flag references excluding `best_*` scalar tracker targets themselves."""
    excl = exclude_targets or set()
    hits = _expr_references_test(
        node,
        test_tainted,
        train_tainted,
        val_tainted,
        ignore_slice_bounds=True,
        ignore_split_bases=hf_train_carved,
    )
    out: list[str] = []
    for h in hits:
        if h in excl or _NON_METRIC_COND_VAR_RE.match(h):
            continue
        if h not in test_best_flags and _is_best_scalar_target(h):
            continue
        out.append(h)
    return out


def _body_does_model_selection(
    stmts: list[ast.stmt],
    *,
    cond_node: ast.AST | None = None,
    cond_test_vars: Sequence[str] = (),
) -> tuple[bool, str]:
    """Return (True, reason) if an `if` branch saves weights, copies state, or triggers early stopping."""
    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Call):
                cn = _get_call_name(sub)
                if cn in _SAVE_CALLS:
                    if cn == "save" and not _is_checkpoint_save_call(sub):
                        continue
                    return True, f"{_get_full_attr_name(sub.func) or cn}()"
                if _EARLY_STOP_CALL_RE.search(cn):
                    return True, f"{cn}()"
            elif isinstance(sub, ast.Assign):
                for t in _extract_assign_targets(sub.targets):
                    if _BEST_TARGET_RE.search(t):
                        return True, f"assign:{t}"
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                if _BEST_TARGET_RE.search(sub.target.id):
                    return True, f"update:{sub.target.id}"
            elif isinstance(sub, ast.Break):
                if cond_node is None or _cond_allows_early_stop_break(cond_node, cond_test_vars):
                    return True, "early_stop_break"
    return False, ""


def _has_no_grad_context(node: ast.AST) -> bool:
    """Check if a function/block/with-stmt uses torch.no_grad / inference_mode / set_grad_enabled(False)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for dec in node.decorator_list:
            dtxt = _get_full_attr_name(dec.func if isinstance(dec, ast.Call) else dec).lower()
            if any(k in dtxt for k in ("no_grad", "inference_mode")):
                return True
    for sub in ast.walk(node):
        if isinstance(sub, (ast.With, ast.AsyncWith)):
            for item in sub.items:
                ce = item.context_expr
                if isinstance(ce, ast.Call):
                    cn = _get_call_name(ce)
                    if cn in ("no_grad", "inference_mode"):
                        return True
                    if cn == "set_grad_enabled" and ce.args and _is_constant_false(ce.args[0]):
                        return True
    return False


def _calls_eval_mode(node: ast.AST, eval_helpers: set[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            cn = _get_call_name(sub)
            if cn == "eval":
                return True
            if cn == "train" and sub.args and _is_constant_false(sub.args[0]):
                return True
            if cn in eval_helpers:
                return True
    return False


_CAMEL_CLASS_RE = re.compile(r"^[A-Z][a-z]+[A-Z][A-Za-z0-9]*$")
_FILE_TRAIN_OR_LOADER_CTX_RE = re.compile(
    r"\b(?:backward|optimizer|optim\.|Trainer|LightningModule|"
    r"train_epoch|train_step|training_step|train_model|fit_epoch|\.fit\s*\()",
)
_HPO_LIB_OR_TRIAL_RE = re.compile(
    r"\b(?:optuna|hyperopt|fmin|skopt|gp_minimize|bayes_opt|ray\.tune|create_study|study\.optimize|Trials|trial)\b"
)


def _is_disabled_branch_cond(
    cond_node: ast.AST,
    symbol_table: Any,
    always_false_params: set[str],
) -> bool:
    """Return True if an `if` condition is provably False via YAML config or always-False default param."""
    if isinstance(cond_node, ast.Name) and cond_node.id in always_false_params:
        return True
    if symbol_table is not None:
        disabled = getattr(symbol_table, "yaml_disabled_flags", None)
        if disabled:
            full = _get_full_attr_name(cond_node)
            if full:
                parts = full.split(".")
                for i in range(len(parts)):
                    suffix = ".".join(parts[i:])
                    if suffix in disabled:
                        return True
    return False


