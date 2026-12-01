"""Modular domain submodule `ai_cv_nlp.aicv001_presplit` (SciAudit v1.0)."""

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
    _SPLIT_FUNCS,
    _SPLIT_KW_NAMES,
    _TEST_LOADER_RE,
    _TEST_SPLIT_LITERALS,
    _TEST_VAR_RE,
    _TRAIN_LOADER_RE,
    _TRAIN_SPLIT_LITERALS,
    _TRAIN_VAR_RE,
    _VAL_ALIAS_TARGET_RE,
    _VAL_SPLIT_LITERALS,
    _VAL_VAR_RE,
    _collect_names,
    _direct_calls_in_stmt,
    _expr_has_split_subscript,
    _expr_references_test,
    _expr_references_train,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _is_cv_split_loop,
    _is_dataset_class,
    _is_inside_pipeline,
    _walk_live_nodes,
    ast,
    re,
)


# =============================================================================
# 2. AICV-001: Pre-Split Augmentation, Oversampling & Vectorizer/Tokenizer Leakage
# =============================================================================

_OVERSAMPLER_CLASSES: frozenset[str] = frozenset(
    {
        "SMOTE",
        "RandomOverSampler",
        "ADASYN",
        "BorderlineSMOTE",
        "SVMSMOTE",
        "SMOTENC",
        "SMOTEN",
        "SMOTETomek",
        "SMOTEENN",
        "RandomUnderSampler",
        "NearMiss",
        "EditedNearestNeighbours",
        "TomekLinks",
        "KMeansSMOTE",
        "ClusterCentroids",
    }
)

_VECTORIZER_CLASSES: frozenset[str] = frozenset(
    {
        "TfidfVectorizer",
        "CountVectorizer",
        "HashingVectorizer",
        "DictVectorizer",
        "TfidfTransformer",
    }
)

_EMBEDDING_CLASSES: frozenset[str] = frozenset(
    {"Word2Vec", "FastText", "Doc2Vec"}
)

_TOKENIZER_TRAIN_CLASSES: frozenset[str] = frozenset(
    {
        "Tokenizer",
        "TextVectorization",
        "ByteLevelBPETokenizer",
        "CharBPETokenizer",
        "BertWordPieceTokenizer",
        "SentencePieceBPETokenizer",
        "SentencePieceUnigramTokenizer",
        "SentencePieceTrainer",
        "Field",
    }
)

_AUG_PIPELINE_CTORS: frozenset[str] = frozenset(
    {
        "Compose",
        "OneOf",
        "Sequential",
        "ImageDataGenerator",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "RandomRotation",
        "RandomResizedCrop",
        "RandomCrop",
        "ColorJitter",
        "RandAugment",
        "TrivialAugmentWide",
        "AutoAugment",
        "HorizontalFlip",
        "VerticalFlip",
        "Rotate",
        "ShiftScaleRotate",
        "RandomBrightnessContrast",
        "GaussNoise",
        "CoarseDropout",
        "Cutout",
        "Affine",
        "SomeOf",
    }
)

_AUG_DIRECT_CALLS: frozenset[str] = frozenset(
    {
        "flip",
        "rotate",
        "warpAffine",
        "warpPerspective",
        "mirror",
        "transpose",
        "hflip",
        "vflip",
        "adjust_brightness",
        "adjust_contrast",
        "adjust_saturation",
        "gaussian_blur",
        "mixup",
        "mixup_data",
        "cutmix",
        "cutmix_data",
        "spec_augment",
        "time_stretch",
        "pitch_shift",
        "add_noise",
        "augment_image",
        "augment_images",
        "augment_dataset",
        "augment_data",
        "augment_audio",
        "augment_text",
        "back_translate",
        "synonym_replacement",
        "random_swap",
        "random_deletion",
    }
)

_AUG_FUNC_NAME_RE = re.compile(
    r"(?:^|_)(?:aug|augment\w*|mixup\w*|cutmix\w*|transform\w*|corrupt\w*|jitter\w*|perturb\w*)(?:$|_)",
    re.IGNORECASE,
)

_EVAL_TRANSFORM_NAME_RE = re.compile(
    r"(?:^|_)(?:val|valid|test|eval|infer|inference|predict|clean|base)_?(?:transform|aug|pipeline|preprocess)",
    re.IGNORECASE,
)

_STOCHASTIC_TRAIN_AUG_TRANSFORMS: frozenset[str] = frozenset(
    {
        "RandomResizedCrop",
        "RandomHorizontalFlip",
        "RandomVerticalFlip",
        "RandomRotation",
        "ColorJitter",
        "RandomErasing",
        "RandAugment",
        "AutoAugment",
        "TrivialAugmentWide",
        "RandomAffine",
        "RandomPerspective",
        "AugMix",
        "RandomBrightnessContrast",
        "ShiftScaleRotate",
        "CoarseDropout",
    }
)

_TRANSFORM_CONTAINER_CTORS: frozenset[str] = frozenset(
    {"Compose", "Sequential", "OneOf", "SomeOf", "RandomApply", "RandomChoice", "RandomOrder"}
)

_TEST_DATASET_VAR_RE = re.compile(
    r"(?:^|[._])(?:test_?(?:dataset|ds|set|data)|testset|"
    r"holdout_?(?:dataset|ds|set|data)|heldout_?(?:dataset|ds|set|data))(?:$|_)",
    re.IGNORECASE,
)

_NON_DATASET_TRANSFORM_CALLS: frozenset[str] = frozenset(
    {
        "Compose",
        "Sequential",
        "OneOf",
        "SomeOf",
        "RandomApply",
        "RandomChoice",
        "RandomOrder",
        "dict",
        "Namespace",
        "SimpleNamespace",
        "Config",
        "OmegaConf",
        "build_transform",
        "get_transform",
        "make_transform",
        "create_transform",
    }
)

_STOCHASTIC_EVAL_EXEMPT_RE = re.compile(
    r"(?:test_?time_?aug\w*|test_?time_?adapt\w*|test_?time_?train\w*|bn_?adapt\w*|ada_?bn|"
    r"mc_?dropout|monte_?carlo_?dropout|enable_?dropout|grad_?cam|integrated_?gradients?|saliency|"
    r"two_?crop\w*|multi_?crop\w*|barlow_?twins|nt_?xent|self_?supervised|pretrain_?ssl|"
    r"stable_?diffusion|score_?sde|flow_?matching|rectified_?flow|controlnet|cleanfid|fid_?score|"
    r"cifar10?_?c\b|cifar100_?c\b|cifar_?c\b|imagenet_?[cars]\b|common_?corruptions|robustbench|"
    r"corrupt\w*|test_?c\b|"
    r"(?:^|[^a-z0-9])(?:tta|ttaug|tent|eata|sar|memo|fgsm|pgd|autoattack|adversarial|"
    r"simclr|moco|mocov2|mocov3|byol|dino|dinov2|simsiam|swav|vicreg|supcon|infonce|contrastive|"
    r"diffusers|diffusion|ddpm|ddim|ldm|sdxl|stylegan|cyclegan|pix2pix|wgan|dcgan|biggan|"
    r"augmix|pixmix|backdoor|poison|watermark)(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)


def _is_stochastic_eval_exempt_script(doc: CodeDocument) -> bool:
    if _STOCHASTIC_EVAL_EXEMPT_RE.search(Path(doc.path).name):
        return True
    if _STOCHASTIC_EVAL_EXEMPT_RE.search(doc.source):
        return True
    return False


def _is_disabled_stochastic_call(call: ast.Call, cname: str) -> bool:
    """Return True if a stochastic transform is explicitly disabled via p=0 / p=0.0."""
    for kw in call.keywords:
        if kw.arg == "p" and isinstance(kw.value, ast.Constant) and kw.value.value in (0, 0.0, False):
            return True
    if cname in ("RandomHorizontalFlip", "RandomVerticalFlip", "RandomErasing") and call.args:
        a0 = call.args[0]
        if isinstance(a0, ast.Constant) and a0.value in (0, 0.0, False):
            return True
    return False


def _extract_stochastic_ops(
    expr: ast.AST,
    known_stochastic: dict[str, tuple[list[str], int]],
) -> list[str]:
    """Extract stochastic training-only transform names from a Compose/transform expression."""
    if isinstance(expr, ast.IfExp):
        return []
    if isinstance(expr, ast.Name):
        return list(known_stochastic[expr.id][0]) if expr.id in known_stochastic else []
    if isinstance(expr, ast.Attribute):
        full = _get_full_attr_name(expr)
        return list(known_stochastic[full][0]) if full in known_stochastic else []

    ops: list[str] = []

    def _visit(n: ast.AST) -> None:
        if isinstance(n, ast.IfExp):
            return
        if isinstance(n, ast.Call):
            cn = _get_call_name(n)
            if cn in _STOCHASTIC_TRAIN_AUG_TRANSFORMS:
                if not _is_disabled_stochastic_call(n, cn):
                    ops.append(cn)
                return
            if cn in _TRANSFORM_CONTAINER_CTORS:
                for a in n.args:
                    _visit(a)
                for kw in n.keywords:
                    _visit(kw.value)
                return
            return
        if isinstance(n, (ast.List, ast.Tuple)):
            for elt in n.elts:
                _visit(elt)
            return
        if isinstance(n, ast.Name) and n.id in known_stochastic:
            ops.extend(known_stochastic[n.id][0])
        elif isinstance(n, ast.Attribute):
            full = _get_full_attr_name(n)
            if full in known_stochastic:
                ops.extend(known_stochastic[full][0])

    _visit(expr)
    return sorted(set(ops))


def _check_stochastic_aug_on_test_dataset(
    tree: ast.Module,
    doc: CodeDocument,
    emit_fn: Any,
) -> None:
    """Detect AICV-001: stochastic training-only augmentations passed to test_dataset / train=False / split='test'."""
    if _is_stochastic_eval_exempt_script(doc):
        return

    def _is_test_dataset_call(call: ast.Call, assign_targets: list[str]) -> tuple[bool, str]:
        cname = _get_call_name(call)
        if not cname or cname in _NON_DATASET_TRANSFORM_CALLS:
            return False, ""

        has_train_false = False
        has_test_split = False
        for kw in call.keywords:
            if kw.arg in ("train", "is_train", "training"):
                if _is_constant_true(kw.value):
                    return False, ""
                if _is_constant_false(kw.value):
                    has_train_false = True
            elif kw.arg in _SPLIT_KW_NAMES and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                sv = kw.value.value.strip().lower()
                if sv in _TRAIN_SPLIT_LITERALS or sv in _VAL_SPLIT_LITERALS:
                    return False, ""
                if sv in _TEST_SPLIT_LITERALS:
                    has_test_split = True

        for arg in call.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                sv = arg.value.strip().lower()
                if sv in _TRAIN_SPLIT_LITERALS or sv in _VAL_SPLIT_LITERALS:
                    return False, ""
                if sv in _TEST_SPLIT_LITERALS:
                    has_test_split = True

        if any(_TRAIN_VAR_RE.search(t) for t in assign_targets):
            return False, ""

        if has_train_false:
            return True, "train=False"
        if has_test_split:
            return True, "split='test'"

        if any(_VAL_VAR_RE.search(t) or _VAL_ALIAS_TARGET_RE.match(t) for t in assign_targets):
            return False, ""

        for t in assign_targets:
            if _TEST_DATASET_VAR_RE.search(t) or _TEST_LOADER_RE.search(t):
                return True, f"target={t}"
        return False, ""

    def _walk_block(
        stmts: list[ast.stmt],
        stochastic_transforms: dict[str, tuple[list[str], int]],
        cls_self_transforms: dict[str, tuple[list[str], int]] | None = None,
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    _walk_block(stmt.orelse, stochastic_transforms, cls_self_transforms)
                    continue
                if _is_constant_true(stmt.test):
                    _walk_block(stmt.body, stochastic_transforms, cls_self_transforms)
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_stoch = dict(stochastic_transforms)
                if cls_self_transforms:
                    fn_stoch.update(cls_self_transforms)
                # Shadowing guard: local params override outer variables of the same name
                for a in stmt.args.args:
                    fn_stoch.pop(a.arg, None)
                _walk_block(stmt.body, fn_stoch, cls_self_transforms)
                continue

            if isinstance(stmt, ast.ClassDef):
                # Pre-collect `self.<tf> = Compose([...])` definitions in class methods
                self_tfs: dict[str, tuple[list[str], int]] = {}
                for sub in stmt.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for inner in _walk_live_nodes(sub):
                            if isinstance(inner, ast.Assign):
                                tgts = _extract_assign_targets(inner.targets)
                                self_tgts = [t for t in tgts if t.startswith("self.")]
                                if self_tgts:
                                    ops = _extract_stochastic_ops(inner.value, self_tfs)
                                    if ops:
                                        for st in self_tgts:
                                            self_tfs[st] = (ops, getattr(inner, "lineno", 1))
                _walk_block(stmt.body, dict(stochastic_transforms), self_tfs)
                continue

            lineno = getattr(stmt, "lineno", 1)

            assign_targets: list[str] = []
            assign_value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                assign_targets = _extract_assign_targets(list(stmt.targets))
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                assign_targets = _extract_assign_targets([stmt.target])
                assign_value = stmt.value

            # Inspect dataset calls in this statement BEFORE updating transform bindings if reassigned later
            for call in _direct_calls_in_stmt(stmt):
                tf_kw: ast.keyword | None = None
                for kw in call.keywords:
                    if kw.arg in ("transform", "transforms", "img_transform", "image_transform"):
                        tf_kw = kw
                        break
                if tf_kw is None:
                    continue
                ops = _extract_stochastic_ops(tf_kw.value, stochastic_transforms)
                if not ops:
                    continue
                is_test_ds, test_sig = _is_test_dataset_call(call, assign_targets)
                if not is_test_ds:
                    continue
                cline = getattr(call, "lineno", lineno)
                ds_name = _get_full_attr_name(call.func) or _get_call_name(call)
                tf_desc = _get_full_attr_name(tf_kw.value) or "inline Compose"
                emit_fn(
                    "HIGH",
                    "P1",
                    f"Stochastic training augmentation passed to test dataset `{ds_name}`",
                    (
                        f"`{ds_name}(..., {tf_kw.arg}={tf_desc})` ({test_sig}) at {doc.format_location(cline)} "
                        f"applies stochastic training-only transform(s) ({', '.join(ops)}) to the test split."
                    ),
                    cline,
                    {
                        "leakage_type": "stochastic_aug_on_test_dataset",
                        "dataset_call": ds_name,
                        "transform_arg": tf_desc,
                        "stochastic_ops": ops,
                        "test_signal": test_sig,
                    },
                )

            # Update stochastic transform bindings from assignments
            if assign_value is not None and assign_targets:
                is_tf_rhs = (
                    (isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in (_TRANSFORM_CONTAINER_CTORS | _STOCHASTIC_TRAIN_AUG_TRANSFORMS))
                    or isinstance(assign_value, (ast.List, ast.Tuple, ast.Name, ast.Attribute))
                )
                if is_tf_rhs:
                    ops = _extract_stochastic_ops(assign_value, stochastic_transforms)
                    if ops:
                        for t in assign_targets:
                            stochastic_transforms[t] = (ops, lineno)
                            if cls_self_transforms is not None and t.startswith("self."):
                                cls_self_transforms[t] = (ops, lineno)
                    else:
                        # Clean deterministic Compose / reassignment clears any prior stochastic taint
                        for t in assign_targets:
                            stochastic_transforms.pop(t, None)
                            if cls_self_transforms is not None and t.startswith("self."):
                                cls_self_transforms.pop(t, None)
                else:
                    for t in assign_targets:
                        stochastic_transforms.pop(t, None)

            # Recurse into compound statements
            if isinstance(stmt, ast.If):
                _walk_block(stmt.body, dict(stochastic_transforms), cls_self_transforms)
                _walk_block(stmt.orelse, dict(stochastic_transforms), cls_self_transforms)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.While)):
                _walk_block(stmt.body, stochastic_transforms, cls_self_transforms)
            elif isinstance(stmt, ast.Try):
                _walk_block(stmt.body, stochastic_transforms, cls_self_transforms)
                for h in stmt.handlers:
                    _walk_block(h.body, dict(stochastic_transforms), cls_self_transforms)

    _walk_block(tree.body, {})



def _aicv001_handle_assign(
    stmt: ast.stmt,
    lineno: int,
    *,
    _emit: Any,
    parent_map: dict[ast.AST, ast.AST],
    _comp_performs_aug: Any,
    _is_aug_call: Any,
    _record_split_hit: Any,
    oversamplers: dict[str, str],
    vectorizers: dict[str, str],
    tokenizers: dict[str, str],
    embeddings: dict[str, str],
    aug_objects: dict[str, str],
    pre_split_tainted: dict[str, tuple[str, str, int]],
    pending_corpus_fits: list[tuple[str, str, str, int, set[str]]],
    train_vars: set[str],
    test_vars: dict[str, str],
    val_vars: set[str],
    split_seen_line: int | None,
    in_cv_loop: bool,
    in_dataset_class: bool,
    in_train_batch_loop: bool,
) -> tuple[list[str], int | None]:
    # Handle assignments & annotated assignments
    assign_targets: list[str] = []
    assign_value: ast.expr | None = None
    raw_targets: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        raw_targets = list(stmt.targets)
        assign_targets = _extract_assign_targets(raw_targets)
        assign_value = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        raw_targets = [stmt.target]
        assign_targets = _extract_assign_targets(raw_targets)
        assign_value = stmt.value

    if assign_value is not None:
        # 1. Track constructor assignments (outside Pipeline containers)
        if isinstance(assign_value, ast.Call) and not _is_inside_pipeline(parent_map, assign_value):
            cname = _get_call_name(assign_value)
            if cname in _OVERSAMPLER_CLASSES:
                for t in assign_targets:
                    oversamplers[t] = cname
            elif cname in _VECTORIZER_CLASSES:
                for t in assign_targets:
                    vectorizers[t] = cname
            elif cname in _TOKENIZER_TRAIN_CLASSES:
                for t in assign_targets:
                    tokenizers[t] = cname
            elif cname in _EMBEDDING_CLASSES:
                for t in assign_targets:
                    embeddings[t] = cname
                # Gensim Word2Vec(sentences, ...) fits immediately if corpus arg given!
                if (assign_value.args or any(kw.arg in ("sentences", "corpus_file", "documents") for kw in assign_value.keywords)):
                    arg_node = assign_value.args[0] if assign_value.args else assign_value
                    arg_test = _expr_references_test(arg_node, test_vars, train_vars, val_vars)
                    arg_train = _expr_references_train(arg_node, train_vars)
                    if arg_test and not arg_train:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Embedding model `{cname}` fitted directly on test corpus",
                            f"`{cname}()` is trained directly on test-tainted corpus {', '.join(arg_test)}.",
                            lineno,
                            {"leakage_type": "direct_test_embedding_fit", "operator": cname, "test_vars": arg_test},
                        )
                    elif split_seen_line is None and not arg_train and not in_cv_loop:
                        cnames = _collect_names(arg_node)
                        pending_corpus_fits.append(("embedding", cname, ", ".join(sorted(cnames)) or "corpus", lineno, cnames))
                        for t in assign_targets:
                            pre_split_tainted[t] = ("embedding", cname, lineno)
            elif cname in _AUG_PIPELINE_CTORS:
                for t in assign_targets:
                    if not _EVAL_TRANSFORM_NAME_RE.search(t):
                        aug_objects[t] = cname
            elif cname == "build_vocab_from_iterator":
                arg0 = assign_value.args[0] if assign_value.args else assign_value
                arg_test = _expr_references_test(arg0, test_vars, train_vars, val_vars)
                arg_train = _expr_references_train(arg0, train_vars)
                if arg_test and not arg_train:
                    _emit(
                        "CRITICAL",
                        "P0",
                        "Vocabulary built directly on test set (`build_vocab_from_iterator`)",
                        f"`build_vocab_from_iterator()` is called on test-tainted data {', '.join(arg_test)}.",
                        lineno,
                        {"leakage_type": "direct_test_vocab_fit", "operator": cname, "test_vars": arg_test},
                    )
                elif split_seen_line is None and not arg_train and not in_cv_loop:
                    cnames = _collect_names(arg0)
                    pending_corpus_fits.append(("vocab", cname, ", ".join(sorted(cnames)) or "corpus", lineno, cnames))
                    for t in assign_targets:
                        pre_split_tainted[t] = ("vocab", cname, lineno)

        # 2. List comprehension augmentation before split
        if (
            split_seen_line is None
            and not in_cv_loop
            and not in_dataset_class
            and not in_train_batch_loop
        ):
            comp_op = _comp_performs_aug(assign_value)
            if comp_op:
                for t in assign_targets:
                    if not _TRAIN_VAR_RE.search(t):
                        pre_split_tainted[t] = ("augmentation", comp_op, lineno)

        # 3. Direct pre-split mixup/cutmix/augment_dataset call
        if (
            isinstance(assign_value, ast.Call)
            and split_seen_line is None
            and not in_cv_loop
            and not in_dataset_class
            and not in_train_batch_loop
        ):
            aug_op = _is_aug_call(assign_value)
            if aug_op:
                if not _expr_references_train(assign_value, train_vars):
                    for t in assign_targets:
                        if not _TRAIN_VAR_RE.search(t):
                            pre_split_tainted[t] = ("augmentation", aug_op, lineno)

        # 4. Propagate pre_split_tainted through concat/stack/array/list/Dataset wrappers
        rhs_names = _collect_names(assign_value)
        is_split_call_rhs = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _SPLIT_FUNCS
        if not is_split_call_rhs and split_seen_line is None:
            for rn in rhs_names:
                if rn in pre_split_tainted:
                    for t in assign_targets:
                        if t not in pre_split_tainted and not _TRAIN_VAR_RE.search(t) and not _TEST_VAR_RE.search(t):
                            pre_split_tainted[t] = pre_split_tainted[rn]
                    break

        # 5. Track train_test_split / random_split outputs & manual train/test slicing of tainted vars
        if isinstance(assign_value, ast.Call):
            cname = _get_call_name(assign_value)
            if cname == "train_test_split":
                if len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                    for idx_e, elt in enumerate(raw_targets[0].elts):
                        if isinstance(elt, ast.Name):
                            if idx_e % 2 == 0:
                                train_vars.add(elt.id)
                                test_vars.pop(elt.id, None)
                            elif _VAL_ALIAS_TARGET_RE.match(elt.id):
                                val_vars.add(elt.id)
                            else:
                                test_vars[elt.id] = f"train_test_split@line{lineno}"
            elif cname == "random_split" and len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)):
                elts = raw_targets[0].elts
                if len(elts) >= 2 and isinstance(elts[0], ast.Name):
                    train_vars.add(elts[0].id)
                if len(elts) == 2 and isinstance(elts[1], ast.Name):
                    if _VAL_ALIAS_TARGET_RE.match(elts[1].id):
                        val_vars.add(elts[1].id)
                    else:
                        test_vars[elts[1].id] = f"random_split@line{lineno}"
                elif len(elts) >= 3:
                    if isinstance(elts[1], ast.Name):
                        val_vars.add(elts[1].id)
                    if isinstance(elts[-1], ast.Name):
                        test_vars[elts[-1].id] = f"random_split@line{lineno}"
        elif isinstance(assign_value, ast.Subscript):
            # Detect manual slice splitting of pre-split tainted var: `X_test = X_aug[800:]`
            if len(assign_targets) == 1 and _TEST_VAR_RE.search(assign_targets[0]):
                base_names = _collect_names(assign_value.value)
                if any(n in pre_split_tainted for n in base_names):
                    _record_split_hit("slice_split", lineno, base_names, check_all_pending=True)
                    split_seen_line = split_seen_line or lineno
                    test_vars[assign_targets[0]] = f"slice@line{lineno}"
            elif len(assign_targets) == 1 and _TRAIN_VAR_RE.search(assign_targets[0]):
                train_vars.add(assign_targets[0])

    return assign_targets, split_seen_line


def _aicv001_inspect_direct_calls(
    stmt: ast.stmt,
    lineno: int,
    assign_targets: list[str],
    *,
    doc: CodeDocument,
    _emit: Any,
    parent_map: dict[ast.AST, ast.AST],
    splitter_vars: set[str],
    _record_split_hit: Any,
    oversamplers: dict[str, str],
    vectorizers: dict[str, str],
    tokenizers: dict[str, str],
    embeddings: dict[str, str],
    aug_objects: dict[str, str],
    pre_split_tainted: dict[str, tuple[str, str, int]],
    fitted_pre_split_objs: dict[str, tuple[str, str, str, int]],
    pending_corpus_fits: list[tuple[str, str, str, int, set[str]]],
    train_vars: set[str],
    test_vars: dict[str, str],
    val_vars: set[str],
    split_seen_line: int | None,
    in_cv_loop: bool,
) -> int | None:
    # Inspect all direct calls in this statement
    for call in _direct_calls_in_stmt(stmt):
        cname = _get_call_name(call)
        cline = getattr(call, "lineno", lineno)
        if _is_inside_pipeline(parent_map, call):
            continue

        # Determine receiver class if attribute call
        recv_name = ""
        recv_cls = ""
        recv_kind = ""
        if isinstance(call.func, ast.Attribute):
            rv = call.func.value
            if isinstance(rv, ast.Name):
                recv_name = rv.id
                if recv_name in oversamplers:
                    recv_cls, recv_kind = oversamplers[recv_name], "oversampling"
                elif recv_name in vectorizers:
                    recv_cls, recv_kind = vectorizers[recv_name], "vectorizer"
                elif recv_name in tokenizers:
                    recv_cls, recv_kind = tokenizers[recv_name], "tokenizer"
                elif recv_name in embeddings:
                    recv_cls, recv_kind = embeddings[recv_name], "embedding"
                elif recv_name in _TOKENIZER_TRAIN_CLASSES:
                    recv_cls, recv_kind = recv_name, "tokenizer"
                elif recv_name in aug_objects and aug_objects[recv_name] == "ImageDataGenerator":
                    recv_cls, recv_kind = "ImageDataGenerator", "augmentation"
            elif isinstance(rv, ast.Call):
                inner_c = _get_call_name(rv)
                if inner_c in _OVERSAMPLER_CLASSES:
                    recv_cls, recv_kind = inner_c, "oversampling"
                elif inner_c in _VECTORIZER_CLASSES:
                    recv_cls, recv_kind = inner_c, "vectorizer"
                elif inner_c in _TOKENIZER_TRAIN_CLASSES:
                    recv_cls, recv_kind = inner_c, "tokenizer"
                elif inner_c in _EMBEDDING_CLASSES:
                    recv_cls, recv_kind = inner_c, "embedding"
                elif inner_c == "ImageDataGenerator":
                    recv_cls, recv_kind = inner_c, "augmentation"

        # A. Oversampler / Vectorizer / ImageDataGenerator `.fit`, `.fit_transform`, `.fit_resample`, `.transform`
        if recv_kind in ("oversampling", "vectorizer", "augmentation") and cname in (
            "fit",
            "fit_transform",
            "fit_resample",
            "transform",
        ):
            arg0 = call.args[0] if call.args else None
            arg0_test = _expr_references_test(arg0, test_vars, train_vars, val_vars) if arg0 is not None else []
            arg0_train = _expr_references_train(arg0, train_vars) if arg0 is not None else False
            arg0_names = _collect_names(arg0) if arg0 is not None else set()

            if cname in ("fit", "fit_transform", "fit_resample"):
                if arg0_test and not arg0_train:
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"`{recv_cls}.{cname}()` called directly on test split",
                        (
                            f"`{recv_cls}.{cname}()` is fitted directly on test-tainted variable(s) "
                            f"{', '.join(arg0_test)}, leaking test distribution/vocabulary."
                        ),
                        cline,
                        {
                            "leakage_type": f"direct_test_{recv_kind}_fit",
                            "operator": recv_cls,
                            "method": cname,
                            "test_vars": arg0_test,
                        },
                    )
                elif split_seen_line is None and not arg0_train and not in_cv_loop:
                    for t in assign_targets:
                        pre_split_tainted[t] = (recv_kind, recv_cls, cline)
                    if cname == "fit":
                        if recv_name:
                            fitted_pre_split_objs[recv_name] = (
                                recv_kind,
                                recv_cls,
                                ",".join(sorted(arg0_names)) or "full_data",
                                cline,
                            )
                            if recv_cls == "ImageDataGenerator":
                                pending_corpus_fits.append(
                                    (recv_kind, recv_cls, ",".join(sorted(arg0_names)) or "full_data", cline, arg0_names)
                                )
                        else:
                            pending_corpus_fits.append(
                                (recv_kind, recv_cls, ",".join(sorted(arg0_names)) or "full_data", cline, arg0_names)
                            )
                    elif not assign_targets:
                        pending_corpus_fits.append(
                            (recv_kind, recv_cls, ",".join(sorted(arg0_names)) or "full_data", cline, arg0_names)
                        )
            elif cname == "transform" and recv_name in fitted_pre_split_objs:
                f_kind, f_cls, f_arg, f_line = fitted_pre_split_objs[recv_name]
                if arg0_train or arg0_test:
                    prio = "P0" if f_cls != "HashingVectorizer" else "P1"
                    _emit(
                        "CRITICAL",
                        prio,
                        f"Pre-split `{f_cls}.fit()` on full corpus before split",
                        (
                            f"`{f_cls}.fit({f_arg})` at {doc.format_location(f_line)} was fitted "
                            f"before splitting and applied via `.transform()` at {doc.format_location(cline)}."
                        ),
                        cline,
                        {
                            "leakage_type": f"presplit_{f_kind}",
                            "operator": f_cls,
                            "fit_line": f_line,
                            "fit_arg": f_arg,
                        },
                    )
                else:
                    for t in assign_targets:
                        pre_split_tainted[t] = (f_kind, f_cls, f_line)

        # B. Tokenizer / Vocab / SentencePiece / Gensim training calls
        is_tok_fit = (
            cname in ("fit_on_texts", "fit_on_sequences", "adapt", "build_vocab", "train_from_iterator", "train_new_from_iterator")
            or (recv_kind == "tokenizer" and cname in ("train", "Train"))
            or (recv_kind == "embedding" and cname in ("build_vocab", "train"))
            or (
                isinstance(call.func, ast.Attribute)
                and cname in ("train", "Train")
                and "sentencepiece" in _get_full_attr_name(call.func.value).lower()
            )
        )
        if is_tok_fit:
            arg_node = call.args[0] if call.args else call
            arg_test = _expr_references_test(arg_node, test_vars, train_vars, val_vars)
            arg_train = _expr_references_train(arg_node, train_vars)
            op_lbl = f"{recv_cls or _get_full_attr_name(call.func.value) if isinstance(call.func, ast.Attribute) else ''}.{cname}".lstrip(".")
            if arg_test and not arg_train:
                _emit(
                    "CRITICAL",
                    "P0",
                    f"Tokenizer/vocab `{op_lbl}()` fitted directly on test corpus",
                    f"`{op_lbl}()` is fitted on test-tainted variable(s) {', '.join(arg_test)}.",
                    cline,
                    {"leakage_type": "direct_test_tokenizer_fit", "operator": op_lbl, "test_vars": arg_test},
                )
            elif split_seen_line is None and not arg_train and not in_cv_loop:
                cnames = _collect_names(arg_node)
                pending_corpus_fits.append(
                    (recv_kind or "tokenizer", op_lbl, ", ".join(sorted(cnames)) or "corpus", cline, cnames)
                )
                if recv_name:
                    fitted_pre_split_objs[recv_name] = (
                        recv_kind or "tokenizer",
                        op_lbl,
                        ", ".join(sorted(cnames)) or "corpus",
                        cline,
                    )

        # C. Split / CV boundary calls
        is_hf_tts = cname == "train_test_split" and isinstance(call.func, ast.Attribute)
        if cname in _SPLIT_FUNCS or is_hf_tts:
            arg_names = _collect_names(call)
            _record_split_hit(cname, cline, arg_names, check_all_pending=True)
            split_seen_line = split_seen_line or cline
        elif cname == "split" and isinstance(call.func, ast.Attribute):
            rv_name = _get_full_attr_name(call.func.value)
            if rv_name in splitter_vars or re.search(
                r"(?:kf|kfold|skf|gkf|sgkf|cv|splitter|sss|gss|rkf|rskf)",
                rv_name,
                re.IGNORECASE,
            ):
                arg_names = _collect_names(call)
                _record_split_hit(f"{rv_name}.split", cline, arg_names, check_all_pending=True)
                split_seen_line = split_seen_line or cline

    return split_seen_line


def check_aicv001_code(doc: CodeDocument) -> list[Alert]:
    """Detect AICV-001: pre-split augmentation/oversampling & vectorizer/tokenizer leakage."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    # Collect splitter variables & check whether this file has any supervised split/CV
    splitter_vars: set[str] = set()
    for node in _walk_live_nodes(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _get_call_name(node.value) in _SPLIT_FUNCS:
                splitter_vars.update(_extract_assign_targets(node.targets))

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
        sub_k = str(evidence.get("leakage_type", ""))
        key = ("AICV-001", lineno, sub_k)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="AICV-001",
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
        oversamplers: dict[str, str],
        vectorizers: dict[str, str],
        tokenizers: dict[str, str],
        embeddings: dict[str, str],
        aug_objects: dict[str, str],
        pre_split_tainted: dict[str, tuple[str, str, int]],
        fitted_pre_split_objs: dict[str, tuple[str, str, str, int]],
        train_vars: set[str],
        test_vars: dict[str, str],
        val_vars: set[str],
        split_seen_line: int | None,
        in_cv_loop: bool = False,
        in_dataset_class: bool = False,
        in_train_batch_loop: bool = False,
    ) -> int | None:
        # Track global pre-split corpus-trained embedding/tokenizer calls in this block
        pending_corpus_fits: list[tuple[str, str, str, int, set[str]]] = []

        def _record_split_hit(
            split_name: str,
            split_line: int,
            arg_names: set[str],
            check_all_pending: bool = True,
        ) -> None:
            # 1. Direct variable flow from pre-split augmented/oversampled/vectorized data
            for vname in sorted(arg_names):
                if vname in pre_split_tainted:
                    kind, op_name, src_line = pre_split_tainted[vname]
                    if src_line < split_line:
                        sev = "CRITICAL"
                        prio = "P0" if op_name != "HashingVectorizer" else "P1"
                        _emit(
                            sev,
                            prio,
                            f"Pre-split {kind} (`{op_name}`) before `{split_name}`",
                            (
                                f"`{op_name}` at {doc.format_location(src_line)} produced `{vname}` on the "
                                f"full dataset before `{split_name}()` at {doc.format_location(split_line)}, "
                                f"leaking distributional statistics or augmented clones across splits."
                            ),
                            split_line,
                            {
                                "leakage_type": f"presplit_{kind}",
                                "operator": op_name,
                                "tainted_var": vname,
                                "op_line": src_line,
                                "split_func": split_name,
                                "split_line": split_line,
                            },
                        )
            # 2. Corpus-level tokenizer / vocab / embedding fits before split
            if check_all_pending:
                for kind, op_name, target_desc, fit_line, corpus_names in list(pending_corpus_fits):
                    if fit_line < split_line:
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Pre-split {kind} (`{op_name}`) fitted on full corpus before `{split_name}`",
                            (
                                f"`{op_name}` at {doc.format_location(fit_line)} was fitted on the full "
                                f"corpus ({target_desc}) prior to `{split_name}()` at {doc.format_location(split_line)}."
                            ),
                            split_line,
                            {
                                "leakage_type": f"presplit_{kind}",
                                "operator": op_name,
                                "corpus_vars": sorted(corpus_names)[:6],
                                "op_line": fit_line,
                                "split_func": split_name,
                                "split_line": split_line,
                            },
                        )
                        pending_corpus_fits.remove((kind, op_name, target_desc, fit_line, corpus_names))

        def _is_aug_call(call: ast.Call) -> str:
            cname = _get_call_name(call)
            full = _get_full_attr_name(call.func)
            if cname in _AUG_DIRECT_CALLS:
                # Ignore standard matrix/tensor `.transpose()` unless image/PIL context
                if cname == "transpose":
                    recv = _get_full_attr_name(call.func.value).lower() if isinstance(call.func, ast.Attribute) else ""
                    if not any(k in recv for k in ("img", "image", "pil", "pic", "photo")):
                        return ""
                return full or cname
            if isinstance(call.func, ast.Name) and call.func.id in aug_objects:
                if _EVAL_TRANSFORM_NAME_RE.search(call.func.id):
                    return ""
                return f"{call.func.id}({aug_objects[call.func.id]})"
            # Albumentations-style `transform(image=img)` or `aug(image=x)`
            kw_names = {kw.arg for kw in call.keywords if kw.arg}
            if "image" in kw_names and not _EVAL_TRANSFORM_NAME_RE.search(cname):
                if _AUG_FUNC_NAME_RE.search(cname) or cname in aug_objects:
                    return full or cname
            if isinstance(call.func, ast.Attribute) and cname in ("flow", "flow_from_directory", "fit"):
                recv_name = call.func.value.id if isinstance(call.func.value, ast.Name) else ""
                if recv_name in aug_objects and aug_objects[recv_name] == "ImageDataGenerator":
                    return f"ImageDataGenerator.{cname}"
            if cname in _AUG_PIPELINE_CTORS and call.args and cname != "Compose":
                # Direct functional call like `A.HorizontalFlip(p=1.0)(image=img)` handled via inner
                return ""
            return ""

        def _loop_performs_aug_expansion(loop_node: ast.For) -> tuple[str, set[str]]:
            """Check if a pre-split `for` loop creates augmented copies into a dataset container."""
            iter_names = _collect_names(loop_node.iter)
            if any(n in train_vars or _TRAIN_VAR_RE.search(n) or _TRAIN_LOADER_RE.search(n) for n in iter_names):
                return "", set()
            if _expr_has_split_subscript(loop_node.iter, "train"):
                return "", set()

            aug_op_found = ""
            expanded_containers: set[str] = set()
            for sub in ast.walk(loop_node):
                if isinstance(sub, ast.Call):
                    if not aug_op_found:
                        op = _is_aug_call(sub)
                        if op:
                            aug_op_found = op
                        elif isinstance(sub.func, ast.Call):
                            # Chained e.g. `A.HorizontalFlip(p=1.0)(image=img)`
                            inner_c = _get_call_name(sub.func)
                            if inner_c in _AUG_PIPELINE_CTORS:
                                aug_op_found = inner_c
                    # Container append / extend / add
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("append", "extend"):
                        if isinstance(sub.func.value, ast.Name):
                            expanded_containers.add(sub.func.value.id)
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, ast.Add) and isinstance(sub.target, ast.Name):
                    expanded_containers.add(sub.target.id)
            if aug_op_found and expanded_containers:
                return aug_op_found, expanded_containers
            return "", set()

        def _comp_performs_aug(expr: ast.expr) -> str:
            """Check list comprehension `[aug(image=x)['image'] for x in images]`."""
            if not isinstance(expr, ast.ListComp):
                return ""
            for gen in expr.generators:
                gnames = _collect_names(gen.iter)
                if any(n in train_vars or _TRAIN_VAR_RE.search(n) for n in gnames):
                    return ""
                if _expr_has_split_subscript(gen.iter, "train"):
                    return ""
            for sub in ast.walk(expr.elt):
                if isinstance(sub, ast.Call):
                    op = _is_aug_call(sub)
                    if op:
                        return op
                    if isinstance(sub.func, ast.Call) and _get_call_name(sub.func) in _AUG_PIPELINE_CTORS:
                        return _get_call_name(sub.func)
            return ""

        for stmt in stmts:
            # Skip dead branches (`if False:`)
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.orelse,
                        oversamplers=oversamplers,
                        vectorizers=vectorizers,
                        tokenizers=tokenizers,
                        embeddings=embeddings,
                        aug_objects=aug_objects,
                        pre_split_tainted=pre_split_tainted,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_cv_loop=in_cv_loop,
                        in_dataset_class=in_dataset_class,
                        in_train_batch_loop=in_train_batch_loop,
                    )
                    continue
                if _is_constant_true(stmt.test):
                    split_seen_line = _analyze_block(
                        stmt.body,
                        oversamplers=oversamplers,
                        vectorizers=vectorizers,
                        tokenizers=tokenizers,
                        embeddings=embeddings,
                        aug_objects=aug_objects,
                        pre_split_tainted=pre_split_tainted,
                        fitted_pre_split_objs=fitted_pre_split_objs,
                        train_vars=train_vars,
                        test_vars=test_vars,
                        val_vars=val_vars,
                        split_seen_line=split_seen_line,
                        in_cv_loop=in_cv_loop,
                        in_dataset_class=in_dataset_class,
                        in_train_batch_loop=in_train_batch_loop,
                    )
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Online training step / Dataset __getitem__ -> strictly allowed!
                fn_low = stmt.name.lower()
                is_online_fn = in_dataset_class or fn_low in (
                    "__getitem__",
                    "training_step",
                    "train_step",
                    "train_epoch",
                    "train_one_epoch",
                )
                fn_train = set(train_vars)
                fn_test = dict(test_vars)
                fn_val = set(val_vars)
                for a in stmt.args.args:
                    if _TRAIN_VAR_RE.search(a.arg):
                        fn_train.add(a.arg)
                    elif _TEST_VAR_RE.search(a.arg):
                        fn_test[a.arg] = f"arg:{a.arg}"
                    elif _VAL_VAR_RE.search(a.arg):
                        fn_val.add(a.arg)
                _analyze_block(
                    stmt.body,
                    oversamplers=dict(oversamplers),
                    vectorizers=dict(vectorizers),
                    tokenizers=dict(tokenizers),
                    embeddings=dict(embeddings),
                    aug_objects=dict(aug_objects),
                    pre_split_tainted=dict(pre_split_tainted),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    train_vars=fn_train,
                    test_vars=fn_test,
                    val_vars=fn_val,
                    split_seen_line=None,
                    in_cv_loop=False,
                    in_dataset_class=is_online_fn,
                    in_train_batch_loop=is_online_fn,
                )
                continue

            if isinstance(stmt, ast.ClassDef):
                cls_is_ds = _is_dataset_class(stmt)
                _analyze_block(
                    stmt.body,
                    oversamplers=dict(oversamplers),
                    vectorizers=dict(vectorizers),
                    tokenizers=dict(tokenizers),
                    embeddings=dict(embeddings),
                    aug_objects=dict(aug_objects),
                    pre_split_tainted=dict(pre_split_tainted),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    train_vars=set(train_vars),
                    test_vars=dict(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=None,
                    in_cv_loop=False,
                    in_dataset_class=cls_is_ds,
                    in_train_batch_loop=False,
                )
                continue

            lineno = getattr(stmt, "lineno", 1)

            # Check pre-split augmentation loops
            if isinstance(stmt, ast.For):
                if _is_cv_split_loop(stmt, splitter_vars):
                    iter_names = _collect_names(stmt.iter)
                    _record_split_hit("cv.split", lineno, iter_names)
                    split_seen_line = split_seen_line or lineno
                    _analyze_block(
                        stmt.body,
                        oversamplers=dict(oversamplers),
                        vectorizers=dict(vectorizers),
                        tokenizers=dict(tokenizers),
                        embeddings=dict(embeddings),
                        aug_objects=dict(aug_objects),
                        pre_split_tainted=dict(pre_split_tainted),
                        fitted_pre_split_objs=dict(fitted_pre_split_objs),
                        train_vars=set(train_vars),
                        test_vars=dict(test_vars),
                        val_vars=set(val_vars),
                        split_seen_line=split_seen_line,
                        in_cv_loop=True,
                        in_dataset_class=in_dataset_class,
                        in_train_batch_loop=in_train_batch_loop,
                    )
                    continue

                iter_names = _collect_names(stmt.iter)
                loop_is_train_batch = in_train_batch_loop or any(
                    _TRAIN_LOADER_RE.search(n) for n in iter_names
                )
                if (
                    split_seen_line is None
                    and not in_cv_loop
                    and not in_dataset_class
                    and not loop_is_train_batch
                ):
                    aug_op, containers = _loop_performs_aug_expansion(stmt)
                    if aug_op and containers:
                        for cname_v in containers:
                            if not _TRAIN_VAR_RE.search(cname_v):
                                pre_split_tainted[cname_v] = ("augmentation", aug_op, lineno)
                _analyze_block(
                    stmt.body,
                    oversamplers=oversamplers,
                    vectorizers=vectorizers,
                    tokenizers=tokenizers,
                    embeddings=embeddings,
                    aug_objects=aug_objects,
                    pre_split_tainted=pre_split_tainted,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                    in_dataset_class=in_dataset_class,
                    in_train_batch_loop=loop_is_train_batch,
                )
                continue

            assign_targets, split_seen_line = _aicv001_handle_assign(
                stmt,
                lineno,
                _emit=_emit,
                parent_map=parent_map,
                _comp_performs_aug=_comp_performs_aug,
                _is_aug_call=_is_aug_call,
                _record_split_hit=_record_split_hit,
                oversamplers=oversamplers,
                vectorizers=vectorizers,
                tokenizers=tokenizers,
                embeddings=embeddings,
                aug_objects=aug_objects,
                pre_split_tainted=pre_split_tainted,
                pending_corpus_fits=pending_corpus_fits,
                train_vars=train_vars,
                test_vars=test_vars,
                val_vars=val_vars,
                split_seen_line=split_seen_line,
                in_cv_loop=in_cv_loop,
                in_dataset_class=in_dataset_class,
                in_train_batch_loop=in_train_batch_loop,
            )
            split_seen_line = _aicv001_inspect_direct_calls(
                stmt,
                lineno,
                assign_targets,
                doc=doc,
                _emit=_emit,
                parent_map=parent_map,
                splitter_vars=splitter_vars,
                _record_split_hit=_record_split_hit,
                oversamplers=oversamplers,
                vectorizers=vectorizers,
                tokenizers=tokenizers,
                embeddings=embeddings,
                aug_objects=aug_objects,
                pre_split_tainted=pre_split_tainted,
                fitted_pre_split_objs=fitted_pre_split_objs,
                pending_corpus_fits=pending_corpus_fits,
                train_vars=train_vars,
                test_vars=test_vars,
                val_vars=val_vars,
                split_seen_line=split_seen_line,
                in_cv_loop=in_cv_loop,
            )
            # Recurse into compound statements (If / With / Try / While)
            if isinstance(stmt, ast.If):
                s1 = _analyze_block(
                    stmt.body,
                    oversamplers=dict(oversamplers),
                    vectorizers=dict(vectorizers),
                    tokenizers=dict(tokenizers),
                    embeddings=dict(embeddings),
                    aug_objects=dict(aug_objects),
                    pre_split_tainted=dict(pre_split_tainted),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    train_vars=set(train_vars),
                    test_vars=dict(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                    in_dataset_class=in_dataset_class,
                    in_train_batch_loop=in_train_batch_loop,
                )
                s2 = _analyze_block(
                    stmt.orelse,
                    oversamplers=dict(oversamplers),
                    vectorizers=dict(vectorizers),
                    tokenizers=dict(tokenizers),
                    embeddings=dict(embeddings),
                    aug_objects=dict(aug_objects),
                    pre_split_tainted=dict(pre_split_tainted),
                    fitted_pre_split_objs=dict(fitted_pre_split_objs),
                    train_vars=set(train_vars),
                    test_vars=dict(test_vars),
                    val_vars=set(val_vars),
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                    in_dataset_class=in_dataset_class,
                    in_train_batch_loop=in_train_batch_loop,
                )
                split_seen_line = split_seen_line or s1 or s2
            elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.While)):
                split_seen_line = _analyze_block(
                    stmt.body,
                    oversamplers=oversamplers,
                    vectorizers=vectorizers,
                    tokenizers=tokenizers,
                    embeddings=embeddings,
                    aug_objects=aug_objects,
                    pre_split_tainted=pre_split_tainted,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                    in_dataset_class=in_dataset_class,
                    in_train_batch_loop=in_train_batch_loop,
                )
            elif isinstance(stmt, ast.Try):
                split_seen_line = _analyze_block(
                    stmt.body,
                    oversamplers=oversamplers,
                    vectorizers=vectorizers,
                    tokenizers=tokenizers,
                    embeddings=embeddings,
                    aug_objects=aug_objects,
                    pre_split_tainted=pre_split_tainted,
                    fitted_pre_split_objs=fitted_pre_split_objs,
                    train_vars=train_vars,
                    test_vars=test_vars,
                    val_vars=val_vars,
                    split_seen_line=split_seen_line,
                    in_cv_loop=in_cv_loop,
                    in_dataset_class=in_dataset_class,
                    in_train_batch_loop=in_train_batch_loop,
                )
                for h in stmt.handlers:
                    _analyze_block(
                        h.body,
                        oversamplers=dict(oversamplers),
                        vectorizers=dict(vectorizers),
                        tokenizers=dict(tokenizers),
                        embeddings=dict(embeddings),
                        aug_objects=dict(aug_objects),
                        pre_split_tainted=dict(pre_split_tainted),
                        fitted_pre_split_objs=dict(fitted_pre_split_objs),
                        train_vars=set(train_vars),
                        test_vars=dict(test_vars),
                        val_vars=set(val_vars),
                        split_seen_line=split_seen_line,
                        in_cv_loop=in_cv_loop,
                        in_dataset_class=in_dataset_class,
                        in_train_batch_loop=in_train_batch_loop,
                    )

        return split_seen_line

    _analyze_block(
        tree.body,
        oversamplers={},
        vectorizers={},
        tokenizers={},
        embeddings={},
        aug_objects={},
        pre_split_tainted={},
        fitted_pre_split_objs={},
        train_vars=set(),
        test_vars={},
        val_vars=set(),
        split_seen_line=None,
    )
    _check_stochastic_aug_on_test_dataset(tree, doc, _emit)
    return alerts
