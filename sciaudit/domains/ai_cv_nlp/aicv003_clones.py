"""Modular domain submodule `ai_cv_nlp.aicv003_clones` (SciAudit v1.0)."""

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
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    Sequence,
    TableData,
    _NA_TOKENS,
    _ast_pair_train_test_tables,
    _ast_stem_key,
    _norm_header,
    json,
    math,
    partial,
    re,
)


# =============================================================================
# 4. AICV-003: Cross-Split Sample/Text/Image-Path Duplicates & Label Conflicts
# =============================================================================

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|discovery)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train)$",
    re.IGNORECASE,
)
_FOLD_COL_RE = re.compile(r"^(?:fold|cv_?fold|kfold|split_?fold)$", re.IGNORECASE)
_TRAIN_VAL_TOKENS: frozenset[str] = frozenset({"train", "training", "tr", "fit"})
_TEST_VAL_TOKENS: frozenset[str] = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"})
_VAL_VAL_TOKENS: frozenset[str] = frozenset({"val", "valid", "validation", "dev"})

_PATH_KEYS: tuple[str, ...] = (
    "image_path",
    "img_path",
    "filepath",
    "file_path",
    "filename",
    "file_name",
    "audio_path",
    "wav_path",
    "video_path",
    "frame_path",
)

_ID_KEYS: tuple[str, ...] = (
    "img_id",
    "image_id",
    "sample_id",
    "example_id",
    "item_id",
    "utterance_id",
    "doc_id",
    "document_id",
    "coco_id",
    "uid",
)

_TEXT_KEYS: tuple[str, ...] = (
    "text",
    "sentence",
    "sentence1",
    "sentence2",
    "premise",
    "hypothesis",
    "prompt",
    "question",
    "utterance",
    "transcript",
    "document",
    "input_text",
    "input",
    "review",
    "comment",
    "tweet",
    "article",
    "passage",
    "context",
    "caption",
    "query",
    "source_text",
)

_PROMPT_TEMPLATE_KEYS: frozenset[str] = frozenset({"prompt", "instruction", "system_prompt", "template"})
_CONTENT_COMPANION_KEYS: frozenset[str] = frozenset(
    {"input", "input_text", "context", "text", "sentence", "passage", "document", "question", "hypothesis", "image_path", "img_path", "audio_path", "wav_path"}
)

_LABEL_KEYS: frozenset[str] = frozenset(
    {
        "label",
        "labels",
        "target",
        "class",
        "class_id",
        "category",
        "category_id",
        "y",
        "answer",
        "gold",
        "gold_label",
        "sentiment",
        "intent",
        "output",
        "response",
        "completion",
        "ground_truth",
        "y_true",
    }
)

_SEQUENTIAL_STEM_RE = re.compile(r"^(?:[a-z]{0,8}[_\-]?)?0*(\d+)$", re.IGNORECASE)


_stem_key = partial(_ast_stem_key, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


def _canonicalize_path_full(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    norm = s.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = re.sub(r"/+", "/", norm).strip("/")
    if not norm:
        return None
    return norm.lower()


def _canonicalize_path_basename(full_norm: str) -> tuple[str, str]:
    """Return (parent_dir, basename) from a normalized lowercase path."""
    if "/" in full_norm:
        parent, base = full_norm.rsplit("/", 1)
        return parent, base
    return "", full_norm


def _is_sequential_counter_set(stems: set[str]) -> bool:
    """Return True if stems look like independent per-split sequential counters (0..N, img_1..img_N)."""
    if len(stems) < 3:
        return False
    nums: list[int] = []
    for st in stems:
        m = _SEQUENTIAL_STEM_RE.match(st)
        if not m:
            return False
        nums.append(int(m.group(1)))
    lo, hi = min(nums), max(nums)
    # Contiguous/dense integers starting near 0 or 1
    return lo <= 2 and (hi - lo) <= max(len(nums) * 2, 10)


def _canonicalize_text(val: Any, min_chars: int = 12, min_words: int = 3) -> str | None:
    if val is None or isinstance(val, (bool, int, float)):
        return None
    s = re.sub(r"\s+", " ", str(val).strip().lower())
    if not s or s in _NA_TOKENS:
        return None
    if len(s) < min_chars:
        return None
    if len(s.split()) < min_words:
        return None
    return s


def _canonicalize_id(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return str(val)
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    return s.lower()


def _canonicalize_label(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    s = re.sub(r"\s+", " ", str(val).strip().lower())
    if not s or s in _NA_TOKENS:
        return None
    return s


def _is_reset_integer_index(tr_vals: set[str], te_vals: set[str]) -> bool:
    """Return True if both train and test IDs are reset 0..N-1 or 1..N contiguous integers."""
    if len(tr_vals) < 3 or len(te_vals) < 3:
        return False
    try:
        tr_ints = sorted(int(v) for v in tr_vals)
        te_ints = sorted(int(v) for v in te_vals)
    except ValueError:
        return False
    tr_ok = tr_ints[0] in (0, 1) and (tr_ints[-1] - tr_ints[0] + 1) == len(tr_ints)
    te_ok = te_ints[0] in (0, 1) and (te_ints[-1] - te_ints[0] + 1) == len(te_ints)
    return tr_ok and te_ok


def _read_jsonl_as_table(
    path: Path,
    *,
    max_bytes: int = 25 * 1024 * 1024,
    max_rows: int = 100_000,
) -> TableData | None:
    """Pure-stdlib streaming JSONL/NDJSON loader into TableData with safe size & row caps."""
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        records: list[dict[str, Any]] = []
        headers_order: list[str] = []
        headers_seen: set[str] = set()
        with path.open("r", encoding="utf-8-sig", errors="ignore") as fh:
            for line_idx, raw_line in enumerate(fh):
                if line_idx >= max_rows:
                    break
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                flat: dict[str, Any] = {}
                for k, v in obj.items():
                    ks = str(k)
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        flat[ks] = v
                    elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                        # Chat/messages JSONL: concatenate role:content into text field
                        parts = [
                            f"{m.get('role', '')}: {m.get('content', '')}"
                            for m in v
                            if isinstance(m.get("content"), str)
                        ]
                        if parts:
                            flat[ks] = " || ".join(parts)
                if not flat:
                    continue
                for k in flat:
                    if k not in headers_seen:
                        headers_seen.add(k)
                        headers_order.append(k)
                records.append(flat)
        if not records or not headers_order:
            return None
        rows = [[rec.get(h) for h in headers_order] for rec in records]
        return TableData(
            name=path.stem,
            headers=headers_order,
            rows=rows,
            raw_rows=[],
            source_file=str(path),
            sheet_base_name=path.stem,
        )
    except Exception:
        return None


_pair_train_test_tables = partial(_ast_pair_train_test_tables, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


def _split_single_table(table: TableData) -> list[tuple[TableData, TableData, str]]:
    """Partition a single table by `split` column OR `fold` column into comparable split pairs."""
    if not table.headers or len(table.rows) < 4:
        return []
    split_j: int | None = None
    fold_j: int | None = None
    for j, h in enumerate(table.headers):
        hs = h.strip()
        if split_j is None and _SPLIT_COL_RE.match(hs):
            split_j = j
        elif fold_j is None and _FOLD_COL_RE.match(hs):
            fold_j = j

    if split_j is not None:
        col = table.headers[split_j]
        col_low = col.strip().lower()
        tr_rows: list[list[Any]] = []
        te_rows: list[list[Any]] = []
        va_rows: list[list[Any]] = []
        for row in table.rows:
            if split_j >= len(row) or row[split_j] is None:
                continue
            v = row[split_j]
            if isinstance(v, bool):
                is_te = v if "test" in col_low else (not v)
                (te_rows if is_te else tr_rows).append(row)
                continue
            if isinstance(v, (int, float)) and v in (0, 1) and ("test" in col_low or "train" in col_low):
                is_te = (int(v) == 1) if "test" in col_low else (int(v) == 0)
                (te_rows if is_te else tr_rows).append(row)
                continue
            tok = _norm_header(str(v))
            if tok in _TRAIN_VAL_TOKENS:
                tr_rows.append(row)
            elif tok in _TEST_VAL_TOKENS:
                te_rows.append(row)
            elif tok in _VAL_VAL_TOKENS:
                va_rows.append(row)
        eval_rows = te_rows if te_rows else va_rows
        eval_lbl = "test" if te_rows else "val"
        if tr_rows and eval_rows:
            return [
                (
                    TableData(f"{table.name}[{col}=train]", list(table.headers), tr_rows, [], table.source_file),
                    TableData(f"{table.name}[{col}={eval_lbl}]", list(table.headers), eval_rows, [], table.source_file),
                    col,
                )
            ]

    if fold_j is not None:
        col = table.headers[fold_j]
        by_fold: dict[str, list[list[Any]]] = {}
        for row in table.rows:
            if fold_j < len(row) and row[fold_j] is not None:
                fk = str(row[fold_j]).strip()
                if fk and fk.lower() not in _NA_TOKENS:
                    by_fold.setdefault(fk, []).append(row)
        if 2 <= len(by_fold) <= 20:
            # Check fold 0 vs rest (and pairwise via union: each fold vs union of other folds -> fastest & exact!)
            fold_keys = sorted(by_fold.keys())
            out: list[tuple[TableData, TableData, str]] = []
            for idx_f, fk in enumerate(fold_keys):
                rest_rows: list[list[Any]] = []
                for j_f in range(idx_f + 1, len(fold_keys)):
                    rest_rows.extend(by_fold[fold_keys[j_f]])
                if rest_rows:
                    out.append(
                        (
                            TableData(f"{table.name}[{col}={fk}]", list(table.headers), by_fold[fk], [], table.source_file),
                            TableData(f"{table.name}[{col}!={fk}]", list(table.headers), rest_rows, [], table.source_file),
                            col,
                        )
                    )
            return out
    return []


def audit_aicv_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    file_label: str | None = None,
) -> list[Alert]:
    """Audit paired `(train_table, test_table)` for AICV-003 cross-split duplicates & label conflicts."""
    if not train_table.rows or not test_table.rows:
        return []

    tr_map = {_norm_header(h): (j, h) for j, h in enumerate(train_table.headers)}
    te_map = {_norm_header(h): (j, h) for j, h in enumerate(test_table.headers)}

    f_lbl = file_label or train_table.source_file or train_table.name
    if file_label is None and test_table.source_file and test_table.source_file != train_table.source_file:
        f_lbl = f"{train_table.source_file} | {test_table.source_file}"
    loc_base = f"train='{train_table.name}' vs test='{test_table.name}'"

    # Find optional label column for cross-split label-conflict detection
    lbl_col: tuple[int, int, str] | None = None
    for lk in sorted(_LABEL_KEYS):
        if lk in tr_map and lk in te_map:
            lbl_col = (tr_map[lk][0], te_map[lk][0], tr_map[lk][1])
            break

    # Determine if train split itself is multi-label per key (e.g. COCO multi-box per image_id)
    def _build_key_label_map(
        rows: list[list[Any]],
        key_fn: Any,
        lbl_j: int | None,
    ) -> tuple[dict[str, set[str]], int]:
        kmap: dict[str, set[str]] = {}
        valid_rows = 0
        for row in rows:
            k = key_fn(row)
            if k is None:
                continue
            valid_rows += 1
            s = kmap.setdefault(k, set())
            if lbl_j is not None and lbl_j < len(row):
                lv = _canonicalize_label(row[lbl_j])
                if lv is not None:
                    s.add(lv)
        return kmap, valid_rows

    def _is_single_label_in_train(kmap: dict[str, set[str]]) -> bool:
        multi = sum(1 for v in kmap.values() if len(v) > 1)
        total = max(len(kmap), 1)
        return (multi / total) < 0.05 and multi <= 1

    alerts: list[Alert] = []
    content_overlap_checked = False
    content_had_overlap = False

    def _emit_dup_and_conflict(
        col_display: str,
        key_kind: str,
        tr_kmap: dict[str, set[str]],
        te_kmap: dict[str, set[str]],
        te_valid: int,
        te_rows_matching: int,
    ) -> None:
        shared = set(tr_kmap.keys()) & set(te_kmap.keys())
        if not shared or te_valid == 0:
            return
        leak_frac = te_rows_matching / float(te_valid)

        # Check cross-split label conflicts (strictly guarded against multi-box/multi-label tables!)
        conflicts: list[str] = []
        if lbl_col is not None and _is_single_label_in_train(tr_kmap):
            for k in sorted(shared):
                tr_l = tr_kmap[k]
                te_l = te_kmap[k]
                if len(tr_l) == 1 and len(te_l) == 1 and tr_l != te_l:
                    conflicts.append(k)

        if conflicts:
            alerts.append(
                Alert(
                    rule_id="AICV-003",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Cross-split conflicting-label clones on `{col_display}`",
                    message=(
                        f"{len(conflicts)} identical `{col_display}` sample(s) appear in both train and test "
                        f"splits with contradictory `{lbl_col[2]}` labels (plus {len(shared)} total shared keys, "
                        f"{te_rows_matching}/{te_valid} [{leak_frac:.1%}] test rows)."
                    ),
                    file=f_lbl,
                    location=f"{loc_base} col '{col_display}'",
                    evidence={
                        "leakage_type": "cross_split_conflicting_label_clones",
                        "key_kind": key_kind,
                        "column": col_display,
                        "n_shared_keys": len(shared),
                        "n_conflicting_keys": len(conflicts),
                        "n_leaked_test_rows": te_rows_matching,
                        "n_test_rows": te_valid,
                        "test_leak_fraction": round(leak_frac, 6),
                        "sample_keys": [k[:80] for k in sorted(conflicts)[:5]],
                    },
                )
            )
            return

        sev = "CRITICAL" if (len(shared) >= 3 or leak_frac >= 0.02) else "HIGH"
        prio = "P0" if sev == "CRITICAL" else "P1"
        alerts.append(
            Alert(
                rule_id="AICV-003",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity=sev,  # type: ignore[arg-type]
                priority=prio,  # type: ignore[arg-type]
                title=f"Cross-split {key_kind} duplicate leakage on `{col_display}`",
                message=(
                    f"{len(shared)} unique `{col_display}` value(s) overlap between train and test splits, "
                    f"contaminating {te_rows_matching}/{te_valid} ({leak_frac:.1%}) test rows."
                ),
                file=f_lbl,
                location=f"{loc_base} col '{col_display}'",
                evidence={
                    "leakage_type": f"cross_split_{key_kind}_duplicates",
                    "key_kind": key_kind,
                    "column": col_display,
                    "n_shared_keys": len(shared),
                    "n_leaked_test_rows": te_rows_matching,
                    "n_test_rows": te_valid,
                    "test_leak_fraction": round(leak_frac, 6),
                    "sample_keys": [k[:80] for k in sorted(shared)[:5]],
                },
            )
        )

    # 1. Check Path keys (normalized path + guarded high-entropy basename match)
    for pk in _PATH_KEYS:
        if pk not in tr_map or pk not in te_map:
            continue
        tr_j, col_hdr = tr_map[pk]
        te_j, _ = te_map[pk]
        content_overlap_checked = True

        tr_kmap, _ = _build_key_label_map(
            train_table.rows,
            lambda r, j=tr_j: _canonicalize_path_full(r[j]) if j < len(r) else None,
            lbl_col[0] if lbl_col else None,
        )
        te_kmap, te_valid = _build_key_label_map(
            test_table.rows,
            lambda r, j=te_j: _canonicalize_path_full(r[j]) if j < len(r) else None,
            lbl_col[1] if lbl_col else None,
        )
        shared_full = set(tr_kmap.keys()) & set(te_kmap.keys())
        if shared_full:
            content_had_overlap = True
            te_match = sum(
                1 for r in test_table.rows
                if te_j < len(r) and _canonicalize_path_full(r[te_j]) in shared_full
            )
            _emit_dup_and_conflict(col_hdr, "image_or_media_path", tr_kmap, te_kmap, te_valid, te_match)
            continue

        # Basename check across distinct split directories (guarded against sequential `001.jpg` counters!)
        tr_bases: dict[str, set[str]] = {}
        te_bases: dict[str, set[str]] = {}
        tr_stems: set[str] = set()
        te_stems: set[str] = set()
        for k, lv in tr_kmap.items():
            _, b = _canonicalize_path_basename(k)
            st = b.rsplit(".", 1)[0] if "." in b else b
            tr_stems.add(st)
            tr_bases.setdefault(b, set()).update(lv)
        for k, lv in te_kmap.items():
            _, b = _canonicalize_path_basename(k)
            st = b.rsplit(".", 1)[0] if "." in b else b
            te_stems.add(st)
            te_bases.setdefault(b, set()).update(lv)

        if not (_is_sequential_counter_set(tr_stems) and _is_sequential_counter_set(te_stems)):
            # Require meaningful non-sequential stems for cross-directory basename matches
            shared_b = {
                b for b in (set(tr_bases.keys()) & set(te_bases.keys()))
                if len(b.rsplit(".", 1)[0]) >= 6 and not _SEQUENTIAL_STEM_RE.match(b.rsplit(".", 1)[0])
            }
            if shared_b:
                content_had_overlap = True
                te_match = sum(
                    1 for r in test_table.rows
                    if te_j < len(r)
                    and (fp := _canonicalize_path_full(r[te_j])) is not None
                    and _canonicalize_path_basename(fp)[1] in shared_b
                )
                tr_sub = {b: tr_bases[b] for b in shared_b}
                te_sub = {b: te_bases[b] for b in shared_b}
                _emit_dup_and_conflict(col_hdr, "image_or_media_path", tr_sub, te_sub, te_valid, te_match)

    # 2. Check Composite NLP pairs first (prompt+input, premise+hypothesis, context+question)
    handled_text_cols: set[str] = set()
    composite_pairs: list[tuple[str, str]] = [
        ("premise", "hypothesis"),
        ("context", "question"),
        ("sentence1", "sentence2"),
    ]
    for pt_key in sorted(_PROMPT_TEMPLATE_KEYS):
        if pt_key in tr_map and pt_key in te_map:
            companions = [ck for ck in sorted(_CONTENT_COMPANION_KEYS) if ck in tr_map and ck in te_map and ck != pt_key]
            if companions:
                composite_pairs.append((pt_key, companions[0]))

    for k1, k2 in composite_pairs:
        if k1 in tr_map and k1 in te_map and k2 in tr_map and k2 in te_map:
            tr_j1, h1 = tr_map[k1]
            tr_j2, h2 = tr_map[k2]
            te_j1, _ = te_map[k1]
            te_j2, _ = te_map[k2]
            handled_text_cols.add(k1)
            if k1 in _PROMPT_TEMPLATE_KEYS or (k1, k2) in (("premise", "hypothesis"), ("context", "question"), ("sentence1", "sentence2")):
                handled_text_cols.add(k2)
            content_overlap_checked = True

            def _pair_key(row: list[Any], j1: int, j2: int) -> str | None:
                if j1 >= len(row) or j2 >= len(row):
                    return None
                s1 = re.sub(r"\s+", " ", str(row[j1] or "").strip().lower())
                s2 = re.sub(r"\s+", " ", str(row[j2] or "").strip().lower())
                if not s1 or not s2 or s1 in _NA_TOKENS or s2 in _NA_TOKENS:
                    return None
                comb = f"{s1} || {s2}"
                if len(comb) < 16:
                    return None
                return comb

            tr_kmap, _ = _build_key_label_map(
                train_table.rows,
                lambda r, a=tr_j1, b=tr_j2: _pair_key(r, a, b),
                lbl_col[0] if lbl_col else None,
            )
            te_kmap, te_valid = _build_key_label_map(
                test_table.rows,
                lambda r, a=te_j1, b=te_j2: _pair_key(r, a, b),
                lbl_col[1] if lbl_col else None,
            )
            shared_p = set(tr_kmap.keys()) & set(te_kmap.keys())
            if shared_p:
                content_had_overlap = True
                te_match = sum(1 for r in test_table.rows if _pair_key(r, te_j1, te_j2) in shared_p)
                _emit_dup_and_conflict(f"{h1}+{h2}", "text_pair", tr_kmap, te_kmap, te_valid, te_match)

    # 3. Check individual Text columns (excluding already-handled composite pairs & prompt templates)
    for tk in _TEXT_KEYS:
        if tk in handled_text_cols or tk not in tr_map or tk not in te_map:
            continue
        tr_j, col_hdr = tr_map[tk]
        te_j, _ = te_map[tk]
        content_overlap_checked = True

        tr_kmap, tr_valid = _build_key_label_map(
            train_table.rows,
            lambda r, j=tr_j: _canonicalize_text(r[j]) if j < len(r) else None,
            lbl_col[0] if lbl_col else None,
        )
        te_kmap, te_valid = _build_key_label_map(
            test_table.rows,
            lambda r, j=te_j: _canonicalize_text(r[j]) if j < len(r) else None,
            lbl_col[1] if lbl_col else None,
        )
        if not tr_kmap or not te_kmap:
            continue
        # Guard against low-cardinality boilerplate/category columns (e.g. fixed prompt strings!)
        n_uniq_all = len(set(tr_kmap.keys()) | set(te_kmap.keys()))
        total_valid = tr_valid + te_valid
        if n_uniq_all <= 20 and (n_uniq_all / max(total_valid, 1)) < 0.25:
            continue
        shared_t = set(tr_kmap.keys()) & set(te_kmap.keys())
        if shared_t:
            content_had_overlap = True
            te_match = sum(
                1 for r in test_table.rows
                if te_j < len(r) and _canonicalize_text(r[te_j]) in shared_t
            )
            _emit_dup_and_conflict(col_hdr, "text", tr_kmap, te_kmap, te_valid, te_match)

    # 4. Check Sample/Image/Doc ID keys (guarded against reset 0..N-1 integer indices!)
    for ik in _ID_KEYS:
        if ik not in tr_map or ik not in te_map:
            continue
        tr_j, col_hdr = tr_map[ik]
        te_j, _ = te_map[ik]
        tr_kmap, tr_valid = _build_key_label_map(
            train_table.rows,
            lambda r, j=tr_j: _canonicalize_id(r[j]) if j < len(r) else None,
            lbl_col[0] if lbl_col else None,
        )
        te_kmap, te_valid = _build_key_label_map(
            test_table.rows,
            lambda r, j=te_j: _canonicalize_id(r[j]) if j < len(r) else None,
            lbl_col[1] if lbl_col else None,
        )
        if not tr_kmap or not te_kmap:
            continue
        # Guard: if both train and test have reset 0..N-1 / 1..N integers AND content had ZERO overlap -> 0 FP!
        if content_overlap_checked and not content_had_overlap and _is_reset_integer_index(set(tr_kmap.keys()), set(te_kmap.keys())):
            continue
        # Guard: low-cardinality ID columns (<=2 unique values)
        if len(set(tr_kmap.keys()) | set(te_kmap.keys())) <= 2 and te_valid >= 10:
            continue
        shared_i = set(tr_kmap.keys()) & set(te_kmap.keys())
        if shared_i:
            te_match = sum(
                1 for r in test_table.rows
                if te_j < len(r) and _canonicalize_id(r[te_j]) in shared_i
            )
            _emit_dup_and_conflict(col_hdr, "sample_id", tr_kmap, te_kmap, te_valid, te_match)

    return alerts


def check_aicv003_tabular(
    tables: Sequence[TableData],
    *,
    all_files: Sequence[Path] | None = None,
) -> list[Alert]:
    """Run AICV-003 across CSV/TSV/XLSX tables AND `.jsonl`/`.ndjson` files."""
    combined_tables: list[TableData] = list(tables)

    if all_files:
        for p in all_files:
            if p.suffix.lower() in (".jsonl", ".ndjson"):
                tbl = _read_jsonl_as_table(p)
                if tbl is not None:
                    combined_tables.append(tbl)

    alerts: list[Alert] = []

    # 1. Paired train/test tables (CSV/TSV/XLSX sheets + JSONL pairs)
    for tr_tbl, te_tbl in _pair_train_test_tables(combined_tables):
        alerts.extend(audit_aicv_split_tables(tr_tbl, te_tbl))

    # 2. Single-table `split` / `fold` column tables
    for tbl in combined_tables:
        for tr_sub, te_sub, _ in _split_single_table(tbl):
            sub_alerts = audit_aicv_split_tables(tr_sub, te_sub, file_label=tbl.source_file or tbl.name)
            alerts.extend(sub_alerts)
            if sub_alerts:
                break  # Avoid duplicate per-fold alerts on the same single table

    return alerts
