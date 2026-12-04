"""Shared Python AST, Tabular Split, and R-Script Forensic Utilities (sciaudit.core.ast_utils).

Pure Python Standard Library ONLY. Centralizes the common static-analysis primitives
shared across SciAudit's seven domain plugins so bug fixes and AST edge-case
improvements apply once rather than being duplicated across domain modules.
"""

from __future__ import annotations

import ast
import math
import os
import re
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..types import TableData

DEFAULT_PIPELINE_WRAPPERS: frozenset[str] = frozenset(
    {
        "Pipeline",
        "make_pipeline",
        "ImbPipeline",
        "ColumnTransformer",
        "make_column_transformer",
        "FeatureUnion",
        "make_union",
        "TransformedTargetRegressor",
    }
)

DEFAULT_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing"}
)

DEFAULT_EXCEL_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#div/0!", "#ref!", "#value!", "#name?", "#n/a", "#num!", "#null!"}
)

DEFAULT_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|discovery)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)

DEFAULT_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|prospective)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)

DEFAULT_TRAIN_VAL_TOKENS: frozenset[str] = frozenset(
    {"train", "training", "tr", "dev", "development", "fit"}
)
DEFAULT_TEST_VAL_TOKENS: frozenset[str] = frozenset(
    {"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"}
)
DEFAULT_VAL_VAL_TOKENS: frozenset[str] = frozenset({"val", "valid", "validation"})

DEFAULT_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train)$",
    re.IGNORECASE,
)

DEFAULT_R_DEAD_IF_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s*(?:\{|$)")
DEFAULT_R_DEAD_IF_INLINE_RE = re.compile(r"^\s*if\s*\(\s*(?:FALSE|F|0)\s*\)\s+[^\{\s]")
DEFAULT_R_CONTINUATION_END_RE = re.compile(r"(?:\+|-|\*|/|%>%|\|>|,|<-|=|~|\||&)\s*$")
DEFAULT_R_FOR_VAR_RE = re.compile(r"\bfor\s*\(\s*([A-Za-z_.][A-Za-z0-9_.]*)\s+in\b")


# ---------------------------------------------------------------------------
# Python AST Primitives
# ---------------------------------------------------------------------------


def get_call_name(node: ast.Call) -> str:
    """Return the unqualified callable name for an `ast.Call` node."""
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def get_full_attr_name(node: ast.AST) -> str:
    """Return dotted attribute chain (e.g. `sklearn.preprocessing.StandardScaler`)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = get_full_attr_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def collect_names(node: ast.AST) -> set[str]:
    """Collect all `ast.Name.id` identifiers inside an AST subtree."""
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def collect_names_and_attrs(node: ast.AST) -> set[str]:
    """Collect all `ast.Name.id` and `ast.Attribute.attr` tokens inside an AST subtree."""
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
    return out


def collect_names_attrs_strings(node: ast.AST, max_str_len: int = 160) -> set[str]:
    """Collect names, attributes, and short string constants inside an AST subtree."""
    out: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and len(sub.value) <= max_str_len:
            out.add(sub.value)
    return out


def extract_assign_targets(
    targets: Sequence[ast.expr],
    *,
    include_subscripts: bool = True,
    include_attrs: bool = True,
    full_attr_name: bool = False,
) -> list[str]:
    """Extract assigned target identifier names from assignment LHS expressions."""
    names: list[str] = []
    for t in targets:
        if isinstance(t, ast.Name):
            names.append(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            names.extend(
                extract_assign_targets(
                    t.elts,
                    include_subscripts=include_subscripts,
                    include_attrs=include_attrs,
                    full_attr_name=full_attr_name,
                )
            )
        elif include_subscripts and isinstance(t, ast.Subscript):
            base = t.value
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name):
                names.append(base.id)
        elif include_attrs and isinstance(t, ast.Attribute):
            full = get_full_attr_name(t)
            if full:
                names.append(full if full_attr_name else full.split(".", 1)[0])
        elif isinstance(t, ast.Starred) and isinstance(t.value, ast.Name):
            names.append(t.value.id)
    return names


def is_constant_false(node: ast.AST) -> bool:
    """Return True if `node` is a compile-time falsy constant (`False`, `0`, `None`)."""
    return isinstance(node, ast.Constant) and node.value in (False, 0, None)


def is_constant_true(node: ast.AST) -> bool:
    """Return True if `node` is a compile-time truthy constant (`True`, `1`)."""
    return isinstance(node, ast.Constant) and node.value in (True, 1)


def walk_live_nodes(tree: ast.AST) -> list[ast.AST]:
    """Walk Python AST nodes while skipping statically dead `if False:` / `if 0:` branches."""
    nodes: list[ast.AST] = []

    def _visit(node: ast.AST) -> None:
        nodes.append(node)
        if isinstance(node, ast.If):
            if is_constant_false(node.test):
                for s in node.orelse:
                    _visit(s)
                return
            if is_constant_true(node.test):
                for s in node.body:
                    _visit(s)
                return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return nodes


def is_inside_pipeline(
    parent_map: dict[ast.AST, ast.AST],
    node: ast.AST,
    pipeline_names: AbstractSet[str] = DEFAULT_PIPELINE_WRAPPERS,
) -> bool:
    """Return True if `node` is nested inside an sklearn/imblearn Pipeline wrapper call."""
    cur = parent_map.get(node)
    while cur is not None:
        if isinstance(cur, ast.Call) and get_call_name(cur) in pipeline_names:
            return True
        cur = parent_map.get(cur)
    return False


def direct_calls_in_stmt(stmt: ast.stmt) -> list[ast.Call]:
    """Return all `ast.Call` nodes directly owned by a single statement header/value."""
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


# ---------------------------------------------------------------------------
# Tabular, Split-Label & Scalar Primitives
# ---------------------------------------------------------------------------


def norm_header(h: str) -> str:
    """Normalize a tabular column header to lowercase underscore-separated snake_case."""
    return re.sub(r"[^a-z0-9]+", "_", h.strip().lower()).strip("_")


def stem_key(
    raw: str,
    *,
    train_name_re: re.Pattern[str] = DEFAULT_TRAIN_NAME_RE,
    test_name_re: re.Pattern[str] = DEFAULT_TEST_NAME_RE,
) -> str:
    """Strip train/test split tokens from a table/sheet stem to match sibling splits."""
    cleaned = train_name_re.sub("_", raw)
    cleaned = test_name_re.sub("_", cleaned)
    return re.sub(r"[^a-z0-9]+", "", cleaned.lower())


def classify_split_label(
    val: Any,
    *,
    train_tokens: AbstractSet[str] = DEFAULT_TRAIN_VAL_TOKENS,
    test_tokens: AbstractSet[str] = DEFAULT_TEST_VAL_TOKENS,
    val_tokens: AbstractSet[str] = DEFAULT_VAL_VAL_TOKENS,
) -> str | None:
    """Classify a scalar split-column cell into `'train'`, `'test'`, `'val'`, or `None`."""
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().lower()
    if s in train_tokens:
        return "train"
    if s in test_tokens:
        return "test"
    if s in val_tokens:
        return "val"
    return None


def raw_cell(
    table: TableData,
    r_idx: int,
    c_idx: int,
    *,
    fallback_to_rows: bool = True,
    strip_val: bool = False,
) -> str:
    """Safely extract raw string text of cell `(r_idx, c_idx)` from a `TableData`."""
    if r_idx < len(table.raw_rows) and c_idx < len(table.raw_rows[r_idx]):
        val = table.raw_rows[r_idx][c_idx]
        if strip_val:
            return str(val or "").strip()
        return str(val)
    if (
        fallback_to_rows
        and r_idx < len(table.rows)
        and c_idx < len(table.rows[r_idx])
        and table.rows[r_idx][c_idx] is not None
    ):
        s = str(table.rows[r_idx][c_idx])
        return s.strip() if strip_val else s
    return ""


def to_float_scalar(
    val: Any,
    *,
    na_tokens: AbstractSet[str] = DEFAULT_NA_TOKENS,
    error_tokens: AbstractSet[str] = DEFAULT_EXCEL_ERROR_TOKENS,
) -> float | None:
    """Parse a finite float scalar from numeric or `%`-suffixed string cells."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in na_tokens or s.lower() in error_tokens:
            return None
        s = s.rstrip("%").strip()
        if not s or s.lower() in na_tokens:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def pair_train_test_tables(
    tables: Sequence[TableData],
    *,
    train_name_re: re.Pattern[str] = DEFAULT_TRAIN_NAME_RE,
    test_name_re: re.Pattern[str] = DEFAULT_TEST_NAME_RE,
    key_fn: Callable[[TableData], str] | None = None,
) -> list[tuple[TableData, TableData]]:
    """Pair train and test/validation tables within the same directory by stem."""
    trains: list[TableData] = []
    tests: list[TableData] = []
    for t in tables:
        label = f"{Path(t.source_file).stem if t.source_file else ''} {t.name}"
        is_tr = bool(train_name_re.search(label))
        is_te = bool(test_name_re.search(label))
        if is_tr and not is_te:
            trains.append(t)
        elif is_te and not is_tr:
            tests.append(t)

    def _default_key(tbl: TableData) -> str:
        return stem_key(
            tbl.sheet_base_name or tbl.name,
            train_name_re=train_name_re,
            test_name_re=test_name_re,
        )

    kfn = key_fn or _default_key
    pairs: list[tuple[TableData, TableData]] = []
    used: set[tuple[int, int]] = set()
    for i, tr in enumerate(trains):
        tr_key = kfn(tr)
        tr_dir = str(Path(tr.source_file).parent) if tr.source_file else ""
        matched = False
        for j, te in enumerate(tests):
            te_dir = str(Path(te.source_file).parent) if te.source_file else ""
            if tr_dir == te_dir and tr_key == kfn(te):
                if (i, j) not in used:
                    pairs.append((tr, te))
                    used.add((i, j))
                    matched = True
        if not matched and len(trains) == 1:
            for j, te in enumerate(tests):
                te_dir = str(Path(te.source_file).parent) if te.source_file else ""
                if tr_dir == te_dir and (i, j) not in used:
                    pairs.append((tr, te))
                    used.add((i, j))
    return pairs


def split_single_table(
    tbl: TableData,
    *,
    split_col_re: re.Pattern[str] = DEFAULT_SPLIT_COL_RE,
    train_tokens: AbstractSet[str] = DEFAULT_TRAIN_VAL_TOKENS,
    test_tokens: AbstractSet[str] = DEFAULT_TEST_VAL_TOKENS,
    val_tokens: AbstractSet[str] = DEFAULT_VAL_VAL_TOKENS,
    min_rows: int = 4,
) -> tuple[TableData, TableData, str] | None:
    """Partition a single table containing a split-indicator column into `(train, eval, col_name)`."""
    if not tbl.headers or len(tbl.rows) < min_rows:
        return None
    split_j: int | None = None
    for j, h in enumerate(tbl.headers):
        if split_col_re.match(norm_header(h)):
            split_j = j
            break
    if split_j is None:
        return None
    col_name = tbl.headers[split_j]
    col_low = norm_header(col_name)
    tr_rows: list[list[Any]] = []
    te_rows: list[list[Any]] = []
    va_rows: list[list[Any]] = []
    for row in tbl.rows:
        if split_j >= len(row):
            continue
        v = row[split_j]
        if isinstance(v, bool):
            is_te = v if "test" in col_low else (not v)
            (te_rows if is_te else tr_rows).append(row)
            continue
        if isinstance(v, (int, float)) and v in (0, 1):
            if "test" in col_low:
                (te_rows if int(v) == 1 else tr_rows).append(row)
                continue
            if "train" in col_low:
                (tr_rows if int(v) == 1 else te_rows).append(row)
                continue
        lbl = classify_split_label(
            v,
            train_tokens=train_tokens,
            test_tokens=test_tokens,
            val_tokens=val_tokens,
        )
        if lbl == "train":
            tr_rows.append(row)
        elif lbl == "test":
            te_rows.append(row)
        elif lbl == "val":
            va_rows.append(row)
    eval_rows = te_rows if te_rows else va_rows
    eval_lbl = "test" if te_rows else "val"
    if not tr_rows or not eval_rows:
        return None
    return (
        TableData(f"{tbl.name}[{col_name}=train]", list(tbl.headers), tr_rows, source_file=tbl.source_file),
        TableData(f"{tbl.name}[{col_name}={eval_lbl}]", list(tbl.headers), eval_rows, source_file=tbl.source_file),
        col_name,
    )


# ---------------------------------------------------------------------------
# R-Script Lexing & Logical Statement Parsing Primitives
# ---------------------------------------------------------------------------


@dataclass
class RScriptStatement:
    """Unified logical R statement parsed with dead-branch and loop-depth tracking."""

    lineno: int
    text: str
    in_cv_loop: bool
    in_any_loop: bool
    brace_depth: int = 0
    loop_vars: tuple[str, ...] = ()
    nearby_comment: str = ""


def split_r_comment(line: str) -> tuple[str, str]:
    """Split an R source line into `(code, comment)` outside single/double quotes."""
    in_s = False
    in_d = False
    esc = False
    for idx, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if ch == "\\" and (in_s or in_d):
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            return line[:idx], line[idx + 1 :]
    return line, ""


def strip_r_comment(line: str) -> str:
    """Strip `# ...` comment outside single/double quotes in R source."""
    code, _ = split_r_comment(line)
    return code


def count_delims_outside_quotes(text: str) -> tuple[int, int, int]:
    """Return net `(paren_delta, bracket_delta, brace_delta)` ignoring quoted strings."""
    p = b = c = 0
    in_s = False
    in_d = False
    esc = False
    for ch in text:
        if esc:
            esc = False
            continue
        if ch == "\\" and (in_s or in_d):
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch == "(":
                p += 1
            elif ch == ")":
                p -= 1
            elif ch == "[":
                b += 1
            elif ch == "]":
                b -= 1
            elif ch == "{":
                c += 1
            elif ch == "}":
                c -= 1
    return p, b, c


def parse_r_statements(
    source: str,
    *,
    cv_loop_hdr_re: re.Pattern[str],
    any_loop_hdr_re: re.Pattern[str],
    dead_if_re: re.Pattern[str] = DEFAULT_R_DEAD_IF_RE,
    dead_if_inline_re: re.Pattern[str] = DEFAULT_R_DEAD_IF_INLINE_RE,
    continuation_end_re: re.Pattern[str] = DEFAULT_R_CONTINUATION_END_RE,
    for_var_re: re.Pattern[str] | None = None,
    track_comments: bool = False,
) -> list[RScriptStatement]:
    """Parse R source into live logical statements, skipping comments & `if (FALSE)` blocks."""
    raw_lines = source.splitlines()
    stmts: list[RScriptStatement] = []

    dead_depth: int | None = None
    dead_single_line = False
    brace_depth = 0
    cv_loop_depths: list[int] = []
    any_loop_stack: list[tuple[int, str]] = []
    pending_any_loop: tuple[bool, str] | None = None

    buf_parts: list[str] = []
    buf_start_line: int | None = None
    buf_paren = 0
    buf_bracket = 0
    buf_in_cv = False
    buf_in_any = False
    buf_lvars: tuple[str, ...] = ()
    pending_comments: list[str] = []
    buf_comments: list[str] = []

    def _flush() -> None:
        nonlocal buf_parts, buf_start_line, buf_paren, buf_bracket, buf_comments
        if buf_parts and buf_start_line is not None:
            joined = " ".join(p.strip() for p in buf_parts if p.strip())
            if joined:
                stmts.append(
                    RScriptStatement(
                        lineno=buf_start_line,
                        text=joined,
                        in_cv_loop=buf_in_cv,
                        in_any_loop=buf_in_any,
                        brace_depth=brace_depth,
                        loop_vars=buf_lvars,
                        nearby_comment=" ".join(buf_comments).strip() if track_comments else "",
                    )
                )
        buf_parts = []
        buf_start_line = None
        buf_paren = 0
        buf_bracket = 0
        buf_comments = []

    for lineno, raw in enumerate(raw_lines, start=1):
        code_raw, cmt = split_r_comment(raw)
        code = code_raw.strip()
        if not code:
            if track_comments and cmt.strip():
                pending_comments.append(cmt.strip())
                if len(pending_comments) > 4:
                    pending_comments.pop(0)
            continue

        if dead_single_line:
            dead_single_line = False
            continue
        if dead_depth is not None:
            _, _, cd = count_delims_outside_quotes(code)
            brace_depth += cd
            if brace_depth <= dead_depth:
                dead_depth = None
            continue

        if dead_if_re.match(code):
            _flush()
            if "{" in code:
                dead_depth = brace_depth
                _, _, cd = count_delims_outside_quotes(code)
                brace_depth += cd
                if brace_depth <= dead_depth:
                    dead_depth = None
            else:
                dead_single_line = True
            continue
        if dead_if_inline_re.match(code):
            _flush()
            continue

        pd, bd, cd = count_delims_outside_quotes(code)
        if code.startswith("}"):
            _flush()
            brace_depth = max(0, brace_depth + cd)
            while cv_loop_depths and brace_depth < cv_loop_depths[-1]:
                cv_loop_depths.pop()
            while any_loop_stack and brace_depth < any_loop_stack[-1][0]:
                any_loop_stack.pop()
            rest = code.lstrip("}").strip()
            if not rest:
                continue
            code = rest
            pd, bd, cd = count_delims_outside_quotes(code)

        is_cv_hdr = bool(cv_loop_hdr_re.search(code))
        is_any_hdr = bool(any_loop_hdr_re.search(code))
        lv_name = ""
        if for_var_re is not None:
            m_lv = for_var_re.search(code)
            lv_name = m_lv.group(1) if m_lv else ""

        if for_var_re is not None and pending_any_loop is not None and code.startswith("{"):
            p_cv, p_lv = pending_any_loop
            pending_any_loop = None
            brace_depth = max(0, brace_depth + cd)
            if cd > 0:
                if p_cv:
                    cv_loop_depths.append(brace_depth)
                any_loop_stack.append((brace_depth, p_lv))
            rest_open = code.lstrip("{").strip()
            if not rest_open:
                continue
            code = rest_open
            pd, bd, cd = count_delims_outside_quotes(code)
            is_cv_hdr = bool(cv_loop_hdr_re.search(code))
            is_any_hdr = bool(any_loop_hdr_re.search(code))
            m_lv = for_var_re.search(code)
            lv_name = m_lv.group(1) if m_lv else ""
        elif pending_any_loop is not None and not is_any_hdr:
            pending_any_loop = None

        if buf_start_line is None:
            buf_start_line = lineno
            buf_in_cv = bool(cv_loop_depths) or is_cv_hdr
            buf_in_any = bool(any_loop_stack) or is_any_hdr
            buf_lvars = tuple(v for _, v in any_loop_stack if v) + ((lv_name,) if lv_name else ())
            if track_comments:
                buf_comments = list(pending_comments)
                pending_comments = []
        if track_comments and cmt.strip():
            buf_comments.append(cmt.strip())

        buf_parts.append(code)
        buf_paren += pd
        buf_bracket += bd
        brace_depth = max(0, brace_depth + cd)

        if is_cv_hdr and cd > 0:
            cv_loop_depths.append(brace_depth)
        if is_any_hdr and cd > 0:
            any_loop_stack.append((brace_depth, lv_name))
            pending_any_loop = None
        elif for_var_re is not None and is_any_hdr and cd == 0 and buf_paren <= 0:
            pending_any_loop = (is_cv_hdr, lv_name)

        while cv_loop_depths and brace_depth < cv_loop_depths[-1]:
            cv_loop_depths.pop()
        while any_loop_stack and brace_depth < any_loop_stack[-1][0]:
            any_loop_stack.pop()

        if buf_paren <= 0 and buf_bracket <= 0 and not continuation_end_re.search(code):
            _flush()

    _flush()
    return stmts


def build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    """Build a child -> parent AST lookup dictionary."""
    pmap: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            pmap[child] = parent
    return pmap


_PRIMARY_NUM_PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*[+-]?\d"
)
_PRIMARY_NUM_CI_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[\(\[]"
)


def extract_primary_number(cell: Any) -> float | None:
    """Extract primary float from a scalar, `val ± sd`, or `val (lo - hi)` cell."""
    v = to_float_scalar(cell)
    if v is not None:
        return v
    if isinstance(cell, str):
        for rx in (_PRIMARY_NUM_PM_RE, _PRIMARY_NUM_CI_RE):
            m = rx.match(cell)
            if m:
                try:
                    f = float(m.group(1))
                    return f if math.isfinite(f) else None
                except ValueError:
                    return None
    return None


@lru_cache(maxsize=32768)
def fast_norm_path(path_str: str) -> str:
    """Zero-syscall cached path normalizer (50x faster than `Path.resolve()` on Windows NTFS)."""
    if not path_str:
        return ""
    return os.path.normcase(os.path.abspath(path_str))


_BOOL_VALIDITY_CALLS: frozenset[str] = frozenset(
    {
        "all",
        "any",
        "bool",
        "isna",
        "notna",
        "isnull",
        "notnull",
        "isfinite",
        "isnan",
        "isinf",
        "logical_and",
        "logical_or",
        "logical_not",
    }
)
_VALID_MASK_ITER_RE = re.compile(r"^(?:valid|is_?valid|mask|valid_?mask|keep|good|non_?nan|finite)$", re.IGNORECASE)


def is_boolean_or_filter_expr(expr: ast.AST) -> bool:
    """Return True if `expr` is a boolean validity mask or filtered comprehension (never a val=test split alias).

    Eliminates false positives such as:
      - `valid = (idx >= 0) & (idx < n_snp)`
      - `valid = all(ann is not None for ann in all_anns)`
      - `valid_idx = mask.astype(bool)`
      - `valid_ids = [int(x) for x in ids if pd.notna(x)]`
      - `valid_smiles = [test_smiles[i] for i in valid]`
    """
    if isinstance(expr, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.Not, ast.Invert)):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return True
    if isinstance(expr, ast.Call):
        cn = get_call_name(expr)
        if cn in _BOOL_VALIDITY_CALLS:
            return True
        if cn == "astype" and expr.args:
            a0 = expr.args[0]
            if (isinstance(a0, ast.Name) and a0.id == "bool") or (
                isinstance(a0, ast.Constant) and str(a0.value).lower() in ("bool", "bool_")
            ):
                return True
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        for gen in expr.generators:
            if gen.ifs:
                return True
            if isinstance(gen.iter, ast.Name) and _VALID_MASK_ITER_RE.match(gen.iter.id):
                return True
    return False


def get_cached_live_nodes(doc: Any) -> list[ast.AST]:
    """Return cached `walk_live_nodes(doc.parsed_ast())` on a `CodeDocument`."""
    cached = getattr(doc, "_live_nodes", None)
    if cached is not None:
        return cached
    tree = doc.parsed_ast() if hasattr(doc, "parsed_ast") else None
    if tree is None:
        return []
    nodes = walk_live_nodes(tree)
    try:
        doc._live_nodes = nodes
    except Exception:
        pass
    return nodes
