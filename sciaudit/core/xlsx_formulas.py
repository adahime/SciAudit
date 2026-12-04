"""Live OOXML Spreadsheet Formula (`<f>`) Forensics Engine (`sciaudit.core.xlsx_formulas`).

Pure Python Standard Library ONLY (zero heavy dependencies).

Operates strictly as an additive, zero-regression side-channel pass on `.xlsx` tables
whose cells contain live `<f>` formulas:
  1. `stale_or_tampered_formula_cache` [P0 / CRITICAL / DETERMINISTIC]:
     Cell stores both a deterministic local `<f>` formula and a numeric `<v>` cached
     value, yet re-evaluating `<f>` on the worksheet's actual cell values contradicts
     `<v>` beyond floating-point & display-rounding tolerance (catches manual-calculation
     stale caches after revision edits and manual value overwrites).
  2. `peer_formula_drift_or_truncated_range` [P0 / CRITICAL / DETERMINISTIC]:
     Across >=3 peer summary columns (or >=3 peer calculated rows) sharing an identical
     R1C1 aggregation template, an outlier cell either references the wrong column/row
     (copy-paste drift, e.g., Column D computing `=AVERAGE(C2:C11)`) or truncates a
     populated numeric cell included by its peers (changing the computed statistic).
  3. `sandwiched_revision_row_omitted` [P1 / HIGH / HIGH_CONFIDENCE]:
     Summary row at row `R` aggregates `r1..R-k-1` (`1 <= k <= 3`) while immediately
     preceding contiguous sample row(s) `R-k..R-1` carry matching sequential sample IDs
     and populated numeric data omitted from the summary range.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP, Decimal, InvalidOperation
from typing import Any

from ..io_utils import col_letters_to_index, index_to_col_letters
from ..types import Alert, TableData

_XLFN_PREFIX_RE = re.compile(r"\b_xl(?:fn|ws)\.", re.IGNORECASE)
_VOLATILE_OR_DYNAMIC_FN_RE = re.compile(
    r"\b(?:RAND|RANDBETWEEN|RANDARRAY|NOW|TODAY|OFFSET|INDIRECT|CELL|INFO)\s*\(",
    re.IGNORECASE,
)
_SINGLE_CELL_REF_RE = re.compile(r"^\$?([A-Za-z]{1,3})\$?(\d+)$")
_SINGLE_RANGE_CALL_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\(\s*(\$?[A-Za-z]{1,3}\$?\d+)\s*:\s*(\$?[A-Za-z]{1,3}\$?\d+)\s*\)\s*$"
)

_SUPPORTED_AGG_FUNCS: frozenset[str] = frozenset(
    {
        "SUM",
        "AVERAGE",
        "MEDIAN",
        "MIN",
        "MAX",
        "COUNT",
        "PRODUCT",
        "STDEV",
        "STDEV.S",
        "STDEVP",
        "STDEV.P",
        "VAR",
        "VAR.S",
        "VARP",
        "VAR.P",
    }
)

_EXCLUDED_PEER_COL_HDR_RE = re.compile(
    r"(?:^|[_\-\s])(?:total|subtotal|sum|overall|combined|pooled|all|diff|difference|"
    r"delta|change|gain|loss|ratio|fold|fc|p|pval|p_?value|fdr|qval|q_?value|n|count)(?:$|[_\-\s])",
    re.IGNORECASE,
)

_SUMMARY_STUB_RE = re.compile(
    r"^(?:mean|average|avg|sd|std|sem|se|median|iqr|min|minimum|max|maximum|"
    r"total|subtotal|sum|overall|all|pooled|summary|grand\s+total|count|n|"
    r"ctrl|control|baseline|ref|reference|wt|wild[-_\s]?type|p[-_\s]?val(?:ue)?|diff|fold)(?:\b|[\s:(\[_-])",
    re.IGNORECASE,
)

_EXPLICIT_SUMMARY_ROW_RE = re.compile(
    r"^(?:mean|average|avg|total|subtotal|sum|median|sd|std|sem|se|min|max|overall|pooled)\b",
    re.IGNORECASE,
)

_SEQ_ID_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z_\-\s]*?)[\s_\-#]*0*(\d+)$")

_TOKEN_MASTER_RE = re.compile(
    r"""
    \s*(?:
        (?P<range>\$?[A-Za-z]{1,3}\$?\d+\s*:\s*\$?[A-Za-z]{1,3}\$?\d+)
      | (?P<func>[A-Za-z_][A-Za-z0-9_.]*)(?=\s*\()
      | (?P<cell>\$?[A-Za-z]{1,3}\$?\d+)(?![A-Za-z0-9_(!.])
      | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
      | (?P<op>[\+\-\*/\^\(\),%])
    )
    """,
    re.VERBOSE,
)


def _coord_to_a1(row_1based: int, col_0based: int) -> str:
    return f"{index_to_col_letters(col_0based)}{row_1based}"


def _parse_a1_ref(ref: str) -> tuple[int, int] | None:
    m = _SINGLE_CELL_REF_RE.match(ref.strip())
    if not m:
        return None
    c_idx = col_letters_to_index(m.group(1))
    r_num = int(m.group(2))
    if c_idx < 0 or c_idx > 16383 or r_num < 1 or r_num > 1048576:
        return None
    return r_num, c_idx


def _has_unquoted_bang(formula: str) -> bool:
    in_dq = False
    in_sq = False
    for ch in formula:
        if ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == "!" and not in_dq and not in_sq:
            return True
    return False


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _excel_round(val: float, digits: int, mode: str = "HALF_UP") -> float | None:
    if not math.isfinite(val):
        return None
    try:
        d_val = Decimal(str(val))
        quant = Decimal(10) ** (-int(digits))
        rmap = {
            "HALF_UP": ROUND_HALF_UP,
            "UP": ROUND_UP,
            "DOWN": ROUND_DOWN,
        }
        return float(d_val.quantize(quant, rounding=rmap[mode]))
    except (InvalidOperation, ValueError, OverflowError):
        return None


def _matches_display_rounding(expected: float, cached: float, raw_cached_str: str | None) -> bool:
    """Return True if `cached` equals `expected` rounded to `cached`'s literal decimal places."""
    s = (raw_cached_str or str(cached)).strip()
    if "e" in s.lower() or "." not in s:
        return False
    dec = len(s.split(".", 1)[1])
    if not (1 <= dec <= 6):
        return False
    r_half = _excel_round(expected, dec, "HALF_UP")
    if r_half is not None and abs(r_half - cached) <= 1e-9:
        return True
    if abs(round(expected, dec) - cached) <= 1e-9:
        return True
    return False


class _FormulaEvalAbort(Exception):
    """Raised whenever a formula uses unsupported syntax, external refs, or uncached inputs."""


@dataclass(slots=True)
class _RangeVal:
    values: list[float]


def _tokenize_formula(formula: str) -> list[tuple[str, str]]:
    pos = 0
    n = len(formula)
    tokens: list[tuple[str, str]] = []
    while pos < n:
        if formula[pos:].isspace():
            break
        m = _TOKEN_MASTER_RE.match(formula, pos)
        if not m:
            raise _FormulaEvalAbort("Unsupported token")
        pos = m.end()
        if m.group("range"):
            tokens.append(("RANGE", m.group("range")))
        elif m.group("func"):
            tokens.append(("FUNC", m.group("func").upper()))
        elif m.group("cell"):
            tokens.append(("CELL", m.group("cell")))
        elif m.group("num"):
            tokens.append(("NUM", m.group("num")))
        elif m.group("op"):
            tokens.append(("OP", m.group("op")))
    return tokens


class _SafeExcelEvaluator:
    """Deterministic recursive-descent evaluator for pure local arithmetic & statistical Excel formulas."""

    def __init__(
        self,
        tokens: list[tuple[str, str]],
        sheet_values: dict[tuple[int, int], Any],
        uncached_formula_coords: set[tuple[int, int]],
        self_coord: tuple[int, int],
    ) -> None:
        self.tokens = tokens
        self.pos = 0
        self.sheet_values = sheet_values
        self.uncached = uncached_formula_coords
        self.self_coord = self_coord

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> tuple[str, str]:
        if self.pos >= len(self.tokens):
            raise _FormulaEvalAbort("Unexpected EOF")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def evaluate(self) -> float:
        val = self._parse_expr()
        if self.pos != len(self.tokens) or isinstance(val, _RangeVal):
            raise _FormulaEvalAbort("Trailing tokens or bare range")
        if not math.isfinite(val):
            raise _FormulaEvalAbort("Non-finite result")
        return val

    def _resolve_cell_scalar(self, ref: str) -> float:
        rc = _parse_a1_ref(ref)
        if rc is None or rc == self.self_coord or rc in self.uncached:
            raise _FormulaEvalAbort("Invalid/circular/uncached cell ref")
        v = self.sheet_values.get(rc)
        if v is None:
            return 0.0
        if _is_finite_num(v):
            return float(v)
        raise _FormulaEvalAbort("Non-numeric scalar cell")

    def _resolve_range(self, rng_str: str) -> _RangeVal:
        a_str, b_str = [p.strip() for p in rng_str.split(":", 1)]
        rc1 = _parse_a1_ref(a_str)
        rc2 = _parse_a1_ref(b_str)
        if rc1 is None or rc2 is None:
            raise _FormulaEvalAbort("Invalid range")
        r_lo, r_hi = min(rc1[0], rc2[0]), max(rc1[0], rc2[0])
        c_lo, c_hi = min(rc1[1], rc2[1]), max(rc1[1], rc2[1])
        if (r_hi - r_lo + 1) * (c_hi - c_lo + 1) > 100_000:
            raise _FormulaEvalAbort("Oversized range")
        if r_lo <= self.self_coord[0] <= r_hi and c_lo <= self.self_coord[1] <= c_hi:
            raise _FormulaEvalAbort("Circular range")
        nums: list[float] = []
        for rr in range(r_lo, r_hi + 1):
            for cc in range(c_lo, c_hi + 1):
                if (rr, cc) in self.uncached:
                    raise _FormulaEvalAbort("Uncached formula inside range")
                v = self.sheet_values.get((rr, cc))
                if v is None or isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    fv = float(v)
                    if not math.isfinite(fv):
                        raise _FormulaEvalAbort("Non-finite number in range")
                    nums.append(fv)
                elif isinstance(v, str) and v.strip().startswith("#"):
                    raise _FormulaEvalAbort("Error token inside range")
        return _RangeVal(nums)

    def _parse_expr(self) -> float:
        left = self._parse_term()
        while True:
            nxt = self._peek()
            if nxt and nxt[0] == "OP" and nxt[1] in ("+", "-"):
                op = self._consume()[1]
                right = self._parse_term()
                left = left + right if op == "+" else left - right
            else:
                break
        return left

    def _parse_term(self) -> float:
        left = self._parse_power()
        while True:
            nxt = self._peek()
            if nxt and nxt[0] == "OP" and nxt[1] in ("*", "/"):
                op = self._consume()[1]
                right = self._parse_power()
                if op == "*":
                    left = left * right
                else:
                    if abs(right) <= 1e-300:
                        raise _FormulaEvalAbort("Division by zero")
                    left = left / right
            else:
                break
        return left

    def _parse_power(self) -> float:
        # In Excel, unary negation binds tighter than `^` (`-2^2 == +4`), and `^` is left-associative (`2^3^2 == 64`).
        left = self._parse_unary()
        while True:
            nxt = self._peek()
            if nxt and nxt[0] == "OP" and nxt[1] == "^":
                self._consume()
                exp = self._parse_unary()
                try:
                    left = math.pow(left, exp)
                except (ValueError, OverflowError) as exc:
                    raise _FormulaEvalAbort("Power domain error") from exc
            else:
                break
        return left

    def _parse_unary(self) -> float:
        nxt = self._peek()
        if nxt and nxt[0] == "OP" and nxt[1] in ("+", "-"):
            op = self._consume()[1]
            operand = self._parse_unary()
            return -operand if op == "-" else operand
        return self._parse_postfix()

    def _parse_postfix(self) -> float:
        val = self._parse_primary()
        while True:
            nxt = self._peek()
            if nxt and nxt[0] == "OP" and nxt[1] == "%":
                self._consume()
                val /= 100.0
            else:
                break
        return val

    def _parse_arg(self) -> float | _RangeVal:
        nxt = self._peek()
        if nxt and nxt[0] == "RANGE":
            tok = self._consume()
            after = self._peek()
            if after is None or (after[0] == "OP" and after[1] in (",", ")")):
                return self._resolve_range(tok[1])
            raise _FormulaEvalAbort("Range used in scalar arithmetic")
        return self._parse_expr()

    def _parse_primary(self) -> float:
        tok = self._consume()
        kind, text = tok
        if kind == "NUM":
            return float(text)
        if kind == "CELL":
            return self._resolve_cell_scalar(text)
        if kind == "OP" and text == "(":
            inner = self._parse_expr()
            close = self._consume()
            if close != ("OP", ")"):
                raise _FormulaEvalAbort("Unclosed paren")
            return inner
        if kind == "FUNC":
            open_p = self._consume()
            if open_p != ("OP", "("):
                raise _FormulaEvalAbort("Expected '(' after function")
            args: list[float | _RangeVal] = []
            if self._peek() != ("OP", ")"):
                while True:
                    args.append(self._parse_arg())
                    sep = self._peek()
                    if sep == ("OP", ","):
                        self._consume()
                        continue
                    break
            close_p = self._consume()
            if close_p != ("OP", ")"):
                raise _FormulaEvalAbort("Expected ')' after function args")
            return self._eval_func(text, args)
        raise _FormulaEvalAbort(f"Unexpected primary token {tok}")

    @staticmethod
    def _flatten_args(args: list[float | _RangeVal]) -> list[float]:
        out: list[float] = []
        for a in args:
            if isinstance(a, _RangeVal):
                out.extend(a.values)
            else:
                out.append(a)
        return out

    def _eval_func(self, fname: str, args: list[float | _RangeVal]) -> float:
        if fname in _SUPPORTED_AGG_FUNCS:
            vals = self._flatten_args(args)
            if fname == "SUM":
                return float(sum(vals))
            if fname == "COUNT":
                return float(len(vals))
            if fname == "PRODUCT":
                return float(math.prod(vals)) if vals else 0.0
            if fname == "MIN":
                return float(min(vals)) if vals else 0.0
            if fname == "MAX":
                return float(max(vals)) if vals else 0.0
            if not vals:
                raise _FormulaEvalAbort("Empty range for statistical function")
            if fname == "AVERAGE":
                return float(sum(vals) / len(vals))
            if fname == "MEDIAN":
                return float(statistics.median(vals))
            if fname in ("STDEV", "STDEV.S"):
                if len(vals) < 2:
                    raise _FormulaEvalAbort("STDEV.S requires >=2 values")
                return float(statistics.stdev(vals))
            if fname in ("STDEVP", "STDEV.P"):
                return float(statistics.pstdev(vals))
            if fname in ("VAR", "VAR.S"):
                if len(vals) < 2:
                    raise _FormulaEvalAbort("VAR.S requires >=2 values")
                return float(statistics.variance(vals))
            if fname in ("VARP", "VAR.P"):
                return float(statistics.pvariance(vals))

        scalar_args = [a for a in args if not isinstance(a, _RangeVal)]
        if len(scalar_args) != len(args):
            raise _FormulaEvalAbort("Range passed to scalar function")

        if fname == "ABS" and len(scalar_args) == 1:
            return abs(scalar_args[0])
        if fname == "SQRT" and len(scalar_args) == 1 and scalar_args[0] >= 0.0:
            return math.sqrt(scalar_args[0])
        if fname == "EXP" and len(scalar_args) == 1 and scalar_args[0] <= 700.0:
            return math.exp(scalar_args[0])
        if fname == "LN" and len(scalar_args) == 1 and scalar_args[0] > 0.0:
            return math.log(scalar_args[0])
        if fname == "LOG10" and len(scalar_args) == 1 and scalar_args[0] > 0.0:
            return math.log10(scalar_args[0])
        if fname == "LOG" and len(scalar_args) in (1, 2) and scalar_args[0] > 0.0:
            base = scalar_args[1] if len(scalar_args) == 2 else 10.0
            if base <= 0.0 or base == 1.0:
                raise _FormulaEvalAbort("Invalid LOG base")
            return math.log(scalar_args[0], base)
        if fname in ("ROUND", "ROUNDUP", "ROUNDDOWN") and len(scalar_args) == 2:
            mode = "HALF_UP" if fname == "ROUND" else ("UP" if fname == "ROUNDUP" else "DOWN")
            res = _excel_round(scalar_args[0], round(scalar_args[1]), mode=mode)
            if res is None:
                raise _FormulaEvalAbort("Round overflow")
            return res
        if fname == "TRUNC" and len(scalar_args) in (1, 2):
            digits = round(scalar_args[1]) if len(scalar_args) == 2 else 0
            res = _excel_round(scalar_args[0], digits, mode="DOWN")
            if res is None:
                raise _FormulaEvalAbort("Trunc overflow")
            return res

        raise _FormulaEvalAbort(f"Unsupported Excel function {fname}")


def eval_local_excel_formula(
    formula: str,
    sheet_values: dict[tuple[int, int], Any],
    uncached_formula_coords: set[tuple[int, int]],
    self_coord: tuple[int, int],
) -> float | None:
    """Deterministically evaluate a pure local Excel formula, returning None if unsupported."""
    norm = _XLFN_PREFIX_RE.sub("", formula.strip().lstrip("="))
    if not norm or _has_unquoted_bang(norm) or _VOLATILE_OR_DYNAMIC_FN_RE.search(norm):
        return None
    try:
        tokens = _tokenize_formula(norm)
        if not tokens:
            return None
        return _SafeExcelEvaluator(tokens, sheet_values, uncached_formula_coords, self_coord).evaluate()
    except _FormulaEvalAbort:
        return None


@dataclass(slots=True)
class _ParsedRangeAgg:
    row: int
    col: int
    func: str
    r1: int
    c1: int
    r2: int
    c2: int
    raw_formula: str


def _parse_single_range_agg(r_num: int, c_idx: int, formula: str) -> _ParsedRangeAgg | None:
    norm = _XLFN_PREFIX_RE.sub("", formula.strip().lstrip("="))
    if _has_unquoted_bang(norm):
        return None
    m = _SINGLE_RANGE_CALL_RE.match(norm)
    if not m:
        return None
    fn = m.group(1).upper()
    if fn == "STDEV":
        fn = "STDEV.S"
    elif fn == "STDEVP":
        fn = "STDEV.P"
    elif fn == "VAR":
        fn = "VAR.S"
    elif fn == "VARP":
        fn = "VAR.P"
    if fn not in _SUPPORTED_AGG_FUNCS:
        return None
    rc1 = _parse_a1_ref(m.group(2))
    rc2 = _parse_a1_ref(m.group(3))
    if rc1 is None or rc2 is None:
        return None
    return _ParsedRangeAgg(
        row=r_num,
        col=c_idx,
        func=fn,
        r1=min(rc1[0], rc2[0]),
        c1=min(rc1[1], rc2[1]),
        r2=max(rc1[0], rc2[0]),
        c2=max(rc1[1], rc2[1]),
        raw_formula=formula,
    )


def _eval_agg_on_span(
    func: str,
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    sheet_values: dict[tuple[int, int], Any],
    uncached: set[tuple[int, int]],
    self_coord: tuple[int, int],
) -> float | None:
    rng = f"{_coord_to_a1(r1, c1)}:{_coord_to_a1(r2, c2)}"
    return eval_local_excel_formula(f"{func}({rng})", sheet_values, uncached, self_coord)


def _rows_have_sequential_sample_ids(
    r1: int,
    r_last: int,
    sheet_values: dict[tuple[int, int], Any],
) -> bool:
    """Return True iff col 0 across `r1..r_last` consists of consecutive IDs or uniform sample prefixes."""
    if r_last - r1 < 3:
        return False
    stubs: list[Any] = [sheet_values.get((rr, 0)) for rr in range(r1, r_last + 1)]
    if any(s is None or str(s).strip() == "" for s in stubs):
        return False
    str_stubs = [str(s).strip() for s in stubs]
    if any(_SUMMARY_STUB_RE.match(s) for s in str_stubs):
        return False

    # Case 1: Pure consecutive integers (e.g. 1, 2, ..., 9, 10)
    int_vals: list[int] = []
    for s in stubs:
        if isinstance(s, int) and not isinstance(s, bool):
            int_vals.append(s)
        elif isinstance(s, float) and s.is_integer():
            int_vals.append(int(s))
        elif isinstance(s, str) and s.strip().isdigit():
            int_vals.append(int(s.strip()))
        else:
            int_vals = []
            break
    if len(int_vals) == len(stubs) and all(int_vals[i] - int_vals[i - 1] == 1 for i in range(1, len(int_vals))):
        return True

    # Case 2: Uniform alphabetic prefix + strictly increasing integer suffix (`Mouse_1..Mouse_10`)
    prefixes: set[str] = set()
    nums: list[int] = []
    for s in str_stubs:
        m = _SEQ_ID_PREFIX_RE.match(s)
        if not m:
            return False
        prefixes.add(re.sub(r"[\s_\-#]+$", "", m.group(1)).lower())
        nums.append(int(m.group(2)))
    return len(prefixes) == 1 and all(nums[i] > nums[i - 1] for i in range(1, len(nums)))


def audit_xlsx_live_formulas(table: TableData) -> tuple[list[Alert], dict[str, int]]:
    """Run zero-FP live `<f>` spreadsheet formula forensics on a single `TableData`."""
    formulas = table.sheet_formulas
    if not formulas:
        return [], {
            "n_formulas_inspected": 0,
            "n_stale_formula_caches": 0,
            "n_peer_formula_drifts": 0,
            "n_sandwiched_omissions": 0,
        }

    sheet_values = table.sheet_values
    uncached_coords = {rc for rc in formulas if sheet_values.get(rc) is None}
    raw_by_coord: dict[tuple[int, int], str] = {}
    if table.row_nums and table.raw_rows and len(table.row_nums) == len(table.raw_rows):
        for r_num, r_raw in zip(table.row_nums, table.raw_rows, strict=False):
            for c_i, txt in enumerate(r_raw):
                if txt:
                    raw_by_coord[(r_num, c_i)] = txt

    stale_violations: list[dict[str, Any]] = []
    peer_drift_violations: list[dict[str, Any]] = []
    sandwiched_violations: list[dict[str, Any]] = []

    parsed_aggs: list[_ParsedRangeAgg] = []

    # =========================================================================
    # Pass 1: Stale / Unrecalculated / Overwritten Formula Cache [P0 DETERMINISTIC]
    # =========================================================================
    for (r_num, c_idx), f_str in sorted(formulas.items()):
        agg = _parse_single_range_agg(r_num, c_idx, f_str)
        if agg is not None:
            parsed_aggs.append(agg)

        cached = sheet_values.get((r_num, c_idx))
        if cached is None or not _is_finite_num(cached):
            continue
        cached_f = float(cached)
        expected = eval_local_excel_formula(f_str, sheet_values, uncached_coords, (r_num, c_idx))
        if expected is None:
            continue
        diff = abs(expected - cached_f)
        scale = max(abs(expected), abs(cached_f), 1.0)
        if diff <= max(1e-4, 1e-3 * scale):
            continue
        if _matches_display_rounding(expected, cached_f, raw_by_coord.get((r_num, c_idx))):
            continue
        cell_ref = _coord_to_a1(r_num, c_idx)
        col_hdr = table.headers[c_idx] if c_idx < len(table.headers) else f"col_{c_idx}"
        stale_violations.append(
            {
                "cell": cell_ref,
                "row_excel": r_num,
                "col": col_hdr,
                "formula": f"={f_str}",
                "cached_value": cached_f,
                "recalculated_value": round(expected, 8),
                "abs_diff": round(diff, 8),
            }
        )

    # =========================================================================
    # Pass 2A: Summary-Row Peer Consensus Drift / Truncated Span [P0 DETERMINISTIC]
    # =========================================================================
    by_row_func: dict[tuple[int, str], list[_ParsedRangeAgg]] = {}
    for agg in parsed_aggs:
        # Vertical single-column range (`c1 == c2`, >=2 rows, not overlapping self)
        if agg.c1 == agg.c2 and agg.r2 > agg.r1 and not (agg.r1 <= agg.row <= agg.r2):
            col_hdr = table.headers[agg.col] if agg.col < len(table.headers) else ""
            if col_hdr and _EXCLUDED_PEER_COL_HDR_RE.search(col_hdr):
                continue
            by_row_func.setdefault((agg.row, agg.func), []).append(agg)

    flagged_peer_cells: set[tuple[int, int]] = set()

    for (r_num, fn_name), group in sorted(by_row_func.items()):
        if len(group) >= 3:
            templates = Counter((g.c1 - g.col, g.r1, g.r2) for g in group)
            (cons_dc, cons_r1, cons_r2), cons_cnt = templates.most_common(1)[0]
            if cons_dc == 0 and cons_cnt >= 3 and (cons_cnt / float(len(group))) >= 0.75:
                peer_refs = [
                    _coord_to_a1(g.row, g.col)
                    for g in group
                    if (g.c1 - g.col, g.r1, g.r2) == (0, cons_r1, cons_r2)
                ]
                for g in group:
                    g_dc = g.c1 - g.col
                    if (g_dc, g.r1, g.r2) == (0, cons_r1, cons_r2):
                        continue
                    cell_ref = _coord_to_a1(g.row, g.col)
                    col_hdr = table.headers[g.col] if g.col < len(table.headers) else _coord_to_a1(1, g.col)[:-1]
                    own_col_nums = [
                        (rr, float(sheet_values[(rr, g.col)]))
                        for rr in range(cons_r1, cons_r2 + 1)
                        if _is_finite_num(sheet_values.get((rr, g.col)))
                    ]
                    if len(own_col_nums) < 2:
                        continue
                    v_actual = _eval_agg_on_span(
                        g.func, g.r1, g.c1, g.r2, g.c2, sheet_values, uncached_coords, (g.row, g.col)
                    )
                    v_expected = _eval_agg_on_span(
                        g.func, cons_r1, g.col, cons_r2, g.col, sheet_values, uncached_coords, (g.row, g.col)
                    )
                    if g_dc != 0:
                        if v_actual is not None and v_expected is not None and abs(v_actual - v_expected) <= 1e-9:
                            continue
                        flagged_peer_cells.add((g.row, g.col))
                        peer_drift_violations.append(
                            {
                                "kind": "cross_column_drift",
                                "cell": cell_ref,
                                "col": col_hdr,
                                "formula": f"={g.raw_formula}",
                                "expected_formula": f"={g.func}({_coord_to_a1(cons_r1, g.col)}:{_coord_to_a1(cons_r2, g.col)})",
                                "peer_cells": peer_refs[:6],
                                "reported_value": round(v_actual, 8) if v_actual is not None else sheet_values.get((g.row, g.col)),
                                "expected_value": round(v_expected, 8) if v_expected is not None else None,
                            }
                        )
                    else:
                        cons_rows = set(range(cons_r1, cons_r2 + 1))
                        out_rows = set(range(g.r1, g.r2 + 1))
                        diff_rows = sorted(cons_rows ^ out_rows)
                        populated_diff = [
                            (_coord_to_a1(rr, g.col), float(sheet_values[(rr, g.col)]))
                            for rr in diff_rows
                            if _is_finite_num(sheet_values.get((rr, g.col)))
                        ]
                        if not populated_diff:
                            continue
                        if v_actual is not None and v_expected is not None and abs(v_actual - v_expected) <= 1e-7:
                            continue
                        flagged_peer_cells.add((g.row, g.col))
                        peer_drift_violations.append(
                            {
                                "kind": "peer_range_truncation",
                                "cell": cell_ref,
                                "col": col_hdr,
                                "formula": f"={g.raw_formula}",
                                "expected_formula": f"={g.func}({_coord_to_a1(cons_r1, g.col)}:{_coord_to_a1(cons_r2, g.col)})",
                                "omitted_or_extra_cells": [f"{c}={v:g}" for c, v in populated_diff[:5]],
                                "peer_cells": peer_refs[:6],
                                "reported_value": round(v_actual, 8) if v_actual is not None else sheet_values.get((g.row, g.col)),
                                "expected_value": round(v_expected, 8) if v_expected is not None else None,
                            }
                        )

        # =====================================================================
        # Pass 3: Whole-Row Sandwiched Revision Omission [P1 HIGH_CONFIDENCE]
        # =====================================================================
        if len(group) >= 2:
            span_counts = Counter((g.c1 - g.col, g.r1, g.r2) for g in group)
            (s_dc, s_r1, s_r2), s_cnt = span_counts.most_common(1)[0]
            gap_rows = (r_num - 1) - s_r2
            if (
                s_dc == 0
                and s_cnt == len(group)
                and 1 <= gap_rows <= 3
                and (s_r2 - s_r1 + 1) >= 3
            ):
                stub_sum = str(sheet_values.get((r_num, 0)) or "").strip()
                is_sum_row = bool(_EXPLICIT_SUMMARY_ROW_RE.match(stub_sum)) or stub_sum == ""
                if is_sum_row and _rows_have_sequential_sample_ids(s_r1, r_num - 1, sheet_values):
                    omitted_r_list = list(range(s_r2 + 1, r_num))
                    all_populated = all(
                        all(_is_finite_num(sheet_values.get((orr, g.col))) for g in group)
                        for orr in omitted_r_list
                    )
                    if all_populated:
                        g0 = group[0]
                        v_cur = _eval_agg_on_span(
                            g0.func, s_r1, g0.col, s_r2, g0.col, sheet_values, uncached_coords, (r_num, g0.col)
                        )
                        v_full = _eval_agg_on_span(
                            g0.func, s_r1, g0.col, r_num - 1, g0.col, sheet_values, uncached_coords, (r_num, g0.col)
                        )
                        if v_cur is not None and v_full is not None and abs(v_cur - v_full) > 1e-7:
                            sandwiched_violations.append(
                                {
                                    "summary_row_excel": r_num,
                                    "summary_label": stub_sum or "<blank>",
                                    "func": fn_name,
                                    "formula_span": f"{s_r1}:{s_r2}",
                                    "omitted_rows_excel": omitted_r_list,
                                    "omitted_labels": [str(sheet_values.get((orr, 0))) for orr in omitted_r_list],
                                    "affected_cells": [_coord_to_a1(g.row, g.col) for g in group[:8]],
                                    "first_cell_reported": round(v_cur, 8),
                                    "first_cell_with_omitted": round(v_full, 8),
                                }
                            )

    # =========================================================================
    # Pass 2B: Calculated-Column Horizontal Peer Consensus [P0 DETERMINISTIC]
    # =========================================================================
    by_col_func: dict[tuple[int, str], list[_ParsedRangeAgg]] = {}
    for agg in parsed_aggs:
        # Horizontal single-row range (`r1 == r2`, >=2 cols, not overlapping self)
        if agg.r1 == agg.r2 and agg.c2 > agg.c1 and not (agg.c1 <= agg.col <= agg.c2):
            stub_txt = str(sheet_values.get((agg.row, 0)) or "").strip()
            if stub_txt and _EXPLICIT_SUMMARY_ROW_RE.match(stub_txt):
                continue
            by_col_func.setdefault((agg.col, agg.func), []).append(agg)

    for (c_idx, _fn_name), group in sorted(by_col_func.items()):
        if len(group) < 3:
            continue
        templates = Counter((g.r1 - g.row, g.c1, g.c2) for g in group)
        (cons_dr, cons_c1, cons_c2), cons_cnt = templates.most_common(1)[0]
        if cons_dr != 0 or cons_cnt < 3 or (cons_cnt / float(len(group))) < 0.75:
            continue
        peer_refs = [
            _coord_to_a1(g.row, g.col)
            for g in group
            if (g.r1 - g.row, g.c1, g.c2) == (0, cons_c1, cons_c2)
        ]
        col_hdr = table.headers[c_idx] if c_idx < len(table.headers) else _coord_to_a1(1, c_idx)[:-1]
        for g in group:
            if (g.row, g.col) in flagged_peer_cells:
                continue
            g_dr = g.r1 - g.row
            if (g_dr, g.c1, g.c2) == (0, cons_c1, cons_c2):
                continue
            own_row_nums = [
                cc for cc in range(cons_c1, cons_c2 + 1) if _is_finite_num(sheet_values.get((g.row, cc)))
            ]
            if len(own_row_nums) < 2:
                continue
            v_actual = _eval_agg_on_span(
                g.func, g.r1, g.c1, g.r2, g.c2, sheet_values, uncached_coords, (g.row, g.col)
            )
            v_expected = _eval_agg_on_span(
                g.func, g.row, cons_c1, g.row, cons_c2, sheet_values, uncached_coords, (g.row, g.col)
            )
            if g_dr != 0:
                if v_actual is not None and v_expected is not None and abs(v_actual - v_expected) <= 1e-9:
                    continue
                peer_drift_violations.append(
                    {
                        "kind": "cross_row_drift",
                        "cell": _coord_to_a1(g.row, g.col),
                        "col": col_hdr,
                        "formula": f"={g.raw_formula}",
                        "expected_formula": f"={g.func}({_coord_to_a1(g.row, cons_c1)}:{_coord_to_a1(g.row, cons_c2)})",
                        "peer_cells": peer_refs[:6],
                        "reported_value": round(v_actual, 8) if v_actual is not None else sheet_values.get((g.row, g.col)),
                        "expected_value": round(v_expected, 8) if v_expected is not None else None,
                    }
                )
            else:
                diff_cols = sorted(set(range(cons_c1, cons_c2 + 1)) ^ set(range(g.c1, g.c2 + 1)))
                populated_diff = [
                    (_coord_to_a1(g.row, cc), float(sheet_values[(g.row, cc)]))
                    for cc in diff_cols
                    if _is_finite_num(sheet_values.get((g.row, cc)))
                ]
                if not populated_diff:
                    continue
                if v_actual is not None and v_expected is not None and abs(v_actual - v_expected) <= 1e-7:
                    continue
                peer_drift_violations.append(
                    {
                        "kind": "peer_col_truncation",
                        "cell": _coord_to_a1(g.row, g.col),
                        "col": col_hdr,
                        "formula": f"={g.raw_formula}",
                        "expected_formula": f"={g.func}({_coord_to_a1(g.row, cons_c1)}:{_coord_to_a1(g.row, cons_c2)})",
                        "omitted_or_extra_cells": [f"{c}={v:g}" for c, v in populated_diff[:5]],
                        "peer_cells": peer_refs[:6],
                        "reported_value": round(v_actual, 8) if v_actual is not None else sheet_values.get((g.row, g.col)),
                        "expected_value": round(v_expected, 8) if v_expected is not None else None,
                    }
                )

    # =========================================================================
    # Emit Structured Forensic Alerts (`CORE-STAT-006`)
    # =========================================================================
    alerts: list[Alert] = []

    if stale_violations:
        ex = stale_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-006",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                certainty="DETERMINISTIC",
                confidence=0.99,
                title="Spreadsheet cached value contradicts live cell formula (stale/unrecalculated cache)",
                message=(
                    f"Found {len(stale_violations)} formula cell(s) in '{table.name}' whose cached value `<v>` "
                    f"contradicts live formula `<f>` evaluated on sheet data (e.g., {ex['cell']} `{ex['formula']}` "
                    f"displays {ex['cached_value']:g} instead of {ex['recalculated_value']:g})."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' cell {ex['cell']}",
                evidence={
                    "certainty": "DETERMINISTIC",
                    "confidence": 0.99,
                    "pattern": "stale_or_tampered_formula_cache",
                    "violations": stale_violations[:10],
                },
            )
        )

    if peer_drift_violations:
        ex = peer_drift_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-006",
                domain="core",
                module="statcheck",
                severity="CRITICAL",
                priority="P0",
                certainty="DETERMINISTIC",
                confidence=0.98,
                title="Inconsistent spreadsheet formula (cross-column drift or truncated range vs peer cells)",
                message=(
                    f"Found {len(peer_drift_violations)} inconsistent formula cell(s) in '{table.name}' breaking "
                    f"majority peer consensus (e.g., {ex['cell']} `{ex['formula']}` vs expected "
                    f"`{ex['expected_formula']}` across peers {', '.join(ex['peer_cells'][:3])}; "
                    f"reported={ex['reported_value']}, expected={ex['expected_value']})."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' cell {ex['cell']}",
                evidence={
                    "certainty": "DETERMINISTIC",
                    "confidence": 0.98,
                    "pattern": "peer_formula_drift_or_truncated_range",
                    "violations": peer_drift_violations[:10],
                },
            )
        )

    if sandwiched_violations:
        ex = sandwiched_violations[0]
        alerts.append(
            Alert(
                rule_id="CORE-STAT-006",
                domain="core",
                module="statcheck",
                severity="HIGH",
                priority="P1",
                certainty="HIGH_CONFIDENCE",
                confidence=0.88,
                title="Summary row formulas omit contiguous trailing sample rows immediately above",
                message=(
                    f"Summary row {ex['summary_row_excel']} ('{ex['summary_label']}') in '{table.name}' "
                    f"aggregates rows {ex['formula_span']} across {len(ex['affected_cells'])} columns "
                    f"({', '.join(ex['affected_cells'][:4])}), omitting immediately preceding sample row(s) "
                    f"{ex['omitted_rows_excel']} ({', '.join(ex['omitted_labels'])})."
                ),
                file=table.source_file,
                location=f"sheet '{table.name}' row {ex['summary_row_excel']}",
                evidence={
                    "certainty": "HIGH_CONFIDENCE",
                    "confidence": 0.88,
                    "pattern": "sandwiched_revision_row_omitted",
                    "violations": sandwiched_violations[:10],
                },
            )
        )

    return alerts, {
        "n_formulas_inspected": len(formulas),
        "n_stale_formula_caches": len(stale_violations),
        "n_peer_formula_drifts": len(peer_drift_violations),
        "n_sandwiched_omissions": len(sandwiched_violations),
    }
