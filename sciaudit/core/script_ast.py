"""Pure-stdlib structural lexer & statement/call/scope parser for R, MATLAB, and Stata (`sciaudit.core.script_ast`).

Elevates non-Python scientific scripts beyond naive line-by-line regex matching:
  1. Transpose-safe & block-comment-safe lexical sanitization:
     - Strips MATLAB `%{ ... %}` and Stata `/* ... */` block comments accurately.
     - Distinguishes MATLAB matrix transpose (`A'`, `x.'`, `)'`, `]'`) from `'...'` char literals.
     - Produces both comment-stripped code and string-interior-masked code (`""` / `''`) so
       string literals like `message("ComBat(d, b, mod=model.matrix(~y))")` never false-positive.
  2. Multi-line balanced `LogicalStatement` reconstruction:
     - Joins expressions wrapped across unclosed `(...)` / `[...]`, MATLAB `...` / Stata `///`
       continuations, and R trailing pipe/binary operators (`%>%`, `|>`, `+`, `,`, `~`, `<-`).
  3. Function-scope isolation & structured call/assignment extraction:
     - Isolates R `fn <- function(...) { ... }` and MATLAB `function ... = fn(...)` scopes
       so `source_sink` dataflow rules track variables across pipes and assignments without
       cross-function false positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

_IDENT_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.")
_MATLAB_TRANSPOSE_PREV = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.)]}")

_R_CONTINUATION_TAIL_RE = re.compile(r"(?:%>%|\|>|<-|<<-|\+|-|\*|/|==|!=|<=|>=|&|\||~|,|=(?!=))\s*$")
_R_FUNC_DEF_RE = re.compile(
    r"(?:([A-Za-z.][A-Za-z0-9_.]*)\s*(?:<-|<<-|=)\s*)?\bfunction\s*\(([^)]*)\)"
)
_MATLAB_FUNC_DEF_RE = re.compile(
    r"^\s*function\b(?:\s*(?:\[[^\]]*\]|[A-Za-z_][A-Za-z0-9_]*)\s*=\s*)?\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?"
)
_MATLAB_BLOCK_END_KW_RE = re.compile(
    r"^\s*(?:if|for|parfor|while|switch|try|spmd|methods|properties|events|enumeration|classdef)\b"
)
_MATLAB_END_ONLY_RE = re.compile(r"^\s*end\s*(?:[,;]\s*)?$")

_CALL_HEAD_RE = re.compile(r"(?<![A-Za-z0-9_.$])([A-Za-z.][A-Za-z0-9_.:$]*)\s*\(")
_NON_CALL_KEYWORDS = frozenset({"if", "for", "while", "switch", "function", "in", "else", "elseif", "catch"})

_R_LHS_ASSIGN_RE = re.compile(r"^\s*([A-Za-z.][A-Za-z0-9_.]*)\s*(?:<-|<<-|=(?!=))\s*(.+)$", re.S)
_R_RHS_ARROW_RE = re.compile(r"^(.+?)\s*->>?\s*([A-Za-z.][A-Za-z0-9_.]*)\s*$", re.S)
_MATLAB_MULTI_ASSIGN_RE = re.compile(r"^\s*\[([^\]]+)\]\s*=(?!=)\s*(.+)$", re.S)
_MATLAB_SINGLE_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)$", re.S)
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z.][A-Za-z0-9_.]*")


@dataclass(frozen=True)
class ScriptCall:
    """Structured call invocation extracted from an R, MATLAB, or Stata statement."""

    name: str
    base_name: str
    args_text: str
    args_masked: str
    line: int


@dataclass(frozen=True)
class LogicalStatement:
    """Balanced logical statement (potentially spanning multiple physical lines)."""

    start_line: int
    end_line: int
    scope_id: int
    code: str
    masked_code: str
    assigned_targets: tuple[str, ...] = ()
    rhs_code: str = ""
    rhs_masked: str = ""
    calls: tuple[ScriptCall, ...] = ()


@dataclass
class ScriptScope:
    """Lexical function scope (0 = top-level script)."""

    scope_id: int
    name: str
    params: tuple[str, ...] = ()
    start_line: int = 1


@dataclass
class ScriptProgram:
    """Parsed representation of a non-Python scientific script."""

    language: str
    clean_lines: list[str]
    masked_lines: list[str]
    statements: list[LogicalStatement]
    scopes: dict[int, ScriptScope] = field(default_factory=dict)


def sanitize_script_lines(source: str, language: str) -> tuple[list[str], list[str]]:
    """Return `(clean_lines, masked_lines)` preserving 1-to-1 physical line count.

    - `clean_lines`: comments removed, string literals preserved intact.
    - `masked_lines`: comments removed AND string literal interiors replaced by spaces
      (keeping outer quotes `""` / `''`) so code-like text inside strings never triggers
      false positives while column lengths stay aligned.
    """
    lang = language.lower()
    raw_lines = source.splitlines()
    clean_lines: list[str] = []
    masked_lines: list[str] = []

    in_block_comment = False
    in_quote: str | None = None  # "'" or '"' for multi-line R strings

    for raw in raw_lines:
        stripped = raw.strip()
        # MATLAB `%{` and `%}` block comments must occupy the line alone
        if lang == "matlab":
            if in_block_comment:
                if stripped == "%}":
                    in_block_comment = False
                clean_lines.append("")
                masked_lines.append("")
                continue
            if not in_quote and stripped == "%{":
                in_block_comment = True
                clean_lines.append("")
                masked_lines.append("")
                continue

        c_chars: list[str] = []
        m_chars: list[str] = []
        i = 0
        n = len(raw)
        last_non_space = ""

        # Stata whole-line `*` comment (outside block comments/strings)
        if lang == "stata" and not in_block_comment and not in_quote and stripped.startswith("*"):
            clean_lines.append("")
            masked_lines.append("")
            continue

        while i < n:
            ch = raw[i]

            # Stata `/* ... */` block comments
            if lang == "stata" and in_block_comment:
                end_idx = raw.find("*/", i)
                if end_idx == -1:
                    i = n
                    break
                in_block_comment = False
                i = end_idx + 2
                continue

            if in_quote is not None:
                c_chars.append(ch)
                if ch == "\\" and lang != "matlab" and i + 1 < n:
                    c_chars.append(raw[i + 1])
                    m_chars.append("  ")
                    i += 2
                    continue
                if lang == "matlab" and ch == in_quote and i + 1 < n and raw[i + 1] == in_quote:
                    # Escaped doubled quote `''` or `""` in MATLAB
                    c_chars.append(raw[i + 1])
                    m_chars.append("  ")
                    i += 2
                    continue
                if ch == in_quote:
                    m_chars.append(ch)
                    last_non_space = ch
                    in_quote = None
                else:
                    m_chars.append(" ")
                i += 1
                continue

            # Outside string literals: check comments first
            if lang in ("r", "rmd") and ch == "#":
                break
            if lang == "matlab" and ch == "%":
                break
            if lang == "stata":
                if ch == "/" and i + 1 < n and raw[i + 1] == "*":
                    in_block_comment = True
                    i += 2
                    continue
                if ch == "/" and i + 1 < n and raw[i + 1] == "/":
                    # Stata `///` continuation vs `//` comment
                    if i + 2 < n and raw[i + 2] == "/":
                        c_chars.append("///")
                        m_chars.append("///")
                    break

            # R backticked identifier `` `col name` `` -> preserve in both
            if lang in ("r", "rmd") and ch == "`":
                end_bt = raw.find("`", i + 1)
                if end_bt != -1:
                    seg = raw[i : end_bt + 1]
                    c_chars.append(seg)
                    m_chars.append(seg)
                    last_non_space = "`"
                    i = end_bt + 1
                    continue

            # String start check (with MATLAB transpose disambiguation!)
            if ch in ("'", '"'):
                if lang == "matlab" and ch == "'" and last_non_space and last_non_space in _MATLAB_TRANSPOSE_PREV:
                    # Matrix transpose operator `A'`, `x.'`, `)'`, `]'`, NOT a char literal!
                    c_chars.append(ch)
                    m_chars.append(ch)
                    last_non_space = ch
                    i += 1
                    continue
                in_quote = ch
                c_chars.append(ch)
                m_chars.append(ch)
                i += 1
                # MATLAB/Stata single-line strings never span raw newlines without continuation
                continue

            c_chars.append(ch)
            m_chars.append(ch)
            if not ch.isspace():
                last_non_space = ch
            i += 1

        if lang in ("matlab", "stata"):
            # Unterminated single-line literal resets at physical EOL
            in_quote = None

        clean_lines.append("".join(c_chars))
        masked_lines.append("".join(m_chars))

    return clean_lines, masked_lines


def strip_script_comment_line(line: str, language: str) -> str:
    """Single-line transpose-safe comment stripper helper."""
    cl, _ = sanitize_script_lines(line, language)
    return cl[0] if cl else ""


def _bracket_delta(masked_line: str) -> tuple[int, int, int]:
    """Return `(paren_delta, sq_delta, brace_delta)` on an already comment/string-masked line."""
    dp = masked_line.count("(") - masked_line.count(")")
    ds = masked_line.count("[") - masked_line.count("]")
    db = masked_line.count("{") - masked_line.count("}")
    return dp, ds, db


def _extract_calls_from_statement(code: str, masked: str, start_line: int) -> tuple[ScriptCall, ...]:
    """Extract all balanced `name(...)` calls (including nested calls and R piped calls)."""
    calls: list[ScriptCall] = []
    for m in _CALL_HEAD_RE.finditer(masked):
        raw_name = m.group(1)
        base = raw_name.split("::")[-1].split("$")[-1]
        if base.lower() in _NON_CALL_KEYWORDS:
            continue
        open_idx = m.end() - 1
        depth = 0
        close_idx = len(masked)
        for j in range(open_idx, len(masked)):
            ch = masked[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close_idx = j
                    break
        args_c = code[open_idx + 1 : close_idx]
        args_m = masked[open_idx + 1 : close_idx]
        line_offset = masked[: m.start()].count("\n")
        calls.append(
            ScriptCall(
                name=raw_name,
                base_name=base,
                args_text=args_c,
                args_masked=args_m,
                line=start_line + line_offset,
            )
        )
    return tuple(calls)


def _extract_assignment(code: str, masked: str, lang: str) -> tuple[tuple[str, ...], str, str]:
    """Extract `(assigned_targets, rhs_code, rhs_masked)` for R, MATLAB, or Stata."""
    if lang in ("r", "rmd"):
        m = _R_LHS_ASSIGN_RE.match(masked)
        if m:
            lhs = m.group(1)
            rhs_start = m.start(2)
            return (lhs,), code[rhs_start:], masked[rhs_start:]
        m_r = _R_RHS_ARROW_RE.match(masked)
        if m_r:
            lhs = m_r.group(2)
            rhs_end = m_r.end(1)
            return (lhs,), code[:rhs_end], masked[:rhs_end]
    elif lang == "matlab":
        m_multi = _MATLAB_MULTI_ASSIGN_RE.match(masked)
        if m_multi:
            targets = tuple(_IDENT_TOKEN_RE.findall(m_multi.group(1)))
            rhs_start = m_multi.start(2)
            return targets, code[rhs_start:], masked[rhs_start:]
        m_single = _MATLAB_SINGLE_ASSIGN_RE.match(masked)
        if m_single:
            lhs = m_single.group(1)
            rhs_start = m_single.start(2)
            return (lhs,), code[rhs_start:], masked[rhs_start:]
    return (), code, masked


def parse_script_program(source: str, language: str) -> ScriptProgram:
    """Parse an R, MATLAB, or Stata script into scopes and balanced multi-line statements."""
    lang = language.lower()
    clean_lines, masked_lines = sanitize_script_lines(source, lang)
    scopes: dict[int, ScriptScope] = {0: ScriptScope(scope_id=0, name="<top>", params=(), start_line=1)}
    next_scope_id = 1

    # Scope tracking stack:
    # - For R: entries `(scope_id, entry_brace_depth)` popped when `brace_depth < entry_brace_depth`
    # - For MATLAB: entries `(scope_id, block_end_depth)` popped on matching `end` or next top-level `function`
    r_scope_stack: list[tuple[int, int]] = []
    matlab_current_scope = 0
    matlab_block_depth = 0

    statements: list[LogicalStatement] = []
    buf_clean: list[str] = []
    buf_masked: list[str] = []
    stmt_start = 1
    paren_depth = 0
    sq_depth = 0
    brace_depth = 0
    pending_r_func_scope: int | None = None

    def _active_scope() -> int:
        if lang == "matlab":
            return matlab_current_scope
        return r_scope_stack[-1][0] if r_scope_stack else 0

    def _flush_statement(end_line: int, scope_override: int | None = None) -> None:
        nonlocal buf_clean, buf_masked
        if not buf_clean:
            return
        joined_c = "\n".join(buf_clean).strip()
        joined_m = "\n".join(buf_masked).strip()
        buf_clean = []
        buf_masked = []
        if not joined_m:
            return
        sid = scope_override if scope_override is not None else _active_scope()
        targets, rhs_c, rhs_m = _extract_assignment(joined_c, joined_m, lang)
        calls = _extract_calls_from_statement(joined_c, joined_m, stmt_start)
        statements.append(
            LogicalStatement(
                start_line=stmt_start,
                end_line=end_line,
                scope_id=sid,
                code=joined_c,
                masked_code=joined_m,
                assigned_targets=targets,
                rhs_code=rhs_c,
                rhs_masked=rhs_m,
                calls=calls,
            )
        )

    for idx, (cl, ml) in enumerate(zip(clean_lines, masked_lines)):
        lineno = idx + 1
        ml_strip = ml.strip()
        if not ml_strip and not buf_clean:
            continue

        # Handle MATLAB `function ...` header boundaries
        if lang == "matlab" and not buf_clean:
            m_fn = _MATLAB_FUNC_DEF_RE.match(ml_strip)
            if m_fn:
                fn_name = m_fn.group(1) or f"fn_{lineno}"
                raw_params = m_fn.group(2) or ""
                params = tuple(p.strip() for p in raw_params.split(",") if p.strip())
                sid = next_scope_id
                next_scope_id += 1
                scopes[sid] = ScriptScope(scope_id=sid, name=fn_name, params=params, start_line=lineno)
                matlab_current_scope = sid
                matlab_block_depth = 1
                continue
            if matlab_current_scope != 0:
                if _MATLAB_BLOCK_END_KW_RE.match(ml_strip) and not ml_strip.endswith("end"):
                    matlab_block_depth += 1
                elif _MATLAB_END_ONLY_RE.match(ml_strip):
                    matlab_block_depth = max(0, matlab_block_depth - 1)
                    if matlab_block_depth == 0:
                        matlab_current_scope = 0
                    continue

        # Strip explicit line-continuation markers (`...` in MATLAB, `///` in Stata)
        continues_explicit = False
        cl_eff, ml_eff = cl, ml
        if lang == "matlab" and ml_strip.endswith("..."):
            continues_explicit = True
            cut = ml.rfind("...")
            cl_eff = cl[:cut] + " "
            ml_eff = ml[:cut] + " "
        elif lang == "stata" and ml_strip.endswith("///"):
            continues_explicit = True
            cut = ml.rfind("///")
            cl_eff = cl[:cut] + " "
            ml_eff = ml[:cut] + " "

        if not buf_clean:
            stmt_start = lineno

        # Detect R `fn <- function(a, b) { ... }` header before updating brace stack
        if lang in ("r", "rmd") and paren_depth == 0 and sq_depth == 0:
            m_rfn = _R_FUNC_DEF_RE.search(ml_eff)
            if m_rfn:
                fn_name = m_rfn.group(1) or f"anon_{lineno}"
                raw_params = m_rfn.group(2) or ""
                params_list: list[str] = []
                for part in raw_params.split(","):
                    pname = part.split("=", 1)[0].strip()
                    if pname and pname != "...":
                        params_list.append(pname)
                sid = next_scope_id
                next_scope_id += 1
                scopes[sid] = ScriptScope(scope_id=sid, name=fn_name, params=tuple(params_list), start_line=lineno)
                pending_r_func_scope = sid

        dp, ds, db = _bracket_delta(ml_eff)
        prev_brace = brace_depth
        paren_depth = max(0, paren_depth + dp)
        sq_depth = max(0, sq_depth + ds)
        brace_depth = max(0, brace_depth + db)

        # Enter/exit R function brace scopes cleanly
        if lang in ("r", "rmd"):
            if pending_r_func_scope is not None and "{" in ml_eff and brace_depth > prev_brace:
                # If `fn <- function(x) { body }` is on a single line or opens `{`, split header from `{`
                open_b = ml_eff.find("{")
                after_b_m = ml_eff[open_b + 1 :].strip()
                after_b_c = cl_eff[open_b + 1 :].strip()
                r_scope_stack.append((pending_r_func_scope, prev_brace + 1))
                pending_r_func_scope = None
                buf_clean = []
                buf_masked = []
                if after_b_m and after_b_m != "}":
                    inner_c = after_b_c[:-1].strip() if after_b_m.endswith("}") else after_b_c
                    inner_m = after_b_m[:-1].strip() if after_b_m.endswith("}") else after_b_m
                    if inner_m:
                        stmt_start = lineno
                        buf_clean = [inner_c]
                        buf_masked = [inner_m]
                        _flush_statement(lineno, scope_override=r_scope_stack[-1][0])
                while r_scope_stack and brace_depth < r_scope_stack[-1][1]:
                    r_scope_stack.pop()
                continue

        # Strip pure `{` or `}` delimiter-only lines outside open `(...)`/`[...]`
        if paren_depth == 0 and sq_depth == 0 and ml_strip in ("{", "}", "};"):
            _flush_statement(lineno)
            while r_scope_stack and brace_depth < r_scope_stack[-1][1]:
                r_scope_stack.pop()
            continue

        buf_clean.append(cl_eff)
        buf_masked.append(ml_eff)

        # Check if statement continues onto next line
        continues = continues_explicit or paren_depth > 0 or sq_depth > 0
        if not continues and lang in ("r", "rmd") and _R_CONTINUATION_TAIL_RE.search(ml_eff):
            continues = True

        if not continues:
            _flush_statement(lineno)

        if lang in ("r", "rmd"):
            while r_scope_stack and brace_depth < r_scope_stack[-1][1]:
                r_scope_stack.pop()

    if buf_clean:
        _flush_statement(len(clean_lines))

    return ScriptProgram(
        language=lang,
        clean_lines=clean_lines,
        masked_lines=masked_lines,
        statements=statements,
        scopes=scopes,
    )
