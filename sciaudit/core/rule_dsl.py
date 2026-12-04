"""Declarative YAML Rule Engine & DSL (`sciaudit.core.rule_dsl`).

Pure Python Standard Library ONLY (uses `sciaudit.profiles.loader` YAML-subset parser).

Allows domain experts and open-source contributors to author scientific static-analysis
and tabular-axiom rules in ~15 lines of declarative YAML — without touching thousands
of lines of hand-coded Python AST traversals:

Supported declarative rule kinds:
  1. `tabular_bound`  — Column-wise physical/mathematical hard-bound invariants
                        (range, positive, non_negative, unit_interval) with built-in
                        guards (`skip_scaled_tables`, `skip_modis_int16`, `signed_exempt`).
  2. `ast_call`       — Declarative Python AST call-pattern matcher (`call_names`,
                        `when_imports_any`, `when_tokens_any`, `unless_file_has_any`,
                        `unless_inside_pipeline`, `forbid_kwargs`, `require_kwargs`).
  3. `source_sink`    — Declarative `source -> sanitizer -> sink` pre-split dataflow rule
                        for domain-specific stateful transformers & split boundaries.
  4. `lang_pattern`   — Multi-language R / MATLAB / Stata declarative regex rule with
                        line- and file-level sanitizer exclusions.
  5. `lang_binding`   — Multi-language intra-file variable-binding & loop-binding
                        dataflow rule (flow-sensitive assignment-to-sink and
                        loop-variable-to-sink tracking with zero hardcoded names).

Built-in rules live in `sciaudit/rules/*.yaml`; custom user rule files can be supplied
via `audit_directory(..., custom_rules=[...])` or CLI `--rules my_rules.yaml`.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..profiles.loader import parse_yaml_subset as parse_simple_yaml
from ..types import Alert, CodeDocument, Priority, Severity, TableData
from .ast_utils import (
    collect_names,
    extract_assign_targets,
    extract_primary_number,
    get_cached_live_nodes,
    get_call_name,
    is_inside_pipeline,
    norm_header,
)
from .script_ast import parse_script_program, strip_script_comment_line

_SCALED_TABLE_RE = re.compile(
    r"(?:^|[_\-\s])(?:scaled|zscore|z_scored|standardized|standardised|normalized|normalised)(?:$|[_\-\s.])",
    re.IGNORECASE,
)


@dataclass(slots=True)
class DeclarativeRule:
    """Single compiled declarative rule loaded from YAML."""

    rule_id: str
    kind: str  # "tabular_bound" | "ast_call" | "source_sink" | "lang_pattern"
    domain: str
    severity: Severity = "HIGH"
    priority: Priority = "P1"
    certainty: str = "ADVISORY"  # "DETERMINISTIC" | "HIGH_CONFIDENCE" | "ADVISORY"
    confidence: float = 0.75
    title: str = ""
    message: str = ""
    spec: dict[str, Any] = field(default_factory=dict)


def _as_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if str(x).strip()]
    return []


def load_rule_file(path: str | Path) -> list[DeclarativeRule]:
    """Load declarative rules from a YAML-subset rule pack file.

    Supports multi-rule YAML packs via `rule_<name>:` top-level sections (compatible with
    SciAudit's pure-stdlib YAML-subset parser without requiring PyYAML).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    raw = parse_simple_yaml(text)
    pack_domain = str(raw.get("domain") or "custom").strip()
    rules: list[DeclarativeRule] = []

    for key, val in raw.items():
        if not isinstance(val, dict):
            continue
        if not (key.startswith("rule_") or "kind" in val):
            continue
        rid = str(val.get("id") or key.removeprefix("rule_")).strip()
        kind = str(val.get("kind") or "").strip().lower()
        if not rid or kind not in ("tabular_bound", "ast_call", "source_sink", "lang_pattern", "lang_binding"):
            continue
        sev_raw = str(val.get("severity") or "HIGH").upper()
        sev: Severity = sev_raw if sev_raw in ("CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO") else "HIGH"  # type: ignore[assignment]
        prio_raw = str(val.get("priority") or ("P0" if sev == "CRITICAL" else "P1")).upper()
        prio: Priority = prio_raw if prio_raw in ("P0", "P1", "P2") else "P1"  # type: ignore[assignment]
        cert = str(val.get("certainty") or ("DETERMINISTIC" if kind == "tabular_bound" else "ADVISORY")).upper()
        try:
            conf = float(val.get("confidence", 0.95 if cert == "DETERMINISTIC" else 0.75))
        except Exception:
            conf = 0.75
        rules.append(
            DeclarativeRule(
                rule_id=rid,
                kind=kind,
                domain=str(val.get("domain") or pack_domain).strip(),
                severity=sev,
                priority=prio,
                certainty=cert,
                confidence=conf,
                title=str(val.get("title") or f"Declarative rule violation ({rid})").strip(),
                message=str(val.get("message") or "").strip(),
                spec=dict(val),
            )
        )
    return rules


@lru_cache(maxsize=8)
def _load_builtin_rules_cached(rules_dir_str: str) -> tuple[DeclarativeRule, ...]:
    rdir = Path(rules_dir_str)
    if not rdir.is_dir():
        return ()
    out: list[DeclarativeRule] = []
    for fp in sorted(rdir.glob("*_builtin.yaml")):
        out.extend(load_rule_file(fp))
    return tuple(out)


def load_builtin_rules(rules_dir: Path | None = None) -> list[DeclarativeRule]:
    """Load all built-in auto-enabled YAML rule packs (`*_builtin.yaml`) under `sciaudit/rules/`."""
    rdir = rules_dir or (Path(__file__).resolve().parent.parent / "rules")
    return list(_load_builtin_rules_cached(str(rdir)))


def _is_inside_any_call(pmap: dict[ast.AST, ast.AST], node: ast.AST, call_names: set[str]) -> bool:
    """Walk AST ancestors to check if `node` is structurally wrapped inside any sanitizer call."""
    if not call_names:
        return False
    cur = pmap.get(node)
    while cur is not None:
        if isinstance(cur, ast.Call) and get_call_name(cur) in call_names:
            return True
        cur = pmap.get(cur)
    return False


def _eval_tabular_bound_rule(
    rule: DeclarativeRule,
    tables: Sequence[TableData],
    extra_signed: set[str],
) -> list[Alert]:
    spec = rule.spec
    col_pat = str(spec.get("column_regex") or "").strip()
    if not col_pat:
        return []
    col_re = re.compile(col_pat, re.IGNORECASE)
    excl_pat = str(spec.get("exclude_column_regex") or "").strip()
    excl_re = re.compile(excl_pat, re.IGNORECASE) if excl_pat else None
    excl_siblings = {norm_header(x) for x in _as_list(spec.get("exclude_if_sibling_headers_any"))}
    excl_tbl_tokens = [x.lower() for x in _as_list(spec.get("exclude_table_tokens_any"))]

    bkind = str(spec.get("bound_kind") or "range").strip().lower()
    lo_val = float(spec["min"]) if "min" in spec and spec["min"] not in ("", None) else None
    hi_val = float(spec["max"]) if "max" in spec and spec["max"] not in ("", None) else None
    target_val = float(spec["target"]) if "target" in spec and spec["target"] not in ("", None) else None
    tol = float(spec.get("tol", 1e-6))
    skip_scaled = bool(spec.get("skip_scaled_tables", True))
    skip_modis = bool(spec.get("skip_modis_int16", False))

    alerts: list[Alert] = []
    for tbl in tables:
        if not tbl.headers or not tbl.rows:
            continue
        tbl_lbl = f"{tbl.name} {Path(tbl.source_file).name if tbl.source_file else ''} {' '.join(tbl.caption_lines[:2])}".lower()
        if excl_tbl_tokens and any(tok in tbl_lbl for tok in excl_tbl_tokens):
            continue
        is_scaled = bool(_SCALED_TABLE_RE.search(tbl_lbl))
        if skip_scaled and is_scaled and bkind in ("positive", "non_negative"):
            continue
        all_hdr_norms = {norm_header(h) for h in tbl.headers}
        has_excl_sibling = bool(excl_siblings and (all_hdr_norms & excl_siblings))

        for ci, hdr in enumerate(tbl.headers):
            hnorm = norm_header(hdr)
            if not hnorm or hnorm in extra_signed:
                continue
            if not col_re.search(hnorm):
                continue
            if excl_re and excl_re.search(hnorm):
                continue
            if has_excl_sibling and hnorm in ("r2", "r_2"):
                continue

            col_nums: list[tuple[int, float]] = []
            for ri, row in enumerate(tbl.rows):
                if ci >= len(row):
                    continue
                v = extract_primary_number(row[ci])
                if v is not None and math.isfinite(v):
                    col_nums.append((ri + 2, v))
            if not col_nums:
                continue

            if skip_modis and len(col_nums) >= 5:
                vals_only = [v for _, v in col_nums]
                if (
                    all(abs(v - round(v)) < 1e-9 for v in vals_only)
                    and max(vals_only) > 100.0
                    and max(vals_only) <= 10000.0
                    and min(vals_only) >= -2000.0
                ):
                    continue

            violations: list[tuple[int, float, str]] = []
            for rno, val in col_nums:
                reason = None
                if bkind == "positive" and val <= tol:
                    reason = f"{val:g} <= 0"
                elif bkind == "non_negative" and val < -tol:
                    reason = f"{val:g} < 0"
                elif bkind in ("range", "unit_interval"):
                    if lo_val is not None and val < lo_val - tol:
                        reason = f"{val:g} < {lo_val:g}"
                    elif hi_val is not None and val > hi_val + tol:
                        reason = f"{val:g} > {hi_val:g}"
                elif bkind == "upper_bound" and hi_val is not None and val > hi_val + tol:
                    reason = f"{val:g} > {hi_val:g}"
                elif bkind == "abs_max" and hi_val is not None and abs(val) > hi_val + tol:
                    reason = f"|{val:g}| > {hi_val:g}"
                elif bkind == "target_value" and target_val is not None and abs(val - target_val) > tol:
                    reason = f"{val:g} != {target_val:g}"
                if reason:
                    violations.append((rno, val, reason))

            if violations:
                r0, v0, rsn0 = violations[0]
                msg = (
                    rule.message.format(col=hdr, table=tbl.name, row=r0, value=v0, reason=rsn0, n=len(violations))
                    if rule.message
                    else f"Column `{hdr}` in `{tbl.name}` violates declarative bound ({rsn0}) at row {r0} ({len(violations)} rows)."
                )
                alerts.append(
                    Alert(
                        rule_id=rule.rule_id,
                        domain=rule.domain,
                        module="rule_dsl",
                        severity=rule.severity,
                        priority=rule.priority,
                        title=rule.title or f"Declarative bound violation in `{hdr}`",
                        message=msg,
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{hdr}` row {r0}",
                        evidence={
                            "dsl_rule": rule.rule_id,
                            "certainty": rule.certainty,
                            "confidence": rule.confidence,
                            "column": hdr,
                            "n_violations": len(violations),
                            "first_row": r0,
                            "first_value": v0,
                            "reason": rsn0,
                        },
                    )
                )
    return alerts


def _eval_ast_call_rule(rule: DeclarativeRule, docs: Sequence[CodeDocument]) -> list[Alert]:
    spec = rule.spec
    call_names = set(_as_list(spec.get("call_names")))
    if not call_names:
        return []
    when_tokens = [t.lower() for t in _as_list(spec.get("when_tokens_any"))]
    unless_file_tokens = [t.lower() for t in _as_list(spec.get("unless_file_has_any"))]
    forbid_kwargs = set(_as_list(spec.get("forbid_kwargs")))
    require_kwargs = set(_as_list(spec.get("require_kwargs")))
    unless_pipeline = bool(spec.get("unless_inside_pipeline", True))

    alerts: list[Alert] = []
    for doc in docs:
        if doc.language != "python":
            continue
        low_src = doc.source.lower()
        if when_tokens and not any(t in low_src for t in when_tokens):
            continue
        if unless_file_tokens and any(t in low_src for t in unless_file_tokens):
            continue
        tree = doc.parsed_ast()
        if tree is None:
            continue
        pmap = doc.parent_map()
        seen_lines: set[int] = set()
        for node in get_cached_live_nodes(doc):
            if not isinstance(node, ast.Call):
                continue
            cn = get_call_name(node)
            if cn not in call_names:
                continue
            if unless_pipeline and is_inside_pipeline(pmap, node):
                continue
            kw_names = {kw.arg for kw in node.keywords if kw.arg}
            if forbid_kwargs and (kw_names & forbid_kwargs):
                continue
            if require_kwargs and not (kw_names & require_kwargs):
                continue
            ln = getattr(node, "lineno", 1)
            if ln in seen_lines:
                continue
            seen_lines.add(ln)
            msg = (
                rule.message.format(call=cn, location=doc.format_location(ln))
                if rule.message
                else f"Declarative AST rule `{rule.rule_id}` matched `{cn}()` at {doc.format_location(ln)}."
            )
            alerts.append(
                Alert(
                    rule_id=rule.rule_id,
                    domain=rule.domain,
                    module="rule_dsl",
                    severity=rule.severity,
                    priority=rule.priority,
                    title=rule.title or f"Declarative AST rule `{rule.rule_id}` triggered",
                    message=msg,
                    file=doc.path,
                    location=doc.format_location(ln),
                    evidence={
                        "dsl_rule": rule.rule_id,
                        "certainty": rule.certainty,
                        "confidence": rule.confidence,
                        "call": cn,
                    },
                )
            )
    return alerts


def _eval_script_source_sink_rule(
    rule: DeclarativeRule,
    doc: CodeDocument,
    sources: set[str],
    sinks: set[str],
    sanitizers: set[str],
) -> list[Alert]:
    """Scope-isolated `source -> sanitizer -> sink` dataflow runner for R and MATLAB scripts."""
    prog = parse_script_program(doc.source, doc.language)
    alerts: list[Alert] = []
    # Isolated taint environment per lexical scope ID: `scope_id -> {var_name: (src_fn, src_line)}`
    scope_envs: dict[int, dict[str, tuple[str, int]]] = {0: {}}
    seen_sinks: set[tuple[int, str]] = set()

    for stmt in prog.statements:
        sid = stmt.scope_id
        if sid not in scope_envs:
            # Inherit top-level env minus shadowed function parameters
            sc_obj = prog.scopes.get(sid)
            params = set(sc_obj.params) if sc_obj is not None else set()
            scope_envs[sid] = {k: v for k, v in scope_envs[0].items() if k not in params}
        env = scope_envs[sid]

        stmt_call_names = {c.base_name for c in stmt.calls} | {c.name for c in stmt.calls}
        if sanitizers and (stmt_call_names & sanitizers):
            for tgt in stmt.assigned_targets:
                env.pop(tgt, None)
            continue

        # 1. Check if any sink call receives a tainted variable (directly or via R `%>%` / `|>` pipe)
        piped_head_var: str | None = None
        if doc.language.lower() in ("r", "rmd") and ("%>%" in stmt.masked_code or "|>" in stmt.masked_code):
            first_seg = re.split(r"%>%|\|>", stmt.rhs_masked or stmt.masked_code, maxsplit=1)[0].strip()
            if re.fullmatch(r"[A-Za-z.][A-Za-z0-9_.]*", first_seg):
                piped_head_var = first_seg

        inline_src: tuple[str, int] | None = None
        for call in stmt.calls:
            is_src = call.base_name in sources or call.name in sources
            is_sink = call.base_name in sinks or call.name in sinks
            if is_sink:
                hit_var: str | None = None
                src_info: tuple[str, int] | None = None
                for v, info in env.items():
                    if re.search(rf"(?<![A-Za-z0-9_.$]){re.escape(v)}(?![A-Za-z0-9_.])", call.args_masked):
                        hit_var, src_info = v, info
                        break
                if hit_var is None and piped_head_var and piped_head_var in env:
                    hit_var, src_info = piped_head_var, env[piped_head_var]
                if hit_var is None and inline_src is not None:
                    hit_var, src_info = "<piped>", inline_src
                if hit_var is not None and src_info is not None:
                    src_fn, src_ln = src_info
                    ln = call.line
                    if (ln >= src_ln) and (ln, hit_var) not in seen_sinks:
                        seen_sinks.add((ln, hit_var))
                        alerts.append(
                            Alert(
                                rule_id=rule.rule_id,
                                domain=rule.domain,
                                module="rule_dsl",
                                severity=rule.severity,
                                priority=rule.priority,
                                title=rule.title or f"Pre-split `{src_fn}` flows into `{call.base_name}()`",
                                message=(
                                    rule.message.format(
                                        source=src_fn, var=hit_var, sink=call.base_name, src_line=src_ln, sink_line=ln
                                    )
                                    if rule.message
                                    else f"`{src_fn}()` taints `{hit_var}` at line {src_ln} before split sink `{call.base_name}()` at line {ln}."
                                ),
                                file=doc.path,
                                location=doc.format_location(ln),
                                evidence={
                                    "dsl_rule": rule.rule_id,
                                    "certainty": rule.certainty,
                                    "confidence": rule.confidence,
                                    "source": src_fn,
                                    "variable": hit_var,
                                    "sink": call.base_name,
                                    "source_line": src_ln,
                                },
                            )
                        )
            if is_src and inline_src is None:
                inline_src = (call.base_name, call.line)

        # 2. Update variable taint state across assignments
        if stmt.assigned_targets:
            if inline_src is not None:
                for tgt in stmt.assigned_targets:
                    env[tgt] = inline_src
            else:
                rhs_vars = [
                    v
                    for v in env
                    if re.search(rf"(?<![A-Za-z0-9_.$]){re.escape(v)}(?![A-Za-z0-9_.])", stmt.rhs_masked)
                ]
                if rhs_vars:
                    for tgt in stmt.assigned_targets:
                        env[tgt] = env[rhs_vars[0]]
                else:
                    for tgt in stmt.assigned_targets:
                        env.pop(tgt, None)

    return alerts


def _eval_source_sink_rule(rule: DeclarativeRule, docs: Sequence[CodeDocument]) -> list[Alert]:
    """Declarative `source -> sanitizer -> sink` pre-split dataflow rule runner.

    Uses AST-scoped sanitizers and lexical scope isolation per `FunctionDef` /
    `AsyncFunctionDef` / `ClassDef` (and R / MATLAB function scopes when `languages`
    includes `r` or `matlab`) so sibling functions or shadowed parameters never
    cross-contaminate tainted variables.
    """
    spec = rule.spec
    sources = set(_as_list(spec.get("sources")))
    sinks = set(_as_list(spec.get("sinks")))
    sanitizers = set(_as_list(spec.get("sanitizers")))
    when_tokens = [t.lower() for t in _as_list(spec.get("when_tokens_any"))]
    raw_langs = _as_list(spec.get("languages"))
    allowed_langs = {x.lower() for x in raw_langs} if raw_langs else {"python"}
    if not sources or not sinks:
        return []

    def _walk_expr_calls(expr: ast.AST | None) -> list[ast.Call]:
        if expr is None:
            return []
        calls: list[ast.Call] = []
        stack: list[ast.AST] = [expr]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(cur, ast.Call):
                calls.append(cur)
            for child in reversed(list(ast.iter_child_nodes(cur))):
                stack.append(child)
        return calls

    alerts: list[Alert] = []
    for doc in docs:
        lang = doc.language.lower()
        if lang not in allowed_langs:
            continue
        low_src = doc.source.lower()
        if when_tokens and not any(t in low_src for t in when_tokens):
            continue
        if lang in ("r", "rmd", "matlab"):
            alerts.extend(_eval_script_source_sink_rule(rule, doc, sources, sinks, sanitizers))
            continue
        if lang != "python":
            continue
        tree = doc.parsed_ast()
        if tree is None:
            continue
        pmap = doc.parent_map()
        live_set = set(get_cached_live_nodes(doc))
        seen_sinks: set[tuple[int, str]] = set()

        def _check_calls_in_expr(
            expr: ast.AST | None,
            tainted: dict[str, tuple[str, int]],
            _live_set: set[ast.AST] = live_set,
            _pmap: dict[ast.AST, ast.AST] = pmap,
            _seen_sinks: set[tuple[int, str]] = seen_sinks,
            _doc: CodeDocument = doc,
        ) -> None:
            if expr is None or not tainted:
                return
            for call_node in _walk_expr_calls(expr):
                if call_node not in _live_set:
                    continue
                cn = get_call_name(call_node)
                if cn not in sinks:
                    continue
                if _is_inside_any_call(_pmap, call_node, sanitizers):
                    continue
                arg_names: set[str] = set()
                for a in call_node.args:
                    arg_names |= collect_names(a)
                hits = [n for n in sorted(arg_names) if n in tainted]
                if hits:
                    v = hits[0]
                    src_fn, src_ln = tainted[v]
                    ln = getattr(call_node, "lineno", 1)
                    if ln > src_ln and (ln, v) not in _seen_sinks:
                        _seen_sinks.add((ln, v))
                        alerts.append(
                            Alert(
                                rule_id=rule.rule_id,
                                domain=rule.domain,
                                module="rule_dsl",
                                severity=rule.severity,
                                priority=rule.priority,
                                title=rule.title or f"Pre-split `{src_fn}` flows into `{cn}()`",
                                message=(
                                    rule.message.format(source=src_fn, var=v, sink=cn, src_line=src_ln, sink_line=ln)
                                    if rule.message
                                    else f"`{src_fn}()` taints `{v}` at line {src_ln} before split sink `{cn}()` at line {ln}."
                                ),
                                file=_doc.path,
                                location=_doc.format_location(ln),
                                evidence={
                                    "dsl_rule": rule.rule_id,
                                    "certainty": rule.certainty,
                                    "confidence": rule.confidence,
                                    "source": src_fn,
                                    "variable": v,
                                    "sink": cn,
                                    "source_line": src_ln,
                                },
                            )
                        )

        def _scan_stmts(
            stmts: Sequence[ast.stmt],
            tainted: dict[str, tuple[str, int]],
            _live_set: set[ast.AST] = live_set,
            _pmap: dict[ast.AST, ast.AST] = pmap,
        ) -> None:
            for stmt in stmts:
                if stmt not in _live_set:
                    continue
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    param_names: set[str] = set()
                    args = stmt.args
                    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
                        param_names.add(a.arg)
                    if args.vararg:
                        param_names.add(args.vararg.arg)
                    if args.kwarg:
                        param_names.add(args.kwarg.arg)
                    fn_env = {k: v for k, v in tainted.items() if k not in param_names}
                    _scan_stmts(stmt.body, fn_env)
                    continue
                if isinstance(stmt, ast.ClassDef):
                    _scan_stmts(stmt.body, {})
                    continue
                if isinstance(stmt, ast.If):
                    _check_calls_in_expr(stmt.test, tainted)
                    _scan_stmts(stmt.body, tainted)
                    _scan_stmts(stmt.orelse, tainted)
                    continue
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _check_calls_in_expr(stmt.iter, tainted)
                    _scan_stmts(stmt.body, tainted)
                    _scan_stmts(stmt.orelse, tainted)
                    continue
                if isinstance(stmt, ast.While):
                    _check_calls_in_expr(stmt.test, tainted)
                    _scan_stmts(stmt.body, tainted)
                    _scan_stmts(stmt.orelse, tainted)
                    continue
                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _check_calls_in_expr(item.context_expr, tainted)
                    _scan_stmts(stmt.body, tainted)
                    continue
                if isinstance(stmt, ast.Try) or (hasattr(ast, "TryStar") and isinstance(stmt, ast.TryStar)):
                    _scan_stmts(stmt.body, tainted)
                    for h in stmt.handlers:
                        _scan_stmts(h.body, tainted)
                    _scan_stmts(stmt.orelse, tainted)
                    _scan_stmts(stmt.finalbody, tainted)
                    continue
                if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
                    _check_calls_in_expr(stmt.subject, tainted)
                    for case in stmt.cases:
                        _scan_stmts(case.body, tainted)
                    continue
                if isinstance(stmt, ast.Assign):
                    _check_calls_in_expr(stmt.value, tainted)
                    targets = extract_assign_targets(list(stmt.targets))
                    if isinstance(stmt.value, ast.Call):
                        cn = get_call_name(stmt.value)
                        if cn in sources:
                            if not (
                                is_inside_pipeline(_pmap, stmt.value)
                                or _is_inside_any_call(_pmap, stmt.value, sanitizers)
                            ):
                                for t in targets:
                                    tainted[t] = (cn, getattr(stmt, "lineno", 1))
                                continue
                    rhs_names = collect_names(stmt.value)
                    if not (rhs_names & tainted.keys()):
                        for t in targets:
                            tainted.pop(t, None)
                    continue
                if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    _check_calls_in_expr(stmt.value, tainted)
                    targets = extract_assign_targets([stmt.target])
                    if isinstance(stmt.value, ast.Call):
                        cn = get_call_name(stmt.value)
                        if cn in sources:
                            if not (
                                is_inside_pipeline(_pmap, stmt.value)
                                or _is_inside_any_call(_pmap, stmt.value, sanitizers)
                            ):
                                for t in targets:
                                    tainted[t] = (cn, getattr(stmt, "lineno", 1))
                                continue
                    rhs_names = collect_names(stmt.value)
                    if not (rhs_names & tainted.keys()):
                        for t in targets:
                            tainted.pop(t, None)
                    continue
                _check_calls_in_expr(stmt, tainted)

        _scan_stmts(tree.body, {})
    return alerts


def _eval_lang_pattern_rule(rule: DeclarativeRule, docs: Sequence[CodeDocument]) -> list[Alert]:
    spec = rule.spec
    langs = {x.lower() for x in _as_list(spec.get("languages"))}
    match_pat = str(spec.get("match_regex") or "").strip()
    if not langs or not match_pat:
        return []
    match_re = re.compile(match_pat, re.IGNORECASE)
    when_pat = str(spec.get("when_file_regex") or "").strip()
    when_re = re.compile(when_pat, re.IGNORECASE) if when_pat else None
    unless_file_pat = str(spec.get("unless_file_regex") or "").strip()
    unless_file_re = re.compile(unless_file_pat, re.IGNORECASE) if unless_file_pat else None
    unless_line_pat = str(spec.get("unless_line_regex") or "").strip()
    unless_line_re = re.compile(unless_line_pat, re.IGNORECASE) if unless_line_pat else None
    # Preserve string literal interiors only when the rule pattern itself matches quotes (`'` or `"`)
    pattern_needs_strings = ("'" in match_pat) or ('"' in match_pat)

    alerts: list[Alert] = []
    for doc in docs:
        lang = doc.language.lower()
        if lang not in langs:
            continue

        if lang in ("r", "rmd", "matlab", "stata"):
            prog = parse_script_program(doc.source, lang)
            file_haystack = "\n".join(prog.clean_lines if pattern_needs_strings else prog.masked_lines)
            if when_re and not when_re.search(file_haystack):
                continue
            if unless_file_re and unless_file_re.search(file_haystack):
                continue
            # Evaluate balanced multi-line logical statements (with normalized single-space joins)
            for stmt in prog.statements:
                raw_stmt = stmt.code if pattern_needs_strings else stmt.masked_code
                norm_stmt = re.sub(r"\s*\n\s*", " ", raw_stmt)
                if not norm_stmt.strip():
                    continue
                if unless_line_re and unless_line_re.search(norm_stmt):
                    continue
                m = match_re.search(norm_stmt)
                if m:
                    matched_txt = re.sub(r"\s+", " ", m.group(0)).strip()
                    alerts.append(
                        Alert(
                            rule_id=rule.rule_id,
                            domain=rule.domain,
                            module="rule_dsl",
                            severity=rule.severity,
                            priority=rule.priority,
                            title=rule.title or f"Declarative {doc.language.upper()} rule `{rule.rule_id}`",
                            message=(
                                rule.message.format(match=matched_txt, location=doc.format_location(stmt.start_line))
                                if rule.message
                                else f"Matched `{matched_txt}` at {doc.format_location(stmt.start_line)}."
                            ),
                            file=doc.path,
                            location=doc.format_location(stmt.start_line),
                            evidence={
                                "dsl_rule": rule.rule_id,
                                "certainty": rule.certainty,
                                "confidence": rule.confidence,
                                "match": matched_txt,
                            },
                        )
                    )
                    break
            continue

        if when_re and not when_re.search(doc.source):
            continue
        if unless_file_re and unless_file_re.search(doc.source):
            continue
        for lineno, line in enumerate(doc.source.splitlines(), start=1):
            code = _strip_lang_comment(line, lang)
            if not code.strip():
                continue
            if unless_line_re and unless_line_re.search(code):
                continue
            m = match_re.search(code)
            if m:
                alerts.append(
                    Alert(
                        rule_id=rule.rule_id,
                        domain=rule.domain,
                        module="rule_dsl",
                        severity=rule.severity,
                        priority=rule.priority,
                        title=rule.title or f"Declarative {doc.language.upper()} rule `{rule.rule_id}`",
                        message=(
                            rule.message.format(match=m.group(0), location=doc.format_location(lineno))
                            if rule.message
                            else f"Matched `{m.group(0)}` at {doc.format_location(lineno)}."
                        ),
                        file=doc.path,
                        location=doc.format_location(lineno),
                        evidence={
                            "dsl_rule": rule.rule_id,
                            "certainty": rule.certainty,
                            "confidence": rule.confidence,
                            "match": m.group(0),
                        },
                    )
                )
                break
    return alerts


_R_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_.$\[\]])([A-Za-z.][A-Za-z0-9_.]*)\s*(?:<-|<<-|=(?!=))\s*(.+)"
)
_R_FOR_START_RE = re.compile(r"\bfor\s*\(")
_R_FOR_HEADER_RE = re.compile(r"^\s*([A-Za-z.][A-Za-z0-9_.]*)\s+in\s+(.+?)\s*$", re.S)


def _strip_lang_comment(line: str, lang: str) -> str:
    """Strip line comments while preserving string literals and MATLAB transpose."""
    if lang in ("r", "rmd", "matlab", "stata"):
        return strip_script_comment_line(line, lang)
    comment_ch = "%" if lang == "matlab" else "#"
    in_sq = False
    in_dq = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == comment_ch and not in_sq and not in_dq:
            return line[:idx]
    return line


def _extract_balanced_call_args(text: str, open_paren_idx: int) -> str:
    """Extract argument substring inside balanced parentheses starting at `open_paren_idx`."""
    depth = 0
    in_sq = False
    in_dq = False
    escaped = False
    for idx in range(open_paren_idx, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_paren_idx + 1 : idx]
    return text[open_paren_idx + 1 :]


def _strip_bracket_subscripts(expr: str) -> str:
    """Remove `[...]` index expressions so `x[idx]` is not mistaken for passing `idx` itself."""
    out: list[str] = []
    depth = 0
    for ch in expr:
        if ch == "[":
            depth += 1
        elif ch == "]":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _is_large_or_stochastic_r_iterable(iter_expr: str, min_range: int = 50) -> bool:
    """Return True if an R `for (... in <iter_expr>)` iterable represents a seed sweep."""
    s = iter_expr.strip()
    if re.search(r"\b(?:runif|sample|sample\.int|rnorm|rpois)\s*\(", s):
        return True
    # Range `a:b` where span >= min_range (avoids flagging benign 5- or 10-repeat CV loops)
    m_range = re.fullmatch(r"\(?\s*(\d+)\s*:\s*(\d+)\s*\)?", s)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        return abs(hi - lo) + 1 >= min_range
    # `seq(from, to, ...)` or `seq_len(N)` with N >= min_range
    m_seqlen = re.search(r"\bseq_len\s*\(\s*(\d+)\s*\)", s)
    if m_seqlen and int(m_seqlen.group(1)) >= min_range:
        return True
    m_seq = re.search(r"\bseq\s*\(\s*(\d+)\s*,\s*(\d+)", s)
    if m_seq and abs(int(m_seq.group(2)) - int(m_seq.group(1))) + 1 >= min_range:
        return True
    return False


def _eval_lang_binding_rule(rule: DeclarativeRule, docs: Sequence[CodeDocument]) -> list[Alert]:
    """Evaluate intra-file variable-binding or loop-binding dataflow rules (zero hardcoded names)."""
    spec = rule.spec
    langs = {x.lower() for x in _as_list(spec.get("languages"))}
    bkind = str(spec.get("binding_kind") or "assign_to_call").strip().lower()
    if not langs:
        return []

    alerts: list[Alert] = []
    if bkind == "assign_to_call":
        rhs_pat = str(spec.get("assign_rhs_regex") or "").strip()
        sink_pat = str(spec.get("sink_call_regex") or "").strip()
        if not rhs_pat or not sink_pat:
            return []
        rhs_re = re.compile(rhs_pat, re.IGNORECASE)
        sink_re = re.compile(sink_pat, re.IGNORECASE)

        for doc in docs:
            lang = doc.language.lower()
            if lang not in langs:
                continue
            raw_lines = doc.source.splitlines()
            clean_lines = [_strip_lang_comment(ln, lang) for ln in raw_lines]
            joined = "\n".join(clean_lines)
            if not sink_re.search(joined):
                continue

            # Compute line offsets so multi-line sink calls map back cleanly to source line numbers
            line_offsets: list[int] = []
            pos = 0
            for cl in clean_lines:
                line_offsets.append(pos)
                pos += len(cl) + 1

            # Flow-sensitive tracking: map bound variable name -> defining line number
            bound_vars: dict[str, int] = {}
            fired = False
            for idx, code in enumerate(clean_lines):
                lineno = idx + 1
                stripped = code.strip()
                if not stripped:
                    continue

                # Check sink calls on this line (inspecting balanced call args across continuation lines)
                for m_sink in sink_re.finditer(code):
                    abs_open = line_offsets[idx] + m_sink.end() - 1
                    if abs_open < len(joined) and joined[abs_open] == "(":
                        arg_text = _extract_balanced_call_args(joined, abs_open)
                    else:
                        arg_text = code[m_sink.end() :]
                    # Strip `[...]` subscripts so `cor(x[ord_idx], y[ord_idx])` is NOT flagged!
                    arg_no_sub = _strip_bracket_subscripts(arg_text)

                    matched_reason: str | None = None
                    # 1. Direct inline source call passed as argument (e.g. `cor(order(x), order(y))`)
                    if rhs_re.search(arg_no_sub):
                        matched_reason = f"{m_sink.group(0)}{arg_text.strip()[:70]})"
                    # 2. Any currently-bound variable passed as a direct argument (regardless of name)
                    elif bound_vars:
                        hit_vars = [
                            v
                            for v in bound_vars
                            if re.search(rf"(?<![A-Za-z0-9_.$]){re.escape(v)}(?![A-Za-z0-9_.])", arg_no_sub)
                        ]
                        if hit_vars:
                            v0 = hit_vars[0]
                            matched_reason = (
                                f"{m_sink.group(0)}{arg_text.strip()[:60]}) "
                                f"[bound `{v0}` at L{bound_vars[v0]}]"
                            )

                    if matched_reason:
                        alerts.append(
                            Alert(
                                rule_id=rule.rule_id,
                                domain=rule.domain,
                                module="rule_dsl",
                                severity=rule.severity,
                                priority=rule.priority,
                                title=rule.title or f"Dataflow binding rule `{rule.rule_id}`",
                                message=(
                                    rule.message.format(
                                        match=matched_reason,
                                        location=doc.format_location(lineno),
                                    )
                                    if rule.message
                                    else f"Bound value passed to sink (`{matched_reason}`) at {doc.format_location(lineno)}."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={
                                    "dsl_rule": rule.rule_id,
                                    "binding_kind": bkind,
                                    "certainty": rule.certainty,
                                    "confidence": rule.confidence,
                                    "match": matched_reason,
                                },
                            )
                        )
                        fired = True
                        break
                if fired:
                    break

                # Update flow-sensitive variable bindings after inspecting sinks on this line
                m_asg = _R_ASSIGN_RE.match(stripped)
                if m_asg:
                    lhs = m_asg.group(1)
                    rhs = m_asg.group(2).strip()
                    # Direct binding (e.g. `a <- order(x)`), NOT subscripted extraction `a <- x[order(x)]`
                    rhs_no_sub = _strip_bracket_subscripts(rhs)
                    if rhs_re.match(rhs_no_sub.lstrip("(").strip()):
                        bound_vars[lhs] = lineno
                    else:
                        bound_vars.pop(lhs, None)

    elif bkind == "loop_var_to_call":
        sink_pat = str(spec.get("sink_call_regex") or r"\bset\.seed\s*\(").strip()
        min_range = int(spec.get("min_range", 50))
        sink_re = re.compile(sink_pat, re.IGNORECASE)

        for doc in docs:
            lang = doc.language.lower()
            if lang not in langs:
                continue
            clean_lines = [_strip_lang_comment(ln, lang) for ln in doc.source.splitlines()]
            joined = "\n".join(clean_lines)
            if not sink_re.search(joined):
                continue

            fired = False
            for idx, code in enumerate(clean_lines):
                m_for = _R_FOR_START_RE.search(code)
                if not m_for:
                    continue
                open_paren = m_for.end() - 1
                hdr_inner = _extract_balanced_call_args(code, open_paren)
                close_paren = open_paren + 1 + len(hdr_inner)
                m_hdr = _R_FOR_HEADER_RE.match(hdr_inner)
                if not m_hdr:
                    continue
                loop_var = m_hdr.group(1)
                iter_expr = m_hdr.group(2)
                if not _is_large_or_stochastic_r_iterable(iter_expr, min_range=min_range):
                    continue

                # Collect balanced loop body lines starting right after the balanced `for (...)` header
                after_hdr = code[close_paren + 1 :] if close_paren + 1 <= len(code) else ""
                body_lines: list[tuple[int, str]] = []
                brace_depth = after_hdr.count("{") - after_hdr.count("}")
                has_brace = "{" in after_hdr
                body_lines.append((idx + 1, after_hdr))
                if has_brace:
                    j = idx + 1
                    while j < len(clean_lines) and brace_depth > 0:
                        ln_j = clean_lines[j]
                        body_lines.append((j + 1, ln_j))
                        brace_depth += ln_j.count("{") - ln_j.count("}")
                        j += 1
                else:
                    # Single-statement loop (possibly opening `{` on next non-empty line)
                    j = idx + 1
                    while j < len(clean_lines) and not clean_lines[j].strip():
                        j += 1
                    if j < len(clean_lines):
                        if "{" in clean_lines[j]:
                            brace_depth = clean_lines[j].count("{") - clean_lines[j].count("}")
                            body_lines.append((j + 1, clean_lines[j]))
                            j += 1
                            while j < len(clean_lines) and brace_depth > 0:
                                ln_j = clean_lines[j]
                                body_lines.append((j + 1, ln_j))
                                brace_depth += ln_j.count("{") - ln_j.count("}")
                                j += 1
                        else:
                            body_lines.append((j + 1, clean_lines[j]))

                var_re = re.compile(rf"(?<![A-Za-z0-9_.$]){re.escape(loop_var)}(?![A-Za-z0-9_.])")
                for b_lineno, b_code in body_lines:
                    for m_sink in sink_re.finditer(b_code):
                        open_idx = m_sink.end() - 1
                        arg_txt = (
                            _extract_balanced_call_args(b_code, open_idx)
                            if open_idx < len(b_code) and b_code[open_idx] == "("
                            else b_code[m_sink.end() :]
                        )
                        if var_re.search(arg_txt):
                            snippet = f"for ({loop_var} in {iter_expr.strip()[:45]}) -> {m_sink.group(0)}{arg_txt.strip()[:30]})"
                            alerts.append(
                                Alert(
                                    rule_id=rule.rule_id,
                                    domain=rule.domain,
                                    module="rule_dsl",
                                    severity=rule.severity,
                                    priority=rule.priority,
                                    title=rule.title or f"Loop-binding rule `{rule.rule_id}`",
                                    message=(
                                        rule.message.format(
                                            match=snippet,
                                            location=doc.format_location(idx + 1),
                                        )
                                        if rule.message
                                        else f"Loop-bound variable passed to sink (`{snippet}`) at {doc.format_location(idx + 1)}."
                                    ),
                                    file=doc.path,
                                    location=doc.format_location(idx + 1),
                                    evidence={
                                        "dsl_rule": rule.rule_id,
                                        "binding_kind": bkind,
                                        "certainty": rule.certainty,
                                        "confidence": rule.confidence,
                                        "match": snippet,
                                        "sink_line": b_lineno,
                                    },
                                )
                            )
                            fired = True
                            break
                    if fired:
                        break
                if fired:
                    break
    return alerts


def evaluate_declarative_rules(
    rules: Sequence[DeclarativeRule],
    *,
    code_docs: Sequence[CodeDocument],
    tables: Sequence[TableData],
    active_domains: set[str] | None = None,
    extra_signed: set[str] | None = None,
) -> list[Alert]:
    """Evaluate a list of declarative YAML rules against code docs and tables."""
    alerts: list[Alert] = []
    signed = extra_signed or set()
    for rule in rules:
        if active_domains is not None and rule.domain not in ("core", "custom") and rule.domain not in active_domains:
            continue
        if rule.kind == "tabular_bound":
            alerts.extend(_eval_tabular_bound_rule(rule, tables, signed))
        elif rule.kind == "ast_call":
            alerts.extend(_eval_ast_call_rule(rule, code_docs))
        elif rule.kind == "source_sink":
            alerts.extend(_eval_source_sink_rule(rule, code_docs))
        elif rule.kind == "lang_pattern":
            alerts.extend(_eval_lang_pattern_rule(rule, code_docs))
        elif rule.kind == "lang_binding":
            alerts.extend(_eval_lang_binding_rule(rule, code_docs))
    return alerts
