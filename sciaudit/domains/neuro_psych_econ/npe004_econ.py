"""Modular domain submodule `neuro_psych_econ.npe004_econ` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_delims_outside_quotes,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    raw_cell as _ast_raw_cell,
    split_r_comment as _split_r_comment,
    stem_key as _ast_stem_key,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    _collect_names_attrs_strings,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _parse_r_statements,
    _strip_stata_block_comments_and_extract,
    _walk_live_nodes,
    ast,
    re,
)


# =============================================================================
# 7. NPE-004: Econometrics & Causal Inference Script Flaws
#             (Stata .do, R, Python AST)
# =============================================================================

_ECON_PLACEBO_GUARD_RE = re.compile(
    r"\b(?:placebo|pre[-_]?trend|pretrend|parallel[-_]?trend|event[-_]?study|event[-_]?time|"
    r"rel[-_]?time|falsification|anticipation|strict[-_]?exogeneity|granger|wooldridge|"
    r"sunab|csdid|did_multiplegt|eventdd|in[-_]?time[-_]?placebo|lead[-_]?test|test[-_]?lead|dynamic[-_]?did)\b",
    re.IGNORECASE,
)

_POST_TREAT_VAR_RE = re.compile(
    r"\b(?:y_?post|post_?y|outcome_?post|post_?outcome|y_?after|after_?y|y_?followup|followup_?y|"
    r"post_?treat_?y|post_?treatment_?outcome|future_?y|post_?period_?y|y_?t1|y_?post\d*)\b",
    re.IGNORECASE,
)


# --- NPE-004 Stata (.do) ---

_STATA_PREFIX_RE = re.compile(
    r"^(?:(?:qui(?:etly)?|noi(?:sily)?|cap(?:ture)?|xi|eststo(?:\s+\w+)?)\s*:?\s*|"
    r"bys(?:ort)?\s+[^:]+:\s*|"
    r"(?:bootstrap|jackknife)\b[^:]*:\s*)+",
    re.IGNORECASE,
)
_STATA_CLUSTER_OPT_RE = re.compile(
    r"\b(?:vce\s*\(\s*(?:cl(?:uster)?|dkraay|hac|bw|nw|driscoll|twoway|two-way|"
    r"(?:boot(?:strap)?|jack(?:knife)?)\s*,[^)]*cluster)\b|"
    r"cl(?:uster)?\s*\([^)]+\))",
    re.IGNORECASE,
)
_STATA_XTREG_ROBUST_OK_RE = re.compile(
    r"\b(?:r(?:obust)?|vce\s*\(\s*(?:r(?:obust)?|cl(?:uster)?|boot(?:strap)?|jack(?:knife)?)\b|cl(?:uster)?\s*\()",
    re.IGNORECASE,
)
_STATA_LEAD_OP_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:[fF](?:\d+|\(\s*\d+\s*/\s*\d+\s*\))?|[lL]\(\s*-\d+\s*\))\.[A-Za-z_][A-Za-z0-9_]*",
)
_STATA_REG_CMDS: frozenset[str] = frozenset(
    {
        "reg",
        "regress",
        "reghdfe",
        "xtreg",
        "areg",
        "ivregress",
        "ivreghdfe",
        "ivreg2",
        "logit",
        "probit",
        "ppmlhdfe",
        "poisson",
        "tobit",
        "qreg",
        "xtlogit",
        "xtprobit",
        "xtpoisson",
    }
)


def _split_stata_cmd_options(stmt_text: str) -> tuple[str, str]:
    """Split a Stata statement into (main_clause, options_clause) at first top-level comma."""
    depth = 0
    in_d = False
    for i, ch in enumerate(stmt_text):
        if ch == '"':
            in_d = not in_d
        elif not in_d:
            if ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                return stmt_text[:i].strip(), stmt_text[i + 1 :].strip()
    return stmt_text.strip(), ""


def check_npe004_stata(doc: CodeDocument) -> list[Alert]:
    """NPE-004 Stata `.do`: missing cluster SEs, RHS lead lookahead, synth/psmatch post-treat contamination."""
    if doc.language != "stata":
        return []
    stmts = _strip_stata_block_comments_and_extract(doc.source)
    if not stmts:
        return []

    full_live = "\n".join(s.text for s in stmts)
    has_boottest_global = bool(re.search(r"\b(?:boottest|wildbootstrap)\b", full_live, re.I))
    has_xtset = False
    lead_vars: set[str] = set()
    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for idx_s, st in enumerate(stmts):
        raw_txt = st.text
        # Check if prefixed by cluster bootstrap/jackknife
        has_prefix_cluster = bool(
            re.match(r"^(?:qui\s+|cap\s+)*(?:bootstrap|jackknife)\b[^:]*cluster\s*\([^)]+\)\s*:", raw_txt, re.I)
        )
        # Strip standard Stata prefixes
        body = _STATA_PREFIX_RE.sub("", raw_txt).strip()
        if not body:
            continue

        # Track xtset / tsset
        if re.match(r"^(?:xtset|tsset)\b", body, re.I):
            has_xtset = True
            continue

        # Track lead-constructed variables: `gen lead_x = F.x` or `gen x_fut = x[_n+1]`
        # (LHS vs RHS is checked at estimation time, so LHS outcome leads remain 0-FP!)
        m_gen = re.match(r"^(?:gen(?:erate)?|egen|replace)\s+(?:(?:byte|int|long|float|double|str\d*)\s+)?([A-Za-z_]\w*)\s*=\s*(.+)$", body, re.I)
        if m_gen:
            vname, rhs_gen = m_gen.group(1), m_gen.group(2)
            if _STATA_LEAD_OP_RE.search(rhs_gen) or re.search(r"\[_n\s*\+\s*[1-9]\d*\]", rhs_gen):
                lead_vars.add(vname)
            continue

        main_part, opts_part = _split_stata_cmd_options(body)
        tokens = main_part.split()
        if not tokens:
            continue
        cmd = tokens[0].lower()

        # Check next statement for `boottest` (wild cluster bootstrap right after estimation!)
        next_has_boottest = (
            idx_s + 1 < len(stmts)
            and bool(re.search(r"\b(?:boottest|wildbootstrap)\b", stmts[idx_s + 1].text, re.I))
        )

        # --- Sub-pattern B: Lookahead / Lead Variable Leakage on RHS (P0 checked first) ---
        if cmd in _STATA_REG_CMDS:
            var_tokens = tokens[1:]
            if cmd == "ivregress" and var_tokens and var_tokens[0].lower() in ("2sls", "liml", "gmm"):
                var_tokens = var_tokens[1:]
            clean_vars: list[str] = []
            for tok in var_tokens:
                if tok.lower() in ("if", "in", "using") or tok.startswith("["):
                    break
                clean_vars.append(tok)
            if len(clean_vars) >= 2:
                rhs_str = " ".join(clean_vars[1:])
                rhs_leads = _STATA_LEAD_OP_RE.findall(rhs_str)
                rhs_lead_vars = [lv for lv in lead_vars if re.search(rf"\b{re.escape(lv)}\b", rhs_str)]
                if rhs_leads or rhs_lead_vars:
                    ctx_check = f"{raw_txt} {st.nearby_comment}"
                    if not _ECON_PLACEBO_GUARD_RE.search(ctx_check):
                        if st.lineno not in seen_lines:
                            seen_lines.add(st.lineno)
                            alerts.append(
                                Alert(
                                    rule_id="NPE-004",
                                    domain=DOMAIN_NAME,
                                    module=MODULE_NAME,
                                    severity="CRITICAL",
                                    priority="P0",
                                    title="Stata lookahead / lead variable leakage on regression RHS",
                                    message=(
                                        f"`{cmd}` at {doc.format_location(st.lineno)} includes future lead predictor(s) "
                                        f"({', '.join((rhs_leads + rhs_lead_vars)[:4])}) on the RHS outside a placebo/pre-trend/event-study specification."
                                    ),
                                    file=doc.path,
                                    location=doc.format_location(st.lineno),
                                    evidence={
                                        "language": "stata",
                                        "flaw_type": "lookahead_lead_leakage",
                                        "command": cmd,
                                        "leads": (rhs_leads + rhs_lead_vars)[:6],
                                    },
                                )
                            )

        # --- Sub-pattern A: Missing Clustered SEs in Panel/FE Regressions ---
        # Zero-FP guard: skip non-inference residualization (`reghdfe ..., res(...)`) or sample-marking
        # regressions immediately followed within 2 statements by `predict ..., resid` or `e(sample)` (without eststo/esttab)
        is_inference_saved = bool(re.search(r"\b(?:eststo|estimates\s+store)\b", raw_txt, re.I))
        next_is_non_inference = False
        if not is_inference_saved:
            for nxt_st in stmts[idx_s + 1 : idx_s + 3]:
                if re.search(r"\b(?:eststo|esttab|outreg2|estimates\s+store)\b", nxt_st.text, re.I):
                    break
                if re.search(
                    r"^\s*predict\b[^,]*,\s*(?:res|resid|residuals|r|e|u|d|xb)\b|"
                    r"\be\s*\(\s*sample\s*\)",
                    nxt_st.text,
                    re.I,
                ):
                    next_is_non_inference = True
                    break

        if cmd == "reghdfe":
            has_absorb = bool(re.search(r"\b(?:a|ab|abs|absorb)\s*\(", opts_part, re.I))
            is_noabsorb = bool(re.search(r"\bnoabsorb\b", opts_part, re.I))
            is_resid_only = bool(re.search(r"\b(?:res|resid|residuals)\s*\(", opts_part, re.I)) and not is_inference_saved
            if (has_absorb or has_xtset) and not is_noabsorb and not is_resid_only and not next_is_non_inference:
                if not (_STATA_CLUSTER_OPT_RE.search(opts_part) or has_prefix_cluster or next_has_boottest):
                    if st.lineno not in seen_lines:
                        seen_lines.add(st.lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="HIGH",
                                priority="P1",
                                title="Stata `reghdfe` panel/FE regression missing clustered standard errors",
                                message=(
                                    f"`reghdfe` with absorbed fixed effects at {doc.format_location(st.lineno)} lacks "
                                    "`vce(cluster ...)` / `cluster(...)` / `vce(dkraay)` (serial correlation within panel units invalidates unclustered/HC1 SEs)."
                                ),
                                file=doc.path,
                                location=doc.format_location(st.lineno),
                                evidence={"language": "stata", "flaw_type": "missing_clustered_se", "command": "reghdfe"},
                            )
                        )
        elif cmd == "areg":
            has_absorb = bool(re.search(r"\b(?:a|ab|abs|absorb)\s*\(", opts_part, re.I))
            if has_absorb and not next_is_non_inference and not (_STATA_CLUSTER_OPT_RE.search(opts_part) or has_prefix_cluster or next_has_boottest):
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="HIGH",
                            priority="P1",
                            title="Stata `areg` absorbed-FE regression missing clustered standard errors",
                            message=(
                                f"`areg, absorb(...)` at {doc.format_location(st.lineno)} omits `vce(cluster ...)` "
                                "(unlike `xtreg, fe`, `areg, robust` does NOT cluster by the absorbed panel unit)."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "stata", "flaw_type": "missing_clustered_se", "command": "areg"},
                        )
                    )
        elif cmd == "xtreg":
            # IMPORTANT Stata accuracy guard: `xtreg, fe robust` / `vce(robust)` AUTOMATICALLY clusters at panel ID!
            if not next_is_non_inference and not (_STATA_XTREG_ROBUST_OK_RE.search(opts_part) or has_prefix_cluster or next_has_boottest):
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="HIGH",
                            priority="P1",
                            title="Stata `xtreg` panel regression missing clustered/panel-robust standard errors",
                            message=(
                                f"`xtreg` at {doc.format_location(st.lineno)} uses classical homoskedastic unclustered SEs "
                                "without `vce(cluster ...)`, `cluster(...)`, or `vce(robust)`."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "stata", "flaw_type": "missing_clustered_se", "command": "xtreg"},
                        )
                    )
        elif cmd in ("reg", "regress"):
            i_factors = re.findall(r"\bi\.([A-Za-z_]\w*)", main_part)
            has_time_fe = any(re.search(r"year|yr|quarter|qtr|month|time|period|date|wave|t$", f, re.I) for f in i_factors)
            has_unit_fe = any(re.search(r"id$|firm|state|county|fips|country|indiv|worker|school|hosp|unit|entity|panel|gvkey|person|hh", f, re.I) for f in i_factors)
            if has_unit_fe and (has_time_fe or has_xtset) and not next_is_non_inference:
                if not (_STATA_CLUSTER_OPT_RE.search(opts_part) or has_prefix_cluster or next_has_boottest or has_boottest_global):
                    if st.lineno not in seen_lines:
                        seen_lines.add(st.lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="HIGH",
                                priority="P1",
                                title="Stata LSDV panel fixed-effects `regress` missing clustered standard errors",
                                message=(
                                    f"Panel fixed-effects `regress` (`i.{'`, `i.'.join(i_factors[:3])}`) at "
                                    f"{doc.format_location(st.lineno)} omits `vce(cluster ...)`."
                                ),
                                file=doc.path,
                                location=doc.format_location(st.lineno),
                                evidence={"language": "stata", "flaw_type": "missing_clustered_se", "command": "regress_lsdv"},
                            )
                        )

        # --- Sub-pattern C: Synthetic Control / Matching Post-Treatment Contamination ---
        if cmd == "synth":
            m_tp = re.search(r"\btrperiod\s*\(\s*(\d+)\s*\)", opts_part, re.I)
            if m_tp:
                t0 = int(m_tp.group(1))
                pred_part = " ".join(tokens[2:]) if len(tokens) > 2 else ""
                # Also check mspeperiod(...) and xperiod(...) options in opts_part!
                opt_fit_windows = " ".join(
                    m.group(0) for m in re.finditer(r"\b(?:mspeperiod|xperiod)\s*\([^()]*(?:\([^()]*\)[^()]*)*\)", opts_part, re.I)
                )
                search_zone = f"{pred_part} {opt_fit_windows}"
                leaked_years: list[int] = []
                for m_rng in re.finditer(r"\(\s*([0-9\s()&]+)\s*\)", search_zone):
                    nums = [int(x) for x in re.findall(r"\b\d{4}\b|\b\d{1,3}\b", m_rng.group(1))]
                    for num in nums:
                        if num >= t0 and (t0 < 100 or num >= 1900):
                            leaked_years.append(num)
                if leaked_years:
                    if st.lineno not in seen_lines:
                        seen_lines.add(st.lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Stata `synth` post-treatment outcome/predictor lookahead in weight fitting",
                                message=(
                                    f"`synth` at {doc.format_location(st.lineno)} has `trperiod({t0})` but uses "
                                    f"post-treatment period(s) {sorted(set(leaked_years))[:6]} to fit synthetic control weights."
                                ),
                                file=doc.path,
                                location=doc.format_location(st.lineno),
                                evidence={
                                    "language": "stata",
                                    "flaw_type": "synth_post_treatment_contamination",
                                    "trperiod": t0,
                                    "leaked_periods": sorted(set(leaked_years))[:8],
                                },
                            )
                        )

        if cmd in ("psmatch2", "ebalance", "kmatch") or (cmd == "teffects" and len(tokens) > 1 and tokens[1].lower() in ("psmatch", "ipw", "ipwra", "nnmatch")):
            if _POST_TREAT_VAR_RE.search(main_part) or _STATA_LEAD_OP_RE.search(main_part):
                if st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title=f"Stata `{cmd}` propensity/matching weights contaminated by post-treatment outcome",
                            message=(
                                f"`{cmd}` at {doc.format_location(st.lineno)} includes post-treatment/lead variable(s) "
                                "when estimating matching or propensity-score weights."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "stata", "flaw_type": "matching_post_treatment_contamination", "command": cmd},
                        )
                    )

    return alerts


# --- NPE-004 R ---

_R_CLUSTER_VCOV_RE = re.compile(
    r"\b(?:vcovCL|vcovCR|vcovHC|vcovSCC|vcovNW|vcovDC|vcovBK|vcovPL|coeftest|clubSandwich|"
    r"fwildclusterboot|boottest|cluster\.vcov|multiwayvcov)\b",
    re.IGNORECASE,
)
_R_FIXEST_DISABLE_CLUST_RE = re.compile(
    r"\b(?:vcov\s*=\s*['\"](?:iid|hetero|HC1|HC0|HC2|HC3)['\"]|se\s*=\s*['\"](?:standard|iid|hetero)['\"])",
    re.IGNORECASE,
)
_R_LEAD_CALL_RE = re.compile(
    r"\b(?:dplyr::)?lead\s*\(|"
    r"\b(?:data\.table::)?shift\s*\([^)]*type\s*=\s*['\"]lead['\"]|"
    r"\bstats::lag\s*\([^)]*k\s*=\s*-\d+|"
    r"\bfixest::f\s*\([^)]*,\s*[1-9]\d*\s*\)|"
    r"(?<![A-Za-z0-9_.])f\s*\(\s*[A-Za-z_]\w*\s*,\s*[1-9]\d*\s*\)",
    re.IGNORECASE,
)


def check_npe004_r(doc: CodeDocument) -> list[Alert]:
    """NPE-004 R: missing cluster SEs (plm/felm/feols-iid/lm-FE), RHS lead leakage, Synth/MatchIt post-treat contamination."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)
    has_r_cluster_vcov = bool(_R_CLUSTER_VCOV_RE.search(full_live))

    # Track treatment onset period and lead-constructed covariates
    treat_year: int | None = None
    lead_vars: set[str] = set()
    feols_fe_vars: set[str] = set()

    for st in stmts:
        m_ty = re.search(
            r"\b(?:treat(?:ment)?_?(?:year|period|time)|t0|t_?treat|trperiod|policy_?year|intervention_?year)\s*(?:<-|=)\s*(\d{1,4})\b",
            st.text,
            re.I,
        )
        if m_ty:
            treat_year = int(m_ty.group(1))
        m_asg = re.match(r"^\s*([A-Za-z][A-Za-z0-9_.$]*)\s*(?:<-|=)\s*(.+)$", st.text)
        if m_asg:
            lhs_v, rhs_v = m_asg.group(1), m_asg.group(2)
            base_v = lhs_v.split("$")[-1]
            if _R_LEAD_CALL_RE.search(rhs_v):
                if not re.search(r"(?:^|_)(?:y|outcome|target|depvar|return|wage|gdp)_?(?:next|lead|fut|t1|post)?$", base_v, re.I):
                    lead_vars.add(base_v)
            if re.search(r"\b(?:feols|fepois|feglm)\s*\(", rhs_v, re.I) and ("|" in rhs_v or "fixef" in rhs_v):
                feols_fe_vars.add(lhs_v)
        # Also catch mutate(lead_x = lead(x)) and data.table `df[, x_lead := shift(..., type = 'lead')]`
        for m_mut in re.finditer(r"([A-Za-z_]\w*)\s*:?=\s*(?:dplyr::)?lead\s*\(|([A-Za-z_]\w*)\s*:?=\s*(?:data\.table::)?shift\s*\([^)]*type\s*=\s*['\"]lead['\"]", st.text, re.I):
            col_n = m_mut.group(1) or m_mut.group(2)
            if col_n and not re.search(r"(?:^|_)(?:y|outcome|target|depvar|return|wage|gdp)_?(?:next|lead|fut|t1|post)?$", col_n, re.I):
                lead_vars.add(col_n)

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for st in stmts:
        txt = st.text
        if st.lineno in seen_lines:
            continue

        # --- Sub-pattern A: Missing Clustered SEs ---
        # 1. fixest::feols / fepois / feglm: clusters on 1st FE by default! Flag ONLY when vcov="iid"/se="standard" disables it!
        if re.search(r"\b(?:feols|fepois|feglm)\s*\(", txt, re.I) and ("|" in txt or re.search(r"\bfixef\s*=", txt)):
            if _R_FIXEST_DISABLE_CLUST_RE.search(txt):
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P1",
                        title="R `fixest::feols` explicitly disables default fixed-effect SE clustering",
                        message=(
                            f"`feols` with panel fixed effects at {doc.format_location(st.lineno)} explicitly overrides "
                            "default FE clustering with `vcov='iid'` / `se='standard'` / `vcov='hetero'`."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "feols_unclustered"},
                    )
                )
                continue
        elif feols_fe_vars and re.search(r"\b(?:summary|etable)\s*\(", txt, re.I) and _R_FIXEST_DISABLE_CLUST_RE.search(txt):
            if any(re.search(rf"\b{re.escape(fv)}\b", txt) for fv in feols_fe_vars):
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P1",
                        title="R `fixest` summary/etable explicitly overrides FE clustering to iid/standard SEs",
                        message=f"`summary`/`etable` at {doc.format_location(st.lineno)} disables FE-level clustered SEs on a panel model.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "fixest_summary_iid"},
                    )
                )
                continue

        # 2. plm::plm panel regression without clustered/panel-robust vcov
        if re.search(r"\b(?:plm::)?plm\s*\(", txt, re.I) and not has_r_cluster_vcov:
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-004",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="HIGH",
                    priority="P1",
                    title="R `plm` panel regression missing clustered / Driscoll-Kraay standard errors",
                    message=(
                        f"`plm()` at {doc.format_location(st.lineno)} reports unclustered default SEs without "
                        "`vcovHC(..., cluster=...)`, `vcovSCC()`, `vcovCL()`, or `coeftest()`."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "plm"},
                )
            )
            continue

        # 3. lfe::felm 4-part formula missing cluster slot (`| fe | 0 | 0` or missing 4th part)
        m_felm = re.search(r"\b(?:lfe::)?felm\s*\(([^,]+)", txt, re.I)
        if m_felm and "|" in m_felm.group(1):
            parts = [p.strip() for p in m_felm.group(1).split("|")]
            has_fe = len(parts) >= 2 and parts[1] not in ("0", "")
            has_clust_slot = len(parts) >= 4 and parts[3] not in ("0", "")
            if has_fe and not has_clust_slot and not has_r_cluster_vcov:
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P1",
                        title="R `lfe::felm` panel FE regression missing cluster variable in 4th formula slot",
                        message=(
                            f"`felm()` at {doc.format_location(st.lineno)} specifies fixed effects without a cluster "
                            "variable in the 4th formula slot (`y ~ x | fe1 + fe2 | 0 | cluster_var`)."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "felm"},
                    )
                )
                continue

        # 4. lm() with entity + time FE (`factor(firm_id) + factor(year)`) lacking cluster SEs
        if re.search(r"\blm\s*\(", txt) and not re.search(r"\blm_robust\s*\(", txt):
            facs = re.findall(r"(?:as\.)?factor\s*\(\s*([A-Za-z_]\w*)\s*\)", txt)
            has_t = any(re.search(r"year|yr|quarter|month|time|period|date|wave", f, re.I) for f in facs)
            has_u = any(re.search(r"id$|firm|state|county|fips|country|indiv|worker|school|unit|entity|panel|gvkey|hh", f, re.I) for f in facs)
            if has_u and has_t and not has_r_cluster_vcov:
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="HIGH",
                        priority="P1",
                        title="R two-way FE `lm()` regression missing clustered standard errors",
                        message=(
                            f"`lm()` with entity and time fixed effects ({', '.join(facs[:3])}) at "
                            f"{doc.format_location(st.lineno)} omits clustered SEs (`vcovCL`/`vcovCR`/`coeftest`)."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "lm_twfe"},
                    )
                )
                continue

        # 5. estimatr::lm_robust with fixed_effects lacking clusters=
        if re.search(r"\blm_robust\s*\(", txt) and re.search(r"\bfixed_effects\s*=", txt) and not re.search(r"\bclusters\s*=", txt):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="NPE-004",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="HIGH",
                    priority="P1",
                    title="R `estimatr::lm_robust` with fixed effects missing `clusters=`",
                    message=f"`lm_robust(..., fixed_effects=...)` at {doc.format_location(st.lineno)} omits `clusters=`.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "flaw_type": "missing_clustered_se", "func": "lm_robust"},
                )
            )
            continue

        # --- Sub-pattern B: Lookahead / Lead Variable Leakage on RHS of Formula ---
        if re.search(r"\b(?:lm|glm|feols|fepois|plm|felm|lm_robust|ivreg|train|randomForest|glmnet)\s*\(", txt, re.I) and "~" in txt:
            m_form = re.search(r"([A-Za-z0-9_.()\[\]$]+)\s*~\s*([^,)]+)", txt)
            if m_form:
                rhs_form = m_form.group(2)
                # Strip fixed-effects part after `|` so we only check predictors/controls
                rhs_pred = rhs_form.split("|", 1)[0]
                has_inline_lead = bool(_R_LEAD_CALL_RE.search(rhs_pred))
                matched_lvars = [lv for lv in lead_vars if re.search(rf"\b{re.escape(lv)}\b", rhs_pred)]
                if has_inline_lead or matched_lvars:
                    ctx_str = f"{txt} {st.nearby_comment}"
                    if not _ECON_PLACEBO_GUARD_RE.search(ctx_str):
                        seen_lines.add(st.lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="R lookahead / lead variable leakage on regression RHS",
                                message=(
                                    f"Regression formula at {doc.format_location(st.lineno)} includes future lead predictor(s) "
                                    "on the RHS outside a placebo/pre-trend/event-study specification."
                                ),
                                file=doc.path,
                                location=doc.format_location(st.lineno),
                                evidence={"language": "r", "flaw_type": "lookahead_lead_leakage_r", "lead_vars": matched_lvars[:5]},
                            )
                        )
                        continue

        # --- Sub-pattern C: Synthetic Control / Matching Post-Treatment Contamination ---
        if re.search(r"\b(?:Synth::)?dataprep\s*\(", txt, re.I):
            m_prior = re.search(r"time\.predictors\.prior\s*=\s*(?:c\s*\()?(\d+)\s*:\s*(\d+)", txt)
            m_ssr = re.search(r"time\.optimize\.ssr\s*=\s*(?:c\s*\()?(\d+)\s*:\s*(\d+)", txt)
            m_plot = re.search(r"time\.plot\s*=\s*(?:c\s*\()?(\d+)\s*:\s*(\d+)", txt)
            prior_end = int(m_prior.group(2)) if m_prior else None
            ssr_end = int(m_ssr.group(2)) if m_ssr else None
            plot_end = int(m_plot.group(2)) if m_plot else None

            contaminated = False
            reason = ""
            if treat_year is not None:
                if ssr_end is not None and ssr_end >= treat_year:
                    contaminated = True
                    reason = f"time.optimize.ssr ends at {ssr_end} >= treatment period {treat_year}"
                elif prior_end is not None and prior_end >= treat_year:
                    contaminated = True
                    reason = f"time.predictors.prior ends at {prior_end} >= treatment period {treat_year}"
            if not contaminated and ssr_end is not None and plot_end is not None and prior_end is not None:
                if ssr_end >= plot_end and plot_end > prior_end:
                    contaminated = True
                    reason = f"time.optimize.ssr ({ssr_end}) extends to end of time.plot ({plot_end}) past time.predictors.prior ({prior_end})"
            if contaminated:
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="R `Synth::dataprep` post-treatment period contaminates synthetic control weights",
                        message=f"`dataprep()` at {doc.format_location(st.lineno)} leaks post-treatment periods into pre-treatment weight fitting ({reason}).",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "synth_post_treatment_contamination_r", "reason": reason},
                    )
                )
                continue

        if re.search(r"\b(?:generate_predictor|augsynth)\s*\(", txt, re.I) and treat_year is not None:
            m_tw = re.search(r"time_window\s*=\s*(\d+)\s*:\s*(\d+)", txt)
            if m_tw and int(m_tw.group(2)) >= treat_year:
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="R `tidysynth`/`augsynth` predictor window includes post-treatment periods",
                        message=f"Synthetic control predictor window at {doc.format_location(st.lineno)} extends to {m_tw.group(2)} >= treatment period {treat_year}.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "synth_post_treatment_contamination_r", "window_end": int(m_tw.group(2)), "treat_year": treat_year},
                    )
                )
                continue

        if re.search(r"\b(?:MatchIt::)?matchit\s*\(|\b(?:WeightIt::)?weightit\s*\(|\bebalance\s*\(", txt, re.I):
            if _POST_TREAT_VAR_RE.search(txt) or _R_LEAD_CALL_RE.search(txt):
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="NPE-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="R propensity/matching weights contaminated by post-treatment outcome",
                        message=f"`matchit`/`weightit` at {doc.format_location(st.lineno)} includes post-treatment outcome variable(s) when fitting balancing weights.",
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "flaw_type": "matching_post_treatment_contamination_r"},
                    )
                )

    return alerts


# --- NPE-004 Python AST ---

_PY_TARGET_COL_RE = re.compile(
    r"(?:(?:^|_)(?:y|target|label|outcome|depvar|return|ret|wage|gdp|sales|price)_?(?:next|lead|fut|future|t1|t\+\d|ahead|post)?$|"
    r"^(?:next|lead|fut|future|post)_?(?:y|target|label|outcome|depvar|return|ret|wage|gdp|sales|price)$)",
    re.IGNORECASE,
)


def _is_negative_shift_call(node: ast.AST) -> int | None:
    """If `node` is `.shift(-k)` with integer k > 0 (or `periods=-k`), return k else None."""
    if not isinstance(node, ast.Call) or _get_call_name(node) != "shift":
        return None
    arg: ast.expr | None = None
    if node.args:
        arg = node.args[0]
    else:
        for kw in node.keywords:
            if kw.arg == "periods":
                arg = kw.value
                break
    if arg is None:
        return None
    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
        if isinstance(arg.operand, ast.Constant) and isinstance(arg.operand.value, (int, float)) and arg.operand.value > 0:
            return int(arg.operand.value)
    if isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0:
        return int(-arg.value)
    return None


def _py_nearby_comment(source_lines: list[str], lineno: int) -> str:
    lo = max(0, lineno - 3)
    hi = min(len(source_lines), lineno + 1)
    cmts: list[str] = []
    for ln in source_lines[lo:hi]:
        if "#" in ln:
            cmts.append(ln.split("#", 1)[1].strip())
    return " ".join(cmts)


def check_npe004_python(doc: CodeDocument) -> list[Alert]:
    """NPE-004 Python AST: PanelOLS/feols/smf missing cluster SEs, `.shift(-k)` lookahead, Synth/PS post-treat leakage."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    source_lines = doc.source.splitlines()
    live_nodes = _walk_live_nodes(tree)

    panel_model_vars: set[str] = set()
    twfe_smf_vars: set[str] = set()
    lead_vars: set[str] = set()
    lead_col_names: set[str] = set()
    treat_year: int | None = None

    # Pass 1: track panel models, lead variables/columns, and treatment onset period
    for n in live_nodes:
        if isinstance(n, ast.Assign):
            targets = _extract_assign_targets(n.targets)
            # Detect treatment period constant
            if isinstance(n.value, ast.Constant) and isinstance(n.value.value, int):
                for t in targets:
                    if re.search(r"^(?:treat(?:ment)?_?(?:year|period|time)|t0|t_?treat|trperiod|policy_?year)$", t, re.I):
                        treat_year = n.value.value

            # Detect PanelOLS or two-way FE smf.ols instances
            if isinstance(n.value, ast.Call):
                full_fn = _get_full_attr_name(n.value.func)
                cn = _get_call_name(n.value)
                if cn == "PanelOLS" or full_fn.endswith("PanelOLS.from_formula"):
                    panel_model_vars.update(targets)
                elif cn == "ols" and n.value.args and isinstance(n.value.args[0], ast.Constant) and isinstance(n.value.args[0].value, str):
                    fstr = n.value.args[0].value
                    c_facs = re.findall(r"C\(\s*([A-Za-z_]\w*)\s*\)", fstr)
                    has_t = any(re.search(r"year|yr|quarter|month|time|period|date|wave", f, re.I) for f in c_facs)
                    has_u = any(re.search(r"id$|firm|state|county|fips|country|indiv|worker|school|unit|entity|panel|gvkey|hh", f, re.I) for f in c_facs)
                    if has_u and has_t:
                        twfe_smf_vars.update(targets)

            # Detect df['col'] = ...shift(-k) or var = ...shift(-k)
            shift_k = None
            for sub in ast.walk(n.value):
                k = _is_negative_shift_call(sub)
                if k is not None:
                    shift_k = k
                    break
            if shift_k is not None:
                for tgt in n.targets:
                    if isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant) and isinstance(tgt.slice.value, str):
                        col_n = tgt.slice.value
                        if not _PY_TARGET_COL_RE.search(col_n):
                            lead_col_names.add(col_n)
                    elif isinstance(tgt, ast.Name):
                        if not _PY_TARGET_COL_RE.search(tgt.id):
                            lead_vars.add(tgt.id)

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for n in live_nodes:
        lineno = getattr(n, "lineno", 1)
        if lineno in seen_lines:
            continue

        # --- Sub-pattern A: Missing Clustered SEs in Python Panel Regressions ---
        if isinstance(n, ast.Call):
            cn = _get_call_name(n)
            full_fn = _get_full_attr_name(n.func)

            # 1. PanelOLS(...).fit(...) or panel_mod.fit(...)
            if cn == "fit" and isinstance(n.func, ast.Attribute):
                recv = n.func.value
                is_panel_ols = False
                is_twfe_smf = False
                if isinstance(recv, ast.Name):
                    is_panel_ols = recv.id in panel_model_vars
                    is_twfe_smf = recv.id in twfe_smf_vars
                elif isinstance(recv, ast.Call):
                    r_full = _get_full_attr_name(recv.func)
                    r_cn = _get_call_name(recv)
                    if r_cn == "PanelOLS" or r_full.endswith("PanelOLS.from_formula"):
                        is_panel_ols = True
                    elif r_cn == "ols" and recv.args and isinstance(recv.args[0], ast.Constant) and isinstance(recv.args[0].value, str):
                        fstr = recv.args[0].value
                        c_facs = re.findall(r"C\(\s*([A-Za-z_]\w*)\s*\)", fstr)
                        has_t = any(re.search(r"year|yr|quarter|month|time|period|date|wave", f, re.I) for f in c_facs)
                        has_u = any(re.search(r"id$|firm|state|county|fips|country|indiv|worker|school|unit|entity|panel|gvkey|hh", f, re.I) for f in c_facs)
                        if has_u and has_t:
                            is_twfe_smf = True

                if is_panel_ols:
                    kw_map = {kw.arg: kw.value for kw in n.keywords if kw.arg}
                    cov_val = ""
                    if "cov_type" in kw_map and isinstance(kw_map["cov_type"], ast.Constant) and isinstance(kw_map["cov_type"].value, str):
                        cov_val = kw_map["cov_type"].value.lower()
                    has_clust_flag = (
                        cov_val in ("clustered", "kernel", "driscoll-kraay", "dk")
                        or ("cluster_entity" in kw_map and _is_constant_true(kw_map["cluster_entity"]))
                        or ("cluster_time" in kw_map and _is_constant_true(kw_map["cluster_time"]))
                        or ("clusters" in kw_map and not _is_constant_false(kw_map["clusters"]))
                    )
                    if not has_clust_flag:
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="HIGH",
                                priority="P1",
                                title="Python `PanelOLS.fit()` missing clustered standard errors",
                                message=(
                                    f"`PanelOLS.fit()` at {doc.format_location(lineno)} lacks `cov_type='clustered'` "
                                    "with `cluster_entity=True` / `cluster_time=True` / `clusters=` (or Driscoll-Kraay `cov_type='kernel'`)."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "flaw_type": "missing_clustered_se", "func": "PanelOLS"},
                            )
                        )
                        continue

                if is_twfe_smf:
                    kw_map = {kw.arg: kw.value for kw in n.keywords if kw.arg}
                    cov_val = ""
                    if "cov_type" in kw_map and isinstance(kw_map["cov_type"], ast.Constant) and isinstance(kw_map["cov_type"].value, str):
                        cov_val = kw_map["cov_type"].value.lower()
                    if cov_val not in ("cluster", "hac-panel", "nw-panel", "hac-groupsum"):
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="HIGH",
                                priority="P1",
                                title="Python two-way FE `statsmodels` OLS missing clustered standard errors",
                                message=(
                                    f"Two-way fixed-effects OLS `.fit()` at {doc.format_location(lineno)} omits "
                                    "`cov_type='cluster'` with `cov_kwds={'groups': ...}`."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "flaw_type": "missing_clustered_se", "func": "smf.ols_twfe"},
                            )
                        )
                        continue

            # 2. pyfixest.feols: clusters on 1st FE by default; flag ONLY when vcov="iid"/"HC1"/"hetero" disables it!
            if cn == "feols" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and "|" in n.args[0].value:
                vcov_kw = next((kw for kw in n.keywords if kw.arg == "vcov"), None)
                if vcov_kw is not None and isinstance(vcov_kw.value, ast.Constant) and isinstance(vcov_kw.value.value, str):
                    if vcov_kw.value.value.lower() in ("iid", "hc1", "hc2", "hc3", "hetero"):
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="HIGH",
                                priority="P1",
                                title="Python `pyfixest.feols` explicitly disables default FE SE clustering",
                                message=f"`feols(..., vcov={vcov_kw.value.value!r})` at {doc.format_location(lineno)} overrides default FE-level clustering.",
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "flaw_type": "missing_clustered_se", "func": "pyfixest.feols"},
                            )
                        )
                        continue

            # --- Sub-pattern B: `.shift(-k)` Lookahead Flowing into Features / RHS ---
            if cn in ("PanelOLS", "from_formula", "OLS", "ols", "feols", "fit", "train_test_split", "cross_val_score", "add_constant"):
                # Check formula strings for lead columns on RHS
                formula_str = ""
                if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) and "~" in n.args[0].value:
                    formula_str = n.args[0].value
                else:
                    for kw in n.keywords:
                        if kw.arg == "formula" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and "~" in kw.value.value:
                            formula_str = kw.value.value
                            break
                if formula_str:
                    rhs_f = formula_str.split("~", 1)[1].split("|", 1)[0]
                    matched_f_leads = [lc for lc in lead_col_names if re.search(rf"\b{re.escape(lc)}\b", rhs_f)]
                    if matched_f_leads:
                        ctx_c = f"{formula_str} {_py_nearby_comment(source_lines, lineno)}"
                        if not _ECON_PLACEBO_GUARD_RE.search(ctx_c):
                            seen_lines.add(lineno)
                            alerts.append(
                                Alert(
                                    rule_id="NPE-004",
                                    domain=DOMAIN_NAME,
                                    module=MODULE_NAME,
                                    severity="CRITICAL",
                                    priority="P0",
                                    title="Python lookahead `.shift(-k)` lead feature leaks into regression RHS",
                                    message=(
                                        f"Formula at {doc.format_location(lineno)} includes future-shifted predictor(s) "
                                        f"`{', '.join(matched_f_leads[:4])}` on the RHS."
                                    ),
                                    file=doc.path,
                                    location=doc.format_location(lineno),
                                    evidence={"language": "python", "flaw_type": "lookahead_shift_neg_leakage", "lead_cols": matched_f_leads[:5]},
                                )
                            )
                            continue

                # Check direct `.shift(-k)` or `lead_vars`/`lead_col_names` passed into feature args ONLY (never n.func!)
                arg_nodes: list[ast.AST] = list(n.args) + [kw.value for kw in n.keywords]
                call_toks: set[str] = set()
                has_inline_neg_shift = False
                for an in arg_nodes:
                    call_toks.update(_collect_names_attrs_strings(an))
                    if not has_inline_neg_shift and any(_is_negative_shift_call(sub) is not None for sub in ast.walk(an)):
                        has_inline_neg_shift = True
                used_leads = (call_toks & (lead_vars | lead_col_names))
                if has_inline_neg_shift or used_leads:
                    # For `.fit(X, y)` / `sm.OLS(y, X)` / `PanelOLS(y, X)` ensure lead is in features/exog, NOT target y!
                    if cn in ("fit", "OLS", "PanelOLS") and len(n.args) >= 2:
                        feat_arg = n.args[1] if cn in ("OLS", "PanelOLS") else n.args[0]
                        feat_toks = _collect_names_attrs_strings(feat_arg)
                        feat_has_shift = any(_is_negative_shift_call(sub) is not None for sub in ast.walk(feat_arg))
                        if not (feat_has_shift or (feat_toks & (lead_vars | lead_col_names))):
                            continue
                    ctx_c = f"{' '.join(sorted(call_toks))} {_py_nearby_comment(source_lines, lineno)}"
                    if not _ECON_PLACEBO_GUARD_RE.search(ctx_c):
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Python `.shift(-k)` lookahead variable leaks into model features/predictors",
                                message=(
                                    f"`{cn}()` at {doc.format_location(lineno)} consumes negative-shift future lead feature(s) "
                                    f"({', '.join(sorted(used_leads)[:4]) or '.shift(-k)'})."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "flaw_type": "lookahead_shift_neg_leakage", "func": cn, "leads": sorted(used_leads)[:5]},
                            )
                        )
                        continue

            # --- Sub-pattern C: Synthetic Control / Propensity Score Post-Treatment Contamination ---
            # 1. Propensity score / matching model fitted on treated using post-treatment outcome
            if cn == "fit" and len(n.args) >= 2:
                y_toks = _collect_names_attrs_strings(n.args[1])
                x_toks = _collect_names_attrs_strings(n.args[0])
                is_ps_target = any(re.search(r"^(?:treated|treat|treatment|d_?treat|is_?treated|w_?treat)$", t, re.I) for t in y_toks)
                if is_ps_target and any(_POST_TREAT_VAR_RE.search(t) for t in x_toks):
                    seen_lines.add(lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Python propensity-score model contaminated by post-treatment outcome",
                            message=(
                                f"Propensity-score `.fit()` at {doc.format_location(lineno)} includes post-treatment "
                                "outcome variable(s) when predicting treatment assignment."
                            ),
                            file=doc.path,
                            location=doc.format_location(lineno),
                            evidence={"language": "python", "flaw_type": "matching_post_treatment_contamination_py"},
                        )
                    )
                    continue

            # 2. pysyncon Dataprep / SyntheticControl with post-treatment periods in optimization window
            if cn in ("Dataprep", "Synth", "AugSynth", "SyntheticControl"):
                if treat_year is not None:
                    for kw in n.keywords:
                        if kw.arg in ("time_predictors_prior", "time_optimize_ssr", "pre_periods"):
                            nums = [
                                sub.value
                                for sub in ast.walk(kw.value)
                                if isinstance(sub, ast.Constant) and isinstance(sub.value, int)
                            ]
                            # Handle `range(1990, 2005)` -> max value is 2004 (end-1)!
                            if isinstance(kw.value, ast.Call) and _get_call_name(kw.value) == "range" and len(kw.value.args) >= 2:
                                if isinstance(kw.value.args[1], ast.Constant) and isinstance(kw.value.args[1].value, int):
                                    nums = [kw.value.args[1].value - 1]
                            if any(num >= treat_year for num in nums):
                                seen_lines.add(lineno)
                                alerts.append(
                                    Alert(
                                        rule_id="NPE-004",
                                        domain=DOMAIN_NAME,
                                        module=MODULE_NAME,
                                        severity="CRITICAL",
                                        priority="P0",
                                        title=f"Python `{cn}` post-treatment lookahead in synthetic control weights",
                                        message=(
                                            f"`{cn}(..., {kw.arg}=...)` at {doc.format_location(lineno)} includes "
                                            f"post-treatment period(s) >= {treat_year} in weight optimization."
                                        ),
                                        file=doc.path,
                                        location=doc.format_location(lineno),
                                        evidence={"language": "python", "flaw_type": "synth_post_treatment_contamination_py", "kwarg": kw.arg, "treat_year": treat_year},
                                    )
                                )
                                break

        # Also catch `X = df[['x1', 'x_lead']]` and `X_ps = df[['age', 'y_post']]`
        if isinstance(n, ast.Assign):
            targets = _extract_assign_targets(n.targets)
            if lead_col_names and any(re.search(r"^(?:X|X_\w+|features|exog|controls|predictors|covariates)$", t) for t in targets):
                rhs_toks = _collect_names_attrs_strings(n.value)
                hit_leads = rhs_toks & lead_col_names
                if hit_leads:
                    ctx_c = f"{' '.join(sorted(rhs_toks))} {_py_nearby_comment(source_lines, lineno)}"
                    if not _ECON_PLACEBO_GUARD_RE.search(ctx_c):
                        seen_lines.add(lineno)
                        alerts.append(
                            Alert(
                                rule_id="NPE-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Python `.shift(-k)` lead column included in feature matrix `X`",
                                message=(
                                    f"Feature matrix assignment `{targets[0]}` at {doc.format_location(lineno)} "
                                    f"includes future-shifted column(s) `{', '.join(sorted(hit_leads)[:4])}`."
                                ),
                                file=doc.path,
                                location=doc.format_location(lineno),
                                evidence={"language": "python", "flaw_type": "lookahead_shift_neg_leakage", "lead_cols": sorted(hit_leads)[:5]},
                            )
                        )
            # Also catch `X_ps = df[['age', 'y_post']]` used for propensity score
            if lineno not in seen_lines and any(re.search(r"^(?:X_?ps|ps_?features|ps_?X|match_?vars|propensity_?X)$", t, re.I) for t in targets):
                rhs_toks = _collect_names_attrs_strings(n.value)
                if any(_POST_TREAT_VAR_RE.search(t) for t in rhs_toks):
                    seen_lines.add(lineno)
                    alerts.append(
                        Alert(
                            rule_id="NPE-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="CRITICAL",
                            priority="P0",
                            title="Python propensity-score covariate matrix includes post-treatment outcome",
                            message=f"`{targets[0]}` at {doc.format_location(lineno)} includes post-treatment outcome variable(s).",
                            file=doc.path,
                            location=doc.format_location(lineno),
                            evidence={"language": "python", "flaw_type": "matching_post_treatment_contamination_py"},
                        )
                    )

    return alerts


def check_npe004_code(doc: CodeDocument) -> list[Alert]:
    if doc.language == "stata":
        return check_npe004_stata(doc)
    if doc.language == "r":
        return check_npe004_r(doc)
    if doc.language == "python":
        return check_npe004_python(doc)
    return []
