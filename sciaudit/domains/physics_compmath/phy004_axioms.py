"""Modular domain submodule `physics_compmath.phy004_axioms` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import re
from typing import Any, Sequence
import numpy as np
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
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    ProfileSpec,
    Sequence,
    TableData,
    _PCT_HDR_RE,
    _eval_real_literal,
    _norm_header,
    _parse_numeric_cell,
    _raw_cell,
    _walk_live_nodes,
    ast,
    re,
)
from .phy003_quantum_mcmc import (
    _SENTINEL_VALS,
    _SIGNED_OR_DIFF_MODIFIER_RE,
    _infer_col_is_percent,
)


# =============================================================================
# 5. PHY-004: Thermodynamic, Conservation-Law & Physical Hard-Bound Violations
#             (Tabular + Code, Deduplicated with always-on STAT-006)
# =============================================================================

_KELVIN_EXPLICIT_HDR_RE = re.compile(
    r"^(?:temp_?k|temperature_?k|t_?kelvin|temp_?kelvin|temperature_?kelvin|"
    r"t_?k|t_?eff_?k|teff_?k|t_?eq_?k|t_?surf_?k|t_?gas_?k|t_?ion_?k|t_?elec_?k|"
    r"t_?crit_?k|t_?melt_?k|t_?boil_?k|t_?curie_?k|t_?neel_?k|t_?c_?k|kelvin)$",
    re.IGNORECASE,
)
_KELVIN_UNIT_IN_HDR_RE = re.compile(
    r"(?:temp(?:erature)?|^t(?:_[a-z]+)?)\s*(?:[\(\[]\s*k\s*[\)\]]|\bkelvin\b|\bin\s+k\b)",
    re.IGNORECASE,
)
_NON_KELVIN_TEMP_RE = re.compile(
    r"(?:celsius|fahrenheit|deg_?c|deg_?f|\(\s*°?\s*[cf]\s*\)|\[\s*°?\s*[cf]\s*\]|temp_?[cf]\b|t_?[cf]\b)",
    re.IGNORECASE,
)

_OPTICAL_FRAC_HDR_RE = re.compile(
    r"^(?:(?:spectral|solar|optical|thermal|total|avg|mean|hemispherical|surface|bond)_?)?"
    r"(?:transmittance|reflectance|absorptance|emissivity|albedo)$",
    re.IGNORECASE,
)
_OPTICAL_EXEMPT_RE = re.compile(
    r"(?:absorbance|geometric_?albedo|active_?gain|lasing|stimulated_?emission|metamaterial_?gain|amplified)",
    re.IGNORECASE,
)
_OPT_T_RE = re.compile(r"^(?:(?:spectral|solar|optical|total)_?)?transmittance$", re.IGNORECASE)
_OPT_R_RE = re.compile(r"^(?:(?:spectral|solar|optical|total)_?)?reflectance$", re.IGNORECASE)
_OPT_A_RE = re.compile(r"^(?:(?:spectral|solar|optical|total)_?)?absorptance$", re.IGNORECASE)

_EFFICIENCY_HDR_RE = re.compile(
    r"^(?:efficiency|pce|thermal_?efficiency|carnot_?efficiency|power_?conversion_?efficiency|"
    r"energy_?efficiency|solar_?efficiency|pv_?efficiency|turbine_?efficiency|engine_?efficiency|"
    r"heat_?engine_?efficiency|conversion_?efficiency|eta_?(?:thermal|carnot|pce|eff))$",
    re.IGNORECASE,
)
_EFFICIENCY_EXEMPT_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:cop|coefficient_?of_?performance|seer|eer|hspf|iqe|eqe|"
    r"internal_?quantum_?efficiency|external_?quantum_?efficiency|singlet_?fission|"
    r"quantum_?yield|plqy|multi_?exciton|scattering_?efficiency|extinction_?efficiency|"
    r"absorption_?efficiency|q_?ext|q_?sca|q_?abs|mie|luminous_?efficacy|heat_?pump|"
    r"refrigerator|chiller)(?:$|[_\s\-\)\]/])",
    re.IGNORECASE,
)

_NONNEG_PHYS_SCALAR_HDR_RE = re.compile(
    r"^(?:(?:total_|differential_)?cross_?section(?:_[a-z0-9]+)?|"
    r"half_?life(?:_(?:s|sec|ms|min|hr|d|yr|years?))?|t_?half|mean_?lifetime|"
    r"(?:bolometric_|xray_|solar_)?luminosity(?:_[a-z0-9]+)?|l_?bol|"
    r"mass_?msun|stellar_?mass|halo_?mass|bh_?mass|planet_?mass|mass_?(?:kg|g|gev|mev)|rest_?mass|invariant_?mass|"
    r"wavelength(?:_(?:nm|um|mm|m|angstrom|a))?|"
    r"freq(?:uency)?_(?:hz|khz|mhz|ghz|thz)|"
    r"(?:gas_|static_|abs_)?pressure_(?:pa|kpa|mpa|gpa|bar|atm|torr)|"
    r"density_?kg_?m3|mass_?density|number_?density|electron_?density|plasma_?density|column_?density|rho_?kg_?m3|"
    r"snr|signal_?to_?noise|"
    r"(?:spectral_)?flux_?density|"
    r"specific_heat|heat_?capacity|"
    r"(?:dynamic_|kinematic_|shear_)?viscosity)$",
    re.IGNORECASE,
)
_OBS_PHOTOMETRY_HDR_RE = re.compile(
    r"^(?:flux_?err|err_?flux|e_?flux|sigma_?flux|flux_?unc|mag|mag_?err|mjd|bjd|hjd|jd|band|filter)$",
    re.IGNORECASE,
)
_NONNEG_PHYS_EXEMPT_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:db|decibel|snr_?db|gauge|dark_?energy|tension|casimir|"
    r"charge_?density|spin_?density|current_?density|overdensity|density_?contrast|"
    r"heat_?flux|magnetic_?flux|net_?flux|co2_?flux|ch4_?flux|mass_?defect|mass_?balance|"
    r"imaginary|phonon_?imag|doppler|freq_?shift|wavelength_?shift)(?:$|[_\s\-\)\]/])",
    re.IGNORECASE,
)

_RELATIVISTIC_BETA_HDR_RE = re.compile(
    r"^(?:v_?over_?c|v_c|v_by_c|beta_?rel|relativistic_?beta|speed_?over_?c|vel_?over_?c|lorentz_?beta)$",
    re.IGNORECASE,
)
_RELATIVISTIC_EXEMPT_RE = re.compile(
    r"(?:apparent|beta_?app|superluminal|phase_?vel|group_?vel|pattern_?speed)",
    re.IGNORECASE,
)


def _classify_phy004_header(
    header: str,
    *,
    table_ctx_str: str,
    signed_cols: set[str],
) -> str | None:
    """Return physical law kind: 'kelvin', 'optical_frac', 'efficiency', 'nonneg_scalar', 'relativistic', or None."""
    h_clean = header.strip()
    h_norm = _norm_header(h_clean)
    if not h_norm or h_norm in signed_cols:
        return None
    # Note: allow `differential_cross_section` while blocking `_diff` / `delta_` modifiers!
    h_for_mod = re.sub(r"\bdifferential_?cross_?section\b", "cross_section", h_clean, flags=re.IGNORECASE)
    if _SIGNED_OR_DIFF_MODIFIER_RE.search(h_for_mod):
        return None

    # 1. Kelvin temperature
    if not _NON_KELVIN_TEMP_RE.search(h_clean):
        if _KELVIN_EXPLICIT_HDR_RE.match(h_norm) or _KELVIN_UNIT_IN_HDR_RE.search(h_clean):
            return "kelvin"

    # 2. Optical / radiative fractions
    if _OPTICAL_FRAC_HDR_RE.match(h_norm) and not _OPTICAL_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
        return "optical_frac"

    # 3. Thermodynamic / Carnot / PV efficiency
    if _EFFICIENCY_HDR_RE.match(h_norm) and not _EFFICIENCY_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
        return "efficiency"

    # 4. Relativistic speed ratio (check BEFORE generic scalars; NEVER bare `beta`)
    if _RELATIVISTIC_BETA_HDR_RE.match(h_norm) and not _RELATIVISTIC_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
        return "relativistic"

    # 5. Strictly non-negative physical scalars
    if _NONNEG_PHYS_SCALAR_HDR_RE.match(h_norm) and not _NONNEG_PHYS_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
        return "nonneg_scalar"

    return None


def check_phy004_tabular(
    tables: Sequence[TableData],
    *,
    profile: ProfileSpec | None = None,
    core_alerts: Sequence[Alert] | None = None,
) -> list[Alert]:
    """PHY-004 Tabular check: Kelvin, T/R/A fractions & conservation, efficiency, non-negative scalars, v/c <= 1."""
    signed_cols = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else ())}
    stat006_locs: set[tuple[str | None, str]] = set()
    for a in (core_alerts or ()):
        if a.rule_id.upper() == "STAT-006":
            stat006_locs.add((a.file, a.location or ""))

    alerts: list[Alert] = []

    for tbl in tables:
        if not tbl.headers or not tbl.rows:
            continue
        headers = [h.strip() for h in tbl.headers]
        tbl_ctx = f"{tbl.name} {' '.join(tbl.caption_lines[:3])}"
        row_lbl_map = {
            r_idx: " ".join(str(c) for c in row[:2] if isinstance(c, str))
            for r_idx, row in enumerate(tbl.rows)
        }

        def _audit_phy_series(
            label: str,
            kind: str,
            parsed: list[tuple[int, float, bool]],
            loc: str,
            labels_map: dict[int, str],
        ) -> bool:
            """Return `is_pct` for downstream optical T+R+A conservation check."""
            if not parsed:
                return False
            if (tbl.source_file or tbl.name, loc) in stat006_locs or (tbl.source_file, loc) in stat006_locs:
                return False

            bad: list[dict[str, Any]] = []
            is_pct = False

            if kind == "kelvin":
                for idx_k, v, _ in parsed:
                    if v < -1e-9:
                        bad.append({"row": idx_k + 2, "value": v, "min_allowed": 0.0})
                vtype = "negative_kelvin_temperature"
                title = f"Thermodynamically impossible negative Kelvin temperature in `{label}`"
            elif kind in ("optical_frac", "efficiency"):
                is_pct = _infer_col_is_percent(label, parsed)
                hi = 100.01 if is_pct else 1.0001
                lo = -1e-4 if is_pct else -1e-6
                for idx_k, v, _ in parsed:
                    rl = labels_map.get(idx_k, "")
                    if kind == "efficiency" and _EFFICIENCY_EXEMPT_RE.search(rl):
                        continue
                    if kind == "optical_frac" and _OPTICAL_EXEMPT_RE.search(rl):
                        continue
                    if v < lo or v > hi:
                        bad.append({"row": idx_k + 2, "value": v, "allowed": [0.0, 100.0 if is_pct else 1.0]})
                vtype = "optical_fraction_out_of_bounds" if kind == "optical_frac" else "efficiency_out_of_bounds"
                title = (
                    f"Optical/radiative fraction `{label}` outside [0, {'100%' if is_pct else '1'}]"
                    if kind == "optical_frac"
                    else f"Thermodynamic/conversion efficiency `{label}` outside [0, {'100%' if is_pct else '1'}]"
                )
            elif kind == "nonneg_scalar":
                for idx_k, v, _ in parsed:
                    rl = labels_map.get(idx_k, "")
                    if _NONNEG_PHYS_EXEMPT_RE.search(rl):
                        continue
                    if v < -1e-9:
                        bad.append({"row": idx_k + 2, "value": v, "min_allowed": 0.0})
                vtype = "negative_nonneg_physical_scalar"
                title = f"Strictly non-negative physical quantity `{label}` reports negative value"
            elif kind == "relativistic":
                for idx_k, v, _ in parsed:
                    rl = labels_map.get(idx_k, "")
                    if _RELATIVISTIC_EXEMPT_RE.search(rl):
                        continue
                    if abs(v) > 1.0001:
                        bad.append({"row": idx_k + 2, "value": v, "max_abs_allowed": 1.0})
                vtype = "superluminal_relativistic_beta"
                title = f"Relativistic speed ratio `{label}` exceeds speed of light (|v/c| > 1)"
            else:
                return False

            if bad:
                ex = bad[0]
                alerts.append(
                    Alert(
                        rule_id="PHY-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=title,
                        message=(
                            f"{len(bad)} value(s) in `{label}` of '{tbl.name}' violate hard physical "
                            f"bounds (e.g., row {ex['row']} reports {ex['value']:g})."
                        ),
                        file=tbl.source_file or tbl.name,
                        location=loc,
                        evidence={
                            "violation_type": vtype,
                            "column": label,
                            "scale": "percent" if is_pct else "unit",
                            "n_violations": len(bad),
                            "examples": bad[:5],
                        },
                    )
                )
            return is_pct

        # --- Pass A: Column-wise hard physical bounds ---
        opt_t_j: int | None = None
        opt_r_j: int | None = None
        opt_a_j: int | None = None
        col_pct_map: dict[int, bool] = {}
        has_obs_photometry_cols = any(_OBS_PHOTOMETRY_HDR_RE.match(_norm_header(h)) for h in headers)

        for j, h in enumerate(headers):
            hn = _norm_header(h)
            # Exempt observational sky-subtracted flux_density when flux_err/mag/MJD photometry columns are present
            if has_obs_photometry_cols and "flux" in hn:
                continue
            kind = _classify_phy004_header(h, table_ctx_str=tbl_ctx, signed_cols=signed_cols)
            if kind is None:
                continue
            parsed: list[tuple[int, float, bool]] = []
            for r_idx, row in enumerate(tbl.rows):
                if j >= len(row):
                    continue
                v, has_pct = _parse_numeric_cell(row[j], _raw_cell(tbl, r_idx, j))
                if v is not None:
                    parsed.append((r_idx, v, has_pct))
            is_p = _audit_phy_series(h, kind, parsed, f"sheet '{tbl.name}' col '{h}'", row_lbl_map)
            col_pct_map[j] = is_p
            if kind == "optical_frac":
                if opt_t_j is None and _OPT_T_RE.match(hn):
                    opt_t_j = j
                elif opt_r_j is None and _OPT_R_RE.match(hn):
                    opt_r_j = j
                elif opt_a_j is None and _OPT_A_RE.match(hn):
                    opt_a_j = j

        # --- Pass B: Row-wise Optical Energy Conservation `T + R + A <= 1.005` (`<= 100.5%`) ---
        opt_cols = [c for c in (opt_t_j, opt_r_j, opt_a_j) if c is not None]
        if len(opt_cols) >= 2 and not _OPTICAL_EXEMPT_RE.search(tbl_ctx):
            any_pct = any(col_pct_map.get(c, False) for c in opt_cols)
            limit = 100.5 if any_pct else 1.005
            tra_bad: list[dict[str, Any]] = []
            for r_idx, row in enumerate(tbl.rows):
                if _OPTICAL_EXEMPT_RE.search(row_lbl_map.get(r_idx, "")):
                    continue
                vals: list[float] = []
                row_has_pct = any_pct
                for c in opt_cols:
                    if c < len(row):
                        v, hp = _parse_numeric_cell(row[c], _raw_cell(tbl, r_idx, c))
                        if v is not None:
                            vals.append(v)
                            row_has_pct = row_has_pct or hp
                if len(vals) >= 2:
                    row_lim = 100.5 if row_has_pct else 1.005
                    total = sum(vals)
                    if total > row_lim:
                        tra_bad.append({"row": r_idx + 2, "sum": round(total, 5), "limit": row_lim, "components": vals})
            if tra_bad:
                ex = tra_bad[0]
                col_names = [headers[c] for c in opt_cols]
                alerts.append(
                    Alert(
                        rule_id="PHY-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Optical energy conservation violation ({' + '.join(col_names)} > {ex['limit']:g})",
                        message=(
                            f"{len(tra_bad)} row(s) in '{tbl.name}' violate passive optical energy conservation "
                            f"T + R + A <= {'100%' if ex['limit'] > 10 else '1'} "
                            f"(e.g., row {ex['row']} sums to {ex['sum']:g})."
                        ),
                        file=tbl.source_file or tbl.name,
                        location=f"sheet '{tbl.name}' cols ({', '.join(col_names)})",
                        evidence={
                            "violation_type": "optical_energy_conservation_violation",
                            "columns": col_names,
                            "n_violations": len(tra_bad),
                            "examples": tra_bad[:5],
                        },
                    )
                )

        # --- Pass C: Transposed Row-Oriented Physical Summary Tables ---
        if len(headers) >= 2 and _norm_header(headers[0]) in ("metric", "metrics", "property", "quantity", "parameter", "observable", "name"):
            for r_idx, row in enumerate(tbl.rows):
                if not row or not isinstance(row[0], str):
                    continue
                m_lbl = row[0].strip()
                kind = _classify_phy004_header(m_lbl, table_ctx_str=tbl_ctx, signed_cols=signed_cols)
                if kind is None:
                    continue
                parsed_r: list[tuple[int, float, bool]] = []
                col_lbls: dict[int, str] = {}
                for c_j in range(1, min(len(row), len(headers))):
                    if _SIGNED_OR_DIFF_MODIFIER_RE.search(headers[c_j]):
                        continue
                    v, hp = _parse_numeric_cell(row[c_j], _raw_cell(tbl, r_idx, c_j))
                    if v is not None:
                        parsed_r.append((c_j - 1, v, hp))
                        col_lbls[c_j - 1] = headers[c_j]
                _audit_phy_series(m_lbl, kind, parsed_r, f"sheet '{tbl.name}' row '{m_lbl}'", col_lbls)

    return alerts


def check_phy004_code(
    doc: CodeDocument,
    *,
    profile: ProfileSpec | None = None,
) -> list[Alert]:
    """PHY-004 Code AST check: hardcoded physically impossible Kelvin, T/R/A, efficiency, scalar, and v/c constants."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    signed_cols = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else ())}
    live_nodes = _walk_live_nodes(tree)
    file_ctx = f"{Path(doc.path).name}\n{doc.source[:4000]}"
    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(title: str, message: str, lineno: int, evidence: dict[str, Any]) -> None:
        vt = str(evidence.get("violation_type", ""))
        key = ("PHY-004", lineno, vt)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="PHY-004",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    def _check_scalar(name: str, val: float, lineno: int, *, in_dict: bool) -> None:
        norm = _norm_header(name)
        if not in_dict and (norm.startswith("best_") or norm.startswith("init_") or norm.startswith("default_") or val in _SENTINEL_VALS):
            return
        kind = _classify_phy004_header(name, table_ctx_str="", signed_cols=signed_cols)
        if kind is None:
            return
        if kind == "kelvin" and val < -1e-9:
            _emit(
                f"Negative Kelvin temperature constant `{name} = {val:g}`",
                f"Code assigns `{name} = {val:g} K` at {doc.format_location(lineno)} (< 0 K).",
                lineno,
                {"violation_type": "negative_kelvin_temperature", "identifier": name, "value": val},
            )
        elif kind == "optical_frac":
            if _OPTICAL_EXEMPT_RE.search(file_ctx):
                return
            is_pct = bool(_PCT_HDR_RE.search(name))
            hi = 100.01 if is_pct else 1.0001
            if val < -1e-6 or val > hi:
                _emit(
                    f"Optical/radiative fraction constant `{name} = {val:g}` out of bounds",
                    f"Code assigns `{name} = {val:g}` at {doc.format_location(lineno)}, outside [0, {100 if is_pct else 1}].",
                    lineno,
                    {"violation_type": "optical_fraction_out_of_bounds", "identifier": name, "value": val},
                )
        elif kind == "efficiency":
            if _EFFICIENCY_EXEMPT_RE.search(file_ctx):
                return
            is_pct = bool(_PCT_HDR_RE.search(name))
            hi = 100.01 if is_pct else 1.0001
            if val < -1e-6 or val > hi:
                _emit(
                    f"Efficiency constant `{name} = {val:g}` out of bounds",
                    f"Code assigns `{name} = {val:g}` at {doc.format_location(lineno)}, outside [0, {100 if is_pct else 1}].",
                    lineno,
                    {"violation_type": "efficiency_out_of_bounds", "identifier": name, "value": val},
                )
        elif kind == "nonneg_scalar" and val < -1e-9:
            if _NONNEG_PHYS_EXEMPT_RE.search(file_ctx):
                return
            _emit(
                f"Negative non-negative physical scalar `{name} = {val:g}`",
                f"Code assigns `{name} = {val:g}` at {doc.format_location(lineno)} (< 0).",
                lineno,
                {"violation_type": "negative_nonneg_physical_scalar", "identifier": name, "value": val},
            )
        elif kind == "relativistic" and abs(val) > 1.0001:
            if _RELATIVISTIC_EXEMPT_RE.search(file_ctx):
                return
            _emit(
                f"Superluminal relativistic speed ratio `{name} = {val:g}`",
                f"Code assigns `{name} = {val:g}` at {doc.format_location(lineno)} (|v/c| > 1).",
                lineno,
                {"violation_type": "superluminal_relativistic_beta", "identifier": name, "value": val},
            )

    for node in live_nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            v_num = _eval_real_literal(node.value)
            if v_num is not None:
                _check_scalar(node.targets[0].id, v_num, getattr(node, "lineno", 1), in_dict=False)
        elif isinstance(node, ast.Dict):
            dict_tra: dict[str, float] = {}
            for k_n, v_n in zip(node.keys, node.values):
                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                    v_num = _eval_real_literal(v_n)
                    if v_num is not None:
                        lno = getattr(v_n, "lineno", getattr(node, "lineno", 1))
                        _check_scalar(k_n.value, v_num, lno, in_dict=True)
                        kn = _norm_header(k_n.value)
                        if _OPT_T_RE.match(kn):
                            dict_tra["T"] = v_num
                        elif _OPT_R_RE.match(kn):
                            dict_tra["R"] = v_num
                        elif _OPT_A_RE.match(kn):
                            dict_tra["A"] = v_num
            if len(dict_tra) >= 2 and not _OPTICAL_EXEMPT_RE.search(file_ctx):
                vals = list(dict_tra.values())
                is_p = any(v > 1.5 for v in vals)
                lim = 100.5 if is_p else 1.005
                if sum(vals) > lim:
                    _emit(
                        f"Optical energy conservation violation in dict literal (sum = {sum(vals):g} > {lim:g})",
                        f"Dict at {doc.format_location(getattr(node, 'lineno', 1))} reports optical fractions {dict_tra} summing to {sum(vals):g} > {lim:g}.",
                        getattr(node, "lineno", 1),
                        {"violation_type": "optical_energy_conservation_violation", "components": dict_tra, "sum": round(sum(vals), 5)},
                    )

    return alerts
