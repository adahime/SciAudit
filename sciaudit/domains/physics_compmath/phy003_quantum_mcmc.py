"""Modular domain submodule `physics_compmath.phy003_quantum_mcmc` (SciAudit v1.0)."""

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
    _collect_names,
    _collect_names_and_attrs,
    _eval_const_scalar,
    _eval_real_literal,
    _extract_assign_targets,
    _extract_imports,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_true,
    _norm_header,
    _parse_numeric_cell,
    _raw_cell,
    _walk_live_nodes,
    ast,
    np,
    re,
)
from .phy002_pinn import (
    _expr_refs_test,
    _expr_refs_train,
)


# =============================================================================
# 4. PHY-003: Quantum Mechanics Axiom Violations & Unburned/IID MCMC/MD Error Bars
# =============================================================================

_SIGNED_OR_DIFF_MODIFIER_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:delta|diff|difference|change|shift|gain|drop|improv\w*|"
    r"resid(?:ual)?|anom(?:aly)?|bias|err(?:or)?|std|sd|sem|stderr|se|var(?:iance)?|"
    r"log\d*|ln|db|decibel|signed|grad(?:ient)?|deriv(?:ative)?|slope|rate|offset|"
    r"z_?score|zscore|perturbation|fluctuation|relative|ratio)(?:$|[_\s\-\)\]/])",
    re.IGNORECASE,
)

_QUANTUM_UNIT_01_HDR_RE = re.compile(
    r"^(?:(?:state|gate|process|avg|average|bell|entanglement|channel|circuit|quantum|readout|tomography)_?)?fidelity|"
    r"^(?:(?:state|dm|rho)_?)?purity$|^tr_?rho2$|^trace_?rho_?sq$|"
    r"^(?:wootters_?|qubit_?)?concurrence$|"
    r"^trace_?dist(?:ance)?$",
    re.IGNORECASE,
)
_QUANTUM_NONNEG_HDR_RE = re.compile(
    r"^(?:entanglement_?entropy|von_?neumann_?entropy|renyi_?entropy|"
    r"(?:logarithmic_?|log_?)?negativity|quantum_?mutual_?info(?:rmation)?)$",
    re.IGNORECASE,
)
_QUANTUM_EXEMPT_ENTROPY_RE = re.compile(
    r"(?:conditional|coherent|relative_?entropy_?diff)",
    re.IGNORECASE,
)
_QUANTUM_DM_TRACE_HDR_RE = re.compile(
    r"^(?:rho_?trace|dm_?trace|density_?matrix_?trace|tr_?rho|trace_?rho)$",
    re.IGNORECASE,
)
_QUANTUM_UNNORM_EXEMPT_RE = re.compile(r"(?:unnorm|subnorm|post_?select|partial|raw_)", re.IGNORECASE)
_QUANTUM_CHSH_HDR_RE = re.compile(
    r"^(?:chsh|chsh_?s|bell_?s|chsh_?val(?:ue)?|chsh_?score|bell_?chsh|s_?chsh)$",
    re.IGNORECASE,
)
_PR_BOX_EXEMPT_RE = re.compile(
    r"(?:pr[_\-\s]?box|popescu[_\-\s]?rohrlich|no[_\-\s]?signaling|nosignaling|non[_\-\s]?signaling|"
    r"post[_\-\s]?quantum|superquantum|algebraic[_\-\s]?bound|ns[_\-\s]?bound|cglmp|mermin|svetlichny|\bgpt\b)",
    re.IGNORECASE,
)

_TSIRELSON_BOUND = 2.8285  # 2*sqrt(2) ~= 2.8284271247


def _infer_col_is_percent(header: str, parsed_rows: list[tuple[int, float, bool]]) -> bool:
    if _PCT_HDR_RE.search(header) or any(x[2] for x in parsed_rows):
        return True
    vals = [x[1] for x in parsed_rows]
    n_unit = sum(1 for v in vals if 0.0 <= v <= 1.0)
    n_pct_mid = sum(1 for v in vals if 2.0 <= v <= 100.0)
    if n_pct_mid >= 1 and n_unit == 0:
        return True
    if n_pct_mid > n_unit and n_pct_mid >= 2:
        return True
    return False


def _classify_quantum_header(
    header: str,
    *,
    table_ctx_str: str,
    signed_cols: set[str],
) -> str | None:
    """Return quantum rule kind: 'unit_01', 'nonneg', 'dm_trace', 'chsh', or None."""
    h_clean = header.strip()
    h_norm = _norm_header(h_clean)
    if not h_norm or h_norm in signed_cols:
        return None
    if _SIGNED_OR_DIFF_MODIFIER_RE.search(h_clean):
        return None
    if _QUANTUM_UNIT_01_HDR_RE.match(h_norm):
        return "unit_01"
    if _QUANTUM_NONNEG_HDR_RE.match(h_norm) and not _QUANTUM_EXEMPT_ENTROPY_RE.search(h_clean):
        return "nonneg"
    if _QUANTUM_DM_TRACE_HDR_RE.match(h_norm):
        if _QUANTUM_UNNORM_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
            return None
        return "dm_trace"
    if _QUANTUM_CHSH_HDR_RE.match(h_norm):
        if _PR_BOX_EXEMPT_RE.search(f"{h_clean} {table_ctx_str}"):
            return None
        return "chsh"
    return None


def check_phy003_tabular(
    tables: Sequence[TableData],
    *,
    profile: ProfileSpec | None = None,
) -> list[Alert]:
    """PHY-003 Part A Tabular: Quantum fidelity/purity/concurrence/trace-dist/entropy/DM-trace/CHSH axioms."""
    signed_cols = {_norm_header(c) for c in (profile.signed_unbounded_columns if profile else ())}
    alerts: list[Alert] = []

    for tbl in tables:
        if not tbl.headers or not tbl.rows:
            continue
        headers = [h.strip() for h in tbl.headers]
        tbl_ctx = f"{tbl.name} {' '.join(tbl.caption_lines[:3])}"

        def _audit_series(label: str, kind: str, parsed: list[tuple[int, float, bool]], loc: str, row_labels: dict[int, str]) -> None:
            if not parsed:
                return
            bad: list[dict[str, Any]] = []
            if kind == "unit_01":
                is_pct = _infer_col_is_percent(label, parsed)
                hi = 100.01 if is_pct else 1.0001
                lo = -1e-4 if is_pct else -1e-6
                for idx_k, v, _ in parsed:
                    if v < lo or v > hi:
                        bad.append({"row": idx_k + 2, "value": v, "allowed": [0.0, 100.0 if is_pct else 1.0]})
                vtype = "quantum_unit_bound_violation"
                title = f"Quantum metric `{label}` violates [0, {'100%' if is_pct else '1'}] bound"
            elif kind == "nonneg":
                for idx_k, v, _ in parsed:
                    if v < -1e-6:
                        bad.append({"row": idx_k + 2, "value": v, "allowed": [0.0, "inf"]})
                vtype = "quantum_negative_entropy_or_negativity"
                title = f"Quantum entropy/negativity `{label}` is strictly negative"
            elif kind == "dm_trace":
                for idx_k, v, _ in parsed:
                    if abs(v - 1.0) > 1e-3:
                        bad.append({"row": idx_k + 2, "value": v, "expected": 1.0})
                vtype = "density_matrix_trace_not_one"
                title = f"Density matrix trace `{label}` violates Tr(rho) = 1"
            elif kind == "chsh":
                for idx_k, v, _ in parsed:
                    rl = row_labels.get(idx_k, "")
                    if _PR_BOX_EXEMPT_RE.search(rl):
                        continue
                    if abs(v) > _TSIRELSON_BOUND:
                        bad.append({"row": idx_k + 2, "value": v, "tsirelson_bound": 2.8284})
                vtype = "chsh_tsirelson_bound_violation"
                title = f"Bell/CHSH parameter `{label}` exceeds quantum Tsirelson bound 2*sqrt(2)"
            else:
                return

            if bad:
                ex = bad[0]
                alerts.append(
                    Alert(
                        rule_id="PHY-003",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=title,
                        message=(
                            f"{len(bad)} value(s) in `{label}` of '{tbl.name}' violate quantum mechanics "
                            f"axioms (e.g., row {ex['row']} reports {ex['value']:g})."
                        ),
                        file=tbl.source_file or tbl.name,
                        location=loc,
                        evidence={
                            "violation_type": vtype,
                            "column": label,
                            "n_violations": len(bad),
                            "examples": bad[:5],
                        },
                    )
                )

        # Column-oriented checks
        row_lbl_map = {
            r_idx: " ".join(str(c) for c in row[:2] if isinstance(c, str))
            for r_idx, row in enumerate(tbl.rows)
        }
        for j, h in enumerate(headers):
            kind = _classify_quantum_header(h, table_ctx_str=tbl_ctx, signed_cols=signed_cols)
            if kind is None:
                continue
            parsed: list[tuple[int, float, bool]] = []
            for r_idx, row in enumerate(tbl.rows):
                if j >= len(row):
                    continue
                v, has_pct = _parse_numeric_cell(row[j], _raw_cell(tbl, r_idx, j))
                if v is not None:
                    parsed.append((r_idx, v, has_pct))
            _audit_series(h, kind, parsed, f"sheet '{tbl.name}' col '{h}'", row_lbl_map)

        # Row-oriented transposed metric summary tables
        if len(headers) >= 2 and _norm_header(headers[0]) in ("metric", "metrics", "property", "quantity", "observable", "name"):
            for r_idx, row in enumerate(tbl.rows):
                if not row or not isinstance(row[0], str):
                    continue
                m_lbl = row[0].strip()
                kind = _classify_quantum_header(m_lbl, table_ctx_str=tbl_ctx, signed_cols=signed_cols)
                if kind is None:
                    continue
                parsed_r: list[tuple[int, float, bool]] = []
                col_lbls: dict[int, str] = {}
                for c_j in range(1, min(len(row), len(headers))):
                    if _SIGNED_OR_DIFF_MODIFIER_RE.search(headers[c_j]):
                        continue
                    v, has_pct = _parse_numeric_cell(row[c_j], _raw_cell(tbl, r_idx, c_j))
                    if v is not None:
                        parsed_r.append((c_j - 1, v, has_pct))
                        col_lbls[c_j - 1] = headers[c_j]
                _audit_series(m_lbl, kind, parsed_r, f"sheet '{tbl.name}' row '{m_lbl}'", col_lbls)

    return alerts


# --- PHY-003 Code Checks (Quantum Matrices / VQC Test-Opt + MCMC/MD Burn-in & IID SEM) ---

_DM_VAR_NAME_RE = re.compile(
    r"^(?:rho|rho_?[a-z0-9_]*|dm|dm_?[a-z0-9_]*|density_?matrix[a-z0-9_]*|state_?dm[a-z0-9_]*)$",
    re.IGNORECASE,
)
_QUANTUM_LIB_IMPORTS: frozenset[str] = frozenset({"qiskit", "pennylane", "cirq", "qutip", "netket", "quspin"})
_VQC_OBJ_RE = re.compile(r"(?:vqc|qnn|qsvc|qsvr|quantum_?clf|quantum_?model|sampler_?qnn|estimator_?qnn)", re.IGNORECASE)

_AUTO_WARMUP_SAMPLERS: frozenset[str] = frozenset(
    {"pymc", "pymc3", "stan", "pystan", "cmdstanpy", "numpyro", "dynesty", "ultranest", "bilby", "cobaya"}
)
_MCMC_MD_CONTEXT_IMPORTS: frozenset[str] = frozenset(
    {"emcee", "mdanalysis", "mdtraj", "openmm", "lammps", "hoomd", "pymbar", "alchemlyb"}
)
_CORRELATED_CHAIN_VAR_RE = re.compile(
    r"(?:^|_)(?:chain|chains|flatchain|flat_?chain|mcmc_?samples?|posterior_?samples?|"
    r"walker_?chain|samples?_?chain|trace_?samples?|traj_?(?:energy|vals?|obs|rmsd|rg|temp|pot)|"
    r"md_?(?:energy|traj|vals?|obs|series|rmsd)|pot_?energy_?traj|energy_?traj|observable_?traj)(?:$|_)",
    re.IGNORECASE,
)
_INDEPENDENT_SAMPLE_VAR_RE = re.compile(
    r"(?:replicates?|trials?|bootstrap|boot_?|independent|replica_?means?|block_?means?|"
    r"fold_?scores?|cv_?scores?|seeds?|n_?blocks?|n_?replicas?|n_?runs?)",
    re.IGNORECASE,
)
_AUTOCORR_OR_ESS_GUARD_RE = re.compile(
    r"(?:autocorr|get_?autocorr_?time|\btau\b|tau_?int|g_?stat|statistical_?inefficiency|"
    r"\bess\b|n_?eff|neff|effective_?sample_?size|block_?averag\w*|block_?means?|"
    r"flyvbjerg|blocking|pymbar|subsamplecorrelateddata|mcse|az\.ess|arviz\.ess|az\.summary)",
    re.IGNORECASE,
)
_SENTINEL_VALS: frozenset[float] = frozenset({-1.0, -99.0, -999.0, -9999.0})


def _extract_literal_2d_matrix(node: ast.AST) -> np.ndarray | None:
    """Extract a 2D square numeric/complex numpy matrix from `np.array([[...]])`, `Qobj([[...]])`, `DensityMatrix([[...]])`, or `[[...]]`."""
    target = node
    if isinstance(node, ast.Call):
        cn = _get_call_name(node)
        if cn in ("array", "asarray", "matrix", "tensor", "Qobj", "DensityMatrix") and node.args:
            target = node.args[0]
        else:
            return None
    if not isinstance(target, (ast.List, ast.Tuple)) or len(target.elts) < 2:
        return None
    rows: list[list[complex]] = []
    ncols: int | None = None
    for row_node in target.elts:
        if not isinstance(row_node, (ast.List, ast.Tuple)):
            return None
        if ncols is None:
            ncols = len(row_node.elts)
        elif len(row_node.elts) != ncols:
            return None
        parsed_row: list[complex] = []
        for elt in row_node.elts:
            v = _eval_const_scalar(elt)
            if v is None:
                return None
            parsed_row.append(v)
        rows.append(parsed_row)
    if ncols is None or len(rows) != ncols or ncols < 2:
        return None
    return np.asarray(rows, dtype=np.complex128)


def _check_density_matrix_axioms(mat: np.ndarray, name: str, lineno: int, doc: CodeDocument, emit_fn: Any) -> None:
    tr = complex(np.trace(mat))
    if abs(tr.real - 1.0) > 1e-3 or abs(tr.imag) > 1e-3:
        emit_fn(
            "CRITICAL",
            "P0",
            f"Density matrix `{name}` violates Tr(rho) = 1",
            f"Literal density matrix `{name}` at {doc.format_location(lineno)} has Tr(rho) = {tr.real:.4g}"
            f"{f'+{tr.imag:.3g}j' if abs(tr.imag) > 1e-6 else ''} != 1.",
            lineno,
            {"violation_type": "density_matrix_trace_not_one", "identifier": name, "trace_real": round(tr.real, 6)},
        )
        return
    if not np.allclose(mat, mat.conj().T, atol=1e-3):
        emit_fn(
            "CRITICAL",
            "P0",
            f"Density matrix `{name}` is non-Hermitian (rho != rho^dagger)",
            f"Literal density matrix `{name}` at {doc.format_location(lineno)} fails Hermiticity.",
            lineno,
            {"violation_type": "density_matrix_non_hermitian", "identifier": name},
        )
        return
    eigvals = np.linalg.eigvalsh(0.5 * (mat + mat.conj().T))
    min_ev = float(np.min(eigvals))
    if min_ev < -1e-4:
        emit_fn(
            "CRITICAL",
            "P0",
            f"Density matrix `{name}` has negative eigenvalue (violates positivity)",
            f"Literal density matrix `{name}` at {doc.format_location(lineno)} has minimum eigenvalue {min_ev:.5g} < 0.",
            lineno,
            {"violation_type": "density_matrix_negative_eigenvalue", "identifier": name, "min_eigenvalue": round(min_ev, 6)},
        )


def check_phy003_code(doc: CodeDocument) -> list[Alert]:
    """PHY-003 Code AST check:
      - Part A: Quantum literal scalars, literal density-matrix axioms, and VQC/QNN direct test-set optimization
      - Part B: Unburned `emcee` chains & naive IID SEM on correlated MCMC/MD chains
    """
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    imps = _extract_imports(live_nodes)
    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(severity: str, priority: str, title: str, message: str, lineno: int, evidence: dict[str, Any]) -> None:
        vt = str(evidence.get("violation_type", ""))
        key = ("PHY-003", lineno, vt)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="PHY-003",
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

    # Pre-check which density matrix vars get normalized (`rho = rho / np.trace(rho)`) later in the script
    normalized_dm_vars: set[str] = set()
    for node in live_nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Div):
            r_names = _collect_names_and_attrs(node.value.right)
            if "trace" in {x.lower() for x in r_names} or "tr" in {x.lower() for x in r_names}:
                normalized_dm_vars.update(_extract_assign_targets(list(node.targets)))
                normalized_dm_vars.update(_collect_names(node.value.left))

    # --- Part A1: Hardcoded quantum scalars & density matrices ---
    has_pr_box = bool(_PR_BOX_EXEMPT_RE.search(f"{Path(doc.path).name}\n{doc.source}"))

    def _check_quantum_scalar_literal(name: str, val: float, lineno: int, *, in_dict: bool) -> None:
        norm = _norm_header(name)
        if not in_dict and (norm.startswith("best_") or norm.startswith("init_") or norm.startswith("default_") or val in _SENTINEL_VALS):
            return
        kind = _classify_quantum_header(name, table_ctx_str="" if not has_pr_box else "pr_box", signed_cols=set())
        if kind is None:
            return
        if kind == "unit_01" and (val < -1e-6 or val > 1.0001):
            _emit(
                "CRITICAL",
                "P0",
                f"Impossible quantum metric constant `{name} = {val:g}`",
                f"Code reports `{name} = {val:g}` at {doc.format_location(lineno)}, outside quantum [0, 1] bounds.",
                lineno,
                {"violation_type": "quantum_unit_bound_violation", "identifier": name, "value": val},
            )
        elif kind == "nonneg" and val < -1e-6:
            _emit(
                "CRITICAL",
                "P0",
                f"Impossible negative quantum entropy/negativity `{name} = {val:g}`",
                f"Code reports `{name} = {val:g}` at {doc.format_location(lineno)} (< 0).",
                lineno,
                {"violation_type": "quantum_negative_entropy_or_negativity", "identifier": name, "value": val},
            )
        elif kind == "dm_trace" and abs(val - 1.0) > 1e-3:
            _emit(
                "CRITICAL",
                "P0",
                f"Impossible density matrix trace `{name} = {val:g}`",
                f"Code reports `{name} = {val:g}` at {doc.format_location(lineno)} (!= 1).",
                lineno,
                {"violation_type": "density_matrix_trace_not_one", "identifier": name, "value": val},
            )
        elif kind == "chsh" and abs(val) > _TSIRELSON_BOUND:
            _emit(
                "CRITICAL",
                "P0",
                f"CHSH parameter `{name} = {val:g}` exceeds quantum Tsirelson bound 2*sqrt(2)",
                f"Code reports `{name} = {val:g}` at {doc.format_location(lineno)} (> 2*sqrt(2) ~= 2.8284).",
                lineno,
                {"violation_type": "chsh_tsirelson_bound_violation", "identifier": name, "value": val},
            )

    for node in live_nodes:
        if isinstance(node, ast.Assign):
            lineno = getattr(node, "lineno", 1)
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id
                v_num = _eval_real_literal(node.value)
                if v_num is not None:
                    _check_quantum_scalar_literal(tname, v_num, lineno, in_dict=False)
                else:
                    is_dm_call = isinstance(node.value, ast.Call) and _get_call_name(node.value) in ("Qobj", "DensityMatrix")
                    if (
                        (_DM_VAR_NAME_RE.match(tname) or is_dm_call)
                        and tname not in normalized_dm_vars
                        and not _QUANTUM_UNNORM_EXEMPT_RE.search(tname)
                    ):
                        mat = _extract_literal_2d_matrix(node.value)
                        if mat is not None:
                            _check_density_matrix_axioms(mat, tname, lineno, doc, _emit)
        elif isinstance(node, ast.Dict):
            for k_n, v_n in zip(node.keys, node.values):
                if isinstance(k_n, ast.Constant) and isinstance(k_n.value, str):
                    v_num = _eval_real_literal(v_n)
                    if v_num is not None:
                        _check_quantum_scalar_literal(k_n.value, v_num, getattr(v_n, "lineno", getattr(node, "lineno", 1)), in_dict=True)

    # --- Part A2: Qiskit / PennyLane / Cirq VQC optimizing directly on X_test / y_test ---
    has_quantum_ctx = bool(imps & _QUANTUM_LIB_IMPORTS) or bool(
        re.search(r"\b(?:qml|qiskit|cirq|vqc|qnn|qnode|VariationalQuantumClassifier|EstimatorQNN|SamplerQNN)\b", doc.source)
    )
    if has_quantum_ctx:
        # Track cost/loss functions that reference X_test / y_test inside their body
        test_cost_fns: dict[str, list[str]] = {}
        for node in live_nodes:
            if isinstance(node, ast.FunctionDef):
                fn_l = node.name.lower()
                if any(k in fn_l for k in ("cost", "loss", "obj", "objective", "energy", "vqc", "circuit")):
                    te_h = _expr_refs_test(node, {}, set(), set())
                    if te_h and not _expr_refs_train(node, set()):
                        test_cost_fns[node.name] = te_h

        for node in live_nodes:
            if not isinstance(node, ast.Call):
                continue
            cn = _get_call_name(node)
            cline = getattr(node, "lineno", 1)
            # 1. `vqc.fit(X_test, y_test)` / `qnn.fit(X_test, y_test)`
            if cn == "fit" and isinstance(node.func, ast.Attribute):
                rv = _get_full_attr_name(node.func.value)
                if _VQC_OBJ_RE.search(rv) or bool(imps & _QUANTUM_LIB_IMPORTS):
                    te_h = _expr_refs_test(node, {}, set(), set())
                    if te_h and not _expr_refs_train(node, set()):
                        _emit(
                            "CRITICAL",
                            "P0",
                            f"Quantum VQC/QNN `{rv}.fit()` trained directly on test split",
                            f"`{rv}.fit()` at {doc.format_location(cline)} fits quantum parameters directly on test data ({', '.join(te_h)}).",
                            cline,
                            {"violation_type": "vqc_optimize_on_test", "func": f"{rv}.fit", "test_vars": te_h},
                        )
            # 2. PennyLane `opt.step(cost_fn, params)` / `opt.step_and_cost(...)` or `minimize(cost_fn, theta, args=(X_test, y_test))`
            elif cn in ("step", "step_and_cost", "minimize"):
                if cn == "step" and isinstance(node.func, ast.Attribute):
                    rv = _get_full_attr_name(node.func.value).lower()
                    if not any(k in rv for k in ("opt", "optimizer", "adam", "gd", "qng", "spsa", "cobyla")):
                        continue
                te_h = _expr_refs_test(node, {}, set(), set())
                arg_names = _collect_names(node)
                for fn_name, fn_te in test_cost_fns.items():
                    if fn_name in arg_names:
                        te_h = sorted(set(te_h) | set(fn_te))
                if te_h and not _expr_refs_train(node, set()):
                    _emit(
                        "CRITICAL",
                        "P0",
                        f"Quantum variational optimizer `{cn}()` optimizes directly on test set",
                        f"Variational optimization `{cn}()` at {doc.format_location(cline)} evaluates test-tainted {', '.join(te_h)}.",
                        cline,
                        {"violation_type": "vqc_optimize_on_test", "func": cn, "test_vars": te_h},
                    )

    # --- Part B: MCMC / MD Burn-in & Autocorrelation Error-Bar Bug ---
    # Strict 0-FP Guard: NEVER fire on auto-warmup / nested samplers!
    if imps & _AUTO_WARMUP_SAMPLERS:
        return alerts

    has_emcee = ("emcee" in imps) or bool(re.search(r"\b(?:EnsembleSampler|PTSampler)\b", doc.source))
    has_mcmc_or_md_ctx = (
        has_emcee
        or bool(imps & _MCMC_MD_CONTEXT_IMPORTS)
        or bool(re.search(r"\b(?:metropolis|gibbs_?sampl|mcmc|molecular_?dynamics|verlet|thermostat|md_?traj)\b", doc.source, re.IGNORECASE))
    )

    # B1. Unburned `emcee` chain extraction (`get_chain(flat=True)` without discard/thin, or `.flatchain`)
    # Skip pure I/O serialization helper modules (e.g. `io/write_results.py` receiving an already-burned `sampler`
    # parameter) that never instantiate `EnsembleSampler` or call `run_mcmc()`.
    has_emcee_run = bool(re.search(r"\b(?:run_mcmc|EnsembleSampler|PTSampler|\.sample\s*\()", doc.source))
    is_pure_io_serializer = (
        not has_emcee_run
        and bool(re.search(r"(?:^|[/\\])(?:io|writers?|export|serializ)\b|write_?results|to_?struct", doc.path, re.IGNORECASE))
    )
    if has_emcee and not is_pure_io_serializer:
        # Check whether `sampler.reset()` is called (burn-in -> reset -> production run is CLEAN!)
        reset_lines: set[int] = set()
        # Check downstream burn-in trimming calls (e.g. NumCosmo `mcat.trim(burin_steps)`, GetDist `removeBurn(...)`)
        trim_burn_lines: list[int] = []
        trimmed_objs: set[str] = set()
        _TRIM_BURN_FUNCS = frozenset(
            {"trim", "removeburn", "remove_burn", "remove_burn_in", "discard_burnin", "drop_burn", "burn_in"}
        )
        _HELPER_BURN_CALL_RE = re.compile(
            r"(?:burn_?in|emcee_?burn|run_?burn|warmup|warm_?up|discard_?burn|trim_?burn)",
            re.IGNORECASE,
        )
        _BURN_KW_RE = re.compile(r"^(?:n_?burn|nburn|burn_?in|burnin|n_?warmup|discard)$", re.IGNORECASE)
        for n in live_nodes:
            if isinstance(n, ast.Call):
                cn = _get_call_name(n)
                cn_low = cn.lower()
                lno = getattr(n, "lineno", 1)
                if cn == "reset" or _HELPER_BURN_CALL_RE.search(cn_low):
                    reset_lines.add(lno)
                elif any(
                    kw.arg
                    and _BURN_KW_RE.match(kw.arg)
                    and ((_eval_real_literal(kw.value) is None) or (_eval_real_literal(kw.value) or 0.0) > 0)
                    for kw in n.keywords
                ):
                    reset_lines.add(lno)
                elif cn_low in _TRIM_BURN_FUNCS and (n.args or n.keywords):
                    # Verify the trim/burn argument is non-zero (either positive literal or variable like `burin_steps`)
                    arg_val = n.args[0] if n.args else n.keywords[0].value
                    av = _eval_real_literal(arg_val)
                    if av is None or av > 0:
                        trim_burn_lines.append(lno)
                        if isinstance(n.func, ast.Attribute):
                            trimmed_objs.add(_get_full_attr_name(n.func.value))
                        trimmed_objs.update(_collect_names(n))
                elif cn_low in ("add_chain", "mcsamples"):
                    for kw in n.keywords:
                        if kw.arg in ("discard", "burn", "burnin", "ignore_rows"):
                            kv = _eval_real_literal(kw.value)
                            if kv is None or kv > 0:
                                trim_burn_lines.append(lno)
                                trimmed_objs.update(_collect_names(n))

        # Track variables extracted from unburned `get_chain(flat=True)` / `.flatchain`, then check if sliced or trimmed!
        unburned_extractions: dict[str, tuple[int, str]] = {}
        unassigned_unburned: list[tuple[int, str]] = []
        burned_vars: set[str] = set()

        # Propagate variables fed into a trimmed catalog object (e.g. `mcat_emcee.add_from_array(chain_emcee)` + `mcat_emcee.trim(...)`)
        if trimmed_objs:
            for n in live_nodes:
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    recv_name = _get_full_attr_name(n.func.value)
                    if recv_name in trimmed_objs:
                        burned_vars.update(_collect_names(n))
                elif isinstance(n, ast.Assign):
                    tgts = _extract_assign_targets(list(n.targets))
                    if any(t in trimmed_objs for t in tgts):
                        burned_vars.update(_collect_names(n.value))

        def _has_downstream_trim(lno: int) -> bool:
            # Same-scope/cell burn-in trim call occurring after extraction (within 60 lines)
            return any(lno <= tl <= lno + 60 for tl in trim_burn_lines)

        def _has_nonzero_lower_slice(sub: ast.Subscript) -> bool:
            slices = list(sub.slice.elts) if isinstance(sub.slice, ast.Tuple) else [sub.slice]
            for sl in slices:
                if isinstance(sl, ast.Slice):
                    if sl.lower is not None:
                        lv = _eval_real_literal(sl.lower)
                        if lv is None or lv > 0:
                            return True
                    if sl.step is not None:
                        sv = _eval_real_literal(sl.step)
                        if sv is None or sv > 1:
                            return True
            return False

        for node in live_nodes:
            if isinstance(node, ast.Subscript):
                if _has_nonzero_lower_slice(node):
                    burned_vars.update(_collect_names(node.value))

        # Helper to check if a `get_chain(...)` call has discard > 0 or thin > 1
        def _is_unburned_get_chain(call: ast.Call) -> bool:
            if _get_call_name(call) not in ("get_chain", "get_blobs"):
                return False
            is_flat = False
            has_discard = False
            has_thin = False
            for kw in call.keywords:
                if kw.arg == "flat" and _is_constant_true(kw.value):
                    is_flat = True
                elif kw.arg == "discard":
                    dv = _eval_real_literal(kw.value)
                    if dv is None or dv > 0:
                        has_discard = True
                elif kw.arg == "thin":
                    tv = _eval_real_literal(kw.value)
                    if tv is None or tv > 1:
                        has_thin = True
            return is_flat and not has_discard and not has_thin

        for st in live_nodes:
            if isinstance(st, ast.Assign):
                lineno = getattr(st, "lineno", 1)
                if any(rl < lineno for rl in reset_lines):
                    continue
                val = st.value
                # Check if directly sliced at extraction: `sampler.flatchain[burn:]` or `sampler.get_chain(flat=True)[500:]`
                if isinstance(val, ast.Subscript) and _has_nonzero_lower_slice(val):
                    continue
                tgts = _extract_assign_targets(list(st.targets))
                if isinstance(val, ast.Call) and _is_unburned_get_chain(val):
                    for t in tgts:
                        unburned_extractions[t] = (lineno, "get_chain(flat=True)")
                elif isinstance(val, ast.Attribute) and val.attr == "flatchain":
                    for t in tgts:
                        unburned_extractions[t] = (lineno, ".flatchain")
            elif isinstance(st, ast.Call) and _is_unburned_get_chain(st):
                lineno = getattr(st, "lineno", 1)
                if any(rl < lineno for rl in reset_lines):
                    continue
                # Check if inside a Subscript with burn-in slice
                unassigned_unburned.append((lineno, "get_chain(flat=True)"))

        emitted_b1_lines: set[int] = set()
        for var_name, (lno, mech) in unburned_extractions.items():
            if var_name in burned_vars or _has_downstream_trim(lno) or lno in emitted_b1_lines:
                continue
            emitted_b1_lines.add(lno)
            _emit(
                "CRITICAL",
                "P0",
                f"Unburned `emcee` MCMC chain extracted via `{mech}` without `discard` or `thin`",
                (
                    f"`{var_name}` extracts `{mech}` at {doc.format_location(lno)} with no `discard > 0`, "
                    "no `thin > 1`, no prior `sampler.reset()`, and no burn-in slicing/trimming, contaminating "
                    "posterior inference with initial transient burn-in samples."
                ),
                lno,
                {"violation_type": "emcee_unburned_chain", "mechanism": mech, "var": var_name},
            )
        # Also catch inline `np.mean(sampler.get_chain(flat=True))` not bound to a variable
        bound_lines = {lno for lno, _ in unburned_extractions.values()}
        for lno, mech in unassigned_unburned:
            if lno in bound_lines or _has_downstream_trim(lno) or lno in emitted_b1_lines:
                continue
            # Ensure not directly subscripted in source line
            src_lines = doc.source.splitlines()
            line_txt = src_lines[lno - 1] if 1 <= lno <= len(src_lines) else ""
            if re.search(r"get_chain\([^)]*\)\s*\[", line_txt):
                continue
            emitted_b1_lines.add(lno)
            _emit(
                "CRITICAL",
                "P0",
                f"Unburned `emcee` MCMC chain extracted via `{mech}` without `discard` or `thin`",
                f"Inline `{mech}` at {doc.format_location(lno)} omits `discard > 0`, `thin > 1`, and `sampler.reset()`.",
                lno,
                {"violation_type": "emcee_unburned_chain", "mechanism": mech},
            )

    # B2. Naive IID SEM (`std(chain) / sqrt(len(chain))` or `scipy.stats.sem(chain)`) on correlated MCMC/MD chain
    has_autocorr_or_ess = bool(_AUTOCORR_OR_ESS_GUARD_RE.search(doc.source))
    if not has_autocorr_or_ess:
        # Track thinned variables (`thin > 1` or `[::step]`) and `N = len(chain)` aliases
        thinned_vars: set[str] = set()
        chain_len_vars: dict[str, str] = {}
        chain_vars_from_sampler: set[str] = set()

        for node in live_nodes:
            if isinstance(node, ast.Assign):
                tgts = _extract_assign_targets(list(node.targets))
                val = node.value
                # Detect thinned chains
                if isinstance(val, ast.Call) and _get_call_name(val) in ("get_chain", "subsampleCorrelatedData"):
                    for kw in val.keywords:
                        if kw.arg == "thin":
                            tv = _eval_real_literal(kw.value)
                            if tv is None or tv > 1:
                                thinned_vars.update(tgts)
                    if _get_call_name(val) == "subsampleCorrelatedData":
                        thinned_vars.update(tgts)
                    chain_vars_from_sampler.update(tgts)
                elif isinstance(val, ast.Attribute) and val.attr in ("flatchain", "chain"):
                    chain_vars_from_sampler.update(tgts)
                elif isinstance(val, ast.Subscript):
                    sl_list = list(val.slice.elts) if isinstance(val.slice, ast.Tuple) else [val.slice]
                    for sl in sl_list:
                        if isinstance(sl, ast.Slice) and sl.step is not None:
                            sv = _eval_real_literal(sl.step)
                            if sv is None or sv > 1:
                                thinned_vars.update(tgts)
                # Detect `n_samples = len(chain)` or `N = chain.shape[0]`
                if isinstance(val, ast.Call) and _get_call_name(val) == "len" and val.args:
                    a0n = _collect_names(val.args[0])
                    if len(a0n) == 1:
                        src_v = next(iter(a0n))
                        for t in tgts:
                            chain_len_vars[t] = src_v
                elif isinstance(val, ast.Subscript) and isinstance(val.value, ast.Attribute) and val.value.attr == "shape":
                    if isinstance(val.value.value, ast.Name):
                        for t in tgts:
                            chain_len_vars[t] = val.value.value.id

        def _is_correlated_chain_var(vname: str) -> bool:
            if not vname or vname in thinned_vars or _INDEPENDENT_SAMPLE_VAR_RE.search(vname):
                return False
            if vname in chain_vars_from_sampler or _CORRELATED_CHAIN_VAR_RE.search(vname):
                return True
            if has_mcmc_or_md_ctx and re.match(r"^(?:samples|energies|pot_?e|rmsd|rg|trace|theta_?samples|pos|traj)$", vname, re.IGNORECASE):
                return True
            return False

        def _extract_std_arg_var(expr: ast.AST) -> str | None:
            if isinstance(expr, ast.Call):
                cn = _get_call_name(expr).lower()
                if cn in ("std", "nanstd"):
                    if expr.args and isinstance(expr.args[0], (ast.Name, ast.Subscript)):
                        base = expr.args[0].value if isinstance(expr.args[0], ast.Subscript) else expr.args[0]
                        if isinstance(base, ast.Name):
                            return base.id
                    if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, (ast.Name, ast.Subscript)):
                        base = expr.func.value.value if isinstance(expr.func.value, ast.Subscript) else expr.func.value
                        if isinstance(base, ast.Name) and base.id not in ("np", "numpy", "jnp", "torch"):
                            return base.id
            return None

        def _denom_is_sqrt_len_of(expr: ast.AST, var_name: str) -> bool:
            # Matches `np.sqrt(len(x))`, `math.sqrt(x.shape[0])`, `np.sqrt(x.size)`, `np.sqrt(N)` where `N = len(x)`, or `len(x) ** 0.5`
            inner: ast.AST | None = None
            if isinstance(expr, ast.Call) and _get_call_name(expr) == "sqrt" and expr.args:
                inner = expr.args[0]
            elif isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Pow):
                exp_v = _eval_real_literal(expr.right)
                if exp_v is not None and abs(exp_v - 0.5) < 1e-6:
                    inner = expr.left
            if inner is None:
                return False
            if isinstance(inner, ast.Call) and _get_call_name(inner) == "len" and inner.args:
                return var_name in _collect_names(inner.args[0])
            if isinstance(inner, ast.Subscript) and isinstance(inner.value, ast.Attribute) and inner.value.attr == "shape":
                return var_name in _collect_names(inner.value.value)
            if isinstance(inner, ast.Attribute) and inner.attr == "size":
                return var_name in _collect_names(inner.value)
            if isinstance(inner, ast.Name) and chain_len_vars.get(inner.id) == var_name:
                return True
            return False

        for node in live_nodes:
            lineno = getattr(node, "lineno", 1)
            # Pattern 1: `std(chain) / sqrt(len(chain))`
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                vname = _extract_std_arg_var(node.left)
                if vname and _is_correlated_chain_var(vname) and _denom_is_sqrt_len_of(node.right, vname):
                    _emit(
                        "HIGH",
                        "P1",
                        f"Naive IID error bar `std({vname}) / sqrt(N)` on correlated MCMC/MD chain",
                        (
                            f"Dividing `std({vname})` by `sqrt(N)` at {doc.format_location(lineno)} assumes "
                            "independent samples and underestimates uncertainty by sqrt(2*tau_int) on correlated "
                            "MCMC/MD trajectories; use autocorrelation time, ESS, block averaging, or pymbar."
                        ),
                        lineno,
                        {"violation_type": "naive_iid_sem_on_correlated_chain", "var": vname, "mechanism": "std_over_sqrt_n"},
                    )
            # Pattern 2: `scipy.stats.sem(chain)` / `stats.sem(chain)` / `sem(chain)`
            elif isinstance(node, ast.Call) and _get_call_name(node) == "sem" and node.args:
                a0 = node.args[0]
                base = a0.value if isinstance(a0, ast.Subscript) else a0
                if isinstance(base, ast.Name) and _is_correlated_chain_var(base.id):
                    _emit(
                        "HIGH",
                        "P1",
                        f"Naive IID `sem({base.id})` on correlated MCMC/MD chain",
                        (
                            f"`sem({base.id})` at {doc.format_location(lineno)} computes IID standard error "
                            "on a correlated MCMC/MD time series without autocorrelation/ESS/block-averaging correction."
                        ),
                        lineno,
                        {"violation_type": "naive_iid_sem_on_correlated_chain", "var": base.id, "mechanism": "scipy_stats_sem"},
                    )

    return alerts
