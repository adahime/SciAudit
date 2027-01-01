"""Unified SciAudit Execution Engine & Domain Plugin Registry (sciaudit.engine).

Orchestrates:
  1. 0.05s Repo DNA Auto-Profiler (or explicit profile selection)
  2. Universal Core Primitives (`taint_ast`, `leakage`, `statcheck`)
  3. Registered Domain Checker Plugins (`clinical`, `materials_chem`, etc.)
  4. Declarative profile suppression rules
  5. Claim-to-Code Methods Contract verification (`contract`)
"""

from __future__ import annotations

import importlib
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .core.contract import load_contract, verify_contract
from .core.leakage import (
    DEFAULT_GROUP_KEYS,
    audit_group_isolation_tables,
    audit_single_table_split_column,
    audit_tabular_split_tables,
    audit_xlsx_splits,
    pair_train_test_files,
)
from .core.reachability import build_reachability_index, prune_dead_alerts
from .core.rule_dsl import evaluate_declarative_rules, load_builtin_rules, load_rule_file
from .core.statcheck import audit_cross_table_ci_consistency, audit_table_stats
from .core.symbol_table import RepoSymbolTable, build_repo_symbol_table
from .core.taint_ast import TaintAnalysisFacts, scan_python_taint
from .io_utils import read_code_file, read_tables
from .profiler import build_ignore_dir_set, discover_project_files, profile_directory
from .profiles.loader import discover_builtin_profiles, load_profile
from .types import (
    Alert,
    AuditReport,
    CodeDocument,
    DomainCheckContext,
    DomainChecker,
    ProfileDetectionResult,
    ProfileSpec,
    TableData,
)

VERSION = "1.2.0"
CODENAME = "SciAudit"

_SCIAUDIT_PKG_DIR: Path = Path(__file__).resolve().parent
_SCIAUDIT_REPO_ROOT: Path | None = (
    _SCIAUDIT_PKG_DIR.parent
    if (_SCIAUDIT_PKG_DIR.parent / "pyproject.toml").is_file()
    and (_SCIAUDIT_PKG_DIR.parent / "sciaudit" / "engine.py").is_file()
    else None
)


def _looks_like_sciaudit_source_tree(resolved: Path) -> bool:
    """Detect a separate checked-out or extracted copy of SciAudit's own source tree."""
    for root in (resolved, *resolved.parents):
        pkg_dir = root / "sciaudit"
        if (
            (pkg_dir / "engine.py").is_file()
            and (pkg_dir / "core" / "taint_ast.py").is_file()
            and (pkg_dir / "core" / "statcheck.py").is_file()
        ):
            return resolved == root or resolved == pkg_dir or pkg_dir in resolved.parents
    return False


def is_sciaudit_self_target(target: str | Path) -> bool:
    """Return True when `target` points to SciAudit's own package or repository root."""
    try:
        resolved = Path(target).resolve()
    except OSError:
        return False
    if resolved == _SCIAUDIT_PKG_DIR or _SCIAUDIT_PKG_DIR in resolved.parents:
        return True
    if _SCIAUDIT_REPO_ROOT is not None and resolved == _SCIAUDIT_REPO_ROOT:
        return True
    return _looks_like_sciaudit_source_tree(resolved)

_HIGH_CONFIDENCE_RULE_IDS: frozenset[str] = frozenset(
    {
        "CORE-TAINT-001",
        "CORE-TAINT-002",
        "CORE-TAINT-003",
        "CORE-TAINT-004",
        "CORE-LEAK-004",
        "CORE-STAT-005",
        "AICV-001",
        "AICV-002",
        "AICV-003",
        "MAT-002",
        "MAT-003",
        "OMICS-002",
        "OMICS-003",
        "OMICS-004",
        "GEO-002",
        "GEO-003",
        "NPE-002",
        "PHY-002",
        "PHY-003",
        "CLIN-EVAL-001",
        "CLIN-DEPLOY-004",
        "DOC-STAT-001",
        "DOC-STAT-002",
        "DOC-STAT-003",
        "DOC-STAT-004",
        "DOC-STAT-005",
    }
)


_DETERMINISTIC_RULE_IDS: frozenset[str] = frozenset(
    {
        "STAT-006",
        "CORE-STAT-001",
        "CORE-STAT-003",
        "CORE-STAT-006",
        "CONTRACT-VIOLATION",
        "DOC-STAT-001",
        "DOC-STAT-002",
        "DOC-STAT-004",
        "DOC-STAT-005",
        "DOC-STAT-006",
        "TRI-MODAL-002",
    }
)
_DETERMINISTIC_P0_CODE_RULES: frozenset[str] = frozenset(
    {
        "CORE-TAINT-003",
        "AICV-002",
        "MAT-003",
        "GEO-003",
        "CORE-STAT-005",
    }
)
_DETERMINISTIC_CODE_PATTERNS: frozenset[str] = frozenset(
    {
        "concat_dataset_train_test",
        "val_equals_test_alias",
        "lightning_monitor_test",
        "lightning_fit_val_test",
        "lightning_test_step_save",
        "lightning_test_step_log_val",
        "fit_eval_set_test",
        "fit_val_dataloaders_test",
        "fit_validation_data_test",
        "fit_valid_sets_test",
        "hf_trainer_eval_test",
        "scheduler_step_test",
        "early_stopping_test",
        "quantum_unit_bound_violation",
        "quantum_negative_entropy_or_negativity",
        "density_matrix_trace_not_one",
        "chsh_tsirelson_bound_violation",
        "vqc_optimize_on_test",
    }
)


def _assign_certainty(alert: Alert) -> Alert:
    """Populate `alert.certainty` and tier `alert.confidence` consistently across rules."""
    ev = alert.evidence or {}
    ev_cert = str(ev.get("certainty") or "").upper()
    if ev_cert in ("DETERMINISTIC", "HIGH_CONFIDENCE", "ADVISORY"):
        alert.certainty = ev_cert  # type: ignore[assignment]
        if "confidence" in ev:
            try:
                alert.confidence = float(ev["confidence"])
            except Exception:
                pass
        return alert
    rid = alert.rule_id.upper()
    ev_pat = str(ev.get("pattern") or ev.get("violation_type") or ev.get("leakage_type") or "").lower()
    if (
        (rid in _DETERMINISTIC_RULE_IDS and alert.priority == "P0")
        or (rid in _DETERMINISTIC_P0_CODE_RULES and alert.priority == "P0")
        or (alert.priority == "P0" and ev_pat in _DETERMINISTIC_CODE_PATTERNS)
    ):
        alert.certainty = "DETERMINISTIC"
        alert.confidence = 0.95
    elif rid in _HIGH_CONFIDENCE_RULE_IDS or rid in _DETERMINISTIC_RULE_IDS or alert.priority == "P0":
        alert.certainty = "HIGH_CONFIDENCE"
        alert.confidence = 0.85 if alert.priority == "P0" else 0.78
    else:
        alert.certainty = "ADVISORY"
        alert.confidence = 0.65 if alert.priority == "P1" else 0.55
    return alert

_CODE_EXTS = frozenset({".py", ".ipynb", ".r", ".rmd", ".do", ".m", ".js", ".ts"})
_TABLE_EXTS = frozenset({".csv", ".tsv", ".xlsx"})
_MAX_CODE_BYTES = 5 * 1024 * 1024
_MAX_TABLE_BYTES = 25 * 1024 * 1024
_MAX_XLSX_BYTES_FAST_GATE = 8 * 1024 * 1024
_MAX_XLSX_BYTES_STANDARD = 18 * 1024 * 1024
_BUILTIN_DOMAIN_MODULES = (
    "clinical",
    "materials_chem",
    "omics_bio",
    "geo_env_ts",
    "neuro_psych_econ",
    "ai_cv_nlp",
    "physics_compmath",
)

_DOMAIN_REGISTRY: dict[str, DomainChecker] = {}


def register_domain_checker(name: str, fn: DomainChecker) -> None:
    """Register a domain-specific forensic checker plugin under `name`."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Domain checker name must be non-empty")
    if not callable(fn):
        raise TypeError(f"Domain checker for {name!r} must be callable")
    _DOMAIN_REGISTRY[key] = fn


def get_domain_checker(name: str) -> DomainChecker | None:
    """Return the registered domain checker for `name`, if any."""
    return _DOMAIN_REGISTRY.get(name.strip().lower())


def list_registered_domains() -> list[str]:
    """Return sorted names of all currently registered domain checkers."""
    return sorted(_DOMAIN_REGISTRY.keys())


def _autodiscover_domains(extra_names: Sequence[str] | None = None) -> None:
    """Lazily import known domain plugin modules, gracefully skipping missing ones."""
    names: list[str] = list(_BUILTIN_DOMAIN_MODULES)
    for n in (extra_names or ()):
        if n and n not in names:
            names.append(n)
    for dname in names:
        key = dname.strip().lower()
        if key in _DOMAIN_REGISTRY:
            continue
        mod_path = f"sciaudit.domains.{key}"
        try:
            importlib.import_module(mod_path)
        except ModuleNotFoundError as exc:
            # Ignore gracefully only when the domain module itself doesn't exist yet
            if exc.name in (mod_path, key, "sciaudit.domains"):
                continue
            raise


def _resolve_profiles(
    target: Path,
    profiles: str | Sequence[str] | None,
    all_profiles: dict[str, ProfileSpec],
    recursive: bool,
    include_tests: bool,
) -> tuple[list[ProfileSpec], ProfileDetectionResult | None]:
    if profiles is None or (isinstance(profiles, str) and profiles.strip().lower() == "auto"):
        det = profile_directory(
            target,
            available_profiles=all_profiles,
            recursive=recursive,
            include_tests=include_tests,
        )
        active_specs = [all_profiles[name] for name in det.active_profiles if name in all_profiles]
        if not active_specs and "general_ml" in all_profiles:
            active_specs = [all_profiles["general_ml"]]
        return active_specs, det

    if isinstance(profiles, str):
        req_names = [p.strip() for p in profiles.split(",") if p.strip()]
    else:
        req_names = [str(p).strip() for p in profiles if str(p).strip()]

    if not req_names or req_names == ["auto"]:
        return _resolve_profiles(target, "auto", all_profiles, recursive, include_tests)

    resolved: list[ProfileSpec] = []
    seen: set[str] = set()
    for name in req_names:
        if name.lower() == "auto":
            auto_specs, _ = _resolve_profiles(target, "auto", all_profiles, recursive, include_tests)
            for s in auto_specs:
                if s.name not in seen:
                    resolved.append(s)
                    seen.add(s.name)
            continue
        cand_path = Path(name)
        if cand_path.is_file():
            spec = load_profile(cand_path)
        elif name in all_profiles:
            spec = all_profiles[name]
        else:
            raise ValueError(
                f"Unknown profile {name!r}. Available profiles: {sorted(all_profiles.keys())}"
            )
        if spec.name not in seen:
            resolved.append(spec)
            seen.add(spec.name)
    return resolved, None


def _should_suppress_alert(alert: Alert, suppress_rules: Sequence[Any]) -> bool:
    """Check whether an alert is suppressed by declarative profile suppress_rules."""
    # Always-on hard mathematical & formula invariants (STAT-006 / P0 CORE-STAT-006) are NEVER suppressed.
    rid_up = alert.rule_id.upper()
    if rid_up == "STAT-006" or (rid_up == "CORE-STAT-006" and alert.priority == "P0"):
        return False
    haystack = f"{alert.title} {alert.message} {alert.evidence}"
    haystack_low = haystack.lower()
    for sr in suppress_rules:
        if isinstance(sr, str):
            if sr.strip().upper() == alert.rule_id.upper():
                return True
        elif isinstance(sr, dict):
            rid = str(sr.get("rule_id", "")).strip()
            pat = str(sr.get("pattern", "")).strip()
            kws = sr.get("context_keywords")
            if rid and rid != "*" and rid.upper() != alert.rule_id.upper():
                continue
            if pat:
                try:
                    if re.search(pat, haystack, re.IGNORECASE):
                        return True
                except re.error:
                    continue
            elif isinstance(kws, list) and kws:
                if any(str(kw).lower() in haystack_low for kw in kws if kw):
                    return True
            elif rid and rid.upper() == alert.rule_id.upper():
                return True
    return False


def _deduplicate_alerts(alerts: list[Alert]) -> list[Alert]:
    seen: set[tuple[str, str | None, str | None, str]] = set()
    out: list[Alert] = []
    for a in alerts:
        key = (a.rule_id, a.file, a.location, a.title)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out


def audit_targets(
    targets: Sequence[str | Path],
    *,
    profiles: str | Sequence[str] = "auto",
    contract: dict[str, Any] | str | Path | None = None,
    recursive: bool = True,
    tol: float = 1e-10,
    include_tests: bool = False,
    mode: str = "standard",
    custom_rules: Sequence[str | Path] | None = None,
) -> AuditReport:
    """Audit 1..N mixed folders, archives (`.zip`/`.tar*`), and individual files in one consolidated pass."""
    return audit_directory(
        targets,
        profiles=profiles,
        contract=contract,
        recursive=recursive,
        tol=tol,
        include_tests=include_tests,
        mode=mode,
        custom_rules=custom_rules,
    )


def _audit_staged_multi_or_nested(
    targets: Sequence[str | Path],
    *,
    t_start: float,
    ignore_dirs: set[str] | None,
    recursive: bool,
    audit_kwargs: dict[str, Any],
) -> AuditReport:
    import shutil

    from .core.archive_scan import is_supported_archive, remap_audit_report, stage_targets_workspace

    tmp_dir, scan_root, path_remap, stage_errors, target_label = stage_targets_workspace(
        targets,
        ignore_dirs=ignore_dirs,
        recursive=recursive,
    )
    try:
        kw = dict(audit_kwargs)
        kw["_already_staged"] = True
        n_container_targets = sum(
            1 for t in targets if Path(t).is_dir() or is_supported_archive(t)
        )
        kw["_isolate_cross_table_slots"] = len(targets) > 1 and n_container_targets >= 2
        rep = audit_directory(scan_root, **kw)
        rep.total_runtime_ms = (time.perf_counter() - t_start) * 1000.0
        return remap_audit_report(
            rep,
            scan_root=scan_root,
            target_label=target_label,
            path_remap=path_remap,
            extra_errors=stage_errors,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def audit_directory(
    path: str | Path | Sequence[str | Path],
    profiles: str | Sequence[str] = "auto",
    contract: dict[str, Any] | str | Path | None = None,
    recursive: bool = True,
    tol: float = 1e-10,
    include_tests: bool = False,
    mode: str = "standard",
    custom_rules: Sequence[str | Path] | None = None,
    *,
    _already_staged: bool = False,
    _isolate_cross_table_slots: bool = False,
) -> AuditReport:
    """Run decoupled SciAudit core primitives + active domain plugins + Methods Contract."""
    t_start = time.perf_counter()
    forward_kwargs: dict[str, Any] = {
        "profiles": profiles,
        "contract": contract,
        "recursive": recursive,
        "tol": tol,
        "include_tests": include_tests,
        "mode": mode,
        "custom_rules": custom_rules,
    }
    if not isinstance(path, (str, Path)):
        seq = list(path)
        if not seq:
            raise ValueError("At least one audit target is required.")
        if len(seq) > 1:
            base_ignores = build_ignore_dir_set(include_tests=include_tests)
            return _audit_staged_multi_or_nested(
                seq,
                t_start=t_start,
                ignore_dirs=base_ignores,
                recursive=recursive,
                audit_kwargs=forward_kwargs,
            )
        path = seq[0]

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Audit target does not exist: {target}")

    norm_mode = mode.strip().lower()
    from .core.archive_scan import audit_zip_archive, has_nested_archives, is_supported_archive

    if target.is_file() and is_supported_archive(target):
        return audit_zip_archive(
            target,
            version=VERSION,
            mode=norm_mode,
            t_start=t_start,
            audit_dir_fn=audit_directory,
            audit_kwargs=forward_kwargs,
        )

    if is_sciaudit_self_target(target):
        return AuditReport(
            tool="sciaudit",
            version=VERSION,
            target=str(target),
            active_profiles=["self_guard"],
            files_scanned=[],
            files_skipped=[],
            ignored_dirs=[],
            alerts=[],
            module_runtimes_ms={},
            total_runtime_ms=(time.perf_counter() - t_start) * 1000.0,
            parse_errors=[],
            profile_detection=None,
            observed_facts={
                "audit_mode": norm_mode,
                "self_scan_guard": True,
                "easter_egg": "uncle_sam",
            },
        )

    contract_dict = load_contract(contract) if contract is not None else None

    all_profiles = discover_builtin_profiles()
    active_specs, profile_det = _resolve_profiles(
        target, profiles=profiles, all_profiles=all_profiles, recursive=recursive, include_tests=include_tests
    )
    active_names = [s.name for s in active_specs]

    # Lazily discover domain plugins needed by active profiles (and built-ins)
    plugin_names = [s.domain_plugin for s in active_specs if s.domain_plugin]
    _autodiscover_domains(extra_names=plugin_names)

    # Merge ignore dirs, group keys, enabled primitives, and suppress_rules across active profiles
    ignore_dirs = build_ignore_dir_set(active_specs, include_tests=include_tests)
    all_files, ignored_dir_paths = discover_project_files(
        target, ignore_dirs=ignore_dirs, recursive=recursive, include_tests=include_tests
    )
    if not _already_staged and target.is_dir() and has_nested_archives(all_files):
        return _audit_staged_multi_or_nested(
            [target],
            t_start=t_start,
            ignore_dirs=ignore_dirs,
            recursive=recursive,
            audit_kwargs=forward_kwargs,
        )

    enabled_primitives: set[str] = set()
    group_keys: list[str] = list(DEFAULT_GROUP_KEYS)
    suppress_rules: list[Any] = []
    signed_unbounded_cols: list[str] = []
    for spec in active_specs:
        enabled_primitives.update(p.strip().lower() for p in spec.enabled_primitives)
        for gk in spec.group_keys:
            if gk not in group_keys:
                group_keys.append(gk)
        suppress_rules.extend(spec.suppress_rules)
        for sc in spec.signed_unbounded_columns:
            if sc not in signed_unbounded_cols:
                signed_unbounded_cols.append(sc)

    if contract_dict and contract_dict.get("group_column"):
        gcol = str(contract_dict["group_column"]).strip()
        if gcol and gcol not in group_keys:
            group_keys.append(gcol)

    temporal_strict = bool(
        contract_dict
        and str(contract_dict.get("split_level", "")).strip().lower()
        in ("temporal", "prospective", "chronological", "time")
    )

    supported_exts = _CODE_EXTS | _TABLE_EXTS
    scanned_paths = [p for p in all_files if p.suffix.lower() in supported_exts]
    skipped_paths = [p for p in all_files if p.suffix.lower() not in supported_exts]

    code_files = [p for p in scanned_paths if p.suffix.lower() in _CODE_EXTS]
    table_files = [p for p in scanned_paths if p.suffix.lower() in _TABLE_EXTS]

    parse_errors: list[dict[str, str]] = []
    runtimes: dict[str, float] = {}
    if profile_det is not None:
        runtimes["profiler"] = profile_det.runtime_ms

    norm_mode = mode.strip().lower()
    is_fast_gate = norm_mode in ("fast-gate", "strict-ci")

    # Parse tables once (skipping oversized raw dumps safely; standalone publisher workbooks up to 18 MB are always audited)
    tables_by_file: dict[Path, list[TableData]] = {}
    all_tables: list[TableData] = []
    xlsx_cap = _MAX_XLSX_BYTES_FAST_GATE if (is_fast_gate and bool(code_files)) else _MAX_XLSX_BYTES_STANDARD
    for tf in table_files:
        try:
            max_sz = xlsx_cap if tf.suffix.lower() == ".xlsx" else _MAX_TABLE_BYTES
            if tf.stat().st_size > max_sz:
                skipped_paths.append(tf)
                continue
            tbls = read_tables(tf)
            tables_by_file[tf] = tbls
            all_tables.extend(tbls)
        except Exception as exc:
            parse_errors.append(
                {"file": str(tf), "stage": "read_tables", "error": f"{type(exc).__name__}: {exc}"}
            )

    # Parse code documents once (skipping oversized generated bundles safely)
    code_docs: list[CodeDocument] = []
    for cf in code_files:
        try:
            if cf.stat().st_size > _MAX_CODE_BYTES:
                skipped_paths.append(cf)
                continue
            code_docs.append(read_code_file(cf))
        except Exception as exc:
            parse_errors.append(
                {"file": str(cf), "stage": "read_code_file", "error": f"{type(exc).__name__}: {exc}"}
            )

    core_alerts: list[Alert] = []
    observed_facts: dict[str, Any] = {}

    # --- Cross-File Symbol Table & Inter-Procedural Function Summaries (v1.0) ---
    t0_sym = time.perf_counter()
    symbol_table: RepoSymbolTable = build_repo_symbol_table(target, code_docs, all_files)
    runtimes["symbol_table"] = (time.perf_counter() - t0_sym) * 1000.0
    observed_facts["symbol_table"] = symbol_table.to_summary()

    # Pre-filter unimported nested vendored subrepo files BEFORE AST taint & domain passes (major speedup!)
    if norm_mode == "full" or not symbol_table.vendored_dead_files:
        active_code_docs = code_docs
    else:
        active_code_docs = [
            d for d in code_docs if d.norm_path() not in symbol_table.vendored_dead_files
        ]

    # --- Core Primitive 1: Python AST Dataflow / Inter-Procedural Taint Analyzer ---
    if "taint_ast" in enabled_primitives:
        t0 = time.perf_counter()
        merged_facts = TaintAnalysisFacts()
        for doc in active_code_docs:
            if doc.language == "python":
                try:
                    t_alerts, t_facts = scan_python_taint(doc, symbol_table=symbol_table)
                    core_alerts.extend(t_alerts)
                    merged_facts.merge(t_facts)
                except Exception as exc:
                    parse_errors.append(
                        {"file": doc.path, "stage": "taint_ast", "error": f"{type(exc).__name__}: {exc}"}
                    )
        observed_facts["taint_ast"] = merged_facts.to_dict()
        runtimes["taint_ast"] = (time.perf_counter() - t0) * 1000.0

    # --- Core Primitive 2: Universal Tabular & Group/Entity/Temporal Leakage ---
    # Short-circuit in `fast-gate` when no explicit or manuscript-bundled contract applies.
    has_manuscript_docs = any(
        p.suffix.lower() in (".pdf", ".xml", ".nxml", ".jats", ".docx") for p in all_files
    )
    if "leakage" in enabled_primitives and (
        not is_fast_gate or contract_dict is not None or has_manuscript_docs
    ):
        t0 = time.perf_counter()
        for tf in table_files:
            if tf.suffix.lower() == ".xlsx" and tf in tables_by_file:
                try:
                    core_alerts.extend(
                        audit_xlsx_splits(
                            tf,
                            group_keys=group_keys,
                            tol=tol,
                            tables=tables_by_file.get(tf),
                        )
                    )
                except Exception as exc:
                    parse_errors.append(
                        {"file": str(tf), "stage": "audit_xlsx_splits", "error": f"{type(exc).__name__}: {exc}"}
                    )
        for tr_path, te_path in pair_train_test_files(table_files):
            tr_tbls = tables_by_file.get(tr_path)
            te_tbls = tables_by_file.get(te_path)
            if tr_tbls and te_tbls:
                try:
                    pair_alerts, _ = audit_tabular_split_tables(
                        tr_tbls[0], te_tbls[0], group_keys=group_keys, tol=tol
                    )
                    core_alerts.extend(pair_alerts)
                    if temporal_strict:
                        t_alerts, _ = audit_group_isolation_tables(
                            tr_tbls[0], te_tbls[0], group_keys=group_keys, temporal_strict=True
                        )
                        core_alerts.extend(t_alerts)
                except Exception as exc:
                    parse_errors.append(
                        {
                            "file": f"{tr_path} | {te_path}",
                            "stage": "audit_tabular_split_tables",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        # Single-table split-indicator column checks (e.g. `split` = train/val/test)
        for tbl in all_tables:
            try:
                sp_alerts, _ = audit_single_table_split_column(
                    tbl, group_keys=group_keys, tol=tol
                )
                core_alerts.extend(sp_alerts)
            except Exception as exc:
                parse_errors.append(
                    {
                        "file": tbl.source_file or tbl.name,
                        "stage": "audit_single_table_split_column",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        runtimes["leakage"] = (time.perf_counter() - t0) * 1000.0

    # --- Core Primitive 3: Universal Statistical & Arithmetic Sanity (v0.3.1 unified) ---
    if "statcheck" in enabled_primitives:
        t0 = time.perf_counter()
        for tbl in all_tables:
            try:
                s_alerts, _ = audit_table_stats(
                    tbl,
                    suppress_rules=suppress_rules,
                    signed_unbounded_columns=signed_unbounded_cols,
                )
                core_alerts.extend(s_alerts)
            except Exception as exc:
                parse_errors.append(
                    {
                        "file": tbl.source_file or tbl.name,
                        "stage": "audit_table_stats",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        if len(all_tables) >= 2:
            table_groups: list[list[TableData]]
            if _isolate_cross_table_slots and target.is_dir():
                by_slot: dict[str, list[TableData]] = {}
                root_res = target.resolve()
                for tbl in all_tables:
                    slot_key = "__root__"
                    if tbl.source_file:
                        try:
                            rel_parts = Path(tbl.source_file).resolve().relative_to(root_res).parts
                            if rel_parts:
                                slot_key = rel_parts[0]
                        except Exception:
                            pass
                    by_slot.setdefault(slot_key, []).append(tbl)
                table_groups = [grp for grp in by_slot.values() if len(grp) >= 2]
            else:
                table_groups = [all_tables]
            for grp in table_groups:
                try:
                    c_alerts, _ = audit_cross_table_ci_consistency(grp)
                    core_alerts.extend(c_alerts)
                except Exception as exc:
                    parse_errors.append(
                        {
                            "file": str(target),
                            "stage": "audit_cross_table_ci_consistency",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        runtimes["statcheck"] = (time.perf_counter() - t0) * 1000.0

    # --- Domain Plugins ---
    domain_alerts: list[Alert] = []
    for spec in active_specs:
        if not spec.domain_plugin:
            continue
        # Pre-execution short-circuit: `clinical` emits zero DETERMINISTIC alerts (STAT-006/CORE-STAT-* run in statcheck).
        if is_fast_gate and contract_dict is None and spec.domain_plugin == "clinical":
            continue
        checker = get_domain_checker(spec.domain_plugin)
        if checker is None:
            continue
        t0 = time.perf_counter()
        ctx = DomainCheckContext(
            target=target,
            profile=spec,
            active_profiles=active_specs,
            code_docs=active_code_docs,
            tables=all_tables,
            tables_by_file=tables_by_file,
            all_files=all_files,
            core_alerts=list(core_alerts),
            profile_result=profile_det,
            options={"tol": tol, "contract": contract_dict, "symbol_table": symbol_table, "mode": norm_mode},
        )
        try:
            d_alerts = checker(ctx) or []
            domain_alerts.extend(d_alerts)
        except Exception as exc:
            parse_errors.append(
                {
                    "file": str(target),
                    "stage": f"domain:{spec.domain_plugin}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        runtimes[f"domain:{spec.domain_plugin}"] = (time.perf_counter() - t0) * 1000.0

    # --- Built-in + Custom Declarative YAML Rules (sciaudit/rules/*_builtin.yaml + --rules) ---
    t0_dsl = time.perf_counter()
    builtin_dsl_rules = load_builtin_rules()
    custom_dsl_rules = []
    if custom_rules:
        for rp in custom_rules:
            try:
                custom_dsl_rules.extend(load_rule_file(rp))
            except Exception as exc:
                parse_errors.append({"file": str(rp), "stage": "rule_dsl", "error": f"{type(exc).__name__}: {exc}"})
    if is_fast_gate:
        builtin_dsl_rules = [r for r in builtin_dsl_rules if r.certainty == "DETERMINISTIC"]
        custom_dsl_rules = [r for r in custom_dsl_rules if r.certainty == "DETERMINISTIC"]
    active_domain_set = {s.domain_plugin for s in active_specs if s.domain_plugin} | set(active_names)
    extra_signed_set = {c.lower() for c in signed_unbounded_cols}
    dsl_fired = 0
    if builtin_dsl_rules:
        # Deduplicate built-in DSL tabular bounds against native domain alerts on the exact same (file, column)
        existing_col_hits = {
            (a.file or "", str((a.evidence or {}).get("column") or "").lower())
            for a in (core_alerts + domain_alerts)
            if (a.evidence or {}).get("column")
        }
        b_alerts = evaluate_declarative_rules(
            builtin_dsl_rules,
            code_docs=active_code_docs,
            tables=all_tables,
            active_domains=active_domain_set,
            extra_signed=extra_signed_set,
        )
        for ba in b_alerts:
            bcol = str((ba.evidence or {}).get("column") or "").lower()
            if bcol and (ba.file or "", bcol) in existing_col_hits:
                continue
            domain_alerts.append(ba)
            dsl_fired += 1
    if custom_dsl_rules:
        c_alerts = evaluate_declarative_rules(
            custom_dsl_rules,
            code_docs=active_code_docs,
            tables=all_tables,
            active_domains=None,
            extra_signed=extra_signed_set,
        )
        domain_alerts.extend(c_alerts)
        dsl_fired += len(c_alerts)
    observed_facts["rule_dsl"] = {
        "builtin_rules_loaded": len(builtin_dsl_rules),
        "custom_rules_loaded": len(custom_dsl_rules),
        "alerts_emitted": dsl_fired,
    }
    runtimes["rule_dsl"] = (time.perf_counter() - t0_dsl) * 1000.0

    all_alerts = _deduplicate_alerts(
        [_assign_certainty(a) for a in (core_alerts + domain_alerts) if not _should_suppress_alert(a, suppress_rules)]
    )
    pre_gate_alerts = list(all_alerts)

    # --- Mode Filtering BEFORE Reachability in `fast-gate` so clean repos skip call-graph construction! ---
    if is_fast_gate:
        all_alerts = [a for a in all_alerts if a.certainty == "DETERMINISTIC"]

    # --- Cross-File Call-Graph & Vendored-Subrepo Dead-Symbol Pruning ---
    if is_fast_gate and not all_alerts and not (
        (contract_dict is not None or has_manuscript_docs) and pre_gate_alerts
    ):
        observed_facts["reachability"] = {"skipped_fast_gate_zero_alerts": True, "pruned_alerts": 0}
    else:
        t0_reach = time.perf_counter()
        reach_index = build_reachability_index(target, code_docs, all_files, symbol_table=symbol_table)
        if norm_mode == "full":
            pruned_dead_alerts: list[Alert] = []
        else:
            all_alerts, pruned_dead_alerts = prune_dead_alerts(all_alerts, reach_index)
            pre_gate_alerts, _ = prune_dead_alerts(pre_gate_alerts, reach_index)
        runtimes["reachability"] = (time.perf_counter() - t0_reach) * 1000.0
        observed_facts["reachability"] = reach_index.to_summary(pruned_alerts=len(pruned_dead_alerts))

    observed_facts["audit_mode"] = norm_mode
    observed_facts["modalities"] = {
        "code_files_scanned": len(active_code_docs),
        "table_files_scanned": len(tables_by_file),
        "tables_loaded": len(all_tables),
    }

    report = AuditReport(
        tool="sciaudit",
        version=VERSION,
        target=str(target),
        active_profiles=active_names,
        files_scanned=[str(p) for p in scanned_paths],
        files_skipped=[str(p) for p in skipped_paths],
        ignored_dirs=ignored_dir_paths,
        alerts=all_alerts,
        module_runtimes_ms=runtimes,
        total_runtime_ms=(time.perf_counter() - t_start) * 1000.0,
        parse_errors=parse_errors,
        profile_detection=profile_det.to_dict() if profile_det is not None else None,
        observed_facts=observed_facts,
    )

    # --- Core Primitive 4: Claim-to-Code Methods Contract Verifier ---
    if contract_dict is not None and "contract" in enabled_primitives:
        t0 = time.perf_counter()
        c_alerts, c_summary = verify_contract(
            report, contract_dict, candidate_alerts=pre_gate_alerts
        )
        report.alerts = _deduplicate_alerts(report.alerts + [_assign_certainty(a) for a in c_alerts])
        report.contract_verification = c_summary
        report.module_runtimes_ms["contract"] = (time.perf_counter() - t0) * 1000.0
        report.total_runtime_ms = (time.perf_counter() - t_start) * 1000.0

    # --- Native Document Axioms + Zero-Config Tri-Modal Cross-Verification ---
    from .domains.doc_axioms import enrich_report_with_doc_axioms

    enrich_report_with_doc_axioms(
        report,
        profiles_arg=profiles,
        mode=norm_mode,
        tables=all_tables,
        pre_gate_alerts=pre_gate_alerts,
    )

    return report
