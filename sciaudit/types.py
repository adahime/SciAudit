"""Core data structures for SciAudit decoupled forensic auditing.

Pure Python standard library only (zero heavy dependencies).
"""

from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Severity = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Priority = Literal["P0", "P1", "P2"]
CertaintyTier = Literal["DETERMINISTIC", "HIGH_CONFIDENCE", "ADVISORY"]

CERTAINTY_RANK: dict[str, int] = {
    "DETERMINISTIC": 3,
    "HIGH_CONFIDENCE": 2,
    "ADVISORY": 1,
}

SEVERITY_RANK: dict[str, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "LOW": 1,
}

PRIORITY_RANK: dict[str, int] = {
    "P0": 3,
    "P1": 2,
    "P2": 1,
}


@dataclass(slots=True)
class TableData:
    """Normalized 2D tabular structure extracted from CSV, TSV, or XLSX sheet."""

    name: str
    headers: list[str]
    rows: list[list[Any]]
    raw_rows: list[list[str]] = field(default_factory=list)
    source_file: str | None = None
    caption_lines: list[str] = field(default_factory=list)
    sheet_base_name: str | None = None
    row_nums: list[int] = field(default_factory=list)
    sheet_formulas: dict[tuple[int, int], str] = field(default_factory=dict)
    sheet_values: dict[tuple[int, int], Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return len(self.headers)


@dataclass(slots=True)
class CodeDocument:
    """Normalized source code extracted from .py, .R, .js, or .ipynb files.

    Caches parsed Python AST, live-node list, parent map, and normalized path
    on first access so every file is parsed at most once across all analysis passes.
    """

    path: str
    language: str  # "python", "r", "javascript", "unknown"
    source: str
    # Maps 1-based merged line number -> (0-based code cell index, 1-based line in cell)
    cell_line_map: dict[int, tuple[int, int]] = field(default_factory=dict)
    _ast_parsed: bool = field(default=False, init=False, repr=False, compare=False)
    _ast_tree: Any = field(default=None, init=False, repr=False, compare=False)
    _live_nodes: list[Any] | None = field(default=None, init=False, repr=False, compare=False)
    _parent_map: dict[Any, Any] | None = field(default=None, init=False, repr=False, compare=False)
    _norm_path_key: str = field(default="", init=False, repr=False, compare=False)

    def norm_path(self) -> str:
        if not self._norm_path_key:
            self._norm_path_key = os.path.normcase(os.path.abspath(self.path)) if self.path else ""
        return self._norm_path_key

    def parsed_ast(self) -> ast.Module | None:
        if self.language != "python":
            return None
        if not self._ast_parsed:
            self._ast_parsed = True
            try:
                self._ast_tree = ast.parse(self.source)
            except SyntaxError:
                self._ast_tree = None
        return self._ast_tree

    def parent_map(self) -> dict[ast.AST, ast.AST]:
        if self._parent_map is None:
            tree = self.parsed_ast()
            pmap: dict[ast.AST, ast.AST] = {}
            if tree is not None:
                for parent in ast.walk(tree):
                    for child in ast.iter_child_nodes(parent):
                        pmap[child] = parent
            self._parent_map = pmap
        return self._parent_map

    def format_location(self, line: int) -> str:
        if self.cell_line_map and line in self.cell_line_map:
            cell_idx, local_line = self.cell_line_map[line]
            return f"cell {cell_idx} line {local_line}"
        return f"line {line}"


@dataclass(slots=True)
class Alert:
    """Single structured forensic finding emitted by a core primitive or domain plugin."""

    rule_id: str
    severity: Severity
    title: str
    message: str
    domain: str = "core"
    module: str = "core"
    priority: Priority = "P1"
    file: str | None = None
    location: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    certainty: CertaintyTier = "ADVISORY"
    confidence: float = 0.75

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "domain": self.domain,
            "module": self.module,
            "severity": self.severity,
            "priority": self.priority,
            "certainty": self.certainty,
            "confidence": round(float(self.confidence), 3),
            "title": self.title,
            "message": self.message,
            "file": self.file,
            "location": self.location,
            "evidence": _json_safe(self.evidence),
        }


# Backwards-friendly alias
AuditAlert = Alert


@dataclass(slots=True)
class ProfileSpec:
    """Declarative domain axiom profile loaded from YAML-subset or JSON."""

    name: str
    display_name: str
    detect_imports: list[str] = field(default_factory=list)
    detect_extensions: list[str] = field(default_factory=list)
    detect_columns: list[str] = field(default_factory=list)
    group_keys: list[str] = field(default_factory=list)
    ignore_dirs: list[str] = field(default_factory=list)
    suppress_rules: list[Any] = field(default_factory=list)
    physical_bounds: dict[str, dict[str, Any]] = field(default_factory=dict)
    enabled_primitives: list[str] = field(
        default_factory=lambda: ["taint_ast", "leakage", "statcheck", "contract"]
    )
    domain_plugin: str | None = None
    # Optional extended metadata for nuanced domain profiling/checking
    conditional_imports: dict[str, list[str]] = field(default_factory=dict)
    signed_unbounded_columns: list[str] = field(default_factory=list)
    description: str = ""
    source_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "detect_imports": list(self.detect_imports),
            "detect_extensions": list(self.detect_extensions),
            "detect_columns": list(self.detect_columns),
            "group_keys": list(self.group_keys),
            "ignore_dirs": list(self.ignore_dirs),
            "suppress_rules": _json_safe(self.suppress_rules),
            "physical_bounds": _json_safe(self.physical_bounds),
            "enabled_primitives": list(self.enabled_primitives),
            "domain_plugin": self.domain_plugin,
            "conditional_imports": _json_safe(self.conditional_imports),
            "signed_unbounded_columns": list(self.signed_unbounded_columns),
            "description": self.description,
        }


@dataclass(slots=True)
class ProfileDetectionResult:
    """Result from the Repo DNA Auto-Profiler."""

    target: str
    active_profiles: list[str]
    scores: dict[str, float]
    evidence: dict[str, dict[str, list[str]]]
    files_inspected: int
    ignored_dirs: list[str] = field(default_factory=list)
    runtime_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "active_profiles": list(self.active_profiles),
            "scores": {k: round(float(v), 3) for k, v in self.scores.items()},
            "evidence": _json_safe(self.evidence),
            "files_inspected": self.files_inspected,
            "ignored_dirs": list(self.ignored_dirs),
            "runtime_ms": round(float(self.runtime_ms), 4),
        }


@dataclass(slots=True)
class DomainCheckContext:
    """Execution context handed to each registered domain checker plugin."""

    target: Path
    profile: ProfileSpec
    active_profiles: list[ProfileSpec]
    code_docs: list[CodeDocument]
    tables: list[TableData]
    tables_by_file: dict[Path, list[TableData]]
    all_files: list[Path]
    core_alerts: list[Alert] = field(default_factory=list)
    profile_result: ProfileDetectionResult | None = None
    options: dict[str, Any] = field(default_factory=dict)


DomainChecker = Callable[[DomainCheckContext], list[Alert]]


@dataclass(slots=True)
class AuditReport:
    """Aggregated forensic audit report across core primitives and active domain plugins."""

    tool: str
    version: str
    target: str
    active_profiles: list[str]
    files_scanned: list[str]
    alerts: list[Alert]
    module_runtimes_ms: dict[str, float]
    total_runtime_ms: float
    files_skipped: list[str] = field(default_factory=list)
    ignored_dirs: list[str] = field(default_factory=list)
    parse_errors: list[dict[str, str]] = field(default_factory=list)
    profile_detection: dict[str, Any] | None = None
    contract_verification: dict[str, Any] | None = None
    observed_facts: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, Any]:
        by_severity: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        by_priority: dict[str, int] = {"P0": 0, "P1": 0, "P2": 0}
        by_domain: dict[str, int] = {}
        by_module: dict[str, int] = {}
        by_rule: dict[str, int] = {}
        for alert in self.alerts:
            by_severity[alert.severity] = by_severity.get(alert.severity, 0) + 1
            by_priority[alert.priority] = by_priority.get(alert.priority, 0) + 1
            by_domain[alert.domain] = by_domain.get(alert.domain, 0) + 1
            by_module[alert.module] = by_module.get(alert.module, 0) + 1
            by_rule[alert.rule_id] = by_rule.get(alert.rule_id, 0) + 1
        hc_alerts = by_priority["P0"] + by_priority["P1"]
        return {
            "active_profiles": list(self.active_profiles),
            "total_alerts": len(self.alerts),
            "high_confidence_alerts": hc_alerts,
            "files_scanned": len(self.files_scanned),
            "files_skipped": len(self.files_skipped),
            "ignored_dirs": len(self.ignored_dirs),
            "parse_errors": len(self.parse_errors),
            "flagged": len(self.alerts) > 0,
            "flagged_high_confidence": hc_alerts > 0,
            "max_severity": (
                max(self.alerts, key=lambda a: SEVERITY_RANK.get(a.severity, 0)).severity
                if self.alerts
                else None
            ),
            "by_severity": by_severity,
            "by_priority": by_priority,
            "by_domain": by_domain,
            "by_module": by_module,
            "by_rule": by_rule,
        }

    def to_dict(self) -> dict[str, Any]:
        sorted_alerts = sorted(
            self.alerts,
            key=lambda a: (
                -SEVERITY_RANK.get(a.severity, 0),
                -PRIORITY_RANK.get(a.priority, 0),
                a.domain,
                a.module,
                a.file or "",
                a.location or "",
                a.rule_id,
            ),
        )
        return {
            "tool": self.tool,
            "version": self.version,
            "target": self.target,
            "active_profiles": list(self.active_profiles),
            "profile_detection": _json_safe(self.profile_detection),
            "files_scanned": list(self.files_scanned),
            "files_skipped": list(self.files_skipped),
            "ignored_dirs": list(self.ignored_dirs),
            "parse_errors": list(self.parse_errors),
            "summary": self.summary,
            "contract_verification": _json_safe(self.contract_verification),
            "module_runtimes_ms": {
                k: round(float(v), 4) for k, v in self.module_runtimes_ms.items()
            },
            "total_runtime_ms": round(float(self.total_runtime_ms), 4),
            "alerts": [a.to_dict() for a in sorted_alerts],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_sarif_dict(self) -> dict[str, Any]:
        """Serialize report into OASIS SARIF 2.1.0 dictionary for GitHub Code Scanning / IDE integration."""
        level_map = {
            "CRITICAL": "error",
            "HIGH": "error",
            "MEDIUM": "warning",
            "LOW": "note",
        }
        sorted_alerts = sorted(
            self.alerts,
            key=lambda a: (
                -SEVERITY_RANK.get(a.severity, 0),
                -PRIORITY_RANK.get(a.priority, 0),
                a.domain,
                a.module,
                a.file or "",
                a.location or "",
                a.rule_id,
            ),
        )

        target_path = Path(self.target) if self.target else None
        base_dir = (
            target_path.parent
            if (target_path is not None and target_path.exists() and target_path.is_file())
            else target_path
        )

        rules_by_id: dict[str, dict[str, Any]] = {}
        rule_index_map: dict[str, int] = {}
        results: list[dict[str, Any]] = []

        for alert in sorted_alerts:
            if alert.rule_id not in rules_by_id:
                rule_index_map[alert.rule_id] = len(rules_by_id)
                rules_by_id[alert.rule_id] = {
                    "id": alert.rule_id,
                    "name": alert.rule_id,
                    "shortDescription": {"text": alert.title or alert.rule_id},
                    "defaultConfiguration": {"level": level_map.get(alert.severity, "warning")},
                    "properties": {
                        "domain": alert.domain,
                        "module": alert.module,
                        "priority": alert.priority,
                        "tags": ["scientific-integrity", alert.domain, alert.priority],
                    },
                }

            uri_str = alert.file or self.target or "."
            if alert.file and base_dir is not None:
                try:
                    rel = Path(alert.file).resolve().relative_to(base_dir.resolve())
                    uri_str = rel.as_posix()
                except Exception:
                    uri_str = Path(alert.file).as_posix()
            else:
                uri_str = Path(uri_str).as_posix()

            start_line = 1
            if alert.location:
                m_line = re.search(r"\bline\s+(\d+)\b", alert.location, re.IGNORECASE)
                if m_line:
                    start_line = max(1, int(m_line.group(1)))

            phys_loc: dict[str, Any] = {
                "artifactLocation": {"uri": uri_str},
                "region": {"startLine": start_line},
            }

            results.append(
                {
                    "ruleId": alert.rule_id,
                    "ruleIndex": rule_index_map[alert.rule_id],
                    "level": level_map.get(alert.severity, "warning"),
                    "message": {
                        "text": f"[{alert.severity}/{alert.priority}] {alert.title}: {alert.message}"
                        if alert.title
                        else alert.message
                    },
                    "locations": [{"physicalLocation": phys_loc}],
                    "properties": {
                        "severity": alert.severity,
                        "priority": alert.priority,
                        "domain": alert.domain,
                        "module": alert.module,
                        "location_detail": alert.location,
                        "evidence": _json_safe(alert.evidence),
                    },
                }
            )

        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "SciAudit" if (self.tool or "").lower() in ("", "sciaudit") else self.tool,
                            "version": self.version,
                            "informationUri": "https://github.com/adahime/SciAudit",
                            "rules": list(rules_by_id.values()),
                        }
                    },
                    "invocations": [
                        {
                            "executionSuccessful": len(self.parse_errors) == 0,
                            "properties": {
                                "active_profiles": list(self.active_profiles),
                                "files_scanned": len(self.files_scanned),
                                "total_runtime_ms": round(float(self.total_runtime_ms), 4),
                            },
                        }
                    ],
                    "results": results,
                }
            ],
        }

    def to_sarif(self, indent: int = 2) -> str:
        """Serialize report into OASIS SARIF 2.1.0 JSON string."""
        return json.dumps(self.to_sarif_dict(), indent=indent, ensure_ascii=False)

    def to_gate_decision(self) -> dict[str, Any]:
        """Produce a deterministic editorial / pre-submission gate verdict."""
        det_alerts = [a for a in self.alerts if a.certainty == "DETERMINISTIC"]
        hc_alerts = [a for a in self.alerts if a.certainty == "HIGH_CONFIDENCE"]
        if det_alerts:
            decision = "BLOCK_P0_DETERMINISTIC"
        elif hc_alerts:
            decision = "HOLD_FOR_REVIEW"
        else:
            decision = "PASS"
        return {
            "tool": self.tool,
            "version": self.version,
            "target": self.target,
            "decision": decision,
            "deterministic_p0_count": len(det_alerts),
            "high_confidence_count": len(hc_alerts),
            "total_alerts": len(self.alerts),
            "files_scanned": len(self.files_scanned),
            "runtime_ms": round(float(self.total_runtime_ms), 2),
            "blocking_alerts": [a.to_dict() for a in det_alerts],
            "review_alerts": [a.to_dict() for a in hc_alerts],
        }


def _json_safe(obj: Any) -> Any:
    """Convert NumPy scalars/arrays, Paths, and non-standard objects to JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if obj != obj:  # NaN
            return None
        if obj == float("inf"):
            return "Infinity"
        if obj == float("-inf"):
            return "-Infinity"
        return obj
    if isinstance(obj, Path):
        return str(obj)
    type_mod = type(obj).__module__
    if type_mod.startswith("numpy"):
        if hasattr(obj, "item") and getattr(obj, "ndim", 0) == 0:
            return _json_safe(obj.item())
        if hasattr(obj, "tolist"):
            return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return str(obj)
