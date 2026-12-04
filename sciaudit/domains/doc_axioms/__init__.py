"""Native Document & Static-Appendix Surface Statistical Axioms Domain (`sciaudit.domains.doc_axioms`).

Audits `.pdf`, `.xml`/`.nxml`/`.jats` (PubMed/PMC JATS), `.docx` (Word manuscripts & eTables),
and `.html`/`.htm` files against five syntax-locked mathematical and statistical axioms:
  - DOC-STAT-001 (P0/DETERMINISTIC): Inverted CI bounds or point estimate outside CI
  - DOC-STAT-002 (P0/DETERMINISTIC): Bounded [0, 1] / [0%, 100%] discrimination/probability out of bounds
  - DOC-STAT-003 (P1/HIGH_CONFIDENCE): Multiplicative ratio (HR/OR/RR/IRR) log-scale CI asymmetry
  - DOC-STAT-004 (P0/P1): Integer numerator/denominator vs reported percentage arithmetic contradiction
  - DOC-STAT-005 (P0/DETERMINISTIC): 95% CI spanning zero paired with extreme significance P < 0.005
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import time
from pathlib import Path
from typing import Any

from ...engine import register_domain_checker
from ...types import Alert, DomainCheckContext
from .axioms import DocFinding, audit_segments
from .extractors import (
    SUPPORTED_DOC_EXTS,
    TextSegment,
    extract_document_segments,
    normalize_medical_typography,
)

DOC_AXIOMS_VERSION = "1.0.0"
_MAX_DOC_BYTES = 45 * 1024 * 1024

# Skip software build/config/IDE XML or HTML artifacts inside code repositories
_NON_MANUSCRIPT_FILENAMES: frozenset[str] = frozenset(
    {
        "pom.xml",
        "build.xml",
        "testng.xml",
        "logback.xml",
        "log4j.xml",
        "log4j2.xml",
        "web.xml",
        "settings.xml",
        "checkstyle.xml",
        "spotbugs.xml",
        "coverage.xml",
        "cobertura.xml",
        "junit.xml",
        "pytest.xml",
        "package.xml",
        "plugin.xml",
        "manifest.xml",
        "androidmanifest.xml",
        "app.config",
        "nuget.config",
        "index.html",
        "search.html",
        "genindex.html",
        "py-modindex.html",
    }
)

# Skip figure/asset/web-build directories when scanning mixed code repositories
_NON_MANUSCRIPT_DIR_NAMES: frozenset[str] = frozenset(
    {
        "figures",
        "figure",
        "figs",
        "fig",
        "plots",
        "plot",
        "images",
        "img",
        "imgs",
        "assets",
        "static",
        "templates",
        "htmlcov",
        "_site",
        "_build",
        "site-packages",
        "node_modules",
    }
)


def is_auditable_manuscript_file(
    path: Path,
    *,
    direct_target: bool = False,
    rel_root: Path | None = None,
) -> bool:
    """Return True if `path` is an auditable manuscript/static-appendix document."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_DOC_EXTS:
        return False
    name_low = path.name.lower()
    if name_low.startswith("._"):
        return False
    if not direct_target:
        if name_low in _NON_MANUSCRIPT_FILENAMES:
            return False
        check_path = path
        if rel_root is not None:
            try:
                check_path = path.resolve().relative_to(rel_root.resolve())
            except Exception:
                check_path = path
        parent_parts = [p.lower() for p in check_path.parent.parts if p not in (".", "..")]
        if any(p.startswith(".") or p in _NON_MANUSCRIPT_DIR_NAMES for p in parent_parts):
            return False
    try:
        sz = path.stat().st_size
    except OSError:
        return False
    if direct_target:
        return 0 < sz <= _MAX_DOC_BYTES
    return 64 <= sz <= _MAX_DOC_BYTES


def audit_document_file(path: str | Path, mode: str = "standard") -> tuple[list[DocFinding], dict[str, int]]:
    """Extract segments from a single document and run all DOC-STAT-* statistical axioms."""
    p = Path(path)
    segments = extract_document_segments(p)
    findings, stats = audit_segments(str(p), segments)
    if mode.strip().lower() in ("fast-gate", "strict-ci"):
        findings = [f for f in findings if f.certainty == "DETERMINISTIC"]
    return findings, stats


def _finding_to_alert(finding: DocFinding) -> Alert:
    return Alert(
        rule_id=finding.rule_id,
        severity=finding.severity,
        title=finding.title,
        message=finding.message,
        domain="doc_axioms",
        module="doc_axioms",
        priority=finding.priority,
        file=finding.file,
        location=finding.location,
        evidence={
            **finding.evidence,
            "certainty": finding.certainty,
            "confidence": finding.confidence,
        },
        certainty=finding.certainty,
        confidence=finding.confidence,
    )


def _has_pdf_backend() -> bool:
    """Return True if at least one PDF extraction backend (pdftotext, pdfplumber, pypdf) is installed."""
    return bool(
        shutil.which("pdftotext")
        or importlib.util.find_spec("pdfplumber") is not None
        or importlib.util.find_spec("pypdf") is not None
    )


def enrich_report_with_doc_axioms(
    report: Any,
    *,
    profiles_arg: Any = "auto",
    mode: str = "standard",
    tables: Any = None,
    pre_gate_alerts: list[Alert] | None = None,
) -> Any:
    """Run DOC-STAT-* manuscript checks on auditable document files skipped by code/table passes."""
    if os.environ.get("SCIAUDIT_DISABLE_DOC_AXIOMS", "").strip().lower() in ("1", "true", "yes"):
        return report
    if getattr(report, "active_profiles", None) == ["self_guard"]:
        return report

    target_path = Path(report.target)
    direct_doc_target = target_path.is_file() and target_path.suffix.lower() in SUPPORTED_DOC_EXTS
    explicit_doc_profile = False
    if not direct_doc_target and profiles_arg is not None:
        if isinstance(profiles_arg, str):
            req = {x.strip().lower() for x in profiles_arg.split(",") if x.strip()}
        else:
            req = {str(x).strip().lower() for x in profiles_arg if str(x).strip()}
        explicit_doc_profile = "doc_axioms" in req
        if req and not (req & {"auto", "doc_axioms", "clinical"}):
            return report

    pdf_ready = _has_pdf_backend()
    cand_skipped = list(getattr(report, "files_skipped", []) or [])
    has_non_pdf_auditable = bool(getattr(report, "files_scanned", None)) or any(
        Path(sp).suffix.lower() != ".pdf"
        and is_auditable_manuscript_file(Path(sp), direct_target=False, rel_root=None if direct_doc_target else target_path)
        for sp in cand_skipped
    )
    doc_paths: list[Path] = []
    remaining_skipped: list[str] = []
    pdf_skipped_no_backend = 0
    for sp in cand_skipped:
        p = Path(sp)
        is_direct = direct_doc_target and (p.resolve() == target_path.resolve() if p.exists() else str(p) == str(target_path))
        if is_auditable_manuscript_file(p, direct_target=is_direct, rel_root=None if direct_doc_target else target_path):
            # Inside mixed repos containing code/tables/XML without a PDF backend, skip stray PDFs cleanly;
            # PDF-only folders/files or explicit `--profiles doc_axioms` ALWAYS surface missing-backend error.
            if p.suffix.lower() == ".pdf" and not pdf_ready and has_non_pdf_auditable and not direct_doc_target and not explicit_doc_profile:
                pdf_skipped_no_backend += 1
                remaining_skipped.append(sp)
                continue
            doc_paths.append(p)
        else:
            remaining_skipped.append(sp)

    if not doc_paths:
        if pdf_skipped_no_backend:
            report.observed_facts["doc_axioms"] = {
                "plugin_version": DOC_AXIOMS_VERSION,
                "documents_scanned": 0,
                "pdf_files_skipped_no_extractor": pdf_skipped_no_backend,
            }
        return report

    t0 = time.perf_counter()
    norm_mode = mode.strip().lower()
    new_alerts: list[Alert] = []
    doc_segments_list: list[tuple[Path, list[TextSegment]]] = []
    agg_stats: dict[str, Any] = {
        "plugin_version": DOC_AXIOMS_VERSION,
        "documents_scanned": 0,
        "segments_inspected": 0,
        "ci_triples_verified": 0,
        "bounded_metrics_verified": 0,
        "ratio_symmetries_verified": 0,
        "proportions_verified": 0,
        "test_stats_verified": 0,
    }

    for dp in doc_paths:
        try:
            segments = extract_document_segments(dp)
            doc_segments_list.append((dp, segments))
            findings, st = audit_segments(str(dp), segments, mode=norm_mode)
            if norm_mode in ("fast-gate", "strict-ci"):
                findings = [f for f in findings if f.certainty == "DETERMINISTIC"]
            agg_stats["documents_scanned"] += 1
            for k in (
                "segments_inspected",
                "ci_triples_verified",
                "bounded_metrics_verified",
                "ratio_symmetries_verified",
                "proportions_verified",
                "test_stats_verified",
            ):
                agg_stats[k] += st.get(k, 0)
            for fd in findings:
                new_alerts.append(_finding_to_alert(fd))
        except Exception as exc:
            report.parse_errors.append(
                {"file": str(dp), "stage": "doc_axioms", "error": f"{type(exc).__name__}: {exc}"}
            )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    report.files_scanned = list(report.files_scanned) + [str(p) for p in doc_paths]
    report.files_skipped = remaining_skipped
    if "doc_axioms" not in report.active_profiles:
        report.active_profiles = list(report.active_profiles) + ["doc_axioms"]

    seen = {(a.rule_id, a.file, a.location, a.message) for a in report.alerts}
    for na in new_alerts:
        key = (na.rule_id, na.file, na.location, na.message)
        if key not in seen:
            seen.add(key)
            report.alerts.append(na)

    # Zero-Config Tri-Modal Cross-Verification (Manuscript <-> Code <-> Source Data)
    if doc_segments_list:
        from ...core.tri_modal import run_tri_modal_cross_verification

        t_tm = time.perf_counter()
        run_tri_modal_cross_verification(
            report,
            doc_segments=doc_segments_list,
            tables=list(tables or ()),
            mode=norm_mode,
            pre_gate_alerts=pre_gate_alerts,
        )
        tm_ms = (time.perf_counter() - t_tm) * 1000.0
        report.module_runtimes_ms["tri_modal"] = round(tm_ms, 4)
        dt_ms += tm_ms

    report.module_runtimes_ms["doc_axioms"] = round(dt_ms, 4)
    report.total_runtime_ms = float(report.total_runtime_ms) + dt_ms
    report.observed_facts["doc_axioms"] = agg_stats
    return report


def check_doc_axioms(_ctx: DomainCheckContext) -> list[Alert]:
    """Registered domain plugin placeholder; document pass runs post-discovery with exact file accounting."""
    return []


register_domain_checker("doc_axioms", check_doc_axioms)

__all__ = [
    "DOC_AXIOMS_VERSION",
    "DocFinding",
    "SUPPORTED_DOC_EXTS",
    "TextSegment",
    "audit_document_file",
    "audit_segments",
    "check_doc_axioms",
    "enrich_report_with_doc_axioms",
    "extract_document_segments",
    "is_auditable_manuscript_file",
    "normalize_medical_typography",
    "register_domain_checker",
]
