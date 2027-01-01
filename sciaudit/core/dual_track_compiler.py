"""Deterministic XLSX, HTML & PDF Verification Report Compiler (`sciaudit.core.dual_track_compiler`).

Pure Python Standard Library + NumPy ONLY (zero third-party package imports).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..engine import VERSION, audit_directory
from ..io_utils import read_tables
from ..types import Alert, AuditReport
from .dual_track_renderers import (
    PDF_SYMBOL_BYTE_TO_CHAR,
    render_ledger_html,
)
from .dual_track_renderers import (
    compile_pdf_from_html as _compile_pdf_from_html,
)
from .dual_track_renderers import (
    compile_xlsx_from_ledger as _compile_xlsx_impl,
)
from .translation_vault import (
    _EXPORT_BLOCKLIST_RE,
    DualTrackVerificationError,
)
from .translation_vault import (
    SlotLockedTranslationVault as SlotLockedTranslationVault,  # noqa: F401
)
from .translation_vault import (
    localize_frozen_ledger_via_vault as _localize_vault,
)
from .xlsx_formulas import audit_xlsx_live_formulas


def localize_frozen_ledger_via_vault(
    ledger: FrozenAuditLedger, **kwargs: Any
) -> tuple[FrozenAuditLedger, dict[str, Any]]:
    return _localize_vault(ledger, CanonicalFindingRecord, FrozenAuditLedger, **kwargs)


_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_FLOAT_NOISE_RE = re.compile(r"[-+]?\d+\.\d{10,}")


def _clean_float_noise(text: str) -> str:
    def _fix(m: re.Match[str]) -> str:
        raw = m.group(0)
        try:
            return f"{float(raw):.10g}"
        except ValueError:
            return raw

    return _FLOAT_NOISE_RE.sub(_fix, text)


_MECHANICAL_DEFINITIONS: dict[str, str] = {
    "CORE-STAT-006": (
        "Saved cell value differs from formula recalculation (|v_cached - eval(f_xml)| > 1e-6), "
        "or a summary formula omits adjacent numeric rows."
    ),
    "CORE-STAT-001/002": (
        "Confidence interval defects on the same worksheet: point estimates lie outside their "
        "reported intervals, upper bounds fall below lower bounds, or intervals collapse to zero width."
    ),
    "CORE-STAT-001": (
        "Confidence interval bounds are inverted (upper bound below lower bound) or the point "
        "estimate falls outside its confidence interval."
    ),
    "CORE-STAT-002": (
        "Zero-width confidence interval (upper bound equals lower bound) reported on a continuous "
        "statistical estimate."
    ),
    "CORE-STAT-003": (
        "Confidence interval widths reported for the same estimate across separate tables "
        "disagree markedly (e.g., bootstrap shrinkage by sqrt(B))."
    ),
    "CORE-STAT-004": (
        "Reported standard deviation or dispersion collapses to floating-point machine "
        "epsilon on a non-constant metric."
    ),
    "CORE-STAT-005": (
        "Reported p-value contradicts the stated sample size, effect size, or nested-model "
        "statistical bounds."
    ),
    "STAT-006": (
        "Reported probability, p-value, FDR, or bounded classification metric lies outside its "
        "mathematically valid domain."
    ),
    "DOC-STAT-001": (
        "Confidence interval bounds are inverted (upper bound below lower bound) or the point "
        "estimate falls outside its confidence interval."
    ),
    "DOC-STAT-002": (
        "Confidence interval bounds are inverted (upper bound below lower bound) or the point "
        "estimate falls outside its confidence interval."
    ),
    "DOC-STAT-003": (
        "Reported probability, p-value, FDR, or bounded classification metric lies outside its "
        "mathematically valid domain."
    ),
    "DOC-STAT-004": (
        "Reported probability, p-value, FDR, or bounded classification metric lies outside its "
        "mathematically valid domain."
    ),
    "DOC-STAT-005": (
        "Reported percentage disagrees with the ratio of stated numerator and denominator counts "
        "beyond rounding tolerance."
    ),
    "DOC-STAT-006": (
        "Reported p-value disagrees with exact recalculation (|P_reported - F_exact(stat, df)|) "
        "from the stated test statistic and degrees of freedom."
    ),
    "TRI-MODAL-002": (
        "Manuscript table estimate or confidence interval differs from the corresponding source "
        "data table (|est_manuscript - est_source_data| >= threshold)."
    ),
    "CONTRACT-VIOLATION": (
        "Code execution order contradicts the Methods description (pre-split fit_transform on "
        "full matrix or ungrouped K-fold split)."
    ),
    "CORE-TAINT-001": (
        "Feature scaling, resampling, or imputation (fit/fit_transform) runs on the full dataset "
        "before train/test splitting."
    ),
    "CORE-TAINT-002": (
        "Model selection, early stopping, or threshold tuning accesses the held-out evaluation split."
    ),
    "CORE-TAINT-003": (
        "Model selection, early stopping, or threshold tuning accesses the held-out evaluation split."
    ),
    "CORE-TAINT-004": (
        "Model selection, early stopping, or threshold tuning accesses the held-out evaluation split."
    ),
    "CORE-LEAK-004": (
        "Random row split fails to group repeated samples from the same subject, spatial unit, or "
        "molecular scaffold."
    ),
}


@dataclass(frozen=True)
class CanonicalFindingRecord:
    case_id: str
    category_code: str
    category_label: str
    priority: str
    rule_id: str
    source_file: str
    coordinate: str
    protected_identifier: str
    verbatim_excerpt: str
    mechanical_definition: str
    observed_value: float | None = None
    reference_value: float | None = None
    expected_abs_delta: float | None = None
    has_numeric_pair: bool = False
    obs_label_en: str = "Observed"
    ref_label_en: str = "Reference"
    delta_label_en: str = "Abs. Diff"
    obs_label_zh: str = "实测值"
    ref_label_zh: str = "对照值"
    delta_label_zh: str = "绝对差"
    subcheck_count: int = 1
    verification_status: str = "PASS"
    verbatim_excerpt_zh: str = ""


@dataclass(frozen=True)
class SourceManifestEntry:
    relative_path: str
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class FrozenAuditLedger:
    engine_label: str
    generated_utc: str
    target_name: str
    ledger_sha256: str
    findings: tuple[CanonicalFindingRecord, ...]
    manifest: tuple[SourceManifestEntry, ...]
    category_a_count: int
    category_b_count: int
    category_c_count: int = 0
    raw_alert_count: int = 0


def _clean_xml_text(raw: Any, max_len: int = 420) -> str:
    s = _ILLEGAL_XML_CHARS_RE.sub("", str(raw if raw is not None else ""))
    s = _EXPORT_BLOCKLIST_RE.sub("static_verification", s)
    s = _clean_float_noise(" ".join(s.split()))
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_sheet_key(location: str, evidence: Mapping[str, Any]) -> str:
    for k in ("sheet", "target_sheet"):
        if isinstance(evidence.get(k), str) and evidence[k].strip():
            return evidence[k].strip()
    m = re.search(r"sheet\s+'([^']+)'", location or "")
    return m.group(1).strip() if m else ""


def _classify_domain_category(rule_id: str) -> tuple[str, str]:
    rid = (rule_id or "").upper()
    if rid.startswith("TRI-MODAL"):
        return "Category A", "Data & Numeric Duplication"
    if rid.startswith(("CORE-STAT", "STAT-", "DOC-STAT")):
        return "Category B", "Statistics & Formulas"
    return "Category C", "File Structure & Code Pipeline"


def _calibrate_priority(
    alert_or_rule: str, orig_priority: str, has_stat001: bool = False
) -> str:
    rid = (alert_or_rule or "").upper()
    if rid in ("CORE-STAT-001/002", "CORE-STAT-001"):
        return "P1"
    if rid == "CORE-STAT-002":
        return "P1" if has_stat001 else "P2"
    return orig_priority if orig_priority in ("P0", "P1", "P2") else "P1"


def _extract_structured_comparison(
    rule_id: str,
    message: str,
    evidence: Mapping[str, Any],
) -> tuple[bool, float | None, float | None, float | None, str, str, str, str, str, str]:
    rid = (rule_id or "").upper()
    for obs_k, ref_k, en_o, en_r, zh_o, zh_r in (
        ("cached_value", "evaluated_value", "Cached", "Recalculated", "缓存值", "重算值"),
        ("cached_value", "expected_value", "Cached", "Expected", "缓存值", "理论值"),
        ("p_reported", "p_recalculated", "Reported P", "Recalculated P", "报告 P 值", "复算 P 值"),
        ("p_reported", "p_two_sided", "Reported P", "Recalculated P", "报告 P 值", "复算 P 值"),
        ("reported_p", "two_sided_p", "Reported P", "Recalculated P", "报告 P 值", "复算 P 值"),
        ("reported_p", "recalculated_p", "Reported P", "Recalculated P", "报告 P 值", "复算 P 值"),
        ("reported_p", "expected_p", "Reported P", "Expected P", "报告 P 值", "预期 P 值"),
        ("observed_sum", "expected_sum", "Observed Sum", "Expected Sum", "实测加总", "理论加总"),
    ):
        if isinstance(evidence.get(obs_k), (int, float)) and isinstance(
            evidence.get(ref_k), (int, float)
        ):
            ov, rv = round(float(evidence[obs_k]), 4), round(float(evidence[ref_k]), 4)
            return True, ov, rv, round(abs(ov - rv), 4), en_o, en_r, "|Δ|", zh_o, zh_r, "绝对差"

    mt, st = evidence.get("manuscript_triple"), evidence.get("source_data_triple")
    if isinstance(mt, (list, tuple)) and isinstance(st, (list, tuple)) and mt and st:
        ov, rv = round(float(mt[0]), 4), round(float(st[0]), 4)
        if abs(ov - rv) >= 1e-6:
            return (
                True,
                ov,
                rv,
                round(abs(ov - rv), 4),
                "Manuscript",
                "Source Data",
                "|Δ|",
                "正文表值",
                "源数据值",
                "差值",
            )

    viols = evidence.get("violations")
    if isinstance(viols, list) and viols and isinstance(viols[0], Mapping):
        v0 = viols[0]
        if all(isinstance(v0.get(k), (int, float)) for k in ("estimate", "lo", "hi")):
            est, lo, hi = float(v0["estimate"]), float(v0["lo"]), float(v0["hi"])
            if lo <= hi:
                if est > hi:
                    ov, rv = round(est, 4), round(hi, 4)
                    return (
                        True,
                        ov,
                        rv,
                        round(abs(ov - rv), 4),
                        "Point Estimate",
                        "Upper CI Bound",
                        "Boundary Excess",
                        "点估计值",
                        "区间上界",
                        "越界量",
                    )
                if est < lo:
                    ov, rv = round(est, 4), round(lo, 4)
                    return (
                        True,
                        ov,
                        rv,
                        round(abs(ov - rv), 4),
                        "Point Estimate",
                        "Lower CI Bound",
                        "Boundary Excess",
                        "点估计值",
                        "区间下界",
                        "越界量",
                    )
            else:
                ov, rv = round(lo, 4), round(hi, 4)
                return (
                    True,
                    ov,
                    rv,
                    round(abs(ov - rv), 4),
                    "Lower CI Bound",
                    "Upper CI Bound",
                    "Bound Inversion",
                    "区间下界",
                    "区间上界",
                    "上下界倒挂",
                )

    if "STAT-006" in rid:
        m_p = re.search(
            r"\bp\s*[=<≤]\s*((?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:e[-+]?\d+)?).*?"
            r"\bP\s*=\s*((?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:e[-+]?\d+)?)",
            message or "",
            re.I,
        )
        if m_p:
            ov, rv = round(float(m_p.group(1)), 4), round(float(m_p.group(2)), 4)
            return (
                True,
                ov,
                rv,
                round(abs(ov - rv), 4),
                "Reported P",
                "Recalculated P",
                "|Δ|",
                "报告 P 值",
                "复算 P 值",
                "差值",
            )

    return False, None, None, None, "", "", "", "", "", ""


def _extract_protected_identifier(
    alert_location: str, alert_rule_id: str, ev: Mapping[str, Any]
) -> str:
    for key in (
        "protected_identifier",
        "gene_symbol",
        "manuscript_row_stub",
        "source_headers",
        "row_label",
        "row_key",
        "clause",
    ):
        val = ev.get(key)
        if isinstance(val, (list, tuple)) and val:
            val = val[0]
        if isinstance(val, str) and val.strip():
            cleaned = _clean_xml_text(val.strip().lstrip("'"), max_len=120)
            return f"ID_{cleaned}" if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned) else cleaned

    viols = ev.get("violations")
    if isinstance(viols, list) and viols and isinstance(viols[0], Mapping) and viols[0].get("metric"):
        return _clean_xml_text(str(viols[0]["metric"]).strip(), max_len=120)
    if ev.get("sheet_a") and ev.get("sheet_b"):
        return _clean_xml_text(f"{ev['sheet_a']} <-> {ev['sheet_b']}", max_len=120)
    for key in ("target_sheet", "sheet"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            return _clean_xml_text(val.strip(), max_len=120)

    loc = _clean_xml_text((alert_location or alert_rule_id).lstrip("'"), max_len=120)
    return f"LOC_{loc}" if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", loc) else (loc or alert_rule_id)


def _strip_md_backticks(text: str) -> str:
    return re.sub(r"`([^`]+)`", r"\1", text)


def _format_public_evidence(alert: Alert, *, lang: str = "en") -> str:
    is_zh = lang.strip().lower() in ("zh", "zh-cn", "zh-hans", "cn")
    ev = alert.evidence if isinstance(alert.evidence, dict) else {}
    if isinstance(ev.get("manuscript_provenance"), Mapping) and ev["manuscript_provenance"].get("quote"):
        q = ev["manuscript_provenance"]["quote"]
        obs = ev.get("observed", alert.location)
        if is_zh:
            return _clean_xml_text(f'正文方法声明: "{q}" | 代码/数据实测: {obs}', max_len=380)
        return _clean_xml_text(f'Manuscript: "{q}" | Code/Data: {obs}', max_len=380)
    if ev.get("formula") and "cached_value" in ev:
        recalc = ev.get("evaluated_value", ev.get("expected_value"))
        if is_zh:
            return _clean_xml_text(
                f"单元格公式 ={ev['formula']} | 缓存显示值 = {ev.get('cached_value')} | 精确重算值 = {recalc}",
                max_len=380,
            )
        return _clean_xml_text(
            f"Formula ={ev['formula']}; cached value = {ev.get('cached_value')}; recalculated = {recalc}",
            max_len=380,
        )
    if ev.get("matched") and isinstance(ev.get("p_recalculated"), (int, float)):
        matched = str(ev["matched"]).strip()
        p_rec = float(ev["p_recalculated"])
        bounds = ev.get("p_rounding_bounds")
        is_dec = bool(ev.get("decision_error"))
        if is_zh:
            b_txt = (
                f"（舍入容差区间 [{float(bounds[0]):.4g}, {float(bounds[1]):.4g}]）"
                if isinstance(bounds, (list, tuple)) and len(bounds) == 2
                else ""
            )
            dec_txt = " | 显著性结论方向翻转（α = 0.05）" if is_dec else ""
            return _clean_xml_text(
                f"原文报告: {matched} | 精确双尾复算 P = {p_rec:.4g}{b_txt}{dec_txt}",
                max_len=380,
            )
        b_txt = (
            f" (rounding-admissible range [{float(bounds[0]):.4g}, {float(bounds[1]):.4g}])"
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2
            else ""
        )
        dec_txt = " | significance decision flip across alpha = 0.05" if is_dec else ""
        return _clean_xml_text(
            f"Reported: {matched} | Exact two-sided P = {p_rec:.4g}{b_txt}{dec_txt}",
            max_len=380,
        )
    if ev.get("matched") and ev.get("domain_error"):
        matched = str(ev["matched"]).strip()
        if is_zh:
            return _clean_xml_text(
                f"原文报告: {matched} | 违反统计量数学定义域: {ev['domain_error']}",
                max_len=380,
            )
        return _clean_xml_text(
            f"Reported: {matched} | Mathematical domain violation: {ev['domain_error']}",
            max_len=380,
        )
    if ev.get("matched") and isinstance(ev.get("p_reported"), (int, float)) and (
        float(ev["p_reported"]) < 0.0 or float(ev["p_reported"]) > 1.0
    ):
        matched = str(ev["matched"]).strip()
        pr = float(ev["p_reported"])
        if is_zh:
            return _clean_xml_text(
                f"原文报告: {matched} | 报告 P 值 {pr:g} 超出合法区间 [0, 1]",
                max_len=380,
            )
        return _clean_xml_text(
            f"Reported: {matched} | Reported P-value {pr:g} lies outside [0, 1]",
            max_len=380,
        )
    if ev.get("raw_excerpt"):
        return _clean_xml_text(_strip_md_backticks(str(ev["raw_excerpt"])), max_len=380)
    if ev.get("manuscript_triple") and ev.get("source_data_triple"):
        stub = ev.get("manuscript_row_stub", ev.get("row_key", ""))
        sh = ev.get("source_data_sheet", "")
        if is_zh:
            return _clean_xml_text(
                f"正文表格 [{stub}]: {ev['manuscript_triple']} vs 源数据表 [{sh}]: {ev['source_data_triple']}",
                max_len=380,
            )
        return _clean_xml_text(
            f"Manuscript [{stub}]: {ev['manuscript_triple']} vs Source Data [{sh}]: {ev['source_data_triple']}",
            max_len=380,
        )
    return _clean_xml_text(_strip_md_backticks(str(alert.message or "")), max_len=380)


def _lookup_mechanical_definition(rule_id: str) -> str:
    rid = str(rule_id or "").strip().upper()
    return _MECHANICAL_DEFINITIONS.get(
        rid,
        f"Rule {rid}: reported values, code execution order, or file structure failed this deterministic check.",
    )


def _display_alert_source(raw_file: str | None, base_root: Path | None, default_name: str) -> str:
    if not raw_file:
        return default_name
    s = str(raw_file)
    if "::" in s:
        arc_part, inner = s.split("::", 1)
        arc_rel = Path(arc_part).name
        if base_root is not None and base_root.is_dir():
            try:
                arc_rel = Path(arc_part).resolve().relative_to(base_root.resolve()).as_posix()
            except Exception:
                pass
        return f"{arc_rel}::{inner}"
    if base_root is not None and base_root.is_dir():
        try:
            return Path(s).resolve().relative_to(base_root.resolve()).as_posix()
        except Exception:
            pass
    return Path(s).name


def _cluster_root_cause_alerts(
    alerts: Sequence[Alert],
    default_target_name: str,
    base_root: Path | None = None,
) -> list[tuple[Alert, int]]:
    ci_groups: dict[tuple[str, str], list[Alert]] = {}
    passthrough: list[tuple[Alert, int]] = []

    for al in alerts:
        ev = al.evidence if isinstance(al.evidence, dict) else {}
        fname = _display_alert_source(al.file, base_root, default_target_name)
        rid = str(al.rule_id or "").upper()
        sheet_k = _parse_sheet_key(str(al.location or ""), ev)

        if rid in ("CORE-STAT-001", "CORE-STAT-002") and sheet_k:
            ci_groups.setdefault((fname, sheet_k), []).append(al)
        else:
            passthrough.append((al, 1))

    for (_, sheet_k), grp in sorted(ci_groups.items()):
        if len(grp) == 1:
            passthrough.append((grp[0], 1))
            continue
        rids = sorted({str(a.rule_id).upper() for a in grp})
        merged_rid = "CORE-STAT-001/002" if len(rids) > 1 else rids[0]
        best_loc = max((str(a.location or "") for a in grp), key=len)
        merged_ev: dict[str, Any] = {"sheet": sheet_k}
        parts_txt: list[str] = []
        for a in grp:
            aev = a.evidence if isinstance(a.evidence, dict) else {}
            if isinstance(aev.get("violations"), list) and aev["violations"]:
                merged_ev["violations"] = aev["violations"]
                v0 = aev["violations"][0]
                parts_txt.append(
                    f"{len(aev['violations'])} point estimate(s) outside [lo, hi] "
                    f"(e.g. {v0.get('metric', 'estimate')} = {float(v0['estimate']):.6g} "
                    f"outside [{float(v0['lo']):.6g}, {float(v0['hi']):.6g}])"
                )
            elif isinstance(aev.get("rows"), list):
                merged_ev["inverted_rows"] = aev["rows"]
                parts_txt.append(f"{len(aev['rows'])} row(s) with upper CI < lower CI (rows {aev['rows']})")
            elif "n_zero_width_interior" in aev or "n_zero_width_boundary" in aev:
                n_zw = int(aev.get("n_zero_width_interior", 0)) + int(aev.get("n_zero_width_boundary", 0))
                merged_ev["n_zero_width"] = n_zw
                m_ci = re.search(r"CI\s*\[[^\]]+\]", a.message or "")
                parts_txt.append(f"{n_zw} zero-width CI(s){f' (e.g. {m_ci.group(0)})' if m_ci else ''}")
        merged_ev["raw_excerpt"] = f"Sheet '{sheet_k}': " + "; ".join(parts_txt) + "."
        has_001 = "CORE-STAT-001" in rids
        passthrough.append(
            (
                replace(
                    grp[0],
                    rule_id=merged_rid,
                    severity="HIGH" if has_001 else "MEDIUM",
                    priority="P1" if has_001 else "P2",
                    certainty="DETERMINISTIC" if has_001 else "HIGH_CONFIDENCE",
                    location=best_loc,
                    message=merged_ev["raw_excerpt"],
                    evidence=merged_ev,
                ),
                len(grp),
            )
        )

    return passthrough


def _collect_ledger_manifest(
    targets: Sequence[Path],
    *,
    max_entries: int = 5000,
) -> tuple[list[SourceManifestEntry], Path | None, str]:
    import shutil

    from ..profiler import is_os_or_office_temp_file, is_sciaudit_generated_artifact
    from .archive_scan import has_nested_archives, is_supported_archive, stage_targets_workspace

    def _keep_manifest_file(fp: Path, base: Path) -> bool:
        if not fp.is_file() or fp.name.startswith("."):
            return False
        if is_os_or_office_temp_file(fp) or is_sciaudit_generated_artifact(fp):
            return False
        try:
            rel_parts = fp.relative_to(base).parts
        except ValueError:
            rel_parts = fp.parts
        return not any(part.lower() in {"__macosx", "sciaudit_reports"} for part in rel_parts)

    multi = len(targets) > 1
    single = targets[0]
    target_name = single.name if not multi else f"{single.name}_plus_{len(targets) - 1}_items"
    base_root: Path | None = single if (not multi and single.is_dir()) else None

    needs_stage = multi or is_supported_archive(single)
    if not needs_stage and single.is_dir():
        raw_files = sorted(p for p in single.rglob("*") if _keep_manifest_file(p, single))
        needs_stage = has_nested_archives(raw_files)
    else:
        raw_files = [single] if single.is_file() else []

    if not needs_stage:
        entries = [
            SourceManifestEntry(
                relative_path=_clean_xml_text(
                    fp.name if single.is_file() else fp.relative_to(single).as_posix(), 180
                ),
                byte_size=fp.stat().st_size,
                sha256=(
                    _sha256_path(fp)
                    if fp.stat().st_size <= 100 * 1024 * 1024
                    else "SKIPPED_LARGE_FILE"
                ),
            )
            for fp in raw_files[:max_entries]
        ]
        return entries, base_root, target_name

    tmp_dir, scan_root, path_remap, _, _ = stage_targets_workspace(targets)
    try:
        staged_files = sorted(
            p for p in scan_root.rglob("*") if _keep_manifest_file(p, scan_root)
        )
        entries = []
        for fp in staged_files[:max_entries]:
            raw_disp = path_remap.get(str(fp.resolve()), fp.relative_to(scan_root).as_posix())
            if not multi and single.is_dir():
                pref = str(single).rstrip("/\\") + "/"
                if raw_disp.startswith(pref):
                    raw_disp = raw_disp[len(pref) :]
            elif not multi and is_supported_archive(single):
                pref = str(single) + "::"
                if raw_disp.startswith(pref):
                    raw_disp = f"{single.name}::{raw_disp[len(pref) :]}"
            entries.append(
                SourceManifestEntry(
                    relative_path=_clean_xml_text(raw_disp, 180),
                    byte_size=fp.stat().st_size,
                    sha256=(
                        _sha256_path(fp)
                        if fp.stat().st_size <= 100 * 1024 * 1024
                        else "SKIPPED_LARGE_FILE"
                    ),
                )
            )
        return entries, base_root, target_name
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_frozen_audit_ledger(
    target: str | Path | Sequence[str | Path],
    report: AuditReport | None = None,
    *,
    profiles: str = "auto",
    mode: str = "standard",
) -> FrozenAuditLedger:
    if isinstance(target, (str, Path)):
        targets = [Path(target).resolve()]
    else:
        targets = [Path(t).resolve() for t in target]
    if not targets:
        raise ValueError("At least one target is required for build_frozen_audit_ledger.")

    rep = (
        report
        if report is not None
        else audit_directory(
            targets if len(targets) > 1 else targets[0],
            profiles=profiles,
            mode=mode,
        )
    )
    manifest_entries, base_root, target_name = _collect_ledger_manifest(targets)

    pri_rank = {"P0": 0, "P1": 1, "P2": 2}
    prepared = []
    for al, sub_cnt in _cluster_root_cause_alerts(rep.alerts, target_name, base_root=base_root):
        ev = al.evidence if isinstance(al.evidence, dict) else {}
        cal_pri = _calibrate_priority(
            str(al.rule_id), str(al.priority), has_stat001=("001" in str(al.rule_id))
        )
        cat_code, cat_lbl = _classify_domain_category(str(al.rule_id))
        prepared.append((cal_pri, cat_code, cat_lbl, al, sub_cnt, ev))

    prepared.sort(
        key=lambda it: (
            pri_rank.get(it[0], 9),
            it[1],
            str(it[3].rule_id),
            _display_alert_source(it[3].file, base_root, target_name),
            str(it[3].location or ""),
        )
    )

    records: list[CanonicalFindingRecord] = []
    counts = {"Category A": 0, "Category B": 0, "Category C": 0}
    for idx, (cal_pri, cat_code, cat_lbl, al, sub_cnt, ev) in enumerate(prepared, start=1):
        counts[cat_code] = counts.get(cat_code, 0) + 1
        has_pair, obs_v, ref_v, delta_v, obs_en, ref_en, d_en, obs_zh, ref_zh, d_zh = (
            _extract_structured_comparison(str(al.rule_id), str(al.message or ""), ev)
        )
        fname = _clean_xml_text(_display_alert_source(al.file, base_root, target_name), 140)
        coord = (
            _clean_xml_text(f"sheets '{ev['sheet_a']}' <-> '{ev['sheet_b']}'", 140)
            if (ev.get("sheet_a") and ev.get("sheet_b"))
            else _clean_xml_text(str(al.location or "document"), 140)
        )
        ex_en = _format_public_evidence(al, lang="en")
        ex_zh = _format_public_evidence(al, lang="zh")
        records.append(
            CanonicalFindingRecord(
                case_id=f"CASE-{idx:02d}",
                category_code=cat_code,
                category_label=cat_lbl,
                priority=cal_pri,
                rule_id=_clean_xml_text(al.rule_id, 40),
                source_file=fname,
                coordinate=f"{fname} :: {coord}",
                protected_identifier=_extract_protected_identifier(coord, str(al.rule_id), ev),
                verbatim_excerpt=ex_en,
                mechanical_definition=_lookup_mechanical_definition(str(al.rule_id)),
                observed_value=obs_v,
                reference_value=ref_v,
                expected_abs_delta=delta_v,
                has_numeric_pair=has_pair,
                obs_label_en=obs_en or "Observed",
                ref_label_en=ref_en or "Reference",
                delta_label_en=d_en or "Abs. Diff",
                obs_label_zh=obs_zh or "实测值",
                ref_label_zh=ref_zh or "对照值",
                delta_label_zh=d_zh or "绝对差",
                subcheck_count=sub_cnt,
                verbatim_excerpt_zh=ex_zh,
            )
        )

    canonical_payload = "\n".join(
        f"{r.case_id}|{r.category_code}|{r.priority}|{r.rule_id}|{r.coordinate}|{r.protected_identifier}|"
        f"{'' if r.observed_value is None else f'{r.observed_value:.4f}'}|"
        f"{'' if r.reference_value is None else f'{r.reference_value:.4f}'}"
        for r in records
    )
    return FrozenAuditLedger(
        engine_label=f"SciAudit v{VERSION}",
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        target_name=_clean_xml_text(target_name, 96),
        ledger_sha256=_sha256_bytes(canonical_payload.encode("utf-8")),
        findings=tuple(records),
        manifest=tuple(manifest_entries),
        category_a_count=counts["Category A"],
        category_b_count=counts["Category B"],
        category_c_count=counts["Category C"],
        raw_alert_count=len(rep.alerts),
    )


def _compile_xlsx_from_ledger(ledger: FrozenAuditLedger, out_xlsx: Path, *, lang: str = "en") -> None:
    _compile_xlsx_impl(ledger, out_xlsx, SourceManifestEntry, lang=lang)


def _extract_xlsx_all_strings_and_numbers(xlsx_path: Path) -> tuple[str, list[Alert]]:
    formula_alerts: list[Alert] = []
    wb_tables = read_tables(xlsx_path)
    for tbl in wb_tables:
        al, _ = audit_xlsx_live_formulas(tbl)
        formula_alerts.extend(al)
    strings_bag: list[str] = []
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        for name in zf.namelist():
            if name == "xl/sharedStrings.xml" or (
                name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
            ):
                root = ET.fromstring(zf.read(name))
                for el in root.iter():
                    if el.text:
                        strings_bag.append(el.text)
    return " ".join(strings_bag), formula_alerts


def _parse_pdf_tounicode_cmap(cmap_bytes: bytes) -> dict[bytes, str]:
    """Parse PDF `/ToUnicode` CMap `beginbfchar` and `beginbfrange` mappings (pure stdlib)."""
    txt = cmap_bytes.decode("latin-1", "ignore")
    mapping: dict[bytes, str] = {}
    for blk in re.findall(r"beginbfchar(.*?)endbfchar", txt, re.DOTALL):
        for src_h, dst_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", blk):
            try:
                if len(src_h) % 2 == 0 and len(dst_h) % 2 == 0:
                    mapping[bytes.fromhex(src_h)] = bytes.fromhex(dst_h).decode("utf-16-be", "ignore")
            except Exception:
                continue
    for blk in re.findall(r"beginbfrange(.*?)endbfrange", txt, re.DOTALL):
        for line in blk.splitlines():
            s_ln = line.strip()
            if not s_ln:
                continue
            m_arr = re.match(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]", s_ln)
            if m_arr:
                s_hex, _e_hex, arr_s = m_arr.groups()
                blen = max(1, len(s_hex) // 2)
                start_i = int(s_hex, 16)
                for off, dh in enumerate(re.findall(r"<([0-9A-Fa-f]+)>", arr_s)):
                    try:
                        if len(dh) % 2 == 0:
                            mapping[(start_i + off).to_bytes(blen, "big")] = bytes.fromhex(dh).decode(
                                "utf-16-be", "ignore"
                            )
                    except Exception:
                        continue
                continue
            m_rng = re.match(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", s_ln)
            if m_rng:
                s_hex, e_hex, d_hex = m_rng.groups()
                blen = max(1, len(s_hex) // 2)
                start_i, end_i = int(s_hex, 16), int(e_hex, 16)
                dst_i = int(d_hex, 16)
                dblen = max(2, len(d_hex) // 2)
                if end_i >= start_i and (end_i - start_i) <= 4096:
                    for off in range(end_i - start_i + 1):
                        try:
                            mapping[(start_i + off).to_bytes(blen, "big")] = (
                                (dst_i + off).to_bytes(dblen, "big").decode("utf-16-be", "ignore")
                            )
                        except Exception:
                            continue
    return mapping


def _unescape_pdf_literal(s: str) -> str:
    def _oct(m: re.Match[str]) -> str:
        return chr(int(m.group(1), 8) & 0xFF)

    s = re.sub(r"\\([0-7]{1,3})", _oct, s)
    return (
        s.replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\\(", "(")
        .replace("\\)", ")")
        .replace("\\\\", "\\")
    )


def _extract_pdf_text_stdlib_objects(raw: bytes) -> str:
    """Pure-stdlib PDF text extractor supporting Chromium `/ToUnicode` CMaps, Type0 UTF-16BE, Symbol & WinAnsi."""
    # Parse indirect objects while respecting stream `/Length` so binary bytes (including trailing 0x0D) never corrupt slicing.
    obj_bodies: dict[int, bytes] = {}
    obj_hdr_re = re.compile(rb"(?:^|[\r\n])(\d+)\s+\d+\s+obj\b")
    tok_end_or_stream_re = re.compile(rb"\bendobj\b|\bstream(?:\r\n|\n)")
    pos = 0
    raw_len = len(raw)
    while pos < raw_len:
        m_obj = obj_hdr_re.search(raw, pos)
        if not m_obj:
            break
        oid = int(m_obj.group(1))
        body_start = m_obj.end()
        m_tok = tok_end_or_stream_re.search(raw, body_start)
        if not m_tok:
            break
        if m_tok.group(0) == b"endobj":
            obj_bodies[oid] = raw[body_start : m_tok.start()]
            pos = m_tok.end()
            continue
        # `stream` appeared before `endobj`: jump past direct `/Length N` payload if present before locating `endobj`
        dict_head = raw[body_start : m_tok.start()]
        s_data_start = m_tok.end()
        m_len = re.search(rb"/Length\s+(\d+)(?!\s+\d+\s+R)", dict_head)
        search_from = min(raw_len, s_data_start + int(m_len.group(1))) if m_len else s_data_start
        m_end_after = re.search(rb"\bendobj\b", raw[search_from:])
        if not m_end_after:
            break
        body_end = search_from + m_end_after.start()
        obj_bodies[oid] = raw[body_start:body_end]
        pos = search_from + m_end_after.end()
    if not obj_bodies:
        return ""

    def _decompress_stream(body: bytes) -> bytes | None:
        m_s = re.search(rb"\bstream(?:\r\n|\n)", body)
        if not m_s:
            return None
        header = body[: m_s.start()]
        data_start = m_s.end()
        candidates: list[bytes] = []

        # 1. Prefer exact `/Length N` (direct or indirect object reference) so trailing 0x0D bytes are never stripped!
        exact_len: int | None = None
        m_len_ind = re.search(rb"/Length\s+(\d+)\s+\d+\s+R", header)
        if m_len_ind:
            len_oid = int(m_len_ind.group(1))
            if len_oid in obj_bodies:
                m_int = re.search(rb"(\d+)", obj_bodies[len_oid])
                if m_int:
                    exact_len = int(m_int.group(1))
        else:
            m_len_dir = re.search(rb"/Length\s+(\d+)", header)
            if m_len_dir:
                exact_len = int(m_len_dir.group(1))
        if exact_len is not None and 0 <= exact_len <= len(body) - data_start:
            candidates.append(body[data_start : data_start + exact_len])

        # 2. Fallback: slice up to the LAST `endstream`, trying exact `\nendstream` BEFORE `\r\nendstream`
        end_idx = body.rfind(b"endstream")
        if end_idx > data_start:
            raw_slice = body[data_start:end_idx]
            if raw_slice.endswith(b"\n"):
                candidates.append(raw_slice[:-1])
                if raw_slice.endswith(b"\r\n"):
                    candidates.append(raw_slice[:-2])
            else:
                candidates.append(raw_slice)

        is_flate = b"/FlateDecode" in header
        for cand in candidates:
            if not is_flate:
                return cand
            try:
                return zlib.decompress(cand)
            except Exception:
                continue
        return None

    # Build font object descriptors: oid -> ("cmap", dict) | ("utf16be", None) | ("symbol", None) | ("winansi", None)
    font_specs: dict[int, tuple[str, dict[bytes, str] | None]] = {}
    for oid, body in obj_bodies.items():
        m_tu = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R", body)
        if m_tu:
            tu_oid = int(m_tu.group(1))
            if tu_oid in obj_bodies:
                cm_bytes = _decompress_stream(obj_bodies[tu_oid])
                if cm_bytes:
                    cm = _parse_pdf_tounicode_cmap(cm_bytes)
                    if cm:
                        font_specs[oid] = ("cmap", cm)
                        continue
        if b"/UniGB-UTF16-H" in body or b"/UniCNS-UTF16-H" in body or b"/UniJIS-UTF16-H" in body:
            font_specs[oid] = ("utf16be", None)
        elif b"/BaseFont /Symbol" in body:
            font_specs[oid] = ("symbol", None)
        elif b"/Type /Font" in body or b"/Type/Font" in body:
            font_specs[oid] = ("winansi", None)

    def _extract_font_map_from_dict(dict_bytes: bytes) -> dict[str, tuple[str, dict[bytes, str] | None]]:
        fmap: dict[str, tuple[str, dict[bytes, str] | None]] = {}
        # Inline /Font << ... >>
        for fm in re.finditer(rb"/Font\s*<<(.*?)>>", dict_bytes, re.DOTALL):
            for nm, fref in re.findall(rb"/([A-Za-z0-9_+-]+)\s+(\d+)\s+\d+\s+R", fm.group(1)):
                foid = int(fref)
                if foid in font_specs:
                    fmap[nm.decode("ascii", "ignore")] = font_specs[foid]
        # Indirect /Font N 0 R
        m_fref = re.search(rb"/Font\s+(\d+)\s+\d+\s+R", dict_bytes)
        if m_fref:
            fdict_oid = int(m_fref.group(1))
            if fdict_oid in obj_bodies:
                for nm, fref in re.findall(rb"/([A-Za-z0-9_+-]+)\s+(\d+)\s+\d+\s+R", obj_bodies[fdict_oid]):
                    foid = int(fref)
                    if foid in font_specs:
                        fmap[nm.decode("ascii", "ignore")] = font_specs[foid]
        return fmap

    global_fmap: dict[str, tuple[str, dict[bytes, str] | None]] = {}
    for body in obj_bodies.values():
        global_fmap.update(_extract_font_map_from_dict(body))

    def _decode_hex_token(hex_str: str, spec: tuple[str, dict[bytes, str] | None] | None) -> str:
        if len(hex_str) % 2 != 0:
            hex_str = hex_str + "0"
        try:
            raw_b = bytes.fromhex(hex_str)
        except ValueError:
            return ""
        if not spec:
            return ""
        kind, cmap = spec
        if kind == "cmap" and cmap:
            key_lens = sorted({len(k) for k in cmap}, reverse=True)
            out_chars: list[str] = []
            i = 0
            while i < len(raw_b):
                matched = False
                for kl in key_lens:
                    if i + kl <= len(raw_b) and raw_b[i : i + kl] in cmap:
                        out_chars.append(cmap[raw_b[i : i + kl]])
                        i += kl
                        matched = True
                        break
                if not matched:
                    i += key_lens[-1] if key_lens else 1
            return "".join(out_chars)
        if kind == "utf16be":
            if len(raw_b) % 2 == 0:
                return raw_b.decode("utf-16-be", "replace")
            return ""
        if kind == "symbol":
            return "".join(PDF_SYMBOL_BYTE_TO_CHAR.get(b, chr(b)) for b in raw_b)
        return raw_b.decode("cp1252", "replace")

    token_re = re.compile(
        r"/([A-Za-z0-9_+-]+)\s+[0-9.+-]+\s+Tf"
        r"|<([0-9A-Fa-f]+)>\s*Tj"
        r"|\(((?:\\.|[^\\()])*)\)\s*Tj"
        r"|\[([^\]]*)\]\s*TJ"
        r"|(?<=[\r\n])\s*(?:ET|1\s+0\s+0\s+1\s+[0-9.+-]+\s+[0-9.+-]+\s+Tm)\b"
    )

    def _decode_content_stream(dec_b: bytes, fmap: dict[str, tuple[str, dict[bytes, str] | None]]) -> list[str]:
        dec = dec_b.decode("latin-1", "ignore")
        cur_font = ""
        out: list[str] = []
        parts: list[str] = []
        for m in token_re.finditer(dec):
            if m.group(1):
                cur_font = m.group(1)
            elif m.group(2) is not None:
                spec = fmap.get(cur_font) or global_fmap.get(cur_font)
                parts.append(_decode_hex_token(m.group(2), spec))
            elif m.group(3) is not None:
                parts.append(_unescape_pdf_literal(m.group(3)))
            elif m.group(4) is not None:
                spec = fmap.get(cur_font) or global_fmap.get(cur_font)
                for sub in re.finditer(r"<([0-9A-Fa-f]+)>|\(((?:\\.|[^\\()])*)\)", m.group(4)):
                    if sub.group(1) is not None:
                        parts.append(_decode_hex_token(sub.group(1), spec))
                    elif sub.group(2) is not None:
                        parts.append(_unescape_pdf_literal(sub.group(2)))
            else:
                if parts:
                    out.append("".join(parts))
                    parts = []
        if parts:
            out.append("".join(parts))
        return out

    # Walk /Page objects in object order with per-page font resolution
    chunks: list[str] = []
    used_content_oids: set[int] = set()
    for oid in sorted(obj_bodies):
        body = obj_bodies[oid]
        if not re.search(rb"/Type\s*/Page(?![a-zA-Z])", body):
            continue
        page_fmap = dict(global_fmap)
        m_res_ref = re.search(rb"/Resources\s+(\d+)\s+\d+\s+R", body)
        if m_res_ref and int(m_res_ref.group(1)) in obj_bodies:
            page_fmap.update(_extract_font_map_from_dict(obj_bodies[int(m_res_ref.group(1))]))
        page_fmap.update(_extract_font_map_from_dict(body))

        content_oids: list[int] = []
        m_c_arr = re.search(rb"/Contents\s*\[(.*?)\]", body, re.DOTALL)
        if m_c_arr:
            content_oids.extend(int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", m_c_arr.group(1)))
        else:
            m_c_one = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", body)
            if m_c_one:
                content_oids.append(int(m_c_one.group(1)))
        for coid in content_oids:
            if coid in obj_bodies and coid not in used_content_oids:
                used_content_oids.add(coid)
                dec_b = _decompress_stream(obj_bodies[coid])
                if dec_b and b"BT" in dec_b:
                    chunks.extend(_decode_content_stream(dec_b, page_fmap))

    # Fallback: scan any remaining BT...ET content streams (e.g. Form XObjects)
    if not chunks:
        for oid in sorted(obj_bodies):
            if oid in used_content_oids:
                continue
            body = obj_bodies[oid]
            if b"/ToUnicode" in body or b"begincmap" in body:
                continue
            dec_b = _decompress_stream(body)
            if dec_b and b"BT" in dec_b:
                chunks.extend(_decode_content_stream(dec_b, global_fmap))
    return "\n".join(chunks)


def _extract_pdf_text_roundtrip(pdf_path: Path) -> str:
    try:
        pypdf_mod = importlib.import_module("pypdf")
        reader = pypdf_mod.PdfReader(str(pdf_path))
        extracted = "\n".join((page.extract_text() or "") for page in reader.pages)
        if extracted.strip():
            return extracted
    except Exception:
        pass
    raw = pdf_path.read_bytes()
    obj_extracted = _extract_pdf_text_stdlib_objects(raw)
    if obj_extracted.strip():
        return obj_extracted
    chunks: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        try:
            dec = zlib.decompress(m.group(1)).decode("latin-1", "ignore")
            for line_seg in dec.split(" Tm")[1:]:
                line_parts: list[str] = []
                for m_tj in re.finditer(
                    r"(?:/(F1B?|F2|F3|F4)\s+[0-9.]+\s+Tf\s+)?(?:\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f]+)>)\s*Tj",
                    line_seg,
                ):
                    fslot = m_tj.group(1) or "F1"
                    if m_tj.group(2) is not None:
                        line_parts.append(
                            m_tj.group(2)
                            .replace("\\(", "(")
                            .replace("\\)", ")")
                            .replace("\\\\", "\\")
                        )
                    elif m_tj.group(3) is not None:
                        raw_hx = bytes.fromhex(m_tj.group(3))
                        if fslot == "F3":
                            line_parts.append(
                                "".join(PDF_SYMBOL_BYTE_TO_CHAR.get(b, chr(b)) for b in raw_hx)
                            )
                        elif fslot in ("F1", "F1B", "F4"):
                            line_parts.append(raw_hx.decode("cp1252", "replace"))
                        elif len(raw_hx) % 2 == 0:
                            line_parts.append(raw_hx.decode("utf-16-be", "replace"))
                if line_parts:
                    chunks.append("".join(line_parts))
        except Exception:
            continue
    return "\n".join(chunks)


def verify_dual_track_roundtrip(
    ledger: FrozenAuditLedger, xlsx_path: Path, pdf_path: Path
) -> dict[str, Any]:
    if not xlsx_path.is_file() or xlsx_path.stat().st_size == 0:
        raise DualTrackVerificationError("Compiled XLSX file is missing or 0 bytes.")
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise DualTrackVerificationError("Compiled PDF file is missing or 0 bytes.")

    xlsx_blob, self_formula_alerts = _extract_xlsx_all_strings_and_numbers(xlsx_path)
    if self_formula_alerts:
        raise DualTrackVerificationError(
            f"Formula self-audit failed on compiled XLSX: {self_formula_alerts[0].message}"
        )

    pdf_blob = _extract_pdf_text_roundtrip(pdf_path)
    if "\ufffd" in pdf_blob or "\ufffd" in xlsx_blob:
        raise DualTrackVerificationError("Unicode replacement character detected in output.")

    for label, blob in (("XLSX", xlsx_blob), ("PDF", pdf_blob)):
        bad_m = _EXPORT_BLOCKLIST_RE.search(blob)
        if bad_m:
            raise DualTrackVerificationError(
                f"Non-institutional token tripped on {label}: '{bad_m.group(0)}'."
            )

    pdf_compact = " ".join(pdf_blob.split())
    pdf_nospace = re.sub(r"\s+", "", pdf_blob)
    xlsx_compact = " ".join(xlsx_blob.split())

    for rec in ledger.findings:
        for token_name, token_val in (
            ("case_id", rec.case_id),
            ("rule_id", rec.rule_id),
            ("protected_identifier", rec.protected_identifier),
        ):
            if token_val not in xlsx_compact:
                raise DualTrackVerificationError(
                    f"{token_name} '{token_val}' missing or coerced in XLSX XML."
                )
            tok_ns = re.sub(r"\s+", "", token_val)
            if token_val not in pdf_compact and (not tok_ns or tok_ns not in pdf_nospace):
                raise DualTrackVerificationError(
                    f"{token_name} '{token_val}' missing or truncated in compiled PDF."
                )

        if (
            rec.has_numeric_pair
            and rec.observed_value is not None
            and rec.reference_value is not None
            and rec.expected_abs_delta is not None
        ):
            for num_lbl, num_v in (
                ("observed", rec.observed_value),
                ("reference", rec.reference_value),
                ("abs_delta", rec.expected_abs_delta),
            ):
                fmt4 = f"{num_v:.4f}"
                if fmt4 not in pdf_compact and fmt4 not in pdf_nospace:
                    raise DualTrackVerificationError(
                        f"Numeric drift: {rec.case_id} {num_lbl}={fmt4} not found in compiled PDF."
                    )

    sha16 = ledger.ledger_sha256[:16]
    if sha16 not in xlsx_compact or (sha16 not in pdf_compact and sha16 not in pdf_nospace):
        raise DualTrackVerificationError("Manifest SHA-256 missing from XLSX or PDF.")

    return {
        "roundtrip_verified": True,
        "ledger_sha256": ledger.ledger_sha256,
        "findings_verified_3way": len(ledger.findings),
        "raw_alerts_consolidated": ledger.raw_alert_count,
        "category_a_verified": ledger.category_a_count,
        "category_b_verified": ledger.category_b_count,
        "category_c_verified": ledger.category_c_count,
        "xlsx_core_stat_006_alerts": 0,
        "date_coercion_failures": 0,
        "pdf_missing_glyphs": 0,
        "non_institutional_tokens": 0,
        "xlsx_bytes": xlsx_path.stat().st_size,
        "pdf_bytes": pdf_path.stat().st_size,
    }


def compile_verified_dual_track_pack(
    target: str | Path | Sequence[str | Path],
    *,
    out_xlsx: str | Path,
    out_pdf: str | Path,
    report: AuditReport | None = None,
    profiles: str = "auto",
    mode: str = "standard",
    lang: str = "en",
    translator_fn: Callable[[Sequence[str]], Sequence[str]] | None = None,
    export_slots_path: str | Path | None = None,
    import_slots_path: str | Path | None = None,
    html_intermediate_path: str | Path | None = None,
    pdf_renderer_script: str | Path | None = None,
) -> dict[str, Any]:
    """Compile round-trip-verified native `.xlsx`, `.pdf`, and optional `.html` verification reports."""
    xlsx_p = Path(out_xlsx).resolve()
    pdf_p = Path(out_pdf).resolve()
    base_ledger = build_frozen_audit_ledger(
        target,
        report=report,
        profiles=profiles,
        mode=mode,
    )

    imported_map: dict[str, str] | None = None
    if import_slots_path is not None:
        raw_imp = json.loads(Path(import_slots_path).read_text(encoding="utf-8"))
        if isinstance(raw_imp, Mapping) and isinstance(raw_imp.get("masked_items"), list):
            imported_map = {
                str(it["case_id"]): str(it.get("translated_skeleton", it.get("masked_skeleton", "")))
                for it in raw_imp["masked_items"]
                if isinstance(it, Mapping) and "case_id" in it
            }
        elif isinstance(raw_imp, Mapping):
            imported_map = {str(k): str(v) for k, v in raw_imp.items()}

    ledger, vault_meta = localize_frozen_ledger_via_vault(
        base_ledger,
        lang=lang,
        translator_fn=translator_fn,
        imported_translations=imported_map,
    )

    if export_slots_path is not None:
        esp = Path(export_slots_path)
        esp.parent.mkdir(parents=True, exist_ok=True)
        esp.write_text(
            json.dumps(
                {
                    "ledger_sha256": ledger.ledger_sha256,
                    "lang": vault_meta["lang"],
                    "slots_locked": vault_meta["slots_locked"],
                    "masked_items": vault_meta["masked_items"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    html_str = render_ledger_html(ledger, lang=lang)
    try:
        _compile_xlsx_from_ledger(ledger, xlsx_p, lang=lang)
        _compile_pdf_from_html(
            html_str,
            ledger,
            pdf_p,
            lang=lang,
            html_out_path=Path(html_intermediate_path) if html_intermediate_path else None,
            renderer_script=Path(pdf_renderer_script) if pdf_renderer_script else None,
        )
        proof = verify_dual_track_roundtrip(ledger, xlsx_p, pdf_p)
        proof["lang"] = vault_meta["lang"]
        proof["slots_locked"] = vault_meta["slots_locked"]
        proof["stray_llm_digits_blocked"] = vault_meta["stray_llm_digits_blocked"]
    except Exception:
        xlsx_p.unlink(missing_ok=True)
        pdf_p.unlink(missing_ok=True)
        raise

    return {
        "engine": ledger.engine_label,
        "target": ledger.target_name,
        "generated_utc": ledger.generated_utc,
        "xlsx_path": str(xlsx_p),
        "pdf_path": str(pdf_p),
        "html_path": str(Path(html_intermediate_path).resolve()) if html_intermediate_path else None,
        "proof": proof,
    }
