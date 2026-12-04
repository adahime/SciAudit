"""Zero-Config Tri-Modal Cross-Verification Engine (`sciaudit.core.tri_modal`).

Pure Python stdlib + NumPy ONLY (zero LLMs, zero network calls, zero extra CLI flags).

When a scan directory contains auditable manuscript documents (`.pdf`, `.xml`, `.nxml`,
`.jats`, `.docx`, `.html`) alongside research code (`.py`, `.R`, `.ipynb`, ...) and/or
Source Data tables (`.xlsx`, `.csv`, `.tsv`), this module automatically:

  1. Extracts explicit, syntax-locked Methods claims from manuscript segments into an
     in-memory Auto-Contract (with manuscript file, location, and verbatim quote) and
     emits `CONTRACT-VIOLATION` strictly when code or data contradicts the claim.
  2. Cross-verifies named manuscript table metrics (`est [lo, hi]`) against explicitly
     number-matched Source Data `.xlsx`/`.csv` sheets (`TRI-MODAL-002`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..domains.doc_axioms.extractors import TextSegment, normalize_medical_typography
from ..types import Alert, AuditReport, TableData
from .contract import verify_contract
from .statcheck import _tables_semantically_mismatched
from .statcheck_extract import _normalize_key, extract_ci_records

_NEGATION_GUARD_RE = re.compile(
    r"\b(?:not|never|without|no\s+longer|rather\s+than|instead\s+of|failed\s+to|did\s+not|limitation|future\s+work)\b",
    re.I,
)

_PATIENT_SPLIT_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "patient",
        re.compile(
            r"\b(?:data|dataset|patients?|subjects?|participants?|donors?|samples?|cohort|slides?|images?|records?)\s+"
            r"(?:were|was|are)\s+(?:randomly\s+)?(?:partitioned|divided|split|stratified|assigned|grouped)\s+"
            r"(?:at\s+the\s+|by\s+)(?:individual\s+)?(?P<lvl>patient|subject|participant|donor)(?:[- ]level)?\b",
            re.I,
        ),
    ),
    (
        "patient",
        re.compile(
            r"\b(?P<lvl>patient|subject|participant|donor)[- ]level\s+"
            r"(?:train[- /]test\s+|cross[- ]validation\s+|data\s+)?split(?:ting|s)?\s+"
            r"(?:was|were)\s+(?:used|performed|applied|employed|enforced)\b",
            re.I,
        ),
    ),
    (
        "patient",
        re.compile(
            r"\bno\s+(?:single\s+)?(?P<lvl>patient|subject|participant|donor)s?\s+"
            r"(?:appeared|overlapped|was\s+shared|were\s+shared|existed)\s+"
            r"(?:in|across|between)\s+both\s+(?:the\s+)?train(?:ing)?\s+and\s+(?:validation|test)",
            re.I,
        ),
    ),
    (
        "scaffold",
        re.compile(
            r"\b(?:Bemis[- ]Murcko\s+)?scaffold[- ](?:based\s+|level\s+)?split(?:ting)?\s+"
            r"(?:was|were)\s+(?:used|performed|applied|employed)\b",
            re.I,
        ),
    ),
    (
        "temporal",
        re.compile(
            r"\b(?:chronological|prospective\s+temporal|strictly\s+temporal)\s+"
            r"(?:train[- /]test\s+)?split(?:ting)?\s+(?:was|were)\s+(?:used|performed|applied|employed)\b",
            re.I,
        ),
    ),
)

_WITHIN_FOLD_PREPROC_RE = re.compile(
    r"\b(?:imputation|scaling|normalization|standardization|z[- ]score|feature\s+selection|SMOTE|oversampling)"
    r"(?:\s+and\s+[a-z_ ]+)?\s+(?:was|were)\s+(?:fitted|performed|computed|estimated|learned)\s+"
    r"(?:strictly\s+|exclusively\s+|solely\s+|only\s+)?"
    r"(?:within\s+each\s+(?:training\s+)?fold|on\s+the\s+training\s+(?:set|split|data|folds?)\s+only)\b",
    re.I,
)

_VAL_ONLY_ES_CLAIM_RE = re.compile(
    r"\b(?:early\s+stopping|model\s+selection|checkpoint\s+selection)"
    r"(?:\s+and\s+hyperparameter\s+tuning)?\s+(?:was|were)\s+"
    r"(?:performed|monitored|determined|guided|based)\s+"
    r"(?:strictly\s+|exclusively\s+|solely\s+)?on\s+the\s+(?:validation|development|inner[- ]fold)\s+(?:set|split|cohort)\b",
    re.I,
)

_DOC_METRIC_TRIPLE_RE = re.compile(
    r"(?<![A-Za-z0-9_.\^/])(?P<est>\d+\.\d+)(?P<pct>%?)\s*[\(\[]\s*"
    r"(?:9[059]%\s*(?:CI|CrI)[,:\s=]*)?"
    r"(?P<lo>\d+\.\d+)%?\s*(?:to|–|—|\s-\s|,\s*|-)\s*(?P<hi>\d+\.\d+)%?\s*[\)\]]",
    re.I,
)

_CORE_DISCRIM_HDR_RE = re.compile(
    r"\b(?P<m>AUROC|AUC|C[- ]statistic|C[- ]index|AUPRC|Sensitivity|Specificity|PPV|NPV|F1[- ]score|Accuracy)\b",
    re.I,
)

_TABLE_ID_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?P<kind>supplementary[\s_]*table|supp\.?[\s_]*table|etable|table[\s_]*s|s[\s_]*table|table)[\s_\-]*(?P<num>\d+[a-z]?)(?![A-Za-z0-9])",
    re.I,
)


def _extract_table_ids(meta: str) -> set[tuple[bool, str]]:
    """Extract `(is_supplementary, table_number)` identifiers such as `Table 2` -> `(False, '2')`."""
    ids: set[tuple[bool, str]] = set()
    for m in _TABLE_ID_RE.finditer(meta):
        kind_low = re.sub(r"[\s_]+", " ", m.group("kind").strip().lower())
        num_low = m.group("num").strip().lower()
        is_supp = (
            "supp" in kind_low
            or kind_low.startswith("etable")
            or kind_low.endswith(" s")
            or kind_low.startswith("s ")
        )
        ids.add((is_supp, num_low))
    return ids


def extract_auto_contract_from_segments(
    doc_segments: Sequence[tuple[Path, Sequence[TextSegment]]],
) -> dict[str, Any]:
    """Extract high-precision explicit Methods claims from manuscript segments."""
    contract: dict[str, Any] = {}
    provenance: dict[str, dict[str, str]] = {}

    for doc_path, segments in doc_segments:
        for seg in segments:
            text = normalize_medical_typography(seg.text)
            if not text or len(text) < 20:
                continue

            if "split_level" not in contract:
                for canonical_lvl, rx in _PATIENT_SPLIT_CLAIM_PATTERNS:
                    m = rx.search(text)
                    if m:
                        pre_win = text[max(0, m.start() - 35) : m.start()]
                        if _NEGATION_GUARD_RE.search(pre_win):
                            continue
                        lvl = (m.groupdict().get("lvl") or canonical_lvl).lower()
                        contract["split_level"] = lvl
                        provenance["split_level"] = {
                            "file": str(doc_path),
                            "location": seg.location,
                            "quote": m.group(0).strip()[:160],
                        }
                        break

            if "preprocessing_scope" not in contract:
                m_pre = _WITHIN_FOLD_PREPROC_RE.search(text)
                if m_pre:
                    pre_win = text[max(0, m_pre.start() - 35) : m_pre.start()]
                    if not _NEGATION_GUARD_RE.search(pre_win):
                        contract["preprocessing_scope"] = "within_fold"
                        provenance["preprocessing_scope"] = {
                            "file": str(doc_path),
                            "location": seg.location,
                            "quote": m_pre.group(0).strip()[:160],
                        }

            if "early_stopping_split" not in contract:
                m_es = _VAL_ONLY_ES_CLAIM_RE.search(text)
                if m_es:
                    pre_win = text[max(0, m_es.start() - 35) : m_es.start()]
                    if not _NEGATION_GUARD_RE.search(pre_win):
                        contract["early_stopping_split"] = "validation"
                        provenance["early_stopping_split"] = {
                            "file": str(doc_path),
                            "location": seg.location,
                            "quote": m_es.group(0).strip()[:160],
                        }

    if provenance:
        contract["_provenance"] = provenance
    return contract


def _canon_metric(raw_metric: str) -> str:
    s = raw_metric.strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("auroc", "auc", "roc_auc"):
        return "auc"
    if s in ("c_statistic", "c_index", "harrell_c"):
        return "c_index"
    if s in ("f1_score", "f1"):
        return "f1"
    return _normalize_key(s)


def cross_verify_manuscript_and_tables(
    doc_segments: Sequence[tuple[Path, Sequence[TextSegment]]],
    tables: Sequence[TableData],
) -> tuple[list[Alert], int]:
    """Compare named manuscript table CI triples against Source Data tables (`TRI-MODAL-002`)."""
    if not doc_segments or not tables:
        return [], 0

    # Index Source-Data CIRecords by (normalized_row_key, canonical_metric)
    tbl_index: dict[tuple[str, str], list[tuple[TableData, Any]]] = {}
    for tbl in tables:
        for rec in extract_ci_records(tbl):
            if rec.row_key.startswith("row_") or len(rec.row_key) < 3 or rec.estimate is None:
                continue
            m_hdr = _CORE_DISCRIM_HDR_RE.search(rec.metric_name)
            if not m_hdr:
                continue
            key = (rec.row_key, _canon_metric(m_hdr.group("m")))
            tbl_index.setdefault(key, []).append((tbl, rec))

    if not tbl_index:
        return [], 0

    alerts: list[Alert] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()
    n_checked = 0

    for doc_path, segments in doc_segments:
        for seg in segments:
            if not seg.row_stub or len(seg.row_stub.strip()) < 3:
                continue
            row_key = _normalize_key(seg.row_stub)
            if not row_key or row_key.startswith("row_") or len(row_key) < 3:
                continue
            m_hdr = _CORE_DISCRIM_HDR_RE.search(seg.header_context or "")
            if not m_hdr:
                continue
            m_key = _canon_metric(m_hdr.group("m"))
            candidates = tbl_index.get((row_key, m_key))
            if not candidates:
                continue

            text = normalize_medical_typography(seg.text)
            m_ci = _DOC_METRIC_TRIPLE_RE.search(text)
            if not m_ci:
                continue

            est_doc = float(m_ci.group("est"))
            lo_doc = float(m_ci.group("lo"))
            hi_doc = float(m_ci.group("hi"))
            is_pct_doc = bool(m_ci.group("pct")) or est_doc > 1.5
            est_doc_u = est_doc / 100.0 if is_pct_doc else est_doc
            lo_doc_u = lo_doc / 100.0 if is_pct_doc else lo_doc
            hi_doc_u = hi_doc / 100.0 if is_pct_doc else hi_doc
            if not (0.0 <= est_doc_u <= 1.05):
                continue

            doc_meta = f"{doc_path.stem} {seg.location} {seg.header_context}"
            doc_tbl_ids = _extract_table_ids(f"{seg.location} {seg.header_context}")

            compatible: list[tuple[TableData, Any, float, float, float, bool]] = []
            for tbl, rec in candidates:
                src_stem = Path(tbl.source_file).stem if tbl.source_file else ""
                tbl_meta = f"{src_stem} {tbl.sheet_base_name or tbl.name} {' '.join(tbl.caption_lines[:1])}"
                if _tables_semantically_mismatched(doc_meta, tbl_meta):
                    continue
                src_tbl_ids = _extract_table_ids(tbl_meta)
                if doc_tbl_ids and src_tbl_ids and doc_tbl_ids.isdisjoint(src_tbl_ids):
                    # Explicit table-number mismatch (e.g. Manuscript `Table 2` vs Source Data `Table 3`)
                    continue
                is_pct_tbl = rec.is_percent_scale or (rec.estimate is not None and rec.estimate > 1.5)
                est_tbl_u = float(rec.estimate) / 100.0 if is_pct_tbl else float(rec.estimate)
                lo_tbl_u = float(rec.lo) / 100.0 if is_pct_tbl else float(rec.lo)
                hi_tbl_u = float(rec.hi) / 100.0 if is_pct_tbl else float(rec.hi)
                if not (0.0 <= est_tbl_u <= 1.05):
                    continue
                exact_tbl_id_match = bool(doc_tbl_ids and src_tbl_ids and (doc_tbl_ids & src_tbl_ids))
                compatible.append((tbl, rec, est_tbl_u, lo_tbl_u, hi_tbl_u, exact_tbl_id_match))

            if not compatible:
                continue

            # Strictly require explicit matching table identifiers (e.g. Manuscript `Table 2` <-> Source Data `Table 2`)
            compatible = [item for item in compatible if item[5]]
            if len(compatible) != 1:
                continue

            n_checked += 1
            tbl, rec, est_tbl_u, lo_tbl_u, hi_tbl_u, _ = compatible[0]
            diff_est = abs(est_doc_u - est_tbl_u)
            diff_ci = max(abs(lo_doc_u - lo_tbl_u), abs(hi_doc_u - hi_tbl_u))
            sig = (str(doc_path), seg.location, row_key, m_key)
            if (diff_est >= 0.02 or diff_ci >= 0.03) and sig not in seen_pairs:
                seen_pairs.add(sig)
                tbl_file = Path(tbl.source_file).name if tbl.source_file else tbl.name
                alerts.append(
                    Alert(
                        rule_id="TRI-MODAL-002",
                        domain="tri_modal",
                        module="tri_modal",
                        severity="CRITICAL",
                        priority="P0",
                        title="Manuscript table metric contradicts accompanying Source Data workbook",
                        message=(
                            f"Manuscript `{doc_path.name}` ({seg.location}) reports `{seg.row_stub.strip()}` "
                            f"{m_hdr.group('m')} = {est_doc_u:.3f} [{lo_doc_u:.3f}, {hi_doc_u:.3f}], whereas "
                            f"Source Data `{tbl_file}` (sheet '{tbl.name}', row {rec.row_index}) records "
                            f"{est_tbl_u:.3f} [{lo_tbl_u:.3f}, {hi_tbl_u:.3f}] "
                            f"(|Δest| = {diff_est:.3f}, max |ΔCI| = {diff_ci:.3f})."
                        ),
                        file=str(doc_path),
                        location=seg.location,
                        certainty="DETERMINISTIC",
                        confidence=0.98,
                        evidence={
                            "certainty": "DETERMINISTIC",
                            "confidence": 0.98,
                            "row_key": row_key,
                            "metric": m_key,
                            "manuscript_file": str(doc_path),
                            "manuscript_location": seg.location,
                            "manuscript_triple": [round(est_doc_u, 4), round(lo_doc_u, 4), round(hi_doc_u, 4)],
                            "source_data_file": tbl.source_file or tbl.name,
                            "source_data_sheet": tbl.name,
                            "source_data_triple": [round(est_tbl_u, 4), round(lo_tbl_u, 4), round(hi_tbl_u, 4)],
                            "abs_diff": round(diff_est, 4),
                            "max_ci_diff": round(diff_ci, 4),
                        },
                    )
                )

    return alerts, n_checked


def run_tri_modal_cross_verification(
    report: AuditReport,
    *,
    doc_segments: Sequence[tuple[Path, Sequence[TextSegment]]],
    tables: Sequence[TableData],
    mode: str = "standard",
    pre_gate_alerts: list[Alert] | None = None,
) -> None:
    """Enrich `report` in-place with deterministic claim-to-code & exact-table-ID Source-Data checks."""
    if not doc_segments:
        return

    mod_facts = (report.observed_facts or {}).get("modalities", {})
    n_code = int(mod_facts.get("code_files_scanned", 0))
    n_tables = len(tables)
    if n_code == 0 and n_tables == 0:
        return

    auto_contract = extract_auto_contract_from_segments(doc_segments)
    auto_clauses = [k for k in auto_contract if not k.startswith("_")]

    tri_alerts: list[Alert] = []
    if auto_clauses and report.contract_verification is None:
        c_alerts, c_summary = verify_contract(
            report,
            auto_contract,
            source="auto_manuscript",
            candidate_alerts=pre_gate_alerts,
        )
        if c_alerts:
            report.contract_verification = c_summary
            tri_alerts.extend(c_alerts)

    tm_alerts, n_metric_pairs = cross_verify_manuscript_and_tables(doc_segments, tables)
    tri_alerts.extend(tm_alerts)

    seen = {(a.rule_id, a.file, a.location, a.title) for a in report.alerts}
    for ta in tri_alerts:
        if mode in ("fast-gate", "strict-ci") and ta.certainty != "DETERMINISTIC":
            continue
        key = (ta.rule_id, ta.file, ta.location, ta.title)
        if key not in seen:
            seen.add(key)
            report.alerts.append(ta)

    report.observed_facts["tri_modal"] = {
        "documents_linked": len(doc_segments),
        "auto_contract_clauses": auto_clauses,
        "metric_pairs_verified": n_metric_pairs,
        "tri_modal_alerts": len(tri_alerts),
    }
