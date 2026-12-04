"""Universal Tabular & Matrix Split Integrity Engine (sciaudit.core.leakage).

Zero heavy dependencies (Python stdlib + NumPy only). Preserves proven forensic
checks from ClinAudit and generalizes them with a profile-driven Universal
Group / Entity / Temporal Isolation Checker across:
  1. Paired train/test CSV or TSV files
  2. Multi-sheet .xlsx train/test workbooks
  3. Single-table split-indicator columns (e.g., `split` = train / val / test)

Rules emitted:
  - CORE-LEAK-001: Exact / near-exact train-test feature-vector clones
  - CORE-LEAK-002: Improbable 1:1 mirror-clone multiplicity parity across splits
  - CORE-LEAK-003: Conflicting outcome labels on identical high-cardinality profiles
  - CORE-LEAK-004: Universal Group / Entity / Temporal Isolation breach across splits
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..io_utils import extract_numeric_matrix, read_tables
from ..types import Alert, TableData

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s])(train|training|dev|development|discovery)(?:$|[_\-\s])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s])(test|testing|holdout|held_?out|external|val|validation|prospective)(?:$|[_\-\s])",
    re.IGNORECASE,
)
_PROSPECTIVE_NAME_RE = re.compile(
    r"(?:prospective|temporal|future|chronological)",
    re.IGNORECASE,
)

_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|fold_?type|train_?test|is_?test|is_?train|cohort_?split)$",
    re.IGNORECASE,
)
_TRAIN_VAL_TOKENS = frozenset({"train", "training", "tr", "dev", "development", "discovery", "fit"})
_TEST_VAL_TOKENS = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"})
_VAL_VAL_TOKENS = frozenset({"val", "valid", "validation"})

_TEMPORAL_COL_RE = re.compile(
    r"(?:^|_)(?:date|timestamp|datetime|exam_?date|visit_?date|admission_?date|"
    r"collection_?date|diagnosis_?date|acq_?date|acquisition_?date|index_?date|"
    r"year|pub_?year|publication_?year|study_?year)(?:$|_)",
    re.IGNORECASE,
)

# Keys whose string values are CASE-SENSITIVE (SMILES aromatic 'c' != aliphatic 'C'!)
_CASE_SENSITIVE_KEYS = frozenset(
    {"smiles", "canonical_smiles", "isomeric_smiles", "scaffold", "murcko_scaffold", "inchi"}
)
# Keys where whitespace should be collapsed while preserving element case (Co != CO!)
_FORMULA_KEYS = frozenset({"formula", "pretty_formula", "reduced_formula", "composition"})

DEFAULT_GROUP_KEYS: tuple[str, ...] = (
    "group_id",
    "entity_id",
    "cluster_id",
    "patient_id",
    "subject_id",
    "exam_id",
    "mrn",
    "smiles",
    "canonical_smiles",
    "inchi",
    "inchikey",
    "formula",
    "pretty_formula",
    "reduced_formula",
    "composition",
    "material_id",
    "mp_id",
)


def _norm_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", h.strip().lower()).strip("_")


def _canonicalize_entity(val: Any, col_norm: str) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and val != val:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"na", "n/a", "nan", "null", "none", ".", "-"}:
        return None
    if col_norm in _CASE_SENSITIVE_KEYS or "smiles" in col_norm or "scaffold" in col_norm:
        return s
    if col_norm in _FORMULA_KEYS or "formula" in col_norm:
        return re.sub(r"\s+", "", s)
    return s.lower()


def _parse_temporal_value(val: Any) -> float | None:
    """Parse a year or ISO-like date into an ordinal float for temporal ordering checks."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        if not math.isfinite(f):
            return None
        if 1900.0 <= f <= 2100.0:
            return f
        return None
    s = str(val).strip()
    if not s:
        return None
    if re.match(r"^\d{4}$", s):
        yr = float(s)
        return yr if 1900.0 <= yr <= 2100.0 else None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m"):
        try:
            dt = datetime.strptime(s[:19], fmt)
            return dt.toordinal() / 365.2425
        except ValueError:
            continue
    return None


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exact_binomial_upper_tail_log10(k: int, n: int, p: float) -> tuple[float, float]:
    """Compute exact P(Binomial(n, p) >= k) and its log10 without float64 underflow."""
    if n <= 0 or k <= 0:
        return 1.0, 0.0
    if k > n or p <= 0.0:
        return 0.0, -math.inf
    if p >= 1.0:
        return 1.0, 0.0

    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_terms = [
        _log_comb(n, j) + j * log_p + (n - j) * log_q for j in range(k, n + 1)
    ]
    m = max(log_terms)
    log_sum = min(0.0, m + math.log(sum(math.exp(t - m) for t in log_terms)))
    log10_p = log_sum / math.log(10.0)
    p_val = math.exp(log_sum) if log_sum > -745.0 else 0.0
    return min(1.0, p_val), log10_p


class _UnionFind:
    __slots__ = ("parent",)

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _cluster_feature_rows(
    X_train: np.ndarray,
    X_test: np.ndarray,
    tol: float = 1e-10,
) -> tuple[list[dict[str, Any]], int]:
    """Group exact and near-exact (L_inf <= tol) feature rows across train and test."""
    n_tr = X_train.shape[0]
    n_te = X_test.shape[0]
    X_all = np.vstack([X_train, X_test]).astype(np.float64, copy=True)
    X_all[X_all == 0.0] = 0.0

    nan_mask = np.isnan(X_all)
    X_clean = np.where(nan_mask, 0.0, X_all)

    exact_map: dict[tuple[bytes, bytes], int] = {}
    rep_rows: list[np.ndarray] = []
    rep_masks: list[np.ndarray] = []
    rep_mask_keys: list[bytes] = []
    rep_train_idx: list[list[int]] = []
    rep_test_idx: list[list[int]] = []

    for i in range(n_tr + n_te):
        m_bytes = np.packbits(nan_mask[i]).tobytes()
        key = (m_bytes, X_clean[i].tobytes())
        cid = exact_map.get(key)
        if cid is None:
            cid = len(rep_rows)
            exact_map[key] = cid
            rep_rows.append(X_clean[i])
            rep_masks.append(nan_mask[i])
            rep_mask_keys.append(m_bytes)
            rep_train_idx.append([])
            rep_test_idx.append([])
        if i < n_tr:
            rep_train_idx[cid].append(i)
        else:
            rep_test_idx[cid].append(i - n_tr)

    n_unique = len(rep_rows)
    uf = _UnionFind(n_unique)
    near_merges = 0

    if tol > 0.0 and n_unique > 1:
        mask_groups: dict[bytes, list[int]] = {}
        for cid, m_key in enumerate(rep_mask_keys):
            mask_groups.setdefault(m_key, []).append(cid)

        for cids in mask_groups.values():
            if len(cids) < 2:
                continue
            finite_cols = ~rep_masks[cids[0]]
            if not np.any(finite_cols):
                for other in cids[1:]:
                    if uf.find(cids[0]) != uf.find(other):
                        uf.union(cids[0], other)
                        near_merges += 1
                continue

            M = np.vstack([rep_rows[c][finite_cols] for c in cids])
            med = np.median(M, axis=0)
            Mc = M - med
            d_eff = Mc.shape[1]
            w = np.sin(np.arange(1, d_eff + 1, dtype=np.float64) * 1.618033988749895) + 2.0
            w /= np.sum(w)

            proj = Mc @ w
            row_slack = tol + 1e-12 * (1.0 + (np.abs(Mc) @ w))
            order = np.argsort(proj, kind="mergesort")
            s_sorted = proj[order]
            slack_sorted = row_slack[order]
            k_len = len(order)

            for pos_i in range(k_len):
                idx_i = int(order[pos_i])
                s_i = s_sorted[pos_i]
                sl_i = slack_sorted[pos_i]
                row_i = M[idx_i]
                for pos_j in range(pos_i + 1, k_len):
                    if s_sorted[pos_j] - s_i > sl_i + slack_sorted[pos_j]:
                        break
                    idx_j = int(order[pos_j])
                    if np.all(np.abs(row_i - M[idx_j]) <= tol):
                        ca, cb = cids[idx_i], cids[idx_j]
                        if uf.find(ca) != uf.find(cb):
                            uf.union(ca, cb)
                            near_merges += 1

    grouped: dict[int, dict[str, Any]] = {}
    for cid in range(n_unique):
        root = uf.find(cid)
        entry = grouped.get(root)
        if entry is None:
            entry = {"train_indices": [], "test_indices": [], "member_reps": 0}
            grouped[root] = entry
        entry["train_indices"].extend(rep_train_idx[cid])
        entry["test_indices"].extend(rep_test_idx[cid])
        entry["member_reps"] += 1

    clusters = [
        {
            "train_indices": entry["train_indices"],
            "test_indices": entry["test_indices"],
            "near_exact": entry["member_reps"] > 1,
        }
        for entry in grouped.values()
    ]
    return clusters, near_merges


def _assess_feature_cardinality(X_all: np.ndarray, n_train: int) -> dict[str, Any]:
    n_rows, n_cols = X_all.shape
    n_continuous = 0
    log10_space = 0.0
    log_pair_collision = 0.0

    for j in range(n_cols):
        col = X_all[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            continue
        uniq, counts = np.unique(finite, return_counts=True)
        n_uniq = int(uniq.size)
        is_fractional = bool(np.any(np.abs(uniq - np.round(uniq)) > 1e-9))
        if is_fractional or n_uniq > 15:
            n_continuous += 1
        log10_space += math.log10(max(1, n_uniq))
        probs = counts.astype(np.float64) / float(finite.size)
        col_coll = float(np.sum(probs * probs))
        log_pair_collision += math.log(max(col_coll, 1e-300))

    pair_coll = math.exp(log_pair_collision) if log_pair_collision > -700.0 else 0.0
    if pair_coll <= 0.0:
        expected_hit_rate = 0.0
    elif pair_coll >= 1.0:
        expected_hit_rate = 1.0
    else:
        expected_hit_rate = -math.expm1(n_train * math.log1p(-pair_coll))

    is_low_cardinality = n_continuous == 0 and (
        log10_space < math.log10(max(n_rows, 2)) + 2.5 or expected_hit_rate > 0.02
    )
    return {
        "n_continuous_cols": n_continuous,
        "log10_state_space": round(log10_space, 3),
        "expected_random_hit_rate": round(expected_hit_rate, 6),
        "is_low_cardinality": is_low_cardinality,
    }


def audit_split_leakage(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    tol: float = 1e-10,
    file_label: str | None = None,
    location_label: str | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Run universal numeric split integrity, mirror-clone parity, and label-conflict audit."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_te = np.asarray(X_test, dtype=np.float64)
    if X_tr.ndim == 1:
        X_tr = X_tr.reshape(-1, 1)
    if X_te.ndim == 1:
        X_te = X_te.reshape(-1, 1)

    if X_tr.shape[0] == 0 or X_te.shape[0] == 0 or X_tr.shape[1] == 0:
        return [], {"skipped": True, "reason": "Empty train/test matrix"}
    if X_tr.shape[1] != X_te.shape[1]:
        return [], {
            "skipped": True,
            "reason": f"Feature dimension mismatch: train={X_tr.shape[1]}, test={X_te.shape[1]}",
        }

    n_tr = int(X_tr.shape[0])
    n_te = int(X_te.shape[0])
    n_total = n_tr + n_te

    y_tr_arr = np.asarray(y_train) if y_train is not None else None
    y_te_arr = np.asarray(y_test) if y_test is not None else None

    X_all = np.vstack([X_tr, X_te])
    card = _assess_feature_cardinality(X_all, n_tr)
    clusters, near_merges = _cluster_feature_rows(X_tr, X_te, tol=tol)

    leaked_test_indices: list[int] = []
    shared_clusters = 0
    near_exact_shared_clusters = 0

    m2_total = 0
    m2_mirror = 0
    dup_total = 0
    dup_mirror = 0

    conflicting_profiles = 0
    cross_split_conflicts = 0
    conflicting_rows = 0

    for cl in clusters:
        k_tr = len(cl["train_indices"])
        k_te = len(cl["test_indices"])
        m = k_tr + k_te

        if k_tr > 0 and k_te > 0:
            shared_clusters += 1
            leaked_test_indices.extend(cl["test_indices"])
            if cl["near_exact"]:
                near_exact_shared_clusters += 1

        if m >= 2:
            dup_total += 1
            if k_tr == k_te:
                dup_mirror += 1
            if m == 2:
                m2_total += 1
                if k_tr == 1 and k_te == 1:
                    m2_mirror += 1

        if y_tr_arr is not None or y_te_arr is not None:
            tr_lbls = (
                {float(y_tr_arr[i]) for i in cl["train_indices"] if np.isfinite(float(y_tr_arr[i]))}
                if (y_tr_arr is not None and k_tr > 0)
                else set()
            )
            te_lbls = (
                {float(y_te_arr[i]) for i in cl["test_indices"] if np.isfinite(float(y_te_arr[i]))}
                if (y_te_arr is not None and k_te > 0)
                else set()
            )
            all_lbls = tr_lbls | te_lbls
            if len(all_lbls) > 1:
                conflicting_profiles += 1
                conflicting_rows += m
                if tr_lbls and te_lbls:
                    cross_split_conflicts += 1

    n_test_leaked = len(leaked_test_indices)
    leak_fraction = n_test_leaked / max(n_te, 1)

    p_train = n_tr / max(n_total, 1)
    q2_null = 2.0 * p_train * (1.0 - p_train)
    p_m2, log10_p_m2 = exact_binomial_upper_tail_log10(m2_mirror, m2_total, q2_null)
    p_dup, log10_p_dup = exact_binomial_upper_tail_log10(dup_mirror, dup_total, q2_null)

    diagnostics: dict[str, Any] = {
        "n_train": n_tr,
        "n_test": n_te,
        "n_features": int(X_tr.shape[1]),
        "cardinality": card,
        "shared_profiles": shared_clusters,
        "near_exact_shared_profiles": near_exact_shared_clusters,
        "n_test_leaked": n_test_leaked,
        "test_leak_fraction": round(leak_fraction, 6),
        "m2_total": m2_total,
        "m2_mirror": m2_mirror,
        "m2_log10_p": round(log10_p_m2, 4) if math.isfinite(log10_p_m2) else None,
        "conflicting_profiles": conflicting_profiles,
        "cross_split_conflicts": cross_split_conflicts,
    }

    alerts: list[Alert] = []

    # CORE-LEAK-001: Exact / near-exact train-test feature-vector clones
    if not card["is_low_cardinality"]:
        if (n_test_leaked >= 3 and leak_fraction >= 0.02) or (
            n_test_leaked >= 10 and leak_fraction >= 0.005
        ):
            sev = "CRITICAL" if leak_fraction >= 0.15 or n_test_leaked >= 50 else "HIGH"
            near_note = (
                f" ({near_exact_shared_clusters} clusters matched within tol={tol:g})"
                if near_exact_shared_clusters > 0
                else ""
            )
            alerts.append(
                Alert(
                    rule_id="CORE-LEAK-001",
                    domain="core",
                    module="leakage",
                    severity=sev,  # type: ignore[arg-type]
                    priority="P0" if sev == "CRITICAL" else "P1",
                    title="Train-test feature-vector clone leakage detected",
                    message=(
                        f"{n_test_leaked}/{n_te} ({leak_fraction:.1%}) test rows match training "
                        f"feature vectors across {shared_clusters} shared profiles{near_note}."
                    ),
                    file=file_label,
                    location=location_label,
                    evidence={
                        "n_test_leaked": n_test_leaked,
                        "n_test": n_te,
                        "n_train": n_tr,
                        "test_leak_fraction": round(leak_fraction, 6),
                        "shared_profiles": shared_clusters,
                        "near_exact_shared_profiles": near_exact_shared_clusters,
                    },
                )
            )

    # CORE-LEAK-002: Improbable 1:1 mirror-clone multiplicity parity
    parity_m2_flag = m2_total >= 6 and (m2_mirror / max(m2_total, 1)) > q2_null + 0.15 and log10_p_m2 <= -4.0
    parity_dup_flag = dup_total >= 6 and (dup_mirror / max(dup_total, 1)) > q2_null + 0.15 and log10_p_dup <= -4.0
    if parity_m2_flag or parity_dup_flag:
        best_log10_p = min(log10_p_m2 if parity_m2_flag else 0.0, log10_p_dup if parity_dup_flag else 0.0)
        sev = "CRITICAL" if best_log10_p <= -6.0 else "HIGH"
        alerts.append(
            Alert(
                rule_id="CORE-LEAK-002",
                domain="core",
                module="leakage",
                severity=sev,  # type: ignore[arg-type]
                priority="P0" if sev == "CRITICAL" else "P1",
                title="Improbable 1:1 mirror-clone multiplicity parity across train/test splits",
                message=(
                    f"Exact 1:1 split symmetry observed in {m2_mirror}/{m2_total} multiplicity-2 "
                    f"profiles and {dup_mirror}/{dup_total} total duplicated profiles "
                    f"(null q2={q2_null:.3f}, log10(p)={best_log10_p:.2f})."
                ),
                file=file_label,
                location=location_label,
                evidence={
                    "m2_total": m2_total,
                    "m2_mirror": m2_mirror,
                    "m2_p_value": p_m2,
                    "dup_total": dup_total,
                    "dup_mirror": dup_mirror,
                    "dup_p_value": p_dup,
                },
            )
        )

    # CORE-LEAK-003: Conflicting outcome labels on identical high-cardinality profiles
    if not card["is_low_cardinality"] and conflicting_profiles >= 1:
        sev = "CRITICAL" if (cross_split_conflicts >= 1 or conflicting_profiles >= 3) else "HIGH"
        alerts.append(
            Alert(
                rule_id="CORE-LEAK-003",
                domain="core",
                module="leakage",
                severity=sev,  # type: ignore[arg-type]
                priority="P0" if cross_split_conflicts >= 1 else "P1",
                title="Conflicting outcome labels on identical feature profiles",
                message=(
                    f"{conflicting_profiles} identical high-cardinality feature profiles "
                    f"({conflicting_rows} rows; {cross_split_conflicts} cross-split) carry contradictory labels."
                ),
                file=file_label,
                location=location_label,
                evidence={
                    "conflicting_profiles": conflicting_profiles,
                    "cross_split_conflicts": cross_split_conflicts,
                    "conflicting_rows": conflicting_rows,
                },
            )
        )

    return alerts, diagnostics


def audit_group_isolation_tables(
    train_table: TableData,
    test_table: TableData,
    group_keys: Sequence[str] | None = None,
    temporal_strict: bool = False,
) -> tuple[list[Alert], dict[str, Any]]:
    """Universal Group / Entity / Temporal Isolation Checker across two split tables."""
    keys_norm = {_norm_header(k) for k in (group_keys or DEFAULT_GROUP_KEYS) if _norm_header(k)}
    if not keys_norm:
        keys_norm = {_norm_header(k) for k in DEFAULT_GROUP_KEYS}

    tr_col_map = {_norm_header(h): (j, h) for j, h in enumerate(train_table.headers)}
    te_col_map = {_norm_header(h): (j, h) for j, h in enumerate(test_table.headers)}

    file_lbl = train_table.source_file or train_table.name
    if test_table.source_file and test_table.source_file != train_table.source_file:
        file_lbl = f"{train_table.source_file} | {test_table.source_file}"
    loc_lbl = f"train='{train_table.name}' vs test='{test_table.name}'"

    alerts: list[Alert] = []
    checked_keys: list[str] = []
    overlaps: list[dict[str, Any]] = []

    for knorm in sorted(keys_norm):
        if knorm not in tr_col_map or knorm not in te_col_map:
            continue
        tr_j, tr_hdr = tr_col_map[knorm]
        te_j, _ = te_col_map[knorm]
        checked_keys.append(tr_hdr)

        tr_entities: set[str] = set()
        for row in train_table.rows:
            if tr_j < len(row):
                ent = _canonicalize_entity(row[tr_j], knorm)
                if ent is not None:
                    tr_entities.add(ent)

        te_entity_rows = 0
        leaked_te_rows = 0
        shared_entities: set[str] = set()
        for row in test_table.rows:
            if te_j < len(row):
                ent = _canonicalize_entity(row[te_j], knorm)
                if ent is not None:
                    te_entity_rows += 1
                    if ent in tr_entities:
                        leaked_te_rows += 1
                        shared_entities.add(ent)

        if shared_entities and te_entity_rows > 0:
            leak_frac = leaked_te_rows / float(te_entity_rows)
            # Guard against low-cardinality categorical columns (e.g. a column with only 2 values total)
            total_distinct = len(tr_entities | shared_entities)
            if total_distinct <= 2 and te_entity_rows >= 20:
                continue
            sev = "CRITICAL" if (len(shared_entities) >= 3 or leak_frac >= 0.05) else "HIGH"
            rec: dict[str, Any] = {
                "group_key": tr_hdr,
                "n_shared_entities": len(shared_entities),
                "n_leaked_test_rows": leaked_te_rows,
                "n_test_rows": te_entity_rows,
                "test_leak_fraction": round(leak_frac, 6),
                "sample_entities": sorted(shared_entities)[:10],
            }
            overlaps.append(rec)
            alerts.append(
                Alert(
                    rule_id="CORE-LEAK-004",
                    domain="core",
                    module="leakage",
                    severity=sev,  # type: ignore[arg-type]
                    priority="P0",
                    title=f"Cross-split group/entity isolation breach on `{tr_hdr}`",
                    message=(
                        f"{len(shared_entities)} unique `{tr_hdr}` entit(ies) overlap between train and test "
                        f"splits, contaminating {leaked_te_rows}/{te_entity_rows} ({leak_frac:.1%}) test rows "
                        f"(examples: {', '.join(rec['sample_entities'][:4])})."
                    ),
                    file=file_lbl,
                    location=f"{loc_lbl} col '{tr_hdr}'",
                    evidence=rec,
                )
            )

    # Optional Temporal Isolation check (triggered when temporal_strict=True or split name states prospective/temporal)
    temporal_info: dict[str, Any] = {}
    should_check_temporal = temporal_strict or bool(
        _PROSPECTIVE_NAME_RE.search(f"{test_table.name} {test_table.source_file or ''}")
    )
    if should_check_temporal:
        for knorm, (tr_j, tr_hdr) in tr_col_map.items():
            if knorm not in te_col_map or not _TEMPORAL_COL_RE.search(tr_hdr):
                continue
            te_j, _ = te_col_map[knorm]
            tr_ts = [v for row in train_table.rows if tr_j < len(row) and (v := _parse_temporal_value(row[tr_j])) is not None]
            te_ts = [v for row in test_table.rows if te_j < len(row) and (v := _parse_temporal_value(row[te_j])) is not None]
            if len(tr_ts) >= 3 and len(te_ts) >= 3:
                tr_max = max(tr_ts)
                te_min = min(te_ts)
                n_future_in_train = sum(1 for t in tr_ts if t > te_min + 1e-6)
                temporal_info[tr_hdr] = {
                    "train_max": round(tr_max, 4),
                    "test_min": round(te_min, 4),
                    "n_future_train_rows": n_future_in_train,
                }
                if n_future_in_train > 0:
                    alerts.append(
                        Alert(
                            rule_id="CORE-LEAK-004",
                            domain="core",
                            module="leakage",
                            severity="CRITICAL",
                            priority="P0",
                            title=f"Temporal split leakage on `{tr_hdr}` (future records in training set)",
                            message=(
                                f"{n_future_in_train}/{len(tr_ts)} training rows have `{tr_hdr}` later than "
                                f"the earliest test timestamp (train_max={tr_max:.3f} > test_min={te_min:.3f})."
                            ),
                            file=file_lbl,
                            location=f"{loc_lbl} col '{tr_hdr}'",
                            evidence={"temporal_col": tr_hdr, **temporal_info[tr_hdr]},
                        )
                    )

    return alerts, {
        "checked_keys": checked_keys,
        "overlaps": overlaps,
        "temporal": temporal_info,
    }


def _split_table_by_indicator_column(
    table: TableData,
) -> tuple[TableData, TableData, str] | None:
    """If a single table contains a `split`/`set`/`partition` column, partition into (train_tbl, test_tbl, col_name)."""
    if not table.headers or len(table.rows) < 4:
        return None
    split_j: int | None = None
    for j, h in enumerate(table.headers):
        if _SPLIT_COL_RE.match(h.strip()):
            split_j = j
            break
    if split_j is None:
        return None

    col_name = table.headers[split_j]
    col_low = col_name.strip().lower()
    train_rows: list[list[Any]] = []
    train_raw: list[list[str]] = []
    test_rows: list[list[Any]] = []
    test_raw: list[list[str]] = []
    val_rows: list[list[Any]] = []
    val_raw: list[list[str]] = []

    for i, row in enumerate(table.rows):
        if split_j >= len(row):
            continue
        raw_val = row[split_j]
        if raw_val is None:
            continue
        r_raw = table.raw_rows[i] if i < len(table.raw_rows) else []
        if isinstance(raw_val, bool):
            is_test = raw_val if "test" in col_low else (not raw_val)
            (test_rows if is_test else train_rows).append(row)
            if r_raw:
                (test_raw if is_test else train_raw).append(r_raw)
            continue
        if isinstance(raw_val, (int, float)) and raw_val in (0, 1):
            if "test" in col_low:
                is_test = int(raw_val) == 1
                (test_rows if is_test else train_rows).append(row)
                if r_raw:
                    (test_raw if is_test else train_raw).append(r_raw)
                continue
            if "train" in col_low:
                is_tr = int(raw_val) == 1
                (train_rows if is_tr else test_rows).append(row)
                if r_raw:
                    (train_raw if is_tr else test_raw).append(r_raw)
                continue
        tok = _norm_header(str(raw_val))
        if tok in _TRAIN_VAL_TOKENS:
            train_rows.append(row)
            if r_raw:
                train_raw.append(r_raw)
        elif tok in _TEST_VAL_TOKENS:
            test_rows.append(row)
            if r_raw:
                test_raw.append(r_raw)
        elif tok in _VAL_VAL_TOKENS:
            val_rows.append(row)
            if r_raw:
                val_raw.append(r_raw)

    # Prefer train vs test; fall back to train vs val if no explicit test rows
    eval_rows = test_rows if test_rows else val_rows
    eval_raw = test_raw if test_rows else val_raw
    eval_label = "test" if test_rows else "val"
    if not train_rows or not eval_rows:
        return None

    tr_tbl = TableData(
        name=f"{table.name}[{col_name}=train]",
        headers=list(table.headers),
        rows=train_rows,
        raw_rows=train_raw,
        source_file=table.source_file,
        sheet_base_name=table.sheet_base_name,
    )
    te_tbl = TableData(
        name=f"{table.name}[{col_name}={eval_label}]",
        headers=list(table.headers),
        rows=eval_rows,
        raw_rows=eval_raw,
        source_file=table.source_file,
        sheet_base_name=table.sheet_base_name,
    )
    return tr_tbl, te_tbl, col_name


def audit_tabular_split_tables(
    train_table: TableData,
    test_table: TableData,
    group_keys: Sequence[str] | None = None,
    target_col: str | None = None,
    tol: float = 1e-10,
    exclude_cols: set[str] | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Run BOTH Group/Entity Isolation and Numeric Feature-Vector Clone checks across two tables."""
    alerts: list[Alert] = []
    grp_alerts, grp_diag = audit_group_isolation_tables(
        train_table, test_table, group_keys=group_keys
    )
    alerts.extend(grp_alerts)

    # Exclude split indicator and group key ID columns from numeric matrix comparison
    ex_cols = set(exclude_cols or set())
    for k in (group_keys or ()):
        ex_cols.add(k.lower())

    X_tr, y_tr, f_tr, _ = extract_numeric_matrix(train_table, target_col=target_col, exclude_cols=ex_cols)
    X_te, y_te, f_te, _ = extract_numeric_matrix(test_table, target_col=target_col, exclude_cols=ex_cols)

    num_diag: dict[str, Any] = {"skipped": True}
    # Guard against numeric-only row collisions on string-input tables (e.g., SMILES / sequence / survival ID tables)
    # where primary string entity columns exist in both splits with STRICTLY ZERO joint overlap and <=4 residual numeric columns remain.
    _PRIMARY_STR_ENTITY_RE = re.compile(
        r"^(?:(?:canonical|isomeric|deep|sub|prod|reactant|product|parent|ligand|drug|mol)_?)*smiles\d*$|"
        r"^(?:smi\d*|selfies|inchi|inchikey|sequence|seq|aa_?seq|peptide|protein_?seq|"
        r"drug|fragment|ligand|compound|molecule|substrate|reactant|product|"
        r"tcga_?(?:id|barcode)|barcode|patient_?id|sample_?id|subject_?id|"
        r"compound_?id|mol_?id|molecule_?id|chembl_?id|drug_?id|pubchem_?cid|cas_?rn|cas_?no|cas_?id|uniprot_?id|pdb_?id)$",
        re.IGNORECASE,
    )
    tr_hdr_map = {_norm_header(h): j for j, h in enumerate(train_table.headers)}
    te_hdr_map = {_norm_header(h): j for j, h in enumerate(test_table.headers)}
    has_disjoint_primary_str = False
    matched_entity_pairs: list[tuple[int, int]] = []
    for h_norm, tr_j in tr_hdr_map.items():
        if h_norm in te_hdr_map and _PRIMARY_STR_ENTITY_RE.match(h_norm):
            te_j = te_hdr_map[h_norm]
            matched_entity_pairs.append((tr_j, te_j))
            tr_vals = {str(r[tr_j]).strip() for r in train_table.rows if tr_j < len(r) and r[tr_j] is not None and str(r[tr_j]).strip()}
            te_vals = {str(r[te_j]).strip() for r in test_table.rows if te_j < len(r) and r[te_j] is not None and str(r[te_j]).strip()}
            if len(tr_vals) >= 5 and len(te_vals) >= 5 and len(tr_vals & te_vals) == 0:
                has_disjoint_primary_str = True
                break
    if not has_disjoint_primary_str and len(matched_entity_pairs) >= 2:
        tr_tuples = {
            tuple(str(r[tr_j]).strip() for tr_j, _ in matched_entity_pairs)
            for r in train_table.rows
            if all(tr_j < len(r) and r[tr_j] is not None and str(r[tr_j]).strip() for tr_j, _ in matched_entity_pairs)
        }
        te_tuples = {
            tuple(str(r[te_j]).strip() for _, te_j in matched_entity_pairs)
            for r in test_table.rows
            if all(te_j < len(r) and r[te_j] is not None and str(r[te_j]).strip() for _, te_j in matched_entity_pairs)
        }
        if len(tr_tuples) >= 5 and len(te_tuples) >= 5 and len(tr_tuples & te_tuples) == 0:
            has_disjoint_primary_str = True

    if f_tr and f_te:
        te_idx_map = {name.lower(): idx for idx, name in enumerate(f_te)}
        common_tr: list[int] = []
        common_te: list[int] = []
        for i, name in enumerate(f_tr):
            j = te_idx_map.get(name.lower())
            if j is not None:
                common_tr.append(i)
                common_te.append(j)
        if len(common_tr) >= 2 and not (has_disjoint_primary_str and len(common_tr) <= 4):
            file_lbl = train_table.source_file or train_table.name
            if test_table.source_file and test_table.source_file != train_table.source_file:
                file_lbl = f"{train_table.source_file} | {test_table.source_file}"
            loc_lbl = f"train='{train_table.name}' vs test='{test_table.name}'"
            num_alerts, num_diag = audit_split_leakage(
                X_tr[:, common_tr],
                X_te[:, common_te],
                y_train=y_tr,
                y_test=y_te,
                tol=tol,
                file_label=file_lbl,
                location_label=loc_lbl,
            )
            alerts.extend(num_alerts)

    return alerts, {"group_isolation": grp_diag, "numeric_leakage": num_diag}


def audit_single_table_split_column(
    table: TableData,
    group_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> tuple[list[Alert], dict[str, Any]]:
    """Audit a single table containing an explicit `split` / `set` / `partition` column."""
    split_res = _split_table_by_indicator_column(table)
    if split_res is None:
        return [], {"skipped": True}
    tr_tbl, te_tbl, split_col = split_res
    return audit_tabular_split_tables(
        tr_tbl,
        te_tbl,
        group_keys=group_keys,
        tol=tol,
        exclude_cols={split_col.lower()},
    )


def pair_train_test_files(table_files: list[Path]) -> list[tuple[Path, Path]]:
    """Pair train and test CSV/TSV files residing in the same directory."""
    by_dir: dict[Path, list[Path]] = {}
    for p in table_files:
        if p.suffix.lower() in (".csv", ".tsv"):
            by_dir.setdefault(p.parent, []).append(p)

    pairs: list[tuple[Path, Path]] = []
    for _, files in sorted(by_dir.items()):
        trains = [p for p in files if _TRAIN_NAME_RE.search(p.stem)]
        tests = [p for p in files if _TEST_NAME_RE.search(p.stem) and p not in trains]
        for tr in trains:
            tr_norm = _TRAIN_NAME_RE.sub("_", tr.stem).strip("_").lower()
            matched_te = None
            for te in tests:
                te_norm = _TEST_NAME_RE.sub("_", te.stem).strip("_").lower()
                if tr_norm == te_norm:
                    matched_te = te
                    break
            if matched_te is not None:
                pairs.append((tr, matched_te))
            elif len(trains) == 1 and len(tests) == 1:
                pairs.append((tr, tests[0]))
    return pairs


def audit_xlsx_splits(
    xlsx_path: str | Path,
    group_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
    tables: list[TableData] | None = None,
) -> list[Alert]:
    """Detect train/test sheet pairs inside a multi-sheet .xlsx file and audit leakage."""
    tbls = tables if tables is not None else read_tables(xlsx_path)
    if len(tbls) < 2:
        return []
    train_sheets = [t for t in tbls if _TRAIN_NAME_RE.search(t.name)]
    test_sheets = [t for t in tbls if _TEST_NAME_RE.search(t.name) and t not in train_sheets]
    alerts: list[Alert] = []
    for tr in train_sheets:
        for te in test_sheets:
            pair_alerts, _ = audit_tabular_split_tables(
                tr, te, group_keys=group_keys, tol=tol
            )
            alerts.extend(pair_alerts)
    return alerts
