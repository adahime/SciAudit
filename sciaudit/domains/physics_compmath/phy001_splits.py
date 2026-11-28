"""Modular domain submodule `physics_compmath.phy001_splits` (SciAudit v1.0)."""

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
    Counter,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    Sequence,
    TableData,
    _NA_TOKENS,
    _ast_pair_train_test_tables,
    _ast_split_single_table,
    _ast_stem_key,
    _collect_names,
    _collect_names_and_attrs,
    _extract_assign_targets,
    _extract_imports,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _norm_header,
    _to_float_scalar,
    _walk_live_nodes,
    ast,
    dataclass,
    datetime,
    field,
    math,
    np,
    partial,
    re,
)


# =============================================================================
# 2. PHY-001: MD Trajectory & Astrophysics Source / Sky-Coord Split Leakage
# =============================================================================

DEFAULT_PHYS_GROUP_KEYS: tuple[str, ...] = (
    "traj_id",
    "trajectory_id",
    "sim_id",
    "simulation_id",
    "run_id",
    "source_id",
    "object_id",
    "gaia_id",
    "tic_id",
    "kic_id",
    "halo_id",
    "star_id",
    "galaxy_id",
    "catalog_id",
    "event_id",
    "replica_id",
    "walker_id",
    "ensemble_id",
)

_RA_COL_RE = re.compile(
    r"^(?:ra|ra_?deg|ra_?j2000|ra_?icrs|right_?ascension|alpha_?j2000|obj_?ra|src_?ra)$",
    re.IGNORECASE,
)
_DEC_COL_RE = re.compile(
    r"^(?:dec|dec_?deg|dec_?j2000|dec_?icrs|declination|delta_?j2000|obj_?dec|src_?dec)$",
    re.IGNORECASE,
)

_FRAME_OR_TIME_COL_RE = re.compile(
    r"^(?:frame|frame_?id|frame_?idx|frame_?num|snapshot|snapshot_?id|step|md_?step|"
    r"timestep|time_?step|time_?ps|time_?ns|time_?fs|time_?s|sim_?time|mjd|bjd|hjd|jd|"
    r"epoch|obs_?time|t_?obs|obs_?mjd|time|date|datetime|timestamp|year)$",
    re.IGNORECASE,
)
_EXPLICIT_FRAME_COL_RE = re.compile(
    r"^(?:frame|frame_?id|frame_?idx|frame_?num|snapshot|snapshot_?id|md_?step|timestep|time_?step)$",
    re.IGNORECASE,
)

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|calib|calibration)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|verif|verification)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train)$",
    re.IGNORECASE,
)
_FOLD_COL_RE = re.compile(r"^(?:fold|cv_?fold|kfold|split_?fold)$", re.IGNORECASE)
_TRAIN_VAL_TOKENS = frozenset({"train", "training", "tr", "dev", "development", "fit"})
_TEST_VAL_TOKENS = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"})
_VAL_VAL_TOKENS = frozenset({"val", "valid", "validation"})


def _canonicalize_entity_id(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    if re.match(r"^\d+\.0+$", s):
        s = s.split(".", 1)[0]
    return re.sub(r"\s+", "_", s.lower())


def _parse_order_value(val: Any) -> float | None:
    """Parse numeric frame/timestep/MJD/BJD or ISO date/datetime into ordered float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        pass
    s_clean = s.replace("Z", "").strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y-%m",
    ):
        try:
            dt = datetime.strptime(s_clean[:19], fmt)
            return dt.timestamp() / 86400.0
        except ValueError:
            continue
    return None


_stem_key = partial(_ast_stem_key, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


_pair_train_test_tables = partial(_ast_pair_train_test_tables, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE)


_split_single_table = partial(_ast_split_single_table, split_col_re=_SPLIT_COL_RE, train_tokens=_TRAIN_VAL_TOKENS, test_tokens=_TEST_VAL_TOKENS, val_tokens=_VAL_VAL_TOKENS, min_rows=2)


def _find_ra_dec_cols(headers: Sequence[str]) -> tuple[int, int] | None:
    ra_i: int | None = None
    dec_i: int | None = None
    for idx, h in enumerate(headers):
        nh = _norm_header(h)
        if ra_i is None and _RA_COL_RE.match(nh):
            ra_i = idx
        elif dec_i is None and _DEC_COL_RE.match(nh):
            dec_i = idx
    if ra_i is not None and dec_i is not None:
        return ra_i, dec_i
    return None


def _extract_ra_dec_array(table: TableData, ra_i: int, dec_i: int) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for r in table.rows:
        if ra_i < len(r) and dec_i < len(r):
            ra = _to_float_scalar(r[ra_i])
            dec = _to_float_scalar(r[dec_i])
            if ra is not None and dec is not None and -180.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0:
                pts.append((ra % 360.0, dec))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _count_near_duplicate_sky_coords(
    tr_coords: np.ndarray,
    te_coords: np.ndarray,
    tol_deg: float = 1e-3,
) -> tuple[int, list[dict[str, float]]]:
    """O(N log N) sweep-line count of test (RA, Dec) within spherical angular separation <= `tol_deg`."""
    if tr_coords.shape[0] == 0 or te_coords.shape[0] == 0:
        return 0, []
    # Sort training sky positions by Dec for exact sweep-line pruning
    order = np.argsort(tr_coords[:, 1], kind="mergesort")
    tr_sorted = tr_coords[order]
    tr_decs = tr_sorted[:, 1]

    n_hits = 0
    examples: list[dict[str, float]] = []
    tol2 = tol_deg * tol_deg
    for row in te_coords:
        ra, dec = float(row[0]), float(row[1])
        i0 = int(np.searchsorted(tr_decs, dec - tol_deg, side="left"))
        i1 = int(np.searchsorted(tr_decs, dec + tol_deg, side="right"))
        if i0 < i1:
            cand = tr_sorted[i0:i1]
            ddec = cand[:, 1] - dec
            dra = np.abs(cand[:, 0] - ra)
            dra = np.minimum(dra, 360.0 - dra)
            cos_dec = np.cos(np.radians(0.5 * (cand[:, 1] + dec)))
            d2 = (dra * cos_dec) ** 2 + ddec * ddec
            min_idx = int(np.argmin(d2))
            if float(d2[min_idx]) <= tol2:
                n_hits += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "test_ra": round(ra, 6),
                            "test_dec": round(dec, 6),
                            "train_ra": round(float(cand[min_idx, 0]), 6),
                            "train_dec": round(float(cand[min_idx, 1]), 6),
                            "sep_deg": round(float(math.sqrt(d2[min_idx])), 7),
                        }
                    )
    return n_hits, examples


def _count_internal_near_sky_coords(pts: np.ndarray, tol_deg: float = 1e-3) -> tuple[int, int]:
    """Return `(n_extra_dup_rows, n_repeated_sources)` for repeated or <= `tol_deg` sky coords in one table."""
    n = int(pts.shape[0])
    if n < 4:
        return 0, 0
    rounded = Counter((round(float(pts[i, 0]), 5), round(float(pts[i, 1]), 5)) for i in range(n))
    exact_extra = sum(cnt - 1 for cnt in rounded.values() if cnt > 1)
    exact_srcs = sum(1 for cnt in rounded.values() if cnt > 1)
    if exact_extra > 0:
        return exact_extra, exact_srcs

    if n > 25000:
        return 0, 0
    order = np.argsort(pts[:, 1], kind="mergesort")
    spts = pts[order]
    ras = spts[:, 0]
    decs = spts[:, 1]
    tol2 = tol_deg * tol_deg
    visited = np.zeros(n, dtype=bool)
    near_extra = 0
    near_srcs = 0
    for i in range(n):
        if visited[i]:
            continue
        ra = float(ras[i])
        dec = float(decs[i])
        cluster_extra = 0
        j = i + 1
        while j < n and (float(decs[j]) - dec) <= tol_deg:
            if not visited[j]:
                ddec = float(decs[j]) - dec
                dra = abs(float(ras[j]) - ra)
                dra = min(dra, 360.0 - dra)
                cos_d = math.cos(math.radians(0.5 * (float(decs[j]) + dec)))
                if (dra * cos_d) ** 2 + ddec * ddec <= tol2:
                    visited[j] = True
                    cluster_extra += 1
            j += 1
        if cluster_extra > 0:
            visited[i] = True
            near_srcs += 1
            near_extra += cluster_extra
    return near_extra, near_srcs


def _is_strictly_chronological_block_split(
    train_table: TableData,
    test_table: TableData,
    *,
    group_col_indices: tuple[int, int] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Return `(True, diag)` if tables have a time/frame column with strictly `max(train) < min(test)`.

    When `group_col_indices` is provided, verifies strict chronological/frame-block separation
    per shared entity (e.g., each trajectory split into frames 0..79 train vs 80..99 test).
    """
    tr_map = {_norm_header(h): (idx, h) for idx, h in enumerate(train_table.headers)}
    te_map = {_norm_header(h): (idx, h) for idx, h in enumerate(test_table.headers)}
    for knorm, (tr_j, tr_hdr) in tr_map.items():
        if knorm not in te_map or not _FRAME_OR_TIME_COL_RE.match(knorm):
            continue
        te_j, _ = te_map[knorm]

        # Per-group chronological block check when shared groups exist
        if group_col_indices is not None:
            tr_gj, te_gj = group_col_indices
            tr_by_g: dict[str, list[float]] = {}
            te_by_g: dict[str, list[float]] = {}
            for r in train_table.rows:
                if tr_gj < len(r) and tr_j < len(r):
                    gid = _canonicalize_entity_id(r[tr_gj])
                    tv = _parse_order_value(r[tr_j])
                    if gid is not None and tv is not None:
                        tr_by_g.setdefault(gid, []).append(tv)
            for r in test_table.rows:
                if te_gj < len(r) and te_j < len(r):
                    gid = _canonicalize_entity_id(r[te_gj])
                    tv = _parse_order_value(r[te_j])
                    if gid is not None and tv is not None:
                        te_by_g.setdefault(gid, []).append(tv)
            shared_g = sorted(set(tr_by_g.keys()) & set(te_by_g.keys()))
            if shared_g:
                all_chrono = True
                for g in shared_g:
                    trs, tes = tr_by_g[g], te_by_g[g]
                    if max(trs) >= min(tes) - 1e-9:
                        all_chrono = False
                        break
                    # Guard against 1-vs-1 consecutive frame pair (e.g. single frame 10 vs 11)
                    if len(trs) == 1 and len(tes) == 1 and (tes[0] - trs[0]) <= 1.0 + 1e-9 and _EXPLICIT_FRAME_COL_RE.match(knorm):
                        all_chrono = False
                        break
                if all_chrono:
                    return True, {"order_col": tr_hdr, "per_group_chronological": True}

        # Global chronological/frame-block check
        tr_ts = [v for r in train_table.rows if tr_j < len(r) and (v := _parse_order_value(r[tr_j])) is not None]
        te_ts = [v for r in test_table.rows if te_j < len(r) and (v := _parse_order_value(r[te_j])) is not None]
        if len(tr_ts) >= 2 and len(te_ts) >= 2:
            tr_max = max(tr_ts)
            te_min = min(te_ts)
            diag = {
                "order_col": tr_hdr,
                "train_max": round(tr_max, 4),
                "test_min": round(te_min, 4),
            }
            if tr_max < te_min - 1e-9:
                return True, diag
            return False, diag
    return False, {}


def _count_consecutive_frames(tr_frames: list[float], te_frames: list[float]) -> tuple[int, list[dict[str, float]]]:
    """O(N log N) count of test frames within <= 1 step of a training frame."""
    if not tr_frames or not te_frames:
        return 0, []
    arr_tr = np.sort(np.asarray(tr_frames, dtype=np.float64))
    n_hits = 0
    examples: list[dict[str, float]] = []
    for f in te_frames:
        idx = int(np.searchsorted(arr_tr, f))
        best_dist = math.inf
        best_tr = 0.0
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < arr_tr.shape[0]:
                d = abs(float(arr_tr[cand_i]) - f)
                if d < best_dist:
                    best_dist = d
                    best_tr = float(arr_tr[cand_i])
        if best_dist <= 1.0 + 1e-9:
            n_hits += 1
            if len(examples) < 5:
                examples.append({"train_frame": best_tr, "test_frame": f, "gap": round(best_dist, 4)})
    return n_hits, examples


def audit_phys_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    group_keys: Sequence[str] | None = None,
    sky_tol_deg: float = 1e-3,
) -> list[Alert]:
    """Audit paired `(train_table, test_table)` for PHY-001 trajectory/source/sky-coord/frame leakage."""
    alerts: list[Alert] = []
    keys = list(group_keys) if group_keys else list(DEFAULT_PHYS_GROUP_KEYS)
    keys_set = {_norm_header(k) for k in keys}
    tr_norm = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}
    file_lbl = test_table.source_file or train_table.source_file
    loc_lbl = f"{train_table.name} vs {test_table.name}"

    found_group_col = False

    # 1. MD trajectory / Astro source group key overlap (`traj_id`, `source_id`, `gaia_id`, ...)
    for gk in keys:
        gkn = _norm_header(gk)
        if gkn not in keys_set or gkn not in tr_norm or gkn not in te_norm:
            continue
        ti, ej = tr_norm[gkn], te_norm[gkn]
        found_group_col = True
        is_chrono, _ = _is_strictly_chronological_block_split(
            train_table, test_table, group_col_indices=(ti, ej)
        )
        if is_chrono:
            return []

        tr_ids = {
            cid
            for r in train_table.rows
            if ti < len(r) and (cid := _canonicalize_entity_id(r[ti])) is not None
        }
        te_list = [
            cid
            for r in test_table.rows
            if ej < len(r) and (cid := _canonicalize_entity_id(r[ej])) is not None
        ]
        if not tr_ids or not te_list:
            continue
        shared = sorted(tr_ids & set(te_list))
        if shared:
            leaked_rows = sum(1 for cid in te_list if cid in tr_ids)
            frac = leaked_rows / max(len(te_list), 1)
            alerts.append(
                Alert(
                    rule_id="PHY-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Trajectory/source entity overlap on `{train_table.headers[ti]}` across train and test",
                    message=(
                        f"{len(shared)} unique `{train_table.headers[ti]}` entity/entities appear in both "
                        f"train and test splits without chronological block separation, leaking "
                        f"{leaked_rows}/{len(te_list)} ({frac * 100:.1f}%) test rows "
                        f"(examples: {', '.join(shared[:4])})."
                    ),
                    file=file_lbl,
                    location=f"{loc_lbl} col `{train_table.headers[ti]}`",
                    evidence={
                        "leakage_type": "physics_group_overlap",
                        "group_key": train_table.headers[ti],
                        "n_shared_groups": len(shared),
                        "n_leaked_test_rows": leaked_rows,
                        "n_test_rows": len(te_list),
                        "leak_fraction": round(frac, 4),
                        "sample_groups": shared[:6],
                    },
                )
            )
            break

    # Global strict chronological guard for sky-coords & single-trajectory frames
    is_global_chrono, _ = _is_strictly_chronological_block_split(train_table, test_table)
    if is_global_chrono:
        return alerts

    # 2. Near-duplicate `(ra, dec)` sky coordinates within <= `sky_tol_deg` (default 1e-3 deg ~= 3.6 arcsec)
    tr_rd = _find_ra_dec_cols(train_table.headers)
    te_rd = _find_ra_dec_cols(test_table.headers)
    if tr_rd is not None and te_rd is not None:
        tr_pts = _extract_ra_dec_array(train_table, tr_rd[0], tr_rd[1])
        te_pts = _extract_ra_dec_array(test_table, te_rd[0], te_rd[1])
        n_near, examples = _count_near_duplicate_sky_coords(tr_pts, te_pts, tol_deg=sky_tol_deg)
        if n_near > 0:
            frac = n_near / max(int(te_pts.shape[0]), 1)
            alerts.append(
                Alert(
                    rule_id="PHY-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Near-duplicate (RA, Dec) sky coordinates across train and test splits",
                    message=(
                        f"{n_near}/{int(te_pts.shape[0])} ({frac * 100:.1f}%) test astronomical sources lie "
                        f"within <= {sky_tol_deg:g} deg (~{sky_tol_deg * 3600:.1f} arcsec) of a training source "
                        f"(`{loc_lbl}`), indicating multi-epoch/catalog source split leakage."
                    ),
                    file=file_lbl,
                    location=f"{loc_lbl} (ra, dec)",
                    evidence={
                        "leakage_type": "near_duplicate_sky_coordinates",
                        "sky_tol_deg": sky_tol_deg,
                        "n_near_duplicates": n_near,
                        "n_test_coords": int(te_pts.shape[0]),
                        "leak_fraction": round(frac, 4),
                        "examples": examples,
                    },
                )
            )

    # 3. Single-trajectory consecutive/interleaved frame indices (ONLY when no disjoint trajectory column exists!)
    if not found_group_col and not alerts:
        for knorm, tr_j in tr_norm.items():
            if knorm not in te_norm or not _EXPLICIT_FRAME_COL_RE.match(knorm):
                continue
            te_j = te_norm[knorm]
            tr_f = [v for r in train_table.rows if tr_j < len(r) and (v := _parse_order_value(r[tr_j])) is not None]
            te_f = [v for r in test_table.rows if te_j < len(r) and (v := _parse_order_value(r[te_j])) is not None]
            if not tr_f or not te_f:
                continue
            n_consec, ex = _count_consecutive_frames(tr_f, te_f)
            if n_consec > 0:
                frac = n_consec / max(len(te_f), 1)
                alerts.append(
                    Alert(
                        rule_id="PHY-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Consecutive/interleaved trajectory frames (`{train_table.headers[tr_j]}`) split across train and test",
                        message=(
                            f"{n_consec}/{len(te_f)} ({frac * 100:.1f}%) test frames in `{loc_lbl}` are "
                            f"adjacent (gap <= 1) to training frames without chronological block separation, "
                            f"causing severe MD temporal autocorrelation leakage."
                        ),
                        file=file_lbl,
                        location=f"{loc_lbl} col `{train_table.headers[tr_j]}`",
                        evidence={
                            "leakage_type": "consecutive_trajectory_frame_leakage",
                            "frame_col": train_table.headers[tr_j],
                            "n_consecutive_frames": n_consec,
                            "n_test_frames": len(te_f),
                            "leak_fraction": round(frac, 4),
                            "examples": ex,
                        },
                    )
                )
                break

    return alerts


def check_phy001_tabular(
    tables: Sequence[TableData],
    *,
    group_keys: Sequence[str] | None = None,
    sky_tol_deg: float = 1e-3,
) -> list[Alert]:
    """PHY-001 Tabular check: paired train/test splits, single-table `split`, and CV `fold` leakage."""
    alerts: list[Alert] = []
    keys = list(group_keys) if group_keys else list(DEFAULT_PHYS_GROUP_KEYS)

    for tr, te in _pair_train_test_tables(tables):
        alerts.extend(audit_phys_split_tables(tr, te, group_keys=keys, sky_tol_deg=sky_tol_deg))

    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 2:
            continue
        sp = _split_single_table(tbl)
        if sp is not None:
            alerts.extend(audit_phys_split_tables(sp[0], sp[1], group_keys=keys, sky_tol_deg=sky_tol_deg))

        # Single-table CV `fold` column check
        fold_j = next((j for j, h in enumerate(tbl.headers) if _FOLD_COL_RE.match(_norm_header(h))), None)
        if fold_j is None:
            continue
        norm_hdr = {_norm_header(h): j for j, h in enumerate(tbl.headers)}

        # Strict chronological block CV guard
        folds_chrono = False
        time_j = next((j for j, h in enumerate(tbl.headers) if _FRAME_OR_TIME_COL_RE.match(_norm_header(h))), None)
        if time_j is not None:
            fold_ranges: dict[str, list[float]] = {}
            for r in tbl.rows:
                if fold_j < len(r) and time_j < len(r) and r[fold_j] is not None:
                    tv = _parse_order_value(r[time_j])
                    if tv is not None:
                        fold_ranges.setdefault(str(r[fold_j]).strip(), []).append(tv)
            if len(fold_ranges) >= 2:
                intervals = sorted((min(vs), max(vs)) for vs in fold_ranges.values() if vs)
                if len(intervals) >= 2 and all(
                    intervals[i][1] < intervals[i + 1][0] - 1e-9 for i in range(len(intervals) - 1)
                ):
                    folds_chrono = True
        if folds_chrono:
            continue

        # 1. Repeated trajectory/source group IDs across folds
        found_group_col = False
        for gk in keys:
            gkn = _norm_header(gk)
            if gkn not in norm_hdr:
                continue
            found_group_col = True
            gj = norm_hdr[gkn]
            entity_folds: dict[str, set[str]] = {}
            for r in tbl.rows:
                if gj < len(r) and fold_j < len(r) and r[fold_j] is not None:
                    cid = _canonicalize_entity_id(r[gj])
                    fv = str(r[fold_j]).strip()
                    if cid is not None and fv:
                        entity_folds.setdefault(cid, set()).add(fv)
            leaked = sorted(e for e, fs in entity_folds.items() if len(fs) >= 2)
            if leaked:
                alerts.append(
                    Alert(
                        rule_id="PHY-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Trajectory/source `{tbl.headers[gj]}` leaks across multiple CV folds",
                        message=(
                            f"{len(leaked)} unique `{tbl.headers[gj]}` entity/entities appear in multiple "
                            f"CV folds of `{tbl.name}` (examples: {', '.join(leaked[:4])})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{tbl.headers[gj]}` x `{tbl.headers[fold_j]}`",
                        evidence={
                            "leakage_type": "physics_cv_fold_overlap",
                            "group_key": tbl.headers[gj],
                            "n_shared_groups": len(leaked),
                            "sample_groups": leaked[:6],
                        },
                    )
                )
                break

        # 2. Near-duplicate `(ra, dec)` across folds
        rd = _find_ra_dec_cols(tbl.headers)
        if rd is not None:
            by_fold: dict[str, list[tuple[float, float]]] = {}
            for r in tbl.rows:
                if fold_j < len(r) and rd[0] < len(r) and rd[1] < len(r) and r[fold_j] is not None:
                    ra = _to_float_scalar(r[rd[0]])
                    dec = _to_float_scalar(r[rd[1]])
                    fv = str(r[fold_j]).strip()
                    if ra is not None and dec is not None and fv and -180.0 <= ra <= 360.0 and -90.0 <= dec <= 90.0:
                        by_fold.setdefault(fv, []).append((ra % 360.0, dec))
            fnames = sorted(by_fold.keys())
            hit_sky = False
            for i in range(len(fnames)):
                if hit_sky:
                    break
                arr_a = np.asarray(by_fold[fnames[i]], dtype=np.float64)
                for j in range(i + 1, len(fnames)):
                    arr_b = np.asarray(by_fold[fnames[j]], dtype=np.float64)
                    n_near, ex = _count_near_duplicate_sky_coords(arr_a, arr_b, tol_deg=sky_tol_deg)
                    if n_near > 0:
                        alerts.append(
                            Alert(
                                rule_id="PHY-001",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Near-duplicate (RA, Dec) sky coordinates split across CV folds",
                                message=(
                                    f"{n_near} astronomical coordinate pair(s) within <= {sky_tol_deg:g} deg "
                                    f"span folds `{fnames[i]}` and `{fnames[j]}` in `{tbl.name}`."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} folds `{fnames[i]}` vs `{fnames[j]}`",
                                evidence={
                                    "leakage_type": "near_duplicate_cv_sky_coordinates",
                                    "sky_tol_deg": sky_tol_deg,
                                    "n_near_duplicates": n_near,
                                    "examples": ex,
                                },
                            )
                        )
                        hit_sky = True
                        break

        # 3. Single-trajectory consecutive frames interleaved across folds
        if not found_group_col:
            frame_j = next((j for j, h in enumerate(tbl.headers) if _EXPLICIT_FRAME_COL_RE.match(_norm_header(h))), None)
            if frame_j is not None:
                f_by_fold: dict[str, list[float]] = {}
                for r in tbl.rows:
                    if fold_j < len(r) and frame_j < len(r) and r[fold_j] is not None:
                        fv_num = _parse_order_value(r[frame_j])
                        f_lbl = str(r[fold_j]).strip()
                        if fv_num is not None and f_lbl:
                            f_by_fold.setdefault(f_lbl, []).append(fv_num)
                fnames = sorted(f_by_fold.keys())
                hit_fr = False
                for i in range(len(fnames)):
                    if hit_fr:
                        break
                    for j in range(i + 1, len(fnames)):
                        n_c, ex = _count_consecutive_frames(f_by_fold[fnames[i]], f_by_fold[fnames[j]])
                        if n_c > 0:
                            alerts.append(
                                Alert(
                                    rule_id="PHY-001",
                                    domain=DOMAIN_NAME,
                                    module=MODULE_NAME,
                                    severity="CRITICAL",
                                    priority="P0",
                                    title=f"Consecutive trajectory frames (`{tbl.headers[frame_j]}`) interleaved across CV folds",
                                    message=(
                                        f"{n_c} consecutive frame pair(s) span folds `{fnames[i]}` and "
                                        f"`{fnames[j]}` in `{tbl.name}` without chronological block separation."
                                    ),
                                    file=tbl.source_file,
                                    location=f"{tbl.name} col `{tbl.headers[frame_j]}` x `{tbl.headers[fold_j]}`",
                                    evidence={
                                        "leakage_type": "consecutive_cv_frame_leakage",
                                        "frame_col": tbl.headers[frame_j],
                                        "n_consecutive_frames": n_c,
                                        "examples": ex,
                                    },
                                )
                            )
                            hit_fr = True
                            break

    return alerts


# --- Repo-Level Table-to-Code Linkage for PHY-001 ---

_NON_PHYS_TABLE_COL_RE = re.compile(
    r"^(?:patient_?id|mrn|usubjid|egfr|creatinine|icd10|gene_?symbol|ensembl_?id|log2fc|padj|smiles|canonical_?smiles)$",
    re.IGNORECASE,
)
_EXPLICIT_PHYS_TABLE_COL_RE = re.compile(
    r"^(?:traj_?id|trajectory_?id|gaia_?id|tic_?id|kic_?id|halo_?id|star_?id|galaxy_?id|"
    r"ra|ra_?deg|dec|dec_?deg|redshift|luminosity|mjd|bjd|hjd|frame_?id|frame_?idx|md_?step|"
    r"timestep|temp_?k|state_?fidelity|gate_?fidelity|transmittance|reflectance|absorptance)$",
    re.IGNORECASE,
)
_AMBIGUOUS_PHYS_GROUP_COLS: frozenset[str] = frozenset({"run_id", "object_id", "source_id", "sim_id", "event_id"})


@dataclass(slots=True)
class RepoPhysTablesContext:
    """Repo-level MD/Astro tabular metadata for table-to-code PHY-001 linkage."""

    has_sky_coords: bool = False
    has_group_col: bool = False
    has_repeated_sky_coords: bool = False
    has_repeated_groups: bool = False
    has_frame_sequence: bool = False
    tables_matched: list[str] = field(default_factory=list)
    group_cols: list[str] = field(default_factory=list)
    evidence_tags: list[str] = field(default_factory=list)

    @property
    def has_verified_repeats(self) -> bool:
        return self.has_repeated_sky_coords or self.has_repeated_groups or self.has_frame_sequence


def _build_repo_phys_tables_ctx(
    tables: Sequence[TableData],
    *,
    group_keys: Sequence[str] | None = None,
    sky_tol_deg: float = 1e-3,
) -> RepoPhysTablesContext:
    ctx = RepoPhysTablesContext()
    if not tables:
        return ctx
    keys_set = {_norm_header(k) for k in (group_keys or DEFAULT_PHYS_GROUP_KEYS)} | {
        _norm_header(k) for k in DEFAULT_PHYS_GROUP_KEYS
    }
    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 2:
            continue
        tbl_lbl = Path(tbl.source_file).name if tbl.source_file else tbl.name
        norm_hdrs = [_norm_header(h) for h in tbl.headers]
        has_non_phys = any(_NON_PHYS_TABLE_COL_RE.match(nh) for nh in norm_hdrs)
        has_expl_phys = any(_EXPLICIT_PHYS_TABLE_COL_RE.match(nh) for nh in norm_hdrs)

        # 1. Sky coordinates `(ra, dec)`
        rd = _find_ra_dec_cols(tbl.headers)
        if rd is not None:
            pts = _extract_ra_dec_array(tbl, rd[0], rd[1])
            if pts.shape[0] >= 2:
                ctx.has_sky_coords = True
                n_dup, _ = _count_internal_near_sky_coords(pts, tol_deg=sky_tol_deg)
                if n_dup > 0:
                    ctx.has_repeated_sky_coords = True
                    ctx.evidence_tags.append(f"repo_table:{tbl_lbl}(repeated_ra_dec={n_dup})")
                    if tbl_lbl not in ctx.tables_matched:
                        ctx.tables_matched.append(tbl_lbl)

        # 2. Repeated group keys (`traj_id`, `source_id`, `gaia_id`, ...)
        for gj, nh in enumerate(norm_hdrs):
            if nh not in keys_set:
                continue
            if has_non_phys and not has_expl_phys and nh in _AMBIGUOUS_PHYS_GROUP_COLS:
                continue
            raw_h = tbl.headers[gj]
            ctx.has_group_col = True
            ids = [cid for r in tbl.rows if gj < len(r) and (cid := _canonicalize_entity_id(r[gj])) is not None]
            if len(ids) >= 4:
                counts = Counter(ids)
                dup_ents = sum(1 for c in counts.values() if c > 1)
                if dup_ents >= 1:
                    ctx.has_repeated_groups = True
                    ctx.group_cols.append(raw_h)
                    ctx.evidence_tags.append(f"repo_table:{tbl_lbl}(repeated_{raw_h}={dup_ents})")
                    if tbl_lbl not in ctx.tables_matched:
                        ctx.tables_matched.append(tbl_lbl)
            break

        # 3. Sequential MD frame table
        if has_expl_phys or not has_non_phys:
            for fj, nh in enumerate(norm_hdrs):
                if _EXPLICIT_FRAME_COL_RE.match(nh):
                    fvals = [v for r in tbl.rows if fj < len(r) and (v := _parse_order_value(r[fj])) is not None]
                    if len(fvals) >= 4:
                        ctx.has_frame_sequence = True
                        ctx.evidence_tags.append(f"repo_table:{tbl_lbl}(frames={len(fvals)})")
                        if tbl_lbl not in ctx.tables_matched:
                            ctx.tables_matched.append(tbl_lbl)
                    break

    return ctx


# --- PHY-001 Python AST Check ---

_PY_TABULAR_READ_CALLS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_excel",
        "read_table",
        "read_parquet",
        "read_tsv",
        "loadtxt",
        "genfromtxt",
        "DictReader",
        "read",
    }
)
_TABULAR_EXT_RE = re.compile(r"\.(?:csv|tsv|xlsx|parquet|fits|ecsv)\b", re.IGNORECASE)

_MD_EXPLICIT_IMPORTS: frozenset[str] = frozenset(
    {"mdanalysis", "mdtraj", "openmm", "hoomd", "lammps"}
)
_MD_MLIP_IMPORTS: frozenset[str] = frozenset({"nequip", "mace", "deepmd", "schnetpack"})
_ASTRO_MULTI_EPOCH_IMPORTS: frozenset[str] = frozenset({"lightkurve"})

_MD_TRAJ_EXT_RE = re.compile(r"\.(?:traj|dcd|xtc|trr|lammpstrj|extxyz)\b", re.IGNORECASE)
_MD_EXPLICIT_TOKENS: frozenset[str] = frozenset(
    {
        "trajectory",
        "traj_id",
        "trajectory_id",
        "md_traj",
        "md_frames",
        "traj_frames",
        "trajectory_frames",
        "atomic_frames",
        "md_snapshots",
        "mdanalysis",
        "mdtraj",
        "lammpstrj",
        "conformations",
        "frame_id",
        "frame_idx",
    }
)
_ASTRO_EXPLICIT_GROUP_TOKENS: frozenset[str] = frozenset(
    {
        "source_id",
        "gaia_id",
        "tic_id",
        "kic_id",
        "halo_id",
        "star_id",
        "galaxy_id",
        "lightcurve",
        "light_curve",
        "lightkurve",
        "skycoord",
        "ra_deg",
        "dec_deg",
        "multi_epoch",
    }
)

_CLEAN_PHYS_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "RepeatedGroupKFold",
        "TimeSeriesSplit",
        "PredefinedSplit",
    }
)
_CLEAN_SPLIT_FN_RE = re.compile(
    r"(?:(?:group|traj|trajectory|source|gaia|halo|star|galaxy|sky|healpix|spatial|temporal|chronolog|time|block|sim|run)_?(?:split|fold|cv|partition)|"
    r"(?:split|fold|partition)_(?:by_)?(?:group|traj|trajectory|source|gaia|halo|star|galaxy|sky|healpix|temporal|chronolog|time|block|sim|run))",
    re.IGNORECASE,
)
_UNIQUE_ENTITY_VAR_RE = re.compile(
    r"(?:unique_?(?:traj|trajs|trajectories|traj_ids|sim|sims|sim_ids|run|runs|run_ids|source|sources|source_ids|"
    r"object|objects|object_ids|gaia|gaia_ids|tic_ids|kic_ids|halo|halos|halo_ids|star|stars|star_ids|"
    r"galaxy|galaxies|galaxy_ids|group|groups|group_ids|ids|systems|replicas)|"
    r"(?:traj_ids|trajectory_ids|sim_ids|source_ids|gaia_ids|tic_ids|kic_ids|halo_ids|star_ids|galaxy_ids|group_ids|unique_ids)$)",
    re.IGNORECASE,
)
_RANDOM_SPLITTERS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "random_split",
    }
)
_CV_EVAL_FUNCS: frozenset[str] = frozenset({"cross_val_score", "cross_validate", "cross_val_predict"})
_PERMUTE_FUNCS: frozenset[str] = frozenset({"permutation", "shuffle", "randperm"})
_SPLIT_TARGET_NAME_RE = re.compile(
    r"(?:^|_)(?:train|tr|test|te|val|valid|holdout)(?:$|_)",
    re.IGNORECASE,
)


def _py_reads_tabular_data(live_nodes: Sequence[ast.AST]) -> bool:
    for node in live_nodes:
        if isinstance(node, ast.Call) and _get_call_name(node) in _PY_TABULAR_READ_CALLS:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 240:
            if _TABULAR_EXT_RE.search(node.value):
                return True
    return False


def _detect_phy001_context(
    live_nodes: Sequence[ast.AST],
    repo_tables_ctx: RepoPhysTablesContext | None = None,
) -> tuple[bool, bool, list[str]]:
    """Return `(has_context, is_explicit_p0, evidence_tags)` for PHY-001 code check."""
    explicit_hits: set[str] = set()
    broad_hits: set[str] = set()
    has_ra = False
    has_dec = False

    imps = _extract_imports(live_nodes)
    for imp in imps:
        if imp in _MD_EXPLICIT_IMPORTS:
            explicit_hits.add(f"import:{imp}")
        elif imp in _MD_MLIP_IMPORTS:
            broad_hits.add(f"import:{imp}")
        elif imp in _ASTRO_MULTI_EPOCH_IMPORTS:
            explicit_hits.add(f"import:{imp}")

    for node in live_nodes:
        if isinstance(node, ast.Name):
            low = node.id.lower()
            if low in _MD_EXPLICIT_TOKENS or low in _ASTRO_EXPLICIT_GROUP_TOKENS:
                explicit_hits.add(f"ident:{low}")
            elif low in ("ra", "ra_deg", "ra_j2000"):
                has_ra = True
            elif low in ("dec", "dec_deg", "dec_j2000"):
                has_dec = True
            elif any(k in low for k in ("traj_id", "source_id", "gaia_id", "tic_id", "kic_id", "halo_id", "lightcurve")):
                explicit_hits.add(f"ident:{low}")
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if low in _MD_EXPLICIT_TOKENS or low in _ASTRO_EXPLICIT_GROUP_TOKENS:
                explicit_hits.add(f"attr:{low}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 240:
            s = node.value
            slow = s.lower()
            if _MD_TRAJ_EXT_RE.search(s):
                explicit_hits.add(f"traj_file:{_MD_TRAJ_EXT_RE.search(s).group(0)}")  # type: ignore[union-attr]
            toks = set(re.findall(r"[a-z0-9_]+", slow))
            if "ra" in toks or "ra_deg" in toks:
                has_ra = True
            if "dec" in toks or "dec_deg" in toks:
                has_dec = True
            for t in toks:
                if t in _MD_EXPLICIT_TOKENS or t in _ASTRO_EXPLICIT_GROUP_TOKENS:
                    explicit_hits.add(f"str:{t}")
        elif isinstance(node, ast.Call):
            cn = _get_call_name(node)
            if cn == "Trajectory":
                explicit_hits.add("call:Trajectory")
            elif cn == "Universe" and ("mdanalysis" in imps or "mda" in _collect_names(node.func)):
                explicit_hits.add("call:MDAnalysis.Universe")
            elif cn == "read" and ("ase" in imps):
                for kw in node.keywords:
                    if kw.arg == "index" and isinstance(kw.value, ast.Constant) and kw.value.value == ":":
                        explicit_hits.add("call:ase.io.read(index=':')")

    if has_ra and has_dec:
        explicit_hits.add("coords:(ra,dec)")

    if repo_tables_ctx is not None and repo_tables_ctx.has_verified_repeats and _py_reads_tabular_data(live_nodes):
        for tag in repo_tables_ctx.evidence_tags[:4]:
            explicit_hits.add(tag)

    if explicit_hits:
        return True, True, sorted(explicit_hits)[:8]
    if broad_hits:
        return True, False, sorted(broad_hits)[:8]
    return False, False, []


def check_phy001_code(
    doc: CodeDocument,
    *,
    repo_tables_ctx: RepoPhysTablesContext | None = None,
) -> list[Alert]:
    """PHY-001 Code AST check: ungrouped random split on MD trajectories or multi-epoch astro sources."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    has_ctx, is_explicit_p0, ctx_ev = _detect_phy001_context(live_nodes, repo_tables_ctx=repo_tables_ctx)
    if not has_ctx:
        return []

    unique_group_vars: set[str] = set()
    has_clean_split = False

    # Pass 1: Detect unique group collections and clean group/chronological splitters
    for node in live_nodes:
        if isinstance(node, ast.Assign):
            targets = _extract_assign_targets(list(node.targets))
            val = node.value
            if isinstance(val, ast.Call) and _get_call_name(val) in ("unique", "set", "drop_duplicates", "keys"):
                toks = {t.lower() for t in _collect_names_and_attrs(val)} | {
                    sub.value.lower()
                    for sub in ast.walk(val)
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                }
                if any(
                    any(k in t for k in ("traj", "sim", "run", "source", "object", "gaia", "tic", "kic", "halo", "star", "galaxy", "group", "replica", "system"))
                    for t in toks
                ) or any(_UNIQUE_ENTITY_VAR_RE.search(t) for t in targets):
                    unique_group_vars.update(targets)
            for t in targets:
                if _UNIQUE_ENTITY_VAR_RE.search(t):
                    unique_group_vars.add(t)

        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            full_name = _get_full_attr_name(node.func)
            if cname in _CLEAN_PHYS_SPLITTERS or _CLEAN_SPLIT_FN_RE.search(cname) or _CLEAN_SPLIT_FN_RE.search(full_name):
                has_clean_split = True
            if cname in _CV_EVAL_FUNCS or cname == "split":
                for kw in node.keywords:
                    if kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        has_clean_split = True
                if cname == "split" and len(node.args) >= 3:
                    a2 = node.args[2]
                    if not (isinstance(a2, ast.Constant) and a2.value is None):
                        has_clean_split = True
            if cname in ("train_test_split", "KFold"):
                for kw in node.keywords:
                    if kw.arg == "shuffle" and _is_constant_false(kw.value):
                        has_clean_split = True
                if cname == "train_test_split" and node.args:
                    arg0 = node.args[0]
                    arg0_names = _collect_names(arg0)
                    if (arg0_names & unique_group_vars) or any(_UNIQUE_ENTITY_VAR_RE.search(n) for n in arg0_names):
                        has_clean_split = True
                    if isinstance(arg0, ast.Call) and _get_call_name(arg0) in ("unique", "set", "list"):
                        a0_toks = {t.lower() for t in _collect_names_and_attrs(arg0)} | {
                            sub.value.lower()
                            for sub in ast.walk(arg0)
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                        }
                        if any(
                            any(k in t for k in ("traj", "sim", "source", "gaia", "tic", "kic", "halo", "star", "galaxy", "group"))
                            for t in a0_toks
                        ):
                            has_clean_split = True
        elif isinstance(node, ast.FunctionDef):
            if _CLEAN_SPLIT_FN_RE.search(node.name):
                has_clean_split = True
        elif isinstance(node, (ast.Name, ast.Attribute)):
            ident = node.id if isinstance(node, ast.Name) else node.attr
            if ident in _CLEAN_PHYS_SPLITTERS:
                has_clean_split = True

    if has_clean_split:
        return []

    # Track `permutation`/`shuffle`/`randperm` variables that are actually sliced into train/test splits
    permuted_vars: dict[str, int] = {}
    perm_split_lines: dict[int, str] = {}

    def _scan_perm_splits(stmts: list[ast.stmt], *, in_loop: bool = False) -> None:
        for st in stmts:
            if isinstance(st, ast.If):
                if _is_constant_false(st.test):
                    _scan_perm_splits(st.orelse, in_loop=in_loop)
                    continue
                if _is_constant_true(st.test):
                    _scan_perm_splits(st.body, in_loop=in_loop)
                    continue
                _scan_perm_splits(st.body, in_loop=in_loop)
                _scan_perm_splits(st.orelse, in_loop=in_loop)
                continue
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_perm_splits(st.body, in_loop=False)
                continue
            if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                _scan_perm_splits(st.body, in_loop=True)
                continue
            if isinstance(st, ast.With):
                _scan_perm_splits(st.body, in_loop=in_loop)
                continue

            lineno = getattr(st, "lineno", 1)
            if not in_loop:
                # 1. `idx = np.random.permutation(len(frames))` or `np.random.shuffle(frames)`
                if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
                    cn = _get_call_name(st.value)
                    if cn in ("permutation", "randperm"):
                        arg_names = _collect_names(st.value)
                        if not (arg_names & unique_group_vars) and not any(_UNIQUE_ENTITY_VAR_RE.search(n) for n in arg_names):
                            for t in _extract_assign_targets(list(st.targets)):
                                permuted_vars[t] = lineno
                elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                    cn = _get_call_name(st.value)
                    if cn == "shuffle" and st.value.args:
                        a0 = st.value.args[0]
                        if isinstance(a0, ast.Name) and a0.id not in unique_group_vars and not _UNIQUE_ENTITY_VAR_RE.search(a0.id):
                            permuted_vars[a0.id] = lineno

                # 2. Check if permuted variable is sliced into a train/test split variable
                if isinstance(st, ast.Assign) and permuted_vars:
                    tgts = _extract_assign_targets(list(st.targets))
                    if any(_SPLIT_TARGET_NAME_RE.search(t) for t in tgts):
                        rhs_names = _collect_names(st.value)
                        hit_pv = [p for p in permuted_vars if p in rhs_names]
                        has_slice_or_split = any(
                            isinstance(sub, ast.Slice)
                            or (isinstance(sub, ast.Call) and _get_call_name(sub) in ("split", "array_split"))
                            for sub in ast.walk(st.value)
                        )
                        if hit_pv and has_slice_or_split:
                            p_line = permuted_vars[hit_pv[0]]
                            perm_split_lines[p_line] = f"permutation/shuffle({hit_pv[0]})+slice"

    _scan_perm_splits(tree.body)

    alerts: list[Alert] = []
    seen_lines: set[int] = set()
    severity = "CRITICAL" if is_explicit_p0 else "HIGH"
    priority = "P0" if is_explicit_p0 else "P1"

    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        lineno = getattr(node, "lineno", 1)
        if lineno in seen_lines:
            continue

        flagged: str | None = None
        if cname in _RANDOM_SPLITTERS:
            recv = _get_full_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
            if any(k in recv for k in ("group", "traj", "source", "time", "block", "sky")):
                continue
            flagged = cname
        elif cname in _CV_EVAL_FUNCS:
            has_groups_kw = any(
                kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )
            cv_kw = next((kw.value for kw in node.keywords if kw.arg == "cv"), None)
            is_int_or_default = cv_kw is None or (isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int))
            if not has_groups_kw and is_int_or_default:
                flagged = f"{cname}(cv={ast.unparse(cv_kw) if cv_kw is not None and hasattr(ast, 'unparse') else 'default'})"

        if flagged:
            seen_lines.add(lineno)
            alerts.append(
                Alert(
                    rule_id="PHY-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=severity,  # type: ignore[arg-type]
                    priority=priority,  # type: ignore[arg-type]
                    title="Ungrouped random split on MD trajectory or astrophysics source dataset",
                    message=(
                        f"Random splitter `{flagged}` at {doc.format_location(lineno)} splits a "
                        f"trajectory/multi-epoch physics dataset ({', '.join(ctx_ev[:4])}) without "
                        "GroupKFold, GroupShuffleSplit, LeaveOneGroupOut, TimeSeriesSplit, "
                        "`shuffle=False`, or splitting unique trajectory/source IDs."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "leakage_type": "ungrouped_random_split",
                        "splitter": flagged,
                        "explicit_entity_verified": is_explicit_p0,
                        "domain_context": ctx_ev,
                    },
                )
            )
            if len(alerts) >= 3:
                break

    for p_line, desc in sorted(perm_split_lines.items()):
        if p_line in seen_lines or len(alerts) >= 3:
            continue
        seen_lines.add(p_line)
        alerts.append(
            Alert(
                rule_id="PHY-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title="Random permutation/shuffle split on MD trajectory or astrophysics source dataset",
                message=(
                    f"Ungrouped `{desc}` at {doc.format_location(p_line)} randomly partitions "
                    f"a trajectory/multi-epoch physics dataset ({', '.join(ctx_ev[:4])}) into "
                    "train/test subsets without trajectory/source grouping or chronological blocking."
                ),
                file=doc.path,
                location=doc.format_location(p_line),
                evidence={
                    "leakage_type": "ungrouped_permutation_split",
                    "splitter": desc,
                    "explicit_entity_verified": is_explicit_p0,
                    "domain_context": ctx_ev,
                },
            )
        )

    return alerts
