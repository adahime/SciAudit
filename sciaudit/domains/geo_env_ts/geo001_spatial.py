"""Modular domain submodule `geo_env_ts.geo001_spatial` (SciAudit v1.0)."""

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
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, DomainCheckContext, ProfileSpec, TableData
from functools import partial
from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
    collect_names as _collect_names,
    collect_names_and_attrs as _collect_names_and_attrs,
    collect_names_attrs_strings as _ast_collect_names_attrs_strings,
    count_delims_outside_quotes as _count_r_delims,
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    parse_r_statements as _ast_parse_r_statements,
    split_single_table as _ast_split_single_table,
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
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
    _FOLD_COL_RE,
    _GEO_GROUP_KEYS,
    _LAT_COL_RE,
    _LON_COL_RE,
    _TEMPORAL_COL_RE,
    _canonicalize_station_id,
    _collect_names,
    _collect_names_attrs_strings,
    _extract_assign_targets,
    _extract_r_call_args,
    _get_call_name,
    _get_full_attr_name,
    _is_strictly_chronological_pair,
    _norm_header,
    _pair_train_test_tables,
    _parse_matlab_statements,
    _parse_r_statements,
    _parse_temporal_value,
    _split_single_table,
    _to_float_scalar,
    _walk_live_nodes,
    ast,
    dataclass,
    field,
    math,
    np,
    re,
)


# =============================================================================
# 3. GEO-001: Spatial Autocorrelation / Unblocked Split Leakage
# =============================================================================

def _find_lat_lon_cols(headers: Sequence[str]) -> tuple[int, int] | None:
    lat_i: int | None = None
    lon_i: int | None = None
    for idx, h in enumerate(headers):
        nh = _norm_header(h)
        if lat_i is None and _LAT_COL_RE.match(nh):
            lat_i = idx
        elif lon_i is None and _LON_COL_RE.match(nh):
            lon_i = idx
    if lat_i is not None and lon_i is not None:
        return lat_i, lon_i
    return None


def _extract_lat_lon_array(table: TableData, lat_i: int, lon_i: int) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for r in table.rows:
        if lat_i < len(r) and lon_i < len(r):
            la = _to_float_scalar(r[lat_i])
            lo = _to_float_scalar(r[lon_i])
            if la is not None and lo is not None and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
                pts.append((la, lo))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _count_near_duplicate_coords(
    tr_coords: np.ndarray,
    te_coords: np.ndarray,
    tol_deg: float = 1e-4,
) -> tuple[int, list[dict[str, float]]]:
    """O(N log N) sweep-line count of test coordinates within `tol_deg` (~11m) of any train coordinate."""
    if tr_coords.shape[0] == 0 or te_coords.shape[0] == 0:
        return 0, []
    # Deduplicate training points slightly for speed while preserving exact coordinates
    order = np.argsort(tr_coords[:, 0], kind="mergesort")
    tr_sorted = tr_coords[order]
    tr_lats = tr_sorted[:, 0]

    n_hits = 0
    examples: list[dict[str, float]] = []
    tol2 = tol_deg * tol_deg
    for row in te_coords:
        la, lo = float(row[0]), float(row[1])
        i0 = int(np.searchsorted(tr_lats, la - tol_deg, side="left"))
        i1 = int(np.searchsorted(tr_lats, la + tol_deg, side="right"))
        if i0 < i1:
            cand = tr_sorted[i0:i1]
            dlat = cand[:, 0] - la
            dlon = cand[:, 1] - lo
            d2 = dlat * dlat + dlon * dlon
            min_idx = int(np.argmin(d2))
            if d2[min_idx] <= tol2:
                n_hits += 1
                if len(examples) < 5:
                    examples.append(
                        {
                            "test_lat": round(la, 6),
                            "test_lon": round(lo, 6),
                            "train_lat": round(float(cand[min_idx, 0]), 6),
                            "train_lon": round(float(cand[min_idx, 1]), 6),
                            "dist_deg": round(float(math.sqrt(d2[min_idx])), 7),
                        }
                    )
    return n_hits, examples


def audit_geo_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    group_keys: Sequence[str] | None = None,
    coord_tol_deg: float = 1e-4,
) -> list[Alert]:
    """Audit paired (train_table, test_table) for GEO-001 spatial/station/coordinate leakage."""
    alerts: list[Alert] = []
    # Clean temporal forecasting guard: if strictly max(train_time) < min(test_time),
    # repeating the same monitoring station across past vs future years is valid temporal forecasting!
    is_strict_chrono, _ = _is_strictly_chronological_pair(train_table, test_table)
    if is_strict_chrono:
        return []

    keys_set = {_norm_header(k) for k in (group_keys or _GEO_GROUP_KEYS)}
    tr_norm = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}
    file_lbl = test_table.source_file or train_table.source_file
    loc_lbl = f"{train_table.name} vs {test_table.name}"

    # 1. Spatial/station group key overlap (`station_id`, `site_id`, `tile_id`, `basin_id`, ...)
    for gk in (group_keys or _GEO_GROUP_KEYS):
        gkn = _norm_header(gk)
        if gkn not in keys_set or gkn not in tr_norm or gkn not in te_norm:
            continue
        ti, ej = tr_norm[gkn], te_norm[gkn]
        tr_ids = {
            cid
            for r in train_table.rows
            if ti < len(r) and (cid := _canonicalize_station_id(r[ti])) is not None
        }
        te_list = [
            cid
            for r in test_table.rows
            if ej < len(r) and (cid := _canonicalize_station_id(r[ej])) is not None
        ]
        if not tr_ids or not te_list:
            continue
        shared = sorted(tr_ids & set(te_list))
        if shared:
            leaked_rows = sum(1 for cid in te_list if cid in tr_ids)
            frac = leaked_rows / max(len(te_list), 1)
            alerts.append(
                Alert(
                    rule_id="GEO-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Spatial/station group overlap on `{train_table.headers[ti]}` across train and test",
                    message=(
                        f"{len(shared)} unique `{train_table.headers[ti]}` location(s) appear in both "
                        f"train and test splits without temporal separation, contaminating "
                        f"{leaked_rows}/{len(te_list)} ({frac * 100:.1f}%) test rows "
                        f"(examples: {', '.join(shared[:4])})."
                    ),
                    file=file_lbl,
                    location=f"{loc_lbl} col `{train_table.headers[ti]}`",
                    evidence={
                        "leakage_type": "spatial_group_overlap",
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

    # 2. Near-duplicate (latitude, longitude) coordinates within <= coord_tol_deg (~11m)
    tr_ll = _find_lat_lon_cols(train_table.headers)
    te_ll = _find_lat_lon_cols(test_table.headers)
    if tr_ll is not None and te_ll is not None:
        tr_pts = _extract_lat_lon_array(train_table, tr_ll[0], tr_ll[1])
        te_pts = _extract_lat_lon_array(test_table, te_ll[0], te_ll[1])
        n_near, examples = _count_near_duplicate_coords(tr_pts, te_pts, tol_deg=coord_tol_deg)
        if n_near > 0:
            frac = n_near / max(int(te_pts.shape[0]), 1)
            alerts.append(
                Alert(
                    rule_id="GEO-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Near-duplicate geographic coordinates across train and test splits",
                    message=(
                        f"{n_near}/{int(te_pts.shape[0])} ({frac * 100:.1f}%) test coordinates lie within "
                        f"<= {coord_tol_deg:g} deg (~{coord_tol_deg * 111320:.1f} m) of a training location "
                        f"(`{loc_lbl}`), causing severe spatial autocorrelation leakage."
                    ),
                    file=file_lbl,
                    location=f"{loc_lbl} (lat, lon)",
                    evidence={
                        "leakage_type": "near_duplicate_coordinates",
                        "coord_tol_deg": coord_tol_deg,
                        "n_near_duplicates": n_near,
                        "n_test_coords": int(te_pts.shape[0]),
                        "leak_fraction": round(frac, 4),
                        "examples": examples,
                    },
                )
            )

    return alerts


def check_geo001_tabular(
    tables: Sequence[TableData],
    *,
    group_keys: Sequence[str] | None = None,
    coord_tol_deg: float = 1e-4,
) -> list[Alert]:
    """GEO-001 Tabular check: paired train/test splits, single-table `split`, and CV `fold` spatial leakage."""
    alerts: list[Alert] = []
    keys = group_keys or _GEO_GROUP_KEYS

    for tr, te in _pair_train_test_tables(tables):
        alerts.extend(audit_geo_split_tables(tr, te, group_keys=keys, coord_tol_deg=coord_tol_deg))

    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 4:
            continue
        sp = _split_single_table(tbl)
        if sp is not None:
            alerts.extend(audit_geo_split_tables(sp[0], sp[1], group_keys=keys, coord_tol_deg=coord_tol_deg))

        # Single-table CV `fold` column check
        fold_j = next((j for j, h in enumerate(tbl.headers) if _FOLD_COL_RE.match(_norm_header(h))), None)
        if fold_j is None:
            continue
        norm_hdr = {_norm_header(h): j for j, h in enumerate(tbl.headers)}

        # Check if folds are strictly ordered chronological time windows (clean TimeSeriesSplit!)
        folds_strictly_chrono = False
        time_j = next((j for j, h in enumerate(tbl.headers) if _TEMPORAL_COL_RE.match(_norm_header(h))), None)
        if time_j is not None:
            fold_ranges: dict[str, list[float]] = {}
            for r in tbl.rows:
                if fold_j < len(r) and time_j < len(r) and r[fold_j] is not None:
                    tv = _parse_temporal_value(r[time_j])
                    if tv is not None:
                        fold_ranges.setdefault(str(r[fold_j]).strip(), []).append(tv)
            if len(fold_ranges) >= 2:
                intervals = sorted((min(vs), max(vs)) for vs in fold_ranges.values() if vs)
                if len(intervals) >= 2 and all(
                    intervals[i][1] < intervals[i + 1][0] - 1e-9 for i in range(len(intervals) - 1)
                ):
                    folds_strictly_chrono = True
        if folds_strictly_chrono:
            continue

        # Check spatial/station group overlap across folds
        for gk in keys:
            gkn = _norm_header(gk)
            if gkn not in norm_hdr:
                continue
            gj = norm_hdr[gkn]
            entity_folds: dict[str, set[str]] = {}
            for r in tbl.rows:
                if gj < len(r) and fold_j < len(r) and r[fold_j] is not None:
                    cid = _canonicalize_station_id(r[gj])
                    fv = str(r[fold_j]).strip()
                    if cid is not None and fv:
                        entity_folds.setdefault(cid, set()).add(fv)
            leaked = sorted(e for e, fs in entity_folds.items() if len(fs) >= 2)
            if leaked:
                alerts.append(
                    Alert(
                        rule_id="GEO-001",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title=f"Spatial/station `{tbl.headers[gj]}` leaks across multiple CV folds",
                        message=(
                            f"{len(leaked)} unique `{tbl.headers[gj]}` location(s) appear in multiple "
                            f"cross-validation folds of `{tbl.name}` (examples: {', '.join(leaked[:4])})."
                        ),
                        file=tbl.source_file,
                        location=f"{tbl.name} col `{tbl.headers[gj]}` x `{tbl.headers[fold_j]}`",
                        evidence={
                            "leakage_type": "spatial_cv_fold_overlap",
                            "group_key": tbl.headers[gj],
                            "n_shared_groups": len(leaked),
                            "sample_groups": leaked[:6],
                        },
                    )
                )
                break

        # Check near-duplicate (lat, lon) across different CV folds
        ll = _find_lat_lon_cols(tbl.headers)
        if ll is not None:
            by_fold: dict[str, list[tuple[float, float]]] = {}
            for r in tbl.rows:
                if fold_j < len(r) and ll[0] < len(r) and ll[1] < len(r) and r[fold_j] is not None:
                    la = _to_float_scalar(r[ll[0]])
                    lo = _to_float_scalar(r[ll[1]])
                    fv = str(r[fold_j]).strip()
                    if la is not None and lo is not None and fv and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
                        by_fold.setdefault(fv, []).append((la, lo))
            fold_names = sorted(by_fold.keys())
            found_fold_near = False
            for i in range(len(fold_names)):
                if found_fold_near:
                    break
                arr_a = np.asarray(by_fold[fold_names[i]], dtype=np.float64)
                for j in range(i + 1, len(fold_names)):
                    arr_b = np.asarray(by_fold[fold_names[j]], dtype=np.float64)
                    n_near, ex = _count_near_duplicate_coords(arr_a, arr_b, tol_deg=coord_tol_deg)
                    if n_near > 0:
                        alerts.append(
                            Alert(
                                rule_id="GEO-001",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title="Near-duplicate geographic coordinates split across CV folds",
                                message=(
                                    f"{n_near} coordinate pair(s) within <= {coord_tol_deg:g} deg span "
                                    f"folds `{fold_names[i]}` and `{fold_names[j]}` in `{tbl.name}`."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} folds `{fold_names[i]}` vs `{fold_names[j]}`",
                                evidence={
                                    "leakage_type": "near_duplicate_cv_coordinates",
                                    "coord_tol_deg": coord_tol_deg,
                                    "n_near_duplicates": n_near,
                                    "examples": ex,
                                },
                            )
                        )
                        found_fold_near = True
                        break

    return alerts


# --- GEO-001 Repo-Level Tabular-to-Code Spatial Context Linkage ---

_CLINICAL_TABLE_COL_RE = re.compile(
    r"^(?:patient_?id|mrn|usubjid|subjid|egfr|creatinine|icd10|survival_?time|"
    r"os_?months|os_?time|pfs_?time|hba1c|troponin|cha2ds2_?vasc|sofa_?score)$",
    re.IGNORECASE,
)
_EXPLICIT_GEO_TABLE_COL_RE = re.compile(
    r"^(?:station_?id|gauge_?id|gage_?id|basin_?id|watershed_?id|catchment_?id|"
    r"huc_?(?:id|2|4|6|8|10|12)|buoy_?id|reach_?id|subbasin_?id|"
    r"latitude|longitude|lat|lon|lng|ndvi|evi|streamflow|runoff|precipitation|precip|"
    r"soil_?moisture|soil_?organic_?carbon|soc|socd|water_?quality|pm25|pm10|aqi|"
    r"evapotranspiration|spei|pdsi|snow_?depth|nse|kge)$",
    re.IGNORECASE,
)
_AMBIGUOUS_SPATIAL_GROUP_COLS: frozenset[str] = frozenset(
    {"site_id", "siteid", "location_id", "sensor_id", "plot_id", "plotid", "grid_id", "gridid", "tile_id", "tileid"}
)


@dataclass(slots=True)
class RepoSpatialTablesContext:
    """Repo-level spatial metadata aggregated from `ctx.tables` for tabular-to-code GEO-001 linkage."""

    has_spatial_coords: bool = False
    has_spatial_group_col: bool = False
    has_repeated_coords: bool = False
    has_repeated_groups: bool = False
    coord_tables: list[str] = field(default_factory=list)
    group_tables: list[str] = field(default_factory=list)
    group_cols: list[str] = field(default_factory=list)
    n_repeated_coord_rows: int = 0
    n_repeated_coord_sites: int = 0
    n_repeated_group_entities: int = 0
    evidence_tags: list[str] = field(default_factory=list)

    @property
    def has_any_spatial_table(self) -> bool:
        return self.has_spatial_coords or self.has_spatial_group_col

    @property
    def has_verified_repeats(self) -> bool:
        return self.has_repeated_coords or self.has_repeated_groups

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_spatial_coords": self.has_spatial_coords,
            "has_spatial_group_col": self.has_spatial_group_col,
            "has_repeated_coords": self.has_repeated_coords,
            "has_repeated_groups": self.has_repeated_groups,
            "coord_tables": self.coord_tables[:6],
            "group_tables": self.group_tables[:6],
            "group_cols": self.group_cols[:6],
            "n_repeated_coord_rows": self.n_repeated_coord_rows,
            "n_repeated_coord_sites": self.n_repeated_coord_sites,
            "n_repeated_group_entities": self.n_repeated_group_entities,
        }


def _find_xy_wgs84_coord_cols(tbl: TableData) -> tuple[int, int] | None:
    """Detect GIS-exported `(X, Y)` WGS84 `(lon, lat)` columns (e.g. `X,Y,SOCD`) with strict zero-FP guards.

    Returns `(lat_col_idx, lon_col_idx)` = `(y_idx, x_idx)` if verified, else None.
    """
    if len(tbl.headers) < 3 or len(tbl.rows) < 20:
        return None
    norm_hdrs = [_norm_header(h) for h in tbl.headers]
    # Skip 3D Cartesian point clouds `(x, y, z)`
    if len(tbl.headers) == 3 and "z" in norm_hdrs:
        return None
    x_idx = next((i for i, nh in enumerate(norm_hdrs) if nh == "x"), None)
    y_idx = next((i for i, nh in enumerate(norm_hdrs) if nh == "y"), None)
    if x_idx is None or y_idx is None:
        return None
    # Skip classic ML `(X, y)` feature/target naming (uppercase X paired with lowercase y)
    if tbl.headers[x_idx].strip().isupper() and tbl.headers[y_idx].strip().islower():
        return None

    xs: list[float] = []
    ys: list[float] = []
    for r in tbl.rows:
        if x_idx < len(r) and y_idx < len(r):
            xv = _to_float_scalar(r[x_idx])
            yv = _to_float_scalar(r[y_idx])
            if xv is not None and yv is not None:
                if not (-180.0 <= xv <= 180.0 and -90.0 <= yv <= 90.0):
                    return None
                xs.append(xv)
                ys.append(yv)
    if len(xs) < 20:
        return None

    arr_x = np.asarray(xs, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.float64)
    # Require realistic geographic spread & magnitudes (rules out normalized [0,1] or z-scored [-4,4] features)
    if float(np.max(np.abs(arr_x))) <= 5.0 or float(np.max(np.abs(arr_y))) <= 5.0:
        return None
    if float(np.ptp(arr_x)) <= 0.05 or float(np.ptp(arr_y)) <= 0.05:
        return None
    # Require floating-point geographic precision (>= 50% non-1-decimal values in both axes)
    frac_x = float(np.mean(np.abs(arr_x - np.round(arr_x, 1)) > 1e-4))
    frac_y = float(np.mean(np.abs(arr_y - np.round(arr_y, 1)) > 1e-4))
    if frac_x < 0.5 or frac_y < 0.5:
        return None
    return y_idx, x_idx


def _count_internal_repeated_coords(pts: np.ndarray, tol_deg: float = 1e-4) -> tuple[int, int]:
    """Return `(n_extra_dup_rows, n_repeated_sites)` for repeated or <= `tol_deg` coordinates within one table."""
    n = int(pts.shape[0])
    if n < 4:
        return 0, 0
    rounded = Counter((round(float(pts[i, 0]), 6), round(float(pts[i, 1]), 6)) for i in range(n))
    exact_extra = sum(cnt - 1 for cnt in rounded.values() if cnt > 1)
    exact_sites = sum(1 for cnt in rounded.values() if cnt > 1)
    if exact_extra > 0:
        return exact_extra, exact_sites

    if n > 25000:
        return 0, 0
    order = np.argsort(pts[:, 0], kind="mergesort")
    spts = pts[order]
    lats = spts[:, 0]
    lons = spts[:, 1]
    tol2 = tol_deg * tol_deg
    visited = np.zeros(n, dtype=bool)
    near_extra = 0
    near_sites = 0
    for i in range(n):
        if visited[i]:
            continue
        la = float(lats[i])
        lo = float(lons[i])
        cluster_extra = 0
        j = i + 1
        while j < n and (float(lats[j]) - la) <= tol_deg:
            if not visited[j]:
                dlat = float(lats[j]) - la
                dlon = float(lons[j]) - lo
                if dlat * dlat + dlon * dlon <= tol2:
                    visited[j] = True
                    cluster_extra += 1
            j += 1
        if cluster_extra > 0:
            visited[i] = True
            near_sites += 1
            near_extra += cluster_extra
    return near_extra, near_sites


def _build_repo_spatial_tables_ctx(
    tables: Sequence[TableData],
    *,
    group_keys: Sequence[str] | None = None,
    coord_tol_deg: float = 1e-4,
) -> RepoSpatialTablesContext:
    """Inspect repo-level tabular files for spatial coordinate / station columns and verified repeats."""
    ctx = RepoSpatialTablesContext()
    if not tables:
        return ctx

    keys_set = {_norm_header(k) for k in (group_keys or _GEO_GROUP_KEYS)} | {_norm_header(k) for k in _GEO_GROUP_KEYS}

    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 2:
            continue
        tbl_label = Path(tbl.source_file).name if tbl.source_file else tbl.name
        norm_hdrs = [_norm_header(h) for h in tbl.headers]
        has_clinical_col = any(_CLINICAL_TABLE_COL_RE.match(nh) for nh in norm_hdrs)
        has_explicit_geo_col = any(_EXPLICIT_GEO_TABLE_COL_RE.match(nh) for nh in norm_hdrs)

        # 1. Geographic coordinate columns (`lat`/`lon` or GIS WGS84 `X`/`Y`)
        ll = _find_lat_lon_cols(tbl.headers)
        if ll is None and not has_clinical_col:
            ll = _find_xy_wgs84_coord_cols(tbl)
        if ll is not None:
            pts = _extract_lat_lon_array(tbl, ll[0], ll[1])
            if pts.shape[0] >= 2:
                ctx.has_spatial_coords = True
                if tbl_label not in ctx.coord_tables:
                    ctx.coord_tables.append(tbl_label)
                n_dup_rows, n_dup_sites = _count_internal_repeated_coords(pts, tol_deg=coord_tol_deg)
                if n_dup_rows > 0:
                    ctx.has_repeated_coords = True
                    ctx.n_repeated_coord_rows += n_dup_rows
                    ctx.n_repeated_coord_sites += n_dup_sites
                    tag = f"repo_table:{tbl_label}(repeated_coords={n_dup_rows})"
                else:
                    tag = f"repo_table:{tbl_label}(coords)"
                if tag not in ctx.evidence_tags:
                    ctx.evidence_tags.append(tag)

        # 2. Spatial station / site / basin / watershed / HUC group columns
        for gj, nh in enumerate(norm_hdrs):
            if nh not in keys_set:
                continue
            if has_clinical_col and not has_explicit_geo_col and nh in _AMBIGUOUS_SPATIAL_GROUP_COLS:
                continue
            raw_hdr = tbl.headers[gj]
            ctx.has_spatial_group_col = True
            if tbl_label not in ctx.group_tables:
                ctx.group_tables.append(tbl_label)
            if raw_hdr not in ctx.group_cols:
                ctx.group_cols.append(raw_hdr)
            ids = [
                cid
                for r in tbl.rows
                if gj < len(r) and (cid := _canonicalize_station_id(r[gj])) is not None
            ]
            added_dup_tag = False
            if len(ids) >= 4:
                counts = Counter(ids)
                if len(counts) >= 2:
                    dup_entities = sum(1 for c in counts.values() if c > 1)
                    if dup_entities >= 1:
                        ctx.has_repeated_groups = True
                        ctx.n_repeated_group_entities += dup_entities
                        tag = f"repo_table:{tbl_label}(repeated_{raw_hdr}={dup_entities})"
                        if tag not in ctx.evidence_tags:
                            ctx.evidence_tags.append(tag)
                        added_dup_tag = True
            if not added_dup_tag:
                tag = f"repo_table:{tbl_label}({raw_hdr})"
                if tag not in ctx.evidence_tags:
                    ctx.evidence_tags.append(tag)
            break

    return ctx


# --- GEO-001 Code Checks (Python AST, R, MATLAB) ---

_PY_TABULAR_READ_CALLS: frozenset[str] = frozenset(
    {
        "read_csv",
        "read_excel",
        "read_table",
        "read_parquet",
        "read_feather",
        "read_tsv",
        "read_fwf",
        "loadtxt",
        "genfromtxt",
        "DictReader",
        "load_workbook",
    }
)
_TABULAR_FILE_EXT_RE = re.compile(r"\.(?:csv|tsv|xlsx|xls|parquet)\b", re.IGNORECASE)
_R_READS_TABULAR_RE = re.compile(
    r"\b(?:read\.csv|read\.csv2|read_csv|read_csv2|read\.table|read\.delim|read_tsv|read_delim|"
    r"fread|read_excel|read_xlsx|read\.xlsx|vroom)\s*\(|\.(?:csv|tsv|xlsx|xls)\b",
    re.IGNORECASE,
)
_M_READS_TABULAR_RE = re.compile(
    r"\b(?:readtable|readmatrix|readcell|readvars|csvread|dlmread|xlsread|importdata|"
    r"detectImportOptions|tabularTextDatastore)\s*\(|\.(?:csv|tsv|xlsx|xls)\b",
    re.IGNORECASE,
)


def _py_reads_tabular_data(live_nodes: Sequence[ast.AST]) -> bool:
    """Return True if Python AST reads tabular data (CSV/TSV/XLSX/Parquet)."""
    for node in live_nodes:
        if isinstance(node, ast.Call) and _get_call_name(node) in _PY_TABULAR_READ_CALLS:
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 240:
            if _TABULAR_FILE_EXT_RE.search(node.value):
                return True
    return False

_SPATIAL_PY_IMPORTS: frozenset[str] = frozenset(
    {
        "rasterio",
        "geopandas",
        "xarray",
        "netcdf4",
        "cartopy",
        "pyproj",
        "shapely",
        "fiona",
        "rioxarray",
        "geemap",
        "satpy",
        "metpy",
        "osgeo",
        "gdal",
        "earthpy",
        "hydroeval",
        "spotpy",
        "neuralhydrology",
        "cdsapi",
        "verde",
        "spacv",
        "pysal",
        "esda",
        "libpysal",
    }
)

_HIGH_SPEC_SPATIAL_TOKENS: frozenset[str] = frozenset(
    {
        "rasterio",
        "geopandas",
        "geodataframe",
        "geotiff",
        "shapefile",
        "geojson",
        "latitude",
        "longitude",
        "station_id",
        "gauge_id",
        "basin_id",
        "watershed_id",
        "catchment_id",
        "tile_id",
        "buoy_id",
        "grid_id",
        "plot_id",
        "ndvi",
        "evi",
        "landsat",
        "sentinel",
        "sentinel2",
        "modis",
        "srtm",
        "lulc",
        "landcover",
        "landslide",
        "soil_moisture",
        "streamflow",
        "watershed",
        "catchment",
        "basin",
        "species_distribution",
        "sdm",
        "raster",
        "dem",
        "era5",
        "chirps",
        "geemap",
        "rioxarray",
        "crs",
        "epsg",
        "wgs84",
    }
)

_MED_SPATIAL_TOKENS: frozenset[str] = frozenset(
    {
        "lat",
        "lon",
        "lng",
        "coords",
        "coordinates",
        "geometry",
        "gdf",
        "station",
        "stations",
        "site_id",
        "location_id",
        "sensor_id",
        "pixel",
        "pixels",
        "patch",
        "patches",
        "tile",
        "tiles",
        "elevation",
        "slope",
        "aspect",
        "precipitation",
        "precip",
        "runoff",
        "pm25",
        "pm10",
        "aqi",
        "wildfire",
        "canopy",
        "biomass",
        "glacier",
        "groundwater",
        "satellite",
        "remote_sensing",
        "spatial",
        "gis",
    }
)

_GEO_GROUP_VAR_RE = re.compile(
    r"(?:station|site|gauge|gage|basin|watershed|catchment|tile|plot|grid|location|sensor|buoy|"
    r"block|region|zone|cluster|county|province|country|huc|reach|subbasin|transect|quadrat|"
    r"tower|well|patch|scene|swath|ecoregion)",
    re.IGNORECASE,
)

_CLEAN_SPATIAL_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "StratifiedGroupKFold",
        "GroupShuffleSplit",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "RepeatedGroupKFold",
        "TimeSeriesSplit",
        "PredefinedSplit",
        "BlockKFold",
        "SpatialKFold",
        "SpatialBlockCV",
        "SpatialBlockSplitter",
        "BufferedLeaveOneOut",
        "HBlock",
        "GridBlock",
        "SKCV",
        "BlockCV",
    }
)

_CLEAN_SPATIAL_FUNC_RE = re.compile(
    r"(?:spatial|block|buffer|buffered|group|station|basin|watershed|catchment|tile|grid_?block|"
    r"checkerboard|geographic|geo_?block|region|zone|cluster|leave_one_station|leave_one_basin|temporal|chronolog)"
    r".*(?:split|fold|cv|partition|holdout)|"
    r"(?:split|fold|partition|holdout).*(?:spatial|block|buffer|group|station|basin|watershed|catchment|tile|grid_?block|checkerboard|region|temporal)",
    re.IGNORECASE,
)

_UNIQUE_GEO_VAR_RE = re.compile(
    r"(?:unique_?(?:stations?|sites?|gauges?|basins?|watersheds?|catchments?|tiles?|plots?|grids?|blocks?|regions?|clusters?|buoys?|locations?|sensors?)|"
    r"(?:station_ids|site_ids|gauge_ids|basin_ids|watershed_ids|catchment_ids|tile_ids|block_ids|unique_locs|unique_groups|stations_list|basins_list)$)",
    re.IGNORECASE,
)

_PY_RANDOM_SPLITTERS: frozenset[str] = frozenset(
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
_PY_CV_EVAL_FUNCS: frozenset[str] = frozenset(
    {"cross_val_score", "cross_validate", "cross_val_predict", "GridSearchCV", "RandomizedSearchCV"}
)
_PY_SUPERVISED_ML_HINTS: frozenset[str] = frozenset(
    {
        "train_test_split",
        "KFold",
        "StratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "cross_val_score",
        "cross_validate",
        "cross_val_predict",
        "GridSearchCV",
        "RandomizedSearchCV",
        "random_split",
        "RandomForestRegressor",
        "RandomForestClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "XGBRegressor",
        "XGBClassifier",
        "LGBMRegressor",
        "LGBMClassifier",
        "CatBoostRegressor",
        "CatBoostClassifier",
        "SVR",
        "SVC",
        "MLPRegressor",
        "MLPClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "LogisticRegression",
        "LinearRegression",
    }
)


def _has_spatial_py_context(live_nodes: Sequence[ast.AST]) -> tuple[bool, list[str], bool]:
    """Return (has_spatial_ctx, evidence_list, has_explicit_station_or_coord)."""
    hits: set[str] = set()
    med_hits: set[str] = set()
    has_explicit_group = False

    for node in live_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                if top in _SPATIAL_PY_IMPORTS:
                    hits.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            if top in _SPATIAL_PY_IMPORTS:
                hits.add(f"import:{top}")
        elif isinstance(node, (ast.Name, ast.Attribute)):
            raw = node.id if isinstance(node, ast.Name) else node.attr
            low = raw.lower()
            if low in _HIGH_SPEC_SPATIAL_TOKENS:
                hits.add(f"ident:{low}")
            elif low in _MED_SPATIAL_TOKENS:
                med_hits.add(low)
            if _GEO_GROUP_VAR_RE.search(low) or low in ("lat", "lon", "latitude", "longitude", "geometry", "coords"):
                has_explicit_group = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 200:
            vlow = node.value.lower()
            if re.search(r"\.(?:nc4?|grib2?|shp|geojson|gpkg|he5|tif{1,2})\b", vlow):
                hits.add("geo_file_ext")
            for tok in re.split(r"[^a-z0-9_]+", vlow):
                if not tok:
                    continue
                if tok in _HIGH_SPEC_SPATIAL_TOKENS:
                    hits.add(f"str:{tok}")
                elif tok in _MED_SPATIAL_TOKENS:
                    med_hits.add(tok)
                if tok in (
                    "station_id", "site_id", "gauge_id", "basin_id", "watershed_id",
                    "catchment_id", "tile_id", "plot_id", "grid_id", "buoy_id",
                    "latitude", "longitude", "lat", "lon", "geometry",
                ):
                    has_explicit_group = True

    if hits:
        return True, sorted(hits)[:8], has_explicit_group
    if len(med_hits) >= 2:
        return True, sorted(f"kw:{k}" for k in med_hits)[:8], has_explicit_group
    return False, [], has_explicit_group


def check_geo001_python(
    doc: CodeDocument,
    *,
    repo_spatial_tables_ctx: RepoSpatialTablesContext | None = None,
) -> list[Alert]:
    """GEO-001 Python AST check: unblocked random split on spatial/station/RS supervised ML."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    has_ctx, ctx_evidence, has_explicit_group = _has_spatial_py_context(live_nodes)
    reads_tabular = _py_reads_tabular_data(live_nodes)
    linked_spatial_table = bool(
        repo_spatial_tables_ctx is not None
        and repo_spatial_tables_ctx.has_any_spatial_table
        and reads_tabular
    )
    if linked_spatial_table and repo_spatial_tables_ctx is not None:
        has_ctx = True
        has_explicit_group = True
        for tag in repo_spatial_tables_ctx.evidence_tags[:4]:
            if tag not in ctx_evidence:
                ctx_evidence.append(tag)
    if not has_ctx:
        return []

    # Pure GIS / plotting / exploratory scripts without supervised ML or splitting -> 0 FP!
    has_ml_or_split = False
    for node in live_nodes:
        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            if cname in _PY_RANDOM_SPLITTERS or cname in _PY_CV_EVAL_FUNCS or cname in _PY_SUPERVISED_ML_HINTS:
                has_ml_or_split = True
                break
    if not has_ml_or_split:
        return []

    unique_geo_vars: set[str] = set()
    has_clean_spatial_split = False
    stratify_geo_calls: list[tuple[int, str]] = []

    for node in live_nodes:
        # Track variables representing unique stations / basins / tiles / spatial blocks
        if isinstance(node, ast.Assign):
            targets = _extract_assign_targets(list(node.targets))
            val = node.value
            if isinstance(val, ast.Call) and _get_call_name(val) in ("unique", "set", "drop_duplicates", "keys"):
                toks = {t.lower() for t in _collect_names_attrs_strings(val)}
                if any(_GEO_GROUP_VAR_RE.search(t) for t in toks) or any(_UNIQUE_GEO_VAR_RE.search(t) for t in targets):
                    unique_geo_vars.update(targets)
            for t in targets:
                if _UNIQUE_GEO_VAR_RE.search(t):
                    unique_geo_vars.add(t)

        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            full_name = _get_full_attr_name(node.func)
            # Only treat LIVE calls to spatial/group splitters as clean (unused imports & GridSearchCV do NOT suppress!)
            if cname not in _PY_CV_EVAL_FUNCS and (
                cname in _CLEAN_SPATIAL_SPLITTERS
                or _CLEAN_SPATIAL_FUNC_RE.search(cname)
                or _CLEAN_SPATIAL_FUNC_RE.search(full_name)
            ):
                has_clean_spatial_split = True

            # Explicit `groups=` passed to .split() or cross_val_* / GridSearchCV.fit
            if cname in _PY_CV_EVAL_FUNCS or cname in ("split", "fit"):
                for kw in node.keywords:
                    if kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        has_clean_spatial_split = True
                if cname == "split" and len(node.args) >= 3:
                    a2 = node.args[2]
                    if not (isinstance(a2, ast.Constant) and a2.value is None):
                        has_clean_spatial_split = True

            if cname == "train_test_split":
                # Check stratify=station_id/basin_id/tile_id anti-pattern (P0 CRITICAL!)
                for kw in node.keywords:
                    if kw.arg == "stratify" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        stoks = {t.lower() for t in _collect_names_attrs_strings(kw.value)}
                        if any(_GEO_GROUP_VAR_RE.search(t) for t in stoks):
                            stratify_geo_calls.append((getattr(node, "lineno", 1), "train_test_split(stratify=group)"))
                    if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        has_clean_spatial_split = True

                # Check splitting unique stations/basins/tiles/blocks directly
                if node.args:
                    a0 = node.args[0]
                    a0_names = _collect_names(a0)
                    if (a0_names & unique_geo_vars) or any(_UNIQUE_GEO_VAR_RE.search(n) for n in a0_names):
                        has_clean_spatial_split = True
                    if isinstance(a0, ast.Call) and _get_call_name(a0) in ("unique", "set", "list"):
                        a0_toks = {t.lower() for t in _collect_names_attrs_strings(a0)}
                        if any(_GEO_GROUP_VAR_RE.search(t) for t in a0_toks):
                            has_clean_spatial_split = True

        elif isinstance(node, ast.FunctionDef) and _CLEAN_SPATIAL_FUNC_RE.search(node.name):
            has_clean_spatial_split = True

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    # Always flag stratify=station_id/basin_id/tile_id (P0 CRITICAL — forces every location into both train & test!)
    for lineno, sp_label in stratify_geo_calls:
        seen_lines.add(lineno)
        alerts.append(
            Alert(
                rule_id="GEO-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="Stratifying train_test_split by spatial/station group forces location leakage",
                message=(
                    f"`{sp_label}` at {doc.format_location(lineno)} stratifies by a spatial/station/tile "
                    "identifier, guaranteeing every station or spatial block appears in both train and test."
                ),
                file=doc.path,
                location=doc.format_location(lineno),
                evidence={
                    "language": "python",
                    "leakage_type": "stratify_on_spatial_group",
                    "stratify_on_group": True,
                    "splitter": sp_label,
                    "domain_context": ctx_evidence,
                },
            )
        )

    if has_clean_spatial_split:
        return alerts

    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        lineno = getattr(node, "lineno", 1)
        if lineno in seen_lines:
            continue

        flagged: str | None = None
        if cname in _PY_RANDOM_SPLITTERS:
            recv = _get_full_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
            if any(k in recv for k in ("spatial", "block", "group", "station", "basin", "tile", "time", "temporal")):
                continue
            # Ensure `train_test_split` wasn't called with shuffle=False
            if cname == "train_test_split" and any(
                kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False
                for kw in node.keywords
            ):
                continue
            flagged = cname
        elif cname in _PY_CV_EVAL_FUNCS:
            has_groups_kw = any(
                kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )
            cv_kw = next((kw.value for kw in node.keywords if kw.arg == "cv"), None)
            is_int_or_default = cv_kw is None or (isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int))
            if not has_groups_kw and is_int_or_default:
                cv_txt = ast.unparse(cv_kw) if (cv_kw is not None and hasattr(ast, "unparse")) else "default"
                flagged = f"{cname}(cv={cv_txt})"

        if flagged:
            seen_lines.add(lineno)
            verified_repeats = bool(
                linked_spatial_table
                and repo_spatial_tables_ctx is not None
                and repo_spatial_tables_ctx.has_verified_repeats
            )
            sev = "CRITICAL" if verified_repeats else "HIGH"
            prio = "P0" if verified_repeats else "P1"
            title = (
                "Random unblocked split on spatial dataset with verified repeated coordinates/stations"
                if verified_repeats
                else "Random unblocked split on spatial/remote-sensing/station dataset"
            )
            ev: dict[str, Any] = {
                "language": "python",
                "leakage_type": "spatial_random_split",
                "splitter": flagged,
                "explicit_spatial_group": has_explicit_group,
                "domain_context": ctx_evidence,
            }
            if linked_spatial_table and repo_spatial_tables_ctx is not None:
                ev["repo_spatial_tables"] = repo_spatial_tables_ctx.to_dict()
            alerts.append(
                Alert(
                    rule_id="GEO-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=sev,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    title=title,
                    message=(
                        f"Random splitter `{flagged}` at {doc.format_location(lineno)} splits spatially "
                        f"autocorrelated geospatial/station data ({', '.join(ctx_evidence[:4])}) without "
                        "spatial block CV, GroupKFold, GroupShuffleSplit, or LeaveOneGroupOut."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence=ev,
                )
            )
            if len(alerts) >= 3:
                break

    return alerts


_R_SPATIAL_CTX_RE = re.compile(
    r"\b(?:sf|terra|raster|sp|stars|spdep|gstat|blockCV|spatialsample|CAST|sperrorest|mlr3spatiotempcv|"
    r"hydroGOF|hydroTSM|EGRET|dataRetrieval|exactextractr|rgdal|rgeos|elevatr|geosphere|spTimer|"
    r"spacetime|rasterVis|maptools|hydromad|lfstat|climdex\.pcic|ClimProjDiags|s2dv|"
    r"st_read|st_as_sf|rast|brick|stack|extract|readOGR|geotiff|shapefile|geojson|"
    r"latitude|longitude|ndvi|evi|landsat|sentinel|modis|landslide|soil_moisture|streamflow|runoff|"
    r"station_id|StationID|site_id|SiteID|basin_id|BasinID|watershed_id|WatershedID|"
    r"catchment_id|CatchmentID|tile_id|plot_id|grid_id|gauge_id|gage_id|GageID|"
    r"HUC12|HUC8|HUC10|HUC6|HUC4|HUC2|HUC_12|HUC_8|catchment|watershed|ConcAve|"
    r"soil_organic_carbon|SOC|SOCD|water_quality|pm25|pm10|aqi)\b|"
    r"\.(?:shp|geojson|gpkg|nc4?|tif{1,2}|grib2?)\b",
    re.IGNORECASE,
)
_R_CLEAN_SPATIAL_SPLIT_RE = re.compile(
    r"\b(?:blockCV|spatialsample|cv_spatial|cv_cluster|cv_buffer|spatialBlock|envBlock|buffering|"
    r"spatial_block_cv|spatial_clustering_cv|spatial_buffer_vfold_cv|spatial_leave_location_out_cv|"
    r"CreateSpacetimeFolds|knndm|nndm|groupKFold|group_initial_split|group_vfold_cv|"
    r"spcv_block|spcv_coords|spcv_buffer|spcv_env|partition_kmeans|partition_tiles|partition_disc|"
    r"createTimeSlices|rolling_origin|initial_time_split)\b",
    re.IGNORECASE,
)
_R_SUPERVISED_ML_RE = re.compile(
    r"\b(?:caret::train|train\s*\(|randomForest|ranger|xgboost|xgb\.train|xgb\.cv|lgb\.train|glmnet|cv\.glmnet|"
    r"gbm|svm|ksvm|rpart|nnet|keras|fit\s*\(|predict\s*\(|workflow|parsnip|mlr3|Learner|"
    r"createDataPartition|createFolds|createMultiFolds|initial_split|vfold_cv|sample\.split|rsmp)\b",
    re.IGNORECASE,
)
_R_RANDOM_SPLIT_RE = re.compile(
    r"\b(createDataPartition|createFolds|createMultiFolds|initial_split|vfold_cv|sample\.split)\s*\(|"
    r"\brsmp\s*\(\s*['\"](?:cv|repeated_cv|holdout)['\"]",
    re.IGNORECASE,
)
_R_SAMPLE_SPLIT_RE = re.compile(
    r"\b(?:train_?idx|tr_?idx|idx|train_?rows?|train_?set|in_?train|split_?idx)\s*(?:<-|=)\s*(?:sample|sample\.int)\s*\(",
    re.IGNORECASE,
)
_R_UNIQUE_GEO_SPLIT_RE = re.compile(
    r"(?:unique\s*\([^)]*(?:station|site|basin|watershed|catchment|tile|grid|block|plot|gauge|gage|region|cluster)|"
    r"(?:station|site|basin|watershed|catchment|tile|grid|block|gauge|gage)s?_?(?:ids?|list|uniq)\b\s*(?:<-|=)\s*unique\s*\()",
    re.IGNORECASE,
)
_R_XGB_CV_CALL_RE = re.compile(r"\b(?:xgboost::)?(xgb\.cv)\s*\(", re.IGNORECASE)
_R_CV_GLMNET_CALL_RE = re.compile(r"\b(?:glmnet::)?(cv\.glmnet)\s*\(", re.IGNORECASE)
_R_TRAINCONTROL_CALL_RE = re.compile(r"\b(?:caret::)?(trainControl)\s*\(", re.IGNORECASE)


def _detect_r_unblocked_cv_call(stmt_text: str) -> str | None:
    """Detect ungrouped R `xgb.cv(nfold=...)`, `cv.glmnet()`, or `trainControl(method='cv'|'repeatedcv')`."""
    # 1. xgboost::xgb.cv(..., nfold=...) with NO non-NULL `folds=`
    for _, args_str in _extract_r_call_args(stmt_text, _R_XGB_CV_CALL_RE):
        has_folds = bool(re.search(r"\bfolds\s*=\s*(?!NULL\b)\S", args_str, re.IGNORECASE))
        has_nfold = bool(re.search(r"\bnfold\s*=", args_str, re.IGNORECASE))
        if not has_folds and has_nfold:
            return "xgb.cv(nfold=...)"

    # 2. glmnet::cv.glmnet(...) with NO non-NULL `foldid=`
    for _, args_str in _extract_r_call_args(stmt_text, _R_CV_GLMNET_CALL_RE):
        has_foldid = bool(re.search(r"\bfoldid\s*=\s*(?!NULL\b)\S", args_str, re.IGNORECASE))
        if not has_foldid:
            return "cv.glmnet()"

    # 3. caret::trainControl(method='cv'|'repeatedcv') with NO non-NULL `index=` / `indexOut=`
    for _, args_str in _extract_r_call_args(stmt_text, _R_TRAINCONTROL_CALL_RE):
        m_meth = re.search(r"\bmethod\s*=\s*['\"](cv|repeatedcv)['\"]", args_str, re.IGNORECASE)
        if not m_meth:
            continue
        has_index = bool(re.search(r"\b(?:index|indexOut)\s*=\s*(?!NULL\b)\S", args_str, re.IGNORECASE))
        if not has_index:
            return f"trainControl(method='{m_meth.group(1).lower()}')"

    return None


def check_geo001_r(
    doc: CodeDocument,
    *,
    repo_spatial_tables_ctx: RepoSpatialTablesContext | None = None,
) -> list[Alert]:
    """GEO-001 R (`.R`/`.Rmd`) check: random split or ungrouped CV on spatial/hydrology/RS datasets."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)
    has_ctx = bool(_R_SPATIAL_CTX_RE.search(full_live))
    reads_tabular = bool(_R_READS_TABULAR_RE.search(full_live))
    linked_spatial_table = bool(
        repo_spatial_tables_ctx is not None
        and repo_spatial_tables_ctx.has_any_spatial_table
        and reads_tabular
    )
    if linked_spatial_table:
        has_ctx = True
    if not has_ctx or not _R_SUPERVISED_ML_RE.search(full_live):
        return []
    if _R_CLEAN_SPATIAL_SPLIT_RE.search(full_live):
        return []
    has_unique_geo_split = bool(_R_UNIQUE_GEO_SPLIT_RE.search(full_live))

    alerts: list[Alert] = []
    for st in stmts:
        splitter: str | None = None
        cv_splitter = _detect_r_unblocked_cv_call(st.text)
        if cv_splitter is not None:
            splitter = cv_splitter
        elif not has_unique_geo_split:
            m = _R_RANDOM_SPLIT_RE.search(st.text)
            if m:
                splitter = next((g for g in m.groups() if g), "rsmp('cv')")
            elif _R_SAMPLE_SPLIT_RE.search(st.text):
                splitter = "sample() random spatial split"
        if splitter:
            verified_repeats = bool(
                linked_spatial_table
                and repo_spatial_tables_ctx is not None
                and repo_spatial_tables_ctx.has_verified_repeats
            )
            sev = "CRITICAL" if verified_repeats else "HIGH"
            prio = "P0" if verified_repeats else "P1"
            title = (
                "Random unblocked split/CV on R spatial dataset with verified repeated coordinates/stations"
                if verified_repeats
                else "Random unblocked split on R spatial/remote-sensing dataset"
            )
            ev: dict[str, Any] = {"language": "r", "leakage_type": "spatial_random_split", "splitter": splitter}
            if linked_spatial_table and repo_spatial_tables_ctx is not None:
                ev["repo_spatial_tables"] = repo_spatial_tables_ctx.to_dict()
            alerts.append(
                Alert(
                    rule_id="GEO-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=sev,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    title=title,
                    message=(
                        f"R splitter `{splitter}` at {doc.format_location(st.lineno)} splits spatially "
                        "autocorrelated data without blockCV, spatialsample, CAST, groupKFold, or grouped folds/foldid/index."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence=ev,
                )
            )
            break
    return alerts


_M_SPATIAL_CTX_RE = re.compile(
    r"\b(?:geotiffread|readgeoraster|shaperead|ncread|ncinfo|geoscatter|geoshow|worldmap|mapping|"
    r"m_map|m_proj|m_coast|latitude|longitude|ndvi|evi|landsat|sentinel|modis|landslide|soil_moisture|streamflow|"
    r"station_id|StationID|basin_id|watershed_id|catchment_id|tile_id|gauge_id|gage_id|grid_id|plot_id|"
    r"HUC12|HUC8|soil_organic_carbon|water_quality|precip|precipitation|runoff|pm25|pm10|aqi|dem|srtm|raster)\b|"
    r"\.(?:nc4?|tif{1,2}|shp|grib2?)\b",
    re.IGNORECASE,
)
_M_SUPERVISED_ML_RE = re.compile(
    r"\b(?:cvpartition|dividerand|fitrensemble|fitcensemble|fitrsvm|fitcsvm|fitrgp|fitrtree|fitctree|"
    r"fitrnet|fitcnet|fitlm|fitglm|TreeBagger|trainNetwork|trainnet|train\s*\(|crossval|kfoldLoss)\b",
    re.IGNORECASE,
)
_M_CLEAN_SPATIAL_SPLIT_RE = re.compile(
    r"\b(?:spatial_?block|block_?cv|block_?id|station_?holdout|basin_?holdout|leave_?one_?station|"
    r"leave_?one_?basin|divideblock|divideind)\b|"
    r"\bunique\s*\([^)]*(?:station|site|basin|watershed|catchment|tile|grid|block|gauge|gage)|"
    r"\bismember\s*\([^)]*(?:station|site|basin|watershed|catchment|tile|grid|block|gauge|gage)",
    re.IGNORECASE,
)
_M_RANDOM_SPLIT_RE = re.compile(
    r"\b(cvpartition)\s*\(.*?['\"](?:HoldOut|KFold)['\"]|\b(dividerand)\s*\(|"
    r"\b(?:idx|perm|p|rand_?idx|train_?idx)\s*=\s*(randperm)\s*\(",
    re.IGNORECASE,
)


def check_geo001_matlab(
    doc: CodeDocument,
    *,
    repo_spatial_tables_ctx: RepoSpatialTablesContext | None = None,
) -> list[Alert]:
    """GEO-001 MATLAB (`.m`) check: random cvpartition/dividerand/randperm on spatial/RS/station ML."""
    if doc.language != "matlab":
        return []
    stmts = _parse_matlab_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)
    has_ctx = bool(_M_SPATIAL_CTX_RE.search(full_live))
    reads_tabular = bool(_M_READS_TABULAR_RE.search(full_live))
    linked_spatial_table = bool(
        repo_spatial_tables_ctx is not None
        and repo_spatial_tables_ctx.has_any_spatial_table
        and reads_tabular
    )
    if linked_spatial_table:
        has_ctx = True
    if not has_ctx or not _M_SUPERVISED_ML_RE.search(full_live):
        return []
    if _M_CLEAN_SPATIAL_SPLIT_RE.search(full_live):
        return []

    alerts: list[Alert] = []
    for st in stmts:
        m = _M_RANDOM_SPLIT_RE.search(st.text)
        if m:
            splitter = next((g for g in m.groups() if g), "cvpartition")
            verified_repeats = bool(
                linked_spatial_table
                and repo_spatial_tables_ctx is not None
                and repo_spatial_tables_ctx.has_verified_repeats
            )
            sev = "CRITICAL" if verified_repeats else "HIGH"
            prio = "P0" if verified_repeats else "P1"
            title = (
                "Random unblocked split on MATLAB spatial dataset with verified repeated coordinates/stations"
                if verified_repeats
                else "Random unblocked split on MATLAB spatial/remote-sensing dataset"
            )
            ev: dict[str, Any] = {"language": "matlab", "leakage_type": "spatial_random_split", "splitter": splitter}
            if linked_spatial_table and repo_spatial_tables_ctx is not None:
                ev["repo_spatial_tables"] = repo_spatial_tables_ctx.to_dict()
            alerts.append(
                Alert(
                    rule_id="GEO-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity=sev,  # type: ignore[arg-type]
                    priority=prio,  # type: ignore[arg-type]
                    title=title,
                    message=(
                        f"MATLAB splitter `{splitter}` at {doc.format_location(st.lineno)} splits spatially "
                        "autocorrelated geospatial/station data without spatial block or station-grouped holdout."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence=ev,
                )
            )
            break
    return alerts


def check_geo001_code(
    doc: CodeDocument,
    *,
    repo_spatial_tables_ctx: RepoSpatialTablesContext | None = None,
) -> list[Alert]:
    if doc.language == "python":
        return check_geo001_python(doc, repo_spatial_tables_ctx=repo_spatial_tables_ctx)
    if doc.language == "r":
        return check_geo001_r(doc, repo_spatial_tables_ctx=repo_spatial_tables_ctx)
    if doc.language == "matlab":
        return check_geo001_matlab(doc, repo_spatial_tables_ctx=repo_spatial_tables_ctx)
    return []
