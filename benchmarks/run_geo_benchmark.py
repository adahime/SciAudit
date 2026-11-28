"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `geo_env_ts`.

Generates 400 realistic Geosciences, Climate, Remote Sensing, Hydrology, Ecology &
Time-Series ML audit cases (100 per rule `GEO-001`..`GEO-004`: 50 tricky realistic
clean negative controls + 50 mild/moderate/severe Python/R/MATLAB/tabular faults)
with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/geo_benchmark_results.json
  - benchmarks/geo_benchmark_summary.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sciaudit.core.statcheck import audit_table_stats  # noqa: E402
from sciaudit.domains.geo_env_ts import (  # noqa: E402
    audit_geo_split_tables,
    check_geo001_code,
    check_geo001_tabular,
    check_geo002_code,
    check_geo002_tabular,
    check_geo003_code,
    check_geo004_code,
    check_geo004_tabular,
)
from sciaudit.profiles.loader import load_profile_by_name  # noqa: E402
from sciaudit.types import CodeDocument, ProfileSpec, TableData  # noqa: E402

SEED = 2026


def _make_env_matrix(rng: np.random.Generator, n: int, d: int = 7) -> np.ndarray:
    cols = [rng.normal(loc=float(10.0 + 3.0 * j), scale=2.5 + 0.3 * j, size=n) for j in range(d)]
    return np.column_stack(cols)


# =============================================================================
# RULE 1: GEO-001 (Spatial Autocorrelation / Unblocked Split Leakage)
# =============================================================================
def run_geo001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        g_alerts = [a for a in alerts if a.rule_id == "GEO-001"]
        records.append(
            {
                "module": "GEO-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(g_alerts) > 0,
                "n_alerts": len(g_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in g_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 10 Disjoint station/basin/watershed/tile/gauge tabular splits (well-separated coords)
    gcols = ["station_id", "basin_id", "watershed_id", "tile_id", "gauge_id"]
    for i in range(10):
        gcol = gcols[i % len(gcols)]
        tr_rows: list[list[Any]] = []
        te_rows: list[list[Any]] = []
        for s in range(1, 7):
            lat0 = 30.0 + s * 0.5 + i * 0.05
            lon0 = -110.0 + s * 0.5
            for _ in range(8):
                tr_rows.append([f"TR_{i}_{s}", lat0 + float(rng.uniform(-0.02, 0.02)), lon0 + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.1, 0.8)), float(rng.uniform(5, 80))])
        for s in range(10, 14):
            lat0 = 40.0 + s * 0.5 + i * 0.05
            lon0 = -95.0 + s * 0.5
            for _ in range(8):
                te_rows.append([f"TE_{i}_{s}", lat0 + float(rng.uniform(-0.02, 0.02)), lon0 + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.1, 0.8)), float(rng.uniform(5, 80))])
        hdrs = [gcol, "latitude", "longitude", "ndvi", "streamflow"]
        t0 = time.perf_counter()
        alerts = audit_geo_split_tables(TableData("train_geo", hdrs, tr_rows), TableData("test_geo", hdrs, te_rows))
        _rec(f"GEO001_clean_tab_{i:02d}", False, "clean", f"disjoint_{gcol}_split", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean strictly chronological multi-station temporal forecast splits (same stations, strictly disjoint future dates!)
    for i in range(6):
        tr_rows, te_rows = [], []
        for s in range(1, 5):
            la, lo = 35.0 + s * 0.4, -105.0 + s * 0.3
            for yr in range(2012, 2018):
                tr_rows.append([f"USGS_{s:03d}", f"{yr}-06-15", la, lo, float(rng.uniform(10, 100))])
            for yr in range(2019, 2023):
                te_rows.append([f"USGS_{s:03d}", f"{yr}-06-15", la, lo, float(rng.uniform(10, 100))])
        hdrs = ["station_id", "date", "latitude", "longitude", "streamflow"]
        t0 = time.perf_counter()
        alerts = audit_geo_split_tables(TableData("train_ts", hdrs, tr_rows), TableData("test_ts", hdrs, te_rows))
        _rec(f"GEO001_clean_chrono_{i:02d}", False, "clean", "chronological_multistation_forecast", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean single-table `split` and CV `fold` spatial block tables
    for i in range(6):
        if i < 3:
            rows = []
            for b in range(1, 9):
                sp = "train" if b <= 6 else "test"
                for k in range(5):
                    rows.append([f"TILE_{b}", sp, 25.0 + b * 0.8 + k * 0.01, 100.0 + b * 0.8, float(rng.uniform(0, 0.9))])
            tbl = TableData("rs_blocks", ["tile_id", "split", "lat", "lon", "ndvi"], rows)
        else:
            rows = []
            for fold in range(5):
                for st in range(2):
                    la = 32.0 + fold * 2.0 + st * 0.3
                    lo = -115.0 + fold * 2.0
                    for _ in range(4):
                        rows.append([f"ST_F{fold}_{st}", fold, la, lo, float(rng.uniform(5, 50))])
            tbl = TableData("spatial_cv", ["station_id", "fold", "latitude", "longitude", "pm25"], rows)
        t0 = time.perf_counter()
        alerts = check_geo001_tabular([tbl])
        _rec(f"GEO001_clean_singletbl_{i:02d}", False, "clean", "clean_single_table_spatial_block", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Clean Python spatial/GIS scripts
    clean_g1_py = [
        ("pure_gis_rasterio_ndvi", "import rasterio\nimport numpy as np\nwith rasterio.open('sentinel2.tif') as src:\n    red, nir = src.read(4), src.read(8)\nndvi = (nir - red) / (nir + red + 1e-6)\n"),
        ("pure_gis_geopandas_plot", "import geopandas as gpd\ngdf = gpd.read_file('watersheds.shp')\ngdf.plot(column='runoff', legend=True)\n"),
        ("pure_climate_xarray_cartopy", "import xarray as xr\nimport cartopy.crs as ccrs\nds = xr.open_dataset('era5_t2m.nc')\nanom = ds['t2m'] - ds['t2m'].mean('time')\nanom.isel(time=0).plot()\n"),
        ("py_group_kfold_station", "import geopandas as gpd\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=gdf['station_id']):\n    pass\n"),
        ("py_strat_group_kfold_basin", "import rasterio\nfrom sklearn.model_selection import StratifiedGroupKFold\ncv = StratifiedGroupKFold(n_splits=5)\nfor tr, te in cv.split(X, y_lulc, groups=df['tile_id']):\n    pass\n"),
        ("py_group_shuffle_split", "import geopandas as gpd\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=1, test_size=0.2)\ntr, te = next(gss.split(X, y, groups=df['basin_id']))\n"),
        ("py_leave_one_basin_out", "import xarray as xr\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(X, y, groups=df['watershed_id']):\n    pass\n"),
        ("py_unique_stations_tts", "import geopandas as gpd\nfrom sklearn.model_selection import train_test_split\nunique_stations = gdf['station_id'].unique()\ntr_s, te_s = train_test_split(unique_stations, test_size=0.2, random_state=42)\n"),
        ("py_inline_unique_tiles_tts", "import rasterio\nfrom sklearn.model_selection import train_test_split\ntr_t, te_t = train_test_split(df['tile_id'].unique(), test_size=0.2)\n"),
        ("py_cv_with_groups_kw", "import geopandas as gpd\nfrom sklearn.model_selection import cross_val_score, GroupKFold\nscores = cross_val_score(rf, X, y, cv=GroupKFold(5), groups=gdf['basin_id'])\n"),
        ("py_shuffle_false_temporal", "import xarray as xr\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(X_streamflow, y, test_size=0.2, shuffle=False)\n"),
        ("py_dead_code_spatial_split", "import rasterio\nfrom sklearn.model_selection import train_test_split\nif False:\n    X_tr, X_te = train_test_split(pixels, test_size=0.2)\n"),
    ]
    for i, (st, src) in enumerate(clean_g1_py):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"clean_g1_{i:02d}.py", "python", src))
        _rec(f"GEO001_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean R spatial scripts
    clean_g1_r = [
        ("r_pure_terra_plot", "library(terra)\nr <- rast('landsat_ndvi.tif')\nplot(r)\n"),
        ("r_pure_sf_map", "library(sf)\ng <- st_read('basins.geojson')\nplot(g['runoff'])\n"),
        ("r_blockcv_spatial", "library(sf)\nlibrary(blockCV)\nlibrary(ranger)\nsb <- cv_spatial(x = pts_sf, k = 5, size = 50000)\nfit <- ranger(landslide ~ ., data = df)\n"),
        ("r_spatialsample_block", "library(sf)\nlibrary(spatialsample)\nlibrary(caret)\nfolds <- spatial_block_cv(pts_sf, v = 5)\n"),
        ("r_cast_spacetime", "library(CAST)\nlibrary(caret)\nindices <- CreateSpacetimeFolds(df, spacevar = 'station_id', k = 5)\nfit <- train(X, y, trControl = trainControl(index = indices$index))\n"),
        ("r_caret_groupkfold", "library(sf)\nlibrary(caret)\nfolds <- groupKFold(df$basin_id, k = 5)\nfit <- train(X, y, method = 'rf', trControl = trainControl(index = folds))\n"),
        ("r_unique_station_sample", "library(sf)\nlibrary(randomForest)\nstations <- unique(df$station_id)\ntrain_st <- sample(stations, floor(0.8 * length(stations)))\ntrain_df <- subset(df, station_id %in% train_st)\n"),
        ("r_dead_code_spatial", "library(sf)\nlibrary(caret)\nif (FALSE) {\n  idx <- createDataPartition(df$landslide, p = 0.8, list = FALSE)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_g1_r):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"clean_g1_{i:02d}.R", "r", src))
        _rec(f"GEO001_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean MATLAB spatial scripts
    clean_g1_m = [
        ("m_pure_geotiff_plot", "A = readgeoraster('sentinel_ndvi.tif');\nimagesc(A); colorbar;\n"),
        ("m_pure_nc_map", "t2m = ncread('era5.nc', 't2m');\nworldmap('World'); geoshow(lat, lon, t2m(:,:,1));\n"),
        ("m_station_holdout_unique", "stations = unique(tbl.station_id);\ntr_st = stations(1:40);\nis_tr = ismember(tbl.station_id, tr_st);\nmdl = fitrensemble(tbl(is_tr, :), 'streamflow');\n"),
        ("m_spatial_block_cv", "spatial_block = tbl.block_id;\nmdl = fitrsvm(X_train, y_train);\n"),
        ("m_basin_holdout", "basin_holdout = ismember(tbl.basin_id, test_basins);\nmdl = fitrensemble(X(~basin_holdout,:), y(~basin_holdout));\n"),
        ("m_divideblock_clean", "net = feedforwardnet(20);\nnet.divideFcn = 'divideblock';\n[net, tr] = train(net, X_ndvi', y');\n"),
        ("m_dead_code_cvpartition", "A = geotiffread('dem.tif');\nif false\n  cv = cvpartition(size(X,1), 'HoldOut', 0.2);\nend\n"),
        ("m_block_comment_cvpartition", "%{\ncv = cvpartition(size(X,1), 'KFold', 5);\nmdl = fitrensemble(X, y);\n%}\nndvi = ncread('modis.nc', 'ndvi');\nimagesc(ndvi);\n"),
    ]
    for i, (st, src) in enumerate(clean_g1_m):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"clean_g1_{i:02d}.m", "matlab", src))
        _rec(f"GEO001_clean_m_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 10 Paired train/test overlapping station/site/tile/basin/gauge IDs
    ov_specs = [("mild", 1)] * 3 + [("moderate", 3)] * 4 + [("severe", 6)] * 3
    for i, (inten, k_ov) in enumerate(ov_specs):
        gcol = gcols[i % len(gcols)]
        tr_rows = [[f"LOC_{s}", 30.0 + s * 0.5, -100.0 + s * 0.5, float(rng.uniform(0, 1))] for s in range(1, 10) for _ in range(5)]
        te_rows = [
            [f"LOC_{s}" if s <= k_ov else f"LOC_EXT_{s}", 45.0 + s * 0.5, -80.0 + s * 0.5, float(rng.uniform(0, 1))]
            for s in range(1, 10)
            for _ in range(3)
        ]
        hdrs = [gcol, "latitude", "longitude", "ndvi"]
        t0 = time.perf_counter()
        alerts = audit_geo_split_tables(TableData("train_loc", hdrs, tr_rows), TableData("test_loc", hdrs, te_rows))
        _rec(f"GEO001_fault_group_{i:02d}", True, inten, f"overlap_{gcol}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Paired train/test near-duplicate (latitude, longitude) <= 1e-4 deg (~0..10m)
    coord_specs = [("mild", 1, 8e-5), ("mild", 2, 5e-5), ("mild", 2, 9e-5), ("moderate", 4, 4e-5), ("moderate", 6, 2e-5), ("moderate", 8, 5e-5), ("severe", 12, 1e-6), ("severe", 18, 0.0)]
    for i, (inten, k_near, eps) in enumerate(coord_specs):
        tr_lat = rng.uniform(25.0, 48.0, size=60)
        tr_lon = rng.uniform(-120.0, -75.0, size=60)
        te_lat = rng.uniform(50.0, 60.0, size=25)
        te_lon = rng.uniform(-70.0, -60.0, size=25)
        te_lat[:k_near] = tr_lat[:k_near] + eps * 0.5
        te_lon[:k_near] = tr_lon[:k_near] - eps * 0.5
        hdrs = ["latitude", "longitude", "ndvi", "soil_moisture"]
        t_tr = TableData("train_pts", hdrs, [[float(tr_lat[r]), float(tr_lon[r]), float(rng.uniform(0, 0.9)), float(rng.uniform(0.1, 0.5))] for r in range(60)])
        t_te = TableData("test_pts", hdrs, [[float(te_lat[r]), float(te_lon[r]), float(rng.uniform(0, 0.9)), float(rng.uniform(0.1, 0.5))] for r in range(25)])
        t0 = time.perf_counter()
        alerts = audit_geo_split_tables(t_tr, t_te)
        _rec(f"GEO001_fault_coord_{i:02d}", True, inten, "near_duplicate_lat_lon", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Single-table split / CV fold spatial leakage
    for i, inten in enumerate(["mild", "mild", "moderate", "moderate", "severe", "severe"]):
        if i % 2 == 0:
            rows = [[f"SITE_{s}", "train", float(rng.uniform(0, 1))] for s in range(1, 8) for _ in range(4)]
            rows += [[f"SITE_{s}" if s <= (i // 2 + 1) else f"SITE_NEW_{s}", "test", float(rng.uniform(0, 1))] for s in range(1, 6) for _ in range(3)]
            tbl = TableData("geo_split", ["site_id", "split", "ndvi"], rows)
        else:
            rows = [[f"BASIN_{b}", 0, 35.0 + b * 0.2, -100.0 + b * 0.2] for b in range(1, 6)]
            rows += [[f"BASIN_1", 2, 35.20001, -99.80001]]
            rows += [[f"BASIN_F{f}_{b}", f, 40.0 + f * 2.0 + b * 0.3, -90.0 + f * 2.0] for f in range(1, 5) for b in range(2)]
            tbl = TableData("geo_cv", ["basin_id", "fold", "lat", "lon"], rows)
        t0 = time.perf_counter()
        alerts = check_geo001_tabular([tbl])
        _rec(f"GEO001_fault_singletbl_{i:02d}", True, inten, "single_table_spatial_leak", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Python AST unblocked random splits on spatial/RS/station datasets
    fault_g1_py = [
        ("mild", "unused_gkf_import", "import geopandas as gpd\nfrom sklearn.model_selection import GroupKFold, train_test_split\ngdf = gpd.read_file('landslides.shp')\nX_tr, X_te, y_tr, y_te = train_test_split(X, gdf['label'], test_size=0.2)\n"),
        ("mild", "cross_val_score_no_groups", "import rasterio\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(rf, X_ndvi, y_lulc, cv=5)\n"),
        ("mild", "gridsearch_cv_spatial", "import geopandas as gpd\nfrom sklearn.model_selection import GridSearchCV\ngs = GridSearchCV(rf, {'max_depth': [5, 10]}, cv=5)\ngs.fit(X_coords, y_soil_moisture)\n"),
        ("mild", "shuffle_split_rs", "import rasterio\nfrom sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(X_pixels):\n    pass\n"),
        ("moderate", "rasterio_pixel_tts", "import rasterio\nfrom sklearn.model_selection import train_test_split\nwith rasterio.open('sentinel2_tile.tif') as src:\n    bands = src.read()\nX_tr, X_te, y_tr, y_te = train_test_split(X_bands, y_class, test_size=0.2, random_state=42)\n"),
        ("moderate", "geopandas_kfold", "import geopandas as gpd\nfrom sklearn.model_selection import KFold\ngdf = gpd.read_file('pm25_stations.geojson')\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(X, y):\n    pass\n"),
        ("moderate", "stratified_kfold_sdm", "import pandas as pd\nfrom sklearn.model_selection import StratifiedKFold\ndf = pd.read_csv('species_occurrence.csv')\nlat, lon = df['latitude'], df['longitude']\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X, df['presence']):\n    pass\n"),
        ("moderate", "repeated_kfold_hydro", "import hydroeval as he\nfrom sklearn.model_selection import RepeatedKFold\nrkf = RepeatedKFold(n_splits=10, n_repeats=3)\nfor tr, te in rkf.split(X_basin, y_streamflow):\n    pass\n"),
        ("severe", "stratify_by_station_id", "import geopandas as gpd\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=df['station_id'], test_size=0.2)\n"),
        ("severe", "stratify_by_tile_id", "import rasterio\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(patches, stratify=meta['tile_id'], test_size=0.25)\n"),
        ("severe", "torch_random_split_rs", "import rasterio\nfrom torch.utils.data import random_split\ntrain_ds, test_ds = random_split(sentinel_patch_dataset, [8000, 2000])\n"),
        ("severe", "xarray_netcdf_random_tts", "import xarray as xr\nfrom sklearn.model_selection import train_test_split\nds = xr.open_dataset('cmip6_precip.nc')\nX_tr, X_te, y_tr, y_te = train_test_split(X_grid, y_runoff, test_size=0.2)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g1_py):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"fault_g1_{i:02d}.py", "python", src))
        _rec(f"GEO001_fault_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 R unblocked random splits
    fault_g1_r = [
        ("mild", "r_caret_create_folds_sf", "library(sf)\nlibrary(caret)\npts <- st_read('soil.gpkg')\nfolds <- createFolds(pts$soil_moisture, k = 5)\n"),
        ("mild", "r_rsample_vfold_terra", "library(terra)\nlibrary(rsample)\nr <- rast('ndvi.tif')\nfolds <- vfold_cv(df, v = 5)\n"),
        ("mild", "r_mlr3_cv_raster", "library(raster)\nlibrary(mlr3)\nresamp <- rsmp('cv', folds = 5)\n"),
        ("moderate", "r_create_data_partition_sf", "library(sf)\nlibrary(caret)\ng <- st_read('landslides.shp')\nidx <- createDataPartition(g$landslide, p = 0.8, list = FALSE)\nfit <- train(X[idx, ], g$landslide[idx], method = 'rf')\n"),
        ("moderate", "r_initial_split_geo", "library(sf)\nlibrary(rsample)\nsp <- initial_split(station_df, prop = 0.8)\ntrain_df <- training(sp)\n"),
        ("moderate", "r_sample_split_catools", "library(terra)\nlibrary(caTools)\nsplit <- sample.split(df$lulc, SplitRatio = 0.75)\n"),
        ("severe", "r_sample_nrow_pixels", "library(terra)\nlibrary(ranger)\nr <- rast('landsat.tif')\ntrain_idx <- sample(1:nrow(pixel_df), floor(0.8 * nrow(pixel_df)))\nmod <- ranger(class ~ ., data = pixel_df[train_idx, ])\n"),
        ("severe", "r_create_multi_folds_station", "library(sf)\nlibrary(caret)\nstation_id <- df$station_id\nfolds <- createMultiFolds(df$pm25, k = 10, times = 3)\nfit <- train(X, df$pm25, method = 'xgbTree')\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g1_r):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"fault_g1_{i:02d}.R", "r", src))
        _rec(f"GEO001_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 MATLAB unblocked random splits
    fault_g1_m = [
        ("mild", "m_cvpartition_holdout_rs", "A = readgeoraster('sentinel_ndvi.tif');\ncv = cvpartition(size(X, 1), 'HoldOut', 0.2);\nmdl = fitcensemble(X(cv.training,:), y(cv.training));\n"),
        ("mild", "m_cvpartition_kfold_hydro", "tbl = readtable('basins.csv');\nlat = tbl.latitude; lon = tbl.longitude;\ncv = cvpartition(height(tbl), 'KFold', 5);\nmdl = fitrensemble(X, tbl.streamflow, 'CVPartition', cv);\n"),
        ("moderate", "m_dividerand_soil", "sm = ncread('smap.nc', 'soil_moisture');\n[trainInd, valInd, testInd] = dividerand(size(X, 2), 0.7, 0.15, 0.15);\nmdl = fitrnet(X(:, trainInd)', y(trainInd));\n"),
        ("moderate", "m_randperm_landslide", "S = shaperead('landslides.shp');\nidx = randperm(size(X, 1));\nmdl = fitcsvm(X(idx(1:800), :), y(idx(1:800)));\n"),
        ("severe", "m_cvpartition_station_leak", "station_id = tbl.station_id;\ncv = cvpartition(tbl.pm25, 'HoldOut', 0.3);\nmdl = fitrgp(X(cv.training,:), tbl.pm25(cv.training));\n"),
        ("severe", "m_randperm_geotiff_rf", "dem = geotiffread('srtm_dem.tif');\ntrain_idx = randperm(length(y));\nrf = TreeBagger(100, X(train_idx(1:500),:), y(train_idx(1:500)));\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g1_m):
        t0 = time.perf_counter()
        alerts = check_geo001_code(CodeDocument(f"fault_g1_{i:02d}.m", "matlab", src))
        _rec(f"GEO001_fault_m_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 2: GEO-002 (P0 CRITICAL — Temporal Look-Ahead & Pre-Split Decomposition)
# =============================================================================
def run_geo002_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        g_alerts = [a for a in alerts if a.rule_id == "GEO-002"]
        records.append(
            {
                "module": "GEO-002",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(g_alerts) > 0,
                "n_alerts": len(g_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in g_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 10 Pure descriptive/plotting signal decomposition scripts (NO ML/split -> 0 FP!)
    desc_clean = [
        ("python", "from vmdpy import VMD\nimport matplotlib.pyplot as plt\nu, _, _ = VMD(streamflow, 2000, 0, 5, 0, 1, 1e-7)\nplt.plot(u.T)\n"),
        ("python", "from PyEMD import EMD\nimport matplotlib.pyplot as plt\nimfs = EMD().emd(precip_series)\nplt.plot(imfs[0])\n"),
        ("python", "from statsmodels.tsa.seasonal import STL\nres = STL(t2m_monthly, period=12).fit()\nres.plot()\n"),
        ("python", "from scipy.signal import savgol_filter\nsmooth_ndvi = savgol_filter(ndvi_ts, 11, 3)\nplt.plot(smooth_ndvi)\n"),
        ("python", "import pywt\ncoeffs = pywt.wavedec(runoff_ts, 'db4', level=4)\nplt.plot(coeffs[0])\n"),
        ("python", "df['ma'] = df['pm25'].rolling(7, center=True).mean()\ndf['ma'].plot()\n"),
        ("r", "decomp <- stl(precip_ts, s.window = 'periodic')\nplot(decomp)\n"),
        ("r", "d <- decompose(temp_ts)\nplot(d)\n"),
        ("matlab", "[imf, res] = vmd(streamflow, 'NumIMFs', 5);\nplot(imf);\n"),
        ("matlab", "imf = emd(precip_series);\nplot(imf);\n"),
    ]
    for i, (lang, src) in enumerate(desc_clean):
        ext = {"python": "py", "r": "R", "matlab": "m"}[lang]
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"clean_g2_desc_{i:02d}.{ext}", lang, src))
        _rec(f"GEO002_clean_desc_{i:02d}", False, "clean", f"descriptive_plot_{lang}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 12 Clean Python temporal ML pipelines
    clean_g2_py = [
        ("py_shuffle_false", "from sklearn.model_selection import train_test_split\ndf['lag_1'] = df['streamflow'].shift(1)\nX_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)\n"),
        ("py_timeseries_split_pipeline", "from sklearn.model_selection import TimeSeriesSplit, cross_val_score\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import MinMaxScaler\npipe = make_pipeline(MinMaxScaler(), Ridge())\nscores = cross_val_score(pipe, X_ts, y_flow, cv=TimeSeriesSplit(5))\n"),
        ("py_chrono_slice_train_scaler", "from sklearn.preprocessing import StandardScaler\nsplit = int(0.8 * len(df))\ntrain_df = df.iloc[:split]\ntest_df = df.iloc[split:]\nsc = StandardScaler()\nX_train = sc.fit_transform(train_df[cols])\nX_test = sc.transform(test_df[cols])\n"),
        ("py_post_split_vmd_train", "from vmdpy import VMD\nsplit = int(0.8 * len(series))\ny_train = series[:split]\ny_test = series[split:]\nu_train, _, _ = VMD(y_train, 2000, 0, 5, 0, 1, 1e-7)\n"),
        ("py_causal_rolling_vmd", "from vmdpy import VMD\nsplit = int(0.8 * len(series))\ntrain = series[:split]\nfor t in range(split, len(series)):\n    u_t, _, _ = VMD(series[:t], 2000, 0, 5, 0, 1, 1e-7)\n    pred = model.predict(u_t[:, -10:])\n"),
        ("py_causal_rolling_mean", "df['ma7'] = df['pm25'].rolling(7).mean()\ndf['ma14'] = df['pm25'].rolling(14, center=False).mean()\nX_tr, X_te = train_test_split(df[['ma7', 'ma14']], test_size=0.2, shuffle=False)\n"),
        ("py_causal_ffill", "df['pm25'] = df['pm25'].ffill()\ndf['temp'] = df['temp'].fillna(method='ffill')\nX_tr, X_te = train_test_split(df, test_size=0.2, shuffle=False)\n"),
        ("py_post_split_filtfilt_train", "from scipy.signal import filtfilt\nsplit = int(0.8 * len(y))\ny_train = y[:split]\ny_test = y[split:]\ny_train_f = filtfilt(b, a, y_train)\n"),
        ("py_target_shift_neg_clean", "df['lag_1'] = df['streamflow'].shift(1)\ndf['lag_2'] = df['streamflow'].shift(2)\ndf['target'] = df['streamflow'].shift(-1)\nX_tr, X_te, y_tr, y_te = train_test_split(df[['lag_1', 'lag_2']], df['target'], shuffle=False)\n"),
        ("py_target_y_24h_shift_clean", "y_24h = df['pm25'].shift(-24)\nX_tr, X_te, y_tr, y_te = train_test_split(df[['pm25', 'wind_speed']], y_24h, shuffle=False)\n"),
        ("py_tscv_inside_loop_scaler", "from sklearn.model_selection import TimeSeriesSplit\nfrom sklearn.preprocessing import MinMaxScaler\ntscv = TimeSeriesSplit(n_splits=5)\nfor tr_idx, te_idx in tscv.split(X):\n    sc = MinMaxScaler()\n    X_tr = sc.fit_transform(X[tr_idx])\n    X_te = sc.transform(X[te_idx])\n"),
        ("py_group_kfold_basin_clean", "from sklearn.model_selection import GroupKFold\n# Spatial generalization across basins (not temporal shuffle)\ndf['lag_1'] = df['runoff'].shift(1)\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=df['basin_id']):\n    pass\n"),
    ]
    for i, (st, src) in enumerate(clean_g2_py):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"clean_g2_{i:02d}.py", "python", src))
        _rec(f"GEO002_clean_py_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean R temporal ML scripts
    clean_g2_r = [
        ("r_initial_time_split", "library(rsample)\nlibrary(forecast)\nsp <- initial_time_split(ts_df, prop = 0.8)\ntrain_df <- training(sp)\ntest_df <- testing(sp)\n"),
        ("r_rolling_origin", "library(rsample)\nfolds <- rolling_origin(streamflow_df, initial = 365, assess = 30)\n"),
        ("r_caret_timeslice", "library(caret)\nctrl <- trainControl(method = 'timeslice', initialWindow = 100, horizon = 12, fixedWindow = TRUE)\nfit <- caret::train(X, y, method = 'rf', preProcess = c('center', 'scale'), trControl = ctrl)\n"),
        ("r_causal_locf", "library(zoo)\ndf$pm25 <- na.locf(df$pm25)\ntrain_df <- df[1:800, ]\ntest_df <- df[801:1000, ]\n"),
        ("r_causal_rollmean_right", "library(zoo)\ndf$ma7 <- rollmean(df$runoff, 7, align = 'right', fill = NA)\ntrain_df <- df[1:800, ]\n"),
        ("r_post_split_stl_train", "library(forecast)\ntrain_ts <- window(flow_ts, end = c(2019, 12))\ntest_ts <- window(flow_ts, start = c(2020, 1))\ndec_tr <- stl(train_ts, s.window = 'periodic')\n"),
        ("r_target_lead_clean", "library(dplyr)\ndf$target <- dplyr::lead(df$streamflow, 1)\ntrain_df <- df[1:800, ]\n"),
        ("r_causal_rolling_vmd", "library(VMDecomp)\ntrain_y <- y[1:800]\nfor (t in 801:1000) {\n  res <- vmd(y[1:t], K = 5)\n}\n"),
    ]
    for i, (st, src) in enumerate(clean_g2_r):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"clean_g2_{i:02d}.R", "r", src))
        _rec(f"GEO002_clean_r_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean MATLAB temporal ML scripts
    clean_g2_m = [
        ("m_chrono_lstm_mathworks", "numTimeStepsTrain = floor(0.8 * numel(data));\ndataTrain = data(1:numTimeStepsTrain);\ndataTest = data(numTimeStepsTrain+1:end);\nmu = mean(dataTrain); sig = std(dataTrain);\ndataTrainStd = (dataTrain - mu) / sig;\ndataTestStd = (dataTest - mu) / sig;\nnet = trainNetwork(XTrain, YTrain, layers, options);\n"),
        ("m_mapminmax_apply_clean", "XTrain = X(1:800, :); XTest = X(801:end, :);\n[XTrainNorm, ps] = mapminmax(XTrain');\nXTestNorm = mapminmax('apply', XTest', ps);\n"),
        ("m_causal_fillmissing_prev", "data = fillmissing(streamflow, 'previous');\ndataTrain = data(1:800);\ndataTest = data(801:end);\n"),
        ("m_post_split_vmd_train", "dataTrain = streamflow(1:800);\ndataTest = streamflow(801:end);\n[imf_tr, res_tr] = vmd(dataTrain, 'NumIMFs', 5);\n"),
        ("m_causal_rolling_vmd_loop", "dataTrain = streamflow(1:800);\nfor t = 801:1000\n  [imf_t, ~] = vmd(streamflow(1:t), 'NumIMFs', 5);\nend\n"),
        ("m_divideblock_narx", "net = narxnet(1:2, 1:2, 10);\nnet.divideFcn = 'divideblock';\nnet = train(net, Xs, Ts);\n"),
        ("m_post_split_normalize_train", "XTrain = X(1:700, :);\nXTest = X(701:end, :);\n[XTrainN, C, S] = normalize(XTrain);\nXTestN = (XTest - C) ./ S;\n"),
        ("m_dead_code_presplit_vmd", "if false\n  imf = vmd(streamflow, 'NumIMFs', 5);\nend\ndataTrain = streamflow(1:800);\ndataTest = streamflow(801:end);\n"),
    ]
    for i, (st, src) in enumerate(clean_g2_m):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"clean_g2_{i:02d}.m", "matlab", src))
        _rec(f"GEO002_clean_m_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Dead code / comments (Python + R + MATLAB)
    dead_g2 = [
        ("python", "# u, _, _ = VMD(series, 2000, 0, 5, 0, 1, 1e-7)\nX_tr, X_te = train_test_split(X, test_size=0.2, shuffle=False)\n"),
        ("python", "if False:\n    imfs = EMD().emd(streamflow)\n    X_tr, X_te = train_test_split(imfs.T, test_size=0.2)\n"),
        ("r", "# dec <- stl(flow_ts, s.window='periodic')\nsp <- initial_time_split(df, prop = 0.8)\n"),
        ("r", "if (FALSE) {\n  df$f <- dplyr::lead(df$precip, 1)\n}\n"),
        ("matlab", "% imf = vmd(streamflow, 'NumIMFs', 5);\ndataTrain = streamflow(1:800);\n"),
        ("matlab", "%{\ncv = cvpartition(length(streamflow), 'HoldOut', 0.2);\n%}\ndataTrain = streamflow(1:800);\n"),
    ]
    for i, (lang, src) in enumerate(dead_g2):
        ext = {"python": "py", "r": "R", "matlab": "m"}[lang]
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"clean_g2_dead_{i:02d}.{ext}", lang, src))
        _rec(f"GEO002_clean_dead_{i:02d}", False, "clean", "dead_or_commented", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Clean tabular splits (3 chronological TS + 3 spatial holdout with disjoint stations across same years!)
    for i in range(6):
        if i < 3:
            tr = TableData("ts_train", ["date", "streamflow", "precip"], [[f"{2010 + k}-05-01", float(rng.uniform(10, 80)), float(rng.uniform(0, 20))] for k in range(8)])
            te = TableData("ts_test", ["date", "streamflow", "precip"], [[f"{2018 + k}-05-01", float(rng.uniform(10, 80)), float(rng.uniform(0, 20))] for k in range(4)])
            sub = "clean_chronological_tabular"
        else:
            tr = TableData("spatial_train", ["station_id", "date", "streamflow"], [[f"ST_A{s}", f"{2015 + y}-06-01", float(rng.uniform(10, 80))] for s in range(3) for y in range(5)])
            te = TableData("spatial_test", ["station_id", "date", "streamflow"], [[f"ST_B{s}", f"{2015 + y}-06-01", float(rng.uniform(10, 80))] for s in range(3) for y in range(5)])
            sub = "clean_spatial_holdout_same_years"
        t0 = time.perf_counter()
        alerts = check_geo002_tabular([tr, te])
        _rec(f"GEO002_clean_tab_{i:02d}", False, "clean", sub, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 12 Python pre-split signal decompositions & acausal filters
    fault_g2_decomp_py = [
        ("mild", "savgol_presplit", "from scipy.signal import savgol_filter\nsmooth = savgol_filter(df['ndvi'].values, 11, 3)\nX_train, X_test = smooth[:800], smooth[800:]\n"),
        ("mild", "rolling_center_true", "df['ma'] = df['pm25'].rolling(7, center=True).mean()\nX_tr, X_te = train_test_split(df[['ma']], test_size=0.2, shuffle=False)\n"),
        ("mild", "stl_presplit", "from statsmodels.tsa.seasonal import STL\nres = STL(df['runoff'], period=12).fit()\nX_train = res.trend[:800]\nX_test = res.trend[800:]\n"),
        ("mild", "seasonal_decompose_presplit", "from statsmodels.tsa.seasonal import seasonal_decompose\nres = seasonal_decompose(df['streamflow'], period=365)\nX_tr, X_te = train_test_split(res.trend.dropna(), test_size=0.2, shuffle=False)\n"),
        ("moderate", "filtfilt_presplit", "from scipy.signal import filtfilt\ny_filt = filtfilt(b, a, df['streamflow'].values)\ntrain_y = y_filt[:700]\ntest_y = y_filt[700:]\n"),
        ("moderate", "pywt_wavedec_presplit", "import pywt\ncoeffs = pywt.wavedec(df['pm25'].values, 'db4', level=3)\ntrain_c = coeffs[0][:500]\ntest_c = coeffs[0][500:]\n"),
        ("moderate", "pywt_swt_presplit", "import pywt\ncoeffs = pywt.swt(series, 'sym4', level=3)\nX_tr, X_te = train_test_split(coeffs[0][0], test_size=0.2, shuffle=False)\n"),
        ("moderate", "emd_presplit", "from PyEMD import EMD\nimfs = EMD().emd(df['wind_speed'].values)\nX_train = imfs[:, :800].T\nX_test = imfs[:, 800:].T\n"),
        ("severe", "vmd_presplit_chrono", "from vmdpy import VMD\nu, _, _ = VMD(df['streamflow'].values, alpha=2000, tau=0, K=5, DC=0, init=1, tol=1e-7)\nX_train = u[:, :int(0.8 * len(df))].T\nX_test = u[:, int(0.8 * len(df)):].T\n"),
        ("severe", "eemd_presplit", "from PyEMD import EEMD\neemd = EEMD()\nimfs = eemd.eemd(df['pm25'].values)\nX_tr, X_te = train_test_split(imfs.T, test_size=0.2, shuffle=False)\n"),
        ("severe", "ceemdan_presplit", "from PyEMD import CEEMDAN\nceemdan = CEEMDAN()\nimfs = ceemdan(df['runoff'].values)\ntrain_imfs = imfs[:, :800]\ntest_imfs = imfs[:, 800:]\n"),
        ("severe", "vmd_on_test_batch", "from vmdpy import VMD\ny_train, y_test = series[:800], series[800:]\nu_tr, _, _ = VMD(y_train, 2000, 0, 5, 0, 1, 1e-7)\nu_te, _, _ = VMD(y_test, 2000, 0, 5, 0, 1, 1e-7)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g2_decomp_py):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"fault_g2_dec_{i:02d}.py", "python", src))
        _rec(f"GEO002_fault_dec_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Python shuffled random splits on time-series
    fault_g2_shuf_py = [
        ("mild", "tts_default_shuffle", "from sklearn.model_selection import train_test_split\ndf['lag_1'] = df['streamflow'].shift(1)\nX_tr, X_te, y_tr, y_te = train_test_split(df[['lag_1']], df['streamflow'], test_size=0.2)\n"),
        ("mild", "tts_shuffle_true_explicit", "from sklearn.model_selection import train_test_split\ndf['date'] = pd.to_datetime(df['date'])\nX_tr, X_te = train_test_split(X_pm25, test_size=0.2, shuffle=True)\n"),
        ("mild", "cross_val_score_ts", "from sklearn.model_selection import cross_val_score\ndf['lag_1'] = df['runoff'].shift(1)\nscores = cross_val_score(rf, X, y, cv=5)\n"),
        ("moderate", "kfold_on_lstm_seq", "from sklearn.model_selection import KFold\nX_seq = create_sequences(streamflow, lookback=14)\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(X_seq):\n    pass\n"),
        ("moderate", "shuffle_split_forecast", "from sklearn.model_selection import ShuffleSplit\nss = ShuffleSplit(n_splits=5, test_size=0.2)\nfor tr, te in ss.split(X_forecast_horizon):\n    pass\n"),
        ("moderate", "stratified_kfold_flood_ts", "from sklearn.model_selection import StratifiedKFold\ndf['lag_1'] = df['precip'].shift(1)\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X, df['flood']):\n    pass\n"),
        ("severe", "torch_random_split_lstm", "from torch.utils.data import random_split\n# LSTM streamflow forecasting dataset\nds = TimeSeriesDataset(streamflow, seq_len=30)\ntrain_ds, test_ds = random_split(ds, [800, 200])\n"),
        ("severe", "repeated_kfold_pm25_ts", "from sklearn.model_selection import RepeatedKFold\ndf = df.sort_values('timestamp')\ndf['lag_1'] = df['pm25'].shift(1)\nrkf = RepeatedKFold(n_splits=5, n_repeats=3)\nfor tr, te in rkf.split(X, y):\n    pass\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g2_shuf_py):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"fault_g2_shuf_{i:02d}.py", "python", src))
        _rec(f"GEO002_fault_shuf_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Python pre-split scalers/interpolate/bfill & future shift(-k) into X
    fault_g2_prep_py = [
        ("mild", "presplit_minmax_chrono", "from sklearn.preprocessing import MinMaxScaler\nsc = MinMaxScaler()\nscaled = sc.fit_transform(df[['streamflow']])\nX_train = scaled[:800]\nX_test = scaled[800:]\n"),
        ("mild", "presplit_std_tscv", "from sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import TimeSeriesSplit\nX_s = StandardScaler().fit_transform(X_climate)\ntscv = TimeSeriesSplit(n_splits=5)\nfor tr, te in tscv.split(X_s):\n    pass\n"),
        ("moderate", "presplit_interpolate", "df['pm25'] = df['pm25'].interpolate(method='linear')\ntrain_df = df.iloc[:800]\ntest_df = df.iloc[800:]\n"),
        ("moderate", "bfill_lookahead", "df['streamflow'] = df['streamflow'].bfill()\ntrain_df = df.iloc[:800]\ntest_df = df.iloc[800:]\n"),
        ("moderate", "direct_test_minmax", "from sklearn.preprocessing import MinMaxScaler\ntrain_df, test_df = df.iloc[:800], df.iloc[800:]\nsc = MinMaxScaler()\nX_train = sc.fit_transform(train_df)\nX_test = sc.fit_transform(test_df)\n"),
        ("severe", "shift_neg_in_feature", "df['precip_lead1'] = df['precip'].shift(-1)\nX_tr, X_te = train_test_split(df[['precip', 'precip_lead1']], test_size=0.2, shuffle=False)\n"),
        ("severe", "shift_neg_loop_range", "for lag in range(-3, 4):\n    df[f'flow_lag_{lag}'] = df['streamflow'].shift(lag)\n"),
        ("severe", "target_shift_included_in_X", "df['target'] = df['pm25'].shift(-1)\nX = df[['pm25', 'wind_speed', 'target']]\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g2_prep_py):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"fault_g2_prep_{i:02d}.py", "python", src))
        _rec(f"GEO002_fault_prep_py_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 R temporal look-ahead faults
    fault_g2_r = [
        ("mild", "r_presplit_stl", "library(forecast)\ndec <- stl(flow_ts, s.window = 'periodic')\ntrain_df <- df[1:800, ]\ntest_df <- df[801:1000, ]\n"),
        ("mild", "r_presplit_na_approx", "library(zoo)\ndf$pm25 <- na.approx(df$pm25)\ntrain_df <- df[1:800, ]\ntest_df <- df[801:1000, ]\n"),
        ("mild", "r_rollmean_center", "library(zoo)\ndf$ma <- rollmean(df$runoff, 7, align = 'center')\ntrain_df <- df[1:800, ]\n"),
        ("moderate", "r_presplit_ceemdan", "library(Rlibeemd)\nimfs <- ceemdan(df$streamflow)\ntrain_imf <- imfs[1:800, ]\ntest_imf <- imfs[801:1000, ]\n"),
        ("moderate", "r_presplit_modwt", "library(wavelets)\nw <- modwt(df$pm25)\ntrain_df <- df[1:800, ]\n"),
        ("moderate", "r_shuffled_ts_split", "library(forecast)\nlibrary(caret)\nidx <- createDataPartition(ts_df$streamflow, p = 0.8, list = FALSE)\n"),
        ("severe", "r_presplit_filtfilt", "library(signal)\nlibrary(rsample)\ndf$filt <- filtfilt(bf, df$precip)\nsp <- initial_time_split(df, prop = 0.8)\n"),
        ("severe", "r_future_lead_feature", "library(dplyr)\ndf$precip_lead1 <- dplyr::lead(df$precip, 1)\ntrain_df <- df[1:800, ]\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g2_r):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"fault_g2_{i:02d}.R", "r", src))
        _rec(f"GEO002_fault_r_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 MATLAB temporal look-ahead faults
    fault_g2_m = [
        ("mild", "m_presplit_normalize", "dataNorm = normalize(streamflow);\ndataTrain = dataNorm(1:800);\ndataTest = dataNorm(801:end);\n"),
        ("mild", "m_presplit_fillmissing_lin", "data = fillmissing(pm25, 'linear');\ndataTrain = data(1:800);\ndataTest = data(801:end);\n"),
        ("mild", "m_presplit_sgolayfilt", "y_smooth = sgolayfilt(ndvi, 3, 11);\nXTrain = y_smooth(1:800);\nXTest = y_smooth(801:end);\n"),
        ("moderate", "m_presplit_wavedec", "[C, L] = wavedec(runoff, 4, 'db4');\ndataTrain = C(1:800);\ndataTest = C(801:end);\n"),
        ("moderate", "m_presplit_emd", "imf = emd(wind_speed);\nXTrain = imf(1:800, :);\nXTest = imf(801:end, :);\n"),
        ("moderate", "m_shuffled_cvpartition_ts", "layers = [sequenceInputLayer(5); lstmLayer(64); regressionLayer];\ncv = cvpartition(length(streamflow), 'HoldOut', 0.2);\nnet = trainNetwork(X(cv.training,:), y(cv.training), layers, opts);\n"),
        ("severe", "m_presplit_vmd_lstm", "[imf, res] = vmd(streamflow, 'NumIMFs', 5);\nXTrain = imf(1:800, :);\nXTest = imf(801:end, :);\nnet = trainNetwork(XTrain', YTrain', layers, opts);\n"),
        ("severe", "m_future_index_in_X", "for t = 1:N-1\n  X(t, 1) = precip(t+1);\n  y(t) = streamflow(t);\nend\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_g2_m):
        t0 = time.perf_counter()
        alerts = check_geo002_code(CodeDocument(f"fault_g2_{i:02d}.m", "matlab", src))
        _rec(f"GEO002_fault_m_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Tabular temporal overlap faults
    for i, inten in enumerate(["mild", "mild", "moderate", "moderate", "severe", "severe"]):
        if i % 2 == 0:
            tr = TableData("ts_train", ["date", "streamflow"], [[f"{2012 + k}-01-01", float(rng.uniform(10, 90))] for k in range(8)] + [["2022-06-01", 44.2]])
            te = TableData("ts_test", ["date", "streamflow"], [[f"{2020 + k}-01-01", float(rng.uniform(10, 90))] for k in range(3)])
            tbls = [tr, te]
        else:
            rows = [[f"{2015 + k}-03-01", "train" if k % 2 == 0 else "test", float(rng.uniform(5, 60))] for k in range(10)]
            tbls = [TableData("shuffled_ts", ["date", "split", "pm25"], rows)]
        t0 = time.perf_counter()
        alerts = check_geo002_tabular(tbls)
        _rec(f"GEO002_fault_tab_{i:02d}", True, inten, "tabular_future_in_train", alerts, (time.perf_counter() - t0) * 1000.0)

    return records


# =============================================================================
# RULE 3: GEO-003 (Test-Set Early Stopping / Checkpoint Selection Leakage)
# =============================================================================
def run_geo003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    _ = rng

    def _eval(case_id: str, faulty: bool, intensity: str, subtype: str, src: str, lang: str = "python") -> None:
        ext = {"python": "py", "r": "R", "matlab": "m"}[lang]
        t0 = time.perf_counter()
        alerts = check_geo003_code(CodeDocument(f"{case_id}.{ext}", lang, src))
        rt_ms = (time.perf_counter() - t0) * 1000.0
        g_alerts = [a for a in alerts if a.rule_id == "GEO-003"]
        records.append(
            {
                "module": "GEO-003",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(g_alerts) > 0,
                "n_alerts": len(g_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in g_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    clean_py = [
        ("val_gated_nse_with_test_log", "best_val_nse = -1e9\nfor ep in range(50):\n    val_nse = compute_nse(y_val, model(X_val))\n    test_nse = compute_nse(y_test, model(X_test))\n    if val_nse > best_val_nse:\n        best_val_nse = val_nse\n        reported_test_nse = test_nse\n        torch.save(model.state_dict(), 'best_hydro.pt')\n"),
        ("val_gated_rmse_with_test_log", "best_val_rmse = float('inf')\nfor ep in range(60):\n    val_rmse = rmse(y_val, model(X_val))\n    test_rmse = rmse(y_test, model(X_test))\n    if val_rmse < best_val_rmse:\n        best_val_rmse = val_rmse\n        best_test_rmse = test_rmse\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("val_gated_kge_loader", "best_val_kge = -10.0\nfor ep in range(40):\n    val_kge = eval_hydro(model, val_loader)\n    if val_kge > best_val_kge:\n        best_val_kge = val_kge\n        torch.save(model.state_dict(), 'ckpt.pt')\n"),
        ("val_gated_r2_loader", "best_val_r2 = -1e9\nfor ep in range(30):\n    val_r2 = r2_score(y_val, model.predict(X_val))\n    if val_r2 > best_val_r2:\n        best_val_r2 = val_r2\n        joblib.dump(model, 'best_rf.pkl')\n"),
        ("xgb_eval_set_val", "xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20)\npreds = xgb.predict(X_test)\n"),
        ("lgb_valid_sets_val", "lgb.train(params, dtrain, valid_sets=[dval])\npreds = bst.predict(X_test)\n"),
        ("keras_validation_data_val", "model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50)\nscore = model.evaluate(X_test, y_test)\n"),
        ("darts_val_series_val", "lstm.fit(train_series, val_series=val_series)\nforecast = lstm.predict(len(test_series))\n"),
        ("lightning_trainer_val_dl", "trainer.fit(hydro_net, train_loader, val_loader)\ntrainer.test(hydro_net, test_loader)\n"),
        ("early_stopping_val_rmse", "for ep in range(50):\n    val_rmse = eval_fn(model, val_loader)\n    early_stopping(val_rmse, model)\n"),
        ("scheduler_step_val_loss", "for ep in range(50):\n    val_loss = eval_fn(model, val_loader)\n    scheduler.step(val_loss)\n"),
        ("optuna_objective_val_nse", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return compute_nse(y_val, train_lstm(X_train, y_train, lr).predict(X_val))\n"),
        ("optuna_objective_val_rmse", "def objective(trial):\n    md = trial.suggest_int('max_depth', 3, 12)\n    return rmse(y_val, fit_xgb(X_train, y_train, md).predict(X_val))\n"),
        ("post_training_single_test_eval", "model.fit(X_train, y_train)\ntest_nse = compute_nse(y_test, model.predict(X_test))\nprint(test_nse)\n"),
        ("load_best_then_eval_test", "model.load_state_dict(torch.load('best.pt'))\ntest_rmse = rmse(y_test, model(X_test))\n"),
        ("monitor_val_loss", "cb = EarlyStopping(monitor='val_loss', patience=10)\n"),
        ("monitor_val_rmse", "ckpt = ModelCheckpoint('best.h5', monitor='val_rmse', save_best_only=True)\n"),
        ("gridsearch_on_train", "grid_search.fit(X_train, y_train)\ntest_r2 = grid_search.score(X_test, y_test)\n"),
        ("three_way_split_clean", "X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, shuffle=False)\nX_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)\n"),
        ("val_loss_loop_reset", "best_loss = 1e9\nfor ep in range(30):\n    for xb, yb in val_loader:\n        loss = crit(model(xb), yb)\n    if loss < best_loss:\n        best_loss = loss\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("test_logging_no_gating", "for ep in range(20):\n    train_epoch(model, train_loader)\n    test_mae = eval_fn(model, test_loader)\n    logger.info(f'ep={ep} test_mae={test_mae}')\n"),
        ("dead_code_eval_set_test", "if False:\n    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=10)\n"),
        ("dead_code_val_eq_test", "if False:\n    X_val = X_test\n"),
        ("commented_test_save", "# if test_rmse < best_test_rmse: torch.save(model.state_dict(), 'best.pt')\n"),
    ]
    for i, (st, src) in enumerate(clean_py):
        _eval(f"GEO003_clean_py_{i:02d}", False, "clean", st, src, "python")

    clean_r = [
        ("r_xgb_val_watchlist", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 100, watchlist = list(val = dval), early_stopping_rounds = 10)\n"),
        ("r_lgb_valids_val", "library(lightgbm)\nbst <- lgb.train(params, dtrain, valids = list(val = dval), early_stopping_rounds = 15)\n"),
        ("r_keras_val_data", "library(keras)\nhist <- fit(model, X_train, y_train, validation_data = list(X_val, y_val), epochs = 30)\n"),
        ("r_val_gated_nse", "best_val_nse <- -999\nfor (ep in 1:50) {\n  if (val_nse > best_val_nse) {\n    best_val_nse <- val_nse\n    saveRDS(model, 'best_hydro.rds')\n  }\n}\n"),
        ("r_val_gated_rmse", "best_val_rmse <- Inf\nfor (ep in 1:40) {\n  if (val_rmse < best_val_rmse) {\n    best_val_rmse <- val_rmse\n    saveRDS(model, 'best.rds')\n  }\n}\n"),
        ("r_val_gated_kge", "best_val_kge <- -10\nfor (ep in 1:30) {\n  if (val_kge > best_val_kge) {\n    best_val_kge <- val_kge\n    best_mod <- mod\n  }\n}\n"),
        ("r_post_predict_test", "fit <- ranger(streamflow ~ ., data = train_df)\npreds <- predict(fit, test_df)\ntest_nse <- NSE(preds$predictions, test_df$streamflow)\n"),
        ("r_xgb_no_early_stop", "bst <- xgb.train(params, dtrain, nrounds = 100, watchlist = list(train = dtrain, test = dtest))\n"),
        ("r_val_assign_clean", "X_val <- X_all[val_idx, ]\nX_test <- X_all[test_idx, ]\n"),
        ("r_dead_watchlist_test", "if (FALSE) {\n  bst <- xgb.train(params, dtrain, watchlist = list(test = dtest), early_stopping_rounds = 10)\n}\n"),
        ("r_dead_val_eq_test", "if (FALSE) {\n  X_val <- X_test\n}\n"),
        ("r_comment_test_gate", "# if (test_rmse < best_test_rmse) saveRDS(mod, 'best.rds')\n"),
        ("r_clean_val_ts", "val_ts <- window(flow_ts, start = c(2018, 1), end = c(2019, 12))\ntest_ts <- window(flow_ts, start = c(2020, 1))\n"),
    ]
    for i, (st, src) in enumerate(clean_r):
        _eval(f"GEO003_clean_r_{i:02d}", False, "clean", st, src, "r")

    clean_m = [
        ("m_training_opts_val", "options = trainingOptions('adam', 'MaxEpochs', 100, 'ValidationData', {XVal, YVal}, 'ValidationPatience', 10);\nnet = trainNetwork(XTrain, YTrain, layers, options);\n"),
        ("m_training_opts_valdata", "options = trainingOptions('sgdm', 'ValidationData', valData);\nnet = trainNetwork(trainData, layers, options);\n"),
        ("m_training_opts_no_val", "options = trainingOptions('adam', 'MaxEpochs', 50);\nnet = trainNetwork(XTrain, YTrain, layers, options);\nYPred = predict(net, XTest);\n"),
        ("m_val_gated_rmse", "best_val_rmse = inf;\nfor ep = 1:50\n  if val_rmse < best_val_rmse\n    best_val_rmse = val_rmse;\n    save('best_net.mat', 'net');\n  end\nend\n"),
        ("m_val_gated_nse", "best_val_nse = -inf;\nfor ep = 1:50\n  if val_nse > best_val_nse\n    best_val_nse = val_nse;\n    bestNet = net;\n  end\nend\n"),
        ("m_val_gated_kge", "best_val_kge = -10;\nfor ep = 1:30\n  if val_kge > best_val_kge\n    best_val_kge = val_kge;\n    save('hydro.mat', 'net');\n  end\nend\n"),
        ("m_val_gated_r2", "best_val_r2 = -1;\nfor ep = 1:30\n  if val_r2 > best_val_r2\n    best_val_r2 = val_r2;\n    bestNet = net;\n  end\nend\n"),
        ("m_post_eval_test", "mdl = fitrensemble(XTrain, YTrain);\nYPred = predict(mdl, XTest);\ntest_rmse = sqrt(mean((YPred - YTest).^2));\n"),
        ("m_val_assign_clean", "XVal = X(701:850, :);\nXTest = X(851:end, :);\n"),
        ("m_dead_valdata_test", "if false\n  options = trainingOptions('adam', 'ValidationData', {XTest, YTest});\nend\n"),
        ("m_dead_val_eq_test", "if false\n  XVal = XTest;\nend\n"),
        ("m_comment_valdata", "% options = trainingOptions('adam', 'ValidationData', {XTest, YTest});\n"),
        ("m_block_comment_test_if", "%{\nfor ep = 1:50\n  if test_rmse < best_test_rmse\n    save('best.mat', 'net');\n  end\nend\n%}\n"),
    ]
    for i, (st, src) in enumerate(clean_m):
        _eval(f"GEO003_clean_m_{i:02d}", False, "clean", st, src, "matlab")

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    fault_py = [
        ("mild", "xgb_eval_set_test", "xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n"),
        ("mild", "lgb_valid_sets_test", "lgb.train(params, dtrain, valid_sets=[dtest])\n"),
        ("mild", "keras_validation_data_test", "model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50)\n"),
        ("mild", "darts_val_series_test", "lstm.fit(train_series, val_series=test_series)\n"),
        ("mild", "lightning_val_dataloaders_test", "trainer.fit(hydro_net, train_loader, val_dataloaders=test_loader)\n"),
        ("mild", "lightning_pos3_test_loader", "trainer.fit(hydro_net, train_loader, test_loader)\n"),
        ("mild", "monitor_test_rmse", "cb = EarlyStopping(monitor='test_rmse', patience=10)\n"),
        ("mild", "monitor_test_loss", "ckpt = ModelCheckpoint('best.pt', monitor='test_loss')\n"),
        ("mild", "early_stopping_test_rmse", "early_stopping(test_rmse, model)\n"),
        ("mild", "early_stopping_test_nse", "early_stopping(test_nse, model)\n"),
        ("moderate", "scheduler_step_test_rmse", "scheduler.step(test_rmse)\n"),
        ("moderate", "scheduler_step_test_nse", "scheduler.step(test_nse)\n"),
        ("moderate", "val_loader_eq_test_loader", "val_loader = test_loader\n"),
        ("moderate", "x_val_eq_x_test_tuple", "X_val, y_val = X_test, y_test\n"),
        ("moderate", "val_series_eq_test_series", "val_series = test_series\n"),
        ("moderate", "dval_eq_dtest", "dval = dtest\n"),
        ("moderate", "grid_search_fit_test", "grid_search.fit(X_test, y_test)\n"),
        ("moderate", "loop_best_test_rmse_save", "best_test_rmse = float('inf')\nfor ep in range(100):\n    test_rmse = rmse(y_test, model(X_test))\n    if test_rmse < best_test_rmse:\n        best_test_rmse = test_rmse\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("moderate", "loop_best_test_mae_save", "best_test_mae = 1e9\nfor ep in range(80):\n    test_mae = mae(y_test, model(X_test))\n    if test_mae < best_test_mae:\n        best_test_mae = test_mae\n        torch.save(model.state_dict(), 'best_mae.pt')\n"),
        ("moderate", "loop_best_test_nse_save", "best_test_nse = -1e9\nfor ep in range(100):\n    test_nse = compute_nse(y_test, model(X_test))\n    if test_nse > best_test_nse:\n        best_test_nse = test_nse\n        torch.save(model.state_dict(), 'best_hydro.pt')\n"),
        ("severe", "loop_best_test_kge_save", "best_test_kge = -10.0\nfor ep in range(60):\n    test_kge = compute_kge(y_test, model(X_test))\n    if test_kge > best_test_kge:\n        best_test_kge = test_kge\n        best_weights = copy.deepcopy(model.state_dict())\n"),
        ("severe", "loop_best_test_r2_save", "best_test_r2 = -1e9\nfor ep in range(50):\n    test_r2 = r2_score(y_test, model.predict(X_test))\n    if test_r2 > best_test_r2:\n        best_test_r2 = test_r2\n        joblib.dump(model, 'best_r2.pkl')\n"),
        ("severe", "loop_derived_nse_from_x_test", "best_nse = -1e9\nfor ep in range(50):\n    preds = model(X_test)\n    nse = compute_nse(y_test, preds)\n    if nse > best_nse:\n        best_nse = nse\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("severe", "loop_test_loader_loss_save", "best_loss = 1e9\nfor ep in range(60):\n    for xb, yb in test_loader:\n        loss = crit(model(xb), yb)\n    if loss < best_loss:\n        best_loss = loss\n        torch.save(model.state_dict(), 'best.pt')\n"),
        ("severe", "loop_test_rmse_early_break", "min_rmse = 1e9\nfor ep in range(100):\n    test_rmse = eval_fn(model, test_loader)\n    if test_rmse < min_rmse:\n        min_rmse = test_rmse\n        patience = 0\n    else:\n        break\n"),
        ("severe", "optuna_objective_test_nse", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return compute_nse(y_test, train_lstm(X_train, y_train, lr).predict(X_test))\n"),
        ("severe", "optuna_objective_test_rmse", "def objective(trial):\n    k = trial.suggest_int('k', 3, 10)\n    return rmse(y_test, fit_rf(X_train, y_train, k).predict(X_test))\n"),
        ("severe", "catboost_eval_set_test", "cb_model.fit(X_train, y_train, eval_set=(X_test, y_test), early_stopping_rounds=30)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_py):
        _eval(f"GEO003_fault_py_{i:02d}", True, inten, st, src, "python")

    fault_r = [
        ("mild", "r_xgb_watchlist_dtest", "library(xgboost)\nbst <- xgb.train(params, dtrain, nrounds = 200, watchlist = list(test = dtest), early_stopping_rounds = 20)\n"),
        ("mild", "r_lgb_valids_test", "library(lightgbm)\nbst <- lgb.train(params, dtrain, valids = list(test = dtest), early_stopping_rounds = 15)\n"),
        ("mild", "r_keras_valdata_test", "library(keras)\nhist <- fit(model, X_train, y_train, validation_data = list(X_test, y_test), epochs = 50)\n"),
        ("moderate", "r_xval_eq_xtest", "X_val <- X_test\ny_val <- y_test\n"),
        ("moderate", "r_val_ts_eq_test_ts", "val_ts <- test_ts\n"),
        ("moderate", "r_val_df_eq_test_df", "val_df <- test_df\n"),
        ("moderate", "r_loop_test_rmse", "best_test_rmse <- Inf\nfor (ep in 1:50) {\n  if (test_rmse < best_test_rmse) {\n    best_test_rmse <- test_rmse\n    saveRDS(model, 'best.rds')\n  }\n}\n"),
        ("severe", "r_loop_test_nse", "best_nse <- -999\nfor (ep in 1:50) {\n  if (test_nse > best_nse) {\n    best_nse <- test_nse\n    saveRDS(model, 'best_hydro.rds')\n  }\n}\n"),
        ("severe", "r_loop_test_kge", "best_kge <- -10\nfor (ep in 1:40) {\n  if (test_kge > best_kge) {\n    best_kge <- test_kge\n    saveRDS(model, 'best_kge.rds')\n  }\n}\n"),
        ("severe", "r_loop_test_r2", "best_r2 <- -1\nfor (ep in 1:40) {\n  if (test_r2 > best_r2) {\n    best_r2 <- test_r2\n    best_mod <- mod\n  }\n}\n"),
        ("severe", "r_loop_test_mae", "min_mae <- Inf\nfor (ep in 1:40) {\n  if (test_mae < min_mae) {\n    min_mae <- test_mae\n    saveRDS(mod, 'best.rds')\n  }\n}\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_r):
        _eval(f"GEO003_fault_r_{i:02d}", True, inten, st, src, "r")

    fault_m = [
        ("mild", "m_valdata_cell_xtest", "options = trainingOptions('adam', 'ValidationData', {XTest, YTest}, 'ValidationPatience', 10);\nnet = trainNetwork(XTrain, YTrain, layers, options);\n"),
        ("mild", "m_valdata_testdata", "options = trainingOptions('adam', 'ValidationData', testData);\nnet = trainNetwork(trainData, layers, options);\n"),
        ("mild", "m_valdata_imdstest", "options = trainingOptions('sgdm', 'ValidationData', imdsTest);\nnet = trainNetwork(imdsTrain, layers, options);\n"),
        ("mild", "m_valdata_x_test_snake", "options = trainingOptions('adam', 'ValidationData', {X_test, y_test});\n"),
        ("moderate", "m_xval_eq_xtest", "XVal = XTest;\nYVal = YTest;\n"),
        ("moderate", "m_valdata_eq_testdata", "valData = testData;\n"),
        ("moderate", "m_loop_test_rmse", "best_test_rmse = inf;\nfor ep = 1:50\n  if test_rmse < best_test_rmse\n    best_test_rmse = test_rmse;\n    save('best.mat', 'net');\n  end\nend\n"),
        ("severe", "m_loop_test_nse", "best_nse = -inf;\nfor ep = 1:50\n  if test_nse > best_nse\n    best_nse = test_nse;\n    save('best_hydro.mat', 'net');\n  end\nend\n"),
        ("severe", "m_loop_test_mae", "best_mae = inf;\nfor ep = 1:40\n  if test_mae < best_mae\n    best_mae = test_mae;\n    bestNet = net;\n  end\nend\n"),
        ("severe", "m_loop_test_r2", "best_r2 = -1;\nfor ep = 1:40\n  if test_r2 > best_r2\n    best_r2 = test_r2;\n    save('best_r2.mat', 'net');\n  end\nend\n"),
        ("severe", "m_loop_test_kge", "best_kge = -10;\nfor ep = 1:40\n  if test_kge > best_kge\n    best_kge = test_kge;\n    save('best_kge.mat', 'net');\n  end\nend\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_m):
        _eval(f"GEO003_fault_m_{i:02d}", True, inten, st, src, "matlab")

    return records


# =============================================================================
# RULE 4: GEO-004 (Physical/Hydrological Axioms & Exact Feature Clones)
# =============================================================================
def run_geo004_benchmark(rng: np.random.Generator, profile: ProfileSpec) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        g_alerts = [a for a in alerts if a.rule_id == "GEO-004"]
        # For statcheck clean controls, check ANY alert!
        pred = len(alerts) > 0 if subtype.startswith("statcheck_") else len(g_alerts) > 0
        records.append(
            {
                "module": "GEO-004",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": pred,
                "n_alerts": len(alerts) if subtype.startswith("statcheck_") else len(g_alerts),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in g_alerts}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    # 14 Strictly signed geoscience/climate columns (NEVER flag negative values!)
    signed_cols = [
        ("temperature", [-32.5, -14.2, 22.8]),
        ("t2m", [-28.1, -5.0, 18.4]),
        ("sst", [-1.8, 0.4, 28.9]),
        ("anomaly", [-3.4, -0.8, 2.1]),
        ("flux", [-6.2, -1.5, 4.3]),
        ("nee", [-8.4, -2.1, 3.5]),
        ("gpp", [-0.5, 2.3, 12.1]),
        ("elevation", [-86.0, -12.5, 3450.0]),
        ("altitude", [-40.0, 120.0, 2100.0]),
        ("dem", [-15.2, 0.0, 1850.5]),
        ("latitude", [-45.2, -12.8, 64.1]),
        ("longitude", [-122.4, -70.6, 139.7]),
        ("spei", [-2.6, -1.1, 1.8]),
        ("spi", [-2.9, -0.4, 2.2]),
    ]
    for i, (col, vals) in enumerate(signed_cols):
        tbl = TableData(f"signed_{col}", ["station_id", col, "pdsi", "enso", "bias", "residual", "trend", "slope"], [[f"S{k}", vals[k], -2.1, -1.5, -0.8, -0.3, -0.05, -0.12] for k in range(3)])
        t0 = time.perf_counter()
        alerts = check_geo004_tabular([tbl], profile=profile)
        _rec(f"GEO004_clean_signed_{i:02d}", False, "clean", f"signed_exempt_{col}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Valid hydrology/RS/metrics tables (negative NSE/KGE/R²/NDVI, zeros, scaled MODIS int16, sklearn neg_rmse)
    valid_phys_tables = [
        ("neg_nse_kge_r2", TableData("hydro_eval", ["basin", "NSE", "KGE", "R²", "RMSE", "MAE"], [["B1", -0.42, -0.18, -0.12, 12.4, 8.1], ["B2", 0.89, 0.91, 0.92, 0.0, 0.0]])),
        ("boundary_nse_kge_1", TableData("perfect_fit", ["model", "test_nse", "test_kge", "r2_score"], [["LSTM", 1.0, 1.0, 1.0], ["RF", 0.85, 0.82, 0.86]])),
        ("neg_ndvi_evi_water", TableData("water_snow", ["pixel", "NDVI", "EVI"], [["P1", -0.88, -0.65], ["P2", -1.0, 1.0], ["P3", 0.78, 0.54]])),
        ("zero_precip_wind_pm", TableData("dry_calm", ["day", "precip", "runoff", "streamflow", "wind_speed", "pm25", "pm10", "RH"], [["D1", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ["D2", 12.5, 4.2, 18.0, 5.4, 32.1, 58.0, 100.0]])),
        ("rh_fraction_valid", TableData("rh_frac_tbl", ["site", "rh_frac", "soil_moisture"], [["S1", 0.0, 0.05], ["S2", 0.99, 0.42]])),
        ("modis_scaled_int16", TableData("modis_dn", ["tile", "ndvi_scaled_int16", "evi_dn"], [["T1", 7850, 4200], ["T2", -1500, -800]])),
        ("sklearn_neg_rmse", TableData("cv_scores", ["fold", "neg_root_mean_squared_error", "neg_mean_absolute_error"], [[0, -1.45, -0.92], [1, -1.62, -1.05]])),
        ("precip_anomaly_diff", TableData("climate_diff", ["yr", "precip_anomaly", "runoff_diff", "pm25_bias", "ndvi_trend"], [[2020, -45.2, -12.1, -4.8, -0.03], [2021, 32.1, 8.4, 2.2, 0.02]])),
        ("row_oriented_valid", TableData("summary", ["Metric", "LSTM", "XGBoost"], [["NSE", -0.15, 0.84], ["KGE", 0.72, 0.88], ["R2", 0.75, 0.89], ["RMSE", 1.24, 0.82], ["MAE", 0.91, 0.55], ["Temperature", -12.5, -11.8]])),
        ("inline_pm_valid", TableData("summary_pm", ["Model", "NSE", "KGE", "RMSE", "Temperature"], [["LSTM", "0.86 ± 0.03", "0.89 ± 0.02", "1.42 ± 0.11", "-5.2 ± 1.4"], ["RF", "-0.12 ± 0.08", "0.45 ± 0.05", "3.10 ± 0.25", "-18.0 ± 2.1"]])),
    ]
    for i, (st, tbl) in enumerate(valid_phys_tables):
        t0 = time.perf_counter()
        alerts = check_geo004_tabular([tbl], profile=profile)
        _rec(f"GEO004_clean_phys_{i:02d}", False, "clean", st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean paired train/test tables (no continuous clones + sparse zero-heavy rainfall tables!)
    for i in range(8):
        if i < 4:
            X_tr = _make_env_matrix(rng, 80, d=6)
            X_te = _make_env_matrix(rng, 30, d=6)
            hdrs = ["precip", "temp", "rh", "wind_speed", "ndvi", "soil_moisture"]
            t_tr = TableData("train_env", hdrs, X_tr.tolist())
            t_te = TableData("test_env", hdrs, X_te.tolist())
            # Shift non-negative columns >= 0
            for r in t_tr.rows:
                r[0], r[2], r[3], r[4], r[5] = abs(r[0]), min(99.0, abs(r[2])), abs(r[3]), float(np.clip(r[4] / 40.0, -0.9, 0.9)), abs(r[5]) / 100.0
            for r in t_te.rows:
                r[0], r[2], r[3], r[4], r[5] = abs(r[0]), min(99.0, abs(r[2])), abs(r[3]), float(np.clip(r[4] / 40.0, -0.9, 0.9)), abs(r[5]) / 100.0
            sub = "clean_disjoint_env_features"
        else:
            # Sparse zero-heavy dry-day integer counts (must NOT false-positive as continuous clones!)
            A = rng.poisson(0.3, size=(80, 5)).astype(float)
            B = rng.poisson(0.3, size=(30, 5)).astype(float)
            hdrs = ["dry_days", "rain_flag", "frost_days", "snow_days", "cloud_cat"]
            t_tr = TableData("train_flags", hdrs, A.tolist())
            t_te = TableData("test_flags", hdrs, B.tolist())
            sub = "clean_sparse_integer_weather"
        t0 = time.perf_counter()
        alerts = check_geo004_tabular([t_tr, t_te], profile=profile)
        _rec(f"GEO004_clean_clone_{i:02d}", False, "clean", sub, alerts, (time.perf_counter() - t0) * 1000.0)

    # 8 Clean code scripts with signed variables, abs() MAE/bias/flux, negative NSE/NDVI, sentinels, dead code
    clean_g4_code = [
        ("python", "temperature = -25.4\nanomaly = -1.8\nflux = -3.2\nelevation = -86.0\nspei = -2.4\nmae = np.mean(np.abs(obs - pred))\n"),
        ("python", "nse = -0.35\nkge = -0.12\nr2 = -0.05\nndvi = -0.62\nevi = -0.45\nprecip = 0.0\nrh = 100.0\n"),
        ("python", "best_nse = -999\nmin_rmse = 9999.0\nnodata_ndvi = -9999\n"),
        ("python", "if False:\n    nse = 1.45\n    rh = 150.0\n"),
        ("r", "temperature <- -18.5\nspei <- -2.1\nnse <- -0.25\nndvi <- -0.42\nmae <- mean(abs(obs - pred))\n"),
        ("r", "if (FALSE) {\n  kge <- 1.35\n}\n"),
        ("matlab", "temperature = -30.2;\nanomaly = -1.5;\nnse = -0.18;\nndvi = -0.5;\nmae = mean(abs(obs - pred));\n"),
        ("matlab", "if false\n  nse = 1.5;\n  rh = 120;\nend\n"),
    ]
    for i, (lang, src) in enumerate(clean_g4_code):
        ext = {"python": "py", "r": "R", "matlab": "m"}[lang]
        t0 = time.perf_counter()
        alerts = check_geo004_code(CodeDocument(f"clean_g4_{i:02d}.{ext}", lang, src), profile=profile)
        _rec(f"GEO004_clean_code_{i:02d}", False, "clean", f"clean_code_{lang}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 10 Clean statcheck tables under geo_env_ts profile (valid CIs on signed temperature/anomaly/flux/NSE/KGE)
    for i in range(10):
        col = ["temperature", "anomaly", "flux", "spei", "elevation", "bias", "nse", "kge", "r2", "ndvi"][i]
        tbl = TableData(
            f"geo_ci_{col}",
            ["Model", col, f"{col}_ci_low", f"{col}_ci_high"],
            [["LSTM", -0.45 if col not in ("nse", "kge", "r2") else 0.78, -0.62 if col not in ("nse", "kge", "r2") else 0.72, -0.28 if col not in ("nse", "kge", "r2") else 0.84]],
        )
        t0 = time.perf_counter()
        s_alerts, _ = audit_table_stats(
            tbl,
            suppress_rules=profile.suppress_rules,
            signed_unbounded_columns=profile.signed_unbounded_columns,
        )
        _rec(f"GEO004_clean_stat_{i:02d}", False, "clean", f"statcheck_signed_{col}", s_alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 6 NSE > 1.0001
    nse_faults: list[tuple[str, str, Any]] = [
        ("mild", "nse_col_1_02", TableData("t", ["basin", "NSE"], [["B1", 0.88], ["B2", 1.02]])),
        ("mild", "nse_inline_pm", TableData("t", ["model", "test_nse"], [["LSTM", "1.04 ± 0.01"]])),
        ("moderate", "nse_col_1_08", TableData("t", ["model", "nash_sutcliffe"], [["RF", 1.08]])),
        ("moderate", "nse_row_oriented", TableData("t", ["Metric", "LSTM", "GRU"], [["NSE", 0.91, 1.09], ["RMSE", 1.2, 0.9]])),
        ("severe", "nse_col_1_45", TableData("t", ["station", "mean_nse"], [["S1", 1.45]])),
        ("severe", "nse_code_py", CodeDocument("bad_nse.py", "python", "nse = 1.09\n")),
    ]
    for i, (inten, st, obj) in enumerate(nse_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_nse_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 KGE > 1.0001
    kge_faults: list[tuple[str, str, Any]] = [
        ("mild", "kge_col_1_01", TableData("t", ["basin", "KGE"], [["B1", 1.01]])),
        ("mild", "kge_inline_ci", TableData("t", ["model", "test_kge"], [["LSTM", "1.03 (0.99 to 1.07)"]])),
        ("moderate", "kge_col_1_12", TableData("t", ["station", "kling_gupta"], [["S1", 1.12]])),
        ("moderate", "kge_row_oriented", TableData("t", ["Metric", "SWAT"], [["KGE", 1.15]])),
        ("severe", "kge_col_1_60", TableData("t", ["basin", "mean_kge"], [["B9", 1.60]])),
        ("severe", "kge_code_r", CodeDocument("bad_kge.R", "r", "kge <- 1.07\n")),
    ]
    for i, (inten, st, obj) in enumerate(kge_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_kge_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 5 R^2 > 1.0001
    r2_faults: list[tuple[str, str, Any]] = [
        ("mild", "r2_col_1_02", TableData("t", ["model", "R²"], [["XGB", 1.02]])),
        ("mild", "r2_score_1_05", TableData("t", ["model", "test_r2"], [["RF", 1.05]])),
        ("moderate", "r2_row_oriented", TableData("t", ["Metric", "SVR"], [["R2", 1.09]])),
        ("severe", "r2_col_1_35", TableData("t", ["model", "r_squared"], [["CNN", 1.35]])),
        ("severe", "r2_code_m", CodeDocument("bad_r2.m", "matlab", "r2 = 1.06;\n")),
    ]
    for i, (inten, st, obj) in enumerate(r2_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_r2_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 NDVI / EVI outside [-1.01, 1.01]
    veg_faults: list[tuple[str, str, Any]] = [
        ("mild", "ndvi_gt_1", TableData("t", ["pixel", "NDVI"], [["P1", 0.72], ["P2", 1.08]])),
        ("mild", "ndvi_lt_neg1", TableData("t", ["pixel", "mean_ndvi"], [["P1", -1.05]])),
        ("moderate", "evi_gt_1", TableData("t", ["pixel", "EVI"], [["P1", 1.32]])),
        ("moderate", "evi_lt_neg1", TableData("t", ["pixel", "pred_evi"], [["P1", -1.24]])),
        ("severe", "ndvi_row_oriented", TableData("t", ["Variable", "SiteA"], [["NDVI", 1.65]])),
        ("severe", "ndvi_code_py", CodeDocument("bad_ndvi.py", "python", "ndvi = 1.28\n")),
    ]
    for i, (inten, st, obj) in enumerate(veg_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_veg_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 9 Negative non-negative physical quantities
    neg_phys = [
        ("mild", "precip", -0.05),
        ("mild", "precipitation", -2.4),
        ("mild", "runoff", -0.12),
        ("moderate", "streamflow", -1.8),
        ("moderate", "discharge", -5.2),
        ("moderate", "wind_speed", -1.9),
        ("severe", "pm25", -6.5),
        ("severe", "pm10", -14.2),
        ("severe", "soil_moisture", -0.22),
    ]
    for i, (inten, col, bad_val) in enumerate(neg_phys):
        tbl = TableData(f"bad_{col}", ["station", col], [["S1", 12.0], ["S2", bad_val]])
        t0 = time.perf_counter()
        alerts = check_geo004_tabular([tbl], profile=profile)
        _rec(f"GEO004_fault_negphys_{i:02d}", True, inten, f"negative_{col}", alerts, (time.perf_counter() - t0) * 1000.0)

    # 6 Impossible Relative Humidity (RH > 100.5 or < 0)
    rh_faults: list[tuple[str, str, Any]] = [
        ("mild", "rh_gt_100_5", TableData("t", ["station", "RH"], [["S1", 82.0], ["S2", 102.4]])),
        ("mild", "rh_frac_gt_1", TableData("t", ["station", "rh_frac"], [["S1", 1.12]])),
        ("moderate", "rh_negative", TableData("t", ["station", "relative_humidity"], [["S1", -4.5]])),
        ("moderate", "rh_row_oriented", TableData("t", ["Variable", "Obs"], [["RH", 114.0]])),
        ("severe", "rh_135", TableData("t", ["station", "RH (%)"], [["S1", 135.2]])),
        ("severe", "rh_code_m", CodeDocument("bad_rh.m", "matlab", "rh = 115.0;\n")),
    ]
    for i, (inten, st, obj) in enumerate(rh_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_rh_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 5 Negative RMSE / MAE
    err_faults: list[tuple[str, str, Any]] = [
        ("mild", "neg_rmse_col", TableData("t", ["model", "RMSE"], [["LSTM", -0.05]])),
        ("mild", "neg_mae_col", TableData("t", ["model", "MAE"], [["RF", -0.18]])),
        ("moderate", "neg_test_rmse", TableData("t", ["model", "test_rmse"], [["XGB", -1.4]])),
        ("moderate", "neg_mae_row", TableData("t", ["Metric", "GRU"], [["MAE", -0.35]])),
        ("severe", "neg_rmse_code", CodeDocument("bad_rmse.py", "python", "rmse = -0.25\n")),
    ]
    for i, (inten, st, obj) in enumerate(err_faults):
        t0 = time.perf_counter()
        alerts = check_geo004_code(obj, profile=profile) if isinstance(obj, CodeDocument) else check_geo004_tabular([obj], profile=profile)
        _rec(f"GEO004_fault_err_{i:02d}", True, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # 7 Exact continuous train/test feature-vector clones
    clone_specs = [("mild", 3), ("mild", 4), ("moderate", 8), ("moderate", 12), ("moderate", 16), ("severe", 22), ("severe", 28)]
    for i, (inten, k_cl) in enumerate(clone_specs):
        X_tr = _make_env_matrix(rng, 90, d=6)
        X_te = _make_env_matrix(rng, 40, d=6)
        X_te[:k_cl] = X_tr[:k_cl] + rng.uniform(-1e-11, 1e-11, size=(k_cl, 6))
        hdrs = ["f_temp", "f_anom", "f_flux", "f_elev", "f_spei", "f_slope"]
        if i % 2 == 0:
            tbls = [TableData("train_env", hdrs, X_tr.tolist()), TableData("test_env", hdrs, X_te.tolist())]
        else:
            rows = [[*X_tr[r].tolist(), "train"] for r in range(90)] + [[*X_te[r].tolist(), "test"] for r in range(40)]
            tbls = [TableData("env_split", hdrs + ["split"], rows)]
        t0 = time.perf_counter()
        alerts = check_geo004_tabular(tbls, profile=profile)
        _rec(f"GEO004_fault_clone_{i:02d}", True, inten, "exact_train_test_clones", alerts, (time.perf_counter() - t0) * 1000.0)

    return records


def _summarize(mod_name: str, recs: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(1 for r in recs if r["ground_truth_faulty"] and r["predicted_faulty"])
    fp = sum(1 for r in recs if (not r["ground_truth_faulty"]) and r["predicted_faulty"])
    tn = sum(1 for r in recs if (not r["ground_truth_faulty"]) and (not r["predicted_faulty"]))
    fn = sum(1 for r in recs if r["ground_truth_faulty"] and (not r["predicted_faulty"]))

    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    rts = [r["runtime_ms"] for r in recs]

    by_intensity: dict[str, dict[str, Any]] = {}
    for inten in ("mild", "moderate", "severe"):
        sub = [r for r in recs if r["intensity"] == inten]
        det = sum(1 for r in sub if r["predicted_faulty"])
        by_intensity[inten] = {
            "n": len(sub),
            "detected": det,
            "sensitivity": round(det / len(sub), 4) if sub else None,
        }

    return {
        "module": mod_name,
        "n_cases": len(recs),
        "n_clean": tn + fp,
        "n_faulty": tp + fn,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "median_runtime_ms": round(float(np.median(rts)), 4),
        "p95_runtime_ms": round(float(np.percentile(rts, 95)), 4),
        "mean_runtime_ms": round(float(np.mean(rts)), 4),
        "by_intensity": by_intensity,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    profile = load_profile_by_name("geo_env_ts")
    t_all = time.perf_counter()

    g1 = run_geo001_benchmark(rng)
    g2 = run_geo002_benchmark(rng)
    g3 = run_geo003_benchmark(rng)
    g4 = run_geo004_benchmark(rng, profile)

    all_recs = g1 + g2 + g3 + g4
    summaries = [
        _summarize("GEO-001", g1),
        _summarize("GEO-002", g2),
        _summarize("GEO-003", g3),
        _summarize("GEO-004", g4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "geo_benchmark_results.json"
    csv_path = out_dir / "geo_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_geo_env_ts_400_v1",
        "domain": "geo_env_ts",
        "seed": SEED,
        "total_cases": len(all_recs),
        "total_wall_ms": wall_ms,
        "overall": overall,
        "modules": {s["module"]: s for s in summaries},
        "errors": errors,
        "cases": all_recs,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = [
        "module", "n_cases", "n_clean", "n_faulty", "TP", "FP", "TN", "FN",
        "sensitivity", "specificity", "precision", "f1",
        "median_runtime_ms", "p95_runtime_ms", "mean_runtime_ms",
        "mild_sensitivity", "moderate_sensitivity", "severe_sensitivity",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for s in summaries + [overall]:
            w.writerow(
                {
                    "module": s["module"],
                    "n_cases": s["n_cases"],
                    "n_clean": s["n_clean"],
                    "n_faulty": s["n_faulty"],
                    "TP": s["TP"],
                    "FP": s["FP"],
                    "TN": s["TN"],
                    "FN": s["FN"],
                    "sensitivity": s["sensitivity"],
                    "specificity": s["specificity"],
                    "precision": s["precision"],
                    "f1": s["f1"],
                    "median_runtime_ms": s["median_runtime_ms"],
                    "p95_runtime_ms": s["p95_runtime_ms"],
                    "mean_runtime_ms": s["mean_runtime_ms"],
                    "mild_sensitivity": s["by_intensity"]["mild"]["sensitivity"],
                    "moderate_sensitivity": s["by_intensity"]["moderate"]["sensitivity"],
                    "severe_sensitivity": s["by_intensity"]["severe"]["sensitivity"],
                }
            )

    print(f"SciAudit [geo_env_ts] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
    print(f"{'Rule':<10} {'N':>4} {'TP':>3} {'FP':>3} {'TN':>3} {'FN':>3} {'Prec':>7} {'Rec':>7} {'Spec':>7} {'F1':>7} {'Med(ms)':>8} {'P95(ms)':>8}")
    print("-" * 84)
    for s in summaries + [overall]:
        print(
            f"{s['module']:<10} {s['n_cases']:>4} {s['TP']:>3} {s['FP']:>3} {s['TN']:>3} {s['FN']:>3} "
            f"{s['precision']:>7.4f} {s['sensitivity']:>7.4f} {s['specificity']:>7.4f} {s['f1']:>7.4f} "
            f"{s['median_runtime_ms']:>8.3f} {s['p95_runtime_ms']:>8.3f}"
        )
    if errors:
        print(f"\nMisclassified cases ({len(errors)}):")
        for e in errors:
            print(f"  - {e['case_id']} ({e['subtype']}, gt={e['ground_truth_faulty']}, pred={e['predicted_faulty']}, rules={e['rule_ids']})")
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")

    if overall["FP"] > 0 or overall["f1"] < 0.99:
        sys.exit(1)


if __name__ == "__main__":
    main()
