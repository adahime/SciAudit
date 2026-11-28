"""Comprehensive unit & integration tests for Discipline #4 (`geo_env_ts`).

Covers:
  - Declarative `geo_env_ts.yaml` axiom card loading & zero heavy dependencies
  - Repo DNA Auto-Profiler routing & ZERO cross-talk (Python, R `.R`/`.Rmd`, MATLAB `.m`,
    conditional `statsmodels`/`pywt`/`arch` & `.tif`/`.tiff`/`.hdf`, isolation from
    `clinical`, `materials_chem`, `omics_bio`, and `general_ml`, plus hybrid suppression)
  - GEO-001: Spatial autocorrelation / unblocked splits (Python AST, R `.R`/`.Rmd`, MATLAB `.m`,
    tabular overlapping station/site/tile IDs, near-duplicate `(lat, lon) <= 1e-4 deg`,
    chronological multi-station forecast zero-FP guard, pure GIS/plot zero-FP guard)
  - GEO-002 (P0 CRITICAL): Pre-split VMD/EMD/EEMD/CEEMDAN/wavedec/STL/seasonal_decompose/
    savgol_filter/filtfilt/rolling(center=True), shuffled TS splits, pre-split full-timeline
    scalers/interpolate/bfill, future lag `shift(-k)` in X, tabular temporal overlap, and
    strict zero-FP guards (causal rolling VMD, shuffle=False, TimeSeriesSplit, target shift, plots)
  - GEO-003 (P0 CRITICAL): Test-set early stopping, `eval_set`/`validation_data`/`ValidationData`,
    val=test aliasing, test-gated checkpoints (`best_test_rmse`/`mae`/`nse`/`kge`/`r2`) across
    Python/R/MATLAB, plus zero-FP validation-gated logging
  - GEO-004 (P0 CRITICAL): Physical/hydrological axioms (`NSE`/`KGE`/`R² > 1.0001`, `NDVI`/`EVI`
    outside `[-1.01, 1.01]`, negative precip/runoff/streamflow/wind_speed/pm25/pm10, `RH > 100.5`
    or `< 0`, negative RMSE/MAE, exact train/test clones) + strict signed-column exemptions +
    always-on `STAT-006`
  - End-to-end `audit_directory(..., profiles="auto")` & CLI `python -m sciaudit scan`
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from sciaudit import (
    CodeDocument,
    TableData,
    audit_directory,
    audit_table_stats,
    discover_builtin_profiles,
    list_registered_domains,
    profile_directory,
    read_code_file,
)
from sciaudit.domains.geo_env_ts import (
    audit_geo_split_tables,
    check_geo001_code,
    check_geo001_tabular,
    check_geo002_code,
    check_geo002_tabular,
    check_geo003_code,
    check_geo004_code,
    check_geo004_tabular,
)
from sciaudit.io_utils import write_xlsx


class TestGeoProfileAndAutoProfilerZeroCrossTalk(unittest.TestCase):
    def test_geo_profile_yaml_loads_all_required_axioms(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("geo_env_ts", profiles)
        p = profiles["geo_env_ts"]
        self.assertEqual(p.domain_plugin, "geo_env_ts")
        for imp in (
            "rasterio", "geopandas", "xarray", "netCDF4", "cartopy", "pyproj", "shapely",
            "fiona", "rioxarray", "geemap", "satpy", "metpy", "PyEMD", "EMD", "vmdpy",
            "prophet", "darts", "sktime", "tsfresh", "pmdarima", "hydroeval", "spotpy",
            "sf", "terra", "raster", "sp", "blockCV", "spatialsample", "forecast", "tseries", "cdsapi",
        ):
            self.assertIn(imp, p.detect_imports)
        for cimp in ("statsmodels", "pywt", "arch"):
            self.assertIn(cimp, p.conditional_imports)
        for ext in (".nc", ".nc4", ".grib", ".grib2", ".shp", ".geojson", ".gpkg", ".he5", ".tif", ".tiff", ".hdf"):
            self.assertIn(ext, p.detect_extensions)
        cond_exts = p.extra.get("conditional_extensions", {})
        for cext in (".tif", ".tiff", ".hdf"):
            self.assertIn(cext, cond_exts)
        for col in (
            "station_id", "site_id", "gauge_id", "basin_id", "watershed_id", "catchment_id",
            "tile_id", "plot_id", "grid_id", "location_id", "sensor_id", "buoy_id",
            "latitude", "longitude", "ndvi", "evi", "precipitation", "runoff", "streamflow",
            "discharge", "pm25", "pm10", "aqi", "soil_moisture", "nse", "kge",
        ):
            self.assertIn(col, p.detect_columns)
        for gk in ("station_id", "site_id", "gauge_id", "basin_id", "watershed_id", "catchment_id", "tile_id", "buoy_id"):
            self.assertIn(gk, p.group_keys)
        for sc in (
            "temperature", "temp", "t2m", "sst", "anomaly", "flux", "nee", "gpp",
            "elevation", "altitude", "dem", "lat", "lon", "latitude", "longitude",
            "spei", "spi", "pdsi", "enso", "oni", "nao", "bias", "residual", "diff", "trend", "slope",
        ):
            self.assertIn(sc, p.signed_unbounded_columns)
        self.assertGreaterEqual(len(p.suppress_rules), 2)

    def test_auto_profiler_routing_and_zero_crosstalk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Pure Python Geo/RS/TS repo -> strictly ["geo_env_ts"]
            py_geo = root / "pure_py_geo"
            py_geo.mkdir()
            (py_geo / "hydro_vmd.py").write_text(
                "import xarray as xr\nfrom vmdpy import VMD\nimport hydroeval as he\n",
                encoding="utf-8",
            )
            (py_geo / "sentinel.tif").write_bytes(b"TIFF_STUB")
            det_py = profile_directory(py_geo)
            self.assertEqual(det_py.active_profiles, ["geo_env_ts"])
            self.assertIn(".tif", det_py.evidence["geo_env_ts"]["extensions"])

            # 2. Pure R `.R` & `.Rmd` geospatial repo -> strictly ["geo_env_ts"]
            r_geo = root / "pure_r_geo"
            r_geo.mkdir()
            (r_geo / "spatial_cv.R").write_text(
                "library(sf)\nlibrary(terra)\nlibrary(blockCV)\nlibrary(forecast)\n",
                encoding="utf-8",
            )
            det_r = profile_directory(r_geo)
            self.assertEqual(det_r.active_profiles, ["geo_env_ts"])

            rmd_geo = root / "pure_rmd_geo"
            rmd_geo.mkdir()
            (rmd_geo / "hydro.Rmd").write_text(
                "---\ntitle: 'Streamflow Forecasting'\n---\n\n"
                "```{r setup}\nlibrary(spatialsample)\nlibrary(tseries)\n```\n",
                encoding="utf-8",
            )
            det_rmd = profile_directory(rmd_geo)
            self.assertEqual(det_rmd.active_profiles, ["geo_env_ts"])

            # 3. Pure MATLAB `.m` hydrology/RS repo -> activates geo_env_ts
            m_geo = root / "pure_m_geo"
            m_geo.mkdir()
            (m_geo / "vmd_hydro.m").write_text(
                "data = readtable('basins.csv');\n"
                "y = data.streamflow;\n"
                "[imf, res] = vmd(y, 'NumIMFs', 5);\n"
                "nse = 1 - sum((obs - pred).^2) / sum((obs - mean(obs)).^2);\n",
                encoding="utf-8",
            )
            det_m = profile_directory(m_geo)
            self.assertEqual(det_m.active_profiles, ["geo_env_ts"])

            # 4. Conditional statsmodels/pywt WITH geo/TS tokens -> activates geo_env_ts
            cond_yes = root / "cond_geo_yes"
            cond_yes.mkdir()
            (cond_yes / "wavelet_forecast.py").write_text(
                "import pywt\nimport statsmodels.api as sm\n# streamflow drought forecasting\nstreamflow = load_data()\n",
                encoding="utf-8",
            )
            det_cy = profile_directory(cond_yes)
            self.assertEqual(det_cy.active_profiles, ["geo_env_ts"])

            # 5. Pure clinical repo WITH statsmodels, site_id, discharge, and pathology .tif -> strictly ["clinical"]!
            clin_dir = root / "pure_clinical"
            clin_dir.mkdir()
            (clin_dir / "cox.py").write_text(
                "from lifelines import CoxPHFitter\nimport statsmodels.api as sm\n",
                encoding="utf-8",
            )
            (clin_dir / "cohort.csv").write_text(
                "patient_id,site_id,discharge,egfr,creatinine\nP1,H1,1,70,1.0\n",
                encoding="utf-8",
            )
            (clin_dir / "wsi_slide.tif").write_bytes(b"PATHOLOGY_TIF")
            det_clin = profile_directory(clin_dir)
            self.assertEqual(det_clin.active_profiles, ["clinical"])
            self.assertNotIn("geo_env_ts", det_clin.active_profiles)

            # 6. Pure materials_chem repo WITH pywt spectroscopy & .hdf model weights -> strictly ["materials_chem"]!
            mat_dir = root / "pure_matchem"
            mat_dir.mkdir()
            (mat_dir / "xrd.py").write_text(
                "import pymatgen\nimport pywt\n# XRD diffraction denoising\n",
                encoding="utf-8",
            )
            (mat_dir / "weights.hdf").write_bytes(b"HDF_WEIGHTS")
            det_mat = profile_directory(mat_dir)
            self.assertEqual(det_mat.active_profiles, ["materials_chem"])
            self.assertNotIn("geo_env_ts", det_mat.active_profiles)

            # 7. Pure omics_bio repo WITH statsmodels & .tiff microscopy -> strictly ["omics_bio"]!
            om_dir = root / "pure_omics"
            om_dir.mkdir()
            (om_dir / "sc.py").write_text(
                "import scanpy as sc\nimport statsmodels.stats.multitest as smm\n",
                encoding="utf-8",
            )
            (om_dir / "ihc.tiff").write_bytes(b"MICR_TIFF")
            det_om = profile_directory(om_dir)
            self.assertEqual(det_om.active_profiles, ["omics_bio"])
            self.assertNotIn("geo_env_ts", det_om.active_profiles)

            # 8. Generic ML repo with un-contextualized statsmodels/pywt/arch + .tif/.hdf -> strictly ["general_ml"]!
            gen_dir = root / "generic_ml"
            gen_dir.mkdir()
            (gen_dir / "model.py").write_text(
                "import statsmodels.api as sm\nimport pywt\nimport arch\nx = [1, 2, 3]\n",
                encoding="utf-8",
            )
            (gen_dir / "img.tif").write_bytes(b"TIF")
            (gen_dir / "model.hdf").write_bytes(b"HDF")
            det_gen = profile_directory(gen_dir)
            self.assertEqual(det_gen.active_profiles, ["general_ml"])


class TestGeoRulesMultiLanguageAndTabular(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = discover_builtin_profiles()["geo_env_ts"]

    def test_geo001_spatial_overlap_coords_python_r_rmd_matlab(self) -> None:
        # 1. Tabular overlapping station_id & near-duplicate (lat, lon) <= 1e-4 deg
        tr = TableData(
            "train",
            ["station_id", "latitude", "longitude", "ndvi"],
            [["ST_01", 34.052200, -118.243700, 0.42], ["ST_02", 36.169900, -115.139800, 0.18]],
        )
        te = TableData(
            "test",
            ["station_id", "latitude", "longitude", "ndvi"],
            [["ST_02", 36.169930, -115.139820, 0.21], ["ST_03", 40.712800, -74.006000, 0.55]],
        )
        alerts_tab = audit_geo_split_tables(tr, te)
        ltypes = {a.evidence.get("leakage_type") for a in alerts_tab if a.rule_id == "GEO-001"}
        self.assertIn("spatial_group_overlap", ltypes)
        self.assertIn("near_duplicate_coordinates", ltypes)

        # Clean strictly chronological multi-station forecast MUST emit 0 GEO-001 alerts!
        tr_c = TableData(
            "train",
            ["station_id", "date", "latitude", "longitude", "streamflow"],
            [["ST_01", "2015-01-01", 34.05, -118.24, 22.0], ["ST_01", "2016-01-01", 34.05, -118.24, 25.0]],
        )
        te_c = TableData(
            "test",
            ["station_id", "date", "latitude", "longitude", "streamflow"],
            [["ST_01", "2019-01-01", 34.05, -118.24, 28.0], ["ST_01", "2020-01-01", 34.05, -118.24, 30.0]],
        )
        self.assertEqual(audit_geo_split_tables(tr_c, te_c), [])

        # 2. Python P0 stratify=station_id vs clean GroupKFold & pure GIS plot
        bad_py = CodeDocument(
            "bad.py",
            "python",
            "import geopandas as gpd\nfrom sklearn.model_selection import train_test_split\n"
            "X_tr, X_te = train_test_split(X, stratify=gdf['station_id'], test_size=0.2)\n",
        )
        a_bad = check_geo001_code(bad_py)
        self.assertTrue(any(a.rule_id == "GEO-001" and a.priority == "P0" for a in a_bad))

        pure_gis = CodeDocument(
            "map.py",
            "python",
            "import rasterio\nimport geopandas as gpd\ngdf = gpd.read_file('basins.shp')\ngdf.plot()\n",
        )
        self.assertEqual(check_geo001_code(pure_gis), [])

        # 3. R Markdown `.Rmd` exact 1-based line number preservation
        with tempfile.TemporaryDirectory() as tmp:
            rmd = Path(tmp) / "spatial_leak.Rmd"
            rmd.write_text(
                "---\n"                                                  # line 1
                "title: Spatial ML\n"                                    # line 2
                "---\n"                                                  # line 3
                "Prose text.\n"                                          # line 4
                "```{r model}\n"                                         # line 5
                "library(sf)\n"                                          # line 6
                "library(caret)\n"                                       # line 7
                "pts <- st_read('landslides.shp')\n"                     # line 8
                "idx <- createDataPartition(pts$label, p = 0.8)\n"       # line 9
                "```\n",                                                 # line 10
                encoding="utf-8",
            )
            doc_rmd = read_code_file(rmd)
            self.assertEqual(doc_rmd.language, "r")
            a_rmd = check_geo001_code(doc_rmd)
            self.assertEqual(len(a_rmd), 1)
            self.assertEqual(a_rmd[0].location, "line 9")

        # 4. MATLAB `.m` cvpartition with transpose & comments
        bad_m = CodeDocument(
            "spatial.m",
            "matlab",
            "% Remote sensing classification\n"
            "A = readgeoraster('sentinel2.tif');\n"
            "X = X'; % matrix transpose must not confuse comment stripper!\n"
            "cv = cvpartition(size(X, 1), 'HoldOut', 0.2);\n"
            "mdl = fitcensemble(X(cv.training,:), y(cv.training));\n",
        )
        a_m = check_geo001_code(bad_m)
        self.assertTrue(any(a.rule_id == "GEO-001" and a.evidence.get("language") == "matlab" for a in a_m))

    def test_geo002_presplit_decomp_shuffled_ts_future_shift_and_clean_controls(self) -> None:
        # 1. Pre-split VMD + shuffled split + shift(-1) into X
        bad_py = CodeDocument(
            "vmd_lstm.py",
            "python",
            "from vmdpy import VMD\nfrom sklearn.model_selection import train_test_split\n"
            "u, _, _ = VMD(df['streamflow'].values, 2000, 0, 5, 0, 1, 1e-7)\n"
            "df['precip_lead1'] = df['precip'].shift(-1)\n"
            "X_tr, X_te, y_tr, y_te = train_test_split(u.T, df['streamflow'], test_size=0.2)\n",
        )
        a_py = check_geo002_code(bad_py)
        ltypes = {a.evidence.get("leakage_type") for a in a_py if a.rule_id == "GEO-002"}
        self.assertIn("presplit_signal_decomposition", ltypes)
        self.assertIn("future_shift_in_features", ltypes)
        self.assertIn("shuffled_temporal_split", ltypes)
        self.assertTrue(all(a.priority == "P0" for a in a_py))

        # 2. Clean causal rolling VMD + shuffle=False + target shift(-1) + descriptive plot -> ZERO FP!
        clean_py = CodeDocument(
            "clean_ts.py",
            "python",
            "from vmdpy import VMD\nfrom sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import MinMaxScaler\n"
            "df['lag_1'] = df['streamflow'].shift(1)\n"
            "df['target'] = df['streamflow'].shift(-1)\n"
            "X_train, X_test, y_train, y_test = train_test_split(df[['lag_1']], df['target'], test_size=0.2, shuffle=False)\n"
            "sc = MinMaxScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)\n"
            "for t in range(len(X_train), len(series)):\n"
            "    u_t, _, _ = VMD(series[:t], 2000, 0, 5, 0, 1, 1e-7)\n",
        )
        self.assertEqual(check_geo002_code(clean_py), [])

        # 3. Clean MATLAB MathWorks LSTM post-split normalization -> ZERO FP!
        clean_m = CodeDocument(
            "clean_lstm.m",
            "matlab",
            "numTimeStepsTrain = floor(0.8 * numel(data));\n"
            "dataTrain = data(1:numTimeStepsTrain);\n"
            "dataTest = data(numTimeStepsTrain+1:end);\n"
            "mu = mean(dataTrain); sig = std(dataTrain);\n"
            "dataTrainStd = (dataTrain - mu) / sig;\n"
            "dataTestStd = (dataTest - mu) / sig;\n"
            "net = trainNetwork(XTrain, YTrain, layers, options);\n",
        )
        self.assertEqual(check_geo002_code(clean_m), [])

        # 4. Tabular temporal overlap vs clean spatial holdout
        tr_bad = TableData("ts_train", ["date", "pm25"], [["2018-01-01", 20.0], ["2021-06-01", 35.0]])
        te_bad = TableData("ts_test", ["date", "pm25"], [["2020-01-01", 25.0], ["2022-01-01", 30.0]])
        self.assertTrue(any(a.rule_id == "GEO-002" and a.priority == "P0" for a in check_geo002_tabular([tr_bad, te_bad])))

    def test_geo003_test_early_stopping_and_clean_val_logging(self) -> None:
        bad_py = CodeDocument(
            "es_bad.py",
            "python",
            "best_test_nse = -1e9\n"
            "for ep in range(50):\n"
            "    test_nse = compute_nse(y_test, model(X_test))\n"
            "    if test_nse > best_test_nse:\n"
            "        best_test_nse = test_nse\n"
            "        torch.save(model.state_dict(), 'best_hydro.pt')\n",
        )
        self.assertTrue(any(a.rule_id == "GEO-003" and a.priority == "P0" for a in check_geo003_code(bad_py)))

        clean_py = CodeDocument(
            "es_clean.py",
            "python",
            "best_val_nse = -1e9\n"
            "for ep in range(50):\n"
            "    val_nse = compute_nse(y_val, model(X_val))\n"
            "    test_nse = compute_nse(y_test, model(X_test))\n"
            "    if val_nse > best_val_nse:\n"
            "        best_val_nse = val_nse\n"
            "        reported_test_nse = test_nse\n"
            "        torch.save(model.state_dict(), 'best_hydro.pt')\n",
        )
        self.assertEqual(check_geo003_code(clean_py), [])

        bad_m = CodeDocument(
            "es_bad.m",
            "matlab",
            "options = trainingOptions('adam', 'ValidationData', {XTest, YTest}, 'ValidationPatience', 10);\n",
        )
        self.assertTrue(any(a.rule_id == "GEO-003" and a.priority == "P0" for a in check_geo003_code(bad_m)))

    def test_geo004_physical_axioms_signed_exemptions_clones_and_stat006(self) -> None:
        bad_tbl = TableData(
            "hydro_corrupt",
            ["basin", "NSE", "KGE", "R²", "NDVI", "precip", "RH", "RMSE"],
            [["B1", 1.07, 1.12, 1.05, 1.35, -2.5, 114.0, -0.15]],
        )
        alerts = check_geo004_tabular([bad_tbl], profile=self.profile)
        vtypes = {a.evidence.get("violation_type") for a in alerts if a.rule_id == "GEO-004"}
        self.assertEqual(vtypes, {"nse", "kge", "r2", "ndvi_evi", "nonneg_physical", "rh", "nonneg_error"})

        # Signed columns & valid negative NSE/KGE/NDVI MUST emit 0 alerts!
        clean_tbl = TableData(
            "climate_valid",
            ["station", "temperature", "t2m", "anomaly", "flux", "nee", "elevation", "spei", "spi", "pdsi", "bias", "NSE", "KGE", "NDVI", "precip", "RH"],
            [["S1", -35.2, -18.0, -2.4, -5.1, -3.2, -86.0, -2.5, -1.9, -3.8, -0.7, -0.35, -0.10, -0.82, 0.0, 0.0]],
        )
        self.assertEqual(check_geo004_tabular([clean_tbl], profile=self.profile), [])

        # Exact continuous feature clones
        rng = np.random.default_rng(42)
        X_tr = rng.normal(10.0, 3.0, (60, 6))
        X_te = rng.normal(10.0, 3.0, (25, 6))
        X_te[:5] = X_tr[:5]
        hdrs = ["f_t2m", "f_anom", "f_flux", "f_elev", "f_spei", "f_slope"]
        clone_alerts = check_geo004_tabular(
            [TableData("train_env", hdrs, X_tr.tolist()), TableData("test_env", hdrs, X_te.tolist())],
            profile=self.profile,
        )
        self.assertTrue(any(a.rule_id == "GEO-004" and a.evidence.get("violation_type") == "exact_train_test_clones" for a in clone_alerts))

        # STAT-006 ALWAYS-ON even under geo_env_ts profile!
        bad_stat = TableData("trend_p", ["station", "slope", "p_value"], [["S1", -0.12, -0.02], ["S2", 0.08, 0.04], ["S3", 0.01, 0.50]])
        st_alerts, _ = audit_table_stats(
            bad_stat,
            suppress_rules=self.profile.suppress_rules,
            signed_unbounded_columns=self.profile.signed_unbounded_columns,
        )
        self.assertTrue(any(a.rule_id == "STAT-006" and a.priority == "P0" for a in st_alerts))

    def test_end_to_end_clean_and_faulty_geo_repos_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Clean hybrid clinical + geo repo with abs() MAE/flux + signed climate table -> ZERO alerts!
            clean_repo = root / "clean_geo_repo"
            clean_repo.mkdir()
            (clean_repo / "hydro.py").write_text(
                "import numpy as np\n"
                "import xarray as xr\n"
                "from lifelines import KaplanMeierFitter\n"
                "from sklearn.model_selection import GroupKFold\n"
                "from sklearn.pipeline import make_pipeline\n"
                "from sklearn.preprocessing import StandardScaler\n"
                "from sklearn.linear_model import Ridge\n"
                "gkf = GroupKFold(n_splits=5)\n"
                "pipe = make_pipeline(StandardScaler(), Ridge())\n"
                "for tr, te in gkf.split(X, y, groups=basins):\n"
                "    pipe.fit(X[tr], y[tr])\n"
                "    mae = float(np.mean(np.abs(y[te] - pipe.predict(X[te]))))\n"
                "    flux_mag = np.abs(nee_flux)\n",
                encoding="utf-8",
            )
            (clean_repo / "climate_summary.csv").write_text(
                "station_id,temperature,anomaly,spei,NSE,KGE,NDVI,precip,RH\n"
                "ST1,-24.5,-1.8,-2.2,-0.15,0.78,-0.45,0.0,85.2\n"
                "ST2,18.2,0.9,1.1,0.88,0.91,0.76,12.4,62.0\n",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_repo, profiles="auto")
            self.assertIn("geo_env_ts", rep_clean.active_profiles)
            self.assertEqual(rep_clean.alerts, [], f"Unexpected FPs on clean geo repo: {[a.to_dict() for a in rep_clean.alerts]}")

            # 2. Faulty multi-language geo repo via CLI `python -m sciaudit scan --profiles auto`
            bad_repo = root / "faulty_geo_repo"
            bad_repo.mkdir()
            (bad_repo / "vmd_hydro.py").write_text(
                "import geopandas as gpd\n"
                "from vmdpy import VMD\n"
                "from sklearn.model_selection import train_test_split\n"
                "u, _, _ = VMD(df['streamflow'].values, 2000, 0, 5, 0, 1, 1e-7)\n"
                "X_train, X_test, y_train, y_test = train_test_split(u.T, df['streamflow'], test_size=0.2)\n"
                "xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=20)\n",
                encoding="utf-8",
            )
            write_xlsx(
                bad_repo / "hydro_audit.xlsx",
                {
                    "Metrics": [["basin", "NSE", "KGE", "NDVI", "RH"], ["B1", 1.12, 1.05, 1.32, 118.0]],
                },
            )
            out_json = root / "geo_report.json"
            proc = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(bad_repo), "--profiles", "auto", "--out", str(out_json)],
                cwd=str(Path(__file__).resolve().parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertIn(proc.returncode, (0, 2), msg=proc.stderr)
            self.assertTrue(out_json.is_file())
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("geo_env_ts", payload["active_profiles"])
            rids = {a["rule_id"] for a in payload["alerts"]}
            self.assertTrue({"GEO-001", "GEO-002", "GEO-003", "GEO-004"}.issubset(rids), f"Missing rules: {rids}")
            self.assertIn("geo_env_ts", list_registered_domains())


class TestGeoV041RecallBoostUpgrades(unittest.TestCase):
    """Regression & tricky-clean zero-FP tests for v0.4.1 recall upgrades (synthetic spatial linkage, R CV, and HPO patterns)."""

    def test_upgrade1_repo_tabular_to_code_spatial_linkage_spatial_case_a_and_clean_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1A. Synthetic GIS repeated-site pattern: Raw_data.csv has GIS WGS84 X,Y with repeated sites; CNN_model.py reads CSV
            #     and runs ungrouped train_test_split WITHOUT spelling lat/lon in Python -> P0 CRITICAL GEO-001!
            repo_soc = root / "synthetic_geo_soc"
            repo_soc.mkdir()
            rows = ["X,Y,SOCD (MgC/ha)"]
            for k in range(25):
                rows.append(f"{120.1234 + k * 0.15:.6f},{42.2345 + k * 0.12:.6f},{30.0 + k:.2f}")
            # Add exact repeated coordinate longitudinal rows
            rows.append("120.700000,42.916700,48.10")
            rows.append("120.700000,42.916700,51.20")
            rows.append("124.800000,43.500000,62.30")
            rows.append("124.800000,43.500000,64.80")
            (repo_soc / "Raw_data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            (repo_soc / "CNN_model.py").write_text(
                "import pandas as pd\n"
                "from sklearn.model_selection import train_test_split\n"
                "df = pd.read_csv('Data.csv')\n"
                "train_idx, test_idx = train_test_split(range(len(df)), test_size=0.2, random_state=42)\n",
                encoding="utf-8",
            )
            rep_soc = audit_directory(repo_soc, profiles=["geo_env_ts"])
            g1_soc = [a for a in rep_soc.alerts if a.rule_id == "GEO-001"]
            self.assertEqual(len(g1_soc), 1)
            self.assertEqual(g1_soc[0].priority, "P0")
            self.assertEqual(g1_soc[0].severity, "CRITICAL")
            self.assertTrue(g1_soc[0].evidence["repo_spatial_tables"]["has_repeated_coords"])

            # 1B. Lat/Lon repeated coordinates linked to Python KFold, R createDataPartition, MATLAB cvpartition -> P0!
            repo_multi = root / "multi_lang_repeat_coords"
            repo_multi.mkdir()
            (repo_multi / "samples.csv").write_text(
                "Lat,Lon,target\n"
                "34.123456,-118.234567,10.1\n"
                "34.123456,-118.234567,11.4\n"
                "36.543210,-115.654321,8.2\n"
                "40.712800,-74.006000,15.3\n",
                encoding="utf-8",
            )
            (repo_multi / "train_kf.py").write_text(
                "import pandas as pd\nfrom sklearn.model_selection import KFold\n"
                "df = pd.read_csv('samples.csv')\nkf = KFold(n_splits=5, shuffle=True)\n",
                encoding="utf-8",
            )
            (repo_multi / "train_r.R").write_text(
                "library(caret)\ndf <- read.csv('samples.csv')\n"
                "idx <- createDataPartition(df$target, p = 0.8, list = FALSE)\n",
                encoding="utf-8",
            )
            (repo_multi / "train_m.m").write_text(
                "tbl = readtable('samples.csv');\n"
                "cv = cvpartition(height(tbl), 'HoldOut', 0.2);\n"
                "mdl = fitrensemble(tbl(cv.training,:), 'target');\n",
                encoding="utf-8",
            )
            rep_multi = audit_directory(repo_multi, profiles=["geo_env_ts"])
            g1_by_lang = {a.evidence.get("language"): a for a in rep_multi.alerts if a.rule_id == "GEO-001"}
            self.assertEqual(set(g1_by_lang.keys()), {"python", "r", "matlab"})
            for lang, alert in g1_by_lang.items():
                self.assertEqual(alert.priority, "P0", f"Expected P0 for {lang}")

            # 1C. Spatial coords present WITHOUT repeated coordinates -> P1 HIGH (NOT P0!)
            repo_unique = root / "unique_coords_p1"
            repo_unique.mkdir()
            (repo_unique / "points.csv").write_text(
                "latitude,longitude,target\n"
                "30.10,-100.10,1.2\n"
                "32.50,-98.40,2.3\n"
                "35.80,-95.20,3.1\n"
                "38.90,-90.70,4.5\n",
                encoding="utf-8",
            )
            (repo_unique / "model.py").write_text(
                "import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
                "df = pd.read_csv('points.csv')\nX_tr, X_te = train_test_split(df[['target']], test_size=0.2)\n",
                encoding="utf-8",
            )
            rep_u = audit_directory(repo_unique, profiles=["geo_env_ts"])
            g1_u = [a for a in rep_u.alerts if a.rule_id == "GEO-001"]
            self.assertEqual(len(g1_u), 1)
            self.assertEqual(g1_u[0].priority, "P1")
            self.assertEqual(g1_u[0].severity, "HIGH")

            # 1D. Tricky-clean guards: GroupKFold / shuffle=False / non-tabular script / generic ML X,y -> ZERO GEO-001!
            repo_clean = root / "clean_linked_guards"
            repo_clean.mkdir()
            (repo_clean / "Raw_data.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            (repo_clean / "clean_gkf.py").write_text(
                "import pandas as pd\nfrom sklearn.model_selection import GroupKFold\n"
                "df = pd.read_csv('Raw_data.csv')\ngkf = GroupKFold(n_splits=5)\n",
                encoding="utf-8",
            )
            (repo_clean / "clean_chrono.py").write_text(
                "import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
                "df = pd.read_csv('Raw_data.csv')\nX_tr, X_te = train_test_split(df, test_size=0.2, shuffle=False)\n",
                encoding="utf-8",
            )
            (repo_clean / "clean_no_tabular_read.py").write_text(
                "import numpy as np\nfrom sklearn.model_selection import train_test_split\n"
                "arr = np.arange(100).reshape(50, 2)\nX_tr, X_te = train_test_split(arr, test_size=0.2)\n",
                encoding="utf-8",
            )
            rep_cl = audit_directory(repo_clean, profiles=["geo_env_ts"])
            self.assertEqual([a for a in rep_cl.alerts if a.rule_id == "GEO-001"], [])

            # Generic ML CSV with uppercase X and lowercase y (normalized [0,1]) must NOT trigger GIS (X,Y) linkage
            repo_gen = root / "generic_xy_ml"
            repo_gen.mkdir()
            ml_rows = ["X,y,feat"] + [f"{0.01 * i:.3f},{i % 2},{0.5 + 0.01 * i:.3f}" for i in range(30)]
            (repo_gen / "ml.csv").write_text("\n".join(ml_rows) + "\n", encoding="utf-8")
            (repo_gen / "fit.py").write_text(
                "import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
                "df = pd.read_csv('ml.csv')\nX_tr, X_te = train_test_split(df, test_size=0.2)\n",
                encoding="utf-8",
            )
            rep_gen = audit_directory(repo_gen, profiles=["geo_env_ts"])
            self.assertEqual([a for a in rep_gen.alerts if a.rule_id == "GEO-001"], [])

    def test_upgrade2_r_geo001_xgb_cv_glmnet_caret_r_spatial_case_b_and_clean_guards(self) -> None:
        # 1. Synthetic R spatial water-quality CV pattern: CamelCase StationID/HUC12/ConcAve + xgb.cv(nfold=...) without folds=
        geo_r_cv_doc = CodeDocument(
            "run_xgb_cv.R",
            "r",
            "xgb_cv <- function(sample_data) {\n"
            "  hucs <- unique(substr(sample_data$HUC12, 1, 2))\n"
            "  train_data <- df %>% select(-c('StationID', 'HUC12', 'date'))\n"
            "  y <- as.numeric(log(train_data$ConcAve))\n"
            "  mdcv <- xgb.cv(data = x, label = y, params = param,\n"
            "                 nfold = cv.nfold, nrounds = 500,\n"
            "                 early_stop_round = 20, maximize = FALSE)\n"
            "  best_idx <- which.min(mdcv$evaluation_log$test_rmse_mean)\n"
            "  model <- xgboost(data = x, label = y, nround = best_idx, params = param)\n"
            "}\n",
        )
        a_xgb = check_geo001_code(geo_r_cv_doc)
        self.assertEqual(len(a_xgb), 1)
        self.assertEqual(a_xgb[0].evidence.get("splitter"), "xgb.cv(nfold=...)")
        # MUST NOT false-positive GEO-003 on xgb.cv's internal evaluation_log$test_rmse_mean!
        self.assertEqual(check_geo003_code(geo_r_cv_doc), [])

        # 2. Unrelated post-hoc `stations <- unique(stations$StationID)` loop must NOT blind ungrouped xgb.cv!
        geo_r_full_doc = CodeDocument(
            "run_xgb_complete_model.R",
            "r",
            "mdcv <- xgb.cv(data = x, label = y, nfold = 5, nrounds = 300)\n"
            "stations <- unique(df$StationID)\n"
            "for (st in stations) { print(st) }\n",
        )
        self.assertEqual(len(check_geo001_code(geo_r_full_doc)), 1)

        # 3. Ungrouped cv.glmnet() on gage_id / streamflow / watershed data (no foldid=)
        bad_glmnet = CodeDocument(
            "lasso_wq.R",
            "r",
            "library(glmnet)\n"
            "gage <- df$gage_id\n"
            "fit <- cv.glmnet(x = X_watershed, y = df$water_quality, nfolds = 10)\n",
        )
        a_glm = check_geo001_code(bad_glmnet)
        self.assertEqual(len(a_glm), 1)
        self.assertEqual(a_glm[0].evidence.get("splitter"), "cv.glmnet()")

        # 4. Ungrouped caret::trainControl(method='cv'|'repeatedcv') on SOC / catchment data (no index=)
        bad_caret = CodeDocument(
            "soc_caret.R",
            "r",
            "library(caret)\n"
            "ctrl <- caret::trainControl(method = 'repeatedcv', number = 10, repeats = 3)\n"
            "fit <- caret::train(SOC ~ ., data = soil_organic_carbon_df, method = 'rf', trControl = ctrl)\n",
        )
        a_car = check_geo001_code(bad_caret)
        self.assertEqual(len(a_car), 1)
        self.assertEqual(a_car[0].evidence.get("splitter"), "trainControl(method='repeatedcv')")

        # 5. Strict 0-FP guards: grouped folds=/foldid=/index=, timeslice, or no supervised ML -> ZERO alerts!
        clean_r_cases = [
            "library(xgboost)\n# StationID HUC12\nmdcv <- xgb.cv(data = x, label = y, folds = station_folds, nrounds = 200)\n",
            "library(glmnet)\n# gage_id watershed\nfit <- cv.glmnet(x = X, y = df$streamflow, foldid = station_foldid)\n",
            "library(caret)\n# SiteID catchment\nctrl <- caret::trainControl(method = 'cv', number = 5, index = spatial_folds)\nfit <- caret::train(runoff ~ ., data = df, method = 'rf', trControl = ctrl)\n",
            "library(caret)\n# StationID streamflow\nctrl <- caret::trainControl(method = 'timeslice', initialWindow = 100, horizon = 12)\nfit <- caret::train(streamflow ~ ., data = df, method = 'rf', trControl = ctrl)\n",
            "library(caret)\n# Config helper with StationID HUC12 but NO supervised ML model!\nctrl <- caret::trainControl(method = 'cv', number = 5)\n",
        ]
        for idx_c, src in enumerate(clean_r_cases):
            self.assertEqual(
                check_geo001_code(CodeDocument(f"clean_r_cv_{idx_c}.R", "r", src)),
                [],
                f"Unexpected FP on clean R CV case {idx_c}",
            )

    def test_upgrade3_r_geo003_bare_hpo_loop_spatial_case_a_and_clean_guards(self) -> None:
        # 1. Synthetic R bare HPO loop pattern -> P0 CRITICAL GEO-003 at which.max line!
        geo_r_rf_doc = CodeDocument(
            "RF prediction model.R",
            "r",
            "library(randomForest)\n"                                                # line 1
            "q <- c()\n"                                                             # line 2
            "for (i in 1:80) {\n"                                                    # line 3
            "  set.seed(555)\n"                                                      # line 4
            "  yhh.forest <- randomForest(SOC ~ ., data = train_data, nodesize = i, maxnodes = i)\n"  # line 5
            "  pp <- predict(yhh.forest, test_data[, -1])\n"                         # line 6
            "  R2R2 <- 1 - sum((test_data[, 1] - pp)^2) / sum((test_data[, 1] - mean(test_data[, 1]))^2)\n"  # line 7
            "  q <- c(q, R2R2)\n"                                                    # line 8
            "}\n"                                                                    # line 9
            "n_max <- which.max(as.numeric(q))\n",                                   # line 10
        )
        a_rf = check_geo003_code(geo_r_rf_doc)
        self.assertEqual(len(a_rf), 1)
        self.assertEqual(a_rf[0].priority, "P0")
        self.assertEqual(a_rf[0].severity, "CRITICAL")
        self.assertEqual(a_rf[0].location, "line 10")
        self.assertEqual(a_rf[0].evidence.get("pattern"), "r_hpo_loop_test_selection")

        # 2. Additional models (`ranger`, `gbm`, `svm`) with indexed score vector + `which.min`
        bad_ranger = CodeDocument(
            "ranger_hpo.R",
            "r",
            "library(ranger)\n"
            "rmse_vec <- numeric(10)\n"
            "for (m in 1:10) {\n"
            "  mod <- ranger(y ~ ., data = train_df, mtry = m)\n"
            "  preds <- predict(mod, test_df)$predictions\n"
            "  rmse_vec[m] <- sqrt(mean((test_df$y - preds)^2))\n"
            "}\n"
            "best_m <- which.min(rmse_vec)\n",
        )
        a_rng = check_geo003_code(bad_ranger)
        self.assertTrue(any(a.rule_id == "GEO-003" and a.priority == "P0" for a in a_rng))

        # 3. Strict 0-FP guards: val_data, OOB error, val-selected with test logging, and CV fold loop -> ZERO alerts!
        clean_hpo_cases = [
            (
                "val_data_hpo",
                "val_r2 <- numeric(10)\n"
                "for (m in 1:10) {\n"
                "  mod <- randomForest(y ~ ., data = train_data, mtry = m)\n"
                "  pv <- predict(mod, val_data)\n"
                "  val_r2[m] <- cor(val_data$y, pv)^2\n"
                "}\n"
                "best_m <- which.max(val_r2)\n",
            ),
            (
                "oob_error_hpo",
                "oob_err <- numeric(10)\n"
                "for (m in 1:10) {\n"
                "  mod <- ranger(y ~ ., data = train_data, mtry = m)\n"
                "  oob_err[m] <- mod$prediction.error\n"
                "}\n"
                "best_m <- which.min(oob_err)\n",
            ),
            (
                "val_selected_with_test_logged",
                "val_rmse <- numeric(10)\ntest_rmse <- numeric(10)\n"
                "for (m in 1:10) {\n"
                "  mod <- randomForest(y ~ ., data = train_data, mtry = m)\n"
                "  pv <- predict(mod, valid_df)\n"
                "  pt <- predict(mod, test_df)\n"
                "  val_rmse[m] <- sqrt(mean((valid_df$y - pv)^2))\n"
                "  test_rmse[m] <- sqrt(mean((test_df$y - pt)^2))\n"
                "}\n"
                "best_m <- which.min(val_rmse)\n",
            ),
            (
                "cv_fold_loop_slicing_test_data",
                "cv_r2 <- numeric(5)\n"
                "for (k in 1:5) {\n"
                "  train_data <- df[folds != k, ]\n"
                "  test_data <- df[folds == k, ]\n"
                "  mod <- randomForest(y ~ ., data = train_data)\n"
                "  p <- predict(mod, test_data)\n"
                "  cv_r2[k] <- cor(test_data$y, p)^2\n"
                "}\n"
                "best_fold <- which.max(cv_r2)\n",
            ),
        ]
        for label, src in clean_hpo_cases:
            self.assertEqual(
                check_geo003_code(CodeDocument(f"{label}.R", "r", src)),
                [],
                f"Unexpected GEO-003 FP on clean R case `{label}`",
            )

    def test_upgrade4_auto_profiler_r_matlab_routing_and_zero_crosstalk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. R hydrology/WQ repo (hydroGOF, EGRET, dataRetrieval, HUC12, StationID) -> ["geo_env_ts"]
            r_wq = root / "r_hydro_wq"
            r_wq.mkdir()
            (r_wq / "wq.R").write_text(
                "library(hydroGOF)\nlibrary(EGRET)\nlibrary(dataRetrieval)\n"
                "df <- read.csv('gauges.csv')\nx <- df$StationID; h <- df$HUC12\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(r_wq).active_profiles, ["geo_env_ts"])

            # 2. R legacy RS/climate repo (rgdal, exactextractr, climdex.pcic, geosphere, rasterVis) -> ["geo_env_ts"]
            r_clim = root / "r_climate"
            r_clim.mkdir()
            (r_clim / "clim.R").write_text(
                "library(exactextractr)\nlibrary(climdex.pcic)\nlibrary(geosphere)\nlibrary(rasterVis)\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(r_clim).active_profiles, ["geo_env_ts"])

            # 3. MATLAB-only RS/mapping/CEEMDAN repos -> strictly ["geo_env_ts"]
            for name, m_code in (
                ("m_ncread", "sst = ncread('ersst.nc', 'sst');\n"),
                ("m_readgeoraster", "A = readgeoraster('dem.tif');\n"),
                ("m_m_map", "m_proj('mercator');\nm_coast('patch', [0.7 0.7 0.7]);\n% m_map plot\n"),
                ("m_ceemdan", "imfs = ceemdan(y, 0.2, 500, 5000);\n"),
            ):
                d = root / name
                d.mkdir()
                (d / "run.m").write_text(m_code, encoding="utf-8")
                self.assertEqual(
                    profile_directory(d).active_profiles,
                    ["geo_env_ts"],
                    f"Expected geo_env_ts routing for {name}",
                )

            # 4. ZERO cross-talk: clinical CDISC SITEID, generic MATLAB, EEG MATLAB, finance zoo/xts!
            clin_cdisc = root / "clin_cdisc"
            clin_cdisc.mkdir()
            (clin_cdisc / "surv.R").write_text("library(survival)\ndf <- read.csv('adsl.csv')\n", encoding="utf-8")
            (clin_cdisc / "adsl.csv").write_text("USUBJID,SITEID,AGE,OS_MONTHS\nS1,H01,64,18.2\n", encoding="utf-8")
            self.assertEqual(profile_directory(clin_cdisc).active_profiles, ["clinical"])

            gen_m = root / "generic_matlab"
            gen_m.mkdir()
            (gen_m / "sim.m").write_text("x = linspace(0, 10, 500);\ny = sin(x) + 0.1*randn(size(x));\nplot(x, y);\n", encoding="utf-8")
            self.assertEqual(profile_directory(gen_m).active_profiles, ["general_ml"])

            eeg_m = root / "eeg_matlab"
            eeg_m.mkdir()
            (eeg_m / "preproc.m").write_text("eeglab;\nEEG = pop_loadset('sub01.set');\nEEG = pop_runica(EEG);\n", encoding="utf-8")
            self.assertEqual(profile_directory(eeg_m).active_profiles, ["neuro_psych_econ"])

            fin_r = root / "finance_zoo"
            fin_r.mkdir()
            (fin_r / "returns.R").write_text("library(zoo)\nlibrary(xts)\nret <- diff(log(close_price))\n", encoding="utf-8")
            self.assertNotIn("geo_env_ts", profile_directory(fin_r).active_profiles)


if __name__ == "__main__":
    unittest.main()
