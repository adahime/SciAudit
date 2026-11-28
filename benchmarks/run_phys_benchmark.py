"""400-Case Deterministic Synthetic Fault-Injection Benchmark for `physics_compmath`.

Generates 400 realistic Physics, Astrophysics, Quantum Computing/QML, Molecular
Dynamics & Computational Mathematics audit cases (100 per rule `PHY-001`..`PHY-004`:
50 tricky realistic clean negative controls + 50 mild/moderate/severe faults)
with fixed `seed=2026`.

Zero heavy dependencies: Python stdlib + NumPy + `sciaudit` ONLY.

Outputs:
  - benchmarks/phys_benchmark_results.json
  - benchmarks/phys_benchmark_summary.csv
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

from sciaudit.domains.physics_compmath import (  # noqa: E402
    _build_repo_phys_tables_ctx,
    audit_phys_split_tables,
    check_phy001_code,
    check_phy001_tabular,
    check_phy002_code,
    check_phy003_code,
    check_phy003_tabular,
    check_phy004_code,
    check_phy004_tabular,
)
from sciaudit.profiles.loader import load_profile_by_name  # noqa: E402
from sciaudit.types import CodeDocument, ProfileSpec, TableData  # noqa: E402

SEED = 2026


# =============================================================================
# RULE 1: PHY-001 (MD Trajectory & Astrophysics Source / Sky-Coord Split Leakage)
# =============================================================================
def run_phy001_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def _rec(case_id: str, faulty: bool, intensity: str, subtype: str, alerts: list[Any], rt_ms: float) -> None:
        matched = [a for a in alerts if a.rule_id == "PHY-001"]
        records.append(
            {
                "module": "PHY-001",
                "case_id": case_id,
                "ground_truth_faulty": faulty,
                "intensity": intensity,
                "subtype": subtype,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    def _eval_pair(cid: str, faulty: bool, inten: str, st: str, tr: TableData, te: TableData) -> None:
        t0 = time.perf_counter()
        alerts = audit_phys_split_tables(tr, te)
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    def _eval_tbl(cid: str, faulty: bool, inten: str, st: str, tbl: TableData) -> None:
        t0 = time.perf_counter()
        alerts = check_phy001_tabular([tbl])
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    def _eval_code(cid: str, faulty: bool, inten: str, st: str, src: str, repo_tbls: list[TableData] | None = None) -> None:
        doc = CodeDocument(f"{cid}.py", "python", src)
        rctx = _build_repo_phys_tables_ctx(repo_tbls) if repo_tbls else None
        t0 = time.perf_counter()
        alerts = check_phy001_code(doc, repo_tables_ctx=rctx)
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Clean Negative Controls ---
    # 12 Clean grouped tabular splits across MD & Astro entity keys
    gkeys = ["traj_id", "sim_id", "run_id", "source_id", "object_id", "gaia_id", "tic_id", "kic_id", "halo_id", "star_id", "galaxy_id", "replica_id"]
    for i, gk in enumerate(gkeys):
        if i % 3 == 0:
            tr = TableData("train", [gk, "frame_id", "energy"], [[f"E{g}", f, float(rng.normal(-10, 1))] for g in range(4) for f in range(10)])
            te = TableData("test", [gk, "frame_id", "energy"], [[f"E{g}", f, float(rng.normal(-10, 1))] for g in range(4, 7) for f in range(10)])
            _eval_pair(f"PHY001_clean_grp_{i:02d}", False, "clean", f"grouped_pair_{gk}", tr, te)
        elif i % 3 == 1:
            rows = [[f"E{g}", f, "train" if g < 4 else "test"] for g in range(7) for f in range(6)]
            _eval_tbl(f"PHY001_clean_grp_{i:02d}", False, "clean", f"grouped_splitcol_{gk}", TableData("t", [gk, "frame_id", "split"], rows))
        else:
            rows = [[f"E{g}", g % 3, float(rng.normal(0, 1))] for g in range(9) for _ in range(4)]
            _eval_tbl(f"PHY001_clean_grp_{i:02d}", False, "clean", f"grouped_cvfold_{gk}", TableData("t", [gk, "fold", "val"], rows))

    # 10 Clean chronological / frame-block splits (max(train) < min(test))
    for i in range(10):
        if i < 4:
            tr = TableData("train", ["traj_id", "frame_id", "pot_e"], [[f"T{k}", f, -50.0] for k in range(3) for f in range(0, 40)])
            te = TableData("test", ["traj_id", "frame_id", "pot_e"], [[f"T{k}", f, -50.1] for k in range(3) for f in range(40, 60)])
            _eval_pair(f"PHY001_clean_chrono_{i:02d}", False, "clean", "per_traj_chrono_block", tr, te)
        elif i < 7:
            tr = TableData("train", ["gaia_id", "mjd", "flux"], [[f"G{k}", 58000.0 + d, 12.0] for k in range(3) for d in range(10)])
            te = TableData("test", ["gaia_id", "mjd", "flux"], [[f"G{k}", 58500.0 + d, 12.1] for k in range(3) for d in range(5)])
            _eval_pair(f"PHY001_clean_chrono_{i:02d}", False, "clean", "astro_mjd_chrono_split", tr, te)
        elif i < 9:
            rows = [[f, "train" if f < 50 else "test", -12.0] for f in range(70)]
            _eval_tbl(f"PHY001_clean_chrono_{i:02d}", False, "clean", "single_traj_frame_block", TableData("t", ["frame_id", "split", "e"], rows))
        else:
            rows = [["T1", f, f // 20, -10.0] for f in range(80)]
            _eval_tbl(f"PHY001_clean_chrono_{i:02d}", False, "clean", "chrono_cv_folds", TableData("t", ["traj_id", "frame_id", "fold", "e"], rows))

    # 8 Clean separated sky-coordinate splits
    for i in range(8):
        tr_pts = [[float(10.0 + 2.0 * k), float(-20.0 + 1.5 * k), 0.1 * k] for k in range(12)]
        te_pts = [[float(10.5 + 2.0 * k), float(-19.5 + 1.5 * k), 0.2 * k] for k in range(8)]
        if i == 7:
            tr_pts = [[359.95, 10.0, 18.0], [180.0, -5.0, 19.0]]
            te_pts = [[0.05, 10.0, 18.2], [181.0, -5.0, 19.1]]
        _eval_pair(f"PHY001_clean_sky_{i:02d}", False, "clean", "separated_sky_coords", TableData("tr", ["ra", "dec", "mag"], tr_pts), TableData("te", ["ra", "dec", "mag"], te_pts))

    # 20 Clean Python AST controls (15 clean splitters/analysis + 5 dead/commented)
    clean_code_001 = [
        ("gkf_mdanalysis", "import MDAnalysis as mda\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=traj_ids):\n    pass\n"),
        ("gss_mdtraj", "import mdtraj as md\nfrom sklearn.model_selection import GroupShuffleSplit\ngss = GroupShuffleSplit(n_splits=1)\ntr, te = next(gss.split(X, y, groups=sim_ids))\n"),
        ("logo_astro", "import astropy\nfrom sklearn.model_selection import LeaveOneGroupOut\nlogo = LeaveOneGroupOut()\nfor tr, te in logo.split(X, y, groups=halo_ids):\n    pass\n"),
        ("sgkf_lightkurve", "import lightkurve as lk\nfrom sklearn.model_selection import StratifiedGroupKFold\nsgkf = StratifiedGroupKFold(n_splits=5)\nfor tr, te in sgkf.split(X, y, groups=tic_ids):\n    pass\n"),
        ("tscv_md", "import openmm\nfrom sklearn.model_selection import TimeSeriesSplit\ntscv = TimeSeriesSplit(n_splits=5)\nfor tr, te in tscv.split(traj_frames):\n    pass\n"),
        ("shuffle_false_tts", "import MDAnalysis as mda\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(md_frames, test_size=0.2, shuffle=False)\n"),
        ("shuffle_false_kfold", "import mdtraj as md\nfrom sklearn.model_selection import KFold\nkf = KFold(n_splits=5, shuffle=False)\nfor tr, te in kf.split(frames):\n    pass\n"),
        ("unique_traj_ids", "import MDAnalysis as mda\nfrom sklearn.model_selection import train_test_split\nunique_traj_ids = df['traj_id'].unique()\ntr_t, te_t = train_test_split(unique_traj_ids, test_size=0.2)\n"),
        ("unique_gaia_ids", "from astropy.table import Table\nfrom sklearn.model_selection import train_test_split\nunique_gaia = np.unique(gaia_id)\ntr_g, te_g = train_test_split(unique_gaia, test_size=0.2)\n"),
        ("cross_val_with_groups", "import nequip\nfrom sklearn.model_selection import cross_val_score\nscores = cross_val_score(model, X, y, cv=5, groups=traj_ids)\n"),
        ("custom_sky_block_split", "import healpy as hp\ndef healpix_split(catalog):\n    return catalog[0:100], catalog[100:]\n"),
        ("custom_traj_split_fn", "import lammps\ndef split_by_traj(df):\n    return df[df.traj_id < 5], df[df.traj_id >= 5]\n"),
        ("pure_md_analysis_no_split", "import MDAnalysis as mda\nu = mda.Universe('top.pdb', 'prod.dcd')\nrmsd = [ts.frame for ts in u.trajectory]\n"),
        ("pure_astro_photometry_no_split", "from astropy.io import fits\nhdul = fits.open('star.fits')\nflux = hdul[1].data['FLUX']\n"),
        ("minibatch_shuffle_in_loop", "import MDAnalysis as mda\nimport numpy as np\nfor epoch in range(20):\n    np.random.shuffle(batch_indices)\n    train_batch = X_train[batch_indices[:32]]\n"),
        ("dead_if_false_tts", "import MDAnalysis as mda\nif False:\n    X_tr, X_te = train_test_split(md_frames, test_size=0.2)\n"),
        ("dead_if_zero_kfold", "import lightkurve as lk\nif 0:\n    kf = KFold(n_splits=5, shuffle=True)\n"),
        ("dead_if_false_perm", "import mdtraj as md\nif False:\n    idx = np.random.permutation(len(frames))\n    tr, te = frames[idx[:80]], frames[idx[80:]]\n"),
        ("commented_tts", "import MDAnalysis as mda\n# X_tr, X_te = train_test_split(frames)\nu = mda.Universe('top.pdb', 'traj.xtc')\n"),
        ("commented_random_split", "import astropy\n# tr, te = random_split(ds, [80, 20])\nra, dec = 10.0, 20.0\n"),
    ]
    for i, (st, src) in enumerate(clean_code_001):
        _eval_code(f"PHY001_clean_code_{i:02d}", False, "clean", st, src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 15 Tabular group overlaps
    fault_gkeys = [
        ("mild", "traj_id", "pair"), ("mild", "sim_id", "pair"), ("mild", "run_id", "pair"),
        ("mild", "source_id", "split"), ("mild", "gaia_id", "split"), ("moderate", "tic_id", "pair"),
        ("moderate", "kic_id", "pair"), ("moderate", "halo_id", "split"), ("moderate", "star_id", "fold"),
        ("moderate", "galaxy_id", "fold"), ("moderate", "object_id", "pair"), ("severe", "traj_id", "fold"),
        ("severe", "source_id", "pair"), ("severe", "gaia_id", "fold"), ("severe", "sim_id", "split"),
    ]
    for i, (inten, gk, mode) in enumerate(fault_gkeys):
        if mode == "pair":
            tr = TableData("train", [gk, "frame_id", "e"], [["G0", 0, 1.0], ["G0", 2, 1.1], ["G1", 0, 2.0]])
            te = TableData("test", [gk, "frame_id", "e"], [["G0", 1, 1.05], ["G2", 0, 3.0]])
            _eval_pair(f"PHY001_fault_grp_{i:02d}", True, inten, f"overlap_pair_{gk}", tr, te)
        elif mode == "split":
            rows = [["G0", 0, "train"], ["G0", 1, "test"], ["G0", 2, "train"], ["G1", 0, "train"], ["G2", 0, "test"]]
            _eval_tbl(f"PHY001_fault_grp_{i:02d}", True, inten, f"overlap_split_{gk}", TableData("t", [gk, "frame_id", "split"], rows))
        else:
            rows = [["G0", 0, 0], ["G0", 1, 1], ["G0", 2, 0], ["G1", 0, 0], ["G2", 0, 1]]
            _eval_tbl(f"PHY001_fault_grp_{i:02d}", True, inten, f"overlap_fold_{gk}", TableData("t", [gk, "frame_id", "fold"], rows))

    # 10 Tabular near-duplicate (ra, dec) sky coordinates
    for i in range(10):
        inten = "mild" if i < 3 else ("moderate" if i < 7 else "severe")
        eps = 2e-4 if inten == "mild" else (5e-4 if inten == "moderate" else 0.0)
        if i == 9:
            tr = TableData("tr", ["ra", "dec", "mag"], [[359.9997, 25.0, 18.0], [100.0, -10.0, 19.0]])
            te = TableData("te", ["ra", "dec", "mag"], [[0.0002, 25.0001, 18.1], [200.0, 15.0, 17.5]])
            _eval_pair(f"PHY001_fault_sky_{i:02d}", True, inten, "sky_wraparound_ra", tr, te)
        elif i % 3 == 2:
            rows = [[120.0, 15.0, 0], [120.0 + eps, 15.0 + eps, 1], [210.0, -30.0, 0], [50.0, 40.0, 1]]
            _eval_tbl(f"PHY001_fault_sky_{i:02d}", True, inten, "sky_cv_fold", TableData("t", ["ra_deg", "dec_deg", "fold"], rows))
        else:
            tr = TableData("tr", ["ra", "dec", "flux"], [[45.0 + i, 10.0, 1.2], [90.0, -20.0, 2.3]])
            te = TableData("te", ["ra", "dec", "flux"], [[45.0 + i + eps, 10.0 + eps, 1.3], [150.0, 30.0, 3.1]])
            _eval_pair(f"PHY001_fault_sky_{i:02d}", True, inten, "sky_pair_near_dup", tr, te)

    # 8 Tabular interleaved consecutive frames (no traj_id col)
    fcols = ["frame_id", "frame_idx", "frame", "timestep", "md_step", "snapshot_id", "frame_id", "timestep"]
    for i, fc in enumerate(fcols):
        inten = "mild" if i < 3 else ("moderate" if i < 6 else "severe")
        if i < 5:
            rows = [[f, "train" if f % 2 == 0 else "test", -10.0] for f in range(12)]
            _eval_tbl(f"PHY001_fault_fr_{i:02d}", True, inten, f"interleaved_split_{fc}", TableData("md", [fc, "split", "e"], rows))
        else:
            rows = [[f, f % 3, -10.0] for f in range(12)]
            _eval_tbl(f"PHY001_fault_fr_{i:02d}", True, inten, f"interleaved_fold_{fc}", TableData("md", [fc, "fold", "e"], rows))

    # 17 Python AST ungrouped splits (MD, Astro, permutation+slice, repo table linkage)
    fault_code_001 = [
        ("mild", "tts_mdanalysis", "import MDAnalysis as mda\nfrom sklearn.model_selection import train_test_split\nu = mda.Universe('top.pdb', 'prod.dcd')\nX_tr, X_te = train_test_split(coords, test_size=0.2)\n", None),
        ("mild", "tts_mdtraj_xtc", "import mdtraj as md\nfrom sklearn.model_selection import train_test_split\ntraj = md.load('sim.xtc', top='top.pdb')\nX_tr, X_te = train_test_split(traj.xyz, test_size=0.2)\n", None),
        ("mild", "kfold_ase_traj", "from ase.io.trajectory import Trajectory\nfrom sklearn.model_selection import KFold\ntraj = Trajectory('md.traj')\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(traj):\n    pass\n", None),
        ("mild", "tts_lammpstrj", "from sklearn.model_selection import train_test_split\nframes = load_dump('melt.lammpstrj')\ntr, te = train_test_split(frames, test_size=0.2)\n", None),
        ("mild", "tts_nequip", "import nequip\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(atoms_list, test_size=0.1)\n", None),
        ("mild", "tts_mace_extxyz", "import mace\nfrom sklearn.model_selection import train_test_split\ndata = load('water.extxyz')\ntr, te = train_test_split(data, test_size=0.2)\n", None),
        ("moderate", "random_split_schnetpack", "import schnetpack as spk\nfrom torch.utils.data import random_split\ntraj = load_frames('md.trr')\ntr, te = random_split(traj, [800, 200])\n", None),
        ("moderate", "tts_deepmd", "import deepmd\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(configs, test_size=0.2)\n", None),
        ("moderate", "tts_lightkurve", "import lightkurve as lk\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(lc_features, test_size=0.2)\n", None),
        ("moderate", "skf_gaia_id", "from astropy.table import Table\nfrom sklearn.model_selection import StratifiedKFold\ngaia_id = tbl['gaia_id']\nskf = StratifiedKFold(n_splits=5)\nfor tr, te in skf.split(X, y):\n    pass\n", None),
        ("moderate", "shuffle_split_halo_catalog", "import astropy\nfrom sklearn.model_selection import ShuffleSplit\nhalo_id = cat['halo_id']\nss = ShuffleSplit(n_splits=5)\nfor tr, te in ss.split(X):\n    pass\n", None),
        ("moderate", "cv_score_astro_radec", "from sklearn.model_selection import cross_val_score\nra, dec = df['ra'], df['dec']\nscores = cross_val_score(clf, X, y, cv=5)\n", None),
        ("severe", "perm_slice_md_dcd", "import MDAnalysis as mda\nimport numpy as np\nu = mda.Universe('a.pdb', 'b.dcd')\nidx = np.random.permutation(len(frames))\ntrain_frames = frames[idx[:800]]\ntest_frames = frames[idx[800:]]\n", None),
        ("severe", "shuffle_slice_lightcurve", "import lightkurve as lk\nimport numpy as np\nnp.random.shuffle(lightcurve)\ntrain_lc = lightcurve[:500]\ntest_lc = lightcurve[500:]\n", None),
        ("severe", "randperm_slice_traj", "import torch\nframes = load('md.traj')\nperm = torch.randperm(len(frames))\ntrain_set = frames[perm[:100]]\ntest_set = frames[perm[100:]]\n", None),
        ("severe", "table_linkage_source_id", "import pandas as pd\nfrom sklearn.model_selection import train_test_split\ndf = pd.read_csv('catalog.csv')\nX_tr, X_te = train_test_split(df, test_size=0.2)\n", [TableData("catalog.csv", ["source_id", "ra", "dec", "flux"], [["S1", 10.0, 20.0, 1.0], ["S1", 10.0, 20.0, 1.1], ["S2", 30.0, -5.0, 2.0], ["S2", 30.0, -5.0, 2.1]], source_file="catalog.csv")]),
        ("severe", "table_linkage_traj_id", "import pandas as pd\nfrom sklearn.model_selection import KFold\ndf = pd.read_csv('md.csv')\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(df):\n    pass\n", [TableData("md.csv", ["traj_id", "frame_id", "energy"], [["T1", 0, -5.0], ["T1", 1, -5.1], ["T2", 0, -4.9], ["T2", 1, -4.8]], source_file="md.csv")]),
    ]
    for i, (inten, st, src, rtbls) in enumerate(fault_code_001):
        _eval_code(f"PHY001_fault_code_{i:02d}", True, inten, st, src, repo_tbls=rtbls)

    return records


# =============================================================================
# RULE 2: PHY-002 (PINN/FNO/QML Test Selection, Pre-Split Physics Pipeline & Inverse Crime)
# =============================================================================
def run_phy002_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    _ = rng
    records: list[dict[str, Any]] = []

    def _eval(cid: str, faulty: bool, inten: str, st: str, src: str, fname: str | None = None) -> None:
        doc = CodeDocument(fname or f"{cid}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_phy002_code(doc)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        matched = [a for a in alerts if a.rule_id == "PHY-002"]
        records.append(
            {
                "module": "PHY-002",
                "case_id": cid,
                "ground_truth_faulty": faulty,
                "intensity": inten,
                "subtype": st,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    # --- 50 Clean Negative Controls ---
    clean_cases: list[tuple[str, str, str | None]] = [
        # 12 Clean Part A
        ("val_gated_pinn_ckpt", "best_val_l2 = 1e9\nfor ep in range(200):\n    train_step(pinn)\n    val_l2 = eval_pinn(pinn, u_val)\n    if val_l2 < best_val_l2:\n        best_val_l2 = val_l2\n        torch.save(pinn.state_dict(), 'best.pt')\n", None),
        ("val_gated_with_test_log", "best_val_l2 = 1e9\nfor ep in range(200):\n    train_step(fno)\n    val_l2 = eval_fno(fno, val_loader)\n    test_l2 = eval_fno(fno, test_loader)\n    if val_l2 < best_val_l2:\n        best_val_l2 = val_l2\n        reported_test = test_l2\n        torch.save(fno.state_dict(), 'best.pt')\n", None),
        ("val_split_is_best", "for ep in range(100):\n    train_epoch(model)\n    val_err = evaluate(model, split='val')\n    is_best = val_err < best_val_err\n    save_checkpoint(model, is_best=is_best)\n", None),
        ("val_scheduler_step", "for ep in range(100):\n    val_loss = eval_fn(model, val_loader)\n    scheduler.step(val_loss)\n", None),
        ("val_early_stopping", "for ep in range(100):\n    val_loss = eval_fn(model, val_loader)\n    early_stopping(val_loss, model)\n", None),
        ("optuna_val_pinn", "def objective(trial):\n    w_pde = trial.suggest_float('w_pde', 0.1, 10.0)\n    return eval_pinn(train_pinn(w_pde), u_val)\n", None),
        ("lightning_val_loader", "trainer.fit(lit_fno, train_dataloaders=train_loader, val_dataloaders=val_loader)\n", None),
        ("lightning_ckpt_val_l2", "ckpt = ModelCheckpoint(monitor='val_l2', mode='min')\n", None),
        ("unconditional_periodic_save", "for ep in range(100):\n    train_epoch(pinn)\n    test_l2 = eval_pinn(pinn, u_test)\n    torch.save({'epoch': ep, 'test_l2': test_l2, 'state': pinn.state_dict()}, 'latest.pt')\n", None),
        ("test_print_only", "for ep in range(100):\n    train_epoch(pinn)\n    test_l2 = eval_pinn(pinn, u_test)\n    print(f'ep={ep}, test_l2={test_l2:.4e}')\n", None),
        ("test_wandb_log_only", "test_l2 = eval_pinn(pinn, u_test)\nwandb.log({'test_l2': test_l2})\n", None),
        ("ttest_ind_not_test_split", "from scipy.stats import ttest_ind\nt_test, pval = ttest_ind(group_a, group_b)\nif t_test > 2.0:\n    best_params = params.copy()\n", None),
        # 18 Clean Part B
        ("pipeline_scaler", "pipe = Pipeline([('sc', StandardScaler()), ('reg', Ridge())])\nscores = cross_val_score(pipe, X, y, cv=5)\n", None),
        ("pipeline_pca", "pipe = make_pipeline(StandardScaler(), PCA(n_components=10), SVR())\nscores = cross_val_score(pipe, X, y, cv=5)\n", None),
        ("postsplit_scaler", "X_train, X_test = train_test_split(X, test_size=0.2)\nsc = StandardScaler()\nX_train = sc.fit_transform(X_train)\nX_test = sc.transform(X_test)\n", None),
        ("postsplit_unit_gauss", "u_train, u_test = train_test_split(u, test_size=0.2)\nnorm = UnitGaussianNormalizer()\nu_train = norm.fit_transform(u_train)\nu_test = norm.transform(u_test)\n", None),
        ("postsplit_pca", "X_train, X_test = train_test_split(snapshots, test_size=0.2)\npca = PCA(n_components=20)\nZ_tr = pca.fit_transform(X_train)\nZ_te = pca.transform(X_test)\n", None),
        ("postsplit_svd_pod", "u_train, u_test = train_test_split(snapshots, test_size=0.2)\nU, S, Vh = np.linalg.svd(u_train, full_matrices=False)\n", None),
        ("postsplit_manual_norm", "u_train, u_test = train_test_split(u, test_size=0.2)\nmu, sig = u_train.mean(axis=0), u_train.std(axis=0)\nu_train = (u_train - mu) / sig\nu_test = (u_test - mu) / sig\n", None),
        ("inside_cv_scaler", "kf = KFold(n_splits=5)\nfor tr, te in kf.split(X):\n    sc = MinMaxScaler()\n    X_tr = sc.fit_transform(X[tr])\n    X_te = sc.transform(X[te])\n", None),
        ("inside_cv_svd", "kf = KFold(n_splits=5)\nfor tr, te in kf.split(U):\n    u_m, s_m, vh = np.linalg.svd(U[tr], full_matrices=False)\n", None),
        ("per_sample_axis_neg1_norm", "u_norm = (u - u.mean(axis=-1, keepdims=True)) / u.std(axis=-1, keepdims=True)\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n", None),
        ("per_sample_axis_12_norm", "u_norm = (u - u.mean(axis=(1, 2), keepdims=True)) / u.std(axis=(1, 2), keepdims=True)\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n", None),
        ("per_sample_dim_12_torch", "u_norm = (u - u.mean(dim=(1, 2), keepdim=True)) / u.std(dim=(1, 2), keepdim=True)\ntr_ds, te_ds = random_split(TensorDataset(u_norm), [80, 20])\n", None),
        ("per_spectrum_median_axis1", "flux_norm = flux / np.median(flux, axis=1, keepdims=True)\nf_tr, f_te = train_test_split(flux_norm, test_size=0.2)\n", None),
        ("standalone_pod_no_split", "U, S, Vh = np.linalg.svd(fluid_snapshots, full_matrices=False)\nenergy_modes = S**2 / np.sum(S**2)\n", None),
        ("standalone_pca_no_split", "pca = PCA(n_components=5)\nmodes = pca.fit_transform(plasma_snapshots)\n", None),
        ("guarded_dataset_init_split", "class PDEDataset(Dataset):\n    def __init__(self, u, split='train'):\n        if split == 'train':\n            self.u = StandardScaler().fit_transform(u)\nds = PDEDataset(u_train, split='train')\n", None),
        ("dataset_init_train_only", "class PDEDataset(Dataset):\n    def __init__(self, u):\n        self.u = StandardScaler().fit_transform(u)\nds_tr = PDEDataset(u_train)\n", None),
        ("postsplit_bg_sub", "f_train, f_test = train_test_split(flux, test_size=0.2)\nbg = np.median(f_train, axis=0)\nf_train = f_train - bg\nf_test = f_test - bg\n", None),
        # 15 Clean Part C Inverse Crime Controls
        ("ic_noisy_normal", "def run_inverse(x_true, grid):\n    y_obs = forward_model(x_true, grid) + 0.05 * rng.normal(size=grid.shape)\n    return solve_inverse(y_obs, forward_model, grid)\n", "inverse_noisy.py"),
        ("ic_noisy_randn", "y_obs = forward_model(x_true, grid) + 0.01 * np.random.randn(*x_true.shape)\nx_rec = reconstruct(y_obs, forward_model, grid)\n", "tomography_randn.py"),
        ("ic_noisy_poisson", "y_obs = rng.poisson(forward_model(x_true, grid))\nx_rec = deconvolve(y_obs, forward_model, grid)\n", "deconvolve_poisson.py"),
        ("ic_noisy_add_noise", "y_clean = forward_model(x_true, grid)\ny_obs = add_noise(y_clean, snr_db=25)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n", "inverse_snr.py"),
        ("ic_fine_coarse_grid", "y_obs = forward_fine(x_true, fine_grid)\nx_rec = solve_inverse(y_obs, forward_coarse, coarse_grid)\n", "inverse_multigrid.py"),
        ("ic_high_res_downsample", "y_hi = forward_model(x_true, high_res_grid)\ny_obs = downsample(y_hi, factor=4)\nx_rec = reconstruct(y_obs, forward_model, low_res_grid)\n", "tomography_down.py"),
        ("ic_different_mesh", "y_obs = solve_forward(x_true, mesh_fine)\nx_rec = solve_inverse(y_obs, solve_forward, mesh_coarse)\n", "inverse_mesh.py"),
        ("ic_mms_manufactured", "# Method of Manufactured Solutions (MMS) verification\ny_obs = forward_model(x_true, grid)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n", "mms_test.py"),
        ("ic_convergence_order", "def test_convergence_order(x_true, grid):\n    y_obs = forward_model(x_true, grid)\n    x_rec = solve_inverse(y_obs, forward_model, grid)\n", "inverse_convergence.py"),
        ("ic_verify_adjoint", "def verify_adjoint(x_true, grid):\n    y_obs = forward_model(x_true, grid)\n    x_rec = solve_inverse(y_obs, forward_model, grid)\n", "adjoint_test.py"),
        ("ic_unit_test_file", "import pytest\ny_obs = forward_model(x_true, grid)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n", "test_inverse_unit.py"),
        ("ic_analytic_verif", "# analytic_verification of exact Green's function\ny_obs = forward_model(x_true, grid)\nx_rec = deconvolve(y_obs, forward_model, grid)\n", "deconvolve_analytic.py"),
        ("ic_sanity_check", "# noiseless_sanity check for solver debugging\ny_obs = A @ x_true\nx_rec = np.linalg.lstsq(A, y_obs)[0]\n", "inverse_sanity.py"),
        ("ic_non_inverse_sim", "y_out = forward_model(x_true, grid)\nplot_field(y_out)\n", "forward_pde.py"),
        ("ic_real_obs_loaded", "y_obs = np.load('measured_sinogram.npy')\nx_rec = reconstruct(y_obs, forward_model, grid)\n", "tomography_real.py"),
        # 5 Dead code & comments
        ("dead_if_false_ckpt", "if False:\n    if test_l2 < best_l2:\n        torch.save(model.state_dict(), 'b.pt')\n", None),
        ("dead_if_false_scaler", "if False:\n    u_n = StandardScaler().fit_transform(u)\n    u_tr, u_te = train_test_split(u_n)\n", None),
        ("dead_if_false_val_test", "if 0:\n    u_val = u_test\n", None),
        ("commented_svd", "# U, S, Vh = np.linalg.svd(X)\nX_tr, X_te = train_test_split(X)\n", None),
        ("commented_ic", "# y_obs = forward_model(x_true, grid)\n# x_rec = solve_inverse(y_obs, forward_model, grid)\n", "inverse_comment.py"),
    ]
    for i, (st, src, fn) in enumerate(clean_cases):
        _eval(f"PHY002_clean_{i:02d}", False, "clean", st, src, fname=fn)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    fault_cases: list[tuple[str, str, str, str | None]] = [
        # 20 Part A Test-Set Selection / Weight Tuning / Cherry-Picking
        ("mild", "split_test_is_best_unwrapped", "for ep in range(100):\n    train_epoch(pinn)\n    err = evaluate(pinn, split='test')\n    is_best = err < best_err\n    save_checkpoint(pinn.state_dict(), is_best=is_best)\n", None),
        ("mild", "mode_test_pos_is_best", "for ep in range(100):\n    train_epoch(fno)\n    l2 = eval_fno(fno, mode='test')\n    is_best = l2 < best_l2\n    save_checkpoint({'state': fno.state_dict()}, is_best)\n", None),
        ("mild", "cond_is_best_true", "for ep in range(100):\n    is_best = False\n    l2 = eval_fn(pinn, test_loader)\n    if l2 < best_l2:\n        best_l2 = l2\n        is_best = True\n    save_checkpoint(pinn, is_best=is_best)\n", None),
        ("mild", "direct_if_test_l2_save", "for ep in range(100):\n    test_l2 = eval_pinn(pinn, u_test)\n    if test_l2 < best_l2:\n        best_l2 = test_l2\n        torch.save(pinn.state_dict(), 'best.pt')\n", None),
        ("mild", "direct_if_u_test_deepcopy", "for ep in range(100):\n    err = compute_l2(pinn(x_test), u_test)\n    if err < best_err:\n        best_params = copy.deepcopy(params)\n", None),
        ("mild", "pinn_lambda_pde_tune_on_test", "for ep in range(100):\n    test_l2 = compute_l2(pinn(x_test), u_test)\n    if test_l2 > 0.05:\n        lambda_pde *= 1.5\n", None),
        ("mild", "pinn_w_bc_tune_on_test", "for ep in range(100):\n    test_err = eval_pinn(pinn, test_data)\n    if test_err > prev_err:\n        w_bc = 2.0 * w_bc\n", None),
        ("moderate", "scheduler_step_test_loss", "for ep in range(100):\n    test_loss = eval_fn(fno, test_loader)\n    scheduler.step(test_loss)\n", None),
        ("moderate", "early_stopping_test_l2", "for ep in range(100):\n    test_l2 = eval_fn(pinn, test_loader)\n    early_stopping(test_l2, pinn)\n", None),
        ("moderate", "early_stop_break_test", "for ep in range(100):\n    test_l2 = eval_fn(pinn, u_test)\n    if test_l2 > best_l2:\n        break\n", None),
        ("moderate", "optuna_pinn_test", "def objective(trial):\n    lr = trial.suggest_float('lr', 1e-4, 1e-2)\n    return eval_pinn(train_pinn(lr), u_test)\n", None),
        ("moderate", "vqc_minimize_on_test", "res = minimize(vqc_loss, theta0, args=(X_test, y_test))\n", None),
        ("moderate", "vqc_opt_step_on_test", "params = opt.step(lambda p: cost_fn(p, X_test, y_test), params)\n", None),
        ("moderate", "lightning_monitor_test_l2", "ckpt = ModelCheckpoint(monitor='test_l2', mode='min')\n", None),
        ("severe", "val_equals_test_alias", "u_val = u_test\n", None),
        ("severe", "val_loader_equals_test_loader", "val_loader = test_loader\n", None),
        ("severe", "concat_train_test_ds", "full_ds = ConcatDataset([train_dataset, test_dataset])\n", None),
        ("mild", "cherry_pick_min_test_l2", "best_test_l2 = 1e9\nfor ep in range(100):\n    train_epoch(fno, train_loader)\n    test_l2 = eval_fno(fno, test_loader)\n    best_test_l2 = min(best_test_l2, test_l2)\n", None),
        ("moderate", "cherry_pick_if_test_err", "best_test_err = 1e9\nfor ep in range(100):\n    loss.backward()\n    optimizer.step()\n    test_err = eval_pinn(pinn, u_test)\n    if test_err < best_test_err:\n        best_test_err = test_err\n", None),
        ("moderate", "cherry_pick_split_test_no_save", "for ep in range(100):\n    train_step(model)\n    l2 = evaluate(model, split='test')\n    if l2 < best_l2:\n        best_l2 = l2\n", None),
        # 18 Part B Pre-Split Physics Pipeline Leakage
        ("mild", "presplit_standard_scaler", "u_s = StandardScaler().fit_transform(u)\nu_tr, u_te = train_test_split(u_s, test_size=0.2)\n", None),
        ("mild", "presplit_minmax_scaler", "u_s = MinMaxScaler().fit_transform(u)\nu_tr, u_te = train_test_split(u_s, test_size=0.2)\n", None),
        ("mild", "presplit_unit_gauss_norm", "u_s = UnitGaussianNormalizer().fit_transform(u)\nu_tr, u_te = train_test_split(u_s, test_size=0.2)\n", None),
        ("mild", "presplit_chained_fit_transform", "sc = StandardScaler().fit(u)\nu_tr, u_te = train_test_split(u, test_size=0.2)\nu_tr = sc.transform(u_tr)\n", None),
        ("mild", "presplit_separate_fit_transform", "sc = RobustScaler()\nsc.fit(u)\nu_tr, u_te = train_test_split(u, test_size=0.2)\nu_te = sc.transform(u_te)\n", None),
        ("moderate", "presplit_manual_zscore_global", "u_norm = (u - u.mean()) / u.std()\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n", None),
        ("moderate", "presplit_manual_zscore_axis0", "u_norm = (u - np.mean(u, axis=0)) / np.std(u, axis=0)\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n", None),
        ("moderate", "presplit_manual_two_step", "mu = u.mean(axis=0)\nsig = u.std(axis=0)\nu_norm = (u - mu) / sig\nu_train = u_norm[:800]\nu_test = u_norm[800:]\n", None),
        ("moderate", "presplit_manual_minmax", "u_norm = (u - u.min(axis=0)) / (u.max(axis=0) - u.min(axis=0))\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n", None),
        ("moderate", "presplit_bg_sub_median", "flux_sub = flux - np.median(flux, axis=0)\nf_tr, f_te = train_test_split(flux_sub, test_size=0.2)\n", None),
        ("moderate", "presplit_continuum_norm_fn", "spec_norm = continuum_normalize(all_spectra)\ns_tr, s_te = train_test_split(spec_norm, test_size=0.2)\n", None),
        ("severe", "presplit_pca_basis", "Z = PCA(n_components=16).fit_transform(snapshots)\nZ_tr, Z_te = train_test_split(Z, test_size=0.2)\n", None),
        ("severe", "presplit_truncated_svd", "Z = TruncatedSVD(n_components=12).fit_transform(snapshots)\nZ_tr, Z_te = train_test_split(Z, test_size=0.2)\n", None),
        ("severe", "presplit_np_linalg_svd_pod", "U, S, Vh = np.linalg.svd(snapshots, full_matrices=False)\ncoeffs = snapshots @ Vh[:10].T\nX_tr, X_te = train_test_split(coeffs, test_size=0.2)\n", None),
        ("severe", "presplit_torch_svd_slice", "U, S, Vh = torch.linalg.svd(fields, full_matrices=False)\nU_train = U[:80]\nU_test = U[80:]\n", None),
        ("severe", "presplit_dataset_init_scaler", "class PDEDataset(Dataset):\n    def __init__(self, u):\n        self.u = StandardScaler().fit_transform(u)\nds = PDEDataset(all_u)\ntr_ds, te_ds = random_split(ds, [800, 200])\n", None),
        ("severe", "presplit_dataset_init_manual", "class FieldDS(Dataset):\n    def __init__(self, u):\n        self.u = (u - u.mean(axis=0)) / u.std(axis=0)\nds = FieldDS(all_fields)\ntr_ds, te_ds = random_split(ds, [500, 100])\n", None),
        ("severe", "direct_test_scaler_fit", "u_tr, u_te = train_test_split(u, test_size=0.2)\nu_te = StandardScaler().fit_transform(u_te)\n", None),
        # 12 Part C Narrow Inverse Crime
        ("mild", "ic_direct_forward_solve", "y_obs = forward_model(x_true, grid)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n", "inverse_pde.py"),
        ("mild", "ic_tomography_radon", "y_obs = radon_forward(phantom, angles)\nx_rec = reconstruct(y_obs, radon_forward, angles)\n", "tomography_rec.py"),
        ("mild", "ic_deconvolve_psf", "y_obs = convolve_forward(x_true, psf)\nx_rec = deconvolve(y_obs, convolve_forward, psf)\n", "deconvolve_img.py"),
        ("mild", "ic_data_assimilation", "y_obs = observe(u_true, mesh)\nu_est = assimilate(y_obs, observe, mesh)\n", "data_assimilation.py"),
        ("moderate", "ic_matmul_lstsq", "y_obs = A @ x_true\nx_rec = np.linalg.lstsq(A, y_obs)[0]\n", "inverse_linear.py"),
        ("moderate", "ic_dot_tikhonov", "y_obs = np.dot(G_op, m_true)\nm_rec = tikhonov_invert(G_op, y_obs)\n", "tikhonov_inverse.py"),
        ("moderate", "ic_matmul_cg", "y_obs = H @ x_true\nx_rec = cg(H, y_obs)\n", "reconstruct_cg.py"),
        ("moderate", "ic_minimize_objective_fn", "y_obs = forward_model(x_true, grid)\ndef loss_fn(x):\n    return np.linalg.norm(forward_model(x, grid) - y_obs)\nres = minimize(loss_fn, x0)\n", "inverse_opt.py"),
        ("severe", "ic_minimize_lambda", "y_obs = forward_model(x_true, grid)\nres = minimize(lambda x: np.linalg.norm(forward_model(x, grid) - y_obs), x0)\n", "fwi_inverse.py"),
        ("severe", "ic_least_squares_fn", "y_obs = pde_solve(k_true, mesh)\ndef resid(k):\n    return pde_solve(k, mesh) - y_obs\nres = least_squares(resid, k0)\n", "inverse_conductivity.py"),
        ("severe", "ic_helper_reconstruct_1hop", "def reconstruct(y, grid):\n    return forward_model(y, grid)\ny_obs = forward_model(x_true, grid)\nx_rec = reconstruct(y_obs, grid)\n", "tomography_1hop.py"),
        ("severe", "ic_landweber_same_op", "y_obs = apply_op(x_true, grid)\nx_rec = landweber(y_obs, apply_op, grid)\n", "inverse_landweber.py"),
    ]
    for i, (inten, st, src, fn) in enumerate(fault_cases):
        _eval(f"PHY002_fault_{i:02d}", True, inten, st, src, fname=fn)

    return records


# =============================================================================
# RULE 3: PHY-003 (Quantum Mechanics Axioms & Unburned/IID MCMC/MD Error Bars)
# =============================================================================
def run_phy003_benchmark(rng: np.random.Generator) -> list[dict[str, Any]]:
    _ = rng
    records: list[dict[str, Any]] = []

    def _rec(cid: str, faulty: bool, inten: str, st: str, alerts: list[Any], rt_ms: float) -> None:
        matched = [a for a in alerts if a.rule_id == "PHY-003"]
        records.append(
            {
                "module": "PHY-003",
                "case_id": cid,
                "ground_truth_faulty": faulty,
                "intensity": inten,
                "subtype": st,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    def _eval_tbl(cid: str, faulty: bool, inten: str, st: str, tbl: TableData) -> None:
        t0 = time.perf_counter()
        alerts = check_phy003_tabular([tbl])
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    def _eval_code(cid: str, faulty: bool, inten: str, st: str, src: str) -> None:
        doc = CodeDocument(f"{cid}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_phy003_code(doc)
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Clean Negative Controls ---
    # 15 Clean Quantum Tables
    clean_q_tbls = [
        ("valid_fidelity_unit", TableData("q", ["Circuit", "state_fidelity", "gate_fidelity"], [["Bell", 0.992, 0.998], ["GHZ", 0.945, 0.991]])),
        ("valid_fidelity_pct", TableData("q", ["Circuit", "state_fidelity (%)"], [["Bell", 99.4], ["W3", 96.2]])),
        ("valid_fidelity_pm", TableData("q", ["Circuit", "gate_fidelity"], [["CZ", "0.995 ± 0.002"], ["CX", "0.991 ± 0.003"]])),
        ("valid_purity_concurrence", TableData("q", ["State", "purity", "concurrence", "trace_distance"], [["S1", 0.5, 0.0, 0.45], ["S2", 1.0, 1.0, 0.0]])),
        ("valid_multiqubit_entropy", TableData("q", ["N_qubits", "entanglement_entropy", "von_neumann_entropy"], [[8, 3.85, 4.12], [12, 5.91, 6.02]])),
        ("valid_zero_entropy_pure", TableData("q", ["State", "entanglement_entropy", "negativity"], [["Product", 0.0, 0.0], ["Bell", 1.0, 0.5]])),
        ("valid_conditional_entropy_neg", TableData("q", ["State", "conditional_entropy", "coherent_information"], [["Bell", -1.0, 1.0], ["Werner", -0.4, 0.4]])),
        ("valid_fidelity_diff_signed", TableData("q", ["Method", "delta_fidelity", "fidelity_diff"], [["M1", -0.02, -0.01], ["M2", 0.03, 0.02]])),
        ("valid_dm_trace_one", TableData("q", ["State", "rho_trace", "dm_trace"], [["S1", 1.0000, 0.9998], ["S2", 1.0002, 1.0000]])),
        ("valid_unnormalized_dm_trace", TableData("unnormalized_states", ["State", "rho_trace"], [["Postselected", 0.42], ["Raw", 2.15]])),
        ("valid_chsh_tsirelson", TableData("bell_exp", ["Run", "chsh_s", "bell_s"], [["R1", 2.74, 2.828], ["R2", -2.65, 2.41]])),
        ("valid_pr_box_exempt", TableData("pr_box_study", ["Theory", "chsh_s"], [["Quantum", 2.828], ["PR-box", 4.0]])),
        ("valid_no_signaling_exempt", TableData("no_signaling_polytope", ["Vertex", "bell_s"], [["NS1", 3.95], ["NS2", 4.0]])),
        ("valid_mermin_exempt", TableData("mermin_inequality", ["N", "chsh_s"], [[3, 4.0]])),
        ("valid_transposed_q", TableData("q_sum", ["Metric", "QPU_A", "QPU_B"], [["state_fidelity", 0.985, 0.991], ["purity", 0.97, 0.98]])),
    ]
    for i, (st, tbl) in enumerate(clean_q_tbls):
        _eval_tbl(f"PHY003_clean_qtbl_{i:02d}", False, "clean", st, tbl)

    # 10 Clean Quantum Code
    clean_q_code = [
        ("clean_bell_dm", "import numpy as np\nrho = np.array([[0.5, 0.5], [0.5, 0.5]])\n"),
        ("clean_mixed_dm", "import numpy as np\nrho_mixed = np.array([[0.5, 0.0], [0.0, 0.5]])\n"),
        ("clean_complex_hermitian_dm", "import numpy as np\nrho = np.array([[0.5, 0.5j], [-0.5j, 0.5]])\n"),
        ("clean_normalized_after", "import numpy as np\nrho = np.array([[2.0, 0.0], [0.0, 2.0]])\nrho = rho / np.trace(rho)\n"),
        ("clean_unnorm_var_name", "import numpy as np\nraw_rho = np.array([[3.0, 0.0], [0.0, 1.0]])\n"),
        ("clean_qiskit_fit_train", "from qiskit_machine_learning.algorithms import VQC\nvqc.fit(X_train, y_train)\nacc = vqc.score(X_test, y_test)\n"),
        ("clean_pennylane_train_opt", "import pennylane as qml\nopt = qml.AdamOptimizer(0.05)\nparams = opt.step(lambda p: cost_fn(p, X_train, y_train), params)\ntest_acc = evaluate(params, X_test, y_test)\n"),
        ("clean_pr_box_code", "# Popescu-Rohrlich PR-box no_signaling bound\nchsh_s = 4.0\n"),
        ("clean_sentinel_fidelity", "best_fidelity = -1.0\n"),
        ("clean_dead_dm", "import numpy as np\nif False:\n    rho = np.array([[2.0, 0.0], [0.0, -1.0]])\n"),
    ]
    for i, (st, src) in enumerate(clean_q_code):
        _eval_code(f"PHY003_clean_qcode_{i:02d}", False, "clean", st, src)

    # 25 Clean MCMC / MD Controls
    clean_mcmc_code = [
        ("emcee_discard_and_thin", "import emcee\nimport numpy as np\nsampler = emcee.EnsembleSampler(32, 3, lp)\nsampler.run_mcmc(p0, 5000)\nchain = sampler.get_chain(discard=500, thin=15, flat=True)\nerr = np.std(chain, axis=0) / np.sqrt(len(chain))\n"),
        ("emcee_discard_var", "import emcee\nburn = 500\nsamples = sampler.get_chain(discard=burn, flat=True)\n"),
        ("emcee_reset_after_burnin", "import emcee\nsampler = emcee.EnsembleSampler(32, 3, lp)\nstate = sampler.run_mcmc(p0, 500)\nsampler.reset()\nsampler.run_mcmc(state, 4000)\nsamples = sampler.get_chain(flat=True)\n"),
        ("emcee_chain_slice_burn", "import emcee\nchain = sampler.get_chain()\nsamples = chain[500:, :, :].reshape(-1, 3)\n"),
        ("emcee_flatchain_sliced", "import emcee\nsamples = sampler.flatchain[2000:]\n"),
        ("emcee_flatchain_sliced_later", "import emcee\nraw = sampler.flatchain\nsamples = raw[1000:]\n"),
        ("emcee_autocorr_adjusted", "import emcee\nimport numpy as np\ntau = sampler.get_autocorr_time()\nchain = sampler.get_chain(discard=500, flat=True)\nerr = np.std(chain, axis=0) / np.sqrt(len(chain) / (2 * tau))\n"),
        ("pymc_auto_warmup", "import pymc as pm\nimport numpy as np\nerr = np.std(chain) / np.sqrt(len(chain))\n"),
        ("stan_auto_warmup", "import cmdstanpy\nimport numpy as np\nfrom scipy.stats import sem\nerr = sem(posterior_samples)\n"),
        ("numpyro_auto_warmup", "import numpyro\nimport numpy as np\nerr = np.std(mcmc_samples) / np.sqrt(len(mcmc_samples))\n"),
        ("dynesty_nested", "import dynesty\nimport numpy as np\nerr = np.std(posterior_samples) / np.sqrt(len(posterior_samples))\n"),
        ("ultranest_nested", "import ultranest\nimport numpy as np\nerr = np.std(posterior_samples) / np.sqrt(len(posterior_samples))\n"),
        ("bilby_auto", "import bilby\nimport numpy as np\nfrom scipy.stats import sem\nerr = sem(posterior_samples)\n"),
        ("cobaya_auto", "import cobaya\nimport numpy as np\nerr = np.std(chain) / np.sqrt(len(chain))\n"),
        ("arviz_ess_used", "import arviz as az\nimport numpy as np\ness = az.ess(idata)\nerr = np.std(chain) / np.sqrt(ess)\n"),
        ("pymbar_subsample", "import pymbar\nfrom pymbar import timeseries\nidx = timeseries.subsampleCorrelatedData(md_energy)\nerr = np.std(md_energy[idx]) / np.sqrt(len(idx))\n"),
        ("block_averaging_md", "import MDAnalysis as mda\nimport numpy as np\nblock_means = block_average(md_energy, n_blocks=10)\nerr = np.std(block_means) / np.sqrt(len(block_means))\n"),
        ("flyvbjerg_blocking", "import mdtraj as md\n# Flyvbjerg-Petersen blocking analysis\nerr = np.std(md_energy) / np.sqrt(len(md_energy))\n"),
        ("ess_variable_present", "import numpy as np\nn_eff = effective_sample_size(chain)\nerr = np.std(chain) / np.sqrt(n_eff)\n"),
        ("thinned_slice_step", "import mdtraj as md\nimport numpy as np\nsub_energy = md_energy[::50]\nerr = np.std(sub_energy) / np.sqrt(len(sub_energy))\n"),
        ("independent_replicates_sem", "import numpy as np\nfrom scipy.stats import sem\nerr = sem(replicates)\n"),
        ("independent_boot_means", "import numpy as np\nerr = np.std(boot_means) / np.sqrt(len(boot_means))\n"),
        ("independent_trials_std", "import numpy as np\nerr = np.std(trials) / np.sqrt(len(trials))\n"),
        ("dead_if_false_emcee", "import emcee\nif False:\n    s = sampler.get_chain(flat=True)\n", ),
        ("commented_flatchain", "import emcee\n# s = sampler.flatchain\ns = sampler.get_chain(discard=500, flat=True)\n"),
    ]
    for i, (st, src) in enumerate(clean_mcmc_code):
        _eval_code(f"PHY003_clean_mcmc_{i:02d}", False, "clean", st, src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    # 16 Quantum Tabular Faults
    fault_q_tbls = [
        ("mild", "state_fidelity_gt_1", TableData("q", ["C", "state_fidelity"], [["B1", 1.02], ["B2", 0.95]])),
        ("mild", "gate_fidelity_neg", TableData("q", ["C", "gate_fidelity"], [["G1", -0.01], ["G2", 0.99]])),
        ("mild", "process_fidelity_gt_100pct", TableData("q", ["C", "process_fidelity (%)"], [["P1", 101.2], ["P2", 98.4]])),
        ("mild", "purity_gt_1", TableData("q", ["S", "purity"], [["S1", 1.05], ["S2", 0.80]])),
        ("mild", "concurrence_gt_1", TableData("q", ["S", "concurrence"], [["S1", 1.08], ["S2", 0.72]])),
        ("mild", "trace_distance_neg", TableData("q", ["S", "trace_distance"], [["S1", -0.03], ["S2", 0.21]])),
        ("moderate", "entanglement_entropy_neg", TableData("q", ["S", "entanglement_entropy"], [["S1", -0.15], ["S2", 0.85]])),
        ("moderate", "von_neumann_entropy_neg", TableData("q", ["S", "von_neumann_entropy"], [["S1", -0.22], ["S2", 1.10]])),
        ("moderate", "negativity_neg", TableData("q", ["S", "negativity"], [["S1", -0.08], ["S2", 0.45]])),
        ("moderate", "rho_trace_gt_1", TableData("q", ["S", "rho_trace"], [["S1", 1.15], ["S2", 1.00]])),
        ("moderate", "dm_trace_lt_1", TableData("q", ["S", "dm_trace"], [["S1", 0.82], ["S2", 1.00]])),
        ("moderate", "chsh_gt_tsirelson", TableData("q", ["R", "chsh_s"], [["R1", 2.95], ["R2", 2.71]])),
        ("severe", "bell_s_gt_tsirelson", TableData("q", ["R", "bell_s"], [["R1", 3.45], ["R2", 2.50]])),
        ("severe", "fidelity_140pct", TableData("q", ["C", "fidelity (%)"], [["C1", 140.0], ["C2", 95.0]])),
        ("severe", "density_matrix_trace_zero", TableData("q", ["S", "density_matrix_trace"], [["S1", 0.0], ["S2", 1.0]])),
        ("severe", "transposed_q_bad", TableData("q", ["Metric", "QPU1", "QPU2"], [["state_fidelity", 0.99, 1.18], ["purity", 0.95, 0.96]])),
    ]
    for i, (inten, st, tbl) in enumerate(fault_q_tbls):
        _eval_tbl(f"PHY003_fault_qtbl_{i:02d}", True, inten, st, tbl)

    # 12 Quantum Code Faults (matrices, scalars, VQC test-opt)
    fault_q_code = [
        ("mild", "dm_trace_not_one", "import numpy as np\nrho = np.array([[0.6, 0.0], [0.0, 0.6]])\n"),
        ("mild", "dm_non_hermitian", "import numpy as np\nrho = np.array([[0.5, 0.3], [0.1, 0.5]])\n"),
        ("mild", "dm_neg_eigenvalue_np", "import numpy as np\nrho = np.array([[0.5, 0.8], [0.8, 0.5]])\n"),
        ("moderate", "dm_neg_eigenvalue_qobj", "from qutip import Qobj\ndm = Qobj([[1.1, 0.0], [0.0, -0.1]])\n"),
        ("moderate", "dm_trace_qiskit_dm", "from qiskit.quantum_info import DensityMatrix\nrho_state = DensityMatrix([[0.8, 0.0], [0.0, 0.8]])\n"),
        ("moderate", "scalar_fidelity_gt_1", "state_fidelity = 1.14\n"),
        ("moderate", "scalar_chsh_gt_tsirelson", "results = {'chsh_s': 3.25}\n"),
        ("moderate", "scalar_neg_entropy", "entanglement_entropy = -0.35\n"),
        ("severe", "qiskit_vqc_fit_test", "from qiskit_machine_learning.algorithms import VQC\nvqc.fit(X_test, y_test)\n"),
        ("severe", "pennylane_opt_step_test", "import pennylane as qml\nopt = qml.AdamOptimizer(0.05)\nparams = opt.step(lambda p: cost(p, X_test, y_test), params)\n"),
        ("severe", "pennylane_cost_fn_test", "import pennylane as qml\ndef cost_fn(w):\n    return np.mean((circuit(w, X_test) - y_test)**2)\nopt = qml.GradientDescentOptimizer()\nw = opt.step(cost_fn, w)\n"),
        ("severe", "cirq_minimize_test", "import cirq\nres = minimize(vqc_loss, theta, args=(X_test, y_test))\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_q_code):
        _eval_code(f"PHY003_fault_qcode_{i:02d}", True, inten, st, src)

    # 22 MCMC / MD Faults (unburned emcee + naive IID SEM)
    fault_mcmc_code = [
        ("mild", "emcee_get_chain_flat_no_discard", "import emcee\nsampler = emcee.EnsembleSampler(32, 3, lp)\nsampler.run_mcmc(p0, 2000)\nsamples = sampler.get_chain(flat=True)\n"),
        ("mild", "emcee_get_chain_discard_zero", "import emcee\nsamples = sampler.get_chain(discard=0, flat=True)\n"),
        ("mild", "emcee_get_chain_thin_one", "import emcee\nsamples = sampler.get_chain(thin=1, flat=True)\n"),
        ("mild", "emcee_flatchain_attr", "import emcee\nsampler = emcee.EnsembleSampler(16, 2, lp)\nsampler.run_mcmc(p0, 1000)\nsamples = sampler.flatchain\n"),
        ("mild", "emcee_inline_get_chain", "import emcee\nimport numpy as np\nmed = np.median(sampler.get_chain(flat=True), axis=0)\n"),
        ("mild", "emcee_ptsampler_flatchain", "from emcee import PTSampler\nsampler = PTSampler(4, 16, 2, lp, lprior)\nsamples = sampler.flatchain\n"),
        ("mild", "emcee_blobs_flat", "import emcee\nblobs = sampler.get_blobs(flat=True)\n"),
        ("moderate", "iid_sem_chain_std_sqrt_len", "import numpy as np\nerr = np.std(chain) / np.sqrt(len(chain))\n"),
        ("moderate", "iid_sem_chain_method_shape0", "import numpy as np\nerr = chain.std(axis=0) / np.sqrt(chain.shape[0])\n"),
        ("moderate", "iid_sem_flatchain_size", "import numpy as np\nerr = np.std(flatchain) / np.sqrt(flatchain.size)\n"),
        ("moderate", "iid_sem_pow_half", "import numpy as np\nerr = np.std(mcmc_samples) / (len(mcmc_samples) ** 0.5)\n"),
        ("moderate", "iid_sem_n_alias", "import numpy as np\nN = len(posterior_samples)\nerr = posterior_samples.std() / np.sqrt(N)\n"),
        ("moderate", "iid_sem_scipy_chain", "from scipy.stats import sem\nerr = sem(chain)\n"),
        ("moderate", "iid_sem_scipy_mcmc", "import scipy.stats as stats\nerr = stats.sem(mcmc_samples)\n"),
        ("moderate", "iid_sem_md_energy_std", "import MDAnalysis as mda\nimport numpy as np\nerr = np.std(md_energy) / np.sqrt(len(md_energy))\n"),
        ("severe", "iid_sem_md_traj_sem", "import mdtraj as md\nfrom scipy.stats import sem\nerr = sem(traj_rmsd)\n"),
        ("severe", "iid_sem_openmm_pot_e", "import openmm\nimport numpy as np\nerr = np.std(pot_energy_traj) / np.sqrt(len(pot_energy_traj))\n"),
        ("severe", "iid_sem_lammps_energies", "import lammps\nimport numpy as np\nerr = np.std(energies) / np.sqrt(len(energies))\n"),
        ("severe", "emcee_burned_but_iid_sem", "import emcee\nimport numpy as np\nchain = sampler.get_chain(discard=500, flat=True)\nerr = np.std(chain, axis=0) / np.sqrt(len(chain))\n"),
        ("severe", "emcee_both_unburned_and_iid", "import emcee\nimport numpy as np\nchain = sampler.get_chain(flat=True)\nerr = np.std(chain) / np.sqrt(len(chain))\n"),
        ("severe", "iid_sem_math_sqrt", "import math\nimport numpy as np\nerr = np.std(walker_chain) / math.sqrt(len(walker_chain))\n"),
        ("severe", "iid_sem_scipy_traj_obs", "from scipy.stats import sem\nerr = sem(observable_traj)\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_mcmc_code):
        _eval_code(f"PHY003_fault_mcmc_{i:02d}", True, inten, st, src)

    return records


# =============================================================================
# RULE 4: PHY-004 (Thermodynamic, Conservation-Law & Physical Hard Bounds)
# =============================================================================
def run_phy004_benchmark(rng: np.random.Generator, profile: ProfileSpec) -> list[dict[str, Any]]:
    _ = rng
    records: list[dict[str, Any]] = []

    def _rec(cid: str, faulty: bool, inten: str, st: str, alerts: list[Any], rt_ms: float) -> None:
        matched = [a for a in alerts if a.rule_id == "PHY-004"]
        records.append(
            {
                "module": "PHY-004",
                "case_id": cid,
                "ground_truth_faulty": faulty,
                "intensity": inten,
                "subtype": st,
                "predicted_faulty": len(matched) > 0,
                "n_alerts": len(matched),
                "rule_ids": sorted({a.rule_id for a in alerts}),
                "priorities": sorted({a.priority for a in matched}),
                "runtime_ms": round(rt_ms, 4),
            }
        )

    def _eval_tbl(cid: str, faulty: bool, inten: str, st: str, tbl: TableData) -> None:
        t0 = time.perf_counter()
        alerts = check_phy004_tabular([tbl], profile=profile)
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    def _eval_code(cid: str, faulty: bool, inten: str, st: str, src: str) -> None:
        doc = CodeDocument(f"{cid}.py", "python", src)
        t0 = time.perf_counter()
        alerts = check_phy004_code(doc, profile=profile)
        _rec(cid, faulty, inten, st, alerts, (time.perf_counter() - t0) * 1000.0)

    # --- 50 Clean Negative Controls ---
    clean_tbls: list[tuple[str, TableData]] = [
        ("clean_kelvin_zero_and_pos", TableData("t", ["S", "temp_k", "t_eff_k"], [["A", 0.0, 5778.0], ["B", 4.2, 3100.0]])),
        ("clean_celsius_neg", TableData("t", ["S", "temp_c", "Temperature (°C)"], [["A", -196.0, -40.0], ["B", 25.0, 0.0]])),
        ("clean_fahrenheit_neg", TableData("t", ["S", "temp_f", "T [F]"], [["A", -40.0, -10.0]])),
        ("clean_delta_t_neg", TableData("t", ["S", "delta_t", "temp_k_diff"], [["A", -15.2, -3.4]])),
        ("clean_tra_unit_exact", TableData("t", ["S", "transmittance", "reflectance", "absorptance"], [["Glass", 0.85, 0.10, 0.05], ["Mirror", 0.0, 0.98, 0.02]])),
        ("clean_tra_pct_exact", TableData("t", ["S", "transmittance (%)", "reflectance (%)", "absorptance (%)"], [["Film", 45.0, 35.0, 20.0]])),
        ("clean_tra_pct_inferred", TableData("t", ["S", "transmittance", "reflectance", "absorptance"], [["F1", 50.0, 30.0, 20.0], ["F2", 40.0, 40.0, 20.0]])),
        ("clean_emissivity_albedo", TableData("t", ["S", "emissivity", "albedo", "bond_albedo"], [["Earth", 0.95, 0.30, 0.306]])),
        ("clean_absorbance_gt_1", TableData("t", ["S", "absorbance"], [["SampleA", 2.45], ["SampleB", 3.10]])),
        ("clean_geometric_albedo_gt_1", TableData("t", ["Moon", "geometric_albedo"], [["Enceladus", 1.38], ["Europa", 0.67]])),
        ("clean_active_gain_lasing", TableData("active_gain_cavity", ["Mode", "transmittance", "reflectance"], [["Laser", 1.45, 0.80]])),
        ("clean_opt_diff_signed", TableData("t", ["S", "delta_transmittance", "reflectance_diff"], [["A", -0.12, -0.05]])),
        ("clean_eff_unit", TableData("t", ["D", "efficiency", "pce", "carnot_efficiency"], [["Cell", 0.26, 0.258, 0.85]])),
        ("clean_eff_pct", TableData("t", ["D", "efficiency (%)", "thermal_efficiency (%)"], [["Engine", 42.5, 48.0]])),
        ("clean_cop_heat_pump", TableData("t", ["D", "cop", "seer", "eer"], [["HP1", 4.3, 18.5, 13.2]])),
        ("clean_iqe_eqe_singlet_fission", TableData("t", ["D", "iqe", "eqe", "quantum_yield"], [["SF1", 1.65, 145.0, 1.82]])),
        ("clean_mie_scattering_eff", TableData("t", ["P", "scattering_efficiency", "extinction_efficiency"], [["Mie", 2.45, 3.80]])),
        ("clean_heat_pump_row_exempt", TableData("t", ["Device", "efficiency"], [["Heat_pump", 3.6], ["Carnot_engine", 0.55]])),
        ("clean_nonneg_scalars", TableData("t", ["S", "cross_section", "half_life", "luminosity", "mass_msun"], [["A", 1e-24, 1600.0, 3.8e26, 1.0]])),
        ("clean_more_nonneg_scalars", TableData("t", ["S", "wavelength_nm", "frequency_hz", "pressure_pa", "density_kg_m3"], [["A", 532.0, 5.6e14, 101325.0, 1.225]])),
        ("clean_snr_flux_visc", TableData("t", ["S", "snr", "flux_density", "specific_heat", "viscosity"], [["A", 25.0, 1.2, 4184.0, 0.001]])),
        ("clean_snr_db_neg", TableData("t", ["S", "snr_db", "SNR (dB)"], [["Weak", -6.5, -3.2]])),
        ("clean_log_scalars_neg", TableData("t", ["S", "log_luminosity", "log10_mass", "log_cross_section"], [["A", -2.5, -1.3, -24.1]])),
        ("clean_flux_diff_heat_flux", TableData("t", ["S", "flux_diff", "heat_flux", "magnetic_flux"], [["A", -0.4, -25.0, -0.05]])),
        ("clean_charge_spin_density", TableData("t", ["S", "charge_density", "spin_density", "overdensity"], [["A", -1.6e-19, -0.5, -0.3]])),
        ("clean_dark_energy_pressure", TableData("dark_energy_eos", ["Model", "pressure_pa"], [["LCDM", -1.0e-9]])),
        ("clean_gauge_pressure", TableData("t", ["S", "gauge_pressure_pa"], [["Vacuum", -50000.0]])),
        ("clean_signed_energies", TableData("t", ["S", "binding_energy", "potential_energy", "free_energy", "formation_energy"], [["H", -13.6, -27.2, -5.4, -3.2]])),
        ("clean_astro_mag_radvel", TableData("t", ["Star", "magnitude", "radial_velocity", "velocity_kms"], [["Sirius", -1.46, -5.5, -22.3]])),
        ("clean_log_likelihood_z", TableData("t", ["M", "log_likelihood", "log_prob", "log_z"], [["M1", -1240.5, -88.2, -1310.1]])),
        ("clean_spin_charge_mag", TableData("t", ["P", "spin", "charge", "magnetization", "polarization"], [["e-", -0.5, -1.0, -0.8, -0.3]])),
        ("clean_relativistic_valid", TableData("t", ["Jet", "v_over_c", "beta_rel", "relativistic_beta"], [["J1", 0.995, -0.85, 0.9999]])),
        ("clean_bare_beta_gt_1", TableData("t", ["Plasma", "beta"], [["Tokamak", 3.8], ["SolarWind", 1.5]])),
        ("clean_apparent_superluminal", TableData("t", ["Quasar", "apparent_v_over_c", "beta_app"], [["3C273", 8.2, 6.5]])),
        ("clean_diff_cross_section_pos", TableData("t", ["Ang", "differential_cross_section"], [[30.0, 0.045], [60.0, 0.012]])),
        ("clean_cross_section_diff_neg", TableData("t", ["Run", "cross_section_diff"], [["R1", -0.02]])),
        ("clean_hamiltonian_eigenval", TableData("t", ["Mode", "hamiltonian", "eigenvalue"], [["E0", -4.5, -4.5]])),
        ("clean_chem_potential", TableData("t", ["T", "chemical_potential"], [[300, -0.45]])),
        ("clean_transposed_valid", TableData("t", ["Quantity", "Run1", "Run2"], [["temp_k", 300.0, 450.0], ["v_over_c", 0.4, 0.8]])),
        ("clean_excel_err_deferred", TableData("t", ["S", "temp_k"], [["A", "#DIV/0!"], ["B", 300.0]])),
    ]
    for i, (st, tbl) in enumerate(clean_tbls):
        _eval_tbl(f"PHY004_clean_tbl_{i:02d}", False, "clean", st, tbl)

    clean_codes = [
        ("clean_code_kelvin", "temp_k = 298.15\nt_eff_k = 5778.0\n"),
        ("clean_code_celsius", "temp_c = -196.0\ndelta_t = -12.5\n"),
        ("clean_code_tra_dict", "opt = {'transmittance': 0.5, 'reflectance': 0.3, 'absorptance': 0.2}\n"),
        ("clean_code_bare_beta", "beta = 4.2\n"),
        ("clean_code_cop_eqe", "cop = 3.9\neqe = 1.45\nquantum_yield = 1.6\n"),
        ("clean_code_sentinel", "temp_k = -1\ncross_section = -999\n"),
        ("clean_code_best_init", "best_efficiency = -1.0\n"),
        ("clean_code_comparison", "if temp_k < 0:\n    raise ValueError('negative kelvin')\n"),
        ("clean_code_dead_if_false", "if False:\n    temp_k = -50.0\n    v_over_c = 2.0\n"),
        ("clean_code_comment", "# temp_k = -10.0\ntemp_k = 77.0\n"),
    ]
    for i, (st, src) in enumerate(clean_codes):
        _eval_code(f"PHY004_clean_code_{i:02d}", False, "clean", st, src)

    # --- 50 Fault-Injected Positives (17 mild, 17 moderate, 16 severe) ---
    fault_tbls: list[tuple[str, str, TableData]] = [
        # 8 Kelvin tabular faults
        ("mild", "temp_k_neg_small", TableData("t", ["S", "temp_k"], [["A", -0.5], ["B", 300.0]])),
        ("mild", "temperature_k_neg", TableData("t", ["S", "temperature_k"], [["A", -2.1], ["B", 290.0]])),
        ("moderate", "t_kelvin_neg", TableData("t", ["S", "t_kelvin"], [["A", -15.0], ["B", 77.0]])),
        ("moderate", "t_k_neg", TableData("t", ["S", "t_k"], [["A", -40.0], ["B", 100.0]])),
        ("moderate", "t_eff_k_neg", TableData("t", ["Star", "t_eff_k"], [["S1", -500.0], ["S2", 5800.0]])),
        ("severe", "header_unit_K_neg", TableData("t", ["S", "Temperature (K)"], [["A", -273.15], ["B", 300.0]])),
        ("severe", "header_bracket_K_neg", TableData("t", ["S", "T_surf [K]"], [["A", -120.0], ["B", 400.0]])),
        ("severe", "transposed_kelvin_neg", TableData("t", ["Quantity", "M1", "M2"], [["temp_k", 300.0, -25.0]])),
        # 11 Optical fractions & T+R+A conservation faults
        ("mild", "transmittance_gt_1", TableData("t", ["S", "transmittance"], [["A", 1.03], ["B", 0.85]])),
        ("mild", "reflectance_neg", TableData("t", ["S", "reflectance"], [["A", -0.02], ["B", 0.40]])),
        ("mild", "absorptance_gt_1", TableData("t", ["S", "absorptance"], [["A", 1.05], ["B", 0.50]])),
        ("mild", "emissivity_gt_1", TableData("t", ["S", "emissivity"], [["A", 1.08], ["B", 0.92]])),
        ("moderate", "albedo_neg", TableData("t", ["P", "albedo"], [["P1", -0.10], ["P2", 0.30]])),
        ("moderate", "albedo_gt_1", TableData("t", ["P", "bond_albedo"], [["P1", 1.15], ["P2", 0.40]])),
        ("moderate", "transmittance_pct_gt_100", TableData("t", ["S", "transmittance (%)"], [["A", 104.5], ["B", 88.0]])),
        ("mild", "tra_sum_gt_1_mild", TableData("t", ["S", "transmittance", "reflectance", "absorptance"], [["F1", 0.50, 0.35, 0.18]])),
        ("moderate", "tra_sum_gt_1_mod", TableData("t", ["S", "transmittance", "reflectance", "absorptance"], [["F1", 0.60, 0.45, 0.15]])),
        ("severe", "tr_pair_sum_gt_1", TableData("t", ["S", "transmittance", "reflectance"], [["F1", 0.75, 0.55]])),
        ("severe", "tra_pct_sum_gt_100", TableData("t", ["S", "transmittance (%)", "reflectance (%)", "absorptance (%)"], [["F1", 55.0, 40.0, 25.0]])),
        # 8 Efficiency tabular faults
        ("mild", "efficiency_gt_1", TableData("t", ["D", "efficiency"], [["D1", 1.04], ["D2", 0.42]])),
        ("mild", "pce_neg", TableData("t", ["D", "pce"], [["D1", -0.02], ["D2", 0.24]])),
        ("moderate", "thermal_efficiency_gt_100pct", TableData("t", ["D", "thermal_efficiency (%)"], [["D1", 112.0], ["D2", 45.0]])),
        ("moderate", "carnot_efficiency_gt_1", TableData("t", ["D", "carnot_efficiency"], [["D1", 1.18], ["D2", 0.65]])),
        ("moderate", "pce_pct_gt_100", TableData("t", ["D", "power_conversion_efficiency (%)"], [["D1", 108.5], ["D2", 26.1]])),
        ("severe", "efficiency_neg_large", TableData("t", ["D", "efficiency"], [["D1", -0.35], ["D2", 0.50]])),
        ("severe", "pce_135_pct", TableData("t", ["D", "pce"], [["D1", 24.5], ["D2", 135.0]])),
        ("severe", "transposed_eff_bad", TableData("t", ["Metric", "M1", "M2"], [["carnot_efficiency", 0.60, 1.25]])),
        # 12 Strictly non-negative physical scalars
        ("mild", "cross_section_neg", TableData("t", ["S", "cross_section"], [["A", -0.01], ["B", 1.2]])),
        ("mild", "half_life_neg", TableData("t", ["Iso", "half_life"], [["I1", -0.5], ["I2", 5730.0]])),
        ("mild", "luminosity_neg", TableData("t", ["Star", "luminosity"], [["S1", -0.1], ["S2", 2.5]])),
        ("mild", "mass_msun_neg", TableData("t", ["Star", "mass_msun"], [["S1", -0.2], ["S2", 1.4]])),
        ("moderate", "wavelength_nm_neg", TableData("t", ["Line", "wavelength_nm"], [["L1", -532.0], ["L2", 656.3]])),
        ("moderate", "frequency_hz_neg", TableData("t", ["Sig", "frequency_hz"], [["S1", -1e9], ["S2", 2.4e9]])),
        ("moderate", "pressure_pa_neg", TableData("t", ["Gas", "pressure_pa"], [["G1", -150.0], ["G2", 101325.0]])),
        ("moderate", "density_kg_m3_neg", TableData("t", ["Mat", "density_kg_m3"], [["M1", -2.5], ["M2", 1000.0]])),
        ("severe", "snr_neg", TableData("t", ["Obs", "snr"], [["O1", -12.0], ["O2", 18.5]])),
        ("severe", "flux_density_neg", TableData("t", ["Src", "flux_density"], [["S1", -4.5], ["S2", 12.0]])),
        ("severe", "specific_heat_neg", TableData("t", ["Mat", "specific_heat"], [["M1", -418.0], ["M2", 4184.0]])),
        ("severe", "viscosity_neg", TableData("t", ["Fl", "viscosity"], [["F1", -0.05], ["F2", 0.001]])),
        # 4 Relativistic speed ratio tabular faults
        ("mild", "v_over_c_gt_1", TableData("t", ["P", "v_over_c"], [["P1", 1.02], ["P2", 0.80]])),
        ("moderate", "v_over_c_neg_gt_1", TableData("t", ["P", "v_over_c"], [["P1", -1.15], ["P2", 0.50]])),
        ("moderate", "beta_rel_gt_1", TableData("t", ["P", "beta_rel"], [["P1", 1.28], ["P2", 0.90]])),
        ("severe", "relativistic_beta_gt_1", TableData("t", ["P", "relativistic_beta"], [["P1", 2.40], ["P2", 0.99]])),
    ]
    for i, (inten, st, tbl) in enumerate(fault_tbls):
        _eval_tbl(f"PHY004_fault_tbl_{i:02d}", True, inten, st, tbl)

    fault_codes = [
        ("mild", "code_kelvin_neg", "temp_k = -5.5\n"),
        ("mild", "code_dict_kelvin_neg", "res = {'t_eff_k': -120.0}\n"),
        ("moderate", "code_tra_dict_sum", "opt = {'transmittance': 0.65, 'reflectance': 0.45, 'absorptance': 0.10}\n"),
        ("moderate", "code_efficiency_gt_1", "carnot_efficiency = 1.15\n"),
        ("severe", "code_v_over_c_gt_1", "v_over_c = 1.42\n"),
        ("severe", "code_dict_beta_rel", "jet = {'beta_rel': 1.85}\n"),
        ("severe", "code_half_life_neg", "half_life = -12.4\n"),
    ]
    for i, (inten, st, src) in enumerate(fault_codes):
        _eval_code(f"PHY004_fault_code_{i:02d}", True, inten, st, src)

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
    profile = load_profile_by_name("physics_compmath")
    t_all = time.perf_counter()

    r1 = run_phy001_benchmark(rng)
    r2 = run_phy002_benchmark(rng)
    r3 = run_phy003_benchmark(rng)
    r4 = run_phy004_benchmark(rng, profile)

    all_recs = r1 + r2 + r3 + r4
    summaries = [
        _summarize("PHY-001", r1),
        _summarize("PHY-002", r2),
        _summarize("PHY-003", r3),
        _summarize("PHY-004", r4),
    ]
    overall = _summarize("OVERALL", all_recs)
    wall_ms = round((time.perf_counter() - t_all) * 1000.0, 2)

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "phys_benchmark_results.json"
    csv_path = out_dir / "phys_benchmark_summary.csv"

    errors = [r for r in all_recs if r["ground_truth_faulty"] != r["predicted_faulty"]]
    payload = {
        "benchmark": "sciaudit_physics_compmath_400_v1",
        "domain": "physics_compmath",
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

    print(f"SciAudit [physics_compmath] | 400-Case Synthetic Fault Benchmark (seed={SEED}) | wall={wall_ms:.1f} ms")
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
