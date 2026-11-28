"""Comprehensive unit & integration tests for Discipline #7 (`physics_compmath`).

Covers:
  - Declarative `physics_compmath.yaml` axiom card loading & strict zero heavy dependencies
  - Repo DNA Auto-Profiler routing (Astro, Quantum, MD, PINN/NeuralOp, FEM, conditional libs/exts)
    AND strict zero-cross-talk on clinical, materials_chem, omics_bio, geo_env_ts,
    neuro_psych_econ, ai_cv_nlp, and general_ml synthetic repos
  - PHY-001: MD trajectory & astrophysics source/sky-coord split leakage (tabular, AST,
             and repo table-to-code linkage) vs grouped & chronological block controls
  - PHY-002: PINN / Neural Operator / QML test-set model/weight selection & cherry-picking,
             pre-split global scaling / background / SVD-POD / Dataset.__init__ leakage,
             and narrow strict 0-FP Inverse Crime vs clean controls
  - PHY-003: Quantum mechanics hard axioms (fidelity, purity, concurrence, trace_distance,
             entropy, density-matrix trace & positivity, CHSH Tsirelson bound, VQC test opt)
             & unburned `emcee` / naive IID MCMC/MD SEM vs auto-warmup & ESS-adjusted controls
  - PHY-004: Thermodynamic Kelvin, optical T/R/A bounds & energy conservation, efficiency,
             non-negative physical scalars & relativistic v/c bounds + STAT-006 deduplication
  - End-to-end `audit_directory(..., profiles="auto")` and CLI `python -m sciaudit scan`
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from sciaudit import (
    CodeDocument,
    TableData,
    audit_directory,
    audit_table_stats,
    discover_builtin_profiles,
    list_registered_domains,
    profile_directory,
)
from sciaudit.domains.physics_compmath import (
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
from sciaudit.io_utils import write_xlsx
from sciaudit.profiles.loader import load_profile_by_name


class TestPhysicsProfileZeroDepsAndProfiler(unittest.TestCase):
    def test_profile_yaml_loads_and_gates_shared_imports(self) -> None:
        profiles = discover_builtin_profiles()
        self.assertIn("physics_compmath", profiles)
        p = load_profile_by_name("physics_compmath")
        self.assertEqual(p.name, "physics_compmath")
        self.assertEqual(p.domain_plugin, "physics_compmath")
        self.assertEqual(set(p.enabled_primitives), {"taint_ast", "leakage", "statcheck", "contract"})

        # Shared/generic libraries MUST NOT be in unconditional detect_imports
        low_uncond = {x.lower() for x in p.detect_imports}
        for generic in ("torch", "jax", "flax", "optax", "equinox", "ase", "pymatgen", "sympy", "arviz", "pymc", "numpyro", "sklearn", "numpy"):
            self.assertNotIn(generic, low_uncond)

        for req in (
            "astropy", "healpy", "lightkurve", "emcee", "dynesty", "ultranest", "bilby",
            "gwpy", "pycbc", "uproot", "awkward", "iminuit", "qiskit", "pennylane", "qutip",
            "cirq", "pyscf", "quspin", "netket", "deepxde", "neuralop", "modulus", "fenics",
            "dolfin", "dolfinx", "firedrake", "dedalus", "fipy", "MDAnalysis", "mdtraj",
            "openmm", "hoomd", "lammps", "schnetpack", "nequip", "mace", "deepmd", "pysr",
            "pysindy", "diffrax", "cobaya", "camb", "classy", "yt", "pynbody", "galpy",
            "sunpy", "plasmapy", "pymbar", "alchemlyb", "meep", "kwant", "triqs",
        ):
            self.assertIn(req, p.detect_imports)

        for cond in ("jax", "flax", "optax", "ase", "pymatgen", "sympy", "arviz", "pymc", "numpyro", "torch", "equinox"):
            self.assertIn(cond, p.conditional_imports)

        for ext in (".fits", ".root", ".traj", ".dcd", ".xtc", ".trr", ".lammpstrj", ".qasm", ".h5", ".hdf5"):
            self.assertIn(ext, p.detect_extensions)
        cond_exts = p.extra.get("conditional_extensions", {})
        self.assertIn(".h5", cond_exts)
        self.assertIn(".hdf5", cond_exts)

        low_spec = set(p.extra.get("low_specificity_columns", []))
        for col in ("source_id", "frame_id", "sim_id", "object_id", "albedo", "snr"):
            self.assertIn(col, low_spec)

        for sc in (
            "log_likelihood", "log_prob", "log_z", "binding_energy", "potential_energy",
            "free_energy", "formation_energy", "hamiltonian", "eigenvalue", "delta_t",
            "delta_e", "magnitude", "mag", "flux_diff", "velocity_kms", "radial_velocity",
            "spin", "charge", "chemical_potential", "magnetization", "polarization",
        ):
            self.assertIn(sc, p.signed_unbounded_columns)

    def test_zero_heavy_dependencies_in_physics_files(self) -> None:
        engine_root = Path(__file__).resolve().parent.parent
        files = [
            *sorted((engine_root / "sciaudit" / "domains" / "physics_compmath").glob("*.py")),
            engine_root / "tests" / "test_physics_compmath.py",
        ]
        bench = engine_root / "benchmarks" / "run_phys_benchmark.py"
        if bench.exists():
            files.append(bench)
        forbidden = {
            "yaml", "pyyaml", "pandas", "scipy", "sklearn", "scikit_learn",
            "astropy", "qiskit", "pennylane", "jax", "torch", "mdanalysis",
            "mdtraj", "openmm", "emcee", "pymc", "sympy", "deepxde", "openpyxl",
        }
        offenders: list[tuple[str, str]] = []
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0].lower() in forbidden:
                            offenders.append((f.name, a.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0].lower() in forbidden:
                        offenders.append((f.name, node.module))
        self.assertEqual(offenders, [], f"Forbidden heavy imports found: {offenders}")

    def test_auto_profiler_positive_physics_and_zero_crosstalk_disciplines_1_to_6(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Positive physics/compmath repos
            positives = {
                "astro": ("catalog.py", "from astropy.io import fits\nimport lightkurve as lk\nimport emcee\n", "obs.fits"),
                "quantum": ("vqc.py", "import pennylane as qml\nfrom qiskit import QuantumCircuit\n", "bell.qasm"),
                "md": ("analyze.py", "import MDAnalysis as mda\nimport pymbar\n", "prod.dcd"),
                "pinn": ("solve_ns.py", "import deepxde as dde\nimport jax\n# navier_stokes pinn\n", None),
                "fem": ("poisson.py", "import dolfinx\nimport firedrake\n", None),
                "cond_jax_pinn": ("fno_jax.py", "import jax\nimport flax\nimport optax\n# fourier_neural_operator navier_stokes\n", "fields.h5"),
            }
            for name, (fname, code, extra_f) in positives.items():
                d = root / name
                d.mkdir()
                (d / fname).write_text(code, encoding="utf-8")
                if extra_f:
                    (d / extra_f).write_bytes(b"STUB")
                det = profile_directory(d)
                self.assertIn("physics_compmath", det.active_profiles, f"{name} missed physics_compmath: {det.active_profiles}")

            # Strict zero-cross-talk on Disciplines #1-#6 + general_ml
            # 1. Clinical
            d_clin = root / "clin"
            d_clin.mkdir()
            (d_clin / "surv.py").write_text("from lifelines import CoxPHFitter\nimport torch\nimport pymc as pm\n", encoding="utf-8")
            (d_clin / "cohort.csv").write_text("patient_id,egfr,creatinine,survival_time\nP1,72,1.0,365\n", encoding="utf-8")
            (d_clin / "model.h5").write_bytes(b"KERAS_H5")
            self.assertEqual(profile_directory(d_clin).active_profiles, ["clinical"])

            # 2. Materials/Chem (including ase, pymatgen, sympy, torch, langevin, bulk_modulus!)
            d_mat = root / "matchem"
            d_mat.mkdir()
            (d_mat / "catalyst.py").write_text(
                "from rdkit import Chem\nimport pymatgen\nimport ase\nimport sympy\nimport torch\n"
                "def langevin_sample(bulk_modulus, band_gap, formation_energy):\n    return bulk_modulus\n",
                encoding="utf-8",
            )
            (d_mat / "props.csv").write_text("mp_id,formula,band_gap,formation_energy\nmp-1,TiO2,3.1,-3.2\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_mat).active_profiles, ["materials_chem"])

            # 3. Omics/Bio
            d_om = root / "omics"
            d_om.mkdir()
            (d_om / "sc.py").write_text("import scanpy as sc\nimport torch\n", encoding="utf-8")
            (d_om / "deg.csv").write_text("gene_symbol,log2fc,padj,source_id\nTP53,-2.3,1e-6,S1\n", encoding="utf-8")
            (d_om / "counts.h5").write_bytes(b"H5")
            self.assertEqual(profile_directory(d_om).active_profiles, ["omics_bio"])

            # 4. Geo/Env
            d_geo = root / "geo"
            d_geo.mkdir()
            (d_geo / "rs.py").write_text("import rasterio\nimport xarray as xr\n", encoding="utf-8")
            (d_geo / "hydro.csv").write_text("station_id,streamflow,albedo,ndvi\nST1,12.4,0.22,0.65\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_geo).active_profiles, ["geo_env_ts"])

            # 5. Neuro/Psych/Econ
            d_npe = root / "npe"
            d_npe.mkdir()
            (d_npe / "eeg.py").write_text("import mne\nimport pymc as pm\nimport arviz as az\nimport torch\n", encoding="utf-8")
            (d_npe / "sub.csv").write_text("participant_id,reaction_time,snr\nS1,412,12.5\n", encoding="utf-8")
            self.assertEqual(profile_directory(d_npe).active_profiles, ["neuro_psych_econ"])

            # 6. AI/CV/NLP (with jax/flax/optax + source_id/frame_id + .h5)
            d_ai = root / "aicv"
            d_ai.mkdir()
            (d_ai / "vit.py").write_text(
                "import torchvision\nimport transformers\nimport jax\nimport flax\nimport optax\n"
                "energy = 0.0\nloss = 1.0\ngrid = None\nforce = 0\nstate = {}\nwave = 1\nfield = 'a'\nbeta = 0.9\nalpha = 0.1\ntemp = 1.0\n",
                encoding="utf-8",
            )
            (d_ai / "meta.csv").write_text("coco_id,source_id,frame_id,accuracy\n1,s1,0,0.91\n", encoding="utf-8")
            (d_ai / "weights.h5").write_bytes(b"H5")
            self.assertEqual(profile_directory(d_ai).active_profiles, ["ai_cv_nlp"])

            # 7. Generic ML with generic tokens (energy, loss, grid, force, state, wave, field, beta, alpha, temp, data)
            d_gen = root / "generic"
            d_gen.mkdir()
            (d_gen / "train.py").write_text(
                "import torch\nimport jax\nimport sympy\nimport pymc\nimport arviz\n"
                "energy = loss = grid = force = state = wave = field = beta = alpha = temp = data = 1.0\n",
                encoding="utf-8",
            )
            self.assertEqual(profile_directory(d_gen).active_profiles, ["general_ml"])


class TestPHY001TrajectoryAndAstroSplitLeakage(unittest.TestCase):
    def test_tabular_group_sky_coord_and_consecutive_frame_leakage(self) -> None:
        # 1. Shared traj_id across train/test (interleaved frames) -> P0 CRITICAL
        tr = TableData("train", ["traj_id", "frame_id", "pot_e"], [["T1", 0, -10.1], ["T1", 2, -10.2], ["T2", 0, -9.8]])
        te = TableData("test", ["traj_id", "frame_id", "pot_e"], [["T1", 1, -10.15], ["T1", 3, -10.25], ["T3", 0, -9.5]])
        alerts = audit_phys_split_tables(tr, te)
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P0" for a in alerts))

        # 2. Near-duplicate (ra, dec) including RA 0/360 wraparound -> P0 CRITICAL
        tr_sky = TableData("train", ["ra", "dec", "mag"], [[359.9998, 12.3450, 18.1], [120.0, -30.0, 19.2]])
        te_sky = TableData("test", ["ra", "dec", "mag"], [[0.0001, 12.3451, 18.2], [210.0, 45.0, 17.5]])
        alerts_sky = audit_phys_split_tables(tr_sky, te_sky)
        self.assertTrue(any(a.rule_id == "PHY-001" and a.evidence.get("leakage_type") == "near_duplicate_sky_coordinates" for a in alerts_sky))

        # 3. Single-trajectory interleaved consecutive frames (no traj_id col) -> P0 CRITICAL
        tbl_fr = TableData(
            "md_frames",
            ["frame_id", "split", "force_norm"],
            [[0, "train", 1.1], [1, "test", 1.12], [2, "train", 1.15], [3, "test", 1.14], [4, "train", 1.2]],
        )
        alerts_fr = check_phy001_tabular([tbl_fr])
        self.assertTrue(any(a.rule_id == "PHY-001" and a.evidence.get("leakage_type") == "consecutive_trajectory_frame_leakage" for a in alerts_fr))

        # 4. CV fold source_id overlap -> P0 CRITICAL
        tbl_cv = TableData(
            "gaia_cv",
            ["gaia_id", "fold", "flux"],
            [["G101", 0, 10.2], ["G101", 1, 10.4], ["G102", 0, 8.1], ["G103", 1, 9.2]],
        )
        alerts_cv = check_phy001_tabular([tbl_cv])
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P0" for a in alerts_cv))

    def test_tabular_clean_grouped_and_chronological_zero_fp(self) -> None:
        # 1. Clean grouped trajectories (both starting at frame 0!) -> 0 FP
        tr = TableData("train", ["traj_id", "frame_id", "energy"], [["T1", 0, -5.0], ["T1", 1, -5.1], ["T2", 0, -4.8], ["T2", 1, -4.9]])
        te = TableData("test", ["traj_id", "frame_id", "energy"], [["T3", 0, -6.0], ["T3", 1, -6.1], ["T4", 0, -5.5], ["T4", 1, -5.6]])
        self.assertEqual(audit_phys_split_tables(tr, te), [])

        # 2. Strictly chronological frame-block split on same trajectory (max(train) < min(test)) -> 0 FP
        tr_ch = TableData("train", ["traj_id", "frame_id", "energy"], [["T1", i, -5.0] for i in range(0, 80)])
        te_ch = TableData("test", ["traj_id", "frame_id", "energy"], [["T1", i, -5.1] for i in range(80, 100)])
        self.assertEqual(audit_phys_split_tables(tr_ch, te_ch), [])

        # 3. Clean separated sky coordinates (> 0.05 deg) -> 0 FP
        tr_s = TableData("train", ["ra", "dec", "redshift"], [[10.0, 20.0, 0.2], [50.0, -10.0, 0.4]])
        te_s = TableData("test", ["ra", "dec", "redshift"], [[10.5, 20.5, 0.3], [90.0, 15.0, 0.5]])
        self.assertEqual(audit_phys_split_tables(tr_s, te_s), [])

    def test_code_ast_and_table_linkage_vs_clean_splitters(self) -> None:
        # Explicit MD trajectory + train_test_split -> P0 CRITICAL
        md_bad = CodeDocument(
            "train_md.py",
            "python",
            "import MDAnalysis as mda\nfrom sklearn.model_selection import train_test_split\n"
            "u = mda.Universe('top.pdb', 'prod.dcd')\n"
            "X_tr, X_te = train_test_split(frames, test_size=0.2)\n",
        )
        alerts_md = check_phy001_code(md_bad)
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P0" for a in alerts_md))

        # Permutation + slice on astro lightcurve -> P0 CRITICAL
        astro_perm = CodeDocument(
            "lc_split.py",
            "python",
            "import lightkurve as lk\nimport numpy as np\n"
            "idx = np.random.permutation(len(lc_data))\n"
            "train_lc = lc_data[idx[:800]]\ntest_lc = lc_data[idx[800:]]\n",
        )
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P0" for a in check_phy001_code(astro_perm)))

        # Broad MD/MLIP library (nequip) without explicit repeated entity -> P1 HIGH
        mlip_p1 = CodeDocument(
            "train_mlip.py",
            "python",
            "import nequip\nfrom sklearn.model_selection import KFold\n"
            "kf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(X):\n    pass\n",
        )
        alerts_p1 = check_phy001_code(mlip_p1)
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P1" for a in alerts_p1))

        # Live-FP Regression Shield #5: bare `import astropy` (synthetic SEDs) and `import healpy` + `.fits` (unique HEALPix pixels) -> 0 FP!
        astro_sed_clean = CodeDocument(
            "sbi_runner.py",
            "python",
            "import astropy.units as u\nfrom sklearn.model_selection import train_test_split\n"
            "X_tr, X_te = train_test_split(synthetic_seds, test_size=0.2)\n",
        )
        healpy_map_clean = CodeDocument(
            "io.py",
            "python",
            "import healpy as hp\nfrom sklearn.model_selection import KFold\n"
            "m = hp.read_map('sky_map.fits')\nkf = KFold(n_splits=5, shuffle=True)\nfor tr, te in kf.split(m):\n    pass\n",
        )
        self.assertEqual(check_phy001_code(astro_sed_clean), [])
        self.assertEqual(check_phy001_code(healpy_map_clean), [])

        # Repo table-to-code linkage upgrades generic CSV reader script to P0 CRITICAL!
        repo_tbl = TableData(
            "sources.csv",
            ["source_id", "ra", "dec", "flux"],
            [["S1", 10.0, 20.0, 1.2], ["S1", 10.0001, 20.0, 1.3], ["S2", 40.0, -5.0, 2.1], ["S2", 40.0, -5.0, 2.2]],
            source_file="sources.csv",
        )
        rctx = _build_repo_phys_tables_ctx([repo_tbl])
        csv_script = CodeDocument(
            "fit_model.py",
            "python",
            "import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
            "df = pd.read_csv('sources.csv')\nX_tr, X_te = train_test_split(df, test_size=0.2)\n",
        )
        alerts_link = check_phy001_code(csv_script, repo_tables_ctx=rctx)
        self.assertTrue(any(a.rule_id == "PHY-001" and a.priority == "P0" for a in alerts_link))

        # Clean controls: GroupKFold, shuffle=False, unique traj_ids -> 0 FP
        clean_docs = [
            "import MDAnalysis as mda\nfrom sklearn.model_selection import GroupKFold\ngkf = GroupKFold(n_splits=5)\nfor tr, te in gkf.split(X, y, groups=traj_ids):\n    pass\n",
            "import mdtraj as md\nfrom sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split(frames, test_size=0.2, shuffle=False)\n",
            "import lightkurve as lk\nfrom sklearn.model_selection import train_test_split\nunique_sources = df['source_id'].unique()\ntr_s, te_s = train_test_split(unique_sources, test_size=0.2)\n",
        ]
        for i, src in enumerate(clean_docs):
            self.assertEqual(check_phy001_code(CodeDocument(f"clean_{i}.py", "python", src)), [])


class TestPHY002PinnSelectionPreSplitAndInverseCrime(unittest.TestCase):
    def test_part_a_test_selection_is_best_pinn_weights_and_cherry_pick(self) -> None:
        # 1. v0.4.1 split='test' + two-step is_best + unwrapped save_checkpoint -> single P0 CRITICAL (collapses P1 cherry-pick)
        src_is_best = (
            "for epoch in range(500):\n"
            "    train_step(pinn, x_colloc)\n"
            "    rel_l2 = evaluate(pinn, split='test')\n"
            "    is_best = rel_l2 < best_l2\n"
            "    if is_best:\n"
            "        best_l2 = rel_l2\n"
            "    save_checkpoint(pinn.state_dict(), is_best=is_best)\n"
        )
        alerts_ib = check_phy002_code(CodeDocument("pinn_train.py", "python", src_is_best))
        self.assertTrue(any(a.rule_id == "PHY-002" and a.priority == "P0" for a in alerts_ib))
        self.assertFalse(any(a.evidence.get("pattern") == "best_epoch_test_cherry_pick" for a in alerts_ib))

        # 2. PINN loss weight tuning on u_test -> P0 CRITICAL
        src_w = (
            "for step in range(1000):\n"
            "    loss.backward()\n"
            "    optimizer.step()\n"
            "    test_l2 = compute_l2(model(x_test), u_test)\n"
            "    if test_l2 > 0.05:\n"
            "        lambda_pde *= 2.0\n"
        )
        self.assertTrue(any(a.rule_id == "PHY-002" and a.priority == "P0" for a in check_phy002_code(CodeDocument("w.py", "python", src_w))))

        # 3. Pure best-epoch cherry-pick (no save) -> P1 HIGH
        src_ch = (
            "best_test_l2 = 1e9\n"
            "for ep in range(200):\n"
            "    train_epoch(fno, train_loader)\n"
            "    test_l2 = eval_fno(fno, test_loader)\n"
            "    best_test_l2 = min(best_test_l2, test_l2)\n"
        )
        alerts_ch = check_phy002_code(CodeDocument("fno_cherry.py", "python", src_ch))
        self.assertTrue(any(a.rule_id == "PHY-002" and a.priority == "P1" and a.evidence.get("pattern") == "best_epoch_test_cherry_pick" for a in alerts_ch))

        # 4. Clean val-gated logging + t_test non-leakage + Live-FP Shield #4 (RL-QAS env rollout & stats_file['test']) -> 0 FP
        clean_a = (
            "best_val_l2 = 1e9\n"
            "for ep in range(200):\n"
            "    train_epoch(fno, train_loader)\n"
            "    val_l2 = eval_fno(fno, val_loader)\n"
            "    test_l2 = eval_fno(fno, test_loader)\n"
            "    if val_l2 < best_val_l2:\n"
            "        best_val_l2 = val_l2\n"
            "        reported_test_l2 = test_l2\n"
            "        torch.save(fno.state_dict(), 'best.pt')\n"
            "t_test_stat, pval = ttest_ind(a, b)\n"
        )
        self.assertEqual(check_phy002_code(CodeDocument("clean_val.py", "python", clean_a)), [])

        rl_qas_clean = (
            "def agent_test(env, agent):\n"
            "    agent.epsilon = 0\n"
            "    state = env.reset()\n"
            "    for step in range(40):\n"
            "        action = agent.act(state)\n"
            "        state, reward, done, info = env.step(action)\n"
            "    err = agent.saver.stats_file['test'][-1]\n"
            "    if err < best_err:\n"
            "        torch.save(agent.policy_net.state_dict(), 'best_ansatz.pt')\n"
        )
        self.assertEqual(check_phy002_code(CodeDocument("rl_vqsd.py", "python", rl_qas_clean)), [])

    def test_part_b_presplit_scaling_bg_svd_pod_and_dataset_init(self) -> None:
        leaky_b = [
            "u_norm = (u - u.mean(axis=0)) / u.std(axis=0)\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n",
            "flux_clean = flux - np.median(flux, axis=0)\nf_tr, f_te = train_test_split(flux_clean, test_size=0.2)\n",
            "U, S, Vh = np.linalg.svd(snapshots, full_matrices=False)\ncoeffs = snapshots @ Vh[:16].T\nX_tr, X_te = train_test_split(coeffs, test_size=0.2)\n",
            "class PDEDataset(Dataset):\n    def __init__(self, u):\n        self.u = StandardScaler().fit_transform(u)\nds = PDEDataset(all_u)\ntr_ds, te_ds = random_split(ds, [800, 200])\n",
        ]
        for i, src in enumerate(leaky_b):
            alerts = check_phy002_code(CodeDocument(f"leaky_b_{i}.py", "python", src))
            self.assertTrue(any(a.rule_id == "PHY-002" and a.priority == "P0" for a in alerts), f"Missed Part B #{i}")

        clean_b = [
            # Per-sample spatial normalization (`axis=(1, 2)`) before split -> 0 FP!
            "u_norm = (u - u.mean(axis=(1, 2), keepdims=True)) / u.std(axis=(1, 2), keepdims=True)\nu_tr, u_te = train_test_split(u_norm, test_size=0.2)\n",
            # Standalone POD modal analysis (no train/test split) -> 0 FP!
            "U, S, Vh = np.linalg.svd(snapshots, full_matrices=False)\nnp.save('pod_modes.npy', Vh[:10])\n",
            # Post-split SVD on train snapshots only -> 0 FP!
            "u_tr, u_te = train_test_split(snapshots, test_size=0.2)\nU, S, Vh = np.linalg.svd(u_tr, full_matrices=False)\n",
            # Guarded Dataset.__init__ -> 0 FP!
            "class PDEDataset(Dataset):\n    def __init__(self, u, split='train', scaler=None):\n        if split == 'train':\n            self.u = StandardScaler().fit_transform(u)\nds = PDEDataset(u_train, split='train')\n",
        ]
        for i, src in enumerate(clean_b):
            self.assertEqual(check_phy002_code(CodeDocument(f"clean_b_{i}.py", "python", src)), [], f"FP on clean Part B #{i}")

    def test_part_c_narrow_inverse_crime_and_strict_shields(self) -> None:
        ic_bad = CodeDocument(
            "tomography_inverse.py",
            "python",
            "def solve_tomography_inverse(x_true, grid):\n"
            "    y_obs = forward_model(x_true, grid)\n"
            "    x_rec = solve_inverse(y_obs, forward_model, grid)\n"
            "    return x_rec\n",
        )
        alerts_ic = check_phy002_code(ic_bad)
        self.assertTrue(any(a.rule_id == "PHY-002" and a.priority == "P1" and a.evidence.get("pattern") == "inverse_crime_noiseless_same_operator" for a in alerts_ic))

        # Clean controls: noisy data, finer forward grid, MMS convergence test, non-inverse script
        ic_clean = [
            ("tomography_noisy.py", "y_obs = forward_model(x_true, grid) + 0.05 * rng.normal(size=grid.shape)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n"),
            ("inverse_fine_grid.py", "y_obs = forward_fine(x_true, fine_grid)\nx_rec = solve_inverse(y_obs, forward_coarse, coarse_grid)\n"),
            ("mms_convergence_order.py", "# Method of manufactured solutions convergence_order test\ny_obs = forward_model(x_true, grid)\nx_rec = solve_inverse(y_obs, forward_model, grid)\n"),
            ("forward_sim.py", "y_out = forward_model(x_true, grid)\n"),
        ]
        for fname, src in ic_clean:
            self.assertEqual(check_phy002_code(CodeDocument(fname, "python", src)), [], f"Inverse crime FP on {fname}")


class TestPHY003QuantumAxiomsAndMcmcErrorBars(unittest.TestCase):
    def test_quantum_tabular_and_code_axioms_plus_vqc_test_opt(self) -> None:
        tbl_bad = TableData(
            "q_bench",
            ["Circuit", "state_fidelity", "purity", "entanglement_entropy", "rho_trace", "chsh_s"],
            [["Bell", 1.08, 1.15, -0.25, 1.32, 3.10]],
        )
        alerts_t = check_phy003_tabular([tbl_bad])
        vtypes = {a.evidence.get("violation_type") for a in alerts_t}
        self.assertTrue({"quantum_unit_bound_violation", "quantum_negative_entropy_or_negativity", "density_matrix_trace_not_one", "chsh_tsirelson_bound_violation"}.issubset(vtypes))

        # Clean quantum table + PR-box exemption + multi-qubit entropy > 1
        tbl_clean = TableData(
            "pr_box_study",
            ["Model", "state_fidelity", "purity", "entanglement_entropy", "conditional_entropy", "rho_trace", "chsh_s"],
            [["PR-box", 0.992, 0.75, 4.2, -0.8, 1.000, 4.0]],
        )
        self.assertEqual(check_phy003_tabular([tbl_clean]), [])

        # Literal density matrix negative eigenvalue + VQC fit on X_test
        bad_dm = CodeDocument("dm.py", "python", "import numpy as np\nrho = np.array([[1.2, 0.0], [0.0, -0.2]])\n")
        self.assertTrue(any(a.evidence.get("violation_type") == "density_matrix_negative_eigenvalue" for a in check_phy003_code(bad_dm)))

        bad_vqc = CodeDocument(
            "qml_bad.py",
            "python",
            "import pennylane as qml\nopt = qml.AdamOptimizer(0.05)\nparams = opt.step(lambda p: cost_fn(p, X_test, y_test), params)\n",
        )
        self.assertTrue(any(a.evidence.get("violation_type") == "vqc_optimize_on_test" for a in check_phy003_code(bad_vqc)))

        # Clean density matrix normalized right after + clean Bell matrix
        clean_dm = CodeDocument(
            "dm_ok.py",
            "python",
            "import numpy as np\nrho_raw = np.array([[2.0, 0.0], [0.0, 2.0]])\nrho_raw = rho_raw / np.trace(rho_raw)\n"
            "rho_bell = np.array([[0.5, 0.5], [0.5, 0.5]])\n",
        )
        self.assertEqual(check_phy003_code(clean_dm), [])

    def test_mcmc_md_burnin_and_autocorr_sem_vs_auto_warmup_shields(self) -> None:
        # Unburned emcee + naive IID SEM
        bad_emcee = CodeDocument(
            "emcee_bad.py",
            "python",
            "import emcee\nimport numpy as np\n"
            "sampler = emcee.EnsembleSampler(32, 3, log_prob)\n"
            "sampler.run_mcmc(p0, 2000)\n"
            "chain = sampler.get_chain(flat=True)\n"
            "err = np.std(chain, axis=0) / np.sqrt(len(chain))\n",
        )
        alerts_e = check_phy003_code(bad_emcee)
        vts = {a.evidence.get("violation_type") for a in alerts_e}
        self.assertIn("emcee_unburned_chain", vts)
        self.assertIn("naive_iid_sem_on_correlated_chain", vts)

        # Clean controls: discard+thin, reset(), auto-warmup pymc/numpyro/bilby/dynesty, autocorr/ESS/pymbar, independent replicates
        clean_mcmc = [
            "import emcee\nimport numpy as np\nsampler = emcee.EnsembleSampler(32, 3, log_prob)\nsampler.run_mcmc(p0, 5000)\nchain = sampler.get_chain(discard=500, thin=15, flat=True)\nerr = np.std(chain, axis=0) / np.sqrt(len(chain))\n",
            "import emcee\nsampler = emcee.EnsembleSampler(32, 3, log_prob)\nstate = sampler.run_mcmc(p0, 500)\nsampler.reset()\nsampler.run_mcmc(state, 4000)\nchain = sampler.get_chain(flat=True)\n",
            # Live-FP Regression Shield #3: NumCosmo downstream `.trim(burin_steps)` burn-in removal -> 0 FP!
            "import emcee\nburin_steps = 1200\nchain_emcee = sampler_emcee.get_chain(flat=True)\nmcat_emcee.add_from_array(chain_emcee)\nmcat_emcee.trim(burin_steps)\n",
            "import pymc as pm\nimport numpy as np\nerr = np.std(chain) / np.sqrt(len(chain))\n",
            "import bilby\nimport numpy as np\nfrom scipy.stats import sem\nerr = sem(posterior_samples)\n",
            "import emcee\nimport numpy as np\ntau = sampler.get_autocorr_time()\nchain = sampler.get_chain(discard=500, flat=True)\nerr = np.std(chain, axis=0) / np.sqrt(len(chain) / (2 * tau))\n",
            "import numpy as np\nfrom scipy.stats import sem\nerr = sem(replicates)\n",
        ]
        for i, src in enumerate(clean_mcmc):
            self.assertEqual(check_phy003_code(CodeDocument(f"clean_mc_{i}.py", "python", src)), [], f"FP on clean MCMC #{i}")


class TestPHY004ThermodynamicConservationAndHardBounds(unittest.TestCase):
    def test_kelvin_optical_tra_efficiency_scalars_relativistic_and_stat006(self) -> None:
        p = load_profile_by_name("physics_compmath")
        tbl_bad = TableData(
            "phys_bad",
            ["Sample", "temp_k", "transmittance", "reflectance", "absorptance", "carnot_efficiency", "cross_section", "v_over_c", "p_value"],
            [
                ["S1", -12.5, 0.55, 0.45, 0.20, 1.12, -0.4, 1.25, 1.4],
                ["S2", 300.0, 0.40, 0.30, 0.30, 0.42, 1.2, 0.50, 0.03],
            ],
        )
        stat_alerts, _ = audit_table_stats(tbl_bad, signed_unbounded_columns=p.signed_unbounded_columns)
        self.assertTrue(any(a.rule_id == "STAT-006" for a in stat_alerts))

        phy_alerts = check_phy004_tabular([tbl_bad], profile=p, core_alerts=stat_alerts)
        vtypes = {a.evidence.get("violation_type") for a in phy_alerts}
        self.assertEqual(
            vtypes,
            {
                "negative_kelvin_temperature",
                "optical_energy_conservation_violation",
                "efficiency_out_of_bounds",
                "negative_nonneg_physical_scalar",
                "superluminal_relativistic_beta",
            },
        )

        # Code literals including dict T+R+A conservation
        bad_code = CodeDocument(
            "consts.py",
            "python",
            "temp_k = -5.0\nv_over_c = 1.18\nopt = {'transmittance': 0.6, 'reflectance': 0.5, 'absorptance': 0.1}\n",
        )
        c_alerts = check_phy004_code(bad_code, profile=p)
        c_vtypes = {a.evidence.get("violation_type") for a in c_alerts}
        self.assertEqual(c_vtypes, {"negative_kelvin_temperature", "superluminal_relativistic_beta", "optical_energy_conservation_violation"})

    def test_strict_signed_and_physics_exemptions_zero_fp(self) -> None:
        p = load_profile_by_name("physics_compmath")
        tbl_clean = TableData(
            "phys_clean",
            [
                "Sample", "temp_c", "delta_t", "temp_k", "transmittance", "reflectance", "absorptance",
                "absorbance", "geometric_albedo", "cop", "eqe", "quantum_yield", "snr_db",
                "log_luminosity", "flux_diff", "binding_energy", "potential_energy", "magnitude",
                "log_likelihood", "beta", "apparent_v_over_c", "v_over_c",
            ],
            [
                [
                    "A", -40.0, -5.2, 293.15, 0.45, 0.35, 0.20,
                    2.65, 1.38, 3.85, 135.0, 1.55, -4.5,
                    -2.1, -0.32, -13.6, -420.5, -1.46,
                    -1250.4, 2.8, 4.5, -0.85,
                ]
            ],
        )
        self.assertEqual(check_phy004_tabular([tbl_clean], profile=p), [])
        self.assertEqual(audit_table_stats(tbl_clean, signed_unbounded_columns=p.signed_unbounded_columns)[0], [])

        # Live-FP Regression Shield #1: bare `VC` black-hole recoil kick fitting coeff -> 0 FP!
        kick_code = CodeDocument("HLZ_kick.py", "python", "VA = 2481.21\nVB = 1792.45\nVC = 1506.52  # km/s\n")
        self.assertEqual(check_phy004_code(kick_code, profile=p), [])

        # Live-FP Regression Shield #2: sky-subtracted observational photometry `flux(mJy)` / `flux_density` + `flux_err` -> 0 FP!
        phot_tbl = TableData(
            "epic_liz",
            ["mjd", "flux(mJy)", "flux_err", "flux_density", "mag"],
            [[57500.1, -0.478, 0.31, -0.478, 19.2], [57501.1, 1.250, 0.28, 1.250, 17.8]],
        )
        self.assertEqual(check_phy004_tabular([phot_tbl], profile=p), [])


class TestEndToEndPhysicsAuditAndCLI(unittest.TestCase):
    def test_end_to_end_clean_and_faulty_repos_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Clean astrophysics + quantum repo -> 0 alerts
            clean_repo = root / "clean_phys"
            clean_repo.mkdir()
            (clean_repo / "pipeline.py").write_text(
                "import astropy\nimport emcee\nimport numpy as np\n"
                "from sklearn.model_selection import GroupKFold\n"
                "gkf = GroupKFold(n_splits=5)\n"
                "for tr, te in gkf.split(X, y, groups=gaia_ids):\n"
                "    pass\n"
                "sampler = emcee.EnsembleSampler(32, 2, log_prob)\n"
                "sampler.run_mcmc(p0, 3000)\n"
                "chain = sampler.get_chain(discard=500, thin=15, flat=True)\n",
                encoding="utf-8",
            )
            (clean_repo / "summary.csv").write_text(
                "gaia_id,temp_k,state_fidelity,transmittance,reflectance,absorptance,binding_energy\n"
                "G1,5778.0,0.991,0.40,0.35,0.25,-13.6\n",
                encoding="utf-8",
            )
            rep_clean = audit_directory(clean_repo, profiles="auto")
            self.assertEqual(rep_clean.active_profiles, ["physics_compmath"])
            self.assertIn("physics_compmath", list_registered_domains())
            self.assertEqual(rep_clean.alerts, [], f"Unexpected alerts on clean repo: {rep_clean.alerts}")

            # 2. Faulty physics repo -> detects PHY-001, PHY-002, PHY-003, PHY-004 via engine & CLI
            bad_repo = root / "faulty_phys"
            bad_repo.mkdir()
            (bad_repo / "run_audit.py").write_text(
                "import MDAnalysis as mda\nimport emcee\nfrom sklearn.model_selection import train_test_split\n"
                "u = mda.Universe('top.pdb', 'traj.dcd')\n"
                "X_tr, X_te = train_test_split(frames, test_size=0.2)\n"
                "for ep in range(50):\n"
                "    train_epoch(pinn, train_loader)\n"
                "    err = evaluate(pinn, split='test')\n"
                "    is_best = err < best_err\n"
                "    save_checkpoint(pinn.state_dict(), is_best=is_best)\n"
                "sampler = emcee.EnsembleSampler(32, 2, log_prob)\n"
                "sampler.run_mcmc(p0, 1000)\n"
                "chain = sampler.get_chain(flat=True)\n",
                encoding="utf-8",
            )
            write_xlsx(
                bad_repo / "phys_results.xlsx",
                {
                    "Metrics": [
                        ["sample", "temp_k", "state_fidelity", "v_over_c"],
                        ["S1", -10.0, 1.12, 1.35],
                        ["S2", 300.0, 0.95, 0.50],
                    ]
                },
            )
            rep_bad = audit_directory(bad_repo, profiles="auto")
            self.assertEqual(rep_bad.active_profiles, ["physics_compmath"])
            rules = {a.rule_id for a in rep_bad.alerts}
            self.assertTrue({"PHY-001", "PHY-002", "PHY-003", "PHY-004"}.issubset(rules), f"Missing rules: {rules}")

            # CLI scan test
            engine_root = Path(__file__).resolve().parent.parent
            proc = subprocess.run(
                [sys.executable, "-m", "sciaudit", "scan", str(bad_repo), "--json"],
                cwd=str(engine_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertIn(proc.returncode, (0, 2), f"CLI crashed: {proc.stderr}")
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["active_profiles"], ["physics_compmath"])
            cli_rules = {a["rule_id"] for a in parsed["alerts"]}
            self.assertTrue({"PHY-001", "PHY-002", "PHY-003", "PHY-004"}.issubset(cli_rules))


if __name__ == "__main__":
    unittest.main()
