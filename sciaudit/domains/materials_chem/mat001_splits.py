"""Modular domain submodule `materials_chem.mat001_splits` (SciAudit v1.0)."""

from __future__ import annotations
import ast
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
    direct_calls_in_stmt as _direct_calls_in_stmt,
    extract_assign_targets as _ast_extract_assign_targets,
    get_call_name as _get_call_name,
    get_full_attr_name as _get_full_attr_name,
    is_constant_false as _is_constant_false,
    is_constant_true as _is_constant_true,
    is_inside_pipeline as _ast_is_inside_pipeline,
    norm_header as _norm_header,
    pair_train_test_tables as _ast_pair_train_test_tables,
    to_float_scalar as _ast_to_float_scalar,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DEFAULT_MATCHEM_GROUP_KEYS,
    DOMAIN_NAME,
    MODULE_NAME,
    Sequence,
    TableData,
    _FORMULA_KEY_SET,
    _NA_TOKENS,
    _SMILES_KEY_SET,
    _ast_classify_split_label,
    _ast_extract_assign_targets,
    _ast_pair_train_test_tables,
    _collect_names,
    _collect_names_and_attrs,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _norm_header,
    _walk_live_nodes,
    ast,
    canonicalize_matchem_entity,
    extract_numeric_matrix,
    np,
    partial,
    re,
)


# =============================================================================
# 2. MAT-001: Scaffold / Formula / Polymorph Group-Split Leakage
# =============================================================================

_TRAIN_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(train|training|dev|development|discovery)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_TEST_NAME_RE = re.compile(
    r"(?:^|[_\-\s/\\])(test|testing|holdout|held_?out|external|val|validation|prospective)(?:$|[_\-\s/\\.])",
    re.IGNORECASE,
)
_SPLIT_COL_RE = re.compile(
    r"^(?:split|dataset_?split|data_?split|partition|subset|set|train_?test|is_?test|is_?train|cohort_?split)$",
    re.IGNORECASE,
)
_FOLD_COL_RE = re.compile(r"^(?:fold|cv_?fold|kfold|split_?fold)$", re.IGNORECASE)
_TRAIN_VAL_TOKENS = frozenset({"train", "training", "tr", "dev", "development", "fit"})
_TEST_VAL_TOKENS = frozenset({"test", "testing", "te", "holdout", "heldout", "held_out", "external", "eval"})
_VAL_VAL_TOKENS = frozenset({"val", "valid", "validation"})


_classify_split_label = partial(_ast_classify_split_label, train_tokens=_TRAIN_VAL_TOKENS, test_tokens=_TEST_VAL_TOKENS, val_tokens=_VAL_VAL_TOKENS)


def _table_stem_key(t: TableData) -> str:
    raw = t.sheet_base_name or t.name
    cleaned = _TRAIN_NAME_RE.sub("_", raw)
    cleaned = _TEST_NAME_RE.sub("_", cleaned)
    return re.sub(r"[^a-z0-9]+", "", cleaned.lower())


_pair_train_test_tables = partial(_ast_pair_train_test_tables, train_name_re=_TRAIN_NAME_RE, test_name_re=_TEST_NAME_RE, key_fn=_table_stem_key)


_MATCHEM_TARGET_COLS: frozenset[str] = frozenset(
    {
        "y",
        "target",
        "label",
        "outcome",
        "property",
        "band_gap",
        "bandgap",
        "band_gap_ev",
        "formation_energy",
        "formation_energy_per_atom",
        "e_form",
        "e_above_hull",
        "energy_above_hull",
        "adsorption_energy",
        "pic50",
        "ic50",
        "ec50",
        "pec50",
        "logp",
        "clogp",
        "logs",
        "log_s",
        "solubility",
        "homo",
        "lumo",
        "homo_lumo_gap",
        "pce",
        "efficiency",
        "faradaic_efficiency",
        "bulk_modulus",
        "shear_modulus",
        "overpotential",
    }
)


def _check_feature_vector_clones(
    train_table: TableData,
    test_table: TableData,
    *,
    exclude_cols: set[str],
    tol: float = 1e-10,
    file_label: str | None = None,
) -> list[Alert]:
    """Detect exact / near-exact continuous descriptor feature-vector clones across train and test."""
    # Align shared numeric columns by normalized header
    tr_hdr_map = {_norm_header(h): h for h in train_table.headers}
    te_hdr_map = {_norm_header(h): h for h in test_table.headers}
    shared_all = [k for k in tr_hdr_map if k in te_hdr_map and k not in exclude_cols]
    # Exclude target property columns when >= 4 descriptor columns remain
    shared_no_target = [k for k in shared_all if k not in _MATCHEM_TARGET_COLS]
    shared_norms = shared_no_target if len(shared_no_target) >= 4 else shared_all
    if len(shared_norms) < 4:
        return []

    eff_exclude = set(exclude_cols) | (
        _MATCHEM_TARGET_COLS if len(shared_no_target) >= 4 else set()
    )
    X_tr, _, tr_feats, _ = extract_numeric_matrix(train_table, exclude_cols=eff_exclude)
    X_te, _, te_feats, _ = extract_numeric_matrix(test_table, exclude_cols=eff_exclude)
    if X_tr.size == 0 or X_te.size == 0:
        return []

    tr_idx_map = {_norm_header(f): i for i, f in enumerate(tr_feats)}
    te_idx_map = {_norm_header(f): i for i, f in enumerate(te_feats)}
    common = [k for k in shared_norms if k in tr_idx_map and k in te_idx_map]
    if len(common) < 4:
        return []

    A = X_tr[:, [tr_idx_map[k] for k in common]]
    B = X_te[:, [te_idx_map[k] for k in common]]

    # Filter finite rows
    A = A[np.all(np.isfinite(A), axis=1)]
    B = B[np.all(np.isfinite(B), axis=1)]
    if A.shape[0] < 5 or B.shape[0] < 3:
        return []

    # High-cardinality guard: skip low-cardinality binary fingerprint matrices
    # where genuine collisions are expected under honest random splits.
    col_uniques = [int(np.unique(np.round(A[:, j], 6)).size) for j in range(A.shape[1])]
    n_high_card = sum(1 for u in col_uniques if u >= 10)
    if n_high_card < 4:
        return []

    # Estimate precision (decimal digits) to avoid flagging coarse rounded grids with 1-2 dups
    high_prec_cols = 0
    for j in range(A.shape[1]):
        frac = np.abs(A[:, j] - np.round(A[:, j], 2))
        if np.any(frac > 1e-4):
            high_prec_cols += 1

    # Exact L_inf tolerance check via sorted primary column binary search (O((N+M) log N), boundary-safe!)
    order = np.argsort(A[:, 0], kind="mergesort")
    A_sorted = A[order]
    col0 = A_sorted[:, 0]
    n_clones = 0
    for row in B:
        v0 = row[0]
        lo = int(np.searchsorted(col0, v0 - tol, side="left"))
        hi = int(np.searchsorted(col0, v0 + tol, side="right"))
        if lo < hi:
            cand = A_sorted[lo:hi]
            if np.any(np.all(np.abs(cand - row) <= tol, axis=1)):
                n_clones += 1

    min_clones = 2 if high_prec_cols >= 5 else 4
    clone_frac = n_clones / max(B.shape[0], 1)
    if n_clones >= min_clones and (clone_frac >= 0.02 or n_clones >= 4):
        return [
            Alert(
                rule_id="MAT-001",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity="CRITICAL",
                priority="P0",
                title="Exact descriptor feature-vector clones across train and test splits",
                message=(
                    f"{n_clones}/{B.shape[0]} ({clone_frac * 100:.1f}%) test rows share exact "
                    f"{len(common)}-dimensional continuous descriptor vectors with training rows "
                    f"(`{train_table.name}` vs `{test_table.name}`)."
                ),
                file=file_label or test_table.source_file or train_table.source_file,
                location=f"{train_table.name} vs {test_table.name}",
                evidence={
                    "leakage_type": "feature_vector_clones",
                    "group_key": "feature_vector",
                    "n_clones": n_clones,
                    "n_test_rows": int(B.shape[0]),
                    "n_features": len(common),
                    "clone_fraction": round(clone_frac, 4),
                },
            )
        ]
    return []


def audit_matchem_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    group_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """Audit a paired (train_table, test_table) for MAT-001 entity/polymorph/clone leakage."""
    keys_set = {_norm_header(k) for k in (group_keys or DEFAULT_MATCHEM_GROUP_KEYS)}
    alerts: list[Alert] = []

    tr_norm_map = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm_map = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}

    matched_keys = [k for k in sorted(keys_set) if k in tr_norm_map and k in te_norm_map]
    exclude_from_numeric: set[str] = set(matched_keys)

    for key in matched_keys:
        tr_idx = tr_norm_map[key]
        te_idx = te_norm_map[key]
        tr_ents: dict[str, str] = {}
        te_ents: dict[str, str] = {}

        for row in train_table.rows:
            if tr_idx < len(row):
                canon = canonicalize_matchem_entity(row[tr_idx], key)
                if canon is not None and canon not in tr_ents:
                    tr_ents[canon] = str(row[tr_idx]).strip()

        te_total_valid = 0
        te_overlap_rows = 0
        for row in test_table.rows:
            if te_idx < len(row):
                canon = canonicalize_matchem_entity(row[te_idx], key)
                if canon is not None:
                    te_total_valid += 1
                    if canon not in te_ents:
                        te_ents[canon] = str(row[te_idx]).strip()
                    if canon in tr_ents:
                        te_overlap_rows += 1

        overlap_keys = sorted(set(tr_ents.keys()) & set(te_ents.keys()))
        if overlap_keys:
            examples = [
                f"{tr_ents[k]} == {te_ents[k]}" if tr_ents[k] != te_ents[k] else tr_ents[k]
                for k in overlap_keys[:5]
            ]
            frac = te_overlap_rows / max(te_total_valid, 1)
            entity_kind = (
                "formula/polymorph composition"
                if (key in _FORMULA_KEY_SET or "formula" in key or "composition" in key)
                else ("SMILES/scaffold" if (key in _SMILES_KEY_SET or "smiles" in key or "scaffold" in key) else "chemical/material ID")
            )
            alerts.append(
                Alert(
                    rule_id="MAT-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Cross-split {entity_kind} leakage on `{key}`",
                    message=(
                        f"{len(overlap_keys)} canonical `{key}` entities ({te_overlap_rows}/{te_total_valid} "
                        f"test rows, {frac * 100:.1f}%) appear in both `{train_table.name}` and "
                        f"`{test_table.name}` (e.g., {', '.join(examples[:3])})."
                    ),
                    file=test_table.source_file or train_table.source_file,
                    location=f"{train_table.name} vs {test_table.name} [{key}]",
                    evidence={
                        "leakage_type": "entity_group_overlap",
                        "group_key": key,
                        "n_overlap_entities": len(overlap_keys),
                        "n_overlap_test_rows": te_overlap_rows,
                        "n_test_rows": te_total_valid,
                        "overlap_fraction": round(frac, 4),
                        "examples": examples,
                    },
                )
            )

    # Also check exact continuous feature-vector clones if no entity alert already fired
    # (or even when entity keys are absent/anonymized!)
    clone_alerts = _check_feature_vector_clones(
        train_table,
        test_table,
        exclude_cols=exclude_from_numeric,
        tol=tol,
    )
    alerts.extend(clone_alerts)
    return alerts


def check_mat001_tabular(
    tables: Sequence[TableData],
    *,
    group_keys: Sequence[str] | None = None,
    tol: float = 1e-10,
) -> list[Alert]:
    """Run MAT-001 tabular leakage audit across paired tables and split/fold-labeled single tables."""
    keys_set = {_norm_header(k) for k in (group_keys or DEFAULT_MATCHEM_GROUP_KEYS)}
    alerts: list[Alert] = []

    # 1. Paired train vs test/val tables
    for tr_tbl, te_tbl in _pair_train_test_tables(tables):
        alerts.extend(
            audit_matchem_split_tables(tr_tbl, te_tbl, group_keys=group_keys, tol=tol)
        )

    # 2. Single tables carrying explicit `split`/`set` or `fold` columns
    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 4:
            continue
        norm_hdrs = [_norm_header(h) for h in tbl.headers]

        # 2a. Explicit train/test/val split column
        split_col_idx: int | None = None
        for idx, nh in enumerate(norm_hdrs):
            if _SPLIT_COL_RE.match(nh):
                split_col_idx = idx
                break

        if split_col_idx is not None:
            tr_rows: list[list[Any]] = []
            te_rows: list[list[Any]] = []
            val_rows: list[list[Any]] = []
            for row in tbl.rows:
                if split_col_idx >= len(row):
                    continue
                lbl = _classify_split_label(row[split_col_idx])
                if lbl == "train":
                    tr_rows.append(row)
                elif lbl == "test":
                    te_rows.append(row)
                elif lbl == "val":
                    val_rows.append(row)

            # Check train vs test first; also train vs val if present
            if tr_rows and te_rows:
                tr_sub = TableData(
                    name=f"{tbl.name}[split=train]",
                    headers=tbl.headers,
                    rows=tr_rows,
                    source_file=tbl.source_file,
                )
                te_sub = TableData(
                    name=f"{tbl.name}[split=test]",
                    headers=tbl.headers,
                    rows=te_rows,
                    source_file=tbl.source_file,
                )
                alerts.extend(
                    audit_matchem_split_tables(tr_sub, te_sub, group_keys=group_keys, tol=tol)
                )
            elif tr_rows and val_rows:
                tr_sub = TableData(
                    name=f"{tbl.name}[split=train]",
                    headers=tbl.headers,
                    rows=tr_rows,
                    source_file=tbl.source_file,
                )
                va_sub = TableData(
                    name=f"{tbl.name}[split=val]",
                    headers=tbl.headers,
                    rows=val_rows,
                    source_file=tbl.source_file,
                )
                alerts.extend(
                    audit_matchem_split_tables(tr_sub, va_sub, group_keys=group_keys, tol=tol)
                )
            continue

        # 2b. Single table with CV `fold` column (detect entities scattered across distinct folds)
        fold_col_idx: int | None = None
        for idx, nh in enumerate(norm_hdrs):
            if _FOLD_COL_RE.match(nh):
                fold_col_idx = idx
                break

        if fold_col_idx is not None:
            fold_vals: set[str] = set()
            for row in tbl.rows:
                if fold_col_idx < len(row) and row[fold_col_idx] is not None:
                    fs = str(row[fold_col_idx]).strip()
                    if fs and fs.lower() not in _NA_TOKENS:
                        fold_vals.add(fs)
            if len(fold_vals) >= 2:
                for col_idx, nh in enumerate(norm_hdrs):
                    if nh not in keys_set:
                        continue
                    ent_to_folds: dict[str, set[str]] = {}
                    ent_display: dict[str, str] = {}
                    for row in tbl.rows:
                        if col_idx >= len(row) or fold_col_idx >= len(row):
                            continue
                        fval = str(row[fold_col_idx]).strip() if row[fold_col_idx] is not None else ""
                        if not fval or fval.lower() in _NA_TOKENS:
                            continue
                        canon = canonicalize_matchem_entity(row[col_idx], nh)
                        if canon is None:
                            continue
                        ent_to_folds.setdefault(canon, set()).add(fval)
                        if canon not in ent_display:
                            ent_display[canon] = str(row[col_idx]).strip()
                    leaked_ents = sorted(k for k, fset in ent_to_folds.items() if len(fset) >= 2)
                    if leaked_ents:
                        examples = [ent_display[k] for k in leaked_ents[:5]]
                        alerts.append(
                            Alert(
                                rule_id="MAT-001",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Cross-fold chemical/material group leakage on `{nh}`",
                                message=(
                                    f"{len(leaked_ents)} canonical `{nh}` entities span multiple CV folds "
                                    f"in `{tbl.name}` (e.g., {', '.join(examples[:3])}), violating group isolation."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} [{nh} x {tbl.headers[fold_col_idx]}]",
                                evidence={
                                    "leakage_type": "cross_fold_group_overlap",
                                    "group_key": nh,
                                    "fold_col": tbl.headers[fold_col_idx],
                                    "n_leaked_entities": len(leaked_ents),
                                    "n_folds": len(fold_vals),
                                    "examples": examples,
                                },
                            )
                        )

    return alerts


# --- MAT-001 Code AST Checker ---

_CHEM_MAT_IMPORTS: frozenset[str] = frozenset(
    {
        "rdkit",
        "pymatgen",
        "matminer",
        "ase",
        "deepchem",
        "chemprop",
        "mordred",
        "dscribe",
        "jarvis",
        "chgnet",
        "m3gnet",
        "mace",
        "cgcnn",
        "megnet",
        "alignn",
        "openbabel",
        "mol2vec",
        "pybel",
        "selfies",
        "datamol",
        "molfeat",
        "dgllife",
        "schnetpack",
        "mp_api",
        "spglib",
        "phonopy",
        "smact",
        "pyscf",
        "nequip",
        "ocpmodels",
        "fairchem",
        "pubchempy",
        "mendeleev",
        "cclib",
        "padelpy",
        "descriptastorus",
        "openmm",
        "mdtraj",
    }
)

_HIGH_SPEC_CHEM_TOKENS: frozenset[str] = frozenset(
    {
        "smiles",
        "canonical_smiles",
        "isomeric_smiles",
        "inchi",
        "inchikey",
        "pretty_formula",
        "reduced_formula",
        "material_id",
        "mp_id",
        "cif_id",
        "structure_id",
        "polymer_id",
        "band_gap",
        "bandgap",
        "formation_energy",
        "e_above_hull",
        "murcko",
        "murcko_scaffold",
        "magpie",
        "ecfp",
        "morgan",
        "molfromsmiles",
        "getmorganfingerprintasbitvect",
        "elementproperty",
        "featurize_dataframe",
        "matbench",
        "qm9",
        "oc20",
        "perovskite",
        "perovskites",
        "catalyst",
        "catalysts",
        "adsorption_energy",
        "faradaic_efficiency",
        "pic50",
        "ic50",
        "logp",
        "clogp",
        "rdkit",
        "pymatgen",
        "matminer",
        "deepchem",
        "chemprop",
        "pyg",
        "cif",
        "poscar",
        "sdf",
        "mol2",
        "xyz",
    }
)

_MED_CHEM_TOKENS: frozenset[str] = frozenset(
    {
        "formula",
        "composition",
        "crystal",
        "crystals",
        "molecule",
        "molecules",
        "molecular",
        "compound",
        "compounds",
        "polymer",
        "polymers",
        "ligand",
        "ligands",
        "scaffold",
        "scaffolds",
        "polymorph",
        "polymorphs",
        "lattice",
        "atom",
        "atoms",
        "atomic",
        "dft",
        "vasp",
        "solubility",
        "descriptor",
        "descriptors",
        "fingerprint",
        "fingerprints",
        "alloy",
        "alloys",
        "electrolyte",
        "battery",
        "cathode",
        "anode",
        "mof",
        "zeolite",
    }
)

_CLEAN_GROUP_SPLITTERS: frozenset[str] = frozenset(
    {
        "GroupKFold",
        "GroupShuffleSplit",
        "StratifiedGroupKFold",
        "LeaveOneGroupOut",
        "LeavePGroupsOut",
        "RepeatedGroupKFold",
        "ScaffoldSplitter",
        "ButinaSplitter",
        "FingerprintSplitter",
        "MaxMinSplitter",
        "MolecularWeightSplitter",
        "MurckoScaffold",
        "GenerateScaffold",
        "MurckoScaffoldSmiles",
        "MakeScaffoldGeneric",
        "GetScaffoldForMol",
        "TimeSeriesSplit",
        "PredefinedSplit",
        "LocomotiveSplitter",
        "CompositionSplitter",
        "FormulaSplitter",
    }
)

_CLEAN_GROUP_FUNC_RE = re.compile(
    r"(?:scaffold|murcko|group|composition|formula|cluster|polymorph|chemsys|temporal|time|chronolog|butina|bemis)"
    r".*(?:split|fold|cv|partition)|(?:split|fold|partition).*(?:scaffold|murcko|group|composition|formula|cluster|polymorph|chemsys|temporal|butina)",
    re.IGNORECASE,
)

_UNIQUE_ENTITY_VAR_RE = re.compile(
    r"(?:unique_?(?:smiles|scaffold|scaffolds|formula|formulas|composition|compositions|group|groups|material|materials|cluster|clusters|chemsys|mol|mols|compound|compounds|polymer|polymers)|"
    r"(?:scaffolds|formulas|compositions|groups|clusters|unique_ids|group_ids|scaffold_ids|formula_list|scaffold_list|group_list)$)",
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
        "RandomSplitter",
        "RandomStratifiedSplitter",
        "random_split",
    }
)

_CV_EVAL_FUNCS: frozenset[str] = frozenset(
    {"cross_val_score", "cross_validate", "cross_val_predict"}
)


_extract_assign_targets = partial(_ast_extract_assign_targets, include_subscripts=True, include_attrs=False)


def _strip_dead_branches(stmts: list[ast.stmt]) -> list[ast.stmt]:
    """Return executable statements skipping `if False:` dead branches."""
    live: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if _is_constant_false(stmt.test):
                live.extend(_strip_dead_branches(stmt.orelse))
                continue
            if _is_constant_true(stmt.test):
                live.extend(_strip_dead_branches(stmt.body))
                continue
        live.append(stmt)
    return live


def _has_active_chem_mat_context(live_nodes: Sequence[ast.AST]) -> tuple[bool, list[str]]:
    """Detect whether Python code operates on a chemistry or materials science dataset."""
    hits: set[str] = set()
    med_hits: set[str] = set()

    for node in live_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                if top in _CHEM_MAT_IMPORTS:
                    hits.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            if top in _CHEM_MAT_IMPORTS:
                hits.add(f"import:{top}")
        elif isinstance(node, ast.Name):
            low = node.id.lower()
            if low in _HIGH_SPEC_CHEM_TOKENS:
                hits.add(f"ident:{low}")
            elif low in _MED_CHEM_TOKENS:
                med_hits.add(low)
            else:
                for tok in re.split(r"[^a-z0-9]+", low):
                    if tok in _HIGH_SPEC_CHEM_TOKENS and len(tok) >= 4:
                        hits.add(f"ident:{tok}")
                    elif tok in _MED_CHEM_TOKENS:
                        med_hits.add(tok)
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if low in _HIGH_SPEC_CHEM_TOKENS:
                hits.add(f"attr:{low}")
            elif low in _MED_CHEM_TOKENS:
                med_hits.add(low)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if len(val) <= 200:
                vlow = val.lower()
                if re.search(r"\.(?:cif|sdf|mol2?|xyz|poscar|vasp|smi)\b", vlow):
                    hits.add("ext_str")
                for tok in re.split(r"[^a-z0-9_]+", vlow):
                    if not tok:
                        continue
                    if tok in _HIGH_SPEC_CHEM_TOKENS:
                        hits.add(f"str:{tok}")
                    elif tok in _MED_CHEM_TOKENS:
                        med_hits.add(tok)

    if hits:
        return True, sorted(hits)[:8]
    if len(med_hits) >= 2:
        return True, sorted(f"kw:{k}" for k in med_hits)[:8]
    return False, []


def check_mat001_code(doc: CodeDocument) -> list[Alert]:
    """MAT-001 Code AST check: random split on chem/materials dataset without group/scaffold isolation."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    has_ctx, ctx_evidence = _has_active_chem_mat_context(live_nodes)
    if not has_ctx:
        return []

    # Track variables created from `.unique()`, `np.unique()`, `set(...)`, or dict keys of scaffolds/groups
    unique_group_vars: set[str] = set()
    has_clean_group_split = False

    for node in live_nodes:
        # 1. Track unique group / scaffold / formula collections
        if isinstance(node, ast.Assign):
            targets = _extract_assign_targets(list(node.targets))
            val = node.value
            if isinstance(val, ast.Call):
                cname = _get_call_name(val)
                if cname in ("unique", "set", "drop_duplicates", "keys"):
                    call_tokens = _collect_names_and_attrs(val)
                    str_tokens = {
                        sub.value.lower()
                        for sub in ast.walk(val)
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                    }
                    all_toks = {t.lower() for t in call_tokens} | str_tokens
                    if any(
                        any(k in t for k in ("smile", "scaff", "form", "comp", "group", "clust", "mat", "mp_id", "inchi", "chem", "mol", "poly"))
                        for t in all_toks
                    ) or any(_UNIQUE_ENTITY_VAR_RE.search(t) for t in targets):
                        unique_group_vars.update(targets)
            for t in targets:
                if _UNIQUE_ENTITY_VAR_RE.search(t):
                    unique_group_vars.add(t)

        # 2. Detect live executable usage of group / scaffold / temporal splitters
        if isinstance(node, ast.Call):
            cname = _get_call_name(node)
            full_name = _get_full_attr_name(node.func)
            if cname in _CLEAN_GROUP_SPLITTERS or _CLEAN_GROUP_FUNC_RE.search(cname) or _CLEAN_GROUP_FUNC_RE.search(full_name):
                has_clean_group_split = True
            # Check explicit `groups=` passed to cross_val_* or `.split(...)`
            if cname in _CV_EVAL_FUNCS or cname == "split":
                for kw in node.keywords:
                    if kw.arg == "groups" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is None
                    ):
                        has_clean_group_split = True
                # `.split(X, y, groups)` positional 3rd arg
                if cname == "split" and len(node.args) >= 3:
                    a2 = node.args[2]
                    if not (isinstance(a2, ast.Constant) and a2.value is None):
                        has_clean_group_split = True
            # Check `train_test_split(..., shuffle=False)` (chronological/pre-ordered)
            if cname == "train_test_split":
                for kw in node.keywords:
                    if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        has_clean_group_split = True
                # Check splitting unique groups/scaffolds/formulas directly
                if node.args:
                    arg0 = node.args[0]
                    arg0_names = _collect_names(arg0)
                    if (arg0_names & unique_group_vars) or any(
                        _UNIQUE_ENTITY_VAR_RE.search(n) for n in arg0_names
                    ):
                        has_clean_group_split = True
                    if isinstance(arg0, ast.Call) and _get_call_name(arg0) in ("unique", "set", "list"):
                        arg0_all = {t.lower() for t in _collect_names_and_attrs(arg0)} | {
                            sub.value.lower()
                            for sub in ast.walk(arg0)
                            if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                        }
                        if any(
                            any(k in t for k in ("smile", "scaff", "form", "comp", "group", "clust", "mat", "mp_id", "inchi"))
                            for t in arg0_all
                        ):
                            has_clean_group_split = True
        elif isinstance(node, ast.FunctionDef):
            if _CLEAN_GROUP_FUNC_RE.search(node.name):
                has_clean_group_split = True
        elif isinstance(node, (ast.Name, ast.Attribute)):
            ident = node.id if isinstance(node, ast.Name) else node.attr
            if ident in _CLEAN_GROUP_SPLITTERS:
                has_clean_group_split = True

    if has_clean_group_split:
        return []

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    for node in live_nodes:
        if not isinstance(node, ast.Call):
            continue
        cname = _get_call_name(node)
        lineno = getattr(node, "lineno", 1)
        if lineno in seen_lines:
            continue

        flagged_splitter: str | None = None
        if cname in _RANDOM_SPLITTERS:
            # Exclude deepchem/sklearn splitter methods called on a scaffold/group splitter object
            recv = (
                _get_full_attr_name(node.func.value).lower()
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if any(k in recv for k in ("scaffold", "group", "butina", "cluster", "composition", "formula", "murcko")):
                continue
            flagged_splitter = cname
        elif cname in _CV_EVAL_FUNCS:
            # Check if cv= is an int or omitted (defaults to 5-fold ungrouped KFold!) without groups=
            has_groups_kw = any(
                kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None)
                for kw in node.keywords
            )
            cv_kw = next((kw.value for kw in node.keywords if kw.arg == "cv"), None)
            is_int_or_default_cv = cv_kw is None or (
                isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int)
            )
            if not has_groups_kw and is_int_or_default_cv:
                flagged_splitter = f"{cname}(cv={ast.unparse(cv_kw) if cv_kw is not None and hasattr(ast, 'unparse') else 'default'})"

        if flagged_splitter:
            seen_lines.add(lineno)
            alerts.append(
                Alert(
                    rule_id="MAT-001",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="HIGH",
                    priority="P1",
                    title="Random split on chemistry/materials dataset without scaffold or group isolation",
                    message=(
                        f"Random splitter `{flagged_splitter}` at {doc.format_location(lineno)} is applied "
                        f"in a chemistry/materials script ({', '.join(ctx_evidence[:4])}) without "
                        "GroupKFold, GroupShuffleSplit, StratifiedGroupKFold, ScaffoldSplitter, "
                        "MurckoScaffold, or LeaveOneGroupOut."
                    ),
                    file=doc.path,
                    location=doc.format_location(lineno),
                    evidence={
                        "leakage_type": "random_split_without_group_isolation",
                        "splitter": flagged_splitter,
                        "group_key": "scaffold_or_formula",
                        "domain_context": ctx_evidence,
                    },
                )
            )
            # Emit once per distinct random split call (avoid noise on huge scripts: cap at 3 per file)
            if len(alerts) >= 3:
                break

    return alerts
