"""Materials Science & Cheminformatics ML Forensic Checker (`materials_chem`).

Zero heavy dependencies: Python standard library + NumPy + Python `ast` ONLY.

Implements 4 deterministic, high-precision forensic rules tailored to molecular
property prediction, QSAR/ADMET, catalysis, battery/perovskite, polymer, and
crystalline materials ML:

  - MAT-001: Scaffold / Formula / Polymorph Group-Split Leakage (tabular + AST)
  - MAT-002: Pre-Split Descriptor Scaling / Imputation / Feature Selection Leakage
  - MAT-003: Test-Set Early Stopping / Checkpoint / LR-Schedule / Hyperparam Selection
  - MAT-004: Physical Axiom & Metric Sanity Violations (band gap, density, R^2,
             MAE/RMSE/MSE, solar/faradaic efficiency, inverted CIs, machine-eps SDs)
             while strictly respecting legitimately signed energies & abs() math.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ...core.ast_utils import (
    classify_split_label as _ast_classify_split_label,
)
from ...core.ast_utils import (
    collect_names as _collect_names,
)
from ...core.ast_utils import (
    collect_names_and_attrs as _collect_names_and_attrs,
)
from ...core.ast_utils import (
    direct_calls_in_stmt as _direct_calls_in_stmt,
)
from ...core.ast_utils import (
    extract_assign_targets as _ast_extract_assign_targets,
)
from ...core.ast_utils import (
    get_call_name as _get_call_name,
)
from ...core.ast_utils import (
    get_full_attr_name as _get_full_attr_name,
)
from ...core.ast_utils import (
    is_constant_false as _is_constant_false,
)
from ...core.ast_utils import (
    is_constant_true as _is_constant_true,
)
from ...core.ast_utils import (
    is_inside_pipeline as _ast_is_inside_pipeline,
)
from ...core.ast_utils import (
    norm_header as _norm_header,
)
from ...core.ast_utils import (
    pair_train_test_tables as _ast_pair_train_test_tables,
)
from ...core.ast_utils import (
    to_float_scalar as _ast_to_float_scalar,
)
from ...core.ast_utils import (
    walk_live_nodes as _walk_live_nodes,
)
from ...io_utils import extract_numeric_matrix
from ...types import Alert, CodeDocument, ProfileSpec, TableData

DOMAIN_NAME = "materials_chem"
MODULE_NAME = "materials_chem"

# =============================================================================
# 1. Pure-Stdlib Chemistry & Materials Canonicalizers
# =============================================================================

_IUPAC_ELEMENTS: frozenset[str] = frozenset(
    {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
        "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
        "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og", "D", "T",
    }
)

_FORMULA_TOKEN_RE = re.compile(
    r"([A-Z][a-z]?)|(\d+(?:\.\d+)?|\.\d+)|([(\[{])|([)\]}])|([·.*])"
)
_NA_TOKENS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "null", "none", ".", "-", "--", "unknown", "missing"}
)
_SIMPLE_ATOM_MAP_RE = re.compile(r"\[(B|C|N|O|P|S|F|Cl|Br|I|b|c|n|o|p|s):\d+\]")
_BRACKET_ATOM_MAP_RE = re.compile(r"(\[[^\]]*?):\d+(\])")


def parse_chemical_formula(raw: str) -> dict[str, float] | None:
    """Parse an inorganic/organic chemical formula into {element: count} in pure stdlib.

    Supports nested parentheses/brackets (e.g. `Ca(OH)2`, `(NH4)2SO4`,
    `Li[Ni0.33Mn0.33Co0.33]O2`), decimal stoichiometries (`Fe0.4O0.6`),
    and dot/hydrate segments (`CuSO4·5H2O`).
    Returns None if `raw` is not a syntactically valid chemical formula.
    """
    s = re.sub(r"\s+", "", raw.strip())
    if not s or len(s) > 160:
        return None

    # Split hydrate / adduct fragments separated by middle-dot or asterisk (e.g. CuSO4*5H2O)
    parts = re.split(r"[·*•]", s)
    total_counts: dict[str, float] = {}

    for part in parts:
        if not part:
            return None
        # Optional leading stoichiometry coefficient on hydrate segment (e.g. `5H2O`)
        m_lead = re.match(r"^(\d+(?:\.\d+)?)(?=[A-Z(\[{])", part)
        part_mult = 1.0
        if m_lead:
            part_mult = float(m_lead.group(1))
            part = part[m_lead.end() :]
            if not part:
                return None

        stack: list[dict[str, float]] = [{}]
        pos = 0
        n = len(part)
        while pos < n:
            m = _FORMULA_TOKEN_RE.match(part, pos)
            if not m:
                return None
            el, num, open_b, close_b, dot = m.groups()
            pos = m.end()
            if dot:
                return None
            if el is not None:
                if el not in _IUPAC_ELEMENTS:
                    return None
                # Optional trailing stoichiometric number
                m_num = re.match(r"\d+(?:\.\d+)?", part[pos:])
                cnt = 1.0
                if m_num:
                    cnt = float(m_num.group(0))
                    pos += m_num.end()
                if cnt < 0 or not math.isfinite(cnt):
                    return None
                if cnt > 0:
                    stack[-1][el] = stack[-1].get(el, 0.0) + cnt
            elif open_b is not None:
                stack.append({})
            elif close_b is not None:
                if len(stack) == 1:
                    return None
                group = stack.pop()
                m_num = re.match(r"\d+(?:\.\d+)?", part[pos:])
                mult = 1.0
                if m_num:
                    mult = float(m_num.group(0))
                    pos += m_num.end()
                if mult < 0 or not math.isfinite(mult):
                    return None
                for k, v in group.items():
                    stack[-1][k] = stack[-1].get(k, 0.0) + v * mult
            elif num is not None:
                # Bare number without preceding element or closing bracket
                return None

        if len(stack) != 1 or not stack[0]:
            return None
        for k, v in stack[0].items():
            total_counts[k] = total_counts.get(k, 0.0) + v * part_mult

    if not total_counts:
        return None
    return total_counts


def canonicalize_formula(raw: str, reduce_stoichiometry: bool = True) -> str | None:
    """Canonicalize a chemical formula / composition into a deterministic string.

    - Preserves element case (`Co` != `CO`).
    - For inorganic/crystal formulas (or whenever `reduce_stoichiometry=True` and the
      formula is not a pure integer organic C+H molecular formula), normalizes by total
      stoichiometry so `Fe2O3`, `O3Fe2`, `Fe4O6`, `Fe2.0O3.0`, and `Fe0.4O0.6` all map
      to the exact same canonical key (catching polymorph & supercell leakage!).
    - For pure integer organic C+H formulas (e.g. `C2H4` vs `C3H6`), preserves exact
      molecular atom counts in canonical Hill order so distinct alkenes never collide.
    """
    counts = parse_chemical_formula(raw)
    if not counts:
        return None

    is_int_counts = all(abs(v - round(v)) < 1e-6 for v in counts.values())
    is_organic_molecular = ("C" in counts and "H" in counts and is_int_counts)

    if reduce_stoichiometry and not is_organic_molecular:
        total = sum(counts.values())
        if total <= 0:
            return None
        # Normalize to exact mole fractions rounded to 5 decimals (invariant to scaling!)
        parts = [f"{el}:{counts[el] / total:.5f}" for el in sorted(counts.keys())]
        return "COMP|" + "|".join(parts)

    # Exact Hill-ordered molecular formula (C first, H second, then alphabetical)
    ordered_els: list[str] = []
    if "C" in counts:
        ordered_els.append("C")
        if "H" in counts:
            ordered_els.append("H")
    ordered_els.extend(sorted(el for el in counts if el not in ("C", "H")))
    parts = []
    for el in ordered_els:
        v = counts[el]
        if abs(v - round(v)) < 1e-6:
            iv = int(round(v))
            parts.append(f"{el}{iv}" if iv != 1 else el)
        else:
            parts.append(f"{el}{v:.5f}")
    return "MOL|" + "".join(parts)


def canonicalize_smiles(raw: str) -> str | None:
    """Safe pure-stdlib SMILES normalizer (preserves aromaticity case & connectivity)."""
    s = raw.strip().strip('"').strip("'")
    if not s or s.lower() in _NA_TOKENS:
        return None
    # Remove spaces/tabs inside SMILES if accidentally padded
    s = re.sub(r"\s+", "", s)
    if not s:
        return None
    # Strip atom-mapping numbers (e.g. [C:1] -> C, [NH3+:2] -> [NH3+])
    s = _SIMPLE_ATOM_MAP_RE.sub(r"\1", s)
    s = _BRACKET_ATOM_MAP_RE.sub(r"\1\2", s)
    return s


_SMILES_KEY_SET: frozenset[str] = frozenset(
    {
        "smiles",
        "canonical_smiles",
        "isomeric_smiles",
        "std_smiles",
        "clean_smiles",
        "mol_smiles",
        "ligand_smiles",
        "polymer_smiles",
        "psmiles",
        "scaffold",
        "murcko_scaffold",
        "bemis_murcko_scaffold",
        "generic_scaffold",
    }
)
_FORMULA_KEY_SET: frozenset[str] = frozenset(
    {
        "formula",
        "pretty_formula",
        "reduced_formula",
        "composition",
        "chemical_formula",
        "chem_formula",
        "formula_pretty",
        "full_formula",
        "reduced_cell_formula",
        "unit_cell_formula",
        "chemsys",
        "anonymous_formula",
    }
)
_REDUCED_FORMULA_KEY_SET: frozenset[str] = frozenset(
    {
        "formula",
        "pretty_formula",
        "reduced_formula",
        "composition",
        "formula_pretty",
        "reduced_cell_formula",
        "chemical_formula",
        "chem_formula",
    }
)
_CASE_SENSITIVE_ID_KEYS: frozenset[str] = frozenset({"inchi"})

DEFAULT_MATCHEM_GROUP_KEYS: tuple[str, ...] = (
    "smiles",
    "canonical_smiles",
    "isomeric_smiles",
    "inchi",
    "inchikey",
    "scaffold",
    "murcko_scaffold",
    "formula",
    "pretty_formula",
    "reduced_formula",
    "composition",
    "material_id",
    "mp_id",
    "cif_id",
    "structure_id",
    "polymer_id",
    "compound_id",
    "mol_id",
    "chemsys",
    "anonymous_formula",
)


def canonicalize_matchem_entity(val: Any, col_norm: str) -> str | None:
    """Canonicalize a materials/chemistry entity identifier cell for split-isolation checks."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in _NA_TOKENS:
        return None

    if col_norm in _SMILES_KEY_SET or "smiles" in col_norm or "scaffold" in col_norm:
        return canonicalize_smiles(s)

    if col_norm in _FORMULA_KEY_SET or "formula" in col_norm or "composition" in col_norm:
        reduce_flag = (
            col_norm in _REDUCED_FORMULA_KEY_SET
            or "reduced" in col_norm
            or "composition" in col_norm
        )
        parsed = canonicalize_formula(s, reduce_stoichiometry=reduce_flag)
        if parsed is not None:
            return parsed
        # Fallback for non-standard composition labels (preserve case so Co != CO)
        return re.sub(r"\s+", "", s)

    if col_norm in _CASE_SENSITIVE_ID_KEYS or col_norm.startswith("inchi"):
        if "key" in col_norm:
            return s.upper()
        return s

    return s.lower()

__all__ = [
    "Alert",
    "Any",
    "CodeDocument",
    "DOMAIN_NAME",
    "MODULE_NAME",
    "Path",
    "ProfileSpec",
    "Sequence",
    "TableData",
    "_ast_classify_split_label",
    "_ast_extract_assign_targets",
    "_ast_is_inside_pipeline",
    "_ast_pair_train_test_tables",
    "_ast_to_float_scalar",
    "_collect_names",
    "_collect_names_and_attrs",
    "_direct_calls_in_stmt",
    "_get_call_name",
    "_get_full_attr_name",
    "_is_constant_false",
    "_is_constant_true",
    "_norm_header",
    "_walk_live_nodes",
    "ast",
    "canonicalize_formula",
    "canonicalize_matchem_entity",
    "canonicalize_smiles",
    "extract_numeric_matrix",
    "math",
    "np",
    "parse_chemical_formula",
    "partial",
    "re",
]
