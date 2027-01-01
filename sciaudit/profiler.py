"""0.05s Repo DNA Auto-Profiler & Directory Hygiene Filter.

Fast lightweight repository fingerprinting that scans file extensions,
top-of-file imports, CSV/TSV/XLSX column headers, repository README/dependency
manifests, and domain identifiers across non-vendored project files to
auto-activate one or multiple matching domain profiles (e.g. ["clinical"],
["materials_chem"], ["clinical", "materials_chem"], or ["general_ml"]).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from .io_utils import peek_table_headers
from .profiles.loader import discover_builtin_profiles
from .types import ProfileDetectionResult, ProfileSpec

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".ipynb_checkpoints",
        "build",
        "dist",
        ".eggs",
        "site-packages",
        "vendor",
        "vendored",
        "third_party",
        "3rdparty",
        "external_libs",
        "extern",
        "tests",
        "test",
        "testing",
        "examples",
        "example",
        "docs",
        "doc",
        "documentation",
        "tutorials",
        "tutorial",
        "demos",
        "demo",
        "archive",
        "deprecated",
        "sciaudit_reports",
        "__macosx",
    }
)

ALWAYS_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".ipynb_checkpoints",
        "build",
        "dist",
        ".eggs",
        "site-packages",
        "vendor",
        "vendored",
        "third_party",
        "3rdparty",
        "external_libs",
        "extern",
        "sciaudit_reports",
        "__macosx",
    }
)

_SCIAUDIT_GENERATED_ARTIFACT_RE = re.compile(
    r"(?:_technical_dossier(?:_(?:en|zh))?\.pdf"
    r"|_verification_report(?:_(?:en|zh))?\.html"
    r"|_total_ledger(?:_(?:en|zh))?\.xlsx"
    r"|_scan_report\.(?:json|sarif)"
    r"|_sciaudit_verified_reports\.zip)$",
    re.IGNORECASE,
)


def is_sciaudit_generated_artifact(path: Path) -> bool:
    """Return True when `path` matches a native report artifact emitted by SciAudit itself."""
    return bool(_SCIAUDIT_GENERATED_ARTIFACT_RE.search(path.name))


def is_os_or_office_temp_file(path: Path) -> bool:
    """Return True for Office/LibreOffice lock files and OS Finder/Explorer junk files."""
    name = path.name
    return (
        name.startswith("~$")
        or name.startswith(".~lock.")
        or name.startswith("._")
        or name == ".DS_Store"
        or name.lower() == "thumbs.db"
    )

_TEST_ONLY_DIRS: frozenset[str] = frozenset({"tests", "test", "testing"})

_CODE_EXTS: frozenset[str] = frozenset({".py", ".ipynb", ".r", ".rmd", ".do", ".m", ".js", ".ts"})
_TABLE_EXTS: frozenset[str] = frozenset({".csv", ".tsv", ".xlsx"})

# Fast import extraction patterns (no full AST parse required for 0.05s profiling)
# Restrict horizontal whitespace to [ \t] so multi-line files never swallow following lines.
_PY_IMPORT_RE = re.compile(
    r"^[ \t]*(?:from[ \t]+([A-Za-z_][A-Za-z0-9_.]*)[ \t]+import|import[ \t]+([A-Za-z0-9_., \t]+))",
    re.MULTILINE,
)
_R_LIB_RE = re.compile(
    r"\b(?:library|require|requireNamespace)\s*\(\s*['\"]?([A-Za-z][A-Za-z0-9_.]*)['\"]?",
    re.IGNORECASE,
)
_R_NS_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_.]*)::[A-Za-z_.]")
_R_PACMAN_RE = re.compile(r"\bp_load\s*\(([^)]+)\)", re.IGNORECASE)
_RMD_CHUNK_OPEN_RE = re.compile(r"^\s*`{3,}\s*\{\s*[rR]\b[^}]*\}\s*$")
_RMD_CHUNK_CLOSE_RE = re.compile(r"^\s*`{3,}\s*$")
_IDENT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]{2,40}\b")
_R_DOTTED_IDENT_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*\.[A-Za-z][A-Za-z0-9_]*)\b")

_DOUBLE_GZ_EXTS: frozenset[str] = frozenset(
    {
        ".nii.gz",
        ".fastq.gz",
        ".fasta.gz",
        ".fa.gz",
        ".fna.gz",
        ".faa.gz",
        ".vcf.gz",
        ".bed.gz",
        ".gtf.gz",
        ".gff.gz",
        ".gff3.gz",
        ".mtx.gz",
        ".h5ad.gz",
    }
)

# Generic words that should NOT by themselves activate a domain when found only in code text
_LOW_SPECIFICITY_CODE_TOKENS: frozenset[str] = frozenset(
    {
        "formula",
        "composition",
        "density",
        "solubility",
        "age",
        "sex",
        "gender",
        "status",
        "event",
        "time",
        "score",
        "risk",
        "group",
        "stage",
        "grade",
        "id",
        "name",
        "label",
        "target",
        "class",
        "outcome",
        "diagnosis",
        "disease",
        "mortality",
        "efficiency",
    }
)

# Built-in fallback context keywords for ambiguous packages like torch_geometric
_DEFAULT_CONDITIONAL_KEYWORDS: dict[tuple[str, str], frozenset[str]] = {
    ("materials_chem", "torch_geometric"): frozenset(
        {
            "smiles",
            "canonical_smiles",
            "inchi",
            "inchikey",
            "molecule",
            "molecular",
            "atom",
            "atoms",
            "atomic",
            "bond",
            "bonds",
            "crystal",
            "lattice",
            "cif",
            "sdf",
            "mol",
            "xyz",
            "poscar",
            "vasp",
            "dft",
            "rdkit",
            "pymatgen",
            "matminer",
            "ase",
            "qm9",
            "oc20",
            "mp_id",
            "material_id",
            "band_gap",
            "bandgap",
            "formation_energy",
            "e_above_hull",
            "perovskite",
            "polymer",
            "catalyst",
            "ligand",
            "chem",
            "chemical",
            "chemistry",
            "material",
            "materials",
            "ic50",
            "pic50",
            "logp",
            "solubility",
            "scaffold",
            "murcko",
        }
    ),
}

# Special extensionless filenames recognized as materials/chem artifacts
_SPECIAL_FILENAMES_BY_EXT: dict[str, str] = {
    "poscar": ".poscar",
    "contcar": ".poscar",
    "incar": ".vasp",
    "kpoints": ".vasp",
    "potcar": ".vasp",
}


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def build_ignore_dir_set(
    profiles: Sequence[ProfileSpec] | None = None,
    include_tests: bool = False,
) -> set[str]:
    """Compute lowercase directory names to ignore relative to the scan root."""
    ignored = {d.lower() for d in DEFAULT_IGNORE_DIRS}
    if profiles:
        for prof in profiles:
            for d in prof.ignore_dirs:
                ignored.add(d.strip().lower())
    if include_tests:
        ignored -= _TEST_ONLY_DIRS
    return ignored


def discover_project_files(
    root: str | Path,
    ignore_dirs: Iterable[str] | None = None,
    recursive: bool = True,
    include_tests: bool = False,
) -> tuple[list[Path], list[str]]:
    """Walk `root` skipping ignored directories strictly *inside* `root`.

    Returns (all_kept_files_sorted, ignored_dir_relpaths_sorted).
    """
    p_root = Path(root)
    if p_root.is_file():
        return [p_root], []
    if not p_root.exists():
        raise FileNotFoundError(f"Audit target does not exist: {p_root}")

    if ignore_dirs is None:
        skip_names = build_ignore_dir_set(include_tests=include_tests)
    else:
        skip_names = {d.strip().lower() for d in ignore_dirs}
        if include_tests:
            skip_names -= _TEST_ONLY_DIRS

    kept: list[Path] = []
    skipped_dirs: list[str] = []

    if not recursive:
        for entry in sorted(p_root.iterdir()):
            if (
                entry.is_file()
                and not is_sciaudit_generated_artifact(entry)
                and not is_os_or_office_temp_file(entry)
            ):
                kept.append(entry)
            elif entry.is_dir() and entry.name.lower() in skip_names:
                skipped_dirs.append(entry.name)
        return kept, skipped_dirs

    root_str = str(p_root)
    for dirpath, dirnames, filenames in os.walk(root_str, topdown=True):
        # Prune ignored subdirectories in-place so os.walk never descends into them!
        kept_dirs: list[str] = []
        rel_parent = os.path.relpath(dirpath, root_str)
        for dname in sorted(dirnames):
            dlow = dname.lower()
            if dlow in skip_names or dlow.endswith(".egg-info"):
                rel_d = dname if rel_parent == "." else os.path.join(rel_parent, dname)
                skipped_dirs.append(rel_d)
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if not is_sciaudit_generated_artifact(fpath) and not is_os_or_office_temp_file(fpath):
                kept.append(fpath)

    kept.sort()
    skipped_dirs.sort()

    # Fallback for repositories that store 100% of their analysis code inside `doc/` or `docs/`
    # (zero code files discovered anywhere outside skipped doc directories):
    if not any(fp.suffix.lower() in _CODE_EXTS for fp in kept):
        doc_skipped = [
            d for d in skipped_dirs if Path(d).name.lower() in ("doc", "docs")
        ]
        if doc_skipped:
            fallback_skip = ALWAYS_SKIP_DIRS | (set() if include_tests else _TEST_ONLY_DIRS)
            recovered: list[Path] = []
            for rel_d in doc_skipped:
                d_root = p_root / rel_d
                if not d_root.is_dir():
                    continue
                for dirpath, dirnames, filenames in os.walk(str(d_root), topdown=True):
                    dirnames[:] = [
                        dn for dn in sorted(dirnames)
                        if dn.lower() not in fallback_skip and not dn.lower().endswith(".egg-info")
                    ]
                    for fname in sorted(filenames):
                        fpath = Path(dirpath) / fname
                        if not is_sciaudit_generated_artifact(fpath) and not is_os_or_office_temp_file(fpath):
                            recovered.append(fpath)
            if any(fp.suffix.lower() in _CODE_EXTS for fp in recovered):
                kept.extend(recovered)
                kept.sort()
                skipped_dirs = [d for d in skipped_dirs if d not in set(doc_skipped)]

    return kept, skipped_dirs


def _extract_r_imports(text: str) -> set[str]:
    """Extract R package names from library/require/requireNamespace/p_load/pkg::fn."""
    found: set[str] = set()
    for m in _R_LIB_RE.finditer(text):
        found.add(m.group(1).strip().lower())
    for m in _R_NS_RE.finditer(text):
        found.add(m.group(1).strip().lower())
    for m in _R_PACMAN_RE.finditer(text):
        for item in m.group(1).split(","):
            pkg = item.strip().strip("'\"").split("=")[0].strip()
            if pkg and re.match(r"^[A-Za-z][A-Za-z0-9_.]*$", pkg):
                found.add(pkg.lower())
    return found


def _extract_rmd_chunks_fast(text: str) -> str:
    """Extract only fenced R code chunks from .Rmd text for fast profiling."""
    parts: list[str] = []
    in_r = False
    for line in text.splitlines():
        if not in_r:
            if _RMD_CHUNK_OPEN_RE.match(line):
                in_r = True
        else:
            if _RMD_CHUNK_CLOSE_RE.match(line):
                in_r = False
            else:
                parts.append(line)
    return "\n".join(parts)


def _extract_code_imports_and_tokens(
    path: Path,
    max_bytes: int = 65536,
) -> tuple[set[str], set[str]]:
    """Fast scan of imports and normalized identifier tokens from a code file."""
    ext = path.suffix.lower()
    imports: set[str] = set()
    tokens: set[str] = set()
    try:
        read_limit = max_bytes * 4 if ext == ".ipynb" else (max_bytes * 2 if ext == ".rmd" else max_bytes)
        with path.open("rb") as fh:
            raw = fh.read(read_limit)
        text = raw.decode("utf-8-sig", errors="ignore")
    except Exception:
        return imports, tokens

    is_r_lang = ext in (".r", ".rmd")
    if ext == ".rmd":
        text = _extract_rmd_chunks_fast(text)[:max_bytes]
    elif ext == ".ipynb":
        try:
            nb = json.loads(text)
            meta = nb.get("metadata", {}) or {}
            ks_lang = str(
                (meta.get("kernelspec") or {}).get("language")
                or (meta.get("language_info") or {}).get("name")
                or "python"
            ).lower()
            if ks_lang in ("r", "ir", "rlang"):
                is_r_lang = True
            code_parts: list[str] = []
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    src = cell.get("source", "")
                    code_parts.append("".join(src) if isinstance(src, list) else str(src))
            text = "\n".join(code_parts)[:max_bytes]
        except Exception:
            return imports, tokens

    if is_r_lang:
        imports.update(_extract_r_imports(text))
        for m in _R_DOTTED_IDENT_RE.finditer(text):
            nt = _norm_token(m.group(1))
            if nt:
                tokens.add(nt)
    elif ext in (".py", ".ipynb"):
        for m in _PY_IMPORT_RE.finditer(text):
            if m.group(1):
                mod = m.group(1).strip()
                imports.add(mod.lower())
                imports.add(mod.split(".", 1)[0].lower())
            elif m.group(2):
                for part in m.group(2).split(","):
                    cleaned = part.strip().split(" as ", 1)[0].strip()
                    if cleaned:
                        imports.add(cleaned.lower())
                        imports.add(cleaned.split(".", 1)[0].lower())

    for m in _IDENT_RE.finditer(text):
        tok = m.group(0).lower()
        tokens.add(tok)

    return imports, tokens


def profile_directory(
    root: str | Path,
    available_profiles: dict[str, ProfileSpec] | None = None,
    recursive: bool = True,
    include_tests: bool = False,
    activation_threshold: float = 2.0,
) -> ProfileDetectionResult:
    """0.05s Repo DNA Auto-Profiler.

    Scans non-vendored files under `root` for:
      1. Domain-characteristic file extensions
      2. Domain-characteristic package imports (with conditional keyword gating)
      3. Domain-characteristic CSV/TSV/XLSX column headers (fast header-only peek)
      4. Domain-characteristic column/keyword identifiers in code files

    Returns a ProfileDetectionResult activating 1 or more matching domain profiles,
    or falling back to ["general_ml"] if none exceed `activation_threshold`.
    """
    t0 = time.perf_counter()
    root_path = Path(root)
    from .core.archive_scan import _remap_path, extract_zip_to_temp, is_supported_archive

    if root_path.is_file() and is_supported_archive(root_path):
        import shutil
        import zipfile

        try:
            tmp_dir, scan_root = extract_zip_to_temp(root_path)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"BadZipFile: {exc}") from exc
        try:
            res = profile_directory(
                scan_root,
                available_profiles=available_profiles,
                recursive=recursive,
                include_tests=include_tests,
                activation_threshold=activation_threshold,
            )
            res.target = str(root_path)
            res.ignored_dirs = [
                _remap_path(d, scan_root, str(root_path)) or d for d in res.ignored_dirs
            ]
            res.runtime_ms = (time.perf_counter() - t0) * 1000.0
            return res
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    profiles_map = (
        dict(available_profiles)
        if available_profiles is not None
        else discover_builtin_profiles()
    )
    domain_profiles = [
        spec for name, spec in sorted(profiles_map.items()) if name != "general_ml"
    ]

    ignore_dirs = build_ignore_dir_set(domain_profiles, include_tests=include_tests)
    all_files, ignored_dirs = discover_project_files(
        root, ignore_dirs=ignore_dirs, recursive=recursive, include_tests=include_tests
    )

    repo_extensions: set[str] = set()
    repo_imports: set[str] = set()
    repo_code_tokens: set[str] = set()
    repo_columns: set[str] = set()

    # Cap header/code peeks on giant repositories so profiling stays blazingly fast
    max_code_files_profiled = 120
    max_table_files_profiled = 60
    code_seen = 0
    table_seen = 0

    for fpath in all_files:
        suffix = fpath.suffix.lower()
        if suffix:
            repo_extensions.add(suffix)
            # Also catch double .gz extensions like .nii.gz, .fastq.gz, .vcf.gz, .mtx.gz
            if suffix == ".gz":
                fname_low = fpath.name.lower()
                for dext in _DOUBLE_GZ_EXTS:
                    if fname_low.endswith(dext):
                        repo_extensions.add(dext)
                        repo_extensions.add(dext[:-3])
                        break
        else:
            mapped_ext = _SPECIAL_FILENAMES_BY_EXT.get(fpath.name.lower())
            if mapped_ext:
                repo_extensions.add(mapped_ext)

        if suffix in _CODE_EXTS and code_seen < max_code_files_profiled:
            imps, toks = _extract_code_imports_and_tokens(fpath)
            repo_imports.update(imps)
            repo_code_tokens.update(toks)
            code_seen += 1
        elif suffix in _TABLE_EXTS and table_seen < max_table_files_profiled:
            hdrs = peek_table_headers(fpath)
            for h in hdrs:
                nh = _norm_token(h)
                if nh:
                    repo_columns.add(nh)
            table_seen += 1

    # Also build token bag combining code tokens + column headers + stems & stem sub-tokens for conditional gating
    stem_tokens: set[str] = set()
    for p in all_files[:200]:
        st = _norm_token(p.stem)
        if st:
            stem_tokens.add(st)
            for sub_t in st.split("_"):
                if len(sub_t) >= 3:
                    stem_tokens.add(sub_t)

    # 5. Fast capped scan of top-level README & dependency manifests (requirements.txt / environment.yml / pyproject.toml)
    readme_chunks: list[str] = []
    p_root = Path(root)
    if p_root.is_dir():
        _manifest_pkg_re = re.compile(r"^\s*[-*]?\s*([A-Za-z][A-Za-z0-9_.-]{1,40})(?:\s*[=<>!~]|$)")
        for fpath in all_files:
            try:
                rel_parts = fpath.relative_to(p_root).parts
            except ValueError:
                continue
            if len(rel_parts) > 2:
                continue
            fl = fpath.name.lower()
            if fl.startswith("readme") and fpath.suffix.lower() in ("", ".md", ".rst", ".txt"):
                try:
                    readme_chunks.append(fpath.read_bytes()[:16384].decode("utf-8", errors="ignore").lower())
                except Exception:
                    pass
            elif fl in ("requirements.txt", "environment.yml", "environment.yaml", "pyproject.toml", "description"):
                try:
                    mtxt = fpath.read_bytes()[:16384].decode("utf-8", errors="ignore")
                    readme_chunks.append(mtxt.lower())
                    if fl in ("requirements.txt", "environment.yml", "environment.yaml"):
                        for line in mtxt.splitlines():
                            sline = line.split("#", 1)[0].strip()
                            if not sline or sline.startswith(("http", "git+", "-", "channels", "dependencies", "name:", "prefix:")):
                                if not sline.startswith("- "):
                                    continue
                            m_pkg = _manifest_pkg_re.match(sline)
                            if m_pkg:
                                pkg_norm = m_pkg.group(1).strip().lower().replace("-", "_")
                                if pkg_norm not in ("python", "pip", "conda", "name", "channels", "dependencies", "prefix"):
                                    repo_imports.add(pkg_norm)
                                    repo_imports.add(m_pkg.group(1).strip().lower())
                except Exception:
                    pass
    readme_blob = "\n".join(readme_chunks)

    all_context_tokens = repo_code_tokens | repo_columns | stem_tokens | repo_imports
    for ext in repo_extensions:
        all_context_tokens.add(ext.lstrip("."))

    scores: dict[str, float] = {}
    evidence: dict[str, dict[str, list[str]]] = {}
    active: list[str] = []

    for spec in domain_profiles:
        matched_imports: list[str] = []
        matched_exts: list[str] = []
        matched_cols: list[str] = []
        matched_code_kws: list[str] = []
        matched_readme_phrases: list[str] = []

        # 1. File extensions (+3.0 each, capped at 9.0; supports conditional_extensions gating)
        raw_cond_ext = spec.extra.get("conditional_extensions") if isinstance(spec.extra, dict) else None
        cond_ext_map: dict[str, set[str]] = {}
        if isinstance(raw_cond_ext, dict):
            for k, v in raw_cond_ext.items():
                if isinstance(v, (list, tuple)):
                    ek = (str(k) if str(k).startswith(".") else f".{k}").lower()
                    cond_ext_map[ek] = {str(t).lower() for t in v if t}

        for ext in spec.detect_extensions:
            norm_ext = (ext if ext.startswith(".") else f".{ext}").lower()
            if norm_ext not in repo_extensions:
                continue
            req_ext_kws = cond_ext_map.get(norm_ext)
            if req_ext_kws is not None:
                if all_context_tokens & req_ext_kws:
                    matched_exts.append(norm_ext)
            else:
                matched_exts.append(norm_ext)

        # 2. Imports (+3.0 each; conditional imports require domain context token)
        cond_map = {k.lower(): {t.lower() for t in v} for k, v in spec.conditional_imports.items()}
        for pkg in spec.detect_imports:
            pl = pkg.strip().lower()
            if not pl:
                continue
            if pl not in repo_imports:
                continue
            # Check conditional gating if declared or built-in (e.g. torch_geometric, glmnet)
            req_kws = cond_map.get(pl) or _DEFAULT_CONDITIONAL_KEYWORDS.get((spec.name, pl))
            if req_kws is not None:
                if (all_context_tokens & req_kws) or matched_exts:
                    matched_imports.append(pkg)
            else:
                matched_imports.append(pkg)

        for pkg, req_kws_list in spec.conditional_imports.items():
            pl = pkg.strip().lower()
            if pl in repo_imports and pkg not in matched_imports:
                req_kws = {k.lower() for k in req_kws_list}
                if (all_context_tokens & req_kws) or matched_exts:
                    matched_imports.append(pkg)

        # 3. Table column headers (+2.0 high-specificity, +0.5 low-specificity)
        raw_low_cols = spec.extra.get("low_specificity_columns") if isinstance(spec.extra, dict) else None
        low_spec_cols = (
            {_norm_token(str(c)) for c in raw_low_cols if _norm_token(str(c))}
            if isinstance(raw_low_cols, (list, tuple))
            else set()
        )
        spec_col_norms = list(dict.fromkeys(_norm_token(c) for c in spec.detect_columns if _norm_token(c)))
        col_score = 0.0
        for col_norm in spec_col_norms:
            if col_norm in repo_columns:
                matched_cols.append(col_norm)
                col_score += 0.5 if col_norm in low_spec_cols else 2.0

        # 4. Domain column/keyword tokens appearing in code (+1.2 high-specificity, +0.3/+0.4 low-specificity)
        code_kw_score = 0.0
        for col_norm in spec_col_norms:
            if col_norm in repo_code_tokens and col_norm not in matched_cols:
                matched_code_kws.append(col_norm)
                if col_norm in low_spec_cols:
                    code_kw_score += 0.3
                elif col_norm in _LOW_SPECIFICITY_CODE_TOKENS:
                    code_kw_score += 0.4
                else:
                    code_kw_score += 1.2

        # 5. High-specificity README / manifest domain phrases (+2.0 each, capped at 6.0)
        readme_score = 0.0
        raw_rm_phrases = spec.extra.get("detect_readme_phrases") if isinstance(spec.extra, dict) else None
        if readme_blob and isinstance(raw_rm_phrases, (list, tuple)):
            for ph in raw_rm_phrases:
                phs = str(ph).strip().lower()
                if not phs:
                    continue
                if re.search(r"(?<![a-z0-9])" + re.escape(phs) + r"(?![a-z0-9])", readme_blob):
                    matched_readme_phrases.append(phs)
                    readme_score += 2.0
                    if readme_score >= 6.0:
                        break

        score = (
            min(9.0, 3.0 * len(set(matched_exts)))
            + min(12.0, 3.0 * len(set(matched_imports)))
            + min(10.0, col_score)
            + min(6.0, code_kw_score)
            + min(6.0, readme_score)
        )
        scores[spec.name] = score
        evidence[spec.name] = {
            "imports": sorted(set(matched_imports)),
            "extensions": sorted(set(matched_exts)),
            "columns": sorted(set(matched_cols)),
            "code_keywords": sorted(set(matched_code_kws))[:15],
            "readme_phrases": sorted(set(matched_readme_phrases))[:10],
        }
        if score >= activation_threshold:
            active.append(spec.name)

    if not active:
        active = ["general_ml"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ProfileDetectionResult(
        target=str(root),
        active_profiles=active,
        scores=scores,
        evidence=evidence,
        files_inspected=len(all_files),
        ignored_dirs=ignored_dirs,
        runtime_ms=elapsed_ms,
    )
