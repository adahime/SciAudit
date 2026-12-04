"""Cross-File Python Symbol Table, Import Scope Resolver & Inter-Procedural Summary Engine.

Pure Python Standard Library ONLY (`sciaudit.core.symbol_table`).

Replaces naive global string-matching approximations with genuine repository-wide
static analysis:
  1. Module & Import Scope Resolution: builds canonical module paths and per-file
     import binding tables (`import a.b as m`, `from .sub import fn as g`), resolving
     calls across modules accurately.
  2. Nested Vendored Subrepo Detection: identifies embedded upstream third-party
     repositories nested >=2 levels deep (with their own README/requirements/setup/tools)
     whose standalone scripts are never imported by the host project.
  3. Inter-Procedural Call-Site Parameter Provenance:
     - Detects misnamed `test_*` parameters that receive `val_*` at 100% of resolved
       call sites (`PROVEN_VAL`), eliminating naming-alias false positives.
     - Detects generic / `val_*` parameters (e.g., `data_b`, `eval_x`) that receive
       `test_*` data at resolved call sites (`PROVEN_TEST`), catching disguised leakage
       even when variables are not named `test_*`!
  4. Inter-Procedural Function Summaries:
     - `returns_presplit_scaled`: helper functions that fit a stateful scaler/resampler
       on their input without splitting (propagating cross-file pre-split taint).
     - `returns_split_tuple`: helper functions returning `train_test_split` / `random_split`
       (structurally tainting positional held-out outputs like `a, b = make_splits(df)`
       even when `b` is named `data_b`!).
  5. YAML / Default-Arg Constant Propagation:
     - Detects Hydra/YAML configs binding `test_loader` / `data_loader_test` to `split: val`
       and config flags disabled across all repo configs (e.g., `TEST.EVAL: False`), plus
       `default=False` boolean parameters never passed `True` anywhere in the repo.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import CodeDocument
from .ast_utils import (
    fast_norm_path,
    get_cached_live_nodes,
    get_call_name,
    get_full_attr_name,
    walk_live_nodes,
)

_VAL_ARG_RE = re.compile(
    r"(?:^|_)(?:x_?val|y_?val|x_?valid|y_?valid|val_?(?:x|y|df|data|dataset|ds|set|loader|dl|split|idx|indices|files?)|"
    r"valid_?(?:x|y|df|data|dataset|ds|set|loader|dl|split|idx|indices)|dev_?(?:x|y|df|data|dataset|set|loader))(?:$|_)",
    re.IGNORECASE,
)
_TEST_ARG_RE = re.compile(
    r"(?:^|_)(?:x_?test|y_?test|x_?te|y_?te|(?:test|tst)_?(?:x|y|df|data|dataset|ds|set|loader|dl|split|idx|indices|files?)|"
    r"dtest|holdout_?(?:x|y|df|data|set|loader)|external_?(?:x|y|df|data|set|loader))(?:$|_)",
    re.IGNORECASE,
)
_STATEFUL_FIT_PREPS: frozenset[str] = frozenset(
    {
        "StandardScaler",
        "MinMaxScaler",
        "RobustScaler",
        "MaxAbsScaler",
        "QuantileTransformer",
        "PowerTransformer",
        "Normalizer",
        "SimpleImputer",
        "KNNImputer",
        "IterativeImputer",
        "PCA",
        "TruncatedSVD",
        "SelectKBest",
        "SelectFromModel",
        "RFE",
        "RFECV",
        "SMOTE",
        "ADASYN",
        "RandomOverSampler",
        "RandomUnderSampler",
        "TfidfVectorizer",
        "CountVectorizer",
    }
)
_SPLIT_RETURN_FUNCS: frozenset[str] = frozenset({"train_test_split", "random_split"})
_VENDOR_DIR_MARKERS: frozenset[str] = frozenset(
    {"readme.md", "readme.rst", "requirements.txt", "setup.py", "pyproject.toml", "license", "license.txt", "license.md"}
)
_YAML_BOOL_FALSE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:false|no|off)\s*(?:#.*)?$",
    re.IGNORECASE,
)
_YAML_BOOL_TRUE_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:true|yes|on)\s*(?:#.*)?$",
    re.IGNORECASE,
)
_YAML_SPLIT_VAL_RE = re.compile(
    r"^\s*split\s*:\s*['\"]?(?:val|valid|validation|dev)['\"]?\s*(?:#.*)?$",
    re.IGNORECASE,
)
_YAML_TEST_LOADER_KEY_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*(?:test|eval)[A-Za-z0-9_]*)\s*:\s*(?:#.*)?$",
    re.IGNORECASE,
)


def norm_path(p: str | Path) -> str:
    return fast_norm_path(str(p))


@dataclass(slots=True)
class ImportBinding:
    """Resolved local binding inside a single Python file."""

    local_name: str
    target_module: str  # dotted module name (best-effort)
    target_symbol: str | None  # None when binding refers to a module (`import a.b as m`)
    target_file: str | None = None  # normalized path if resolved inside repo


@dataclass(slots=True)
class FunctionSummary:
    """Inter-procedural summary of a top-level function or class method."""

    file_norm: str
    qualname: str  # `fn` or `Cls.fn`
    name: str
    param_names: list[str]
    bool_false_defaults: set[str] = field(default_factory=set)
    returns_presplit_scaled: str | None = None  # transformer name if pre-split scaling returned
    returns_split_tuple: bool = False  # True if returns train_test_split / random_split tuple
    returns_arg_index: int | None = None  # e.g. identity/eval wrapper returning metric of arg k
    is_pure_eval_fn: bool = False  # True if evaluates model(loader) & returns scalar metric


@dataclass(slots=True)
class RepoSymbolTable:
    """Repository-wide resolved Python symbol table & inter-procedural summary index."""

    target_norm: str = ""
    module_to_file: dict[str, str] = field(default_factory=dict)
    file_to_module: dict[str, str] = field(default_factory=dict)
    file_imports: dict[str, dict[str, ImportBinding]] = field(default_factory=dict)
    imported_files_by: dict[str, set[str]] = field(default_factory=dict)  # target_file -> set of importer files
    summaries_by_file: dict[str, dict[str, FunctionSummary]] = field(default_factory=dict)
    summaries_by_name: dict[str, list[FunctionSummary]] = field(default_factory=dict)
    # (file_norm, func_name, param_name) -> "PROVEN_VAL" | "PROVEN_TEST"
    param_provenance: dict[tuple[str, str, str], str] = field(default_factory=dict)
    # (file_norm, func_name, param_name) for default=False bool params NEVER passed True
    always_false_params: set[tuple[str, str, str]] = field(default_factory=set)
    # Nested vendored subrepo dead files (e.g. `src/nala/models/point_encoder/Point-MAE/...`)
    vendored_subrepo_roots: list[str] = field(default_factory=list)
    vendored_dead_files: set[str] = field(default_factory=set)
    # Config-derived constants from repo YAML files
    yaml_disabled_flags: set[str] = field(default_factory=set)  # e.g. {"TEST.EVAL"}
    yaml_val_backed_test_keys: set[str] = field(default_factory=set)  # e.g. {"data_loader_test"}
    # Resolved cross-file call edges: caller_file -> set of (callee_file, callee_name)
    resolved_call_edges: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    # Class inheritance hierarchy: class_name -> set of base class names
    class_bases: dict[str, set[str]] = field(default_factory=dict)
    # Class `self.<attr>` proven to hold validation data: (file_norm, attr_name)
    self_val_attrs: set[tuple[str, str]] = field(default_factory=set)

    def resolve_callee(self, caller_file_norm: str, call: ast.Call) -> tuple[str | None, str]:
        """Resolve `call` in `caller_file_norm` to `(target_file_norm | None, target_name)`."""
        bindings = self.file_imports.get(caller_file_norm, {})
        fn = call.func
        if isinstance(fn, ast.Name):
            b = bindings.get(fn.id)
            if b is not None and b.target_file:
                return b.target_file, (b.target_symbol or fn.id)
            return None, fn.id
        if isinstance(fn, ast.Attribute):
            if isinstance(fn.value, ast.Name):
                b = bindings.get(fn.value.id)
                if b is not None and b.target_file and b.target_symbol is None:
                    return b.target_file, fn.attr
            return None, fn.attr
        return None, ""

    def get_param_role(self, file_path: str | None, func_name: str, param_name: str) -> str | None:
        if not file_path:
            return None
        return self.param_provenance.get((norm_path(file_path), func_name, param_name))

    def is_always_false_param(self, file_path: str | None, func_name: str, param_name: str) -> bool:
        if not file_path:
            return False
        return (norm_path(file_path), func_name, param_name) in self.always_false_params

    def is_vendored_dead_file(self, file_path: str | None) -> bool:
        if not file_path:
            return False
        return norm_path(file_path) in self.vendored_dead_files

    def is_self_attr_proven_val(self, file_path: str | None, attr_name: str) -> bool:
        if not file_path or not attr_name:
            return False
        return (norm_path(file_path), attr_name) in self.self_val_attrs

    def is_subclass_of(self, class_name: str, base_name: str) -> bool:
        seen: set[str] = set()
        stack = list(self.class_bases.get(class_name, ()))
        while stack:
            b = stack.pop()
            if b == base_name:
                return True
            if b not in seen:
                seen.add(b)
                stack.extend(self.class_bases.get(b, ()))
        return False

    def lookup_summary(self, caller_file: str | None, call: ast.Call) -> FunctionSummary | None:
        if not caller_file:
            return None
        cnorm = norm_path(caller_file)
        tfile, tname = self.resolve_callee(cnorm, call)
        if not tname:
            return None
        if tfile:
            s = self.summaries_by_file.get(tfile, {}).get(tname)
            if s is not None:
                return s
        # Local same-file lookup
        s_local = self.summaries_by_file.get(cnorm, {}).get(tname)
        if s_local is not None:
            return s_local
        # Unique repo-wide fallback
        cands = self.summaries_by_name.get(tname, [])
        if len(cands) == 1:
            return cands[0]
        return None

    def to_summary(self) -> dict[str, Any]:
        return {
            "modules_indexed": len(self.file_to_module),
            "import_edges": sum(len(v) for v in self.imported_files_by.values()),
            "resolved_call_edges": sum(len(v) for v in self.resolved_call_edges.values()),
            "function_summaries": sum(len(v) for v in self.summaries_by_file.values()),
            "proven_val_params": sum(1 for v in self.param_provenance.values() if v == "PROVEN_VAL"),
            "proven_test_params": sum(1 for v in self.param_provenance.values() if v == "PROVEN_TEST"),
            "always_false_params": len(self.always_false_params),
            "vendored_subrepos": len(self.vendored_subrepo_roots),
            "vendored_dead_files": len(self.vendored_dead_files),
            "yaml_disabled_flags": sorted(self.yaml_disabled_flags)[:10],
            "yaml_val_backed_test_keys": sorted(self.yaml_val_backed_test_keys)[:10],
        }


def _module_candidates(rel_path: Path) -> list[str]:
    parts = list(rel_path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    cands = [".".join(parts)]
    # Common source roots (`src/`, `lib/`, `code/`, `python/`)
    if len(parts) >= 2 and parts[0].lower() in ("src", "lib", "code", "python", "scripts"):
        cands.append(".".join(parts[1:]))
    if len(parts) >= 2:
        cands.append(".".join(parts[-2:]))
    return cands


def _summarize_function(file_norm: str, fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> FunctionSummary:
    params = [a.arg for a in fn.args.args if a.arg not in ("self", "cls")]
    # Track boolean `default=False` parameters
    bool_false: set[str] = set()
    all_args = list(fn.args.args)
    defaults = list(fn.args.defaults)
    offset = len(all_args) - len(defaults)
    for idx, dval in enumerate(defaults):
        arg_name = all_args[offset + idx].arg
        if isinstance(dval, ast.Constant) and dval.value is False:
            bool_false.add(arg_name)
    for kw_a, kw_d in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=False):
        if isinstance(kw_d, ast.Constant) and kw_d.value is False:
            bool_false.add(kw_a.arg)

    # Infer pre-split scaling & split-tuple return summaries
    has_internal_split = False
    prep_fitted: str | None = None
    returns_split = False
    eval_calls = 0
    for node in walk_live_nodes(fn):
        if isinstance(node, ast.Call):
            cn = get_call_name(node)
            if cn in _SPLIT_RETURN_FUNCS or cn in ("KFold", "StratifiedKFold", "GroupKFold"):
                has_internal_split = True
            if cn in _STATEFUL_FIT_PREPS:
                prep_fitted = cn
            elif cn in ("fit_transform", "fit_resample") and isinstance(node.func, ast.Attribute):
                recv = get_full_attr_name(node.func.value).lower()
                if any(k in recv for k in ("scaler", "imputer", "pca", "smote", "vec", "tfidf", "norm", "preproc")):
                    prep_fitted = prep_fitted or "StatefulPreprocessor"
            elif cn in ("eval", "no_grad", "inference_mode"):
                eval_calls += 1
        elif isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Call) and get_call_name(node.value) in _SPLIT_RETURN_FUNCS:
                returns_split = True

    return FunctionSummary(
        file_norm=file_norm,
        qualname=qualname,
        name=fn.name,
        param_names=params,
        bool_false_defaults=bool_false,
        returns_presplit_scaled=(prep_fitted if (prep_fitted and not has_internal_split) else None),
        returns_split_tuple=returns_split,
        is_pure_eval_fn=(eval_calls > 0 and not returns_split),
    )


def _scan_yaml_configs(all_files: Sequence[Path]) -> tuple[set[str], set[str]]:
    """Extract repo-wide disabled boolean flags and val-backed test loader keys from YAML configs."""
    seen_false: set[str] = set()
    seen_true: set[str] = set()
    val_backed_test_keys: set[str] = set()

    for fp in all_files[:350]:
        if fp.suffix.lower() not in (".yaml", ".yml"):
            continue
        try:
            if fp.stat().st_size > 256 * 1024:
                continue
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()[:400]
        except Exception:
            continue

        # Track 2-level YAML indent stack (e.g. TEST: -> EVAL: False, data_loader_test: -> split: val)
        stack: list[tuple[int, str]] = []
        for raw_ln in lines:
            stripped = raw_ln.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_ln) - len(raw_ln.lstrip(" "))
            while stack and stack[-1][0] >= indent:
                stack.pop()

            m_f = _YAML_BOOL_FALSE_RE.match(raw_ln)
            if m_f:
                k = m_f.group(1)
                full_k = ".".join([s[1] for s in stack] + [k])
                seen_false.add(full_k)
                seen_false.add(k)
                continue
            m_t = _YAML_BOOL_TRUE_RE.match(raw_ln)
            if m_t:
                k = m_t.group(1)
                full_k = ".".join([s[1] for s in stack] + [k])
                seen_true.add(full_k)
                seen_true.add(k)
                continue

            if _YAML_SPLIT_VAL_RE.match(raw_ln):
                for _, parent_k in stack:
                    if "test" in parent_k.lower():
                        val_backed_test_keys.add(parent_k.lower())
                        # Also detect `data_loader_test` style aliases if config file itself is named `test`
                if "test" in fp.stem.lower() and not stack:
                    val_backed_test_keys.add("data_loader_test")
                continue

            m_sec = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?:#.*)?$", raw_ln)
            if m_sec:
                stack.append((indent, m_sec.group(1)))

    # A flag is only provably disabled if it's False in configs and NEVER True in any config!
    disabled_flags = {f for f in seen_false if f not in seen_true and "." in f}
    return disabled_flags, val_backed_test_keys


def _detect_nested_vendored_subrepos(target: Path, all_files: Sequence[Path]) -> list[Path]:
    """Detect embedded upstream third-party subrepos nested >=2 levels below the effective repo root."""
    if not target.is_dir():
        return []
    # Unwrap a single-directory archive wrapper (e.g., extracted GitHub `<repo>-main/` zip)
    effective_root = target
    try:
        top_entries = [e for e in target.iterdir() if not e.name.startswith(".")]
        if len(top_entries) == 1 and top_entries[0].is_dir():
            effective_root = top_entries[0]
    except OSError:
        pass
    dir_files: dict[Path, set[str]] = {}
    dir_subdirs: dict[Path, set[str]] = {}
    for fp in all_files:
        try:
            rel = fp.relative_to(effective_root)
        except ValueError:
            continue
        if len(rel.parts) < 3:
            continue
        par = fp.parent
        dir_files.setdefault(par, set()).add(fp.name.lower())
        if par.parent != effective_root:
            dir_subdirs.setdefault(par.parent, set()).add(par.name.lower())

    vendored_roots: list[Path] = []
    for dpath, fnames in sorted(dir_files.items()):
        try:
            depth = len(dpath.relative_to(effective_root).parts)
        except ValueError:
            continue
        if depth < 2:
            continue
        markers = fnames & _VENDOR_DIR_MARKERS
        subdirs = dir_subdirs.get(dpath, set())
        # Strong structural signature of an embedded standalone repo inside a subfolder
        # (e.g. `src/nala/models/point_encoder/Point-MAE/` having README.md + requirements/tools/cfgs)
        has_readme = any(m.startswith("readme") for m in markers)
        has_pkg_or_lic = bool(markers & {"requirements.txt", "setup.py", "pyproject.toml", "license", "license.txt", "license.md"})
        has_subrepo_dirs = len(subdirs & {"tools", "cfgs", "configs", "segmentation", "classification", "datasets", "models", "scripts"}) >= 2
        if (has_readme and (has_pkg_or_lic or has_subrepo_dirs)) or (has_pkg_or_lic and has_subrepo_dirs):
            # Avoid adding nested children of an already-detected vendored root
            if not any(dpath.is_relative_to(vr) for vr in vendored_roots):
                vendored_roots.append(dpath)
    return vendored_roots


def build_repo_symbol_table(
    target: Path,
    code_docs: Sequence[CodeDocument],
    all_files: Sequence[Path],
) -> RepoSymbolTable:
    """Build a repository-wide import-resolved symbol table and inter-procedural summary index."""
    symtab = RepoSymbolTable(target_norm=norm_path(target))
    py_docs = [d for d in code_docs if d.language == "python"]
    if not py_docs:
        return symtab

    # 1. Index module paths for all `.py` files (using zero-syscall fast_norm_path & cached AST)
    target_is_dir = target.is_dir()
    target_abs = norm_path(target)
    parsed_py: list[tuple[CodeDocument, str, ast.Module]] = []
    py_file_norms: set[str] = set()
    for doc in py_docs:
        fnorm = doc.norm_path()
        tree = doc.parsed_ast()
        if tree is None:
            continue
        parsed_py.append((doc, fnorm, tree))
        p_obj = Path(doc.path)
        if p_obj.suffix.lower() == ".py" and not doc.cell_line_map:
            py_file_norms.add(fnorm)
            try:
                if target_is_dir and fnorm.startswith(target_abs):
                    rel = Path(fnorm[len(target_abs):].lstrip("\\/"))
                else:
                    rel = Path(p_obj.name)
            except Exception:
                rel = Path(p_obj.name)
            cands = _module_candidates(rel)
            if cands:
                symtab.file_to_module[fnorm] = cands[0]
                for c in cands:
                    symtab.module_to_file.setdefault(c, fnorm)
                symtab.module_to_file.setdefault(p_obj.stem, fnorm)

    # 2. Resolve imports per file & collect function summaries
    for doc, fnorm, tree in parsed_py:
        cur_mod = symtab.file_to_module.get(fnorm, "")
        cur_pkg_parts = cur_mod.split(".")[:-1] if cur_mod else []
        if Path(doc.path).name == "__init__.py" and cur_mod:
            cur_pkg_parts = cur_mod.split(".")

        bindings: dict[str, ImportBinding] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mname = alias.name
                    local = alias.asname or mname.split(".")[0]
                    tfile = symtab.module_to_file.get(mname) or symtab.module_to_file.get(mname.split(".")[-1])
                    if tfile == fnorm:
                        tfile = None
                    bindings[local] = ImportBinding(local, mname, None, tfile)
                    if tfile:
                        symtab.imported_files_by.setdefault(tfile, set()).add(fnorm)
            elif isinstance(node, ast.ImportFrom):
                base_mod = node.module or ""
                if node.level > 0:
                    up = max(0, len(cur_pkg_parts) - (node.level - 1))
                    prefix = ".".join(cur_pkg_parts[:up])
                    full_mod = f"{prefix}.{base_mod}".strip(".") if base_mod else prefix
                else:
                    full_mod = base_mod
                tfile_mod = (
                    symtab.module_to_file.get(full_mod)
                    or (symtab.module_to_file.get(full_mod.split(".")[-1]) if full_mod else None)
                )
                for alias in node.names:
                    if alias.name == "*":
                        if tfile_mod and tfile_mod != fnorm:
                            symtab.imported_files_by.setdefault(tfile_mod, set()).add(fnorm)
                        continue
                    local = alias.asname or alias.name
                    sub_mod = f"{full_mod}.{alias.name}".strip(".")
                    tfile_sub = symtab.module_to_file.get(sub_mod)
                    if tfile_sub and tfile_sub != fnorm:
                        bindings[local] = ImportBinding(local, sub_mod, None, tfile_sub)
                        symtab.imported_files_by.setdefault(tfile_sub, set()).add(fnorm)
                    elif tfile_mod and tfile_mod != fnorm:
                        bindings[local] = ImportBinding(local, full_mod, alias.name, tfile_mod)
                        symtab.imported_files_by.setdefault(tfile_mod, set()).add(fnorm)
                    else:
                        bindings[local] = ImportBinding(local, full_mod, alias.name, None)

        symtab.file_imports[fnorm] = bindings

        # Build function & method summaries
        file_sums: dict[str, FunctionSummary] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fs = _summarize_function(fnorm, node, node.name)
                file_sums[node.name] = fs
                symtab.summaries_by_name.setdefault(node.name, []).append(fs)
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    bname = get_full_attr_name(base)
                    if bname:
                        symtab.class_bases.setdefault(node.name, set()).add(bname.split(".")[-1])
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        qn = f"{node.name}.{item.name}"
                        fs = _summarize_function(fnorm, item, qn)
                        file_sums[qn] = fs
                        file_sums.setdefault(item.name, fs)
                        symtab.summaries_by_name.setdefault(item.name, []).append(fs)
                        # Track `self.<test_attr> = <val_expr>` or `split='val'` inside __init__ / setup
                        if item.name in ("__init__", "setup", "prepare_data", "build_dataloaders"):
                            for sub in ast.walk(item):
                                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                                    t0 = sub.targets[0]
                                    if (
                                        isinstance(t0, ast.Attribute)
                                        and isinstance(t0.value, ast.Name)
                                        and t0.value.id == "self"
                                    ):
                                        rhs_names = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                                        rhs_has_val = any(_VAL_ARG_RE.search(n) for n in rhs_names)
                                        rhs_has_test = any(_TEST_ARG_RE.search(n) for n in rhs_names)
                                        rhs_val_kw = isinstance(sub.value, ast.Call) and any(
                                            kw.arg in ("split", "mode", "phase", "subset")
                                            and isinstance(kw.value, ast.Constant)
                                            and isinstance(kw.value.value, str)
                                            and kw.value.value.strip().lower() in ("val", "valid", "validation", "dev")
                                            for kw in sub.value.keywords
                                        )
                                        if (rhs_has_val and not rhs_has_test) or rhs_val_kw:
                                            symtab.self_val_attrs.add((fnorm, t0.attr))
        symtab.summaries_by_file[fnorm] = file_sums

    # 3. Scan ALL call sites across the repo (including `.ipynb` cells!) to compute:
    #    - resolved cross-file call edges
    #    - inter-procedural parameter provenance (`PROVEN_VAL` vs `PROVEN_TEST`)
    #    - `default=False` boolean parameters passed `True` anywhere
    param_arg_roles: dict[tuple[str, str, str], set[str]] = {}
    bool_param_passed_true: set[tuple[str, str, str]] = set()
    func_called: set[tuple[str, str]] = set()
    func_called_with_star: set[tuple[str, str]] = set()

    def _classify_arg_expr(expr: ast.AST) -> str:
        names = {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
        has_val = any(_VAL_ARG_RE.search(n) for n in names)
        has_test = any(_TEST_ARG_RE.search(n) for n in names)
        if has_test and not has_val:
            return "TEST"
        if has_val and not has_test:
            return "VAL"
        return "OTHER"

    for doc, fnorm, _tree in parsed_py:
        for node in get_cached_live_nodes(doc):
            if not isinstance(node, ast.Call):
                continue
            tfile, tname = symtab.resolve_callee(fnorm, node)
            if not tname:
                continue
            if tfile:
                symtab.resolved_call_edges.setdefault(fnorm, set()).add((tfile, tname))
            # Find candidate FunctionSummary targets
            targets: list[FunctionSummary] = []
            if tfile and tname in symtab.summaries_by_file.get(tfile, {}):
                targets = [symtab.summaries_by_file[tfile][tname]]
            elif tname in symtab.summaries_by_file.get(fnorm, {}):
                targets = [symtab.summaries_by_file[fnorm][tname]]
            elif len(symtab.summaries_by_name.get(tname, [])) == 1:
                targets = symtab.summaries_by_name[tname]
            if not targets:
                continue

            has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            )
            for tgt in targets:
                fkey = (tgt.file_norm, tgt.name)
                func_called.add(fkey)
                if has_star:
                    func_called_with_star.add(fkey)
                # Positional args
                for idx, arg_expr in enumerate(node.args):
                    if isinstance(arg_expr, ast.Starred):
                        break
                    if idx < len(tgt.param_names):
                        pname = tgt.param_names[idx]
                        role = _classify_arg_expr(arg_expr)
                        param_arg_roles.setdefault((tgt.file_norm, tgt.name, pname), set()).add(role)
                        if pname in tgt.bool_false_defaults and not (isinstance(arg_expr, ast.Constant) and arg_expr.value is False):
                            bool_param_passed_true.add((tgt.file_norm, tgt.name, pname))
                # Keyword args
                for kw in node.keywords:
                    if kw.arg and kw.arg in tgt.param_names:
                        pname = kw.arg
                        role = _classify_arg_expr(kw.value)
                        param_arg_roles.setdefault((tgt.file_norm, tgt.name, pname), set()).add(role)
                        if pname in tgt.bool_false_defaults and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                            bool_param_passed_true.add((tgt.file_norm, tgt.name, pname))

    # Derive strict PROVEN_VAL / PROVEN_TEST provenance
    for key, roles in param_arg_roles.items():
        if roles == {"VAL"}:
            symtab.param_provenance[key] = "PROVEN_VAL"
        elif roles == {"TEST"}:
            symtab.param_provenance[key] = "PROVEN_TEST"

    # Derive always-false default parameters ONLY for explicitly called functions (without *args/**kwargs)
    # and ONLY for test/eval/debug toggle flags (never general preprocessing flags like `scale=False`).
    _TEST_TOGGLE_PARAM_RE = re.compile(r"(?:test|eval|debug|oracle|cheat|leak|val_?as_?test)", re.IGNORECASE)
    for _fnorm, fsums in symtab.summaries_by_file.items():
        for fs in fsums.values():
            fkey = (fs.file_norm, fs.name)
            if fkey not in func_called or fkey in func_called_with_star:
                continue
            for bparam in fs.bool_false_defaults:
                if not _TEST_TOGGLE_PARAM_RE.search(bparam):
                    continue
                k = (fs.file_norm, fs.name, bparam)
                if k not in bool_param_passed_true:
                    symtab.always_false_params.add(k)

    # 4. Detect nested vendored subrepos whose standalone scripts are never imported by host code
    vendored_roots = _detect_nested_vendored_subrepos(target, all_files)
    vendored_norms = [norm_path(vr) for vr in vendored_roots]
    symtab.vendored_subrepo_roots = [str(vr) for vr in vendored_roots]
    if vendored_norms:
        for doc, fnorm, _ in parsed_py:
            p_obj = Path(doc.path)
            if p_obj.suffix.lower() != ".py" or doc.cell_line_map:
                continue
            for vr_norm in vendored_norms:
                if not (fnorm == vr_norm or fnorm.startswith(vr_norm + "\\") or fnorm.startswith(vr_norm + "/")):
                    continue
                importers = symtab.imported_files_by.get(fnorm, set())
                imported_by_host = any(
                    not (imp == vr_norm or imp.startswith(vr_norm + "\\") or imp.startswith(vr_norm + "/"))
                    for imp in importers
                )
                if not imported_by_host:
                    symtab.vendored_dead_files.add(fnorm)
                break

    # 5. Scan YAML configs + Python config defaults (`_C.TEST.EVAL = False`) for disabled flags & val-backed test keys
    yaml_dis, yaml_val_keys = _scan_yaml_configs(all_files)
    py_cfg_false: set[str] = set()
    py_cfg_true: set[str] = set()
    for doc, _fnorm, _tree in parsed_py:
        low_name = Path(doc.path).name.lower()
        is_cfg_file = any(k in low_name for k in ("config", "default", "cfg", "option", "setting"))
        for node in get_cached_live_nodes(doc):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
                full_t = get_full_attr_name(node.targets[0])
                if "." in full_t:
                    parts = full_t.split(".")
                    suffix = ".".join(parts[1:]) if len(parts) >= 3 else full_t
                    if node.value.value is False and is_cfg_file:
                        py_cfg_false.add(suffix)
                    elif node.value.value is True:
                        py_cfg_true.add(suffix)
                        py_cfg_true.add(full_t)
    symtab.yaml_disabled_flags = (yaml_dis | (py_cfg_false - py_cfg_true)) - py_cfg_true
    symtab.yaml_val_backed_test_keys = yaml_val_keys
    return symtab
