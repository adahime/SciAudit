"""Cross-File Python Call-Graph & Dead-Symbol Reachability Pruner (sciaudit.core.reachability).

Pure Python Standard Library ONLY.

Scientific repositories frequently accumulate uncalled legacy helper functions,
abandoned experimental classes, and unused vendored snippets alongside active
experiment scripts. Unlike enterprise web services, however, scientific repos
rarely funnel every experiment through a single `main.py` — researchers invoke
standalone training scripts (`train_exp2.py`) and Jupyter notebooks directly.

Therefore, SciAudit's reachability pruner is strictly *conservative*:
  1. Single-file targets (including unit tests and deterministic regression
     benchmarks) and Jupyter notebooks (`.ipynb`) are NEVER pruned.
  2. Module-level executable code, `if __name__ == "__main__":` blocks,
     decorated callables/classes, `__all__`-exported symbols, and standard
     entry-point names (`main`, `run`, `train`, `evaluate`, `fit`, `predict`,
     `objective`) are always treated as live entry roots.
  3. Any symbol referenced in `.ipynb`, `.sh`, `.yaml`, `.yml`, `.json`,
     `.toml`, `.cfg`, `.ini`, `.md`, or `.txt` files is also treated as a live
     entry root (catching Hydra/YAML `_target_` classes, CLI runners, etc.).
  4. Multi-hop BFS traverses intra- and inter-file AST symbol references from
     all live roots. Top-level `def` / `class` definitions with ZERO reachable
     paths from any live root are classified as provably unreachable dead code
     and pruned from alert output while preserving full diagnostics in
     `AuditReport.observed_facts["reachability"]`.
"""

from __future__ import annotations

import ast
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..types import Alert, CodeDocument
from .symbol_table import RepoSymbolTable
from .symbol_table import norm_path as _sym_norm_path

_ENTRY_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "main",
        "run",
        "train",
        "evaluate",
        "eval",
        "test",
        "fit",
        "predict",
        "objective",
        "cli",
        "entrypoint",
        "pipeline",
        "experiment",
    }
)

_NON_PY_REF_EXTS: frozenset[str] = frozenset(
    {".ipynb", ".sh", ".bash", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".md", ".txt", ".r", ".rmd"}
)

_FRAMEWORK_METHOD_HOOKS: frozenset[str] = frozenset(
    {
        "forward",
        "training_step",
        "validation_step",
        "test_step",
        "predict_step",
        "configure_optimizers",
        "on_train_epoch_end",
        "on_validation_epoch_end",
        "on_test_epoch_end",
        "on_fit_start",
        "on_fit_end",
        "prepare_data",
        "setup",
        "teardown",
        "train_dataloader",
        "val_dataloader",
        "test_dataloader",
        "predict_dataloader",
        "fit",
        "predict",
        "predict_proba",
        "transform",
        "fit_transform",
        "inverse_transform",
        "score",
        "evaluate",
        "eval",
        "run",
        "train",
        "test",
        "step",
        "call",
        "build",
        "compute",
        "update",
        "reset",
        "loss",
        "sample",
        "generate",
        "encode",
        "decode",
        "process",
        "download",
        "collate_fn",
        "get_config",
    }
)

_LINE_NUM_RE = re.compile(r"\bline\s+(\d+)\b", re.IGNORECASE)
_FIRST_INT_RE = re.compile(r"(\d+)")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,80}\b")


@dataclass(slots=True)
class SymbolNode:
    """Top-level Python function or class definition in a repository."""

    sym_id: str  # "<norm_path>::<name>"
    file_path: str
    name: str
    kind: str  # "function" | "class"
    lineno: int
    end_lineno: int
    is_root: bool = False
    referenced_names: set[str] = field(default_factory=set)


@dataclass(slots=True)
class ReachabilityIndex:
    """Cross-file call-graph reachability index for a scanned repository."""

    enabled: bool = False
    python_files_indexed: int = 0
    total_symbols: int = 0
    reachable_symbols: int = 0
    dead_symbols: list[SymbolNode] = field(default_factory=list)
    dead_by_file: dict[str, list[SymbolNode]] = field(default_factory=dict)
    dead_files: set[str] = field(default_factory=set)

    def find_dead_symbol(self, file_path: str | None, location: str | None) -> SymbolNode | None:
        """Return the dead SymbolNode enclosing `(file_path, location)`, if any."""
        if not self.enabled or not file_path:
            return None
        norm = _norm_path(file_path)
        if norm in self.dead_files:
            return SymbolNode(
                sym_id=f"{norm}::<vendored_dead_file>",
                file_path=file_path,
                name="<vendored_dead_file>",
                kind="file",
                lineno=1,
                end_lineno=10**7,
            )
        if not location:
            return None
        cands = self.dead_by_file.get(norm)
        if not cands:
            return None
        # Never prune notebook cell locations
        if "cell " in location.lower():
            return None
        m = _LINE_NUM_RE.search(location) or _FIRST_INT_RE.search(location)
        if not m:
            return None
        ln = int(m.group(1))
        for sym in cands:
            if sym.lineno <= ln <= sym.end_lineno:
                return sym
        return None

    def to_summary(self, pruned_alerts: int = 0) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "python_files_indexed": self.python_files_indexed,
            "total_symbols": self.total_symbols,
            "reachable_symbols": self.reachable_symbols,
            "dead_symbols_count": len(self.dead_symbols),
            "dead_files_count": len(self.dead_files),
            "pruned_alerts": pruned_alerts,
            "dead_symbols_sample": [
                f"{Path(s.file_path).name}:{s.name} ({s.kind} L{s.lineno}-{s.end_lineno})"
                for s in self.dead_symbols[:15]
            ],
        }


def _norm_path(p: str | Path) -> str:
    return _sym_norm_path(p)


def _extract_dunder_all(tree: ast.Module) -> set[str]:
    """Extract string names exported in top-level `__all__ = [...]`."""
    exported: set[str] = set()
    for node in tree.body:
        val = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "__all__":
                    val = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            val = node.value
        if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
            for elt in val.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    exported.add(elt.value)
    return exported


def _collect_ast_ref_names(node: ast.AST, exclude_self: str | None = None) -> set[str]:
    """Collect identifier & attribute names referenced inside an AST node."""
    refs: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            if sub.id != exclude_self:
                refs.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            if sub.attr != exclude_self:
                refs.add(sub.attr)
        elif isinstance(sub, ast.alias):
            tail = sub.name.split(".")[-1]
            if tail != exclude_self:
                refs.add(tail)
    return refs


def _file_has_executable_top_level(tree: ast.Module) -> bool:
    """Return True if module has executable top-level control flow/calls (script vs pure library)."""
    _decl_types: tuple[type[ast.AST], ...] = (
        ast.Import,
        ast.ImportFrom,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Assign,
        ast.AnnAssign,
    ) + ((ast.TypeAlias,) if hasattr(ast, "TypeAlias") else ())
    for node in tree.body:
        if isinstance(node, _decl_types):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        return True
    return False


def build_reachability_index(
    target: Path,
    code_docs: Sequence[CodeDocument],
    all_files: Sequence[Path],
    symbol_table: RepoSymbolTable | None = None,
) -> ReachabilityIndex:
    """Build a conservative multi-hop cross-file call-graph reachability index."""
    py_docs = [
        d for d in code_docs
        if d.language == "python" and Path(d.path).suffix.lower() == ".py" and not d.cell_line_map
    ]
    n_ipynb = sum(1 for fp in all_files if fp.suffix.lower() == ".ipynb")
    # Single-file audits (including synthetic benchmark snippets) and notebook-dominated repos
    # where a handful of `.py` files serve purely as interactive notebook helpers never prune.
    if target.is_file() or len(py_docs) < 2 or (len(py_docs) < 5 and n_ipynb >= len(py_docs)):
        return ReachabilityIndex(enabled=False, python_files_indexed=len(py_docs))

    # 1. Harvest non-Python external reference tokens (.ipynb, .sh, .yaml, .json, .md, etc.)
    external_tokens: set[str] = set()
    for fp in all_files[:300]:
        if fp.suffix.lower() not in _NON_PY_REF_EXTS:
            continue
        try:
            if fp.stat().st_size > 2 * 1024 * 1024:
                continue
            txt = fp.read_bytes()[:120_000].decode("utf-8", errors="ignore")
            external_tokens.update(_IDENT_TOKEN_RE.findall(txt))
        except Exception:
            continue

    # 2. Parse all .py documents once and track inter-file module/package imports + references
    parsed_docs: list[tuple[CodeDocument, str, ast.Module, bool]] = []
    imported_modules_by_other: dict[str, set[str]] = {}
    all_py_attr_and_name_refs: dict[str, set[str]] = {}  # ref_name -> set of norm_paths referencing it

    for doc in py_docs:
        norm_p = doc.norm_path()
        tree = doc.parsed_ast()
        if tree is None:
            continue
        has_exec = _file_has_executable_top_level(tree)
        parsed_docs.append((doc, norm_p, tree, has_exec))
        for sub in ast.walk(tree):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    for part in alias.name.split("."):
                        imported_modules_by_other.setdefault(part, set()).add(norm_p)
            elif isinstance(sub, ast.ImportFrom):
                if sub.module:
                    for part in sub.module.split("."):
                        imported_modules_by_other.setdefault(part, set()).add(norm_p)
                for alias in sub.names:
                    if alias.name != "*":
                        imported_modules_by_other.setdefault(alias.name, set()).add(norm_p)
            elif isinstance(sub, ast.Name):
                all_py_attr_and_name_refs.setdefault(sub.id, set()).add(norm_p)
            elif isinstance(sub, ast.Attribute):
                all_py_attr_and_name_refs.setdefault(sub.attr, set()).add(norm_p)

    # 3. Collect top-level defs/classes (+ unreferenced class methods) and module-level root refs
    symbols: dict[str, SymbolNode] = {}
    name_to_sym_ids: dict[str, list[str]] = {}
    module_level_refs: set[str] = set()
    method_def_counts: dict[str, int] = {}

    for _, _, tree, _ in parsed_docs:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        method_def_counts[item.name] = method_def_counts.get(item.name, 0) + 1

    target_norm = _norm_path(target)

    for doc, norm_p, tree, has_exec in parsed_docs:
        exported = _extract_dunder_all(tree)
        p_obj = Path(doc.path)
        mod_stem = p_obj.stem
        parent_name = p_obj.parent.name if _norm_path(p_obj.parent) != target_norm else ""

        # Is this a pure library/utility module (no executable top-level code) whose parent
        # package is referenced in the repo/README, without selective `from <mod> import ...`
        # wiring into a Python runner (e.g. standalone dataset-prep helper libraries)?
        mod_ref_others = {x for x in imported_modules_by_other.get(mod_stem, set()) if x != norm_p}
        pkg_ref_others = (
            {x for x in imported_modules_by_other.get(parent_name, set()) if x != norm_p}
            if parent_name and parent_name not in ("src", "lib", "code", "scripts", "utils", "py_files")
            else set()
        )
        is_referenced_pure_library = (not has_exec) and (not mod_ref_others) and (
            bool(pkg_ref_others)
            or (bool(parent_name) and parent_name not in ("src", "lib", "code", "scripts", "utils", "py_files") and parent_name in external_tokens)
        )

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                name = node.name
                sym_id = f"{norm_p}::{name}"
                # Decide if this symbol is inherently a live entry root
                is_root = (
                    name.startswith("__")
                    or name in exported
                    or name.lower() in _ENTRY_FUNC_NAMES
                    or bool(node.decorator_list)
                    or (name in external_tokens)
                    or (is_referenced_pure_library and not name.startswith("_"))
                )
                refs = _collect_ast_ref_names(node, exclude_self=name)
                sn = SymbolNode(
                    sym_id=sym_id,
                    file_path=doc.path,
                    name=name,
                    kind=kind,
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    is_root=is_root,
                    referenced_names=refs,
                )
                symbols[sym_id] = sn
                name_to_sym_ids.setdefault(name, []).append(sym_id)

                # Also track provably unreferenced non-hook class methods (e.g. legacy `base.run_CVs()`
                # defined once and NEVER referenced anywhere in code or external files).
                if isinstance(node, ast.ClassDef) and not is_referenced_pure_library:
                    for item in node.body:
                        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            continue
                        mname = item.name
                        if (
                            mname.startswith("__")
                            or bool(item.decorator_list)
                            or mname.lower() in _FRAMEWORK_METHOD_HOOKS
                            or mname.lower() in _ENTRY_FUNC_NAMES
                            or mname.startswith(("get_", "set_", "on_", "test_"))
                            or mname in external_tokens
                        ):
                            continue
                        # If this method name is referenced ANYWHERE as an Attribute or Name in any .py file,
                        # treat it conservatively as potentially live (do not risk dynamic dispatch FP).
                        if mname in all_py_attr_and_name_refs:
                            continue
                        msym_id = f"{norm_p}::{name}.{mname}"
                        msn = SymbolNode(
                            sym_id=msym_id,
                            file_path=doc.path,
                            name=f"{name}.{mname}",
                            kind="method",
                            lineno=item.lineno,
                            end_lineno=item.end_lineno or item.lineno,
                            is_root=False,
                            referenced_names=set(),
                        )
                        symbols[msym_id] = msn
            else:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    if Path(doc.path).name == "__init__.py":
                        module_level_refs.update(_collect_ast_ref_names(node))
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            if alias.name != "*":
                                module_level_refs.add(alias.name)
                else:
                    module_level_refs.update(_collect_ast_ref_names(node))

    if not symbols:
        return ReachabilityIndex(enabled=True, python_files_indexed=len(py_docs))

    # 3. Seed BFS queue from all root symbols + all symbols referenced at module top-level
    reachable: set[str] = set()
    queue: deque[str] = deque()

    for sym_id, sn in symbols.items():
        if sn.is_root or sn.name in module_level_refs:
            reachable.add(sym_id)
            queue.append(sym_id)

    # 4. Multi-hop BFS along cross-file symbol reference edges
    while queue:
        cur_id = queue.popleft()
        cur = symbols[cur_id]
        for ref_name in cur.referenced_names:
            for target_id in name_to_sym_ids.get(ref_name, ()):
                if target_id not in reachable:
                    reachable.add(target_id)
                    queue.append(target_id)

    # Pure library packages with ZERO in-repo entry-point roots (reachable == 0) cannot
    # have 100% of their codebase pruned as dead code; conservatively disable pruning.
    if not reachable:
        return ReachabilityIndex(
            enabled=False,
            python_files_indexed=len(py_docs),
            total_symbols=len(symbols),
            reachable_symbols=0,
        )

    # 5. Collect provably unreachable top-level dead symbols
    dead_symbols: list[SymbolNode] = []
    dead_by_file: dict[str, list[SymbolNode]] = {}
    for sym_id, sn in symbols.items():
        if sym_id not in reachable:
            dead_symbols.append(sn)
            dead_by_file.setdefault(_norm_path(sn.file_path), []).append(sn)

    dead_files: set[str] = set()
    if symbol_table is not None and symbol_table.vendored_dead_files:
        dead_files = set(symbol_table.vendored_dead_files)

    dead_symbols.sort(key=lambda s: (s.file_path, s.lineno))
    return ReachabilityIndex(
        enabled=True,
        python_files_indexed=len(py_docs),
        total_symbols=len(symbols),
        reachable_symbols=len(reachable),
        dead_symbols=dead_symbols,
        dead_by_file=dead_by_file,
        dead_files=dead_files,
    )


def prune_dead_alerts(
    alerts: Sequence[Alert],
    index: ReachabilityIndex,
) -> tuple[list[Alert], list[Alert]]:
    """Split `alerts` into `(live_alerts, pruned_dead_alerts)` using `index`."""
    if not index.enabled or (not index.dead_symbols and not index.dead_files):
        return list(alerts), []
    live: list[Alert] = []
    pruned: list[Alert] = []
    for alert in alerts:
        # Never prune hard tabular mathematical invariants (STAT-006 / CORE-STAT-006)
        if alert.rule_id.upper() in ("STAT-006", "CORE-STAT-006"):
            live.append(alert)
            continue
        dead_sym = index.find_dead_symbol(alert.file, alert.location)
        if dead_sym is not None:
            pruned.append(alert)
        else:
            live.append(alert)
    return live, pruned
