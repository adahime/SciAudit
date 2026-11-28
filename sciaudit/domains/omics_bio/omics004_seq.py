"""Modular domain submodule `omics_bio.omics004_seq` (SciAudit v1.0)."""

from __future__ import annotations
import ast
from dataclasses import dataclass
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
    count_delims_outside_quotes as _count_delims_outside_quotes,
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
    stem_key as _ast_stem_key,
    strip_r_comment as _strip_r_comment,
    walk_live_nodes as _walk_live_nodes,
)

from .common import (
    Alert,
    Any,
    CodeDocument,
    DOMAIN_NAME,
    MODULE_NAME,
    Path,
    Sequence,
    TableData,
    _FOLD_COL_RE,
    _NA_TOKENS,
    _SEQ_CLUSTER_KEYS,
    _SEQ_GROUP_KEYS,
    _SPLIT_COL_RE,
    _classify_split_label,
    _collect_names,
    _collect_names_and_attrs,
    _collect_names_attrs_strings,
    _direct_calls_in_stmt,
    _extract_assign_targets,
    _get_call_name,
    _get_full_attr_name,
    _is_constant_false,
    _is_constant_true,
    _norm_header,
    _pair_train_test_fasta_files,
    _pair_train_test_tables,
    _parse_fasta_sequences,
    _parse_r_statements,
    _walk_live_nodes,
    ast,
    canonicalize_bio_sequence,
    re,
)
from .omics001_splits import (
    _PY_CV_EVAL_FUNCS,
    _PY_RANDOM_SPLITTERS,
    _R_RANDOM_SPLIT_CALL_RE,
    _R_SAMPLE_CELL_SPLIT_RE,
    _R_SUPERVISED_ML_HINT_RE,
)
from .omics002_batch import (
    _PY_ALL_SPLIT_FUNCS,
    _TEST_VAR_RE,
    _TRAIN_VAR_RE,
    _VAL_VAR_RE,
)


# =============================================================================
# 7. OMICS-004: Biological Sequence Homology Split Leakage + Omics Test-Gated Eval
# =============================================================================

def audit_sequence_split_tables(
    train_table: TableData,
    test_table: TableData,
    *,
    seq_keys: Sequence[str] | None = None,
) -> list[Alert]:
    """Audit paired (train_table, test_table) for OMICS-004 exact/canonical biological sequence duplicates."""
    keys_set = {_norm_header(k) for k in (seq_keys or _SEQ_GROUP_KEYS)} | _SEQ_CLUSTER_KEYS
    alerts: list[Alert] = []

    tr_norm_map = {_norm_header(h): idx for idx, h in enumerate(train_table.headers)}
    te_norm_map = {_norm_header(h): idx for idx, h in enumerate(test_table.headers)}
    matched_keys = [k for k in sorted(keys_set) if k in tr_norm_map and k in te_norm_map]

    for key in matched_keys:
        tr_idx = tr_norm_map[key]
        te_idx = te_norm_map[key]
        is_cluster_col = key in _SEQ_CLUSTER_KEYS

        tr_ents: dict[str, str] = {}
        te_ents: dict[str, str] = {}

        for row in train_table.rows:
            if tr_idx < len(row):
                val = row[tr_idx]
                canon = (
                    (str(val).strip().lower() if (val is not None and str(val).strip().lower() not in _NA_TOKENS) else None)
                    if is_cluster_col
                    else canonicalize_bio_sequence(val)
                )
                if canon is not None and canon not in tr_ents:
                    tr_ents[canon] = str(val).strip()[:40]

        te_total = 0
        te_overlap_rows = 0
        for row in test_table.rows:
            if te_idx < len(row):
                val = row[te_idx]
                canon = (
                    (str(val).strip().lower() if (val is not None and str(val).strip().lower() not in _NA_TOKENS) else None)
                    if is_cluster_col
                    else canonicalize_bio_sequence(val)
                )
                if canon is not None:
                    te_total += 1
                    if canon not in te_ents:
                        te_ents[canon] = str(val).strip()[:40]
                    if canon in tr_ents:
                        te_overlap_rows += 1

        overlap = sorted(set(tr_ents.keys()) & set(te_ents.keys()))
        if overlap:
            examples = [tr_ents[k] for k in overlap[:5]]
            frac = te_overlap_rows / max(te_total, 1)
            kind_label = "sequence-cluster / UniProt" if is_cluster_col else "biological sequence"
            alerts.append(
                Alert(
                    rule_id="OMICS-004",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title=f"Cross-split {kind_label} leakage on `{key}`",
                    message=(
                        f"{len(overlap)} canonical `{key}` entries ({te_overlap_rows}/{te_total} test rows, "
                        f"{frac * 100:.1f}%) appear in both `{train_table.name}` and `{test_table.name}` "
                        f"(e.g., {', '.join(examples[:3])})."
                    ),
                    file=test_table.source_file or train_table.source_file,
                    location=f"{train_table.name} vs {test_table.name} [{key}]",
                    evidence={
                        "leakage_type": "sequence_cluster_overlap" if is_cluster_col else "sequence_duplicate_overlap",
                        "group_key": key,
                        "n_overlap_sequences": len(overlap),
                        "n_overlap_test_rows": te_overlap_rows,
                        "n_test_rows": te_total,
                        "overlap_fraction": round(frac, 4),
                        "examples": examples,
                    },
                )
            )
    return alerts


def check_omics004_tabular(
    tables: Sequence[TableData],
    *,
    all_files: Sequence[Path] | None = None,
) -> list[Alert]:
    """Run OMICS-004 biological sequence duplicate audit across paired tables, split/fold tables, and FASTA files."""
    alerts: list[Alert] = []
    seq_key_set = {_norm_header(k) for k in _SEQ_GROUP_KEYS} | _SEQ_CLUSTER_KEYS

    for tr_tbl, te_tbl in _pair_train_test_tables(tables):
        alerts.extend(audit_sequence_split_tables(tr_tbl, te_tbl))

    for tbl in tables:
        if not tbl.headers or len(tbl.rows) < 4:
            continue
        norm_hdrs = [_norm_header(h) for h in tbl.headers]

        split_col_idx = next((i for i, nh in enumerate(norm_hdrs) if _SPLIT_COL_RE.match(nh)), None)
        if split_col_idx is not None:
            tr_rows = [r for r in tbl.rows if split_col_idx < len(r) and _classify_split_label(r[split_col_idx]) == "train"]
            te_rows = [r for r in tbl.rows if split_col_idx < len(r) and _classify_split_label(r[split_col_idx]) == "test"]
            val_rows = [r for r in tbl.rows if split_col_idx < len(r) and _classify_split_label(r[split_col_idx]) == "val"]
            if tr_rows and te_rows:
                alerts.extend(
                    audit_sequence_split_tables(
                        TableData(f"{tbl.name}[split=train]", tbl.headers, tr_rows, source_file=tbl.source_file),
                        TableData(f"{tbl.name}[split=test]", tbl.headers, te_rows, source_file=tbl.source_file),
                    )
                )
            elif tr_rows and val_rows:
                alerts.extend(
                    audit_sequence_split_tables(
                        TableData(f"{tbl.name}[split=train]", tbl.headers, tr_rows, source_file=tbl.source_file),
                        TableData(f"{tbl.name}[split=val]", tbl.headers, val_rows, source_file=tbl.source_file),
                    )
                )
            continue

        fold_col_idx = next((i for i, nh in enumerate(norm_hdrs) if _FOLD_COL_RE.match(nh)), None)
        if fold_col_idx is not None:
            fold_vals = {
                str(r[fold_col_idx]).strip()
                for r in tbl.rows
                if fold_col_idx < len(r) and r[fold_col_idx] is not None
                and str(r[fold_col_idx]).strip().lower() not in _NA_TOKENS
            }
            if len(fold_vals) >= 2:
                for col_idx, nh in enumerate(norm_hdrs):
                    if nh not in seq_key_set:
                        continue
                    is_cluster = nh in _SEQ_CLUSTER_KEYS
                    ent_folds: dict[str, set[str]] = {}
                    ent_disp: dict[str, str] = {}
                    for row in tbl.rows:
                        if col_idx >= len(row) or fold_col_idx >= len(row):
                            continue
                        fv = str(row[fold_col_idx]).strip() if row[fold_col_idx] is not None else ""
                        if not fv or fv.lower() in _NA_TOKENS:
                            continue
                        val = row[col_idx]
                        canon = (
                            (str(val).strip().lower() if (val is not None and str(val).strip().lower() not in _NA_TOKENS) else None)
                            if is_cluster
                            else canonicalize_bio_sequence(val)
                        )
                        if canon is None:
                            continue
                        ent_folds.setdefault(canon, set()).add(fv)
                        if canon not in ent_disp:
                            ent_disp[canon] = str(val).strip()[:40]
                    leaked = sorted(k for k, fs in ent_folds.items() if len(fs) >= 2)
                    if leaked:
                        examples = [ent_disp[k] for k in leaked[:5]]
                        alerts.append(
                            Alert(
                                rule_id="OMICS-004",
                                domain=DOMAIN_NAME,
                                module=MODULE_NAME,
                                severity="CRITICAL",
                                priority="P0",
                                title=f"Cross-fold biological sequence leakage on `{nh}`",
                                message=(
                                    f"{len(leaked)} canonical `{nh}` sequences/clusters span multiple CV folds "
                                    f"in `{tbl.name}` (e.g., {', '.join(examples[:3])})."
                                ),
                                file=tbl.source_file,
                                location=f"{tbl.name} [{nh} x {tbl.headers[fold_col_idx]}]",
                                evidence={
                                    "leakage_type": "cross_fold_sequence_overlap",
                                    "group_key": nh,
                                    "n_leaked_sequences": len(leaked),
                                    "examples": examples,
                                },
                            )
                        )

    # FASTA train/test split files
    if all_files:
        for tr_fa, te_fa in _pair_train_test_fasta_files(all_files):
            tr_seqs = _parse_fasta_sequences(tr_fa)
            te_seqs = _parse_fasta_sequences(te_fa)
            if not tr_seqs or not te_seqs:
                continue
            overlap = sorted(set(tr_seqs.keys()) & set(te_seqs.keys()))
            if overlap:
                examples = [f"{tr_seqs[k]}=={te_seqs[k]}" for k in overlap[:5]]
                frac = len(overlap) / max(len(te_seqs), 1)
                alerts.append(
                    Alert(
                        rule_id="OMICS-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Exact duplicate biological sequences across train and test FASTA splits",
                        message=(
                            f"{len(overlap)}/{len(te_seqs)} ({frac * 100:.1f}%) canonical sequences in "
                            f"`{te_fa.name}` also appear in `{tr_fa.name}` (e.g., {', '.join(examples[:3])})."
                        ),
                        file=str(te_fa),
                        location=f"{tr_fa.name} vs {te_fa.name}",
                        evidence={
                            "leakage_type": "fasta_sequence_duplicate_overlap",
                            "n_overlap_sequences": len(overlap),
                            "n_test_sequences": len(te_seqs),
                            "overlap_fraction": round(frac, 4),
                            "examples": examples,
                        },
                    )
                )

    return alerts


# --- OMICS-004 Code Checkers: Sequence Homology Split + Omics Test-Gated Eval ---

_BIO_SEQ_PY_IMPORTS: frozenset[str] = frozenset(
    {"bio", "biotite", "esm", "fair_esm", "tape", "ankh", "progen", "biopython"}
)
_BIO_SEQ_HIGH_TOKENS: frozenset[str] = frozenset(
    {
        "seqio",
        "fasta",
        "aa_seq",
        "protein_seq",
        "peptide",
        "peptides",
        "peptide_seq",
        "cdr3",
        "cdr3_aa",
        "cdr3_nt",
        "epitope",
        "epitopes",
        "dna_seq",
        "rna_seq",
        "nt_seq",
        "nucleotide_seq",
        "prottrans",
        "prot_bert",
        "prot_t5",
        "esm2",
        "esm1b",
        "esmfold",
        "uniprot",
        "uniprot_id",
        "uniref",
        "pfam",
        "amino_acid",
        "amino_acids",
        "biostrings",
        "antibody_seq",
        "sgrna",
        "grna",
    }
)
_HOMOLOGY_CLEAN_RE = re.compile(
    r"(?:cd[-_]?hit|mmseqs2?|blastp?|blastn|tblastn|diamond|vsearch|usearch|uclust|linclust|"
    r"foldseek|hhblits|hhsearch|jackhmmer|hmmer|graph[_]?part|hobohm|uniref(?:30|50|90)|"
    r"cdhit_?cluster|mmseqs_?cluster|seq_?cluster|homology_?split|identity_?split|cluster_?split|"
    r"scaffold_?split|cath_?superfamily|scop_?fold|pfam_?family|\.clstr\b|"
    r"GroupKFold|StratifiedGroupKFold|GroupShuffleSplit|LeaveOneGroupOut|LeavePGroupsOut|PredefinedSplit|"
    r"groupKFold|group_vfold_cv|group_initial_split)",
    re.IGNORECASE,
)
_UNIQUE_CLUSTER_VAR_RE = re.compile(
    r"(?:unique_?(?:clusters?|families|homologs?|groups?|scaffolds?|pfam|cath|scop)|"
    r"(?:^|_)(?:clusters|cluster_ids|cdhit_clusters|mmseqs_clusters|families|group_ids)$)",
    re.IGNORECASE,
)
_BEST_METRIC_VAR_RE = re.compile(
    r"(?:^|_)(?:best_?(?:score|auc|auroc|auprc|acc|accuracy|loss|f1|mae|rmse|mse|r2|pcc|spearman|"
    r"metric|model|params|weights|state|ckpt|checkpoint|epoch|val|test|perf)|opt_?params|"
    r"min_?loss|max_?auc|max_?acc|max_?f1|min_?mae|min_?rmse|max_?r2|max_?pcc)(?:$|_)",
    re.IGNORECASE,
)
_VAL_ALIAS_TGT_RE = re.compile(
    r"^(?:x_?val|y_?val|x_?valid|y_?valid|adata_?val|val_?(?:x|y|df|data|dataset|ds|set|adata|seqs?|"
    r"files?|paths?|split|loader|dl|dataloader|idx|indices)|valid_?(?:x|y|df|data|dataset|set|adata|loader|dl)|"
    r"dev_?(?:x|y|df|data|set|loader))$",
    re.IGNORECASE,
)
_TEST_ALIAS_SRC_RE = re.compile(
    r"^(?:x_?test|y_?test|x_?te|y_?te|adata_?test|test_?(?:x|y|df|data|dataset|ds|set|adata|seqs?|"
    r"files?|paths?|split|loader|dl|dataloader|idx|indices)|holdout_?(?:x|y|df|data|dataset|set|adata|loader))$",
    re.IGNORECASE,
)
_SAVE_FUNCS: frozenset[str] = frozenset(
    {"save", "save_weights", "save_model", "dump", "deepcopy", "state_dict", "save_checkpoint"}
)


def _has_bio_sequence_python_context(live_nodes: Sequence[ast.AST]) -> tuple[bool, list[str]]:
    hits: set[str] = set()
    for node in live_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].lower()
                if top in _BIO_SEQ_PY_IMPORTS:
                    hits.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0].lower()
            if top in _BIO_SEQ_PY_IMPORTS:
                hits.add(f"import:{top}")
        elif isinstance(node, ast.Name):
            low = node.id.lower()
            if low in _BIO_SEQ_HIGH_TOKENS:
                hits.add(f"ident:{low}")
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if low in _BIO_SEQ_HIGH_TOKENS:
                hits.add(f"attr:{low}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 180:
            vlow = node.value.lower()
            if re.search(r"\.(?:fasta|fa|faa|fna|fastq)\b", vlow):
                hits.add("ext:fasta")
            for tok in re.split(r"[^a-z0-9_]+", vlow):
                if tok in _BIO_SEQ_HIGH_TOKENS:
                    hits.add(f"str:{tok}")
    return bool(hits), sorted(hits)[:8]


def check_omics004_python(doc: CodeDocument) -> list[Alert]:
    """OMICS-004 Python AST: random split on biological sequences without homology clustering + test-gated eval."""
    if doc.language != "python":
        return []
    tree = doc.parsed_ast()
    if tree is None:
        return []

    live_nodes = _walk_live_nodes(tree)
    alerts: list[Alert] = []
    seen_keys: set[tuple[str, int]] = set()

    def _emit(severity: str, priority: str, title: str, message: str, lineno: int, evidence: dict[str, Any]) -> None:
        key = (title, lineno)
        if key in seen_keys:
            return
        seen_keys.add(key)
        alerts.append(
            Alert(
                rule_id="OMICS-004",
                domain=DOMAIN_NAME,
                module=MODULE_NAME,
                severity=severity,  # type: ignore[arg-type]
                priority=priority,  # type: ignore[arg-type]
                title=title,
                message=message,
                file=doc.path,
                location=doc.format_location(lineno),
                evidence=evidence,
            )
        )

    # --- Part A: Biological Sequence Homology / Identity Split Leakage ---
    has_seq_ctx, seq_ev = _has_bio_sequence_python_context(live_nodes)
    if has_seq_ctx:
        # Check live tokens/strings for homology clustering or group-aware splitting
        has_clean_homology = False
        unique_cluster_vars: set[str] = set()
        for node in live_nodes:
            if isinstance(node, ast.Assign):
                tgts = _extract_assign_targets(list(node.targets))
                if isinstance(node.value, ast.Call) and _get_call_name(node.value) in ("unique", "set", "drop_duplicates"):
                    all_t = {t.lower() for t in _collect_names_attrs_strings(node.value)}
                    if any(any(k in t for k in ("cluster", "cdhit", "mmseqs", "homolog", "family", "pfam", "cath", "scop", "group")) for t in all_t):
                        unique_cluster_vars.update(tgts)
                for t in tgts:
                    if _UNIQUE_CLUSTER_VAR_RE.search(t):
                        unique_cluster_vars.add(t)
            if isinstance(node, (ast.Name, ast.Attribute)):
                ident = node.id if isinstance(node, ast.Name) else node.attr
                if _HOMOLOGY_CLEAN_RE.search(ident):
                    has_clean_homology = True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 220:
                if _HOMOLOGY_CLEAN_RE.search(node.value):
                    has_clean_homology = True
            elif isinstance(node, ast.Call):
                cname = _get_call_name(node)
                if cname in _PY_CV_EVAL_FUNCS or cname == "split":
                    if any(kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None) for kw in node.keywords):
                        has_clean_homology = True
                    if cname == "split" and len(node.args) >= 3 and not (isinstance(node.args[2], ast.Constant) and node.args[2].value is None):
                        has_clean_homology = True
                if cname == "train_test_split" and node.args:
                    a0_names = _collect_names(node.args[0])
                    if (a0_names & unique_cluster_vars) or any(_UNIQUE_CLUSTER_VAR_RE.search(n) for n in a0_names):
                        has_clean_homology = True

        if not has_clean_homology:
            seq_split_emitted = 0
            for node in live_nodes:
                if not isinstance(node, ast.Call):
                    continue
                cname = _get_call_name(node)
                lineno = getattr(node, "lineno", 1)
                flagged: str | None = None
                if cname in _PY_RANDOM_SPLITTERS:
                    recv = _get_full_attr_name(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
                    if not any(k in recv for k in ("cluster", "homolog", "group", "cdhit", "mmseqs")):
                        flagged = cname
                elif cname in _PY_CV_EVAL_FUNCS:
                    has_groups = any(kw.arg == "groups" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None) for kw in node.keywords)
                    cv_kw = next((kw.value for kw in node.keywords if kw.arg == "cv"), None)
                    if not has_groups and (cv_kw is None or (isinstance(cv_kw, ast.Constant) and isinstance(cv_kw.value, int))):
                        flagged = f"{cname}(cv={ast.unparse(cv_kw) if cv_kw is not None and hasattr(ast, 'unparse') else 'default'})"
                if flagged:
                    _emit(
                        "HIGH",
                        "P1",
                        "Random split on biological sequence dataset without homology/identity clustering",
                        f"Random splitter `{flagged}` at {doc.format_location(lineno)} splits biological sequences "
                        f"({', '.join(seq_ev[:4])}) without sequence-identity clustering (CD-HIT, MMseqs2, BLAST, "
                        "DIAMOND, GraphPart, or GroupKFold on homology clusters).",
                        lineno,
                        {
                            "leakage_type": "sequence_homology_random_split",
                            "splitter": flagged,
                            "domain_context": seq_ev,
                        },
                    )
                    seq_split_emitted += 1
                    if seq_split_emitted >= 2:
                        break

    # --- Part B: Omics Deep-Learning Test-Set Early Stopping / `val=test` Checkpoint Gating ---
    def _scan_test_eval(
        stmts: list[ast.stmt],
        *,
        test_tainted: dict[str, str],
        val_tainted: set[str],
        train_tainted: set[str],
        in_loop: bool = False,
    ) -> None:
        def _expr_test(expr: ast.AST) -> list[str]:
            hits: list[str] = []
            for n in _collect_names(expr):
                if n in test_tainted:
                    hits.append(n)
                elif _TEST_VAR_RE.search(n) and n not in train_tainted and n not in val_tainted:
                    hits.append(n)
            return sorted(set(hits))

        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_constant_false(stmt.test):
                    _scan_test_eval(stmt.orelse, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
                    continue
                if _is_constant_true(stmt.test):
                    _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
                    continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_te = dict(test_tainted)
                fn_va = set(val_tainted)
                fn_tr = set(train_tainted)
                for a in stmt.args.args:
                    if _TEST_VAR_RE.search(a.arg):
                        fn_te[a.arg] = f"arg:{a.arg}"
                    elif _VAL_VAR_RE.search(a.arg):
                        fn_va.add(a.arg)
                    elif _TRAIN_VAR_RE.search(a.arg):
                        fn_tr.add(a.arg)
                if any(a.arg == "trial" for a in stmt.args.args) or "objective" in stmt.name.lower():
                    fn_test_hits = sorted(n for n in _collect_names(stmt) if _TEST_VAR_RE.search(n))
                    if fn_test_hits:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test set evaluated inside hyperparameter optimization objective",
                            f"HPO objective `{stmt.name}()` references test variable(s) {', '.join(fn_test_hits)}.",
                            stmt.lineno,
                            {"leakage_type": "hpo_test_leak", "function": stmt.name, "test_vars": fn_test_hits},
                        )
                _scan_test_eval(stmt.body, test_tainted=fn_te, val_tainted=fn_va, train_tainted=fn_tr, in_loop=False)
                continue

            if isinstance(stmt, ast.ClassDef):
                _scan_test_eval(stmt.body, test_tainted=dict(test_tainted), val_tainted=set(val_tainted), train_tainted=set(train_tainted), in_loop=False)
                continue

            lineno = getattr(stmt, "lineno", 1)

            raw_targets: list[ast.expr] = []
            assign_targets: list[str] = []
            assign_value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                raw_targets = list(stmt.targets)
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                raw_targets = [stmt.target]
                assign_targets = _extract_assign_targets(raw_targets)
                assign_value = stmt.value

            if assign_value is not None:
                # Direct `val = test` aliasing
                if len(raw_targets) == 1 and isinstance(raw_targets[0], ast.Name):
                    tname = raw_targets[0].id
                    src_names = _collect_names(assign_value)
                    if _VAL_ALIAS_TGT_RE.match(tname):
                        direct_te = [n for n in src_names if n in test_tainted or _TEST_ALIAS_SRC_RE.match(n)]
                        if direct_te and not any(_TRAIN_VAR_RE.search(n) for n in src_names):
                            test_tainted[tname] = f"alias:{direct_te[0]}"
                            val_tainted.discard(tname)
                            _emit(
                                "CRITICAL",
                                "P0",
                                "Validation split aliased directly to held-out test split",
                                f"Validation variable `{tname}` is assigned directly from test variable `{direct_te[0]}` "
                                f"at {doc.format_location(lineno)}, collapsing validation and test evaluation.",
                                lineno,
                                {"leakage_type": "val_equals_test_alias", "target": tname, "source": direct_te[0]},
                            )
                elif len(raw_targets) == 1 and isinstance(raw_targets[0], (ast.Tuple, ast.List)) and isinstance(assign_value, (ast.Tuple, ast.List)):
                    for t_elt, v_elt in zip(raw_targets[0].elts, assign_value.elts):
                        if isinstance(t_elt, ast.Name) and _VAL_ALIAS_TGT_RE.match(t_elt.id):
                            direct_te = [n for n in _collect_names(v_elt) if n in test_tainted or _TEST_ALIAS_SRC_RE.match(n)]
                            if direct_te:
                                test_tainted[t_elt.id] = f"alias:{direct_te[0]}"
                                val_tainted.discard(t_elt.id)
                                _emit(
                                    "CRITICAL",
                                    "P0",
                                    "Validation split aliased directly to held-out test split",
                                    f"Validation variable `{t_elt.id}` is unpacked directly from `{direct_te[0]}` at {doc.format_location(lineno)}.",
                                    lineno,
                                    {"leakage_type": "val_equals_test_alias", "target": t_elt.id, "source": direct_te[0]},
                                )

                # Propagate test/val/train taint
                is_split_c = isinstance(assign_value, ast.Call) and _get_call_name(assign_value) in _PY_ALL_SPLIT_FUNCS
                if not is_split_c:
                    rhs_te = _expr_test(assign_value)
                    rhs_names = _collect_names(assign_value)
                    rhs_tr = any(n in train_tainted or _TRAIN_VAR_RE.search(n) for n in rhs_names)
                    rhs_va = any(n in val_tainted or _VAL_VAR_RE.search(n) for n in rhs_names)
                    if rhs_te and not rhs_tr and not rhs_va:
                        for t in assign_targets:
                            if not _TRAIN_VAR_RE.search(t):
                                test_tainted[t] = f"derived:{rhs_te[0]}"
                                val_tainted.discard(t)
                    elif rhs_va and not rhs_te:
                        for t in assign_targets:
                            test_tainted.pop(t, None)
                            val_tainted.add(t)
                    elif rhs_tr and not rhs_te:
                        for t in assign_targets:
                            test_tainted.pop(t, None)
                            train_tainted.add(t)

            # Inspect direct calls
            for call in _direct_calls_in_stmt(stmt):
                cname = _get_call_name(call)
                cline = getattr(call, "lineno", lineno)
                # (a) eval_set / validation_data / valid_sets / val_loader
                for kw in call.keywords:
                    if kw.arg in ("eval_set", "validation_data", "valid_sets", "eval_data", "val_dataloaders", "val_loader", "valid_loader", "eval_dataset"):
                        te_hits = _expr_test(kw.value)
                        if te_hits:
                            _emit(
                                "CRITICAL",
                                "P0",
                                "Test set passed into omics early stopping / validation monitoring",
                                f"Keyword `{kw.arg}` in `{cname}()` receives test-tainted variable(s) "
                                f"{', '.join(te_hits)} at {doc.format_location(cline)}.",
                                cline,
                                {"leakage_type": "eval_set_test_leak", "func": cname, "keyword": kw.arg, "test_vars": te_hits},
                            )
                # (b) early_stopping(test_loss, model) / scheduler.step(test_loss)
                if "early_stop" in cname.lower() or (cname == "step" and isinstance(call.func, ast.Attribute) and "sched" in _get_full_attr_name(call.func.value).lower()):
                    es_te: list[str] = []
                    for a in call.args:
                        es_te.extend(_expr_test(a))
                    for kw in call.keywords:
                        es_te.extend(_expr_test(kw.value))
                    es_te = sorted(set(es_te))
                    if es_te:
                        _emit(
                            "CRITICAL",
                            "P0",
                            "Test-set metric drives early stopping / LR scheduling",
                            f"`{cname}()` at {doc.format_location(cline)} is driven by test-tainted metric(s) {', '.join(es_te)}.",
                            cline,
                            {"leakage_type": "test_early_stopping_or_lr", "func": cname, "test_vars": es_te},
                        )

            # Compound statements
            if isinstance(stmt, ast.For):
                iter_te = _expr_test(stmt.iter)
                iter_names = _collect_names(stmt.iter)
                for_tgts = _extract_assign_targets([stmt.target])
                if iter_te:
                    for t in for_tgts:
                        test_tainted[t] = f"iter:{iter_te[0]}"
                        val_tainted.discard(t)
                elif any(n in val_tainted or _VAL_VAR_RE.search(n) for n in iter_names):
                    for t in for_tgts:
                        val_tainted.add(t)
                        test_tainted.pop(t, None)
                _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=True)
            elif isinstance(stmt, ast.While):
                _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=True)
            elif isinstance(stmt, ast.If):
                # Inside training loop: test metric gating torch.save / best_test_* / patience!
                # Clean guard: strictly checks `stmt.test` (condition) ONLY — logging test_auc inside val-gated `if` is CLEAN!
                if in_loop:
                    cond_te = _expr_test(stmt.test)
                    if cond_te:
                        cond_names = _collect_names(stmt.test)
                        body_mod = ast.Module(body=stmt.body, type_ignores=[])
                        body_names = _collect_names_and_attrs(body_mod)
                        cond_has_best = any(_BEST_METRIC_VAR_RE.search(n) for n in cond_names)
                        cond_has_cmp = any(
                            isinstance(n, ast.Compare) and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in n.ops)
                            for n in ast.walk(stmt.test)
                        )
                        body_gates = any(
                            n in _SAVE_FUNCS or _BEST_METRIC_VAR_RE.search(n) or "patience" in n.lower()
                            for n in body_names
                        ) or any(isinstance(n, ast.Break) for n in ast.walk(body_mod))
                        if cond_has_best or (cond_has_cmp and body_gates):
                            _emit(
                                "CRITICAL",
                                "P0",
                                "Test-set metric gates omics model checkpointing / early stopping",
                                f"Conditional at {doc.format_location(lineno)} uses test-tainted metric(s) "
                                f"{', '.join(cond_te)} to gate model saving, best-epoch tracking, or early stopping.",
                                lineno,
                                {"leakage_type": "test_gated_checkpoint", "test_vars": cond_te},
                            )
                _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
                _scan_test_eval(stmt.orelse, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
            elif isinstance(stmt, ast.With):
                _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
            elif isinstance(stmt, ast.Try):
                _scan_test_eval(stmt.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)
                for h in stmt.handlers:
                    _scan_test_eval(h.body, test_tainted=test_tainted, val_tainted=val_tainted, train_tainted=train_tainted, in_loop=in_loop)

    _scan_test_eval(tree.body, test_tainted={}, val_tainted=set(), train_tainted=set(), in_loop=False)
    return alerts


# --- OMICS-004 R Checker ---

_R_BIO_SEQ_CTX_RE = re.compile(
    r"\b(?:Biostrings|seqinr|ape|DECIPHER|ShortRead|immunarch|airr|"
    r"readAAStringSet|readDNAStringSet|readRNAStringSet|read\.fasta|"
    r"aa_?seq|protein_?seq|peptide_?seq|peptides?|cdr3|epitope|dna_?seq|rna_?seq|uniprot)\b|"
    r"\.(?:fasta|fa|faa|fna|fastq)\b",
    re.IGNORECASE,
)
_R_TEST_WATCHLIST_RE = re.compile(
    r"\b(?:watchlist|valids)\s*=\s*list\s*\([^)]*(?:test|dtest|holdout)[^)]*\)|"
    r"\bvalidation_data\s*=\s*(?:list\s*\([^)]*(?:test|X_test|y_test)|test_?(?:data|df|ds|gen))",
    re.IGNORECASE,
)
_R_TEST_GATED_IF_RE = re.compile(
    r"\bif\s*\([^)]*(?:"
    r"\b(?:test_?(?:auc|auroc|acc|f1|loss|rmse|mae|r2|err|score)|te_?(?:auc|acc|f1|loss))\b[^)]*[<>]=?[^)]*\b(?:best_?\w*|min_?loss|max_?auc|max_?acc|max_?f1)\b|"
    r"\b(?:best_?\w*|min_?loss|max_?auc|max_?acc|max_?f1)\b[^)]*[<>]=?[^)]*\b(?:test_?(?:auc|auroc|acc|f1|loss|rmse|mae|r2|err|score)|te_?(?:auc|acc|f1|loss))\b"
    r")",
    re.IGNORECASE,
)
_R_VAL_EQ_TEST_RE = re.compile(
    r"^\s*(?:X_?val|y_?val|val_?(?:data|df|mat|x|y|set|expr))\s*(?:<-|=)\s*(?:X_?test|y_?test|test_?(?:data|df|mat|x|y|set|expr))\b",
    re.IGNORECASE,
)


def check_omics004_r(doc: CodeDocument) -> list[Alert]:
    """OMICS-004 R (`.R`/`.Rmd`): random sequence split without homology clustering + R test-gated early stopping."""
    if doc.language != "r":
        return []
    stmts = _parse_r_statements(doc.source)
    if not stmts:
        return []
    full_live = "\n".join(s.text for s in stmts)

    alerts: list[Alert] = []
    seen_lines: set[int] = set()

    # Part A: Sequence Homology Random Split
    if _R_BIO_SEQ_CTX_RE.search(full_live) and _R_SUPERVISED_ML_HINT_RE.search(full_live):
        if not _HOMOLOGY_CLEAN_RE.search(full_live) and not re.search(r"unique\s*\([^)]*cluster", full_live, re.I):
            for st in stmts:
                m_rand = _R_RANDOM_SPLIT_CALL_RE.search(st.text)
                m_samp = _R_SAMPLE_CELL_SPLIT_RE.search(st.text)
                splitter = None
                if m_rand:
                    splitter = next((g for g in m_rand.groups() if g), "random_split")
                elif m_samp:
                    splitter = "sample() random sequence split"
                if splitter and st.lineno not in seen_lines:
                    seen_lines.add(st.lineno)
                    alerts.append(
                        Alert(
                            rule_id="OMICS-004",
                            domain=DOMAIN_NAME,
                            module=MODULE_NAME,
                            severity="HIGH",
                            priority="P1",
                            title="Random split on R biological sequence dataset without homology clustering",
                            message=(
                                f"R splitter `{splitter}` at {doc.format_location(st.lineno)} splits biological sequences "
                                "without CD-HIT/MMseqs2/BLAST clustering or grouped splitting."
                            ),
                            file=doc.path,
                            location=doc.format_location(st.lineno),
                            evidence={"language": "r", "leakage_type": "sequence_homology_random_split", "splitter": splitter},
                        )
                    )
                    break

    # Part B: R test-gated early stopping / val=test / test checkpointing
    for st in stmts:
        if st.lineno in seen_lines:
            continue
        if _R_VAL_EQ_TEST_RE.search(st.text):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="OMICS-004",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Validation split aliased directly to test split in R",
                    message=f"Validation object is assigned directly from held-out test data at {doc.format_location(st.lineno)}.",
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "val_equals_test_alias"},
                )
            )
        elif _R_TEST_WATCHLIST_RE.search(st.text):
            # For xgb.train / lgb.train watchlist, require early_stopping_rounds or keras validation_data
            if re.search(r"validation_data|early_stopping_rounds", st.text, re.I):
                seen_lines.add(st.lineno)
                alerts.append(
                    Alert(
                        rule_id="OMICS-004",
                        domain=DOMAIN_NAME,
                        module=MODULE_NAME,
                        severity="CRITICAL",
                        priority="P0",
                        title="Test set passed to R early stopping / validation monitoring",
                        message=(
                            f"Held-out test set is passed to early stopping / validation monitoring at "
                            f"{doc.format_location(st.lineno)}."
                        ),
                        file=doc.path,
                        location=doc.format_location(st.lineno),
                        evidence={"language": "r", "leakage_type": "eval_set_test_leak"},
                    )
                )
        elif st.in_any_loop and _R_TEST_GATED_IF_RE.search(st.text):
            seen_lines.add(st.lineno)
            alerts.append(
                Alert(
                    rule_id="OMICS-004",
                    domain=DOMAIN_NAME,
                    module=MODULE_NAME,
                    severity="CRITICAL",
                    priority="P0",
                    title="Test-set metric gates R model checkpointing / early stopping",
                    message=(
                        f"R training loop conditional at {doc.format_location(st.lineno)} gates best-model selection "
                        "directly on a held-out test metric."
                    ),
                    file=doc.path,
                    location=doc.format_location(st.lineno),
                    evidence={"language": "r", "leakage_type": "test_gated_checkpoint"},
                )
            )

    return alerts
