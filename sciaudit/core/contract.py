"""Claim-to-Code Methods Contract Verifier (`sciaudit.core.contract`).

Compares explicit or manuscript-extracted Methods specifications (e.g., `split_level`,
`group_column`, `temporal_column`, `imputation_scope`, `scaling_scope`,
`early_stopping_split`, `bootstrap_independent_seeds`, `allow_duplicate_features`)
against observed code/data audit findings in an `AuditReport`, emitting deterministic
`CONTRACT-VIOLATION` alerts strictly when code or data contradicts a Methods claim.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..types import Alert, AuditReport

_GROUP_SPLIT_CLAIMS = frozenset(
    {
        "patient",
        "patient_level",
        "subject",
        "subject_level",
        "participant",
        "participant_level",
        "donor",
        "donor_level",
        "group",
        "group_level",
        "grouped",
        "scaffold",
        "scaffold_level",
        "formula",
        "composition",
        "polymorph",
        "material",
        "entity",
        "cluster",
        "hospital",
        "center",
        "site",
    }
)

_TRAIN_ONLY_SCOPE_CLAIMS = frozenset(
    {"train_only", "train", "within_fold", "inside_fold", "inside_cv", "pipeline", "post_split"}
)

_VAL_ONLY_ES_CLAIMS = frozenset(
    {"validation", "val", "valid", "dev", "inner_cv", "validation_only", "none", "no_test"}
)

_GROUP_LEAK_RULES = (
    "CORE-LEAK-004",
    "MAT-001",
    "OMICS-001",
    "NPE-001",
    "GEO-001",
    "PHY-001",
    "CORE-TAINT-004",
)
_PRESPLIT_LEAK_RULES = (
    "CORE-TAINT-001",
    "CORE-TAINT-002",
    "MAT-002",
    "OMICS-002",
    "NPE-002",
    "AICV-001",
)
_TEST_SELECTION_RULES = (
    "CORE-TAINT-003",
    "MAT-003",
    "GEO-003",
    "AICV-002",
)


def load_contract(contract: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load a Methods Contract specification from a dict or JSON file path."""
    if isinstance(contract, dict):
        return dict(contract)
    p = Path(contract)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Methods contract JSON must be an object, got {type(data).__name__}")
    return data


def _collect_hard_alerts(alerts_by_rule: dict[str, list[Alert]], rule_ids: tuple[str, ...]) -> list[Alert]:
    out: list[Alert] = []
    for rid in rule_ids:
        out.extend(a for a in alerts_by_rule.get(rid, []) if a.priority in ("P0", "P1"))
    return out


def verify_contract(
    report: AuditReport,
    contract_dict: dict[str, Any],
    *,
    source: str = "explicit",
    candidate_alerts: list[Alert] | None = None,
) -> tuple[list[Alert], dict[str, Any]]:
    """Check Methods claims against observed code & data findings in `report`.

    Strictly falsification-oriented: emits `CONTRACT-VIOLATION` only on deterministic
    contradictions; never claims formal verification of clean code.
    """
    if not isinstance(contract_dict, dict):
        raise ValueError("contract_dict must be a dictionary")

    alerts_by_rule: dict[str, list[Alert]] = {}
    for a in (candidate_alerts if candidate_alerts is not None else report.alerts):
        alerts_by_rule.setdefault(a.rule_id, []).append(a)

    facts = report.observed_facts or {}
    taint_facts = facts.get("taint_ast", {}) if isinstance(facts, dict) else {}
    provenance_map: dict[str, Any] = contract_dict.get("_provenance", {})

    contract_alerts: list[Alert] = []
    checked_clauses: list[str] = []
    passed_clauses: list[str] = []
    violated_clauses: list[dict[str, Any]] = []

    def _fail(
        clause: str,
        claimed: Any,
        observed: str,
        supporting_rules: list[str],
        ref_alert: Alert | None = None,
    ) -> None:
        prov = provenance_map.get(clause)
        violated_clauses.append(
            {
                "clause": clause,
                "claimed": claimed,
                "observed": observed,
                "supporting_rules": supporting_rules,
                **({"manuscript_provenance": prov} if prov else {}),
            }
        )
        ev: dict[str, Any] = {
            "certainty": "DETERMINISTIC",
            "confidence": 0.98,
            "clause": clause,
            "claimed": claimed,
            "observed": observed,
            "supporting_rules": supporting_rules,
            "contract_source": source,
        }
        if prov:
            ev["manuscript_provenance"] = prov
        contract_alerts.append(
            Alert(
                rule_id="CONTRACT-VIOLATION",
                domain="contract",
                module="contract",
                severity="CRITICAL",
                priority="P0",
                title=f"Methods Contract violated on `{clause}`",
                message=(
                    f"Methods claim `{clause} = {claimed!r}` is contradicted by observed code/data: {observed}"
                ),
                file=ref_alert.file if ref_alert else report.target,
                location=ref_alert.location if ref_alert else f"contract:{clause}",
                certainty="DETERMINISTIC",
                confidence=0.98,
                evidence=ev,
            )
        )

    # 1. `split_level` / `group_column`
    split_level = str(contract_dict.get("split_level", "")).strip().lower()
    group_column = contract_dict.get("group_column")
    if split_level:
        checked_clauses.append("split_level")
        if split_level in _GROUP_SPLIT_CLAIMS:
            group_leak_alerts = _collect_hard_alerts(alerts_by_rule, _GROUP_LEAK_RULES)
            random_without_group = bool(
                taint_facts.get("has_random_split")
                and not taint_facts.get("has_group_or_scaffold_split")
            )
            if group_leak_alerts:
                ref = group_leak_alerts[0]
                _fail(
                    "split_level",
                    contract_dict["split_level"],
                    ref.message,
                    sorted({a.rule_id for a in group_leak_alerts}),
                    ref_alert=ref,
                )
            elif random_without_group:
                used = taint_facts.get("splitters_used", [])
                _fail(
                    "split_level",
                    contract_dict["split_level"],
                    f"Code uses random splitter(s) {used} without any Group/Scaffold splitter.",
                    ["AST-SPLITTER-MISMATCH"],
                )
            else:
                passed_clauses.append("split_level")
        elif split_level in ("temporal", "prospective", "chronological", "time"):
            temp_alerts = [
                a
                for a in (alerts_by_rule.get("CORE-LEAK-004", []) + alerts_by_rule.get("GEO-002", []))
                if "temporal" in a.title.lower() or "temporal_col" in a.evidence or a.rule_id == "GEO-002"
            ]
            random_without_temp = bool(
                taint_facts.get("has_random_split") and not taint_facts.get("has_temporal_split")
            )
            if temp_alerts:
                ref = temp_alerts[0]
                _fail(
                    "split_level",
                    contract_dict["split_level"],
                    ref.message,
                    sorted({a.rule_id for a in temp_alerts}),
                    ref_alert=ref,
                )
            elif random_without_temp:
                used = taint_facts.get("splitters_used", [])
                _fail(
                    "split_level",
                    contract_dict["split_level"],
                    f"Code uses random shuffled split(s) {used} without TimeSeriesSplit or shuffle=False.",
                    ["AST-SPLITTER-MISMATCH"],
                )
            else:
                passed_clauses.append("split_level")
        else:
            passed_clauses.append("split_level")

    if group_column:
        checked_clauses.append("group_column")
        gcol_low = str(group_column).strip().lower()
        matching_leaks = [
            a
            for a in (alerts_by_rule.get("CORE-LEAK-004", []) + alerts_by_rule.get("MAT-001", []))
            if gcol_low in str(a.evidence.get("group_key", "")).lower()
            or gcol_low in (a.location or "").lower()
            or gcol_low in a.message.lower()
        ]
        if matching_leaks:
            ref = matching_leaks[0]
            _fail(
                "group_column",
                group_column,
                ref.message,
                sorted({a.rule_id for a in matching_leaks}),
                ref_alert=ref,
            )
        else:
            passed_clauses.append("group_column")

    # 2. `imputation_scope` / `scaling_scope` / `preprocessing_scope`
    for scope_key in ("imputation_scope", "scaling_scope", "preprocessing_scope"):
        if scope_key not in contract_dict or not contract_dict[scope_key]:
            continue
        checked_clauses.append(scope_key)
        claimed_val = str(contract_dict[scope_key]).strip().lower()
        if claimed_val in _TRAIN_ONLY_SCOPE_CLAIMS:
            pre_alerts = _collect_hard_alerts(alerts_by_rule, _PRESPLIT_LEAK_RULES)
            if pre_alerts:
                ref = pre_alerts[0]
                _fail(
                    scope_key,
                    contract_dict[scope_key],
                    ref.message,
                    sorted({a.rule_id for a in pre_alerts}),
                    ref_alert=ref,
                )
            else:
                passed_clauses.append(scope_key)
        else:
            passed_clauses.append(scope_key)

    # 3. `early_stopping_split` / `model_selection_split`
    for es_key in ("early_stopping_split", "model_selection_split"):
        if es_key not in contract_dict or not contract_dict[es_key]:
            continue
        checked_clauses.append(es_key)
        claimed_val = str(contract_dict[es_key]).strip().lower()
        if claimed_val in _VAL_ONLY_ES_CLAIMS:
            es_alerts = _collect_hard_alerts(alerts_by_rule, _TEST_SELECTION_RULES)
            if es_alerts:
                ref = es_alerts[0]
                _fail(
                    es_key,
                    contract_dict[es_key],
                    ref.message,
                    sorted({a.rule_id for a in es_alerts}),
                    ref_alert=ref,
                )
            else:
                passed_clauses.append(es_key)
        else:
            passed_clauses.append(es_key)

    # 4. `bootstrap_independent_seeds`
    if contract_dict.get("bootstrap_independent_seeds") is True:
        checked_clauses.append("bootstrap_independent_seeds")
        boot_alerts = (
            alerts_by_rule.get("CORE-TAINT-005", [])
            + alerts_by_rule.get("CORE-STAT-002", [])
            + alerts_by_rule.get("CORE-STAT-004", [])
        )
        if boot_alerts:
            ref = boot_alerts[0]
            _fail(
                "bootstrap_independent_seeds",
                True,
                ref.message,
                sorted({a.rule_id for a in boot_alerts}),
                ref_alert=ref,
            )
        else:
            passed_clauses.append("bootstrap_independent_seeds")

    # 5. `allow_duplicate_features`
    if contract_dict.get("allow_duplicate_features") is False:
        checked_clauses.append("allow_duplicate_features")
        dup_alerts = alerts_by_rule.get("CORE-LEAK-001", []) + alerts_by_rule.get("CORE-LEAK-002", [])
        if dup_alerts:
            ref = dup_alerts[0]
            _fail(
                "allow_duplicate_features",
                False,
                ref.message,
                sorted({a.rule_id for a in dup_alerts}),
                ref_alert=ref,
            )
        else:
            passed_clauses.append("allow_duplicate_features")

    summary = {
        "status": "VIOLATED" if violated_clauses else "PASS",
        "source": source,
        "checked_clauses": checked_clauses,
        "passed_clauses": passed_clauses,
        "violated_clauses": violated_clauses,
        "n_violations": len(violated_clauses),
    }
    return contract_alerts, summary
