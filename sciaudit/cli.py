"""Command-line interface for SciAudit (`python -m sciaudit ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .engine import VERSION, audit_directory
from .profiler import profile_directory
from .types import SEVERITY_RANK


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sciaudit",
        description="SciAudit: Decoupled Cross-Discipline Scientific ML Forensic Auditor (stdlib + NumPy only).",
    )
    parser.add_argument("--version", action="version", version=f"sciaudit {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="Run forensic audit on a directory or file.")
    scan_p.add_argument("target", help="Target repository directory or file to audit.")
    scan_p.add_argument(
        "--profiles",
        default="auto",
        help="Domain profile(s): 'auto' (default) or comma-separated names (e.g. clinical,materials_chem).",
    )
    scan_p.add_argument(
        "--contract",
        default=None,
        help="Optional path to Methods Contract JSON spec to verify against code/data findings.",
    )
    scan_p.add_argument(
        "--out",
        default=None,
        help="Optional path to write full structured JSON audit report.",
    )
    scan_p.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print full JSON report to stdout instead of human-readable summary.",
    )
    scan_p.add_argument(
        "--include-tests",
        action="store_true",
        help="Include tests/ directories (filtered out by default).",
    )
    scan_p.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only scan top-level files of target directory.",
    )
    scan_p.add_argument(
        "--fail-on",
        choices=("CRITICAL", "HIGH", "MEDIUM", "LOW", "ANY"),
        default=None,
        help="Exit with code 2 if any alert meets or exceeds the given severity.",
    )
    scan_p.add_argument(
        "--mode",
        choices=("fast-gate", "strict-ci", "standard", "full"),
        default="standard",
        help="Audit strictness mode: 'fast-gate' (Editorial Fast-Gate, DETERMINISTIC P0 only; alias 'strict-ci'), 'standard' (default), or 'full' (includes dead code).",
    )
    scan_p.add_argument(
        "--rules",
        action="append",
        default=None,
        help="Optional custom declarative YAML rule pack(s) evaluated via sciaudit.core.rule_dsl.",
    )

    prof_p = sub.add_parser("profile", help="Run only the 0.05s Repo DNA Auto-Profiler.")
    prof_p.add_argument("target", help="Target directory to fingerprint.")
    prof_p.add_argument("--include-tests", action="store_true")
    prof_p.add_argument("--no-recursive", action="store_true")

    return parser


def _format_text_summary(report_dict: dict) -> str:
    s = report_dict["summary"]
    bp = s["by_priority"]
    lines = [
        f"SciAudit v{report_dict['version']} | Target: {report_dict['target']}",
        f"Active profiles : {', '.join(report_dict['active_profiles'])}",
        f"Files scanned   : {s['files_scanned']} (skipped: {s['files_skipped']}, ignored dirs: {s['ignored_dirs']}, runtime: {report_dict['total_runtime_ms']:.1f} ms)",
        f"Alerts          : {s['total_alerts']} total (CRITICAL={s['by_severity']['CRITICAL']}, HIGH={s['by_severity']['HIGH']}, MEDIUM={s['by_severity']['MEDIUM']}, LOW={s['by_severity']['LOW']})",
        f"Priority triage : P0={bp['P0']}, P1={bp['P1']}, P2={bp['P2']} (high-confidence P0+P1={s['high_confidence_alerts']})",
    ]
    if report_dict.get("contract_verification") is not None:
        cv = report_dict["contract_verification"]
        lines.append(
            f"Methods Contract: {cv['status']} (checked={len(cv['checked_clauses'])}, violated={cv['n_violations']})"
        )
    alerts = report_dict.get("alerts", [])
    if alerts:
        lines.append("")
        for a in alerts[:30]:
            loc = f"{a['file']} ({a['location']})" if a.get("location") else (a.get("file") or "")
            lines.append(f"  [{a['severity']}/{a['priority']}] {a['rule_id']} ({a['domain']}): {a['title']}")
            if loc:
                lines.append(f"      at {loc}")
            lines.append(f"      {a['message']}")
        if len(alerts) > 30:
            lines.append(f"  ... ({len(alerts) - 30} more alerts in JSON report)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "profile":
        det = profile_directory(
            args.target,
            recursive=not args.no_recursive,
            include_tests=args.include_tests,
        )
        print(json.dumps(det.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "scan":
        report = audit_directory(
            args.target,
            profiles=args.profiles,
            contract=args.contract,
            recursive=not args.no_recursive,
            include_tests=args.include_tests,
            mode=args.mode,
            custom_rules=args.rules,
        )
        report_json = report.to_json(indent=2)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report_json, encoding="utf-8")

        if args.emit_json:
            print(report_json)
        else:
            print(_format_text_summary(report.to_dict()))
            if args.out:
                print(f"\nReport written to: {args.out}")

        if args.fail_on and report.alerts:
            if args.fail_on == "ANY":
                return 2
            min_rank = SEVERITY_RANK[args.fail_on]
            if any(SEVERITY_RANK.get(a.severity, 0) >= min_rank for a in report.alerts):
                return 2
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
