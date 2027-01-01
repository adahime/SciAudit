"""Command-line interface for SciAudit (`python -m sciaudit ...`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .engine import VERSION, audit_directory
from .profiler import profile_directory
from .types import SEVERITY_RANK


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sciaudit",
        description="SciAudit: Deterministic Cross-Discipline Scientific Static Verifier (stdlib + NumPy only).",
    )
    parser.add_argument("--version", action="version", version=f"sciaudit {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    batch_p = sub.add_parser(
        "batch",
        help="One-step multi-file / folder / archive audit exporting consolidated XLSX + HTML + PDF + JSON/SARIF reports.",
    )
    batch_p.add_argument(
        "targets",
        nargs="+",
        help="One or more folders, archives (.zip/.tar.gz), or files.",
    )
    batch_p.add_argument(
        "--out-dir",
        default=None,
        help="Output folder for consolidated native reports (defaults to SciAudit_Reports/<target>/).",
    )
    batch_p.add_argument("--lang", choices=("both", "en", "zh"), default="both")
    batch_p.add_argument("--profiles", default="auto")
    batch_p.add_argument(
        "--mode", choices=("standard", "fast-gate", "strict-ci", "full"), default="standard"
    )

    scan_p = sub.add_parser(
        "scan",
        help="Run static verification on one or more directories, archives (.zip/.tar.gz), or files.",
    )
    scan_p.add_argument(
        "target",
        nargs="+",
        help="Target directory, archive (.zip/.tar.gz), or file(s) to audit.",
    )
    scan_p.add_argument(
        "--export-dir",
        default=None,
        help="Optional folder to also export consolidated native XLSX/HTML/PDF verification reports.",
    )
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
        "--sarif",
        default=None,
        help="Optional path to write SARIF 2.1.0 report (pass '-' to print SARIF to stdout).",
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

    exp_p = sub.add_parser(
        "export-pack",
        help="Compile round-trip-verified native XLSX ledger + PDF dossier (+ optional HTML report).",
    )
    exp_p.add_argument(
        "target",
        nargs="+",
        help="Target directory, archive (.zip/.tar.gz), or file(s) to compile.",
    )
    exp_p.add_argument("--xlsx", required=True, help="Output path for 3-sheet .xlsx verification ledger.")
    exp_p.add_argument("--pdf", required=True, help="Output path for .pdf verification dossier.")
    exp_p.add_argument("--html", default=None, help="Optional output path for self-contained .html report.")
    exp_p.add_argument("--lang", choices=("en", "zh"), default="en")
    exp_p.add_argument("--profiles", default="auto")
    exp_p.add_argument(
        "--mode", choices=("standard", "fast-gate", "strict-ci", "full"), default="standard"
    )
    exp_p.add_argument("--export-slots", default=None, help="Optional JSON path to export slot-locked translation tokens.")
    exp_p.add_argument("--import-slots", default=None, help="Optional JSON path to import slot-locked translations.")

    pre_p = sub.add_parser(
        "precheck",
        help="Run deterministic editorial / pre-submission gate (returns PASS, HOLD_FOR_REVIEW, or BLOCK_P0_DETERMINISTIC).",
    )
    pre_p.add_argument(
        "target",
        nargs="+",
        help="Target submission directory, workbook, manuscript, or archive(s).",
    )
    pre_p.add_argument("--profiles", default="auto")
    pre_p.add_argument(
        "--mode", choices=("standard", "fast-gate", "strict-ci", "full"), default="standard"
    )
    pre_p.add_argument("--contract", default=None)
    pre_p.add_argument("--out", default=None, help="Optional path to write JSON gate decision report.")
    pre_p.add_argument("--sarif", default=None, help="Optional path to write SARIF 2.1.0 report.")
    pre_p.add_argument("--json", action="store_true", dest="emit_json")
    pre_p.add_argument("--include-tests", action="store_true")
    pre_p.add_argument("--no-recursive", action="store_true")

    prof_p = sub.add_parser("profile", help="Run only the 0.05s Repo DNA Auto-Profiler.")
    prof_p.add_argument("target", help="Target directory or archive to fingerprint.")
    prof_p.add_argument("--include-tests", action="store_true")
    prof_p.add_argument("--no-recursive", action="store_true")

    shell_p = sub.add_parser(
        "shell",
        help="Launch the interactive drag-and-drop verification console (default when run with no arguments).",
    )
    shell_p.add_argument(
        "targets",
        nargs="*",
        help="Optional initial files, folders, or archives to audit immediately on launch.",
    )

    return parser


_UNCLE_SAM_PLAQUE = "\n".join(
    (
        "  +--------------------------------------------------------------+",
        "  |                   * * *  I WANT YOU  * * *                   |",
        "  |   TO SCAN A RESEARCH REPOSITORY OR SOURCE DATA -- NOT ME!    |",
        "  +--------------------------------------------------------------+",
    )
)

_UNCLE_SAM_BRAILLE = (
    "\n".join(
        (
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⡶⢛⡽⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡀",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣴⠟⡵⣪⢻⡽⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣟⡿⢮⠃",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠛⣷⢪⠕⣯⣝⣻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⢾⣯⠇",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⢷⡘⠔⣞⣳⢿⣿⣿⣿⣿⣿⣿⣿⢿⡿⢿⣿⣿⢺⣽",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⡇⢮⡱⠍⣋⠙⡉⠁⢀⣦⡀⢀⢂⡐⢂⠰⠀⠉⣹",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡧⠀⠀⠐⡡⢊⣀⣁⣼⣿⣷⣦⣦⢖⡁⠢⠴⣦⣹",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣗⢦⡤⠂⢤⡉⣉⠻⣿⣿⣿⣿⣃⢎⠰⢡⠃⠈⣿⢧⣀⢤⣲⠶⠲⣦⡀",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣀⣤⣤⣄⣀⡯⠼⠀⠁⠢⠐⠤⢀⡿⢋⠉⠙⠻⢆⠐⣁⣂⣴⡥⠤⠗⢋⢡⠢⣊⣯⡀",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢰⡏⠑⢊⠂⠥⢉⠑⠒⠷⢤⣤⣬⣤⡼⠤⠶⠴⠶⠒⠛⠋⠉⠁⠀⡀⠀⠌⠌⠐⠦⠙⢢⠛⡄",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⠷⣎⠐⠎⡔⣀⠂⢀⡀⠀⠀⢀⢀⣀⢀⡀⡀⠀⣠⣤⣖⡶⢾⢧⠠⣀⡀⣞⣦⣤⣤⣜⡶⠃",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠙⡷⢎⠀⣠⢊⡀⠀⠅⠈⠛⣋⠉⠻⠿⠿⢳⠘⠛⠉⠁⣀⠀⠀⢸⡄⢹⡾⢉⢻⡣⡄",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡷⢋⡳⢱⠞⠀⠀⢔⢀⡀⠤⣴⡦⡄⠀⣼⣇⠀⣞⠻⢯⢞⣵⡛⢀⣾⣥⣤⠿⢡⠃",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣷⣅⢺⠆⠴⣤⠀⠨⢞⡷⣌⡽⣾⡿⡄⢼⣿⡖⢿⣿⣎⣿⢻⡑⢈⠆⠀⠈⠫⡁",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠘⡧⠟⢁⡂⠉⠃⠀⠠⠙⠨⡕⣯⡿⠙⠮⢿⡏⠘⣿⡓⢆⣁⡾⢈⡀⠀⠀⠀⠈⢇",
            "⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣿⡆⠈⠉⠀⠀⠀⠐⡤⣜⠹⢯⣿⣦⢄⡈⣀⣿⣟⣻⡆⣾⢇⣼⣿⠆⠀⠀⠀⠈⠲⢄⡀⣀⡀",
            "⠀⠀⠀⠀⠀⠀⠀⢀⣠⣤⠤⠚⠉⠁⠀⠀⠀⠀⠀⠀⠀⡄⠁⠈⢿⣏⠚⡑⢊⡛⣋⠽⢃⣥⣟⡏⢀⡟⠡⡄⠀⠀⠀⠀⠀⠀⠀⢀⠀⠉⠉⠑⠒⢶⡶⠒⠶⡀",
            "⠀⠀⠀⠀⠀⠀⢠⠃⠀⠈⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠙⠂⠄⠡⢟⡿⢳⠤⣠⢀⣖⣿⢙⣯⡵⠎⢀⡀⡩⠤⠄⠀⠀⠀⠀⠰⣡⠢⠐⠀⠀⠀⠀⠀⠀⠀⠈⢆⡀",
            "⠀⠀⠀⠀⠀⠠⠇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⡴⢶⠦⣌⡈⠃⣵⣟⣿⣿⡎⠘⢀⡀⠀⠀⡰⢍⠀⠀⠀⠀⠀⠀⠀⠱⠈⠠⠀⠀⠁⠀⡆⠀⠀⠀⢇",
            "⠀⠀⠀⠀⠀⢀⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢠⡏⠈⡙⣦⢱⠱⠶⠜⠋⢽⡛⣷⠀⠀⠈⢭⡙⣄⠋⠀⠀⠀⠀⠀⠀⠀⠁⠂⠀⢠⠄⠀⢴⠃⡀⠀⠀⠈⠱⡀",
            "⠀⠀⠀⠀⠀⡼⠃⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⡜⢿⡁⠀⠁⠸⢾⢶⣶⣦⠈⢡⣿⢆⢠⣀⠀⠐⠈⣢⡄⠐⠀⠀⠠⠄⠠⠐⠁⠀⠀⠀⠀⠘⢠⠀⠀⢀⠄⠀⢰",
            "⠀⠀⠀⠀⠀⢱⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣸⠷⣶⣶⢦⡄⢦⣦⣤⣀⣉⠀⢡⣾⢼⣫⣿⣿⣷⣾⣿⡀⢈⠀⠀⠀⠀⠀⠀⠀⠀⠀⠂⠀⢁⠂⠀⠀⠸⠀⠀⢀⣄",
            "⠀⠀⠀⠀⠀⣨⡆⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣤⠇⠢⢀⣶⣦⣌⣀⣈⠉⠙⠉⣰⠿⣞⣯⢷⣿⣿⣟⣾⢿⡇⠀⠘⣂⠁⡙⠂⠨⡁⠀⠈⠀⠂⠀⠂⠀⠠⠋⠀⠀⡸⠈⡆",
            "⠀⠀⠀⠀⢀⠛⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⢀⣴⡏⡾⡁⠀⠠⢍⡋⠙⠉⠏⠛⠙⢠⣿⣧⢹⡶⣯⣿⣿⣿⣯⣿⡇⠀⠀⡃⢀⠠⢀⠐⢠⡀⠀⠠⠀⠀⠀⠠⠁⠀⢀⡴⠁⠀⡇",
            "⠀⠀⠀⠀⢸⡀⠀⠀⠀⠀⠀⠀⠀⠀⠄⣰⢿⣿⠀⡷⢡⠀⠈⠂⢉⠳⠂⠈⠁⠀⢠⣿⠎⠓⣝⢿⣻⢿⣿⣿⣿⠁⠀⠀⢡⠂⠀⠄⠀⠀⠔⠀⡁⠀⠀⠐⠀⠀⣰⡏⠀⢠⡜⢽",
            "⠀⠀⠀⠀⢸⡟⠀⠀⠀⠀⠀⠀⡀⠀⢀⣯⣿⡽⣇⠹⢀⠆⠁⣠⢐⡄⠀⠀⠀⠀⢸⣿⣷⣦⣼⣷⣯⣻⢿⣻⣿⠀⠀⠀⢸⠀⠁⠈⠀⠀⠀⡐⠀⠀⠀⠀⢀⡼⠃⠀⢠⣿⢩⢸",
            "⠀⠀⠀⢠⠏⠀⠀⠀⠀⠀⠀⢀⠀⠀⢸⣿⣷⡹⣿⡆⢎⡏⡴⠁⣾⡜⡀⠀⠀⠀⢸⡿⣟⣿⣿⣏⡿⣿⣷⣜⣯⠀⠀⠀⠀⠂⢸⠀⠀⠀⠰⢁⠀⠀⠀⢈⣄⠀⡤⣰⣿⠏⠆⡞",
            "⠀⠀⠀⣸⠀⠀⠀⠀⠀⢀⠀⠂⠀⠀⠘⣿⣿⣱⠹⡽⡎⠘⣥⣾⣥⠓⠃⠀⠀⠀⢼⣿⡽⣿⣻⡿⣷⣯⢿⣯⣿⠀⠀⠀⢀⠀⢀⠂⠀⠀⡸⠄⢀⠀⠀⠘⣎⣷⠘⡿⠋⠈⡰⠁",
            "⠀⠀⢰⣿⡇⠀⠀⠊⠀⠀⠀⠀⠀⠀⠀⢧⡛⣿⡧⢿⢠⣶⠋⠀⠀⠀⠀⠀⠀⠀⠸⣿⣿⣽⢯⣷⣿⣿⣯⡟⣱⠄⠀⠀⠠⠀⠀⠀⠀⠀⡕⠈⡰⠀⠀⠀⢼⡉⠉⠛⠶⠋",
            "⠀⠀⣻⣾⠁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠻⠶⠛⢦⢋⣈⡀⠀⠀⠀⠀⠀⠀⠀⠀⠱⣌⠙⢿⣿⣿⣿⡝⡜⣿⠀⠀⠀⢂⠐⠀⠀⠀⢨⠅⢰⠃⠀⢠⡀⢻⣷⡄",
            "⠀⠀⠛⡾⡇⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠻⢞⡁⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢿⣿⣌⣿⣿⠏⣴⢻⣿⠄⠀⠐⡠⠀⠠⠀⠀⡡⠀⡶⠮⠴⠻⣆⢻⣾⠁",
            "⠀⠀⣏⠿⣥⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⣻⣟⢮⣹⢇⣿⣷⡆⠀⠀⠀⡐⠀⠀⠐⠀⢰⠀⠀⠀⠀⠀⠉",
            "⠀⠀⢻⣏⡝⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢸⣿⡷⣞⣴⢫⣾⣿⣻⣿⢢⠀⠀⠠⠄⠐⡾⠣⠆",
            "⠀⠀⠘⢯⣽⣻⠄⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣀⠈⠙⠃⠋⣡⣾⣯⣿⣿⣷⠀⠀⠀⠇⠀⡇",
            "",
        )
    )
    + _UNCLE_SAM_PLAQUE
)

_UNCLE_SAM_ASCII = (
    "\n".join(
        (
            "                %#**#%%%%%%%%%%%%%%##",
            "              %*++*#%%%%%%%%%%%%%%###",
            "               #++**#%%%%@@@@@@@@%##",
            "                %==**#%%%###****#**%",
            "                 +:===--.:#-.:-:::.*",
            "                 *..:--=+#@@%*+--=+*",
            "                 *+-:----%##%*---::*+%**==%",
            "           #****#+==:---=+---=+-----:-:--+*#",
            "           *::--::::-----::::::--=-:..---:-+",
            "            #+=-::....====+*-=*++=-.=-+#+*%",
            "             #+-=+:.:.:----:*=.-=+-=*-+*=*+",
            "            %*=+=--.:++=*#*:*@=##*#%=-=:=*%",
            "             %*+--=-.-==+##==%+=%*===-....-%",
            "              %-:-....--+*%=:--*#*=#++%:...:*",
            "        #%#+-::......::-*#++==+*++#+-*=:.......::--=+##+*",
            "       -.:...........-..-**+---=**#+-.:=-.....:--:.......:#",
            "      =................=+==--*%@@=:::::-=......:-::....:...#",
            "      +..............:*:=+++===+**..:-==:.......:..:..==....-",
            "     #:.............:+*-..-++++::#=-=::-+:.:..........:::.::.-",
            "     #..............+++*=--+++=.=#*#@@#*@-.:..:.......::..-:.:#",
            "     @=...........-+=.:##+====:+****%%%#%=.:-:-:::.......:...-.%",
            "     ...........=#+*-.:-==---:-%*+*#%%%%%=.:-:.:.::.....:..==.:%",
            "    @=.........+%%-+-:..::....-@+-+###%%%:..-:.:....:....:+-.*++",
            "    %-........-%#*#-==::==....=%%%%##%#*#...::::...:....:-..#%-+",
            "   %:......:..=@%+*#==+=**:...+%##%%##%##.....::..:-...-+-=%*:-%",
            "   %-..:.......*##+*--*=-.....+@#%##%%###.........=::...*%*#=+*",
            "  #%-..........:+**+++.........*+*#%%%*+#:..:....:-.-...*%",
            "  %#-..............=+-..........#*+%@#=*%...:....-.+=-#=+#",
            "  #*+...........................*%##*++#@-..::....:     #",
            "  #**...........................=%#*+**%#%-..:..**#",
            "   #*+:..........................:====%##@#...-.%",
            "",
        )
    )
    + _UNCLE_SAM_PLAQUE
)


def _select_uncle_sam_banner() -> str:
    """Return high-detail Braille engraving when terminal renders it reliably, else 7-bit ASCII."""
    # Classic Windows conhost PowerShell/cmd defaults to fonts lacking Braille glyphs (U+2800..U+28FF),
    # rendering tofu boxes even when Python stdout uses UTF-8. Use crisp 7-bit ASCII unless running
    # inside modern Windows Terminal (`WT_SESSION`) or an IDE terminal (`TERM_PROGRAM`).
    if sys.platform == "win32" and not (os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM")):
        return _UNCLE_SAM_ASCII
    enc = getattr(sys.stdout, "encoding", None)
    if enc:
        try:
            _UNCLE_SAM_BRAILLE.encode(enc)
            return _UNCLE_SAM_BRAILLE
        except (UnicodeEncodeError, LookupError):
            return _UNCLE_SAM_ASCII
    return _UNCLE_SAM_BRAILLE


def _configure_stdio() -> None:
    """Prevent UnicodeEncodeError crashes on legacy Windows GBK/CP1252 terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(errors="replace")
            except Exception:
                pass


def _safe_print(text: str, *, file=None) -> None:
    """Print text safely even if stdout/stderr cannot encode certain Unicode glyphs."""
    stream = sys.stdout if file is None else file
    try:
        print(text, file=stream)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "utf-8"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        print(safe, file=stream)


def _format_text_summary(report_dict: dict) -> str:
    if report_dict.get("active_profiles") == ["self_guard"]:
        return "\n".join(
            [
                f"SciAudit v{report_dict['version']} | Self-Scan Guard Triggered (target: {report_dict['target']})",
                "",
                _select_uncle_sam_banner(),
                "",
                "  Whoa there, detective! You pointed SciAudit at its own analyzer source tree.",
                "  Scanning a static analyzer with itself is like breathalyzing a bottle of rubbing alcohol.",
                "  Point me at a manuscript repository or Source Data workbook instead:",
                "    python -m sciaudit scan ../your-paper-repo --mode fast-gate",
                "",
                "Alerts          : 0 total (self-scan skipped cleanly)",
            ]
        )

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
        src_tag = " [auto-extracted from manuscript]" if cv.get("source") == "auto_manuscript" else ""
        lines.append(
            f"Methods Contract: {cv['status']}{src_tag} (checked={len(cv['checked_clauses'])}, violated={cv['n_violations']})"
        )

    parse_errors = report_dict.get("parse_errors") or []
    if parse_errors:
        lines.append(f"Parse warnings  : {len(parse_errors)} file/stage error(s) — some inputs could not be read cleanly:")
        for pe in parse_errors[:10]:
            p_file = pe.get("file", "")
            p_stage = pe.get("stage", "")
            p_err = pe.get("error", "")
            lines.append(f"  [PARSE_ERROR] ({p_stage}) {p_file}: {p_err}")
        if len(parse_errors) > 10:
            lines.append(f"  ... ({len(parse_errors) - 10} more parse warnings in JSON report)")

    if s.get("files_scanned", 0) == 0:
        lines.append("")
        lines.append("[WARNING] No supported files were scanned (0 code/table/document files matched).")
        lines.append("          Supported formats: .zip, .py, .ipynb, .R, .Rmd, .m, .do, .js, .ts, .xlsx, .csv, .tsv, .pdf, .xml, .nxml, .jats, .docx, .html")
        lines.append("          Unsupported formats (e.g. legacy 97-2003 .xls, .pptx, binary images) are skipped — convert .xls to .xlsx or point to the paper's code/Source Data/manuscript folder.")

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


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Allow shorthand `sciaudit <path1> [path2 ...] [opts]` by inserting `scan` automatically."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if (
        raw
        and raw[0]
        not in (
            "batch",
            "scan",
            "export-pack",
            "precheck",
            "profile",
            "shell",
            "console",
            "-h",
            "--help",
            "--version",
        )
        and not raw[0].startswith("-")
        and (
            Path(raw[0]).exists()
            or "/" in raw[0]
            or "\\" in raw[0]
            or Path(raw[0]).suffix != ""
            or len(raw) == 1
            or raw[1].startswith("-")
        )
    ):
        return ["scan", *raw]
    return raw


def _unwrap_target_arg(raw_tgt: list[str] | str) -> list[str] | str:
    if isinstance(raw_tgt, list):
        return raw_tgt[0] if len(raw_tgt) == 1 else raw_tgt
    return raw_tgt


def _run_export_or_batch_cmd(args: argparse.Namespace) -> int:
    if args.command == "batch":
        from .core.tui_console import run_drop_batch_export

        try:
            run_drop_batch_export(
                args.targets,
                out_dir=args.out_dir,
                lang=args.lang,
                mode=args.mode,
                profiles=args.profiles,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            _safe_print(f"Error: {exc}", file=sys.stderr)
            return 1
        return 0

    from .core.dual_track_compiler import DualTrackVerificationError, compile_verified_dual_track_pack

    try:
        res = compile_verified_dual_track_pack(
            _unwrap_target_arg(args.target),
            out_xlsx=args.xlsx,
            out_pdf=args.pdf,
            profiles=args.profiles,
            mode=args.mode,
            lang=args.lang,
            export_slots_path=args.export_slots,
            import_slots_path=args.import_slots,
            html_intermediate_path=args.html,
        )
    except (FileNotFoundError, ValueError, OSError, DualTrackVerificationError) as exc:
        _safe_print(f"Error: {exc}", file=sys.stderr)
        return 1
    pf = res["proof"]
    _safe_print(
        f"{res['engine']} | 3-Way Verified Findings={pf['findings_verified_3way']} "
        f"(CatA={pf['category_a_verified']}, CatB={pf['category_b_verified']}, CatC={pf['category_c_verified']}) "
        f"| SHA256={pf['ledger_sha256'][:16]}..."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    norm_args = _normalize_argv(argv)
    if not norm_args or (
        norm_args[0] in ("shell", "console")
        and not any(tok in ("-h", "--help") for tok in norm_args[1:])
    ):
        from .core.tui_console import run_interactive_console

        init_tgts = [t for t in norm_args[1:] if not t.startswith("-")] if len(norm_args) > 1 else None
        return run_interactive_console(main, initial_targets=init_tgts)

    parser = _build_parser()
    args = parser.parse_args(norm_args)

    if args.command in ("batch", "export-pack"):
        return _run_export_or_batch_cmd(args)

    if args.command == "profile":
        try:
            det = profile_directory(
                args.target,
                recursive=not args.no_recursive,
                include_tests=args.include_tests,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            _safe_print(f"Error: {exc}", file=sys.stderr)
            return 1
        _safe_print(json.dumps(det.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "precheck":
        try:
            tgt_pre = _unwrap_target_arg(args.target)
            report = audit_directory(
                tgt_pre,
                profiles=args.profiles,
                contract=args.contract,
                recursive=not args.no_recursive,
                include_tests=args.include_tests,
                mode=args.mode,
            )
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
            _safe_print(f"Error: {exc}", file=sys.stderr)
            return 1
        gate = report.to_gate_decision()
        gate_json = json.dumps(gate, indent=2, ensure_ascii=False)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(gate_json, encoding="utf-8")
        if args.sarif:
            sarif_json = report.to_sarif(indent=2)
            if args.sarif == "-":
                _safe_print(sarif_json)
            else:
                sp = Path(args.sarif)
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(sarif_json, encoding="utf-8")
        if args.sarif != "-":
            if args.emit_json:
                _safe_print(gate_json)
            else:
                _safe_print(
                    f"SciAudit v{VERSION} Pre-Submission Gate | Target: {report.target}\n"
                    f"Decision        : {gate['decision']}\n"
                    f"Blocking P0     : {gate['deterministic_p0_count']} "
                    f"(files scanned: {gate['files_scanned']}, runtime: {gate['runtime_ms']:.1f} ms)"
                )
                for a in gate["blocking_alerts"][:20]:
                    loc = (
                        f"{a['file']} ({a['location']})"
                        if a.get("location") and a.get("file")
                        else (a.get("file") or a.get("location") or "")
                    )
                    _safe_print(
                        f"  [{a['severity']}/{a['priority']}] {a['rule_id']}: {a['title']}\n"
                        f"      at {loc}\n"
                        f"      {a['message']}"
                    )
        return 2 if gate["deterministic_p0_count"] > 0 else 0

    if args.command == "scan":
        if args.rules:
            for rp in args.rules:
                rp_path = Path(rp)
                if not rp_path.is_file():
                    _safe_print(f"Error: custom rules file not found: {rp}", file=sys.stderr)
                    return 1
        try:
            tgt_scan = _unwrap_target_arg(args.target)
            report = audit_directory(
                tgt_scan,
                profiles=args.profiles,
                contract=args.contract,
                recursive=not args.no_recursive,
                include_tests=args.include_tests,
                mode=args.mode,
                custom_rules=args.rules,
            )
        except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
            _safe_print(f"Error: {exc}", file=sys.stderr)
            return 1

        report_json = report.to_json(indent=2)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report_json, encoding="utf-8")

        sarif_json = report.to_sarif(indent=2) if args.sarif else ""
        if args.sarif and args.sarif != "-":
            sarif_path = Path(args.sarif)
            sarif_path.parent.mkdir(parents=True, exist_ok=True)
            sarif_path.write_text(sarif_json, encoding="utf-8")

        if args.sarif == "-":
            _safe_print(sarif_json)
        elif args.emit_json:
            _safe_print(report_json)
        else:
            _safe_print(_format_text_summary(report.to_dict()))
            if args.out:
                _safe_print(f"\nReport written to: {args.out}")
            if args.sarif:
                _safe_print(f"\nSARIF 2.1.0 report written to: {args.sarif}")
            if args.export_dir:
                from .core.tui_console import run_drop_batch_export

                run_drop_batch_export(
                    args.target,
                    out_dir=args.export_dir,
                    mode=args.mode,
                    profiles=args.profiles,
                )

        is_self_guard = report.active_profiles == ["self_guard"]
        if not is_self_guard:
            if len(report.files_scanned) == 0:
                return 1
            is_single_file = isinstance(tgt_scan, str) and Path(tgt_scan).is_file()
            if report.parse_errors and (
                is_single_file or len(report.parse_errors) >= len(report.files_scanned)
            ):
                return 1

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
