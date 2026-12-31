"""Interactive TUI Command Console & Drag-and-Drop Batch Exporter (`sciaudit.core.tui_console`).

Pure Python Standard Library ONLY (zero third-party dependencies).

Provides an interactive terminal interface featuring:
  - Block-letter `SCIAUDIT` ASCII/Unicode banner with automatic UTF-8 / legacy-codepage fallback
  - Zero-command Drag-and-Drop onto `sciaudit> ` (or onto `SciAudit_Console.bat` / `.command`):
    dropping a folder, a `.zip`/`.tar.gz` archive, or multiple selected files automatically
    scans all supported formats (including nested archives) and exports consolidated native reports
    (`.xlsx` ledgers + `.html` visual reports + `.pdf` dossiers + `.json`/`.sarif`)
  - Interactive command menu with numbered guided wizards (`0`..`4`) and direct CLI dispatch
  - Context-aware `TAB` auto-completion across subcommands, flags, enum values, and filesystem paths
"""

from __future__ import annotations

import ctypes
import os
import re
import shlex
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import unquote, urlparse

from ..engine import CODENAME, VERSION, audit_targets

_UNICODE_BANNER = (
    "  ███████╗ ██████╗██╗ █████╗ ██╗   ██╗██████╗ ██╗████████╗\n"
    "  ██╔════╝██╔════╝██║██╔══██╗██║   ██║██╔══██╗██║╚══██╔══╝\n"
    "  ███████╗██║     ██║███████║██║   ██║██║  ██║██║   ██║   \n"
    "  ╚════██║██║     ██║██╔══██║██║   ██║██║  ██║██║   ██║   \n"
    "  ███████║╚██████╗██║██║  ██║╚██████╔╝██████╔╝██║   ██║   \n"
    "  ╚══════╝ ╚═════╝╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═════╝ ╚═╝   ╚═╝   "
)

_ASCII_FALLBACK_BANNER = (
    "   ____   ____ ___    _   _   _ ____ ___ _____ \n"
    "  / ___| / ___|_ _|  / \\ | | | |  _ \\_ _|_   _|\n"
    "  \\___ \\| |    | |  / _ \\| | | | | | | |  | |  \n"
    "   ___) | |___ | | / ___ \\ |_| | |_| | |  | |  \n"
    "  |____/ \\____|___|/_/   \\_\\___/|____/___| |_|  "
)

CORE_COMMANDS: tuple[tuple[str, str, str], ...] = (
    ("0", "batch", "One-step folder / archive / multi-file audit -> consolidated XLSX + HTML + PDF"),
    ("1", "scan", "Audit directory, script, manuscript, .xlsx/.csv, or .zip/.tar.gz archive(s)"),
    ("2", "export-pack", "Compile round-trip-verified native XLSX ledger + HTML + PDF report"),
    ("3", "precheck", "Fast editorial pre-submission gate (PASS / HOLD_FOR_REVIEW / BLOCK_P0)"),
    ("4", "profile", "Run 0.05s repository discipline DNA auto-profiler"),
)

SHELL_COMMANDS: tuple[str, ...] = (
    "batch",
    "scan",
    "export-pack",
    "precheck",
    "profile",
    "files",
    "ls",
    "cd",
    "pwd",
    "help",
    "menu",
    "clear",
    "cls",
    "exit",
    "quit",
)

COMMAND_FLAGS: dict[str, tuple[str, ...]] = {
    "batch": ("--out-dir", "--lang", "--mode", "--profiles"),
    "scan": (
        "--mode",
        "--profiles",
        "--export-dir",
        "--out",
        "--sarif",
        "--fail-on",
        "--contract",
        "--rules",
        "--include-tests",
        "--no-recursive",
        "--json",
    ),
    "export-pack": (
        "--xlsx",
        "--pdf",
        "--html",
        "--lang",
        "--mode",
        "--profiles",
        "--export-slots",
        "--import-slots",
    ),
    "precheck": (
        "--profiles",
        "--mode",
        "--contract",
        "--out",
        "--sarif",
        "--include-tests",
        "--no-recursive",
        "--json",
    ),
    "profile": ("--include-tests", "--no-recursive"),
}

FLAG_VALUE_CHOICES: dict[str, tuple[str, ...]] = {
    "--mode": ("standard", "fast-gate", "strict-ci", "full"),
    "--lang": ("en", "zh", "both"),
    "--fail-on": ("CRITICAL", "HIGH", "MEDIUM", "LOW", "ANY"),
    "--profiles": (
        "auto",
        "clinical",
        "materials_chem",
        "omics_bio",
        "geo_env_ts",
        "neuro_psych_econ",
        "ai_cv_nlp",
        "physics_compmath",
    ),
}


def _enable_windows_vt_mode() -> bool:
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def _supports_utf8(out: TextIO) -> bool:
    enc = (getattr(out, "encoding", None) or "").lower()
    return "utf" in enc


def _supports_ansi(out: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if not hasattr(out, "isatty") or not out.isatty():
        return False
    return _enable_windows_vt_mode()


def strip_dragged_quotes(raw_path: str) -> str:
    """Clean file/folder path pasted or dragged from Windows Explorer / PowerShell / macOS Finder."""
    s = raw_path.strip()
    if s.startswith("& "):
        s = s[2:].strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if s.lower().startswith("file://"):
        parsed = urlparse(s)
        raw_p = unquote(parsed.path or "")
        if re.match(r"^/[A-Za-z]:/", raw_p):
            raw_p = raw_p[1:]
        if raw_p:
            s = raw_p
    return s


def split_console_tokens(line: str) -> list[str]:
    """Split a console command line while preserving Windows backslashes inside paths."""
    s = line.strip()
    if not s:
        return []
    has_win_drive = bool(re.search(r"[A-Za-z]:\\", s) or s.startswith("\\\\"))
    use_posix = (os.name != "nt") and not has_win_drive
    try:
        return [strip_dragged_quotes(tok) for tok in shlex.split(s, posix=use_posix)]
    except ValueError:
        return [strip_dragged_quotes(tok) for tok in s.split()]


def parse_dragged_paths(raw_line: str) -> list[Path]:
    """Parse 1..N dragged file/folder/archive paths across Windows, PowerShell, macOS, and Linux."""
    s = raw_line.strip()
    if not s:
        return []
    if s.startswith("& "):
        s = s[2:].strip()

    # Fast check: single unquoted or single-quoted path containing spaces
    single_clean = strip_dragged_quotes(s)
    if single_clean:
        p_single = Path(os.path.expanduser(single_clean))
        if p_single.exists():
            return [p_single]

    tokens = split_console_tokens(s)
    if not tokens:
        return []
    resolved: list[Path] = []
    for tok in tokens:
        if not tok:
            continue
        p = Path(os.path.expanduser(strip_dragged_quotes(tok)))
        if not p.exists():
            return []
        resolved.append(p)
    return resolved


def _derive_batch_stem_and_outdir(
    targets: Sequence[Path], out_dir: str | Path | None
) -> tuple[str, Path]:
    raw_name = targets[0].name
    low = raw_name.lower()
    for ext in (".tar.gz", ".tar.bz2", ".tar.xz", ".zip", ".tar", ".tgz", ".tbz2", ".txz"):
        if low.endswith(ext):
            raw_name = raw_name[: -len(ext)]
            break
    else:
        if targets[0].is_file():
            raw_name = targets[0].stem
    clean_stem = re.sub(r"[^A-Za-z0-9._\u4e00-\u9fff-]+", "_", raw_name).strip("_") or "SciAudit_Batch"
    if len(targets) > 1:
        clean_stem = f"{clean_stem}_plus_{len(targets) - 1}_items"

    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        return clean_stem, dest

    for base_cand in (Path.cwd(), targets[0].resolve().parent, Path(tempfile.gettempdir())):
        try:
            cand = base_cand / "SciAudit_Reports" / clean_stem
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return clean_stem, cand
        except OSError:
            continue
    fallback = Path(tempfile.mkdtemp(prefix="sciaudit_reports_"))
    return clean_stem, fallback


def run_drop_batch_export(
    targets: Sequence[str | Path],
    *,
    out_dir: str | Path | None = None,
    lang: str = "both",
    mode: str = "standard",
    profiles: str = "auto",
    out_stream: TextIO | None = None,
) -> dict[str, Any]:
    """Audit 1..N dropped folders/archives/files once and emit consolidated XLSX + HTML + PDF + JSON/SARIF reports."""
    from ..cli import _format_text_summary
    from .dual_track_compiler import compile_verified_dual_track_pack

    out = sys.stdout if out_stream is None else out_stream
    resolved = [Path(os.path.expanduser(strip_dragged_quotes(str(t)))) for t in targets]
    stem, dest_dir = _derive_batch_stem_and_outdir(resolved, out_dir)

    out.write(
        f"\n[{CODENAME} v{VERSION}] Scanning {len(resolved)} target(s) (auto-unpacking nested archives)...\n"
    )
    out.flush()

    rep = audit_targets(
        resolved,
        profiles=profiles,
        mode=mode,
    )
    rep_dict = rep.to_dict()
    out.write(_format_text_summary(rep_dict) + "\n")

    scan_json_p = dest_dir / f"{stem}_Scan_Report.json"
    scan_sarif_p = dest_dir / f"{stem}_Scan_Report.sarif"
    scan_json_p.write_text(rep.to_json(indent=2), encoding="utf-8")
    scan_sarif_p.write_text(rep.to_sarif(indent=2), encoding="utf-8")

    lang_norm = lang.strip().lower()
    langs_to_build = ("zh", "en") if lang_norm == "both" else (lang_norm,)
    generated_files: dict[str, str] = {
        "output_dir": str(dest_dir),
        "scan_json": str(scan_json_p),
        "scan_sarif": str(scan_sarif_p),
    }
    proofs: dict[str, Any] = {}
    for lg in langs_to_build:
        suf = lg.upper()
        x_p = dest_dir / f"{stem}_Total_Ledger_{suf}.xlsx"
        p_p = dest_dir / f"{stem}_Technical_Dossier_{suf}.pdf"
        h_p = dest_dir / f"{stem}_Verification_Report_{suf}.html"
        pack_res = compile_verified_dual_track_pack(
            resolved,
            out_xlsx=x_p,
            out_pdf=p_p,
            report=rep,
            profiles=profiles,
            mode=mode,
            lang=lg,
            html_intermediate_path=h_p,
        )
        generated_files[f"ledger_xlsx_{lg}"] = str(x_p)
        generated_files[f"report_html_{lg}"] = str(h_p)
        generated_files[f"dossier_pdf_{lg}"] = str(p_p)
        proofs[lg] = pack_res["proof"]

    any_proof = next(iter(proofs.values()))
    out.write(
        "\n  [CONSOLIDATED NATIVE REPORTS EXPORTED]\n"
        f"  Output Folder   : {dest_dir}\n"
        f"  3-Way Verified  : {any_proof['findings_verified_3way']} consolidated findings "
        f"(CatA={any_proof['category_a_verified']}, CatB={any_proof['category_b_verified']}, CatC={any_proof['category_c_verified']})\n"
    )
    for k_lbl, key_id in (
        ("Total XLSX (ZH)", "ledger_xlsx_zh"),
        ("Total XLSX (EN)", "ledger_xlsx_en"),
        ("Report HTML(ZH)", "report_html_zh"),
        ("Report HTML(EN)", "report_html_en"),
        ("Dossier PDF(ZH)", "dossier_pdf_zh"),
        ("Dossier PDF(EN)", "dossier_pdf_en"),
        ("Structured JSON", "scan_json"),
        ("SARIF 2.1.0    ", "scan_sarif"),
    ):
        if key_id in generated_files:
            out.write(f"  {k_lbl} : {generated_files[key_id]}\n")
    out.flush()
    return {"report": rep, "files": generated_files, "proofs": proofs}


def _complete_filesystem_paths(prefix: str, *, dirs_only: bool = False) -> list[str]:
    clean = strip_dragged_quotes(prefix)
    sep = os.sep
    if not clean:
        base_dir = Path.cwd()
        typed_dir = ""
        stem_pref = ""
    else:
        expanded = os.path.expanduser(clean)
        if expanded.endswith(("/", "\\")):
            base_dir = Path(expanded)
            typed_dir = clean
            stem_pref = ""
        else:
            p_obj = Path(expanded)
            if p_obj.parent != Path(".") or clean.startswith(("./", ".\\")):
                base_dir = p_obj.parent
                idx = max(clean.rfind("/"), clean.rfind("\\"))
                typed_dir = clean[: idx + 1] if idx >= 0 else ""
                stem_pref = p_obj.name
            else:
                base_dir = Path.cwd()
                typed_dir = ""
                stem_pref = clean

    if not base_dir.is_dir():
        return []

    matches: list[str] = []
    low_pref = stem_pref.lower()
    try:
        entries = sorted(base_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return []

    for ent in entries:
        if ent.name.startswith(".") and not stem_pref.startswith("."):
            continue
        if dirs_only and not ent.is_dir():
            continue
        if ent.name.lower().startswith(low_pref):
            cand = f"{typed_dir}{ent.name}"
            if ent.is_dir():
                cand += "/" if "/" in clean or os.name != "nt" else sep
            if " " in cand:
                cand = f'"{cand}"'
            matches.append(cand)
    return matches[:60]


def complete_line_candidates(line_buffer: str) -> tuple[str, list[str]]:
    """Compute `( static_prefix, matching_token_candidates )` for the current input line."""
    if not line_buffer or line_buffer.isspace():
        return "", list(SHELL_COMMANDS)

    ends_with_space = line_buffer[-1].isspace()
    if ends_with_space:
        prefix_part = line_buffer
        curr_tok = ""
        prior_tokens = split_console_tokens(line_buffer)
    else:
        idx = max(line_buffer.rfind(" "), line_buffer.rfind("\t"))
        if idx < 0:
            prefix_part = ""
            curr_tok = line_buffer
            prior_tokens = []
        else:
            prefix_part = line_buffer[: idx + 1]
            curr_tok = line_buffer[idx + 1 :]
            prior_tokens = split_console_tokens(line_buffer[:idx])

    if not prior_tokens:
        if curr_tok.startswith((".", "/", "\\", "~")) or (len(curr_tok) >= 2 and curr_tok[1] == ":"):
            return prefix_part, _complete_filesystem_paths(curr_tok)
        low = curr_tok.lower()
        cands = [cmd for cmd in SHELL_COMMANDS if cmd.startswith(low)]
        return prefix_part, cands

    cmd0 = prior_tokens[0].lower()
    num_map = {num: name for num, name, _ in CORE_COMMANDS}
    cmd0 = num_map.get(cmd0, cmd0)

    if cmd0 == "help":
        low = curr_tok.lower()
        return prefix_part, [c for _, c, _ in CORE_COMMANDS if c.startswith(low)]

    if cmd0 == "cd":
        return prefix_part, _complete_filesystem_paths(curr_tok, dirs_only=True)

    prev_tok = prior_tokens[-1]
    if prev_tok in FLAG_VALUE_CHOICES and not curr_tok.startswith("-"):
        low = curr_tok.lower()
        opts = ("en", "zh", "both") if (cmd0 == "batch" and prev_tok == "--lang") else FLAG_VALUE_CHOICES[prev_tok]
        return prefix_part, [v for v in opts if v.lower().startswith(low)]

    if curr_tok.startswith("-"):
        flags = COMMAND_FLAGS.get(cmd0, ())
        return prefix_part, [f for f in flags if f.startswith(curr_tok.lower())]

    path_cands = _complete_filesystem_paths(curr_tok)
    if not curr_tok and cmd0 in COMMAND_FLAGS and len(prior_tokens) >= 2:
        used = set(prior_tokens[1:])
        rem_flags = [f for f in COMMAND_FLAGS[cmd0] if f not in used]
        return prefix_part, path_cands + rem_flags
    return prefix_part, path_cands


def format_retro_banner(*, use_utf8: bool = True, use_ansi: bool = False) -> str:
    art = _UNICODE_BANNER if use_utf8 else _ASCII_FALLBACK_BANNER
    c_em = "\033[1;32m" if use_ansi else ""
    c_cy = "\033[36m" if use_ansi else ""
    c_dm = "\033[90m" if use_ansi else ""
    c_bd = "\033[1;37m" if use_ansi else ""
    c_rs = "\033[0m" if use_ansi else ""

    rule = "=" * 76
    lines = [
        f"{c_dm}{rule}{c_rs}",
        f"{c_em}{art}{c_rs}",
        f"  {c_bd}{CODENAME} v{VERSION}{c_rs}  {c_cy}[AIR-GAPPED · STDLIB+NUMPY · ZERO-DRIFT COMPILER]{c_rs}",
        f"  {c_dm}Working Dir: {Path.cwd()}{c_rs}",
        f"  {c_em}DROP & GO:{c_rs} Drag ANY folder, .zip/.tar.gz, or multiple files here + Enter!",
        f"{c_dm}{rule}{c_rs}",
        f"  {c_bd}COMMAND DIRECTORY{c_rs} {c_dm}(Drag paths directly, type [0-4] wizard, or command + TAB){c_rs}",
    ]
    for num, name, desc in CORE_COMMANDS:
        lines.append(f"   {c_em}[{num}]{c_rs} {c_bd}{name:<13}{c_rs} {desc}")
    lines.append(
        f"   {c_cy}[*]{c_rs} {c_bd}{'files / cd':<13}{c_rs} List auditable files in current folder / change folder"
    )
    lines.append(
        f"   {c_cy}[*]{c_rs} {c_bd}{'help / exit':<13}{c_rs} Show command flags (`help export-pack`) / quit console"
    )
    lines.append(f"{c_dm}{rule}{c_rs}")
    return "\n".join(lines)


def _read_line_windows_msvcrt(prompt: str, history: list[str], out: TextIO) -> str:
    """Interactive Windows console reader with live `TAB` cycling and history arrows."""
    import msvcrt

    out.write(prompt)
    out.flush()
    buf = ""
    tab_base: str | None = None
    tab_cands: list[str] = []
    tab_prefix = ""
    tab_idx = -1
    hist_idx = len(history)
    rendered_len = 0

    def _redraw(new_buf: str) -> None:
        nonlocal buf, rendered_len
        clear_len = max(rendered_len, len(buf), len(new_buf))
        out.write("\r" + prompt + new_buf + (" " * max(0, clear_len - len(new_buf))))
        out.write("\r" + prompt + new_buf)
        out.flush()
        buf = new_buf
        rendered_len = len(new_buf)

    while True:
        ch = msvcrt.getwch()  # type: ignore[attr-defined]
        if ch in ("\r", "\n"):
            out.write("\n")
            out.flush()
            return buf
        if ch == "\x03":
            out.write("^C\n")
            out.flush()
            raise KeyboardInterrupt
        if ch in ("\x04", "\x1a"):
            out.write("\n")
            out.flush()
            raise EOFError
        if ch == "\t":
            if tab_base is None:
                tab_base = buf
                tab_prefix, tab_cands = complete_line_candidates(tab_base)
                tab_idx = 0
            elif tab_cands:
                tab_idx = (tab_idx + 1) % len(tab_cands)
            if tab_cands:
                suffix = " " if len(tab_cands) == 1 and not tab_cands[0].endswith(("/", "\\", '"')) else ""
                _redraw(tab_prefix + tab_cands[tab_idx] + suffix)
            continue

        tab_base = None
        tab_cands = []
        tab_idx = -1

        if ch in ("\x00", "\xe0"):
            key2 = msvcrt.getwch()  # type: ignore[attr-defined]
            if key2 == "H" and history:
                hist_idx = max(0, hist_idx - 1)
                _redraw(history[hist_idx])
            elif key2 == "P":
                if hist_idx < len(history) - 1:
                    hist_idx += 1
                    _redraw(history[hist_idx])
                else:
                    hist_idx = len(history)
                    _redraw("")
            continue

        if ch == "\x08":
            if buf:
                _redraw(buf[:-1])
            continue

        if ch >= " ":
            _redraw(buf + ch)


def _setup_posix_readline() -> object | None:
    try:
        import readline
    except ImportError:
        return None

    state_cache: dict[str, Any] = {"line": "", "cands": []}

    def _completer(text: str, state: int) -> str | None:
        line = readline.get_line_buffer()
        end = readline.get_endidx()
        active = line[:end]
        if state == 0:
            _, raw_cands = complete_line_candidates(active)
            state_cache["cands"] = [
                c + (" " if len(raw_cands) == 1 and not c.endswith(("/", "\\")) else "")
                for c in raw_cands
            ]
        cands = state_cache["cands"]
        return cands[state] if state < len(cands) else None

    readline.set_completer_delims(" \t\n")
    readline.set_completer(_completer)
    doc = getattr(readline, "__doc__", "") or ""
    if "libedit" in doc.lower():
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")
    return readline


def _list_current_files(out: TextIO) -> None:
    auditable_exts = {
        ".xlsx", ".csv", ".tsv", ".pdf", ".xml", ".nxml", ".jats",
        ".docx", ".html", ".py", ".r", ".rmd", ".m", ".do", ".js", ".ts",
        ".ipynb", ".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz",
    }
    out.write(f"Current Directory: {Path.cwd()}\n")
    entries = sorted(Path.cwd().iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    shown = 0
    for ent in entries:
        if ent.name.startswith("."):
            continue
        if ent.is_dir():
            out.write(f"  [DIR]  {ent.name}/\n")
            shown += 1
        elif ent.suffix.lower() in auditable_exts:
            out.write(f"  [FILE] {ent.name} ({ent.stat().st_size:,} B)\n")
            shown += 1
        if shown >= 40:
            out.write("  ... (more entries omitted)\n")
            break
    if shown == 0:
        out.write("  (No auditable files or subfolders in current directory)\n")


def _run_guided_wizard(
    cmd_name: str,
    read_fn: Callable[[str], str],
    dispatch_fn: Callable[[Sequence[str]], int],
    out: TextIO,
) -> int:
    raw_tgt = read_fn(
        f"  [{cmd_name}] Drag folder, archive, or multiple files here (or press TAB): "
    ).strip()
    if not raw_tgt:
        out.write("  Cancelled.\n")
        return 0
    dropped = parse_dragged_paths(raw_tgt)
    tgt_args = [str(p) for p in dropped] if dropped else [strip_dragged_quotes(raw_tgt)]
    stem = Path(tgt_args[0]).stem or "Audit_Target"
    if len(tgt_args) > 1:
        stem = f"{stem}_plus_{len(tgt_args) - 1}_items"

    if cmd_name == "batch":
        out_d = strip_dragged_quotes(
            read_fn("  Output report folder (Enter for auto SciAudit_Reports/): ")
        )
        args = ["batch", *tgt_args]
        if out_d:
            args.extend(["--out-dir", out_d])
        return dispatch_fn(args)

    if cmd_name == "export-pack":
        lang = (
            read_fn("  Language [en = English / zh = Slot-Locked Chinese] (default: en): ")
            .strip()
            .lower()
            or "en"
        )
        if lang not in ("en", "zh"):
            lang = "en"
        suf = "_ZH" if lang == "zh" else ""
        default_xlsx = f"{stem}_Verification_Ledger{suf}.xlsx"
        default_pdf = f"{stem}_Verification_Dossier{suf}.pdf"
        default_html = f"{stem}_Verification_Report{suf}.html"
        x_in = strip_dragged_quotes(read_fn(f"  Output XLSX path (Enter for {default_xlsx}): ")) or default_xlsx
        p_in = strip_dragged_quotes(read_fn(f"  Output PDF path  (Enter for {default_pdf}): ")) or default_pdf
        h_in = strip_dragged_quotes(read_fn(f"  Output HTML path (Enter for {default_html}): ")) or default_html
        return dispatch_fn(
            ["export-pack", *tgt_args, "--xlsx", x_in, "--pdf", p_in, "--html", h_in, "--lang", lang]
        )

    return dispatch_fn([cmd_name, *tgt_args])


def run_interactive_console(
    dispatch_fn: Callable[[Sequence[str]], int],
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    initial_targets: Sequence[str | Path] | None = None,
) -> int:
    """Launch the interactive SciAudit retro console REPL (with zero-command drag-and-drop export)."""
    inp = sys.stdin if in_stream is None else in_stream
    out = sys.stdout if out_stream is None else out_stream
    is_tty = bool(hasattr(inp, "isatty") and inp.isatty() and hasattr(out, "isatty") and out.isatty())
    use_utf8 = _supports_utf8(out)
    use_ansi = _supports_ansi(out) if is_tty else False

    if is_tty and os.name != "nt":
        _setup_posix_readline()

    out.write(format_retro_banner(use_utf8=use_utf8, use_ansi=use_ansi) + "\n")
    out.flush()

    if initial_targets:
        valid_init = [Path(os.path.expanduser(strip_dragged_quotes(str(t)))) for t in initial_targets]
        valid_init = [p for p in valid_init if p.exists()]
        if valid_init:
            try:
                run_drop_batch_export(valid_init, out_stream=out)
            except Exception as exc:
                out.write(f"Error processing dropped items: {exc}\n")

    history: list[str] = []
    num_to_cmd = {num: name for num, name, _ in CORE_COMMANDS}
    known_cmds = set(SHELL_COMMANDS) | set(num_to_cmd.keys()) | {"?", "dir", "q"}
    prompt_str = "\033[1;32msciaudit>\033[0m " if use_ansi else "sciaudit> "

    def _read_input(p_txt: str) -> str:
        if is_tty and os.name == "nt" and in_stream is None:
            return _read_line_windows_msvcrt(p_txt, history, out)
        if is_tty and in_stream is None:
            return input(p_txt)
        out.write(p_txt)
        out.flush()
        line = inp.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")

    while True:
        try:
            raw_line = _read_input(prompt_str)
        except KeyboardInterrupt:
            out.write("\n  (Type 'exit' or 'quit' to close console)\n")
            continue
        except EOFError:
            out.write("\nExiting SciAudit console.\n")
            return 0

        stripped = raw_line.strip()
        if not stripped:
            continue
        if not history or history[-1] != stripped:
            history.append(stripped)

        tokens = split_console_tokens(stripped)
        if not tokens:
            continue

        head = tokens[0].lower()

        # Zero-Command Drag-and-Drop: user dragged 1 folder, 1 archive, or N files directly onto `sciaudit>`!
        if head not in known_cmds:
            dropped_paths = parse_dragged_paths(stripped)
            if dropped_paths:
                try:
                    run_drop_batch_export(dropped_paths, out_stream=out)
                except Exception as exc:
                    out.write(f"Error: {exc}\n")
                continue

        if head in ("exit", "quit", "q"):
            out.write("Exiting SciAudit console.\n")
            return 0

        if head in ("clear", "cls"):
            if is_tty:
                out.write("\033[2J\033[H" if use_ansi else "\n" * 3)
            out.write(format_retro_banner(use_utf8=use_utf8, use_ansi=use_ansi) + "\n")
            continue

        if head in ("menu", "?", "help") and len(tokens) == 1:
            out.write(format_retro_banner(use_utf8=use_utf8, use_ansi=use_ansi) + "\n")
            continue

        if head == "help" and len(tokens) >= 2:
            sub_cmd = num_to_cmd.get(tokens[1], tokens[1])
            try:
                dispatch_fn([sub_cmd, "--help"])
            except SystemExit:
                pass
            continue

        if head in ("pwd",):
            out.write(f"{Path.cwd()}\n")
            continue

        if head in ("ls", "dir", "files"):
            _list_current_files(out)
            continue

        if head == "cd":
            dest = Path(os.path.expanduser(tokens[1])) if len(tokens) >= 2 else Path.home()
            try:
                os.chdir(dest)
                out.write(f"Working Dir -> {Path.cwd()}\n")
            except OSError as exc:
                out.write(f"Error: {exc}\n")
            continue

        mapped_cmd = num_to_cmd.get(head, head)
        if mapped_cmd in {c for _, c, _ in CORE_COMMANDS} and len(tokens) == 1:
            try:
                _run_guided_wizard(mapped_cmd, _read_input, dispatch_fn, out)
            except (KeyboardInterrupt, EOFError):
                out.write("\n  Wizard cancelled.\n")
            except SystemExit:
                pass
            continue

        if head in num_to_cmd:
            tokens[0] = num_to_cmd[head]
        try:
            dispatch_fn(tokens)
        except SystemExit:
            pass
        except Exception as exc:
            out.write(f"Error: {exc}\n")
