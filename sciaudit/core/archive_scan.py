"""Safe Direct `.zip` Archive Extraction & Path Remapping (`sciaudit.core.archive_scan`).

Allows users and reviewers to pass an unextracted `.zip` archive (supplementary bundle,
GitHub source zip, or Source-Data archive) directly into `sciaudit scan` or
`sciaudit profile` without manual extraction, while enforcing:
  1. Zip-slip path traversal protection.
  2. Uncompressed byte-budget cap (`300 MB`) and file-count cap (`10,000` entries).
  3. Graceful handling of corrupted or password-encrypted `.zip` archives.
  4. Self-scan guard detection when an archive contains SciAudit's own source tree.
  5. Automatic unwrapping of single top-level wrapper folders and clean
     `<archive.zip>::<relative_path>` path remapping in the returned `AuditReport`.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..types import AuditReport

_MAX_ZIP_UNCOMPRESSED_BYTES = 300 * 1024 * 1024
_MAX_ZIP_ENTRIES = 10_000


def _unwrap_single_root_dir(extract_dir: Path) -> Path:
    """If `extract_dir` contains only a single directory (ignoring `__MACOSX`), descend into it."""
    entries = [p for p in extract_dir.iterdir() if p.name != "__MACOSX" and not p.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return extract_dir


def _is_sciaudit_tree(scan_root: Path) -> bool:
    pyproj = scan_root / "pyproject.toml"
    eng = scan_root / "sciaudit" / "engine.py"
    if pyproj.is_file() and eng.is_file():
        try:
            head = pyproj.read_text(encoding="utf-8", errors="ignore")[:600]
            return 'name = "sciaudit"' in head or "name = 'sciaudit'" in head
        except OSError:
            return False
    return False


def _remap_path(raw_path: str | None, scan_root: Path, zip_label: str) -> str | None:
    if not raw_path:
        return raw_path
    try:
        rel = Path(raw_path).resolve().relative_to(scan_root.resolve())
        return f"{zip_label}::{rel.as_posix()}"
    except Exception:
        return raw_path


def extract_zip_to_temp(zip_path: Path) -> tuple[Path, Path]:
    """Extract `zip_path` safely into a temporary folder, returning `(tmp_dir, scan_root)`.

    Raises `ValueError` on corrupted, password-encrypted, oversized, or path-traversing archives
    (cleaning up `tmp_dir` automatically on failure).
    """
    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile("target .zip file is corrupted or not a valid ZIP archive")

    tmp_dir = Path(tempfile.mkdtemp(prefix="sciaudit_zip_"))
    try:
        root_resolved = tmp_dir.resolve()
        total_bytes = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise ValueError(f"ZIP archive exceeds maximum entry limit ({len(infos)} > {_MAX_ZIP_ENTRIES})")
            for info in infos:
                if info.is_dir():
                    continue
                if info.flag_bits & 0x1:
                    raise ValueError(
                        f"ZIP archive entry {info.filename!r} is password-encrypted; decrypt/extract before scanning"
                    )
                total_bytes += max(0, info.file_size)
                if total_bytes > _MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError("ZIP archive exceeds 300 MB uncompressed safety limit")
                dest = (tmp_dir / info.filename).resolve()
                if root_resolved != dest and root_resolved not in dest.parents:
                    raise ValueError(f"Unsafe path traversal entry in ZIP archive: {info.filename!r}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                except RuntimeError as exc:
                    raise ValueError(f"ZIP archive is password-encrypted or unreadable ({exc})") from exc
        return tmp_dir, _unwrap_single_root_dir(tmp_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def audit_zip_archive(
    zip_path: Path,
    *,
    version: str,
    mode: str,
    t_start: float,
    audit_dir_fn: Callable[..., AuditReport],
    audit_kwargs: dict[str, Any],
) -> AuditReport:
    """Safely extract `zip_path` to a temporary directory, run full `audit_directory`, and remap paths."""
    import time

    zip_label = str(zip_path)
    try:
        tmp_dir, scan_root = extract_zip_to_temp(zip_path)
    except (zipfile.BadZipFile, ValueError, OSError, RuntimeError) as exc:
        if isinstance(exc, ValueError) and (
            "exceeds" in str(exc) or "Unsafe path traversal" in str(exc)
        ):
            raise
        return AuditReport(
            tool="sciaudit",
            version=version,
            target=zip_label,
            active_profiles=["general_ml"],
            files_scanned=[],
            files_skipped=[],
            ignored_dirs=[],
            alerts=[],
            module_runtimes_ms={},
            total_runtime_ms=(time.perf_counter() - t_start) * 1000.0,
            parse_errors=[
                {
                    "file": zip_label,
                    "stage": "read_zip_archive",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            ],
            observed_facts={"audit_mode": mode},
        )

    try:
        if _is_sciaudit_tree(scan_root):
            return AuditReport(
                tool="sciaudit",
                version=version,
                target=zip_label,
                active_profiles=["self_guard"],
                files_scanned=[],
                files_skipped=[],
                ignored_dirs=[],
                alerts=[],
                module_runtimes_ms={},
                total_runtime_ms=(time.perf_counter() - t_start) * 1000.0,
                parse_errors=[],
                profile_detection=None,
                observed_facts={
                    "audit_mode": mode,
                    "self_scan_skipped": True,
                    "reason": "Archive contains SciAudit's own analyzer source tree.",
                },
            )

        rep = audit_dir_fn(scan_root, **audit_kwargs)
        rep.target = zip_label
        rep.files_scanned = [_remap_path(f, scan_root, zip_label) or f for f in rep.files_scanned]
        rep.files_skipped = [_remap_path(f, scan_root, zip_label) or f for f in rep.files_skipped]
        rep.ignored_dirs = [_remap_path(d, scan_root, zip_label) or d for d in rep.ignored_dirs]
        for pe in rep.parse_errors:
            if pe.get("file"):
                pe["file"] = _remap_path(pe["file"], scan_root, zip_label) or pe["file"]
        for al in rep.alerts:
            al.file = _remap_path(al.file, scan_root, zip_label)
        return rep
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
