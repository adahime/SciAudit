"""Safe Direct Archive Extraction, Nested-Archive Unpacking & Multi-Target Staging (`sciaudit.core.archive_scan`).

Supports `.zip`, `.tar`, `.tar.gz`, `.tgz`, `.tar.bz2`, `.tbz2`, `.tar.xz`, and `.txz` at top-level,
nested inside directories, or nested inside outer archives (up to depth 3), as well as multi-file /
multi-folder batch staging, while enforcing:
  1. Zip-slip & tar-slip path traversal protection (skipping unsafe symlink/device entries).
  2. Uncompressed byte-budget cap (`2 GB`) and file-count cap (`50,000` entries).
  3. Graceful handling of corrupted or password-encrypted `.zip` archives.
  4. SHA-256 deduplication when a directory stores both an archive and an already-unpacked copy of a member.
  5. Self-scan guard detection when an archive contains SciAudit's own source tree.
  6. Clean `<archive>::<relative_path>` path remapping in the returned `AuditReport`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from ..profiler import is_os_or_office_temp_file, is_sciaudit_generated_artifact
from ..types import AuditReport

_MAX_ZIP_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
_MAX_ZIP_ENTRIES = 50_000

_ARCHIVE_COMPOUND_EXTS: tuple[str, ...] = (".tar.gz", ".tar.bz2", ".tar.xz")
_ARCHIVE_SIMPLE_EXTS: frozenset[str] = frozenset({".zip", ".tar", ".tgz", ".tbz2", ".txz"})
_MAX_NESTED_DIR_TAR_BYTES: int = 10 * 1024 * 1024
_DATA_BLOB_DIR_NAMES: frozenset[str] = frozenset(
    {
        "data",
        "dataset",
        "datasets",
        "raw_data",
        "weights",
        "checkpoints",
        "saved_models",
        "pretrained",
        "embeddings",
        "features",
    }
)
_SCANNABLE_INNER_EXTS: frozenset[str] = frozenset(
    {
        ".py",
        ".ipynb",
        ".r",
        ".rmd",
        ".m",
        ".do",
        ".js",
        ".ts",
        ".csv",
        ".tsv",
        ".xlsx",
        ".pdf",
        ".docx",
        ".xml",
        ".nxml",
        ".jats",
        ".html",
        ".zip",
        ".tar",
        ".tgz",
        ".gz",
    }
)


def _is_skippable_nested_data_tar(path: Path) -> bool:
    """Return True when a nested `.tar*` inside a repository directory is a large/non-code binary data bundle."""
    low_name = path.name.lower()
    if low_name.endswith(".zip") or not is_supported_archive(path):
        return False
    try:
        if path.stat().st_size > _MAX_NESTED_DIR_TAR_BYTES:
            return True
    except OSError:
        return True
    if any(part.lower() in _DATA_BLOB_DIR_NAMES for part in path.parts[:-1]):
        try:
            with tarfile.open(path, "r:*") as tf:
                inspected = 0
                for member in tf:
                    if not member.isfile():
                        continue
                    inspected += 1
                    if Path(member.name.lower()).suffix in _SCANNABLE_INNER_EXTS or is_supported_archive(member.name):
                        return False
                    if inspected >= 64:
                        break
                if inspected > 0:
                    return True
        except Exception:
            return True
    return False


def is_supported_archive(path: str | Path) -> bool:
    """Return True when `path` has a supported archive extension (`.zip` or `.tar*`)."""
    name_low = Path(path).name.lower()
    if any(name_low.endswith(ext) for ext in _ARCHIVE_COMPOUND_EXTS):
        return True
    return Path(name_low).suffix in _ARCHIVE_SIMPLE_EXTS


def _strip_archive_ext(name: str) -> str:
    low = name.lower()
    for ext in _ARCHIVE_COMPOUND_EXTS:
        if low.endswith(ext):
            return name[: -len(ext)] or "archive"
    stem = Path(name).stem
    return stem or "archive"


def _sha256_file_fast(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(131072)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _is_junk_archive_member(member_name: str) -> bool:
    parts = Path(member_name).parts
    if any(p.lower() == "__macosx" for p in parts):
        return True
    return is_os_or_office_temp_file(Path(member_name))


def _unwrap_single_root_dir(extract_dir: Path) -> Path:
    """If `extract_dir` contains only a single directory (ignoring `__MACOSX`), descend into it."""
    entries = [
        p
        for p in extract_dir.iterdir()
        if p.name.lower() != "__macosx"
        and not p.name.startswith(".")
        and not is_os_or_office_temp_file(p)
    ]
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


def _remap_path(
    raw_path: str | None,
    scan_root: Path,
    zip_label: str,
    path_remap: dict[str, str] | None = None,
) -> str | None:
    if not raw_path:
        return raw_path
    s = str(raw_path)
    if path_remap:
        direct = path_remap.get(s)
        if direct:
            return direct
        try:
            res_key = str(Path(s).resolve())
            if res_key in path_remap:
                return path_remap[res_key]
        except OSError:
            pass
    if " | " in s:
        parts = [_remap_path(p.strip(), scan_root, zip_label, path_remap) or p.strip() for p in s.split(" | ")]
        return " | ".join(parts)
    try:
        rel = Path(s).resolve().relative_to(scan_root.resolve())
        return f"{zip_label}::{rel.as_posix()}" if zip_label else rel.as_posix()
    except Exception:
        return raw_path


def _extract_single_zip(zip_path: Path, dest_dir: Path, budget: list[int]) -> list[tuple[Path, str]]:
    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile("target .zip file is corrupted or not a valid ZIP archive")
    root_resolved = dest_dir.resolve()
    extracted: list[tuple[Path, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if budget[1] + len(infos) > _MAX_ZIP_ENTRIES:
            raise ValueError(f"ZIP archive exceeds maximum entry limit ({budget[1] + len(infos)} > {_MAX_ZIP_ENTRIES})")
        for info in infos:
            if info.is_dir():
                continue
            if info.flag_bits & 0x1:
                raise ValueError(
                    f"ZIP archive entry {info.filename!r} is password-encrypted; decrypt/extract before scanning"
                )
            if _is_junk_archive_member(info.filename):
                continue
            budget[0] += max(0, info.file_size)
            budget[1] += 1
            if budget[0] > _MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Archive exceeds 2 GB uncompressed safety limit")
            dest = (dest_dir / info.filename).resolve()
            if root_resolved != dest and root_resolved not in dest.parents:
                raise ValueError(f"Unsafe path traversal entry in ZIP archive: {info.filename!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info, "r") as src_f, open(dest, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
            except RuntimeError as exc:
                raise ValueError(f"ZIP archive is password-encrypted or unreadable ({exc})") from exc
            extracted.append((dest, Path(info.filename).as_posix()))
    return extracted


def _extract_single_tar(tar_path: Path, dest_dir: Path, budget: list[int]) -> list[tuple[Path, str]]:
    root_resolved = dest_dir.resolve()
    extracted: list[tuple[Path, str]] = []
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                if budget[1] + 1 > _MAX_ZIP_ENTRIES:
                    raise ValueError(f"TAR archive exceeds maximum entry limit ({budget[1] + 1} > {_MAX_ZIP_ENTRIES})")
                if _is_junk_archive_member(m.name):
                    continue
                budget[0] += max(0, m.size)
                budget[1] += 1
                if budget[0] > _MAX_ZIP_UNCOMPRESSED_BYTES:
                    raise ValueError("Archive exceeds 2 GB uncompressed safety limit")
                rel_clean = m.name.lstrip("/\\")
                dest = (dest_dir / rel_clean).resolve()
                if root_resolved != dest and root_resolved not in dest.parents:
                    raise ValueError(f"Unsafe path traversal entry in TAR archive: {m.name!r}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(m)
                if src_f is None:
                    continue
                with src_f, open(dest, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted.append((dest, Path(rel_clean).as_posix()))
    except tarfile.TarError as exc:
        raise ValueError(f"Corrupted or unreadable TAR archive ({exc})") from exc
    return extracted


def _extract_archive_with_nested(
    archive_path: Path,
    dest_dir: Path,
    archive_label: str,
    *,
    sibling_hashes: set[str] | None = None,
    budget: list[int] | None = None,
    depth: int = 0,
    max_depth: int = 3,
    path_remap: dict[str, str] | None = None,
    nested_errors: list[dict[str, str]] | None = None,
) -> None:
    b_state = budget if budget is not None else [0, 0]
    if archive_path.name.lower().endswith(".zip"):
        items = _extract_single_zip(archive_path, dest_dir, b_state)
    else:
        items = _extract_single_tar(archive_path, dest_dir, b_state)

    seen_hashes = sibling_hashes if sibling_hashes is not None else set()
    for extracted_p, member_rel in items:
        if not extracted_p.is_file():
            continue
        if is_supported_archive(extracted_p) and depth < max_depth:
            nested_slot = extracted_p.parent / f"{_strip_archive_ext(extracted_p.name)}__nested"
            k = 2
            while nested_slot.exists():
                nested_slot = extracted_p.parent / f"{_strip_archive_ext(extracted_p.name)}__nested_{k}"
                k += 1
            nested_slot.mkdir(parents=True, exist_ok=True)
            nested_lbl = f"{archive_label}::{member_rel}"
            try:
                _extract_archive_with_nested(
                    extracted_p,
                    nested_slot,
                    nested_lbl,
                    sibling_hashes=seen_hashes,
                    budget=b_state,
                    depth=depth + 1,
                    max_depth=max_depth,
                    path_remap=path_remap,
                    nested_errors=nested_errors,
                )
            except Exception as exc:
                if nested_errors is not None:
                    nested_errors.append({"file": nested_lbl, "stage": "read_nested_archive", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                extracted_p.unlink(missing_ok=True)
            continue

        f_hash = _sha256_file_fast(extracted_p)
        if sibling_hashes is not None and f_hash in seen_hashes:
            extracted_p.unlink(missing_ok=True)
            continue
        seen_hashes.add(f_hash)
        if path_remap is not None:
            path_remap[str(extracted_p.resolve())] = f"{archive_label}::{member_rel}"


def extract_zip_to_temp(zip_path: Path) -> tuple[Path, Path]:
    """Extract `zip_path` (or `.tar*`) safely into a temporary folder, returning `(tmp_dir, scan_root)`."""
    tmp_dir, scan_root, _ = extract_archive_to_temp(zip_path)
    return tmp_dir, scan_root


def extract_archive_to_temp(
    archive_path: Path,
    *,
    label: str | None = None,
) -> tuple[Path, Path, dict[str, str]]:
    """Extract an archive (plus any nested inner archives) and return `(tmp_dir, scan_root, path_remap)`."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_arc_"))
    remap: dict[str, str] = {}
    arc_label = label if label is not None else str(archive_path)
    try:
        _extract_archive_with_nested(
            archive_path,
            tmp_dir,
            arc_label,
            sibling_hashes=None,
            path_remap=remap,
        )
        scan_root = _unwrap_single_root_dir(tmp_dir)
        # Normalize unwrapped top-level folder prefix in remap labels so `bundle.zip::paper-main/train.py` -> `bundle.zip::train.py`
        if scan_root != tmp_dir:
            wrapper_prefix = f"{arc_label}::{scan_root.relative_to(tmp_dir).as_posix()}/"
            for k_res, v_lbl in list(remap.items()):
                if v_lbl.startswith(wrapper_prefix):
                    remap[k_res] = f"{arc_label}::{v_lbl[len(wrapper_prefix):]}"
        return tmp_dir, scan_root, remap
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def has_nested_archives(files: Iterable[Path]) -> bool:
    """Return True if any discovered file inside a directory is a scannable nested archive."""
    return any(is_supported_archive(p) and not _is_skippable_nested_data_tar(p) for p in files)


def _stage_directory_into_slot(
    src_dir: Path,
    dst_dir: Path,
    label_prefix: str,
    *,
    ignore_dirs: set[str],
    recursive: bool,
    budget: list[int],
    path_remap: dict[str, str],
    parse_errors: list[dict[str, str]],
) -> None:
    src_str = str(src_dir)
    for dirpath, dirnames, filenames in os.walk(src_str, topdown=True):
        if not recursive and Path(dirpath) != src_dir:
            dirnames[:] = []
            continue
        dirnames[:] = [
            dn for dn in sorted(dirnames)
            if dn.lower() not in ignore_dirs and not dn.lower().endswith(".egg-info")
        ]
        cur_src = Path(dirpath)
        rel_dir = cur_src.relative_to(src_dir)
        cur_dst = dst_dir if rel_dir == Path(".") else (dst_dir / rel_dir)
        cur_dst.mkdir(parents=True, exist_ok=True)

        files_here = [
            cur_src / fn
            for fn in sorted(filenames)
            if not is_sciaudit_generated_artifact(cur_src / fn)
            and not is_os_or_office_temp_file(cur_src / fn)
        ]
        archives_here = [
            p for p in files_here if is_supported_archive(p) and not _is_skippable_nested_data_tar(p)
        ]
        loose_here = [
            p for p in files_here if not (is_supported_archive(p) and not _is_skippable_nested_data_tar(p))
        ]

        sibling_hashes: set[str] = set()
        for lp in loose_here:
            dst_lp = cur_dst / lp.name
            _link_or_copy(lp, dst_lp)
            rel_file = lp.relative_to(src_dir).as_posix()
            disp = f"{label_prefix}/{rel_file}" if label_prefix else str(lp)
            path_remap[str(dst_lp.resolve())] = disp
            if archives_here:
                try:
                    sibling_hashes.add(_sha256_file_fast(lp))
                except OSError:
                    pass

        for ap in archives_here:
            arc_slot = cur_dst / f"{_strip_archive_ext(ap.name)}__archive"
            k = 2
            while arc_slot.exists():
                arc_slot = cur_dst / f"{_strip_archive_ext(ap.name)}__archive_{k}"
                k += 1
            arc_slot.mkdir(parents=True, exist_ok=True)
            rel_arc = ap.relative_to(src_dir).as_posix()
            arc_disp = f"{label_prefix}/{rel_arc}" if label_prefix else str(ap)
            try:
                _extract_archive_with_nested(
                    ap,
                    arc_slot,
                    arc_disp,
                    sibling_hashes=sibling_hashes,
                    budget=budget,
                    path_remap=path_remap,
                    nested_errors=parse_errors,
                )
            except Exception as exc:
                parse_errors.append({"file": arc_disp, "stage": "read_nested_archive", "error": f"{type(exc).__name__}: {exc}"})


def stage_targets_workspace(
    targets: Sequence[str | Path],
    *,
    ignore_dirs: set[str] | None = None,
    recursive: bool = True,
) -> tuple[Path, Path, dict[str, str], list[dict[str, str]], str]:
    """Stage 1..N mixed files, folders, and archives (unpacking nested archives with SHA-256 dedup)."""
    if not targets:
        raise ValueError("At least one audit target is required.")
    resolved_targets = [Path(t) for t in targets]
    for rt in resolved_targets:
        if not rt.exists():
            raise FileNotFoundError(f"Audit target does not exist: {rt}")

    skip_set = {d.lower() for d in (ignore_dirs or set())}
    tmp_dir = Path(tempfile.mkdtemp(prefix="verify_stage_"))
    path_remap: dict[str, str] = {}
    parse_errors: list[dict[str, str]] = []
    budget = [0, 0]
    multi = len(resolved_targets) > 1

    try:
        for idx, rt in enumerate(resolved_targets, start=1):
            slot_name = f"{idx:03d}_{_strip_archive_ext(rt.name)}" if multi else ""
            slot_dir = (tmp_dir / slot_name) if multi else tmp_dir
            slot_dir.mkdir(parents=True, exist_ok=True)
            if rt.is_dir():
                lbl_pref = str(rt).rstrip("/\\")
                _stage_directory_into_slot(
                    rt,
                    slot_dir,
                    lbl_pref,
                    ignore_dirs=skip_set,
                    recursive=recursive,
                    budget=budget,
                    path_remap=path_remap,
                    parse_errors=parse_errors,
                )
            elif is_supported_archive(rt):
                try:
                    _extract_archive_with_nested(
                        rt,
                        slot_dir,
                        str(rt),
                        sibling_hashes=None,
                        budget=budget,
                        path_remap=path_remap,
                        nested_errors=parse_errors,
                    )
                except Exception as exc:
                    if not multi and isinstance(exc, ValueError) and (
                        "exceeds" in str(exc) or "Unsafe path traversal" in str(exc)
                    ):
                        raise
                    parse_errors.append({"file": str(rt), "stage": "read_zip_archive", "error": f"{type(exc).__name__}: {exc}"})
            else:
                dst_fp = slot_dir / rt.name
                _link_or_copy(rt, dst_fp)
                path_remap[str(dst_fp.resolve())] = str(rt)

        if not multi:
            target_label = str(resolved_targets[0])
        else:
            first_name = resolved_targets[0].name or str(resolved_targets[0])
            target_label = f"{first_name} (+{len(resolved_targets) - 1} items)"
        return tmp_dir, tmp_dir, path_remap, parse_errors, target_label
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def remap_audit_report(
    rep: AuditReport,
    *,
    scan_root: Path,
    target_label: str,
    path_remap: dict[str, str] | None = None,
    extra_errors: Sequence[dict[str, str]] | None = None,
) -> AuditReport:
    """Remap all staged filesystem paths inside `rep` back to user-facing archive/source paths."""
    rep.target = target_label
    rep.files_scanned = [_remap_path(f, scan_root, target_label, path_remap) or f for f in rep.files_scanned]
    rep.files_skipped = [_remap_path(f, scan_root, target_label, path_remap) or f for f in rep.files_skipped]
    rep.ignored_dirs = [_remap_path(d, scan_root, target_label, path_remap) or d for d in rep.ignored_dirs]
    for pe in rep.parse_errors:
        if pe.get("file"):
            pe["file"] = _remap_path(pe["file"], scan_root, target_label, path_remap) or pe["file"]
    if extra_errors:
        rep.parse_errors.extend(extra_errors)
    for al in rep.alerts:
        al.file = _remap_path(al.file, scan_root, target_label, path_remap)
    return rep


def audit_zip_archive(
    zip_path: Path,
    *,
    version: str,
    mode: str,
    t_start: float,
    audit_dir_fn: Callable[..., AuditReport],
    audit_kwargs: dict[str, Any],
) -> AuditReport:
    """Safely extract `zip_path` (or `.tar*`) to a temporary directory, run `audit_directory`, and remap paths."""
    import time

    zip_label = str(zip_path)
    try:
        tmp_dir, scan_root, path_remap = extract_archive_to_temp(zip_path, label=zip_label)
    except (zipfile.BadZipFile, tarfile.TarError, ValueError, OSError, RuntimeError) as exc:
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

        kw = dict(audit_kwargs)
        kw["_already_staged"] = True
        rep = audit_dir_fn(scan_root, **kw)
        return remap_audit_report(rep, scan_root=scan_root, target_label=zip_label, path_remap=path_remap)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
