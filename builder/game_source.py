# orbitals-ps5-recomp — Unified game dump resolver (folder, .nup, .nx, .xci, .nsp, .zip, .tar*, .7z).
# SPDX-License-Identifier: GPL-3.0-or-later
"""Accept either an extracted game dump folder OR a single container/archive file."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from builder.progress_detail import make_nup_progress

NUP_SUFFIXES: tuple[str, ...] = (".nup", ".nx")
ENCRYPTED_SWITCH_SUFFIXES: tuple[str, ...] = (".xci", ".nsp")
ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".zip",
    ".7z",
    ".tar",
    ".tgz",
    ".tar.gz",
    ".tar.xz",
    ".txz",
    ".tar.bz2",
    ".tbz2",
)
SUPPORTED_FILE_SUFFIXES: tuple[str, ...] = (
    NUP_SUFFIXES + ENCRYPTED_SWITCH_SUFFIXES + ARCHIVE_SUFFIXES
)

EXEFS_REQUIRED: tuple[str, ...] = ("main", "sdk", "rtld", "main.npdm")
EXTRACT_STAMP = ".orbitals_extract_stamp.json"


def _normalized_suffix(path: Path) -> str:
    name = path.name.lower()
    for multi in (".tar.gz", ".tar.xz", ".tar.bz2"):
        if name.endswith(multi):
            return multi
    return path.suffix.lower()


def is_supported_game_file(path: Path) -> bool:
    """Return True if *path* has a supported container or archive extension."""
    return _normalized_suffix(path) in SUPPORTED_FILE_SUFFIXES


def _is_exefs_dir(d: Path, *, allow_missing: bool = False) -> bool:
    if allow_missing and d.is_symlink() and not d.is_dir():
        return False
    for name in EXEFS_REQUIRED:
        path = d / name
        try:
            info = path.stat()
        except FileNotFoundError:
            if allow_missing and not path.is_symlink():
                continue
            return False
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            return False
    return True


def _update_version_key(path: Path) -> tuple[tuple[int, ...], str]:
    parts = path.name.lower().removeprefix("v").split(".")
    numbers = tuple(map(int, parts)) if all(part.isdecimal() for part in parts) else ()
    return numbers, path.name


def _latest_update(directory: Path, depth: int, max_depth: int) -> Path | None:
    if depth and directory.name == "base" and depth < max_depth:
        updates = directory.parent / "updates"
    elif depth and directory.parent.name == "updates":
        updates = directory.parent
    elif depth + 2 <= max_depth:
        updates = directory / "updates"
    else:
        return None
    try:
        return max(
            (p for p in updates.iterdir() if _is_exefs_dir(p / "exefs")),
            key=_update_version_key,
            default=None,
        )
    except OSError:
        return None


def locate_extracted_dump(root: Path, max_depth: int = 3) -> Path | None:
    """Find a directory containing ``exefs/{main,sdk,rtld,main.npdm}`` under *root*.

    Prioritizes ``updates/<highest_version>/exefs`` over ``base/exefs`` when both exist.
    """
    if not root.is_dir():
        return None
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        cur, depth = queue.pop(0)
        is_dump = _is_exefs_dir(cur / "exefs")
        if depth == 0 or is_dump:
            latest = _latest_update(cur, depth, max_depth)
            if latest is not None:
                return latest
        if is_dump:
            return cur
        if depth >= max_depth:
            continue
        try:
            children = sorted(p for p in cur.iterdir() if p.is_dir())
        except OSError:
            continue
        queue.extend((child, depth + 1) for child in children)
    return None


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            member_path = (dest_resolved / info.filename).resolve()
            if dest_resolved != member_path and dest_resolved not in member_path.parents:
                raise ValueError(f"Unsafe zip member path outside target directory: {info.filename}")
        zf.extractall(dest_resolved)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            if dest_resolved != member_path and dest_resolved not in member_path.parents:
                raise ValueError(f"Unsafe tar member path outside target directory: {member.name}")
        try:
            tf.extractall(dest_resolved, filter="data")
        except TypeError:
            tf.extractall(dest_resolved)


def _extract_7z(archive: Path, dest: Path) -> None:
    seven_zip = shutil.which("7z") or shutil.which("7zz")
    if not seven_zip:
        raise RuntimeError(
            "7z/7zz is required to unpack .7z game archives. Install p7zip/7zip or unpack the folder first."
        )
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([seven_zip, "x", "-y", f"-o{dest}", str(archive)], check=True)


def _stamp_for(source: Path) -> dict[str, object]:
    st = source.stat()
    return {
        "source": str(source.resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def _extract_inventory(
    root: Path, expected: dict[str, int | str | None] | None = None
) -> dict[str, int | str | None]:
    """Record regular-file sizes and literal link targets across the extraction."""
    inventory: dict[str, int | str | None] = {}
    pending = list(root.iterdir())
    while pending:
        path = pending.pop()
        name = path.relative_to(root).as_posix()
        if name == EXTRACT_STAMP or (expected is not None and name not in expected):
            continue
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            inventory[name] = os.readlink(path)
        elif stat.S_ISREG(info.st_mode):
            inventory[name] = info.st_size
        elif stat.S_ISDIR(info.st_mode):
            inventory[name] = None
            pending.extend(path.iterdir())
    return inventory


def _default_keys_path(explicit: Path | None) -> Path | None:
    if explicit is not None and explicit.is_file():
        return explicit
    candidate = Path.home() / ".switch" / "prod.keys"
    if candidate.is_file():
        return candidate
    return None


def resolve_game_source(
    source: Path,
    *,
    work_dir: Path,
    upstream_root: Path | None = None,
    keys_path: Path | None = None,
    allow_partial_upload: bool = False,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Resolve a user-supplied folder OR file into an extracted game directory with ``exefs/``.

    Supported inputs:
    - Directory containing ``exefs/`` + ``romfs/`` (directly or nested up to 3 levels), or a
      directory containing a single supported container file (``.nup``/``.nx``/``.xci``/``.nsp``).
    - Single ``.nup`` / ``.nx`` Switch 2 container (extracted via upstream ``tools/extract_nup.py``).
    - Single ``.xci`` / ``.nsp`` Switch container (extracted via upstream ``tools/extract.py`` + ``prod.keys``).
    - Compressed archive (``.zip``, ``.7z``, ``.tar``, ``.tar.gz``, ``.tgz``, ``.tar.xz``, ``.tar.bz2``).
    """

    def _log(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)

    src = source.expanduser()
    if not src.exists():
        raise FileNotFoundError(f"Game source does not exist: {src}")

    if src.is_dir():
        found = locate_extracted_dump(src)
        if found is not None:
            return found
        # A loose FTP upload may contain only part of ExeFS or the entry table.
        if allow_partial_upload and ((src / "exefs").is_dir() or (src / "ent_table.bin").is_file()):
            if _is_exefs_dir(src / "exefs", allow_missing=True):
                return src
        # Fallback: folder containing a single container file (e.g. a folder with game.nup)
        containers = sorted(
            p for p in src.iterdir() if p.is_file() and _normalized_suffix(p) in (NUP_SUFFIXES + ENCRYPTED_SWITCH_SUFFIXES)
        )
        if len(containers) == 1:
            _log(f"Found container inside folder: {containers[0].name}")
            src = containers[0]
        else:
            # Allow directories that already contain a loose RomFS or partial layout when callers
            # only need romfs/ (e.g., prompt generation or dry-run tests).
            if ((src / "romfs").is_dir() or (src / "romfs.bin").is_file()) and _is_exefs_dir(
                src / "exefs", allow_missing=True
            ):
                return src
            raise ValueError(
                f"No valid exefs/ (main, sdk, rtld, main.npdm) or supported game container found in: {src}"
            )

    if not is_supported_game_file(src):
        raise ValueError(
            f"Unsupported game file format '{src.name}'. Expected a folder or one of: "
            + ", ".join(SUPPORTED_FILE_SUFFIXES)
        )

    suffix = _normalized_suffix(src)
    safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in src.stem)[:64] or "dump"
    extract_root = work_dir / f"extracted-{safe_stem}"
    if extract_root.is_symlink():
        raise ValueError(f"Extraction cache directory is a symbolic link: {extract_root}")
    stamp_path = extract_root / EXTRACT_STAMP
    want_stamp = _stamp_for(src)

    if stamp_path.is_file():
        try:
            saved = json.loads(stamp_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("archive") == want_stamp:
                inventory = saved.get("inventory")
                if (
                    isinstance(inventory, dict) and inventory
                    and _extract_inventory(extract_root, inventory) == inventory
                ):
                    cached = locate_extracted_dump(extract_root)
                    if cached is not None and cached.relative_to(extract_root).as_posix() == saved.get("dump"):
                        _log(f"Reusing already-extracted dump in {cached}")
                        return cached
        except (OSError, ValueError):
            pass

    if extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.parent.mkdir(parents=True, exist_ok=True)

    if suffix in NUP_SUFFIXES:
        nup_mod_path = (upstream_root / "launcher" / "nup.py") if upstream_root is not None else None
        if nup_mod_path is not None and nup_mod_path.is_file():
            _log(f"Extracting Switch 2 NUP container ({src.name}) -> {extract_root} ...")
            launcher_dir = str(nup_mod_path.parent)
            if launcher_dir not in sys.path:
                sys.path.insert(0, launcher_dir)
            import nup as _nup  # type: ignore
            import nup_codec as _nup_codec  # type: ignore

            def _get_zstd() -> Any:
                return _nup_codec.load_zstd(work_dir / "zstd_cache", lambda *_a: None)

            _nup.extract_base(src, extract_root, _get_zstd, make_nup_progress(_log) if log_cb else lambda *_a: None)
        elif upstream_root is not None and (upstream_root / "tools" / "extract_nup.py").is_file():
            extract_root.mkdir(parents=True, exist_ok=True)
            _log(f"Extracting Switch 2 container ({src.name}) -> {extract_root} ...")
            subprocess.run(
                [
                    sys.executable,
                    str(upstream_root / "tools" / "extract_nup.py"),
                    str(src),
                    "--select",
                    "latest",
                    "--out",
                    str(extract_root),
                ],
                check=True,
            )
        else:
            raise RuntimeError(
                "Bundled third_party/upstream/launcher/nup.py is required to unpack .nup/.nx containers."
            )
    elif suffix in ENCRYPTED_SWITCH_SUFFIXES:
        if upstream_root is None or not (upstream_root / "tools" / "extract.py").is_file():
            raise RuntimeError(
                "This Builder does not include the separate extractor required for .nsp/.xci files. "
                "Use your own decrypted .nup or the folder containing exefs/ and romfs/."
            )
        resolved_keys = _default_keys_path(keys_path)
        if resolved_keys is None:
            raise RuntimeError(
                "Encrypted .xci/.nsp extraction requires a user-supplied prod.keys file "
                "(~/.switch/prod.keys)."
            )
        _log(f"Extracting Switch container ({src.name}) with user keys -> {extract_root} ...")
        extract_root.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(upstream_root / "tools" / "extract.py"),
                "--base",
                str(src),
                "--keys",
                str(resolved_keys),
                "--work",
                str(extract_root),
            ],
            check=True,
        )
    elif suffix == ".zip":
        _log(f"Unpacking ZIP archive ({src.name}) -> {extract_root} ...")
        _safe_extract_zip(src, extract_root)
    elif suffix == ".7z":
        _log(f"Unpacking 7z archive ({src.name}) -> {extract_root} ...")
        _extract_7z(src, extract_root)
    else:
        _log(f"Unpacking tar archive ({src.name}) -> {extract_root} ...")
        _safe_extract_tar(src, extract_root)

    extracted = locate_extracted_dump(extract_root)
    if extracted is None:
        # Check if archive wrapped a single .nup/.nx/.xci/.nsp file
        nested = sorted(
            p
            for p in extract_root.rglob("*")
            if p.is_file() and _normalized_suffix(p) in (NUP_SUFFIXES + ENCRYPTED_SWITCH_SUFFIXES)
        )
        if len(nested) != 1:
            raise RuntimeError(
                f"Extracted '{src.name}' into {extract_root}, but no valid exefs/ (main, sdk, rtld, main.npdm) was found."
            )
        # Move the container outside the directory the extractor will replace.
        # Using the archive's stem keeps the result in the archive's own cache.
        with tempfile.TemporaryDirectory(dir=work_dir) as staging:
            container = Path(staging) / (safe_stem + nested[0].suffix)
            nested[0].rename(container)
            extracted = resolve_game_source(
                container,
                work_dir=work_dir,
                upstream_root=upstream_root,
                keys_path=keys_path,
                log_cb=log_cb,
            )

    # Required binaries must be among the package files covered by the inventory.
    package_root = extract_root.resolve()
    if any(not (extracted / "exefs" / name).resolve().is_relative_to(package_root) for name in EXEFS_REQUIRED):
        raise ValueError(f"Extracted ExeFS points outside the game package: {extracted}")
    stamp = {
        "archive": want_stamp,
        "dump": extracted.relative_to(extract_root).as_posix(),
        "inventory": _extract_inventory(extract_root),
    }
    stamp_path.write_text(json.dumps(stamp), encoding="utf-8")
    _log(f"Ready extracted dump: {extracted}")
    return extracted
