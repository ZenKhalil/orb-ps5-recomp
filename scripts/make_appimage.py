#!/usr/bin/env python3
# orbitals-ps5-recomp — PS5OrbitalsBuilder Linux AppImage packager.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage AppDir and package the versioned PS5OrbitalsBuilder Linux AppImage (zero game files/keys)."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import builder  # noqa: E402

APP_NAME = "PS5OrbitalsBuilder"
APP_VERSION = builder.__version__
DEFAULT_APPIMAGE_NAME = f"{APP_NAME}-v{APP_VERSION}-linux-x64.AppImage"
DEFAULT_APPDIR = PROJECT_ROOT / "build" / "AppDir"
DEFAULT_OUT_PATH = PROJECT_ROOT / "out" / DEFAULT_APPIMAGE_NAME

FORBIDDEN_EXTENSIONS: tuple[str, ...] = (".xci", ".nsp", ".nup", ".keys", ".pack", ".spv", ".ucas", ".utoc", ".pak", ".ffpkg")
FORBIDDEN_DIRS: frozenset[str] = frozenset({"romfs", "exefs"})
FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {"prod.keys", "title.keys", "eboot.bin", "ent_table.bin", "orbitals_shaders.pack"}
)

_LEGACY_TOKENS: tuple[str, ...] = (
    "o" "ot",
    "l" "ongshot",
    "t" "otk",
    "hy" "rule",
    "PPSA" "99198",
    "PPSA" "99199",
    "PPSA" "99200",
)
_LEGACY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in _LEGACY_TOKENS) + r")\b",
    re.IGNORECASE,
)


def _check_forbidden_relpath(rel_posix: str) -> str | None:
    parts = [p.lower() for p in Path(rel_posix).parts]
    for p in parts:
        if p in FORBIDDEN_DIRS:
            return f"forbidden directory '{p}' in {rel_posix}"
        if p == "__pycache__":
            return f"bytecode cache directory '__pycache__' in {rel_posix}"
    name_lower = Path(rel_posix).name.lower()
    if name_lower in FORBIDDEN_FILENAMES:
        return f"forbidden filename '{name_lower}' in {rel_posix}"
    if any(name_lower.endswith(ext) for ext in FORBIDDEN_EXTENSIONS):
        return f"forbidden extension in {rel_posix}"
    if name_lower.endswith((".pyc", ".pyo")):
        return f"bytecode file '{name_lower}' in {rel_posix}"
    return None


def assert_appdir_clean(appdir: Path) -> None:
    """Abort immediately if any game dump, key file, bytecode, or legacy token exists in *appdir*."""
    for root, dirnames, filenames in os.walk(appdir, followlinks=False):
        cur = Path(root)
        for d in dirnames:
            rel_dir = (cur / d).relative_to(appdir).as_posix()
            if d.lower() in FORBIDDEN_DIRS:
                raise RuntimeError(f"AppDir hygiene violation: forbidden directory '{rel_dir}'")
            if d == "__pycache__":
                raise RuntimeError(f"AppDir hygiene violation: __pycache__ leaked at '{rel_dir}'")
        for fname in filenames:
            fpath = cur / fname
            rel = fpath.relative_to(appdir).as_posix()
            reason = _check_forbidden_relpath(rel)
            if reason is not None:
                raise RuntimeError(f"AppDir hygiene violation: {reason}")
            if fpath.is_file() and not fpath.is_symlink() and "third_party/upstream/" not in rel:
                try:
                    text = fpath.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                match = _LEGACY_PATTERN.search(text)
                if match is not None:
                    raise RuntimeError(
                        f"AppDir hygiene violation: legacy token '{match.group(0)}' in {rel}"
                    )


def _file_sha256(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while chunk := fp.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _copy_clean_tree(src: Path, dst: Path) -> None:
    shutil.copytree(
        src,
        dst,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def _write_apprun(appdir: Path) -> Path:
    apprun = appdir / "AppRun"
    apprun.write_text(
        """#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail

APPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARE_ROOT="$APPDIR/usr/share/orbitals-ps5-recomp"

export PYTHONPATH="$SHARE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
export PYTHONDONTWRITEBYTECODE=1
export ORBITALS_APPIMAGE_ROOT="$SHARE_ROOT"

if [ -z "${ORBITALS_PS5_SDK_SRC:-}" ] && [ -d "$SHARE_ROOT/third_party/ps5-sdk" ]; then
    export ORBITALS_PS5_SDK_SRC="$SHARE_ROOT/third_party/ps5-sdk"
fi

if [ "$#" -eq 0 ]; then
    exec python3 -m builder.gui
elif [ "$1" = "--gui" ]; then
    shift
    exec python3 -m builder.gui "$@"
else
    exec python3 -m builder.cli "$@"
fi
""",
        encoding="utf-8",
    )
    apprun.chmod(0o755)
    return apprun


def _write_desktop(appdir: Path) -> Path:
    desktop = appdir / f"{APP_NAME}.desktop"
    desktop.write_text(
        f"""[Desktop Entry]
Type=Application
Name={APP_NAME}
Comment=Native PS5 Fat/Slim Packager & Safe FTP Deployer for Orbitals PS5-Port (PPSA99201)
Exec=AppRun
Icon={APP_NAME}
Terminal=false
Categories=Utility;Development;
""",
        encoding="utf-8",
    )
    return desktop


def _write_icon(appdir: Path) -> Path:
    """Use the same application icon as the desktop GUI and native packages."""
    from PIL import Image

    icon_dst = appdir / f"{APP_NAME}.png"
    with Image.open(builder.BUILDER_ICON) as image:
        image.resize((256, 256), Image.Resampling.LANCZOS).save(icon_dst)
    shutil.copy2(icon_dst, appdir / ".DirIcon")
    return icon_dst


def stage_appdir(
    appdir: Path,
    bundle_sdk: bool = False,
    bundle_runtime_lib: bool = True,
) -> Path:
    """Stage clean game-free *appdir* ready for AppRun testing or appimagetool."""
    appdir = Path(appdir)
    if appdir.exists():
        shutil.rmtree(appdir)
    share_root = appdir / "usr" / "share" / "orbitals-ps5-recomp"
    share_root.mkdir(parents=True, exist_ok=True)

    for dir_name in ("builder", "scripts", "ps5"):
        _copy_clean_tree(PROJECT_ROOT / dir_name, share_root / dir_name)

    upstream_src = PROJECT_ROOT / "third_party" / "upstream"
    if upstream_src.is_dir():
        _copy_clean_tree(upstream_src, share_root / "third_party" / "upstream")

    ufs2_src = PROJECT_ROOT / "tools" / "ufs2tool"
    if ufs2_src.is_dir():
        _copy_clean_tree(ufs2_src, share_root / "tools" / "ufs2tool")

    (share_root / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "docs" / "ps5_vk_caps.json", share_root / "docs" / "ps5_vk_caps.json")
    for doc_name in ("LICENSE", "CREDITS.md", "NOTICE.txt", "README.md"):
        src_doc = PROJECT_ROOT / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, share_root / doc_name)

    if bundle_runtime_lib:
        for rel in (
            "build/runtime_ps5/liborbitals_rt_ps5.a",
            "build/nvn_ps5/libnvn_ps5.a",
        ):
            src_a = PROJECT_ROOT / rel
            if src_a.is_file():
                dst_a = share_root / rel
                dst_a.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_a, dst_a)

    if bundle_sdk:
        sdk_src = PROJECT_ROOT / "third_party" / "ps5-sdk"
        if not sdk_src.is_dir():
            raise FileNotFoundError(
                f"Cannot bundle PS5 SDK (--bundle-sdk): directory not found at {sdk_src}"
            )
        (share_root / "third_party").mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            sdk_src,
            share_root / "third_party" / "ps5-sdk",
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )

    _write_icon(appdir)
    _write_desktop(appdir)
    _write_apprun(appdir)
    assert_appdir_clean(appdir)
    return appdir


def find_appimagetool() -> Path:
    """Locate ``appimagetool`` on PATH or ``~/.local/bin/appimagetool``."""
    which = shutil.which("appimagetool")
    if which:
        return Path(which)
    local_bin = Path.home() / ".local" / "bin" / "appimagetool"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return local_bin
    raise FileNotFoundError(
        "appimagetool not found on PATH or ~/.local/bin/appimagetool."
    )


def _find_squashfs_offset(appimage_path: Path) -> int:
    proc = subprocess.run(
        [str(appimage_path), "--appimage-offset"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip().isdigit():
        return int(proc.stdout.strip())
    data = appimage_path.read_bytes()
    idx = data.find(b"hsqs")
    if idx < 0:
        raise RuntimeError(f"Could not find SquashFS superblock in {appimage_path}")
    return idx


def list_appimage_squashfs(appimage_path: Path) -> list[str]:
    """Return SquashFS member paths inside *appimage_path* via ``unsquashfs -l``."""
    unsquashfs = shutil.which("unsquashfs")
    if not unsquashfs:
        raise FileNotFoundError("unsquashfs is required to verify AppImage SquashFS hygiene.")
    offset = _find_squashfs_offset(appimage_path)
    proc = subprocess.run(
        [unsquashfs, "-o", str(offset), "-l", str(appimage_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    entries: list[str] = []
    for line in proc.stdout.splitlines():
        if line == "squashfs-root":
            continue
        if line.startswith("squashfs-root/"):
            entries.append(line[len("squashfs-root/") :])
    return entries


def _assert_squashfs_clean(appimage_path: Path) -> None:
    entries = list_appimage_squashfs(appimage_path)
    if not entries:
        raise RuntimeError(f"SquashFS listing is empty for {appimage_path}")
    for entry in entries:
        reason = _check_forbidden_relpath(entry)
        if reason is not None:
            raise RuntimeError(f"SquashFS hygiene violation inside {appimage_path}: {reason}")


def build_appimage(
    appdir: Path = DEFAULT_APPDIR,
    out_path: Path = DEFAULT_OUT_PATH,
    *,
    bundle_sdk: bool = False,
    bundle_runtime_lib: bool = True,
) -> Path:
    """Stage *appdir*, build *out_path* via ``appimagetool``, write ``.sha256``, and verify SquashFS."""
    staged = stage_appdir(
        appdir,
        bundle_sdk=bundle_sdk,
        bundle_runtime_lib=bundle_runtime_lib,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    tool = find_appimagetool()
    env = os.environ.copy()
    env["ARCH"] = "x86_64"

    cmd_direct = [str(tool), "--no-appstream", str(staged), str(out_path)]
    proc = subprocess.run(cmd_direct, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_path.is_file():
        cmd_extract = [
            str(tool),
            "--appimage-extract-and-run",
            "--no-appstream",
            str(staged),
            str(out_path),
        ]
        proc2 = subprocess.run(cmd_extract, env=env, capture_output=True, text=True, check=False)
        if proc2.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"appimagetool failed.\nDirect stderr:\n{proc.stderr}\n"
                f"Extract-and-run stderr:\n{proc2.stderr}"
            )

    out_path.chmod(0o755)
    sha_hex = _file_sha256(out_path)
    sha_path = Path(f"{out_path}.sha256")
    sha_path.write_text(f"{sha_hex}  {out_path.name}\n", encoding="utf-8")

    _assert_squashfs_clean(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage build/AppDir and build PS5OrbitalsBuilder Linux x86_64 AppImage."
    )
    parser.add_argument("--appdir", type=Path, default=DEFAULT_APPDIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--bundle-sdk", action="store_true", help="Bundle third_party/ps5-sdk inside AppDir.")
    parser.add_argument("--no-runtime-lib", action="store_true", help="Do not bundle static PS5 runtime archives.")
    parser.add_argument("--stage-only", action="store_true", help="Only stage AppDir without invoking appimagetool.")
    args = parser.parse_args(argv)

    if args.stage_only:
        staged = stage_appdir(
            args.appdir,
            bundle_sdk=args.bundle_sdk,
            bundle_runtime_lib=not args.no_runtime_lib,
        )
        print(f"[ok] Staged clean AppDir: {staged}")
        return 0

    out_path = build_appimage(
        args.appdir,
        args.out,
        bundle_sdk=args.bundle_sdk,
        bundle_runtime_lib=not args.no_runtime_lib,
    )
    sha_line = Path(f"{out_path}.sha256").read_text(encoding="utf-8").strip()
    print(f"[ok] Built AppImage: {out_path} ({out_path.stat().st_size:,} B)")
    print(f"[ok] SHA-256: {sha_line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
