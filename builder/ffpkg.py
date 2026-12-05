# orbitals-ps5-recomp — ShadowMountPlus UFS2 All-in-One .ffpkg Packager (via BSD-2-Clause UFS2Tool).
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage an all-in-one /app0 tree and pack PPSA99201.ffpkg (UFS2) for PS5 ShadowMountPlus."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from builder import PROJECT_ROOT, TITLE_ID, bundled_pipeline_seed

DEFAULT_UFS2TOOL_DLL = PROJECT_ROOT / "tools" / "ufs2tool" / "UFS2Tool.dll"


def resolve_ufs2tool_dll() -> Path:
    """Locate bundled UFS2Tool.dll (works both in repo checkout and AppImage)."""
    env = os.environ.get("ORBITALS_UFS2TOOL_DLL", "").strip()
    if env:
        return Path(env).expanduser()
    return DEFAULT_UFS2TOOL_DLL


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if src.is_symlink():
        src = src.resolve(strict=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _link_or_copy_tree(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    for item in sorted(src_dir.rglob("*")):
        if item.is_symlink():
            try:
                item.resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise FileNotFoundError(
                    f"Unresolvable symbolic link: {item}"
                ) from exc
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        _link_or_copy(item, dst_dir / rel)
        count += 1
    return count


def build_ffpkg(
    title_dir: Path,
    *,
    game_dir: Path,
    shader_cache_dir: Path | None = None,
    out_ffpkg: Path | None = None,
    ufs2tool_dll: Path | None = None,
    dotnet: str = "dotnet",
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Pack a ShadowMountPlus-ready all-in-one UFS2 image (PPSA99201.ffpkg).

    Layout mounted read-only at /app0 by ShadowMountPlus:
      /eboot.bin
      /sce_module/libc.prx
      /sce_sys/{param.json, icon0.png, pic0.dds, pic1.dds}
      /Orbitals.ini
      /Orbitals_data/{exefs/, ent_table.bin} with romfs.bin or romfs/
      /Orbitals_nvn/cache/orbitals_shaders.pack
    """
    log = progress_cb or (lambda _m: None)
    dll = Path(ufs2tool_dll) if ufs2tool_dll is not None else resolve_ufs2tool_dll()
    if not dll.is_file():
        raise FileNotFoundError(f"Bundled UFS2Tool.dll not found: {dll}")
    if shutil.which(dotnet) is None:
        raise RuntimeError(f"'{dotnet}' runtime is required to run UFS2Tool.dll")

    title_dir = Path(title_dir)
    game_dir = Path(game_dir)
    out_path = Path(out_ffpkg) if out_ffpkg is not None else (title_dir.parent / f"{TITLE_ID}.ffpkg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for req in (
        title_dir / "eboot.bin",
        title_dir / "sce_module" / "libc.prx",
        title_dir / "sce_sys" / "param.json",
    ):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required PS5 title artifact for .ffpkg: {req}")

    romfs_image = game_dir / "romfs.bin"
    use_image = romfs_image.is_file()
    if not (game_dir / "exefs").is_dir() or not (use_image or (game_dir / "romfs").is_dir()):
        raise FileNotFoundError(f"Game directory must contain exefs/ and either romfs.bin or romfs/: {game_dir}")
    if use_image and romfs_image.stat().st_size == 0:
        raise ValueError(f"Empty RomFS image: {romfs_image}")

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".ffpkg-") as work:
        stage_dir = Path(work) / "app0"
        tmp_out = Path(work) / "image.ffpkg"
        log(f"[ffpkg] Staging all-in-one /app0 tree -> {stage_dir} ...")
        _link_or_copy(title_dir / "eboot.bin", stage_dir / "eboot.bin")
        _link_or_copy(title_dir / "sce_module" / "libc.prx", stage_dir / "sce_module" / "libc.prx")
        for sname in ("param.json", "icon0.png", "pic0.dds", "pic1.dds"):
            sp = title_dir / "sce_sys" / sname
            if sp.is_file():
                _link_or_copy(sp, stage_dir / "sce_sys" / sname)

        ini_src = title_dir / "Orbitals.ini"
        if ini_src.is_file():
            _link_or_copy(ini_src, stage_dir / "Orbitals.ini")

        n_ex = _link_or_copy_tree(game_dir / "exefs", stage_dir / "Orbitals_data" / "exefs")
        # romfs_init opens romfs.bin first when both layouts are present.
        if use_image:
            _link_or_copy(romfs_image, stage_dir / "Orbitals_data" / "romfs.bin")
            n_rm = 1
        else:
            n_rm = _link_or_copy_tree(game_dir / "romfs", stage_dir / "Orbitals_data" / "romfs")
        ent_tbl = game_dir / "ent_table.bin"
        if ent_tbl.is_file():
            _link_or_copy(ent_tbl, stage_dir / "Orbitals_data" / "ent_table.bin")

        if shader_cache_dir is not None:
            sc = Path(shader_cache_dir)
            pack = sc if sc.is_file() else (sc / "orbitals_shaders.pack")
            if pack.is_file():
                _link_or_copy(pack, stage_dir / "Orbitals_nvn" / "cache" / "orbitals_shaders.pack")

        seed = bundled_pipeline_seed()
        if seed is not None:
            _link_or_copy(seed, stage_dir / "Orbitals_nvn" / "pipeline_seed.tsv")

        log(f"[ffpkg] Staged exefs ({n_ex} files) + romfs ({n_rm} files). Packing UFS2 image {out_path.name} ...")
        subprocess.run(
            [
                dotnet,
                str(dll),
                "newfs",
                "-O",
                "2",
                "-b",
                "65536",
                "-f",
                "65536",
                "-m",
                "0",
                "-S",
                "4096",
                "-i",
                "262144",
                "-D",
                str(stage_dir),
                str(tmp_out),
            ],
            check=True,
        )
        log(f"[ffpkg] Verifying UFS2 filesystem integrity (fsck_ufs -nf) ...")
        fsck = subprocess.run(
            [dotnet, str(dll), "fsck_ufs", "-nf", str(tmp_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        if fsck.returncode != 0 or "is clean" not in fsck.stdout:
            raise RuntimeError(f"UFS2 integrity check failed (rc={fsck.returncode}):\n{fsck.stdout}\n{fsck.stderr}")
        tmp_out.replace(out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        log(f"[ok] All-in-one ShadowMountPlus .ffpkg ready & verified clean: {out_path} ({size_mb:.1f} MiB)")
        return out_path
