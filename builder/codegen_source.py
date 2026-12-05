# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare the module files expected by the upstream directory-based generator."""

import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from builder.romfs_image import RomfsFile, iter_romfs_files



def _is_windows_reserved(name: str) -> bool:
    checker = getattr(os.path, "isreserved", None)
    if os.name == "nt" and checker is not None:
        return checker(name)
    return PureWindowsPath(name).is_reserved()


def stage_exefs(exefs: Path, dest: Path, module_order) -> None:
    dest.mkdir()
    for name in (*module_order, "main.npdm"):
        src = exefs / name
        if src.is_file():
            target = dest / name
            try:
                os.link(src.resolve(strict=True), target)
            except OSError:
                shutil.copyfile(src, target)


@contextmanager
def module_source(game: Path, work: Path):
    image = game / "romfs.bin"
    if not image.is_file():
        yield game
        return

    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work, prefix=".codegen-input-") as temporary:
        view = Path(temporary)
        romfs = view / "romfs"
        romfs.mkdir()
        names = set()
        with image.open("rb") as stream:
            for name, offset, size in iter_romfs_files(stream):
                # Match nxloader.romfs_nros, which ignores oversized and non-NRO files.
                if not name.lower().endswith(".nro") or size > 256 << 20:
                    continue
                member = RomfsFile(stream, offset, size)
                if member.read(0x14)[0x10:] != b"NRO0":
                    continue
                member.seek(0)
                windows_path = PureWindowsPath(name)
                if os.name == "nt" and (":" in name or any(_is_windows_reserved(p) for p in windows_path.parts)):
                    raise ValueError(f"Invalid RomFS module path: {name}")
                names.add(name)
                path = romfs / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    shutil.copyfileobj(member, output, length=1024 * 1024)
        actual = {p.relative_to(romfs).as_posix() for p in romfs.rglob("*") if p.is_file()}
        if names != actual:
            raise ValueError("This filesystem cannot preserve all RomFS module paths")
        yield view
