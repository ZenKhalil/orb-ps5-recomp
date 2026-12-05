# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from builder.ffpkg import build_ffpkg, resolve_ufs2tool_dll


@pytest.fixture
def package_inputs(tmp_path):
    title = tmp_path / "title"
    for name in ("eboot.bin", "sce_sys/param.json", "sce_module/libc.prx"):
        path = title / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    game = tmp_path / "dump"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main.npdm").write_bytes(b"META")
    return title, game


@pytest.mark.parametrize("layout", ["folder", "image", "both", "linked"])
def test_package_contains_runtime_romfs(tmp_path, package_inputs, layout):
    dotnet = shutil.which("dotnet")
    if dotnet is None:
        pytest.skip("dotnet runtime not available")
    title, game = package_inputs
    payload = bytes(range(256)) * 267
    if layout in ("folder", "both"):
        (game / "romfs").mkdir()
        (game / "romfs/scene").write_bytes(b"loose data")
    if layout == "linked":
        (game / "packed").write_bytes(payload)
        (game / "metadata").write_bytes(b"META")
        (game / "exefs/main.npdm").unlink()
        try:
            (game / "exefs/main.npdm").symlink_to(Path("..") / "metadata")
            (game / "romfs.bin").symlink_to("packed")
            (tmp_path / "selected").symlink_to(game, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")
        game = tmp_path / "selected"
    elif layout != "folder":
        (game / "romfs.bin").write_bytes(payload)

    image = build_ffpkg(title, game_dir=game, out_ffpkg=tmp_path / "game.ffpkg")
    unpacked = tmp_path / "unpacked"
    subprocess.run([dotnet, str(resolve_ufs2tool_dll()), "extract", str(image), str(unpacked)], check=True)
    data = unpacked / "Orbitals_data"
    assert (data / "exefs/main.npdm").read_bytes() == b"META"
    if layout == "folder":
        assert (data / "romfs/scene").read_bytes() == b"loose data"
        assert not (data / "romfs.bin").exists()
    else:
        assert (data / "romfs.bin").read_bytes() == payload
        assert not (data / "romfs").exists()


def test_empty_romfs_image_keeps_existing_package(tmp_path, package_inputs):
    title, game = package_inputs
    (game / "romfs.bin").touch()
    (game / "romfs").mkdir()
    (game / "romfs/scene").write_bytes(b"loose data")
    image = tmp_path / "game.ffpkg"
    image.write_bytes(b"previous package")
    with pytest.raises(ValueError, match="romfs.bin"):
        build_ffpkg(title, game_dir=game, out_ffpkg=image, dotnet=sys.executable)
    assert image.read_bytes() == b"previous package"


def test_broken_exefs_link_keeps_existing_package(tmp_path, package_inputs):
    title, game = package_inputs
    (game / "romfs.bin").write_bytes(b"ROMFS")
    metadata = game / "exefs/main.npdm"
    metadata.unlink()

    try:
        metadata.symlink_to("missing-metadata")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    image = tmp_path / "game.ffpkg"
    image.write_bytes(b"previous package")

    with pytest.raises(FileNotFoundError, match="Unresolvable symbolic link"):
        build_ffpkg(
            title,
            game_dir=game,
            out_ffpkg=image,
            dotnet=sys.executable,
        )

    assert image.read_bytes() == b"previous package"
