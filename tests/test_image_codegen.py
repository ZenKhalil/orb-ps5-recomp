# SPDX-License-Identifier: GPL-3.0-or-later
import hashlib
import json
import os
import struct
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from romfs_fixture import make_image
from scripts import gen_orbitals_code_ps5 as gen


def main_nso():
    blob = bytearray(264)
    blob[:4] = b"NSO0"
    blob[0x40:0x50] = b"A" * 16
    for i, segment in enumerate([(256, 0, 8), (264, 8, 0), (264, 8, 0)]):
        struct.pack_into("<III", blob, 0x10 + 16 * i, *segment)
    struct.pack_into("<III", blob, 0x60, 8, 0, 0)
    struct.pack_into("<II", blob, 256, 0xD503245F, 0xD65F03C0)  # BTI c, RET
    return blob


def deferred_nro(build_id, instruction=0xD503245F):
    blob = bytearray(136)
    blob[0x10:0x14] = b"NRO0"
    struct.pack_into("<I", blob, 0x18, len(blob))
    struct.pack_into("<6I", blob, 0x20, 128, 8, 136, 0, 136, 0)
    blob[0x40:0x60] = bytes([build_id]) * 32
    struct.pack_into("<II", blob, 128, instruction, 0xD65F03C0)
    return bytes(blob)


def metadata(build, filename):
    return json.loads((build / filename).read_text(encoding="utf-8"))


@pytest.mark.parametrize("discover", [True, False])
@pytest.mark.parametrize("data_first", [True, False])
def test_image_and_loose_modules_generate_identical_code(tmp_path, discover, data_first):
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main").write_bytes(main_nso())
    files = {"modules/z.NRO": deferred_nro(1), "b.nro": deferred_nro(2),
             "modules/a.nro": deferred_nro(3), "junk.nro": b"not an NRO", "level.pak": b"level"}
    image = game / "romfs.bin"
    image.write_bytes(make_image(files, data_first=data_first))
    loose = game / "romfs"
    loose.mkdir()
    stale = loose / "stale.nro"
    stale.write_bytes(deferred_nro(4))
    generated = tmp_path / "generated"
    build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, generated, discover=discover)
    expected = {p: hashlib.sha256(files[p]).hexdigest() for p in ("b.nro", "modules/a.nro", "modules/z.NRO")}
    assert metadata(build, "generation.json")["game"]["deferred"] == expected
    emitted = (build / "module.c").read_bytes()
    assert emitted.index(b"romfs/b.nro") < emitted.index(b"romfs/modules/a.nro") < emitted.index(b"romfs/modules/z.NRO")
    if discover:
        cache = (tmp_path / "Orbitals.discovered").read_text()
        assert "romfs/modules/z.NRO:" in cache and "stale.nro" not in cache
    assert stale.read_bytes() == deferred_nro(4)
    assert not list(tmp_path.glob(".codegen-input-*"))

    image.unlink()
    stale.unlink()
    for name, blob in files.items():
        target = loose / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    loose_build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, tmp_path / "loose-gen", discover=discover)
    assert (loose_build / "module.c").read_bytes() == emitted
    assert metadata(loose_build, "generation.json") == metadata(build, "generation.json")


def test_reuse_tracks_deferred_contents_and_image_removal(tmp_path, capsys):
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main").write_bytes(main_nso())
    image = game / "romfs.bin"
    image.write_bytes(make_image({"module.nro": deferred_nro(1)}, data_first=False))
    gen_dir = tmp_path / "gen"
    build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    history = tmp_path / "Orbitals.discovered"
    before = history.read_text()
    capsys.readouterr()
    gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    assert "Reusing generated C" in capsys.readouterr().out
    # Same path, file length and build ID. Only the instruction changed.
    edited = deferred_nro(1, instruction=0xD503201F)
    image.write_bytes(make_image({"module.nro": edited}, data_first=False))
    gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    assert metadata(build, "generation.json")["game"]["deferred"] == {"module.nro": hashlib.sha256(edited).hexdigest()}
    assert history.read_text() != before
    image.unlink()
    (game / "romfs").mkdir()
    gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    assert metadata(build, "generation.json")["game"]["deferred"] == {}
    assert b"romfs/module.nro" not in (build / "module.c").read_bytes()


def test_bad_image_cleans_view_before_touching_generated_code(tmp_path):
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main").write_bytes(main_nso())
    gen_dir = tmp_path / "gen"
    build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    previous = (build / "module.c").read_bytes()
    (game / "romfs.bin").write_bytes(b"cut short")
    with pytest.raises(ValueError, match="RomFS"):
        gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
    assert (build / "module.c").read_bytes() == previous
    assert not list(tmp_path.glob(".codegen-input-*"))


def test_nro_input_still_generates_code(tmp_path):
    nro = tmp_path / "standalone.nro"
    nro.write_bytes(deferred_nro(1))
    build = gen.generate_c(gen.DEFAULT_UPSTREAM, nro, tmp_path / "gen")
    assert metadata(build, "generation.json")["game"] == {"nro": hashlib.sha256(nro.read_bytes()).hexdigest()}


def test_archiver_recompiles_after_deferred_code_changes(tmp_path, monkeypatch):
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main").write_bytes(main_nso())
    archive_inputs = []

    def tool(args, **kwargs):
        if "-c" in args:
            archive_inputs.append(Path(args[args.index("-c") + 1]).name)
            obj = Path(args[args.index("-o") + 1])
            obj.write_bytes(b"object")
            # An object with a future timestamp would survive an mtime-only check.
            os.utime(obj, (2000000000, 2000000000))
        else:
            assert args[1] == "rcsT"
            Path(args[2]).write_bytes(b"archive")
        return CompletedProcess(args, 0, stdout="", stderr="")

    image = game / "romfs.bin"
    gen_dir = tmp_path / "gen"

    def compile_game():
        build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, gen_dir)
        with monkeypatch.context() as mp:
            mp.setattr(gen, "load_kit", lambda _: (tmp_path, tmp_path, {"target_flags": []}))
            mp.setattr(gen.subprocess, "run", tool)
            gen.compile_code_archive(gen.DEFAULT_UPSTREAM, build, gen_dir, game, tmp_path / "obj", tmp_path, "s", 1)

    image.write_bytes(make_image({"fun.nro": deferred_nro(1)}, data_first=True))
    compile_game()
    assert "code_000.c" in archive_inputs
    archive_inputs.clear()
    compile_game()
    assert archive_inputs == []
    image.write_bytes(make_image({"fun.nro": deferred_nro(1, instruction=0xD503201F)}, data_first=True))
    compile_game()
    assert "code_000.c" in archive_inputs


@pytest.mark.parametrize("discover", [False, True])
def test_packed_audio_regenerates_stale_code(tmp_path, discover):
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    blob = main_nso()
    struct.pack_into("<I", blob, 256, 0x4E423820)  # ZIP1 v0.8h, v1.8h, v2.8h
    (game / "exefs/main").write_bytes(blob)
    directory = tmp_path / "gen"
    build = gen.generate_c(gen.DEFAULT_UPSTREAM, game, directory, discover=discover)
    marker = build / ".ps5_code_base.json"
    old = json.loads(marker.read_text())
    del old["packed_code"]
    marker.write_text(json.dumps(old))
    gen.generate_c(gen.DEFAULT_UPSTREAM, game, directory, discover=discover)
    assert json.loads(marker.read_text())["packed_code"] == gen.PACKED_CODE_VERSION
    assert any("__builtin_shufflevector" in f.read_text() for f in build.glob("code_*.c"))
    import a64
    assert "__builtin_shufflevector" not in a64.emit_static(0x4E423820, 0x40000000)
