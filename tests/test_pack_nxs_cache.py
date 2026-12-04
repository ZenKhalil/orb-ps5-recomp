from __future__ import annotations

import struct
from pathlib import Path

import pytest

from scripts.pack_nxs_cache import ENTRY_FMT, HEADER_FMT, MAGIC, pack_cache


def test_pack_nxs_cache_roundtrip(tmp_path: Path, compute_shader) -> None:
    cache = tmp_path / "cache"
    vk = cache / "vk"
    vk.mkdir(parents=True)
    chain = "22b345f84eb58352"
    (vk / "CHAIN").write_text(chain + "\n", encoding="utf-8")

    samples = {
        "bbbbbbbbbbbbbbbb": (compute_shader(1), b'{"stage": "cs", "cache": {"chain": "22b345f84eb58352"}}'),
        "aaaaaaaaaaaaaaaa": (compute_shader(2), b'{"chain": "22b345f84eb58352", "stage": "cs"}'),
    }
    for k, (spv, js) in samples.items():
        (vk / f"{k}.spv").write_bytes(spv)
        (vk / f"{k}.json").write_bytes(js)

    out = tmp_path / "orbitals_shaders.pack"
    count, total = pack_cache(cache, out)
    assert count == 2
    blob = out.read_bytes()
    assert len(blob) == total

    magic, cnt, _, ch, _ = struct.unpack_from(HEADER_FMT, blob, 0)
    assert magic == MAGIC
    assert cnt == 2
    assert ch == chain.encode("ascii")

    # Entries must be strictly sorted by key for binary search on PS5
    e0 = struct.unpack_from(ENTRY_FMT, blob, 64)
    e1 = struct.unpack_from(ENTRY_FMT, blob, 104)
    assert e0[0] == b"aaaaaaaaaaaaaaaa"
    assert e1[0] == b"bbbbbbbbbbbbbbbb"
    assert blob[e0[1] : e0[1] + e0[2]] == samples["aaaaaaaaaaaaaaaa"][0]
    assert blob[e0[3] : e0[3] + e0[4]] == samples["aaaaaaaaaaaaaaaa"][1]
    assert blob[e1[1] : e1[1] + e1[2]] == samples["bbbbbbbbbbbbbbbb"][0]
    assert blob[e1[3] : e1[3] + e1[4]] == samples["bbbbbbbbbbbbbbbb"][1]


REFLECTION = b'{"stage":"cs"}'


def _make_cache(cache: Path, payload: bytes) -> Path:
    vk = cache / "vk"
    vk.mkdir(parents=True)
    (vk / "CHAIN").write_text("22b345f84eb58352", encoding="ascii")
    (vk / "aaaaaaaaaaaaaaaa.spv").write_bytes(payload)
    (vk / "aaaaaaaaaaaaaaaa.json").write_bytes(REFLECTION)
    return cache


def test_overlapping_writers_publish_complete_packs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compute_shader) -> None:
    first = _make_cache(tmp_path / "first", compute_shader(1))
    second = _make_cache(tmp_path / "second", compute_shader(2))
    out = tmp_path / "out" / "shaders.pack"
    first_input = first / "vk" / "aaaaaaaaaaaaaaaa.spv"
    read_bytes = Path.read_bytes

    def read(path: Path) -> bytes:
        if path == first_input:
            pack_cache(second, out)
            assert read_bytes(out).endswith(compute_shader(2) + REFLECTION)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    _, size = pack_cache(first, out)
    result = out.read_bytes()
    assert result.endswith(compute_shader(1) + REFLECTION)
    assert len(result) == size
    assert list(out.parent.iterdir()) == [out]


def test_failed_read_keeps_previous_pack_and_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compute_shader) -> None:
    cache = _make_cache(tmp_path / "cache", compute_shader(1))
    out = tmp_path / "out" / "shaders.pack"
    pack_cache(cache, out)
    previous = out.read_bytes()
    shader = cache / "vk" / "aaaaaaaaaaaaaaaa.spv"
    metadata = shader.with_suffix(".json")
    read_bytes = Path.read_bytes

    def read(path: Path) -> bytes:
        if path == shader:
            metadata.unlink()
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(FileNotFoundError):
        pack_cache(cache, out)
    assert out.read_bytes() == previous
    assert list(out.parent.iterdir()) == [out]


SPIRV_HEADER = struct.pack("<5I", 0x07230203, 0x00010000, 0, 1, 0)


@pytest.mark.parametrize(("extension", "bad"), [
    ("spv", b""), ("spv", b"x"), ("spv", SPIRV_HEADER[:16]),
    ("spv", SPIRV_HEADER), ("spv", SPIRV_HEADER + b"x"), ("spv", bytes(24)),
    ("spv", SPIRV_HEADER + struct.pack("<I", 0)),             # zero word count
    ("spv", SPIRV_HEADER + struct.pack("<I", 0x0005000F)),    # truncated instruction
    ("spv", SPIRV_HEADER + struct.pack("<I", 0x00010000)),    # no entry point
    ("json", b""), ("json", b"{"), ("json", b"[]"), ("json", b"{}"),
    ("json", b'{"stage":1}'), ("json", b'{"stage":""}'), ("json", b"\xff"),
    ("json", b'{"stage":"cs","cache":{"chain":"0000000000000000"}}'),
    ("json", b'{"stage":"cs","chain":"22b345f84eb58352","cache":{"chain":"0000000000000000"}}'),
    ("json", b'{"stage":"cs","cache":{}}'), ("json", b'{"stage":"cs","cache":null}'),
    ("json", b'{"stage":"cs","chain":"0000000000000000"}'),
])
def test_bad_entry_preserves_published_pack(tmp_path: Path, compute_shader, extension: str, bad: bytes) -> None:
    cache = _make_cache(tmp_path / "cache", compute_shader(1))
    out = tmp_path / "out" / "shaders.pack"
    pack_cache(cache, out)
    previous = out.read_bytes()

    # Fail on the second entry, after the first one has already been written.
    entry = cache / "vk" / "bbbbbbbbbbbbbbbb"
    entry.with_suffix(".spv").write_bytes(compute_shader(2))
    entry.with_suffix(".json").write_bytes(REFLECTION)
    entry.with_suffix("." + extension).write_bytes(bad)
    with pytest.raises(ValueError, match=rf"bbbbbbbbbbbbbbbb\.{extension}"):
        pack_cache(cache, out)
    assert out.read_bytes() == previous
    assert list(out.parent.iterdir()) == [out]

    entry.with_suffix(".spv").write_bytes(compute_shader(2))
    entry.with_suffix(".json").write_bytes(REFLECTION)
    assert pack_cache(cache, out)[0] == 2


@pytest.mark.parametrize("cut", [4, 8, 24])
def test_word_aligned_truncation_does_not_publish(tmp_path: Path, compute_shader, cut: int) -> None:
    cache = _make_cache(tmp_path / "cache", compute_shader()[:-cut])
    out = tmp_path / "out" / "shaders.pack"
    with pytest.raises(ValueError, match=r"aaaaaaaaaaaaaaaa\.spv"):
        pack_cache(cache, out)
    assert list(out.parent.iterdir()) == []
