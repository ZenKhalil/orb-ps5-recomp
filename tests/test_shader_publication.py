# SPDX-License-Identifier: GPL-3.0-or-later
import hashlib
import json
import struct
from pathlib import Path

import pytest

from scripts.pack_nxs_cache import ENTRY_FMT, pack_cache


CHAIN = "0fedcba987654321"
KEY = "1234567890abcdef"


def snapshot(pack):
    _, spv, size, meta, length = struct.unpack_from(ENTRY_FMT, pack, 64)
    return pack[spv:spv + size], json.loads(pack[meta:meta + length])


@pytest.fixture
def shader_cache(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "third_party/upstream/tools/nxshader"
    monkeypatch.syspath_prepend(str(tools))
    from nxs_cache import Cache

    cache = Cache(str(tmp_path))
    cache.set_chain(CHAIN)
    return cache


def test_pack_rejects_partially_published_shader(tmp_path, shader_cache, compute_shader):
    old, new = compute_shader(1), compute_shader(2)
    meta = {"stage": "cs", "cache": {"chain": CHAIN, "spv_sha256": hashlib.sha256(old).hexdigest()}}
    shader_cache.publish(KEY, old, meta)
    pack = tmp_path / "out" / "orbitals_shaders.pack"
    pack_cache(tmp_path, pack)
    previous = pack.read_bytes()

    # Prewarm publishes the replacement module before its reflection.
    (tmp_path / "vk" / f"{KEY}.spv").write_bytes(new)
    with pytest.raises(ValueError, match=KEY):
        pack_cache(tmp_path, pack)
    assert pack.read_bytes() == previous
    assert list(pack.parent.iterdir()) == [pack]

    meta["cache"]["spv_sha256"] = hashlib.sha256(new).hexdigest()
    shader_cache.publish(KEY, new, meta)
    pack_cache(tmp_path, pack)
    assert snapshot(pack.read_bytes()) == (new, meta)


@pytest.mark.parametrize("with_digest", [False, True])
def test_pack_does_not_mix_overlapping_publications(tmp_path, shader_cache, compute_shader, monkeypatch, with_digest):
    old, new = compute_shader(1), compute_shader(2)
    first = {"stage": "cs", "cache": {"chain": CHAIN}, "edits": ["first"]}
    second = {"stage": "cs", "cache": {"chain": CHAIN}, "edits": ["second"]}
    if with_digest:
        first["cache"]["spv_sha256"] = hashlib.sha256(old).hexdigest()
        second["cache"]["spv_sha256"] = hashlib.sha256(new).hexdigest()
    shader_cache.publish(KEY, old, first)
    pack = tmp_path / "out" / "orbitals_shaders.pack"
    pack_cache(tmp_path, pack)
    previous = pack.read_bytes()
    read = Path.read_bytes
    shader = tmp_path / "vk" / f"{KEY}.spv"

    def read_during_publication(path):
        content = read(path)
        if path == shader:
            shader_cache.publish(KEY, new, second)
        return content

    with monkeypatch.context() as change:
        change.setattr(Path, "read_bytes", read_during_publication)
        try:
            pack_cache(tmp_path, pack)
        except ValueError:
            assert pack.read_bytes() == previous
        else:
            assert snapshot(pack.read_bytes()) in ((old, first), (new, second))
    pack_cache(tmp_path, pack)
    assert snapshot(pack.read_bytes()) == (new, second)


def test_reedited_shader_keeps_module_digest_current(tmp_path, shader_cache, compute_shader, monkeypatch):
    import nxs_reedit

    monkeypatch.setattr(nxs_reedit.tempfile, "tempdir", str(tmp_path))
    old, new = compute_shader(1), compute_shader(2)
    shader_cache.xlate_put("aa", new, {})
    meta = {"stage": "cs", "cache": {"chain": CHAIN, "d1": "aa", "spv_sha256": hashlib.sha256(old).hexdigest()}}
    shader_cache.publish(KEY, old, meta)
    redone, _, _, failed, _ = nxs_reedit.work(str(tmp_path), [], [KEY], None, None, False, False)
    assert not failed and [entry[0] for entry in redone] == [KEY]
    pack = tmp_path / "orbitals_shaders.pack"
    pack_cache(tmp_path, pack)
    module, reflection = snapshot(pack.read_bytes())
    assert module != old
    assert reflection["cache"]["spv_sha256"] == hashlib.sha256(module).hexdigest()
