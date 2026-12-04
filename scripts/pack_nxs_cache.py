#!/usr/bin/env python3
# orbitals-ps5-recomp — Pack loose nxshader vk/ cache (23k+ files) into one indexed PS5 .pack file.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Converts <cache>/vk/{CHAIN,*.spv,*.json} into a single contiguous, binary-searchable
orbitals_shaders.pack (fast 1-file FTP upload + O(log N) pread() lookup on PS5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import tempfile
import time
from pathlib import Path

MAGIC = b"NXSPACK1"
HEADER_FMT = "<8sII16s32s"  # 64 bytes
ENTRY_FMT = "<16sQIQI"      # 40 bytes: key[16], spv_off, spv_len, json_off, json_len
assert struct.calcsize(HEADER_FMT) == 64
assert struct.calcsize(ENTRY_FMT) == 40


def _check_spirv(path: Path, data: bytes) -> None:
    if len(data) <= 20 or len(data) % 4:
        raise ValueError(f"{path}: incomplete SPIR-V module")
    magic, _, _, bound, schema = struct.unpack_from("<5I", data)
    if magic != 0x07230203 or not 0 < bound < (1 << 22) or schema != 0:
        raise ValueError(f"{path}: invalid SPIR-V header")
    # Walk instruction boundaries to catch truncation on a word boundary as well.
    offset = 20
    entry_points = set()
    finished_functions = set()
    current_function = None
    while offset < len(data):
        word, = struct.unpack_from("<I", data, offset)
        count = word >> 16
        if not count or offset + 4 * count > len(data):
            raise ValueError(f"{path}: incomplete SPIR-V instruction at byte {offset}")
        opcode = word & 0xFFFF
        if opcode == 15:  # OpEntryPoint
            if count < 4:
                raise ValueError(f"{path}: incomplete SPIR-V entry point")
            entry_points.add(struct.unpack_from("<I", data, offset + 8)[0])
        elif opcode == 54:  # OpFunction
            if count != 5 or current_function is not None:
                raise ValueError(f"{path}: invalid SPIR-V function")
            current_function = struct.unpack_from("<I", data, offset + 8)[0]
        elif opcode == 56:  # OpFunctionEnd
            if count != 1 or current_function is None:
                raise ValueError(f"{path}: invalid SPIR-V function end")
            finished_functions.add(current_function)
            current_function = None
        offset += 4 * count
    if current_function is not None or not entry_points or not entry_points.issubset(finished_functions):
        raise ValueError(f"{path}: incomplete SPIR-V shader functions")


def pack_cache(cache_dir: Path, out_pack: Path) -> tuple[int, int]:
    vk_dir = cache_dir / "vk"
    chain_path = vk_dir / "CHAIN"
    if not chain_path.is_file():
        raise FileNotFoundError(f"Missing {chain_path}")
    chain_str = chain_path.read_text(encoding="utf-8").strip()
    if len(chain_str) != 16:
        raise ValueError(f"Expected 16-char chain ID in {chain_path}, got {chain_str!r}")
    chain_bytes = chain_str.encode("ascii")

    t0 = time.time()
    keys: list[str] = []
    for spv in vk_dir.iterdir():
        if spv.suffix == ".spv" and len(spv.stem) == 16:
            js = vk_dir / f"{spv.stem}.json"
            if js.is_file():
                keys.append(spv.stem)
    keys.sort()
    count = len(keys)
    if count == 0:
        raise RuntimeError(f"No .spv/.json shader pairs found in {vk_dir}")

    out_pack.parent.mkdir(parents=True, exist_ok=True)
    data_start = 64 + count * 40
    entries: list[tuple[bytes, int, int, int, int]] = []

    with tempfile.TemporaryDirectory(dir=out_pack.parent, prefix=".shader-pack-") as work:
        tmp = Path(work) / "shaders.pack"
        with tmp.open("wb") as fh:
            fh.write(b"\x00" * data_start)
            off = data_start
            for k in keys:
                spv_path = vk_dir / f"{k}.spv"
                json_path = vk_dir / f"{k}.json"
                json_bytes = json_path.read_bytes()
                try:
                    reflection = json.loads(json_bytes.decode("utf-8"))
                except ValueError as exc:
                    raise ValueError(f"{json_path}: invalid shader reflection") from exc
                stage = reflection.get("stage") if isinstance(reflection, dict) else None
                if not isinstance(stage, str) or not stage:
                    raise ValueError(f"{json_path}: missing shader stage")
                shader_chain = reflection.get("chain", chain_str)
                metadata = reflection.get("cache")
                if "cache" in reflection:
                    shader_chain = metadata.get("chain") if isinstance(metadata, dict) else None
                if shader_chain != chain_str:
                    raise ValueError(f"{json_path}: expected shader cache chain {chain_str}, got {shader_chain!r}")
                spv_bytes = spv_path.read_bytes()
                if isinstance(metadata, dict) and "spv_sha256" in metadata:
                    if hashlib.sha256(spv_bytes).hexdigest() != metadata["spv_sha256"]:
                        raise ValueError(f"{spv_path}: module does not match its reflection digest")
                elif json_path.read_bytes() != json_bytes:
                    # Older entries have no digest. Detect a republish across the module read.
                    raise ValueError(f"{json_path}: reflection changed while packing")
                _check_spirv(spv_path, spv_bytes)
                spv_off = off
                fh.write(spv_bytes)
                off += len(spv_bytes)
                json_off = off
                fh.write(json_bytes)
                off += len(json_bytes)
                entries.append((k.encode("ascii"), spv_off, len(spv_bytes), json_off, len(json_bytes)))

            fh.seek(0)
            fh.write(struct.pack(HEADER_FMT, MAGIC, count, 0, chain_bytes, b"\x00" * 32))
            for e in entries:
                fh.write(struct.pack(ENTRY_FMT, *e))

        tmp.replace(out_pack)
    print(f"[pack] Packed {count} shaders (chain={chain_str}) -> {out_pack} ({off / (1024*1024):.1f} MiB, {time.time() - t0:.1f}s)")
    return count, off


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack nxshader vk/ cache into single indexed PS5 pack.")
    ap.add_argument("--cache", type=Path, required=True, help="nxshader cache dir containing vk/")
    ap.add_argument("--out", type=Path, required=True, help="Destination orbitals_shaders.pack path")
    args = ap.parse_args(argv)
    pack_cache(args.cache.resolve(), args.out.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
