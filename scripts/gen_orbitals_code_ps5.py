#!/usr/bin/env python3
# orbitals-ps5-recomp — Generate & cross-compile Orbitals AArch64->C module for PS5.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate C sources with CODE_BASE=0x40000000 (1 GiB, clear of PS5 PIE eboot.bin at 0x400000)
using unmodified upstream OrbitalsPCRecomp, then cross-compile into liborbitals_code_ps5.a.
"""

from __future__ import annotations

import argparse
import array
import bisect
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from builder.codegen_source import module_source, stage_exefs

DEFAULT_UPSTREAM = PROJECT_ROOT / "third_party" / "upstream"
SDK_ROOT = PROJECT_ROOT / "third_party" / "ps5-sdk"
PS5_CODE_BASE = 0x40000000  # 1 GiB: keeps [0x400000, 1 GiB) free for PIE eboot.bin
PS5_ENT_TABLE_RUNTIME_PATH = "/data/orbitals-ps5/Orbitals_data/ent_table.bin"
ENT_TABLE_MAGIC = 0x544E454F  # 'OENT'


def load_kit(sdk_root: Path) -> tuple[Path, Path, dict]:
    kit = sdk_root / "kit"
    tools = sdk_root / "tools" / "bin"
    info = json.loads((kit / "kit.json").read_text(encoding="utf-8"))
    return kit, tools, info


def _read_main_build_id(game_data: Path) -> str:
    main_nso = game_data / "exefs" / "main"
    if not main_nso.is_file():
        return ""
    with main_nso.open("rb") as f:
        hdr = f.read(0x50)
    return hdr[0x40:0x50].hex() if len(hdr) >= 0x50 else ""


def _sha256_file(path: Path | None) -> str:
    if not path or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Upstream 3b14ffa7: function-entry marks (PACIASP, PACIBSP, BTI c, BTI jc) and padding (zero, NOP)
DISCOVER_MARKS = (0xD503233F, 0xD503237F, 0xD503245F, 0xD50324DF)
DISCOVER_PADDING = (0x00000000, 0xD503201F)


def discovery_key(mods: list, code_base: int = PS5_CODE_BASE) -> str:
    parts = [f"code_base={code_base:x}"]
    parts.extend(f"{m.name}:{bytes(m.build_id).hex()}" for m in mods)
    return " ".join(parts)


def discover_entries(prog, mods: list) -> list[int]:
    """Find uncovered function starts (PACIASP/PACIBSP/BTI marks and post-padding starts) in the player's NSOs."""
    spans = sorted((f.start, f.addrs[-1]) for f in prog.funcs.values())
    starts = [x for x, _ in spans]

    def covered(addr: int) -> bool:
        i = bisect.bisect_right(starts, addr) - 1
        return i >= 0 and spans[i][0] <= addr <= spans[i][1]

    found: set[int] = set()
    total_words = sum(m.text[1] // 4 for m in mods)
    scanned = 0
    last_report = time.monotonic()
    print(f"[detail] 0/{total_words} Scanning AArch64 instruction slots for additional entries: 0/{total_words:,}", flush=True)
    for m in mods:
        t0, n = m.text[0], m.text[1] // 4
        words = struct.unpack_from(f"<{n}I", m.image, t0)
        prev_covered = True
        for i, w in enumerate(words):
            if i % 65536 == 0 and time.monotonic() - last_report >= 1:
                count = scanned + i
                print(f"[detail] {count}/{total_words} Scanning AArch64 instruction slots: {count:,}/{total_words:,} | {m.name}", flush=True)
                last_report = time.monotonic()
            a = m.base + t0 + 4 * i
            if w in DISCOVER_PADDING:
                continue
            cov = covered(a)
            if not cov and (w in DISCOVER_MARKS or prev_covered) and (w >> 16):
                found.add(a)
            prev_covered = cov
        scanned += n
        print(f"[detail] {scanned}/{total_words} Scanning AArch64 instruction slots: {scanned:,}/{total_words:,} | {m.name}", flush=True)
    return sorted(found)


def read_discovered(path: Path, key: str) -> list[int] | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != f"# {key}":
        return None
    try:
        return [int(ln.strip(), 16) for ln in lines[1:] if ln.strip()]
    except ValueError:
        return None


def write_discovered(path: Path, key: str, entries: list[int]) -> None:
    content = f"# {key}\n" + "".join(f"{e:x}\n" for e in entries)
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(content, encoding="utf-8", newline="\n")
        tmp.replace(path)


# Version the generated C as well as object files. An old code directory
# otherwise survives an update when the game and hint set haven't changed.
PACKED_CODE_VERSION = 2


def _audio_leaf(code: str, start: int) -> str:
    """Let Clang keep a self-contained audio loop's registers in local storage.

    Only optimize the translator's static, call-free subset. Keep the original
    entry dispatcher (including interior entries) and merge normal returns to
    publish the final register file. An unfamiliar operand or exit opts out.
    """
    if not 0x46980000 <= start < 0x46B80000 or len(code) > 65536:
        return code
    prologue = " u8* const M=c->mem;\n"
    if prologue not in code or not code.endswith("\n}"):
        return code
    head, body = code[:-2].split(prologue, 1)
    # Limit promotion to packed integer loops. In a mixed loop, changing
    # FMA register allocation can change a NaN payload later reused as bits.
    if "vec_ " not in body or body.count("c->v[") < 4:
        return code
    if re.search(r"\b(?:f32|f64|float|double|F[A-Z_0-9]+|fp_\w+|swr_f\w+|v_f\w+)\b|\.d?f\[", body):
        return code
    # Failed entry lookups dispatch on the original CPU before executing
    # any instructions. No other dynamic exits can bypass writeback.
    lines = body.splitlines()
    labels = set()
    loop = False
    exits = 0
    regs = set()
    for i, line in enumerate(lines):
        if i == 0 and line.startswith(" if(UNLIKELY(e!="):
            continue
        if line == "  default: CALLDYN(c->pc); return; }":
            continue
        if re.fullmatch(r"L_[0-9A-F]+:", line):
            labels.add(line[:-1])
        jump = re.search(r"goto (L_[0-9A-F]+);", line)
        if jump and jump[1] in labels:
            loop = True
        if re.fullmatch(r" c->pc=c->x\[\d+\]; return;", line):
            line = line.replace("return;", "goto ps5_done;")
            exits += 1
        if re.search(r"\b(?:return|CALLDYN|UNDEF|RX|SET\w*)\b|c->rt|goto D_", line):
            return code
        for bank, n in re.findall(r"c->([xv])\[(\d+)\]", line):
            regs.add((bank, int(n)))
        line = re.sub(r"c->([xv])\[(\d+)\]", r"ps5_rf.\1[\2]", line)
        # Only known flag helpers may receive the original CPU pointer.
        check = re.sub(r"\b(?:adds|subs|sbcs|logic)(?:32|64)\(c,", "(", line)
        check = re.sub(r"\b(?:set_nzcv|get_nzcv|fcmp_|cond_ok)\(c\b", "(", check)
        check = re.sub(r"c->(?:pc|fpcr|fpsr|n|z|cf|vf)\b", "", check)
        if re.search(r"\bc\b", check):
            return code
        lines[i] = line
    if not loop or not exits or not regs or any(n >= 32 for bank, n in regs):
        return code
    names = [f"{bank}[{n}]" for bank, n in sorted(regs)]
    load = "".join(f"ps5_rf.{r}=c->{r}; " for r in names)
    store = "".join(f"c->{r}=ps5_rf.{r}; " for r in names)
    return (head + prologue + " CPU ps5_rf; " + load + "\n" + "\n".join(lines)
            + "\nps5_done:\n " + store + "return;\n}")


def _packed_audio_op(w: int) -> str | None:
    """Emit one whole-register expression for full-width ZIP and immediate shifts.

    Small stores followed by a full register load stall sample interleaving.
    memcpy avoids imposing a 16-byte alignment requirement on the guest state.
    """
    rd, rn, rm = w & 31, (w >> 5) & 31, (w >> 16) & 31
    if w & 0xFF20BC00 == 0x4E003800:  # ZIP1/ZIP2, Q=1
        bits = 8 << ((w >> 22) & 3)
        count = 128 // bits
        base = count // 2 if w & 0x4000 else 0
        indices = ",".join(str(base + i // 2 + (i % 2) * count) for i in range(count))
        op = (f"vec_ b_; memcpy(&b_,&c->v[{rm}],16); "
              f"a_=__builtin_shufflevector(a_,b_,{indices});")
        lane = f"u{bits}"
    elif w & 0xFF80FC00 in (0x4F005400, 0x4F000400, 0x6F000400, 0x6F004400, 0x6F005400):
        imm = (w >> 16) & 127
        if not 16 <= imm < 64:
            return None
        bits = 16 if imm < 32 else 32
        left = bool(w & 0x1000)
        insert = (w & 0x20004000) == 0x20004000
        signed = not (left or w & (1 << 29))
        lane = f"{'i' if signed else 'u'}{bits}"
        shift = imm - bits if left else 2 * bits - imm
        # A C shift by the full width is undefined. ARM replicates the
        # sign bit for SSHR and clears the result for USHR.
        if shift == bits and not signed:
            if insert:  # SRI by the full width leaves every bit in place.
                return "(void)0;"
            return f"memset(&c->v[{rd}],0,16);"
        op = f"a_ {'<<' if left else '>>'}= {min(shift, bits - 1)};"
        if insert:
            # SLI/SRI retain the destination bits outside the shifted source.
            keep = (1 << shift) - 1
            if not left:
                keep <<= bits - shift
            op += f" vec_ old_; memcpy(&old_,&c->v[{rd}],16); a_ |= old_ & ({lane}){keep}u;"
    else:
        return None
    return (f"{{ typedef {lane} vec_ __attribute__((vector_size(16))); "
            f"vec_ a_; memcpy(&a_,&c->v[{rn}],16); {op} memcpy(&c->v[{rd}],&a_,16); }}")


def generate_c(
    upstream: Path,
    game_data: Path,
    gen_dir: Path,
    hints_file: Path | None = None,
    *,
    discover: bool = True,
) -> Path:
    sys.dont_write_bytecode = True
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    import nxloader  # type: ignore

    import module_build  # type: ignore

    if game_data.is_file() and game_data.suffix.lower() == ".nro":
        fingerprint = module_build.digest({"nro": module_build.file_hash(game_data)})
        return _generate_c(game_data, game_data, None, fingerprint, gen_dir, hints_file, discover)

    found = nxloader.find_exefs(str(game_data))
    if found is None:
        raise ValueError(f"Cannot find exefs/main in {game_data}")
    exefs = Path(found)
    root = exefs.parent if exefs.name.lower() == "exefs" else exefs
    with module_source(root, gen_dir.parent) as source:
        romfs = source / "RomFS" if (source / "RomFS").is_dir() else source / "romfs"
        fingerprint = module_build.digest(module_build.game_inputs(exefs, romfs))
        return _generate_c(root, source, exefs, fingerprint, gen_dir, hints_file, discover)


def _generate_c(
    game_data: Path, source: Path, exefs: Path | None, fingerprint: str,
    gen_dir: Path, hints_file: Path | None, discover: bool,
) -> Path:
    # Discovery also calls emit_static. Isolate the per-opcode cache across
    # both passes so a prior translation cannot override or retain this one.
    import a64  # type: ignore

    import codegen  # type: ignore

    emit = codegen.emit_function

    translated = 0

    def audio_loop(prog, f, funcs):
        nonlocal translated
        original = emit(prog, f, funcs)
        result = _audio_leaf(original, f.start)
        if result != original:
            translated += 1
        return result

    fallback, previous_cache = a64.fast_simd, a64._EC

    def packed(g):
        return _packed_audio_op(g.w) or fallback(g)

    codegen.emit_function = audio_loop
    a64.fast_simd, a64._EC = packed, {}
    try:
        build = _translate_game(game_data, source, exefs, fingerprint, gen_dir, hints_file, discover)
        if translated:
            print(f"[gen] Kept registers local in {translated} audio loops", flush=True)
        return build
    finally:
        codegen.emit_function = emit
        a64.fast_simd, a64._EC = fallback, previous_cache


def _translate_game(
    game_data: Path, source: Path, exefs: Path | None, fingerprint: str,
    gen_dir: Path, hints_file: Path | None, discover: bool,
) -> Path:
    import nxloader  # type: ignore

    build_dir = gen_dir / "Orbitals_build"
    marker = build_dir / ".ps5_code_base.json"
    want_bid = _read_main_build_id(game_data)
    want_hints_sha = _sha256_file(hints_file)
    if marker.is_file():
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
            if (
                meta.get("packed_code") == PACKED_CODE_VERSION
                and meta.get("code_base") == PS5_CODE_BASE
                and meta.get("game_inputs_sha256") == fingerprint
                and meta.get("hints_sha256", "") == want_hints_sha
                and bool(meta.get("discover", False)) == bool(discover)
                and bool(want_bid)
                and (build_dir / "module.c").is_file()
            ):
                print(f"[gen] Reusing generated C in {build_dir} (CODE_BASE=0x{PS5_CODE_BASE:X}, build_id={want_bid}, discover={discover})")
                return build_dir
        except Exception:
            pass

    if gen_dir.exists():
        shutil.rmtree(gen_dir)
    gen_dir.mkdir(parents=True, exist_ok=True)

    import codegen  # type: ignore
    import switchrecomp  # type: ignore

    if exefs is not None and source != game_data:
        stage_exefs(exefs, source / "exefs", nxloader.MODULE_ORDER)
    nxloader.CODE_BASE = PS5_CODE_BASE

    recorded_hints: list[int] = []
    if hints_file and hints_file.is_file():
        recorded_hints = switchrecomp.read_hints(str(hints_file))
        print(f"[gen] Loaded {len(recorded_hints)} execution hints from {hints_file}")

    combined_hints = set(recorded_hints)
    if discover:
        cache_path = gen_dir.parent / "Orbitals.discovered"
        mods = nxloader.load_program(str(source))[0]
        key = f"{discovery_key(mods, PS5_CODE_BASE)} {fingerprint}:{want_hints_sha}"
        found = read_discovered(cache_path, key)
        if found is None:
            t0 = time.time()
            print("[gen] Discovering uncovered AArch64 function entries (PACIASP/BTI/gaps)...")
            prog = codegen.Program(mods, recorded_hints)
            prog.analyze(lambda s: print(f"  [discover] {s}", flush=True))
            found = discover_entries(prog, mods)
            write_discovered(cache_path, key, found)
            print(f"[gen] Discovered {len(found)} extra function entries ({time.time() - t0:.1f}s) -> {cache_path}")
        else:
            print(f"[gen] Reusing {len(found)} discovered function entries from {cache_path}")
        combined_hints.update(found)

    if combined_hints:
        merged_path = gen_dir / "Orbitals.hints"
        merged_path.write_text("".join(f"{a:x}\n" for a in sorted(combined_hints)), encoding="utf-8", newline="\n")
        print(f"[gen] Staged {len(combined_hints)} combined AOT hints -> {merged_path}")

    print("[detail] 0/0 Preparing second analysis pass and C generation...", flush=True)
    print(f"[gen] Generating Orbitals C code with CODE_BASE=0x{PS5_CODE_BASE:X} -> {gen_dir}")
    old_argv = sys.argv
    try:
        sys.argv = [
            switchrecomp.__file__,
            str(source),
            "-o",
            "Orbitals",
            "--outdir",
            str(gen_dir),
            "--target",
            "linux",
            "--backend",
            "headless",
            "--no-build",
            "--no-copy-data",
        ]
        switchrecomp.main()
    finally:
        sys.argv = old_argv

    marker.write_text(
        json.dumps(
            {
                "packed_code": PACKED_CODE_VERSION,
                "code_base": PS5_CODE_BASE,
                "main_build_id": want_bid,
                "game_inputs_sha256": fingerprint,
                "hints_sha256": want_hints_sha,
                "discover": bool(discover),
                "game_data": str(game_data),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return build_dir


def stage_ps5_cpu_h(upstream: Path, gen_dir: Path) -> Path:
    """Stage a PS5 identity-memory cpu.h (M=0, no 333k wrapper trampolines, no always_inline bloat)."""
    inc_dir = gen_dir / "ps5_inc"
    inc_dir.mkdir(parents=True, exist_ok=True)
    cpu_h = (upstream / "runtime" / "cpu.h").read_text(encoding="utf-8")
    orig_fn = (
        "#define SWR_FN(n) static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e); \\\n"
        "  void n(CPU* __restrict__ c, u64 e){ n##_b(c,c->mem,e); } \\\n"
        "  static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e){"
    )
    assert orig_fn in cpu_h, "Unexpected SWR_FN macro in upstream cpu.h"
    cpu_h = cpu_h.replace(
        orig_fn,
        "#define SWR_FN(n) void n(CPU* __restrict__ c, u64 e){ u8* const M = (u8*)0;",
        1,
    )
    assert "#define MP(a)    (M + (u64)(a))" in cpu_h, "Unexpected MP macro in upstream cpu.h"
    cpu_h = cpu_h.replace(
        "#define MP(a)    (M + (u64)(a))",
        "#define MP(a)    ((u8*)(uintptr_t)(u64)(a))",
        1,
    )
    assert "#define SWR_INLINE static inline __attribute__((always_inline))" in cpu_h
    cpu_h = cpu_h.replace(
        "#define SWR_INLINE static inline __attribute__((always_inline))",
        "#define SWR_INLINE static inline",
        1,
    )
    dst = inc_dir / "cpu.h"
    if not dst.is_file() or dst.read_text(encoding="utf-8") != cpu_h:
        dst.write_text(cpu_h, encoding="utf-8", newline="\n")
    return inc_dir


def _estimate_code() -> str:
    """Precompute the integer estimate formulas in runtime/cpu_helpers.c."""
    recip = [(((1 << 19) // (2 * a + 1) + 1) >> 1) & 255 for a in range(256, 512)]
    invsqrt = []
    for a in range(128, 512):
        divisor = 2 * a + 1 if a < 256 else 2 * (a | 1)
        # Largest b satisfying divisor * b**2 < 2**28.
        b = math.isqrt(((1 << 28) - 1) // divisor)
        invsqrt.append(((b + 1) >> 1) & 255)
    return """
/* Fast normal f32 estimates. The scalar and vector helpers differ for
   special inputs, so use each original entry point on the slow path. */
SWR_INLINE f32 ps5_estimate_(f32 x,int root,int vector){
  static const u8 reciprocal[256]={%s};
  static const u8 inverse_root[384]={%s};
  u32 bits;
  memcpy(&bits,&x,4);
  u32 e=(bits>>23)&255, f=(bits>>15)&255;
  if(root && bits>=0x00800000u && bits<0x7f800000u){
    u32 index=(e&1) ? (f>>1) : 128+f;
    bits=(((380-e)>>1)<<23) | ((u32)inverse_root[index]<<15);
  }else if(!root && e>0 && e<253){
    bits=(bits&0x80000000u) | ((253-e)<<23) | ((u32)reciprocal[f]<<15);
  }else if(root){
    return vector ? (swr_frsqrte_32)(x) : (fp_rsqrte32)(x);
  }else{
    return vector ? (swr_frecpe_32)(x) : (fp_recpe32)(x);
  }
  memcpy(&x,&bits,4);
  return x;
}
#define swr_frecpe_32(x) ps5_estimate_((x),0,1)
#define swr_frsqrte_32(x) ps5_estimate_((x),1,1)
#define fp_recpe32(x) ps5_estimate_((x),0,0)
#define fp_rsqrte32(x) ps5_estimate_((x),1,0)
""" % (",".join(map(str, recip)), ",".join(map(str, invsqrt)))


def stage_ps5_hot_cpu_h(upstream: Path, gen_dir: Path) -> Path:
    """Stage hot-chunk PS5 identity-memory cpu.h (M=0, keeps always_inline for top profiled chunks)."""
    inc_dir = gen_dir / "ps5_inc_hot"
    inc_dir.mkdir(parents=True, exist_ok=True)
    cpu_h = (upstream / "runtime" / "cpu.h").read_text(encoding="utf-8")
    orig_fn = (
        "#define SWR_FN(n) static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e); \\\n"
        "  void n(CPU* __restrict__ c, u64 e){ n##_b(c,c->mem,e); } \\\n"
        "  static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e){"
    )
    assert orig_fn in cpu_h, "Unexpected SWR_FN macro in upstream cpu.h"
    cpu_h = cpu_h.replace(
        orig_fn,
        "#define SWR_FN(n) void n(CPU* __restrict__ c, u64 e){ u8* const M = (u8*)0;",
        1,
    )
    cpu_h = cpu_h.replace(
        "#define MP(a)    (M + (u64)(a))",
        "#define MP(a)    ((u8*)(uintptr_t)(u64)(a))",
        1,
    )
    # Inline hardware FMA3 / min / max / sqrt fast-paths for hot UE5 + Wwise DSP chunks (bit-exact ARM fallback on NaN/±0)
    fp_anchor = "/* rm: 0 RNE, 1 +inf, 2 -inf, 3 zero, 4 RNA, 5 use FPCR */"
    if fp_anchor in cpu_h:
        ps5_fp_fast = (
            fp_anchor
            + "\n"
            "SWR_INLINE f32 ps5_fp_fma32_(f32 a, f32 b, f32 c){\n"
            "  f32 r = __builtin_fmaf(a, b, c);\n"
            "  return __builtin_expect(r == r, 1) ? r : (fp_fma32)(a, b, c);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_fma64_(f64 a, f64 b, f64 c){\n"
            "  f64 r = __builtin_fma(a, b, c);\n"
            "  return __builtin_expect(r == r, 1) ? r : (fp_fma64)(a, b, c);\n"
            "}\n"
            "SWR_INLINE f32 ps5_fp_maxnm32_(f32 a, f32 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0f) | (b != 0.0f)), 1)) return a > b ? a : b;\n"
            "  return (fp_maxnm32)(a, b);\n"
            "}\n"
            "SWR_INLINE f32 ps5_fp_minnm32_(f32 a, f32 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0f) | (b != 0.0f)), 1)) return a < b ? a : b;\n"
            "  return (fp_minnm32)(a, b);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_maxnm64_(f64 a, f64 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0) | (b != 0.0)), 1)) return a > b ? a : b;\n"
            "  return (fp_maxnm64)(a, b);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_minnm64_(f64 a, f64 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0) | (b != 0.0)), 1)) return a < b ? a : b;\n"
            "  return (fp_minnm64)(a, b);\n"
            "}\n"
            "SWR_INLINE f32 ps5_fp_max32_(f32 a, f32 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0f) | (b != 0.0f)), 1)) return a > b ? a : b;\n"
            "  return (fp_max32)(a, b);\n"
            "}\n"
            "SWR_INLINE f32 ps5_fp_min32_(f32 a, f32 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0f) | (b != 0.0f)), 1)) return a < b ? a : b;\n"
            "  return (fp_min32)(a, b);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_max64_(f64 a, f64 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0) | (b != 0.0)), 1)) return a > b ? a : b;\n"
            "  return (fp_max64)(a, b);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_min64_(f64 a, f64 b){\n"
            "  if(__builtin_expect((a == a) & (b == b) & ((a != 0.0) | (b != 0.0)), 1)) return a < b ? a : b;\n"
            "  return (fp_min64)(a, b);\n"
            "}\n"
            "SWR_INLINE f32 ps5_fp_sqrt32_(f32 x){\n"
            "  return __builtin_expect(x >= 0.0f, 1) ? __builtin_sqrtf(x) : (fp_sqrt32)(x);\n"
            "}\n"
            "SWR_INLINE f64 ps5_fp_sqrt64_(f64 x){\n"
            "  return __builtin_expect(x >= 0.0, 1) ? __builtin_sqrt(x) : (fp_sqrt64)(x);\n"
            "}\n"
            "#define fp_fma32(a,b,c) ps5_fp_fma32_((a),(b),(c))\n"
            "#define fp_fma64(a,b,c) ps5_fp_fma64_((a),(b),(c))\n"
            "#define fp_maxnm32(a,b) ps5_fp_maxnm32_((a),(b))\n"
            "#define fp_minnm32(a,b) ps5_fp_minnm32_((a),(b))\n"
            "#define fp_maxnm64(a,b) ps5_fp_maxnm64_((a),(b))\n"
            "#define fp_minnm64(a,b) ps5_fp_minnm64_((a),(b))\n"
            "#define fp_max32(a,b)   ps5_fp_max32_((a),(b))\n"
            "#define fp_min32(a,b)   ps5_fp_min32_((a),(b))\n"
            "#define fp_max64(a,b)   ps5_fp_max64_((a),(b))\n"
            "#define fp_min64(a,b)   ps5_fp_min64_((a),(b))\n"
            "#define fp_sqrt32(x)    ps5_fp_sqrt32_((x))\n"
            "#define fp_sqrt64(x)    ps5_fp_sqrt64_((x))\n"
        )
        cpu_h = cpu_h.replace(fp_anchor, ps5_fp_fast, 1)
    # a64.py emits one external call per lane for these vector operations.
    # Specialize the constant selector while compiling each hot chunk.
    # Keep the reference helper for NaN payloads, infinity and zero ties.
    if "f32 swr_fop2_32(int sel," in cpu_h:
        lane_ops = """
SWR_INLINE f32 ps5_lane_op32_(int op, f32 a, f32 b){
  if(__builtin_expect(__builtin_isfinite(a) & __builtin_isfinite(b), 1)){
    if(op >= 4 && op <= 7){
      if((a != 0.f) | (b != 0.f))
        return (op & 1) ? (a < b ? a : b) : (a > b ? a : b);
    }else if(op==8) return (f32)__builtin_fabs((f64)a - (f64)b);
    else if(op==9) return a*b;
    else if(op==10) return (f32)(2.0 - (f64)a*(f64)b);
    else if(op==11) return (f32)((3.0 - (f64)a*(f64)b)*0.5);
  }
  return (swr_fop2_32)(op,a,b);
}
#define swr_fop2_32(op,a,b) ps5_lane_op32_((op),(a),(b))
/* Comparisons against zero and sample conversions are emitted once
   per lane. Preserve unordered comparisons and saturate before casts. */
SWR_INLINE u32 ps5_cmp_zero_(int op, f32 x){
  switch(op){
    case 0: return -(u32)(x==0.f);
    case 1: return -(u32)(x>=0.f);
    case 2: return -(u32)(x>0.f);
    case 5: return -(u32)(x<=0.f);
    case 6: return -(u32)(x<0.f);
    default: return (swr_fcmz_32)(op,x);
  }
}
SWR_INLINE u32 ps5_sample_int_(f32 x,int rm,int uns){
  if(x!=x) return 0;
  switch(rm){
#if defined(__clang__) && __has_builtin(__builtin_roundevenf)
    case 0: x=__builtin_roundevenf(x); break;
#endif
    case 1: x=__builtin_ceilf(x); break;
    case 2: x=__builtin_floorf(x); break;
    case 3: break;
    default: return (swr_fcvt_32)(x,rm,uns);
  }
  if(uns){
    if(x<=0.f) return 0;
    if(x>=0x1p32f) return 0xffffffffu;
    return (u32)x;
  }
  if(x>=0x1p31f) return 0x7fffffffu;
  if(x<=-0x1p31f) return 0x80000000u;
  return (u32)(i32)x;
}
#define swr_fcmz_32(op,x) ps5_cmp_zero_((op),(x))
#define swr_fcvt_32(x,rm,uns) ps5_sample_int_((x),(rm),(uns))
"""
        end = cpu_h.rindex("\n#endif")
        cpu_h = cpu_h[:end] + lane_ops + _estimate_code() + cpu_h[end:]
    # Remove per-lane NaN branch + external swr_fnan* call in hot SIMD chunks so Clang -O3 -mavx2
    # auto-vectorizes NEON 4x32-bit FADD/FSUB/FMUL into single vaddps/vsubps/vmulps (4x-6x faster Wwise FFT/IMDCT).
    fnan_block = (
        "#define FNAN2_32(res,x,y) ({ f32 r_=(res); r_!=r_? swr_fnan2_32((x),(y)) : r_; })\n"
        "#define FNAN2_64(res,x,y) ({ f64 r_=(res); r_!=r_? swr_fnan2_64((x),(y)) : r_; })\n"
        "#define FNAN3_32(res,d,x,y) ({ f32 r_=(res); r_!=r_? swr_fnan3_32((d),(x),(y)) : r_; })\n"
        "#define FNAN3_64(res,d,x,y) ({ f64 r_=(res); r_!=r_? swr_fnan3_64((d),(x),(y)) : r_; })"
    )
    if fnan_block in cpu_h:
        cpu_h = cpu_h.replace(
            fnan_block,
            "#define FNAN2_32(res,x,y) (res)\n"
            "#define FNAN2_64(res,x,y) (res)\n"
            "#define FNAN3_32(res,d,x,y) (res)\n"
            "#define FNAN3_64(res,d,x,y) (res)",
            1,
        )
    dst = inc_dir / "cpu.h"
    if not dst.is_file() or dst.read_text(encoding="utf-8") != cpu_h:
        dst.write_text(cpu_h, encoding="utf-8", newline="\n")
    return inc_dir


def load_chunk_tiers(path: Path | None) -> dict[str, str]:
    """Parse hot_chunks.txt into {chunk_filename: 'O2' | 'O3'}. Optional 2nd token 'O3' selects superhot tier."""
    if not path or not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        parts = s.split()
        cname = parts[0] if parts[0].endswith(".c") else f"{parts[0]}.c"
        tier = "O3" if (len(parts) >= 2 and parts[1].upper() == "O3") else "O2"
        out[cname] = tier
    return out


def load_hot_chunks(path: Path | None) -> set[str]:
    return set(load_chunk_tiers(path).keys())


# Guest VA ranges empirically profiled on live PS5 gameplay (52,241 active samples) promoted by address
# regardless of chunk numbering (immune to AOT discover_entries / game update chunk shifts).
SUPERHOT_O3_RANGES: tuple[tuple[int, int], ...] = (
    (0x40030000, 0x40060000),  # #1 (17.2%) + #18 + #21: UE5 core allocator/dispatch
    (0x400D0000, 0x400F0000),  # #2 (11.5%) + #15: UE5 TaskGraph / threading core
    (0x41160000, 0x41170000),  # #3 (11.5%): UE5 hot tick / scene loop
    (0x41530000, 0x415B0000),  # #4 (10.6%) + #5 (7.9%) + #10 + #22: Render/Scene/Workers (20.4% total!)
    (0x41600000, 0x41630000),  # #16 + #17 + #24: UE5 scene/mesh/cull hot loop
    (0x41AE0000, 0x41AF0000),  # #14 (0.9%): UE5 animation/physics worker
    (0x41DA0000, 0x41DD0000),  # #9 (1.4%) + #25: UE5 actor/character update
    (0x46980000, 0x46B80000),  # #6,#8,#11,#12,#13,#19,#20 (~9.7%): Wwise audio DSP / mixer / codecs
    (0x49FD0000, 0x49FF0000),  # #7 (2.6%) + #27: Switch 2 SDK mutex/condvar/sync hot path
)
HOT_O2_RANGES: tuple[tuple[int, int], ...] = (
    (0x404A0000, 0x404B0000),  # #23 (0.5%)
    (0x41920000, 0x41930000),  # #28 (0.4%)
    (0x42C50000, 0x42C60000),  # #30 (0.4%)
    (0x438E0000, 0x438F0000),  # #26 (0.4%)
    (0x43C80000, 0x43C90000),  # #29 (0.4%)
)
WWISE_DSP_RANGES: tuple[tuple[int, int], ...] = SUPERHOT_O3_RANGES
_RE_FN_DEF_BYTES = re.compile(rb"(?m)^(?:void F_|SWR_FN\(F_)([0-9A-Fa-f]{8,})[)\(][^\n]*\{")


def discover_address_range_chunks(
    build_dir: Path,
    ranges: tuple[tuple[int, int], ...] = SUPERHOT_O3_RANGES,
) -> list[str]:
    """Return sorted code_*.c filenames containing recompiled functions inside any [lo, hi) VA range."""
    matched: list[str] = []
    for p in sorted(build_dir.glob("code_*.c")):
        data = p.read_bytes()
        addrs = [int(m.group(1), 16) for m in _RE_FN_DEF_BYTES.finditer(data)]
        if not addrs:
            continue
        c_lo, c_hi = min(addrs), max(addrs)
        if any(c_hi >= r_lo and c_lo < r_hi for r_lo, r_hi in ranges):
            matched.append(p.name)
    return matched


def _entry_table_is_complete(path: Path) -> bool:
    with path.open("rb") as table:
        header = table.read(8)
        if len(header) != 8:
            return False
        magic, count = struct.unpack("<II", header)
        size = os.fstat(table.fileno()).st_size
        # Each entry contributes a 32-bit offset and a 32-bit function index.
        return magic == ENT_TABLE_MAGIC and count > 0 and size == 8 + count * 8


def stage_ps5_module_c(build_dir: Path, game_data: Path) -> tuple[Path, Path]:
    """Offload ENT_OFF/ENT_FN (28.6 MiB .rodata) to ent_table.bin and ENT_ADDR/ENT_PTR (57.1 MiB .bss) to DMEM calloc."""
    mod_src = build_dir / "module.c"
    mod_out = build_dir / "module_ps5.c"
    ent_bin = game_data / "ent_table.bin"

    if (
        mod_out.is_file()
        and ent_bin.is_file()
        and mod_out.stat().st_mtime_ns >= max(mod_src.stat().st_mtime_ns, Path(__file__).stat().st_mtime_ns)
        and ent_bin.stat().st_mtime >= mod_src.stat().st_mtime
        and _entry_table_is_complete(ent_bin)
    ):
        print(f"[mod] Reusing {mod_out.name} + {ent_bin} ({ent_bin.stat().st_size / (1024*1024):.1f} MiB)")
        return mod_out, ent_bin

    t0 = time.time()
    print(f"[mod] Offloading ENT_OFF/ENT_FN/ENT_ADDR/ENT_PTR from {mod_src.name} -> {ent_bin} ...")
    ent_off_vals: array.array | None = None
    ent_fn_vals: array.array | None = None
    ent_count = 0
    out_lines: list[str] = [
        "#include <stdio.h>\n",
        "#include <stdlib.h>\n",
        "extern void orbitals_ps5_klog(const char *msg);\n",
    ]
    re_off = re.compile(r"^static const u32 ENT_OFF\[(\d+)\]=\{(.*)\};$")
    re_fn = re.compile(r"^static const u32 ENT_FN\[(\d+)\]=\{(.*)\};$")
    re_bss = re.compile(r"^static u64 ENT_ADDR\[(\d+)\]; static GuestFn ENT_PTR\[(\d+)\];$")
    re_loop = re.compile(
        r"^\s*for\(u32 i=0;i<(\d+);i\+\+\)\{\s*ENT_ADDR\[i\]=(0x[0-9A-Fa-f]+ULL)\+ENT_OFF\[i\];\s*ENT_PTR\[i\]=FNS\[ENT_FN\[i\]\];\s*\}$"
    )

    with mod_src.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("static const u32 ENT_OFF["):
                m = re_off.match(s)
                assert m, "Failed to parse ENT_OFF line"
                ent_count = int(m.group(1))
                ent_off_vals = array.array("I", (int(x) for x in m.group(2).split(",")))
                assert len(ent_off_vals) == ent_count
                out_lines.append("/* ENT_OFF offloaded to external ent_table.bin (PS5 DMEM) */\n")
            elif s.startswith("static const u32 ENT_FN["):
                m = re_fn.match(s)
                assert m, "Failed to parse ENT_FN line"
                fn_count = int(m.group(1))
                assert fn_count == ent_count
                ent_fn_vals = array.array("I", (int(x) for x in m.group(2).split(",")))
                assert len(ent_fn_vals) == fn_count
                out_lines.append("/* ENT_FN offloaded to external ent_table.bin (PS5 DMEM) */\n")
            elif s.startswith("static u64 ENT_ADDR["):
                m = re_bss.match(s)
                assert m, "Failed to parse ENT_ADDR/ENT_PTR line"
                out_lines.append("static u64 *ENT_ADDR = NULL; static GuestFn *ENT_PTR = NULL;\n")
            elif "ENT_ADDR[i]=" in s and "ENT_OFF[i]" in s:
                m = re_loop.match(s)
                assert m, f"Failed to parse ENT init loop: {s}"
                cnt = int(m.group(1))
                cbase = m.group(2)
                out_lines.append(f""" if(!ENT_ADDR){{
   FILE *ef=fopen("/app0/Orbitals_data/ent_table.bin", "rb");
   if(!ef) ef=fopen("{PS5_ENT_TABLE_RUNTIME_PATH}", "rb");
   u32 hdr[2], block[1024];
   int ok=ef && fread(hdr, sizeof(*hdr), 2, ef)==2 && hdr[0]==0x{ENT_TABLE_MAGIC:08X}u && hdr[1]=={cnt}u;
   u64 *addrs=ok ? malloc({cnt}u * sizeof(*addrs)) : NULL;
   GuestFn *ptrs=addrs ? malloc({cnt}u * sizeof(*ptrs)) : NULL;
   ok=ok && addrs && ptrs;
   /* The file stores all address offsets first, followed by all function indices. */
   for(int table=0;ok && table<2;table++){{
     for(u32 pos=0;ok && pos<{cnt}u;){{
       u32 n={cnt}u-pos;
       if(n>sizeof(block)/sizeof(*block)) n=sizeof(block)/sizeof(*block);
       if(fread(block, sizeof(*block), n, ef)!=n){{ ok=0; break; }}
       if(table==0) for(u32 j=0;j<n;j++) addrs[pos+j]={cbase}+block[j];
       else for(u32 j=0;j<n;j++){{
         if(block[j]>=sizeof(FNS)/sizeof(*FNS)){{ ok=0; break; }}
         ptrs[pos+j]=FNS[block[j]];
       }}
       pos+=n;
     }}
   }}
   if(ef) fclose(ef);
   if(!ok){{
     free(addrs); free(ptrs);
     orbitals_ps5_klog("[orbitals-ps5] FATAL: failed to load {PS5_ENT_TABLE_RUNTIME_PATH}\\n");
     return NULL;
   }}
   ENT_ADDR=addrs; ENT_PTR=ptrs;
   orbitals_ps5_klog("[orbitals-ps5] loaded ent_table.bin ({cnt} entries) into DMEM\\n");
 }}
""")
            else:
                out_lines.append(line)

    assert ent_off_vals is not None and ent_fn_vals is not None and ent_count > 0
    ent_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = ent_bin.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as bf:
        bf.write(struct.pack("<II", ENT_TABLE_MAGIC, ent_count))
        bf.write(ent_off_vals.tobytes())
        bf.write(ent_fn_vals.tobytes())
    tmp_bin.replace(ent_bin)
    mod_tmp = mod_out.with_suffix(".c.tmp")
    mod_tmp.write_text("".join(out_lines), encoding="utf-8", newline="\n")
    mod_tmp.replace(mod_out)
    print(
        f"[mod] Wrote {ent_bin} ({ent_bin.stat().st_size / (1024*1024):.1f} MiB) & {mod_out.name} "
        f"({mod_out.stat().st_size / (1024*1024):.1f} MiB) in {time.time() - t0:.1f}s (-85.7 MiB from eboot.bin)"
    )
    return mod_out, ent_bin


def compile_code_archive(
    upstream: Path,
    build_dir: Path,
    gen_dir: Path,
    game_data: Path,
    obj_dir: Path,
    sdk_root: Path,
    opt: str,
    jobs: int,
    hot_chunks_file: Path | None = None,
) -> Path:
    kit, tools, info = load_kit(sdk_root)
    place = lambda s: s.replace("{kit}", str(kit))
    clang = str(tools / "clang")
    ar = str(tools / "llvm-ar") if (tools / "llvm-ar").is_file() else (shutil.which("llvm-ar") or "ar")

    ps5_inc = stage_ps5_cpu_h(upstream, gen_dir)
    ps5_inc_hot = stage_ps5_hot_cpu_h(upstream, gen_dir)
    hot_set = load_hot_chunks(hot_chunks_file)
    mod_ps5, _ = stage_ps5_module_c(build_dir, game_data)

    obj_dir.mkdir(parents=True, exist_ok=True)
    target_flags = [place(f) for f in info["target_flags"]]
    base_flags = target_flags + [
        "-march=znver2",
        "-mfma",
        "-mcx16",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
        "-fwrapv",
        "-foptimize-sibling-calls",
        "-fno-asynchronous-unwind-tables",
        "-fno-unwind-tables",
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
        "-g0",
        "-Wno-everything",
        f"-O{opt}",
        "-mllvm",
        "-rotation-max-header-size=0",
        "-mllvm",
        "-capture-tracking-max-uses-to-explore=5000",
        f"-I{ps5_inc}",
        f"-I{upstream / 'runtime'}",
    ]
    hot_flags = [
        "-O2" if f == f"-O{opt}" else (f"-I{ps5_inc_hot}" if f == f"-I{ps5_inc}" else f)
        for f in base_flags
    ]
    hot_flags.insert(hot_flags.index("-march=znver2") + 1, "-mavx2")
    # Superhot tier (-O3 -mavx2 with loop rotation enabled) for top-8 UE5 + Wwise DSP chunks
    superhot_flags: list[str] = []
    skip_next = False
    for idx_f, f in enumerate(hot_flags):
        if skip_next:
            skip_next = False
            continue
        if f == "-mllvm" and idx_f + 1 < len(hot_flags) and hot_flags[idx_f + 1] == "-rotation-max-header-size=0":
            skip_next = True
            continue
        superhot_flags.append("-O3" if f == "-O2" else f)

    o3_chunks = discover_address_range_chunks(build_dir, SUPERHOT_O3_RANGES)
    o2_chunks = discover_address_range_chunks(build_dir, HOT_O2_RANGES)
    if o3_chunks or o2_chunks:
        hot_tiers = {cname: "O2" for cname in o2_chunks}
        for cname in o3_chunks:
            hot_tiers[cname] = "O3"
        print(
            f"[cc] Address-range PGO auto-promoted {len(o3_chunks)} superhot (-O3 -mavx2) + "
            f"{len(hot_tiers) - len(o3_chunks)} hot (-O2 -mavx2) chunks (>82% live PS5 CPU)"
        )
    else:
        hot_tiers = load_chunk_tiers(hot_chunks_file) if hot_chunks_file else {}

    # Invalidate compiled objects when any selected guest module changes.
    sig = hashlib.sha256((
        " ".join(base_flags)
        + _sha256_file(build_dir / ".ps5_code_base.json")
        + (ps5_inc / "cpu.h").read_text(encoding="utf-8")
    ).encode("utf-8")).hexdigest()
    sig_file = obj_dir / ".flags_sig"
    if not sig_file.is_file() or sig_file.read_text(encoding="utf-8").strip() != sig:
        print(f"[cc] Compilation inputs changed -> clearing stale objects in {obj_dir}")
        for old_o in obj_dir.glob("*.o"):
            old_o.unlink(missing_ok=True)
        sig_file.write_text(sig + "\n", encoding="utf-8")

    # Selectively invalidate only chunks whose hot/superhot/cold tier changed
    hot_state_file = obj_dir / ".hot_chunks.json"
    prev_tiers: dict[str, str] = {}
    if hot_state_file.is_file():
        try:
            loaded = json.loads(hot_state_file.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                prev_tiers = {c: "O2" for c in loaded}
            elif isinstance(loaded, dict):
                prev_tiers = dict(loaded)
        except Exception:
            prev_tiers = {}
    all_keys = set(prev_tiers.keys()) | set(hot_tiers.keys())
    changed_hot = {k for k in all_keys if prev_tiers.get(k) != hot_tiers.get(k)}
    if changed_hot:
        print(f"[cc] Selective -O2/-O3 hot-chunk tier changed for {len(changed_hot)} files -> recompiling only those")
        for cname in sorted(changed_hot):
            (obj_dir / (Path(cname).stem + ".o")).unlink(missing_ok=True)
        hot_state_file.write_text(json.dumps(dict(sorted(hot_tiers.items())), indent=2) + "\n", encoding="utf-8")

    # Selectively invalidate only hot/superhot chunks when ps5_inc_hot/cpu.h changes (e.g. inline FMA3 fast-paths)
    hot_cpu_sig = hashlib.sha256((ps5_inc_hot / "cpu.h").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    hot_cpu_sig_file = obj_dir / ".hot_cpu_sig"
    if hot_tiers and (not hot_cpu_sig_file.is_file() or hot_cpu_sig_file.read_text(encoding="utf-8").strip() != hot_cpu_sig):
        print(f"[cc] ps5_inc_hot/cpu.h changed -> recompiling {len(hot_tiers)} hot/superhot chunks only")
        for cname in sorted(hot_tiers):
            (obj_dir / (Path(cname).stem + ".o")).unlink(missing_ok=True)
        hot_cpu_sig_file.write_text(hot_cpu_sig + "\n", encoding="utf-8")

    srcs = sorted(build_dir.glob("code_*.c"))
    srcs.append(mod_ps5)
    mod_id = build_dir / "module_identity.c"
    if mod_id.is_file():
        srcs.append(mod_id)

    t0 = time.time()
    total = len(srcs)
    done = 0
    failed: list[str] = []

    def _compile_one(src: Path) -> tuple[Path, str | None]:
        obj = obj_dir / (src.stem + ".o")
        if obj.is_file() and obj.stat().st_mtime >= src.stat().st_mtime and obj.stat().st_size > 0:
            return obj, None
        tier = hot_tiers.get(src.name)
        flags = superhot_flags if tier == "O3" else (hot_flags if tier == "O2" else base_flags)
        tmp_obj = obj.with_suffix(".o.tmp")
        tmp_obj.unlink(missing_ok=True)
        cmd = [clang, *flags, "-c", str(src), "-o", str(tmp_obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tmp_obj.unlink(missing_ok=True)
            return obj, f"{src.name}:\n{(res.stdout + res.stderr)[-2000:]}"
        tmp_obj.replace(obj)
        return obj, None

    objs: list[Path] = []
    print(f"[cc] Cross-compiling {total} generated C files for PS5 (-O{opt}, identity cpu.h, no unwind, jobs={jobs})...")
    print(f"[cc] 0/{total} (starting compilation)", flush=True)
    last_report = t0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_compile_one, s) for s in srcs]
        for fut in concurrent.futures.as_completed(futs):
            obj, err = fut.result()
            done += 1
            if err:
                failed.append(err)
            else:
                objs.append(obj)
            if done % 50 == 0 or done == total or time.time() - last_report >= 3:
                last_report = time.time()
                elapsed = last_report - t0
                rate = done / max(elapsed, 0.1)
                eta = (total - done) / max(rate, 0.01)
                print(f"  [cc] {done}/{total} ({elapsed:.0f}s elapsed, ~{eta:.0f}s left)", flush=True)

    if failed:
        print("\n".join(failed[:5]), file=sys.stderr)
        raise SystemExit(f"{len(failed)} generated files failed to compile")

    objs.sort()
    lib = obj_dir / "liborbitals_code_ps5.a"
    rsp = obj_dir / "code_objs.rsp"
    rsp.write_text("\n".join(f'"{o.as_posix()}"' for o in objs) + "\n", encoding="utf-8")
    tmp = obj_dir / "liborbitals_code_ps5.a.tmp"
    tmp.unlink(missing_ok=True)
    print(f"[ar] Archiving {len(objs)} objects -> {lib} ...")
    subprocess.run([ar, "rcsT", str(tmp), f"@{rsp}"], check=True)
    tmp.replace(lib)
    total_obj_mb = sum(o.stat().st_size for o in objs) / (1024 * 1024)
    print(f"[ok] {lib} ready ({len(objs)} objs, {total_obj_mb:.1f} MiB total .o, {time.time() - t0:.1f}s)")
    return lib


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate & cross-compile Orbitals C module for PS5.")
    ap.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--game-data", type=Path, default=PROJECT_ROOT / "build" / "game_data")
    ap.add_argument("--gen-dir", type=Path, default=PROJECT_ROOT / "build" / "game_gen_ps5")
    ap.add_argument("--obj-dir", type=Path, default=PROJECT_ROOT / "build" / "game_obj_ps5")
    ap.add_argument("--sdk", type=Path, default=SDK_ROOT)
    ap.add_argument("-O", dest="opt", default="s", choices=("0", "1", "2", "s", "z"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--hot-chunks", type=Path, default=PROJECT_ROOT / "ps5" / "hot_chunks.txt")
    ap.add_argument("--hints", type=Path, default=PROJECT_ROOT / "ps5" / "Orbitals.hints")
    ap.add_argument("--no-discover", action="store_true", help="Disable automatic PACIASP/BTI/gap AOT function discovery")
    args = ap.parse_args(argv)

    build_dir = generate_c(
        args.upstream.resolve(),
        args.game_data.resolve(),
        args.gen_dir.resolve(),
        hints_file=args.hints,
        discover=not args.no_discover,
    )
    compile_code_archive(
        args.upstream.resolve(),
        build_dir,
        args.gen_dir.resolve(),
        args.game_data.resolve(),
        args.obj_dir.resolve(),
        args.sdk.resolve(),
        args.opt,
        args.jobs,
        hot_chunks_file=args.hot_chunks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
