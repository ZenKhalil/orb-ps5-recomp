#!/usr/bin/env python3
# orbitals-ps5-recomp — Cross-compile upstream OrbitalsPCRecomp/runtime/nvn -> libnvn_ps5.a.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the Vulkan NVN2 renderer (runtime/nvn/) for PlayStation 5 without modifying upstream."""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UPSTREAM = PROJECT_ROOT / "third_party" / "upstream"
SDK_ROOT = PROJECT_ROOT / "third_party" / "ps5-sdk"
PS5_DIR = PROJECT_ROOT / "ps5"
COMPAT_INC = PS5_DIR / "nvn_compat"


def write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


VULKAN_REQUIRED_SYMBOLS = (
    "VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME",
    "VkPhysicalDeviceLineRasterizationFeaturesKHR",
    "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR",
    "VkPhysicalDeviceIndexTypeUint8FeaturesKHR",
    "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR",
    "VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME",
)


def select_vulkan_headers(upstream: Path, *, candidates=None) -> Path:
    if candidates is None:
        candidates = [
            Path("/usr/local/include"),
            upstream / "runtime/edenvk/deps/vulkan-headers/include",
            Path("/usr/include"),
        ]
        if bundled := os.environ.get("ORBITALS_VULKAN_INCLUDE"):
            candidates.insert(0, Path(bundled))

    diagnostics = []

    for root in candidates:
        root = Path(root).resolve()
        header = root / "vulkan/vulkan.h"
        core = root / "vulkan/vulkan_core.h"

        if not header.is_file() or not core.is_file():
            diagnostics.append(f"{root}: missing Vulkan headers")
            continue

        content = core.read_text(encoding="utf-8")
        missing = [s for s in VULKAN_REQUIRED_SYMBOLS if s not in content]

        if missing:
            diagnostics.append(f"{root}: outdated headers: {', '.join(missing)}")
            continue

        if not (root / "vk_video").is_dir():
            diagnostics.append(f"{root}: missing vk_video headers")
            continue

        return root

    raise RuntimeError(
        "Compatible Vulkan headers not found. "
        "Use the updated offline Builder image or install compatible Khronos headers. "
        + "; ".join(diagnostics)
    )


def verify_vulkan_headers(upstream: Path, sdk_root: Path) -> Path:
    root = select_vulkan_headers(upstream)
    kit = sdk_root / "kit"
    info = json.loads((kit / "kit.json").read_text(encoding="utf-8"))
    flags = [f.replace("{kit}", str(kit)) for f in info["target_flags"]]

    fixture = """
#include <vulkan/vulkan.h>

int main(void) {
    VkPhysicalDeviceLineRasterizationFeaturesKHR line = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR
    };
    VkPhysicalDeviceIndexTypeUint8FeaturesKHR index = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR
    };
    return sizeof(line) + sizeof(index)
        + sizeof(VK_KHR_LINE_RASTERIZATION_EXTENSION_NAME)
        + sizeof(VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME);
}
"""

    result = subprocess.run(
        [
            str(sdk_root / "tools/bin/clang"),
            *flags,
            "-isystem", str(root),
            "-fsyntax-only", "-x", "c", "-"
        ],
        input=fixture,
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"Vulkan compatibility check failed for {root}: "
            + result.stderr
        )

    return root


def stage_vulkan_headers(include_dir: Path, upstream: Path) -> Path:
    import hashlib

    root = select_vulkan_headers(upstream)
    include_dir.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()

    for name in ("vulkan", "vk_video"):
        src = root / name
        dst = include_dir / name

        if dst.is_symlink():
            if dst.readlink() != src:
                dst.unlink()
                dst.symlink_to(src, target_is_directory=True)
        elif dst.exists():
            raise RuntimeError(
                f"Unexpected existing Vulkan staging directory: {dst}. "
                "No files were removed."
            )
        else:
            dst.symlink_to(src, target_is_directory=True)

        for header in sorted(src.rglob("*.h")):
            digest.update(header.relative_to(root).as_posix().encode("utf-8"))
            digest.update(header.read_bytes())

    write_if_changed(
        include_dir / ".vulkan-headers.sha256",
        digest.hexdigest() + chr(10),
    )

    return include_dir


def _atomic_tool_output(command, **kwargs):
    command = list(command)
    index = command.index("-o") + 1
    target = Path(command[index])
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.unlink(missing_ok=True)
    command[index] = str(temp)
    result = subprocess.run(command, **kwargs)
    if result.returncode == 0:
        temp.replace(target)
    else:
        temp.unlink(missing_ok=True)
    return result


def build_builtin_shaders(nvn_dir: Path, out_dir: Path) -> None:
    glslang = shutil.which("glslang") or shutil.which("glslangValidator")
    if not glslang:
        raise FileNotFoundError("glslang or glslangValidator is required to compile built-in NVN shaders")
    shader_dir = nvn_dir / "vk" / "shaders"
    fsr_inputs = list((shader_dir / "fidelityfx").glob("*")) if (shader_dir / "fidelityfx").is_dir() else []
    for f in sorted(shader_dir.iterdir()):
        if not f.is_file():
            continue
        name = f.name
        if name.startswith("test_") and name != "test_fill.comp":
            continue
        var = name.replace(".", "_")
        out = out_dir / f"{var}.h"
        if name == "present.frag":
            # Stage a PS5 copy of present.frag that alpha-blends set=1 hud_tex in the same single draw pass
            # whenever pc.sharp.w > 0.5 (zero extra pipeline, zero hardware blend quirk on RADV NAVI21).
            pf_src = f.read_text(encoding="utf-8")
            assert "layout(set = 0, binding = 0) uniform sampler2D src;" in pf_src, "present.frag src anchor missing"
            pf_src = pf_src.replace(
                "layout(set = 0, binding = 0) uniform sampler2D src;",
                "layout(set = 0, binding = 0) uniform sampler2D src;\n"
                "layout(set = 1, binding = 0) uniform sampler2D hud_tex;",
                1,
            )
            pf_src = pf_src.replace(
                "void main() {",
                "vec3 compose_hud(vec3 base) {\n"
                "    if (pc.sharp.w > 0.5) {\n"
                "        vec2 display_size = pc.misc.x == 3.0 ? pc.misc.zw : pc.sharp.yz;\n"
                "        vec2 huv = gl_FragCoord.xy / max(display_size, vec2(1.0));\n"
                "        vec4 h = texture(hud_tex, huv);\n"
                "        return mix(base, h.rgb, h.a);\n"
                "    }\n"
                "    return base;\n"
                "}\n"
                "void main() {",
                1,
            )
            pf_src = pf_src.replace("o = vec4(texture(src, uv).rgb, 1.0); return;", "o = vec4(compose_hud(texture(src, uv).rgb), 1.0); return;", 1)
            pf_src = pf_src.replace("o = vec4(presentEasu(), 1.0); return;", "o = vec4(compose_hud(presentEasu()), 1.0); return;", 1)
            pf_src = pf_src.replace("o = vec4(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 1.0);", "o = vec4(compose_hud(mix(mix(a, b, f.x), mix(c, d, f.x), f.y)), 1.0);", 1)
            pf_src = pf_src.replace("o = vec4(c, 1.0);", "o = vec4(compose_hud(c), 1.0);", 1)
            staged_pf = out_dir / "present_ps5.frag"
            write_if_changed(staged_pf, pf_src)
            r = _atomic_tool_output(
                [glslang, "-V", "--target-env", "vulkan1.3", f"-I{shader_dir}", "--vn", f"{var}_spv", "-o", str(out), str(staged_pf)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise SystemExit(f"glslang failed on present_ps5.frag:\n{r.stdout}{r.stderr}")
            continue
        inputs = [f]
        if out.is_file() and out.stat().st_mtime >= max(p.stat().st_mtime for p in inputs):
            continue
        r = _atomic_tool_output(
            [glslang, "-V", "--target-env", "vulkan1.3", "--vn", f"{var}_spv", "-o", str(out), str(f)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise SystemExit(f"glslang failed on {name}:\n{r.stdout}{r.stderr}")

    hud_frag = PS5_DIR / "orbitals_hud.frag"
    if hud_frag.is_file():
        hud_out = out_dir / "orbitals_hud_frag.h"
        if not hud_out.is_file() or hud_out.stat().st_mtime < hud_frag.stat().st_mtime:
            r = _atomic_tool_output(
                [glslang, "-V", "--target-env", "vulkan1.3", "--vn", "orbitals_hud_frag_spv", "-o", str(hud_out), str(hud_frag)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise SystemExit(f"glslang failed on orbitals_hud.frag:\n{r.stdout}{r.stderr}")

    fg_shader_dir = PS5_DIR / "shaders"
    for fg_name in ("fg_luma.comp", "fg_flow.comp", "fg_warp.comp"):
        fg_src = fg_shader_dir / fg_name
        if not fg_src.is_file():
            continue
        fg_var = fg_name.replace(".", "_")
        fg_out = out_dir / f"{fg_var}.h"
        inputs = [fg_src]
        if fg_name in ("fg_flow.comp", "fg_warp.comp"):
            inputs.append(fg_shader_dir / "fg_scene_cut.glsl")
        if not fg_out.is_file() or fg_out.stat().st_mtime < max(p.stat().st_mtime for p in inputs):
            r = _atomic_tool_output(
                [glslang, "-V", "--target-env", "vulkan1.3", "--vn", f"{fg_var}_spv", "-o", str(fg_out), str(fg_src)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise SystemExit(f"glslang failed on {fg_name}:\n{r.stdout}{r.stderr}")


def compat_headers_mtime() -> float:
    mtimes = [p.stat().st_mtime for p in COMPAT_INC.glob("*.h") if p.is_file()]
    for hname in ("orbitals_plat_ps5.h", "orbitals_hud_ps5.h", "orbitals_fg_ps5.h"):
        hp = PS5_DIR / hname
        if hp.is_file():
            mtimes.append(hp.stat().st_mtime)
    return max(mtimes) if mtimes else 0.0


def stage_patched_nvn_file(src: Path, staged_dir: Path) -> Path:
    """Apply minimal PS5 FreeBSD/DMEM/16K-page overrides into build/nvn_ps5/staged/ without touching upstream."""
    name = src.name
    if name not in ("hle_nvn.c", "hle_nvn_registry.gen.c", "vk_dev.c", "vk_mem.c", "vk_tex.c", "nxs_rt.c", "vk_shader.c", "vk_pipe.c", "vk_present.c", "vk_replay.c"):
        return src

    text = src.read_text(encoding="utf-8")
    if name == "hle_nvn.c":
        # Implement the window-builder getter and its guest ABI adapter.
        setter = "NVN(nvnWindowBuilderSetPresentInterval, void, NVNwindowBuilder *b, int v) { WB(b)->interval = v; }"
        getter = """
NVN(nvnWindowBuilderGetPresentInterval, int, const NVNwindowBuilder *b) {
    return ((const win_builder_t *)b)->interval;
}

NXRT_API void adapter_nvnWindowBuilderGetPresentInterval(NxwGuestCpu *cpu) {
    const NVNwindowBuilder *b = (const NVNwindowBuilder *)(uintptr_t)cpu->x[0];
    int r = h_nvnWindowBuilderGetPresentInterval(b);
    cpu->x[0] = (uint64_t)(int64_t)r;
}
"""
        assert text.count(setter) == 1
        text = text.replace(setter, setter + getter, 1)
        # Enable built-in C SHA-256 (upstream gates it on __linux__)
        text = text.replace(
            "#ifdef __linux__\n/* Linux: a plain SHA-256",
            "#if 1\n/* PS5/Linux: a plain SHA-256",
            1,
        )
    elif name == "hle_nvn_registry.gen.c":
        # Replace the generated stub with the implemented adapter.
        old = r"""NXRT_API void adapter_nvnWindowBuilderGetPresentInterval(NxwGuestCpu *cpu) {
    static uint8_t seen; nxrt_stub_log("nvnWindowBuilderGetPresentInterval", "nvn_protos.h", &seen, cpu);
    cpu->x[0] = cpu->x[1] = 0; memset(cpu->q, 0, 4 * 16);
}"""
        new = "NXRT_API void adapter_nvnWindowBuilderGetPresentInterval(NxwGuestCpu *cpu);"

        assert text.count(old) == 1
        text = text.replace(old, new, 1)

        old_entry = '{"nvnWindowBuilderGetPresentInterval", NXRT_HLE_NVN, 0, "nvn_protos.h", NULL, adapter_nvnWindowBuilderGetPresentInterval}'
        new_entry = '{"nvnWindowBuilderGetPresentInterval", NXRT_HLE_NVN, 1, "hle_nvn.c", NULL, adapter_nvnWindowBuilderGetPresentInterval}'

        assert text.count(old_entry) == 1
        text = text.replace(old_entry, new_entry, 1)
    elif name == "vk_dev.c":
        # A recording can start after the completion thread snapshots the slots,
        # including while it runs a destructor outside the retirement lock. Never
        # apply that snapshot (or its idle shortcut) to a later recording.
        snapshot = "    uint64_t vks_oldest_recording(uint64_t *assigned);"
        for old, new in (
            (snapshot, "    uint64_t vks_take_seq(void);\n"
             "    const uint64_t through = vks_take_seq();\n" + snapshot),
            ("atomic_load(&g_vk.presents), 0, 1, fn, arg", "atomic_load(&g_vk.presents), vks_take_seq(), 1, fn, arg"),
            ("if (!g_ret[i].known &&", "if (g_ret[i].seq <= through && !g_ret[i].known &&"),
            ("if (g_ret[i].known &&", "if (g_ret[i].seq <= through && g_ret[i].known &&"),
        ):
            if text.count(old) != 1:
                raise ValueError(f"vk_dev.c retirement anchor missing or ambiguous: {old}")
            text = text.replace(old, new, 1)

        # Golden Rule 2.2: Enable VK_EXT_external_memory_host on PS5 RADV NAVI21 for zero-copy UMA NVN pools
        text = text.replace(
            '#include "vk_internal.h"',
            '#include "vk_internal.h"\n'
            'int g_ps5_ext_mem_host = 0;\n'
            'PFN_vkGetMemoryHostPointerPropertiesEXT g_ps5_vkGetMemHostProps = NULL;\n'
            'VkDeviceSize g_ps5_host_mem_align = 65536;\n',
            1,
        )
        assert "    free(de);\n" in text, "vk_dev.c free(de) anchor missing"
        text = text.replace(
            "    free(de);\n",
            "    if (has_ext(de, nde, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) && !NOEXT(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) && nd < 64) {\n"
            "        dexts[nd++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;\n"
            "        g_ps5_ext_mem_host = 1;\n"
            "    }\n"
            "    free(de);\n",
            1,
        )
        load_anchor = '    if (vkf_load_device(g_vk.dev)) { VKRED("the Vulkan device lacks core entry points"); return -1; }'
        assert load_anchor in text, "vk_dev.c vkf_load_device anchor missing"
        text = text.replace(
            load_anchor,
            load_anchor + "\n"
            "    if (g_ps5_ext_mem_host) {\n"
            "        VkPhysicalDeviceExternalMemoryHostPropertiesEXT emhp_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, NULL, 0};\n"
            "        VkPhysicalDeviceProperties2 pp_emh_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &emhp_};\n"
            "        vkGetPhysicalDeviceProperties2(g_vk.pd, &pp_emh_);\n"
            "        g_ps5_host_mem_align = emhp_.minImportedHostPointerAlignment ? emhp_.minImportedHostPointerAlignment : 65536;\n"
            "        g_ps5_vkGetMemHostProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(g_vk.dev, \"vkGetMemoryHostPointerPropertiesEXT\");\n"
            "        VKLOG(\"PS5 UMA external_memory_host: enabled=%d fn=%d minAlign=%llu\", g_ps5_ext_mem_host, g_ps5_vkGetMemHostProps != NULL, (unsigned long long)g_ps5_host_mem_align);\n"
            "    } else {\n"
            "        VKLOG(\"PS5 UMA external_memory_host: NOT advertised by device\");\n"
            "    }",
            1,
        )
    elif name == "vk_mem.c":
        # 1) Match PS5 16 KiB hardware page size (getpagesize() == 16384)
        text = text.replace("enum { PAGE = 4096,", "enum { PAGE = 16384,", 1)
        # 1b) On PS5 (16 KiB HW pages), keep HOT_STREAK = 3 and staggered per-pool cooling every 600 frames:
        # preserves locked 30.00 FPS (60 FPS FrameGen) in cutscenes (<1.5 ms mprotect) while preventing
        # the 49 MB/frame stale hot-page upload bloat observed at HOT_COOL_FRAMES = 1800 in 2P settlement.
        text = text.replace("HOT_STREAK = 3, HOT_COOL_FRAMES = 240", "HOT_STREAK = 3, HOT_COOL_FRAMES = 600", 1)
        text = text.replace("((key >> 12) * 0x9E3779B1u)", "((key >> 14) * 0x9E3779B1u)", 1)
        # 2) Shrink writeback ring from 256 MiB -> 64 MiB for PS5 memory headroom
        text = text.replace("enum { WR_SIZE = 256u << 20 };", "enum { WR_SIZE = 64u << 20 };", 1)
        # 3) PS5 is UMA (DMEM is DEVICE_LOCAL): do not avoid DEVICE_LOCAL for staging ring / overflow
        text = text.replace(
            "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,",
            "VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,",
        )
        if len(text) > 1000:
            # 4) Stagger hot-page cooling across pools so no single frame ever triggers a mass mprotect storm
            cool_anchor = (
                "    if (frame % HOT_COOL_FRAMES == 0) {   // hot pages cool down: protected again at their next copy; written again, they come back within HOT_STREAK frames\n"
                "        AcquireSRWLockShared(&g_lk);\n"
                "        for (int i = 0; i < g_npool; i++) { pool_t_ *p = g_pool[i]; for (uint64_t k = 0; k < p->npages; k++) if (p->hot[k]) { p->hot[k] = 0; p->up[k] = 0; p->streak[k] = 0; } p->hot_n = 0; }   // copied (and protected) again at the next sync\n"
                "        ReleaseSRWLockShared(&g_lk);\n"
                "    }"
            )
            assert cool_anchor in text, "vk_mem.c hot-cool anchor missing"
            text = text.replace(
                cool_anchor,
                "    {   // PS5: stagger hot-page cooling across pools (1/HOT_COOL_FRAMES per frame) to avoid TLB shootdown spikes\n"
                "        uint64_t slot_ = frame % HOT_COOL_FRAMES;\n"
                "        AcquireSRWLockShared(&g_lk);\n"
                "        for (int i = (int)slot_; i < g_npool; i += HOT_COOL_FRAMES) { pool_t_ *p = g_pool[i]; if (!p->hot_n) continue; for (uint64_t k = 0; k < p->npages; k++) if (p->hot[k]) { p->hot[k] = 0; p->up[k] = 0; p->streak[k] = 0; } p->hot_n = 0; }\n"
                "        ReleaseSRWLockShared(&g_lk);\n"
                "    }",
                1,
            )
            # 5) Hoist pool_find + g_lk outside wd_land's 5,000-block/frame loop and dedupe per-16K pre-writes
            wd_anchor = (
                "    for (uint32_t k = 0; k < n; k++, r += 68) {\n"
                "        uint64_t blk = r[0], m = (uint64_t)r[2] << 32 | r[1]; const uint32_t *a = r + 4;\n"
                "        if (!m || blk >= w->nblk) continue;\n"
                "        uint64_t i0 = 64 * blk + (uint64_t)__builtin_ctzll(m), i1 = 64 * blk + 64 - (uint64_t)__builtin_clzll(m);\n"
                "        dm_guest_write_prepare(g + i0, (size_t)(i1 - i0) * 4);\n"
                "        for (uint64_t mm = m; mm; mm &= mm - 1) { int j = __builtin_ctzll(mm); g[64 * blk + j] = a[j]; changed++; }\n"
                "        AcquireSRWLockShared(&g_lk);\n"
                "        { pool_t_ *p = pool_find((uintptr_t)w->addr, w->len);\n"
                "          if (p) { uint64_t cpg = UINT64_MAX; uint32_t *sp = NULL;\n"
                "              for (uint64_t mm = m; mm; mm &= mm - 1) { int j = __builtin_ctzll(mm); uint64_t off = w->addr + 4 * (64 * blk + j) - p->base;\n"
                "                  if (off / PAGE != cpg) { cpg = off / PAGE; sp = shadow_page(p, cpg); }\n"
                "                  if (sp) sp[(off % PAGE) / 4] = a[j]; } } }\n"
                "        ReleaseSRWLockShared(&g_lk);\n"
                "    }"
            )
            assert wd_anchor in text, "vk_mem.c wd_land loop anchor missing"
            text = text.replace(
                wd_anchor,
                "    { uint64_t last_pg_ = UINT64_MAX;\n"
                "      AcquireSRWLockShared(&g_lk);\n"
                "      pool_t_ *p = pool_find((uintptr_t)w->addr, w->len);\n"
                "      uint64_t cpg = UINT64_MAX; uint32_t *sp = NULL;\n"
                "      for (uint32_t k = 0; k < n; k++, r += 68) {\n"
                "          uint64_t blk = r[0], m = (uint64_t)r[2] << 32 | r[1]; const uint32_t *a = r + 4;\n"
                "          if (!m || blk >= w->nblk) continue;\n"
                "          uint64_t i0 = 64 * blk + (uint64_t)__builtin_ctzll(m), i1 = 64 * blk + 64 - (uint64_t)__builtin_clzll(m);\n"
                "          uintptr_t p0_ = ((uintptr_t)(g + i0)) >> 14, p1_ = ((uintptr_t)(g + i1) - 1u) >> 14;\n"
                "          if (p0_ != last_pg_ || p1_ != last_pg_) { dm_guest_write_prepare(g + i0, (size_t)(i1 - i0) * 4); last_pg_ = p1_; }\n"
                "          for (uint64_t mm = m; mm; mm &= mm - 1) { int j = __builtin_ctzll(mm); g[64 * blk + j] = a[j]; changed++; }\n"
                "          if (p) {\n"
                "              for (uint64_t mm = m; mm; mm &= mm - 1) { int j = __builtin_ctzll(mm); uint64_t off = w->addr + 4 * (64 * blk + j) - p->base;\n"
                "                  if (off / PAGE != cpg) { cpg = off / PAGE; sp = shadow_page(p, cpg); }\n"
                "                  if (sp) sp[(off % PAGE) / 4] = a[j]; }\n"
                "          }\n"
                "      }\n"
                "      ReleaseSRWLockShared(&g_lk);\n"
                "    }",
                1,
            )
            # 5b) Golden Rule 2.2: PS5 Zero-Copy UMA (VK_EXT_external_memory_host) for committed NVN pools <= 32 MiB
            text = text.replace(
                '#include "vk_mem.h"',
                '#include "vk_mem.h"\n'
                '#include "orbitals_plat_ps5.h"\n'
                'extern int g_ps5_ext_mem_host;\n'
                'extern PFN_vkGetMemoryHostPointerPropertiesEXT g_ps5_vkGetMemHostProps;\n'
                'extern VkDeviceSize g_ps5_host_mem_align;\n'
                'static _Atomic uint64_t s_uma_pools, s_uma_bytes;\n',
                1,
            )
            uma_field_anchor = "    uint32_t nvn_flags;           // the game's NVNmemoryPoolFlags (vkm_pool_flags): CPU_NO_ACCESS = the CPU never reads or writes it\n} pool_t_;"
            assert uma_field_anchor in text, "vk_mem.c pool_t_ nvn_flags anchor missing"
            text = text.replace(
                uma_field_anchor,
                "    uint32_t nvn_flags;           // the game's NVNmemoryPoolFlags (vkm_pool_flags): CPU_NO_ACCESS = the CPU never reads or writes it\n"
                "    int uma; VkDeviceMemory uma_mem;\n"
                "} pool_t_;",
                1,
            )
            uma_free_anchor = (
                "    if (p->sparse) { for (uint64_t g = 0; g < p->ngran; g++) vk_free_mem(&p->gran[g]); free(p->gran); }\n"
                "    else for (int k = 0; k < p->nwin; k++) vk_free_mem(&p->mem[k]);"
            )
            assert uma_free_anchor in text, "vk_mem.c pool_free anchor missing"
            text = text.replace(
                uma_free_anchor,
                "    if (p->uma) { if (p->uma_mem) { vkFreeMemory(g_vk.dev, p->uma_mem, NULL); atomic_fetch_sub(&s_uma_pools, 1); atomic_fetch_sub(&s_uma_bytes, p->size); } }\n"
                "    else if (p->sparse) { for (uint64_t g = 0; g < p->ngran; g++) vk_free_mem(&p->gran[g]); free(p->gran); }\n"
                "    else for (int k = 0; k < p->nwin; k++) vk_free_mem(&p->mem[k]);",
                1,
            )
            uma_helper = (
                "static int ps5_uma_on(void) {\n"
                "    static int v = -1;\n"
                "    if (v < 0) {\n"
                "        const char *e = getenv(\"NXRT_VK_UMA_ZERO_COPY\");\n"
                "        v = (g_ps5_ext_mem_host && g_ps5_vkGetMemHostProps && (!e || *e != '0')) ? 1 : 0;\n"
                "    }\n"
                "    return v;\n"
                "}\n"
                "static int ps5_try_import_uma_pool(pool_t_ *p) {\n"
                "    static _Atomic int ok_log, fail_log;\n"
                "    if (!ps5_uma_on() || !p || !p->up || !p->hot || !p->committed) return 0;\n"
                "    if (p->size == 0 || p->size > (32u << 20) || (g_max_buffer && p->size > g_max_buffer)) return 0;\n"
                "    uint64_t align = (g_ps5_host_mem_align > PAGE) ? (uint64_t)g_ps5_host_mem_align : (uint64_t)PAGE;\n"
                "    if ((p->base % align) != 0 || (p->size % align) != 0) return 0;\n"
                "    if (!orbitals_vm_is_committed_range((uint64_t)p->base, p->size)) return 0;\n"
                "    if (!orbitals_vm_back_range((uint64_t)p->base, p->size, 0)) return 0;\n"
                "    VkExternalMemoryBufferCreateInfo embci = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};\n"
                "    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &embci, 0, p->size, g_usage, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};\n"
                "    VkBuffer b = VK_NULL_HANDLE;\n"
                "    VkResult r = vkCreateBuffer(g_vk.dev, &bci, NULL, &b);\n"
                "    if (r != VK_SUCCESS) {\n"
                "        if (atomic_fetch_add(&fail_log, 1) < 8) VKLOG(\"PS5 UMA import: vkCreateBuffer failed (%d) for %p+%#llx\", r, p->key, (unsigned long long)p->size);\n"
                "        return 0;\n"
                "    }\n"
                "    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_vk.dev, b, &mr);\n"
                "    VkMemoryHostPointerPropertiesEXT hpp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT, NULL, 0};\n"
                "    r = g_ps5_vkGetMemHostProps(g_vk.dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)p->base, &hpp);\n"
                "    uint32_t bits = (r == VK_SUCCESS) ? (mr.memoryTypeBits & hpp.memoryTypeBits) : 0u;\n"
                "    if (r != VK_SUCCESS || !bits || mr.size > p->size) {\n"
                "        if (atomic_fetch_add(&fail_log, 1) < 8) VKLOG(\"PS5 UMA import: hostProps r=%d mrBits=%#x hostBits=%#x mrSize=%#llx pSize=%#llx for %p\", r, mr.memoryTypeBits, hpp.memoryTypeBits, (unsigned long long)mr.size, (unsigned long long)p->size, p->key);\n"
                "        vkDestroyBuffer(g_vk.dev, b, NULL);\n"
                "        return 0;\n"
                "    }\n"
                "    int mt = vk_mem_type(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);\n"
                "    if (mt < 0) mt = vk_mem_type(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);\n"
                "    if (mt < 0) mt = vk_mem_type(bits, 0, 0);\n"
                "    if (mt < 0) { vkDestroyBuffer(g_vk.dev, b, NULL); return 0; }\n"
                "    VkMemoryAllocateFlagsInfo afi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};\n"
                "    VkImportMemoryHostPointerInfoEXT impi = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, g_vk.f12.bufferDeviceAddress ? &afi : NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)p->base};\n"
                "    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &impi, p->size, (uint32_t)mt};\n"
                "    VkDeviceMemory mem = VK_NULL_HANDLE;\n"
                "    r = vkAllocateMemory(g_vk.dev, &mai, NULL, &mem);\n"
                "    if (r != VK_SUCCESS) {\n"
                "        if (atomic_fetch_add(&fail_log, 1) < 8) VKLOG(\"PS5 UMA import: vkAllocateMemory failed (%d) mt=%d flags=%#x for %p+%#llx\", r, mt, g_vk.memp.memoryTypes[mt].propertyFlags, p->key, (unsigned long long)p->size);\n"
                "        vkDestroyBuffer(g_vk.dev, b, NULL);\n"
                "        return 0;\n"
                "    }\n"
                "    r = vkBindBufferMemory(g_vk.dev, b, mem, 0);\n"
                "    if (r != VK_SUCCESS) {\n"
                "        if (atomic_fetch_add(&fail_log, 1) < 8) VKLOG(\"PS5 UMA import: vkBindBufferMemory failed (%d) for %p+%#llx\", r, p->key, (unsigned long long)p->size);\n"
                "        vkFreeMemory(g_vk.dev, mem, NULL); vkDestroyBuffer(g_vk.dev, b, NULL);\n"
                "        return 0;\n"
                "    }\n"
                "    vk_name((uint64_t)b, VK_OBJECT_TYPE_BUFFER, \"nvn uma pool\");\n"
                "    p->buf[0] = b; p->win_lo[0] = 0; p->win_n[0] = p->size; p->nwin = 1;\n"
                "    p->sparse = 0; p->uma = 1; p->uma_mem = mem; p->bound = p->size;\n"
                "    atomic_fetch_add(&s_uma_pools, 1); atomic_fetch_add(&s_uma_bytes, p->size);\n"
                "    if (atomic_fetch_add(&ok_log, 1) < 8) VKLOG(\"PS5 UMA zero-copy pool imported: %p+%#llx mt=%d flags=%#x\", p->key, (unsigned long long)p->size, mt, g_vk.memp.memoryTypes[mt].propertyFlags);\n"
                "    return 1;\n"
                "}\n"
            )
            add_anchor = "void vkm_pool_add(const void *mem, uint64_t size) {"
            assert add_anchor in text, "vk_mem.c vkm_pool_add anchor missing"
            text = text.replace(add_anchor, uma_helper + "\n" + add_anchor, 1)
            sparse_anchor = "    p->sparse = g_vk.has.sparse_buffer && p->size >= (8u << 20);"
            assert sparse_anchor in text, "vk_mem.c p->sparse anchor missing"
            text = text.replace(
                sparse_anchor,
                "    if (ps5_try_import_uma_pool(p)) goto ps5_uma_register_;\n" + sparse_anchor,
                1,
            )
            reg_anchor = "    AcquireSRWLockExclusive(&g_lk);\n    if (g_npool < MAXPOOL)"
            assert reg_anchor in text, "vk_mem.c g_npool register anchor missing"
            text = text.replace(reg_anchor, "ps5_uma_register_:\n" + reg_anchor, 1)
            bind_anchor = "static int pool_bind(pool_t_ *p, uint64_t o, uint64_t n) {"
            assert bind_anchor in text, "vk_mem.c pool_bind anchor missing"
            text = text.replace(bind_anchor, bind_anchor + "\n    if (p->uma) return 0;", 1)
            needs_anchor = "static inline int page_needs(pool_t_ *p, uint64_t pg) {"
            assert needs_anchor in text, "vk_mem.c page_needs anchor missing"
            text = text.replace(needs_anchor, needs_anchor + "\n    if (p->uma) return 0;", 1)
            sync_anchor = "static uint64_t pool_sync(pool_t_ *p, uint64_t p0, uint64_t p1, VkCommandBuffer cb, uint64_t budget, uint64_t *stop_at) {"
            assert sync_anchor in text, "vk_mem.c pool_sync anchor missing"
            text = text.replace(sync_anchor, sync_anchor + "\n    if (p->uma) { if (stop_at) *stop_at = p1; return 0; }", 1)
            wbskip_anchor = (
                "static int wb_skip(uint64_t addr, uint64_t len, int count) {   // 1: a GPU write into a CPU_NO_ACCESS pool, which the CPU never reads: no copy back\n"
                "    AcquireSRWLockShared(&g_lk); pool_t_ *p = pool_find((uintptr_t)addr, len ? len : 1); int noacc = p && (p->nvn_flags & 1); ReleaseSRWLockShared(&g_lk);\n"
                "    if (!noacc) return 0;"
            )
            assert wbskip_anchor in text, "vk_mem.c wb_skip anchor missing"
            text = text.replace(
                wbskip_anchor,
                "static int wb_skip(uint64_t addr, uint64_t len, int count) {\n"
                "    AcquireSRWLockShared(&g_lk); pool_t_ *p = pool_find((uintptr_t)addr, len ? len : 1); int uma = p && p->uma; int noacc = p && (p->nvn_flags & 1); ReleaseSRWLockShared(&g_lk);\n"
                "    if (uma) return 2;\n"
                "    if (!noacc) return 0;",
                1,
            )
            gw_anchor = "    if (wb_skip(addr, len, 1)) return;"
            assert gw_anchor in text, "vk_mem.c gpu_wrote wb_skip anchor missing"
            text = text.replace(
                gw_anchor,
                "    { int wsk_ = wb_skip(addr, len, 1); if (wsk_) { if (wsk_ == 2 && !batched) { VkCommandBuffer cb_ = vks_cb(); if (cb_) wb_to_host(cb_); } return; } }",
                1,
            )
            cpualso_anchor = "void vkm_cpu_also(uint64_t addr, uint64_t len, const void *data, int fill, uint32_t value) {"
            assert cpualso_anchor in text, "vk_mem.c vkm_cpu_also anchor missing"
            text = text.replace(
                cpualso_anchor,
                cpualso_anchor + "\n"
                "    { AcquireSRWLockShared(&g_lk); pool_t_ *up_ = pool_find((uintptr_t)addr, len ? len : 1); int is_uma_ = up_ && up_->uma; ReleaseSRWLockShared(&g_lk); if (is_uma_) return; }",
                1,
            )
            tick_anchor = '    if (wb_gpu()) { static uint64_t p0, p1, p2, p3;'
            assert tick_anchor in text, "vk_mem.c vkm_frame_tick anchor missing"
            text = text.replace(
                tick_anchor,
                '    if (ps5_uma_on()) VKLOG("PS5 UMA zero-copy active: %llu pools (%.1f MB)", (unsigned long long)atomic_load(&s_uma_pools), atomic_load(&s_uma_bytes) / 1048576.0);\n' + tick_anchor,
                1,
            )
            # 5c) UMA O(1) fast-path in vkm_use_(), vkm_sync_all(), and skip redundant full-pipeline barriers in vkm_gpu_writebacks()
            use_fast_anchor = (
                "    if (recording && g_use_fast && g_seen_on && g_seen[h].addr == addr && g_seen[h].len == len && g_seen[h].pgen == pgen && g_seen[h].buf) {\n"
                "        uint64_t now = nvn_dirty_now(); uint32_t ep = atomic_load(&g_sub_epoch);"
            )
            assert use_fast_anchor in text, "vk_mem.c vkm_use_ fast anchor missing"
            text = text.replace(
                use_fast_anchor,
                "    if (recording && g_use_fast && g_seen_on && g_seen[h].addr == addr && g_seen[h].len == len && g_seen[h].pgen == pgen && g_seen[h].buf) {\n"
                "        if (g_seen[h].pool && g_seen[h].pool->uma) { s_use_hit++; if (buf) *buf = g_seen[h].buf; if (off) *off = g_seen[h].off; return 1; }\n"
                "        uint64_t now = nvn_dirty_now(); uint32_t ep = atomic_load(&g_sub_epoch);",
                1,
            )
            syncall_anchor = "        pool_t_ *p = g_pool[i];\n        uint64_t from = p->cursor < p->npages ? p->cursor : 0"
            assert syncall_anchor in text, "vk_mem.c vkm_sync_all anchor missing"
            text = text.replace(
                syncall_anchor,
                "        pool_t_ *p = g_pool[i];\n        if (p->uma) { g_rr = (i + 1) % g_npool; continue; }\n        uint64_t from = p->cursor < p->npages ? p->cursor : 0",
                1,
            )
            wbs_anchor = (
                "    vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,\n"
                "                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);\n"
                "    for (int i = 0; i < count; i++) {\n"
                "        if (ranges[i].land) gpu_wrote_base(&ranges[i], cb);\n"
                "        else gpu_wrote(ranges[i].a, ranges[i].n, 1);\n"
                "    }\n"
                "    wb_to_host(cb);"
            )
            assert wbs_anchor in text, "vk_mem.c vkm_gpu_writebacks anchor missing"
            text = text.replace(
                wbs_anchor,
                "    { int need_copy_ = 0;\n"
                "      for (int i = 0; i < count; i++) {\n"
                "          if (ranges[i].land || !wb_skip(ranges[i].a, ranges[i].n, 0)) { need_copy_ = 1; break; }\n"
                "      }\n"
                "      if (need_copy_) {\n"
                "          vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,\n"
                "                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);\n"
                "          for (int i = 0; i < count; i++) {\n"
                "              if (ranges[i].land) gpu_wrote_base(&ranges[i], cb);\n"
                "              else gpu_wrote(ranges[i].a, ranges[i].n, 1);\n"
                "          }\n"
                "      }\n"
                "      wb_to_host(cb);\n"
                "    }",
                1,
            )
            # 6) Use real pthread_rwlock_t for vk_mem.c:g_lk (never paired with a CV) so readers never block each other
            glk_anchor = "static SRWLOCK g_lk = SRWLOCK_INIT;"
            assert glk_anchor in text, "vk_mem.c g_lk anchor missing"
            text = text.replace(glk_anchor, "static pthread_rwlock_t g_lk = PTHREAD_RWLOCK_INITIALIZER;", 1)
            text = text.replace("AcquireSRWLockShared(&g_lk)", "pthread_rwlock_rdlock(&g_lk)")
            text = text.replace("ReleaseSRWLockShared(&g_lk)", "pthread_rwlock_unlock(&g_lk)")
            text = text.replace("AcquireSRWLockExclusive(&g_lk)", "pthread_rwlock_wrlock(&g_lk)")
            text = text.replace("ReleaseSRWLockExclusive(&g_lk)", "pthread_rwlock_unlock(&g_lk)")
    elif name == "vk_tex.c":
        # Keep the five-second deltas and wait-site resets, but avoid walking
        # the live texture table twice under a read lock during normal play.
        stats = "void vkt_log_stats(void) {"
        detail_flags = """
    extern int g_opt_diag, g_verbose, orbitals_ps5_verbose;
    int details = g_opt_diag || g_verbose >= 2 || orbitals_ps5_verbose ||
                  getenv("NXRT_VK_MEMREPORT") || getenv("SWR_NVN_CENSUS") || getenv("SWR_NVN_STACKS");"""
        if text.count(stats) != 1:
            raise ValueError("Expected one Vulkan texture report")
        text = text.replace(stats, stats + detail_flags)
        for scan in ("{ uint64_t rt = 0, cmp = 0, oth = 0", "{ uint64_t mb[2][4] = {{0}};"):
            if text.count(scan) != 1:
                raise ValueError(f"Missing texture report scan: {scan}")
            text = text.replace(scan, "if (details) " + scan)
        # Use real pthread_rwlock_t for vk_tex.c:g_lk (never paired with a CV) so readers never block each other
        tex_glk_anchor = "static SRWLOCK g_lk = SRWLOCK_INIT;"
        assert tex_glk_anchor in text, "vk_tex.c g_lk anchor missing"
        text = text.replace(tex_glk_anchor, "static pthread_rwlock_t g_lk = PTHREAD_RWLOCK_INITIALIZER;", 1)
        text = text.replace("AcquireSRWLockShared(&g_lk)", "pthread_rwlock_rdlock(&g_lk)")
        text = text.replace("ReleaseSRWLockShared(&g_lk)", "pthread_rwlock_unlock(&g_lk)")
        text = text.replace("AcquireSRWLockExclusive(&g_lk)", "pthread_rwlock_wrlock(&g_lk)")
        text = text.replace("ReleaseSRWLockExclusive(&g_lk)", "pthread_rwlock_unlock(&g_lk)")
    elif name == "nxs_rt.c":
        # 1) Fix mkdirs() skipping first 3 chars (Windows "C:\") on POSIX "/data/..." paths
        text = text.replace("for (wchar_t *p = w + 3; *p; p++)", "for (wchar_t *p = w + 1; *p; p++)", 1)
        # 2) Add O(log N) single-file orbitals_shaders.pack reader (avoids 45k loose files on PS5 UFS)
        pack_code = """
/* ---- PS5 single-file indexed shader pack (orbitals_shaders.pack) ---- */
typedef struct __attribute__((packed)) {
    char key[16];
    uint64_t spv_off;
    uint32_t spv_len;
    uint64_t json_off;
    uint32_t json_len;
} nxs_pack_ent;
static int g_pack_fd = -1;
static uint32_t g_pack_count = 0;
static char g_pack_chain[17];
static nxs_pack_ent *g_pack_idx = NULL;

static void nxs_pack_try_open(const char *cache_dir) {
    if (g_pack_fd >= 0 || !cache_dir || !*cache_dir) return;
    char p[1200];
    snprintf(p, sizeof p, "%s/orbitals_shaders.pack", cache_dir);
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    uint8_t hdr[64];
    if (pread(fd, hdr, 64, 0) != 64 || memcmp(hdr, "NXSPACK1", 8) != 0) { close(fd); return; }
    uint32_t cnt = 0;
    memcpy(&cnt, hdr + 8, 4);
    if (cnt == 0 || cnt > 200000u) { close(fd); return; }
    nxs_pack_ent *idx = (nxs_pack_ent *)malloc((size_t)cnt * sizeof(nxs_pack_ent));
    if (!idx) { close(fd); return; }
    size_t idx_bytes = (size_t)cnt * sizeof(nxs_pack_ent);
    if ((size_t)pread(fd, idx, idx_bytes, 64) != idx_bytes) { free(idx); close(fd); return; }
    memcpy(g_pack_chain, hdr + 16, 16);
    g_pack_chain[16] = 0;
    g_pack_idx = idx;
    g_pack_count = cnt;
    g_pack_fd = fd;
    LOG("[nxs] PS5 shader pack loaded: %u shaders (chain %s) from %s", cnt, g_pack_chain, p);
}

static int nxs_pack_load(ent *e) {
    if (g_pack_fd < 0 || !g_pack_idx || !g_pack_count) return 0;
    uint32_t lo = 0, hi = g_pack_count;
    const nxs_pack_ent *hit = NULL;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int cmp = memcmp(g_pack_idx[mid].key, e->key, 16);
        if (cmp == 0) { hit = &g_pack_idx[mid]; break; }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (!hit || hit->spv_len < 20 || (hit->spv_len & 3) || !hit->json_len) return 0;
    size_t pair_size = (size_t)hit->spv_len + hit->json_len;
    char *s = (char *)malloc(pair_size + 1);
    if (!s) return 0;
    char *j = s + hit->spv_len;
    /* The pack writer places reflection immediately after the SPIR-V. */
    int adjacent = hit->json_off >= hit->spv_off && hit->json_off - hit->spv_off == hit->spv_len;
    size_t first_size = adjacent ? pair_size : hit->spv_len;
    if ((size_t)pread(g_pack_fd, s, first_size, (off_t)hit->spv_off) != first_size ||
        (!adjacent && (size_t)pread(g_pack_fd, j, hit->json_len, (off_t)hit->json_off) != hit->json_len)) {
        free(s); return 0;
    }
    j[hit->json_len] = 0;
    e->sh = (nxs_shader){{0}, (const uint8_t *)s, hit->spv_len, j, hit->json_len};
    snprintf(e->sh.key, sizeof e->sh.key, "%s", e->key);
    e->state = E_FOUND;
    g_n.keys++;
    return 1;
}
"""
        text = text.replace(
            "static int chain_of(char *out, size_t n) {",
            pack_code + "\nstatic int chain_of(char *out, size_t n) {\n    if (g_pack_fd >= 0 && g_pack_chain[0]) { snprintf(out, n, \"%s\", g_pack_chain); return 1; }",
            1,
        )
        text = text.replace(
            "static int load(ent *e) {   // g_lk held: the cache's entry, when it exists and its chain is the cache's",
            "static int load(ent *e) {   // g_lk held: PS5 pack fast-path first, then loose vk/ fallback\n    if (nxs_pack_load(e)) return 1;",
            1,
        )
        text = text.replace(
            "static BOOL CALLBACK init_once(",
            "static int g_pack_fd;\nstatic void nxs_pack_try_open(const char *cache_dir);\nstatic BOOL CALLBACK init_once(",
            1,
        )
        text = text.replace(
            "    g_on = *g_cache && isdir(g_cache);",
            "    if (*g_cache) nxs_pack_try_open(g_cache);\n    g_on = *g_cache && (g_pack_fd >= 0 || isdir(g_cache));",
            1,
        )
    elif name == "vk_shader.c":
        # 1) Normalize path separator in raw fopen("%s\\%s.spv")
        text = text.replace('"%s\\\\%s.spv"', '"%s/%s.spv"')
        # 2) Promote per-draw moving UBO bindings to UNIFORM_BUFFER_DYNAMIC (up to device limit)
        # so vk_replay.c's descriptor cache can reuse sets across draws with varying UBO offsets.
        dyn_anchor = (
            "        s->push = want && g_vk.max_push_desc && vkCmdPushDescriptorSetKHR && total <= g_vk.max_push_desc;\n"
            "        if (want && !s->push) { static int said; if (said++ < 8) VKLOG(\"shader %s: %u descriptors (limit %u): its set stays pooled\", s->key, total, g_vk.max_push_desc); }\n"
            "    }\n"
            "    VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, s->push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0, (uint32_t)s->nb, lb};"
        )
        assert dyn_anchor in text, "vk_shader.c dyn_anchor missing"
        text = text.replace(
            dyn_anchor,
            "        s->push = want && g_vk.max_push_desc && vkCmdPushDescriptorSetKHR && total <= g_vk.max_push_desc;\n"
            "        if (want && !s->push) { static int said; if (said++ < 8) VKLOG(\"shader %s: %u descriptors (limit %u): its set stays pooled\", s->key, total, g_vk.max_push_desc); }\n"
            "    }\n"
            "    {   static int ubo_dyn = -1; if (ubo_dyn < 0) ubo_dyn = vkc_int(\"ubo_dyn\", 1);\n"
            "        if (ubo_dyn && !s->push && (s->stage == VKS_VS || s->stage == VKS_FS || s->stage == VKS_CS)) {\n"
            "            uint32_t max_dyn = g_vk.props.limits.maxDescriptorSetUniformBuffersDynamic;\n"
            "            uint32_t cap = s->stage == VKS_CS ? max_dyn : max_dyn / 2;\n"
            "            if (cap > 16) cap = 16;\n"
            "            uint32_t used_dyn = 0;\n"
            "            for (int i = 0; i < s->nb && used_dyn < cap; i++) {\n"
            "                vks_bind *b = &s->b[i];\n"
            "                if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b->count == 1 && b->kind == VKB_CBUF && b->reg != DMSH_PUSH_BANK - 3) {\n"
            "                    b->type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; lb[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; used_dyn++;\n"
            "                }\n"
            "            }\n"
            "            for (int i = 0; i < s->nb && used_dyn < cap; i++) {\n"
            "                vks_bind *b = &s->b[i];\n"
            "                if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && b->count == 1 && ((b->kind == VKB_CBUF && b->reg == DMSH_PUSH_BANK - 3) || b->kind == VKB_DRV)) {\n"
            "                    b->type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; lb[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; used_dyn++;\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, s->push ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0, (uint32_t)s->nb, lb};",
            1,
        )
        # 3) Upstream #47 (3608d075): float colour output into an integer render target (e.g. UE5 R8UI lighting channels)
        #    bitcasts to integer Output variable before each return so RADV does not leave target contents undefined.
        fs_var_anchor = (
            "static const vks_shader *fs_variant_l(const vks_shader *fs_, int flags) {\n"
            "    vks_shader *fs = (vks_shader *)fs_;\n"
            "    if (!flags || !fs->words || fs->stage != VKS_FS) return fs;\n"
            "    uint64_t key = 0x100u | (unsigned)flags;\n"
            "    for (int i = 0; i < fs->nvar; i++) if (fs->var[i].key == key) return fs->var[i].s;\n"
            "    if (fs->nvar == 8) return fs;\n"
            "    size_t n = fs->nwords, nn = 0; uint32_t *w = NULL; int dual = 0, alpha = 0;\n"
            "    if (flags & VKSH_FS_DUAL) {\n"
            "        if ((w = vkspv_dual_source(fs->words, n, &nn))) { n = nn; dual = 1; }\n"
            "        else { static int k; if (k++ < 8) VKRED(\"shader %s: no dual-source variant (it does not write exactly outputs 0 and 1): the second source counts as zero\", fs->key); }\n"
            "    }\n"
            "    if (flags & VKSH_FS_ALPHA) {\n"
            "        uint32_t *a = vkspv_alpha_test(w ? w : fs->words, n, &nn);\n"
            "        if (a) { free(w); w = a; n = nn; alpha = 1; }\n"
            "        else { static int k; if (k++ < 8) VKRED(\"shader %s: no alpha test variant (its colour 0 is not a float vec4): drawn without the test\", fs->key); }\n"
            "    }\n"
            "    VkShaderModule mod = VK_NULL_HANDLE;\n"
            "    VkShaderModuleCreateInfo mci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, n * 4, w};\n"
            "    if (!w || vk_module(&mci, &mod, fs->key, dual && alpha ? \"dual source + alpha test\" : dual ? \"dual source\" : \"alpha test\") != VK_SUCCESS) { free(w); fs->var[fs->nvar].key = key; fs->var[fs->nvar].s = fs; fs->nvar++; return fs; }   // the base, remembered\n"
            "    vks_shader *s = malloc(sizeof *s); *s = *fs;\n"
            "    s->mod = mod; s->words = w; s->nwords = n; s->base = fs; s->nvar = 0; s->dual = dual; s->alpha = alpha; s->fs_flags = (uint8_t)flags;\n"
            "    if (dual) s->out_mask = fs->out_mask & ~2u;   // output 1 is target 0's second source now, not a target of its own\n"
            "    fs->var[fs->nvar].key = key; fs->var[fs->nvar].s = s; fs->nvar++;\n"
            "    static int nl; if (nl++ < 16) VKLOG(\"fragment shader %s: %s%s%s variant\", fs->key, dual ? \"dual-source\" : \"\", dual && alpha ? \" + \" : \"\", alpha ? \"alpha test\" : \"\");\n"
            "    return s;\n"
            "}"
        )
        assert fs_var_anchor in text, "vk_shader.c fs_variant_l anchor missing"
        text = text.replace(
            fs_var_anchor,
            r"""enum { OP_TYPE_INT_ = 21, OP_TYPE_FLOAT_ = 22, OP_TYPE_VECTOR_ = 23, OP_TYPE_POINTER_ = 32, OP_VARIABLE_ = 59, OP_LOAD_ = 61, OP_STORE_ = 62,
       OP_ACCESS_CHAIN_ = 65, OP_IN_BOUNDS_ACCESS_CHAIN_ = 66, OP_DECORATE_ = 71, OP_BITCAST_ = 124, SC_PRIVATE = 6 };
uint32_t *vkspv_int_outputs(const uint32_t *w, size_t n, unsigned umask, unsigned smask, size_t *out_n) {
    if (!spv_ok(w, n)) return NULL;
    int32_t at[8]; spv_outputs(w, n, at);
    uint32_t bound = w[3], *def = calloc(bound, sizeof *def), entry = 0, f32 = 0, ity[2] = {0, 0};
    size_t first_fn = 0;
    if (!def) return NULL;
    for (size_t i = 5; i < n; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
        if (!wc || i + wc > n) { free(def); return NULL; }
        if (((op >= OP_TYPE_VOID && op <= OP_TYPE_POINTER_) || op == OP_VARIABLE_) && wc >= 2) { uint32_t id = op == OP_VARIABLE_ ? w[i + 2] : w[i + 1]; if (id < bound) def[id] = (uint32_t)i; }
        if (op == OP_ENTRY_POINT && wc >= 3 && !entry) entry = w[i + 2];
        if (op == OP_TYPE_FLOAT_ && wc == 3 && w[i + 2] == 32) f32 = w[i + 1];
        if (op == OP_TYPE_INT_ && wc == 4 && w[i + 2] == 32 && w[i + 3] <= 1) ity[w[i + 3]] = w[i + 1];
        if (op == OP_FUNCTION && !first_fn) first_fn = i;
        i += wc;
    }
    struct { uint32_t var, ft, k, sign, ivec, pio, ppriv, pprivf, nv; } o_[8]; int no = 0;
    for (int l = 0; l < 8 && entry && f32 && first_fn; l++) {
        if (!(((umask | smask) >> l) & 1) || at[l] < 0) continue;
        uint32_t vi = def[at[l]], pt = vi ? w[vi + 1] : 0, pti = pt < bound ? def[pt] : 0;
        if (!pti || (w[pti] & 0xffff) != OP_TYPE_POINTER_) continue;
        uint32_t t = w[pti + 3], ti = t < bound ? def[t] : 0, k = 0;
        if (t == f32) k = 1;
        else if (ti && (w[ti] & 0xffff) == OP_TYPE_VECTOR_ && w[ti + 2] == f32) k = w[ti + 3];
        if (!k) continue;
        o_[no].var = (uint32_t)at[l]; o_[no].ft = t; o_[no].k = k; o_[no].sign = (smask >> l) & 1; no++;
    }
    if (!no) { free(def); return NULL; }
    wbuf ty = {0}, tp = {0};
    #define T_(...) do { uint32_t t_[] = {__VA_ARGS__}; wput(&ty, t_, sizeof t_ / 4); } while (0)
    #define TP_(...) do { uint32_t t_[] = {__VA_ARGS__}; wput(&tp, t_, sizeof t_ / 4); } while (0)
    #define FIND_(cond) ({ uint32_t r_ = 0; for (size_t j = 5; j < first_fn && !r_; j += w[j] >> 16) { const uint32_t *q = w + j; if (cond) r_ = q[1]; } r_; })
    for (int s = 0; s < 2; s++) if (!ity[s]) { int need = 0; for (int x = 0; x < no; x++) need |= (int)o_[x].sign == s; if (need) { ity[s] = bound++; T_(4u << 16 | OP_TYPE_INT_, ity[s], 32, (uint32_t)s); } }
    uint32_t pprivf = FIND_((q[0] & 0xffff) == OP_TYPE_POINTER_ && q[2] == SC_PRIVATE && q[3] == f32);
    if (!pprivf) { pprivf = bound++; TP_(4u << 16 | OP_TYPE_POINTER_, pprivf, SC_PRIVATE, f32); }
    for (int x = 0; x < no; x++) {
        uint32_t it = ity[o_[x].sign], k = o_[x].k, ft = o_[x].ft;
        uint32_t ivec = k == 1 ? it : FIND_((q[0] & 0xffff) == OP_TYPE_VECTOR_ && q[2] == it && q[3] == k);
        for (int y = 0; y < x && !ivec; y++) if (o_[y].sign == o_[x].sign && o_[y].k == k) ivec = o_[y].ivec;
        if (!ivec) { ivec = bound++; T_(4u << 16 | OP_TYPE_VECTOR_, ivec, it, k); }
        uint32_t pio = FIND_((q[0] & 0xffff) == OP_TYPE_POINTER_ && q[2] == SC_OUTPUT && q[3] == ivec);
        for (int y = 0; y < x && !pio; y++) if (o_[y].ivec == ivec) pio = o_[y].pio;
        if (!pio) { pio = bound++; T_(4u << 16 | OP_TYPE_POINTER_, pio, SC_OUTPUT, ivec); }
        uint32_t ppriv = ft == f32 ? pprivf : FIND_((q[0] & 0xffff) == OP_TYPE_POINTER_ && q[2] == SC_PRIVATE && q[3] == ft);
        for (int y = 0; y < x && !ppriv; y++) if (o_[y].ft == ft) ppriv = o_[y].ppriv;
        if (!ppriv) { ppriv = bound++; TP_(4u << 16 | OP_TYPE_POINTER_, ppriv, SC_PRIVATE, ft); }
        o_[x].ivec = ivec; o_[x].pio = pio; o_[x].ppriv = ppriv; o_[x].pprivf = pprivf; o_[x].nv = bound++;
        T_(4u << 16 | OP_VARIABLE_, pio, o_[x].nv, SC_OUTPUT);
    }
    #undef FIND_
    #undef T_
    #undef TP_
    free(def);
    wbuf o = {0}; wput(&o, w, 5);
    uint32_t in_fn = 0; int tp_done = 0;
    for (size_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff; int x = -1;
        if (i == first_fn) wput(&o, ty.w, ty.n);
        if (!tp_done && op == OP_VARIABLE_ && wc >= 4) for (int y = 0; y < no; y++) if (w[i + 2] == o_[y].var) { wput(&o, tp.w, tp.n); tp_done = 1; break; }
        if (op == OP_FUNCTION) in_fn = w[i + 2];
        if (op == OP_VARIABLE_ && wc >= 4) for (int y = 0; y < no; y++) if (w[i + 2] == o_[y].var) x = y;
        if (x >= 0) { uint32_t v[4] = {4u << 16 | OP_VARIABLE_, o_[x].ppriv, o_[x].var, SC_PRIVATE}; wput(&o, v, 4); continue; }
        if ((op == OP_ACCESS_CHAIN_ || op == OP_IN_BOUNDS_ACCESS_CHAIN_) && wc >= 4) for (int y = 0; y < no; y++) if (w[i + 3] == o_[y].var) x = y;
        if (x >= 0) { uint32_t h[2] = {w[i], o_[x].pprivf}; wput(&o, h, 2); wput(&o, w + i + 2, wc - 2); continue; }
        if (op == OP_DECORATE_ && wc >= 3) for (int y = 0; y < no; y++) if (w[i + 1] == o_[y].var) x = y;
        if (x >= 0) { wput(&o, w + i, 1); wput(&o, &o_[x].nv, 1); wput(&o, w + i + 2, wc - 2); continue; }
        if (op == OP_RETURN && in_fn == entry)
            for (int y = 0; y < no; y++) {
                uint32_t ld = bound++, bc = bound++;
                uint32_t s[] = {4u << 16 | OP_LOAD_, o_[y].ft, ld, o_[y].var, 4u << 16 | OP_BITCAST_, o_[y].ivec, bc, ld, 3u << 16 | OP_STORE_, o_[y].nv, bc};
                wput(&o, s, sizeof s / 4);
            }
        if (op == OP_FUNCTION_END) in_fn = 0;
        if (op == OP_ENTRY_POINT && w[i + 2] == entry) {
            int v14 = w[1] >= 0x00010400; wbuf e = {0};
            size_t j0 = i + 3; while (j0 < i + wc) { uint32_t c4 = w[j0++]; if (!(c4 & 0xff) || !(c4 & 0xff00) || !(c4 & 0xff0000) || !(c4 & 0xff000000)) break; }
            wput(&e, w + i + 1, j0 - (i + 1));
            for (size_t j = j0; j < i + wc; j++) { int r = -1; for (int y = 0; y < no; y++) if (w[j] == o_[y].var) r = y; wput(&e, r >= 0 && !v14 ? &o_[r].nv : w + j, 1); }
            if (v14) for (int y = 0; y < no; y++) wput(&e, &o_[y].nv, 1);
            uint32_t h = (uint32_t)(e.n + 1) << 16 | op; wput(&o, &h, 1); wput(&o, e.w, e.n); free(e.w); continue;
        }
        wput(&o, w + i, wc);
    }
    o.w[3] = bound;
    free(ty.w); free(tp.w);
    *out_n = o.n; return o.w;
}
static const vks_shader *fs_variant_l(const vks_shader *fs_, int flags) {
    vks_shader *fs = (vks_shader *)fs_;
    if (!flags || !fs->words || fs->stage != VKS_FS) return fs;
    uint64_t key = 1ull << 32 | (unsigned)flags;
    for (int i = 0; i < fs->nvar; i++) if (fs->var[i].key == key) return fs->var[i].s;
    if (fs->nvar == 8) return fs;
    size_t n = fs->nwords, nn = 0; uint32_t *w = NULL; int dual = 0, alpha = 0, intout = 0;
    if (flags & VKSH_FS_DUAL) {
        if ((w = vkspv_dual_source(fs->words, n, &nn))) { n = nn; dual = 1; }
        else { static int k; if (k++ < 8) VKRED("shader %s: no dual-source variant (it does not write exactly outputs 0 and 1): the second source counts as zero", fs->key); }
    }
    if (flags & VKSH_FS_ALPHA) {
        uint32_t *a = vkspv_alpha_test(w ? w : fs->words, n, &nn);
        if (a) { free(w); w = a; n = nn; alpha = 1; }
        else { static int k; if (k++ < 8) VKRED("shader %s: no alpha test variant (its colour 0 is not a float vec4): drawn without the test", fs->key); }
    }
    if (flags & VKSH_FS_INT) {
        uint32_t *a = vkspv_int_outputs(w ? w : fs->words, n, (unsigned)(flags >> 8) & 0xff, (unsigned)(flags >> 16) & 0xff, &nn);
        if (a) { free(w); w = a; n = nn; intout = 1; }
        else { static int k; if (k++ < 8) VKRED("shader %s: no integer output variant: its float colour goes into an integer target undefined", fs->key); }
    }
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo mci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, n * 4, w};
    if (!w || vk_module(&mci, &mod, fs->key, intout ? "integer outputs" : dual && alpha ? "dual source + alpha test" : dual ? "dual source" : "alpha test") != VK_SUCCESS) { free(w); fs->var[fs->nvar].key = key; fs->var[fs->nvar].s = fs; fs->nvar++; return fs; }
    vks_shader *s = malloc(sizeof *s); *s = *fs;
    s->mod = mod; s->words = w; s->nwords = n; s->base = fs; s->nvar = 0; s->dual = dual; s->alpha = alpha; s->fs_flags = (uint32_t)flags;
    if (intout) for (int l = 0; l < 8; l++) { if ((flags >> (8 + l)) & 1) s->out_ct[l] = VKS_CT_UINT; if ((flags >> (16 + l)) & 1) s->out_ct[l] = VKS_CT_INT; }
    if (dual) s->out_mask = fs->out_mask & ~2u;
    fs->var[fs->nvar].key = key; fs->var[fs->nvar].s = s; fs->nvar++;
    static int nl; if (nl++ < 16) VKLOG("fragment shader %s: %s%s%s%s variant", fs->key, dual ? "dual-source" : "", dual && alpha ? " + " : "", alpha ? "alpha test" : "",
                                         intout ? (dual || alpha ? " + integer outputs" : "integer outputs") : "");
    return s;
}""",
            1,
        )
    elif name == "vk_pipe.c":
        # Coordinate foreground and prewarm compilation by pipeline key.
        start = text.index("// The first of two threads that made the same pipeline")
        end = text.index("// ---------- Graphics pipeline libraries", start)

        text = text[:start] + r"""
static int g_pipeline_building;
#define PIPE_BUILDING ((void *)&g_pipeline_building)
static CONDITION_VARIABLE g_pipeline_ready = CONDITION_VARIABLE_INIT;

/* NULL means this caller owns the compilation.
 * Never hold the map lock while invoking the Vulkan compiler. */
static void *pipeline_find_or_claim(
    vk_hmap *m, const void *k,
    vk_hmap *layouts, void **layout)
{
    AcquireSRWLockExclusive(&g_pl);
    void *hit = vk_hm_get(m, k);

    while (hit == PIPE_BUILDING) {
        if (t_prewarm) {
            ReleaseSRWLockExclusive(&g_pl);
            return PIPE_FAILED;
        }

        SleepConditionVariableSRW(
            &g_pipeline_ready, &g_pl, INFINITE, 0);
        hit = vk_hm_get(m, k);
    }

    if (!hit)
        vk_hm_put(m, k, PIPE_BUILDING);
    else if (hit != PIPE_FAILED && layouts && layout)
        *layout = vk_hm_get(layouts, k);

    ReleaseSRWLockExclusive(&g_pl);
    return hit;
}

static VkPipeline pipeline_publish(
    vk_hmap *m, const void *k, VkPipeline p)
{
    AcquireSRWLockExclusive(&g_pl);
    vk_hm_put(m, k, p ? (void *)p : PIPE_FAILED);
    WakeAllConditionVariable(&g_pipeline_ready);
    ReleaseSRWLockExclusive(&g_pl);
    return p;
}

""" + text[end:]

        old = (
            "AcquireSRWLockShared(&g_pl); void *hit = vk_hm_get(&g_gfx, k); "
            "void *gl = hit ? vk_hm_get(&g_gpl_layouts, k) : NULL; "
            "ReleaseSRWLockShared(&g_pl);"
        )
        new = (
            "void *gl = NULL;\n"
            "    void *hit = pipeline_find_or_claim("
            "&g_gfx, k, &g_gpl_layouts, &gl);"
        )
        assert text.count(old) == 1
        text = text.replace(old, new, 1)

        old = (
            "AcquireSRWLockShared(&g_pl); "
            "void *hit = vk_hm_get(&g_cs, &cs); "
            "ReleaseSRWLockShared(&g_pl);"
        )
        new = (
            "void *hit = pipeline_find_or_claim("
            "&g_cs, &cs, NULL, NULL);"
        )
        assert text.count(old) == 1
        text = text.replace(old, new, 1)

        # The linked pipeline's layout must be published before its handle.
        old = "VkPipeline q = put_first(&g_gfx, k, p); g_gpl_layout_put(k, gl);"
        new = "g_gpl_layout_put(k, gl); VkPipeline q = put_first(&g_gfx, k, p);"
        assert text.count(old) == 1
        text = text.replace(old, new, 1)

        assert text.count("put_first(") == 5
        text = text.replace("put_first(", "pipeline_publish(")
        # Handle both '/' and '\\' when constructing pipeline manifest path
        text = text.replace(
            "wchar_t *s = wcsrchr(out, L'\\\\');",
            "wchar_t *s = wcsrchr(out, L'\\\\'); if (!s) s = wcsrchr(out, L'/');",
            1,
        )
        # Parse the two hexadecimal digits written for each pipeline state byte.
        reader = "static void pw_read("
        scan = 'if (sscanf(f2 + 2 * k, "%2x", &v) != 1) break;'
        if reader in text and scan in text:
            text = text.replace(reader, """static int pw_hex_digit(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int pw_state_byte(const char *text, unsigned *value) {
    int hi = pw_hex_digit(text[0]), lo = pw_hex_digit(text[1]);
    if (hi < 0 || lo < 0) return sscanf(text, "%2x", value) == 1;
    *value = (unsigned)((hi << 4) | lo);
    return 1;
}
""" + reader, 1)
            text = text.replace(scan, "if (!pw_state_byte(f2 + 2 * k, &v)) break;", 1)
    elif name == "vk_replay.c":
        # Visibility results can outlive a render pass and several submissions.
        # Reserve more slots on startup. Never reset a pending result or
        # wait on the current (possibly unsubmitted) command buffer.
        text = text.replace("NQ = 4096", "NQ = 32768", 1)
        text = text.replace("static uint32_t g_qnext;", "static uint32_t g_qnext, g_qcount;", 1)
        start = text.index("static int q_alloc(void) {")
        end = text.index("\n}", start) + 2
        text = text[:start] + """static int q_alloc(void) {
    for (uint32_t k = 0; k < g_qcount; ++k) {
        uint32_t q = (g_qnext + k) % g_qcount;
        if (atomic_load(&g_qbusy[q])) continue;
        g_qnext = q + 1;
        atomic_store(&g_qbusy[q], 1);
        vkResetQueryPool(g_vk.dev, R0.qp, q, 1);
        return (int)q;
    }
    RED_ONCE(3, "all %u occlusion queries in flight", g_qcount);
    return -1;
}""" + text[end:]
        start = text.index("    VkQueryPoolCreateInfo qci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_OCCLUSION")
        end = text.index("    vkResetQueryPool(g_vk.dev, R0.qp, 0, NQ);", start)
        end += len("    vkResetQueryPool(g_vk.dev, R0.qp, 0, NQ);")
        text = text[:start] + """    VkQueryPoolCreateInfo qci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_OCCLUSION, NQ, 0};
    while (vkCreateQueryPool(g_vk.dev, &qci, NULL, &R0.qp) != VK_SUCCESS) {
        R0.qp = VK_NULL_HANDLE;
        if (qci.queryCount <= 4096) return -1;
        qci.queryCount /= 2;
    }
    g_qcount = qci.queryCount;
    g_qnext = 0;
    for (uint32_t i = 0; i < g_qcount; ++i) atomic_store(&g_qbusy[i], 0);
    VKLOG("occlusion query capacity %u", g_qcount);
    vkResetQueryPool(g_vk.dev, R0.qp, 0, g_qcount);""" + text[end:]
        # A strided transfer ends at its last block. Padding after the final
        # row or slice may already belong to a different allocation.
        layout_start = text.index("static int copy_layout(")
        layout_end = text.index("static void copy_b2t(", layout_start)
        layout = r"""static int copy_layout(const vkt_image *im, const NVNcopyRegion *r, size_t *row, size_t *img,
                       uint32_t *row_texels, uint32_t *img_rows, size_t *span) {
    const vkf_info *fi = im->fi;
    if (!fi->bw || !fi->bh || !fi->bpb || r->width <= 0 || r->height <= 0 || r->depth < 0 ||
        S->copy_stride < 0 || S->copy_img_stride < 0) return 0;
    size_t cols = 1 + (size_t)(r->width - 1) / fi->bw;
    size_t rows = 1 + (size_t)(r->height - 1) / fi->bh;
    size_t slices = r->depth > 0 ? (size_t)r->depth : 1;
    if (cols > INT32_MAX / fi->bpb) return 0;
    size_t packed = cols * fi->bpb;
    *row = S->copy_stride ? (size_t)S->copy_stride : packed;
    if (*row < packed || *row > INT32_MAX || *row % fi->bpb ||
        *row / fi->bpb > UINT32_MAX / fi->bw || rows > SIZE_MAX / *row) return 0;
    *img = S->copy_img_stride ? (size_t)S->copy_img_stride : *row * rows;
    if (*img < *row * rows || *img % *row || *img / *row > UINT32_MAX / fi->bh) return 0;
    size_t last = (rows - 1) * *row + packed;
    if (slices - 1 > (SIZE_MAX - last) / *img) return 0;
    *span = (slices - 1) * *img + last;
    *row_texels = (uint32_t)(*row / fi->bpb * fi->bw);
    *img_rows = (uint32_t)(*img / *row * fi->bh);
    return 1;
}
"""
        text = text[:layout_start] + layout + text[layout_end:]
        copies_end = text.index("// M6 phase B: a GPU copy", layout_start)
        copies = text[layout_start:copies_end]
        for old, new, count in (
            # Reject the whole volume transfer before a partial mirror can
            # write the first valid slices of an out-of-bounds region.
            ("    VkBuffer b; VkDeviceSize o;",
             "    if (is3d && (c->r.zoffset < 0 || level >= 32 ||\n"
             "        (uint64_t)c->r.zoffset + nz > mipd(t->d.depth, level))) return;\n"
             "    VkBuffer b; VkDeviceSize o;", 2),
            # The storage mirror handles a volume mip as one tiled surface.
            # Linear layouts have no slice pitch in nvn_texio, so keep those
            # 3D transfers on the GPU only.
            ("if (im->cls == VKT_STORAGE && !is3d && nvn_tex_mirror_b2t(",
             "if (im->cls == VKT_STORAGE &&\n"
             "        (!is3d || !(t->d.flags & (NVN_TEXTURE_FLAGS_LINEAR | NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET))) &&\n"
             "        nvn_tex_mirror_b2t(", 1),
            ("size_t row, img;", "size_t row, img, span;", 2),
            ("&row, &img, &rt, &ir)", "&row, &img, &rt, &ir, &span)", 2),
            ("vkm_use(c->src, img * nz,", "vkm_use(c->src, span,", 2),
            ("vkm_gpu_wrote(c->src, img * nz);", "vkm_gpu_wrote(c->src, span);", 1),
        ):
            assert copies.count(old) == count
            copies = copies.replace(old, new)
        text = text[:layout_start] + copies + text[copies_end:]
        # layered_buffer_transfer: preserve every requested slice.
        assert text.count('    VkBufferImageCopy rg[64]; int n = 0;\n    for (int z = 0; z < (is3d ? 1 : nz) && n < 64; z++)\n        rg[n++] = (VkBufferImageCopy){o + (VkDeviceSize)z * img, rt, ir, {copy_aspect(im), level, is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                                      {c->r.xoffset, c->r.yoffset, is3d ? c->r.zoffset : 0}, {(uint32_t)c->r.width, (uint32_t)c->r.height, is3d ? (uint32_t)nz : 1}};\n    vkCmdCopyBufferToImage(cb, b, im->img, l, (uint32_t)n, rg);') == 1
        text = text.replace('    VkBufferImageCopy rg[64]; int n = 0;\n    for (int z = 0; z < (is3d ? 1 : nz) && n < 64; z++)\n        rg[n++] = (VkBufferImageCopy){o + (VkDeviceSize)z * img, rt, ir, {copy_aspect(im), level, is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                                      {c->r.xoffset, c->r.yoffset, is3d ? c->r.zoffset : 0}, {(uint32_t)c->r.width, (uint32_t)c->r.height, is3d ? (uint32_t)nz : 1}};\n    vkCmdCopyBufferToImage(cb, b, im->img, l, (uint32_t)n, rg);', '    VkBufferImageCopy rg[64];\n    int slices = is3d ? 1 : nz;\n    for (int base = 0; base < slices;) {\n        int n = slices - base;\n        if (n > 64) n = 64;\n        for (int i = 0; i < n; ++i) {\n            int z = base + i;\n            rg[i] = (VkBufferImageCopy){\n                o + (VkDeviceSize)z * img, rt, ir,\n                {copy_aspect(im), level,\n                 is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                {c->r.xoffset, c->r.yoffset,\n                 is3d ? c->r.zoffset : 0},\n                {(uint32_t)c->r.width,\n                 (uint32_t)c->r.height,\n                 is3d ? (uint32_t)nz : 1}\n            };\n        }\n        vkCmdCopyBufferToImage(cb, b, im->img, l, (uint32_t)n, rg);\n        base += n;\n    }', 1)
        assert text.count('    VkBufferImageCopy rg[64]; int n = 0;\n    for (int z = 0; z < (is3d ? 1 : nz) && n < 64; z++)\n        rg[n++] = (VkBufferImageCopy){o + (VkDeviceSize)z * img, rt, ir, {copy_aspect(im), level, is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                                      {c->r.xoffset, c->r.yoffset, is3d ? c->r.zoffset : 0}, {(uint32_t)c->r.width, (uint32_t)c->r.height, is3d ? (uint32_t)nz : 1}};\n    vkCmdCopyImageToBuffer(cb, im->img, l, b, (uint32_t)n, rg);') == 1
        text = text.replace('    VkBufferImageCopy rg[64]; int n = 0;\n    for (int z = 0; z < (is3d ? 1 : nz) && n < 64; z++)\n        rg[n++] = (VkBufferImageCopy){o + (VkDeviceSize)z * img, rt, ir, {copy_aspect(im), level, is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                                      {c->r.xoffset, c->r.yoffset, is3d ? c->r.zoffset : 0}, {(uint32_t)c->r.width, (uint32_t)c->r.height, is3d ? (uint32_t)nz : 1}};\n    vkCmdCopyImageToBuffer(cb, im->img, l, b, (uint32_t)n, rg);', '    VkBufferImageCopy rg[64];\n    int slices = is3d ? 1 : nz;\n    for (int base = 0; base < slices;) {\n        int n = slices - base;\n        if (n > 64) n = 64;\n        for (int i = 0; i < n; ++i) {\n            int z = base + i;\n            rg[i] = (VkBufferImageCopy){\n                o + (VkDeviceSize)z * img, rt, ir,\n                {copy_aspect(im), level,\n                 is3d ? 0 : layer0 + c->r.zoffset + z, 1},\n                {c->r.xoffset, c->r.yoffset,\n                 is3d ? c->r.zoffset : 0},\n                {(uint32_t)c->r.width,\n                 (uint32_t)c->r.height,\n                 is3d ? (uint32_t)nz : 1}\n            };\n        }\n        vkCmdCopyImageToBuffer(cb, im->img, l, b, (uint32_t)n, rg);\n        base += n;\n    }', 1)
        # Copy every requested array layer, not just the first 64.
        layered_blit_before = r"""        VkImageBlit r[64]; int n = 0;
        for (int z = 0; z < nz && n < 64; z++)
            r[n++] = (VkImageBlit){{sa, sl, sz0 + c->sr.zoffset + z, 1}, {{c->sr.xoffset, c->sr.yoffset, 0}, {c->sr.xoffset + c->sr.width, c->sr.yoffset + c->sr.height, 1}},
                                   {da, dl, dz0 + c->dr.zoffset + z, 1}, {{x0, y0, 0}, {x1, y1, 1}}};"""
        layered_blit_after = r"""        VkImageBlit r = {
            {sa, sl, sz0 + c->sr.zoffset, (uint32_t)nz},
            {{c->sr.xoffset, c->sr.yoffset, 0},
             {c->sr.xoffset + c->sr.width,
              c->sr.yoffset + c->sr.height, 1}},
            {da, dl, dz0 + c->dr.zoffset, (uint32_t)nz},
            {{x0, y0, 0}, {x1, y1, 1}}
        };"""
        assert text.count(layered_blit_before) == 1
        text = text.replace(layered_blit_before, layered_blit_after, 1)

        blit_before = "else vkCmdBlitImage(cb, s->img, ls, d->img, ld, (uint32_t)n, r, filt ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);"
        blit_after = """else if (c->sr.zoffset < 0 || c->dr.zoffset < 0 ||
                 (uint64_t)sz0 + c->sr.zoffset + nz > s->layers ||
                 (uint64_t)dz0 + c->dr.zoffset + nz > d->layers) {
            RED_ONCE(94, "texture blit layer range out of bounds");
            copied = 0;
        }
        else vkCmdBlitImage(cb, s->img, ls, d->img, ld, 1, &r, filt ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);"""
        assert text.count(blit_before) == 1
        text = text.replace(blit_before, blit_after, 1)
        # A failed view creation can yield the default sampling view. Never
        # draw a masked clear into that view or mark undrawn layers dirty.
        draw_start = text.index("static void clear_draw(")
        draw_end = text.index("static void clear_color(", draw_start)
        draw = text[draw_start:draw_end]
        for old, new in (
            ("if (!view) continue;", "if (!view || view == im->view) continue;"),
            ("vkCmdEndRendering(cb);", "vkCmdEndRendering(cb);\n        im->content = 1;"),
        ):
            assert draw.count(old) == 1
            draw = draw.replace(old, new)
        text = text[:draw_start] + draw + text[draw_end:]
        # A Vulkan transfer clear always writes a whole subresource. Use a
        # slice view for attachments, or copy from a cleared scratch slice.
        clear_start = text.index("static void clear_tex(")
        clear_end = text.index("// ---------- Counters", clear_start)
        clear = r"""typedef struct { VkImage image; vk_alloc memory; } clear_slice;

static void free_clear_slice(void *arg) {
    clear_slice *s = arg;
    vkDestroyImage(g_vk.dev, s->image, NULL);
    vk_free_mem(&s->memory);
    free(s);
}

static int copy_clear_slice(vkt_image *im, VkFormat fmt, uint32_t level, uint32_t first,
                            uint32_t count, VkRect2D rect, int depth, VkClearValue val) {
    int volume = im->vtype == VK_IMAGE_VIEW_TYPE_3D;
    int line = im->vtype == VK_IMAGE_VIEW_TYPE_1D || im->vtype == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0,
        volume ? VK_IMAGE_TYPE_3D : line ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D, fmt,
        {rect.extent.width, rect.extent.height, 1}, 1, 1, im->samples, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    clear_slice *s = calloc(1, sizeof *s);
    if (!s) return 0;
    if (vkCreateImage(g_vk.dev, &ci, NULL, &s->image) != VK_SUCCESS) { free(s); return 0; }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(g_vk.dev, s->image, &mr);
    if (vk_alloc_mem(&mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &s->memory)) {
        vkDestroyImage(g_vk.dev, s->image, NULL);
        free(s);
        return 0;
    }
    if (vkBindImageMemory(g_vk.dev, s->image, s->memory.mem, s->memory.off) != VK_SUCCESS) {
        free_clear_slice(s);
        return 0;
    }

    PASS_END();
    VkCommandBuffer cb = vks_cb();
    barrier_all(cb);
    VkImageLayout dst = xfer_in(cb, im, 1);
    VkImageSubresourceRange range = {im->aspect, 0, 1, 0, 1};
    vk_image_barrier(cb, s->image, im->aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (depth) vkCmdClearDepthStencilImage(cb, s->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &val.depthStencil, 1, &range);
    else vkCmdClearColorImage(cb, s->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &val.color, 1, &range);
    vk_image_barrier(cb, s->image, im->aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    for (uint32_t i = 0; i < count; ++i) {
        VkImageCopy copy = {{im->aspect, 0, 0, 1}, {0, 0, 0},
                            {im->aspect, level, volume ? 0 : first + i, 1},
                            {rect.offset.x, rect.offset.y, volume ? (int32_t)(first + i) : 0}, ci.extent};
        vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, im->img, dst, 1, &copy);
    }
    xfer_out(cb, im, dst);
    vks_post_fn(free_clear_slice, s);
    return 1;
}

static void clear_tex(const p_clear_tex *c) {
    const tex_t *t = snap(c->tex); if (!t) return;
    vkt_image *im = vkt_resolve(t); if (!im) return;
    if (im->fi->flags & VKF_COMPRESSED) { RED_ONCE(100, "a clear of a compressed texture: not cleared"); return; }
    unsigned lv = c->has_view && c->view.set_levels ? c->view.base_level : 0;
    unsigned l0 = c->has_view && c->view.set_layers ? c->view.min_layer : 0;
    if (lv >= im->levels || lv >= 32) return;
    uint32_t w = mipd(im->w, lv), h = mipd(im->h, lv);
    int volume = im->vtype == VK_IMAGE_VIEW_TYPE_3D;
    uint32_t slices = volume ? mipd(im->depth, lv) : im->layers;
    uint32_t nz = c->r.depth > 0 ? (uint32_t)c->r.depth : 1;
    if (c->r.xoffset < 0 || c->r.yoffset < 0 || c->r.zoffset < 0 ||
        c->r.width <= 0 || c->r.height <= 0 || c->r.depth < 0 ||
        (uint64_t)c->r.xoffset + c->r.width > w || (uint64_t)c->r.yoffset + c->r.height > h ||
        (uint64_t)l0 + c->r.zoffset + nz > slices ||
        (c->has_view && c->view.set_layers && c->view.nlayers &&
         (uint64_t)c->r.zoffset + nz > c->view.nlayers)) return;
    uint32_t first = l0 + c->r.zoffset;
    VkRect2D rect = {{c->r.xoffset, c->r.yoffset}, {(uint32_t)c->r.width, (uint32_t)c->r.height}};
    int depth = (im->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    VkFormat vf = depth ? im->fi->vk :
        vkf_view_format(t->d.format, c->has_view && c->view.set_format ? c->view.format : t->d.format);
    if (vf == VK_FORMAT_UNDEFINED) return;
    int attachment = im->rest == VK_IMAGE_LAYOUT_GENERAL &&
        im->vtype != VK_IMAGE_VIEW_TYPE_1D && im->vtype != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
        (im->usage & (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT));
    VkClearValue val;
    if (depth) {
        val.depthStencil.depth = c->c.f[0];
        val.depthStencil.stencil = c->c.u[1];
    } else {
        unsigned ch = fmt_channels(vf), mask = c->mask & ch;
        if (!mask) return;
        val = clear_color_value(vf, c->c.f, c->c.u, c->is_uint);
        if (mask != ch) {
            if (!attachment) {
                RED_ONCE(101, "masked texture clear unsupported for this image; preserving its channels");
                return;
            }
            uint32_t values[4];
            memcpy(values, &val.color, sizeof values);
            clear_draw(im, vf, lv, first, nz, 0, fmt_int_kind(vf), mask, 0, 0, rect, values, 0, 0);
            return;
        }
    }

    // Array layers are subresources, but a volume's Z slices share one.
    int whole = rect.extent.width == w && rect.extent.height == h &&
                (!volume || nz == slices) && vf == im->fi->vk;
    if (!whole) {
        if (attachment) {
            VkImageView v = vkt_view_raw_(im, vf, VK_IMAGE_VIEW_TYPE_2D_ARRAY, lv, 1, first, nz, im->aspect, NULL);
            // The view cache returns the full sampling view on failure.
            if (v && v != im->view) {
                clear_pass(v, vf, depth, 1, 1, rect, nz, val);
                im->content = 1;
                return;
            }
        }
        if (!copy_clear_slice(im, vf, lv, first, nz, rect, depth, val)) {
            RED_ONCE(102, "no scratch image for a texture region clear");
            return;
        }
    } else {
        PASS_END();
        VkCommandBuffer cb = vks_cb();
        barrier_all(cb);
        VkImageLayout l = xfer_in(cb, im, 1);
        VkImageSubresourceRange rr = {im->aspect, lv, 1, volume ? 0 : first, volume ? 1 : nz};
        if (depth) vkCmdClearDepthStencilImage(cb, im->img, l, &val.depthStencil, 1, &rr);
        else vkCmdClearColorImage(cb, im->img, l, &val.color, 1, &rr);
        xfer_out(cb, im, l);
    }
    g_st.clears++;
    im->content = 1;
}

"""
        text = text[:clear_start] + clear + text[clear_end:]
        # Feed live GPU frame ms into the Orbitals PS5 HUD telemetry
        text = '#include "orbitals_hud_ps5.h"\n' + text
        text = text.replace(
            'if (gs > pgs) VKLOG("GPU time up to frame %llu: %.2f ms per frame (%.2f ms per submission, %.1f submissions per frame; timestamps around each submission\'s replay)",\n'
            '                        (unsigned long long)frame, (gn - pgn) / 1e6 / (double)(frame - pf), (gn - pgn) / 1e6 / (double)(gs - pgs), (double)(gs - pgs) / (double)(frame - pf));',
            'if (gs > pgs) { double gm_ = (gn - pgn) / 1e6 / (double)(frame - pf); orbitals_hud_note_gpu_ms((float)gm_);\n'
            '        VKLOG("GPU time up to frame %llu: %.2f ms per frame (%.2f ms per submission, %.1f submissions per frame; timestamps around each submission\'s replay)",\n'
            '                        (unsigned long long)frame, gm_, (gn - pgn) / 1e6 / (double)(gs - pgs), (double)(gs - pgs) / (double)(frame - pf)); }',
            1,
        )
        # Lock-free sampler cmp/nocmp memoization in g_smemo + only hash/scan mismatch dedupe when why != NULL
        smemo_anchor = (
            "static tex_memo_e g_tmemo[8192]; static struct { uint32_t key; uint32_t sub; LONG gen; VkSampler s; } g_smemo[2048]; static uint32_t g_memo_sub = 1;\n"
            "static int memo_on(void) { static int v = -1; if (v < 0) v = vkc_int(\"tex_memo\", 1); return v; }\n"
            "static VkImageView tex_view_m(int tid, const vks_bind *b, VkImageLayout *layout, vkt_image **out_im) {\n"
            "    if (!memo_on() || tid <= 0) return tex_view(tid, b, layout, out_im);\n"
            "    uint64_t key = (uint64_t)(uint32_t)tid | (uint64_t)(b->vtype & 0xff) << 32 | (uint64_t)(b->ms & 1) << 40 | (uint64_t)(b->depth & 1) << 41 | (uint64_t)(b->ct & 0xff) << 42;\n"
            "    LONG gen = g_vkt_reg_gen; uint64_t h = key * 0x9E3779B97F4A7C15ull; tex_memo_e *e = &g_tmemo[h >> 51];\n"
            "    if (e->key == key && e->sub == g_memo_sub && e->gen == gen) { *layout = e->layout; *out_im = e->im; return e->view; }\n"
            "    VkImageView v = tex_view(tid, b, layout, out_im);\n"
            "    if (g_vkt_reg_gen == gen) { e->key = key; e->sub = g_memo_sub; e->gen = gen; e->view = v; e->layout = *layout; e->im = *out_im; }\n"
            "    return v;\n"
            "}\n"
            "static VkSampler samp_get_m(int sid) {\n"
            "    if (!memo_on() || sid <= 0) return samp_get(sid);\n"
            "    LONG gen = g_vkt_reg_gen; uint32_t i = ((uint32_t)sid * 2654435761u) >> 21;\n"
            "    if (g_smemo[i].key == (uint32_t)sid && g_smemo[i].sub == g_memo_sub && g_smemo[i].gen == gen) return g_smemo[i].s;\n"
            "    VkSampler s = samp_get(sid);\n"
            "    if (g_vkt_reg_gen == gen) { g_smemo[i].key = (uint32_t)sid; g_smemo[i].sub = g_memo_sub; g_smemo[i].gen = gen; g_smemo[i].s = s; }\n"
            "    return s;\n"
            "}"
        )
        assert smemo_anchor in text, "vk_replay.c smemo anchor missing"
        text = text.replace(
            smemo_anchor,
            "static tex_memo_e g_tmemo[8192]; static struct { uint32_t key; uint32_t sub; LONG gen; VkSampler s; VkSampler nocmp_s; uint8_t cmp; } g_smemo[2048]; static uint32_t g_memo_sub = 1;\n"
            "static int memo_on(void) { static int v = -1; if (v < 0) v = vkc_int(\"tex_memo\", 1); return v; }\n"
            "/* The submit thread also reuses the last complete descriptor set. Count transient\n"
            "   views so a later stable binding cannot mask one earlier in the same set. */\n"
            "static uint64_t g_transient_views;\n"
            "static VkImageView tex_view_m(int tid, const vks_bind *b, VkImageLayout *layout, vkt_image **out_im) {\n"
            "    if (tid <= 0) return tex_view(tid, b, layout, out_im);\n"
            "    int use_m = memo_on();\n"
            "    uint64_t key = (uint64_t)(uint32_t)tid | (uint64_t)(b->vtype & 0xff) << 32 | (uint64_t)(b->ms & 1) << 40 | (uint64_t)(b->depth & 1) << 41 | (uint64_t)(b->ct & 0xff) << 42;\n"
            "    LONG gen = g_vkt_reg_gen; uint64_t h = key * 0x9E3779B97F4A7C15ull; tex_memo_e *e = &g_tmemo[h >> 51];\n"
            "    if (use_m && e->key == key && e->sub == g_memo_sub && e->gen == gen) { *layout = e->layout; *out_im = e->im; return e->view; }\n"
            "    VkImageView v = tex_view(tid, b, layout, out_im);\n"
            "    if (!v || !*out_im) ++g_transient_views;\n"
            "    else if (use_m && g_vkt_reg_gen == gen) { e->key = key; e->sub = g_memo_sub; e->gen = gen; e->view = v; e->layout = *layout; e->im = *out_im; }\n"
            "    return v;\n"
            "}\n"
            "static VkSampler samp_get_m_info(int sid, int *out_cmp, VkSampler *out_nocmp) {\n"
            "    if (sid <= 0) { *out_cmp = 0; *out_nocmp = VK_NULL_HANDLE; return R0.samp; }\n"
            "    int use_m = memo_on();\n"
            "    LONG gen = g_vkt_reg_gen; uint32_t i = ((uint32_t)sid * 2654435761u) >> 21;\n"
            "    if (use_m && g_smemo[i].key == (uint32_t)sid && g_smemo[i].sub == g_memo_sub && g_smemo[i].gen == gen) {\n"
            "        *out_cmp = g_smemo[i].cmp; *out_nocmp = g_smemo[i].nocmp_s; return g_smemo[i].s;\n"
            "    }\n"
            "    samp_par p; VkSampler s = R0.samp; int cmp = 0; VkSampler nocmp_s = VK_NULL_HANDLE;\n"
            "    if (vkt_samp_copy(sid, &p)) {\n"
            "        VkSampler vs_ = vkt_sampler(&p); if (vs_) s = vs_;\n"
            "        cmp = p.cmp_mode == NVN_COMPARE_MODE_COMPARE_R_TO_TEXTURE;\n"
            "        if (cmp) { samp_par q = p; q.cmp_mode = NVN_COMPARE_MODE_NONE; nocmp_s = vkt_sampler(&q); }\n"
            "    }\n"
            "    if (use_m && g_vkt_reg_gen == gen) {\n"
            "        g_smemo[i].key = (uint32_t)sid; g_smemo[i].sub = g_memo_sub; g_smemo[i].gen = gen;\n"
            "        g_smemo[i].s = s; g_smemo[i].nocmp_s = nocmp_s; g_smemo[i].cmp = (uint8_t)cmp;\n"
            "    }\n"
            "    *out_cmp = cmp; *out_nocmp = nocmp_s; return s;\n"
            "}\n"
            "static VkSampler samp_get_m(int sid) {\n"
            "    int c_; VkSampler nc_; return samp_get_m_info(sid, &c_, &nc_);\n"
            "}",
            1,
        )
        # 3) Dynamic UBOs + persistent descriptor set cache (target ~60% reuse measured by SETSTATS)
        dpool_anchor = 'VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048},'
        assert dpool_anchor in text, "vk_replay.c dpool_anchor missing"
        text = text.replace(
            dpool_anchor,
            'VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8192}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 8192}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048},',
            1,
        )
        lset_anchor = (
            "static struct { const vks_shader *sh; const void *rs; uint64_t ver, seq; LONG regen; uint32_t pgen, binst; VkDescriptorSet ds; } g_lset[6];\n"
            "static int set_reusable(const vks_shader *sh) {"
        )
        assert lset_anchor in text, "vk_replay.c g_lset anchor missing"
        dc_helpers = (
            "static struct { const vks_shader *sh; const void *rs; uint64_t ver, seq; LONG regen; uint32_t pgen, binst; VkDescriptorSet ds; uint8_t ndyn; uint32_t dyn_offs[16]; } g_lset[6];\n"
            "enum { DC_BUCKETS = 2048, DC_WAYS = 2, DC_POOL_SETS = 32768, MAX_DC_TEX = 16, MAX_DC_BIND = 32 };\n"
            "typedef struct { uint64_t h1; const vks_shader *sh; VkDescriptorSet ds; LONG regen; uint32_t sub; } dc_ent;\n"
            "typedef struct { uint8_t ntex; int32_t tids[MAX_DC_TEX]; } dc_tid_ent;\n"
            "typedef struct { const vks_shader *sh; uint8_t eligible, ndyn, dyn_idx[16]; } sh_meta_t;\n"
            "static sh_meta_t g_shmeta[1024];\n"
            "static dc_ent g_dcache[DC_BUCKETS * DC_WAYS] __attribute__((aligned(64)));\n"
            "static dc_tid_ent g_dc_tids[DC_BUCKETS * DC_WAYS];\n"
            "static uint8_t g_dc_rr[DC_BUCKETS];\n"
            "static struct { int32_t tid; uint32_t sub; LONG regen; } g_dc_tex_sub[4096];\n"
            "static rdpool *g_dc_pool, *g_dc_free_pools;\n"
            "static int g_dc_free_n; static uint32_t g_dc_used, g_dc_pgen; static volatile int g_dc_shutting_down;\n"
            "static int dc_on(void) { static int v = -1; if (v < 0) v = vkc_int(\"dcache\", 1); return v; }\n"
            "static inline uint64_t dc_mix1(uint64_t h, uint64_t v) { return (h ^ v) * 0x9E3779B97F4A7C15ull; }\n"
            "static void dc_pool_retire_cb(void *arg) {\n"
            "    rdpool *p = (rdpool *)arg; if (!p) return;\n"
            "    AcquireSRWLockExclusive(&g_free_lk);\n"
            "    if (g_dc_shutting_down || !g_vk.dev || g_dc_free_n >= 4) {\n"
            "        ReleaseSRWLockExclusive(&g_free_lk);\n"
            "        if (g_vk.dev && p->pool) vkDestroyDescriptorPool(g_vk.dev, p->pool, NULL);\n"
            "        free(p); return;\n"
            "    }\n"
            "    p->next = g_dc_free_pools; g_dc_free_pools = p; g_dc_free_n++;\n"
            "    ReleaseSRWLockExclusive(&g_free_lk);\n"
            "}\n"
            "static void dc_reset_pool(uint32_t pgen) {\n"
            "    if (g_dc_pool) { vk_retire(dc_pool_retire_cb, g_dc_pool); g_dc_pool = NULL; }\n"
            "    memset(g_dcache, 0, sizeof g_dcache); g_dc_used = 0; g_dc_pgen = pgen;\n"
            "    AcquireSRWLockExclusive(&g_free_lk);\n"
            "    rdpool *p = g_dc_free_pools; if (p) { g_dc_free_pools = p->next; g_dc_free_n--; }\n"
            "    ReleaseSRWLockExclusive(&g_free_lk);\n"
            "    if (p) { vkResetDescriptorPool(g_vk.dev, p->pool, 0); g_dc_pool = p; return; }\n"
            "    p = calloc(1, sizeof *p); if (!p) return;\n"
            "    VkDescriptorPoolSize ps[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 98304}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 98304},\n"
            "        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384},\n"
            "        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4096}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4096}, {VK_DESCRIPTOR_TYPE_SAMPLER, 4096}};\n"
            "    VkDescriptorPoolCreateInfo ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, DC_POOL_SETS, sizeof ps / sizeof *ps, ps};\n"
            "    if (vkCreateDescriptorPool(g_vk.dev, &ci, NULL, &p->pool) != VK_SUCCESS) { free(p); return; }\n"
            "    g_dc_pool = p;\n"
            "}\n"
            "static VkDescriptorSet dc_dset_alloc(VkDescriptorSetLayout l, uint32_t pgen, int *in_dc) {\n"
            "    VkDescriptorSet s = VK_NULL_HANDLE;\n"
            "    for (int attempt = 0; attempt < 2; attempt++) {\n"
            "        if (!g_dc_pool || g_dc_used >= DC_POOL_SETS || attempt > 0) dc_reset_pool(pgen);\n"
            "        if (!g_dc_pool) break;\n"
            "        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_dc_pool->pool, 1, &l};\n"
            "        if (vkAllocateDescriptorSets(g_vk.dev, &ai, &s) == VK_SUCCESS) { g_st.desc_sets++; g_dc_used++; *in_dc = 1; return s; }\n"
            "    }\n"
            "    *in_dc = 0; return dset_alloc(l);\n"
            "}\n"
            "static const sh_meta_t *sh_meta_get(const vks_shader *sh) {\n"
            "    uint32_t h = (uint32_t)(((uintptr_t)sh * 0x9E3779B97F4A7C15ull) >> 54);\n"
            "    sh_meta_t *m = &g_shmeta[h];\n"
            "    if (m->sh == sh) return m;\n"
            "    sh_meta_t tmp; memset(&tmp, 0, sizeof tmp); tmp.sh = sh;\n"
            "    int ok = !sh->push && sh->nb > 0 && sh->nb <= MAX_DC_BIND, ntex = 0;\n"
            "    for (int i = 0; i < sh->nb; i++) {\n"
            "        const vks_bind *b = &sh->b[i];\n"
            "        if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && tmp.ndyn < 16) tmp.dyn_idx[tmp.ndyn++] = (uint8_t)i;\n"
            "        if (b->count != 1 || b->rw || b->kind == VKB_UNKNOWN ||\n"
            "            b->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||\n"
            "            ((b->kind == VKB_DRV || (b->kind == VKB_CBUF && b->reg == DMSH_PUSH_BANK - 3)) && b->type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) ok = 0;\n"
            "        if (b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || b->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ntex++;\n"
            "    }\n"
            "    for (int i = 1; i < (int)tmp.ndyn; i++) {\n"
            "        uint8_t k_ = tmp.dyn_idx[i]; int j = i - 1;\n"
            "        while (j >= 0 && sh->b[tmp.dyn_idx[j]].binding > sh->b[k_].binding) { tmp.dyn_idx[j + 1] = tmp.dyn_idx[j]; j--; }\n"
            "        tmp.dyn_idx[j + 1] = k_;\n"
            "    }\n"
            "    tmp.eligible = (uint8_t)(ok && ntex <= MAX_DC_TEX);\n"
            "    *m = tmp; return m;\n"
            "}\n"
            "static int set_reusable(const vks_shader *sh) {"
        )
        text = text.replace(lset_anchor, dc_helpers, 1)

        ws_hdr_anchor = (
            "static VkDescriptorSet write_set_(const vks_shader *sh, int st, int *swrites);"
        )
        assert ws_hdr_anchor in text, "vk_replay.c write_set_ decl missing"
        text = text.replace(
            ws_hdr_anchor,
            "static VkDescriptorSet write_set_(const vks_shader *sh, const sh_meta_t *meta, int st, int *swrites, uint32_t *dyn_offs);",
            1,
        )

        ws_fn_anchor = (
            "static VkDescriptorSet write_set(const vks_shader *sh, int st, int *swrites) {\n"
            "    if (g_ss_on < 0) g_ss_on = vkc_int(\"setstats\", 0);\n"
            "    if (g_ss_on && st >= 0 && st < 6) set_stats(sh, st);\n"
            "    PH0();\n"
            "    static int on = -1; if (on < 0) on = vkc_int(\"set_reuse\", 1);\n"
            "    uint64_t seq = vks_take_seq(); LONG regen = g_vkt_reg_gen; uint32_t pgen = vkm_pool_gen(), binst = sh->drv_read[0] && st != 5 ? g_draw_binst : 0;\n"
            "    if (sh->push) { VkDescriptorSet r = write_set_(sh, st, swrites); PH1(PH_WSET); return r; }   // a push set is written into the command buffer each draw\n"
            "    if (on && st >= 0 && st < 6 && g_vk.has.checkpoints < 2 && !g_dl_on && set_reusable(sh)) {\n"
            "        if (g_lset[st].ds && g_lset[st].sh == sh && g_lset[st].rs == S && g_lset[st].ver == g_bver[st] && g_lset[st].seq == seq && g_lset[st].regen == regen && g_lset[st].pgen == pgen && g_lset[st].binst == binst) {\n"
            "            g_n_set_reused++; PH1(PH_WSET); return g_lset[st].ds; }\n"
            "        VkDescriptorSet r = write_set_(sh, st, swrites);\n"
            "        g_lset[st].sh = sh; g_lset[st].rs = S; g_lset[st].ver = g_bver[st]; g_lset[st].seq = seq; g_lset[st].regen = regen; g_lset[st].pgen = pgen; g_lset[st].binst = binst; g_lset[st].ds = r;\n"
            "        PH1(PH_WSET); return r;\n"
            "    }\n"
            "    VkDescriptorSet r = write_set_(sh, st, swrites); PH1(PH_WSET); return r;\n"
            "}"
        )
        assert ws_fn_anchor in text, "vk_replay.c write_set fn anchor missing"
        ws_fn_repl = (
            "static VkDescriptorSet write_set_dc(const vks_shader *sh, const sh_meta_t *meta, int st, uint32_t *dyn_offs);\n"
            "static VkDescriptorSet write_set(const vks_shader *sh, int st, int *swrites, uint32_t *dyn_offs, uint32_t *out_ndyn) {\n"
            "    if (g_ss_on < 0) g_ss_on = vkc_int(\"setstats\", 0);\n"
            "    if (g_ss_on && st >= 0 && st < 6) set_stats(sh, st);\n"
            "    PH0();\n"
            "    const sh_meta_t *meta = sh_meta_get(sh);\n"
            "    *out_ndyn = meta->ndyn;\n"
            "    static int on = -1; if (on < 0) on = vkc_int(\"set_reuse\", 1);\n"
            "    uint64_t seq = vks_take_seq(); LONG regen = g_vkt_reg_gen; uint32_t pgen = vkm_pool_gen(), binst = sh->drv_read[0] && st != 5 ? g_draw_binst : 0;\n"
            "    if (sh->push) { VkDescriptorSet r = write_set_(sh, meta, st, swrites, dyn_offs); PH1(PH_WSET); return r; }\n"
            "    if (on && st >= 0 && st < 6 && g_vk.has.checkpoints < 2 && !g_dl_on && set_reusable(sh)) {\n"
            "        if (g_lset[st].ds && g_lset[st].sh == sh && g_lset[st].rs == S && g_lset[st].ver == g_bver[st] && g_lset[st].seq == seq && g_lset[st].regen == regen && g_lset[st].pgen == pgen && g_lset[st].binst == binst) {\n"
            "            if (meta->ndyn) memcpy(dyn_offs, g_lset[st].dyn_offs, meta->ndyn * sizeof(uint32_t));\n"
            "            g_n_set_reused++; PH1(PH_WSET); return g_lset[st].ds; }\n"
            "        uint64_t transient_before = g_transient_views;\n"
            "        VkDescriptorSet r = (meta->eligible && dc_on() && !g_pd && !g_td_on && !ubstat_on()) ? write_set_dc(sh, meta, st, dyn_offs) : write_set_(sh, meta, st, swrites, dyn_offs);\n"
            "        g_lset[st].sh = sh; g_lset[st].rs = S; g_lset[st].ver = g_bver[st]; g_lset[st].seq = seq; g_lset[st].regen = regen; g_lset[st].pgen = pgen; g_lset[st].binst = binst;\n"
            "        g_lset[st].ds = g_transient_views == transient_before ? r : VK_NULL_HANDLE;\n"
            "        g_lset[st].ndyn = meta->ndyn; if (meta->ndyn) memcpy(g_lset[st].dyn_offs, dyn_offs, meta->ndyn * sizeof(uint32_t));\n"
            "        PH1(PH_WSET); return r;\n"
            "    }\n"
            "    VkDescriptorSet r = (meta->eligible && dc_on() && !g_pd && !g_dl_on && !g_td_on && !ubstat_on() && g_vk.has.checkpoints < 2) ? write_set_dc(sh, meta, st, dyn_offs) : write_set_(sh, meta, st, swrites, dyn_offs);\n"
            "    PH1(PH_WSET); return r;\n"
            "}"
        )
        text = text.replace(ws_fn_anchor, ws_fn_repl, 1)

        ws_impl_anchor = (
            "static VkDescriptorSet write_set_(const vks_shader *sh, int st, int *swrites) {\n"
            "    PH0(); VkDescriptorSet ds = sh->push ? PUSHED : dset_alloc(sh->dsl); PH1(PH_WS_ALLOC);"
        )
        assert ws_impl_anchor in text, "vk_replay.c write_set_ impl anchor missing"
        ws_impl_repl = (
            "static __attribute__((noinline)) VkDescriptorSet write_set_dc_miss(\n"
            "        const vks_shader *sh, uint32_t bkt, uint64_t h1, uint32_t pgen, LONG regen,\n"
            "        const VkDescriptorBufferInfo *bi_tmp, const VkBufferView *bv_tmp,\n"
            "        const int *tex_tid, const int *tex_sid, const int *tex_bi, uint8_t ntex) {\n"
            "    int in_dc = 0; VkDescriptorSet ds = dc_dset_alloc(sh->dsl, pgen, &in_dc);\n"
            "    if (!ds) return VK_NULL_HANDLE;\n"
            "    g_cur_sh = sh; g_cur_sh_pub = sh;\n"
            "    VkWriteDescriptorSet w[MAX_DC_BIND]; VkDescriptorImageInfo ii[MAX_DC_TEX]; uint8_t tex_map[MAX_DC_BIND];\n"
            "    int nw = 0;\n"
            "    for (int t = 0; t < (int)ntex; t++) tex_map[tex_bi[t]] = (uint8_t)t;\n"
            "    for (int i = 0; i < sh->nb; i++) {\n"
            "        const vks_bind *b = &sh->b[i];\n"
            "        VkWriteDescriptorSet *x = &w[nw];\n"
            "        *x = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, b->binding, 0, 1, b->type, NULL, NULL, NULL};\n"
            "        switch (b->type) {\n"
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:\n"
            "            x->pBufferInfo = &bi_tmp[i]; nw++; break;\n"
            "        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {\n"
            "            int t = tex_map[i]; int tid = tex_tid[t], sid = tex_sid[t];\n"
            "            VkDescriptorImageInfo *o = &ii[t]; *o = (VkDescriptorImageInfo){R0.samp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n"
            "            if (b->kind == VKB_TEX || b->kind == VKB_TEX_UBO) {\n"
            "                vkt_image *im = NULL; o->imageView = tex_view_m(tid, b, &o->imageLayout, &im);\n"
            "                if (tid > 0 && (!im || !o->imageView)) in_dc = 0;\n"
            "                int cmp_ = 0; VkSampler nocmp_s_ = VK_NULL_HANDLE; o->sampler = samp_get_m_info(sid, &cmp_, &nocmp_s_);\n"
            "                if (!o->imageView) o->imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;\n"
            "                if (tid > 0 && o->imageView) { uint32_t sl = (uint32_t)tid & 4095u; g_dc_tex_sub[sl].tid = tid; g_dc_tex_sub[sl].sub = g_memo_sub; g_dc_tex_sub[sl].regen = regen; }\n"
            "                if ((b->dref || b->plain) && o->imageView) {\n"
            "                    int dview = im ? (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 : 1;\n"
            "                    const char *why = b->dref && !dview ? \"a depth comparison on a colour image\" : b->dref && !cmp_ ? \"a depth comparison with a sampler that does not compare\" :\n"
            "                                      b->plain && cmp_ ? \"a sample without comparison through a comparing sampler\" : NULL;\n"
            "                    if (why) {\n"
            "                        int nocmp = 0;\n"
            "                        if (b->plain && !b->dref && cmp_ && vkc_int(\"plain_nocmp\", 1) && nocmp_s_) { o->sampler = nocmp_s_; nocmp = 1; g_st.plain_nocmp++; }\n"
            "                        static uint64_t seen[512]; static int nseen; uint64_t sk = 1469598103934665603ull;\n"
            "                        for (const char *c = sh->key; *c; c++) sk = (sk ^ (uint8_t)*c) * 1099511628211ull;\n"
            "                        sk = (sk ^ b->binding) * 1099511628211ull; sk = (sk ^ (uintptr_t)why) * 1099511628211ull;\n"
            "                        int fresh = 1; for (int k = 0; k < nseen; k++) if (seen[k] == sk) { fresh = 0; break; }\n"
            "                        if (fresh && nseen < 512) { seen[nseen++] = sk;\n"
            "                            VKLOG(\"descriptor mismatch: shader %s binding %u (%s%s): %s; texture ID %d ser%llu %s %ux%u, sampler ID %d%s\", sh->key, b->binding, b->dref ? \"compare\" : \"\", b->dref && b->plain ? \" and plain\" : b->plain ? \"plain\" : \"\",\n"
            "                                  why, tid, im ? (unsigned long long)im->serial : 0ull, im ? im->fi->name : \"(depth view)\", im ? im->w : 0, im ? im->h : 0, sid, nocmp ? \" (bound without comparison)\" : \"\"); }\n"
            "                    }\n"
            "                }\n"
            "            }\n"
            "            x->pImageInfo = o; nw++; break;\n"
            "        }\n"
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: x->pTexelBufferView = &bv_tmp[i]; nw++; break;\n"
            "        default: break;\n"
            "        }\n"
            "    }\n"
            "    if (nw) vkUpdateDescriptorSets(g_vk.dev, (uint32_t)nw, w, 0, NULL);\n"
            "    if (in_dc && __atomic_load_n(&g_vkt_reg_gen, __ATOMIC_ACQUIRE) == regen && g_dc_pgen == pgen) {\n"
            "        dc_ent *base = &g_dcache[bkt * DC_WAYS];\n"
            "        int slot = !base[0].ds ? 0 : !base[1].ds ? 1 : (g_dc_rr[bkt] ^= 1);\n"
            "        dc_ent *e = &base[slot]; e->h1 = h1; e->sh = sh; e->ds = ds; e->regen = regen; e->sub = g_memo_sub;\n"
            "        uint32_t gi = bkt * DC_WAYS + (uint32_t)slot;\n"
            "        g_dc_tids[gi].ntex = ntex;\n"
            "        if (ntex) memcpy(g_dc_tids[gi].tids, tex_tid, (size_t)ntex * sizeof(int32_t));\n"
            "    }\n"
            "    return ds;\n"
            "}\n"
            "static VkDescriptorSet write_set_dc(const vks_shader *sh, const sh_meta_t *meta, int st, uint32_t *dyn_offs) {\n"
            "    uint32_t b_dyn_off[MAX_DC_BIND]; VkDescriptorBufferInfo bi_tmp[MAX_DC_BIND]; VkBufferView bv_tmp[MAX_DC_BIND];\n"
            "    int tex_tid[MAX_DC_TEX], tex_sid[MAX_DC_TEX], tex_bi[MAX_DC_TEX]; uint8_t ntex = 0;\n"
            "    uint64_t h1 = dc_mix1(1469598103934665603ull, (uint64_t)(uintptr_t)sh);\n"
            "    LONG regen = __atomic_load_n(&g_vkt_reg_gen, __ATOMIC_ACQUIRE);\n"
            "    static int vsnt = -1; if (vsnt < 0) { const char *e = getenv(\"NXRT_VK_VS_NOTEX\"); vsnt = e && *e == '1'; }\n"
            "    for (int i = 0; i < sh->nb; i++) {\n"
            "        const vks_bind *b = &sh->b[i];\n"
            "        switch (b->type) {\n"
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {\n"
            "            VkDescriptorBufferInfo o = {R0.zero, 0, ZERO_SIZE};\n"
            "            if (b->kind == VKB_SUPPORT) o = (VkDescriptorBufferInfo){R0.support, 0, SUPPORT_SIZE};\n"
            "            else if (b->kind == VKB_CBUF && b->reg == DMSH_PUSH_BANK - 3) {\n"
            "                VkBuffer ab; VkDeviceSize ao; uint8_t *d = arena(DMSH_PUSH_SIZE, g_vk.props.limits.minUniformBufferOffsetAlignment, &ab, &ao);\n"
            "                if (d) { memcpy(d, S->push[st == 5], DMSH_PUSH_SIZE); o = (VkDescriptorBufferInfo){ab, ao, DMSH_PUSH_SIZE}; }\n"
            "            } else if (b->kind == VKB_CBUF && b->reg >= 0 && b->reg < 16) {\n"
            "                o = ubo_info(&S->ubo[st][b->reg]);\n"
            "                if (g_nubk && o.buffer != R0.zero) { int k = -1, c = ubk_cover(S->ubo[st][b->reg].addr, o.range, &k);\n"
            "                    if (c > 0) { VkBuffer ab; VkDeviceSize ao; uint8_t *ad = arena(o.range, g_vk.props.limits.minUniformBufferOffsetAlignment, &ab, &ao);\n"
            "                        if (ad) { uint64_t a0 = S->ubo[st][b->reg].addr; memcpy(ad, g_ubk[k].data + (a0 - g_ubk[k].d), (size_t)o.range);\n"
            "                            for (int j = k + 1; j < g_nubk; j++) { uint64_t lo = g_ubk[j].d > a0 ? g_ubk[j].d : a0, hi = g_ubk[j].d + g_ubk[j].n < a0 + o.range ? g_ubk[j].d + g_ubk[j].n : a0 + o.range;\n"
            "                                if (lo < hi) memcpy(ad + (lo - a0), g_ubk[j].data + (lo - g_ubk[j].d), (size_t)(hi - lo)); }\n"
            "                            o = (VkDescriptorBufferInfo){ab, ao, o.range}; g_ubk_copies++; } }\n"
            "                    else if (c < 0) RED_ONCE(130, \"ub_keep: a uniform range partly updated reached a draw with the pass open (the draw reads the pool as before the update)\"); }\n"
            "            } else if (b->kind == VKB_C1) { if (sh->c1buf) o = (VkDescriptorBufferInfo){sh->c1buf, sh->c1off, (sh->c1_len + 15) & ~15u}; }\n"
            "            else if (b->kind == VKB_DRV && (b->bank == 0 || b->bank == 2) && sh->drv_read[b->bank]) {\n"
            "                VkBuffer ab; VkDeviceSize ao; uint8_t *d = arena(DMSH_DRV_SIZE, g_vk.props.limits.minUniformBufferOffsetAlignment, &ab, &ao);\n"
            "                if (d) { drv_fill(d, sh, st, b->bank); o = (VkDescriptorBufferInfo){ab, ao, DMSH_DRV_SIZE}; }\n"
            "            }\n"
            "            if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) { b_dyn_off[i] = (uint32_t)o.offset; o.offset = 0; }\n"
            "            bi_tmp[i] = o;\n"
            "            h1 = dc_mix1(h1, (uint64_t)(uintptr_t)o.buffer ^ ((uint64_t)o.range << 17) ^ ((uint64_t)o.offset << 3));\n"
            "            break;\n"
            "        }\n"
            "        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {\n"
            "            VkDescriptorBufferInfo o = {R0.sink, 0, ZERO_SIZE};\n"
            "            const p_bind_buf *u = b->kind == VKB_SBUF && b->reg >= 0 && b->reg < 16 ? &S->ssbo[st][b->reg] : NULL;\n"
            "            if (b->kind == VKB_UBOP && b->reg >= 0 && b->reg < 16) u = &S->ubo[st][b->reg];\n"
            "            p_bind_buf ptr_;\n"
            "            if (b->kind == VKB_SBUF_UBO && b->reg >= 0 && b->reg < 16 && S->ubo[st][b->reg].addr && (uint64_t)b->c0_off + 12 <= S->ubo[st][b->reg].size) {\n"
            "                uint32_t w_[3]; uint64_t at = S->ubo[st][b->reg].addr + b->c0_off;\n"
            "                if (ubk_read_u32(at, &w_[0]) && ubk_read_u32(at + 4, &w_[1]) && ubk_read_u32(at + 8, &w_[2])) { memset(&ptr_, 0, sizeof ptr_); ptr_.addr = (uint64_t)w_[1] << 32 | w_[0]; ptr_.size = w_[2]; u = &ptr_; }\n"
            "            }\n"
            "            VkBuffer bb; VkDeviceSize oo;\n"
            "            if (u && u->addr && u->size && vkm_use(u->addr, u->size, &bb, &oo)) {\n"
            "                VkDeviceSize al = g_vk.props.limits.minStorageBufferOffsetAlignment, need = (u->size + 255) & ~(VkDeviceSize)255;\n"
            "                if (oo % al && st == 5 && R0.bounce && u->size <= BOUNCE_MAX && g_nbnc < 16) {\n"
            "                    if (g_bnc_next + need > BOUNCE_SIZE) g_bnc_next = 0;\n"
            "                    VkDeviceSize bo = g_bnc_next; g_bnc_next += need < al ? al : need;\n"
            "                    VkCommandBuffer cb = vks_cb(); VkBufferCopy c = {oo, bo, u->size}; barrier_all(cb);\n"
            "                    vkCmdCopyBuffer(cb, bb, R0.bounce, 1, &c);\n"
            "                    o = (VkDescriptorBufferInfo){R0.bounce, bo, u->size};\n"
            "                    RED_ONCE(45, \"a storage buffer at an address Vulkan cannot bind (%#llx, %#llx bytes, read only; shader %s binding %u): bound through a copy (later ones are not logged)\", (unsigned long long)u->addr, (unsigned long long)u->size, sh->key, b->binding);\n"
            "                } else if (oo % al) RED_ONCE(44, \"a storage buffer at an address Vulkan cannot bind (%#llx, %#llx bytes, read only; shader %s binding %u): not bound\", (unsigned long long)u->addr, (unsigned long long)u->size, sh->key, b->binding);\n"
            "                else o = (VkDescriptorBufferInfo){bb, oo, u->size};\n"
            "            }\n"
            "            bi_tmp[i] = o;\n"
            "            h1 = dc_mix1(h1, (uint64_t)(uintptr_t)o.buffer ^ o.offset ^ (o.range << 19));\n"
            "            break;\n"
            "        }\n"
            "        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: {\n"
            "            int tid = 0, sid = 0;\n"
            "            if (b->kind == VKB_TEX || b->kind == VKB_TEX_UBO) {\n"
            "                uint64_t h = b->kind == VKB_TEX_UBO ? ubo_handle_word(st, b->reg, b->ubo_off) : tex_slot_h(st, (unsigned)b->reg);\n"
            "                tid = (int)(h & 0xfffff); sid = (int)((h >> 20) & 0xfff);\n"
            "                if (b->samp_kind == VKB_SAMP_SLOT) sid = b->samp_reg >= 0 && b->samp_reg < 128 ? (int)((S->samp[st][b->samp_reg] >> 20) & 0xfff) : 0;\n"
            "                else if (b->samp_kind == VKB_SAMP_ID) sid = b->samp_reg;\n"
            "                else if (b->samp_kind == VKB_SAMP_UBO) {\n"
            "                    uint32_t sw = ubo_handle_word(st, b->samp_reg, b->samp_off);\n"
            "                    sid = (int)((sw >> 20) & 0xfff);\n"
            "                    if (b->kind == VKB_TEX_UBO && !tid && (h >> 20) && !sid && sw) { tid = (int)sw; sid = (int)(h >> 20); }\n"
            "                }\n"
            "                if (vsnt && st == 0) tid = 0;\n"
            "            }\n"
            "            tex_tid[ntex] = tid; tex_sid[ntex] = sid; tex_bi[ntex] = i; ntex++;\n"
            "            h1 = dc_mix1(h1, ((uint64_t)(uint32_t)tid << 20) | ((uint32_t)sid & 0xfffu));\n"
            "            break;\n"
            "        }\n"
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {\n"
            "            uint64_t h = b->kind == VKB_TEX_UBO ? ubo_handle_word(st, b->reg, b->ubo_off) : b->kind == VKB_TBUF ? tex_slot_h(st, (unsigned)b->reg) : b->kind == VKB_IMG && b->reg >= 0 && b->reg < 32 ? S->img[st][b->reg] : 0;\n"
            "            bv_tmp[i] = tbuf_view((int)(h & 0xfffff), b->ct, 0);\n"
            "            h1 = dc_mix1(h1, (uint64_t)(uintptr_t)bv_tmp[i]);\n"
            "            break;\n"
            "        }\n"
            "        default: break;\n"
            "        }\n"
            "    }\n"
            "    for (int k = 0; k < (int)meta->ndyn; k++) dyn_offs[k] = b_dyn_off[meta->dyn_idx[k]];\n"
            "    uint32_t pgen = vkm_pool_gen();\n"
            "    if (g_dc_pgen != pgen || g_dc_used >= DC_POOL_SETS - 16) dc_reset_pool(pgen);\n"
            "    uint32_t bkt = (uint32_t)(h1 ^ (h1 >> 21)) & (DC_BUCKETS - 1);\n"
            "    dc_ent *base = &g_dcache[bkt * DC_WAYS];\n"
            "    for (int w = 0; w < DC_WAYS; w++) {\n"
            "        dc_ent *e = &base[w];\n"
            "        if (e->ds && e->h1 == h1 && e->sh == sh && e->regen == regen) {\n"
            "            if (e->sub != g_memo_sub) {\n"
            "                const dc_tid_ent *te = &g_dc_tids[bkt * DC_WAYS + (uint32_t)w];\n"
            "                for (int k = 0; k < (int)te->ntex; k++) {\n"
            "                    int tid = te->tids[k]; if (tid <= 0) continue;\n"
            "                    uint32_t sl = (uint32_t)tid & 4095u;\n"
            "                    if (g_dc_tex_sub[sl].tid == tid && g_dc_tex_sub[sl].sub == g_memo_sub && g_dc_tex_sub[sl].regen == regen) continue;\n"
            "                    vkt_reg r; if (vkt_reg_copy(tid, &r) && !r.gone && r.t.d.target != NVN_TEXTURE_TARGET_BUFFER) { vkt_image *im = vkt_resolve(&r.t); if (im) td_note(im); }\n"
            "                    g_dc_tex_sub[sl].tid = tid; g_dc_tex_sub[sl].sub = g_memo_sub; g_dc_tex_sub[sl].regen = regen;\n"
            "                }\n"
            "                if (__atomic_load_n(&g_vkt_reg_gen, __ATOMIC_ACQUIRE) != regen) { e->ds = VK_NULL_HANDLE; break; }\n"
            "                e->sub = g_memo_sub;\n"
            "            }\n"
            "            g_n_set_reused++; return e->ds;\n"
            "        }\n"
            "    }\n"
            "    regen = __atomic_load_n(&g_vkt_reg_gen, __ATOMIC_ACQUIRE);\n"
            "    return write_set_dc_miss(sh, bkt, h1, pgen, regen, bi_tmp, bv_tmp, tex_tid, tex_sid, tex_bi, ntex);\n"
            "}\n"
            "static VkDescriptorSet write_set_(const vks_shader *sh, const sh_meta_t *meta, int st, int *swrites, uint32_t *dyn_offs) {\n"
            "    uint32_t b_dyn_off[MAXB] = {0};\n"
            "    PH0(); VkDescriptorSet ds = sh->push ? PUSHED : dset_alloc(sh->dsl); PH1(PH_WS_ALLOC);"
        )
        text = text.replace(ws_impl_anchor, ws_impl_repl, 1)

        text = text.replace(
            "int phk_ = b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ? PH_WS_UBO : b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? PH_WS_SBUF : PH_WS_TEX;",
            "int phk_ = (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) ? PH_WS_UBO : b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? PH_WS_SBUF : PH_WS_TEX;",
            1,
        )
        text = text.replace(
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {",
            "        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {",
            1,
        )
        text = text.replace(
            "            x->pBufferInfo = o; break; }",
            "            if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) { b_dyn_off[i] = (uint32_t)o->offset; o->offset = 0; }\n            x->pBufferInfo = o; break; }",
            1,
        )
        text = text.replace(
            "    { PH0();\n      if (sh->push) { if (nw) vkCmdPushDescriptorSetKHR(g_pcb, g_pbp, g_playout, (uint32_t)sh->set, (uint32_t)nw, w); }\n      else vkUpdateDescriptorSets(g_vk.dev, (uint32_t)nw, w, 0, NULL);\n      PH1(PH_WS_UPD); }\n    return ds;",
            "    { PH0();\n      if (sh->push) { if (nw) vkCmdPushDescriptorSetKHR(g_pcb, g_pbp, g_playout, (uint32_t)sh->set, (uint32_t)nw, w); }\n      else vkUpdateDescriptorSets(g_vk.dev, (uint32_t)nw, w, 0, NULL);\n      PH1(PH_WS_UPD); }\n    for (int k = 0; k < (int)meta->ndyn; k++) dyn_offs[k] = b_dyn_off[meta->dyn_idx[k]];\n    return ds;",
            1,
        )

        ds_anchor = (
            "    VkPipelineLayout set_layout; VkDescriptorSet sets[5];\n"
            "    VkViewport vp; VkRect2D sc; uint32_t cull, front, topo, bias_en, dt, dw, dcmp, st, rd, restart, logic_en, logic, a2c, poly, dclamp;\n"
            "    float bias[3], bcol[4]; uint32_t sopf[4], sopb[4], sm[2][3];\n"
            "} g_ds;\n"
            "static void ds_forget(void) { g_ds.valid = 0; g_ds.set_layout = VK_NULL_HANDLE; }"
        )
        assert ds_anchor in text, "vk_replay.c g_ds anchor missing"
        text = text.replace(
            ds_anchor,
            "    VkPipelineLayout set_layout; VkDescriptorSet sets[5]; uint8_t set_ndyn[5]; uint32_t set_dyn[5][16];\n"
            "    VkViewport vp; VkRect2D sc; uint32_t cull, front, topo, bias_en, dt, dw, dcmp, st, rd, restart, logic_en, logic, a2c, poly, dclamp;\n"
            "    float bias[3], bcol[4]; uint32_t sopf[4], sopb[4], sm[2][3];\n"
            "} g_ds;\n"
            "static void ds_forget(void) { g_ds.valid = 0; g_ds.set_layout = VK_NULL_HANDLE; memset(g_ds.set_ndyn, 0, sizeof g_ds.set_ndyn); }",
            1,
        )

        bind_gfx_anchor = (
            "    if (g_ds.set_layout != layout) { g_ds.set_layout = layout; memset(g_ds.sets, 0, sizeof g_ds.sets); }\n"
            "    for (int s = 0; s < 5; s++) if (sh[s]) {\n"
            "        g_pcb = cb; g_playout = layout; g_pbp = VK_PIPELINE_BIND_POINT_GRAPHICS;\n"
            "        VkDescriptorSet ds = write_set(sh[s], s, &swrites);\n"
            "        if (!ds) { g_st.draws_skipped++; return; }\n"
            "        uint32_t binding = (uint32_t)sh[s]->set;\n"
            "        if (sh[s]->push) g_ds.sets[binding] = VK_NULL_HANDLE;\n"
            "        else if (g_ds.on && g_ds.sets[binding] == ds) g_n_dup_set_binds++;\n"
            "        else {\n"
            "            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, binding, 1, &ds, 0, NULL);\n"
            "            g_ds.sets[binding] = ds;\n"
            "        }\n"
            "    }"
        )
        assert bind_gfx_anchor in text, "vk_replay.c bind_gfx_anchor missing"
        text = text.replace(
            bind_gfx_anchor,
            "    if (g_ds.set_layout != layout) { g_ds.set_layout = layout; memset(g_ds.sets, 0, sizeof g_ds.sets); memset(g_ds.set_ndyn, 0, sizeof g_ds.set_ndyn); }\n"
            "    for (int s = 0; s < 5; s++) if (sh[s]) {\n"
            "        g_pcb = cb; g_playout = layout; g_pbp = VK_PIPELINE_BIND_POINT_GRAPHICS;\n"
            "        uint32_t dyn_offs[16], ndyn = 0;\n"
            "        VkDescriptorSet ds = write_set(sh[s], s, &swrites, dyn_offs, &ndyn);\n"
            "        if (!ds) { g_st.draws_skipped++; return; }\n"
            "        uint32_t binding = (uint32_t)sh[s]->set;\n"
            "        if (sh[s]->push) { g_ds.sets[binding] = VK_NULL_HANDLE; g_ds.set_ndyn[binding] = 0; }\n"
            "        else if (g_ds.on && g_ds.sets[binding] == ds && g_ds.set_ndyn[binding] == ndyn && (!ndyn || memcmp(g_ds.set_dyn[binding], dyn_offs, ndyn * sizeof(uint32_t)) == 0)) g_n_dup_set_binds++;\n"
            "        else {\n"
            "            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, binding, 1, &ds, ndyn, ndyn ? dyn_offs : NULL);\n"
            "            g_ds.sets[binding] = ds; g_ds.set_ndyn[binding] = (uint8_t)ndyn;\n"
            "            if (ndyn) memcpy(g_ds.set_dyn[binding], dyn_offs, ndyn * sizeof(uint32_t));\n"
            "        }\n"
            "    }",
            1,
        )

        bind_cs_anchor = (
            "    VkDescriptorSet ds = write_set(cs, 5, &swrites);\n"
            "    if (!ds) return;\n"
            "    barrier_all(cb);\n"
            "    int snap = 0;\n"
            "    for (int i = 0; i < g_nwb; i++) snap |= vkm_wb_prepare(&g_wb[i]);   // the ranges before the shader: only the words it changes go back to guest memory\n"
            "    // The snapshot copies read what the shader is about to write: the shader waits for them (write after read: an execution dependency is enough)\n"
            "    if (snap) vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);\n"
            "    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); g_last_pipe = VK_NULL_HANDLE;\n"
            "    if (!cs->push) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);"
        )
        assert bind_cs_anchor in text, "vk_replay.c bind_cs_anchor missing"
        text = text.replace(
            bind_cs_anchor,
            "    uint32_t cs_dyn[16], cs_ndyn = 0;\n"
            "    VkDescriptorSet ds = write_set(cs, 5, &swrites, cs_dyn, &cs_ndyn);\n"
            "    if (!ds) return;\n"
            "    barrier_all(cb);\n"
            "    int snap = 0;\n"
            "    for (int i = 0; i < g_nwb; i++) snap |= vkm_wb_prepare(&g_wb[i]);   // the ranges before the shader: only the words it changes go back to guest memory\n"
            "    // The snapshot copies read what the shader is about to write: the shader waits for them (write after read: an execution dependency is enough)\n"
            "    if (snap) vk_mem_barrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0);\n"
            "    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); g_last_pipe = VK_NULL_HANDLE;\n"
            "    if (!cs->push) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, cs_ndyn, cs_ndyn ? cs_dyn : NULL);",
            1,
        )
        text = text.replace(
            "    if (dwatch) { dispatch_watch(cb, cs, 0); barrier_all(cb); vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); if (!cs->push) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL); }",
            "    if (dwatch) { dispatch_watch(cb, cs, 0); barrier_all(cb); vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe); if (!cs->push) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, cs_ndyn, cs_ndyn ? cs_dyn : NULL); }",
            1,
        )
        text = text.replace(
            "    while (g_free_pools) { rdpool *p = g_free_pools; g_free_pools = p->next; vkDestroyDescriptorPool(g_vk.dev, p->pool, NULL); free(p); }",
            "    g_dc_shutting_down = 1;\n"
            "    if (g_dc_pool) { vkDestroyDescriptorPool(g_vk.dev, g_dc_pool->pool, NULL); free(g_dc_pool); g_dc_pool = NULL; }\n"
            "    while (g_dc_free_pools) { rdpool *p = g_dc_free_pools; g_dc_free_pools = p->next; vkDestroyDescriptorPool(g_vk.dev, p->pool, NULL); free(p); }\n"
            "    while (g_free_pools) { rdpool *p = g_free_pools; g_free_pools = p->next; vkDestroyDescriptorPool(g_vk.dev, p->pool, NULL); free(p); }",
            1,
        )
        ws_tex_anchor = (
            "                o->sampler = samp_get_m(sid);\n"
            "                PD(\"  %s st%d b%u %s tid=%d sid=%d ser%llu %s %ux%u\", sh->key, st, b->binding,\n"
            "                   b->kind == VKB_TEX_UBO ? \"tex_ubo\" : \"tex\", tid, sid,\n"
            "                   im ? (unsigned long long)im->serial : 0ull, im ? im->fi->name : \"unresolved\",\n"
            "                   im ? im->w : 0, im ? im->h : 0);\n"
            "                { static int vsnt = -1; if (vsnt < 0) { const char *e = getenv(\"NXRT_VK_VS_NOTEX\"); vsnt = e && *e == '1'; }   // test switch: vertex shaders sample null textures (zeros)\n"
            "                  if (vsnt && st == 0) { o->imageView = VK_NULL_HANDLE; im = NULL; } }\n"
            "                if (note) vsnote(\"t%u id%d %s%ux%u \", b->binding, tid, im ? \"\" : \"null \", im ? im->w : 0, im ? im->h : 0);\n"
            "                if (!o->imageView) o->imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;\n"
            "                if ((b->dref || b->plain) && o->imageView) {   // the shader's depth comparison against what is bound: Vulkan leaves a mismatch undefined\n"
            "                    samp_par sp_; int cmp = sid > 0 && vkt_samp_copy(sid, &sp_) && sp_.cmp_mode == NVN_COMPARE_MODE_COMPARE_R_TO_TEXTURE;\n"
            "                    int dview = im ? (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 : 1;   // no image: the depth-compare view of dcmp_view\n"
            "                    const char *why = b->dref && !dview ? \"a depth comparison on a colour image\" : b->dref && !cmp ? \"a depth comparison with a sampler that does not compare\" :\n"
            "                                      b->plain && cmp ? \"a sample without comparison through a comparing sampler\" : NULL;\n"
            "                    // The console's sampler compares only when the instruction asks for it (TEX.DC): a plain sample through a comparing sampler reads the depth itself.\n"
            "                    // In Vulkan a comparing sampler under a plain OpImageSample is undefined; on NVIDIA it is the suspect of the GPU freeze (docs/PLAN_NEXT.md 5b).\n"
            "                    // Such a binding gets the same sampler without comparison. gamectl set plain_nocmp 0 (NXRT_VK_PLAIN_NOCMP=0): the comparing sampler, as before\n"
            "                    int nocmp = 0;\n"
            "                    if (b->plain && !b->dref && cmp && vkc_int(\"plain_nocmp\", 1)) { samp_par q = sp_; q.cmp_mode = NVN_COMPARE_MODE_NONE; VkSampler s2 = vkt_sampler(&q); if (s2) { o->sampler = s2; nocmp = 1; g_st.plain_nocmp++; } }\n"
            "                    static uint64_t seen[512]; static int nseen; uint64_t sk = 1469598103934665603ull;   // once per shader, binding and kind\n"
            "                    for (const char *c = sh->key; *c; c++) sk = (sk ^ (uint8_t)*c) * 1099511628211ull;\n"
            "                    sk = (sk ^ b->binding) * 1099511628211ull; sk = (sk ^ (uintptr_t)why) * 1099511628211ull;\n"
            "                    int fresh = why != NULL; for (int k = 0; fresh && k < nseen; k++) if (seen[k] == sk) fresh = 0;\n"
            "                    if (fresh && nseen < 512) seen[nseen++] = sk; else fresh = 0;\n"
            "                    if (fresh) {\n"
            "                        VKLOG(\"descriptor mismatch: shader %s binding %u (%s%s): %s; texture ID %d ser%llu %s %ux%u, sampler ID %d%s\", sh->key, b->binding, b->dref ? \"compare\" : \"\", b->dref && b->plain ? \" and plain\" : b->plain ? \"plain\" : \"\",\n"
            "                              why, tid, im ? (unsigned long long)im->serial : 0ull, im ? im->fi->name : \"(depth view)\", im ? im->w : 0, im ? im->h : 0, sid, nocmp ? \" (bound without comparison)\" : \"\"); }\n"
            "                }"
        )
        assert ws_tex_anchor in text, "vk_replay.c write_set_ texture anchor missing"
        text = text.replace(
            ws_tex_anchor,
            "                int cmp_ = 0; VkSampler nocmp_s_ = VK_NULL_HANDLE;\n"
            "                o->sampler = samp_get_m_info(sid, &cmp_, &nocmp_s_);\n"
            "                PD(\"  %s st%d b%u %s tid=%d sid=%d ser%llu %s %ux%u\", sh->key, st, b->binding,\n"
            "                   b->kind == VKB_TEX_UBO ? \"tex_ubo\" : \"tex\", tid, sid,\n"
            "                   im ? (unsigned long long)im->serial : 0ull, im ? im->fi->name : \"unresolved\",\n"
            "                   im ? im->w : 0, im ? im->h : 0);\n"
            "                { static int vsnt = -1; if (vsnt < 0) { const char *e = getenv(\"NXRT_VK_VS_NOTEX\"); vsnt = e && *e == '1'; }   // test switch: vertex shaders sample null textures (zeros)\n"
            "                  if (vsnt && st == 0) { o->imageView = VK_NULL_HANDLE; im = NULL; } }\n"
            "                if (note) vsnote(\"t%u id%d %s%ux%u \", b->binding, tid, im ? \"\" : \"null \", im ? im->w : 0, im ? im->h : 0);\n"
            "                if (!o->imageView) o->imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;\n"
            "                if ((b->dref || b->plain) && o->imageView) {   // the shader's depth comparison against what is bound: Vulkan leaves a mismatch undefined\n"
            "                    int dview = im ? (im->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 : 1;   // no image: the depth-compare view of dcmp_view\n"
            "                    const char *why = b->dref && !dview ? \"a depth comparison on a colour image\" : b->dref && !cmp_ ? \"a depth comparison with a sampler that does not compare\" :\n"
            "                                      b->plain && cmp_ ? \"a sample without comparison through a comparing sampler\" : NULL;\n"
            "                    if (why) {\n"
            "                        int nocmp = 0;\n"
            "                        if (b->plain && !b->dref && cmp_ && vkc_int(\"plain_nocmp\", 1) && nocmp_s_) { o->sampler = nocmp_s_; nocmp = 1; g_st.plain_nocmp++; }\n"
            "                        static uint64_t seen[512]; static int nseen; uint64_t sk = 1469598103934665603ull;\n"
            "                        for (const char *c = sh->key; *c; c++) sk = (sk ^ (uint8_t)*c) * 1099511628211ull;\n"
            "                        sk = (sk ^ b->binding) * 1099511628211ull; sk = (sk ^ (uintptr_t)why) * 1099511628211ull;\n"
            "                        int fresh = 1; for (int k = 0; k < nseen; k++) if (seen[k] == sk) { fresh = 0; break; }\n"
            "                        if (fresh && nseen < 512) {\n"
            "                            seen[nseen++] = sk;\n"
            "                            VKLOG(\"descriptor mismatch: shader %s binding %u (%s%s): %s; texture ID %d ser%llu %s %ux%u, sampler ID %d%s\", sh->key, b->binding, b->dref ? \"compare\" : \"\", b->dref && b->plain ? \" and plain\" : b->plain ? \"plain\" : \"\",\n"
            "                                  why, tid, im ? (unsigned long long)im->serial : 0ull, im ? im->fi->name : \"(depth view)\", im ? im->w : 0, im ? im->h : 0, sid, nocmp ? \" (bound without comparison)\" : \"\");\n"
            "                        }\n"
            "                    }\n"
            "                }",
            1,
        )
        # Upstream #47 (3608d075): bitcast float fragment colour outputs into integer render targets (e.g. R8UI)
        fs_int_anchor = (
            "    if (sh[1] && S->color.alpha_func && S->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS && (sh[1]->out_mask & 1) && !(P.ncolor && P.cv[0] && fmt_int_kind(P.cf[0]))) fsv |= VKSH_FS_ALPHA;\n"
            "    if (fsv) { sh[1] = vksh_fs_variant(sh[1], fsv); atest = sh[1]->alpha; }"
        )
        assert fs_int_anchor in text, "vk_replay.c fs_int_anchor missing"
        text = text.replace(
            fs_int_anchor,
            "    if (sh[1] && S->color.alpha_func && S->color.alpha_func != NVN_ALPHA_FUNC_ALWAYS && (sh[1]->out_mask & 1) && !(P.ncolor && P.cv[0] && fmt_int_kind(P.cf[0]))) fsv |= VKSH_FS_ALPHA;\n"
            "    if (sh[1]) for (int i = 0; i < P.ncolor && i < 8; i++)\n"
            "        if (P.cv[i] && (sh[1]->out_mask >> i & 1) && sh[1]->out_ct[i] == VKS_CT_FLOAT) {\n"
            "            int kind = fmt_int_kind(P.cf[i]);\n"
            "            if (kind) fsv |= VKSH_FS_INT | (kind == 1 ? 1 << (8 + i) : 1 << (16 + i));\n"
            "        }\n"
            "    if (fsv) { sh[1] = vksh_fs_variant(sh[1], fsv); atest = sh[1]->alpha; }",
            1,
        )
        # Upstream #31 (67fddf15): buffer texture sampled as an image becomes a real (N x 1) image
        # instead of reading 0 (fixes Niagara ribbon index generator / Deep Matter Caves laser cut trail).
        btex_decl_anchor = (
            "const vks_shader *g_cur_sh_pub;   // the shader whose set is being written (tex_view's log)\n"
            "static VkImageView tex_view(int tid, const vks_bind *b, VkImageLayout *layout, vkt_image **out_im) {"
        )
        assert btex_decl_anchor in text, "vk_replay.c btex_decl_anchor missing"
        # Buffer textures can change without being registered again. A view
        # describes one snapshot. Only real images may persist in the
        # registration-based caches, including across a submission split.
        btex_helper = r"""const vks_shader *g_cur_sh_pub;
static const vkf_info *tbuf_fi(const vkt_reg *r, int ct);
static VkFormatFeatureFlags fmt_features(VkFormat f, int buffer);
typedef struct {
    uint64_t hash, used;
    uint32_t n;
    VkFormat f;
    VkImageViewType vt;
    VkComponentMapping swz;
    VkImage img;
    vk_alloc a;
    VkImageView view;
} btex_img;
enum { BTEX_SLOTS = 256 };
static btex_img *g_btex[BTEX_SLOTS];
static uint64_t g_btex_clock;

static void btex_free(void *arg) {
    btex_img *e = arg;
    if (e->view) vkDestroyImageView(g_vk.dev, e->view, NULL);
    vkDestroyImage(g_vk.dev, e->img, NULL);
    vk_free_mem(&e->a);
    free(e);
}
static void btex_shutdown(void) {
    for (unsigned i = 0; i < BTEX_SLOTS; ++i) {
        if (g_btex[i]) btex_free(g_btex[i]);
        g_btex[i] = NULL;
    }
}
static uint64_t btex_hash(const uint8_t *src, size_t bytes) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) h = (h ^ src[i]) * 1099511628211ull;
    return h;
}
static VkImageView btex_view(const vkt_reg *r, const vks_bind *b, VkImageLayout *layout) {
    if (!b || !r->t.mem) return VK_NULL_HANDLE;
    VkImageViewType vt = b->vtype;
    int one_d = vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    if (!one_d && vt != VK_IMAGE_VIEW_TYPE_2D && vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY) return VK_NULL_HANDLE;
    const vkf_info *fi = tbuf_fi(r, b->ct);
    if (!fi || !fi->vk || fi->conv != VKF_COPY || !fi->bpb ||
        !(fmt_features(fi->vk, 0) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) return VK_NULL_HANDLE;
    uint32_t n = r->t.d.width;
    if (!n || n > 4096) return VK_NULL_HANDLE;
    size_t bytes = (size_t)n * fi->bpb;
    if (IsBadReadPtr(r->t.mem, bytes)) return VK_NULL_HANDLE;
    uint64_t h = btex_hash(r->t.mem, bytes);
    unsigned slot = 0;
    for (unsigned i = 0; i < BTEX_SLOTS; ++i) {
        btex_img *hit = g_btex[i];
        if (!hit) { slot = i; break; }
        if (hit->hash == h && hit->n == n && hit->f == fi->vk && hit->vt == vt &&
            !memcmp(&hit->swz, &fi->swz, sizeof fi->swz)) {
            hit->used = ++g_btex_clock;
            *layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            return hit->view;
        }
        if (hit->used < g_btex[slot]->used) slot = i;
    }

    /* The upload command buffer runs before this submission's draws. Its
       staging bytes stay live until completion, without a CPU fence wait. */
    VkCommandBuffer cb = vks_upload_cb();
    if (!cb) return VK_NULL_HANDLE;
    btex_img *e = calloc(1, sizeof *e);
    if (!e) return VK_NULL_HANDLE;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, one_d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D,
        fi->vk, {n, 1, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(g_vk.dev, &ci, NULL, &e->img) != VK_SUCCESS) { free(e); return VK_NULL_HANDLE; }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(g_vk.dev, e->img, &mr);
    if (vk_alloc_mem(&mr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->a)) {
        vkDestroyImage(g_vk.dev, e->img, NULL);
        free(e);
        return VK_NULL_HANDLE;
    }
    if (vkBindImageMemory(g_vk.dev, e->img, e->a.mem, e->a.off) != VK_SUCCESS) goto fail;
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, e->img, vt, fi->vk, fi->swz,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkImageView view;
    if (vkCreateImageView(g_vk.dev, &vci, NULL, &view) != VK_SUCCESS) goto fail;
    e->view = view;
    VkBuffer sb;
    VkDeviceSize offset;
    uint8_t *stage = arena(bytes, 4u * fi->bpb, &sb, &offset);
    if (!stage) goto fail;
    memcpy(stage, r->t.mem, bytes);
    /* Hash the actual snapshot in case the guest wrote during allocation. */
    e->hash = btex_hash(stage, bytes);
    e->n = n; e->f = fi->vk; e->vt = vt; e->swz = fi->swz;
    vk_image_barrier(cb, e->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy rg = {offset, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {n, 1, 1}};
    vkCmdCopyBufferToImage(cb, sb, e->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rg);
    vk_image_barrier(cb, e->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    e->used = ++g_btex_clock;
    if (g_btex[slot]) vk_retire(btex_free, g_btex[slot]);
    g_btex[slot] = e;
    *layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return e->view;
fail:
    btex_free(e);
    return VK_NULL_HANDLE;
}
static VkImageView tex_view(int tid, const vks_bind *b, VkImageLayout *layout, vkt_image **out_im) {"""
        text = text.replace(btex_decl_anchor, btex_helper, 1)
        start = text.index("    if (r.t.d.target == NVN_TEXTURE_TARGET_BUFFER) {", text.index(btex_helper))
        end = text.index("    vkt_image *im = vkt_resolve(&r.t);", start)
        text = text[:start] + "    if (r.t.d.target == NVN_TEXTURE_TARGET_BUFFER) return btex_view(&r, b, layout);\n" + text[end:]
        shutdown = "    g_ndct = 0; vk_hm_free(&g_dct_of);"
        assert text.count(shutdown) == 1
        text = text.replace(shutdown, shutdown + "\n    btex_shutdown();", 1)
    elif name == "vk_present.c":
        # Wire custom Orbitals retro-anime L3+R3 HUD & Control Deck + native Vulkan 2x Optical-Flow FrameGen
        text = text.replace(
            '#include "present_frag.h"',
            '#include "present_frag.h"\n#include "orbitals_hud_frag.h"\n#include "orbitals_hud_ps5.h"\n#include "orbitals_fg_ps5.h"',
            1,
        )
        text = text.replace(
            "enum { PQ = 4, NFR = 3, TRING = 256, STAT_N = 300 };",
            "enum { PQ = 4, NFR = 4, TRING = 256, STAT_N = 300 };",
            1,
        )
        text = text.replace(
            "uint32_t nimg = caps.minImageCount < 3 ? 3 : caps.minImageCount;",
            "uint32_t nimg = caps.minImageCount < 4 ? 4 : caps.minImageCount;",
            1,
        )
        text = text.replace(
            "    int stretch_wide;\n} g_p;",
            "    int stretch_wide;\n"
            "    /* PS5 Orbitals L3+R3 HUD overlay + deferred FrameGen 2nd present */\n"
            "    VkPipeline hud_pipe; VkFormat hud_pipe_fmt;\n"
            "    VkImage hud_img; VkImageView hud_view; vk_alloc hud_mem;\n"
            "    VkBuffer hud_stage; vk_alloc hud_stage_mem;\n"
            "    frame_t *hud_upload_frame;\n"
            "    VkDescriptorSet hud_ds; VkDescriptorSet dummy_ds; int hud_ready, hud_extra; uint64_t hud_prev_ns;\n"
            "    VkDescriptorSet fg_pend_ds; int fg_pend_hud; uint64_t fg_last_p1_ns;\n"
            "    uint64_t fg_last_enqueue_ns, fg_credit_ns;\n"
            "} g_p;",
            1,
        )
        text = text.replace(
            "    if (f->used) { vkWaitForFences(g_vk.dev, 1, &f->fence, VK_TRUE, UINT64_MAX); vkResetFences(g_vk.dev, 1, &f->fence); }",
            "    if (prepare_present_frame(f) != VK_SUCCESS) return -1;",
            1,
        )
        hud_helpers = """
static VkResult prepare_present_frame(frame_t *f) {
    if (f->used) {
        VkResult r = vkWaitForFences(g_vk.dev, 1, &f->fence, VK_TRUE, UINT64_MAX);
        if (r != VK_SUCCESS) {
            vk_lost("present frame fence wait", r);
            return r;
        }
        f->used = 0;
    }
    if (g_p.hud_upload_frame == f) g_p.hud_upload_frame = NULL;
    /* A failed reset can be retried without waiting for another submission. */
    return vkResetFences(g_vk.dev, 1, &f->fence);
}

static int make_hud_pipeline(VkFormat fmt) {
    if (g_p.hud_pipe && g_p.hud_pipe_fmt == fmt) return 0;
    if (g_p.hud_pipe) { vkDestroyPipeline(g_vk.dev, g_p.hud_pipe, NULL); g_p.hud_pipe = VK_NULL_HANDLE; }
    VkShaderModule vs = shader(present_vert_spv, sizeof present_vert_spv);
    VkShaderModule fs = shader(orbitals_hud_frag_spv, sizeof orbitals_hud_frag_spv);
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", NULL},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", NULL}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL,
                                                 VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, VK_FALSE, 0, 0, 0, 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, NULL, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState ba = {
        VK_TRUE, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, 0xf};
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, VK_FALSE, 0, 1, &ba};
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dyn};
    VkPipelineRenderingCreateInfo ri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &fmt, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo pci = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri, 0, 2, st, &vi, &ia, NULL, &vp, &rs, &ms, NULL, &cb, &ds, g_p.pl,
                                        VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1};
    VkResult r = vkCreateGraphicsPipelines(g_vk.dev, VK_NULL_HANDLE, 1, &pci, NULL, &g_p.hud_pipe);
    vkDestroyShaderModule(g_vk.dev, vs, NULL); vkDestroyShaderModule(g_vk.dev, fs, NULL);
    if (r != VK_SUCCESS) { VKRED("HUD pipeline create failed (%d)", r); return -1; }
    g_p.hud_pipe_fmt = fmt;
    return 0;
}

static int ensure_hud_resources(void) {
    if (g_p.hud_ready) return 1;
    VkBuffer stage;
    VkImage image;
    VkImageView view;
    VkDescriptorSet set;
    vk_alloc stage_mem, image_mem;
    size_t bytes = (size_t)ORBITALS_HUD_W * (size_t)ORBITALS_HUD_H * 4u;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    if (vkCreateBuffer(g_vk.dev, &bci, NULL, &stage) != VK_SUCCESS) { VKRED("HUD stage buffer failed"); return 0; }
    VkMemoryRequirements bmr; vkGetBufferMemoryRequirements(g_vk.dev, stage, &bmr);
    if (vk_alloc_mem(&bmr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, &stage_mem)) {
        VKRED("HUD stage mem failed");
        vkDestroyBuffer(g_vk.dev, stage, NULL);
        return 0;
    }
    if (!stage_mem.map || vkBindBufferMemory(g_vk.dev, stage, stage_mem.mem, stage_mem.off) != VK_SUCCESS) {
        VKRED("HUD stage mapping or binding failed");
        goto free_stage;
    }
    memset(stage_mem.map, 0, bytes);

    VkImageCreateInfo ic = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                            {ORBITALS_HUD_W, ORBITALS_HUD_H, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL, VK_IMAGE_LAYOUT_UNDEFINED};
    if (vkCreateImage(g_vk.dev, &ic, NULL, &image) != VK_SUCCESS) { VKRED("HUD image failed"); goto free_stage; }
    VkMemoryRequirements imr; vkGetImageMemoryRequirements(g_vk.dev, image, &imr);
    if (vk_alloc_mem(&imr, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &image_mem)) {
        VKRED("HUD image mem failed");
        vkDestroyImage(g_vk.dev, image, NULL);
        goto free_stage;
    }
    if (vkBindImageMemory(g_vk.dev, image, image_mem.mem, image_mem.off) != VK_SUCCESS) {
        VKRED("HUD image binding failed");
        goto free_image;
    }
    VkImageViewCreateInfo vci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {0},
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(g_vk.dev, &vci, NULL, &view) != VK_SUCCESS) { VKRED("HUD view failed"); goto free_image; }
    VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_p.dp, 1, &g_p.dsl};
    if (vkAllocateDescriptorSets(g_vk.dev, &da, &set) != VK_SUCCESS) {
        VKRED("HUD ds alloc failed");
        vkDestroyImageView(g_vk.dev, view, NULL);
        goto free_image;
    }
    VkDescriptorImageInfo dii = {g_p.samp, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dii, NULL, NULL};
    vkUpdateDescriptorSets(g_vk.dev, 1, &w, 0, NULL);
    g_p.hud_stage = stage; g_p.hud_stage_mem = stage_mem;
    g_p.hud_img = image; g_p.hud_mem = image_mem;
    g_p.hud_view = view; g_p.hud_ds = set;
    g_p.hud_ready = 1;
    VKLOG("present: Orbitals L3+R3 HUD overlay initialized (%dx%d)", ORBITALS_HUD_W, ORBITALS_HUD_H);
    return 1;
free_image:
    vkDestroyImage(g_vk.dev, image, NULL);
    vk_free_mem(&image_mem);
free_stage:
    vkDestroyBuffer(g_vk.dev, stage, NULL);
    vk_free_mem(&stage_mem);
    return 0;
}
"""
        text = text.replace(
            "static void destroy_swapchain_views(void) {",
            hud_helpers + "\nstatic void destroy_swapchain_views(void) {",
            1,
        )
        text = text.replace(
            "VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &g_p.dsl, 1, &pcr};\n"
            "    vkCreatePipelineLayout(g_vk.dev, &pl, NULL, &g_p.pl);\n"
            "    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NFR};\n"
            "    VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, NFR, 1, &ps};",
            "VkDescriptorSetLayout dsls_[2] = {g_p.dsl, g_p.dsl};\n"
            "    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 2, dsls_, 1, &pcr};\n"
            "    vkCreatePipelineLayout(g_vk.dev, &pl, NULL, &g_p.pl);\n"
            "    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NFR + 2};\n"
            "    VkDescriptorPoolCreateInfo dp = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, NFR + 2, 1, &ps};",
            1,
        )
        text = text.replace(
            "    if (vk_once_end(cb)) return -1;",
            "    if (vk_once_end(cb)) return -1;\n"
            "    { VkDescriptorSetAllocateInfo dda_ = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, g_p.dp, 1, &g_p.dsl};\n"
            "      vkAllocateDescriptorSets(g_vk.dev, &dda_, &g_p.dummy_ds);\n"
            "      VkDescriptorImageInfo ddi_ = {g_p.samp, g_p.dummy_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};\n"
            "      VkWriteDescriptorSet dw_ = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, g_p.dummy_ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ddi_, NULL, NULL};\n"
            "      vkUpdateDescriptorSets(g_vk.dev, 1, &dw_, 0, NULL); }",
            1,
        )
        text = text.replace(
            "    vkBeginCommandBuffer(f->cb, &bi);",
            "    vkBeginCommandBuffer(f->cb, &bi);\n"
            "    orbitals_hud_sync_present_state(&g_p.upscale, &g_p.sharpness);\n"
            "    int hud_on_ = orbitals_hud_is_visible() && ensure_hud_resources();\n"
            "    /* The CPU must not overwrite pixels that a queued transfer can still read. */\n"
            "    frame_t *upload = g_p.hud_upload_frame;\n"
            "    if (upload && (!upload->used || vkGetFenceStatus(g_vk.dev, upload->fence) == VK_SUCCESS))\n"
            "        g_p.hud_upload_frame = NULL;\n"
            "    if (hud_on_ && !g_p.hud_upload_frame && orbitals_hud_render_rgba((uint8_t *)g_p.hud_stage_mem.map, now_ns())) {\n"
            "        g_p.hud_upload_frame = f;\n"
            "        static int hud_up_logged_ = 0;\n"
            "        if (!hud_up_logged_) { hud_up_logged_ = 1; uint32_t nz_ = 0; const uint8_t *hp_ = (const uint8_t *)g_p.hud_stage_mem.map; for (size_t hi_ = 3; hi_ < (size_t)ORBITALS_HUD_W * ORBITALS_HUD_H * 4u; hi_ += 4) if (hp_[hi_]) nz_++; VKLOG(\"present: HUD first upload nz_alpha=%u\", nz_); }\n"
            "        vk_mem_barrier(f->cb, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);\n"
            "        vk_image_barrier(f->cb, g_p.hud_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,\n"
            "                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);\n"
            "        VkBufferImageCopy hc_ = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {ORBITALS_HUD_W, ORBITALS_HUD_H, 1}};\n"
            "        vkCmdCopyBufferToImage(f->cb, g_p.hud_stage, g_p.hud_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &hc_);\n"
            "        vk_image_barrier(f->cb, g_p.hud_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,\n"
            "                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);\n"
            "    }",
            1,
        )
        text = text.replace(
            "    vk_image_barrier(f->cb, img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,\n"
            "                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);\n"
            "    VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, img->view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_NULL_HANDLE,\n"
            "                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0, 0, 0, 1}}}};\n"
            "    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_p.ext}, 1, 0, 1, &ca, NULL, NULL};\n"
            "    vkCmdBeginRendering(f->cb, &ri);\n"
            "    vkCmdBindPipeline(f->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pipe);\n"
            "    vkCmdSetViewport(f->cb, 0, 1, &vp); vkCmdSetScissor(f->cb, 0, 1, &sc);\n"
            "    vkCmdBindDescriptorSets(f->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pl, 0, 1, &f->ds, 0, NULL);\n"
            "    float mode = !have ? 1.0f : s > 1.01f && !stretch ? (float)g_p.upscale : 0.0f;\n"
            "    if (mode == 3.0f && !g_p.upscale_logged) {\n"
            "        g_p.upscale_logged = 1;\n"
            "        VKLOG(\"present: FSR 1 EASU active, %.0fx%.0f -> %.0fx%.0f\", pw, ph, vw, vh);\n"
            "    }\n"
            "    float pc[12] = {u0, v0, u1, v1, mode, (float)(atomic_load(&g_p.count) + 1), pw, ph, g_p.sharpness, vw, vh, 0};\n"
            "    vkCmdPushConstants(f->cb, g_p.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);\n"
            "    vkCmdDraw(f->cb, 3, 1, 0, 0);\n"
            "    vkCmdEndRendering(f->cb);",
            "    float mode = !have ? 1.0f : s > 1.01f && !stretch ? (float)g_p.upscale : 0.0f;\n"
            "    if (mode == 3.0f && !g_p.upscale_logged) {\n"
            "        g_p.upscale_logged = 1;\n"
            "        VKLOG(\"present: FSR 1 EASU active, %.0fx%.0f -> %.0fx%.0f\", pw, ph, vw, vh);\n"
            "    }\n"
            "    float pc[12] = {u0, v0, u1, v1, mode, (float)(atomic_load(&g_p.count) + 1), pw, ph, g_p.sharpness, vw, vh, 0};\n"
            "    VkDescriptorSet fg_mid_ds_ = VK_NULL_HANDLE, fg_curr_ds_ = VK_NULL_HANDLE;\n"
            "    uint64_t fg_now_ = now_ns();\n"
            "    uint64_t fg_dt_ = g_p.fg_last_p1_ns ? (fg_now_ - g_p.fg_last_p1_ns) : 33333333ull;\n"
            "    g_p.fg_last_p1_ns = fg_now_;\n"
            "    int fg_hz_ = vkw_display_hz();\n"
            "    int fg_want_ = have && it->serial && !g_p.stale && orbitals_hud_framegen_enabled() && fg_hz_ >= 60 && fg_dt_ <= 75000000ull;\n"
            "    /* Budget one refresh for every real frame. Use enqueue time so a busy\n"
            "       presenter cannot mistake its own backpressure for a slower source. */\n"
            "    uint64_t fg_slot_ = fg_want_ ? 1000000000ull / fg_hz_ : 0;\n"
            "    /* Prefer a real frame when two more are queued and this one has\n"
            "       already waited two refreshes. Reseed after the backlog drains. */\n"
            "    if (fg_want_ && it->backlogged && fg_now_ >= it->t_enq && fg_now_ - it->t_enq >= 2 * fg_slot_) fg_want_ = 0;\n"
            "    uint64_t fg_prev_ = g_p.fg_last_enqueue_ns;\n"
            "    /* Queued frames can hide an enqueue gap from the present clock.\n"
            "       Seed fresh history immediately instead of interpolating across it. */\n"
            "    if (fg_prev_ && (it->t_enq < fg_prev_ || it->t_enq - fg_prev_ > 75000000ull)) {\n"
            "        orbitals_fg_reset();\n"
            "        fg_prev_ = 0;\n"
            "    }\n"
            "    g_p.fg_last_enqueue_ns = fg_want_ ? it->t_enq : 0;\n"
            "    if (!fg_want_ || !fg_prev_) {\n"
            "        g_p.fg_credit_ns = fg_slot_ / 2; /* tolerate sub-refresh jitter */\n"
            "    } else {\n"
            "        uint64_t elapsed = it->t_enq > fg_prev_ ? it->t_enq - fg_prev_ : 0;\n"
            "        /* A two-refresh game interval is already paced by present_main,\n"
            "           even if the translation thread enqueued both frames together. */\n"
            "        if (it->period * 1e9 >= 2 * fg_slot_ && elapsed < 2 * fg_slot_) elapsed = 2 * fg_slot_;\n"
            "        uint64_t credit = g_p.fg_credit_ns + elapsed;\n"
            "        credit = credit > fg_slot_ ? credit - fg_slot_ : 0;\n"
            "        g_p.fg_credit_ns = credit < 2 * fg_slot_ ? credit : 2 * fg_slot_;\n"
            "        fg_want_ = g_p.fg_credit_ns >= fg_slot_;\n"
            "    }\n"
            "    int fg_res_ = 0;\n"
            "    if (fg_want_ && orbitals_fg_ensure(g_p.ext.width, g_p.ext.height, g_p.pl, g_p.dsl, g_p.samp, present_vert_spv, sizeof present_vert_spv, present_frag_spv, sizeof present_frag_spv)) {\n"
            "        fg_res_ = orbitals_fg_record(f->cb, f->ds, &vp, &sc, pc, &fg_mid_ds_, &fg_curr_ds_);\n"
            "        if (fg_res_ == 2 && g_p.fg_credit_ns >= fg_slot_) g_p.fg_credit_ns -= fg_slot_;\n"
            "    } else if (!fg_want_) {\n"
            "        orbitals_fg_reset();\n"
            "    }\n"
            "    vk_image_barrier(f->cb, img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,\n"
            "                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);\n"
            "    VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, img->view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_NULL_HANDLE,\n"
            "                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0, 0, 0, 1}}}};\n"
            "    VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_p.ext}, 1, 0, 1, &ca, NULL, NULL};\n"
            "    vkCmdBeginRendering(f->cb, &ri);\n"
            "    vkCmdBindPipeline(f->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pipe);\n"
            "    {\n"
            "        VkDescriptorSet hds_ = hud_on_ ? g_p.hud_ds : g_p.dummy_ds;\n"
            "        if (hud_on_) {\n"
            "            static int hud_dr_log_ = 0;\n"
            "            if (!hud_dr_log_ && atomic_load(&g_p.count) >= 120) { hud_dr_log_ = 1; VKLOG(\"present: HUD single-pass composite active f=%llu fg=%d\", (unsigned long long)atomic_load(&g_p.count), fg_res_); }\n"
            "        }\n"
            "        if (fg_res_ > 0) {\n"
            "            VkViewport fvp_ = {0, 0, W, H, 0, 1}; VkRect2D fsc_ = {{0, 0}, g_p.ext};\n"
            "            float fpc_[12] = {0, 0, 1, 1, 0.0f, 0, W, H, 0, W, H, hud_on_ ? 1.0f : 0.0f};\n"
            "            VkDescriptorSet sets_[2] = { (fg_res_ == 2) ? fg_mid_ds_ : fg_curr_ds_, hds_ };\n"
            "            vkCmdSetViewport(f->cb, 0, 1, &fvp_); vkCmdSetScissor(f->cb, 0, 1, &fsc_);\n"
            "            vkCmdBindDescriptorSets(f->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pl, 0, 2, sets_, 0, NULL);\n"
            "            vkCmdPushConstants(f->cb, g_p.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof fpc_, fpc_);\n"
            "        } else {\n"
            "            /* FSR needs sharp.yz for the picture viewport. misc.zw is free in texture modes. */\n"
            "            if (mode == 3.0f) { pc[6] = W; pc[7] = H; }\n"
            "            else { pc[9] = W; pc[10] = H; }\n"
            "            pc[11] = hud_on_ ? 1.0f : 0.0f;\n"
            "            VkDescriptorSet sets_[2] = { f->ds, hds_ };\n"
            "            vkCmdSetViewport(f->cb, 0, 1, &vp); vkCmdSetScissor(f->cb, 0, 1, &sc);\n"
            "            vkCmdBindDescriptorSets(f->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pl, 0, 2, sets_, 0, NULL);\n"
            "            vkCmdPushConstants(f->cb, g_p.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, pc);\n"
            "        }\n"
            "    }\n"
            "    vkCmdDraw(f->cb, 3, 1, 0, 0);\n"
            "    vkCmdEndRendering(f->cb);",
            1,
        )
        # Take the backlog snapshot while the queue lock still protects both cursors.
        item = "uint64_t t_enq, frame;"
        dequeue = "pq_item it = g_p.q[g_p.read % PQ]; uint64_t n = ++g_p.read;"
        if text.count(item) != 1 or text.count(dequeue) != 1:
            raise ValueError("Expected one present queue item and dequeue")
        text = text.replace(item, item + " int backlogged;", 1)
        text = text.replace(dequeue, dequeue + "\n        it.backlogged = g_p.in - n >= 2;", 1)
        # The game and splash both retry a stale swapchain once. A timed-out
        # acquisition returns the same status but does not need a rebuild.
        for old, new in (
            ("r = present_one(&sp); if (r == 1) r = present_one(&sp);", "r = present_primary(&sp);"),
            ("int r = present_one(&it);\n"
             "        if (r == 1) r = present_one(&it);   // the swapchain was out of date: once more at the new size",
             "int r = present_primary(&it);"),
        ):
            if text.count(old) != 1:
                raise ValueError(f"vk_present.c retry anchor missing or ambiguous: {old}")
            text = text.replace(old, new, 1)
        fg_second_present = (
            "    g_p.fg_pend_ds = (fg_res_ == 2) ? fg_curr_ds_ : VK_NULL_HANDLE;\n"
            "    g_p.fg_pend_hud = (fg_res_ == 2) ? hud_on_ : 0;\n"
            "    return 0;\n"
            "}\n"
            "\n"
            "static int present_primary(const pq_item *it) {\n"
            "    for (int attempt = 0; ; ++attempt) {\n"
            "        int r = present_one(it);\n"
            "        if (!r) return 0;\n"
            "        /* Recording advances history before the display accepts the frame.\n"
            "           A same-size rebuild keeps those images, so reseed on retry. */\n"
            "        orbitals_fg_reset();\n"
            "        g_p.fg_last_p1_ns = g_p.fg_last_enqueue_ns = g_p.fg_credit_ns = 0;\n"
            "        if (attempt || r != 1 || !g_p.stale) return r;\n"
            "    }\n"
            "}\n"
            "\n"
            "static void present_fg_second(void) {\n"
            "    VkDescriptorSet fg_curr_ds_ = g_p.fg_pend_ds;\n"
            "    int hud_on_ = g_p.fg_pend_hud;\n"
            "    g_p.fg_pend_ds = VK_NULL_HANDLE;\n"
            "    g_p.fg_pend_hud = 0;\n"
            "    if (!fg_curr_ds_) return;\n"
            "    if (g_p.stale || !g_p.sc) { orbitals_fg_reset(); return; }\n"
            "    float W = (float)g_p.ext.width, H = (float)g_p.ext.height;\n"
            "    frame_t *f2_ = &g_p.fr[g_p.fi]; g_p.fi = (g_p.fi + 1) % NFR;\n"
            "    if (prepare_present_frame(f2_) != VK_SUCCESS) { orbitals_fg_reset(); return; }\n"
            "    uint32_t idx2_ = 0;\n"
            "    /* Keep a deferred image from blocking the next game frame for 250 ms. */\n"
            "    VkResult r2_ = vkAcquireNextImageKHR(g_vk.dev, g_p.sc, 33333334ull, f2_->acq, VK_NULL_HANDLE, &idx2_);\n"
            "    if (r2_ == VK_SUCCESS || r2_ == VK_SUBOPTIMAL_KHR) {\n"
            "        if (r2_ == VK_SUBOPTIMAL_KHR) g_p.stale = 1;\n"
            "        present_image *img2_ = &g_p.images[idx2_];\n"
            "        vkResetCommandPool(g_vk.dev, f2_->pool, 0);\n"
            "        VkCommandBufferBeginInfo bi2_ = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};\n"
            "        vkBeginCommandBuffer(f2_->cb, &bi2_);\n"
            "        vk_image_barrier(f2_->cb, img2_->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,\n"
            "                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);\n"
            "        VkRenderingAttachmentInfo ca2_ = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, NULL, img2_->view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_NULL_HANDLE,\n"
            "                                          VK_IMAGE_LAYOUT_UNDEFINED, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, {{{0, 0, 0, 1}}}};\n"
            "        VkRenderingInfo ri2_ = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, g_p.ext}, 1, 0, 1, &ca2_, NULL, NULL};\n"
            "        VkViewport fvp2_ = {0, 0, W, H, 0, 1}; VkRect2D fsc2_ = {{0, 0}, g_p.ext};\n"
            "        float fpc2_[12] = {0, 0, 1, 1, 0.0f, 0, W, H, 0, W, H, hud_on_ ? 1.0f : 0.0f};\n"
            "        VkDescriptorSet sets2_[2] = { fg_curr_ds_, hud_on_ ? g_p.hud_ds : g_p.dummy_ds };\n"
            "        vkCmdBeginRendering(f2_->cb, &ri2_);\n"
            "        vkCmdBindPipeline(f2_->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pipe);\n"
            "        vkCmdSetViewport(f2_->cb, 0, 1, &fvp2_); vkCmdSetScissor(f2_->cb, 0, 1, &fsc2_);\n"
            "        vkCmdBindDescriptorSets(f2_->cb, VK_PIPELINE_BIND_POINT_GRAPHICS, g_p.pl, 0, 2, sets2_, 0, NULL);\n"
            "        vkCmdPushConstants(f2_->cb, g_p.pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof fpc2_, fpc2_);\n"
            "        vkCmdDraw(f2_->cb, 3, 1, 0, 0);\n"
            "        vkCmdEndRendering(f2_->cb);\n"
            "        vk_image_barrier(f2_->cb, img2_->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,\n"
            "                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);\n"
            "        vkEndCommandBuffer(f2_->cb);\n"
            "        VkSemaphoreSubmitInfo w2_ = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, NULL, f2_->acq, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};\n"
            "        VkSemaphoreSubmitInfo s2_ = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, NULL, img2_->ready, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};\n"
            "        VkCommandBufferSubmitInfo cbi2_ = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, NULL, f2_->cb, 0};\n"
            "        VkSubmitInfo2 si2_ = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, NULL, 0, 1u, &w2_, 1, &cbi2_, 1, &s2_};\n"
            "        VkPresentInfoKHR pi2_ = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, NULL, 1, &img2_->ready, 1, &g_p.sc, &idx2_, NULL};\n"
            "        AcquireSRWLockExclusive(&g_vk.qlock);\n"
            "        VkResult sr2_ = vkQueueSubmit2(g_vk.q, 1, &si2_, f2_->fence);\n"
            "        VkResult pr2_ = sr2_ == VK_SUCCESS ? vkQueuePresentKHR(g_vk.q, &pi2_) : sr2_;\n"
            "        ReleaseSRWLockExclusive(&g_vk.qlock);\n"
            "        f2_->used = (sr2_ == VK_SUCCESS);\n"
            "        if (pr2_ == VK_SUCCESS || pr2_ == VK_SUBOPTIMAL_KHR) g_p.hud_extra = 1;\n"
            "        if (pr2_ == VK_SUCCESS && !g_p.stale) return;\n"
            "        g_p.stale = 1;\n"
            "        if (pr2_ < 0 && pr2_ != VK_ERROR_OUT_OF_DATE_KHR) vk_lost(\"FrameGen present\", pr2_);\n"
            "    } else {\n"
            "        f2_->used = 0;\n"
            "        if (r2_ != VK_TIMEOUT && r2_ != VK_NOT_READY) {\n"
            "            g_p.stale = 1;\n"
            "            if (r2_ != VK_ERROR_OUT_OF_DATE_KHR) vk_lost(\"FrameGen acquire\", r2_);\n"
            "        }\n"
            "    }\n"
            "    /* Do not interpolate from a real frame that never reached the display. */\n"
            "    orbitals_fg_reset();\n"
            "}"
        )
        assert "    return 0;\n}\n\nstatic unsigned __stdcall present_main" in text, "vk_present.c present_one return anchor missing"
        text = text.replace(
            "    return 0;\n}\n\nstatic unsigned __stdcall present_main",
            fg_second_present + "\n\nstatic unsigned __stdcall present_main",
            1,
        )
        assert "        finish_item(n, &it, 0);\n    }" in text, "vk_present.c finish_item anchor missing"
        text = text.replace(
            "        finish_item(n, &it, 0);\n    }",
            "        /* Only accepted first presents reach here. Count the previous pair's\n"
            "           optional second image in the interval ending at this present. */\n"
            "        int measured = g_p.hud_prev_ns && now >= g_p.hud_prev_ns;\n"
            "        orbitals_hud_note_present(measured ? now - g_p.hud_prev_ns : 0,\n"
            "                                  measured ? 1 + g_p.hud_extra : 0, g_p.ext.width, g_p.ext.height);\n"
            "        g_p.hud_prev_ns = now;\n"
            "        g_p.hud_extra = 0;\n"
            "        finish_item(n, &it, 0);\n        present_fg_second();\n    }",
            1,
        )
        text = text.replace(
            "    if (g_p.pipe) vkDestroyPipeline(g_vk.dev, g_p.pipe, NULL);",
            "    orbitals_fg_shutdown();\n"
            "    if (g_p.pipe) vkDestroyPipeline(g_vk.dev, g_p.pipe, NULL);\n"
            "    if (g_p.hud_pipe) vkDestroyPipeline(g_vk.dev, g_p.hud_pipe, NULL);\n"
            "    if (g_p.hud_view) vkDestroyImageView(g_vk.dev, g_p.hud_view, NULL);\n"
            "    if (g_p.hud_img) { vkDestroyImage(g_vk.dev, g_p.hud_img, NULL); vk_free_mem(&g_p.hud_mem); }\n"
            "    if (g_p.hud_stage) { vkDestroyBuffer(g_vk.dev, g_p.hud_stage, NULL); vk_free_mem(&g_p.hud_stage_mem); }",
            1,
        )

    dst = staged_dir / name
    write_if_changed(dst, text)
    return dst


def build_nvn(upstream: Path, out_dir: Path, sdk_root: Path, jobs: int) -> Path:
    kit = sdk_root / "kit"
    tools = sdk_root / "tools" / "bin"
    info = json.loads((kit / "kit.json").read_text(encoding="utf-8"))
    place = lambda s: s.replace("{kit}", str(kit))

    clang = str(tools / "clang")
    clangxx = str(tools / "clang++") if (tools / "clang++").is_file() else clang
    ar = str(tools / "llvm-ar") if (tools / "llvm-ar").is_file() else (shutil.which("llvm-ar") or "ar")

    nvn_dir = upstream / "runtime" / "nvn"
    out_dir.mkdir(parents=True, exist_ok=True)
    staged_dir = out_dir / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)
    # Stage patched vk_shader.h (upstream #47: uint32_t fs_flags + VKSH_FS_INT) and vk_pipe.h
    # so all staged vk_*.c files see identical vks_shader layout without touching upstream.
    vk_sh_h = (nvn_dir / "vk" / "vk_shader.h").read_text(encoding="utf-8")
    sh_h_a1 = "    uint8_t dual, alpha, fs_flags;"
    sh_h_a2 = "enum { VKSH_FS_DUAL = 1, VKSH_FS_ALPHA = 2 };"
    assert sh_h_a1 in vk_sh_h and sh_h_a2 in vk_sh_h, "vk_shader.h #47 anchors missing"
    vk_sh_h = vk_sh_h.replace(sh_h_a1, "    uint8_t dual, alpha; uint32_t fs_flags;", 1)
    vk_sh_h = vk_sh_h.replace(sh_h_a2, "enum { VKSH_FS_DUAL = 1, VKSH_FS_ALPHA = 2, VKSH_FS_INT = 4 };", 1)
    sh_h_dst = staged_dir / "vk_shader.h"
    if not sh_h_dst.is_file() or sh_h_dst.read_text(encoding="utf-8") != vk_sh_h:
        sh_h_dst.write_text(vk_sh_h, encoding="utf-8", newline="\n")
    pipe_h_src = (nvn_dir / "vk" / "vk_pipe.h").read_text(encoding="utf-8")
    pipe_h_dst = staged_dir / "vk_pipe.h"
    if not pipe_h_dst.is_file() or pipe_h_dst.read_text(encoding="utf-8") != pipe_h_src:
        pipe_h_dst.write_text(pipe_h_src, encoding="utf-8", newline="\n")
    vk_inc = stage_vulkan_headers(out_dir / "vk_inc", upstream)
    build_builtin_shaders(nvn_dir, out_dir)

    target_flags = [place(f) for f in info["target_flags"]]
    inc_flags = [
        f"-I{COMPAT_INC}",
        f"-I{PS5_DIR}",
        f"-I{staged_dir}",
        f"-I{nvn_dir / 'host'}",
        f"-I{nvn_dir / 'gfx'}",
        f"-I{nvn_dir / 's2tex'}",
        f"-I{nvn_dir / 'gen'}",
        f"-I{nvn_dir / 'vk'}",
        f"-I{out_dir}",
        "-isystem",
        str(vk_inc),
    ]

    c_flags = target_flags + [
        "-std=gnu17",
        "-march=znver2",
        "-mavx2",
        "-mfma",
        "-ffp-contract=off",
        "-O3",
        "-DNDEBUG",
        "-g0",
        "-w",
        "-fno-strict-aliasing",
        "-fms-extensions",
        "-ffunction-sections",
        "-fdata-sections",
        "-D_USE_MATH_DEFINES",
        "-DWIN32_LEAN_AND_MEAN",
        "-DNXRT_GFX_VK",
        "-include",
        "stddef.h",
        "-include",
        "windows.h",
        "-include",
        "posix_win.h",
        "-include",
        "nvn_guard.h",
        "-Dplat_sleep_ns=nvn_plat_sleep_ns",
        "-Dplat_yield=nvn_plat_yield",
        "-Dguest_ns=nvn_guest_ns",
        "-Dg_t0_ns=nvn_g_t0_ns",
    ] + inc_flags

    astc_flags = target_flags + [
        "-x",
        "c++",
        "-std=gnu++17",
        "-march=znver2",
        "-mavx2",
        "-mfma",
        "-mpopcnt",
        "-mf16c",
        "-O3",
        "-DNDEBUG",
        "-g0",
        "-w",
        "-ffunction-sections",
        "-fdata-sections",
        "-DASTCENC_NEON=0",
        "-DASTCENC_SVE=0",
        "-DASTCENC_SSE=41",
        "-DASTCENC_AVX=2",
        "-DASTCENC_X86_GATHERS=0",
        "-DASTCENC_POPCNT=1",
        "-DASTCENC_F16C=1",
    ]

    cpp_flags = target_flags + [
        "-x",
        "c++",
        "-std=gnu++17",
        "-fexceptions",
        "-march=znver2",
        "-mavx2",
        "-mfma",
        "-O3",
        "-DNDEBUG",
        "-g0",
        "-w",
        "-ffunction-sections",
        "-fdata-sections",
        "-include",
        "stddef.h",
        "-include",
        "windows.h",
    ] + inc_flags

    skip_names = {"vk_window.c", "vk_window_hwnd.c", "vk_window_x11.c", "nvn_host.c"}
    sources: list[Path] = [
        stage_patched_nvn_file(nvn_dir / "hle_nvn.c", staged_dir),
        PS5_DIR / "orbitals_nvn_host_ps5.c",
        PS5_DIR / "orbitals_vk_window_ps5.c",
        PS5_DIR / "orbitals_fg_ps5.c",
    ]
    for sub in ("host", "gfx", "s2tex", "gen", "vk"):
        d = nvn_dir / sub
        for f in sorted(list(d.glob("*.c")) + list(d.glob("*.cpp"))):
            if f.name in skip_names:
                continue
            sources.append(stage_patched_nvn_file(f, staged_dir))
    for f in sorted((nvn_dir / "vk" / "third_party").glob("*/*.cpp")):
        sources.append(f)

    t0 = time.time()
    gen_hdr_mtimes = [p.stat().st_mtime for p in out_dir.glob("*.h") if p.is_file()]
    gen_hdr_mtimes += [p.stat().st_mtime for p in staged_dir.glob("*.h") if p.is_file()]
    hdr_mtime = max([
        compat_headers_mtime(),
        (vk_inc / ".vulkan-headers.sha256").stat().st_mtime,
        *gen_hdr_mtimes,
    ])

    def _compile_one(src: Path) -> tuple[Path, str | None]:
        rel_id = src.name if src.parent in (PS5_DIR, staged_dir) else src.relative_to(nvn_dir).as_posix().replace("/", "_")
        obj = out_dir / (rel_id.replace(".", "_") + ".o")
        dep = out_dir / (rel_id.replace(".", "_") + ".d")
        req_mtime = max(src.stat().st_mtime, hdr_mtime)
        if obj.is_file() and obj.stat().st_mtime >= req_mtime and obj.stat().st_size > 0:
            return obj, None
        is_cpp = src.suffix == ".cpp"
        is_astc = "astcenc" in src.as_posix()
        if is_astc:
            cmd = [clangxx, *astc_flags, "-MMD", "-MF", str(dep), "-c", str(src), "-o", str(obj)]
        elif is_cpp:
            cmd = [clangxx, *cpp_flags, "-MMD", "-MF", str(dep), "-c", str(src), "-o", str(obj)]
        else:
            cmd = [clang, *c_flags, "-MMD", "-MF", str(dep), "-c", str(src), "-o", str(obj)]
        res = _atomic_tool_output(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return obj, f"{src}:\n{(res.stdout + res.stderr)[-3000:]}"
        return obj, None

    print(f"[nvn] Cross-compiling {len(sources)} NVN Vulkan sources for PS5 (jobs={jobs})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(_compile_one, sources))

    bad = [err for _, err in results if err]
    if bad:
        print("\n".join(bad[:5]), file=sys.stderr)
        raise SystemExit(f"[nvn] {len(bad)} files failed to compile")

    objs = [obj for obj, _ in results]
    lib = out_dir / "libnvn_ps5.a"
    rsp = out_dir / "nvn_objs.rsp"
    rsp.write_text("\n".join(f'"{o.as_posix()}"' for o in objs) + "\n", encoding="utf-8")
    tmp = out_dir / "libnvn_ps5.a.tmp"
    tmp.unlink(missing_ok=True)
    subprocess.run([ar, "rcs", str(tmp), f"@{rsp}"], check=True)
    tmp.replace(lib)
    print(f"[ok] {lib} ready ({len(objs)} objects, {lib.stat().st_size / (1024*1024):.1f} MiB, {time.time() - t0:.1f}s)")
    return lib


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-compile OrbitalsPCRecomp runtime/nvn for PS5.")
    ap.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "build" / "nvn_ps5")
    ap.add_argument("--sdk", type=Path, default=SDK_ROOT)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv)
    build_nvn(args.upstream.resolve(), args.out_dir.resolve(), args.sdk.resolve(), args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
