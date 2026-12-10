"""Regression tests for PS5 real thread priorities, Vulkan device WB defaults, and Orbitals L3+R3 HUD."""

from __future__ import annotations

from pathlib import Path

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources

ROOT = Path(__file__).resolve().parent.parent


def test_ps5_real_thread_priorities_wired() -> None:
    win_h = (ROOT / "ps5" / "nvn_compat" / "windows.h").read_text(encoding="utf-8")
    aud_c = (ROOT / "ps5" / "orbitals_audio_ps5.c").read_text(encoding="utf-8")
    build_rt = (ROOT / "scripts" / "build_orbitals_ps5.py").read_text(encoding="utf-8")

    assert "scePthreadSetprio(pt, ps5_prio)" in win_h
    assert "ps5_prio = 655;" in win_h
    assert "ps5_prio = 665;" in win_h
    assert "scePthreadSetprio(pthread_self(), 600)" in aud_c
    assert "ps5_nx_prio_" in build_rt
    assert "scePthreadSetprio(pthread_self(), 630)" in build_rt
    assert "ps5_wwise_boost_thunk" not in build_rt
    assert "*(pthread_t*)hp" in build_rt


def test_entry_sets_device_wb_and_256mb_staging() -> None:
    entry_c = (ROOT / "ps5" / "orbitals_entry_ps5.c").read_text(encoding="utf-8")
    assert 'setenv("NXRT_VK_WB_BASE_DEVICE", "1", 0);' in entry_c
    assert 'setenv("NXRT_VK_STAGING_MB", "256", 0);' in entry_c
    assert 'setenv("NXRT_VK_COMPLETION_WAKE", "1", 0);' in entry_c
    assert 'setenv("NXRT_VK_PUSH_DESC", "0", 0);' in entry_c
    assert 'setenv("NXRT_VK_SEEN_BITS", "15", 0);' in entry_c
    assert 'setenv("NXRT_VK_CB_RELEASE", "0", 0);' in entry_c
    assert 'setenv("NXRT_VK_SPLIT_MS", "16", 0);' in entry_c
    assert 'setenv("NXRT_VK_BATCH", "2", 0);' in entry_c
    assert 'setenv("SWR_SYNC_TARGET_FENCE", "1", 0);' in entry_c
    assert 'setenv("SWR_PRESENT_INTERVAL"' not in entry_c
    assert 'setenv("SWR_PACE", "0", 0);' in entry_c
    assert 'setenv("NXRT_VK_SLOW_MS", "250", 0);' in entry_c
    assert 'setenv("NXRT_VK_PHASES", "0", 0);' in entry_c
    assert 'setenv("NXRT_VK_UMA_ZERO_COPY", "1", 0);' in entry_c
    assert 'mkdir(ORBITALS_PS5_DATA_ROOT "/radv-shader-cache", 0777);' in entry_c
    assert 'setenv("HOME", ORBITALS_PS5_DATA_ROOT, 0);' in entry_c
    assert 'setenv("XDG_DATA_HOME", ORBITALS_PS5_DATA_ROOT, 0);' in entry_c
    assert 'setenv("RADV_DEBUG"' not in entry_c
    assert 'setenv("MESA_SHADER_CACHE_DIR", ORBITALS_PS5_DATA_ROOT "/radv-shader-cache", 0);' in entry_c
    assert 'setenv("MESA_SHADER_CACHE_MAX_SIZE", "2G", 0);' in entry_c
    host_c = (ROOT / "ps5" / "orbitals_nvn_host_ps5.c").read_text(encoding="utf-8")
    win_h = (ROOT / "ps5" / "nvn_compat" / "windows.h").read_text(encoding="utf-8")
    assert "__builtin_ia32_rdtsc()" in host_c
    assert 'getenv("ORBITALS_PS5_TSC")' in host_c
    assert "c->QuadPart = (LONGLONG)plat_now_ns();" in win_h
    build_rt = (ROOT / "scripts" / "build_orbitals_ps5.py").read_text(encoding="utf-8")
    assert "u64 plat_ns(void){ return (u64)plat_now_ns(); }" in build_rt


def test_smx_audio_no_zero_hole_and_nvn_o3_hot_cool(tmp_path) -> None:
    build_rt = (ROOT / "scripts" / "build_orbitals_ps5.py").read_text(encoding="utf-8")
    build_nvn = (ROOT / "scripts" / "build_nvn_ps5.py").read_text(encoding="utf-8")
    watchdog = (ROOT / "ps5" / "orbitals_watchdog_ps5.c").read_text(encoding="utf-8")

    # smx_tick only submits real pulled frames (never zero-filled silence holes)
    assert "smx_submit(NULL,mix,pulled,end);" in build_rt
    # audio_output_worker runs at high priority on PS5 + default audio_slowdown=0 + re-prime after fade
    assert 'plat_thread_high_priority();' in build_rt
    assert 'int g_opt_audio_slowdown=0;' in build_rt
    assert 'q->primed=0; q->waiting=q->stall_frames ? q->prime_timeout : 0;' in build_rt
    assert 'q->waiting>=q->prime_timeout' in build_rt
    assert '0.992' in build_rt
    assert "target=.78" not in build_rt
    # Starvation-free PS5 5-tier priority hierarchy (Wwise 635/640, Render/prio42 680, Main/prio43 690, workers 700, bg 735)
    assert "ps5_nx_prio_(int p)" in build_rt
    assert "ps5_wwise_entry_" in build_rt
    assert "ps5_thread_prio_" in build_rt
    assert "if(p < 40) return 635;" in build_rt
    assert "if(p <= 42) return 685;" in build_rt
    assert "if(p == 43 || p == 45) return 695;" in build_rt
    assert "if(p == 44) return 705;" in build_rt
    assert "return 735;" in build_rt
    assert "scePthreadSetprio(pthread_self(), 635)" in build_rt
    assert "unsigned low=q->reserve;" in build_rt
    assert "if(!smooth && q->recovery_frames && q->recovery_frames<48000-4800)" in build_rt
    assert "q->count < low ? 0.992 : 1.0" in build_rt
    # Lock-free RomFS pread + NOPEN 256
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path / "staged")
    fs = (staged / "svc_fs.c").read_text(encoding="utf-8")
    assert "#define NOPEN 256" in fs
    start = fs.index("static int tr_bk2=", fs.index("RomFileHandle* handle=rom_acquire("))
    read = fs[start:fs.index("rom_release(", start)]
    assert read.index("pm_unlock(&g_romlock)") < read.index("romfs_read_exact(") < read.index("pm_lock(&g_romlock)")
    header = (ROOT / "ps5/orbitals_romfs_read.h").read_text(encoding="utf-8")
    assert "pread(fd, dst, chunk, (off_t)offset)" in header
    # Pre-primed PS5 audio ring with click-free decay
    aud_c = (ROOT / "ps5" / "orbitals_audio_ps5.c").read_text(encoding="utf-8")
    assert "ORB_AUDIO_PRIME_FRAMES = 512u" in aud_c
    # FrameGen hitch guard (no blocking sleep in present_fg_second)
    assert "fg_last_p1_ns" in build_nvn
    assert "present_fg_second()" in build_nvn
    # Non-blocking FrameGen 2nd present runs after finish_item() with 4-image swapchain
    assert "finish_item(n, &it, 0);\\n        present_fg_second();" in build_nvn
    assert "NFR = 4" in build_nvn
    # NVN compiled with -O3 + AVX2 and staggered hot-page cooling (HOT_STREAK=3, HOT_COOL_FRAMES=600)
    assert "HOT_STREAK = 3, HOT_COOL_FRAMES = 600" in build_nvn
    assert '"-O3"' in build_nvn
    assert '"-mavx2"' in build_nvn
    # Live PS5 profiler hook wired
    assert "orbitals_ps5_sample_hot_chunks" in build_rt
    assert "prof.flag" in watchdog


def test_stage_vk_mem_applies_staggered_hot_cool(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import build_nvn_ps5 as bnvn

    src = tmp_path / "vk_mem.c"
    src.write_text(
        "enum { PAGE = 4096, GRAN = 2u << 20, HOT_STREAK = 3, HOT_COOL_FRAMES = 240 };\n",
        encoding="utf-8",
    )
    out = bnvn.stage_patched_nvn_file(src, tmp_path / "staged")
    txt = out.read_text(encoding="utf-8")
    assert "PAGE = 16384" in txt
    assert "HOT_STREAK = 3, HOT_COOL_FRAMES = 600" in txt
    assert "HOT_COOL_FRAMES = 240" not in txt


def test_selective_o2_hot_chunks_loader(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_orbitals_code_ps5 as gcode

    chunks = gcode.load_hot_chunks(ROOT / "ps5" / "hot_chunks.txt")
    assert len(chunks) >= 38
    assert "code_000.c" in chunks
    assert "code_763.c" in chunks
    assert all(c.endswith(".c") and "#" not in c for c in chunks)

    # Verify stage_ps5_hot_cpu_h rewrites SWR_FN for M=0 while preserving always_inline
    (tmp_path / "runtime").mkdir()
    fake_src = tmp_path / "runtime" / "cpu.h"
    fake_src.write_text(
        "#define SWR_FN(n) static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e); \\\n"
        "  void n(CPU* __restrict__ c, u64 e){ n##_b(c,c->mem,e); } \\\n"
        "  static void n##_b(CPU* __restrict__ c, u8* __restrict__ M, u64 e){\n"
        "static inline __attribute__((always_inline)) int foo(void) { return 1; }\n",
        encoding="utf-8",
    )
    hot_dir = gcode.stage_ps5_hot_cpu_h(tmp_path, tmp_path / "hot_inc")
    out_h = (hot_dir / "cpu.h").read_text(encoding="utf-8")
    assert "__attribute__((always_inline))" in out_h
    assert "(u8*)0" in out_h


def test_orbitals_hud_and_backend_hook_present() -> None:
    hud_h = (ROOT / "ps5" / "orbitals_hud_ps5.h").read_text(encoding="utf-8")
    hud_c = (ROOT / "ps5" / "orbitals_hud_ps5.c").read_text(encoding="utf-8")
    hud_f = (ROOT / "ps5" / "orbitals_hud.frag").read_text(encoding="utf-8")
    back_c = (ROOT / "ps5" / "orbitals_backend_ps5.c").read_text(encoding="utf-8")
    build_nvn = (ROOT / "scripts" / "build_nvn_ps5.py").read_text(encoding="utf-8")

    assert "ORBITALS_HUD_W = 960" in hud_h
    assert "draw_orbitals_starburst" in hud_c
    assert "draw_chamfer_panel" in hud_c
    assert "ORBITALS // PS5 CONTROL DECK" in hud_c or "// PS5 CONTROL DECK" in hud_c
    assert "sampler2D hud_tex" in hud_f
    assert "orbitals_hud_update_pad" in back_c
    assert "orbitals_hud_frag_spv" in build_nvn
    assert "orbitals_hud_note_gpu_ms" in build_nvn
    assert "samp_get_m_info" in build_nvn
    assert "UNIFORM_BUFFER_DYNAMIC" in build_nvn
    assert "write_set_dc" in build_nvn
    assert 'elif name == "vk_tex.c":' in build_nvn
    assert "compose_hud" in build_nvn
    assert "dummy_ds" in build_nvn
    assert "sets2_[2]" in build_nvn


def test_native_ps5_vulkan_framegen_wired() -> None:
    for sname in ("fg_luma.comp", "fg_flow.comp", "fg_warp.comp"):
        p = ROOT / "ps5" / "shaders" / sname
        assert p.is_file(), f"Missing FrameGen compute shader {sname}"
        txt = p.read_text(encoding="utf-8")
        assert "#version 450" in txt
    fg_c = (ROOT / "ps5" / "orbitals_fg_ps5.c").read_text(encoding="utf-8")
    hud_c = (ROOT / "ps5" / "orbitals_hud_ps5.c").read_text(encoding="utf-8")
    build_nvn = (ROOT / "scripts" / "build_nvn_ps5.py").read_text(encoding="utf-8")

    assert "orbitals_fg_ensure" in fg_c
    assert "orbitals_fg_record" in fg_c
    assert "FRAMEGEN 2X (LIVE)" in hud_c
    assert '"RESOLUTION"' in hud_c
    assert "1440P EXP (RESTART)" in hud_c
    assert "4K EXP (RESTART)" in hud_c
    assert "APPLY / CHANGE" in hud_c
    assert "orbitals_fg_ps5.c" in build_nvn
    assert "orbitals_fg_record(" in build_nvn


def test_upstream_audio_unthrottled_and_btex_view_and_aot_discovery(tmp_path: Path) -> None:
    import struct
    import sys
    from types import SimpleNamespace

    build_rt = (ROOT / "scripts" / "build_orbitals_ps5.py").read_text(encoding="utf-8")
    build_nvn = (ROOT / "scripts" / "build_nvn_ps5.py").read_text(encoding="utf-8")

    # PR #44 notify_mode==2 gate must NOT be present (starves Wwise down to 512 frames = 10.6 ms)
    assert "s->notify_mode != 2" not in build_rt
    # Upstream #31 (67fddf15): buffer texture sampled as image -> btex_view (Deep Matter Caves laser)
    assert "static VkImageView btex_view(" in build_nvn
    assert "return btex_view(&r, b, layout);" in build_nvn

    # Upstream 3b14ffa7: discover_entries finds PACIASP/BTI/post-padding uncovered functions
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_orbitals_code_ps5 as genc

    # Build a tiny fake NSO text section:
    # [0] covered func (0x40000000..0x40000004)
    # [2] NOP padding
    # [3] uncovered PACIASP (0xd503233f) at 0x4000000c
    # [4] uncovered body insn (0xd65f03c0 RET) at 0x40000010 (prev not covered, not mark -> not added)
    # [5] zero padding
    # [6] uncovered BTI c (0xd503245f) at 0x40000018
    words = [0x910003FD, 0xD65F03C0, 0xD503201F, 0xD503233F, 0xD65F03C0, 0x00000000, 0xD503245F]
    img = struct.pack(f"<{len(words)}I", *words)
    mod = SimpleNamespace(name="main", build_id=b"\xaa\xbb", base=0x40000000, text=(0, len(img)), image=img)
    prog = SimpleNamespace(funcs={0x40000000: SimpleNamespace(start=0x40000000, addrs=[0x40000000, 0x40000004])})
    found = genc.discover_entries(prog, [mod])
    assert found == [0x4000000C, 0x40000018], f"Unexpected discovered entries: {[hex(x) for x in found]}"

    key = genc.discovery_key([mod], 0x40000000)
    cache = tmp_path / "Orbitals.discovered"
    genc.write_discovered(cache, key, found)
    assert genc.read_discovered(cache, key) == found
    assert genc.read_discovered(cache, key + " mismatch") is None

    # Address-range Wwise DSP auto-promotion works regardless of chunk numbering
    bdir = tmp_path / "Orbitals_build"
    bdir.mkdir()
    (bdir / "code_755.c").write_text("void F_457FFF50(CPU* RESTRICT c, u64 e){\n}\n", encoding="utf-8")
    (bdir / "code_909.c").write_text("void F_46A0E814(CPU* RESTRICT c, u64 e){\n}\n", encoding="utf-8")
    (bdir / "code_910.c").write_text("SWR_FN(F_46A3078C)\n", encoding="utf-8")
    assert genc.discover_address_range_chunks(bdir) == ["code_909.c"]
    (bdir / "code_910.c").write_text("SWR_FN(F_46A3078C){\n}\n", encoding="utf-8")
    assert genc.discover_address_range_chunks(bdir) == ["code_909.c", "code_910.c"]

    # Hot cpu.h inlines hardware FMA3 / min / max / sqrt fast-paths with bit-exact ARM fallback
    hot_inc = genc.stage_ps5_hot_cpu_h(ROOT / "third_party" / "upstream", tmp_path / "gen")
    hot_cpu = (hot_inc / "cpu.h").read_text(encoding="utf-8")
    assert "ps5_fp_fma32_" in hot_cpu
    assert "__builtin_fmaf" in hot_cpu
    assert "#define fp_fma32(a,b,c) ps5_fp_fma32_((a),(b),(c))" in hot_cpu
    assert "ps5_fp_maxnm32_" in hot_cpu
    assert "ps5_fp_sqrt32_" in hot_cpu
    assert "#define FNAN2_32(res,x,y) (res)" in hot_cpu
