"""Regression tests for PS5 NVN hot-path guard performance and safety."""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_nvn_guard_uses_zero_syscall_sigsetjmp() -> None:
    guard_h = (ROOT / "ps5" / "nvn_compat" / "nvn_guard.h").read_text(encoding="utf-8")
    assert "sigsetjmp(gb_ps5_, 0)" in guard_h, "NVN_GUARDED must pass savemask=0 to avoid sigprocmask syscalls"
    assert "sigsetjmp(gb_ps5_, 1)" not in guard_h


def test_vm_fault_handler_keeps_nodefer_and_safe_dmem_order() -> None:
    vm_c = (ROOT / "ps5" / "orbitals_vm_ps5.c").read_text(encoding="utf-8")
    assert "SA_NODEFER" in vm_c
    # Lazy DMEM demand-commit must remain before NVN dirty-page hook, and no eager back_range on mprotect
    idx_dmem = vm_c.find("/* 1) Lazy DMEM demand-commit FIRST")
    idx_nvn = vm_c.find("/* 2) NVN write-protect dirty tracker")
    assert idx_dmem != -1 and idx_nvn != -1 and idx_dmem < idx_nvn
    assert "orbitals_vm_dirty_mprotect" not in vm_c


def test_build_nvn_tracks_compat_headers_mtime() -> None:
    spec = importlib.util.spec_from_file_location("build_nvn_ps5", ROOT / "scripts" / "build_nvn_ps5.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "compat_headers_mtime")
    assert mod.compat_headers_mtime() > 0.0


def test_framegen_scene_cut_precedes_motion_search_and_warp() -> None:
    shaders = ROOT / "ps5" / "shaders"
    flow = (shaders / "fg_flow.comp").read_text().split("void main()", 1)[1]
    warp = (shaders / "fg_warp.comp").read_text().split("void main()", 1)[1]
    for shader, first_motion_read in ((flow, "block_sad("), (warp, "texture(u_flow_tex")):
        bypass = shader.index("if (is_scene_cut())")
        assert bypass < shader.index("return;", bypass) < shader.index(first_motion_read)


def test_cutoff_changes_rebuild_both_shaders(tmp_path, monkeypatch) -> None:
    from scripts import build_nvn_ps5 as build

    if not (shutil.which("glslang") or shutil.which("glslangValidator")):
        pytest.skip("glslang is required to compile FrameGen shaders")
    ps5 = tmp_path / "ps5"
    shaders = shutil.copytree(ROOT / "ps5" / "shaders", ps5 / "shaders")
    monkeypatch.setattr(build, "PS5_DIR", ps5)
    nvn = tmp_path / "nvn"
    (nvn / "vk" / "shaders").mkdir(parents=True)
    out = tmp_path / "generated"
    out.mkdir()
    build.build_builtin_shaders(nvn, out)

    headers = [out / "fg_flow_comp.h", out / "fg_warp_comp.h"]
    before = [header.read_bytes() for header in headers]
    cutoff = shaders / "fg_scene_cut.glsl"
    cutoff.write_text(cutoff.read_text().replace("> pc.cut_thresh", ">= pc.cut_thresh"))
    newer = max(header.stat().st_mtime for header in headers) + 1
    os.utime(cutoff, (newer, newer))
    build.build_builtin_shaders(nvn, out)
    assert all(header.read_bytes() != old for header, old in zip(headers, before))


def test_masked_texture_clear_preserves_channels(tmp_path):
    import subprocess
    from scripts import build_nvn_ps5 as build

    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    upstream = (
        ROOT / "third_party/upstream/runtime/nvn/vk/vk_replay.c"
    )

    staged = build.stage_patched_nvn_file(
        upstream, tmp_path
    ).read_text()

    start = staged.index("static void clear_tex(")
    end = staged.index("// ---------- Counters", start)
    clear = staged[start:end]

    assert "clear_draw(im, vf, lv" in clear
    assert "if (!mask) return;" in clear
    assert "cleared whole (a partial mask" not in clear

    runner_source = tmp_path / "masked_clear.c"
    runner_source.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VKF_COMPRESSED 1
#define RED_ONCE(...) ((void)0)
#define PASS_END() ((void)0)

typedef struct {
    unsigned flags;
    VkFormat vk;
} format_info;

typedef struct {
    struct { int format; } d;
} tex_t;

typedef struct {
    int xoffset,yoffset,zoffset,width,height,depth;
} region_t;

typedef struct {
    int tex,has_view,is_uint;
    struct {
        unsigned set_levels,base_level;
        unsigned set_layers,min_layer;
        unsigned set_format,format;
    } view;
    region_t r;
    unsigned mask;
    union {
        float f[4];
        uint32_t u[4];
    } c;
} p_clear_tex;

typedef struct {
    format_info *fi;
    unsigned w,h,levels,layers;
    VkImageViewType vtype;
    VkImageUsageFlags usage;
    VkImageAspectFlags aspect;
    VkImageLayout rest;
    VkImage img;
    int content;
} vkt_image;

static tex_t texture;
static format_info format = {
    0, VK_FORMAT_R8G8B8A8_UNORM
};

static vkt_image image;
static struct { unsigned clears; } g_st;

static unsigned draws, transfers, passes;
static unsigned observed_mask;
static unsigned observed_layer;
static unsigned observed_layers;
static VkRect2D observed_rect;
static float pixels[4];

static const tex_t *snap(int id) { return &texture; }

static vkt_image *vkt_resolve(const tex_t *t) {
    return &image;
}

static unsigned mipd(unsigned d,unsigned lv) {
    return d >> lv ? d >> lv : 1;
}

static VkFormat vkf_view_format(int f,int v) {
    return format.vk;
}

static unsigned fmt_channels(VkFormat f) {
    return f == VK_FORMAT_R8G8_UNORM ? 3 : 15;
}

static int fmt_int_kind(VkFormat f) { return 0; }

static VkClearValue clear_color_value(
    VkFormat f,const float *c,const uint32_t *u,int is_uint
) {
    VkClearValue val;
    memcpy(val.color.float32,c,16);
    return val;
}

static void clear_draw(
    vkt_image *im,VkFormat f,uint32_t lv,
    uint32_t layer,uint32_t layers,int ds,int kind,
    unsigned mask,int dw,unsigned sm,VkRect2D rect,
    const uint32_t values[4],float depth,uint32_t stencil
) {
    draws++;
    observed_mask=mask;
    observed_layer=layer;
    observed_layers=layers;
    observed_rect=rect;

    for(unsigned i=0;i<4;i++)
        if(mask & (1u<<i))
            memcpy(&pixels[i],&values[i],4);
}

static VkImageView vkt_view_raw_(
    vkt_image *im,VkFormat f,VkImageViewType vt,
    unsigned lv,unsigned nl,unsigned layer,unsigned layers,
    VkImageAspectFlags aspect,const VkComponentMapping *mapping
) {
    return (VkImageView)(uintptr_t)1;
}

static void clear_pass(
    VkImageView v,VkFormat f,int ds,int cd,int cs,
    VkRect2D rect,uint32_t layers,VkClearValue val
) { passes++; }

static VkCommandBuffer vks_cb(void) { return VK_NULL_HANDLE; }
static void barrier_all(VkCommandBuffer cb) {}

static VkImageLayout xfer_in(
    VkCommandBuffer cb,vkt_image *im,int write
) { return VK_IMAGE_LAYOUT_GENERAL; }

static void xfer_out(
    VkCommandBuffer cb,vkt_image *im,VkImageLayout l
) {}

#define vkCmdClearColorImage(...) (++transfers)
#define vkCmdClearDepthStencilImage(...) (++transfers)

""" + clear + r"""

int main(void) {
    image = (vkt_image){
        .fi=&format,.w=128,.h=128,
        .levels=2,.layers=4,
        .vtype=VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .aspect=VK_IMAGE_ASPECT_COLOR_BIT,
        .rest=VK_IMAGE_LAYOUT_GENERAL
    };

    p_clear_tex c = {
        .r={4,8,1,16,24,2},
        .mask=5,
        .c.f={0.1f,0.2f,0.3f,0.4f}
    };

    pixels[0]=pixels[1]=pixels[2]=pixels[3]=0.8f;

    clear_tex(&c);

    assert(draws==1 && transfers==0 && passes==0);
    assert(observed_mask==5);
    assert(observed_layer==1 && observed_layers==2);
    assert(observed_rect.offset.x==4);
    assert(observed_rect.offset.y==8);
    assert(observed_rect.extent.width==16);
    assert(observed_rect.extent.height==24);

    assert(pixels[0]==0.1f && pixels[1]==0.8f);
    assert(pixels[2]==0.3f && pixels[3]==0.8f);

    /* A zero mask must be a no-op. */
    c.mask=0;
    clear_tex(&c);
    assert(draws==1 && transfers==0 && passes==0);

    /* Full channel masks retain the existing fast path. */
    c.mask=15;
    clear_tex(&c);
    assert(passes==1 && draws==1);

    /* Unsupported masked clears must not overwrite data. */
    image.usage=0;
    c.mask=1;
    clear_tex(&c);
    assert(draws==1 && transfers==0 && passes==1);

    /* Out-of-bounds masked regions must not submit a draw. */
    image.usage=VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    c.r.xoffset=127;
    clear_tex(&c);
    assert(draws==1 && transfers==0 && passes==1);

    return 0;
}
""", encoding="utf-8")

    runner = tmp_path / "masked_clear"

    subprocess.run([
        cc, "-std=c11", "-O2",
        str(runner_source), "-o", str(runner)
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=10)
