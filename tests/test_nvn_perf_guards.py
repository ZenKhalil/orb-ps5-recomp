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


def test_layered_texture_blit_preserves_all_layers(tmp_path):
    import subprocess
    from scripts import build_nvn_ps5 as build

    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    probe = subprocess.run(
        [cc, "-E", "-x", "c", "-"],
        input="#include <vulkan/vulkan.h>",
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        pytest.skip("Vulkan headers required")

    upstream = ROOT / "third_party/upstream/runtime/nvn/vk/vk_replay.c"
    staged = build.stage_patched_nvn_file(
        upstream, tmp_path
    ).read_text()

    start = staged.index("static void copy_t2t(")
    end = staged.index("static void clear_tex(", start)
    copy = staged[start:end]

    assert "n < 64; z++" not in copy

    start = copy.index("VkImageBlit r = {")
    end = copy.index("else vkCmdBlitImage", start)
    end = copy.index(";", end) + 1
    blit = copy[start:end]

    runner_source = tmp_path / "layered_blit.c"
    runner_source.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#define RED_ONCE(...) ((void)0)

typedef struct {
    int xoffset,yoffset,zoffset,width,height,depth;
} region_t;

typedef struct {
    region_t sr,dr;
} copy_t;

typedef struct {
    VkFormat vk;
} format_t;

typedef struct {
    unsigned layers;
    VkImage img;
    format_t *fi;
} image_t;

static unsigned calls;
static VkImageBlit observed;
static VkFilter observed_filter;

static void record_blit(
    VkCommandBuffer cb,
    VkImage src,VkImageLayout sl,
    VkImage dst,VkImageLayout dl,
    uint32_t count,
    const VkImageBlit *region,
    VkFilter filter
) {
    assert(count==1);
    calls++;
    observed=*region;
    observed_filter=filter;
}

#define vkCmdBlitImage record_blit

static void check(
    int nz,int src_z,int dst_z,
    unsigned src_layers,unsigned dst_layers,
    int mirrored,int filt,int expected
) {
    format_t fmt={VK_FORMAT_R8G8B8A8_UNORM};
    image_t src={src_layers,VK_NULL_HANDLE,&fmt};
    image_t dst={dst_layers,VK_NULL_HANDLE,&fmt};
    image_t *s=&src,*d=&dst;

    copy_t request={
        .sr={4,8,src_z,32,64,nz},
        .dr={16,24,dst_z,64,128,nz}
    };
    copy_t *c=&request;

    unsigned sl=1,dl=2,sz0=3,dz0=5;

    int x0=mirrored?80:16;
    int x1=mirrored?16:80;
    int y0=24,y1=152;

    VkImageAspectFlags sa=VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags da=VK_IMAGE_ASPECT_COLOR_BIT;

    VkCommandBuffer cb=VK_NULL_HANDLE;
    VkImageLayout ls=VK_IMAGE_LAYOUT_GENERAL;
    VkImageLayout ld=VK_IMAGE_LAYOUT_GENERAL;

    int depth=0,copied=1;
    calls=0;

""" + blit + r"""

    assert(copied==expected);
    assert(calls==(unsigned)expected);

    if(expected) {
        assert(observed.srcSubresource.layerCount==(unsigned)nz);
        assert(observed.dstSubresource.layerCount==(unsigned)nz);

        assert(observed.srcSubresource.baseArrayLayer==
               sz0+(unsigned)src_z);
        assert(observed.dstSubresource.baseArrayLayer==
               dz0+(unsigned)dst_z);

        assert(observed.srcSubresource.mipLevel==sl);
        assert(observed.dstSubresource.mipLevel==dl);

        assert(observed.srcOffsets[0].x==4);
        assert(observed.srcOffsets[1].x==36);
        assert(observed.srcOffsets[0].y==8);
        assert(observed.srcOffsets[1].y==72);

        assert(observed.dstOffsets[0].x==x0);
        assert(observed.dstOffsets[1].x==x1);
        assert(observed.dstOffsets[0].y==24);
        assert(observed.dstOffsets[1].y==152);

        assert(observed_filter==
               (filt?VK_FILTER_LINEAR:VK_FILTER_NEAREST));
    }
}

int main(void) {
    const int counts[]={1,63,64,65,128,257};

    for(unsigned i=0;i<sizeof counts/sizeof counts[0];i++)
    for(int mirror=0;mirror<=1;mirror++)
    for(int linear=0;linear<=1;linear++) {
        int n=counts[i];

        check(n,2,4,512,512,mirror,linear,1);

        /* Exact final layer is valid. */
        check(n,2,4,n+5,n+9,mirror,linear,1);

        /* Source or destination extends beyond the image. */
        check(n,2,4,n+4,n+9,mirror,linear,0);
        check(n,2,4,n+5,n+8,mirror,linear,0);
    }

    check(65,-1,4,512,512,0,0,0);
    check(65,2,-1,512,512,0,0,0);

    return 0;
}
""", encoding="utf-8")

    runner = tmp_path / "layered_blit"

    subprocess.run([
        cc, "-std=c11", "-O2",
        str(runner_source), "-o", str(runner)
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=10)


def test_window_builder_present_interval(tmp_path):
    import shutil
    import subprocess
    from scripts.build_nvn_ps5 import stage_patched_nvn_file

    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    root = ROOT / "third_party/upstream/runtime/nvn"

    hle = stage_patched_nvn_file(
        root / "hle_nvn.c", tmp_path
    ).read_text()

    registry = stage_patched_nvn_file(
        root / "gen/hle_nvn_registry.gen.c", tmp_path
    ).read_text()

    assert (
        '{"nvnWindowBuilderGetPresentInterval", NXRT_HLE_NVN, 1,'
        in registry
    )

    assert (
        'nxrt_stub_log("nvnWindowBuilderGetPresentInterval"'
        not in registry
    )

    start = hle.index("NVN(nvnWindowBuilderSetPresentInterval,")
    end = hle.index("NVN(nvnWindowInitialize,", start)
    implementation = hle[start:end]

    defaults = next(
        line for line in hle.splitlines()
        if line.startswith("NVN(nvnWindowBuilderSetDefaults,")
    )

    runner_source = tmp_path / "window_interval.c"

    runner_source.write_text(r"""
#include <stdint.h>
#include <assert.h>
#include <string.h>

typedef void NVNdevice;

typedef struct {
    NVNdevice *dev;
    int interval;
} win_builder_t;

typedef win_builder_t NVNwindowBuilder;

typedef struct {
    uint64_t x[32];
} NxwGuestCpu;

#define WB(b) ((win_builder_t *)(b))
#define NVN(name, ret, ...) static ret h_##name(__VA_ARGS__)
#define NXRT_API

""" + defaults + "\n" + implementation + r"""

int main(void) {
    NVNwindowBuilder a={0}, b={0};

    h_nvnWindowBuilderSetDefaults(&a);
    h_nvnWindowBuilderSetDefaults(&b);

    assert(h_nvnWindowBuilderGetPresentInterval(&a)==1);
    assert(h_nvnWindowBuilderGetPresentInterval(&b)==1);

    NxwGuestCpu cpu={0};

    for(int interval=0;interval<=5;interval++){
        h_nvnWindowBuilderSetPresentInterval(&a,interval);

        assert(
            h_nvnWindowBuilderGetPresentInterval(&a)==interval
        );

        cpu.x[0]=(uintptr_t)&a;
        cpu.x[1]=12345;

        adapter_nvnWindowBuilderGetPresentInterval(&cpu);

        assert(cpu.x[0]==(uint64_t)interval);
        assert(cpu.x[1]==12345);

        assert(h_nvnWindowBuilderGetPresentInterval(&b)==1);
    }

    h_nvnWindowBuilderSetDefaults(&a);
    assert(h_nvnWindowBuilderGetPresentInterval(&a)==1);

    return 0;
}
""", encoding="utf-8")

    runner = tmp_path / "window_interval"

    subprocess.run([
        cc, "-std=c11", "-O2",
        str(runner_source), "-o", str(runner)
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=10)


def test_particle_warp_sync_policy():
    entry = (ROOT / "ps5/orbitals_entry_ps5.c").read_text()
    vk = ROOT / "third_party/upstream/runtime/nvn/vk"

    device = (vk / "vk_dev.c").read_text()
    shader = (vk / "vk_shader.c").read_text()
    subgroups = (vk / "vk_subgroups.h").read_text()

    assert 'setenv("NXRT_VK_WARP_SYNC",' in entry
    assert '"/particle-warp-sync-off.flag"' in entry
    assert '? "0" : "1", 0);' in entry

    assert "g_vk.warp_sync = warp_requested && warp_supported" in device

    assert (
        "g_vk.warp_sync && s->stage == VKS_CS "
        "&& vk_is_particle_sort_shader(key)"
        in shader
    )

    for key in (
        "5c7fb5af900ce0bc",
        "f27f74bb26d86ae9",
        "d032ce5090303e01",
    ):
        assert key in subgroups


def test_particle_warp_sync_spirv(tmp_path):
    import ctypes
    import subprocess

    cc = shutil.which("cc")
    glslang = shutil.which("glslangValidator")
    validator = shutil.which("spirv-val")

    if os.name != "posix" or not all((cc, glslang, validator)):
        pytest.skip("Native compiler and SPIR-V tools required")

    vk = ROOT / "third_party/upstream/runtime/nvn/vk"
    library = tmp_path / "libwarp.so"

    subprocess.run([
        cc, "-std=c11", "-O2", "-shared", "-fPIC",
        str(vk / "vk_spv_issue2.c"),
        "-o", str(library)
    ], check=True)

    shader = tmp_path / "particle.comp"
    original = tmp_path / "original.spv"
    modified = tmp_path / "modified.spv"

    shader.write_text("""
#version 450
layout(local_size_x=32) in;
layout(set=0, binding=0) buffer Output {
    uint values[];
} result_data;

shared uint scratch[32];

void main() {
    uint i = gl_LocalInvocationIndex;
    scratch[i] = i + 1u;
    result_data.values[i] = scratch[(i + 1u) % 32u];
}
""")

    subprocess.run([
        glslang, "-V", "--target-env", "vulkan1.3",
        str(shader), "-o", str(original)
    ], check=True)

    data = original.read_bytes()
    words = (ctypes.c_uint32 * (len(data)//4)).from_buffer_copy(data)

    lib = ctypes.CDLL(str(library))
    libc = ctypes.CDLL(None)

    libc.free.argtypes = [ctypes.c_void_p]
    libc.free.restype = None

    transform = lib.vkspv_warp_sync
    transform.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
    ]
    transform.restype = ctypes.c_void_p

    count = ctypes.c_size_t()
    control = ctypes.c_uint()
    memory = ctypes.c_uint()

    ptr = transform(
        words, len(words),
        ctypes.byref(count),
        ctypes.byref(control),
        ctypes.byref(memory)
    )

    assert ptr

    try:
        assert control.value > 0
        modified.write_bytes(ctypes.string_at(ptr, count.value * 4))
    finally:
        libc.free(ptr)

    assert bytes(words) == data

    for module in (original, modified):
        subprocess.run([
            validator, "--target-env", "vulkan1.3", str(module)
        ], check=True)


def test_pipeline_compilation_single_owner(tmp_path):
    import subprocess
    from scripts.build_nvn_ps5 import stage_patched_nvn_file

    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("POSIX C compiler required")

    vk = ROOT / "third_party/upstream/runtime/nvn/vk"

    staged = stage_patched_nvn_file(
        vk / "vk_pipe.c", tmp_path
    ).read_text()

    start = staged.index("static int g_pipeline_building;")
    end = staged.index(
        "// ---------- Graphics pipeline libraries", start
    )

    (tmp_path / "pipeline.inc").write_text(staged[start:end])

    harness = tmp_path / "pipeline_test.c"

    harness.write_text(r"""
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include "vk_hmap.h"

typedef void *VkPipeline;
typedef pthread_cond_t CONDITION_VARIABLE;

#define CONDITION_VARIABLE_INIT PTHREAD_COND_INITIALIZER
#define INFINITE 0
#define AcquireSRWLockExclusive pthread_mutex_lock
#define ReleaseSRWLockExclusive pthread_mutex_unlock
#define WakeAllConditionVariable pthread_cond_broadcast

static pthread_mutex_t g_pl = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int t_prewarm;
static int failed_mark;

#define PIPE_FAILED ((void *)&failed_mark)

static _Atomic int waiting;
static _Atomic int completed;

static int wait_ready(
    pthread_cond_t *c, pthread_mutex_t *m,
    int timeout, int flags)
{
    atomic_store(&waiting, 1);
    return pthread_cond_wait(c, m);
}

#define SleepConditionVariableSRW wait_ready

#include "pipeline.inc"

static vk_hmap pipelines = {sizeof(int)};
static vk_hmap layouts = {sizeof(int)};
static int handles[4];
static int layout_handle;
static int requested_key = 1;
static void *expected;

static void *consumer(void *arg) {
    void *layout = NULL;

    void *result = pipeline_find_or_claim(
        &pipelines, &requested_key, &layouts, &layout);

    assert(result == expected);

    if (expected != PIPE_FAILED)
        assert(layout == &layout_handle);

    atomic_store(&completed, 1);
    return NULL;
}

static void check_case(int failure) {
    int unrelated = 2;
    pthread_t thread;

    atomic_store(&waiting, 0);
    atomic_store(&completed, 0);

    /* A prewarm thread claims a missing pipeline. */
    t_prewarm = 1;

    assert(!pipeline_find_or_claim(
        &pipelines, &requested_key, NULL, NULL));

    /* A second prewarm request must not compile it again. */
    assert(pipeline_find_or_claim(
        &pipelines, &requested_key, NULL, NULL) == PIPE_FAILED);

    t_prewarm = 0;

    expected = failure ? PIPE_FAILED : &handles[0];

    assert(!pthread_create(&thread, NULL, consumer, NULL));

    while (!atomic_load(&waiting))
        sched_yield();

    assert(!atomic_load(&completed));

    /* Unrelated pipelines remain accessible during compilation. */
    assert(!pipeline_find_or_claim(
        &pipelines, &unrelated, NULL, NULL));

    assert(pipeline_publish(
        &pipelines, &unrelated, &handles[1]) == &handles[1]);

    assert(pipeline_find_or_claim(
        &pipelines, &unrelated, NULL, NULL) == &handles[1]);

    if (!failure) {
        pthread_mutex_lock(&g_pl);
        vk_hm_put(&layouts, &requested_key, &layout_handle);
        pthread_mutex_unlock(&g_pl);
    }

    pipeline_publish(
        &pipelines, &requested_key,
        failure ? NULL : &handles[0]);

    assert(!pthread_join(thread, NULL));
    assert(atomic_load(&completed));

    assert(pipeline_find_or_claim(
        &pipelines, &requested_key, NULL, NULL) == expected);

    vk_hm_free(&pipelines);
    vk_hm_free(&layouts);
}

int main(void) {
    for (int i = 0; i < 100; i++) {
        check_case(0);
        check_case(1);
    }
    return 0;
}
""", encoding="utf-8")

    binary = tmp_path / "pipeline_test"

    subprocess.run([
        cc, "-std=c11", "-O2", "-pthread",
        "-I", str(vk),
        str(harness), "-o", str(binary)
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=20)


def test_runtime_log_flush_policy(tmp_path):
    import subprocess
    from scripts.build_orbitals_ps5 import stage_runtime_sources

    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("POSIX C compiler required")

    stage_runtime_sources(
        ROOT / "third_party/upstream", tmp_path
    )

    staged = (tmp_path / "plat.c").read_text()

    start = staged.index("void logf_(")
    end = staged.index("void fatal(", start)

    (tmp_path / "logger.inc").write_text(staged[start:end])

    harness = tmp_path / "log_test.c"
    harness.write_text(r"""
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <pthread.h>

typedef uint64_t u64;
typedef pthread_mutex_t PMutex;

static FILE* g_logf;
static FILE* g_log_redirect;
static PMutex g_logm;
static int g_logm_ok;
static int g_verbose=1;
static const char* g_exedir="";
static const char* g_exename="runtime-test";
static u64 now_ns=1000000000ull;
static int flushes;

#define pm_init(p) pthread_mutex_init(p,NULL)
#define pm_lock pthread_mutex_lock
#define pm_unlock pthread_mutex_unlock

static u64 plat_ns(void){ return now_ns; }

static int counted_flush(FILE* f){
    ++flushes;
    return fflush(f);
}

#define fflush counted_flush
#include "logger.inc"
#undef fflush

int main(int argc,char** argv){
    assert(!unsetenv("ORBITALS_PS5_SYNC_LOG"));

    if(argc>1){
        assert(!setenv("ORBITALS_PS5_SYNC_LOG","1",1));
        for(int i=0;i<100;i++)
            logf_(1,"sync message\n");

        assert(flushes==100);
        fclose(g_logf);
        return 0;
    }

    logf_(1,"first\n");
    assert(flushes==1);

    for(int i=0;i<100;i++)
        logf_(1,"routine %d\n",i);

    assert(flushes==1);

    now_ns+=249000000ull;
    logf_(1,"before deadline\n");
    assert(flushes==1);

    now_ns+=1000000ull;
    logf_(1,"after deadline\n");
    assert(flushes==2);

    logf_(0,"warning\n");
    assert(flushes==3);

    g_verbose=2;
    logf_(2,"verbose\n");
    assert(flushes==4);

    fclose(g_logf);

    FILE* f=fopen("runtime-test.log","rb");
    assert(f);
    char buf[16384]={0};
    fread(buf,1,sizeof(buf)-1,f);
    fclose(f);

    assert(strstr(buf,"routine 99\n"));
    assert(strstr(buf,"before deadline\n"));
    assert(strstr(buf,"after deadline\n"));
    assert(strstr(buf,"warning\n"));
    assert(strstr(buf,"verbose\n"));

    return 0;
}
""")

    binary = tmp_path / "log_test"

    subprocess.run([
        cc, "-std=c11", "-O2", "-pthread",
        str(harness), "-o", str(binary)
    ], check=True, timeout=60)

    for args in ([], ["sync"]):
        subprocess.run(
            [binary, *args], cwd=tmp_path,
            check=True, timeout=10,
            capture_output=True
        )
