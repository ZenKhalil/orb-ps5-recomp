"""Run the staged buffer-as-image cache against a recording Vulkan backend."""
import shutil
import subprocess

import pytest

from scripts import build_nvn_ps5 as build


@pytest.fixture(scope="module")
def snapshot_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    probe = subprocess.run([cc, "-E", "-x", "c", "-"], input="#include <vulkan/vulkan.h>",
                           text=True, capture_output=True)
    if probe.returncode:
        pytest.skip("Vulkan headers required")
    work = tmp_path_factory.mktemp("btex")
    path = build.DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_replay.c"
    staged = build.stage_patched_nvn_file(path, work).read_text()
    start = staged.index("static const vkf_info *tbuf_fi(const vkt_reg *r, int ct);")
    end = staged.index("static VkImageView tex_view(", start)
    (work / "snapshot.inc").write_text(staged[start:end])
    start = staged.index("typedef struct { uint64_t key; uint32_t sub; LONG gen; VkImageView view;")
    (work / "memo.inc").write_text(staged[start:staged.index("static VkSampler samp_get_m_info", start)])
    start = staged.index("static uint64_t g_bver[6];")
    last_set = staged[start:staged.index("} g_lset[6];", start) + len("} g_lset[6];")]
    for name in ("static int set_reusable(", "static VkDescriptorSet write_set("):
        start = staged.index(name)
        last_set += "\n" + staged[start:staged.index("\n}", start) + 2]
    (work / "last_set.inc").write_text(last_set)
    # Snapshot views and allocation failures have no backing vkt_image. Neither
    # may survive into the next recording through a texture-ID cache.
    assert "if (tid > 0 && (!im || !o->imageView)) in_dc = 0;" in staged
    assert "btex_shutdown();" in staged[staged.index("void vkr_shutdown("):]
    source = work / "probe.c"
    source.write_text(r"""
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define VKF_COPY 0
#define IsBadReadPtr(p,n) 0
#define CHECK(x) do { if (!(x)) exit(__LINE__); } while (0)

typedef struct { VkDeviceMemory mem; VkDeviceSize off; } vk_alloc;
typedef struct { struct { uint8_t *mem; struct { unsigned width; } d; } t; } vkt_reg;
typedef struct { VkImageViewType vtype; int ct, ms, depth, rw, kind, samp_kind, count; } vks_bind;
typedef struct { VkFormat vk; int conv, bpb; VkComponentMapping swz; } vkf_info;
static vkf_info fi = {VK_FORMAT_R8G8B8A8_UNORM, 0, 4};
static struct { VkDevice dev; struct { int checkpoints; } has; } g_vk;
static int fault, images, views, allocations, barriers, copies, retired;
static uintptr_t next_handle;
static uint32_t pixel, staged_pixel;
static struct { void (*fn)(void*); void *arg; } pending[1024];
static const vkf_info *tbuf_fi(const vkt_reg *r, int ct) { return &fi; }
static VkFormatFeatureFlags fmt_features(VkFormat f, int buf) { return VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT; }
static VkCommandBuffer vks_upload_cb(void) { return fault==1 ? VK_NULL_HANDLE : (VkCommandBuffer)1; }
static VkResult vkCreateImage(VkDevice dev, const VkImageCreateInfo *ci, void *p, VkImage *out) {
    if (fault==2) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out=(VkImage)++next_handle; ++images; return VK_SUCCESS;
}
static void vkGetImageMemoryRequirements(VkDevice dev, VkImage img, VkMemoryRequirements *mr) {}
static int vk_alloc_mem(VkMemoryRequirements *mr, int a, int b, vk_alloc *out) {
    if (fault==3) return -1;
    ++allocations; out->mem=(VkDeviceMemory)1; return 0;
}
static VkResult vkBindImageMemory(VkDevice dev, VkImage im, VkDeviceMemory mem, VkDeviceSize off) {
    return fault==4 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
static VkResult vkCreateImageView(VkDevice dev, const VkImageViewCreateInfo *ci, void *p, VkImageView *out) {
    if (fault==5) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    *out=(VkImageView)++next_handle; ++views; return VK_SUCCESS;
}
static void *arena(VkDeviceSize n, VkDeviceSize alignment, VkBuffer *buf, VkDeviceSize *off) {
    if (fault==6) return NULL;
    if (fault==7) pixel++; /* Guest writes while the upload is being prepared. */
    CHECK(n==4 && alignment%4==0);
    *buf=(VkBuffer)2; *off=64; return &staged_pixel;
}
static void vk_image_barrier(VkCommandBuffer cb, VkImage im, int aspect, VkImageLayout old,
                             VkImageLayout next, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    CHECK(cb==(VkCommandBuffer)1);
    if (barriers++%2) CHECK(old==VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && next==VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    else CHECK(old==VK_IMAGE_LAYOUT_UNDEFINED && next==VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
}
static void vkCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer buf, VkImage im, VkImageLayout l,
                                   unsigned count, const VkBufferImageCopy *region) {
    CHECK(cb==(VkCommandBuffer)1 && buf==(VkBuffer)2 && count==1 && region->bufferOffset==64);
    CHECK(staged_pixel==pixel && region->imageExtent.width==1 && barriers==copies*2+1);
    ++copies;
}
static void vkDestroyImageView(VkDevice dev, VkImageView v, void *p) { --views; }
static void vkDestroyImage(VkDevice dev, VkImage im, void *p) { --images; }
static void vk_free_mem(vk_alloc *mem) { --allocations; }
static void vk_retire(void (*fn)(void*), void *arg) {
    pending[retired].fn=fn; pending[retired++].arg=arg;
}

#include "snapshot.inc"

static VkImageView get(unsigned value) {
    pixel=value;
    vkt_reg reg={.t={.mem=(uint8_t*)&pixel,.d={.width=1}}};
    vks_bind b={.vtype=VK_IMAGE_VIEW_TYPE_2D};
    VkImageLayout layout=VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageView v=btex_view(&reg,&b,&layout);
    if (v) CHECK(layout==VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return v;
}

/* Exercise the real last-set and memo fast paths with the same shader,
   texture IDs and recording slot. Stand in for Vulkan descriptor writes. */
typedef int LONG;
typedef struct { int dummy; } vkt_image;
typedef struct { int nb, ds_reuse, push, drv_read[2]; vks_bind b[2]; } vks_shader;
typedef struct { unsigned ndyn, eligible; } sh_meta_t;
enum { VKB_TEX, VKB_IMG, VKB_SBUF_UBO, VKB_TEX_UBO, VKB_SAMP_UBO, VKB_UNKNOWN };
static LONG g_vkt_reg_gen=1;
static int use_memo, use_dc, normal, writes;
static int vkc_int(const char *name, int def) { return !strcmp(name, "tex_memo") ? use_memo : def; }
static VkImageView tex_view(int tid, const vks_bind *b, VkImageLayout *layout, vkt_image **im) {
    static vkt_image regular;
    *im = tid==2 ? &regular : NULL;
    if (*im) return (VkImageView)99;
    return get(pixel);
}
#include "memo.inc"

#define PH0()
#define PH1(x)
static int g_ss_on, g_draw_binst, g_dl_on, g_pd, g_td_on;
static void *S;
static void set_stats(const vks_shader *sh, int st) {}
static int dc_on(void) { return use_dc; }
static int ubstat_on(void) { return 0; }
static uint64_t vks_take_seq(void) { return 1; }
static uint32_t vkm_pool_gen(void) { return 1; }
static const sh_meta_t *sh_meta_get(const vks_shader *sh) {
    static sh_meta_t meta={.eligible=1};
    return &meta;
}
static VkDescriptorSet descriptors(const vks_shader *sh) {
    ++writes;
    for (int i=0; i<2; ++i) {
        vkt_image *im=NULL;
        VkImageLayout layout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        tex_view_m(normal || i ? 2 : 1, &sh->b[i], &layout, &im);
    }
    return (VkDescriptorSet)(uintptr_t)writes;
}
static VkDescriptorSet write_set_(const vks_shader *sh, const sh_meta_t *m, int st, int *sw, uint32_t *dyn) {
    CHECK(!use_dc);
    return descriptors(sh);
}
static VkDescriptorSet write_set_dc(const vks_shader *sh, const sh_meta_t *m, int st, uint32_t *dyn) {
    CHECK(use_dc);
    return descriptors(sh);
}
#include "last_set.inc"

static void check_draws(int mode) {
    vks_shader sh={.nb=2, .b={{.count=1, .kind=VKB_TEX}, {.count=1, .kind=VKB_TEX}}};
    uint32_t dyn[16], n;
    int sw=0;
    normal = mode==2;
    if (mode==1) fault=6;  /* staging fails only on the first draw */
    pixel=1;
    VkDescriptorSet a=write_set(&sh,0,&sw,dyn,&n);
    CHECK(a && copies==(mode==0));
    fault=0;
    pixel=2;
    VkDescriptorSet b=write_set(&sh,0,&sw,dyn,&n);
    if (normal) CHECK(a==b && writes==1 && copies==0);
    else CHECK(a!=b && writes==2 && staged_pixel==2 && copies==(mode==0 ? 2 : 1));
    btex_shutdown();
    CHECK(!images && !views && !allocations);
}

int main(int argc, char **argv) {
    int mode=atoi(argv[1]);
    if (argc==4) {
        use_memo=atoi(argv[2]); use_dc=atoi(argv[3]);
        check_draws(mode);
        return 0;
    }
    VkImageView first=get(0);
    CHECK(first && get(0)==first && copies==1);
    if (mode==0) {
        for (unsigned i=1; i<768; ++i) {
            CHECK(get(i) && get(0)==first);
        }
        CHECK(copies==768 && retired==512);
        CHECK(images==768 && views==768 && allocations==768);
        /* Complete the submissions after the cache wraps twice. */
        for (int i=0; i<retired; ++i) pending[i].fn(pending[i].arg);
        CHECK(images==256 && views==256 && allocations==256);
        CHECK(get(0)==first && get(767) && copies==768);
    } else if (mode==8) {
        /* RGBX and RGBA share a VkFormat but need distinct alpha mapping. */
        fi.swz.a=VK_COMPONENT_SWIZZLE_ONE;
        VkImageView other=get(0);
        CHECK(other && other!=first && copies==2);
        fi.swz.a=VK_COMPONENT_SWIZZLE_IDENTITY;
        CHECK(get(0)==first && copies==2);
    } else if (mode==7) {
        fault=mode;
        VkImageView v=get(1);
        fault=0;
        CHECK(v && staged_pixel==2 && get(2)==v && get(1)!=v && copies==3);
    } else {
        fault=mode;
        CHECK(!get(1) && get(0)==first && copies==1);
        CHECK(images==1 && views==1 && allocations==1 && !retired);
        fault=0;
        CHECK(get(1) && copies==2);
    }
    CHECK(barriers==copies*2);
    btex_shutdown();
    CHECK(!images && !views && !allocations);
    return 0;
}
""")
    exe = work / "snapshot"
    subprocess.run([cc, "-std=c11", "-O2", source, "-o", exe], check=True, timeout=60)
    return exe


@pytest.mark.parametrize("mode", range(9), ids=[
    "churn", "no-recording", "image", "allocation", "bind", "view", "staging", "guest-write", "swizzle",
])
def test_buffer_texture_snapshots(snapshot_probe, mode):
    subprocess.run([snapshot_probe, str(mode)], check=True, timeout=10)


@pytest.mark.parametrize("memo", [0, 1])
@pytest.mark.parametrize("persistent", [0, 1])
@pytest.mark.parametrize("mode", [0, 1, 2], ids=["changed-bytes", "retry", "regular-image"])
def test_last_set_reuse_within_submission(snapshot_probe, memo, persistent, mode):
    subprocess.run([snapshot_probe, str(mode), str(memo), str(persistent)], check=True, timeout=10)
