"""Check the guest memory span used by each staged Vulkan texture copy."""
import shutil
import subprocess

import pytest

from scripts import build_nvn_ps5 as build


@pytest.fixture(scope="module")
def span_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    check = subprocess.run([cc, "-E", "-x", "c", "-"], input="#include <vulkan/vulkan.h>",
                           text=True, capture_output=True)
    if check.returncode:
        pytest.skip("Vulkan headers required")
    work = tmp_path_factory.mktemp("copy_span")
    path = build.DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_replay.c"
    staged = build.stage_patched_nvn_file(path, work).read_text()
    start = staged.index("static int copy_layout(")
    end = staged.index("// M6 phase B: a GPU copy", start)
    mip = next(line for line in staged.splitlines() if line.startswith("static uint32_t mipd("))
    (work / "copies.inc").write_text(mip + "\n" + staged[start:end])
    nvn = path.parents[1]
    host = build.stage_patched_nvn_file(nvn / "hle_nvn.c", work).read_text()
    start = host.index("static int mirror_prepare(")
    end = host.index("int nvn_tex_mirror_t2t(", start)
    (work / "mirror.inc").write_text(host[start:end])
    source = work / "probe.c"
    source.write_text(r"""
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#define VKF_COPY 0
#define VKT_STORAGE 1
#include "nvn_texio.h"
#define PD(...) ((void)0)
#define RED_ONCE(...) ((void)0)
#define PASS_END() ((void)0)
#define vks_cb() VK_NULL_HANDLE
#define barrier_all(cb) ((void)0)
#define xfer_in(...) VK_IMAGE_LAYOUT_GENERAL
#define xfer_out(...) ((void)0)
#define copy_aspect(im) VK_IMAGE_ASPECT_COLOR_BIT
static unsigned prepared;
static void dm_guest_write_prepare(uint8_t *p, size_t n) { ++prepared; }
#include "mirror.inc"
typedef struct { unsigned bw,bh,bpb,conv; } vkf_info;
typedef struct { vkf_info *fi; unsigned levels,cls,content; VkImage img; } vkt_image;
static struct { int64_t copy_stride,copy_img_stride; } state, *S=&state;
static struct { int tex_copies; } g_st;
static vkf_info fmt;
static vkt_image image={.fi=&fmt,.levels=1};
static const tex_t *snap(const tex_t *t) { return t; }
static vkt_image *vkt_resolve(const tex_t *t) { return &image; }
static uint64_t available,requested,written;
static unsigned lookups,slices;
static int vkm_use(uint64_t a, uint64_t size, VkBuffer *b, VkDeviceSize *o) {
    ++lookups; requested=size; *b=VK_NULL_HANDLE; *o=0;
    return size && size<=available;
}
static void vkm_gpu_wrote(uint64_t addr, uint64_t size) { written=size; }
static void record(unsigned n, const VkBufferImageCopy *regions) {
    for (unsigned i=0; i<n; ++i) slices+=regions[i].imageExtent.depth;
}
#define vkCmdCopyImageToBuffer(cb,im,l,b,n,r) record(n,r)
#define vkCmdCopyBufferToImage(cb,b,im,l,n,r) record(n,r)
#include "copies.inc"

static void check_volume(int mode) {
    // A partial write to two slices of mip 1. A later storage refresh must
    // see both slices, without touching other texels or copying row padding.
    tex_t t={.d={.target=NVN_TEXTURE_TARGET_3D,.format=NVN_FORMAT_RGBA8,
                 .width=32,.height=16,.depth=8,.levels=2}};
    if (mode==3) t.d.flags=NVN_TEXTURE_FLAGS_LINEAR;
    if (mode==4) t.d.flags=NVN_TEXTURE_FLAGS_LINEAR_RENDER_TARGET;
    nvn_tex_layout(&t.d,&t.L);
    t.mem=calloc(1,t.L.size);
    if (!t.mem) exit(1);
    uint8_t src[160], actual[4][8][16][4], expected[4][8][16][4]={0};
    for (size_t i=0;i<sizeof src;++i) src[i]=(uint8_t)(i+1);
    fmt=(vkf_info){1,1,4,0};
    image.levels=2;
    image.cls=mode==1 ? 0 : VKT_STORAGE;
    available=sizeof src-(mode==2);
    S->copy_stride=24;
    S->copy_img_stride=96;
    p_copy_b2t c={.src=(uintptr_t)src,.tex=&t,.r={2,1,1,4,3,2},.has_view=1,
                  .view={.set_levels=1,.base_level=1,.set_layers=1,.min_layer=3}};
    if (mode==5) c.r.zoffset=3;
    if (mode==6) c.r.zoffset=-1;
    copy_b2t(&c);
    if (!mode) {
        for (int z=0;z<2;++z)
            for (int y=0;y<3;++y)
                memcpy(expected[z+1][y+1][2],src+z*96+y*24,16);
    }
    int mismatch=0;
    if (!t.d.flags) {
        NVNcopyRegion all={0,0,0,16,8,4};
        mismatch=nvn_texio_read(&t,1,0,&all,(uint8_t *)actual,0,0) ||
                 memcmp(expected,actual,sizeof expected)!=0;
    }
    free(t.mem);
    printf("%u %u %d\n",slices,prepared,mismatch);
}

int main(int argc, char **argv) {
    if (argc==2) { check_volume(atoi(argv[1])); return 0; }
    int readback=atoi(argv[1]);
    tex_t tex={.d={.target=atoi(argv[2]) ? NVN_TEXTURE_TARGET_3D : 0,.depth=INT32_MAX}};
    fmt=(vkf_info){atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),0};
    p_copy_b2t c={.tex=&tex,.r={0,0,0,atoi(argv[6]),atoi(argv[7]),atoi(argv[8])}};
    S->copy_stride=atoll(argv[9]); S->copy_img_stride=atoll(argv[10]);
    available=strtoull(argv[11],NULL,10);
    if (readback) copy_t2b(&c); else copy_b2t(&c);
    printf("%u %llu %llu %u\n",lookups,(unsigned long long)requested,
           (unsigned long long)written,slices);
}
""")
    exe = work / "span"
    subprocess.run([cc, "-std=c11", "-O2", "-I", nvn / "gfx", "-I", nvn / "s2tex",
                    source, nvn / "gfx/nvn_tex.c", nvn / "gfx/nvn_texio.c",
                    nvn / "s2tex/s2tex.c", "-o", exe], check=True, timeout=60)

    def run(*args):
        output = subprocess.check_output([exe, *map(str, args)], text=True, timeout=5)
        return tuple(map(int, output.split()))
    return run


@pytest.mark.parametrize("readback", [0, 1], ids=["upload", "readback"])
@pytest.mark.parametrize("volume,bw,bh,bpb,w,h,d,row,img,span", [
    (0, 1, 1, 4, 3, 2, 0, 32, 0, 44),         # final row without its padding
    (0, 1, 1, 4, 3, 2, 1, 0, 0, 24),          # tightly packed
    (0, 1, 1, 4, 3, 2, 65, 32, 128, 8236),    # crosses the 64-region batch
    (1, 1, 1, 2, 3, 2, 3, 8, 24, 62),         # 3D image
    (0, 4, 4, 8, 1, 1, 1, 32, 64, 8),         # compressed mip smaller than one block
    (1, 4, 4, 16, 9, 5, 3, 64, 192, 496),     # partial compressed blocks on both axes
])
def test_transfer_ends_at_last_block(span_probe, readback, volume, bw, bh, bpb, w, h, d, row, img, span):
    args = (readback, volume, bw, bh, bpb, w, h, d, row, img)
    assert span_probe(*args, span) == (1, span, span if readback else 0, max(1, d))
    assert span_probe(*args, span - 1) == (1, span, 0, 0)


@pytest.mark.parametrize("w,h,d,row,img", [
    (0, 1, 1, 0, 0), (1, -1, 1, 0, 0), (1, 1, -1, 0, 0),
    (3, 2, 1, -4, 0), (3, 2, 1, 16, -32), (3, 2, 1, 8, 0),
    (3, 2, 1, 13, 0), (3, 2, 2, 16, 16), (3, 2, 2, 16, 33),
    (1, 1, 1, 2**31, 0), (1, 1, 1, 4, 2**34), (1, 1, 9, 2**30, 2**61),
])
def test_invalid_pitch_never_reaches_pool_lookup(span_probe, w, h, d, row, img):
    for readback in (0, 1):
        assert span_probe(readback, 1, 1, 1, 4, w, h, d, row, img, 4096) == (0, 0, 0, 0)


@pytest.mark.parametrize("mode,slices,prepared", [
    pytest.param(0, 2, 1, id="storage"),
    pytest.param(1, 2, 0, id="gpu-only"),
    pytest.param(2, 0, 0, id="short-source"),
    pytest.param(3, 2, 0, id="linear"),
    pytest.param(4, 2, 0, id="linear-render-target"),
    pytest.param(5, 0, 0, id="overruns-mip-depth"),
    pytest.param(6, 0, 0, id="negative-slice"),
])
def test_volume_storage_after_upload(span_probe, mode, slices, prepared):
    assert span_probe(mode) == (slices, prepared, 0)
