# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate layered buffer/image transfer command generation."""

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import build_nvn_ps5 as build

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("direction", ["b2t", "t2b"])
def test_layered_buffer_transfer(tmp_path, direction):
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

    upstream = (
        ROOT / "third_party/upstream/runtime/nvn/vk/vk_replay.c"
    )

    staged = build.stage_patched_nvn_file(
        upstream, tmp_path
    ).read_text()

    start = staged.index(f"static void copy_{direction}(")
    start = staged.index("VkBufferImageCopy rg[64];", start)
    end = staged.index("xfer_out(cb, im, l);", start)

    transfer = staged[start:end]

    assert "base += n;" in transfer
    assert "n < 64; z++" not in transfer

    runner_source = tmp_path / "transfer.c"

    runner_source.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

typedef struct {
    int xoffset,yoffset,zoffset,width,height,depth;
} region_t;

typedef struct {
    region_t r;
} request_t;

typedef struct {
    VkImage img;
} image_t;

static unsigned seen, calls;
static unsigned expected_level, expected_layer;
static unsigned expected_count;
static unsigned expected_depth;
static int expected_3d;

static VkDeviceSize expected_offset;
static VkDeviceSize expected_stride;

static VkImageAspectFlags copy_aspect(image_t *im) {
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

static void record_regions(
    uint32_t count,
    const VkBufferImageCopy *regions
) {
    assert(count > 0 && count <= 64);
    ++calls;

    for(unsigned i=0; i<count; ++i) {
        const VkBufferImageCopy *r=&regions[i];

        assert(seen < expected_count);
        assert(r->bufferOffset==
               expected_offset+seen*expected_stride);

        assert(r->bufferRowLength==80);
        assert(r->bufferImageHeight==96);

        assert(r->imageSubresource.mipLevel==
               expected_level);
        assert(r->imageSubresource.layerCount==1);

        assert(r->imageSubresource.baseArrayLayer==
               (expected_3d?0:expected_layer+seen));

        assert(r->imageOffset.x==4);
        assert(r->imageOffset.y==8);
        assert(r->imageOffset.z==(expected_3d?3:0));

        assert(r->imageExtent.width==32);
        assert(r->imageExtent.height==48);
        assert(r->imageExtent.depth==expected_depth);

        ++seen;
    }
}

#define vkCmdCopyBufferToImage(cb,b,im,l,n,rg) \
    record_regions(n,rg)

#define vkCmdCopyImageToBuffer(cb,im,l,b,n,rg) \
    record_regions(n,rg)

static void check(int nz,int is3d) {
    image_t image={0};
    image_t *im=&image;

    request_t req={{4,8,3,32,48,nz}};
    request_t *c=&req;

    unsigned level=2,layer0=7;
    uint32_t rt=80,ir=96;

    VkDeviceSize o=4096;
    size_t img=80*96*4;

    VkBuffer b=VK_NULL_HANDLE;
    VkCommandBuffer cb=VK_NULL_HANDLE;
    VkImageLayout l=VK_IMAGE_LAYOUT_GENERAL;

    expected_level=level;
    expected_layer=layer0+3;
    expected_offset=o;
    expected_stride=img;
    expected_3d=is3d;
    expected_count=is3d?1:nz;
    expected_depth=is3d?nz:1;

    calls=seen=0;

""" + transfer + r"""

    assert(seen==expected_count);
    assert(calls==(expected_count+63)/64);
}

int main(void) {
    const int counts[]={
        1,2,63,64,65,127,128,129,257,512
    };

    for(unsigned i=0;i<sizeof counts/sizeof counts[0];++i) {
        check(counts[i],0);
        check(counts[i],1);
    }

    return 0;
}
""", encoding="utf-8")

    runner = tmp_path / "transfer"

    subprocess.run([
        cc, "-std=c11", "-O2",
        str(runner_source), "-o", str(runner),
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=10)
