import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


@pytest.fixture(scope="module")
def hud_test_program(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required for the HUD upload test")
    build = tmp_path_factory.mktemp("hud-upload")
    src = DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_present.c"
    present = stage_patched_nvn_file(src, build).read_text()

    start = present.index("    int hud_on_ = orbitals_hud_is_visible()")
    copy = present.index("vkCmdCopyBufferToImage(f->cb, g_p.hud_stage", start)
    end = present.index("\n    }", copy) + len("\n    }")
    (build / "upload.inc").write_text(present[start:end])

    # Compile each real slot selection through its first swapchain acquire. A
    # failed wait must leave the function before that call can touch the slot.
    for frame, name in [("f", "primary"), ("f2_", "framegen")]:
        start = present.index(f"    frame_t *{frame} = &g_p.fr[g_p.fi]")
        acquire = present.index("vkAcquireNextImageKHR(", start)
        (build / f"{name}.inc").write_text(present[start:present.index("\n", acquire)])

    start = present.index("static VkResult prepare_present_frame(")
    end = present.index("\n}", start) + len("\n}")
    (build / "prepare.inc").write_text(present[start:end])
    harness = build / "test.c"
    harness.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CHECK(e) do { if (!(e)) { fprintf(stderr, "line %d: %s\n", __LINE__, #e); exit(1); } } while (0)
#define NFR 4
#define VK_TRUE 1
#define VK_NULL_HANDLE 0
#define VK_IMAGE_ASPECT_COLOR_BIT 1
#define ORBITALS_HUD_W 1
#define ORBITALS_HUD_H 1
#define VKLOG(...) ((void)0)
#define vk_mem_barrier(...) ((void)0)
#define vk_image_barrier(...) ((void)0)
#define vkCmdCopyBufferToImage(...) (++copies)

typedef int VkResult;
enum { VK_SUCCESS, VK_NOT_READY, VK_TIMEOUT, VK_ERROR_DEVICE_LOST = -4,
       VK_ERROR_OUT_OF_HOST_MEMORY = -1, VK_ERROR_OUT_OF_DEVICE_MEMORY = -2 };
typedef struct { int fence, acq, cb, used; } frame_t;
typedef struct { size_t offset; int row, height, layers[4], pos[3], extent[3]; } VkBufferImageCopy;
static struct { int dev; } g_vk;
static struct {
    frame_t fr[NFR], *hud_upload_frame;
    int fi, sc;
    struct { void *map; } hud_stage_mem;
} g_p;
static int waits, resets, acquires, copies, signaled[NFR], visible = 1, pixel = 1;
static int in_flight[NFR], history_resets;
static void orbitals_fg_reset(void) { ++history_resets; }
static VkResult status_error, reported_error;
static VkResult wait_result = VK_SUCCESS, reset_result = VK_SUCCESS;
static uint8_t mapped[4];

static VkResult vkWaitForFences(int dev, int count, const int *fence, int all, uint64_t timeout) {
    CHECK(count == 1 && all == VK_TRUE && timeout == UINT64_MAX);
    ++waits;
    if (wait_result == VK_SUCCESS) {
        CHECK(in_flight[*fence] || signaled[*fence]);
        signaled[*fence] = 1;
        in_flight[*fence] = 0;
    }
    return wait_result;
}
static VkResult vkResetFences(int dev, int count, const int *fence) {
    CHECK(count == 1 && !in_flight[*fence]);
    ++resets;
    if (reset_result == VK_SUCCESS) signaled[*fence] = 0;
    return reset_result;
}
static VkResult vkGetFenceStatus(int dev, int fence) {
    if (status_error) return status_error;
    return signaled[fence] ? VK_SUCCESS : VK_NOT_READY;
}
#define vkAcquireNextImageKHR(...) (++acquires, VK_SUCCESS)
static void vk_lost(const char *where, VkResult result) { reported_error = result; }
static uint64_t now_ns(void) { return 0; }
static int orbitals_hud_is_visible(void) { return visible; }
static int ensure_hud_resources(void) { return 1; }
static int orbitals_hud_render_rgba(uint8_t *dst, uint64_t now) { dst[3] = pixel; return 1; }

#include "prepare.inc"
static void record(frame_t *f) {
#include "upload.inc"
}
static int primary(void) {
#include "primary.inc"
    return 0;
}
static void framegen(void) {
#include "framegen.inc"
}

static void reuse(int secondary, int expected_primary_result) {
    if (secondary) framegen();
    else CHECK(primary() == expected_primary_result);
}

static void test_pixels(int device_lost) {
    frame_t *first = &g_p.fr[0], *second = &g_p.fr[1];
    record(first);
    in_flight[first->fence] = first->used = 1;
    CHECK(copies == 1 && mapped[3] == 1);
    ++pixel;
    record(second);
    CHECK(copies == 1 && mapped[3] == 1 && g_p.hud_upload_frame == first);
    if (device_lost) {
        status_error = VK_ERROR_DEVICE_LOST;
        record(second);
        CHECK(copies == 1 && mapped[3] == 1 && g_p.hud_upload_frame == first);
        return;
    }
    in_flight[first->fence] = 0;
    signaled[first->fence] = 1;
    record(second);
    CHECK(copies == 2 && mapped[3] == 2 && g_p.hud_upload_frame == second);
    ++pixel;
    record(first); /* The previous copy was never submitted. */
    CHECK(copies == 3 && mapped[3] == 3 && g_p.hud_upload_frame == first);
    visible = 0;
    record(second);
    CHECK(copies == 3);
}

static void test_reuse(int secondary, int fail_reset, VkResult error) {
    frame_t *owner = &g_p.fr[NFR - 1], *other = &g_p.fr[0];
    record(owner);
    in_flight[owner->fence] = owner->used = 1;
    ++pixel;
    if (fail_reset) reset_result = error;
    else wait_result = error;
    for (int attempt = 1; attempt <= 2; ++attempt) {
        g_p.fi = NFR - 1;
        reuse(secondary, -1);
        CHECK(history_resets == (secondary ? attempt : 0));
        CHECK(waits == (fail_reset ? 1 : attempt));
        CHECK(resets == (fail_reset ? attempt : 0) && acquires == 0);
        if (fail_reset) {
            CHECK(!owner->used && !g_p.hud_upload_frame); /* The wait proved completion. */
        } else {
            CHECK(owner->used && g_p.hud_upload_frame == owner);
            record(other);
            CHECK(mapped[3] == 1 && copies == 1 && g_p.hud_upload_frame == owner);
        }
        if (error == VK_ERROR_DEVICE_LOST) {
            CHECK(reported_error == error);
            return;
        }
    }
    wait_result = reset_result = VK_SUCCESS;
    g_p.fi = NFR - 1;
    reuse(secondary, 0);
    CHECK(waits == (fail_reset ? 1 : 3) && resets == (fail_reset ? 3 : 1) && acquires == 1);
    CHECK(!g_p.hud_upload_frame);
    record(other);
    CHECK(mapped[3] == 2 && copies == 2 && g_p.hud_upload_frame == other);
}

static void test_other_slot(int secondary) {
    frame_t *owner = &g_p.fr[0];
    record(owner);
    in_flight[owner->fence] = owner->used = 1;
    g_p.fi = 1;
    reuse(secondary, 0); /* A fresh slot needs no fence wait. */
    CHECK(waits == 0 && resets == 1 && acquires == 1);
    g_p.fi = 2;
    in_flight[2] = g_p.fr[2].used = 1;
    wait_result = VK_TIMEOUT;
    reuse(secondary, -1);
    CHECK(waits == 1 && resets == 1 && acquires == 1);
    CHECK(g_p.fr[2].used && owner->used && g_p.hud_upload_frame == owner);
    wait_result = VK_SUCCESS;
    g_p.fi = 2;
    reuse(secondary, 0);
    CHECK(waits == 2 && resets == 2 && acquires == 2);
    CHECK(g_p.hud_upload_frame == owner);
    ++pixel;
    record(&g_p.fr[3]);
    CHECK(copies == 1 && mapped[3] == 1);
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    for (int i = 0; i < NFR; ++i) g_p.fr[i].fence = i;
    g_p.hud_stage_mem.map = mapped;
    int secondary = !strcmp(argv[1], "framegen");
    if (!strcmp(argv[2], "pixels")) test_pixels(0);
    else if (!strcmp(argv[2], "poll-lost")) test_pixels(1);
    else if (!strcmp(argv[2], "other")) test_other_slot(secondary);
    else if (!strcmp(argv[2], "reset")) test_reuse(secondary, 1, VK_ERROR_OUT_OF_DEVICE_MEMORY);
    else if (!strcmp(argv[2], "lost")) test_reuse(secondary, 0, VK_ERROR_DEVICE_LOST);
    else if (!strcmp(argv[2], "timeout")) test_reuse(secondary, 0, VK_TIMEOUT);
    else test_reuse(secondary, 0, VK_ERROR_OUT_OF_HOST_MEMORY);
}
""")
    program = build / "test"
    subprocess.run([cc, "-std=c11", harness, "-o", program], check=True)
    return program


@pytest.mark.parametrize("case", ["pixels", "poll-lost"])
def test_pending_hud_copy_keeps_its_pixels(hud_test_program, case):
    subprocess.run([hud_test_program, "primary", case], check=True)


@pytest.mark.parametrize("present", ["primary", "framegen"])
@pytest.mark.parametrize("case", ["wait", "reset", "timeout", "lost", "other"])
def test_hud_upload_frame_reuse(hud_test_program, present, case):
    subprocess.run([hud_test_program, present, case], check=True)
