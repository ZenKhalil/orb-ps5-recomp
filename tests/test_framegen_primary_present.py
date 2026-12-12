"""Replay primary swapchain failures through the staged presenter and cadence gate."""

import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


@pytest.fixture(scope="module")
def primary_present(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required for the presenter fixture")
    work = tmp_path_factory.mktemp("primary-present")
    src = DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_present.c"
    present = stage_patched_nvn_file(src, work).read_text()

    def section(first, last):
        start = present.index(first)
        return present[start:present.index(last, start)]

    # Keep acquisition, history selection, submission, error checks and retries.
    # Omit GPU command recording, capture and logging.
    (work / "present.inc").write_text(
        section("static int present_one(", "    present_image *img =")
        + section("    VkDescriptorSet fg_mid_ds_", "    vk_image_barrier(f->cb, img->image")
        + section("    r = vkQueueSubmit2(g_vk.q, 1, &si, f->fence);", "    if (!g_splash.on")
        + section("    g_p.fg_pend_ds = (fg_res_", "static void present_fg_second(")
    )
    assert present.count("present_primary(&sp)") == 1
    assert present.count("present_primary(&it)") == 1
    source = work / "primary.c"
    source.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
enum { NFR=4, VK_NULL_HANDLE=0, VK_SUCCESS=0, VK_NOT_READY=1, VK_TIMEOUT=2,
       VK_SUBOPTIMAL_KHR=3, VK_ERROR_OUT_OF_DATE_KHR=-1, VK_ERROR_DEVICE_LOST=-4 };
typedef int VkResult, VkDescriptorSet;
typedef struct { int used; } frame_t;
typedef struct { uint64_t serial, t_enq; double period; int backlogged; } pq_item;
static struct {
    int stale, resize_seen, sc, fi, fg_pend_ds, fg_pend_hud;
    uint64_t acq_ns, fg_last_p1_ns, fg_last_enqueue_ns, fg_credit_ns;
    frame_t fr[NFR];
} g_p;
static int acquire[2], present[2], calls, rebuilds, lost, history, submit;
static uint64_t now=1000000000ull;
static VkResult next_image(uint64_t timeout) {
    assert(calls<2);
    if (acquire[calls]==VK_TIMEOUT) now+=timeout;
    return acquire[calls++];
}
/* A same-size rebuild retains all the FrameGen images. */
static int make_swapchain(void){ rebuilds++; g_p.stale=0; return 0; }
static void orbitals_fg_reset(void){ history=0; }
#define now_ns() now
#define vkw_resize_serial() 0
#define vkf_poll() ((void)0)
#define prepare_present_frame(f) VK_SUCCESS
#define vkAcquireNextImageKHR(d,s,t,a,f,i) next_image(t)
#define vkQueueSubmit2(...) submit
#define vkQueuePresentKHR(...) present[calls-1]
#define ReleaseSRWLockExclusive(...) ((void)0)
#define vkWaitForFences(...) VK_SUCCESS
#define VKRED(...) ((void)0)
#define vk_lost(...) (++lost)
#define vkw_display_hz() 60
#define orbitals_hud_framegen_enabled() 1
#define orbitals_fg_ensure(...) 1
#define orbitals_fg_record(...) (fg_curr_ds_=1,history ? 2 : (history=1))
enum { have=1, cap=0, hud_on_=0 };
#include "present.inc"

int main(int argc, char **argv) {
    pq_item item={1,now,1./30};
    g_p.sc=1;
    assert(!present_primary(&item) && history && !g_p.fg_pend_ds);
    item.serial++;
    item.t_enq=now+=33333333;
    calls=0;
    acquire[0]=atoi(argv[1]); present[0]=atoi(argv[2]);
    acquire[1]=atoi(argv[3]); present[1]=atoi(argv[4]); submit=atoi(argv[5]);
    int r=present_primary(&item);
    if (r) assert(!history && !g_p.fg_last_enqueue_ns && !g_p.fg_credit_ns);
    printf("%d %d %d %d %d %llu ",r,calls,rebuilds,lost,g_p.fg_pend_ds,
           (unsigned long long)g_p.acq_ns);
    g_p.fg_pend_ds=0;
    calls=acquire[0]=present[0]=submit=0;
    item.serial++;
    item.t_enq=now+=33333333;
    assert(!present_primary(&item));
    printf("%d\n",g_p.fg_pend_ds);
}
""")
    binary = work / "primary"
    subprocess.run([cc, "-std=c11", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("acq,show,retry_acq,retry_show,submit,expected", [
    # Result, acquires, rebuilds, lost, deferred real image, wait ns, next deferred image.
    (0, 0, 0, 0, 0, (0, 1, 0, 0, 1, 0, 1)),
    (1, 0, 0, 0, 0, (1, 1, 0, 0, 0, 0, 0)),
    (2, 0, 0, 0, 0, (1, 1, 0, 0, 0, 250000000, 0)),
    (-1, 0, 0, 0, 0, (0, 2, 1, 0, 0, 0, 1)),
    (0, -1, 0, 0, 0, (0, 2, 1, 0, 0, 0, 1)),
    (0, -1, 0, -1, 0, (1, 2, 1, 0, 0, 0, 0)),
    (0, -1, 2, 0, 0, (1, 2, 1, 0, 0, 250000000, 0)),
    (0, -4, 0, 0, 0, (-1, 1, 0, 1, 0, 0, 0)),
    (0, 0, 0, 0, -4, (-1, 1, 0, 1, 0, 0, 0)),
    (3, 0, 0, 0, 0, (0, 1, 0, 0, 0, 0, 0)),
])
def test_primary_recovery(primary_present, acq, show, retry_acq, retry_show, submit, expected):
    args = map(str, (acq, show, retry_acq, retry_show, submit))
    result = subprocess.check_output([primary_present, *args], text=True)
    assert tuple(map(int, result.split())) == expected
