"""Drive the real second-present control flow with Vulkan handles and scripted results."""

from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


@pytest.fixture(scope="module")
def second_present(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required for the FrameGen fixture")
    work = tmp_path_factory.mktemp("second-present")
    src = DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_present.c"
    present = stage_patched_nvn_file(src, work).read_text()
    start = present.index("static void present_fg_second(void)")
    stop = present.index("static unsigned __stdcall present_main", start)
    body = present[start:stop]
    # Omit only command recording. The acquire, queue submission, presentation
    # and all failure handling are taken straight from the packaged runtime.
    a = body.index("        present_image *img2_")
    b = body.index("        AcquireSRWLockExclusive(", a)
    (work / "second.inc").write_text(body[:a] + body[b:])
    # Only the success path should count a primary present. Replay the real HUD
    # measurement and frame timing code with a scripted monotonic clock.
    primary = present.index("        int measured = g_p.hud_prev_ns")
    assert present.index("if (r) { if (!atomic_fetch_add(&g_p.dropped") < primary
    stop = present.index("        finish_item(n, &it, 0);", primary)
    (work / "primary.inc").write_text(present[primary:stop])
    hud = (Path(__file__).resolve().parents[1] / "ps5/orbitals_hud_ps5.c").read_text()
    note = hud[hud.index("void orbitals_hud_note_present("):hud.index("void orbitals_hud_note_gpu_ms(")]
    label = hud[hud.index("static float format_present_fps("):hud.index("/* ---- Mode 3:")]
    (work / "telemetry.inc").write_text(note + label)
    source = work / "second.c"
    source.write_text(r"""
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#define NFR 4
#define VK_NULL_HANDLE 0
#define VKRED(...) ((void)0)
typedef int VkDescriptorSet, VkResult;
enum {VK_SUCCESS, VK_NOT_READY, VK_TIMEOUT, VK_SUBOPTIMAL_KHR,
      VK_ERROR_OUT_OF_DATE_KHR=-1, VK_ERROR_DEVICE_LOST=-4};
typedef struct { int acq, fence, used; } frame_t;
static struct {
    int fg_pend_ds,fg_pend_hud,stale,sc,fi,hud_extra;
    uint64_t hud_prev_ns;
    struct {unsigned width,height;} ext;
    frame_t fr[NFR];
} g_p;
static int acquire, submit, present, locked, submissions, shows, reset, lost;
static uint64_t timeout;
#define vkAcquireNextImageKHR(d,s,t,a,f,i) (timeout=(t),acquire)
#define AcquireSRWLockExclusive(lk) (++locked)
#define ReleaseSRWLockExclusive(lk) (--locked)
#define vkQueueSubmit2(...) (++submissions,submit)
#define vkQueuePresentKHR(...) (++shows,present)
static void vk_lost(const char *where, VkResult r){ if(r==VK_ERROR_DEVICE_LOST) lost++; }
static void orbitals_fg_reset(void){ reset++; }
static int prepare;
static VkResult prepare_present_frame(frame_t *f){ return prepare; }
#include "second.inc"
static _Atomic float g_present_fps, g_frame_ms_ema;
static _Atomic uint32_t g_win_w, g_win_h, g_ft_head;
enum { FT_HIST_N=60 };
static float g_ft_hist[FT_HIST_N];
#include "telemetry.inc"
static void primary(uint64_t now){
#include "primary.inc"
}
int main(int argc,char **argv){
    if(argc==6){
        int fps=atoi(argv[1]), n=atoi(argv[2]), every=atoi(argv[3]);
        present=atoi(argv[4]); acquire=atoi(argv[5]);
        g_p.sc=1;
        for(int i=0;i<=n;i++){
            primary(1000000000ull+i*1000000000ull/fps);
            g_p.stale=0;
            g_p.fg_pend_ds=every && !(i%every);
            present_fg_second();
        }
        char label[24];
        format_present_fps(label,sizeof label);
        puts(label);
        return 0;
    }
    acquire=atoi(argv[1]); submit=atoi(argv[2]); present=atoi(argv[3]);
    g_p.fg_pend_ds=g_p.fg_pend_hud=g_p.sc=1;
    if(argc==5){
        int precondition=atoi(argv[4]);
        prepare=precondition==1 ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
        g_p.stale=precondition==2;
        g_p.sc=precondition!=3;
    }
    present_fg_second();
    if(locked || g_p.fg_pend_ds || g_p.fg_pend_hud) return 1;
    if(g_p.hud_extra != (shows && (present==VK_SUCCESS || present==VK_SUBOPTIMAL_KHR))) return 2;
    present_fg_second(); /* the same pending frame must never play twice */
    printf("%d %d %d %d %d %d %llu\n",submissions,shows,g_p.fr[0].used,
           g_p.stale,reset,lost,(unsigned long long)timeout);
}
""")
    runner = work / "second"
    subprocess.run([cc, "-std=c11", source, "-o", runner], check=True)
    return runner


@pytest.mark.parametrize("acquire,submit,present,stale,reset,lost", [
    (0, 0, 0, 0, 0, 0),
    (1, 0, 0, 0, 1, 0), (2, 0, 0, 0, 1, 0),
    (-1, 0, 0, 1, 1, 0), (-4, 0, 0, 1, 1, 1),
    (0, 0, -1, 1, 1, 0), (0, 0, -4, 1, 1, 1),
    (3, 0, 0, 1, 1, 0), (0, 0, 3, 1, 1, 0),
    (0, -4, 0, 1, 1, 1),
])
def test_second_present_recovers(second_present, acquire, submit, present, stale, reset, lost):
    result = subprocess.check_output([second_present, *map(str, (acquire, submit, present))], text=True)
    *counts, timeout = map(int, result.split())
    acquired = int(acquire in (0, 3))
    submitted = int(acquired and not submit)
    assert counts == [acquired, submitted, submitted, stale, reset, lost]
    assert 0 < timeout <= 33333334


@pytest.mark.parametrize("precondition", [1, 2, 3], ids=["fence-failure", "stale", "no-swapchain"])
def test_skipped_second_present_discards_history(second_present, precondition):
    result = subprocess.check_output([second_present, "0", "0", "0", str(precondition)], text=True)
    assert list(map(int, result.split())) == [0, 0, 0, int(precondition == 2), 1, 0, 0]


@pytest.mark.parametrize("fps,n,every,present,acquire,expected", [
    (30, 14, 1, 0, 0, "--.-"),   # no complete measurement yet
    (30, 15, 1, 0, 0, "60.0"),
    (30, 15, 1, 0, 2, "30.0"),   # timeout
    (30, 15, 1, -1, 0, "30.0"),  # out of date
    (30, 15, 1, 3, 0, "60.0"),   # suboptimal, still accepted
    (24, 24, 2, 0, 0, "36.0"),   # only alternate pairs fit
    (60, 60, 1, 0, 0, "120.0"),  # no implicit 60 Hz ceiling
    (12, 12, 0, 0, 0, "12.0"),   # generation suspended
    (6, 6, 0, 0, 0, "6.0"),      # slow frames exceed 150 ms
])
def test_hud_counts_accepted_images(second_present, fps, n, every, present, acquire, expected):
    args = [str(v) for v in (fps, n, every, present, acquire)]
    assert subprocess.check_output([second_present, *args], text=True).strip() == expected
