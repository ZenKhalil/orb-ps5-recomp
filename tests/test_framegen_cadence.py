"""Exercise the staged PS5 presenter with independent source and display clocks."""

import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


@pytest.fixture(scope="module")
def cadence(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required for the FrameGen pacing fixture")
    work = tmp_path_factory.mktemp("cadence")
    src = DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_present.c"
    present = stage_patched_nvn_file(src, work).read_text()
    start = present.index("    VkDescriptorSet fg_mid_ds_")
    end = present.index("    vk_image_barrier(f->cb, img->image", start)
    (work / "gate.inc").write_text(present[start:end])
    source = work / "cadence.c"
    source.write_text(r"""
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
typedef int VkDescriptorSet;
#define VK_NULL_HANDLE 0
typedef struct { uint64_t serial, t_enq; double period; int backlogged; } pq_item;
static struct {
    uint64_t fg_last_p1_ns, fg_last_enqueue_ns, fg_credit_ns;
    int stale;
} g_p;
static int hz, enabled=1, have=1, history, copies;
static uint64_t now;
static int vkw_display_hz(void){ return hz; }
static int orbitals_hud_framegen_enabled(void){ return enabled && hz>=60; }
static uint64_t now_ns(void){ return now; }
static void orbitals_fg_reset(void){ history=0; }
#define orbitals_fg_ensure(...) 1
#define orbitals_fg_record(...) (copies++,history ? 2 : (history=1))
static int record(const pq_item *it){
#include "gate.inc"
    return fg_res_;
}

int main(int argc, char **argv){
    hz=atoi(argv[1]);
    if(argc==4){
        uint64_t age=atoll(argv[2]);
        pq_item item={1,1000000000ull,1./30,0};
        for(int i=0;i<6;i++){
            item.t_enq+=33333333;
            now=item.t_enq+age;
            item.backlogged=i==2 || i==3;
            printf("%d ",record(&item));
        }
        printf("%d\n",copies);
        return 0;
    }
    if(argc==3){
        /* Three queued frames can leave the presenter 90 ms behind. */
        pq_item item={1,1000000000ull,33333333./1e9};
        now=item.t_enq+90000000;
        if(record(&item)!=1) return 7;
        now+=33333333; item.t_enq+=33333333;
        if(record(&item)!=2) return 8;
        now+=33333333; item.t_enq+=atoll(argv[2]);
        int after_gap=record(&item);
        now+=33333333; item.t_enq+=33333333;
        printf("%d %d\n",after_gap,record(&item));
        return 0;
    }
    unsigned fps=atoi(argv[2]), output_rate=atoi(argv[3]);
    int jitter=atoi(argv[4]);
    pq_item item={1,0,fps>60 ? 1./fps : 1./60};
    if(argc>5) item.period=1./atoi(argv[5]);
    unsigned mids=0;
    /* Presentation may already be blocked on the display. Source enqueue
       timestamps tell us how often the game actually supplied a real frame. */
    for(unsigned i=0;i<600;i++){
        now=1000000000ull+i*1000000000ull/output_rate;
        item.t_enq=500000000ull+i*1000000000ull/fps+(i%2 ? jitter : 0);
        mids+=record(&item)==2;
    }
    if(argc>6){
        for(int i=0;i<4;i++){
            item.t_enq+=33333333;
            now+=(i==0 ? 80000000 : 33333333);
            int result=record(&item);
            if(result!=(i==0 ? 0 : i==1 ? 1 : 2)) return 5;
        }
        for(int i=0;i<3;i++){
            enabled=i!=0; have=i!=1; g_p.stale=i==2;
            item.t_enq+=33333333; now+=33333333;
            if(record(&item) || history) return 6;
        }
    }
    printf("%u %d\n",mids,copies);
}
""")
    binary = work / "cadence"
    subprocess.run([cc, "-std=c11", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("hz,fps,presenter,jitter", [
    (60, 30, 30, 0), (60, 30, 30, 6000000), (120, 60, 60, 0),
    (120, 30, 30, 0), (60, 25, 25, 0),
])
def test_display_has_room_for_both_frames(cadence, hz, fps, presenter, jitter):
    result = subprocess.check_output([cadence, *map(str, (hz, fps, presenter, jitter))], text=True)
    assert tuple(map(int, result.split())) == (599, 600)


@pytest.mark.parametrize("hz,fps,presenter", [(60, 60, 60), (60, 60, 30), (120, 120, 120)])
def test_real_frames_fill_display_without_extra_gpu_work(cadence, hz, fps, presenter):
    result = subprocess.check_output([cadence, str(hz), str(fps), str(presenter), "0"], text=True)
    generated, copies = map(int, result.split())
    assert generated == 0
    assert copies <= 1


def test_paced_presentation_can_absorb_bursty_enqueues(cadence):
    # The game requested a 30 Hz present interval. Enqueues occasionally
    # arrive only 9 ms apart, but the presenter still waits for the next slot.
    result = subprocess.check_output([cadence, "60", "30", "30", "24000000", "30"], text=True)
    assert tuple(map(int, result.split())) == (599, 600)


@pytest.mark.parametrize("fps", [30, 60])
def test_hitch_invalidates_history_and_recovers(cadence, fps):
    subprocess.run([cadence, "60", str(fps), str(fps), "0", "60", "recover"], check=True)


@pytest.mark.parametrize("hz,gap,expected", [
    (60, 75000000, 2), (60, 75000001, 1), (60, 100000000, 1),
    (120, 100000000, 1), (60, -1, 1),
])
def test_queued_source_hitch_starts_new_history(cadence, hz, gap, expected):
    result = subprocess.check_output([cadence, str(hz), str(gap)], text=True)
    assert tuple(map(int, result.split())) == (expected, 2)


@pytest.mark.parametrize("hz", [60, 120])
@pytest.mark.parametrize("late", [False, True])
def test_skip_optical_flow_only_for_late_backlogged_frames(cadence, hz, late):
    age = 2 * (1_000_000_000 // hz) - (0 if late else 1)
    raw = subprocess.check_output([cadence, str(hz), str(age), "backlog"], text=True)
    expected = [1, 2, 0, 0, 1, 2, 4] if late else [1, 2, 2, 2, 2, 2, 6]
    assert list(map(int, raw.split())) == expected
