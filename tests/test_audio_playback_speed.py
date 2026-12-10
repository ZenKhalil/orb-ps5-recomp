"""Exercise playback speed through late packets and recovery in the staged PS5 queue."""
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def speed_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    work = tmp_path_factory.mktemp("speed")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "speed.c"
    source.write_text(r"""
#include <stdio.h>
#include "audio_queue.h"

static SwrAudioQueue q;
static double slowest=1, fastest=1;
static float previous, jump;
static int smooth, started;

static void tick(unsigned frames) {
    float in[2160*2], out[240*2];
    if (frames>2160) exit(2);
    for (unsigned i=0; i<frames; ++i) {
        unsigned t=(q.accepted+i)%512;
        float v=.25f+(t<256 ? t : 512-t)/2048.f;
        in[2*i]=v;
        in[2*i+1]=-v;
    }
    if (swr_aq_push(&q,in,frames)!=frames) exit(3);
    swr_aq_render(&q,out,240,smooth);
    if (q.accepted!=q.consumed+q.count || q.skipped || !(q.phase>=0 && q.phase<1)) exit(4);
    if (!isfinite(q.rate)) exit(5);
    slowest=fmin(slowest,q.rate);
    fastest=fmax(fastest,q.rate);
    for (unsigned i=0; i<240; ++i) {
        if (!isfinite(out[2*i]) || out[2*i]!=-out[2*i+1]) exit(6);
        if (started) jump=fmaxf(jump,fabsf(out[2*i]-previous));
        if (q.consumed) started=1;
        previous=out[2*i];
    }
}

/* Keep a full queue while playing two markers separated by digital
   silence. The second marker must stay on the original speech timeline. */
static int pause_probe(unsigned gap) {
    float in[480], out[480];
    unsigned first=0, last=0;
    for(unsigned block=0;block<100;block++){
        for(unsigned i=0;i<240;i++){
            unsigned k=block*240+i;
            float sample=k<1200 ? .25f : k<1200+gap ? 0.f : -.25f;
            in[2*i]=in[2*i+1]=sample;
        }
        if(swr_aq_push(&q,in,240)!=240) return 11;
        if(block<19) continue;
        swr_aq_render(&q,out,240,smooth);
        for(unsigned i=0;i<240;i++){
            unsigned k=(block-19)*240+i;
            if(!first && out[2*i]<.125f) first=k;
            if(!last && out[2*i]<-.125f) last=k;
        }
    }
    if(!first || last<=first || q.consumed+q.count!=q.accepted) return 12;
    printf("%u %llu\n",last-first,(unsigned long long)q.skipped);
    swr_aq_free(&q);
    return 0;
}

int main(int argc, char **argv) {
    smooth=atoi(argv[1]);
    unsigned partial=atoi(argv[2]);
    if (!swr_aq_init(&q,argc==4 ? 8192 : 4096)) return 1;
    q.reserve=1440; q.prime=q.prime_timeout=960; q.catchup_margin=480;

    if(argc==4 && argv[3][0]=='r'){
        tick(1680);
        if(partial) for(int i=0;i<6;i++) tick(0);
        if(!q.primed || !!q.recovery_frames!=!!partial) return 13;
        /* A prompt refill brings both runs back to the same depth. */
        tick(1680-q.count);
        unsigned start=q.count;
        for(int i=0;i<18;i++) tick(240);
        if(smooth && partial){
            /* The previous rate correction is still fading out. */
            if(q.rate<.999 || q.rate>=1. || q.count-start>=48) return 14;
        }else if(q.count!=start || q.rate!=1.) return 14;
        for(int i=0;i<172;i++) tick(240);
        unsigned rebuilt=q.count-start;
        for(int i=0;i<220;i++) tick(240);
        if(q.recovery_frames || q.count>1920 || fabs(q.rate-1.)>1e-8) return 15;
        printf("%u %.6f %.6f\n",rebuilt,slowest,fastest);
        swr_aq_free(&q);
        return 0;
    }
    if(argc==4 && argv[3][0]=='b'){
        /* A 40 ms gap alone must not switch to the long-stall reserve. */
        tick(1920);
        for(int i=0;i<8;i++) tick(0);
        if(q.stall_frames) return 16;
        for(int i=0;i<4;i++) tick(0);
        if(!q.stall_frames) return 17;
        /* The next 40 ms gap arrives near the end of the 400 ms window. */
        for(int i=0;i<70;i++) tick(240);
        for(int i=0;i<7;i++) tick(0);
        for(int i=0;i<10;i++) tick(240);
        if(!q.stall_frames) return 18;
        for(int i=0;i<800;i++) tick(240);
        if(q.stall_frames || q.recovery_frames || q.count>1920 ||
           !q.primed || fabs(q.rate-1.)>1e-8) return 19;
        printf("%.6f %.6f\n",slowest,fastest);
        swr_aq_free(&q);
        return 0;
    }
    if(argc==4) return pause_probe(partial);

    /* Time out priming, then start below a quarter of the reserve. */
    for (unsigned i=0; i<4; ++i) tick(0);
    tick(240+partial);
    if (!q.primed || !q.consumed) return 7;
    unsigned advanced=q.consumed-1; /* priming takes one source frame */
    for (unsigned i=0; i<100; ++i) {
        tick(0);
        tick(240-partial);
        tick(240+partial);
    }
    /* Refill above the catch-up threshold, then stabilize inside the normal range. */
    tick(2160-q.count);
    /* A recent near-underrun protects this 45 ms burst for one second.
       The queue must then drain normally, including the smooth-mode ramp. */
    if (!q.recovery_frames || q.rate>1) return 9;
    for (unsigned i=0; i<400; ++i) tick(240);
    if (q.recovery_frames || q.count>1920) return 10;
    if (!q.primed || !q.count || previous<.24f) return 8;
    printf("%.12f %.12f %.12f %u %.8f\n",slowest,fastest,q.rate,advanced,jump);
    swr_aq_free(&q);
    return 0;
}
""")
    exe = work / "speed"
    subprocess.run([cc, "-std=c11", "-O2", "-I", staged, source, "-lm", "-o", exe], check=True)
    return exe


@pytest.mark.parametrize("smooth", [0, 1])
def test_repeated_stalls_extend_recovery_only_until_supply_stabilizes(speed_probe, smooth):
    raw = subprocess.check_output([speed_probe, str(smooth), "0", "bursts"], text=True, timeout=5)
    low, high = map(float, raw.split())
    assert 0.992 <= low <= high <= 1.015


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("partial", [1, 16, 64, 119])
def test_speed_through_late_packets_and_recovery(speed_probe, smooth, partial):
    result = subprocess.check_output([speed_probe, str(smooth), str(partial)], text=True, timeout=5)
    slowest, fastest, recovered, advanced, jump = map(float, result.split())
    assert 0.992 <= slowest < 1 < fastest <= 1.015
    assert 238 <= advanced <= 240
    assert recovered == pytest.approx(1, abs=1e-8)
    assert jump < 0.005


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("pause_ms", [10, 35, 180, 190, 230])
def test_queued_dialogue_preserves_pauses(speed_probe, smooth, pause_ms):
    gap = pause_ms * 48
    result = subprocess.check_output([speed_probe, str(smooth), str(gap), "pause"], text=True, timeout=5)
    played, skipped = map(int, result.split())
    assert skipped == 0
    assert gap / 1.015 - 1 <= played <= gap / .992 + 1


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("shortage", [0, 1])
def test_rebuild_reserve_only_after_a_shortage(speed_probe, smooth, shortage):
    result = subprocess.check_output(
        [speed_probe, str(smooth), str(shortage), "recover"], text=True, timeout=5
    )
    rebuilt, low, high = map(float, result.split())
    assert low >= 0.992 and high <= 1.015
    if shortage and not smooth:
        assert 240 <= rebuilt <= 360
    elif shortage:
        assert 0 < rebuilt < 48
    else:
        assert rebuilt == 0
