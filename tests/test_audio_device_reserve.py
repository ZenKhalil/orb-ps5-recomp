"""Run the staged 5 ms worker against a separately paced PS5 device ring."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def device_clock(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("native audio worker requires a POSIX C compiler")
    work = tmp_path_factory.mktemp("device_clock")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "clock.c"
    source.write_text(r"""
#include "audio.c"
#include "orbitals_audio_ps5.c"

volatile int g_quit;
static u64 now, next_write=5000000, next_drain, next_stall=1000000000;
static unsigned grains, stalls, first_prime, missed, late_missed, late_zeros;
static unsigned peak_depth, stall_ms;
static int ppm;

void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){}
void logf_(int level,const char *fmt,...){}
void plat_thread_high_priority(void){}
u64 plat_ns(void){ return now; }
int32_t sceAudioOutInit(void){ return 0; }
int32_t sceAudioOutOpen(int32_t u,int32_t t,int32_t i,uint32_t n,uint32_t r,uint32_t p){ return 1; }
int32_t sceAudioOutOutput(int32_t h,const void *p){ return 0; }
int32_t sceAudioOutClose(int32_t h){ return 0; }
int32_t sceKernelUsleep(uint32_t us){ return 0; }
int32_t scePthreadSetprio(pthread_t t,int p){ return 0; }
void orbitals_ps5_klog(const char *msg){}

static void drain(void){
    int16_t pcm[256*2];
    unsigned before=ring_avail();
    ring_drain(pcm,256);
    unsigned consumed=before-ring_avail();
    if(!first_prime && consumed) first_prime=grains+1;
    if(next_drain>=100000000ull) missed+=256-consumed;
    if(next_drain>=3000000000ull){
        late_missed+=256-consumed;
        for(unsigned i=0;i<256;i++) if(!pcm[i*2]) late_zeros++;
    }
    if(before>peak_depth) peak_depth=before;
    /* 256 frames at 48 kHz take 16/3 ms. Derive each deadline from the
       sample count to avoid accumulating integer rounding errors. */
    ++grains;
    next_drain=grains*16000000000000ull/(3u*(1000000+ppm));
}

void plat_sleep_ns(i64 ns){
    u64 wake=now+ns;
    /* Delay only the worker. The producer and device keep running. Stop
       injecting delays for the last two seconds to measure residual lag. */
    if(stall_ms && wake>=next_stall && next_stall<18000000000ull){
        wake+=stall_ms*1000000ull;
        next_stall+=173000000ull;
        ++stalls;
    }
    while(next_write<=wake || next_drain<=wake){
        if(next_write<next_drain){
            float pcm[480];
            for(unsigned i=0;i<480;i++) pcm[i]=.25f;
            if(swr_aq_push(&output_queue,pcm,240)!=240) exit(2);
            next_write+=5000000;
        }else drain();
    }
    now=wake;
    if(now>=20000000000ull) g_quit=1;
}

int main(int argc,char **argv){
    stall_ms=atoi(argv[1]);
    ppm=atoi(argv[2]);
    worker_running=host_ready=1;
    g_opt_audio_slowdown=0;
    if(!swr_aq_init(&output_queue,48000)) return 1;
    swr_audio_set_low_latency(1);
    audio_output_worker(NULL);
    printf("%u %u %u %u %u %u %u\n",stalls,first_prime,missed,late_missed,
           late_zeros,peak_depth,output_queue.count);
    swr_aq_free(&output_queue);
}
""")
    binary = work / "clock"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-pthread",
                    "-ffunction-sections", "-fdata-sections", strip, "-I", staged,
                    "-I", Path(__file__).resolve().parents[1] / "ps5", "-I",
                    DEFAULT_UPSTREAM / "runtime", source, "-lm", "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("ppm", [-100, 0, 100])
@pytest.mark.parametrize("stall_ms", [0, 15, 25, 30, 35])
def test_worker_recovers_without_accumulating_delay(device_clock, stall_ms, ppm):
    result = subprocess.check_output(
        [device_clock, str(stall_ms), str(ppm)], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls == (99 if stall_ms else 0)
    assert first_prime == 3  # No extra startup buffering.
    assert queued <= 1920  # At most 40 ms retained in the mixer.
    assert peak <= 1920 + 240  # Bounded device queue plus one packet.
    assert late_zeros == 0
    assert late_missed == 0  # Once the worker has recovered, every device read is full.
    assert missed <= stall_ms * 48
    if not stall_ms:
        assert peak <= 960
