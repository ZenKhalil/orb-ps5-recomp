"""Exercise the staged mixer clock startup and the main loop's fallback."""

import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def clock_startup(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    work = tmp_path_factory.mktemp("clock_startup")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("the same locked playback deadlines */") + len("the same locked playback deadlines */")
    end = service.index("static void aout_clock(void* arg)", start)
    (work / "pump.inc").write_text(service[start:end])
    start = service.index("renderer_fallback=plat_thread(audio_clock,")
    end = service.index("am_push_msg(0xF)", start)
    (work / "start.inc").write_text(service[start:end])
    assert "swr_audout_tick();" in (staged / "main.c").read_text()
    probe = work / "probe.c"
    probe.write_text(r"""
#include <stdlib.h>
typedef unsigned long long u64;
static u64 now;
static int error, renderer_error, starts, direct_ticks, mix_ticks, warnings;
static int g_aud_ev, g_aud_catchup, renderer_ticks;
u64 guest_ns(void){ return now; }
static void kevent_signal(int e){ ++renderer_ticks; }
static void audio_clock(void *arg) { abort(); }
static void aout_tick(void) { if(error) abort(); ++direct_ticks; }
static void aout_poll(unsigned limit) {
    if(!error || limit!=200 || mix_ticks!=direct_ticks+1) abort();
    ++direct_ticks;
}
static void smx_tick(void) { ++mix_ticks; }
static void aout_clock(void *arg) { abort(); }
static int plat_thread(void (*entry)(void *), void *arg, unsigned stack) {
    if(entry==audio_clock) return renderer_error;
    if (entry != aout_clock || arg || !stack) abort();
    ++starts;
    return error;
}
#define WARN(...) (++warnings)
#include "pump.inc"

int main(int argc, char **argv) {
    error = atoi(argv[1]);
    renderer_error = atoi(argv[2]);
    #include "start.inc"
    if (starts != 1 || warnings != (error != 0)+(renderer_error != 0)) return 1;
    for (int i = 0; i < 600; ++i) {
        now+=2500000;
        swr_audout_tick();
        if(!error) renderer_fallback_tick();
        if(renderer_ticks!=(renderer_error ? i/2+1 : 0)) return 3;
    }
    g_aud_catchup=1;
    renderer_fallback_tick();
    if(renderer_ticks!=(renderer_error ? 301 : 0)) return 4;
    if (direct_ticks != 600) return 2;
    return mix_ticks != (error ? 600 : 0);
}
""")
    binary = work / "probe"
    subprocess.run([cc, "-std=c11", probe, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("result", [0, -1, 11], ids=["started", "failed", "unavailable"])
@pytest.mark.parametrize("renderer", [0, -1], ids=["renderer-started", "renderer-failed"])
def test_frontend_pumps_system_mixer_only_when_clock_failed(clock_startup, result, renderer):
    subprocess.run([clock_startup, str(result), str(renderer)], check=True, timeout=5)


@pytest.mark.parametrize("work_us,oversleep_us", [
    (0, 0), (350, 0), (0, 800), (500, 1000), (2500, 0), (70000, 0),
    (0, 1250), (0, 1800), (1500, 0), (3000, 0), (4900, 0),
])
def test_clock_accounts_for_work_and_oversleep(tmp_path, work_us, oversleep_us):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("static void aout_clock(void* arg)")
    end = service.index("static void aout_destroy", start)
    (tmp_path / "clock.inc").write_text(service[start:end])
    probe = tmp_path / "cadence.c"
    probe.write_text(r"""
#include <stdint.h>
#include <stdlib.h>
typedef uint64_t u64;
typedef int64_t i64;
static u64 now=123456789, work, jitter;
static unsigned polls, ports, boosted;
static int smx_retry;
static int smx_retry_small(void){ abort(); }
static void renderer_fallback_tick(void){}
static void plat_thread_high_priority(void){ boosted++; }
static u64 plat_ns(void){ return now; }
static void aout_tick(void){
    if(++ports!=polls) exit(6);
    /* PCM catch-up can be expensive. It must follow this poll's mixer
       wakeup, and its work still counts against the next deadline. */
    if(work<2500000 || polls==10) now+=work;
}
static void smx_tick(void){
    if(ports!=polls || boosted!=1 || smx_retry) exit(1);
    if(++polls==4001) exit(0);
    /* Give the first retry a late wake, or let mixing itself take its slot.
       Neither case may run the retry or move the next regular deadline. */
    if(polls==(work>=2500000 ? 10 : 1) && (jitter>=1250000 || work>=1250000))
        smx_retry=1;
}
static void plat_sleep_ns(i64 ns){
    if(ns<=0 || ns>2500000) exit(2);
    now+=ns;
    u64 elapsed=now-123456789;
    if(polls==1 && jitter>=1250000 && elapsed==1250000){
        now+=jitter;
        return;
    }
    u64 overrun=0;
    if(polls>=10 && work>=2500000){
        /* Finish the expensive tenth poll, yield 250 us at most,
           then resume the regular cadence from that wakeup. */
        u64 remainder=2500000-work%2500000;
        overrun=work-2500000+(remainder<250000 ? remainder : 250000);
    }
    if(elapsed!=polls*2500000ull+overrun) exit(4);
    now+=jitter;
}
#include "clock.inc"
int main(int argc,char **argv){
    work=1000ull*atoi(argv[1]);
    jitter=1000ull*atoi(argv[2]);
    aout_clock(NULL);
    return 5;
}
""")
    binary = tmp_path / "cadence"
    subprocess.run([cc, "-std=c11", probe, "-o", binary], check=True)
    subprocess.run([binary, str(work_us), str(oversleep_us)], check=True, timeout=5)


def test_renderer_clock_sets_priority_once_and_keeps_five_ms_deadlines(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("static void audio_clock(void* arg)")
    end = service.index("static int audren_obj(", start)
    (tmp_path / "timer.inc").write_text(service[start:end])
    probe = tmp_path / "renderer.c"
    probe.write_text(r"""
#include <stdint.h>
#include <stdlib.h>
typedef uint64_t u64;
typedef int64_t i64;
static u64 now;
static int g_aud_ev, g_aud_catchup, boosts, signals;
static void plat_thread_high_priority(void){ boosts++; }
u64 guest_ns(void){ return now; }
static void plat_sleep_ns(i64 ns){
    if(ns<=0 || ns>1000000 || boosts!=1) exit(1);
    now+=ns;
}
static void kevent_signal(int event){
    if(now!=++signals*5000000ull || boosts!=1) exit(2);
    if(signals==2000) exit(0);
}
#include "timer.inc"
int main(void){ audio_clock(NULL); return 3; }
""")
    binary = tmp_path / "renderer"
    subprocess.run([cc, "-std=c11", probe, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=5)
