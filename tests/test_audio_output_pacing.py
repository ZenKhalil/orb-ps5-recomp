# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_output_clock_continues_across_device_errors(tmp_path):
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("a POSIX host C compiler is required")
    source = tmp_path / "output.c"
    source.write_text(r"""
#include "orbitals_audio_ps5.c"

static unsigned clock_us, attempts, accepted, sleeps;
static int16_t recovered;
enum { period_us = ORB_AUDIO_GRAIN * 1000000u / ORB_AUDIO_FREQ };

int32_t sceAudioOutInit(void) { return 0; }
int32_t sceAudioOutOpen(int32_t user, int32_t type, int32_t index,
                        uint32_t len, uint32_t freq, uint32_t param) { return 1; }
int32_t sceAudioOutClose(int32_t handle) { return 0; }
int32_t scePthreadSetprio(pthread_t thread, int prio) { return 0; }
void orbitals_ps5_klog(const char *msg) {}
int32_t sceKernelUsleep(uint32_t us) {
    ++sleeps;
    clock_us += us;
    return 0;
}
int32_t sceAudioOutOutput(int32_t handle, const void *buf) {
    if (++attempts >= 100) atomic_store(&g_stop, 1);
    if (clock_us < 4 * period_us) return -1;
    if (accepted++ == 0) recovered = ((const int16_t *)buf)[0];
    clock_us += period_us;  /* Successful device submissions pace the worker. */
    if (accepted == 2) atomic_store(&g_stop, 1);
    return 0;
}

int main(void) {
    enum { frames = 6 * ORB_AUDIO_GRAIN };
    int16_t pcm[frames * 2];
    for (unsigned i = 0; i < frames; i++) {
        pcm[i * 2] = (int16_t)(i + 1);
        pcm[i * 2 + 1] = -pcm[i * 2];
    }
    if (orbitals_audio_ps5_write_s16(pcm, frames) != 0) return 1;
    g_handle = 1;
    audio_drain_thread(NULL);
    if (sleeps != 4 || accepted != 2 || attempts != 6) return 2;
    if (recovered != 4 * ORB_AUDIO_GRAIN + 1) return 3;
    return orbitals_audio_ps5_queued_bytes() != 0;
}
""", encoding="utf-8")
    binary = tmp_path / "output"
    ps5 = Path(__file__).resolve().parents[1] / "ps5"
    subprocess.run([cc, "-std=c11", "-fshort-wchar", "-pthread", "-I", str(ps5),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)


@pytest.fixture(scope="module")
def port_recovery(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("a POSIX host C compiler is required")
    work = tmp_path_factory.mktemp("port_recovery")
    source = work / "recovery.c"
    source.write_text(r"""
#include <assert.h>
#include <sched.h>
#include "orbitals_audio_ps5.c"

enum { BURSTS, BROKEN, BUSY, OFFLINE, BROKEN_REPLACEMENTS, STOP_WAIT, STOP_CLOSE };
static unsigned mode, ticks, limit, opens, closes, sleeps, accepted, last_retry, first_good;
static int live = -1;
static _Atomic int ready;

static void write_grain(unsigned tick) {
    int16_t pcm[ORB_AUDIO_GRAIN * 2];
    for (unsigned i = 0; i < ORB_AUDIO_GRAIN * 2; i++) pcm[i] = 1000 + tick % 30000;
    assert(!orbitals_audio_ps5_write_s16(pcm, ORB_AUDIO_GRAIN));
}
static void tick(void) {
    write_grain(++ticks + 1);
    if (ticks == limit) atomic_store(&g_stop, 1);
}
int32_t sceAudioOutInit(void) { return 0; }
int32_t scePthreadSetprio(pthread_t t, int p) {
    while (!atomic_load(&ready)) sched_yield();
    return 0;
}
void orbitals_ps5_klog(const char *msg) {}
int32_t sceAudioOutOpen(int32_t u, int32_t t, int32_t i, uint32_t n, uint32_t f, uint32_t p) {
    assert(live < 0 && !atomic_load(&g_stop));
    assert(n == 256 && f == 48000 && p == 1);
    if (++opens > 1) {
        assert(ticks == (opens == 2 ? 8 : last_retry + 188));
        last_retry = ticks;
        if (mode == OFFLINE || (mode == BUSY && opens < 4)) return -1;
    }
    return live = opens;
}
int32_t sceAudioOutClose(int32_t handle) {
    assert(handle == live && handle >= 0);
    ++closes;
    live = -1;
    if (mode == STOP_CLOSE) atomic_store(&g_stop, 1);
    return 0;
}
int32_t sceKernelUsleep(uint32_t us) {
    assert(us == 5333);
    ++sleeps;
    tick();
    return 0;
}
int32_t sceAudioOutOutput(int32_t handle, const void *ptr) {
    const int16_t *pcm = ptr;
    assert(handle == live && handle >= 0);
    assert(pcm[511] == 1000 + ticks % 30000); /* never replay a failed grain */
    if (mode == BURSTS ? ticks % 8 != 7 : handle == 1 || mode == BROKEN_REPLACEMENTS) return -1;
    if (!accepted++) {
        first_good = ticks;
        if (mode != BURSTS) assert(pcm[0] == pcm[511] / 48 && pcm[94] == pcm[511]);
    }
    tick();
    return 0;
}
int main(int argc, char **argv) {
    mode = atoi(argv[1]);
    limit = mode == STOP_WAIT ? 8 : 20000;
    assert(orbitals_audio_ps5_open());
    write_grain(0);
    write_grain(1);
    atomic_store(&ready, 1);
    while (!atomic_load(&g_stop)) {
        assert(orbitals_audio_ps5_open()); /* a missing port still has a drain thread */
        sched_yield();
    }
    orbitals_audio_ps5_close();
    assert(live < 0 && sleeps + accepted == ticks);
    assert(g_rd == (uint64_t)ticks * 256 && !orbitals_take_device_short_frames());
    switch (mode) {
        case BURSTS: assert(opens == 1 && closes == 1 && accepted == ticks / 8); break;
        case BROKEN: assert(opens == 2 && closes == 2 && first_good == 8 && sleeps == 8); break;
        case BUSY: assert(opens == 4 && closes == 2 && first_good == 384 && sleeps == 384); break;
        case OFFLINE:
        case BROKEN_REPLACEMENTS:
            assert(opens == 2 + (ticks - 8) / 188 && !accepted);
            assert(closes == (mode == OFFLINE ? 1 : opens));
            break;
        default: assert(ticks == 8 && !accepted && opens == 1 && closes == 1);
    }
}
""", encoding="utf-8")
    binary = work / "recovery"
    ps5 = Path(__file__).resolve().parents[1] / "ps5"
    subprocess.run([cc, "-std=c11", "-O2", "-fshort-wchar", "-pthread", "-I", ps5,
                    source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", range(7), ids=[
    "short-bursts", "failed-handle", "busy-port", "offline", "dead-replacements",
    "stop-during-sleep", "stop-during-close",
])
def test_drain_thread_owns_port_recovery(port_recovery, mode):
    subprocess.run([port_recovery, str(mode)], check=True, timeout=10)


def test_device_ring_recovers_without_a_sample_step(tmp_path):
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("a POSIX host C compiler is required")
    ps5 = Path(__file__).resolve().parents[1] / "ps5"
    source = tmp_path / "recovery.c"
    source.write_text(r"""
#include "orbitals_audio_ps5.c"
#include <assert.h>

int32_t sceAudioOutInit(void) { return 0; }
int32_t sceAudioOutOpen(int32_t u,int32_t t,int32_t i,uint32_t n,uint32_t f,uint32_t p) { return 1; }
int32_t sceAudioOutClose(int32_t h) { return 0; }
int32_t sceAudioOutOutput(int32_t h,const void *p) { return 0; }
int32_t scePthreadSetprio(pthread_t t,int p) { return 0; }
int32_t sceKernelUsleep(uint32_t us) { return 0; }
void orbitals_ps5_klog(const char *s) {}

int main(void) {
    int16_t pcm[1024], out[1024];
    for (unsigned i=0; i<512; ++i) { pcm[2*i]=32767; pcm[2*i+1]=-32768; }
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    ring_drain(out,512);
    assert(out[0]==32767 && out[1]==-32768);
    ring_drain(out,512);
    assert(out[1022]==0 && out[1023]==0);
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    ring_drain(out,16);
    assert(out[0]==32767/48 && out[1]==-32768/48);
    ring_drain(out,497); /* completes the fade, then underruns by one frame */
    assert(out[62]==32767 && out[63]==-32768);
    assert(out[992]>0 && out[993]<0);
    int left=out[992], right=out[993];
    for (unsigned i=0; i<512; ++i) { pcm[2*i]=-32768; pcm[2*i+1]=32767; }
    assert(!orbitals_audio_ps5_write_s16(pcm,48));
    ring_drain(out,48);
    assert(out[0]==(47*left-32768)/48 && out[1]==(47*right+32767)/48);
    assert(out[94]==-32768 && out[95]==32767);
    assert(!orbitals_audio_ps5_queued_bytes());

    /* Wrap the FIFO inside a real digital pause. A late packet may
       replace unplayed mixer padding, never the guest's own zeros. */
    g_rd=g_wr=ORB_AUDIO_RING_CAP-128;
    g_primed=0;
    orbitals_take_device_short_frames();
    int16_t pause[480]={0};
    assert(!orbitals_audio_ps5_write_s16(pause,240));
    assert(!orbitals_audio_ps5_pad(480));
    assert(!orbitals_audio_ps5_write_s16(pcm,240));
    assert(orbitals_audio_ps5_reclaim(240));
    assert(ring_avail()==720);
    ring_drain(out,256);
    assert(!memcmp(out,pause,sizeof pause));
    assert(!memcmp(out+480,pcm,16*4));
    ring_drain(out,256);
    assert(!memcmp(out,pcm+32,224*4));
    assert(out[448]<0 && out[448]>-32768 && out[449]>0 && out[449]<32767);
    assert(g_rd==g_wr && ring_avail()==208);
    assert(!orbitals_audio_ps5_reclaim(240));
    ring_drain(out,208);
    assert(!ring_avail() && !orbitals_take_device_short_frames());
    assert(!orbitals_audio_ps5_pad(ORB_AUDIO_RING_CAP));
    assert(orbitals_audio_ps5_pad(1)==-1);
    assert(orbitals_audio_ps5_pad(UINT32_MAX)==-1);
    assert(orbitals_audio_ps5_write_s16(pcm,1)==-1);
    assert(orbitals_audio_ps5_reclaim(ORB_AUDIO_RING_CAP));
    assert(!ring_avail() && !orbitals_audio_ps5_reclaim(1));

    /* Reserve only while two complete real reads remain. Wrap a late
       stereo write across the ring and replace exactly its own duration. */
    g_rd=g_wr=ORB_AUDIO_RING_CAP-600;
    g_fade_remaining=0;
    assert(!orbitals_audio_ps5_defer(1));
    assert(!orbitals_audio_ps5_write_s16(pcm,255));
    assert(!orbitals_audio_ps5_defer(ORB_AUDIO_GRAIN));
    assert(orbitals_audio_ps5_defer(1));
    assert(!orbitals_audio_ps5_write_s16(pcm+510,1));
    assert(!orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN));
    assert(orbitals_audio_ps5_defer(ORB_AUDIO_GRAIN));
    assert(orbitals_audio_ps5_pcm_frames()==256 && ring_avail()==7*ORB_AUDIO_GRAIN);
    g_rd=g_wr=ORB_AUDIO_RING_CAP-600;
    assert(!orbitals_audio_ps5_write_s16(pcm,511));
    assert(!orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN));
    assert(!orbitals_audio_ps5_write_s16(pcm+1022,1));
    assert(orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN) && ring_avail()==7*ORB_AUDIO_GRAIN);
    assert(!orbitals_audio_ps5_write_s16(pause,240));
    assert(orbitals_audio_ps5_pcm_frames()==752 && ring_avail()==7*ORB_AUDIO_GRAIN);
    ring_drain(out,512);
    assert(!memcmp(out,pcm,sizeof pcm));
    ring_drain(out,240);
    assert(!memcmp(out,pause,sizeof pause));
    assert(!orbitals_take_emergency_frames());

    /* A real 35 ms worker delay may exhaust the PCM. Count the exact
       emergency tail and ramp both channels over 5 ms, even across reads. */
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    assert(orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN));
    ring_drain(out,512);
    assert(!memcmp(out,pcm,sizeof pcm));
    ring_drain(out,32);
    assert(out[0]==-32768*239/240 && out[1]==32767*239/240);
    ring_drain(out,224);
    assert(out[0]==-32768*207/240 && out[1]==32767*207/240);
    assert(!out[414] && !out[415] && !out[446] && !out[447]);
    assert(orbitals_take_emergency_frames()==256 && !orbitals_take_emergency_frames());
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    assert(orbitals_audio_ps5_pcm_frames()==512 && ring_avail()==1024);
    ring_drain(out,512);
    assert(out[0]==-32768/240 && out[1]==32767/240);
    assert(!memcmp(out+478,pcm+478,(512-239)*4));
    assert(!orbitals_take_device_short_frames());

    /* A worker writes a new packet and restores the exact old tail
       length between the drain's snapshot and its emergency claim. */
    g_rd=g_wr=ORB_AUDIO_CURSOR_MASK-300;
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    assert(orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN));
    ring_drain(out,512);
    uint64_t stale=atomic_load(&g_wr);
    assert(!orbitals_audio_ps5_pcm_frames());
    assert(!orbitals_audio_ps5_write_s16(pcm,512));
    assert(orbitals_audio_ps5_defer(2*ORB_AUDIO_GRAIN));
    assert(ring_deferred(stale)==ring_deferred(atomic_load(&g_wr)));
    assert(!ring_claim_hold(stale,256));
    ring_drain(out,512);
    assert(!memcmp(out,pcm,sizeof pcm));
    assert(!orbitals_take_emergency_frames() && !orbitals_take_device_short_frames());

    /* A deferred partial read may borrow one tail. Keep physical space
       distinct from playable duration across both cursor and ring wrap. */
    static int16_t data[2*ORB_AUDIO_RING_CAP];
    /* A drain between the handoff and its late write leaves only 44
       frames. The first read after publication must see the repair,
       including when the original reserve had no deferred credit. */
    for (int prior=0; prior<=1; ++prior) {
        forget_audio();
        g_rd=g_wr=ORB_AUDIO_CURSOR_MASK-1360;
        for (unsigned i=0; i<1324; ++i) {
            data[2*i]=7000; data[2*i+1]=-3500;
        }
        assert(!orbitals_audio_ps5_write_s16(data,1324));
        for (int j=0; j<4; ++j) ring_drain(out,256);
        assert(orbitals_audio_ps5_pcm_frames()==300);
        if (prior) assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
        ring_drain(out,256);
        assert(orbitals_audio_ps5_pcm_frames()==44);
        assert(!orbitals_audio_ps5_write_bridge(data,80));
        ring_drain(out,256);
        assert(!memcmp(out,data,256*4));
        assert(!(atomic_load(&g_wr)&ORB_AUDIO_BRIDGE_BIT));
        assert(ring_deferred(atomic_load(&g_rd))==132);
        assert(orbitals_take_emergency_frames()==132);
        assert(!orbitals_take_device_short_frames());
    }
    for (unsigned gap=1; gap<=240; ++gap) {
        forget_audio();
        g_rd=g_wr=ORB_AUDIO_CURSOR_MASK-1200;
        for (unsigned i=0; i<ORB_AUDIO_RING_CAP; ++i) {
            data[2*i]=7000; data[2*i+1]=-3500;
        }
        assert(!orbitals_audio_ps5_write_s16(data,1280-gap));
        for(int j=0;j<4;j++) ring_drain(out,256);
        assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
        ring_drain(out,256);
        assert(!memcmp(out,data,256*4));
        assert(orbitals_take_emergency_frames()==gap);
        assert(ring_deferred(g_rd)==gap && !orbitals_audio_ps5_pcm_frames());
        assert(!orbitals_audio_ps5_write_s16(data,ORB_AUDIO_RING_CAP));
        assert(ring_avail()==ORB_AUDIO_RING_CAP-gap);
        assert(orbitals_audio_ps5_pad(1)==-1);
        assert(orbitals_audio_ps5_write_s16(data,1)==-1);
        for(int j=0;j<3;j++) {
            ring_drain(out,256);
            assert(!memcmp(out,data,256*4));
        }
        assert(!ring_deferred(g_rd));
        assert(ring_real(g_wr)==ORB_AUDIO_RING_CAP-gap-768);
    }
    /* A reduced or muted channel stays quiet. A late attack must
       survive even if every available overlap would cut through it. */
    forget_audio();
    g_rd=g_wr=0;
    for(unsigned i=0;i<1040;i++){
        data[2*i]=i<992 ? 20000 : 0;
        data[2*i+1]=i<992 ? -20000 : -500;
    }
    assert(!orbitals_audio_ps5_write_s16(data,1040));
    for(int j=0;j<4;j++) ring_drain(out,256);
    assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
    ring_drain(out,256);
    for(int i=16;i<256;i++) assert(!out[2*i] && abs(out[2*i+1])<=500);
    assert(orbitals_take_emergency_frames()==240);
    memset(data,0,sizeof data);
    data[2*(512+210)]=24000;
    assert(!orbitals_audio_ps5_write_s16(data,1008));
    for(int j=0;j<3;j++) ring_drain(out,256);
    assert(out[420]==24000 && !out[421]);
    assert(!orbitals_audio_ps5_write_s16(data,256));
    ring_drain(out,256);
    assert(!ring_deferred(g_rd));
    assert(!orbitals_take_device_short_frames());

    /* A completely missing read or a longer loss is still faded and
       reported. No old repair may be applied after the stream stops. */
    forget_audio();
    g_rd=g_wr=0;
    assert(!orbitals_audio_ps5_write_s16(data,1088));
    for(int j=0;j<4;j++) ring_drain(out,256);
    assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
    ring_drain(out,256);
    assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
    ring_drain(out,256);
    assert(!orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
    assert(!ring_deferred(g_rd) && !joining && !history_size);
    assert(orbitals_take_emergency_frames()==192+256);
    assert(!out[510] && !out[511]);

    /* The search must expire even if every possible join would
       damage the incoming signal. Do not leave a pending splice. */
    forget_audio();
    g_rd=g_wr=0;
    g_fade_remaining=0;
    memset(data,0,sizeof data);
    assert(!orbitals_audio_ps5_write_s16(data,1088));
    for(int j=0;j<4;j++) ring_drain(out,256);
    assert(orbitals_audio_ps5_defer(ORB_AUDIO_BRIDGE));
    ring_drain(out,256);
    for(int i=0;i<4096;i++) data[2*i]=i%2 ? -30000 : 30000;
    assert(!orbitals_audio_ps5_write_s16(data,4096));
    for(int j=0;j<6;j++) {
        ring_drain(out,256);
        if(j) assert(!memcmp(out,data,256*4));
    }
    assert(!ring_deferred(g_rd) && ring_real(g_wr)==4096-6*256);
    assert(orbitals_take_emergency_frames()==192);
    assert(!orbitals_take_device_short_frames());
}
""", encoding="utf-8")
    binary = tmp_path / "recovery"
    subprocess.run([cc, "-std=c11", "-fshort-wchar", "-pthread", "-I", str(ps5),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)
