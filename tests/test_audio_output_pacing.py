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
}
""", encoding="utf-8")
    binary = tmp_path / "recovery"
    subprocess.run([cc, "-std=c11", "-fshort-wchar", "-pthread", "-I", str(ps5),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)
