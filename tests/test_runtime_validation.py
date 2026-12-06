# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate production FrameGen shaders and native audio signal integrity."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("shader", [
    "fg_luma.comp",
    "fg_flow.comp",
    "fg_warp.comp",
])
def test_framegen_spirv_validation(tmp_path, shader):
    compiler = shutil.which("glslang") or shutil.which("glslangValidator")
    validator = shutil.which("spirv-val")
    if not compiler or not validator:
        pytest.skip("GLSL and SPIR-V validation tools required")

    source = ROOT / "ps5" / "shaders" / shader
    binary = tmp_path / (shader + ".spv")

    subprocess.run([
        compiler, "-V", "--target-env", "vulkan1.3",
        "-o", str(binary), str(source),
    ], check=True, timeout=60)

    subprocess.run([
        validator, "--target-env", "vulkan1.3", str(binary),
    ], check=True, timeout=30)


@pytest.fixture(scope="module")
def audio_runner(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("POSIX C compiler required")

    tmp = tmp_path_factory.mktemp("runtime_audio")
    source = tmp / "audio.c"
    source.write_text(r"""
#include <assert.h>
#include <math.h>
#include "orbitals_audio_ps5.c"
#include "audio_limit.h"

int32_t sceAudioOutInit(void) { return 0; }
int32_t sceAudioOutOpen(int32_t u, int32_t t, int32_t i,
                       uint32_t n, uint32_t f, uint32_t p) { return 1; }
int32_t sceAudioOutClose(int32_t h) { return 0; }
int32_t sceAudioOutOutput(int32_t h, const void *p) { return 0; }
int32_t scePthreadSetprio(pthread_t t, int p) { return 0; }
int32_t sceKernelUsleep(uint32_t us) { return 0; }
void orbitals_ps5_klog(const char *s) {}

static int16_t sample(unsigned frame, unsigned channel) {
    unsigned v = (frame * (channel ? 193u : 97u)
                  + channel * 12345u) & 65535u;
    return (int16_t)((int)v - 32768);
}

static void test_continuity(void) {
    enum { total = 48000 * 10 };
    unsigned produced = 0, consumed = 0, grain = 0;
    int16_t in[240 * 2], out[256 * 2];

    while (consumed < total) {
        /* Vary producer lead to exercise irregular delivery and wraparound. */
        unsigned target = 720 + (grain % 7) * 240;

        while (produced < total && ring_avail() < target) {
            for (unsigned i = 0; i < 240; ++i) {
                in[i * 2] = sample(produced + i, 0);
                in[i * 2 + 1] = sample(produced + i, 1);
            }

            assert(orbitals_audio_ps5_write_s16(in, 240) == 0);
            produced += 240;
        }

        assert(ring_avail() >= 256);
        ring_drain(out, 256);

        for (unsigned i = 0; i < 256; ++i) {
            assert(out[i * 2] == sample(consumed + i, 0));
            assert(out[i * 2 + 1] == sample(consumed + i, 1));
        }

        consumed += 256;
        ++grain;
        assert(orbitals_audio_ps5_queued_bytes() ==
               (produced - consumed) * 4);
    }

    assert(produced == total);
    assert(consumed == total);
    assert(ring_avail() == 0);
}

static void test_overflow(void) {
    int16_t in[ORB_AUDIO_RING_CAP * 2];
    int16_t out[ORB_AUDIO_GRAIN * 2];

    for (unsigned i = 0; i < ORB_AUDIO_RING_CAP; ++i) {
        in[i * 2] = sample(i, 0);
        in[i * 2 + 1] = sample(i, 1);
    }

    assert(orbitals_audio_ps5_write_s16(in, ORB_AUDIO_RING_CAP) == 0);
    uint64_t before = atomic_load(&g_wr);

    assert(orbitals_audio_ps5_write_s16(in, 1) == -1);
    assert(atomic_load(&g_wr) == before);
    assert(ring_avail() == ORB_AUDIO_RING_CAP);

    for (unsigned i = 0; i < ORB_AUDIO_RING_CAP; i += ORB_AUDIO_GRAIN) {
        ring_drain(out, ORB_AUDIO_GRAIN);
        assert(memcmp(out, in + 2 * i, sizeof out) == 0);
    }

    assert(ring_avail() == 0);
}

static void test_limiter(void) {
    enum { frames = 240 };
    float pcm[frames * 2];

    for (unsigned i = 0; i < frames; ++i) {
        pcm[2 * i] = 0.1f;
        pcm[2 * i + 1] = -0.2f;
    }

    assert(fabsf(swr_audio_gain(pcm, frames, 1.f) - 1.f) < 1e-6f);

    /* Synthetic simultaneous loud effects and quieter stereo content. */
    pcm[0] = 2.f;
    pcm[1] = -3.f;

    float gain = swr_audio_gain(pcm, frames, 1.f);
    assert(fabsf(gain - 0.95f / 3.f) < 1e-6f);

    for (unsigned i = 0; i < frames * 2; ++i) {
        assert(fabsf(pcm[i] * gain) <= 0.950001f);
    }

    /* Stereo-linked gain preserves the channel ratio. */
    assert(fabsf((pcm[0] * gain) / (pcm[1] * gain)
                 - pcm[0] / pcm[1]) < 1e-6f);

    float initial = gain;
    pcm[0] = 0.1f;
    pcm[1] = -0.2f;

    /* 20 blocks of 240 samples = 100 ms at 48 kHz. */
    for (int i = 0; i < 20; ++i) {
        float next = swr_audio_gain(pcm, frames, gain);
        assert(next >= gain && next <= 1.f);
        gain = next;
    }

    float expected = 1.f - (1.f - initial) * expf(-1.f);
    assert(fabsf(gain - expected) < 1e-5f);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    if (!strcmp(argv[1], "continuity")) test_continuity();
    else if (!strcmp(argv[1], "overflow")) test_overflow();
    else if (!strcmp(argv[1], "limiter")) test_limiter();
    else return 1;
    return 0;
}
""", encoding="utf-8")

    runner = tmp / "audio"
    subprocess.run([
        cc, "-std=c11", "-O2", "-fshort-wchar", "-pthread",
        "-I", str(ROOT / "ps5"),
        "-I", str(ROOT / "third_party/upstream/runtime"),
        str(source), "-lm", "-o", str(runner),
    ], check=True, timeout=60)
    return runner


@pytest.mark.parametrize("scenario", [
    "continuity",
    "overflow",
    "limiter",
])
def test_native_audio_integrity(audio_runner, scenario):
    subprocess.run(
        [str(audio_runner), scenario], check=True, timeout=15
    )
