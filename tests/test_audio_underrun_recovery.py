# SPDX-License-Identifier: GPL-3.0-or-later
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def recovery_probe(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("host C compiler required")
    tmp = tmp_path_factory.mktemp("underrun")
    stage = stage_runtime_sources(DEFAULT_UPSTREAM, tmp / "staged")
    source = tmp / "recovery.c"
    source.write_text(r"""
#include <stdio.h>
#include "audio_queue.h"

static void fill(SwrAudioQueue *q, unsigned frames, float sample) {
    float in[1024 * 2];
    for (unsigned i = 0; i < frames; ++i) {
        in[i * 2] = sample;
        in[i * 2 + 1] = -sample;
    }
    if (swr_aq_push(q, in, frames) != frames) exit(2);
}

int main(int argc, char **argv) {
    const unsigned gap = (unsigned)atoi(argv[1]);
    const int smooth = atoi(argv[2]);
    SwrAudioQueue q;
    float out[240 * 2];
    if (!swr_aq_init(&q, 2048)) return 1;
    q.prime = 32;
    q.reserve = 128;
    fill(&q, 128, 0.8f);
    while (q.count) swr_aq_render(&q, out, 1, smooth);
    for (unsigned i = 0; i < gap; ++i) swr_aq_render(&q, out, 1, smooth);
    if (atoi(argv[3])) {
        float previous = out[0];
        for (int burst = 0; burst < 4; ++burst) {
            fill(&q, 32, (burst & 1) ? 0.75f : -0.75f);
            for (int step = 0; step < 96; ++step) {
                swr_aq_render(&q, out, 1, smooth);
                if (fabsf(out[0] - previous) > 0.02f) return 4;
                previous = out[0];
            }
            if (q.count) return 5;
        }
    }
    const float end = out[0];
    const uint64_t before = q.consumed;
    fill(&q, 1024, -0.5f);
    swr_aq_render(&q, out, 240, smooth);
    float jump = fabsf(out[0] - end);
    for (unsigned i = 0; i < 240; ++i) {
        if (!isfinite(out[i*2]) || fabsf(out[i*2]+out[i*2+1]) > 1e-6f) return 3;
        if (i) jump = fmaxf(jump, fabsf(out[i*2] - out[(i-1)*2]));
    }
    printf("%llu %f %f\n", (unsigned long long)(q.consumed-before), jump, out[478]);
    swr_aq_free(&q);
}
""", encoding="utf-8")
    exe = tmp / "recovery"
    subprocess.run([cc, "-std=c11", "-I", str(stage), str(source), "-lm", "-o", str(exe)], check=True)
    return exe


@pytest.mark.parametrize("gap", [1, 120, 239, 300])
@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("bursts", [0, 1])
def test_refill_advances_audio_without_replaying_the_previous_sample(recovery_probe, gap, smooth, bursts):
    result = subprocess.run([recovery_probe, str(gap), str(smooth), str(bursts)], check=True, capture_output=True, text=True)
    consumed, jump, final = map(float, result.stdout.split())
    assert consumed >= 238  # At least 240 * 0.992, rounded down.
    assert jump < 0.02
    assert final == pytest.approx(-0.5, abs=1e-5)
