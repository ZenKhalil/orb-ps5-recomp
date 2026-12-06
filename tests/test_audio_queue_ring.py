# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare PS5 playback queue traversal with a modulo-based reference."""

import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import (
    DEFAULT_UPSTREAM,
    stage_runtime_sources,
)


def test_playback_queue_matches_reference(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    stage = stage_runtime_sources(
        DEFAULT_UPSTREAM, tmp_path / "staged"
    )

    source = tmp_path / "queue.c"
    source.write_text(r"""
#include <assert.h>
#include "audio_queue.h"

static uint32_t rng = 123456789u;

static uint32_t next_random(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static void check_capacity(unsigned cap) {
    SwrAudioQueue q;
    assert(swr_aq_init(&q, cap));

    float *reference = calloc(cap * 2, sizeof(float));
    assert(reference);

    unsigned head = 0, count = 0;
    uint64_t accepted = 0, consumed = 0;

    for (unsigned step = 0; step < 10000; ++step) {
        if (next_random() % 3 != 0) {
            float input[512 * 2];
            unsigned frames = next_random() % 513;

            for (unsigned i = 0; i < frames * 2; ++i) {
                uint32_t v = next_random();

                if (v % 127 == 0) input[i] = NAN;
                else if (v % 131 == 0) input[i] = INFINITY;
                else if (v % 137 == 0) input[i] = -INFINITY;
                else input[i] = ((int)(v % 2001) - 1000) / 1000.f;
            }

            unsigned take = cap - count;
            if (take > frames) take = frames;

            for (unsigned i = 0; i < take; ++i) {
                unsigned at = (head + count + i) % cap;

                for (unsigned ch = 0; ch < 2; ++ch) {
                    float x = input[i * 2 + ch];

                    reference[at * 2 + ch] =
                        isfinite(x) ? x : 0.f;
                }
            }

            assert(swr_aq_push(&q, input, frames) == take);

            count += take;
            accepted += take;
        } else {
            unsigned frames = next_random() % 1025;

            while (count && frames--) {
                swr_aq_pop(&q);

                assert(q.previous[0] == reference[head * 2]);
                assert(q.previous[1] == reference[head * 2 + 1]);

                head = (head + 1) % cap;
                --count;
                ++consumed;
            }
        }

        assert(q.count == count);
        assert(q.head == head);
        assert(q.accepted == accepted);
        assert(q.consumed == consumed);
        assert(q.count <= cap);
        assert(accepted - consumed == count);
    }

    assert(memcmp(q.pcm, reference,
                  cap * 2 * sizeof(float)) == 0);

    free(reference);
    swr_aq_free(&q);
}

int main(void) {
    const unsigned caps[] = {
        1, 2, 7, 31, 240, 257, 960, 48000
    };

    for (unsigned i = 0; i < sizeof caps / sizeof caps[0]; ++i)
        check_capacity(caps[i]);

    return 0;
}
""", encoding="utf-8")

    runner = tmp_path / "queue"

    subprocess.run([
        cc, "-std=c11", "-O2",
        "-I", str(stage), str(source),
        "-lm", "-o", str(runner),
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=30)
