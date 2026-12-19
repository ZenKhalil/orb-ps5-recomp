"""Measure delivery of a short stereo burst after a complete mixer underrun."""
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def burst_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    tmp = tmp_path_factory.mktemp("burst")
    stage = stage_runtime_sources(DEFAULT_UPSTREAM, tmp / "staged")
    audio = (stage / "audio.c").read_text()
    start = audio.index("void swr_audio_set_low_latency(")
    (tmp / "mode.inc").write_text(audio[start:audio.index("void swr_audio_submit_at(", start)])
    source = tmp / "burst.c"
    source.write_text(r"""
#include <stdio.h>
#include "audio_queue.h"
static SwrAudioQueue output_queue;
static uint64_t audio_small_writer;
/* These isolated queue tests exercise the original adaptive mode. */
static int audio_native_rate(void){ return 0; }
#define pm_lock(x) ((void)0)
#define pm_unlock(x) ((void)0)
#include "mode.inc"
int main(int argc, char **argv) {
    SwrAudioQueue *q = &output_queue;
    float input[7680] = {0}, out[2];
    unsigned prime = atoi(argv[1]), burst = atoi(argv[2]);
    int smooth = atoi(argv[3]);
    if (!swr_aq_init(q, 48000)) return 1;
    swr_audio_set_low_latency(1);
    if (prime != 960) swr_audio_set_low_latency(0);
    unsigned initial = argc > 4 ? atoi(argv[4]) : prime;
    if (initial > 3840 || swr_aq_push(q, input, initial) != initial) return 4;
    do { swr_aq_render(q, out, 1, smooth); } while (q->primed || q->count);
    for (unsigned i = 0; i < burst; i++) {
        input[2*i] = 0.5f;
        input[2*i+1] = -0.5f;
    }
    swr_aq_push(q, input, burst);
    for (unsigned i = 1; i <= 10000; i++) {
        swr_aq_render(q, out, 1, smooth);
        if (out[0] > 0) {
            if (out[0] != -out[1]) return 2;
            printf("%u\n", i);
            swr_aq_free(q);
            return 0;
        }
    }
    return 3;
}
""")
    exe = tmp / "burst"
    subprocess.run([cc, "-std=c11", "-I", stage, source, "-lm", "-o", exe], check=True)
    return exe


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("prime,burst,expected", [
    (960, 240, 960), (960, 959, 960), (960, 960, 1),
    (2400, 240, 9600), (2400, 2400, 1),
])
def test_first_audible_frame_after_starvation(burst_probe, prime, burst, expected, smooth):
    result = subprocess.check_output([burst_probe, str(prime), str(burst), str(smooth)], text=True, timeout=5)
    assert int(result) == expected


@pytest.mark.parametrize("smooth", [0, 1])
@pytest.mark.parametrize("initial", [2880, 3120, 3840])
def test_established_stream_resumes_on_first_short_packet(burst_probe, smooth, initial):
    # After 60–80 ms of queued speech and a complete fade, adding another
    # 20 ms startup wait to a short refill would interrupt the next word.
    result = subprocess.check_output(
        [burst_probe, "960", "240", str(smooth), str(initial)], text=True, timeout=5
    )
    assert int(result) == 1
