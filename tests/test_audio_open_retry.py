import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def audio_runner(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("the staged mixer fixture needs a macOS or Linux C compiler")
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("open_retry")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    fixture = work / "retry.c"
    fixture.write_text(r"""
#include "audio.c"

static u64 now, end, opened[4];
static int attempts, writes, good, stale, sync_only;
static PThreadFn worker;
volatile int g_quit;

void pm_init(PMutex *m) {}
void pm_lock(PMutex *m) {}
void pm_unlock(PMutex *m) {}
void logf_(int level, const char *fmt, ...) {}
void plat_thread_high_priority(void) {}
u64 plat_ns(void) { return now; }
int plat_thread(PThreadFn fn, void *arg, size_t stack) {
    if (sync_only) return -1;
    worker = fn;
    return 0;
}
int orbitals_audio_ps5_open(void) {
    if (attempts < 4) opened[attempts] = now;
    return ++attempts >= 3;
}
void orbitals_audio_ps5_close(void) {}
uint32_t orbitals_audio_ps5_queued_bytes(void) { return 0; }
uint64_t orbitals_audio_ps5_requested_frames(void){ return 0; }
uint32_t orbitals_audio_ps5_pcm_frames(void) { return 0; }
int orbitals_audio_ps5_pad(uint32_t frames) { abort(); }
int orbitals_audio_ps5_reclaim(uint32_t frames) { return 0; }
int orbitals_audio_ps5_defer(uint32_t minimum) { return 0; }
int orbitals_audio_ps5_write_bridge(const int16_t *p, uint32_t n) { abort(); }
int orbitals_audio_ps5_write_s16(const int16_t *pcm, uint32_t frames) {
    ++writes;
    for (unsigned i = 0; i < frames * 2; ++i) {
        good |= pcm[i] > 0;
        stale |= pcm[i] < 0;
    }
    return 0;
}

static void submit(void) {
    float block[SWR_AUDIO_FRAMES * 2];
    float sample = now < 1000000000ULL ? -0.25f : 0.25f;
    for (unsigned i = 0; i < SWR_AUDIO_FRAMES * 2; ++i) block[i] = sample;
    swr_audio_submit_at(block, SWR_AUDIO_FRAMES, now);
}
void plat_sleep_ns(i64 ns) {
    now += ns;
    if (now % 5000000 == 0) submit();
    if (now >= end) g_quit = 1;
}
int main(int argc, char **argv) {
    sync_only = atoi(argv[1]);
    end = atoi(argv[2]) ? 1000000000ULL : 2200000000ULL;
    if (argc == 5) {
        orbitals_audio_buffer_option(argv[3]);
        orbitals_audio_dialogue_option(argv[4]);
    }
    swr_audio_init();
    if (argc == 5) {
        /* The device can run for a while before the first OpenStream. */
        float block[SWR_AUDIO_FRAMES * 2] = {0};
        for (int i = 0; i < 100; ++i) render_sources(block, 0);
        swr_audio_set_low_latency(1);
        swr_aq_push(&output_queue, block, SWR_AUDIO_FRAMES);
        render_sources(block, 0);
        /* Neither a second stream nor a live reload should restart priming. */
        orbitals_audio_buffer_option("40");
        orbitals_audio_dialogue_option("0");
        swr_audio_set_low_latency(1);
        printf("%u %u %d %d\n", output_queue.prime, output_queue.waiting,
               output_queue.primed, orbitals_audio_dialogue_enabled());
        g_quit = 1;
        worker(NULL);
        return 0;
    }
    if (!orbitals_audio_dialogue_enabled() || output_queue.buffer_frames != 160*48u) return 9;
    if (worker) {
        worker(NULL);
    } else {
        for (now = 0; now < end; now += 5000000) submit();
    }
    printf("%d %d %d %d\n", attempts, writes, good, stale);
    if (end == 1000000000ULL) {
        g_quit = 1;
        submit();
        return attempts != 1 || writes;
    }
    return attempts != 3 || opened[0] != 0 || opened[1] != 1000000000ULL ||
           opened[2] != 2000000000ULL || !writes || !good || stale ||
           (!sync_only && !worker);
}
""", encoding="utf-8")
    runner = work / "retry"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", staged, "-I", root / "ps5", "-I",
                    DEFAULT_UPSTREAM / "runtime", fixture, "-lm", "-o", runner], check=True)
    return runner


@pytest.mark.parametrize("synchronous", [False, True])
@pytest.mark.parametrize("stop_before_retry", [False, True])
def test_playback_recovers_after_port_open_fails(audio_runner, synchronous, stop_before_retry):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SWR_AUDIO_")}
    subprocess.run([audio_runner, str(int(synchronous)), str(int(stop_before_retry))], cwd=audio_runner.parent,
                   env=env, check=True, timeout=5)


@pytest.mark.parametrize("delay,focus", [(90, 1), (40, 0), (300, 1), (90, 2)])
def test_first_stream_after_idle_gets_its_full_reserve(audio_runner, delay, focus):
    raw = subprocess.check_output([audio_runner, "0", "0", str(delay), str(focus)],
                                  text=True, timeout=5)
    assert list(map(int, raw.split())) == [delay * 48, 240, 0, focus]


def test_alternate_mixer_keeps_its_open_policy(tmp_path):
    upstream = tmp_path / "upstream"
    runtime = shutil.copytree(DEFAULT_UPSTREAM / "runtime", upstream / "runtime")
    audio = runtime / "audio.c"
    source = audio.read_text()
    guard = "if(!host_tried){ host_tried=1; host_ready=host_open(); }"
    assert source.count(guard) == 1
    alternate_guard = guard.replace("!host_tried", "host_tried == 0")
    audio.write_text(source.replace(guard, alternate_guard))
    staged = (stage_runtime_sources(upstream, tmp_path / "staged") / "audio.c").read_text()
    assert alternate_guard in staged
    assert "static int host_ready,host_tried;" in staged
    assert "if(host_ready && swr_aq_init(" in staged
    assert "static u64 retry_at;" not in staged
