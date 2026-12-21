# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_watchdog_fps_accounts_for_delayed_polls_and_profiling(tmp_path):
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("a POSIX host C compiler is required")

    source = tmp_path / "watchdog.c"
    source.write_text(r"""
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int reports, profiles;
static uint64_t elapsed_ms;
static jmp_buf done;

static int flag_present(const char *path, int mode) {
    return reports == 1 && !profiles && strstr(path, "/prof.flag") ? 0 : -1;
}
static int remove_flag(const char *path) { return 0; }
#define access flag_present
#define unlink remove_flag
#include "orbitals_watchdog_ps5.c"

void dm_gfx_shot_at(const char *path) {}
void orbitals_take_mixer_stats(uint64_t *late, uint64_t *empty) {
    *late = 7821999;
    *empty = 13;
}
uint64_t orbitals_take_wake_lateness(void) { return 600999; }
void orbitals_take_writer_cpu(uint64_t *a,uint64_t *b,uint64_t *c){ *a=3; *b=24234567; *c=1; }
void orbitals_take_writer_blocks(uint64_t *a,uint64_t *b){ *a=1234000; *b=1; }
void orbitals_take_writer_stats(uint64_t *a,uint64_t *b,uint64_t *c,uint64_t *d,uint64_t *e){
    *e=2; *a=3; *b=30001000; *c=5000000; *d=1;
}
void orbitals_worker_stats(unsigned *a,unsigned *t){ *a=2; *t=4; }
void orbitals_take_mix_stats(uint32_t *ch, uint32_t *gain, uint32_t *debt,
                             uint64_t *energy, uint64_t *mid, uint64_t *slow, uint32_t *focus) {
    *focus=2;
    *ch=2; *gain=90; *debt=1536; *energy=2400000000ull; *mid=1200000000ull; *slow=12;
}
void orbitals_take_delivery_stats(uint64_t *supplied, uint64_t *offered) {
    *supplied = 240000;
    *offered = 1536;
}
uint64_t orbitals_take_helper_tasks(void) { return 100; }
void orbitals_take_codec_stats(uint64_t *tasks, uint64_t *peak_ns) {
    *tasks = 280; *peak_ns = 10123999;
}
void orbitals_take_input_stats(uint64_t *gap, uint64_t *writes, uint64_t *busy,
                               uint32_t *packet, uint32_t *capacity) {
    *gap = 130000999; *writes = 468; *busy = 3; *packet = 512; *capacity = 1536;
}
uint64_t orbitals_take_worker_lateness(void) { return 12345678; }
void orbitals_take_supply_stats(uint64_t *longest, uint64_t *recovered) {
    *longest = 9;
    *recovered = 512;
}
void orbitals_audio_depth_ms(unsigned *mixer, unsigned *device) { *mixer = 120; *device = 38; }
uint64_t orbitals_take_rebuffers(void) { return 2; }
uint64_t orbitals_take_device_short_frames(void) { return 128; }
uint64_t orbitals_take_emergency_frames(void) { return 33; }
uint64_t plat_now_ns(void) { return (elapsed_ms + 1000) * 1000000; }

static void advance(unsigned ms) {
    elapsed_ms += ms;
    orbitals_ps5_watchdog_note_frame(3000 + elapsed_ms * 60 / 1000);
}
int32_t sceKernelUsleep(uint32_t us) {
    if (us != 100000) abort();
    advance(150);  /* Simulate a delayed 100 ms poll. */
    return 0;
}
void orbitals_ps5_sample_hot_chunks(const char *path, int ms) {
    if (++profiles != 1 || ms != 12000) abort();
    advance(ms);
}
int orbitals_mem_query_arena(OrbitalsPs5Arena *ar) {
    *ar = (OrbitalsPs5Arena){0};
    return 1;
}
void orbitals_ps5_klog(const char *message) {
    unsigned long long frames;
    double fps;
    if (sscanf(message, "[orbitals-ps5] telemetry frames=%llu fps=%lf", &frames, &fps) == 2) {
        if (!strstr(message, " mix_late_us=7821 empty_ticks=13 worker_late_us=12345 short_frames=128"
                             " primary_empty_run=9 retry_frames=512 rebuffers=2 emergency_frames=33 mixer_ms=120 device_ms=38 ")) abort();
        if (!strstr(message, reports ? "interval_ms=12150 " : "interval_ms=5100 ")) abort();
        if (!strstr(message, "primary_frames=240000 offer_frames=1536 wake_late_us=600 "
                             "input_gap_us=130000 cursor_updates=468 busy_offers=3 packet_frames=512 ring_frames=1536 "
                             "codec_tasks=280 codec_batch_us=10123 helper_tasks=100 "
                             "primary_channels=2 gain_pct=90 peak_debt_frames=1536 slow_512=12 "
                             "power_ppm=10000 mid_power_ppm=5000 focus_mode=2 audio_workers=2 audio_promotions=4 writer_cycles=3 writer_outside_us=30001 writer_wait_us=5000 writer_over_10290=1 writer_over_10050=2 writer_block_us=1234 writer_block_crossings=1 writer_cpu_cycles=3 writer_cpu_us=24234 writer_cpu_over_10050=1\n")) abort();
        printf("%llu %.1f\n", frames, fps);
        if (++reports == 2) longjmp(done, 1);
    }
}
int main(void) {
    advance(0);  /* Frames presented before the watchdog started. */
    if (!setjmp(done)) watchdog_main(NULL);
    return profiles != 1;
}
""", encoding="utf-8")
    binary = tmp_path / "watchdog"
    ps5 = Path(__file__).resolve().parents[1] / "ps5"
    subprocess.run([cc, "-std=c11", "-fshort-wchar", "-pthread", "-I", ps5, source, "-o", binary], check=True)
    lines = subprocess.check_output([binary], text=True, timeout=5).splitlines()
    first, second = (line.split() for line in lines)
    assert int(second[0]) - int(first[0]) >= 12 * 60
    assert [float(first[1]), float(second[1])] == [60.0, 60.0]

def test_runtime_identifies_the_packaged_builder(tmp_path):
    from scripts.build_orbitals_ps5 import runtime_release

    version = tmp_path / "builder" / "preview-version.txt"
    assert runtime_release(tmp_path) == "ps5-source"
    version.parent.mkdir()
    version.write_text("0.3.30\n")
    assert runtime_release(tmp_path) == "ps5-builder-0.3.30"
    version.write_text('0.3.30" -DOTHER')
    with pytest.raises(ValueError):
        runtime_release(tmp_path)
