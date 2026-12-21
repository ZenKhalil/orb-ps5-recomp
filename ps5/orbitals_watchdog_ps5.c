/*
 * orbitals-ps5-recomp — Golden Rule autonomous PS5 watchdog:
 *   - /data/orbitals-ps5/exit.flag (100 ms poll -> clean _exit(0))
 *   - /data/orbitals-ps5/snap.flag (triggers dm_gfx_shot_at(/data/orbitals-ps5/logs/snap.png))
 *   - Periodic DMEM + FMEM + FPS telemetry to /data/orbitals-ps5/logs/orbitals_ps5.log
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "orbitals_plat_ps5.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

extern void dm_gfx_shot_at(const char *path) __attribute__((weak));
extern void orbitals_ps5_sample_hot_chunks(const char *out_path, int duration_ms) __attribute__((weak));
extern int32_t sceKernelUsleep(uint32_t microseconds);
extern uint64_t plat_now_ns(void);
extern void orbitals_take_mixer_stats(uint64_t *late_ns, uint64_t *empty);
extern void orbitals_take_supply_stats(uint64_t *longest, uint64_t *recovered);
extern uint64_t orbitals_take_rebuffers(void);
extern void orbitals_audio_depth_ms(unsigned *mixer, unsigned *device);
extern uint64_t orbitals_take_worker_lateness(void);
extern uint64_t orbitals_take_wake_lateness(void);
extern void orbitals_take_writer_cpu(uint64_t*,uint64_t*,uint64_t*);
extern void orbitals_take_writer_blocks(uint64_t*,uint64_t*);
extern void orbitals_take_writer_stats(uint64_t*,uint64_t*,uint64_t*,uint64_t*,uint64_t*);
extern void orbitals_worker_stats(unsigned *active, unsigned *total);
extern void orbitals_take_mix_stats(uint32_t *channels, uint32_t *gain, uint32_t *debt,
                                    uint64_t *energy, uint64_t *mid, uint64_t *slow, uint32_t *focus);
extern void orbitals_take_delivery_stats(uint64_t *supplied, uint64_t *offered);
extern uint64_t orbitals_take_helper_tasks(void);
extern void orbitals_take_codec_stats(uint64_t *tasks, uint64_t *peak_ns);
extern void orbitals_take_input_stats(uint64_t *gap, uint64_t *writes, uint64_t *busy,
                                      uint32_t *packet, uint32_t *capacity);
extern uint64_t orbitals_take_device_short_frames(void);
extern uint64_t orbitals_take_emergency_frames(void);

static _Atomic uint64_t g_frame_count = 0;
static _Atomic int g_started = 0;
static pthread_t g_wd_thread;

void orbitals_ps5_watchdog_note_frame(uint64_t frame_count) {
    atomic_store_explicit(&g_frame_count, frame_count, memory_order_relaxed);
}

static void *watchdog_main(void *arg) {
    (void)arg;
    uint64_t prev_ns = plat_now_ns();
    uint64_t prev_frames = atomic_load_explicit(&g_frame_count, memory_order_relaxed);

    for (;;) {
        /* 1. Clean remote shutdown (Golden Rule 3.2) */
        if (access(ORBITALS_PS5_EXIT_FLAG, F_OK) == 0) {
            (void)unlink(ORBITALS_PS5_EXIT_FLAG);
            orbitals_ps5_klog("[orbitals-ps5] exit.flag detected — exiting cleanly\n");
            fflush(NULL);
            _exit(0);
        }

        /* 2. Live swapchain screenshot (Golden Rule 3.5) */
        if (access(ORBITALS_PS5_SNAP_FLAG, F_OK) == 0) {
            (void)unlink(ORBITALS_PS5_SNAP_FLAG);
            if (dm_gfx_shot_at != NULL) {
                dm_gfx_shot_at(ORBITALS_PS5_SNAP_PATH);
                orbitals_ps5_klog("[orbitals-ps5] snap.flag -> requested " ORBITALS_PS5_SNAP_PATH "\n");
            } else {
                orbitals_ps5_klog("[orbitals-ps5] snap.flag -> dm_gfx_shot_at unavailable\n");
            }
        }

        /* 2b. On-demand lock-free guest CPU hot-chunk profiler (prof.flag) */
        if (access(ORBITALS_PS5_DATA_ROOT "/prof.flag", F_OK) == 0) {
            (void)unlink(ORBITALS_PS5_DATA_ROOT "/prof.flag");
            if (orbitals_ps5_sample_hot_chunks != NULL) {
                orbitals_ps5_klog("[orbitals-ps5] prof.flag -> sampling active guest threads for 12s...\n");
                orbitals_ps5_sample_hot_chunks(ORBITALS_PS5_LOGS_DIR "/profile_ps5.txt", 12000);
                orbitals_ps5_klog("[orbitals-ps5] prof.flag -> wrote " ORBITALS_PS5_LOGS_DIR "/profile_ps5.txt\n");
            }
        }

        /* 3. Measure the full interval, including time spent handling flags. */
        uint64_t cur_ns = plat_now_ns();
        if (cur_ns >= prev_ns + 5000000000ULL) {
            uint64_t cur_frames = atomic_load_explicit(&g_frame_count, memory_order_relaxed);
            uint64_t interval_ms = (cur_ns - prev_ns) / 1000000;
            double fps = (double)(cur_frames - prev_frames) * 1e9 / (double)(cur_ns - prev_ns);
            prev_ns = cur_ns;
            prev_frames = cur_frames;

            OrbitalsPs5Arena ar;
            if (orbitals_mem_query_arena(&ar)) {
                uint64_t mixer_late, empty, longest, recovered;
                orbitals_take_mixer_stats(&mixer_late, &empty);
                orbitals_take_supply_stats(&longest, &recovered);
                uint64_t supplied, offered;
                orbitals_take_delivery_stats(&supplied, &offered);
                unsigned mixer_ms, device_ms;
                orbitals_audio_depth_ms(&mixer_ms, &device_ms);
                uint64_t gap, writes, busy;
                uint32_t packet, capacity;
                orbitals_take_input_stats(&gap, &writes, &busy, &packet, &capacity);
                uint64_t tasks, codec_ns;
                orbitals_take_codec_stats(&tasks, &codec_ns);
                uint32_t channels, gain, debt, focus;
                uint64_t energy, mid, slow;
                orbitals_take_mix_stats(&channels, &gain, &debt, &energy, &mid, &slow, &focus);
                unsigned workers, promotions;
                orbitals_worker_stats(&workers,&promotions);
                uint64_t cycles, outside, wait, over, over_10050;
                orbitals_take_writer_stats(&cycles,&outside,&wait,&over,&over_10050);
                uint64_t blocked, crossing;
                orbitals_take_writer_blocks(&blocked,&crossing);
                uint64_t cpu_cycles, cpu_ns, cpu_over;
                orbitals_take_writer_cpu(&cpu_cycles,&cpu_ns,&cpu_over);
                char buf[1664];
                snprintf(
                    buf, sizeof buf,
                    "[orbitals-ps5] telemetry frames=%llu fps=%.1f dmem_free=%lluMiB fmem_free=%lluMiB floor_ok=%d"
                    " mix_late_us=%llu empty_ticks=%llu worker_late_us=%llu short_frames=%llu"
                    " primary_empty_run=%llu retry_frames=%llu rebuffers=%llu emergency_frames=%llu mixer_ms=%u device_ms=%u"
                    " interval_ms=%llu primary_frames=%llu offer_frames=%llu wake_late_us=%llu"
                    " input_gap_us=%llu cursor_updates=%llu busy_offers=%llu packet_frames=%u ring_frames=%u"
                    " codec_tasks=%llu codec_batch_us=%llu helper_tasks=%llu"
                    " primary_channels=%u gain_pct=%u peak_debt_frames=%u slow_512=%llu"
                    " power_ppm=%llu mid_power_ppm=%llu focus_mode=%u audio_workers=%u audio_promotions=%u"
                    " writer_cycles=%llu writer_outside_us=%llu writer_wait_us=%llu writer_over_10290=%llu writer_over_10050=%llu"
                    " writer_block_us=%llu writer_block_crossings=%llu"
                    " writer_cpu_cycles=%llu writer_cpu_us=%llu writer_cpu_over_10050=%llu\n",
                    (unsigned long long)cur_frames,
                    fps,
                    (unsigned long long)(ar.dmem_free_bytes >> 20),
                    (unsigned long long)(ar.fmem_free_bytes >> 20),
                    ar.floor_ok,
                    (unsigned long long)(mixer_late / 1000),
                    (unsigned long long)empty,
                    (unsigned long long)(orbitals_take_worker_lateness() / 1000),
                    (unsigned long long)orbitals_take_device_short_frames(),
                    (unsigned long long)longest,
                    (unsigned long long)recovered,
                    (unsigned long long)orbitals_take_rebuffers(),
                    (unsigned long long)orbitals_take_emergency_frames(), mixer_ms, device_ms,
                    (unsigned long long)interval_ms, (unsigned long long)supplied,
                    (unsigned long long)offered, (unsigned long long)(orbitals_take_wake_lateness() / 1000),
                    (unsigned long long)(gap / 1000), (unsigned long long)writes,
                    (unsigned long long)busy, packet, capacity,
                    (unsigned long long)tasks, (unsigned long long)(codec_ns / 1000),
                    (unsigned long long)orbitals_take_helper_tasks(), channels, gain, debt,
                    (unsigned long long)slow, (unsigned long long)(supplied ? energy / supplied : 0),
                    (unsigned long long)(supplied ? mid / supplied : 0), focus, workers, promotions,
                    (unsigned long long)cycles, (unsigned long long)(outside / 1000),
                    (unsigned long long)(wait / 1000), (unsigned long long)over, (unsigned long long)over_10050,
                    (unsigned long long)(blocked / 1000), (unsigned long long)crossing,
                    (unsigned long long)cpu_cycles, (unsigned long long)(cpu_ns / 1000), (unsigned long long)cpu_over
                );
                orbitals_ps5_klog(buf);
            }
        }

        (void)sceKernelUsleep(100000u); /* 100 ms */
    }
    return NULL;
}

void orbitals_ps5_watchdog_start(void) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_started, &expected, 1)) return;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, ORBITALS_PS5_MIN_STACK_B);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    (void)pthread_create(&g_wd_thread, &attr, watchdog_main, NULL);
    pthread_attr_destroy(&attr);
}
