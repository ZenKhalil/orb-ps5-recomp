/*
 * orbitals-ps5-recomp — PS5 libSceAudioOut 48 kHz stereo S16 240<->256 ring backend.
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "orbitals_plat_ps5.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int32_t sceAudioOutInit(void);
extern int32_t sceAudioOutOpen(
    int32_t user_id, int32_t type, int32_t index,
    uint32_t len, uint32_t freq, uint32_t param
);
extern int32_t sceAudioOutOutput(int32_t handle, const void *ptr);
extern int32_t sceAudioOutClose(int32_t handle);
extern int32_t sceKernelUsleep(uint32_t microseconds);
extern int32_t scePthreadSetprio(pthread_t thread, int prio);

enum {
    ORB_AUDIO_RING_CAP = 8192u,
    ORB_AUDIO_RING_MASK = ORB_AUDIO_RING_CAP - 1u,
    ORB_AUDIO_PRIME_FRAMES = 512u,
    ORB_AUDIO_RECOVERY_FRAMES = 48u, /* 1 ms at 48 kHz */
    ORB_AUDIO_HOLD_FRAMES = 240u, /* 5 ms, the mixer fade interval */
    ORB_AUDIO_FREQ = 48000u,
    ORB_AUDIO_FAILURE_LIMIT = 8u, /* tolerate short interruptions (~43 ms) */
    ORB_AUDIO_RETRY_GRAINS = (ORB_AUDIO_FREQ + ORB_AUDIO_GRAIN - 1u) / ORB_AUDIO_GRAIN
};

static int16_t g_ring[ORB_AUDIO_RING_CAP * 2u];
/* Publish PCM and retire its replaceable tail in one operation. A drain
   racing a new write must retry before it can claim an emergency fade.
   Low 52 bits count real frames, high 12 hold at most seven grains. */
enum { ORB_AUDIO_CURSOR_BITS = 52 };
#define ORB_AUDIO_CURSOR_MASK ((UINT64_C(1) << ORB_AUDIO_CURSOR_BITS) - 1)
_Static_assert(7u * ORB_AUDIO_GRAIN < (1u << (64 - ORB_AUDIO_CURSOR_BITS)), "device tail fits");
static _Atomic uint64_t g_wr = 0;

static uint64_t ring_cursor(uint64_t state) { return state & ORB_AUDIO_CURSOR_MASK; }
static uint32_t ring_deferred(uint64_t state) { return (uint32_t)(state >> ORB_AUDIO_CURSOR_BITS); }
static uint64_t ring_state(uint64_t wr, uint32_t tail) {
    return ring_cursor(wr) | ((uint64_t)tail << ORB_AUDIO_CURSOR_BITS);
}
static _Atomic uint64_t g_rd = 0;
/* An empty mixer may run several packets ahead of the device. Leave its
   silence at the tail so a late packet can still meet its playback time.
   The PCM cursors always refer to real writes, even for digital silence. */
static _Atomic uint32_t g_padding = 0;
/* A short buffered packet may still be completed before its deadline.
   Each emergency frame covers one read only if the worker was descheduled
   and the real PCM has run out. Count those separately from mixer padding. */
static _Atomic uint64_t g_emergency_frames = 0;

uint64_t orbitals_take_emergency_frames(void) {
    return atomic_exchange_explicit(&g_emergency_frames, 0, memory_order_relaxed);
}

static _Atomic int g_stop = 0;
static _Atomic int g_primed = 0;
static _Atomic uint64_t g_short_frames = 0;

uint64_t orbitals_take_device_short_frames(void) {
    return atomic_exchange_explicit(&g_short_frames, 0, memory_order_relaxed);
}

static int16_t g_last_l = 0;
static int16_t g_last_r = 0;
static int16_t g_fade_from[2];
static uint32_t g_fade_remaining;
static uint32_t g_fade_length = ORB_AUDIO_RECOVERY_FRAMES;
static uint32_t g_held;
static int16_t g_hold_from[2];
static int32_t g_handle = -1;
static pthread_t g_thread;
static int g_has_thread = 0;
static int g_inited = 0;

static uint32_t ring_real(uint64_t state) {
    uint64_t rd = atomic_load_explicit(&g_rd, memory_order_acquire);
    uint64_t d = ring_cursor(state - rd);
    return d > ORB_AUDIO_RING_CAP ? 0u : (uint32_t)d;
}

uint32_t orbitals_audio_ps5_pcm_frames(void) {
    return ring_real(atomic_load_explicit(&g_wr, memory_order_acquire));
}

static uint32_t ring_avail(void) {
    uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
    uint32_t d = ring_real(state) + ring_deferred(state);
    d += atomic_load_explicit(&g_padding, memory_order_acquire);
    return d > ORB_AUDIO_RING_CAP ? ORB_AUDIO_RING_CAP : (uint32_t)d;
}

/* One writer owns the ring at a time. New PCM replaces the tail if
   it arrives in smaller pieces than a device read. */
int orbitals_audio_ps5_defer(uint32_t minimum) {
    uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
    uint32_t real = ring_real(state);
    if (!real || real < minimum || atomic_load_explicit(&g_padding, memory_order_acquire))
        return 0;
    if (real >= 7u * ORB_AUDIO_GRAIN) return 1;
    uint64_t next = ring_state(state, 7u * ORB_AUDIO_GRAIN - real);
    return state == next || atomic_compare_exchange_strong_explicit(
        &g_wr, &state, next, memory_order_acq_rel, memory_order_acquire);
}

static void ring_hold(int16_t *out, uint32_t start, uint32_t frames) {
    if (!g_held) {
        g_hold_from[0] = g_last_l;
        g_hold_from[1] = g_last_r;
    }
    for (uint32_t i = start; i < frames; ++i) {
        if (g_held < ORB_AUDIO_HOLD_FRAMES) ++g_held;
        int weight = (int)(ORB_AUDIO_HOLD_FRAMES - g_held);
        for (unsigned ch = 0; ch < 2; ++ch)
            out[i * 2u + ch] = (int16_t)((int)g_hold_from[ch] * weight / (int)ORB_AUDIO_HOLD_FRAMES);
    }
    g_last_l = g_fade_from[0] = out[(frames - 1u) * 2u];
    g_last_r = g_fade_from[1] = out[(frames - 1u) * 2u + 1u];
    g_fade_remaining = g_fade_length = ORB_AUDIO_HOLD_FRAMES;
    atomic_fetch_add_explicit(&g_emergency_frames, frames - start, memory_order_relaxed);
}

static void ring_decay(int16_t *out, uint32_t start, uint32_t frames) {
    g_held = 0;
    int16_t l = g_last_l;
    int16_t r = g_last_r;
    for (uint32_t i = start; i < frames; i++) {
        l = (int16_t)(((int32_t)l * 246) / 256);
        r = (int16_t)(((int32_t)r * 246) / 256);
        out[i * 2u] = l;
        out[i * 2u + 1u] = r;
    }
    g_last_l = l;
    g_last_r = r;
    g_fade_from[0] = l;
    g_fade_from[1] = r;
    g_fade_remaining = g_fade_length = ORB_AUDIO_RECOVERY_FRAMES;
}

/* The same tail length can recur after a refill. Match the PCM cursor
   too, otherwise a stale read can overwrite freshly published sound. */
static int ring_claim_hold(uint64_t state, uint32_t frames) {
    uint64_t next = ring_state(state, ring_deferred(state) - frames);
    return atomic_compare_exchange_strong_explicit(
        &g_wr, &state, next, memory_order_acq_rel, memory_order_acquire);
}

static void ring_drain(int16_t *out, uint32_t frames) {
    uint64_t rd = atomic_load_explicit(&g_rd, memory_order_relaxed);
    uint32_t take, pad, hold;
    for (;;) {
        uint32_t pending = atomic_load_explicit(&g_padding, memory_order_acquire);
        uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
        uint32_t deferred = ring_deferred(state);
        uint64_t avail = ring_cursor(state - rd);
        if (!atomic_load_explicit(&g_primed, memory_order_relaxed)) {
            if (avail + pending < ORB_AUDIO_PRIME_FRAMES) {
                ring_decay(out, 0u, frames);
                return;
            }
            atomic_store_explicit(&g_primed, 1, memory_order_relaxed);
        }
        take = avail > frames ? frames : (uint32_t)avail;
        pad = frames - take;
        if (pad > pending) pad = pending;
        /* If the producer replaced padding, read its new PCM cursor. */
        hold = 0;
        if (pad) {
            if (!atomic_compare_exchange_strong_explicit(&g_padding, &pending,
                    pending - pad, memory_order_acq_rel, memory_order_acquire)) continue;
        } else if (take < frames && deferred) {
            hold = frames - take;
            if (hold > deferred) hold = deferred;
            if (!ring_claim_hold(state, hold)) continue;
        }
        break;
    }
    if (take > 0) {
        g_held = 0;
        uint32_t start = (uint32_t)(rd & ORB_AUDIO_RING_MASK);
        uint32_t first = ORB_AUDIO_RING_CAP - start;
        if (first > take) first = take;
        memcpy(out, &g_ring[start * 2u], (size_t)first * 4u);
        if (take > first) {
            memcpy(&out[first * 2u], &g_ring[0], (size_t)(take - first) * 4u);
        }
        atomic_store_explicit(&g_rd, ring_cursor(rd + take), memory_order_release);
        for (uint32_t i = 0; i < take && g_fade_remaining; ++i) {
            int held = (int)--g_fade_remaining;
            int live = (int)g_fade_length - held;
            for (unsigned ch = 0; ch < 2; ++ch) {
                unsigned at = i * 2u + ch;
                out[at] = (int16_t)((held * g_fade_from[ch] + live * out[at]) /
                                    (int)g_fade_length);
            }
        }
        g_last_l = out[(take - 1u) * 2u];
        g_last_r = out[(take - 1u) * 2u + 1u];
    }
    if (pad) {
        ring_decay(out, take, take + pad);
        take += pad;
    }
    if (hold) {
        ring_hold(out, take, take + hold);
        take += hold;
    }
    if (take < frames) {
        /* Initial priming is not a missed read. Count only active drains. */
        atomic_fetch_add_explicit(&g_short_frames, frames - take, memory_order_relaxed);
        ring_decay(out, take, frames);
        if (take == 0u) {
            atomic_store_explicit(&g_primed, 0, memory_order_relaxed);
        }
    }
}

static int32_t open_audio_port(void) {
    return sceAudioOutOpen(0xFF, 0, 0, ORB_AUDIO_GRAIN, ORB_AUDIO_FREQ, 1u);
}

static void *audio_drain_thread(void *arg) {
    (void)arg;
    (void)scePthreadSetprio(pthread_self(), 600);
    _Alignas(64) int16_t grain[ORB_AUDIO_GRAIN * 2u];
    unsigned failures = 0, retry_in = 0;
    while (!atomic_load_explicit(&g_stop, memory_order_acquire)) {
        if (retry_in) --retry_in;
        ring_drain(grain, ORB_AUDIO_GRAIN);
        if (g_handle >= 0 && sceAudioOutOutput(g_handle, grain) >= 0) {
            failures = 0;
            continue;
        }
        /* Failed submissions can return immediately. Keep draining at the
           device rate even with no port, so old effects cannot pile up. */
        (void)sceKernelUsleep(ORB_AUDIO_GRAIN * 1000000u / ORB_AUDIO_FREQ);
        if (failures < ORB_AUDIO_FAILURE_LIMIT) ++failures;
        if (failures < ORB_AUDIO_FAILURE_LIMIT || retry_in) continue;
        if (atomic_load_explicit(&g_stop, memory_order_acquire)) break;

        /* Only this thread owns the handle between creation and join.
           Limit retries to once per second even if new ports also fail. */
        if (g_handle >= 0) (void)sceAudioOutClose(g_handle);
        g_handle = -1;
        if (atomic_load_explicit(&g_stop, memory_order_acquire)) break;
        g_handle = open_audio_port();
        retry_in = ORB_AUDIO_RETRY_GRAINS;
        g_last_l = g_last_r = 0;
        g_held = 0;
        g_fade_from[0] = g_fade_from[1] = 0;
        g_fade_remaining = g_fade_length = ORB_AUDIO_RECOVERY_FRAMES;
    }
    return NULL;
}

int orbitals_audio_ps5_open(void) {
    if (g_has_thread) return 1;
    if (!g_inited) {
        g_inited = sceAudioOutInit() >= 0;
    }
    atomic_store_explicit(&g_wr, 0, memory_order_relaxed);
    atomic_store_explicit(&g_rd, 0, memory_order_relaxed);
    atomic_store_explicit(&g_padding, 0, memory_order_relaxed);
    g_held = 0;
    atomic_store_explicit(&g_stop, 0, memory_order_release);
    atomic_store_explicit(&g_primed, 0, memory_order_relaxed);
    g_last_l = 0;
    g_last_r = 0;
    g_fade_remaining = 0;
    g_handle = open_audio_port();
    if (g_handle < 0) {
        char buf[96];
        snprintf(buf, sizeof buf, "[orbitals-ps5] sceAudioOutOpen failed: %d\n", (int)g_handle);
        orbitals_ps5_klog(buf);
        return 0;
    }
    /* A usable port also confirms readiness when another client initialized AudioOut. */
    g_inited = 1;
    pthread_attr_t attr;
    int err = pthread_attr_init(&attr);
    if (err == 0) {
        err = pthread_attr_setstacksize(&attr, ORBITALS_PS5_MIN_STACK_B);
        if (err == 0) err = pthread_create(&g_thread, &attr, audio_drain_thread, NULL);
        pthread_attr_destroy(&attr);
    }
    if (err != 0) {
        char buf[96];
        snprintf(buf, sizeof buf, "[orbitals-ps5] could not start audio drain thread: %d\n", err);
        orbitals_ps5_klog(buf);
        (void)sceAudioOutClose(g_handle);
        g_handle = -1;
        return 0;
    }
    g_has_thread = 1;
    orbitals_ps5_klog("[orbitals-ps5] libSceAudioOut 48 kHz stereo S16 (240<->256 ring) ready\n");
    return 1;
}

void orbitals_audio_ps5_close(void) {
    atomic_store_explicit(&g_stop, 1, memory_order_release);
    if (g_has_thread) {
        pthread_join(g_thread, NULL);
        g_has_thread = 0;
    }
    if (g_handle >= 0) {
        (void)sceAudioOutClose(g_handle);
        g_handle = -1;
    }
}

uint32_t orbitals_audio_ps5_queued_bytes(void) {
    return ring_avail() * 4u;
}

int orbitals_audio_ps5_pad(uint32_t frames) {
    if (frames > ORB_AUDIO_RING_CAP - ring_avail()) return -1;
    atomic_fetch_add_explicit(&g_padding, frames, memory_order_release);
    return 0;
}

int orbitals_audio_ps5_reclaim(uint32_t frames) {
    uint32_t pending = atomic_load_explicit(&g_padding, memory_order_acquire);
    return pending >= frames && atomic_compare_exchange_strong_explicit(
        &g_padding, &pending, pending - frames, memory_order_acq_rel, memory_order_acquire);
}

int orbitals_audio_ps5_write_s16(const int16_t *stereo_s16, uint32_t frames) {
    if (!stereo_s16 || frames == 0u) return 0;
    uint64_t state = atomic_load_explicit(&g_wr, memory_order_relaxed);
    uint64_t wr = ring_cursor(state);
    uint64_t rd = atomic_load_explicit(&g_rd, memory_order_acquire);
    uint64_t used = ring_cursor(wr - rd);
    if (used + frames + atomic_load_explicit(&g_padding, memory_order_acquire) > ORB_AUDIO_RING_CAP) {
        return -1; /* caller retries briefly */
    }
    uint32_t start = (uint32_t)(wr & ORB_AUDIO_RING_MASK);
    uint32_t first = ORB_AUDIO_RING_CAP - start;
    if (first > frames) first = frames;
    memcpy(&g_ring[start * 2u], stereo_s16, (size_t)first * 4u);
    if (frames > first) {
        memcpy(&g_ring[0], &stereo_s16[first * 2u], (size_t)(frames - first) * 4u);
    }
    /* The consumer may have used some emergency frames during the copy.
       Only this producer advances the PCM cursor or creates a new tail. */
    for (;;) {
        uint32_t credit = ring_deferred(state);
        if (!credit) {
            atomic_store_explicit(&g_wr, ring_cursor(wr + frames), memory_order_release);
            break;
        }
        uint64_t next = ring_state(wr + frames, credit > frames ? credit - frames : 0);
        if (atomic_compare_exchange_strong_explicit(&g_wr, &state,
                next, memory_order_acq_rel, memory_order_acquire)) break;
    }
    return 0;
}
