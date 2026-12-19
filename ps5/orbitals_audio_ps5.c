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
   Low 52 bits count real frames, 11 hold at most seven grains and
   the top bit permits a single short repair on this particular tail. */
enum { ORB_AUDIO_CURSOR_BITS = 52 };
#define ORB_AUDIO_CURSOR_MASK ((UINT64_C(1) << ORB_AUDIO_CURSOR_BITS) - 1)
#define ORB_AUDIO_BRIDGE_BIT (UINT64_C(1) << 63)
_Static_assert(7u * ORB_AUDIO_GRAIN < (1u << (63 - ORB_AUDIO_CURSOR_BITS)), "device tail fits");
static _Atomic uint64_t g_wr = 0;

static uint64_t ring_cursor(uint64_t state) { return state & ORB_AUDIO_CURSOR_MASK; }
static uint32_t ring_deferred(uint64_t state) { return (uint32_t)((state & ~ORB_AUDIO_BRIDGE_BIT) >> ORB_AUDIO_CURSOR_BITS); }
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
/* Count device demand, including priming silence and short reads.
   Queue depth and producer interruptions must not steer the clock. */
static _Atomic uint64_t g_requested_frames;
uint64_t orbitals_audio_ps5_requested_frames(void) {
    return atomic_load_explicit(&g_requested_frames, memory_order_relaxed);
}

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

/* The read cursor carries the number of frames to overlap on recovery.
   They occupy physical slots but will not extend playback time. */
static uint32_t ring_depth(int playable) {
    uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
    uint64_t rd = atomic_load_explicit(&g_rd, memory_order_acquire);
    uint64_t real = ring_cursor(state - rd);
    if (real > ORB_AUDIO_RING_CAP) real = 0;
    uint32_t overlap = playable ? ring_deferred(rd) : 0;
    uint32_t d = (real > overlap ? (uint32_t)real - overlap : 0) + ring_deferred(state);
    d += atomic_load_explicit(&g_padding, memory_order_acquire);
    return d > ORB_AUDIO_RING_CAP ? ORB_AUDIO_RING_CAP : (uint32_t)d;
}
static uint32_t ring_avail(void) { return ring_depth(1); }

/* One writer owns the ring at a time. New PCM replaces the tail if
   it arrives in smaller pieces than a device read. */
int orbitals_audio_ps5_defer(uint32_t minimum) {
    uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
    uint32_t real = ring_real(state);
    if (atomic_load_explicit(&g_padding, memory_order_acquire)) return 0;
    /* The mixer still polls during a late worker wake. Protect two
       imminent reads without queueing silence ahead of returning PCM.
       This tail uses the device fade only, never waveform repetition. */
    if (minimum == ORB_AUDIO_SAFETY) {
        if (real + ring_deferred(state) >= 2u * ORB_AUDIO_GRAIN) return 0;
        uint64_t next = ring_state(state, 3u * ORB_AUDIO_GRAIN - real);
        return atomic_compare_exchange_strong_explicit(
            &g_wr, &state, next, memory_order_acq_rel, memory_order_acquire);
    }
    /* A partial read may use the rest of its period. Never extend an
       empty ring by another period, even when the worker polls again. */
    if (!real) return minimum == ORB_AUDIO_BRIDGE && ring_deferred(state) >= 6u * ORB_AUDIO_GRAIN;
    if (real < minimum) return 0;
    if (real >= 7u * ORB_AUDIO_GRAIN) return 1;
    uint64_t next = ring_state(state, 7u * ORB_AUDIO_GRAIN - real);
    if (minimum == ORB_AUDIO_BRIDGE) next |= ORB_AUDIO_BRIDGE_BIT;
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

/* Only the AudioOut thread owns this history. Look for a stereo match
   in the last 16 ms, keeping the channels in phase. Never extrapolate
   levels or continue a completely empty read. */
enum { HISTORY = 1024, JOIN = 32, BLEND = 48 };
static int16_t history[HISTORY][2], join_pcm[JOIN][2];
static uint32_t history_at, history_size, joining, protect, searches;
static int attack_step[2];

static void forget_audio(void) {
    history_at = history_size = joining = protect = searches = 0;
}

static void remember_audio(const int16_t *pcm, uint32_t n) {
    if (n > HISTORY) { pcm += (n - HISTORY) * 2; n = HISTORY; }
    uint32_t first = HISTORY - history_at;
    if (first > n) first = n;
    memcpy(history[history_at], pcm, first * 4u);
    if (n > first) memcpy(history, pcm + 2 * first, (n - first) * 4u);
    history_at = (history_at + n) % HISTORY;
    history_size = history_size + n < HISTORY ? history_size + n : HISTORY;
}

static void bridge_tail(int16_t *dst, uint32_t gap) {
    uint32_t period = 96;
    double best = 3;
    for (unsigned lag = 96; lag <= 768; ++lag) {
        double error = 0, power = 1;
        for (unsigned i = 1; i <= 176; i += 4) {
            for (unsigned ch = 0; ch < 2; ++ch) {
                int a = 0, b = 0;
                for (unsigned j = 0; j < 4; ++j) {
                    a += history[(history_at - i - j) % HISTORY][ch];
                    b += history[(history_at - i - j - lag) % HISTORY][ch];
                }
                error += (double)(a-b) * (a-b);
                power += (double)a * a + (double)b * b;
            }
        }
        if (error < power * best) { period = lag; best = error / power; }
    }
    /* Never revive an earlier loud sound on a channel that has just
       gone quiet. Scale the entire continuation, avoiding hard clipping. */
    for (unsigned ch = 0; ch < 2; ++ch) {
        int peak = 1, recent = 0, prior = 0, low = 32767, high = -32768;
        int step = 0;
        for (unsigned i = 1; i <= ORB_AUDIO_GRAIN; ++i) {
            int a = history[(history_at - i) % HISTORY][ch];
            int b = history[(history_at - i - 1) % HISTORY][ch];
            if (abs(a - b) > step) step = abs(a - b);
        }
        attack_step[ch] = 2 * step + 512;
        for (unsigned i = 1; i <= 48; ++i) {
            int value = history[(history_at - i) % HISTORY][ch];
            if (value < low) low = value;
            if (value > high) high = value;
            int a = abs(value);
            int b = abs(history[(history_at - i - 48) % HISTORY][ch]);
            if (a > recent) recent = a;
            if (b > prior) prior = b;
        }
        int last = history[(history_at - 1) % HISTORY][ch];
        if (recent * 2 < prior && abs(last) * 4 < recent) recent = abs(last);
        else if (best < .2 && prior > recent && recent * 5 >= prior && high - low > recent / 4) {
            /* A quiet part of a repeating waveform is not a volume
               change. Verify the period independently on this channel
               before using the peak of the preceding millisecond. */
            double energy = 0, reference = 0, distance = 0;
            for (unsigned i = 1; i <= 48; ++i) {
                int a = history[(history_at - i) % HISTORY][ch];
                int b = history[(history_at - i - period) % HISTORY][ch];
                energy += (double)a * a;
                reference += (double)b * b;
                distance += (double)(a-b) * (a-b);
            }
            if (energy >= 2 * reference && distance < .2 * (energy + reference)) recent = prior;
        }
        for (unsigned i = 0; i < gap + JOIN; ++i) {
            int value = abs(history[(history_at - period + i % period) % HISTORY][ch]);
            if (value > peak) peak = value;
        }
        for (unsigned i = 0; i < gap + JOIN; ++i) {
            int sample = history[(history_at - period + i % period) % HISTORY][ch];
            if (peak > recent) sample = sample * recent / peak;
            int w = i < 20 ? (int)i : 20;
            int16_t value = (int16_t)((sample * w + last * (20 - w)) / 20);
            if (i < gap) dst[i * 2 + ch] = value;
            else join_pcm[i - gap][ch] = value;
        }
    }
    joining = JOIN;
    protect = 2 * ORB_AUDIO_GRAIN;
    searches = 4;
    atomic_fetch_add_explicit(&g_emergency_frames, gap, memory_order_relaxed);
}

/* Leave the attack intact. Find a quiet, matching stereo join after it.
   Use only the immutable prefix of the ring visible to this read. */
static unsigned find_join(uint32_t start, uint32_t gap, uint32_t available) {
    uint64_t best = UINT64_MAX;
    unsigned at = ORB_AUDIO_GRAIN;
    unsigned limit = available - gap - BLEND;
    if (limit > searches * ORB_AUDIO_GRAIN - BLEND) limit = searches * ORB_AUDIO_GRAIN - BLEND;
    /* Scan each sample once. A sharp change protects its leading edge
       and the following 64 frames from being blended into the gap. */
    int cursor = -63, attack = -65;
    int last[2] = {history[(history_at - 64) % HISTORY][0], history[(history_at - 64) % HISTORY][1]};
    for (unsigned i = 0; i <= limit; i += 8) {
        for (; cursor < (int)(i + gap + BLEND); ++cursor) {
            for (unsigned ch = 0; ch < 2; ++ch) {
                int value = cursor < 0 ? history[(history_at + cursor) % HISTORY][ch]
                                       : g_ring[((start + cursor) & ORB_AUDIO_RING_MASK) * 2 + ch];
                if (abs(value - last[ch]) > attack_step[ch]) attack = cursor;
                last[ch] = value;
            }
        }
        if (attack >= (int)i - 63) continue;
        uint64_t score = 0;
        int peak[2] = {0}, edge[2] = {0};
        for (unsigned j = 0; j < gap + BLEND; ++j) {
            for (unsigned ch = 0; ch < 2; ++ch) {
                int a = g_ring[((start + i + j) & ORB_AUDIO_RING_MASK) * 2 + ch];
                if (abs(a) > peak[ch]) peak[ch] = abs(a);
                score += (uint64_t)(a * a);
                if (j < BLEND) {
                    int b = g_ring[((start + gap + i + j) & ORB_AUDIO_RING_MASK) * 2 + ch];
                    /* Compare against audio outside the splice. A peak
                       inside either fade may itself be the attack. */
                    int left = j < i ? g_ring[((start+i-j-1) & ORB_AUDIO_RING_MASK)*2+ch]
                                     : history[(history_at+i-j-1) % HISTORY][ch];
                    unsigned next = i + gap + BLEND + j;
                    int right = next < available ? g_ring[((start+next) & ORB_AUDIO_RING_MASK)*2+ch] : 0;
                    if (abs(left) > edge[ch]) edge[ch] = abs(left);
                    if (abs(right) > edge[ch]) edge[ch] = abs(right);
                    score += 4u * (uint64_t)((int64_t)(a - b) * (a - b));
                }
            }
        }
        /* Never cut through an isolated attack. If no safe overlap
           exists, leave the source intact and let clock drift settle. */
        if (peak[0] > 2 * edge[0] || peak[1] > 2 * edge[1]) continue;
        if (score < best) { best = score; at = i; }
    }
    return at;
}

static void ring_drain(int16_t *out, uint32_t frames) {
    atomic_fetch_add_explicit(&g_requested_frames, frames, memory_order_relaxed);
    uint64_t rd = atomic_load_explicit(&g_rd, memory_order_relaxed);
    uint32_t take, pad, hold, available, overlap = ring_deferred(rd);
    int bridge = 0;
    for (;;) {
        uint32_t pending = atomic_load_explicit(&g_padding, memory_order_acquire);
        uint64_t state = atomic_load_explicit(&g_wr, memory_order_acquire);
        uint32_t deferred = ring_deferred(state);
        uint64_t avail = ring_cursor(state - rd);
        available = (uint32_t)avail;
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
            bridge = (state & ORB_AUDIO_BRIDGE_BIT) && take && hold <= ORB_AUDIO_HOLD_FRAMES &&
                     frames == ORB_AUDIO_GRAIN && !overlap && history_size == HISTORY;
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
        uint32_t used = take;
        if (overlap && searches && !protect && take == ORB_AUDIO_GRAIN && available >= take + overlap) {
            unsigned at = find_join(start, overlap, available);
            if (at + BLEND <= take) {
                for (unsigned i = at; i < take; ++i) {
                    int w = i - at < BLEND ? (int)(i - at + 1) : BLEND;
                    for (unsigned ch = 0; ch < 2; ++ch) {
                        int y = g_ring[((start + i + overlap) & ORB_AUDIO_RING_MASK) * 2 + ch];
                        int x = out[i * 2 + ch];
                        out[i * 2 + ch] = (int16_t)((x * (BLEND - w) + y * w) / BLEND);
                    }
                }
                used += overlap;
                overlap = 0;
            }
        }
        if (!protect && overlap && searches && !--searches) overlap = 0;
        protect = protect > take ? protect - take : 0;
        if (pad || hold || take < frames) overlap = 0;
        atomic_store_explicit(&g_rd, ring_state(rd + used, bridge ? hold : overlap), memory_order_release);
        for (uint32_t i = 0; i < take && g_fade_remaining; ++i) {
            int held = (int)--g_fade_remaining;
            int live = (int)g_fade_length - held;
            for (unsigned ch = 0; ch < 2; ++ch) {
                unsigned at = i * 2u + ch;
                out[at] = (int16_t)((held * g_fade_from[ch] + live * out[at]) /
                                    (int)g_fade_length);
            }
        }
        for (unsigned i = 0; i < take && joining; ++i) {
            unsigned k = JOIN - joining;
            int w = (int)--joining;
            for (unsigned ch = 0; ch < 2; ++ch) {
                unsigned j = 2 * i + ch;
                out[j] = (int16_t)((join_pcm[k][ch] * w + out[j] * (JOIN - w)) / JOIN);
            }
        }
        remember_audio(out, take);
        g_last_l = out[(take - 1u) * 2u];
        g_last_r = out[(take - 1u) * 2u + 1u];
    }
    if (!bridge && take < frames) {
        forget_audio();
        if (!take && overlap) atomic_store_explicit(&g_rd, ring_cursor(rd), memory_order_release);
    }
    if (pad) {
        ring_decay(out, take, take + pad);
        take += pad;
    }
    if (hold) {
        if (bridge) {
            bridge_tail(out + 2 * take, hold);
            g_last_l = out[(take + hold - 1) * 2];
            g_last_r = out[(take + hold - 1) * 2 + 1];
        } else ring_hold(out, take, take + hold);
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
        forget_audio();
        atomic_store(&g_rd, ring_cursor(atomic_load(&g_rd)));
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
    forget_audio();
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
    if (frames > ORB_AUDIO_RING_CAP - ring_depth(0)) return -1;
    atomic_fetch_add_explicit(&g_padding, frames, memory_order_release);
    return 0;
}

int orbitals_audio_ps5_reclaim(uint32_t frames) {
    uint32_t pending = atomic_load_explicit(&g_padding, memory_order_acquire);
    return pending >= frames && atomic_compare_exchange_strong_explicit(
        &g_padding, &pending, pending - frames, memory_order_acq_rel, memory_order_acquire);
}

static int ring_write(const int16_t *stereo_s16, uint32_t frames, int bridge) {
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
        if (!credit && !bridge) {
            atomic_store_explicit(&g_wr, ring_cursor(wr + frames), memory_order_release);
            break;
        }
        uint64_t next = ring_state(wr + frames, credit > frames ? credit - frames : 0);
        /* A read may have drained the old prefix while we copied the
           partial block. Publish its one-read repair with the samples
           so the device never sees a newly unprotected short packet. */
        if (bridge && !atomic_load_explicit(&g_padding, memory_order_acquire)) {
            uint32_t real = ring_real(state) + frames;
            if (real < 7u * ORB_AUDIO_GRAIN)
                next = ring_state(wr + frames, 7u * ORB_AUDIO_GRAIN - real) | ORB_AUDIO_BRIDGE_BIT;
        }
        if (atomic_compare_exchange_strong_explicit(&g_wr, &state,
                next, memory_order_acq_rel, memory_order_acquire)) break;
        /* A concurrent emergency read has already spent this repair. */
        bridge = 0;
    }
    return 0;
}

int orbitals_audio_ps5_write_s16(const int16_t *stereo_s16, uint32_t frames) {
    return ring_write(stereo_s16, frames, 0);
}

int orbitals_audio_ps5_write_bridge(const int16_t *stereo_s16, uint32_t frames) {
    return ring_write(stereo_s16, frames, 1);
}
