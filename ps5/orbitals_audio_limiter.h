/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_AUDIO_LIMITER_H
#define ORBITALS_AUDIO_LIMITER_H

#include <math.h>

enum { ORBITALS_LOOKAHEAD = 48 };  /* 1 ms at 48 kHz */

typedef struct {
    float pcm[ORBITALS_LOOKAHEAD][2];
    float ceiling[ORBITALS_LOOKAHEAD];
    float attack[ORBITALS_LOOKAHEAD];
    double sum;
    float gain;
    unsigned cursor, filled, lowest, quiet, hold, burst, sustained;
    unsigned peak_age, train_hold;
    int empty_window;
} OrbitalsLimiter;

/* The last millisecond of input is still inside the limiter. Preserve that
   prefix unless the entire delay line already held replaceable silence. */
static inline unsigned orbitals_limit_padding(OrbitalsLimiter *s, unsigned frames, unsigned empty_tail) {
    if (empty_tail > frames) empty_tail = 0;
    unsigned pad = empty_tail > ORBITALS_LOOKAHEAD ? empty_tail - ORBITALS_LOOKAHEAD : 0;
    if (empty_tail == frames && s->empty_window) pad = frames;
    s->empty_window = empty_tail >= ORBITALS_LOOKAHEAD;
    return pad;
}

/* Delay only live output. A peak can then lower the gain gradually over the
   preceding millisecond, even when it is the first sample of a new packet. */
static inline void orbitals_limit(OrbitalsLimiter *s, const float *in, float *out, unsigned frames) {
    for (unsigned i = 0; i < frames; ++i) {
        unsigned at = s->cursor;
        float l = isfinite(in[2*i]) ? in[2*i] : 0.f;
        float r = isfinite(in[2*i+1]) ? in[2*i+1] : 0.f;
        if (s->filled < ORBITALS_LOOKAHEAD) {
            ++s->filled;
            s->gain = 1.f;
            out[2*i] = out[2*i+1] = 0.f;
        } else {
            /* Avoid pumping between closely spaced peaks. After 90 ms
               below the knee, let quieter material return to unity sooner. */
            if (s->ceiling[at] < 1.f) s->quiet = 0;
            else if (s->quiet < 4320) ++s->quiet;
            /* A second limiting peak within 5 ms starts a burst. Keep
               both channels at the same gain between close peaks, then
               use a 60 ms release constant until 50 ms after the peak.
               A sustained but quieter signal must not renew the hold. */
            if (s->ceiling[at] < 1.f && s->ceiling[at] <= s->gain) {
                /* A train of separate attacks can outlast the 5 ms hold.
                   Match the measured spacing, capped at 25 ms. Count
                   limiting peaks only, leaving sustained tones and
                   isolated transients on the normal release curve. */
                if (s->peak_age > 240 && s->peak_age <= 1200)
                    s->train_hold = s->peak_age;
                s->peak_age = 1;
                if (s->hold || s->burst) s->burst = 2400;
                s->hold = 240;
            } else if (s->peak_age && s->peak_age <= 1200) {
                ++s->peak_age;
            }
            /* A continuous overload needs the ordinary release. Repeated
               peaks must not hold the gain down indefinitely. */
            if (!s->burst) s->sustained = 0;
            else if (s->sustained < 4320) ++s->sustained;
            int short_burst = s->burst && s->sustained < 4320;
            float release = s->quiet >= 4320 ? 1920.f : (short_burst ? 2880.f : 4800.f);
            float released = s->gain;
            if (s->train_hold) --s->train_hold;
            else if (!s->hold || !short_burst) released += (1.f - s->gain) / release;
            if (s->hold) --s->hold;
            if (s->burst) --s->burst;
            float attack = fmaxf(0.f, (float)(s->sum / ORBITALS_LOOKAHEAD));
            s->gain = fminf(s->ceiling[at], fminf(attack, released));
            out[2*i] = s->pcm[at][0] * s->gain;
            out[2*i+1] = s->pcm[at][1] * s->gain;
        }

        s->pcm[at][0] = l;
        s->pcm[at][1] = r;
        float limit = 1.f;
        float peak = fmaxf(fabsf(l), fabsf(r));
        if (peak > .70f) {
            /* Leave quieter material alone and ease strong peaks toward .90. */
            float excess = peak - .70f;
            limit = (.70f + .20f * (excess / (.20f + excess))) / peak;
        }
        /* Average the last 48 window minima. Every window contains the
           delayed sample, so overlapping attacks ramp from the actual
           ceiling without letting a single-frame peak through. */
        int rescan = at == s->lowest && limit > s->ceiling[at];
        s->ceiling[at] = limit;
        if (rescan) {
            for (unsigned j = 0; j < s->filled; ++j)
                if (s->ceiling[j] < s->ceiling[s->lowest]) s->lowest = j;
        } else if (limit <= s->ceiling[s->lowest]) {
            s->lowest = at;
        }
        s->sum -= s->attack[at];
        s->attack[at] = s->ceiling[s->lowest];
        s->sum += s->attack[at];
        s->cursor = at + 1 == ORBITALS_LOOKAHEAD ? 0 : at + 1;
    }
}

#endif
