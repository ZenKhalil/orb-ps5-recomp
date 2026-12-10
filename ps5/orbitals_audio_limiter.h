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
    unsigned cursor, filled, lowest, quiet;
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
            float release = s->quiet >= 4320 ? 1920.f : 4800.f; /* 40 or 100 ms */
            float released = s->gain + (1.f - s->gain) / release;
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
