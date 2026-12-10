/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_AUDIO_LIMITER_H
#define ORBITALS_AUDIO_LIMITER_H

#include <math.h>

enum { ORBITALS_LOOKAHEAD = 48 };  /* 1 ms at 48 kHz */

typedef struct {
    float pcm[ORBITALS_LOOKAHEAD][2];
    float ceiling[ORBITALS_LOOKAHEAD];
    float gain;
    unsigned cursor, filled;
} OrbitalsLimiter;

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
            /* Release toward unity over 100 ms. Both channels share one gain. */
            float released = s->gain + (1.f - s->gain) / 4800.f;
            s->gain = fminf(s->ceiling[at], released);
            out[2*i] = s->pcm[at][0] * s->gain;
            out[2*i+1] = s->pcm[at][1] * s->gain;
        }

        s->pcm[at][0] = l;
        s->pcm[at][1] = r;
        s->ceiling[at] = 1.f;
        float peak = fmaxf(fabsf(l), fabsf(r));
        if (peak > .70f) {
            /* Leave quieter material alone and ease strong peaks toward .90. */
            float excess = peak - .70f;
            float limit = (.70f + .20f * (excess / (.20f + excess))) / peak;
            s->ceiling[at] = limit;
            float step = (1.f - limit) / ORBITALS_LOOKAHEAD;
            unsigned j = at;
            for (unsigned k = 1; k < ORBITALS_LOOKAHEAD; ++k) {
                j = j ? j - 1 : ORBITALS_LOOKAHEAD - 1;
                s->ceiling[j] = fminf(s->ceiling[j], limit + step * k);
            }
        }
        s->cursor = at + 1 == ORBITALS_LOOKAHEAD ? 0 : at + 1;
    }
}

#endif
