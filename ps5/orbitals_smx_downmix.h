/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_SMX_DOWNMIX_H
#define ORBITALS_SMX_DOWNMIX_H

/* OpenStream supplies a count without a speaker mask. Use SDL's default PCM
   order for these layouts, retaining the existing 5.1 and 7.1 mix levels.
   The caller has already placed front left and front right in the output. */
static inline void orbitals_smx_add_surround(const float *ch, unsigned channels,
                                            float *left, float *right) {
    const float surround = 0.70710678f;
    switch (channels) {
    case 3: /* L R LFE */
        *left += 0.5f * ch[2];
        *right += 0.5f * ch[2];
        break;
    case 4: /* L R BL BR */
        *left += surround * ch[2];
        *right += surround * ch[3];
        break;
    case 5: /* L R LFE BL BR */
        *left += 0.5f * ch[2] + surround * ch[3];
        *right += 0.5f * ch[2] + surround * ch[4];
        break;
    case 7: { /* L R C LFE BC SL SR */
        float center = surround * ch[2] + 0.5f * (ch[3] + ch[4]);
        *left += center + surround * ch[5];
        *right += center + surround * ch[6];
        break;
    }
    case 6: /* L R C LFE SL SR */
    case 8: /* L R C LFE BL BR SL SR */
        *left += surround * (ch[2] + ch[4]) + 0.5f * ch[3];
        *right += surround * (ch[2] + ch[5]) + 0.5f * ch[3];
        if (channels == 8) {
            *left += surround * ch[6];
            *right += surround * ch[7];
        }
        break;
    }
}

/* Derive a planar voice's stereo gains from the same mapping used for
   interleaved PCM. Compute once per channel, outside the sample loop. */
static inline void orbitals_voice_gains(unsigned channels, unsigned index, float *gains) {
    float unit[6] = {0};
    unit[index] = 1.f;
    gains[0] = unit[0];
    gains[1] = unit[1];
    orbitals_smx_add_surround(unit, channels, &gains[0], &gains[1]);
}

#endif
