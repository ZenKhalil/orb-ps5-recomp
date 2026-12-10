/*
 * orbitals-ps5-recomp — Custom Orbitals retro-anime L3+R3 Telemetry HUD & PS5 Control Deck.
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#ifndef ORBITALS_HUD_PS5_H
#define ORBITALS_HUD_PS5_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    ORBITALS_HUD_W = 960,
    ORBITALS_HUD_H = 540,
};

typedef enum OrbitalsHudMode {
    ORB_HUD_OFF = 0,
    ORB_HUD_COMPACT = 1,
    ORB_HUD_MENU = 2,
    ORB_HUD_MINI = 3,
} OrbitalsHudMode;

/* Bitmask passed from orbitals_backend_ps5.c (PS5 raw pad buttons) */
void orbitals_hud_cycle_mode(void);
int orbitals_hud_get_mode(void);
int orbitals_hud_is_visible(void);
int orbitals_hud_menu_open(void);
int orbitals_hud_took_stick_chord(int slot);  /* slot 0 or 1, for this poll */

/* Held buttons drive the stick chord. New presses from either P1 input source drive menu navigation.
 * Returns 1 if the Control Deck menu consumed 1P input (caller should zero game pad 1P). */
int orbitals_hud_update_pad(uint32_t p1_btns, uint32_t p1_pressed, int p1_conn,
                           uint32_t p2_btns, int p2_conn, uint64_t now_ns);

/* Live telemetry feeds */
/* A zero count starts a new measurement window on the present thread. */
void orbitals_hud_note_present(uint64_t interval_ns, unsigned presents, uint32_t win_w, uint32_t win_h);
void orbitals_hud_note_gpu_ms(float gpu_ms);
void orbitals_hud_note_audio_underruns(uint64_t underruns);

/* Live present settings synchronized with vk_present.c */
void orbitals_hud_sync_present_state(int *upscale_io, float *sharpness_io);
void orbitals_hud_set_display_refresh(int hz);
int orbitals_hud_framegen_enabled(void);
void orbitals_hud_set_framegen(int enabled);

/* Renders the 960x540 RGBA8 overlay into dst_rgba (must be ORBITALS_HUD_W*ORBITALS_HUD_H*4 bytes)
 * whenever dirty or telemetry refresh interval elapsed.
 * Returns 1 if dst_rgba was updated and should be uploaded to GPU, 0 if unchanged. */
int orbitals_hud_render_rgba(uint8_t *dst_rgba, uint64_t now_ns);

#ifdef __cplusplus
}
#endif

#endif /* ORBITALS_HUD_PS5_H */
