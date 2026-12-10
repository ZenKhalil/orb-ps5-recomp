/*
 * orbitals-ps5-recomp — Bespoke 80s Space-Anime Orbitals L3+R3 Telemetry HUD & Control Deck.
 * Styled directly after Orbitals's title art: deep cosmic indigo glass (#091421 -> #0e2236),
 * chamfered 45-degree glowing cerulean pills (#4ca8ff -> #8ad2ff), warm ivory text (#f4e6d8),
 * amber accents (#f3b86c), and the signature crimson 4-point Orbitals starburst (#e82c22).
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "orbitals_hud_ps5.h"
#include "orbitals_plat_ps5.h"

#include <ctype.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Raw DualSense bitmasks (matching orbitals_backend_ps5.c) */
#define HUD_BTN_L3       0x00000002u
#define HUD_BTN_R3       0x00000004u
#define HUD_BTN_UP       0x00000010u
#define HUD_BTN_RIGHT    0x00000020u
#define HUD_BTN_DOWN     0x00000040u
#define HUD_BTN_LEFT     0x00000080u
#define HUD_BTN_CIRCLE   0x00002000u
#define HUD_BTN_CROSS    0x00004000u

enum {
    FT_HIST_N = 60,
    MENU_ITEMS = 8,
};

extern void orbitals_scene_request(int height) __attribute__((weak));

typedef struct {
    uint8_t r, g, b, a;
} Rgba;

/* ---- Orbitals Official Palette ---- */
static const Rgba COL_BG_TOP    = {  9,  20,  34, 224 }; /* deep space indigo */
static const Rgba COL_BG_BOT    = { 15,  36,  58, 228 }; /* cosmic slate teal */
static const Rgba COL_RIM_OUT   = { 58, 146, 232, 115 }; /* soft cerulean outer bloom */
static const Rgba COL_RIM_IN    = {118, 200, 255, 235 }; /* bright ice-blue chamfer edge */
static const Rgba COL_PILL_BG   = { 24,  66, 118, 220 }; /* glowing selected pill fill */
static const Rgba COL_PILL_IDLE = { 12,  29,  48, 170 }; /* unselected row fill */
static const Rgba COL_IVORY     = {244, 230, 216, 255 }; /* warm vintage anime cream */
static const Rgba COL_MUTED     = {148, 178, 206, 230 }; /* muted telemetry label */
static const Rgba COL_AMBER     = {243, 184, 108, 255 }; /* retro gold accent */
static const Rgba COL_CRIMSON   = {232,  44,  34, 255 }; /* signature Orbitals star red */
static const Rgba COL_STAR_HI   = {255, 116,  86, 255 }; /* inner star flare */
static const Rgba COL_STAR_CORE = {255, 240, 224, 255 }; /* star center glint */
static const Rgba COL_GOOD      = { 82, 232, 168, 255 }; /* locked FPS / OK */
static const Rgba COL_WARN      = {246, 192,  82, 255 }; /* mid FPS / caution */
static const Rgba COL_BAD       = {246,  92,  92, 255 }; /* low FPS / underrun */
static const Rgba COL_PS_X      = { 96, 186, 255, 255 };
static const Rgba COL_PS_O      = {255, 104, 104, 255 };

/* ---- Shared Atomic & Telemetry State ---- */
static _Atomic int g_mode = ORB_HUD_OFF;
static _Atomic int g_dirty = 1;
static _Atomic int g_sel = 0;

/* Live settings (synced to vk_present.c & Orbitals.ini) */
static _Atomic int g_cfg_inited = 0;
static _Atomic int g_cfg_upscale = 2;     /* 0=Standard, 2=Sharp CAS, 3=FSR1 EASU */
static _Atomic int g_cfg_sharp_pct = 50;  /* 0..100 */
static _Atomic int g_cfg_fps_cap = 30;     /* 30 or 60 */
static _Atomic int g_cfg_scene_res = 1080; /* 0=GAME, 540, 720, 900, 1080, 1440, 2160 */
static _Atomic int g_cfg_framegen = 1;     /* 0=OFF, 1=2x FLOW */
static _Atomic int g_display_hz = 60;
static _Atomic int g_cfg_dynres = 0;       /* 0 or 1 */
static _Atomic int g_cfg_dirty_vk = 0;
static _Atomic uint64_t g_saved_toast_until_ns = 0;

/* Telemetry ring */
static float g_ft_hist[FT_HIST_N];
static _Atomic uint32_t g_ft_head = 0;
static _Atomic float g_present_fps = 0.0f;
static _Atomic float g_frame_ms_ema = 0.0f;
static _Atomic float g_gpu_ms = 0.0f;
static _Atomic uint32_t g_win_w = 1920u;
static _Atomic uint32_t g_win_h = 1080u;
static _Atomic int g_p1_conn = 1;
static _Atomic int g_p2_conn = 0;
static _Atomic uint64_t g_aud_underruns = 0;
static uint64_t g_prev_aud_underruns = 0;
static uint64_t g_aud_drop_rate = 0;
static uint64_t g_last_aud_sample_ns = 0;
static uint64_t g_last_render_ns = 0;
static uint32_t g_anim_tick = 0;

/* Cached memory arena stats (queried at ~2 Hz to avoid kernel overhead) */
static OrbitalsPs5Arena g_arena_cache;
static int g_arena_ok = 0;
static uint64_t g_last_arena_ns = 0;

/* Pad edge detection */
static int g_combo_held = 0;
static uint64_t g_last_combo_ns = 0;
static uint64_t g_last_nav_ns = 0;

/* ---- Orbitals.ini read/write ---- */
static void load_ini_defaults_once(void) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_cfg_inited, &expected, 1)) return;
    const char *env_fg = getenv("ORBITALS_PS5_FRAMEGEN");
    if (env_fg && *env_fg) atomic_store(&g_cfg_framegen, atoi(env_fg) ? 1 : 0);
    FILE *f = fopen(ORBITALS_PS5_DATA_ROOT "/Orbitals.ini", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = 0;
        char *k = line, *v = eq + 1;
        while (*k && isspace((unsigned char)*k)) k++;
        char *ke = k + strlen(k);
        while (ke > k && isspace((unsigned char)ke[-1])) *--ke = 0;
        while (*v && isspace((unsigned char)*v)) v++;
        char *ve = v + strlen(v);
        while (ve > v && isspace((unsigned char)ve[-1])) *--ve = 0;
        if (!strcasecmp(k, "ue_fps")) {
            /* Locked to 30 FPS native simulation on PS5 (use FrameGen 2x for 60 Hz output). */
            atomic_store(&g_cfg_fps_cap, 30);
        } else if (!strcasecmp(k, "display_resolution")) {
            int dr = atoi(v);
            if (dr == 1440 || dr == 2160)
                atomic_store(&g_cfg_scene_res, dr);
        } else if (!strcasecmp(k, "scene_resolution")) {
            int sr = atoi(v);
            if (atomic_load(&g_cfg_scene_res) <= 1080 &&
                (sr == 0 || sr == 540 || sr == 720 || sr == 900 || sr == 1080))
                atomic_store(&g_cfg_scene_res, sr);
        } else if (!strcasecmp(k, "ps5_framegen")) {
            if (!env_fg || !*env_fg) atomic_store(&g_cfg_framegen, atoi(v) ? 1 : 0);
        } else if (!strcasecmp(k, "ps5_hud")) {
            int hm = atoi(v);
            if (hm >= ORB_HUD_OFF && hm <= ORB_HUD_MINI) {
                atomic_store(&g_mode, hm);
                atomic_store(&g_dirty, 1);
            }
        } else if (!strcasecmp(k, "game_dynamic_resolution")) {
            atomic_store(&g_cfg_dynres, atoi(v) ? 1 : 0);
        } else if (!strcasecmp(k, "upscale")) {
            if (!strcasecmp(v, "fsr") || !strcasecmp(v, "easu") || !strcmp(v, "3")) atomic_store(&g_cfg_upscale, 3);
            else if (!strcasecmp(v, "sharp") || !strcmp(v, "2")) atomic_store(&g_cfg_upscale, 2);
            else atomic_store(&g_cfg_upscale, 0);
        } else if (!strcasecmp(k, "sharpness")) {
            int pct = (int)(atof(v) * 100.0 + 0.5);
            if (pct < 0) pct = 0;
            if (pct > 100) pct = 100;
            atomic_store(&g_cfg_sharp_pct, pct);
        }
    }
    fclose(f);
}

static void save_orbitals_ini(uint64_t now_ns) {
    const char *path = ORBITALS_PS5_DATA_ROOT "/Orbitals.ini";
    const char *tmp = ORBITALS_PS5_DATA_ROOT "/Orbitals.ini.tmp";
    int fps = atomic_load(&g_cfg_fps_cap);
    int res_choice = atomic_load(&g_cfg_scene_res);
    int disp_res = (res_choice == 1440 || res_choice == 2160) ? res_choice : 0;
    int sres = (res_choice > 1080) ? 1080 : res_choice;
    int fg = atomic_load(&g_cfg_framegen);
    int dyn = atomic_load(&g_cfg_dynres);
    int up = atomic_load(&g_cfg_upscale);
    int sh = atomic_load(&g_cfg_sharp_pct);
    const char *up_str = (up == 3) ? "fsr" : (up == 2) ? "sharp" : "standard";

    /* Preserve any other lines from existing Orbitals.ini, updating managed keys */
    char out[8192];
    size_t pos = 0;
    int seen_fps = 0, seen_sres = 0, seen_dres = 0, seen_fg = 0, seen_dyn = 0, seen_up = 0, seen_sh = 0;
    FILE *in = fopen(path, "r");
    if (in) {
        char line[256];
        while (fgets(line, sizeof line, in)) {
            char tmp_k[256];
            strncpy(tmp_k, line, sizeof tmp_k - 1);
            tmp_k[sizeof tmp_k - 1] = 0;
            char *eq = strchr(tmp_k, '=');
            if (eq) {
                *eq = 0;
                char *k = tmp_k;
                while (*k && isspace((unsigned char)*k)) k++;
                char *ke = k + strlen(k);
                while (ke > k && isspace((unsigned char)ke[-1])) *--ke = 0;
                if (!strcasecmp(k, "ue_fps")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "ue_fps=%d\n", fps);
                    seen_fps = 1;
                    continue;
                }
                if (!strcasecmp(k, "display_resolution")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "display_resolution=%d\n", disp_res);
                    seen_dres = 1;
                    continue;
                }
                if (!strcasecmp(k, "scene_resolution")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "scene_resolution=%d\n", sres);
                    seen_sres = 1;
                    continue;
                }
                if (!strcasecmp(k, "ps5_framegen")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "ps5_framegen=%d\n", fg);
                    seen_fg = 1;
                    continue;
                }
                if (!strcasecmp(k, "game_dynamic_resolution")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "game_dynamic_resolution=%d\n", dyn);
                    seen_dyn = 1;
                    continue;
                }
                if (!strcasecmp(k, "upscale")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "upscale=%s\n", up_str);
                    seen_up = 1;
                    continue;
                }
                if (!strcasecmp(k, "sharpness")) {
                    pos += (size_t)snprintf(out + pos, sizeof out - pos, "sharpness=%.2f\n", sh / 100.0);
                    seen_sh = 1;
                    continue;
                }
            }
            if (pos + strlen(line) + 2 < sizeof out) {
                pos += (size_t)snprintf(out + pos, sizeof out - pos, "%s", line);
            }
        }
        fclose(in);
    }
    if (!seen_fps  && pos + 32 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "ue_fps=%d\n", fps);
    if (!seen_dres && pos + 36 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "display_resolution=%d\n", disp_res);
    if (!seen_sres && pos + 32 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "scene_resolution=%d\n", sres);
    if (!seen_fg   && pos + 32 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "ps5_framegen=%d\n", fg);
    if (!seen_dyn  && pos + 40 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "game_dynamic_resolution=%d\n", dyn);
    if (!seen_up   && pos + 32 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "upscale=%s\n", up_str);
    if (!seen_sh   && pos + 32 < sizeof out) pos += (size_t)snprintf(out + pos, sizeof out - pos, "sharpness=%.2f\n", sh / 100.0);

    FILE *of = fopen(tmp, "w");
    if (of) {
        fwrite(out, 1, pos, of);
        fclose(of);
        rename(tmp, path);
        atomic_store(&g_saved_toast_until_ns, now_ns + 2500000000ULL);
        orbitals_ps5_klog("[orbitals-hud] saved Orbitals.ini from Control Deck\n");
    }
}

/* ---- Public Control & Telemetry API ---- */
void orbitals_hud_cycle_mode(void) {
    load_ini_defaults_once();
    int m = atomic_load(&g_mode);
    int next = (m == ORB_HUD_OFF)     ? ORB_HUD_MINI
             : (m == ORB_HUD_MINI)    ? ORB_HUD_COMPACT
             : (m == ORB_HUD_COMPACT) ? ORB_HUD_MENU
                                      : ORB_HUD_OFF;
    atomic_store(&g_mode, next);
    atomic_store(&g_dirty, 1);
    char msg[96];
    snprintf(msg, sizeof msg, "[orbitals-hud] mode -> %d (%s)\n", next,
             next == ORB_HUD_MINI    ? "MINI"
           : next == ORB_HUD_COMPACT ? "COMPACT"
           : next == ORB_HUD_MENU    ? "CONTROL_DECK"
                                     : "OFF");
    orbitals_ps5_klog(msg);
}

int orbitals_hud_get_mode(void) { load_ini_defaults_once(); return atomic_load(&g_mode); }
int orbitals_hud_is_visible(void) { load_ini_defaults_once(); return atomic_load(&g_mode) != ORB_HUD_OFF; }
int orbitals_hud_menu_open(void) { load_ini_defaults_once(); return atomic_load(&g_mode) == ORB_HUD_MENU; }

void orbitals_hud_note_present(uint64_t interval_ns, unsigned presents, uint32_t win_w, uint32_t win_h) {
    /* Count accepted images over the whole interval. A generated pair may be
       queued back to back and a failed second present contributes nothing. */
    static uint64_t sample_ns;
    static unsigned sample_count;
    if (!presents) {
        sample_ns = sample_count = 0;
        atomic_store(&g_present_fps, 0.0f);
    } else {
        sample_ns += interval_ns;
        sample_count += presents;
        if (sample_ns >= 500000000ull) {
            atomic_store(&g_present_fps, (float)(sample_count * 1e9 / sample_ns));
            sample_ns = sample_count = 0;
        }
    }
    /* The frametime graph still tracks the game's primary presents. */
    double frame_ms = (double)interval_ns / 1e6;
    if (frame_ms > 0.5 && frame_ms < 2000.0) {
        uint32_t idx = atomic_fetch_add(&g_ft_head, 1) % FT_HIST_N;
        g_ft_hist[idx] = (float)frame_ms;
        /* Keep isolated load spikes out of the smoothed game-frame time. */
        if (frame_ms <= 150.0) {
            float prev_ms = atomic_load(&g_frame_ms_ema);
            float ema_ms = (prev_ms <= 0.1f) ? (float)frame_ms : (prev_ms * 0.85f + (float)frame_ms * 0.15f);
            atomic_store(&g_frame_ms_ema, ema_ms);
        }
    }
    if (win_w) atomic_store(&g_win_w, win_w);
    if (win_h) atomic_store(&g_win_h, win_h);
}

void orbitals_hud_note_gpu_ms(float gpu_ms) {
    if (gpu_ms >= 0.0f && gpu_ms < 500.0f) {
        atomic_store(&g_gpu_ms, gpu_ms);
    }
}

void orbitals_hud_note_audio_underruns(uint64_t underruns) {
    atomic_store(&g_aud_underruns, underruns);
}

void orbitals_hud_set_display_refresh(int hz) {
    atomic_store(&g_display_hz, hz);
}

int orbitals_hud_framegen_enabled(void) {
    load_ini_defaults_once();
    /* Two FIFO presents per 30 Hz game frame need a 60 Hz display mode. */
    return atomic_load(&g_cfg_framegen) && atomic_load(&g_display_hz) >= 60;
}

void orbitals_hud_set_framegen(int enabled) {
    load_ini_defaults_once();
    atomic_store(&g_cfg_framegen, enabled ? 1 : 0);
    atomic_store(&g_dirty, 1);
}

void orbitals_hud_sync_present_state(int *upscale_io, float *sharpness_io) {
    load_ini_defaults_once();
    if (atomic_exchange(&g_cfg_dirty_vk, 0)) {
        if (upscale_io) *upscale_io = atomic_load(&g_cfg_upscale);
        if (sharpness_io) *sharpness_io = (float)atomic_load(&g_cfg_sharp_pct) / 100.0f;
    } else {
        /* Initial pull from vk_present if user hasn't modified via deck */
        static int pulled = 0;
        if (!pulled) {
            pulled = 1;
            if (upscale_io) atomic_store(&g_cfg_upscale, *upscale_io);
            if (sharpness_io) {
                int p = (int)(*sharpness_io * 100.0f + 0.5f);
                if (p < 0) p = 0;
                if (p > 100) p = 100;
                atomic_store(&g_cfg_sharp_pct, p);
            }
        }
    }
}

/* Written and read on the frontend thread during the same controller poll. */
static int chord_players;

int orbitals_hud_took_stick_chord(int slot) {
    return (chord_players & (1 << slot)) != 0;
}

int orbitals_hud_update_pad(uint32_t p1_btns, uint32_t p1_pressed, int p1_conn,
                           uint32_t p2_btns, int p2_conn, uint64_t now_ns) {
    atomic_store(&g_p1_conn, p1_conn ? 1 : 0);
    atomic_store(&g_p2_conn, p2_conn ? 1 : 0);

    int was_menu = atomic_load(&g_mode) == ORB_HUD_MENU;
    const uint32_t sticks = HUD_BTN_L3 | HUD_BTN_R3;
    int p1_combo = (p1_btns & sticks) == sticks;
    int p2_combo = (p2_btns & sticks) == sticks;
    int combo = p1_combo || p2_combo;
    chord_players = 0;
    if (combo && !g_combo_held && (now_ns - g_last_combo_ns > 250000000ULL)) {
        g_last_combo_ns = now_ns;
        chord_players = p1_combo | (p2_combo << 1);
        orbitals_hud_cycle_mode();
    }
    g_combo_held = combo;

    int mode = atomic_load(&g_mode);

    if (mode != ORB_HUD_MENU) return was_menu;

    if (p1_pressed && (now_ns - g_last_nav_ns > 90000000ULL)) {
        g_last_nav_ns = now_ns;
        int sel = atomic_load(&g_sel);
        if (p1_pressed & HUD_BTN_UP) {
            sel = (sel + MENU_ITEMS - 1) % MENU_ITEMS;
            atomic_store(&g_sel, sel);
            atomic_store(&g_dirty, 1);
        } else if (p1_pressed & HUD_BTN_DOWN) {
            sel = (sel + 1) % MENU_ITEMS;
            atomic_store(&g_sel, sel);
            atomic_store(&g_dirty, 1);
        } else if (p1_pressed & HUD_BTN_CIRCLE) {
            save_orbitals_ini(now_ns);
            atomic_store(&g_mode, ORB_HUD_COMPACT);
            atomic_store(&g_dirty, 1);
        } else if (p1_pressed & (HUD_BTN_LEFT | HUD_BTN_RIGHT | HUD_BTN_CROSS)) {
            int dir = (p1_pressed & HUD_BTN_LEFT) ? -1 : 1;
            int changed_opt = 0;
            switch (sel) {
                case 0: { /* Native Vulkan 2x Optical-Flow FrameGen (LIVE) */
                    int nf = atomic_load(&g_cfg_framegen) ? 0 : 1;
                    atomic_store(&g_cfg_framegen, nf);
                    changed_opt = 1;
                    orbitals_ps5_klog(nf ? "[orbitals-hud] FRAMEGEN -> 2x FLOW (ON)\n"
                                         : "[orbitals-hud] FRAMEGEN -> OFF\n");
                    break;
                }
                case 1: { /* Resolution (540..1080 live; 1440p/2160p on restart) */
                    static const int res_opts[7] = { 0, 540, 720, 900, 1080, 1440, 2160 };
                    int cur = atomic_load(&g_cfg_scene_res);
                    int idx = 4;
                    for (int k = 0; k < 7; ++k) if (res_opts[k] == cur) { idx = k; break; }
                    idx = (idx + 7 + dir) % 7;
                    int nr = res_opts[idx];
                    atomic_store(&g_cfg_scene_res, nr);
                    changed_opt = 1;
                    if (orbitals_scene_request) orbitals_scene_request((nr > 1080) ? 1080 : nr);
                    break;
                }
                case 2: { /* Upscaler (0=STD, 2=SHARP, 3=FSR1) */
                    static const int order[3] = { 0, 2, 3 };
                    int cur = atomic_load(&g_cfg_upscale);
                    int idx = (cur == 3) ? 2 : (cur == 2) ? 1 : 0;
                    idx = (idx + 3 + dir) % 3;
                    atomic_store(&g_cfg_upscale, order[idx]);
                    atomic_store(&g_cfg_dirty_vk, 1);
                    changed_opt = 1;
                    break;
                }
                case 3: { /* Sharpness 0..100% */
                    int pct = atomic_load(&g_cfg_sharp_pct) + dir * 10;
                    if (pct < 0) pct = 0;
                    if (pct > 100) pct = 100;
                    atomic_store(&g_cfg_sharp_pct, pct);
                    atomic_store(&g_cfg_dirty_vk, 1);
                    changed_opt = 1;
                    break;
                }
                case 4: { /* Target FPS locked to 30 (60 Hz via FrameGen 2x) */
                    atomic_store(&g_cfg_fps_cap, 30);
                    break;
                }
                case 5: { /* Dynamic Res ON/OFF */
                    atomic_store(&g_cfg_dynres, atomic_load(&g_cfg_dynres) ? 0 : 1);
                    changed_opt = 1;
                    break;
                }
                case 6: /* Save to Orbitals.ini */
                    if (p1_pressed & HUD_BTN_CROSS) save_orbitals_ini(now_ns);
                    break;
                case 7: /* Close Deck */
                    if (p1_pressed & HUD_BTN_CROSS) {
                        save_orbitals_ini(now_ns);
                        atomic_store(&g_mode, ORB_HUD_OFF);
                    }
                    break;
            }
            if (changed_opt) save_orbitals_ini(now_ns);
            atomic_store(&g_dirty, 1);
        }
    }
    return 1; /* Consume 1P pad while menu is open */
}

/* =========================================================================
 * Custom 2D Anti-Aliased Software Canvas (960x540 RGBA8) — Orbitals Theme
 * ========================================================================= */
static inline void blend_px(uint8_t *buf, int x, int y, Rgba c) {
    if ((unsigned)x >= ORBITALS_HUD_W || (unsigned)y >= ORBITALS_HUD_H || c.a == 0) return;
    uint8_t *p = buf + ((size_t)y * ORBITALS_HUD_W + (size_t)x) * 4u;
    uint32_t sa = c.a;
    if (sa == 255u) {
        p[0] = c.r; p[1] = c.g; p[2] = c.b; p[3] = 255u;
        return;
    }
    uint32_t da = p[3];
    uint32_t inv = 255u - sa;
    uint32_t oa = sa + ((da * inv + 127u) / 255u);
    if (oa == 0u) return;
    uint32_t r = (c.r * sa * 255u + p[0] * da * inv) / (oa * 255u);
    uint32_t g = (c.g * sa * 255u + p[1] * da * inv) / (oa * 255u);
    uint32_t b = (c.b * sa * 255u + p[2] * da * inv) / (oa * 255u);
    p[0] = (uint8_t)(r > 255u ? 255u : r);
    p[1] = (uint8_t)(g > 255u ? 255u : g);
    p[2] = (uint8_t)(b > 255u ? 255u : b);
    p[3] = (uint8_t)(oa > 255u ? 255u : oa);
}

static inline Rgba lerp_col(Rgba a, Rgba b, float t) {
    if (t <= 0.0f) return a;
    if (t >= 1.0f) return b;
    return (Rgba){
        (uint8_t)(a.r + (b.r - a.r) * t),
        (uint8_t)(a.g + (b.g - a.g) * t),
        (uint8_t)(a.b + (b.b - a.b) * t),
        (uint8_t)(a.a + (b.a - a.a) * t),
    };
}

/* Signed distance to a 45-degree chamfered rectangle centered at (cx,cy) with half-extents (hx,hy) and chamfer ch */
static inline float sdf_chamfer_rect(float dx, float dy, float hx, float hy, float ch) {
    float ax = fabsf(dx), ay = fabsf(dy);
    float d_box = fmaxf(ax - hx, ay - hy);
    float d_diag = (ax + ay - (hx + hy - ch)) * 0.70710678f;
    return fmaxf(d_box, d_diag);
}

static void draw_chamfer_panel(uint8_t *buf, int x0, int y0, int w, int h, int ch,
                               Rgba top_c, Rgba bot_c, Rgba rim_c, Rgba glow_c, int scanlines) {
    float cx = x0 + w * 0.5f, cy = y0 + h * 0.5f;
    float hx = w * 0.5f, hy = h * 0.5f;
    int pad = 5;
    int px0 = x0 - pad, py0 = y0 - pad, px1 = x0 + w + pad, py1 = y0 + h + pad;
    if (px0 < 0) px0 = 0;
    if (py0 < 0) py0 = 0;
    if (px1 > ORBITALS_HUD_W) px1 = ORBITALS_HUD_W;
    if (py1 > ORBITALS_HUD_H) py1 = ORBITALS_HUD_H;

    for (int y = py0; y < py1; ++y) {
        float ty = (h > 1) ? ((float)(y - y0) / (float)(h - 1)) : 0.0f;
        Rgba fill = lerp_col(top_c, bot_c, ty);
        if (scanlines && (y & 1)) {
            fill.r = (uint8_t)(fill.r * 92 / 100);
            fill.g = (uint8_t)(fill.g * 92 / 100);
            fill.b = (uint8_t)(fill.b * 94 / 100);
        }
        float dy = (y + 0.5f) - cy;
        for (int x = px0; x < px1; ++x) {
            float dx = (x + 0.5f) - cx;
            float d = sdf_chamfer_rect(dx, dy, hx, hy, (float)ch);
            if (d <= -1.3f) {
                blend_px(buf, x, y, fill);
            } else if (d <= 0.6f) {
                /* Crisp luminous cerulean border */
                float cov = (d < 0.0f) ? 1.0f : (1.0f - d / 0.6f);
                Rgba c = rim_c;
                c.a = (uint8_t)(c.a * cov);
                if (d < 0.0f) blend_px(buf, x, y, fill);
                blend_px(buf, x, y, c);
            } else if (d < (float)pad && glow_c.a > 0) {
                /* Soft retro CRT bloom halo */
                float k = 1.0f - (d - 0.6f) / (float)pad;
                k = k * k;
                Rgba g = glow_c;
                g.a = (uint8_t)(g.a * k);
                blend_px(buf, x, y, g);
            }
        }
    }
}

/* Signature Orbitals Crimson 4-Point Starburst Emblem (analytic astroid SDF) */
static void draw_orbitals_starburst(uint8_t *buf, float cx, float cy, float rx, float ry) {
    int x0 = (int)floorf(cx - rx - 3.0f), x1 = (int)ceilf(cx + rx + 3.0f);
    int y0 = (int)floorf(cy - ry - 3.0f), y1 = (int)ceilf(cy + ry + 3.0f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > ORBITALS_HUD_W) x1 = ORBITALS_HUD_W;
    if (y1 > ORBITALS_HUD_H) y1 = ORBITALS_HUD_H;
    for (int y = y0; y < y1; ++y) {
        float ny = fabsf((y + 0.5f - cy) / ry);
        for (int x = x0; x < x1; ++x) {
            float nx = fabsf((x + 0.5f - cx) / rx);
            /* Hyperbolic 4-point anime star profile */
            float s = powf(nx, 0.52f) + powf(ny, 0.52f);
            if (s < 1.15f) {
                if (s < 0.42f) {
                    blend_px(buf, x, y, COL_STAR_CORE);
                } else if (s < 0.72f) {
                    float t = (s - 0.42f) / 0.30f;
                    blend_px(buf, x, y, lerp_col(COL_STAR_HI, COL_CRIMSON, t));
                } else if (s < 0.96f) {
                    blend_px(buf, x, y, COL_CRIMSON);
                } else {
                    float cov = 1.0f - (s - 0.96f) / 0.19f;
                    Rgba g = COL_STAR_HI;
                    g.a = (uint8_t)(160.0f * cov * cov);
                    blend_px(buf, x, y, g);
                }
            }
        }
    }
}

static void draw_rect(uint8_t *buf, int x, int y, int w, int h, Rgba c) {
    for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i)
            blend_px(buf, x + i, y + j, c);
}

static void draw_circle(uint8_t *buf, float cx, float cy, float r, Rgba c) {
    int x0 = (int)(cx - r - 1), x1 = (int)(cx + r + 2);
    int y0 = (int)(cy - r - 1), y1 = (int)(cy + r + 2);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float d = hypotf(x + 0.5f - cx, y + 0.5f - cy) - r;
            if (d < 0.8f) {
                Rgba pc = c;
                if (d > -0.2f) pc.a = (uint8_t)(pc.a * (0.8f - d));
                blend_px(buf, x, y, pc);
            }
        }
    }
}

/* Crisp 5x7 Geometric Retro Sci-Fi Bitmap Font (ASCII 32..95) */
static const uint8_t FONT5X7[64][7] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00}, /* ' ' */
    {0x04,0x04,0x04,0x04,0x04,0x00,0x04}, /* '!' */
    {0x0A,0x0A,0x00,0x00,0x00,0x00,0x00}, /* '"' */
    {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}, /* '#' */
    {0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04}, /* '$' */
    {0x18,0x19,0x02,0x04,0x08,0x13,0x03}, /* '%' */
    {0x0C,0x12,0x14,0x08,0x15,0x12,0x0D}, /* '&' */
    {0x04,0x04,0x00,0x00,0x00,0x00,0x00}, /* '\'' */
    {0x02,0x04,0x08,0x08,0x08,0x04,0x02}, /* '(' */
    {0x08,0x04,0x02,0x02,0x02,0x04,0x08}, /* ')' */
    {0x00,0x04,0x15,0x0E,0x15,0x04,0x00}, /* '*' */
    {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}, /* '+' */
    {0x00,0x00,0x00,0x00,0x00,0x04,0x08}, /* ',' */
    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}, /* '-' */
    {0x00,0x00,0x00,0x00,0x00,0x06,0x06}, /* '.' */
    {0x01,0x01,0x02,0x04,0x08,0x10,0x10}, /* '/' */
    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, /* '0' */
    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, /* '1' */
    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, /* '2' */
    {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}, /* '3' */
    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, /* '4' */
    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, /* '5' */
    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E}, /* '6' */
    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, /* '7' */
    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, /* '8' */
    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E}, /* '9' */
    {0x00,0x06,0x06,0x00,0x06,0x06,0x00}, /* ':' */
    {0x00,0x06,0x06,0x00,0x06,0x04,0x08}, /* ';' */
    {0x02,0x04,0x08,0x10,0x08,0x04,0x02}, /* '<' */
    {0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}, /* '=' */
    {0x08,0x04,0x02,0x01,0x02,0x04,0x08}, /* '>' */
    {0x0E,0x11,0x01,0x06,0x04,0x00,0x04}, /* '?' */
    {0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}, /* '@' */
    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, /* 'A' */
    {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, /* 'B' */
    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, /* 'C' */
    {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, /* 'D' */
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, /* 'E' */
    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, /* 'F' */
    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, /* 'G' */
    {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, /* 'H' */
    {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, /* 'I' */
    {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}, /* 'J' */
    {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, /* 'K' */
    {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, /* 'L' */
    {0x11,0x1B,0x15,0x11,0x11,0x11,0x11}, /* 'M' */
    {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, /* 'N' */
    {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, /* 'O' */
    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, /* 'P' */
    {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, /* 'Q' */
    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, /* 'R' */
    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, /* 'S' */
    {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, /* 'T' */
    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, /* 'U' */
    {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, /* 'V' */
    {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, /* 'W' */
    {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, /* 'X' */
    {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, /* 'Y' */
    {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, /* 'Z' */
    {0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}, /* '[' */
    {0x10,0x10,0x08,0x04,0x02,0x01,0x01}, /* '\\' */
    {0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}, /* ']' */
    {0x04,0x0A,0x11,0x00,0x00,0x00,0x00}, /* '^' */
    {0x00,0x00,0x00,0x00,0x00,0x00,0x1F}, /* '_' */
};

static void draw_text(uint8_t *buf, int x, int y, int scale, Rgba col, const char *s) {
    Rgba shadow = { 3, 8, 16, (uint8_t)(col.a * 7 / 10) };
    int cx = x;
    for (; *s; ++s) {
        unsigned ch = (unsigned char)*s;
        if (ch >= 'a' && ch <= 'z') ch -= 32u;
        if (ch < 32u || ch > 95u) ch = ' ';
        const uint8_t *rows = FONT5X7[ch - 32u];
        for (int r = 0; r < 7; ++r) {
            uint8_t bits = rows[r];
            for (int c = 0; c < 5; ++c) {
                if (bits & (1u << (4 - c))) {
                    draw_rect(buf, cx + c * scale + 1, y + r * scale + 1, scale, scale, shadow);
                    draw_rect(buf, cx + c * scale, y + r * scale, scale, scale, col);
                }
            }
        }
        cx += 6 * scale;
    }
}

static void draw_ps_badge(uint8_t *buf, int x, int y, int is_cross, const char *label) {
    draw_circle(buf, (float)(x + 7), (float)(y + 6), 6.5f, COL_IVORY);
    Rgba sym = is_cross ? COL_PS_X : COL_PS_O;
    draw_text(buf, x + 4, y + 3, 1, sym, is_cross ? "X" : "O");
    draw_text(buf, x + 18, y + 3, 1, COL_IVORY, label);
}

static void draw_bar(uint8_t *buf, int x, int y, int w, int h, float frac, Rgba fill) {
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;
    Rgba track = { 8, 18, 30, 210 };
    Rgba edge  = { 68, 134, 196, 160 };
    draw_rect(buf, x, y, w, h, track);
    draw_rect(buf, x, y, w, 1, edge);
    draw_rect(buf, x, y + h - 1, w, 1, edge);
    int fw = (int)((float)(w - 2) * frac + 0.5f);
    if (fw > 0) draw_rect(buf, x + 1, y + 1, fw, h - 2, fill);
}

static void refresh_telemetry_caches(uint64_t now_ns) {
    if (now_ns - g_last_arena_ns > 500000000ULL) {
        g_last_arena_ns = now_ns;
        g_arena_ok = orbitals_mem_query_arena(&g_arena_cache);
    }
    if (now_ns - g_last_aud_sample_ns > 1000000000ULL) {
        g_last_aud_sample_ns = now_ns;
        uint64_t cur = atomic_load(&g_aud_underruns);
        g_aud_drop_rate = (cur >= g_prev_aud_underruns) ? (cur - g_prev_aud_underruns) : 0;
        g_prev_aud_underruns = cur;
    }
}

/* ---- Mode 1: Compact Retro-Anime Telemetry Capsule (Top-Left) ---- */
static void format_active_res_badge(char *out, size_t n) {
    int sres = atomic_load(&g_cfg_scene_res);
    uint32_t wh = atomic_load(&g_win_h);
    if (sres == 2160) {
        snprintf(out, n, (wh >= 2160u) ? "4K" : "4K*");
    } else if (sres == 1440) {
        snprintf(out, n, (wh >= 1440u && wh < 2160u) ? "1440P" : "1440P*");
    } else if (sres > 0 && sres <= 1080) {
        snprintf(out, n, "%dP", sres);
    } else if (wh >= 2160u) {
        snprintf(out, n, "4K");
    } else {
        snprintf(out, n, "%uP", (unsigned)(wh ? wh : 1080u));
    }
}

static float format_present_fps(char *text, size_t size) {
    float fps = atomic_load(&g_present_fps);
    if (fps > 0.0f) snprintf(text, size, "%4.1f", fps);
    else snprintf(text, size, "--.-");
    return fps;
}

/* ---- Mode 3: Ultra-Compact 1-Line Mini Pill (FPS + Audio + Resolution) ---- */
static void render_mini_hud(uint8_t *buf) {
    const int x = 18, y = 16, w = 236, h = 28;
    draw_chamfer_panel(buf, x, y, w, h, 7, COL_BG_TOP, COL_BG_BOT, COL_RIM_IN, COL_RIM_OUT, 1);

    /* Crimson starburst */
    draw_orbitals_starburst(buf, (float)(x + 15), (float)(y + 14), 8.0f, 9.0f);

    /* Accepted presents per second */
    char s_fps[24];
    float disp_fps = format_present_fps(s_fps, sizeof s_fps);
    Rgba fps_col = (disp_fps >= 27.5f) ? COL_GOOD : (disp_fps >= 19.5f) ? COL_WARN : COL_BAD;
    draw_text(buf, x + 64, y + 10, 1, fps_col, "FPS");
    draw_text(buf, x + 28, y + 10, 1, fps_col, s_fps);

    /* Audio pill */
    int aud_ok = (g_aud_drop_rate < 4);
    draw_rect(buf, x + 98, y + 7, 52, 14, aud_ok ? (Rgba){16, 56, 46, 210} : (Rgba){76, 22, 26, 220});
    draw_text(buf, x + 103, y + 10, 1, aud_ok ? COL_GOOD : COL_BAD, aud_ok ? "AUD OK" : "AUD DRP");

    /* Active Resolution pill */
    char res_badge[16];
    format_active_res_badge(res_badge, sizeof res_badge);
    int pending_res = (strchr(res_badge, '*') != NULL);
    draw_rect(buf, x + 156, y + 7, 68, 14, pending_res ? (Rgba){72, 46, 14, 220} : COL_PILL_BG);
    draw_text(buf, x + 162, y + 10, 1, pending_res ? COL_AMBER : COL_RIM_IN, res_badge);
}

static void render_compact_hud(uint8_t *buf) {
    const int x = 18, y = 16, w = 342, h = 114;
    draw_chamfer_panel(buf, x, y, w, h, 10, COL_BG_TOP, COL_BG_BOT, COL_RIM_IN, COL_RIM_OUT, 1);

    /* Signature Orbitals crimson starburst + title */
    draw_orbitals_starburst(buf, (float)(x + 19), (float)(y + 15), 11.0f, 12.5f);
    draw_text(buf, x + 34, y + 10, 1, COL_IVORY, "ORBITALS");
    draw_text(buf, x + 88, y + 10, 1, COL_AMBER, "PS5");

    /* DualSense 1P/2P pills + Audio status + Active Resolution badge */
    int p1 = atomic_load(&g_p1_conn), p2 = atomic_load(&g_p2_conn);
    draw_rect(buf, x + 114, y + 8, 22, 12, p1 ? COL_PILL_BG : COL_PILL_IDLE);
    draw_text(buf, x + 119, y + 10, 1, p1 ? COL_RIM_IN : COL_MUTED, "1P");
    draw_rect(buf, x + 140, y + 8, 22, 12, p2 ? COL_PILL_BG : COL_PILL_IDLE);
    draw_text(buf, x + 145, y + 10, 1, p2 ? COL_RIM_IN : COL_MUTED, "2P");

    int aud_ok = (g_aud_drop_rate < 4);
    draw_rect(buf, x + 168, y + 8, 52, 12, aud_ok ? (Rgba){16, 56, 46, 200} : (Rgba){76, 22, 26, 220});
    draw_text(buf, x + 172, y + 10, 1, aud_ok ? COL_GOOD : COL_BAD, aud_ok ? "AUD OK" : "AUD DRP");

    char res_badge[16];
    format_active_res_badge(res_badge, sizeof res_badge);
    int pending_res = (strchr(res_badge, '*') != NULL);
    draw_rect(buf, x + 226, y + 8, 48, 12, pending_res ? (Rgba){72, 46, 14, 220} : COL_PILL_BG);
    draw_text(buf, x + 231, y + 10, 1, pending_res ? COL_AMBER : COL_RIM_IN, res_badge);

    draw_text(buf, x + 280, y + 10, 1, COL_MUTED, "L3+R3");

    /* Subtle divider */
    draw_rect(buf, x + 10, y + 25, w - 20, 1, (Rgba){88, 168, 240, 110});

    /* Accepted presents per second, game frame time and GPU time */
    char s_fps[24];
    float disp_fps = format_present_fps(s_fps, sizeof s_fps);
    float fms = atomic_load(&g_frame_ms_ema);
    float gms = atomic_load(&g_gpu_ms);
    Rgba fps_col = (disp_fps >= 27.5f) ? COL_GOOD : (disp_fps >= 19.5f) ? COL_WARN : COL_BAD;

    char s_ms[40], s_gpu[40];
    draw_text(buf, x + 12, y + 32, 2, fps_col, s_fps);
    draw_text(buf, x + 76, y + 39, 1, COL_MUTED, "FPS");

    snprintf(s_ms, sizeof s_ms, "FRM %4.1fMS", fms);
    draw_text(buf, x + 12, y + 52, 1, COL_IVORY, s_ms);
    if (gms > 0.01f) snprintf(s_gpu, sizeof s_gpu, "GPU %4.1fMS", gms);
    else snprintf(s_gpu, sizeof s_gpu, "RES %uP", (unsigned)atomic_load(&g_win_h));
    draw_text(buf, x + 12, y + 64, 1, COL_AMBER, s_gpu);

    /* Live 60-frame frametime sparkline graph */
    int gx = x + 108, gy = y + 31, gw = 196, gh = 42;
    draw_rect(buf, gx, gy, gw, gh, (Rgba){6, 14, 24, 200});
    draw_rect(buf, gx, gy, gw, 1, (Rgba){64, 128, 192, 130});
    draw_rect(buf, gx, gy + gh - 1, gw, 1, (Rgba){64, 128, 192, 130});
    /* 33.3ms (30fps) & 16.6ms (60fps) guide lines (scale 0..80ms) */
    int y30 = gy + gh - 1 - (int)((33.3f / 80.0f) * (gh - 2));
    int y60 = gy + gh - 1 - (int)((16.6f / 80.0f) * (gh - 2));
    draw_rect(buf, gx + 1, y30, gw - 2, 1, (Rgba){243, 184, 108, 70});
    draw_rect(buf, gx + 1, y60, gw - 2, 1, (Rgba){82, 232, 168, 70});

    uint32_t head = atomic_load(&g_ft_head);
    for (int i = 0; i < FT_HIST_N; ++i) {
        float v = g_ft_hist[(head + FT_HIST_N - FT_HIST_N + i) % FT_HIST_N];
        if (v <= 0.1f) continue;
        float clamped = v > 80.0f ? 80.0f : v;
        int bh = (int)((clamped / 80.0f) * (gh - 4) + 0.5f);
        if (bh < 2) bh = 2;
        Rgba bc = (v <= 35.5f) ? COL_GOOD : (v <= 52.0f) ? COL_WARN : COL_BAD;
        int bx = gx + 4 + i * 3;
        draw_rect(buf, bx, gy + gh - 2 - bh, 2, bh, bc);
    }

    /* DMEM & FMEM Telemetry Bars */
    float dmem_tot = g_arena_ok ? (float)(g_arena_cache.dmem_total_bytes >> 20) : (float)ORBITALS_PS5_DMEM_TOTAL_MB;
    float dmem_free = g_arena_ok ? (float)(g_arena_cache.dmem_free_bytes >> 20) : 0.0f;
    float dmem_used = (dmem_tot > dmem_free) ? (dmem_tot - dmem_free) : 0.0f;
    float fmem_free = g_arena_ok ? (float)(g_arena_cache.fmem_free_bytes >> 20) : 0.0f;
    float fmem_used = ((float)ORBITALS_PS5_FMEM_TOTAL_MB > fmem_free) ? ((float)ORBITALS_PS5_FMEM_TOTAL_MB - fmem_free) : 0.0f;

    char s_dmem[48], s_fmem[48];
    snprintf(s_dmem, sizeof s_dmem, "DMEM %.1f/%.1fG", dmem_used / 1024.0f, dmem_tot / 1024.0f);
    snprintf(s_fmem, sizeof s_fmem, "FMEM %.0fM FREE", fmem_free);
    draw_text(buf, x + 12, y + 81, 1, COL_MUTED, s_dmem);
    draw_bar(buf, x + 12, y + 92, 142, 8, dmem_tot > 1.0f ? (dmem_used / dmem_tot) : 0.0f, COL_RIM_IN);
    draw_text(buf, x + 166, y + 81, 1, COL_MUTED, s_fmem);
    draw_bar(buf, x + 166, y + 92, 138, 8, fmem_used / (float)ORBITALS_PS5_FMEM_TOTAL_MB,
             (fmem_free < 120.0f) ? COL_BAD : COL_AMBER);
}

/* ---- Mode 2: ORBITALS // PS5 CONTROL DECK (Centered Retro-Anime Modal) ---- */
static void render_control_deck(uint8_t *buf, uint64_t now_ns) {
    /* Subtle cosmic vignette behind deck */
    for (int y = 0; y < ORBITALS_HUD_H; ++y)
        for (int x = 0; x < ORBITALS_HUD_W; ++x)
            blend_px(buf, x, y, (Rgba){4, 10, 20, 96});

    const int w = 504, h = 402;
    const int x = (ORBITALS_HUD_W - w) / 2;
    const int y = (ORBITALS_HUD_H - h) / 2;

    draw_chamfer_panel(buf, x, y, w, h, 16, COL_BG_TOP, COL_BG_BOT, COL_RIM_IN, COL_RIM_OUT, 1);

    /* Subtle decorative corner stars (Orbitals space background motif) */
    draw_orbitals_starburst(buf, (float)(x + 30), (float)(y + 28), 16.0f, 19.0f);
    draw_orbitals_starburst(buf, (float)(x + w - 26), (float)(y + 22), 6.0f, 6.0f);

    draw_text(buf, x + 54, y + 16, 2, COL_IVORY, "ORBITALS");
    draw_text(buf, x + 162, y + 22, 1, COL_AMBER, "// PS5 CONTROL DECK");

    /* Live telemetry strip inside header */
    char s_fps[24];
    format_present_fps(s_fps, sizeof s_fps);
    float fms = atomic_load(&g_frame_ms_ema);
    float dmem_free_gb = g_arena_ok ? (float)(g_arena_cache.dmem_free_bytes >> 20) / 1024.0f : 0.0f;
    float fmem_free_mb = g_arena_ok ? (float)(g_arena_cache.fmem_free_bytes >> 20) : 0.0f;
    int p1 = atomic_load(&g_p1_conn), p2 = atomic_load(&g_p2_conn);

    char strip[128], res_b[16];
    format_active_res_badge(res_b, sizeof res_b);
    snprintf(strip, sizeof strip, "FPS %s | %s | %4.1fMS | DMEM %.1fG | FMEM %.0fM | %s%s",
             s_fps, res_b, fms, dmem_free_gb, fmem_free_mb, p1 ? "1P" : "--", p2 ? "+2P" : "");
    draw_rect(buf, x + 16, y + 46, w - 32, 18, (Rgba){6, 15, 27, 210});
    draw_rect(buf, x + 16, y + 46, w - 32, 1, (Rgba){74, 154, 232, 140});
    draw_rect(buf, x + 16, y + 63, w - 32, 1, (Rgba){74, 154, 232, 140});
    draw_text(buf, x + 26, y + 51, 1, COL_RIM_IN, strip);

    /* Menu items */
    int sel = atomic_load(&g_sel);
    int fg_on = orbitals_hud_framegen_enabled();
    int sres = atomic_load(&g_cfg_scene_res);
    int up = atomic_load(&g_cfg_upscale);
    int sh = atomic_load(&g_cfg_sharp_pct);
    int dyn = atomic_load(&g_cfg_dynres);
    int saved_toast = (now_ns < atomic_load(&g_saved_toast_until_ns));
    int need_restart = (sres > 1080 && (uint32_t)sres != atomic_load(&g_win_h));

    const char *labels[MENU_ITEMS] = {
        "FRAMEGEN 2X (LIVE)",
        "RESOLUTION",
        "UPSCALER (LIVE)",
        "SHARPNESS (LIVE)",
        "TARGET FPS (LOCKED)",
        "DYNAMIC RESOLUTION",
        "SAVE TO ORBITALS.INI",
        "CLOSE CONTROL DECK",
    };
    char vals[MENU_ITEMS][40];
    const char *fg_label = fg_on ? "2X FLOW" : atomic_load(&g_cfg_framegen) ? "NEEDS 60 HZ" : "OFF";
    snprintf(vals[0], sizeof vals[0], "< %s >", fg_label);
    if (sres == 2160) snprintf(vals[1], sizeof vals[1], "< 4K EXP (RESTART) >");
    else if (sres == 1440) snprintf(vals[1], sizeof vals[1], "< 1440P EXP (RESTART) >");
    else if (sres > 0) snprintf(vals[1], sizeof vals[1], "< %dP (LIVE) >", sres);
    else snprintf(vals[1], sizeof vals[1], "< AUTO >");
    snprintf(vals[2], sizeof vals[2], "< %s >", (up == 3) ? "FSR 1 EASU" : (up == 2) ? "SHARP CAS" : "STANDARD");
    snprintf(vals[3], sizeof vals[3], "< %d%% >", sh);
    snprintf(vals[4], sizeof vals[4], "%s", fg_on ? "30 FPS (60 FG2X)" : "30 FPS");
    snprintf(vals[5], sizeof vals[5], "< %s >", dyn ? "ON" : "OFF");
    snprintf(vals[6], sizeof vals[6], need_restart ? "RESTART REQUIRED" : (saved_toast ? "SAVED!" : "AUTO-SAVED"));
    snprintf(vals[7], sizeof vals[7], "EXIT");

    for (int i = 0; i < MENU_ITEMS; ++i) {
        int ry = y + 76 + i * 34;
        int rx = x + 22, rw = w - 44, rh = 28;
        int is_sel = (i == sel);
        if (is_sel) {
            draw_chamfer_panel(buf, rx, ry, rw, rh, 7,
                               (Rgba){34, 92, 162, 232}, (Rgba){22, 62, 118, 232},
                               COL_RIM_IN, COL_RIM_OUT, 0);
            draw_orbitals_starburst(buf, (float)(rx + 14), (float)(ry + 14), 6.5f, 7.5f);
        } else {
            draw_chamfer_panel(buf, rx, ry, rw, rh, 6,
                               COL_PILL_IDLE, COL_PILL_IDLE,
                               (Rgba){56, 108, 164, 110}, (Rgba){0, 0, 0, 0}, 0);
        }
        draw_text(buf, rx + 26, ry + 10, 1, is_sel ? COL_IVORY : COL_MUTED, labels[i]);
        Rgba vc = ((i == 6 && saved_toast) || (i == 0 && fg_on)) ? COL_GOOD : is_sel ? COL_AMBER : COL_RIM_IN;
        int vw = (int)strlen(vals[i]) * 6;
        draw_text(buf, rx + rw - vw - 16, ry + 10, 1, vc, vals[i]);
    }

    /* Footer with authentic PlayStation button icons (100% English ASCII) */
    draw_rect(buf, x + 16, y + h - 42, w - 32, 1, (Rgba){88, 168, 240, 120});
    draw_ps_badge(buf, x + 26, y + h - 30, 1, "APPLY / CHANGE");
    draw_ps_badge(buf, x + 188, y + h - 30, 0, "BACK TO HUD");
    draw_text(buf, x + w - 122, y + h - 27, 1, COL_AMBER, "[L3+R3] MODE");
}

int orbitals_hud_render_rgba(uint8_t *dst_rgba, uint64_t now_ns) {
    load_ini_defaults_once();
    int mode = atomic_load(&g_mode);
    if (mode == ORB_HUD_OFF || !dst_rgba) return 0;

    int dirty = atomic_exchange(&g_dirty, 0);
    uint64_t min_interval = (mode == ORB_HUD_MENU) ? 100000000ULL : 125000000ULL; /* ~8-10 Hz telemetry refresh */
    if (!dirty && (now_ns - g_last_render_ns) < min_interval) {
        return 0;
    }
    g_last_render_ns = now_ns;
    g_anim_tick++;
    refresh_telemetry_caches(now_ns);

    /* Render in cached CPU RAM first so alpha blending never reads back from WC GPU staging memory */
    static uint8_t s_cpu_rgba[ORBITALS_HUD_W * ORBITALS_HUD_H * 4u];
    memset(s_cpu_rgba, 0, sizeof s_cpu_rgba);
    if (mode == ORB_HUD_MINI) {
        render_mini_hud(s_cpu_rgba);
    } else if (mode == ORB_HUD_COMPACT) {
        render_compact_hud(s_cpu_rgba);
    } else if (mode == ORB_HUD_MENU) {
        render_control_deck(s_cpu_rgba, now_ns);
    }
    memcpy(dst_rgba, s_cpu_rgba, sizeof s_cpu_rgba);
    return 1;
}
