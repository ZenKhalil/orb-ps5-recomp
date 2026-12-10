/*
 * orbitals-ps5-recomp — PS5 SwitchRecomp backend (DualSense 1P/2P, SixAxis gyro,
 * two-motor rumble, Golden Rule cmd_input.txt live injection + 15s keepalive).
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "rt.h"
#include "orbitals_input.h"
#include "orbitals_plat_ps5.h"
#include "orbitals_hud_ps5.h"

#include <ctype.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ---- PS5 libSceUserService & libScePad ABI ---- */
typedef struct OrbPs5UserIdList { int32_t user_id[4]; } OrbPs5UserIdList;
typedef struct OrbPs5Vec3 { float x, y, z; } OrbPs5Vec3;
typedef struct OrbPs5Quat { float x, y, z, w; } OrbPs5Quat;

typedef struct OrbPs5PadData {
    uint32_t buttons;
    uint8_t lx, ly, rx, ry;
    uint8_t l2, r2;
    uint8_t pad0[2];
    OrbPs5Quat orientation;
    OrbPs5Vec3 acceleration;
    OrbPs5Vec3 angular_velocity;
    uint8_t touch_data[24];
    uint8_t connected;
    uint8_t pad1[3];
    uint64_t timestamp_us;
    uint8_t extension[16];
    uint8_t connected_count;
    uint8_t reserved[15];
} OrbPs5PadData;

_Static_assert(offsetof(OrbPs5PadData, orientation) == 0x0C, "orientation");
_Static_assert(offsetof(OrbPs5PadData, acceleration) == 0x1C, "acceleration");
_Static_assert(offsetof(OrbPs5PadData, angular_velocity) == 0x28, "angular_velocity");
_Static_assert(offsetof(OrbPs5PadData, connected) == 0x4C, "connected");
_Static_assert(offsetof(OrbPs5PadData, timestamp_us) == 0x50, "timestamp_us");
_Static_assert(offsetof(OrbPs5PadData, connected_count) == 0x68, "connected_count");
_Static_assert(sizeof(OrbPs5PadData) == 120, "ScePadData == 120");

typedef struct OrbPs5PadVib { uint8_t large_motor, small_motor; } OrbPs5PadVib;

extern int32_t sceUserServiceInitialize(const void *params);
extern int32_t sceUserServiceGetInitialUser(int32_t *user_id);
extern int32_t sceUserServiceGetLoginUserIdList(OrbPs5UserIdList *list);
extern int32_t scePadInit(void);
extern int32_t scePadOpen(int32_t user_id, int32_t type, int32_t index, const void *param);
extern int32_t scePadClose(int32_t handle);
extern int32_t scePadGetHandle(int32_t user_id, int32_t type, int32_t index);
extern int32_t scePadReadState(int32_t handle, void *data);
extern int32_t scePadSetVibration(int32_t handle, const void *param);
extern int32_t scePadSetVibrationMode(int32_t handle, int32_t mode);
extern int32_t scePadSetMotionSensorState(int32_t handle, bool enable);

enum {
    PS5_BTN_CREATE   = 0x00000001u,
    PS5_BTN_L3       = 0x00000002u,
    PS5_BTN_R3       = 0x00000004u,
    PS5_BTN_OPTIONS  = 0x00000008u,
    PS5_BTN_UP       = 0x00000010u,
    PS5_BTN_RIGHT    = 0x00000020u,
    PS5_BTN_DOWN     = 0x00000040u,
    PS5_BTN_LEFT     = 0x00000080u,
    PS5_BTN_L2       = 0x00000100u,
    PS5_BTN_R2       = 0x00000200u,
    PS5_BTN_L1       = 0x00000400u,
    PS5_BTN_R1       = 0x00000800u,
    PS5_BTN_TRIANGLE = 0x00001000u,
    PS5_BTN_CIRCLE   = 0x00002000u,
    PS5_BTN_CROSS    = 0x00004000u,
    PS5_BTN_SQUARE   = 0x00008000u,
    PS5_BTN_TOUCHPAD = 0x00100000u
};

/* Switch HidNpadButton bits (same as backend_x11.c) */
enum {
    SW_A = 0, SW_B = 1, SW_X = 2, SW_Y = 3,
    SW_L3 = 4, SW_R3 = 5, SW_L = 6, SW_R = 7,
    SW_ZL = 8, SW_ZR = 9, SW_PLUS = 10, SW_MINUS = 11,
    SW_LEFT = 12, SW_UP = 13, SW_RIGHT = 14, SW_DOWN = 15
};

typedef struct OrbPadSlot {
    int32_t user_id;
    int32_t handle;
    int connected;
    int motion_on;
    uint64_t last_read_ns;
    uint64_t motion_retry_ns;
    uint64_t rumble_end_ns;
    int rumble_active;
    uint32_t menu_buttons;
    OrbPs5PadData state;
} OrbPadSlot;

static OrbPadSlot g_slots[2];
static int g_pad_ready = 0;
static uint64_t g_last_rescan_ns = 0;
static int32_t g_last_logged_uids[4] = {-1, -1, -1, -1};

/* Golden Rule live input injection (/data/orbitals-ps5/cmd_input.txt), supports optional "P2:" prefix */
typedef struct OrbInjState {
    uint32_t ps5_btns;
    uint32_t previous_buttons, menu_buttons;
    int32_t lx, ly, rx, ry;
    uint64_t end_ns;
    uint64_t keepalive_ns;
} OrbInjState;

static OrbInjState g_inj[2];
static uint64_t g_inj_last_poll_ns = 0;

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void pad_enable_motion(OrbPadSlot *slot, uint64_t now) {
    if (slot->motion_on || now < slot->motion_retry_ns) return;
    slot->motion_on = scePadSetMotionSensorState(slot->handle, true) == 0;
    slot->motion_retry_ns = now + 500000000ULL;
}

static int is_valid_ps5_uid(int32_t uid) {
    return uid != -1 && uid != 0;
}

static void pad_slot_reset(int s) {
    memset(&g_slots[s], 0, sizeof g_slots[s]);
    g_slots[s].user_id = -1;
    g_slots[s].handle = -1;
}

static void pad_disconnect_gyro(int s) {
    if (g_slots[s].state.connected) {
        orbitals_gyro_pad(s, 0, 0, 0, 0, 0, NULL, 0, 0, 0);
    }
}

enum PadRead { PAD_ABSENT, PAD_HELD, PAD_FRESH };

static enum PadRead pad_read_connected(int s, OrbPs5PadData *data, uint64_t now) {
    OrbPadSlot *slot = &g_slots[s];
    if (scePadReadState(slot->handle, data) != 0) {
        /* Bridge two missed 60 Hz polls without dropping co-op or releasing
           held controls. Failed reads never extend the 40 ms deadline. */
        if (!slot->state.connected || now - slot->last_read_ns >= 40000000ULL)
            return PAD_ABSENT;
        *data = slot->state;
        return PAD_HELD;
    }
    if (!data->connected || data->connected_count != slot->state.connected_count) {
        pad_disconnect_gyro(s);
    }
    slot->last_read_ns = now;
    slot->state = *data;
    return data->connected ? PAD_FRESH : PAD_ABSENT;
}

static void pad_close_slot(int s) {
    if (s < 0 || s >= 2) return;
    if (g_slots[s].handle >= 0) {
        pad_disconnect_gyro(s);
        OrbPs5PadVib z = {0, 0};
        (void)scePadSetVibration(g_slots[s].handle, &z);
        (void)scePadClose(g_slots[s].handle);
        char msg[128];
        snprintf(msg, sizeof msg, "[orbitals-ps5] pad slot %d closed (user=0x%08x)\n",
                 s, (unsigned)g_slots[s].user_id);
        orbitals_ps5_klog(msg);
    }
    pad_slot_reset(s);
}

static void pad_open_slot(int s, int32_t uid) {
    if (s < 0 || s >= 2 || !is_valid_ps5_uid(uid)) return;
    pad_slot_reset(s);
    g_slots[s].user_id = uid;
    int32_t h = scePadGetHandle(uid, 0, 0);
    if (h < 0) h = scePadOpen(uid, 0, 0, NULL);
    g_slots[s].handle = h;
    char msg[128];
    if (h >= 0) {
        (void)scePadSetVibrationMode(h, 2);
        pad_enable_motion(&g_slots[s], mono_ns());
        snprintf(msg, sizeof msg, "[orbitals-ps5] pad slot %d opened (user=0x%08x handle=%d motion=%d)\n",
                 s, (unsigned)uid, (int)h, g_slots[s].motion_on);
    } else {
        snprintf(msg, sizeof msg, "[orbitals-ps5] pad slot %d open failed (user=0x%08x err=0x%08x)\n",
                 s, (unsigned)uid, (unsigned)h);
    }
    orbitals_ps5_klog(msg);
}

static void pad_rescan(uint64_t now, int force) {
    if (!force && now - g_last_rescan_ns < 500000000ULL) return;
    g_last_rescan_ns = now;

    OrbPs5UserIdList list;
    list.user_id[0] = list.user_id[1] = list.user_id[2] = list.user_id[3] = -1;
    if (sceUserServiceGetLoginUserIdList(&list) < 0) return;

    if (memcmp(list.user_id, g_last_logged_uids, sizeof g_last_logged_uids) != 0) {
        memcpy(g_last_logged_uids, list.user_id, sizeof g_last_logged_uids);
        char msg[160];
        snprintf(msg, sizeof msg, "[orbitals-ps5] login users: [0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                 (unsigned)list.user_id[0], (unsigned)list.user_id[1],
                 (unsigned)list.user_id[2], (unsigned)list.user_id[3]);
        orbitals_ps5_klog(msg);
    }

    /* Release secondary player slot if its PS5 user signed out. */
    if (g_slots[1].handle >= 0) {
        int present = 0;
        for (int i = 0; i < 4; ++i) {
            if (is_valid_ps5_uid(list.user_id[i]) && list.user_id[i] == g_slots[1].user_id) {
                present = 1;
                break;
            }
        }
        if (!present) pad_close_slot(1);
    }

    /* Bind any newly logged-in PS5 users (including Guest / player(1)) to free pad slots. */
    for (int i = 0; i < 4; ++i) {
        int32_t uid = list.user_id[i];
        if (!is_valid_ps5_uid(uid)) continue;
        int assigned = 0;
        for (int s = 0; s < 2; ++s) {
            if (g_slots[s].handle >= 0 && g_slots[s].user_id == uid) {
                assigned = 1;
                break;
            }
        }
        if (assigned) continue;
        for (int s = 0; s < 2; ++s) {
            if (g_slots[s].handle < 0) {
                pad_open_slot(s, uid);
                break;
            }
        }
    }
}

static void pad_init_once(void) {
    if (g_pad_ready) return;
    g_pad_ready = 1;
    pad_slot_reset(0);
    pad_slot_reset(1);

    (void)sceUserServiceInitialize(NULL);
    (void)scePadInit();

    int32_t uid0 = -1;
    if (sceUserServiceGetInitialUser(&uid0) >= 0 && is_valid_ps5_uid(uid0)) {
        pad_open_slot(0, uid0);
    }
    pad_rescan(mono_ns(), 1);
    orbitals_ps5_klog("[orbitals-ps5] libScePad 1P/2P DualSense + SixAxis initialized (hotplug rescan active)\n");
}

static uint32_t parse_ps5_btn(const char *tok) {
    if (!tok || !*tok) return 0;
    if (tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X')) return (uint32_t)strtoul(tok, NULL, 16);
    if (!strcasecmp(tok, "CROSS") || !strcasecmp(tok, "B")) return PS5_BTN_CROSS;
    if (!strcasecmp(tok, "CIRCLE") || !strcasecmp(tok, "A")) return PS5_BTN_CIRCLE;
    if (!strcasecmp(tok, "SQUARE") || !strcasecmp(tok, "Y")) return PS5_BTN_SQUARE;
    if (!strcasecmp(tok, "TRIANGLE") || !strcasecmp(tok, "X")) return PS5_BTN_TRIANGLE;
    if (!strcasecmp(tok, "UP")) return PS5_BTN_UP;
    if (!strcasecmp(tok, "DOWN")) return PS5_BTN_DOWN;
    if (!strcasecmp(tok, "LEFT")) return PS5_BTN_LEFT;
    if (!strcasecmp(tok, "RIGHT")) return PS5_BTN_RIGHT;
    if (!strcasecmp(tok, "OPTIONS") || !strcasecmp(tok, "START") || !strcasecmp(tok, "PLUS")) return PS5_BTN_OPTIONS;
    if (!strcasecmp(tok, "CREATE") || !strcasecmp(tok, "SHARE") || !strcasecmp(tok, "MINUS")) return PS5_BTN_CREATE;
    if (!strcasecmp(tok, "L1") || !strcasecmp(tok, "L")) return PS5_BTN_L1;
    if (!strcasecmp(tok, "R1") || !strcasecmp(tok, "R")) return PS5_BTN_R1;
    if (!strcasecmp(tok, "L2") || !strcasecmp(tok, "ZL")) return PS5_BTN_L2;
    if (!strcasecmp(tok, "R2") || !strcasecmp(tok, "ZR")) return PS5_BTN_R2;
    if (!strcasecmp(tok, "L3")) return PS5_BTN_L3;
    if (!strcasecmp(tok, "R3")) return PS5_BTN_R3;
    if (!strcasecmp(tok, "L3+R3") || !strcasecmp(tok, "HUD")) return PS5_BTN_L3 | PS5_BTN_R3;
    if (!strcasecmp(tok, "TOUCHPAD")) return PS5_BTN_TOUCHPAD;
    return 0;
}

static void poll_injected_input(uint64_t now) {
    if (now - g_inj_last_poll_ns < 150000000ULL) return;
    g_inj_last_poll_ns = now;
    int fd = open(ORBITALS_PS5_INPUT_CMD, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    char buf[256];
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    (void)unlink(ORBITALS_PS5_INPUT_CMD);
    if (n <= 0) return;
    buf[n] = 0;

    int slot = 0;
    const char *p = buf;
    while (*p == ' ' || *p == '\t') ++p;
    if ((p[0] == 'P' || p[0] == 'p') && (p[1] == '1' || p[1] == '2') && p[2] == ':') {
        slot = (p[1] == '2') ? 1 : 0;
        p += 3;
    }
    /* A new command can arrive after the previous hold expired between polls. */
    if (now >= g_inj[slot].end_ns) {
        g_inj[slot].previous_buttons = 0;
        g_inj[slot].menu_buttons = 0;
    }

    char cmd[64] = {0};
    int a1 = 0, a2 = 0, hold_ms = 200;
    if (sscanf(p, "%63s %d %d %d", cmd, &a1, &a2, &hold_ms) >= 3 &&
        (!strcasecmp(cmd, "STICK_L") || !strcasecmp(cmd, "STICK_R"))) {
        if (hold_ms < 20) hold_ms = 20;
        if (hold_ms > 10000) hold_ms = 10000;
        g_inj[slot].ps5_btns = 0;
        if (!strcasecmp(cmd, "STICK_L")) {
            g_inj[slot].lx = a1; g_inj[slot].ly = a2; g_inj[slot].rx = g_inj[slot].ry = 0;
        } else {
            g_inj[slot].rx = a1; g_inj[slot].ry = a2; g_inj[slot].lx = g_inj[slot].ly = 0;
        }
        g_inj[slot].end_ns = now + (uint64_t)hold_ms * 1000000ULL;
        g_inj[slot].keepalive_ns = now + 120000000000ULL; /* keep virtual pad alive during co-op test */
        return;
    }
    hold_ms = 200;
    if (sscanf(p, "%63s %d", cmd, &hold_ms) >= 1) {
        uint32_t m = parse_ps5_btn(cmd);
        if (m) {
            if (hold_ms < 20) hold_ms = 20;
            if (hold_ms > 10000) hold_ms = 10000;
            g_inj[slot].ps5_btns = m;
            g_inj[slot].lx = g_inj[slot].ly = g_inj[slot].rx = g_inj[slot].ry = 0;
            g_inj[slot].end_ns = now + (uint64_t)hold_ms * 1000000ULL;
            g_inj[slot].keepalive_ns = now + 120000000000ULL;
        }
    }
}

static int32_t axis_u8_to_s16(uint8_t v, int invert_y) {
    int32_t s = ((int32_t)v - 128) * 256;
    if (invert_y) s = -s;
    if (s > 32767) s = 32767;
    if (s < -32767) s = -32767;
    if (s > -4000 && s < 4000) return 0;
    return s;
}

static u64 map_ps5_to_switch_buttons(uint32_t b, uint8_t l2, uint8_t r2) {
    u64 sw = 0;
    if (b & PS5_BTN_CIRCLE)   sw |= (1ULL << SW_A);
    if (b & PS5_BTN_CROSS)    sw |= (1ULL << SW_B);
    if (b & PS5_BTN_TRIANGLE) sw |= (1ULL << SW_X);
    if (b & PS5_BTN_SQUARE)   sw |= (1ULL << SW_Y);
    if (b & PS5_BTN_L3)       sw |= (1ULL << SW_L3);
    if (b & PS5_BTN_R3)       sw |= (1ULL << SW_R3);
    if (b & PS5_BTN_L1)       sw |= (1ULL << SW_L);
    if (b & PS5_BTN_R1)       sw |= (1ULL << SW_R);
    if ((b & PS5_BTN_L2) || l2 > 60) sw |= (1ULL << SW_ZL);
    if ((b & PS5_BTN_R2) || r2 > 60) sw |= (1ULL << SW_ZR);
    if (b & PS5_BTN_OPTIONS)  sw |= (1ULL << SW_PLUS);
    if (b & PS5_BTN_CREATE)   sw |= (1ULL << SW_MINUS);
    if (b & PS5_BTN_LEFT)     sw |= (1ULL << SW_LEFT);
    if (b & PS5_BTN_UP)       sw |= (1ULL << SW_UP);
    if (b & PS5_BTN_RIGHT)    sw |= (1ULL << SW_RIGHT);
    if (b & PS5_BTN_DOWN)     sw |= (1ULL << SW_DOWN);
    return sw;
}

/* ---- SwitchRecomp Backend API ---- */
void backend_ini(const char *k, const char *v) {
    if (!k || !v) return;
    if (!strcasecmp(k, "ps5_resolution") || !strcasecmp(k, "display_resolution")) {
        if (!strcmp(v, "1080") || !strcasecmp(v, "1920x1080")) setenv("ORBITALS_PS5_RES", "1920x1080", 1);
        else if (!strcmp(v, "1440") || !strcasecmp(v, "2560x1440")) setenv("ORBITALS_PS5_RES", "2560x1440", 1);
        else if (!strcmp(v, "2160") || !strcasecmp(v, "4k") || !strcasecmp(v, "3840x2160")) setenv("ORBITALS_PS5_RES", "3840x2160", 1);
    }
}

void video_init(const char *title) {
    (void)title;
    pad_init_once();
}

int video_has_gl(void) { return 0; }

void video_present_rgba(const u32 *px, int w, int h, int stride) {
    (void)px; (void)w; (void)h; (void)stride;
}

void backend_list_gamepads(void) {
    pad_init_once();
    for (int s = 0; s < 2; ++s) {
        if (g_slots[s].handle >= 0) {
            LOG("pad %d: DualSense (user 0x%x, handle %d)\n", s, (unsigned)g_slots[s].user_id, (int)g_slots[s].handle);
        }
    }
}

static int send_rumble(OrbPadSlot *slot, OrbPs5PadVib v, u32 duration_ms, uint64_t now) {
    int active = v.large_motor || v.small_motor;
    if (scePadSetVibration(slot->handle, &v) != 0) {
        /* A rejected stop can leave the motors running. Retry on a later poll. */
        if (!active && slot->rumble_active) slot->rumble_end_ns = now + 100000000ULL;
        return 0;
    }
    slot->rumble_active = active;
    slot->rumble_end_ns = active ? now + (uint64_t)(duration_ms ? duration_ms : 100u) * 1000000ULL : 0;
    return 1;
}

int backend_rumble(int player, u16 low, u16 high, u32 duration_ms) {
    if (player < 0 || player >= 2) return 0;
    OrbPadSlot *slot = &g_slots[player];
    if (slot->handle < 0 || !slot->connected) return 0;
    OrbPs5PadVib v = {(uint8_t)(low >> 8), (uint8_t)(high >> 8)};
    return send_rumble(slot, v, duration_ms, mono_ns());
}

static void expire_rumble(OrbPadSlot *slot, uint64_t now) {
    if (slot->rumble_active && now >= slot->rumble_end_ns)
        send_rumble(slot, (OrbPs5PadVib){0, 0}, 0, now);
}

void video_poll(void) {
    pad_init_once();
    uint64_t now = mono_ns();
    pad_rescan(now, 0);
    poll_injected_input(now);

    PadState *pads[2] = { &g_pad, &g_pad2 };
    int *conns[2] = { &g_pad1_connected, &g_pad2_connected };
    PadState staged[2];
    int staged_conn[2] = { 0, 0 };
    uint32_t raw_btns[2] = { 0, 0 };
    uint32_t physical_pressed[2] = { 0, 0 };
    uint32_t injected_pressed[2] = { 0, 0 };
    uint32_t injected_buttons[2] = { 0, 0 };
    PadMotion samples[2];
    bool gyro_report[2] = {false, false};
    bool have_sample[2] = {false, false};

    for (int s = 0; s < 2; ++s) {
        uint32_t previous_buttons = g_slots[s].state.buttons;
        uint8_t previous_connection = g_slots[s].state.connected_count;
        uint64_t previous_us = g_slots[s].state.connected ? g_slots[s].state.timestamp_us : 0;
        PadState ps;
        memset(&ps, 0, sizeof ps);
        int connected = 0;

        if (g_slots[s].handle >= 0) {
            OrbPs5PadData d;
            memset(&d, 0, sizeof d);
            enum PadRead read_state = pad_read_connected(s, &d, now);
            if (read_state != PAD_ABSENT) {
                connected = 1;
                raw_btns[s] |= d.buttons;
                ps.buttons = map_ps5_to_switch_buttons(d.buttons, d.l2, d.r2);
                if (read_state == PAD_FRESH) pad_enable_motion(&g_slots[s], now);
                ps.lx = axis_u8_to_s16(d.lx, 0);
                ps.ly = axis_u8_to_s16(d.ly, 1); /* Switch +Y is UP */
                ps.rx = axis_u8_to_s16(d.rx, 0);
                ps.ry = axis_u8_to_s16(d.ry, 1);

                expire_rumble(&g_slots[s], now);

                if (read_state == PAD_FRESH && orbitals_gyro_wanted() && g_slots[s].motion_on) {
                    PadMotion m;
                    /* Integrate sensor time, independent of frontend scheduling.
                       A repeated report still carries button state, but no new motion. */
                    gyro_report[s] = true;
                    uint64_t report_ns = d.timestamp_us <= UINT64_MAX / 1000 ? d.timestamp_us * 1000 : 0;
                    m.t_ns = report_ns ? report_ns : now;
                    m.gyro[0] = d.angular_velocity.x;
                    m.gyro[1] = d.angular_velocity.y;
                    m.gyro[2] = d.angular_velocity.z;
                    m.accel[0] = d.acceleration.x * 9.80665f;
                    m.accel[1] = d.acceleration.y * 9.80665f;
                    m.accel[2] = d.acceleration.z * 9.80665f;
                    samples[s] = m;
                    have_sample[s] = !report_ns || d.timestamp_us != previous_us ||
                                     d.connected_count != previous_connection;
                }
            }
        }

        if (connected) {
            if (previous_connection != g_slots[s].state.connected_count) {
                g_slots[s].menu_buttons = 0;
                previous_buttons = 0;
            }
            physical_pressed[s] = raw_btns[s] & ~previous_buttons;
        }
        /* Apply Golden Rule live test input injection & keepalive on Player 1 / Player 2 */
        if (now < g_inj[s].keepalive_ns) {
            connected = 1;
            if (now < g_inj[s].end_ns) {
                injected_buttons[s] = g_inj[s].ps5_btns;
                injected_pressed[s] = injected_buttons[s] & ~g_inj[s].previous_buttons;
                raw_btns[s] |= injected_buttons[s];
                if (g_inj[s].lx || g_inj[s].ly) { ps.lx = g_inj[s].lx; ps.ly = g_inj[s].ly; }
                if (g_inj[s].rx || g_inj[s].ry) { ps.rx = g_inj[s].rx; ps.ry = g_inj[s].ry; }
            }
        }

        /* Switch Pro Controller virtual digital stick-direction bits (16..23) required by UE5 UI / Character Select */
        if (ps.lx < -16000) ps.buttons |= (1ULL << 16);
        if (ps.ly >  16000) ps.buttons |= (1ULL << 17);
        if (ps.lx >  16000) ps.buttons |= (1ULL << 18);
        if (ps.ly < -16000) ps.buttons |= (1ULL << 19);
        if (ps.rx < -16000) ps.buttons |= (1ULL << 20);
        if (ps.ry >  16000) ps.buttons |= (1ULL << 21);
        if (ps.rx >  16000) ps.buttons |= (1ULL << 22);
        if (ps.ry < -16000) ps.buttons |= (1ULL << 23);

        g_slots[s].connected = connected;
        staged[s] = ps;
        staged_conn[s] = connected;
    }

    /* L3+R3 toggles Orbitals HUD / Control Deck; swallow 1P input while Control Deck menu is open */
    uint32_t p1_pressed = physical_pressed[0] | injected_pressed[0];
    int consume_p1 = orbitals_hud_update_pad(raw_btns[0], p1_pressed, staged_conn[0],
                                             raw_btns[1], staged_conn[1], now);
    if (consume_p1) {
        memset(&staged[0], 0, sizeof staged[0]);
    }

    for (int s = 0; s < 2; ++s) {
        int connected = staged_conn[s];
        bool allowed = s != 0 || !consume_p1;
        const OrbPs5PadData *d = &g_slots[s].state;
        /* A press used by the deck stays out of gameplay until release. */
        g_slots[s].menu_buttons &= d->buttons;
        if (!allowed) g_slots[s].menu_buttons |= physical_pressed[s];
        if (g_slots[s].menu_buttons) {
            staged[s].buttons &= ~map_ps5_to_switch_buttons(g_slots[s].menu_buttons, 0, 0);
        }
        /* Filter each source before combining them: a fresh physical press can
           share a button with a captured injected press, or vice versa. */
        OrbInjState *inj = &g_inj[s];
        uint32_t injected = injected_buttons[s];
        inj->menu_buttons &= injected;
        if (!allowed) inj->menu_buttons |= injected_pressed[s];
        inj->previous_buttons = injected;
        if (allowed && injected)
            staged[s].buttons |= map_ps5_to_switch_buttons(injected & ~inj->menu_buttons, 0, 0);
        /* On a missed menu read, keep the last button state and clear pending aim with zero samples. */
        if (gyro_report[s] || (!allowed && d->connected && g_slots[s].motion_on && orbitals_gyro_wanted())) {
            u16 zl = (u16)((uint32_t)d->l2 * 128u);
            /* The gyro controls use SDL gamepad button indices. */
            uint32_t gameplay = d->buttons & ~g_slots[s].menu_buttons;
            u32 buttons = 0;
            if (gameplay & PS5_BTN_L3)       buttons |= 1u << 7;
            if (gameplay & PS5_BTN_R3)       buttons |= 1u << 8;
            if (gameplay & PS5_BTN_TOUCHPAD) buttons |= 1u << 20;
            orbitals_gyro_pad(s, (u32)(s + 1), 0x054Cu, 0x0CE6u, buttons, zl,
                              have_sample[s] ? &samples[s] : NULL, have_sample[s] ? 1 : 0, 1, allowed);
        }
        *pads[s] = staged[s];
        __atomic_store_n(conns[s], connected, __ATOMIC_RELEASE);
        hid_rumble_update(s, connected ? (u32)(s + 1) : 0u, !g_quit);
    }
}

void frontend_frame(void) {}
