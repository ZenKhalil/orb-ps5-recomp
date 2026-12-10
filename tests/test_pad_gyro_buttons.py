# SPDX-License-Identifier: GPL-3.0-or-later
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def poll_gyro(tmp_path_factory):
    cc = shutil.which("cc")
    if sys.platform not in ("darwin", "linux") or cc is None:
        pytest.skip("a macOS or Linux C compiler is required")
    root = Path(__file__).resolve().parents[1]
    build = tmp_path_factory.mktemp("gyro")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, build / "staged")
    source = build / "controller.c"
    source.write_text(r"""
#include <time.h>
#include "orbitals_input.c"
#include "orbitals_plat_ps5.h"
#undef ORBITALS_PS5_INPUT_CMD
#define ORBITALS_PS5_INPUT_CMD "cmd_input.txt"

static u64 tick = 1000000000;
static int pad_clock(clockid_t id, struct timespec *ts) {
    ts->tv_sec = tick / 1000000000;
    ts->tv_nsec = tick % 1000000000;
    return 0;
}
#define clock_gettime pad_clock
#include "orbitals_backend_ps5.c"
#undef clock_gettime

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

PadState g_pad, g_pad2;
int g_pad1_connected, g_pad2_connected;
volatile int g_quit;
char g_datadir[1024];
static uint32_t buttons[2];
static int missing_p1, missing_p2, offline[2], moving[2];
static uint8_t connection_count[2];
static uint64_t report_us[2];
u64 plat_ns(void) { return tick; }
int plat_mkdir(const char *p) { return 0; }
void ini_set(const char *k, const char *v) {}
void logf_(int lvl, const char *fmt, ...) {}
void orbitals_ps5_klog(const char *msg) {}
void hid_rumble_update(int player, u32 id, int enabled) {}
#undef ORBITALS_PS5_DATA_ROOT
#define ORBITALS_PS5_DATA_ROOT "."
#include "orbitals_hud_ps5.c"
void orbitals_scene_request(int height) {}
int32_t sceUserServiceInitialize(const void *p) { return 0; }
int32_t sceUserServiceGetInitialUser(int32_t *uid) { *uid = 1; return 0; }
int32_t sceUserServiceGetLoginUserIdList(OrbPs5UserIdList *list) {
    list->user_id[0] = 1; list->user_id[1] = 2; return 0;
}
int32_t scePadInit(void) { return 0; }
int32_t scePadGetHandle(int32_t uid, int32_t type, int32_t index) { return uid; }
int32_t scePadOpen(int32_t uid, int32_t type, int32_t index, const void *p) { return uid; }
int32_t scePadClose(int32_t h) { return 0; }
int32_t scePadSetVibrationMode(int32_t h, int32_t mode) { return 0; }
int32_t scePadSetMotionSensorState(int32_t h, bool enabled) { return 0; }
int32_t scePadSetVibration(int32_t h, const void *v) { return 0; }
int32_t scePadReadState(int32_t h, void *data) {
    if (h == 1 ? missing_p1 : missing_p2) return -1;
    OrbPs5PadData *d = data;
    d->connected_count = connection_count[h-1];
    d->connected = !offline[h-1]; d->buttons = buttons[h-1];
    d->timestamp_us = report_us[h-1];
    if (offline[h-1]) memset((uint8_t *)data + 0x4d, 0xa5, 3);  /* ABI padding */
    d->lx = d->ly = d->rx = d->ry = 128;
    if (moving[h-1]) {
        d->lx = 202; d->ly = 45; d->rx = 29; d->ry = 203;
        d->l2 = 220; d->r2 = 255;
    }
    d->angular_velocity.x = 1.f; d->acceleration.y = 1.f;
    return 0;
}
static void step(uint32_t p1, uint32_t p2) {
    tick += 10000000;
    buttons[0] = p1; buttons[1] = p2;
    video_poll();
}
static void inject(const char *command, uint32_t physical) {
    FILE *f = fopen(ORBITALS_PS5_INPUT_CMD, "w");
    CHECK(f && fputs(command, f) >= 0 && fclose(f) == 0);
    g_inj_last_poll_ns = 0;
    step(physical, 0);
    CHECK(access(ORBITALS_PS5_INPUT_CMD, F_OK) == -1);
}
static void poll(uint32_t p1, uint32_t p2) {
    Acc[0].pitch = Acc[1].pitch = 0;
    step(p1, p2);
}
static double pending(int s) {
    return G.latest ? (Acc[s].rate_ns ? Acc[s].rate_pitch : 0) : Acc[s].pitch;
}
static int check_menu(const char *delivery, const char *opening) {
    int held = !strcmp(opening, "held");
    int toggled = held || !strcmp(opening, "released");
    uint32_t button = held ? PS5_BTN_TOUCHPAD : 0;
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_delivery", delivery);
    step(0, 0); step(0, 0);
    if (pending(0) <= 0 || pending(1) <= 0) return 1;

    orbitals_hud_cycle_mode();  /* mini */
    orbitals_hud_cycle_mode();  /* compact */
    if (toggled) {
        orbitals_input_ini("gyro_button_mode", "toggle");
        step(PS5_BTN_TOUCHPAD, 0);
        if (!held) step(0, 0);
    }
    missing_p1 = strcmp(opening, "connected") != 0;
    step(button | PS5_BTN_CREATE, PS5_BTN_L3 | PS5_BTN_R3);  /* P2 opens the deck */
    if (!orbitals_hud_menu_open() || g_pad.buttons || pending(0) || pending(1) <= 0) return 2;
    if (toggled && (!P[0].toggled_off || P[0].button_was != held)) return 5;
    missing_p1 = 0;
    for (int i = 0; i < 10; ++i) {
        step(button, 0);
        if (pending(0) || pending(1) <= 0) return 3;
    }
    step(button | PS5_BTN_CIRCLE, 0);  /* this poll is consumed even though it closes the deck */
    if (orbitals_hud_menu_open() || g_pad.buttons || pending(0) || pending(1) <= 0) return 4;
    step(0, 0);
    if (toggled) {
        if (pending(0)) return 6;
        step(PS5_BTN_TOUCHPAD, 0);  /* next press turns aiming back on */
    }
    return pending(0) <= 0 || pending(1) <= 0;
}
static void check_menu_toggle(const char *button, int opener, int initially_off) {
    const uint32_t chord = PS5_BTN_L3 | PS5_BTN_R3;
    uint32_t press = !strcmp(button, "l3") ? PS5_BTN_L3 :
                     !strcmp(button, "r3") ? PS5_BTN_R3 : PS5_BTN_TOUCHPAD;
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_delivery", "latest");
    orbitals_input_ini("gyro_button", button);
    orbitals_input_ini("gyro_button_mode", "toggle");
    step(0, 0);
    if (initially_off) { step(press, 0); step(0, 0); }
    orbitals_hud_cycle_mode();
    orbitals_hud_cycle_mode();

    step(opener == 1 ? chord : 0, opener == 2 ? chord : 0);
    CHECK(orbitals_hud_menu_open() && P[0].toggled_off == initially_off && !P[1].toggled_off);
    step(0, 0);
    step(press, press);  /* only P2's gameplay press should toggle */
    CHECK(!pending(0) && P[0].toggled_off == initially_off && P[1].toggled_off);
    missing_p1 = 1;
    step(press, 0);
    missing_p1 = 0;
    for (int i = 0; i < 30; ++i) step(press, 0);

    if (opener == 1) {
        step(press | PS5_BTN_CIRCLE, 0);  /* held from inside the deck */
    } else {
        step(0, 0);
        step(press, chord);  /* fresh P1 press on the poll that closes the deck */
    }
    CHECK(!orbitals_hud_menu_open() && !g_pad.buttons && !pending(0));
    step(press, 0);
    CHECK(P[0].toggled_off == initially_off && P[1].toggled_off);
    CHECK((pending(0) > 0) == !initially_off);
    step(0, 0);
    step(press, press);
    CHECK(P[0].toggled_off != initially_off && !P[1].toggled_off);
}
static void check_staggered_chord(int opener, int bound_first, int initially_off) {
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_button", "l3");
    orbitals_input_ini("gyro_button_mode", "toggle");
    step(0, 0);
    uint32_t first = bound_first ? PS5_BTN_L3 : PS5_BTN_R3;
    uint32_t chord = PS5_BTN_L3 | PS5_BTN_R3;
    int slot = opener - 1;
    if (initially_off) {
        step(slot ? 0 : PS5_BTN_L3, slot ? PS5_BTN_L3 : 0);
        step(0, 0);
    }
    orbitals_hud_cycle_mode();
    orbitals_hud_cycle_mode();
    step(slot ? 0 : first, slot ? first : 0);
    CHECK(P[slot].toggled_off == (initially_off ^ bound_first));
    step(slot ? 0 : chord, slot ? chord : 0);
    CHECK(orbitals_hud_menu_open() && P[slot].toggled_off == initially_off);
    for (int i = 0; i < 10; ++i) step(slot ? 0 : PS5_BTN_L3, slot ? PS5_BTN_L3 : 0);
    step(PS5_BTN_CIRCLE | (slot ? 0 : PS5_BTN_L3), slot ? PS5_BTN_L3 : 0);
    CHECK(!orbitals_hud_menu_open() && P[slot].toggled_off == initially_off);
    step(0, 0);
    step(slot ? 0 : PS5_BTN_L3, slot ? PS5_BTN_L3 : 0);
    CHECK(P[slot].toggled_off != initially_off);
}
static void check_chord_policy(int pause, int accepted) {
    const uint32_t chord = PS5_BTN_L3 | PS5_BTN_R3;
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_button", "r3");
    orbitals_input_ini("gyro_button_mode", pause ? "pause" : "toggle");
    poll(0, 0); poll(0, 0);
    poll(0, chord);  /* OFF -> MINI, starts the HUD debounce window */
    poll(0, 0);
    if (accepted)
        for (int i = 0; i < 26; ++i) poll(0, 0);
    poll(PS5_BTN_R3, 0);
    CHECK(Acc[0].pitch == 0 && P[0].toggled_off == !pause);
    poll(chord, 0);
    CHECK(orbitals_hud_get_mode() == (accepted ? ORB_HUD_COMPACT : ORB_HUD_MINI));
    CHECK(P[0].toggled_off == (!pause && !accepted));
    if (pause) CHECK(Acc[0].pitch == 0);
    poll(0, 0);
    CHECK((Acc[0].pitch > 0) == (pause || accepted));
}
static void check_replacement(void) {
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_button_mode", "toggle");
    step(0, 0);
    orbitals_hud_cycle_mode();
    orbitals_hud_cycle_mode();
    step(PS5_BTN_TOUCHPAD, PS5_BTN_L3 | PS5_BTN_R3);
    for (int i = 0; i < 10; ++i) step(PS5_BTN_TOUCHPAD, 0);
    step(PS5_BTN_TOUCHPAD | PS5_BTN_CIRCLE, 0);
    CHECK(!orbitals_hud_menu_open() && !P[0].toggled_off);
    ++connection_count[0];
    step(PS5_BTN_TOUCHPAD, 0);
    CHECK(P[0].toggled_off);
}
static void check_menu_exit_press(int close_with_cross) {
    uint32_t close_button = close_with_cross ? PS5_BTN_CROSS : PS5_BTN_CIRCLE;
    u64 guest = 1ULL << (close_with_cross ? SW_B : SW_A);
    step(0, 0);
    orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode();
    CHECK(orbitals_hud_menu_open());
    if (close_with_cross) {
        step(PS5_BTN_UP, 0);  /* Wrap from the first item to Close Deck. */
        for (int i = 0; i < 10; ++i) step(0, 0);
    }
    step(close_button, close_button);
    CHECK(!orbitals_hud_menu_open() && !g_pad.buttons && g_pad2.buttons == guest);
    for (int i = 0; i < 10; ++i) {
        step(close_button | PS5_BTN_SQUARE, close_button);
        CHECK(g_pad.buttons == (1ULL << SW_Y) && g_pad2.buttons == guest);
    }
    missing_p1 = 1;
    step(close_button, 0);
    missing_p1 = 0;
    step(close_button, 0);
    CHECK(!g_pad.buttons);
    step(0, 0);
    step(close_button, 0);
    CHECK(g_pad.buttons == guest);
}

static void check_injected_exit(const char *mode) {
    const u64 a = 1ULL << SW_A, y = 1ULL << SW_Y;
    step(0, 0);
    inject("P2: CIRCLE 1000", 0);
    orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode();
    CHECK(orbitals_hud_menu_open());
    if (!strcmp(mode, "physical")) {
        step(PS5_BTN_CIRCLE, 0);
        CHECK(!orbitals_hud_menu_open() && !g_pad.buttons && g_pad2.buttons == a);
        inject("CIRCLE 20", PS5_BTN_CIRCLE);
        CHECK(g_pad.buttons == a);  /* New injection while the physical press is captured. */
        step(PS5_BTN_CIRCLE, 0);
        CHECK(g_pad.buttons == a);
        step(PS5_BTN_CIRCLE, 0);
        CHECK(!g_pad.buttons);  /* Injected press expired. Physical one is still held. */
        step(0, 0);
        step(PS5_BTN_CIRCLE, 0);
        CHECK(g_pad.buttons == a);
    } else {
        missing_p1 = 1;
        inject("P1: CIRCLE 100", 0);
        CHECK(!orbitals_hud_menu_open() && !g_pad.buttons && g_pad2.buttons == a);
        step(0, 0);
        CHECK(!g_pad.buttons && g_pad1_connected);
        if (!strcmp(mode, "replacement")) {
            missing_p1 = 0;
            ++connection_count[0];
            step(PS5_BTN_SQUARE, 0);
            CHECK(g_pad.buttons == y);
            step(PS5_BTN_CIRCLE, 0);
            CHECK(g_pad.buttons == a);  /* Independent physical press. */
            step(0, 0);
            CHECK(!g_pad.buttons);
            inject("SQUARE 100", 0);
            CHECK(g_pad.buttons == y);
        } else {
            inject("CIRCLE 30", 0);
            CHECK(!g_pad.buttons);  /* Extending the same hold keeps it captured. */
            step(0, 0); step(0, 0);
            CHECK(!g_pad.buttons);
            inject("CIRCLE 20", 0);  /* New command arrives exactly at the old deadline. */
            CHECK(g_pad.buttons == a);
        }
    }
    CHECK(g_pad2.buttons == a);
}

static void check_menu_circle_overlap(int physical_first) {
    const uint32_t circle = PS5_BTN_CIRCLE, held = physical_first ? circle : 0;
    const u64 a = 1ULL << SW_A;
    step(0, 0);
    orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode();
    if (physical_first) step(circle, 0);
    else inject("CIRCLE 200", 0);
    CHECK(g_pad.buttons == a);
    step(held, PS5_BTN_L3 | PS5_BTN_R3);  /* P2 opens the deck while P1 holds Circle. */
    for (int i = 0; i < 10; ++i) step(held, circle);
    CHECK(orbitals_hud_menu_open() && !g_pad.buttons && g_pad2.buttons == a);

    if (physical_first) inject("CIRCLE 200", held);
    else step(circle, 0);
    CHECK(!orbitals_hud_menu_open() && !g_pad.buttons);
    step(circle, 0);
    CHECK(g_pad.buttons == a);  /* The source held before the menu is still allowed. */
    if (physical_first) step(0, 0);
    else { tick += 200000000; step(circle, 0); }
    CHECK(!g_pad.buttons);  /* Only the source that closed the menu is still held. */
}

static void check_menu_circle_deadline(int elapsed_ms) {
    step(0, 0);
    orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode();
    inject("CIRCLE 300", 0);
    u64 start = tick;
    step(0, PS5_BTN_L3 | PS5_BTN_R3);
    CHECK(orbitals_hud_menu_open());

    /* inject() advances the final 10 ms. No release is sampled between commands. */
    tick = start + (elapsed_ms - 10) * 1000000ULL;
    inject("CIRCLE 300", 0);
    CHECK(orbitals_hud_menu_open() == (elapsed_ms < 300) && !g_pad.buttons);
    step(0, 0);
    CHECK(!g_pad.buttons);
}

static void check_menu_circle_debounce(void) {
    step(PS5_BTN_CIRCLE, 0);
    orbitals_hud_cycle_mode(); orbitals_hud_cycle_mode();
    step(PS5_BTN_CIRCLE, PS5_BTN_L3 | PS5_BTN_R3);
    step(PS5_BTN_CIRCLE | PS5_BTN_DOWN, 0);
    inject("CIRCLE 100", PS5_BTN_CIRCLE);  /* Inside the navigation debounce window. */
    for (int i = 0; i < 12; ++i) step(PS5_BTN_CIRCLE, 0);
    CHECK(orbitals_hud_menu_open() && !g_pad.buttons);
    inject("CIRCLE 100", PS5_BTN_CIRCLE);  /* A fresh press after the window. */
    CHECK(!orbitals_hud_menu_open() && !g_pad.buttons);
}

static void check_missed_read(int slot, const char *mode) {
    PadState *pad = slot ? &g_pad2 : &g_pad;
    int *connected = slot ? &g_pad2_connected : &g_pad1_connected;
    int *missing = slot ? &missing_p2 : &missing_p1;
    const uint32_t button = PS5_BTN_SQUARE;
    orbitals_input_ini("gyro", "always");
    moving[slot] = 1;
    if (!strcmp(mode, "startup")) {
        *missing = 1;
        step(button, button);
        CHECK(!*connected && !pad->buttons && !pad->lx);
        *missing = 0;
    }
    step(button, button);
    step(button, button);
    PadState held = *pad;
    CHECK(*connected && held.lx > 0 && held.ly > 0 && held.rx < 0 && held.ry < 0);
    CHECK((held.buttons & 0x308) == 0x308);  /* Y and both analog triggers */
    u64 last_sample = P[slot].last_t;
    *missing = 1;
    moving[slot] = 0;
    for (int i = 0; i < 2; ++i) {
        tick += 6666667;  /* step() supplies the other 10 ms of a 60 Hz poll */
        poll(0, 0);
        CHECK(*connected && pad->buttons == held.buttons);
        CHECK(pad->lx == held.lx && pad->ly == held.ly && pad->rx == held.rx && pad->ry == held.ry);
        CHECK(!pending(slot) && P[slot].last_t == last_sample);
        CHECK(!((slot ? g_pad : g_pad2).buttons));
        if (!strcmp(mode, "disconnect")) {
            *missing = 0;
            offline[slot] = 1;
            step(0, 0);
            CHECK(!*connected && !pad->buttons && !pad->lx && !P[slot].id);
            return;
        }
    }
    if (!strcmp(mode, "timeout")) {
        step(0, 0);
        CHECK(!*connected && !pad->buttons && !pad->lx && !pad->ry);
    }
    *missing = 0;
    step(0, 0);
    CHECK(*connected && !pad->buttons && !pad->lx && !pad->ly && !pad->rx && !pad->ry);
}

static void check_report_time(int slot, const char *mode, const char *delivery) {
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_delivery", delivery);
    if (!strcmp(mode, "fallback")) {
        report_us[slot] = UINT64_MAX;
        poll(0, 0);
        poll(0, 0);
        CHECK(P[slot].last_t == tick && pending(slot) > 0);
        return;
    }
    report_us[slot] = 1000000;
    poll(0, 0);
    report_us[slot] += 10000;
    poll(0, 0);
    CHECK(pending(slot) > 0);
    u64 last = P[slot].last_t, published = Acc[slot].rate_ns;
    if (!strcmp(mode, "duplicate")) {
        for (int i = 0; i < 8; ++i) {
            poll(0, 0);
            CHECK(Acc[slot].pitch == 0 && Acc[slot].rate_ns == published);
            CHECK(P[slot].last_t == last && pending(1-slot) > 0);
        }
        poll(PS5_BTN_TOUCHPAD, PS5_BTN_TOUCHPAD);
        CHECK(!pending(slot) && P[slot].button_was);  /* buttons remain live */
    } else if (!strcmp(mode, "reconnect")) {
        ++connection_count[slot];
        poll(0, 0);  /* A new pad may reuse the old timestamp. */
        CHECK(!pending(slot));
    } else {
        if (!strcmp(mode, "reset")) report_us[slot] = 5000;
        else report_us[slot] += 60000;  /* long sensor gap despite a fast poll */
        poll(0, 0);
        CHECK(!Acc[slot].pitch && Acc[slot].rate_ns == published);
    }
    report_us[slot] += 16000;
    tick += 26000000;  /* The host polls after 36 ms, but only 16 ms of motion elapsed. */
    poll(0, 0);
    CHECK(pending(slot) > 0);
    if (G.latest) CHECK(Acc[slot].rate_ns == tick);
    else CHECK(fabs(Acc[slot].pitch - RAD2DEG * .016 * 1.5) < .00001);
}

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "report-time")) {
        check_report_time(atoi(argv[2]), argv[3], argv[4]);
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "missed-read")) {
        check_missed_read(atoi(argv[2]), argv[3]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "circle-overlap")) {
        check_menu_circle_overlap(atoi(argv[2]));
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "circle-deadline")) {
        check_menu_circle_deadline(atoi(argv[2]));
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "circle-debounce")) {
        check_menu_circle_debounce();
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "injected-exit")) {
        check_injected_exit(argv[2]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "menu-exit-press")) {
        check_menu_exit_press(atoi(argv[2]));
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "policy")) {
        check_chord_policy(atoi(argv[2]), atoi(argv[3]));
        return 0;
    }
    if (argc == 5 && !strcmp(argv[1], "staggered")) {
        check_staggered_chord(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "replacement")) {
        check_replacement();
        return 0;
    }
    if (argc == 5 && !strcmp(argv[1], "menu-toggle")) {
        check_menu_toggle(argv[2], atoi(argv[3]), atoi(argv[4]));
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "menu")) return check_menu(argv[2], argv[3]);
    if (argc != 3) return 9;
    uint32_t b = (uint32_t)strtoul(argv[1], NULL, 0);
    orbitals_input_ini("gyro", "always");
    if (strcmp(argv[2], "touchpad")) orbitals_input_ini("gyro_button", argv[2]);
    poll(0, 0); poll(PS5_BTN_CROSS, 0);
    if (Acc[0].pitch <= 0 || Acc[1].pitch <= 0) return 1;
    poll(b, 0);
    if (Acc[0].pitch != 0 || Acc[1].pitch <= 0) return 2;
    poll(0, b);
    if (Acc[0].pitch <= 0 || Acc[1].pitch != 0) return 3;
    orbitals_input_ini("gyro_button_mode", "toggle");
    poll(0, 0); poll(b, 0); poll(b, 0); poll(0, 0);
    if (Acc[0].pitch != 0 || Acc[1].pitch <= 0) return 4;
    poll(b, 0);
    return Acc[0].pitch <= 0;
}
""", encoding="utf-8")
    binary = build / "controller"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([
        cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections", "-fdata-sections", strip,
        "-I", str(staged), "-I", str(root / "third_party" / "upstream" / "runtime"), "-I", str(root / "ps5"),
        str(source), "-lm", "-o", str(binary),
    ], check=True)
    return binary


@pytest.mark.parametrize(("button", "mask"), [("touchpad", "0x100000"), ("l3", "0x02"), ("r3", "0x04")])
def test_dualsense_gyro_pause_and_toggle(poll_gyro, button, mask):
    subprocess.run([str(poll_gyro), mask, button], cwd=poll_gyro.parent, check=True, timeout=5)


@pytest.mark.parametrize("delivery", ["samples", "latest"])
@pytest.mark.parametrize("opening", ["connected", "missing", "held", "released"])
def test_control_deck_blocks_player_one_gyro(poll_gyro, tmp_path, delivery, opening):
    subprocess.run([poll_gyro, "menu", delivery, opening], cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("button", ["touchpad", "l3", "r3"])
@pytest.mark.parametrize("opener", [1, 2])
@pytest.mark.parametrize("initially_off", [False, True])
def test_control_deck_preserves_gyro_toggle(poll_gyro, tmp_path, button, opener, initially_off):
    subprocess.run([poll_gyro, "menu-toggle", button, str(opener), str(int(initially_off))],
                   cwd=tmp_path, check=True, timeout=5)


def test_replacement_pad_can_use_a_button_captured_from_previous_pad(poll_gyro, tmp_path):
    subprocess.run([poll_gyro, "replacement"], cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("opener", [1, 2])
@pytest.mark.parametrize("bound_first", [False, True])
@pytest.mark.parametrize("initially_off", [False, True])
def test_staggered_chord_restores_toggle(poll_gyro, tmp_path, opener, bound_first, initially_off):
    subprocess.run([poll_gyro, "staggered", str(opener), str(int(bound_first)), str(int(initially_off))],
                   cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("pause", [False, True])
@pytest.mark.parametrize("accepted", [False, True])
def test_gyro_stick_respects_hud_debounce_and_pause_mode(poll_gyro, tmp_path, pause, accepted):
    subprocess.run([poll_gyro, "policy", str(int(pause)), str(int(accepted))],
                   cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("close_with_cross", [False, True], ids=["circle", "close-deck-item"])
def test_menu_exit_press_stays_out_of_gameplay(poll_gyro, tmp_path, close_with_cross):
    subprocess.run([poll_gyro, "menu-exit-press", str(int(close_with_cross))],
                   cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("mode", ["physical", "replacement", "expiry"])
def test_injected_and_physical_menu_presses_are_independent(poll_gyro, tmp_path, mode):
    subprocess.run([poll_gyro, "injected-exit", mode], cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("physical_first", [False, True], ids=["injected-held", "physical-held"])
def test_menu_circle_from_second_source(poll_gyro, tmp_path, physical_first):
    subprocess.run([poll_gyro, "circle-overlap", str(int(physical_first))],
                   cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("elapsed_ms", [299, 300, 301], ids=["extended", "at-expiry", "after-expiry"])
def test_menu_circle_at_command_deadline(poll_gyro, tmp_path, elapsed_ms):
    subprocess.run([poll_gyro, "circle-deadline", str(elapsed_ms)], cwd=tmp_path, check=True, timeout=5)


def test_overlapping_circle_obeys_menu_debounce(poll_gyro, tmp_path):
    subprocess.run([poll_gyro, "circle-debounce"], cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("slot", [0, 1], ids=["p1", "p2"])
@pytest.mark.parametrize("mode", ["startup", "recovery", "disconnect", "timeout"])
def test_transient_read_error_preserves_movement(poll_gyro, tmp_path, slot, mode):
    subprocess.run([poll_gyro, "missed-read", str(slot), mode], cwd=tmp_path, check=True, timeout=5)


@pytest.mark.parametrize("slot", [0, 1], ids=["p1", "p2"])
@pytest.mark.parametrize("mode", ["duplicate", "reconnect", "reset", "gap", "fallback"])
@pytest.mark.parametrize("delivery", ["samples", "latest"])
def test_gyro_uses_fresh_controller_reports(poll_gyro, tmp_path, slot, mode, delivery):
    subprocess.run([poll_gyro, "report-time", str(slot), mode, delivery],
                   cwd=tmp_path, check=True, timeout=5)
