import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_replacement_pad_starts_a_new_gyro_session(tmp_path):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("a macOS or Linux C compiler is required")

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "reconnect.c"
    source.write_text(r"""
#include <time.h>
#include "orbitals_input.c"

static u64 now = 1000000000;
static int test_clock(clockid_t id, struct timespec *ts) {
    ts->tv_sec = now / 1000000000;
    ts->tv_nsec = now % 1000000000;
    return 0;
}
#define clock_gettime test_clock
#include "orbitals_backend_ps5.c"
#undef clock_gettime

PadState g_pad, g_pad2;
int g_pad1_connected, g_pad2_connected;
volatile int g_quit;
char g_datadir[1024];
static int guest = 2, online = 1, generation = 1, read_error;

u64 plat_ns(void) { return now; }
int plat_mkdir(const char *p) { return 0; }
void ini_set(const char *k, const char *v) {}
void logf_(int level, const char *fmt, ...) {}
void orbitals_ps5_klog(const char *msg) {}
void hid_rumble_update(int player, u32 id, int enabled) {}
int orbitals_hud_update_pad(u32 a, u32 pressed, int b, u32 c, int d, u64 time) { return 0; }
int32_t sceUserServiceInitialize(const void *p) { return 0; }
int32_t sceUserServiceGetInitialUser(int32_t *uid) { *uid = 1; return 0; }
int32_t sceUserServiceGetLoginUserIdList(OrbPs5UserIdList *list) {
    list->user_id[0] = 1;
    list->user_id[1] = guest;
    return 0;
}
int32_t scePadInit(void) { return 0; }
int32_t scePadGetHandle(int32_t uid, int32_t type, int32_t index) { return uid == 1 ? 1 : 2; }
int32_t scePadOpen(int32_t uid, int32_t type, int32_t index, const void *p) { return -1; }
int32_t scePadClose(int32_t h) { return 0; }
int32_t scePadSetVibrationMode(int32_t h, int32_t mode) { return 0; }
int32_t scePadSetVibration(int32_t h, const void *v) { return 0; }
int32_t scePadSetMotionSensorState(int32_t h, bool enabled) { return 0; }
int32_t scePadReadState(int32_t h, void *data) {
    OrbPs5PadData *d = data;
    if (h == 2 && read_error) return -1;
    d->connected = h == 1 || online;
    d->connected_count = h == 1 ? 1 : generation;
    d->angular_velocity.x = 1.0f;
    d->acceleration.y = 1.0f;
    return 0;
}
static void poll(void) {
    now += 10000000;
    g_inj_last_poll_ns = now;
    video_poll();
}
static void toggle_off(int slot) {
    orbitals_gyro_pad(slot, slot + 1, 0x054c, 0x0ce6, 1u << 20, 0, NULL, 0, 1, 1);
}
int main(void) {
    orbitals_input_ini("gyro", "always");
    orbitals_input_ini("gyro_button_mode", "toggle");
    poll();
    toggle_off(0);
    toggle_off(1);
    poll();
    if (!P[0].toggled_off || !P[1].toggled_off) return 1;

    read_error = 1;
    poll();
    read_error = 0;
    poll();
    if (!P[1].toggled_off) return 2;

    /* Sign out and assign the next user in the same rescan, reusing the pad handle. */
    guest = 3;
    now += 500000000;
    Acc[1].pitch = 42;
    poll();
    if (g_slots[1].user_id != guest || P[1].toggled_off || Acc[1].pitch != 0) return 3;
    poll();
    if (Acc[1].pitch <= 0) return 4;

    toggle_off(1);
    online = 0;
    g_inj[1].keepalive_ns = now + 100000000;
    poll();
    if (!g_pad2_connected || P[1].id || Acc[1].pitch != 0) return 5;
    online = 1;
    poll();
    if (P[1].toggled_off || Acc[1].pitch != 0) return 6;

    /* A reconnect between polls can also arrive as a new generation on a live handle. */
    toggle_off(1);
    ++generation;
    poll();
    if (P[1].toggled_off || Acc[1].pitch != 0) return 7;
    poll();
    return Acc[1].pitch <= 0 || !P[0].toggled_off;
}
""")
    binary = tmp_path / "reconnect"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([
        cc, "-std=gnu11", "-fshort-wchar", "-ffunction-sections", "-fdata-sections", strip,
        "-I", root / "third_party/upstream/runtime", "-I", root / "ps5", source, "-lm", "-o", binary,
    ], check=True)
    subprocess.run([binary], check=True, cwd=tmp_path)
