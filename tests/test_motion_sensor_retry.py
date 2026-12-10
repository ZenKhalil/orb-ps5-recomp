import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_sensor_retry_requires_a_connected_physical_read(tmp_path):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("the pad fixture requires a macOS or Linux C compiler")
    root = Path(__file__).resolve().parents[1]
    fixture = tmp_path / "pad.c"
    fixture.write_text(r"""
#include <time.h>
#include <stdint.h>
static uint64_t now;
static int pad_clock(clockid_t id, struct timespec *t) {
    t->tv_sec = now / 1000000000;
    t->tv_nsec = now % 1000000000;
    return 0;
}
#define clock_gettime pad_clock
#include "orbitals_backend_ps5.c"
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s\n", #x); return 1; } } while (0)

PadState g_pad, g_pad2;
int g_pad1_connected, g_pad2_connected;
volatile int g_quit;
static int calls[4], samples[2], second_user = 2, physical = 1, read_result;
void orbitals_ps5_klog(const char *msg) {}
void hid_rumble_update(int p, u32 id, int enabled) {}
int orbitals_hud_update_pad(uint32_t a, uint32_t pressed, int b, uint32_t c, int d, uint64_t t) { return 0; }
int orbitals_gyro_wanted(void) { return 1; }
void orbitals_gyro_pad(int s, u32 id, u16 vid, u16 pid, u32 buttons, u16 zl,
                       const PadMotion *m, int n, int has_gyro, int allowed) { samples[s] += n; }
int32_t sceUserServiceInitialize(const void *p) { return 0; }
int32_t sceUserServiceGetInitialUser(int32_t *uid) { *uid = 1; return 0; }
int32_t sceUserServiceGetLoginUserIdList(OrbPs5UserIdList *list) {
    list->user_id[0] = 1; list->user_id[1] = second_user; return 0;
}
int32_t scePadInit(void) { return 0; }
int32_t scePadGetHandle(int32_t uid, int32_t type, int32_t index) { return uid; }
int32_t scePadOpen(int32_t uid, int32_t type, int32_t index, const void *p) { return -1; }
int32_t scePadClose(int32_t handle) { return 0; }
int32_t scePadSetVibrationMode(int32_t handle, int32_t mode) { return 0; }
int32_t scePadSetVibration(int32_t handle, const void *v) { return 0; }
int32_t scePadSetMotionSensorState(int32_t handle, bool enable) {
    if (!enable || handle < 1 || handle > 3) return -1;
    return ++calls[handle] >= handle ? 0 : -1;
}
int32_t scePadReadState(int32_t handle, void *data) {
    ((OrbPs5PadData *)data)->connected = handle == 1 || physical;
    return handle == 1 ? 0 : read_result;
}
static void poll_ms(unsigned ms) {
    now = (uint64_t)ms * 1000000;
    g_inj_last_poll_ns = now;
    video_poll();
}

int main(void) {
    poll_ms(1000);
    CHECK(calls[1] == 1 && calls[2] == 1 && samples[1] == 0);
    poll_ms(1499);
    CHECK(calls[2] == 1);
    read_result = -1;
    poll_ms(1500);  /* Retain held controls, but defer enabling sensors until a good read. */
    CHECK(g_pad2_connected && calls[2] == 1 && samples[1] == 0);
    read_result = 0;
    physical = 0;
    g_inj[1].keepalive_ns = 6000000000ULL;
    poll_ms(1501);
    CHECK(g_pad2_connected && calls[2] == 1);
    physical = 1;
    read_result = -1;
    poll_ms(2000);
    CHECK(g_pad2_connected && calls[2] == 1);
    read_result = 0;
    poll_ms(2001);
    CHECK(calls[2] == 2 && samples[1] == 1);
    poll_ms(2500);
    CHECK(calls[1] == 1 && calls[2] == 2 && samples[1] == 2);
    second_user = 3;
    poll_ms(3000);
    CHECK(calls[3] == 1);
    poll_ms(3499);
    CHECK(calls[3] == 1);
    poll_ms(3500);
    CHECK(calls[3] == 2);
    second_user = -1;
    poll_ms(4000);
    CHECK(calls[3] == 2 && g_slots[1].handle == -1);
    return 0;
}
""")
    binary = tmp_path / "pad"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", root / "ps5", "-I",
                    root / "third_party/upstream/runtime", fixture, "-o", binary], check=True)
    subprocess.run([binary], check=True, cwd=tmp_path)
