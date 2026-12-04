# SPDX-License-Identifier: GPL-3.0-or-later
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def audio_service(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or cc is None:
        pytest.skip("a POSIX host C compiler is required")
    tmp = tmp_path_factory.mktemp("audio_service")
    source = tmp / "service.c"
    source.write_text(r"""
#include "orbitals_audio_ps5.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static int ready, init_failures, port_failures;
static int inits, opens, closes;

int32_t sceAudioOutInit(void) {
    ++inits;
    if (ready || inits <= init_failures) return -1;
    ready = 1;
    return 0;
}
int32_t sceAudioOutOpen(int32_t user, int32_t type, int32_t index,
                        uint32_t frames, uint32_t hz, uint32_t param) {
    ++opens;
    return ready && opens > port_failures ? 5 : -1;
}
int32_t sceAudioOutClose(int32_t handle) { CHECK(handle == 5); ++closes; return 0; }
int32_t sceAudioOutOutput(int32_t handle, const void *buf) { return 0; }
int32_t sceKernelUsleep(uint32_t us) { return 0; }
int32_t scePthreadSetprio(pthread_t thread, int prio) { return 0; }
void orbitals_ps5_klog(const char *msg) {}

int main(int argc, char **argv) {
    ready = atoi(argv[1]);
    init_failures = atoi(argv[2]);
    port_failures = atoi(argv[3]);
    int retries = atoi(argv[4]), expected_inits = atoi(argv[5]);
    for (int i = 0; i < retries; ++i) {
        CHECK(!orbitals_audio_ps5_open());
        orbitals_audio_ps5_close();
        CHECK(!closes);
    }
    CHECK(orbitals_audio_ps5_open());
    CHECK(orbitals_audio_ps5_open());
    CHECK(opens == retries + 1 && inits == expected_inits);
    orbitals_audio_ps5_close();
    CHECK(orbitals_audio_ps5_open());
    CHECK(opens == retries + 2 && inits == expected_inits);
    orbitals_audio_ps5_close();
    CHECK(closes == 2);
    return 0;
}
""", encoding="utf-8")
    runner = tmp / "service"
    ps5 = Path(__file__).resolve().parents[1] / "ps5"
    subprocess.run([cc, "-std=c11", "-fshort-wchar", "-pthread", "-I", ps5, source, "-o", runner],
                   check=True)
    return runner


@pytest.mark.parametrize(("ready", "init_failures", "port_failures", "retries", "inits"), [
    (0, 2, 0, 2, 3),   # transient service failures
    (0, 0, 2, 2, 1),   # successful service init survives port failures
    (0, 2, 4, 4, 3),   # service and port become available on different attempts
    (1, 0, 0, 0, 1),   # service already initialized by another client
    (1, 0, 2, 2, 3),   # externally initialized service, port temporarily busy
])
def test_audio_service_retries_until_ready(audio_service, ready, init_failures, port_failures,
                                          retries, inits):
    args = (ready, init_failures, port_failures, retries, inits)
    subprocess.run([audio_service, *map(str, args)], check=True, timeout=5)
