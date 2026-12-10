"""Exercise the staged mixer clock startup and the main loop's fallback."""

import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def clock_startup(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    work = tmp_path_factory.mktemp("clock_startup")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("the same locked playback deadlines */") + len("the same locked playback deadlines */")
    end = service.index("static void aout_clock(void* arg)", start)
    (work / "pump.inc").write_text(service[start:end])
    start = service.index("\n", service.index("if(plat_thread(audio_clock,"))
    end = service.index("am_push_msg(0xF)", start)
    (work / "start.inc").write_text(service[start:end])
    assert "swr_audout_tick();" in (staged / "main.c").read_text()
    probe = work / "probe.c"
    probe.write_text(r"""
#include <stdlib.h>
static int error, starts, direct_ticks, mix_ticks, warnings;
static void aout_tick(void) { ++direct_ticks; }
static void smx_tick(void) { ++mix_ticks; }
static void aout_clock(void *arg) { abort(); }
static int plat_thread(void (*entry)(void *), void *arg, unsigned stack) {
    if (entry != aout_clock || arg || !stack) abort();
    ++starts;
    return error;
}
#define WARN(...) (++warnings)
#include "pump.inc"

int main(int argc, char **argv) {
    error = atoi(argv[1]);
    #include "start.inc"
    if (starts != 1 || warnings != (error != 0)) return 1;
    for (int i = 0; i < 600; ++i) swr_audout_tick();
    if (direct_ticks != 600) return 2;
    return mix_ticks != (error ? 600 : 0);
}
""")
    binary = work / "probe"
    subprocess.run([cc, "-std=c11", probe, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("result", [0, -1, 11], ids=["started", "failed", "unavailable"])
def test_frontend_pumps_system_mixer_only_when_clock_failed(clock_startup, result):
    subprocess.run([clock_startup, str(result)], check=True, timeout=5)
