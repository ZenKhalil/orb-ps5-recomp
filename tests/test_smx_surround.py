import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def smx_runner(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a host C compiler is required for the stream mixer test")
    work = tmp_path_factory.mktemp("smx")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("typedef struct SmxStream {")
    end = service.index("static void smx_tick(void)", start)
    (work / "smx.inc").write_text(service[start:end])
    source = work / "mix.c"
    source.write_text(r"""
#include <math.h>
#include "rt.h"
#include "orbitals_hud_ps5.h"
#include "smx.inc"

static u8 memory[8192];
u8* g_mem = memory;
void logf_(int level, const char* fmt, ...) {}
void orbitals_hud_note_audio_underruns(uint64_t count) {}

int main(int argc, char** argv) {
    unsigned channels = atoi(argv[1]);
    SmxStream s = {.opened=1, .buf=64, .data=4352, .cap=10, .format=2,
                   .bps=2, .channels=channels, .stride=2*channels, .gain=0.5f};
    unsigned read = s.cap-2;
    gw32(s.buf+68, read);
    gw32(s.buf+4100, (read+channels)%s.cap);
    for (unsigned ch=0; ch<channels; ++ch) {
        i16 impulse = 16384;
        unsigned frame = (read+ch)%s.cap;
        memcpy(GP(s.data)+frame*s.stride+ch*s.bps, &impulse, sizeof impulse);
    }
    float mix[16] = {0};
    if (smx_pull(&s, mix, channels) != channels || s.consumed != channels ||
        gr32(s.buf+68) != (read+channels)%s.cap) return 1;
    for (unsigned i=0; i<channels*2; ++i) printf("%.8f\n", mix[i]);
    return 0;
}
""")
    binary = work / "mix"
    root = Path(__file__).resolve().parents[1]
    subprocess.run([cc, "-std=gnu11", "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", root / "ps5", source, "-lm", "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("channels", [1, 2, 6, 8])
def test_stream_channel_impulses_reach_stereo(smx_runner, channels):
    run = subprocess.run([smx_runner, str(channels)], check=True, capture_output=True, text=True)
    surround = 2 ** -0.5
    mapping = [(1, 0), (0, 1), (surround, surround), (0.5, 0.5),
               (surround, 0), (0, surround), (surround, 0), (0, surround)]
    pairs = [(1, 1)] if channels == 1 else mapping[:channels]
    expected = [gain * 0.25 for pair in pairs for gain in pair]
    assert list(map(float, run.stdout.split())) == pytest.approx(expected, abs=1e-7)
