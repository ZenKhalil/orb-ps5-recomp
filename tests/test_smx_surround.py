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
#include "orbitals_smx_downmix.h"
#include "smx.inc"

static u8 memory[8192];
u8* g_mem = memory;
void logf_(int level, const char* fmt, ...) {}
void orbitals_hud_note_audio_underruns(uint64_t count) {}


static int check_wrap(void) {
    const unsigned capacities[] = {2, 7, 10, 31, 97};

    for (unsigned fmt=1; fmt<=5; ++fmt)
    for (unsigned n=1; n<=8; ++n)
    for (unsigned ci=0; ci<5; ++ci) {
        unsigned cap=capacities[ci], bps=smx_bps(fmt);
        unsigned starts[]={0, cap/2, cap-1};
        unsigned fills[]={0, 1, cap-1};
        unsigned requests[]={1, cap, cap+2};

        for (unsigned a=0; a<3; ++a)
        for (unsigned b=0; b<3; ++b)
        for (unsigned c=0; c<3; ++c) {
            memset(memory, 0, sizeof memory);

            unsigned r=starts[a], filled=fills[b];
            unsigned frames=requests[c];

            SmxStream s = {
                .opened=1, .buf=64, .data=4352,
                .cap=cap, .format=fmt, .bps=bps,
                .channels=n, .stride=n*bps, .gain=0.75f
            };

            gw32(s.buf+68, r);
            gw32(s.buf+4100, (r+filled)%cap);

            for (unsigned i=0; i<cap; ++i)
            for (unsigned j=0; j<n; ++j) {
                u8* p=GP(s.data)+i*s.stride+j*bps;

                if (fmt==5) {
                    float v=((int)((i*17+j*31)%201)-100)/100.f;
                    memcpy(p,&v,4);
                } else {
                    for (unsigned k=0; k<bps; ++k)
                        p[k]=(u8)(i*17+j*31+k*53);
                }
            }

            float actual[200], expected[200];
            for (unsigned i=0; i<200; ++i)
                actual[i]=expected[i]=(i&1)?-0.25f:0.125f;

            unsigned take=filled<frames?filled:frames;
            float peak=0.f;

            /* Independent modulo-based reference traversal. */
            for (unsigned i=0; i<take; ++i) {
                const u8* f=GP(s.data)+((r+i)%cap)*s.stride;
                float ch[8]={0};

                for (unsigned j=0; j<n; ++j)
                    ch[j]=smx_sample(f+j*bps,fmt);

                float l=ch[0], rr=n>1?ch[1]:ch[0];

                if(n>2)
                    orbitals_smx_add_surround(ch,n,&l,&rr);

                l*=s.gain;
                rr*=s.gain;

                expected[2*i]+=l;
                expected[2*i+1]+=rr;

                float level=fmaxf(fabsf(l),fabsf(rr));
                if(level>peak) peak=level;
            }

            if(smx_pull(&s,actual,frames)!=take) return 2;
            if(memcmp(actual,expected,sizeof actual)!=0) return 3;
            if(gr32(s.buf+68)!=(r+take)%cap) return 4;
            if(s.consumed!=take) return 5;
            if(s.underruns!=(take<frames)) return 6;
            if(s.peak!=peak) return 7;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if(argc==2 && !strcmp(argv[1],"wrap")) return check_wrap();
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


@pytest.mark.parametrize("layout", [
    "M", "L R", "L R LFE", "L R BL BR", "L R LFE BL BR",
    "L R C LFE SL SR", "L R C LFE BC SL SR", "L R C LFE BL BR SL SR",
])
def test_stream_channel_impulses_reach_stereo(smx_runner, layout):
    speakers = layout.split()
    channels = len(speakers)
    run = subprocess.run([smx_runner, str(channels)], check=True, capture_output=True, text=True)
    surround = 2 ** -0.5
    gains = {
        "M": (1, 1), "L": (1, 0), "R": (0, 1), "C": (surround, surround),
        "LFE": (0.5, 0.5), "BL": (surround, 0), "BR": (0, surround),
        "BC": (0.5, 0.5), "SL": (surround, 0), "SR": (0, surround),
    }
    expected = [gain * 0.25 for speaker in speakers for gain in gains[speaker]]
    assert list(map(float, run.stdout.split())) == pytest.approx(expected, abs=1e-7)


def test_stream_ring_matches_modulo_reference(smx_runner):
    subprocess.run(
        [smx_runner, "wrap"], check=True, timeout=30
    )
