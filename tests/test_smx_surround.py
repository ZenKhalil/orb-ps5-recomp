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
    end = service.index("static void smx_submit(", start)
    (work / "smx.inc").write_text(service[start:end])
    source = work / "mix.c"
    source.write_text(r"""
#include <math.h>
#include "rt.h"
#include "audio.h"
#include "orbitals_hud_ps5.h"
#include "orbitals_smx_downmix.h"
int orbitals_audio_threaded(void) { return 1; }
int orbitals_audio_can_stage(int large_ring) { return 0; }
int orbitals_audio_buffered(void) { return 1; }
#include "smx.inc"

static u8 memory[32768];
u8* g_mem = memory;
void logf_(int level, const char* fmt, ...) {}
void orbitals_hud_note_audio_underruns(uint64_t count) {}


static int check_stereo(void) {
    const u32 patterns[]={0,0x80000000,1,0x80000001,0x7f800000,0xff800000,
                          0x7f800001,0x7fc12345,0x7f7fffff,0x80800000};
    const float gains[]={0.f,-0.f,-1.f,0.75f,1.25f};
    u32 seed=1;
    for(unsigned offset=0;offset<16;offset++){
        u8 *src=memory+offset;
        for(unsigned j=0;j<2*521;j++){
            seed=1664525u*seed+1013904223u;
            u32 v=j%3 ? seed : patterns[(j/3)%10];
            memcpy(src+j*4,&v,4);
        }
        for(unsigned g=0;g<5;g++)
        for(unsigned take=0;take<=512;take+=take<9 || take>=503 ? 1 : 13){
            unsigned pos=(take*77+offset)%521;
            float a[1026], b[1026];
            for(unsigned j=0;j<1026;j++) a[j]=b[j]=((int)(j%11)-5)*0.1f;
            SmxStream ref={.cap=521,.stride=8,.gain=gains[g],.peak=0.25f,.dialogue_focus=1};
            SmxStream fast=ref;
            u32 r=smx_mix_frames(&ref,a+1,src,pos,take,2,4,5);
            u32 f=smx_mix_stereo(&fast,b+1,src,pos,take);
            if(r!=f || memcmp(a,b,sizeof a) || memcmp(&ref.peak,&fast.peak,4)) return 50;
        }
    }
    return 0;
}

static int check_wrap(void) {
    const unsigned capacities[] = {2, 7, 10, 31, 97};

    for (unsigned fmt=1; fmt<=5; ++fmt)
    for (unsigned n=1; n<=8; ++n)
    for (unsigned focus=0; focus<2; ++focus)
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
                .channels=n, .stride=n*bps, .gain=0.75f, .dialogue_focus=focus
            };

            gw32(s.buf+68, r);
            gw32(s.buf+4100, (r+filled)%cap);

            for (unsigned i=0; i<cap; ++i)
            for (unsigned j=0; j<n; ++j) {
                u8* p=GP(s.data)+i*s.stride+j*bps;

                if (fmt==5) {
                    float v=((int)((i*17+j*31)%201)-100)/100.f;
                    if(i==2) v=j%2 ? NAN : INFINITY;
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

                if(focus) orbitals_focus_surround(ch,n);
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


static float rate_sample(unsigned frame,unsigned channel){
    if(channel==0)
        return ((int)(frame%97)-48)/64.f;
    return ((int)(frame%71)-35)/64.f;
}

static int check_rate(unsigned rate){
    memset(memory,0,sizeof memory);

    SmxStream s={
        .opened=1,.buf=64,.data=4352,
        .cap=97,.format=5,.bps=4,
        .channels=2,.stride=8,
        .rate=rate,.gain=0.75f
    };

    const unsigned start=91;
    const unsigned target=48000;

    unsigned submitted=0,produced=0;
    unsigned write=start;

    gw32(s.buf+68,start);
    gw32(s.buf+4100,start);

    float empty[2]={0};
    if(smx_pull(&s,empty,1)!=0) return 10;
    if(s.consumed || s.rate_phase) return 11;

    for(unsigned iteration=0;
        produced<target && iteration<100000;
        iteration++){

        unsigned available=submitted-(unsigned)s.consumed;
        unsigned free_frames=s.cap-1-available;

        /* Vary packet sizes and periodically withhold input. */
        unsigned burst=iteration%7==0
            ? 0 : 1+(iteration*17)%73;

        if(burst>free_frames) burst=free_frames;

        for(unsigned i=0;i<burst;i++){
            for(unsigned ch=0;ch<2;ch++){
                float value=rate_sample(submitted,ch);
                memcpy(GP(s.data)+write*s.stride+ch*4,
                       &value,4);
            }
            submitted++;
            if(++write==s.cap) write=0;
        }

        gw32(s.buf+4100,write);

        unsigned want=1+(iteration*13)%32;
        if(want>target-produced) want=target-produced;

        float output[64];
        for(unsigned i=0;i<64;i++) output[i]=0.125f;

        u64 previous_underruns=s.underruns;

        unsigned got=smx_pull(&s,output,want);

        if(got>want) return 12;

        /* Independent reference based on absolute output time. */
        for(unsigned i=0;i<got;i++){
            u64 position=(u64)(produced+i)*rate;
            unsigned n=(unsigned)(position/48000);
            double fraction=(position%48000)/48000.0;

            for(unsigned ch=0;ch<2;ch++){
                double a=rate_sample(n,ch);
                double b=rate_sample(n+1,ch);
                double expected=0.125+
                    (a+(b-a)*fraction)*0.75;

                if(fabs(output[i*2+ch]-expected)>2e-6)
                    return 13;
            }
        }

        for(unsigned i=got*2;i<64;i++)
            if(output[i]!=0.125f) return 14;

        produced+=got;

        u64 position=(u64)produced*rate;
        u64 expected_consumed=position/48000;

        if(s.consumed!=expected_consumed) return 15;
        if(s.rate_phase!=position%48000) return 16;

        if(gr32(s.buf+68)!=
            (start+expected_consumed)%s.cap) return 17;

        if(s.consumed>submitted) return 18;
        if(submitted-s.consumed>=s.cap) return 19;

        if(s.underruns-previous_underruns!=(got<want))
            return 20;
    }

    if(produced!=target) return 21;
    if(s.consumed!=rate) return 22;
    if(s.rate_phase!=0) return 23;

    return 0;
}

static int check_late_write(unsigned rate) {
    SmxStream s={.opened=1,.buf=64,.data=4352,.cap=1537,.format=5,.bps=4,
                 .channels=2,.stride=8,.rate=rate,.gain=1};
    unsigned sent=0, received=0, w=0;
    for(unsigned tick=1;tick<=200;tick++){
        /* Withhold half a tick every tenth packet, then return it at once. */
        unsigned due=tick*240-(tick%10==5 ? 120 : 0);
        unsigned target=(u64)due*rate/48000+2;
        while(sent<target){
            float pair[]={rate_sample(sent,0),rate_sample(sent,1)};
            memcpy(GP(s.data)+w*8,pair,sizeof pair);
            w=(w+1)%s.cap;
            if(w==gr32(s.buf+68)) return 24;
            sent++;
        }
        gw32(s.buf+4100,w);
        float mix[SMX_BURST_TICKS*240*2]={0};
        unsigned got=smx_refill(&s,mix,240,tick*5000000ull,tick*5000000ull,SMX_BUFFERED,720);
        if(got>480) return 25;
        for(unsigned i=0;i<got;i++,received++){
            u64 pos=(u64)received*rate;
            unsigned n=pos/48000;
            double fraction=(pos%48000)/48000.;
            for(unsigned c=0;c<2;c++){
                double first=rate_sample(n,c), second=rate_sample(n+1,c);
                if(fabs(mix[2*i+c]-(first+(second-first)*fraction))>2e-6) return 26;
            }
        }
        if(tick%10!=5 && received!=tick*240) return 27;
    }
    return received!=48000 || s.consumed!=rate || s.rate_phase || s.underruns!=20;
}

int main(int argc, char** argv) {
    if(argc==3 && !strcmp(argv[1],"late"))
        return check_late_write((unsigned)atoi(argv[2]));
    if(argc==3 && !strcmp(argv[1],"rate"))
        return check_rate((unsigned)atoi(argv[2]));
    if(argc==2 && !strcmp(argv[1],"stereo")) return check_stereo();
    if(argc==2 && !strcmp(argv[1],"wrap")) return check_wrap();
    unsigned channels = atoi(argv[1]);
    SmxStream s = {.opened=1, .buf=64, .data=4352, .cap=10, .format=2,
                   .bps=2, .channels=channels, .stride=2*channels, .gain=0.5f};
    s.dialogue_focus=argc>2 && !strcmp(argv[2],"focus");
    unsigned read = s.cap-2;
    gw32(s.buf+68, read);
    gw32(s.buf+4100, (read+channels)%s.cap);
    for (unsigned ch=0; ch<channels; ++ch) {
        i16 impulse = 16384;
        unsigned frame = (read+ch)%s.cap;
        memcpy(GP(s.data)+frame*s.stride+ch*s.bps, &impulse, sizeof impulse);
    }
    float mix[16] = {0};
    float decoded[16];
    for(unsigned i=0;i<channels;++i)
        smx_read_stereo(&s,(read+i)%s.cap,&decoded[2*i],&decoded[2*i+1]);
    if (smx_pull(&s, mix, channels) != channels || s.consumed != channels ||
        gr32(s.buf+68) != (read+channels)%s.cap) return 1;
    for (unsigned i=0; i<channels*2; ++i){
        if(fabsf(mix[i]-decoded[i]*s.gain)>1e-6f) return 2;
        printf("%.8f\n", mix[i]);
    }
    return 0;
}
""")
    binary = work / "mix"
    root = Path(__file__).resolve().parents[1]
    subprocess.run([cc, "-std=gnu11", "-O2", "-ffp-contract=off", "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", root / "ps5", source, "-lm", "-o", binary], check=True)
    return binary


def test_packed_stereo_matches_scalar_with_special_values(smx_runner):
    subprocess.run([smx_runner, "stereo"], check=True, timeout=10)


@pytest.mark.parametrize("layout", [
    "M", "L R", "L R LFE", "L R BL BR", "L R LFE BL BR",
    "L R C LFE SL SR", "L R C LFE BC SL SR", "L R C LFE BL BR SL SR",
])
@pytest.mark.parametrize("focus", [False, True])
def test_stream_channel_impulses_reach_stereo(smx_runner, layout, focus):
    speakers = layout.split()
    channels = len(speakers)
    args = [smx_runner, str(channels), "focus" if focus else "original"]
    run = subprocess.run(args, check=True, capture_output=True, text=True)
    surround = 2 ** -0.5
    gains = {
        "M": (1, 1), "L": (1, 0), "R": (0, 1), "C": (surround, surround),
        "LFE": (0.5, 0.5), "BL": (surround, 0), "BR": (0, surround),
        "BC": (0.5, 0.5), "SL": (surround, 0), "SR": (0, surround),
    }
    def scale(speaker):
        if not focus or "C" not in speakers or speaker == "C":
            return 1
        return 0.5 if speaker == "LFE" else surround

    expected = [gain * 0.25 * scale(speaker) for speaker in speakers for gain in gains[speaker]]
    assert list(map(float, run.stdout.split())) == pytest.approx(expected, abs=1e-7)


def test_stream_ring_matches_modulo_reference(smx_runner):
    subprocess.run(
        [smx_runner, "wrap"], check=True, timeout=30
    )


@pytest.mark.parametrize("rate", [
    8000, 16000, 22050, 24000, 32000,
    44100, 48000, 88200, 96000, 192000,
])
def test_stream_sample_rate_and_clock(smx_runner, rate):
    subprocess.run(
        [smx_runner, "rate", str(rate)],
        check=True, timeout=30
    )


@pytest.mark.parametrize("rate", [
    8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000,
])
def test_late_write_recovers_at_the_source_rate(smx_runner, rate):
    subprocess.run([smx_runner, "late", str(rate)], check=True, timeout=10)
