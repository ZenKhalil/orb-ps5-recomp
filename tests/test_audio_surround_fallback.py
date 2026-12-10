"""Verify the PS5 audio renderer's direct surround fallback."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import (
    DEFAULT_UPSTREAM,
    stage_runtime_sources,
)


def test_audio_surround_fallback(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path)

    audio = (tmp_path / "audio.c").read_text()

    start = audio.index(
        "          } else if(channels==1){"
    )

    end = audio.index(
        "\n        }\n        if(track", start
    )

    fallback = audio[start:end]

    harness = tmp_path / "surround.c"

    harness.write_text(r"""
#include <assert.h>
#include <math.h>
#include <string.h>
#include "orbitals_smx_downmix.h"

#define NF 240
static int dialogue_focus;

static void render(
    unsigned channels, unsigned produced,
    float decoded[6][NF], float *stereo)
{
    for(unsigned ch=0;ch<channels;ch++){
        if(0){
""" + fallback + r"""
    }
}

static void equal(float a,float b){
    assert(fabsf(a-b)<0.000002f);
}

int main(void){
    static const float l[6]={
        1,0,.70710678f,.5f,.70710678f,0
    };

    static const float r[6]={
        0,1,.70710678f,.5f,0,.70710678f
    };

    float decoded[6][NF];
    float stereo[NF*2];

    for(unsigned channel=0;channel<6;channel++){
        for(int amp=-10;amp<=10;amp++){
            memset(decoded,0,sizeof decoded);
            memset(stereo,0,sizeof stereo);

            for(unsigned f=0;f<NF;f++)
                decoded[channel][f]=amp*.1f;

            render(6,NF,decoded,stereo);

            for(unsigned f=0;f<NF;f++){
                equal(stereo[2*f],amp*.1f*l[channel]);
                equal(stereo[2*f+1],amp*.1f*r[channel]);
            }
        }
    }

    /* Preserve signed gains and combine every speaker. */
    memset(stereo,0,sizeof stereo);
    for(unsigned ch=0;ch<6;ch++)
        for(unsigned f=0;f<NF;f++)
            decoded[ch][f]=(ch%2?-.1f:.1f)*(ch+1);

    render(6,NF,decoded,stereo);

    float left=0,right=0;
    for(unsigned ch=0;ch<6;ch++){
        left+=decoded[ch][0]*l[ch];
        right+=decoded[ch][0]*r[ch];
    }

    for(unsigned f=0;f<NF;f++){
        equal(stereo[2*f],left);
        equal(stereo[2*f+1],right);
    }

    /* Existing stereo and mono playback must not change. */
    memset(stereo,0,sizeof stereo);
    render(2,NF,decoded,stereo);

    for(unsigned f=0;f<NF;f++){
        equal(stereo[2*f],decoded[0][f]);
        equal(stereo[2*f+1],decoded[1][f]);
    }

    memset(stereo,0,sizeof stereo);
    render(1,NF,decoded,stereo);

    for(unsigned f=0;f<NF;f++){
        equal(stereo[2*f],decoded[0][f]*.70710678f);
        equal(stereo[2*f+1],decoded[0][f]*.70710678f);
    }

    return 0;
}
""", encoding="utf-8")

    binary = tmp_path / "surround"

    subprocess.run([
        cc, "-std=c11", "-O2", "-I", Path(__file__).resolve().parents[1] / "ps5",
        str(harness), "-lm", "-o", str(binary)
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=10)


@pytest.fixture(scope="module")
def routing_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("the staged renderer needs a macOS or Linux C compiler")
    work = tmp_path_factory.mktemp("routing")
    stage = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "routing.c"
    source.write_text(r"""
#include <assert.h>
#include "audio.c"
static u8 memory[8192];
u8 *g_mem=memory;
void mem_query(u64 addr, MemBlock *b){ *b=(MemBlock){.size=sizeof memory,.perm=PERM_R}; }
void logf_(int level,const char *fmt,...){}
void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){}
static void put(u8 *p, u32 x){ memcpy(p,&x,4); }
static void set_gain(u8 *p, float x){ memcpy(p,&x,4); }

int main(int argc,char **argv){
    unsigned n=atoi(argv[1]), mode=atoi(argv[2]);
    dialogue_focus=argc>4 && atoi(argv[4]);
    const float s=.70710678f;
    /* L/R, optional LFE, then the rear pair. 5.1 adds front center. */
    const float expected[4][6][2]={
        {{1,0},{0,1},{.5f,.5f}},
        {{1,0},{0,1},{s,0},{0,s}},
        {{1,0},{0,1},{.5f,.5f},{s,0},{0,s}},
        {{1,0},{0,1},{s,s},{.5f,.5f},{s,0},{0,s}}
    };
    SvcObj o={0};
    u8 v[0x170]={0}, mix[2*0x930]={0}, sink[0x140]={0}, status[16]={0}, route[0x70]={0};
    unsigned mix_size=mode ? 0x930 : 0;
    float out[NF*2];
    v[8]=v[9]=1; v[11]=2; put(v+12,48000); put(v+24,n); set_gain(v+32,1);
    put(v+0x60,64); put(v+0x68,NF*n*2); put(v+0x74,NF);
    unsigned buffers=argc>3 ? atoi(argv[3]) : (mode==2 || mode==4 ? 2 : n);
    set_gain(mix,1); put(mix+8,buffers); mix[12]=1;
    /* Every channel has an explicit right-only route in this mode. */
    route[0x64]=1; set_gain(route+8,.25f);
    if(mode==6 || mode==7){
        /* Voice -> stereo submix -> front pair of the 5.1 final mix. */
        u8 *sub=mix+0x930;
        mix_size=sizeof mix;
        put(v+0x58,1);
        set_gain(sub,1); put(sub+8,2); sub[12]=1;
        put(sub+0x10,1); put(sub+0x924,0);
        set_gain(sub+0x24,1); set_gain(sub+0x24+(NC+1)*4,1);
    }
    if(mode==5 || mode==7){
        sink[0]=sink[1]=sink[0x12b]=1; put(sink+0x120,6);
        for(int i=0;i<6;i++) sink[0x124+i]=i;
        for(int i=0;i<4;i++) set_gain(sink+0x12c+4*i,.25f);
    }
    if(mode==8 || mode==9){
        sink[0]=sink[1]=1; put(sink+0x120,6);
        for(unsigned i=0;i<6;i++) sink[0x124+i]=i<2 ? i : mode==8 ? 0xff : buffers;
        if(mode==9){
            sink[0x12b]=1;
            for(unsigned i=0;i<4;i++) set_gain(sink+0x12c+4*i,.25f);
        }
        audio_trace=1;
    }
    for(unsigned j=0;j<n;j++){
        memset(memory,0,sizeof memory);
        for(unsigned f=0;f<NF;f++){
            i16 x=(f&1)?8192:-8192;
            memcpy(memory+64+2*(f*n+j),&x,2);
        }
        if(mode==3) assert(swr_audio_read_pcm16(64,NF,n,1,out));
        else assert(swr_audio_mix(&o,v,1,sizeof v,route,mode==4?sizeof route:0,
                                  mix,mix_size,sink,sizeof sink,status,out)==1);
        for(unsigned f=0;f<NF;f++) for(unsigned k=0;k<2;k++){
            float gain=expected[n-3][j][k];
            if(mode==6 || mode==7)
                gain*=mode==7 ? .25f : s;
            else if(dialogue_focus && n==6 && mode!=4 && mode!=5)
                gain*=j==2 ? 1.f : j==3 ? .5f : s;
            if(mode==8 || mode==9) gain=j==k ? (mode==9 ? .25f : dialogue_focus ? s : 1.f) : 0.f;
            if(mode==4) gain=k?.25f:0;
            if(mode==5 && gain) gain=.25f;
            if(!(fabsf(out[2*f+k]-gain*((f&1)?.25f:-.25f))<1e-6f)){
                fprintf(stderr,"channel %u, output %u, frame %u: got %g, expected %g\n",
                        j,k,f,out[2*f+k],gain*((f&1)?.25f:-.25f));
                return 1;
            }
        }
    }
    swr_audio_destroy(&o);
}
""")
    binary = work / "routing"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", stage, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


@pytest.mark.parametrize("channels", [3, 4, 5, 6])
@pytest.mark.parametrize("mode", range(5), ids=["direct", "sink", "stereo-bus", "pcm16", "routed"])
def test_every_speaker_reaches_the_correct_output(routing_probe, channels, mode):
    subprocess.run([routing_probe, str(channels), str(mode)], check=True, timeout=5)


def test_explicit_sink_downmix_overrides_default_gains(routing_probe):
    subprocess.run([routing_probe, "6", "5"], check=True, timeout=5)


@pytest.mark.parametrize("channels", [3, 4, 5, 6])
@pytest.mark.parametrize("buffers", [3, 4, 5, 6])
@pytest.mark.parametrize("mode", [1, 4], ids=["fallback", "explicit-route"])
def test_surround_voice_to_multichannel_bus(routing_probe, channels, buffers, mode):
    subprocess.run([routing_probe, str(channels), str(mode), str(buffers)], check=True, timeout=5)


@pytest.mark.parametrize("channels", [3, 4, 5])
def test_smaller_voice_keeps_discrete_speakers_for_custom_sink(routing_probe, channels):
    # The sink assigns 0.25 to each speaker. Prematurely folding the rear
    # pair or LFE into the fronts would apply the default gain as well.
    subprocess.run([routing_probe, str(channels), "5", "6"], check=True, timeout=5)


@pytest.mark.parametrize("mode,buffers", [(0, 6), (1, 6), (1, 4), (2, 2), (3, 6), (4, 2), (5, 6)])
def test_dialogue_focus_keeps_center_and_custom_matrices(routing_probe, mode, buffers):
    subprocess.run([routing_probe, "6", str(mode), str(buffers), "1"], check=True, timeout=5)


@pytest.mark.parametrize("mode", [6, 7], ids=["default-sink", "custom-sink"])
def test_dialogue_focus_is_applied_only_at_the_final_surround_sink(routing_probe, mode):
    subprocess.run([routing_probe, "6", str(mode), "6", "1"], check=True, timeout=5)


@pytest.mark.parametrize("mode", [8, 9], ids=["unused", "past-end-custom"])
@pytest.mark.parametrize("focus", [0, 1])
def test_unavailable_sink_channels_cannot_duplicate_front_left(routing_probe, mode, focus):
    subprocess.run([routing_probe, "6", str(mode), "6", str(focus)], check=True, timeout=5)
