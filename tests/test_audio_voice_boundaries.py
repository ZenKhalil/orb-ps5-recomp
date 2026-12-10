"""Check fractional playback across renderer wave boundaries."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def voice_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("the staged renderer needs a macOS or Linux C compiler")
    work = tmp_path_factory.mktemp("voice")
    stage = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "voice.c"
    source.write_text(r"""
#include "audio.c"
static u8 memory[4096];
u8 *g_mem=memory;
void mem_query(u64 addr, MemBlock *b){ *b=(MemBlock){.size=sizeof memory,.perm=PERM_R}; }
void logf_(int level,const char *fmt,...){}
void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){}
static void put(u8 *p, u32 x){ memcpy(p,&x,4); }
static void put16(u8 *p, i16 x){ memcpy(p,&x,2); }

int main(int argc,char **argv){
    unsigned format=atoi(argv[1]), mode=atoi(argv[2]), channels=atoi(argv[3]);
    SvcObj o={0};
    u8 v[0x170]={0}, status[16]={0};
    float out[NF*2];
    v[8]=v[9]=1; v[11]=format; put(v+12,24000); put(v+24,channels);
    put(v+32,0x3f800000);
    /* Start at a nonzero offset. The first wave ends after 14 samples.
       A loop takes priority over the queued second wave. */
    for(unsigned k=0;k<(mode ? 2 : 1);++k){
        u8 *w=v+0x60+0x38*k;
        unsigned addr=64+256*k;
        put(w,addr); put(w+8,192); put(w+0x10,1); put(w+0x14,15);
        w[0x18]=!k && mode==2;
        w[0x19]=!k && mode==3;
        if(format==6){
            /* A +0.25 endpoint. Predictor 0 for the next wave adds
               half the previous endpoint to the -0.5 first sample. */
            memory[addr]=memory[addr+8]=11;
            memory[addr+1]=k ? 8 : 12;
            memory[addr+9]=0x40;
            if(k) memory[addr]=0x1b;
            put(v+0x48,640); put(v+0x50,32);
            put16(memory+644,1024);
        }else for(unsigned ch=0;ch<channels;ch++){
            put16(memory+addr+2*(channels+ch),k ? -16384 : -8192);
            put16(memory+addr+2*(14*channels+ch),8192);
        }
    }
    if(swr_audio_mix(&o,v,1,sizeof v,NULL,0,NULL,0,NULL,0,status,out)!=1) return 1;
    float gain=channels==1 ? .70710678f : 1.f;
    float next=mode==2 ? -.25f : format==6 ? -.375f : -.5f;
    if(!mode) next=.25f;
    /* A separate clip after end-of-stream must not bleed into this one. */
    float mid=mode==3 ? .25f : (.25f+next)*.5f;
    for(unsigned side=0;side<2;side++){
        if(fabsf(out[2*26+side]-gain*.25f)>1e-6f) return 2;
        if(fabsf(out[2*27+side]-gain*mid)>1e-6f) return 3;
        if(fabsf(out[2*28+side]-(mode ? gain*next : 0.f))>1e-6f) return 4;
    }
    if(rd32(status+8)!=(mode==2 ? 0 : mode ? 2 : 1)) return 5;
    if(rd64(status)!=(mode==2 ? 120 : mode ? 28 : 14)) return 6;
    swr_audio_destroy(&o);
}
""")
    binary = work / "voice"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", stage, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


@pytest.mark.parametrize("fmt,channels", [(2, 1), (2, 2), (6, 1)], ids=["mono", "stereo", "adpcm"])
@pytest.mark.parametrize("mode", [0, 1, 2, 3], ids=["end", "queued", "loop", "terminal"])
def test_interpolate_across_waves_without_advancing_twice(voice_probe, fmt, channels, mode):
    subprocess.run([voice_probe, str(fmt), str(mode), str(channels)], check=True, timeout=5)
