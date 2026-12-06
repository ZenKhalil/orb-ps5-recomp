"""Verify the PS5 audio renderer's direct surround fallback."""

import shutil
import subprocess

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

#define NF 240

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
        cc, "-std=c11", "-O2",
        str(harness), "-lm", "-o", str(binary)
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=10)
