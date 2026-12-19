"""Verify low-latency audio drains unnecessary backlog without dropping packets."""

import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import (
    DEFAULT_UPSTREAM,
    stage_runtime_sources,
)


def test_audio_backlog_latency(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")

    stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path)

    audio = (tmp_path / "audio.c").read_text()
    start = audio.index("void swr_audio_set_low_latency(")
    end = audio.index("void swr_audio_submit_at(", start)

    (tmp_path / "mode.inc").write_text(audio[start:end])

    harness = tmp_path / "latency.c"
    harness.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include <math.h>
#include "audio_queue.h"

static SwrAudioQueue output_queue;
static uint64_t audio_small_writer;
/* These isolated queue tests exercise the original adaptive mode. */
static int audio_native_rate(void){ return 0; }

#define pm_lock(x) ((void)0)
#define pm_unlock(x) ((void)0)

#include "mode.inc"

static unsigned simulate(int legacy, int jitter){
    SwrAudioQueue *q=&output_queue;

    assert(swr_aq_init(q,48000));

    audio_small_writer=1;
    swr_audio_set_low_latency(1);
    assert(!audio_small_writer);

    assert(q->reserve==1440);
    assert(q->prime==960);
    assert(q->catchup_margin==480);

    if(legacy)
        q->catchup_margin=0;

    float input[2640*2];
    float out[240*2];

    for(unsigned i=0;i<2640;i++){
        input[i*2]=.25f;
        input[i*2+1]=-.25f;
    }

    assert(swr_aq_push(q,input,2640)==2640);

    for(unsigned tick=0;tick<1000;tick++){
        swr_aq_render(q,out,240,0);

        assert(q->rate>=.992-1e-9);
        assert(q->rate<=1.015+1e-9);
        assert(q->count>=960);
        assert(q->skipped==0);
        assert(q->primed);

        for(unsigned i=0;i<240;i++){
            assert(fabsf(out[i*2]-.25f)<1e-6f);
            assert(fabsf(out[i*2+1]+.25f)<1e-6f);
        }

        unsigned frames=jitter ? (tick%2 ? 480 : 0) : 240;

        assert(swr_aq_push(q,input,frames)==frames);
        assert(q->accepted==q->consumed+q->count);
    }

    unsigned remaining=q->count;

    swr_audio_set_low_latency(0);
    assert(q->catchup_margin==0);
    assert(q->reserve==4800);
    assert(q->prime==2400);

    swr_aq_free(q);
    return remaining;
}

int main(void){
    unsigned legacy=simulate(1,0);
    unsigned updated=simulate(0,0);
    unsigned jittered=simulate(0,1);

    printf("Legacy: %.2f ms\n",legacy/48.0);
    printf("Updated: %.2f ms\n",updated/48.0);
    printf("With packet jitter: %.2f ms\n",jittered/48.0);

    assert(legacy>=2500);
    assert(updated<=1920);
    assert(jittered<=2160);
    assert(updated<legacy);

    return 0;
}
""")

    binary = tmp_path / "latency"

    subprocess.run([
        cc, "-std=c11", "-O2",
        "-I", str(tmp_path),
        str(harness), "-lm", "-o", str(binary)
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=10)
