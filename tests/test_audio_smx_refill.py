"""Run the staged system mixer against delayed 48 kHz game writes."""

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def refill_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    work = tmp_path_factory.mktemp("refill")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("typedef struct SmxStream {")
    end = service.index("static void smx_stream_destroy", start)
    (work / "stream.inc").write_text(service[start:end])
    source = work / "refill.c"
    source.write_text(r"""
#include <assert.h>
#include <math.h>
#include "rt.h"
#include "audio.h"
#include "audio_queue.h"
#include "orbitals_hud_ps5.h"
#include "orbitals_smx_downmix.h"
#include "stream.inc"

static u8 memory[32768];
u8 *g_mem = memory;
static SwrAudioQueue q;
static u64 now = 5000000;
static unsigned signals, sent, received, ticks;
static int held;
static KEvent event;
static SmxStream stream = {
    .opened=1, .buf=64, .data=4352, .cap=1537, .format=5, .rate=48000,
    .bps=4, .channels=2, .stride=8, .gain=1, .data_ev=&event
};

u64 guest_ns(void) { return now; }
void pm_lock(PMutex *m) { assert(!held); held=1; }
void pm_unlock(PMutex *m) { assert(held); held=0; }
void kevent_signal(KEvent *e) { assert(e==&event); signals++; }
void logf_(int level, const char *fmt, ...) {}
void orbitals_hud_note_audio_underruns(uint64_t count) {}
/* Synchronous fallback mixes multiple streams before releasing the lock. */
int orbitals_audio_threaded(void) { return 0; }
int orbitals_audio_can_stage(int large_ring) { return 0; }
int orbitals_audio_buffered(void) { abort(); }
void orbitals_audio_size_buffer(unsigned frames) { abort(); }
void orbitals_audio_note_poll(u64 now) { abort(); }
void orbitals_audio_note_backlog(unsigned frames) {}
void orbitals_audio_note_retry_poll(void) {}
void orbitals_audio_note_retry(void) { abort(); }
void orbitals_audio_note_offer(void) { abort(); }
void orbitals_audio_note_writer(unsigned packet) { (void)packet; abort(); }
unsigned orbitals_audio_room(const void *o, unsigned n) { abort(); }
void orbitals_audio_submit_source(const void *o, const float *p, unsigned n, u64 end) { abort(); }

static float sample(unsigned i) { return .25f + (i%1024)/4096.f; }

void swr_audio_submit_at(const float *pcm, unsigned n, u64 end) {
    assert(!held && n && n<=240 && end<=now+5000000);
    for (unsigned i=0;i<n;i++) {
        assert(pcm[i*2]==sample(received) && pcm[i*2+1]==-sample(received));
        received++;
    }
    assert(swr_aq_push(&q,pcm,n)==n);
}

static void tick(unsigned frames) {
    unsigned w=gr32(stream.buf+4100);
    while (frames--) {
        float v=sample(sent++), pair[]={v,-v};
        memcpy(GP(stream.data+w*8),pair,sizeof pair);
        w=(w+1)%stream.cap;
        assert(w!=gr32(stream.buf+68));
    }
    gw32(stream.buf+4100,w);
    unsigned before=received;
    smx_tick();
    smx_tick(); /* polling twice at the same deadline must do nothing */
    assert(received-before<=720 && signals==++ticks);
    assert(stream.consumed==received);
    now+=5000000;
}

int main(int argc, char **argv) {
    unsigned gap=atoi(argv[1]);
    g_smx=&stream;
    assert(swr_aq_init(&q,48000));
    q.reserve=1440; q.prime=q.prime_timeout=960; q.catchup_margin=480;
    float out[480];
    if(argc==3){
        if(atoi(argv[2])){
            tick(240);
            for(int i=0;i<12;i++) tick(0);
        }
        tick(gap);
        tick(480-gap);
        if(sent!=received) return 1;
        swr_aq_free(&q);
        return 0;
    }
    for(int i=0;i<400;i++) {
        tick(240);
        swr_aq_render(&q,out,240,0);
    }
    unsigned depth=q.count;
    if (gap==1200) {
        /* A second stream must keep the two inputs on the same tick. */
        SmxStream other=stream;
        other.buf=20000; other.data=25000; other.data_ev=NULL; other.consumed=0;
        stream.next=&other;
        tick(0);
        unsigned previous=received;
        tick(480);
        assert(received-previous==240);
        assert(other.consumed==0);
    } else if (gap>960) {
        for(int i=0;i<12;i++) tick(0);
        unsigned previous=received;
        tick(960);
        assert(received-previous==240);
    } else {
        for (int round=0;round<100;round++) {
            unsigned remaining=gap;
            for(int i=0;i<12;i++) {
                unsigned shortfall=remaining<240?remaining:240;
                remaining-=shortfall;
                unsigned n=240-shortfall;
                if (i==4) n+=gap;
                tick(n);
                swr_aq_render(&q,out,240,0);
                assert(q.primed && q.count && out[478]>0 && out[479]<0);
            }
            assert(sent==received && q.count>=depth);
        }
    }
    swr_aq_free(&q);
}
""")
    binary = work / "refill"
    subprocess.run([cc, "-std=gnu11", "-O2", "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


@pytest.mark.parametrize("missing_frames", [0, 1, 119, 240, 480, 719, 960, 1200, 2880])
def test_refill_preserves_timing_and_sample_order(refill_probe, missing_frames):
    subprocess.run([refill_probe, str(missing_frames)], check=True, timeout=10)


@pytest.mark.parametrize("after_pause", [0, 1])
@pytest.mark.parametrize("first_packet", [1, 119, 239])
def test_partial_first_packet_recovers_on_next_tick(refill_probe, first_packet, after_pause):
    subprocess.run([refill_probe, str(first_packet), str(after_pause)], check=True, timeout=10)
