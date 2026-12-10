"""Exercise complete guest writes when the ring has room for only one packet."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def packet_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("staged playback requires a POSIX C compiler")
    work = tmp_path_factory.mktemp("mixer_packets")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("typedef struct SmxStream {")
    end = service.index("static void smx_stream_destroy", start)
    (work / "stream.inc").write_text(service[start:end])
    source = work / "packets.c"
    source.write_text(r"""
#include "audio.c"
#include "orbitals_hud_ps5.h"
#include "orbitals_smx_downmix.h"
#include "stream.inc"

volatile int g_quit;
static u8 memory[32768];
u8 *g_mem=memory;
static u64 now;
u64 guest_ns(void){ return now; }
u64 plat_ns(void){ return now; }
void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){}
void kevent_signal(KEvent *e){}
void logf_(int level,const char *fmt,...){}
void orbitals_hud_note_audio_underruns(uint64_t n){}
void plat_sleep_ns(i64 ns){ exit(2); }
int orbitals_audio_ps5_open(void){ return 1; }
int orbitals_audio_ps5_write_s16(const int16_t *s,uint32_t n){ return 0; }
uint32_t orbitals_audio_ps5_queued_bytes(void){ return 0; }

/* A constant left channel exposes fades, a numbered right channel detects
   lost, duplicated or reordered samples before the playback resampler. */
static float marker(unsigned frame){ return -(float)(frame+1)/1048576.f; }

int main(int argc,char **argv){
    unsigned packet=atoi(argv[1]), pause=atoi(argv[2]);
    SmxStream s={.opened=1,.buf=64,.data=4352,.cap=packet+1,.format=5,
                 .rate=48000,.channels=2,.bps=4,.stride=8,.gain=1};
    g_smx=&s;
    worker_running=1;
    SwrAudioQueue *q=&output_queue;
    if(!swr_aq_init(q,48000) || g_opt_audio_slowdown) return 3;
    swr_audio_set_low_latency(1);
    float out[480];
    for(unsigned i=0;i<100;i++) render_sources(out,0);
    unsigned sent=0, received=0, faded=0, silent=0, late_fades=0;
    for(unsigned tick=0;tick<4000;tick++){
        now=(tick+1)*5000000ull;
        /* Start with two seconds of uninterrupted writes. Then hold the
           producer at the start of every 100 ms interval for 18 seconds.
           On resuming, offer any overdue packet as soon as it will fit. */
        unsigned due=(tick*240/packet+1)*packet;
        if((tick<400 || tick%20>=pause) && sent<due && sent==s.consumed){
            unsigned w=gr32(s.buf+4100);
            for(unsigned i=0;i<packet;i++){
                float frame[]={.25f,marker(sent++)};
                memcpy(GP(s.data+w*8),frame,sizeof frame);
                w=(w+1)%s.cap;
            }
            gw32(s.buf+4100,w);
        }
        unsigned before=q->count;
        smx_tick();
        for(unsigned i=before;i<q->count;i++){
            unsigned at=(q->head+i)%q->capacity;
            if(q->pcm[2*at]!=.25f || q->pcm[2*at+1]!=marker(received)) return 4;
            received++;
        }
        if(received!=s.consumed || received>sent) return 5;
        render_sources(out,g_opt_audio_slowdown);
        if(q->skipped || q->consumed+q->count!=received) return 6;
        if(tick>=400) for(unsigned i=0;i<240;i++){
            if(out[2*i]==0.f) silent++;
            if(out[2*i]!=.25f){
                faded++;
                if(tick>=600) late_fades++;
            }
        }
    }
    unsigned depth=q->count;
    /* Resume steady supply. Extra buffering must drain and playback must
       settle without another fade, dropped sample or skipped frame. */
    for(unsigned tick=0;tick<600;tick++){
        float pcm[480];
        for(unsigned i=0;i<480;i++) pcm[i]=.25f;
        if(swr_aq_push(q,pcm,240)!=240) return 7;
        render_sources(out,g_opt_audio_slowdown);
        if(q->skipped || q->consumed+q->count!=q->accepted) return 8;
        for(unsigned i=0;i<240;i++) if(out[2*i]!=.25f) return 9;
    }
    if(q->recovery_frames || q->count>1920 || q->rate!=1.) return 10;
    printf("%u %u %u %u %u\n",received,depth,silent,faded,late_fades);
    swr_aq_free(q);
}
""")
    binary = work / "packets"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-pthread", "-fshort-wchar", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("pause_ms", [0, 15, 20, 25, 30, 35, 40, 45, 50])
def test_whole_packet_producer_keeps_up(packet_probe, packet, pause_ms):
    raw = subprocess.check_output([packet_probe, str(packet), str(pause_ms // 5)],
                                  text=True, timeout=10)
    received, queued, silent, faded, late_fades = map(int, raw.split())
    assert received == 20 * 48000
    assert queued <= (40 if pause_ms <= 30 else 60) * 48
    # The first interruption can outlast the initial buffer. No silence is
    # allowed in the steady case or during shorter interruptions.
    silence_ms = max(0, pause_ms - 25) if pause_ms > 30 else 0
    if packet == 1024 and 25 <= pause_ms <= 30:
        silence_ms = 8
    # At 50 ms a complete write can arrive one additional tick late.
    if pause_ms == 50:
        silence_ms = 30
    assert silent <= silence_ms * 48
    max_fade_ms = 0
    if pause_ms > 15:
        max_fade_ms = pause_ms + 5 if pause_ms <= 30 else max(55, pause_ms + 10)
    assert faded <= max_fade_ms * 48
    assert late_fades == 0
