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
    start = service.index("static void aout_clock(void* arg)")
    (work / "timer.inc").write_text(service[start:service.index("static void aout_destroy", start)])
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
static unsigned events;
void kevent_signal(KEvent *e){
    /* The kernel lock can delay this wakeup. Already-consumed samples
       must be available to the output thread by the time we get here. */
    for(SmxStream *s=g_smx;s;s=s->next) if(s->data_ev==e){
        SwrAudioQueue *q=source_queue(s->separate ? s : NULL);
        if(q->accepted!=s->consumed) exit(21);
    }
    events++;
}
void logf_(int level,const char *fmt,...){}
void orbitals_hud_note_audio_underruns(uint64_t n){}
static void timer_sleep(i64 ns);
void plat_sleep_ns(i64 ns){ timer_sleep(ns); }
int orbitals_audio_ps5_open(void){ return 1; }
int orbitals_audio_ps5_write_s16(const int16_t *s,uint32_t n){ return 0; }
int orbitals_audio_ps5_write_bridge(const int16_t *p,uint32_t n){ abort(); }
uint32_t orbitals_audio_ps5_queued_bytes(void){ return 0; }
uint64_t orbitals_audio_ps5_requested_frames(void){ return 0; }
uint32_t orbitals_audio_ps5_pcm_frames(void){ return 0; }
int orbitals_audio_ps5_defer(uint32_t minimum) { return 0; }
int orbitals_audio_ps5_pad(uint32_t frames){ abort(); }

/* A constant left channel exposes fades, a numbered right channel detects
   lost, duplicated or reordered samples before the playback resampler. */
static float marker(unsigned frame){ return -(float)(frame+1)/1048576.f; }

static unsigned ports, sent_frames, played, wakes, retries, stall_ms, blackout_ms;
static unsigned port_us, jitter_us, seed=23;
static unsigned packet_width, ring_capacity;
void plat_thread_high_priority(void){}
static void advance_busy(u64 ns);
static void aout_tick(void){
    ports++;
    if(port_us && now>=2000000000ull && now<57000000000ull){
        seed=1664525u*seed+1013904223u;
        advance_busy(port_us*1000ull+(jitter_us ? (seed>>8)%(jitter_us*1000) : 0));
    }
}
static void renderer_fallback_tick(void){}
#include "timer.inc"

static void write_packet(SmxStream *s){
    wakes=events;
    unsigned w=gr32(s->buf+4100);
    for(unsigned i=0;i<packet_width;i++){
        float frame[]={.25f,marker(sent_frames++)};
        memcpy(GP(s->data+w*8),frame,sizeof frame);
        w=(w+1)%s->cap;
    }
    gw32(s->buf+4100,w);
}

/* The writer keeps working while direct output occupies the mixer
   clock. Run it independently every 250 us, including during retries. */
static void advance_busy(u64 ns){
    SmxStream *s=g_smx;
    u64 end=now+ns;
    while(now<end){
        u64 step=250000-now%250000;
        now+=step<end-now ? step : end-now;
        if(now>=60000000000ull){
            printf("%u %u %u\n",played,s->late_frames,ports);
            while(audio_sources) free_source(&audio_sources);
            swr_aq_free(&output_queue);
            exit(0);
        }
        if(now%250000) continue;
        unsigned ms=now/1000000;
        if(ms>=2000 && ms<57000 && (ms%1000<95 || ms%100<blackout_ms)) continue;
        if(sent_frames<=now*48000/1000000000 && events!=wakes && sent_frames==s->consumed)
            write_packet(s);
    }
}

static void timer_sleep(i64 ns){
    if(!g_smx || ns<=0 || ns>2500000) exit(2);
    SmxStream *s=g_smx;
    unsigned packet=packet_width;
    SwrAudioQueue *q=source_queue(s->separate ? s : NULL);
    while(q->count){
        if(q->pcm[q->head*2+1]!=marker(played++)) exit(16);
        swr_aq_pop(q);
    }
    /* The busy clock first polls at 5 ms. All other schedules start at zero. */
    u64 ticks=g_smx_deadline/5000000-(port_us!=0);
    if(played!=s->consumed || played+s->late_frames!=ticks*240) exit(17);
    if(port_us){ advance_busy(ns); return; }
    /* The producer can overwrite a full packet only after a real event. */
    int blocked=now>=2000000000ull && now<57000000000ull &&
                now%100000000ull<blackout_ms*1000000ull;
    if(!blocked && (!sent_frames || (events!=wakes && sent_frames-played+packet<s->cap))) write_packet(s);
    now+=ns;
    if(now%2500000){
        if(now%312500 || (!blackout_ms && (now%2500000!=1250000 || packet>=240 || !stall_ms))) exit(18);
        retries++;
    }
    /* Delay the clock every 150 ms, then allow three seconds to recover. */
    if(now>=2000000000ull && now<57000000000ull && now%150000000==0)
        now+=stall_ms*1000000ull;
    if(now>=60000000000ull){
        printf("%u %u %u %u\n",played,s->late_frames,ports,retries);
        while(audio_sources) free_source(&audio_sources);
        swr_aq_free(&output_queue);
        exit(0);
    }
}

static int tiny_clock(unsigned packet, unsigned pause, int secondary){
    KEvent event={0};
    SmxStream s={.opened=1,.buf=64,.data=4352,.cap=packet+1,.format=5,.data_ev=&event,
                 .rate=48000,.channels=2,.bps=4,.stride=8,.gain=1,.separate=secondary};
    packet_width=packet;
    if(ring_capacity) s.cap=ring_capacity+1;
    if(s.cap<=packet || s.data+8ull*s.cap>sizeof memory) return 24;
    g_smx=&s;
    write_packet(&s);
    stall_ms=pause;
    worker_running=1;
    if(!swr_aq_init(&output_queue,48000)) return 19;
    if(blackout_ms || port_us) output_queue.buffer_frames=requested_buffer;
    swr_audio_set_low_latency(1);
    if(port_us) now=5000000;
    aout_clock(NULL);
    return 20;
}

static int late_clock(unsigned packet, unsigned pause, int secondary){
    KEvent event={0};
    SmxStream s={.opened=1,.buf=64,.data=4352,.cap=packet+1,.format=5,
                 .rate=48000,.channels=2,.bps=4,.stride=8,.gain=1,
                 .separate=secondary,.data_ev=&event};
    g_smx=&s;
    worker_running=1;
    if(!swr_aq_init(&output_queue,48000) || g_opt_audio_slowdown) return 11;
    swr_audio_set_low_latency(1);
    SwrAudioQueue *q=source_queue(secondary ? &s : NULL);
    float out[480];
    for(unsigned i=0;i<100;i++) render_sources(out,0);
    unsigned sent=0, received=0, last_event=0, silent=0, late_silent=0;
    /* The clock polls every 2.5 ms. A producer with a one-packet ring
       can try another full write only after the mixer signals it. */
    for(unsigned tick=0;tick<24000;tick++){
        now=(tick+1)*2500000ull;
        unsigned due=(tick*120/packet+1)*packet;
        if((!sent || events!=last_event) && sent<due){
            last_event=events;
            if(sent==s.consumed){
                unsigned w=gr32(s.buf+4100);
                for(unsigned i=0;i<packet;i++){
                    float frame[]={.25f,marker(sent++)};
                    memcpy(GP(s.data+w*8),frame,sizeof frame);
                    w=(w+1)%s.cap;
                }
                gw32(s.buf+4100,w);
            }
        }
        unsigned before=q->count, signals=events, owed=s.late_frames;
        u64 deadline=g_smx_deadline;
        if(tick<800 || tick%40>=pause) smx_tick();
        unsigned added=q->count-before;
        if(now<deadline && (added>owed || s.late_frames+added!=owed ||
           g_smx_deadline!=deadline || events-signals!=(added!=0))) return 12;
        for(unsigned i=before;i<q->count;i++){
            unsigned at=(q->head+i)%q->capacity;
            if(q->pcm[2*at]!=.25f || q->pcm[2*at+1]!=marker(received++)) return 13;
        }
        if(received!=s.consumed || received>sent) return 14;
        if(tick%2==0){
            render_sources(out,0);
            if(q->skipped || q->consumed+q->count!=received) return 15;
            if(tick>=800) for(unsigned i=0;i<240;i++) if(out[2*i]==0.f){
                silent++;
                if(tick>=1200) late_silent++;
            }
        }
    }
    printf("%u %u %u\n",received,silent,late_silent);
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

int main(int argc,char **argv){
    if(argc==7 && !strcmp(argv[4],"timer")){
        blackout_ms=atoi(argv[5]);
        ring_capacity=atoi(argv[6]);
        return tiny_clock(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
    }
    if(argc==7){
        port_us=atoi(argv[4]);
        jitter_us=atoi(argv[5]);
        blackout_ms=atoi(argv[6]);
        return tiny_clock(atoi(argv[1]),0,atoi(argv[3]));
    }
    if(argc==6){
        blackout_ms=atoi(argv[5]);
        return tiny_clock(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
    }
    if(argc==5) return tiny_clock(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
    if(argc==4) return late_clock(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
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


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("packet,missed_polls", [
    (128, 0), (160, 3), (240, 7), (256, 7), (256, 11),
    (480, 25), (512, 28), (1024, 28), (1536, 28),
])
def test_event_driven_writes_recover_after_timer_stalls(packet_probe, packet, missed_polls, secondary):
    result = subprocess.check_output(
        [packet_probe, str(packet), str(missed_polls), str(secondary)], text=True, timeout=10
    )
    received, silent, late_silent = map(int, result.split())
    assert received == 60 * 48000
    # A first stall can outlast the startup buffer. Each subsequent
    # 100 ms cycle must deliver uninterrupted audio for the rest of the run.
    assert silent <= (0 if missed_polls <= 7 else 50 * 48)
    assert late_silent == 0


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("packet,stall_ms", [(128, 0), (128, 35), (160, 35), (240, 35), (512, 35)])
def test_small_ring_gets_bounded_recovery_polls(packet_probe, secondary, packet, stall_ms):
    result = subprocess.check_output(
        [packet_probe, str(packet), str(stall_ms), str(secondary), "timer"], text=True, timeout=10
    )
    played, owed, ports, retries = map(int, result.split())
    assert played + owed == 60 * 48000
    assert owed <= 240
    assert ports == 24000 - (366 * 14 if stall_ms else 0)
    if stall_ms and packet < 240:
        assert 0 < retries <= ports
    else:
        assert retries == 0


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("packet,blackout_ms", [
    (512, 80), (512, 85), (512, 90), (512, 95), (640, 85), (640, 95), (768, 85), (1024, 90),
])
def test_buffered_writer_recovers_whole_packets_between_ticks(packet_probe, secondary, packet, blackout_ms):
    # A 512-frame writer needs ten chances to replace a packet in 100 ms.
    # After an 80 ms stall the normal clock gives it just eight.
    raw = subprocess.check_output(
        [packet_probe, str(packet), "0", str(secondary), "timer", str(blackout_ms)],
        text=True, timeout=10,
    )
    played, owed, ports, retries = map(int, raw.split())
    assert played == 60 * 48000 and owed == 0
    assert ports == 24000
    # Backoff keeps even a repeatedly blocked writer below one extra
    # wakeup per ordinary poll on average in these schedules.
    assert 0 < retries <= ports


@pytest.mark.parametrize("secondary", [0, 1], ids=["primary", "secondary"])
@pytest.mark.parametrize("packet,capacity", [(512, 513), (512, 1024), (1536, 1537), (1536, 3072)])
def test_spare_ring_space_preserves_order_and_wakes(packet_probe, secondary, packet, capacity):
    # The timer probe also checks every frame's sequence number and
    # requires a real release event before accepting another packet.
    raw = subprocess.check_output(
        [packet_probe, str(packet), "0", str(secondary), "timer", "95", str(capacity)],
        text=True, timeout=10,
    )
    played, owed, ports, retries = map(int, raw.split())
    assert played == 60 * 48000 and owed == 0
    assert ports == 24000
    assert 0 < retries <= ports


@pytest.mark.parametrize("packet,work_us,jitter_us,blocked_ms", [
    (512, 4400, 800, 60), (640, 6250, 800, 60), (512, 9500, 0, 60),
    (512, 9500, 800, 55), (512, 9500, 800, 60), (1024, 9500, 800, 50),
])
@pytest.mark.parametrize("secondary", [0, 1])
def test_port_work_does_not_expire_a_late_write(packet_probe, packet, work_us, jitter_us,
                                                blocked_ms, secondary):
    raw = subprocess.check_output(
        [packet_probe, str(packet), "busy", str(secondary), str(work_us), str(jitter_us), str(blocked_ms)],
        text=True, timeout=10,
    )
    played, owed, ports = map(int, raw.split())
    # The last tick falls on or immediately before the 60 s boundary.
    assert 60 * 48000 - 240 <= played <= 60 * 48000
    assert owed == 0
    assert 5000 < ports < 24000
