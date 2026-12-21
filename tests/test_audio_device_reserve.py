"""Run the staged 5 ms worker against a separately paced PS5 device ring."""

import itertools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def device_clock(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("native audio worker requires a POSIX C compiler")
    work = tmp_path_factory.mktemp("device_clock")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("typedef struct SmxStream {")
    end = service.index("static void smx_stream_destroy", start)
    (work / "stream.inc").write_text(service[start:end])
    start = service.index("#define AOUT_MAX")
    end = service.index("/* PCM output can't depend", start)
    (work / "ports.inc").write_text(service[start:end])
    source = work / "clock.c"
    source.write_text(r"""
#include "audio.c"
#include "orbitals_audio_ps5.c"
#include "orbitals_hud_ps5.h"
#include "orbitals_smx_downmix.h"
#include "stream.inc"
#include "ports.inc"

volatile int g_quit;
static u64 now, next_write=5000000, next_drain, next_stall=1000000000;
static unsigned grains, stalls, first_prime, missed, late_missed, late_zeros;
static unsigned stall_before_read, injected, resume_seed;
static unsigned busy_log, log_calls;
static unsigned peak_depth, stall_ms, duration, recovery;
static int ppm;
static unsigned packet, gap_ticks, sent, seed=101297;
static unsigned marker, begin, end, secondary, warmup;
static unsigned count_breaks, breaks, in_fade, max_step;
static unsigned blocked_ticks, retry_phase, retry_step;
static unsigned retry_slots, consecutive;
static u64 fast_until, retry_start, retry_end;
static int last_level=8192;
static KEvent data_ready;
static unsigned events, previous_event, poll_us=5000, onset_zeros, faded;
static unsigned skip_percent, skip_until, mid_buffer, jitter=8213;
static u8 memory[131072];
static int prefill, allow_retries;
static FILE *tone;
static int quiet_intro;
static unsigned next_packet;
static u64 ready_at, render_ns, writer_time;
static unsigned offers;
static int offer_now;
static unsigned trace_rows, next_row, next_peak;
static u64 wake_offset;
static struct { unsigned empty_ticks, late_us; } trace[1024];

u8 *g_mem=memory;
static SmxStream stream={.opened=1,.buf=64,.data=4352,.format=5,
                          .rate=48000,.channels=2,.bps=4,.stride=8,.gain=1};
u64 guest_ns(void){ return writer_time ? writer_time : next_write; }
void kevent_signal(KEvent *e){ if(e==&data_ready) ++events; }
void orbitals_hud_note_audio_underruns(uint64_t count){}
static unsigned rng(void){ seed=1664525u*seed+1013904223u; return seed>>8; }

static void publish_packet(void){
    unsigned w=gr32(stream.buf+4100);
    for(unsigned i=0;i<packet;i++){
        if(tone){
            /* Center reference, music on the right, and loud attacks in
               the right surround. The left output isolates center gain. */
            unsigned t=sent+i;
            float voice=.3f*sinf(6.28318530718f*(t%240)/240.f);
            float music=.15f*sinf(6.28318530718f*(t%480)/480.f);
            float shot=t%4800<16 ? -4.f : 0.f;
            float surround[]={0.f,music,voice,0.f,0.f,shot};
            memcpy(GP(stream.data+w*24),surround,sizeof surround);
        }else{
            float pair[]={.25f, sent+i>=marker && sent+i<marker+12000 ? .25f : -.25f};
            memcpy(GP(stream.data+w*8),pair,sizeof pair);
        }
        w=(w+1)%stream.cap;
    }
    sent+=packet;
    gw32(stream.buf+4100,w);
}

/* This writer needs real processing time after the last packet clears.
   During the busy segment only the game can schedule another completion. */
static void schedule_writer(u64 at){
    if(ready_at || sent>=duration*48000ull || sent!=stream.consumed) return;
    u64 cost=at>=2000000000ull && at<(duration-recovery)*1000000000ull ? render_ns : 2000000ull;
    /* The log supplies maxima, not packet timestamps. Put one dry
       interval and one delayed worker wake in each five-second bin. */
    if(next_row<trace_rows && at>=2000000000ull+next_row*5000000000ull){
        u64 dry=trace[next_row++].empty_ticks*5000000ull;
        if(dry>cost) cost=dry;
    }
    u64 ready=at+cost;
    u64 due=(u64)sent*1000000000ull/48000+5000000;
    ready_at=ready>due ? ready : due;
}

/* A whole-packet producer with its own 5 ms clock. Vary the gap every
   100 ms, then stop injecting delays for the final three seconds. */
static void produce(void){
    static unsigned gap;
    if(next_packet && next_write>=1000000000ull){
        packet=next_packet;
        next_packet=0;
    }
    unsigned tick=next_write/5000000-1, due=(tick*240/packet+1)*packet;
    if(next_write%100000000==5000000) gap=blocked_ticks ? blocked_ticks : rng()%(gap_ticks+1);
    if(!render_ns && (tick<(warmup ? warmup : 2)*200 || tick>=(duration-recovery)*200 ||
        (tick%20>=gap && (secondary<2 || tick%200>=19))) && sent<due &&
       sent-stream.consumed+packet<stream.cap && (!stream.data_ev || !sent || events!=previous_event)){
        /* Keep the first forced stall identical while varying the
           supply and worker delays after the first returning write. */
        if(resume_seed && injected && !output_queue.primed){
            seed=resume_seed;
            resume_seed=0;
        }
        previous_event=events;
        unsigned w=gr32(stream.buf+4100);
        unsigned written=prefill && !sent ? (stream.cap-1)/packet*packet : packet;
        for(unsigned i=0;i<written;i++){
            /* Mode 3 injects the same pauses without a second stream.
               Keep the negative marker baseline on its free channel. */
            float pair[]={.25f,secondary && secondary!=3 ? 0.f : -.25f};
            if(marker && sent+i>=marker && sent+i<marker+12000) pair[1]=.25f;
            if(quiet_intro && sent+i<6*48000) pair[0]=pair[1]=0;
            if(tone){
                /* A voiced 200 Hz reference with repeated broadband attacks. */
                pair[0]=.25f*sinf(6.28318530718f*((sent+i)%240)/240.f);
                pair[1]=((sent+i)%960<8) ? -2.f : 0.f;
            }
            memcpy(GP(stream.data+w*8),pair,sizeof pair);
            w=(w+1)%stream.cap;
        }
        sent+=written;
        gw32(stream.buf+4100,w);
    }
    if(retry_phase){
        int got=smx_retry_small();
        if(!got && retry_slots==7 && retry_step<1250000) retry_step*=2;
        if(got && retry_step==2500000/(retry_slots+1)){
            if(++consecutive==2) fast_until=next_write+125000000ull;
        }else consecutive=0;
        return;
    }
    smx_retry=0;
    if(busy_log) aout_tick();
    smx_tick();
    if(secondary && secondary!=3 && tick>=300 && next_write%5000000==0){
        float right[480]={0};
        for(unsigned i=0;i<240;i++) right[2*i+1]=.25f;
        if(swr_aq_push(source_queue(&secondary),right,240)!=240) exit(20);
    }
}

void pm_lock(PMutex *m){}
void pm_unlock(PMutex *m){ if(m==&g_aout_lk && pthread_mutex_unlock(&m->l)) exit(51); }
void mem_query(u64 a,MemBlock *b){ *b=(MemBlock){.size=sizeof memory,.perm=PERM_R}; }
void logf_(int level,const char *fmt,...){
    if(!busy_log) return;
    log_calls++;
    /* The worker can safely advance this clock. The mixer is already inside
       the event loop, so flag any blocking log there without reentering. */
    if(!strncmp(fmt,"audio: output queue",19) && now<59000000000ull)
        plat_sleep_ns((u64)busy_log*1000000);
}
void plat_thread_high_priority(void){}
u64 plat_ns(void){ return now; }
int32_t sceAudioOutInit(void){ return 0; }
int32_t sceAudioOutOpen(int32_t u,int32_t t,int32_t i,uint32_t n,uint32_t r,uint32_t p){ return 1; }
int32_t sceAudioOutOutput(int32_t h,const void *p){ return 0; }
int32_t sceAudioOutClose(int32_t h){ return 0; }
int32_t sceKernelUsleep(uint32_t us){ return 0; }
int32_t scePthreadSetprio(pthread_t t,int p){ return 0; }
void orbitals_ps5_klog(const char *msg){}

static void drain(void){
    int16_t pcm[256*2];
    if(skip_until && next_drain>=5000000000ull && next_drain<6000000000ull)
        mid_buffer=output_queue.buffer_frames;
    if((skip_percent || output_queue.auto_reserve) &&
       (output_queue.rate<.99899 || output_queue.rate>1.00101)) exit(46);
    unsigned before=ring_avail();
    ring_drain(pcm,256);
    if(tone && next_drain>=3000000000ull && next_drain<7000000000ull)
        if(fwrite(pcm,sizeof pcm,1,tone)!=1) exit(94);
    if(marker) for(unsigned i=0;i<256;i++){
        if(!begin && pcm[2*i+1]>4096) begin=grains*256+i;
        if(begin && !end && pcm[2*i+1]<-4096) end=grains*256+i;
    }
    unsigned consumed=before-ring_avail();
    if(!first_prime && consumed) first_prime=grains+1;
    if(next_drain>=100000000ull) missed+=256-consumed;
    /* A short fade can attenuate a word without ever reaching zero. */
    if(next_drain>=2000000000ull)
        for(unsigned i=0;i<256;i++){
            if(count_breaks){
                unsigned step=abs(last_level-pcm[i*2]);
                if(step>max_step) max_step=step;
                last_level=pcm[i*2];
                if(pcm[i*2]<8191 && !in_fade) ++breaks;
                in_fade=pcm[i*2]<8191;
            }
            if(pcm[i*2]>=8191) continue;
            if(warmup && (next_drain<warmup*1000000000ull ||
                          (!count_breaks && next_drain>warmup*1000000000ull+300000000ull))) exit(50);
            ++faded;
        }
    if(next_drain>=2000000000ull && next_drain<3000000000ull)
        for(unsigned i=0;i<256;i++) if(!pcm[i*2]) ++onset_zeros;
    if(next_drain>=3000000000ull){
        late_missed+=256-consumed;
        for(unsigned i=0;i<256;i++) if(!pcm[i*2]) late_zeros++;
        if(secondary && secondary!=3) for(unsigned i=0;i<256;i++)
            if(pcm[i*2+1]<(secondary==2 ? 8191 : 1)) exit(21);
    }
    if(before>peak_depth) peak_depth=before;
    /* 256 frames at 48 kHz take 16/3 ms. Derive each deadline from the
       sample count to avoid accumulating integer rounding errors. */
    ++grains;
    next_drain=(__uint128_t)grains*16000000000000ull/(3u*(1000000+ppm));
}

void plat_sleep_ns(i64 ns){
    u64 wake=now+ns;
    /* Delay the worker at a real read boundary while the writer keeps running. */
    if(stall_before_read && !injected && ns==500000 && now>=warmup*1000000000ull &&
       next_drain<=wake && output_queue.primed && output_queue.count<=SWR_AUDIO_FRAMES &&
       orbitals_audio_ps5_pcm_frames()<stall_before_read*ORB_AUDIO_GRAIN){
        injected=1;
        wake+=35000000ull;
        next_stall=wake+100000000ull;
    }
    if(next_peak<trace_rows && wake>=2000000000ull+wake_offset+next_peak*5000000000ull){
        wake+=trace[next_peak++].late_us*1000ull;
    }
    /* The producer and device keep running while the worker is delayed. */
    if(stall_ms && wake>=next_stall && next_stall<(packet ? duration-recovery : 18)*1000000000ull){
        if(packet){
            wake+=(rng()%(1+stall_ms*1000))*1000ull;
            next_stall+=(95+rng()%210)*1000000ull;
        }else{
            wake+=stall_ms*1000000ull;
            next_stall+=173000000ull;
        }
        ++stalls;
    }
    while(next_write<=wake || next_drain<=wake || (ready_at && ready_at<=wake)){
        if(ready_at && ready_at<=next_write && ready_at<=next_drain){
            writer_time=ready_at;
            ready_at=0;
            publish_packet();
            if(offer_now) offers+=orbitals_smx_offer((uintptr_t)&data_ready);
            schedule_writer(writer_time);
            writer_time=0;
            continue;
        }
        if(next_write<next_drain){
            if(packet){ produce(); if(render_ns) schedule_writer(next_write); }
            else {
                float pcm[480];
                for(unsigned i=0;i<480;i++) pcm[i]=.25f;
                if(swr_aq_push(&output_queue,pcm,240)!=240) exit(2);
            }
            /* Exercise the optional read slots with the mixer and device
               running together. Keep the original missed-poll tests intact. */
            if(retry_start && next_write>=retry_start) poll_us=2500;
            if(blocked_ticks || (allow_retries && next_write>=retry_start &&
                                 (!retry_end || retry_phase || next_write<retry_end))){
                if(!retry_phase){
                    retry_slots=smx_retry==7 && next_write>=fast_until ? 3 : smx_retry;
                    retry_step=2500000/(retry_slots+1);
                    consecutive=0;
                }
                unsigned elapsed=retry_step-retry_phase%retry_step;
                next_write+=elapsed;
                retry_phase=(retry_phase+elapsed)%2500000;
                continue;
            }
            next_write+=poll_us*1000ull;
            /* Lose intermediate polls only after playback has started. */
            jitter=1664525u*jitter+1013904223u;
            if(next_write>=2000000000ull && (!skip_until || next_write<skip_until*1000000000ull) &&
               next_write%5000000 && (jitter>>8)%100<skip_percent)
                next_write+=2500000;
        }else drain();
    }
    now=wake;
    if(now>=duration*1000000000ull) g_quit=1;
}

int main(int argc,char **argv){
    if(argc==2 && !strcmp(argv[1],"deep_trim")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 95;
        q->count=450*48; q->head=47000; q->primed=1; q->envelope=1.f;
        q->buffer_frames=100*48; q->auto_reserve=290*48; q->steady_ticks=1000;
        q->phase=.75; q->rate=1;
        unsigned onset=(q->head+255*48)%q->capacity;
        q->pcm[2*onset+1]=1e-8f;
        audio_trim_excess_silence(q);
        if(q->skipped!=40*48) return 96;
        for(int i=0;i<12;i++) audio_trim_excess_silence(q);
        if(q->skipped!=155*48 || q->count!=295*48 || (q->head+4800)%q->capacity!=onset ||
           q->pcm[2*onset+1]!=1e-8f || q->phase!=.75 || q->rate!=1 ||
           q->buffer_frames!=4800 || q->consumed!=q->skipped) return 97;
        swr_aq_free(q);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"trim")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,12000)) return 95;
        q->count=10000; q->head=11000; q->primed=1; q->envelope=1.f;
        q->buffer_frames=q->auto_reserve=160*48;
        q->phase=.75; q->rate=1;
        for(int ch=0;ch<2;ch++){
            unsigned at=2*((q->head+5039)%q->capacity)+ch;
            q->pcm[at]=1e-8f;
            audio_trim_excess_silence(q);
            if(q->skipped) return 96;
            q->pcm[at]=0;
        }
        q->stall_frames=10;
        audio_trim_excess_silence(q);
        if(q->skipped) return 97;
        q->stall_frames=0;
        for(int i=0;i<20;i++) audio_trim_excess_silence(q);
        if(q->skipped!=7*240 || q->count!=8320 || q->head!=680 ||
           q->phase!=.75 || q->rate!=1 || q->consumed!=q->skipped) return 98;
        swr_aq_free(q);
        return 0;
    }
    if(argc==3 && !strcmp(argv[1],"rescue")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 90;
        host_ready=worker_running=1;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(1024);
        q->primed=1;
        q->envelope=1.f;
        q->previous[0]=q->previous[1]=.25f;
        float pcm[960*2];
        for(unsigned i=0;i<960*2;++i) pcm[i]=.25f;
        int16_t initial[512]={0}, out[512];
        /* Eight 240-frame writes, then eight normal mixer and device
           cycles, leave exactly seven 256-frame reads in the ring. */
        for(int i=0;i<8;++i)
            if(orbitals_audio_ps5_write_s16(initial,240)) return 91;
        for(int i=0;i<8;++i){
            ring_drain(out,256);
            if(orbitals_audio_ps5_write_s16(initial,240)) return 92;
        }
        handoff_depth=orbitals_audio_ps5_pcm_frames();
        if(handoff_depth!=7*ORB_AUDIO_GRAIN) return 93;
        primary_handoff=HANDOFF_RESERVE;
        unsigned count=atoi(argv[2]);
        if(count>960 || swr_aq_push(q,pcm,count)!=count) return 94;
        for(int i=0;i<7;++i){
            ring_drain(out,256);
            orbitals_audio_room(NULL,4800);
            if(i<6 && q->consumed) return 95;
        }
        /* A repeated poll must neither spend the same frames twice
           nor leave the next device read sixteen samples short. */
        unsigned frames=orbitals_audio_ps5_pcm_frames();
        unsigned reads=count==960 ? 2 : 1;
        if(frames!=(count==960 ? 3*SWR_AUDIO_FRAMES : ORB_AUDIO_GRAIN)) return 96;
        orbitals_audio_room(NULL,4800);
        if(orbitals_audio_ps5_pcm_frames()!=frames) return 96;
        if(q->count<241 || q->count+q->consumed!=count) return 97;
        for(unsigned i=0;i<reads;++i){
            ring_drain(out,256);
            for(unsigned j=0;j<512;++j)
                if(out[j]!=(!i && j<2*ORBITALS_LOOKAHEAD ? 0 : 8192)) return 98;
        }
        if(orbitals_take_device_short_frames() || orbitals_take_emergency_frames()) return 99;
        swr_aq_free(q);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"handoff")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 75;
        host_ready=worker_running=1;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(768);
        q->primed=1;
        q->envelope=1.f;
        q->previous[0]=q->previous[1]=.25f;
        float pcm[480];
        for(unsigned i=0;i<480;++i) pcm[i]=.25f;
        int16_t initial[512]={0}, out[512];
        if(orbitals_audio_ps5_write_s16(initial,256) || !orbitals_audio_ps5_defer(ORB_AUDIO_GRAIN)) return 76;
        swr_audio_submit_at(pcm,240,0);
        if(q->consumed || orbitals_audio_ps5_pcm_frames()!=256) return 77;
        primary_handoff=1;
        OrbitalsAudioSource effect={0};
        effect.queue.primed=1;
        audio_sources=&effect;
        swr_audio_submit_at(pcm,1,0);
        if(q->consumed || orbitals_audio_ps5_pcm_frames()!=256) return 78;
        audio_sources=NULL;
        swr_audio_submit_at(pcm,240,0);
        if(orbitals_audio_ps5_pcm_frames()!=496 || q->count+q->consumed!=481) return 79;
        swr_audio_submit_at(pcm,240,0);
        swr_audio_submit_at(pcm,240,0);
        if(orbitals_audio_ps5_pcm_frames()!=736 || q->count+q->consumed!=961) return 80;
        ring_drain(out,256);
        ring_drain(out,256);
        for(unsigned i=0;i<512;i++)
            if(out[i]!=(i<2*ORBITALS_LOOKAHEAD ? 0 : 8192)) return 81;
        if(orbitals_take_emergency_frames() || orbitals_take_device_short_frames()) return 82;
        swr_aq_free(q);
        return 0;
    }
    if(argc==1) return orbitals_audio_trace_enabled();
    if(argc==2 && !strcmp(argv[1],"overlap")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 57;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(1024);
        q->primed=1;
        q->steady_ticks=1000;
        q->count=q->buffer_frames=q->prime=q->prime_timeout=840;
        for(int i=1;i<=401;i++) orbitals_audio_note_poll(i*2500000ull);
        /* One short effect must not commit the next scene to high delay. */
        for(int i=0;i<199;i++) audio_adjust_reserve(q,5000000,0);
        if(q->buffer_frames!=840) return 58;
        audio_adjust_reserve(q,5000000,1);
        for(int i=0;i<200;i++) audio_adjust_reserve(q,5000000,0);
        if(q->buffer_frames!=140*48) return 59;
        /* Lose the intermediate poll, then let the second input finish. */
        orbitals_audio_note_poll(403*2500000ull);
        audio_adjust_reserve(q,5000000,0);
        if(q->buffer_frames!=q->auto_reserve) return 60;
        for(int i=0;i<10000;i++) audio_adjust_reserve(q,5000000,1);
        if(q->buffer_frames!=552 || !q->primed) return 61;
        for(int i=404;i<=804;i++) orbitals_audio_note_poll(i*2500000ull);
        audio_adjust_reserve(q,5000000,1);
        if(q->buffer_frames!=624 || !q->primed) return 85;
        swr_aq_free(q);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"tails")){
        worker_running=host_ready=1;
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 60;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(512);
        q->primed=1;
        q->envelope=1;
        float packet[480]={0}, block[480];
        for(int i=0;i<240;i++) packet[2*i+1]=(i+1)/256.f;
        SwrAudioQueue *s=source_queue(&secondary);
        s->head=s->capacity-53;
        if(swr_aq_push(s,packet,240)!=240) return 61;
        orbitals_audio_restart_source(&secondary);
        SwrAudioQueue *tail=&audio_sources->queue;
        if(!audio_sources->draining || tail->count!=240 || s->count ||
           source_queue(&secondary)!=s || memcmp(tail->pcm,packet,sizeof packet)) return 62;
        for(int i=0;i<16;i++){
            if(swr_aq_push(s,packet,240)!=240) return 63;
            orbitals_audio_restart_source(&secondary);
        }
        unsigned total=0, sources=0;
        for(OrbitalsAudioSource *a=audio_sources;a;a=a->next){
            total+=a->queue.count;
            ++sources;
        }
        if(total!=17*240 || sources>9) return 64;
        orbitals_audio_flush_source(&secondary);
        if(audio_sources) return 65;
        s=source_queue(&secondary);
        swr_aq_push(s,packet,240);
        orbitals_audio_restart_source(&secondary);
        orbitals_audio_detach(&secondary);
        for(int i=0;i<70;i++) render_sources(block,0);
        if(audio_sources) return 66;
        swr_aq_free(q);
        return 0;
    }
    if((argc==5 || argc==6) && !strcmp(argv[1],"effect")){
        unsigned depth=atoi(argv[2]), first=atoi(argv[3]), continuous=atoi(argv[4]);
        unsigned repeat=argc==6 ? atoi(argv[5]) : 400;
        float primary[480]={0}, effect[480]={0}, block[480];
        SwrAudioQueue *q=&output_queue;
        worker_running=host_ready=1;
        if(!swr_aq_init(q,48000)) return 55;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(512);
        q->primed=1;
        q->envelope=1;
        q->buffer_frames=q->prime=q->prime_timeout=840;
        for(unsigned i=0;i<depth;i++) swr_aq_push(q,primary,240);
        /* The worker wakes late. Its target grows, but the sound that's
           actually queued is still only a few blocks ahead. */
        audio_adjust_reserve(q,20000000,1);
        for(unsigned i=0;i<240;i++) primary[2*i]=effect[2*i+1]=.25f;
        int left=-1, right=-1, second_left=-1, second_right=-1;
        for(unsigned tick=0;tick<(continuous ? 80 : 480);tick++){
            int pulse=tick==0 || tick==repeat;
            if(tick==repeat && argc==6) orbitals_audio_restart_source(&secondary);
            /* Opposite polarities let us time both effects even when
               the first is still queued at the second submission. */
            if(!continuous) for(unsigned i=0;i<240;i++){
                effect[2*i+1]=tick==repeat ? -.25f : .25f;
                primary[2*i]=pulse ? effect[2*i+1] : 0;
            }
            u64 end=(tick+1)*5000000ull;
            if(first && (pulse || continuous)) orbitals_audio_submit_source(&secondary,effect,240,end);
            swr_audio_submit_at(primary,240,end);
            if(!first && (pulse || continuous)) orbitals_audio_submit_source(&secondary,effect,240,end);
            render_sources(block,0);
            for(int i=0;i<240;i++){
                if(block[2*i]>.125f && left<0) left=tick*240+i;
                if(block[2*i+1]>.125f && right<0) right=tick*240+i;
                if(block[2*i]<-.125f && second_left<0) second_left=tick*240+i;
                if(block[2*i+1]<-.125f && second_right<0) second_right=tick*240+i;
                if(continuous && right>=0 && block[2*i+1]<.124f) return 56;
            }
        }
        printf("%d %d",left,right);
        if(!continuous) printf(" %d %d",second_left,second_right);
        puts("");
        while(audio_sources) free_source(&audio_sources);
        swr_aq_free(q);
        return 0;
    }
    if(argc==3 && !strcmp(argv[1],"reserve")){
        float pcm[480], block[480];
        for(unsigned i=0;i<480;i++) pcm[i]=.25f;
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 51;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        int joining=!strcmp(argv[2],"join");
        if(joining && swr_aq_push(source_queue(&secondary),pcm,240)!=240) return 52;
        orbitals_audio_size_buffer(512);
        if(!joining){
            /* Empty the reduced queue before the worker notices a late
               submission. The next tick restores the larger target. */
            q->primed=1;
            q->envelope=1;
            q->buffer_frames=q->prime=q->prime_timeout=840;
            q->consumed=q->accepted=2000;
            for(int i=0;i<5;i++){
                audio_adjust_reserve(q,5000000,!secondary_active());
                render_sources(block,0);
            }
            if(q->primed || q->prime_timeout!=q->auto_reserve) return 53;
        }
        unsigned elapsed=0;
        while(!q->primed && elapsed<350){
            if(swr_aq_push(q,pcm,240)!=240) return 54;
            audio_adjust_reserve(q,5000000,!secondary_active());
            render_sources(block,0);
            elapsed+=5;
        }
        printf("%u %u\n",elapsed,q->auto_reserve/48);
        while(audio_sources) free_source(&audio_sources);
        swr_aq_free(q);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"padding")){
        float pcm[SWR_AUDIO_FRAMES*2]={0};
        worker_running=host_ready=1;
        if(!swr_aq_init(&output_queue,48000)) return 30;
        swr_audio_set_low_latency(1);
        /* A queued pause is guest PCM even when waiting for enough to start. */
        if(swr_aq_push(&output_queue,pcm,240)!=240) return 31;
        render_sources(pcm,0);
        if(output_queue.empty_tail || output_queue.count!=240) return 32;
        output_queue.waiting=output_queue.prime_timeout;
        render_sources(pcm,0);
        if(output_queue.empty_tail || !output_queue.primed) return 33;
        /* Stop partway through a fade. Only frames after it can be replaced. */
        output_queue.count=0;
        output_queue.previous[0]=.5f;
        output_queue.envelope=1.f;
        output_queue.stall_frames=ORBITALS_STALL_WINDOW;
        swr_aq_render(&output_queue,pcm,120,0);
        if(output_queue.empty_tail || !output_queue.primed) return 43;
        render_sources(pcm,0);
        unsigned tail=mixer_empty_tail(1);
        if(tail<119 || tail>120 || mixer_empty_tail(0)) return 34;
        if(!pcm[0] || pcm[(240-tail)*2]) return 35;
        g_wr=ORB_AUDIO_GRAIN;
        host_write_packet(pcm,240,tail);
        if(g_padding!=tail-ORBITALS_LOOKAHEAD || ring_avail()!=ORB_AUDIO_GRAIN+240) return 36;
        if(orbitals_audio_ps5_pcm_frames()!=ORB_AUDIO_GRAIN+240-g_padding) return 47;
        if(!g_ring[(ORB_AUDIO_GRAIN+ORBITALS_LOOKAHEAD)*2]) return 37;
        render_sources(pcm,0);
        if(mixer_empty_tail(1)!=240) return 38;
        host_write_packet(pcm,240,240);
        if(g_padding!=240+tail-ORBITALS_LOOKAHEAD || ring_avail()!=ORB_AUDIO_GRAIN+480) return 39;
        if(orbitals_audio_ps5_pcm_frames()!=ORB_AUDIO_GRAIN+480-g_padding) return 48;
        /* A silent recording after an underrun must still occupy the PCM ring. */
        unsigned before=g_wr;
        host_write_packet(pcm,240,0);
        if(g_wr!=before+240 || ring_avail()!=ORB_AUDIO_GRAIN+720) return 40;
        /* A nearly empty ring needs one uninterrupted write. */
        g_rd=g_wr-64;
        g_padding=0;
        host_write_packet(pcm,240,tail);
        if(g_padding || ring_avail()!=304) return 44;
        for(unsigned n=0;n<=ORBITALS_LOOKAHEAD;n++){
            OrbitalsLimiter limiter={0};
            if(orbitals_limit_padding(&limiter,240,n)) return 41;
            unsigned expected=n==ORBITALS_LOOKAHEAD ? 240 : 240-ORBITALS_LOOKAHEAD;
            if(orbitals_limit_padding(&limiter,240,240)!=expected) return 42;
        }
        swr_aq_free(&output_queue);
        return 0;
    }
    if(argc==3 && !strcmp(argv[1],"expiry")){
        /* Keep credit across the recorded 130 ms gap and a 190 ms stress
           pause. Check expiry and the separate larger packet limit. */
        stream.cap=513;
        stream.retry_packet=packet=512;
        stream.consumed=48000;
        stream.observed_end=48000;
        stream.wait_writer=1;
        float pcm[SMX_PACKET_MAX*2]={0};
        publish_packet();
        u64 at=5000000;
        if(smx_refill(&stream,pcm,240,at,at,SMX_BUFFERED,1536)!=240 ||
           stream.refill_until!=at+200000000) return 119;
        stream.late_frames=512;
        at+=strtoull(argv[2],NULL,10);
        unsigned got=smx_refill(&stream,pcm,240,at,at,SMX_BUFFERED,1536);
        if(got!=(at>205000000 ? 240 : 272)) return 120;
        stream.retry_packet=640;
        if(smx_history(&stream)!=30) return 129;
        stream.wait_writer=0;
        return smx_history(&stream)!=SMX_QUEUE_TICKS;
    }
    if(argc==2 && !strcmp(argv[1],"writer-reserve")){
        SwrAudioQueue *q=&output_queue;
        if(!swr_aq_init(q,48000)) return 122;
        now=1000000000;
        q->buffer_frames=requested_buffer;
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(512);
        if(q->auto_reserve!=290*48) return 123;
        const unsigned packets[]={0,240,480,481,512,639,640,1024};
        for(unsigned i=0;i<sizeof packets/sizeof packets[0];i++){
            orbitals_audio_note_writer(packets[i]);
            audio_adjust_reserve(q,5000000,1);
            unsigned want=(i>=3 && i<=5 ? 100 : 290)*48;
            if(q->buffer_frames!=want || q->prime!=want || q->prime_timeout!=want) return 124;
        }
        orbitals_audio_note_writer(512);
        audio_adjust_reserve(q,5000000,0);
        if(q->buffer_frames!=290*48) return 125;
        now+=149999999;
        audio_adjust_reserve(q,5000000,1);
        if(q->buffer_frames!=100*48) return 126;
        q->envelope=1.f; q->primed=1; q->steady_ticks=1000; q->count=q->buffer_frames;
        audio_trim_excess_silence(q);
        if(q->skipped || q->count!=100*48) return 127;
        ++now;
        audio_adjust_reserve(q,20000000,1);
        if(q->buffer_frames!=290*48) return 128;
        orbitals_audio_note_writer(512);
        swr_audio_set_low_latency(0);
        swr_audio_set_low_latency(1);
        orbitals_audio_size_buffer(512);
        if(audio_small_writer_active(q)) return 129;
        orbitals_audio_note_writer(512);
        buffer_mode=BUFFER_SYNC;
        orbitals_audio_size_buffer(512);
        audio_adjust_reserve(q,20000000,1);
        if(q->buffer_frames!=ORBITALS_SYNC_BUFFER) return 130;
        buffer_mode=BUFFER_AUTO;
        orbitals_audio_size_buffer(640);
        if(audio_small_writer_active(q)) return 131;
        swr_aq_free(q);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"input-stats")){
        float pcm[512*2]={0};
        u64 gap,writes,busy;
        u32 size,capacity;
        stream.cap=513;
        packet=512;
        worker_running=1;
        output_queue.buffer_frames=4800;
        publish_packet();
        if(smx_pull_timed(&stream,pcm,240,5000000)!=240 ||
           smx_pull_timed(&stream,pcm,272,10000000)!=272) return 130;
        orbitals_take_input_stats(&gap,&writes,&busy,&size,&capacity);
        if(gap || writes!=1 || busy || size || capacity!=512) return 131;
        publish_packet();
        if(smx_pull_timed(&stream,pcm,512,135000000)!=512) return 132;
        stream.separate=1;
        publish_packet();
        if(smx_pull_timed(&stream,pcm,512,335000000)!=512) return 133;
        orbitals_take_input_stats(&gap,&writes,&busy,&size,&capacity);
        if(gap!=130000000 || writes!=1 || busy || size!=512 || capacity!=512) return 134;
        orbitals_take_input_stats(&gap,&writes,&busy,&size,&capacity);
        return gap || writes || busy || size || capacity;
    }
    if((argc==2 || argc==3) && !strcmp(argv[1],"stage-packet")){
        if(pthread_mutex_init(&g_smx_lk.l,NULL) || !swr_aq_init(&output_queue,48000)) return 140;
        worker_running=1;
        output_queue.buffer_frames=4800;
        swr_audio_set_low_latency(1);
        output_queue.primed=1;
        stream.cap=513;
        if(argc==3){
            buffer_mode=BUFFER_DIRECT;
            stream.cap=2049;
            next_write=20000000;
            stream.drained_ns=next_write-10050000;
            gw32(stream.buf+68,2000);
            gw32(stream.buf+4100,2000);
        }

        packet=stream.retry_packet=512;
        stream.data_ev=&data_ready;
        g_smx=&stream;
        g_smx_deadline=stream.refill_until=next_write;
        stream.consumed=stream.observed_end=sent=48000;
        stream.late_frames=32;
        marker=sent+512;
        if(argc==3){
            /* Reject extra data, a burst, and a writer with insufficient
               time left for a poll. None may change the ring cursor. */
            publish_packet();
            u32 wp=gr32(stream.buf+4100);
            gw32(stream.buf+4100,wp+1);
            orbitals_smx_offer((uintptr_t)&data_ready);
            gw32(stream.buf+4100,wp);
            stream.drained_ns=next_write-2000000;
            orbitals_smx_offer((uintptr_t)&data_ready);
            stream.drained_ns=next_write-10600000;
            orbitals_smx_offer((uintptr_t)&data_ready);
            if(gr32(stream.buf+68)!=2000 || stream.staged || output_queue.count || events) return 147;
            stream.drained_ns=next_write-10050000;
        }else publish_packet();
        orbitals_smx_offer((uintptr_t)&data_ready);
        if(stream.staged!=480 || output_queue.count!=32 || stream.late_frames ||
           stream.consumed!=sent || events!=1) return 141;
        /* Overwrite the ring before the next tick. No future samples
           may precede the old tail, even if a tick has no room. */
        publish_packet();
        orbitals_smx_offer((uintptr_t)&data_ready);
        if(stream.staged!=480 || stream.consumed!=48512) return 142;
        float pcm[1536*2]={0};
        if(smx_refill(&stream,pcm,240,next_write,next_write,SMX_BUFFERED,0) ||
           stream.staged!=480 || stream.late_frames!=240) return 143;
        for(int i=0;i<2;i++){
            next_write+=5000000;
            if(smx_refill(&stream,pcm+480*i,240,next_write,next_write,SMX_BUFFERED,240)!=240) return 144;
        }
        next_write+=5000000;
        if(smx_refill(&stream,pcm+960,240,next_write,next_write,SMX_BUFFERED,512)!=480 ||
           stream.staged || stream.late_frames) return 145;
        for(int i=0;i<960;i++) if(pcm[2*i+1]!=(i<480 ? -.25f : .25f)) return 146;
        swr_aq_free(&output_queue);
        pthread_mutex_destroy(&g_smx_lk.l);
        return 0;
    }
    if(argc==2 && !strcmp(argv[1],"writer-handoff")){
        if(pthread_mutex_init(&g_smx_lk.l,NULL) || !swr_aq_init(&output_queue,48000)) return 110;
        uintptr_t token=(uintptr_t)&data_ready;
        worker_running=1;
        output_queue.buffer_frames=13920;
        swr_audio_set_low_latency(1);
        stream.cap=513;
        packet=512;
        stream.data_ev=&data_ready;
        g_smx=&stream;
        g_smx_deadline=next_write;
        stream.refill_until=next_write;
        stream.late_frames=512;
        publish_packet();
        if(orbitals_smx_offer(0) || orbitals_smx_offer(token+1)) return 111;
        pthread_mutex_lock(&g_smx_lk.l);
        if(orbitals_smx_offer(token)) return 112;
        pthread_mutex_unlock(&g_smx_lk.l);
        stream.opened=0;
        if(orbitals_smx_offer(token)) return 113;
        u64 gap,writes,busy;
        u32 size,capacity;
        orbitals_take_input_stats(&gap,&writes,&busy,&size,&capacity);
        if(busy!=1 || writes) return 135;
        stream.opened=1;
        stream.refill_until--;
        if(orbitals_smx_offer(token)) return 114;
        stream.refill_until++;
        stream.late_frames--;
        if(orbitals_smx_offer(token)) return 115;
        stream.late_frames++;
        SmxStream other={0};
        stream.next=&other;
        if(orbitals_smx_offer(token)) return 116;
        stream.next=NULL;
        if(stream.consumed || !orbitals_smx_offer(token) || orbitals_smx_offer(token)) return 117;
        if(stream.consumed!=512 || output_queue.count!=512 || stream.late_frames ||
           g_smx_deadline!=next_write || events!=1) return 118;
        swr_aq_free(&output_queue);
        pthread_mutex_destroy(&g_smx_lk.l);
        return 0;
    }
    if(argc==2){
        u64 late, empty;
        int16_t pcm[512];
        ring_drain(pcm,256);
        if(orbitals_take_device_short_frames()) return 11;
        g_wr=512;
        ring_drain(pcm,256);
        ring_drain(pcm,256);
        g_wr+=80;
        ring_drain(pcm,256);
        if(orbitals_take_device_short_frames()!=176 || orbitals_take_device_short_frames()) return 12;
        worker_running=1;
        if(!swr_aq_init(&output_queue,48000)) return 13;
        stream.cap=513;
        g_smx=&stream;
        smx_tick();  /* No first packet yet. */
        next_write+=5000000;
        gw32(stream.buf+4100,240);
        smx_tick();
        next_write+=17000000;
        smx_tick();  /* Three empty deadlines, first 12 ms late. */
        orbitals_take_mixer_stats(&late,&empty);
        if(late!=12000000 || empty!=3) return 14;
        u64 longest,recovered;
        orbitals_take_supply_stats(&longest,&recovered);
        if(longest!=3 || recovered || orbitals_take_rebuffers()) return 68;
        orbitals_take_supply_stats(&longest,&recovered);
        if(longest || recovered) return 69;
        orbitals_take_mixer_stats(&late,&empty);
        if(late || empty) return 15;
        output_queue.count=4800;
        next_write+=5000000;
        smx_tick();  /* Output backpressure is not an empty source. */
        orbitals_take_mixer_stats(&late,&empty);
        if(empty) return 16;
        orbitals_take_supply_stats(&longest,&recovered);
        if(longest || recovered || stream.empty_run) return 70;
        output_queue.count=0;
        next_write+=5000000;
        smx_tick();
        gw32(stream.buf+4100,480);
        next_write+=1000000;
        smx_tick();  /* A successful intermediate read ends the streak. */
        orbitals_take_supply_stats(&longest,&recovered);
        if(longest!=1 || recovered!=240 || stream.empty_run) return 71;
        orbitals_take_supply_stats(&longest,&recovered);
        if(longest || recovered) return 72;
        OrbitalsAudioSource idle={0};
        audio_sources=&idle;
        output_queue.primed=output_queue.count=0;
        output_queue.catchup_margin=480;
        output_queue.reserve=1440;
        output_queue.recovery_frames=48000;
        output_queue.since_push=2400;
        if(secondary_active() || mixer_starved()) return 22;
        output_queue.since_push+=240;
        if(!mixer_starved()) return 23;
        idle.queue.count=1;
        if(!secondary_active()) return 24;
        idle.queue.count=0;
        idle.queue.primed=1;
        if(!secondary_active()) return 25;
        audio_sources=NULL;
        swr_aq_free(&output_queue);
        return 0;
    }
    quiet_intro=getenv("QUIET_INTRO")!=NULL;
    if(getenv("TONE_FILE")){
        tone=fopen(getenv("TONE_FILE"),"wb");
        if(!tone) return 99;
    }
    duration=argc>=8 ? atoi(argv[7]) : (argc>=5 ? 60 : 20);
    if(argc>=9) marker=atoi(argv[8]);
    if(argc>=10) secondary=atoi(argv[9]);
    recovery=argc>=11 ? atoi(argv[10]) : 3;
    stall_ms=atoi(argv[1]);
    ppm=atoi(argv[2]);
    worker_running=host_ready=1;
    g_opt_audio_slowdown=0;
    if(!swr_aq_init(&output_queue,48000)) return 1;
    /* The original schedules exercise the low-latency path. Replay the
       same producer throttling with the runtime buffer and event clock. */
    if(argc>=12){
        if(strcmp(argv[11],"default")) orbitals_audio_buffer_option(argv[11]);
        output_queue.buffer_frames=requested_buffer;
        buffer_mode=requested_mode;
        if(argc>=13) poll_us=atoi(argv[12]);
        if(argc>=14) skip_percent=atoi(argv[13]);
        if(argc>=15) skip_until=atoi(argv[14]);
        stream.data_ev=&data_ready;
    }
    swr_audio_set_low_latency(1);
    if(argc>=5){
        packet=atoi(argv[3]); gap_ticks=atoi(argv[4]);
        if(argc>=6) seed=atoi(argv[5]);
        stream.cap=(argc>=16 ? (unsigned)atoi(argv[15]) : packet)+1;
        if(stream.cap<=packet || stream.data+8ull*stream.cap>sizeof memory) return 49;
        if(argc>=17){
            warmup=atoi(argv[16]);
            next_stall=warmup*1000000000ull;
            count_breaks=argc>=18 && atoi(argv[17]);
            if(argc>=19) blocked_ticks=atoi(argv[18]);
            prefill=argc==20 && !strcmp(argv[19],"prefill");
            allow_retries=argc==20 && !strcmp(argv[19],"retries");
            if(argc==21 && !strcmp(argv[19],"stop-retries")){
                allow_retries=1;
                retry_end=warmup*1000000000ull+atoi(argv[20])*1000000ull;
            }
            if(argc==21 && !strcmp(argv[19],"start-retries")){
                allow_retries=1;
                retry_start=atoi(argv[20])*1000000000ull;
            }
            if(argc==21 && !strcmp(argv[19],"switch")){
                next_packet=atoi(argv[20]);
                if(!next_packet || next_packet>=stream.cap) return 74;
            }
        }
        g_smx=&stream;
    }
    AudOut port={0};
    if(pthread_mutex_init(&g_aout_lk.l,NULL)) return 52;
    if(argc>=7){ busy_log=atoi(argv[6]); g_aouts=&port; }
    const char *phase=getenv("STALL_BEFORE_READ");
    if(phase) stall_before_read=atoi(phase);
    const char *resume=getenv("AUDIO_RESUME_SEED");
    if(resume) resume_seed=(unsigned)strtoul(resume,NULL,10);
    if(getenv("PACKET_US")){
        if(tone){
            stream.channels=6;
            stream.stride=24;
            stream.dialogue_focus=1;
            if(stream.data+24ull*stream.cap>sizeof memory) return 121;
        }
        render_ns=1000ull*atoi(getenv("PACKET_US"));
        offer_now=getenv("NO_OFFER")==NULL;
        if(getenv("WAKE_OFFSET_US")) wake_offset=1000ull*atoi(getenv("WAKE_OFFSET_US"));
        if(getenv("TIMING_BINS")){
            while(trace_rows<1024 && scanf("%u %u",&trace[trace_rows].empty_ticks,
                                          &trace[trace_rows].late_us)==2) trace_rows++;
            if(!trace_rows) return 105;
        }
        ready_at=5000000;
        if(pthread_mutex_init(&g_smx_lk.l,NULL)) return 109;
    }
    audio_output_worker(NULL);
    if(render_ns){
        u64 supplied, offered;
        orbitals_take_delivery_stats(&supplied,&offered);
        if(supplied!=stream.consumed || (offers && !offered) || offered>smx_retry_frames) return 106;
        orbitals_take_delivery_stats(&supplied,&offered);
        if(supplied || offered || next_row!=trace_rows || next_peak!=trace_rows) return 107;
        u64 wake=orbitals_take_wake_lateness();
        if(orbitals_take_wake_lateness() || (!trace_rows && !stall_ms && wake)) return 108;
        printf("%u %llu %llu %llu ",offers,orbitals_take_rebuffers(),smx_empty_ticks,smx_retry_frames);
        pthread_mutex_destroy(&g_smx_lk.l);
    }
    if(buffer_mode==BUFFER_SYNC && packet && duration>=10){
        unsigned mixer,device;
        orbitals_audio_depth_ms(&mixer,&device);
        if(!mixer || mixer>1000 || !device || device>50) return 101;
    }
    if(resume_seed) return 87;
    if(stall_before_read && !injected) return 86;
    if(primary_handoff) return 83;
    if(getenv("CHECK_AUDIO_DEADLINES") && orbitals_take_emergency_frames()) return 84;
    if(getenv("REPORT_AUDIO_REPAIR"))
        printf("%llu ",(unsigned long long)orbitals_take_emergency_frames());
    u64 worker_late=orbitals_take_worker_lateness();
    if((stall_ms>=10 && !worker_late) || orbitals_take_worker_lateness()) return 17;
    if(packet && !gap_ticks && !secondary && !skip_percent && output_queue.auto_reserve &&
       worker_late>(stall_ms+8)*1000000ull) return 67;
    if(log_calls){ fprintf(stderr,"%u blocking logs on audio paths\n",log_calls); return 4; }
    if(argc==20 && !strcmp(argv[19],"supply")){
        u64 longest,recovered;
        orbitals_take_supply_stats(&longest,&recovered);
        printf("%llu %llu %llu ",longest,recovered,orbitals_take_rebuffers());
        if(orbitals_take_rebuffers()) return 73;
    }
    if(marker){
        if(!begin || end<=begin) return 18;
        printf("%u ",end-begin);
    }
    if(count_breaks) printf("%u %u ",breaks,max_step);
    if(skip_until) printf("%u ",mid_buffer);
    if(argc>=12) printf("%u %u %u %u ",begin, onset_zeros, output_queue.buffer_frames, faded);
    if(tone && fclose(tone)) return 100;
    if(quiet_intro) printf("%llu ",(unsigned long long)output_queue.skipped);
    if(packet && (stream.consumed!=duration*48000ull || (!quiet_intro && output_queue.skipped) ||
                  output_queue.consumed+output_queue.count!=output_queue.accepted ||
                  output_queue.accepted!=stream.consumed)) return 3;
    printf("%u %u %u %u %u %u %u\n",stalls,first_prime,missed,late_missed,
           late_zeros,peak_depth,output_queue.count);
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
}
""")
    binary = work / "clock"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-pthread",
                    "-ffunction-sections", "-fdata-sections", strip, "-I", staged,
                    "-I", Path(__file__).resolve().parents[1] / "ps5", "-I",
                    DEFAULT_UPSTREAM / "runtime", source, "-lm", "-o", binary], check=True)
    return binary


def test_only_empty_frames_after_the_fade_can_be_replaced(device_clock):
    subprocess.run([device_clock, "padding"], check=True, timeout=10)


@pytest.mark.parametrize("packet,worker_ms,ppm,poll_us,warmup", [
    (512, 45, 0, 2500, 10),
    (960, 65, 500, 5000, 10),
    (1024, 100, 700, 2500, 10),
    (1536, 45, 0, 5000, 380),
    (1024, 100, 700, 2500, 380),
    (1024, 100, 700, 5000, 380),
])
def test_mixer_covers_worker_pauses_longer_than_the_device_queue(
        device_clock, packet, worker_ms, ppm, poll_us, warmup):
    # The writer keeps supplying real samples while the worker misses
    # more than the 40 ms normally held in the device.
    duration = 40 if warmup == 10 else 418
    args = [worker_ms, ppm, packet, 0, 733489070, 0, duration, 0, 0, 3, "auto",
            poll_us, 0, 0, packet, warmup, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    breaks, step, _, onset, _, fades, stalls, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert stalls > 0
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("count", [512, 600, 960])
def test_rescue_completes_reads_without_spending_the_mixer_reserve(device_clock, count):
    subprocess.run([device_clock, "rescue", str(count)], check=True, timeout=10)


def test_handoff_preserves_the_limiter_and_never_advances_an_effect(device_clock):
    subprocess.run([device_clock, "handoff"], check=True, timeout=10)


@pytest.mark.parametrize("packet,grains,warmup,worker,ppm,seed", [
    (768, 6, 90, 35, 0, 101297),
    (960, 4, 90, 35, 0, 101297),
    (1536, 4, 90, 35, 0, 101297),
    (1536, 5, 90, 35, 0, 101297),
    # No submission arrives in time. The mixer's next poll must use
    # either a complete block or the partial block still in the queue.
    (640, 3, 150, 21, -79, 733489070),
    (640, 3, 150, 35, 0, 101297),
    (640, 4, 150, 35, 0, 101297),
    (640, 5, 150, 35, 0, 101297),
    (640, 6, 150, 35, 0, 101297),
    (640, 7, 150, 35, 0, 101297),
    (768, 7, 90, 33, 222, 413416815),
])
def test_writer_refills_while_output_worker_misses_a_read(
        device_clock, packet, grains, warmup, worker, ppm, seed):
    # The device reads 256 frames at a time. Delay the worker for 35 ms
    # with less than this many reads left and no complete mixer packet.
    args = [worker, ppm, packet, 14, seed, 0, warmup+38, warmup*48000-4800,
            3, 3, "auto", 2500, 0, 0, packet, warmup, 1, 0, "retries"]
    env = {**os.environ, "STALL_BEFORE_READ": str(grains), "CHECK_AUDIO_DEADLINES": "1"}
    raw = subprocess.check_output([device_clock, *map(str, args)], env=env, text=True, timeout=15)
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("grains", range(3, 8))
def test_late_bridge_poll_keeps_the_last_partial_block(device_clock, grains):
    # The first pause outlasts the remaining real samples. Keep the
    # existing one-read repair, and verify the marker across the pause.
    args = [33, 222, 1280, 14, 413416815, 0, 128, 90*48000-4800,
            3, 3, "auto", 2500, 0, 0, 1280, 90, 1, 0, "retries"]
    env = {**os.environ, "STALL_BEFORE_READ": str(grains), "REPORT_AUDIO_REPAIR": "1"}
    raw = subprocess.check_output([device_clock, *map(str, args)], env=env, text=True, timeout=15)
    repair, length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert 0 < repair <= 2*256
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("grains,resume_seed,max_silence", [
    (5, 0, 66), (6, 0, 80),
    (5, 2300165825, 66), (6, 3005964003, 80),
])
def test_empty_bridge_resumes_once_when_small_writes_return(device_clock, grains, resume_seed, max_silence):
    # The guest runs out of samples and blocks writes even after the
    # device has drained. Measure recovery from this forced interruption.
    args = [21, -79, 512, 14, 733489070, 0, 188, 150*48000-4800,
            3, 3, "auto", 5000, 0, 0, 512, 150, 1]
    env = {**os.environ, "STALL_BEFORE_READ": str(grains), "REPORT_AUDIO_REPAIR": "1"}
    env["AUDIO_RESUME_SEED"] = str(resume_seed)
    raw = subprocess.check_output([device_clock, *map(str, args)], env=env, text=True, timeout=15)
    repair, length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks <= 1 and step <= 35 and repair <= 2*256
    assert onset == missed == short == 0
    assert zeros <= max_silence*48 and fades <= max_silence*48+4*256


def test_partial_refill_without_an_empty_device_keeps_its_lead(device_clock):
    # There is no spent bridge to credit. Starting a block early turns
    # a single slow write into two interruptions on the regular clock.
    args = [10, 266, 512, 14, 996631912, 0, 112, 60*48000-4800,
            3, 3, "auto", 5000, 0, 0, 512, 60, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35 and zeros <= 81*48 and fades <= 91*48


@pytest.mark.parametrize("ppm,worker,seed,warmup", [
    (82, 27, 1329480218, 128),
    (68, 35, 4617562, 126),
])
def test_narrow_packet_handoff_preserves_the_next_word(device_clock, ppm, worker, seed, warmup):
    # Waiting one read too few can drain the mixer before its next packet.
    # Waiting too long during recovery can leave the device without PCM.
    args = [worker, ppm, 648, 14, seed, 0, 189, warmup*48000-4800,
            3, 3, "auto", 2500, 0, 0, 648, warmup, 1, 0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup,poll", [
    (512, 35, 0, 101297, 220, 2500),
    (640, 21, -79, 733489070, 150, 2500),
    (640, 35, 0, 101297, 150, 2500),
    (768, 33, 222, 413416815, 90, 2500),
    (1536, 21, -79, 733489070, 90, 2500),
    (1536, 35, 0, 101297, 90, 2500),
    (512, 33, 222, 413416815, 90, 5000),
    (512, 35, 0, 101297, 90, 5000),
    (640, 21, -79, 733489070, 90, 5000),
    (640, 33, 222, 413416815, 30, 5000),
    *((p, 35, 0, 101297, 30, 5000) for p in (768, 960, 1024)),
    *((p, 33, 222, 413416815, 30, 5000) for p in (768, 960, 1024, 1280, 1536)),
    *((p, 21, -79, 733489070, 30, 5000) for p in (768, 960, 1024, 1536)),
])
def test_late_primary_meets_real_device_deadlines(device_clock, packet, worker, ppm, seed, warmup, poll):
    # Stop the writer for 95 ms every second and randomly stall the worker.
    # The positive marker straddles the first gap. Check both its duration
    # and the continuous signal, including the rest of the run.
    args = [worker, ppm, packet, 14, seed, 0, warmup+38, warmup*48000-4800,
            3, 3, "auto", poll, 0, 0, packet, warmup, 1]
    if poll == 2500:
        args += [0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup,poll,start,repaired", [
    (512, 21, -79, 733489070, 150, 5000, 7204305, 84),
    (1024, 33, 222, 413416815, 90, 2500, 4320950, 203),
    (1280, 33, 222, 413416815, 90, 2500, 4320936, 315),
])
def test_partial_device_read_keeps_the_original_clock(
        device_clock, packet, worker, ppm, seed, warmup, poll, start, repaired):
    # Unlike the on-time cases above, the next write misses the physical
    # read. Count every repaired frame, including repeated late writes.
    args = [worker, ppm, packet, 14, seed, 0, warmup+38, warmup*48000-4800,
            3, 3, "auto", poll, 0, 0, packet, warmup, 1]
    if poll == 2500:
        args += [0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "REPORT_AUDIO_REPAIR": "1"})
    count, length, breaks, step, first, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert count == repaired and first == start
    assert abs(length - 12000) <= 13
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed", [
    (768, 28, 55, 811965558),
    (960, 32, -356, 667222164),
    (1024, 35, -132, 1997571851),
    (1280, 17, 13, 1500886182),
])
def test_late_primary_without_extra_read_slots(device_clock, packet, worker, ppm, seed):
    # The producer is blocked for 95 ms, but a full packet of overdue
    # samples is ready before the last device read. No retries are enabled.
    args = [worker, ppm, packet, 14, seed, 0, 124, 64*48000-4800,
            3, 3, "auto", 2500, 0, 0, packet, 64, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup,duration,poll,retries,max_silence", [
    (1280, 35, 102, 1792086699, 120, 168, 2500, True, 4320),
    (1536, 28, 404, 1282837795, 64, 124, 2500, False, 2880),
    (1024, 24, -212, 1659908973, 210, 256, 5000, False, 6240),
    (1024, 35, 0, 101297, 150, 188, 5000, False, 6000),
    (1280, 21, -79, 733489070, 315, 353, 5000, False, 5450),
    (1024, 32, -243, 2096603335, 270, 330, 2500, False, 4240),
    (960, 17, 247, 2088920205, 120, 180, 2500, True, 4561),
])
def test_large_write_resumes_once_after_starvation(
        device_clock, packet, worker, ppm, seed, warmup, duration, poll, retries, max_silence):
    # Unlike a late read, a true outage runs out of playable samples.
    # Check the duration of the gap and guard against a second fade.
    args = [worker, ppm, packet, 14, seed, 0, duration, warmup*48000-4800,
            3, 3, "auto", poll, 0, 0, packet, warmup, 1]
    if retries:
        args += [0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    _, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= max_silence and fades <= zeros + 2*240


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup,duration,retries,ms", [
    (640, 28, -62, 718516651, 190, 250, False, 128),
    (640, 35, -157, 129128259, 270, 330, False, 137),
    (768, 21, -79, 733489070, 220, 258, True, 113),
    (768, 35, 202, 1913664407, 120, 180, False, 107),
    (960, 17, 247, 2088920205, 120, 180, True, 94),
    (1024, 24, 349, 396815214, 210, 288, True, 103),
    (1280, 35, 0, 101297, 150, 188, True, 94),
    (1536, 21, -79, 733489070, 150, 188, True, 93),
])
def test_auto_recovery_after_the_mixer_reserve_settles(
        device_clock, packet, worker, ppm, seed, warmup, duration, retries, ms):
    # Force a 95 ms outage after clean playback. Count the entire gap,
    # including the time between the first returning packets. Also guard
    # against a second fade and against hiding a delay outside the marker.
    marker = warmup * 48000 - 4800
    args = [worker, ppm, packet, 14, seed, 0, duration, marker, 3, 3,
            "auto", 2500, 0, 0, packet, warmup, 1]
    if retries:
        args += [0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, start, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= ms * 48 and fades <= zeros + 480
    assert length <= 12000 + fades + 24
    assert start / (1 + ppm / 1_000_000) - marker <= 105 * 48


@pytest.mark.parametrize("packet,worker,gap,ppm,seed,warmup,duration,change,when,break_limit,silence_limit", [
    (960, 35, 15, 0, 1512465182, 310, 352, "stop-retries", 105, 1, 5280),
    (1280, 33, 16, 150, 1689721203, 170, 208, "stop-retries", 145, 2, 4800),
    (1280, 35, 15, -350, 85253481, 340, 378, "start-retries", 330, 1, 4080),
    (1024, 35, 15, 350, 97160698, 340, 378, "start-retries", 330, 1, 5040),
])
def test_recovery_when_extra_read_slots_change(
        device_clock, packet, worker, gap, ppm, seed, warmup, duration, change, when,
        break_limit, silence_limit):
    # Either gain a faster clock ten seconds before the first outage or
    # lose retry slots just after it. Finish any read already in progress.
    slow = change == "start-retries"
    args = [worker, ppm, packet, gap, seed, 0, duration, warmup*48000-4800,
            3, 3, "auto", 5000 if slow else 2500, 0, 0, packet, warmup, 1, 0, change, when]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    _, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= break_limit and step <= 35
    assert zeros <= silence_limit and fades <= zeros + breaks*480


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup,duration,max_silence", [
    (512, 10, 266, 996631912, 60, 112, 5280),
    (640, 24, 394, 1935160719, 60, 112, 3840),
    (512, 10, 351, 219068784, 72, 112, 5280),
    (480, 21, -250, 1590442970, 112, 150, 7226),
    (512, 27, -260, 1723226959, 34, 84, 5280),
    (512, 35, 174, 392995928, 103, 144, 5280),
    (576, 26, 87, 1203144404, 120, 168, 7486),
])
def test_small_write_recovery_does_not_prolong_a_gap(
        device_clock, packet, worker, ppm, seed, warmup, duration, max_silence):
    # These schedules exposed premature restarts and longer interruptions
    # when every late writer could consume the last device read.
    args = [worker, ppm, packet, 14, seed, 0, duration, warmup*48000-4800,
            3, 3, "auto", 5000, 0, 0, packet, warmup, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    _, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= max_silence and fades <= max_silence + 2*240


@pytest.mark.parametrize("ppm,seed,warmup,duration,max_gaps,max_silence", [
    (-350, 415750619, 210, 256, 0, 0),
    (153, 654469206, 115, 168, 1, 5280),
])
def test_partial_packet_bridges_a_slow_writer_when_the_worker_is_on_time(
        device_clock, ppm, seed, warmup, duration, max_gaps, max_silence):
    # A refill can save the whole word. If a later shortage does require
    # a restart, the time spent waiting on an empty ring counts only once.
    args = [0, ppm, 512, 14, seed, 0, duration, warmup*48000-4800,
            3, 3, "auto", 5000, 0, 0, 512, warmup, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert onset == missed == short == 0
    assert breaks <= max_gaps and step <= 35 and zeros <= max_silence
    assert fades <= zeros + breaks*480


@pytest.mark.parametrize("packet,capacity,blocked_ms", [
    (512, 512, 80), (512, 512, 85), (512, 512, 90), (512, 512, 95),
    (640, 640, 95), (1024, 1024, 90),
    # A single spare frame and space for an entire extra write both
    # used to disable recovery even though the writer was unchanged.
    (512, 513, 95), (512, 1024, 95), (512, 2048, 90),
    (1024, 2048, 95), (1536, 1537, 95), (1536, 3072, 95),
])
@pytest.mark.parametrize("worker", [0, 35])
def test_event_writer_catches_up_without_breaking_speech(device_clock, packet, capacity, blocked_ms, worker):
    # The writer is unavailable at the start of every 100 ms cycle.
    # Verify a quarter-second marker halfway through, including every
    # output sample around it, after the device has been under load.
    args = [worker, 0, packet, 0, 101297, 0, 60, 30*48000, 0, 3, "auto",
            2500, 0, 0, capacity, 2, 1, blocked_ms//5]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    length, breaks, step, start, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert start >= 30*48000
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed", [
    (768, 35, 0, 101297), (960, 35, 0, 101297),
    (1024, 21, -79, 733489070), (1280, 35, 0, 101297),
])
def test_late_solo_packet_reaches_device_before_fade(device_clock, packet, worker, ppm, seed):
    # After 90 s of steady playback the writer pauses for 95 ms each second
    # with additional shorter delays. A second stream must not mask a gap.
    args = [worker, ppm, packet, 14, seed, 0, 128, 0, 3, 3, "auto",
            2500, 0, 0, packet, 90, 1, 0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,worker,ppm,seed,warmup", [
    (512, 21, -79, 733489070, 220), (640, 0, -373, 477741064, 190),
    (1024, 0, 417, 448530993, 64),
])
def test_primary_refill_burst_keeps_the_whole_word(device_clock, packet, worker, ppm, seed, warmup):
    # The worker can spend the first late write in a single turn. Give the
    # next one a chance to arrive while real PCM still covers the deadline.
    args = [worker, ppm, packet, 14, seed, 0, warmup+60, warmup*48000-4800,
            3, 3, "auto", 2500, 0, 0, packet, warmup, 1, 0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    length, breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("option", ["auto", "40"])
def test_supply_counters_distinguish_a_late_writer_from_a_refill(device_clock, option):
    # The same delayed writer can exhaust a short queue or be covered
    # by a larger reserve. Compare the counter with actual device output.
    args = [0, 0, 512, 0, 101297, 0, 20, 0, 0, 3, option, 2500, 0, 0, 512, 2, 1, 18, "supply"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    longest, recovered, refills, breaks, *_ = map(int, raw.split())
    assert longest > 0 and recovered > 0
    assert bool(refills) == bool(breaks) == (option == "40")


@pytest.mark.parametrize("packet,capacity,mode", [
    (512, 1024, ["prefill"]), (512, 8192, ["prefill"]), (640, 8192, ["prefill"]),
    (1024, 3072, ["prefill"]), (1536, 12288, ["prefill"]),
    (1536, 1536, ["switch", 512]), (1024, 3072, ["switch", 512]),
    (512, 1537, ["switch", 1536]),
])
def test_retry_size_tracks_writes_after_startup(device_clock, packet, capacity, mode):
    # The initial fill can span more than 100 ms, or the writer can
    # switch sizes a second later without reopening the stream.
    args = [35, 0, packet, 0, 101297, 0, 60, 30*48000, 0, 3, "auto",
            2500, 0, 0, capacity, 2, 1, 19, *mode]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    length, breaks, step, start, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert start >= 30*48000
    assert abs(length - 12000) <= 24
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,warmup,limit_ms", [(512, 220, 140), (640, 150, 85), (1024, 90, 60)])
def test_recovered_bursts_do_not_wait_out_the_full_restart_timer(
        device_clock, packet, warmup, limit_ms):
    # A 95 ms pause every second, with shorter variable pauses in between.
    # The first source interruption is unavoidable after a long quiet run.
    # Bound the entire gap and guard against repeated fade/restart pulses.
    args = [21, -79, packet, 14, 733489070, 0, warmup + 38, 0, 3, 3, "auto",
            2500, 0, 0, packet, warmup, 1, 0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= fades <= limit_ms * 48


def test_missed_retry_slots_do_not_extend_an_interruption(device_clock):
    # The regular timer is healthy, but every extra handoff is unavailable.
    # Waiting for one here moved a short pause to a longer gap seconds later.
    args = [35, -3, 960, 14, 966299649, 0, 124, 0, 3, 3, "auto",
            2500, 0, 0, 960, 64, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= fades <= 48 * 48


def test_regular_polls_without_extra_writes_do_not_shorten_restart(device_clock):
    # A fast clock can still be unable to get a second packet between
    # deadlines. Restarting on the clock alone caused a second dropout.
    args = [32, 215, 512, 14, 1734261333, 0, 250, 0, 3, 3, "auto",
            2500, 0, 0, 512, 190, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= 175 * 48
    assert 0 <= fades - zeros <= 2 * 240  # One 5 ms ramp on each side.


def test_reserve_follows_overlap_and_service_cadence(device_clock):
    subprocess.run([device_clock, "overlap"], check=True, timeout=5)


def test_active_secondary_does_not_shorten_primary_startup(device_clock):
    raw = subprocess.check_output([device_clock, "reserve", "join"], text=True, timeout=5)
    elapsed, target = map(int, raw.split())
    assert elapsed == target


def test_refill_timeout_survives_a_reserve_increase(device_clock):
    raw = subprocess.check_output([device_clock, "reserve", "empty"], text=True, timeout=5)
    elapsed, target = map(int, raw.split())
    assert 0 < elapsed <= 110 < target


@pytest.mark.parametrize("depth", [2, 4, 16, 32])
@pytest.mark.parametrize("first", [0, 1], ids=["primary-first", "effect-first"])
@pytest.mark.parametrize("continuous", [0, 1], ids=["one-shot", "continuous"])
def test_effect_starts_with_its_primary_packet(device_clock, depth, first, continuous):
    raw = subprocess.check_output(
        [device_clock, "effect", str(depth), str(first), str(continuous)], text=True, timeout=5
    )
    left, right, *reuse = map(int, raw.split())
    assert left >= 0 and right >= 0
    assert abs(left - right) <= 240
    if not continuous:
        # A reused port also fades back in over the first 5 ms.
        assert min(reuse) >= 400 * 240
        assert abs(reuse[0] - reuse[1]) <= 480


def test_pending_effects_survive_wrap_and_follow_port_lifetime(device_clock):
    subprocess.run([device_clock, "tails"], check=True, timeout=5)


@pytest.mark.parametrize("depth", [2, 4, 16, 32])
@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("repeat", [5, 10, 20, 40, 100, 180])
def test_restarted_effect_ignores_the_old_refill_timer(device_clock, depth, first, repeat):
    raw = subprocess.check_output(
        [device_clock, "effect", str(depth), str(first), "0", str(repeat)], text=True, timeout=5
    )
    left, right, again, restarted = map(int, raw.split())
    assert min(left, right) >= 0
    assert min(again, restarted) >= repeat * 240
    assert abs(left - right) <= 240
    assert abs(again - restarted) <= 240
    assert abs((restarted - right) - repeat * 240) <= 240


@pytest.mark.parametrize("worker,ppm,packet,gap,seed,marker", [
    (0, 0, 512, 0, 101297, 96000),
    (35, 0, 512, 65, 101297, 96000),
    (18, 0, 512, 70, 49711, 153600),
    (27, 0, 512, 70, 49711, 153600),
    (33, 0, 1024, 70, 49711, 96000),
    (23, -42, 512, 70, 1045519048, 96000),
    (34, 55, 960, 70, 636582175, 96000),
    (33, 219, 768, 25, 108699885, 96000),
    (30, 242, 1536, 55, 94056975, 96000),
    (33, 222, 1536, 70, 413416815, 422400),
])
@pytest.mark.parametrize("poll_us,option", [(2500, "default"), (5000, "auto"), (5000, "300")])
def test_buffered_voice_timing(device_clock, worker, ppm, packet, gap, seed, marker,
                               poll_us, option):
    buffer_ms = {512: 290, 768: 170, 960: 160, 1024: 160, 1536: 150}[packet]
    if option == "300":
        buffer_ms = 300
    args = [worker, ppm, packet, gap // 5, seed, 0, 60, marker, 0, 3, option, poll_us]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    interval, start, onset, depth, fades, _, _, missed, short, zeros, peak, queued = map(int, raw.split())
    if gap or option == "300":
        assert depth == buffer_ms * 48
    else:
        assert 0 < depth < buffer_ms * 48
    assert 0 < start - marker <= (buffer_ms + 65) * 48
    assert abs(interval - 12000) <= 24
    assert onset == zeros == short == missed == fades == 0
    assert peak <= 2160 and queued <= depth + 1920


def test_last_thirty_frames_arrive_before_device_needs_them(device_clock):
    # At 8.974 s only 210 of 240 source frames were ready. The device
    # still held 1,856 frames. Rendering immediately faded 268 samples
    # without ever reaching digital silence.
    args = [33, 222, 1536, 14, 413416815, 0, 60, 422400, 0, 3, 85, 2500]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    interval, _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == 85 * 48
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,limit_ms", [(512, 245), (640, 170), (768, 160),
                                              (960, 135), (1024, 135), (1536, 135)])
def test_fixed_output_latency_at_the_device(device_clock, packet, limit_ms):
    # Measure the emitted marker, including the mixer, limiter and device.
    # Preserve the previous startup budgets when explicitly selected.
    fixed_ms = 195 if packet < 640 else 120 if packet < 720 else 105 if packet < 960 else 85
    args = [0, 0, packet, 0, 101297, 0, 10, 96000, 0, 3, fixed_ms, 2500]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    interval, start, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert 0 < start - 96000 <= limit_ms * 48
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,limit_ms", [
    (512, 340), (640, 255), (768, 215), (960, 210), (1024, 210), (1280, 210), (1536, 205),
])
@pytest.mark.parametrize("seconds", [2, 360])
@pytest.mark.parametrize("poll_us", [2500, 5000])
def test_auto_latency_at_startup_and_after_clean_playback(device_clock, packet, limit_ms, seconds, poll_us):
    marker = seconds * 48000
    args = [0, 0, packet, 0, 101297, 0, seconds + 4, marker, 0, 3, "auto", poll_us]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    interval, start, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert 0 < start - marker <= (limit_ms if seconds == 2 else 62) * 48
    if seconds == 360:
        if packet < 960:
            assert depth == 720
        else:
            assert depth == (552 if poll_us == 5000 else 624)
            assert start - marker <= (58 if poll_us == 5000 else 60) * 48
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("poll_us", [2500, 5000])
@pytest.mark.parametrize("packet,ppm,seed", [
    (512, -250, 733489070), (640, 250, 733489070), (1024, 700, 733489070),
    (1536, -500, 733489070), (1536, 700, 7), (1024, 500, 7),
])
def test_worker_stalls_after_the_reserve_has_drained(device_clock, packet, ppm, seed, poll_us):
    args = [35, ppm, packet, 0, seed, 0, 418, 0, 0, 3, "auto",
            poll_us, 0, 0, packet, 380, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,ppm", [(512, -250), (640, 250), (1024, 700), (1536, -500)])
def test_clean_stream_tracks_device_drift(device_clock, packet, ppm):
    marker = 480 * 48000
    args = [0, ppm, packet, 0, 7, 0, 484, marker, 0, 3, "auto", 2500]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    interval, start, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    rate = 1 + ppm / 1_000_000
    assert 0 < start / rate - marker <= 75 * 48
    assert abs(interval / rate - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("poll_us", [2500, 5000])
def test_overlapping_streams_survive_late_stalls(device_clock, packet, poll_us):
    # Six clean minutes must not let a subsequent primary stall move the
    # first stream out of sync with the continuously playing second one.
    args = [33, 222, packet, 14, 413416815, 0, 420, 0, 2, 3, "auto", poll_us, 0, 0, packet, 380]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert missed == short == onset == zeros == fades == 0


@pytest.mark.parametrize("packet", [512, 960, 1024, 1280, 1536])
@pytest.mark.parametrize("poll_us", [2500, 5000])
def test_single_source_refill_does_not_replay_the_fade(device_clock, packet, poll_us):
    # Mode 3 injects the same 95 ms pauses without the independent right
    # source. This also exercises the worker's handling of empty padding.
    args = [21, -79, packet, 14, 733489070, 0, 188, 0, 3, 3, "auto", poll_us, 0, 0, packet, 150, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert missed == short == onset == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= fades <= 200 * 48


@pytest.mark.parametrize("packet,poll_us,worker,ppm,seed,warmup", [
    (512, 5000, 33, 222, 413416815, 150),
    (512, 5000, 33, 222, 413416815, 220),
    (512, 5000, 35, 0, 101297, 220),
    (640, 2500, 33, 222, 413416815, 90),
    (640, 2500, 21, -79, 733489070, 90),
    (640, 5000, 33, 222, 413416815, 90),
    (960, 5000, 35, 0, 101297, 30),
    (1024, 5000, 33, 222, 413416815, 30),
    (1024, 5000, 35, 0, 101297, 30),
])
def test_stall_during_buffer_reduction_does_not_pulse(
        device_clock, packet, poll_us, worker, ppm, seed, warmup):
    args = [worker, ppm, packet, 14, seed, 0, warmup + 38, 0, 2, 3,
            "auto", poll_us, 0, 0, packet, warmup, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks == step == zeros == fades == 0


def test_recover_all_frames_after_overlapping_short_writes(device_clock):
    # The primary producer falls over 430 ms behind in two bursts. Check
    # frame accounting at the end as well as the uninterrupted second input.
    args = [21, -79, 512, 14, 733489070, 0, 258, 0, 2, 3, "auto", 5000, 0, 0, 512, 220, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == missed == short == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= fades <= 150 * 48


@pytest.mark.parametrize("worker,ppm,packet,seed,depth_ms", [
    (35, -218, 512, 101297, 290), (35, 0, 512, 101297, 290),
    (35, 190, 512, 101297, 290), (33, 0, 1024, 49711, 160),
    (33, 222, 1536, 413416815, 150),
    (17, 134, 1024, 401392898, 160),
    (29, 203, 640, 538090878, 205),
])
@pytest.mark.parametrize("poll_us", [2500, 5000])
def test_secondary_playback_continues_during_producer_stalls(
        device_clock, worker, ppm, packet, seed, depth_ms, poll_us):
    # The probe rejects any silent right-channel frame after the secondary
    # stream starts. Check for partial fades on the left as well.
    args = [worker, ppm, packet, 13 if packet == 512 else 14, seed, 0, 60,
            0, 1, 3, "default", poll_us]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, _, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == depth_ms * 48
    assert fades == missed == short == zeros == 0


def repeated_pause_cases():
    # Eight previously observed timing combinations plus a sweep of
    # worker delays, clock drift, packet sizes and random stall schedules.
    yield from [
        (33, 222, 1536, 70, 413416815), (33, 0, 1024, 70, 49711),
        (23, -42, 512, 70, 1045519048), (35, 0, 512, 65, 101297),
        (34, 55, 960, 70, 636582175), (33, 219, 768, 25, 108699885),
        (30, 242, 1536, 55, 94056975), (23, 100, 1024, 70, 49711),
    ]
    yield from itertools.product(
        (18, 27, 33, 35), (-100, 100), (512, 1024, 1536), (70,), (49711, 101297, 854193),
    )


@pytest.mark.parametrize("poll_us", [2500, 5000])
@pytest.mark.parametrize("worker,ppm,packet,gap_ms,seed", list(repeated_pause_cases()))
def test_auto_keeps_both_sources_continuous_during_repeated_pauses(
        device_clock, worker, ppm, packet, gap_ms, seed, poll_us):
    # Withhold the left input for 95 ms every second. The right source
    # stays available throughout. The probe checks every right sample.
    args = [worker, ppm, packet, gap_ms // 5, seed, 0, 60, 0, 2, 3, "auto", poll_us]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,poll_us,depth_ms", [
    (512, 2500, 290), (512, 5000, 290), (640, 2500, 210), (768, 2500, 170),
    (1024, 2500, 170), (1024, 5000, 170), (1536, 2500, 170), (1536, 5000, 170),
])
def test_stable_buffer_covers_repeated_primary_pauses(device_clock, packet, poll_us, depth_ms):
    args = [33, 222, packet, 14, 413416815, 0, 60, 0, 2, 3, "stable", poll_us]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == depth_ms * 48
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,option,depth_ms", [
    (512, "stable", 290), (640, "stable", 210), (1024, "stable", 170),
    (512, "auto", 290), (640, "auto", 205), (1024, "auto", 160),
])
def test_clock_change_during_repeated_pauses(device_clock, packet, option, depth_ms):
    # Poll every 2.5 ms for the first two seconds and every 5 ms thereafter.
    args = [21, -79, packet, 14, 733489070, 0, 60, 0, 2, 3, option, 2500, 100]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == depth_ms * 48
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,capacity,poll_us,skip,depth_ms", [
    (512, 1536, 5000, 0, 290), (512, 1536, 2500, 100, 290),
    (512, 1536, 2500, 0, 290), (768, 1536, 2500, 0, 170),
    (1024, 1536, 5000, 0, 160), (1024, 1280, 5000, 0, 160),
])
def test_packet_size_can_be_smaller_than_ring(device_clock, packet, capacity, poll_us, skip, depth_ms):
    # Unread frames are not new writes. A partially filled ring may
    # still block the producer until a whole packet fits.
    args = [23, -42, packet, 14, 1045519048, 0, 60, 96000, 0, 3, "auto",
            poll_us, skip, 0, capacity]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    interval, _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == depth_ms * 48
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("option,expected", [
    ("0", 0), ("40", 40), ("95", 95), ("300", 300), ("-1", 150), ("stable", 170),
    ("301", 150), ("40ms", 150), ("", 150), ("999999999999999999999", 150),
])
def test_buffer_setting(device_clock, option, expected):
    args = [0, 0, 1536, 0, 7, 0, 5, 0, 0, 3, option, 2500]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    assert int(raw.split()[2]) == expected * 48


@pytest.mark.parametrize("option,expected", [
    ("auto", 290), ("default", 290), ("stable", 290), ("0", 0), ("40", 40), ("90", 90), ("125", 125),
])
def test_coarse_mixer_respects_an_explicit_buffer(device_clock, option, expected):
    args = [0, 0, 512, 0, 7, 0, 5, 0, 0, 3, option, 5000]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    assert int(raw.split()[2]) == expected * 48


@pytest.mark.parametrize("worker,ppm,seed,seconds,skip", [
    (18, -100, 99354, 60, 25),
    (19, -100, 998911, 60, 50),
    (34, 90, 664396052, 300, 50),
    (14, -93, 608275658, 300, 50),
    (18, -100, 49711, 60, 75),
    (23, -42, 1045519048, 60, 100),
    (21, -79, 733489070, 60, 100),
    (16, -211, 911429378, 60, 100),
])
def test_small_ring_survives_intermittent_missed_polls(device_clock, worker, ppm, seed, seconds, skip):
    args = [worker, ppm, 512, 14, seed, 0, seconds, 96000, 0, 3, "auto", 2500, skip]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=15)
    interval, start, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == 290 * 48
    assert 0 < start - 96000 <= 340 * 48
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("packet,option,slow,recovered", [
    (512, "auto", 290, 290), (1024, "auto", 160, 160),
    (1536, "auto", 150, 150), (512, "125", 125, 125),
])
def test_live_target_recovers_without_restarting_audio(device_clock, packet, option, slow, recovered):
    # Drop the intermediate poll for two minutes, then return to full cadence.
    args = [27, 0, packet, 8, 49711, 0, 150, 120 * 48000, 0, 3, option, 2500, 100, 120]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=20)
    interval, mid, _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert (mid, depth) == (slow * 48, recovered * 48)
    assert abs(interval - 12000) <= 24
    assert onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("worker,gap,seed,limit_ms", [
    (0, 0, 101297, 253),
    (35, 65, 101297, 290),
    (18, 70, 49711, 300),
])
def test_speech_interval_at_device_output(device_clock, worker, gap, seed, limit_ms):
    # Mark 250 ms at the onset of repeated stalls. Time the actual stereo
    # output, including fades and silence, independently of either cursor.
    args = [worker, 0, 512, gap // 5, seed, 0, 60, 96000]
    result = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    interval, _, first_prime, _, short, _, peak, _ = map(int, result.split())
    assert 246 * 48 <= interval <= limit_ms * 48
    assert first_prime == 3 and short == 0 and peak <= 2160


@pytest.mark.parametrize("worker,ppm,packet,gap_ms,seed,max_silent_frames", [
    (18, -100, 1024, 60, 251, 1007),
    (18, -100, 1024, 70, 49711, 1319),
    (18, 0, 1024, 60, 251, 1095),
    (18, 0, 1024, 70, 49711, 1319),
    (18, 100, 1024, 60, 251, 1099),
    (18, 100, 1024, 70, 49711, 1322),
    (19, -100, 1024, 60, 998911, 461),
    (19, -100, 1536, 60, 998911, 844),
    (19, -100, 1536, 70, 83157, 1982),
    (19, 0, 1024, 60, 998911, 461),
    (19, 0, 1536, 60, 998911, 845),
    (19, 0, 1536, 70, 83157, 1982),
    (19, 100, 1536, 60, 998911, 886),
    (19, 100, 1536, 70, 83157, 1900),
    (25, -100, 1536, 60, 66881, 624),
    (27, -100, 1024, 65, 99354, 1831),
    (27, -100, 1024, 70, 49711, 1290),
    (27, -100, 1536, 60, 251, 828),
    (27, -100, 1536, 60, 49711, 1333),
    (27, -100, 1536, 65, 150879, 2562),
    (27, 0, 1024, 65, 99354, 1681),
    (27, 0, 1536, 60, 251, 843),
    (27, 0, 1536, 60, 49711, 1333),
    (27, 100, 1024, 65, 99354, 1681),
    (27, 100, 1536, 60, 251, 843),
    (27, 100, 1536, 60, 49711, 1334),
    (28, -100, 512, 60, 998911, 260),
    (28, -100, 1024, 60, 60123, 745),
    (28, -100, 1024, 60, 998911, 415),
    (28, -100, 1536, 60, 998911, 775),
    (28, 0, 512, 60, 998911, 260),
    (28, 0, 1024, 70, 83157, 1197),
    (28, 0, 1536, 60, 998911, 778),
    (28, 100, 512, 60, 998911, 260),
    (28, 100, 1536, 60, 998911, 834),
    (33, -100, 512, 60, 251, 1182),
    (33, -100, 1024, 55, 251, 388),
    (33, -100, 1024, 60, 251, 855),
    (33, -100, 1536, 50, 251, 184),
    (33, -100, 1536, 55, 150879, 530),
    (33, -100, 1536, 60, 99354, 1126),
    (33, -100, 1536, 65, 251, 2002),
    (33, 0, 512, 60, 251, 1140),
    (33, 0, 1024, 55, 150879, 615),
    (33, 0, 1024, 65, 49711, 973),
    (33, 0, 1536, 50, 251, 188),
    (33, 0, 1536, 55, 251, 1611),
    (33, 0, 1536, 65, 150879, 2554),
    (33, 100, 512, 60, 251, 1181),
    (33, 100, 1536, 50, 251, 151),
    (33, 100, 1536, 55, 251, 1455),
    (35, -100, 1024, 60, 66881, 409),
    (35, -100, 1024, 60, 998911, 340),
    (35, -100, 1536, 60, 101297, 1589),
    (35, -100, 1536, 60, 998911, 1276),
    (35, 0, 1024, 60, 60123, 811),
    (35, 0, 1536, 60, 998911, 1213),
    (35, 100, 1536, 60, 998911, 1283),
])
def test_partial_block_recovery_after_overlapping_stalls(
    device_clock, worker, ppm, packet, gap_ms, seed, max_silent_frames
):
    # All 58 one-minute schedules where whole-block replacement added
    # silence. Keep the individual limits measured before that change.
    args = [worker, ppm, packet, gap_ms // 5, seed, 0, 60]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    stalls, first, missed, short, zeros, peak, queued = map(int, raw.split())
    assert stalls > 250 and first == 3 and missed <= worker * 48
    assert short == 0 and zeros <= max_silent_frames
    assert peak <= 2160 and queued <= 1920


@pytest.mark.parametrize("worker,ppm,packet,seed", [
    (23, -42, 512, 1045519048),
    (34, 55, 960, 636582175),
])
def test_early_replacement_keeps_the_device_reserve(device_clock, worker, ppm, packet, seed):
    args = [worker, ppm, packet, 14, seed, 0, 60]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, _, _, short, _, peak, queued = map(int, raw.split())
    assert short == 0 and peak <= 2160 and queued <= 4800


@pytest.mark.parametrize("worker,gap,seed,limit", [
    (35, 65, 101297, 7555),
    (27, 70, 49711, 12873),
])
def test_primary_recovery_does_not_pull_another_port_ahead(device_clock, worker, gap, seed, limit):
    # A second, steady port joins before the stalls. The C probe checks
    # its right channel continuously. Bound left-channel silence by the
    # same two schedules before adding the emergency refill.
    args = [worker, 0, 512, gap // 5, seed, 0, 60, 0, 1]
    result = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    _, first, _, short, zeros, peak, _ = map(int, result.split())
    assert first == 3 and short == 0 and zeros <= limit and peak <= 2160


@pytest.mark.parametrize("seed,previous_depth", [(49711, 2709), (854193, 2058)])
@pytest.mark.parametrize("recovery", [3, 7])
def test_repeated_severe_stalls_with_a_slow_device(device_clock, seed, previous_depth, recovery):
    # Keep the same 297 seconds of injections. At the 1.5% maximum
    # correction it takes 6 seconds to clear 90 ms of backlog. Check
    # against the old depth after 3 s and the normal limit after 7 s.
    args = [35, -100, 512, 14, seed, 0, 297 + recovery, 0, 0, recovery]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=30)
    stalls, first, missed, short, zeros, peak, queued = map(int, raw.split())
    assert stalls > 1000 and first == 3
    assert missed <= 35 * 48 and short == 0
    assert zeros <= 600 * 48 and peak <= 2160
    assert queued <= (previous_depth if recovery == 3 else 1920)


@pytest.mark.parametrize("ppm", [-100, 0, 100])
@pytest.mark.parametrize("stall_ms", [0, 15, 25, 30, 35])
def test_worker_recovers_without_accumulating_delay(device_clock, stall_ms, ppm):
    result = subprocess.check_output(
        [device_clock, str(stall_ms), str(ppm)], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls == (99 if stall_ms else 0)
    assert first_prime == 3  # No extra startup buffering.
    assert queued <= 1920  # At most 40 ms retained in the mixer.
    assert peak <= 1920 + 240  # Bounded device queue plus one packet.
    assert late_zeros == 0
    assert late_missed == 0  # Once the worker has recovered, every device read is full.
    assert missed <= stall_ms * 48
    if not stall_ms:
        assert peak <= 960


@pytest.mark.parametrize("packet,ppm", [(512, 25), (1024, 100), (1536, 250), (512, -100)])
def test_device_clock_drift_with_continuous_supply(device_clock, packet, ppm):
    # At +25 ppm the first short read takes nearly four minutes to appear.
    result = subprocess.check_output(
        [device_clock, "0", str(ppm), str(packet), "0", "3917", "0", "300"],
        text=True, timeout=30,
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls == missed == late_missed == late_zeros == 0
    assert first_prime == 3
    assert peak <= (960 if ppm > 0 else 1920 + 240)
    assert queued <= 1920


@pytest.mark.parametrize("worker_ms,ppm,packet,gap_ms,seed,max_silent_frames", [
    (35, -207, 1536, 40, 962219525, 1296),
    (23, 184, 1536, 45, 1002043909, 4818),
    (21, -93, 1024, 45, 252464307, 1908),
    (18, -40, 1024, 45, 1069337037, 2615),
    (32, -229, 1536, 40, 324751120, 2395),
    (27, 186, 1536, 55, 504954408, 4104),
    (13, -175, 1536, 45, 865116802, 3881),
    (25, -241, 512, 45, 337766109, 0),
    (12, -42, 512, 50, 676628247, 254),
    (30, -228, 512, 40, 1070464857, 685),
    (20, -189, 1536, 40, 358016694, 1732),
    (30, 243, 1024, 45, 693419575, 1814),
    (25, 81, 512, 40, 790465534, 842),
    (13, -133, 1024, 50, 319388982, 1443),
    (32, 41, 1536, 60, 619106843, 4398),
])
def test_moderate_stalls_with_clock_drift(
    device_clock, worker_ms, ppm, packet, gap_ms, seed, max_silent_frames
):
    # Five-minute schedules where a recovering mixer used up its headroom
    # before the next burst. Bound silence by the pre-regression measurements
    # from 607fd71 and, for the 60 ms case, 1a3b1f7. The constant
    # input contains no intentional pauses.
    args = [worker_ms, ppm, packet, gap_ms // 5, seed, 0, 300]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=30)
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, raw.split())
    assert stalls > 1000 and first_prime == 3
    assert missed <= worker_ms * 48 and late_missed == 0
    assert late_zeros <= max_silent_frames
    assert peak <= 1920 + 240 and queued <= 1920


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("ppm", [-100, 0, 100])
@pytest.mark.parametrize("gap_ms", [30, 45, 50])
def test_worker_and_mixer_recover_from_independent_stalls(device_clock, packet, ppm, gap_ms):
    result = subprocess.check_output(
        [device_clock, "35", str(ppm), str(packet), str(gap_ms // 5)], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls > 250 and first_prime == 3
    assert missed <= 35 * 48
    assert late_missed == 0
    # Count silence separately. The first long producer gaps can outlast
    # the mixer's reserve even if every subsequent device read is full.
    assert late_zeros <= (0 if gap_ms == 30 else 2 * gap_ms * 48)
    assert peak <= 1920 + 240
    assert queued <= 1920


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("gap_ms", [55, 60, 65])
@pytest.mark.parametrize("seed", [7, 101297])
def test_long_producer_gaps_do_not_permanently_lose_time(device_clock, packet, gap_ms, seed):
    # The probe also checks all 2,880,000 source frames reach the output queue.
    result = subprocess.check_output(
        [device_clock, "35", "0", str(packet), str(gap_ms // 5), str(seed)], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls > 250 and first_prime == 3
    assert missed <= 35 * 48 and late_missed == 0
    # A gap can exceed the reserve. Keep silence bounded over the entire minute.
    assert late_zeros <= {55: 100, 60: 180, 65: 400}[gap_ms] * 48
    assert peak <= 1920 + 240
    assert queued <= 4800


@pytest.mark.parametrize("packet", [512, 1024, 1536])
def test_overlapping_gaps_do_not_discard_the_last_partial_packet(device_clock, packet):
    # This schedule hits repeated producer stalls while the worker is refilling.
    # A two-window cap used to leave 2,576 frames outstanding on the smallest ring.
    result = subprocess.check_output(
        [device_clock, "27", "0", str(packet), "14", "49711"], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls > 250 and first_prime == 3
    assert missed <= 27 * 48 and late_missed == 0
    assert late_zeros <= 500 * 48
    assert peak <= 1920 + 240
    assert queued <= 1920


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("worker_ms", [18, 27, 33])
def test_repeated_long_gaps_recover_without_extra_startup_delay(device_clock, packet, worker_ms):
    # Every 100 ms the producer can stop for up to 70 ms. The 512-frame
    # ring needs more than twice as many writes to restore the same reserve.
    result = subprocess.check_output(
        [device_clock, str(worker_ms), "0", str(packet), "14", "49711"], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls > 250 and first_prime == 3
    assert missed <= worker_ms * 48 and late_missed == 0
    assert late_zeros <= {512: 300, 1024: 50, 1536: 80}[packet] * 48
    assert peak <= 1920 + 240
    assert queued <= 1920


@pytest.mark.parametrize("packet", [512, 1024, 1536])
@pytest.mark.parametrize("log_ms", [25, 60, 100])
def test_busy_logger_does_not_interrupt_ready_audio(device_clock, packet, log_ms):
    # The producer and the output worker have no artificial scheduling stalls.
    result = subprocess.check_output(
        [device_clock, "0", "0", str(packet), "0", "49711", str(log_ms)], text=True, timeout=10
    )
    stalls, first_prime, missed, late_missed, late_zeros, peak, queued = map(int, result.split())
    assert stalls == missed == late_missed == late_zeros == 0
    assert first_prime == 3 and peak <= 960 and queued <= 1920


@pytest.mark.parametrize("value", ["", "0", "false", "yes", "10", "1"])
def test_audio_trace_requires_explicit_opt_in(device_clock, value):
    env = dict(os.environ, SWR_AUDIO_IPC_TRACE=value)
    result = subprocess.run([device_clock], env=env, timeout=5)
    assert result.returncode == int(value == "1")


def test_audio_stats_separate_late_empty_and_blocked_ticks(device_clock):
    subprocess.run([device_clock, "stats"], check=True, timeout=5)


def test_backlog_trim_checks_both_channels_across_wrap(device_clock):
    subprocess.run([device_clock, "trim"], check=True, timeout=5)


@pytest.mark.parametrize("packet", [512, 1024, 1536])
def test_long_quiet_intro_releases_startup_lead(device_clock, packet):
    marker = 7 * 48000
    args = [0, 0, packet, 0, 7, 0, 12, marker, 0, 3, "auto", 2500]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10,
                                  env={**os.environ, "QUIET_INTRO": "1"})
    length, start, _, _, _, skipped, _, _, missed, short, *_ = map(int, raw.split())
    assert skipped > 0 and skipped % 240 == 0
    assert 0 < start - marker < 155 * 48
    assert abs(length - 12000) <= 24
    assert missed == short == 0


@pytest.mark.parametrize("packet", [512, 768, 1024, 1536])
@pytest.mark.parametrize("secondary", [2, 3])
@pytest.mark.parametrize("worker,ppm,seed", [(35, 0, 101297), (27, 250, 733489070), (33, -500, 7)])
def test_sync_with_repeated_stalls_and_mixer_retries(device_clock, packet, secondary, worker, ppm, seed):
    marker = 15 * 48000 if secondary == 3 else 0
    args = [worker, ppm, packet, 14, seed, 0, 24, marker, secondary, 3,
            "sync", 2500, 0, 0, packet, 2, 1, 0, "retries"]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    fields = list(map(int, raw.split()))
    if marker:
        assert abs(fields.pop(0) - 12000) <= 24
    breaks, step, start, onset, depth, fades, _, _, missed, short, zeros, _, _ = fields
    assert breaks == step == onset == fades == missed == short == zeros == 0
    assert depth == 95 * 48
    if marker:
        assert 0 < start / (1 + ppm / 1e6) - marker <= 155 * 48


@pytest.mark.parametrize("mode", ["auto", "sync"])
@pytest.mark.parametrize("packet", [512, 1024, 1536])
def test_pitch_through_mixer_limiter_and_device(device_clock, tmp_path, packet, mode):
    path = tmp_path / "device.pcm"
    args = [35, 0, packet, 14, 101297, 0, 12, 0, 3, 3,
            mode, 2500, 0, 0, packet, 2, 1, 0, "retries"]
    subprocess.run([device_clock, *map(str, args)], check=True, timeout=10,
                   env={**os.environ, "TONE_FILE": str(path)})
    pcm = memoryview(path.read_bytes()).cast("h")
    voice = pcm[::2]
    crossings = [i for i in range(1, len(voice)) if voice[i-1] <= 0 < voice[i]]
    assert 799 <= len(crossings) <= 801
    assert all(239 <= b - a <= 241 for a, b in zip(crossings, crossings[1:]))
    assert 27000 < max(map(abs, pcm[1::2])) <= 29491


@pytest.mark.parametrize("worker,ppm,seed,secondary", [
    (0, -500, 7, 2), (35, 250, 733489070, 2), (35, 250, 733489070, 3),
])
def test_auto_spends_device_lead_before_fading_during_deep_debt(
        device_clock, worker, ppm, seed, secondary):
    # At a 5 ms poll cadence, successive 95 ms pauses with smaller
    # gaps between them can leave the 512-frame writer 310 ms behind.
    args = [worker, ppm, 512, 14, seed, 0, 60, 0, secondary, 3,
            "auto", 5000, 0, 0, 512, 2, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10,
                                  env={**os.environ, "CHECK_AUDIO_DEADLINES": "1"})
    breaks, step, _, onset, depth, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert depth == 290 * 48
    assert breaks == step == onset == fades == missed == short == zeros == 0


@pytest.mark.parametrize("secondary", [2, 3])
@pytest.mark.parametrize("worker,seed,limit", [(20, 103, 5758), (35, 86, 7791)])
def test_auto_deep_stall_preserves_the_next_read_and_limits_refill(
        device_clock, worker, seed, limit, secondary):
    # Spending too much device time lost a read when the worker slept.
    # Counting the restart only from returning PCM prolonged the fade.
    args = [worker, 250, 512, 14, seed, 0, 60, 0, secondary, 3,
            "auto", 5000, 0, 0, 512, 2, 1]
    raw = subprocess.check_output([device_clock, *map(str, args)], text=True, timeout=10)
    breaks, step, _, onset, _, fades, _, _, missed, short, zeros, _, _ = map(int, raw.split())
    assert missed == short == onset == 0
    assert breaks <= 1 and step <= 35
    assert zeros <= fades <= limit


def test_wait_handoff_obeys_debt_deadline_and_stream_ownership(device_clock):
    subprocess.run([device_clock, "writer-handoff"], check=True, timeout=5)


@pytest.mark.parametrize("delay_ns", [130000000, 150000000, 150000001, 190000000, 200000000, 200000001])
def test_writer_credit_handles_a_long_dry_run_and_expires(device_clock, delay_ns):
    subprocess.run([device_clock, "expiry", str(delay_ns)], check=True, timeout=5)


@pytest.mark.parametrize("cost_us", [9750, 10200, 10500, 10600])
@pytest.mark.parametrize("drift", [-500, 0, 250])
def test_event_writer_under_action_load(device_clock, cost_us, drift):
    # Five-second peaks from the minute with 200 queue restarts. The
    # producer cost and the phase of the two stalls are simulated.
    peaks = [
        (4, 24426), (5, 31139), (5, 29822), (5, 26202),
        (4, 37595), (4, 46538), (4, 17281), (4, 33389),
        (4, 25442), (4, 34611), (4, 36951), (4, 35361),
    ]
    marker = 32 * 48000
    args = [0, drift, 512, 1, 7, 0, 64, marker, 0, 2, "auto", 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost_us), TIMING_BINS="1", CHECK_AUDIO_DEADLINES="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=15, env=env,
        input="".join(f"{dry} {late}\n" for dry, late in peaks),
    )
    offered, restarts, empty, retry, length, breaks, step, start, onset, depth, fades, _, _, missed, short, zeros, *_ = map(int, raw.split())
    assert offered and empty and retry
    assert restarts == breaks == step == onset == fades == missed == short == zeros == 0
    assert abs(length - 12000) <= 12
    assert depth == 100 * 48
    assert 0 < start / (1 + drift / 1e6) - marker < 170 * 48


@pytest.mark.parametrize("cost_us", [9750, 10200, 10600])
def test_center_pitch_and_effect_peaks_during_writer_handoffs(device_clock, tmp_path, cost_us):
    path = tmp_path / "surround.pcm"
    args = [0, 0, 512, 1, 7, 0, 12, 0, 0, 3, "auto", 2500, 0, 0, 512, 0, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost_us), TIMING_BINS="1", TONE_FILE=str(path),
               CHECK_AUDIO_DEADLINES="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=15, env=env,
        input="5 29822\n4 46538\n",
    )
    fields = list(map(int, raw.split()))
    assert fields[0] > 0 and fields[1] == fields[-5] == fields[-4] == 0
    pcm = memoryview(path.read_bytes()).cast("h")
    voice = pcm[::2]
    crossing = [i for i in range(1, len(voice)) if voice[i-1] <= 0 < voice[i]]
    assert 799 <= len(crossing) <= 801
    assert all(239 <= b - a <= 241 for a, b in zip(crossing, crossing[1:]))
    assert max(abs(a - b) for a, b in zip(voice, voice[1:])) < 300
    assert 27000 < max(map(abs, pcm)) <= 29491
    attacks = [i for i in range(1, len(voice)) if pcm[2*i+1] < -25000 <= pcm[2*i-1]]
    assert 39 <= len(attacks) <= 41
    assert all(4794 <= b - a <= 4806 for a, b in zip(attacks, attacks[1:]))


def test_auto_reserve_tracks_only_recent_small_event_writers(device_clock):
    subprocess.run([device_clock, "writer-reserve"], check=True, timeout=5)


@pytest.mark.parametrize("dry_ticks,offset_us,late_us", [
    (19, 35000, 34000), (19, 45000, 21000),
    (26, 105000, 35000), (26, 125000, 35000),
])
@pytest.mark.parametrize("cost_us", [9750, 10200, 10600])
def test_late_wake_during_a_long_writer_pause(device_clock, cost_us, dry_ticks, offset_us, late_us):
    # Let Auto settle before a 95 or 130 ms supply pause. The delay starts partway
    # through the pause, when the device has already spent some of its lead.
    args = [0, 0, 512, 1, 7, 0, 360, 180 * 48000, 0, 3, "auto", 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost_us), TIMING_BINS="1",
               WAKE_OFFSET_US=str(offset_us), REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=30, env=env,
        input="0 0\n" * 70 + f"{dry_ticks} {late_us}\n",
    )
    offered, restarts, _, _, repair, length, breaks, step, _, _, _, fades, _, _, missed, short, *_ = map(int, raw.split())
    assert offered
    assert restarts == breaks == repair == missed == short == step == fades == 0
    assert abs(length - 12000) <= 12


@pytest.mark.parametrize("cost_us", [9750, 10200, 10500, 10600])
@pytest.mark.parametrize("mode,dry_ticks,offset_us,late_us", [
    ("auto", 0, 0, 190000), ("stable", 0, 0, 190000),
    ("auto", 38, 135000, 34000), ("auto", 38, 145000, 21000),
    ("stable", 38, 135000, 34000), ("stable", 38, 145000, 21000),
    ("stable", 38, 135000, 190000),
])
def test_worker_and_writer_interruptions(device_clock, cost_us, mode, dry_ticks, offset_us, late_us):
    # The worker can be asleep while the producer still supplies PCM.
    # A missing producer instead spends both the mixer and device reserves.
    args = [0, 0, 512, 1, 7, 0, 360, 180 * 48000, 0, 3, mode, 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost_us), TIMING_BINS="1",
               WAKE_OFFSET_US=str(offset_us), REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=30, env=env,
        input="0 0\n" * 70 + f"{dry_ticks} {late_us}\n",
    )
    offered, restarts, _, _, repair, length, breaks, step, _, _, _, fades, _, _, missed, short, zeros, *_ = map(int, raw.split())
    # With a fast producer and no supply gap, the regular mixer can
    # consume every packet without needing the event callback.
    if dry_ticks:
        assert offered
    assert abs(length - 12000) <= 12
    assert missed == short == 0
    if mode == "auto" and dry_ticks:
        # Auto cannot play 190 ms from a shorter queue. Bound the fade,
        # check the ramp and reject a second dip as the stream recovers.
        assert restarts <= 1 and breaks <= 1 and step <= 40
        assert fades <= 110 * 48 and zeros <= 100 * 48 and repair <= 27 * 48
    else:
        assert restarts == breaks == step == repair == fades == zeros == 0


def test_writer_restart_survives_a_slow_device_clock(device_clock):
    # A worker waking 195 ms into the stall used to restart on a single
    # packet, drain it and fade a second time before the next delivery.
    args = [0, -500, 512, 1, 7, 0, 64, 32 * 48000, 0, 2, "auto", 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US="9750", TIMING_BINS="1", WAKE_OFFSET_US="160000",
               REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=15, env=env,
        input="0 0\n" * 11 + "38 35000\n",
    )
    _, restarts, _, _, repair, length, breaks, step, _, _, _, fades, _, _, missed, short, *_ = map(int, raw.split())
    assert restarts <= 1 and breaks <= 1 and step <= 40 and fades <= 105 * 48
    assert repair == missed == short == 0
    assert abs(length - 12000) <= 12


def test_input_stats_count_new_primary_writes_across_reporting_intervals(device_clock):
    subprocess.run([device_clock, "input-stats"], check=True, timeout=5)

@pytest.mark.parametrize("args", [[], ["four"]])
def test_writer_reuses_one_packet_without_advancing_playback(device_clock, args):
    subprocess.run([device_clock, "stage-packet", *args], check=True, timeout=5)


@pytest.mark.parametrize("offset_us,late_us", [(160000, 43000), (145000, 39000)])
def test_device_reads_during_overlapping_writer_and_worker_stalls(device_clock, offset_us, late_us):
    args = [0, 0, 512, 1, 7, 0, 64, 32 * 48000, 0, 2, "auto", 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US="9750", TIMING_BINS="1", WAKE_OFFSET_US=str(offset_us),
               REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=15, env=env,
        input="0 0\n" * 11 + f"38 {late_us}\n",
    )
    fields = list(map(int, raw.split()))
    assert fields[14] == fields[15] == 0
    assert abs(fields[5] - 12000) <= 12
    assert fields[11] <= 105 * 48


@pytest.mark.parametrize("cost,drift,gap,offset,wake", [
    (10600, 0, 28, 155000, 35000),
    (10200, -500, 29, 145000, 37000),
])
def test_writer_tail_completes_read_during_late_wake(device_clock, cost, drift, gap, offset, wake):
    args = [0, drift, 512, 1, 7, 0, 64, 32 * 48000, 0, 2, "auto", 2500, 0, 0, 512, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost), TIMING_BINS="1", WAKE_OFFSET_US=str(offset),
               REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output(
        [device_clock, *map(str, args)], text=True, timeout=15, env=env,
        input="0 0\n" * 11 + f"{gap} {wake}\n",
    )
    fields = list(map(int, raw.split()))
    assert fields[6] == fields[11] == fields[14] == fields[15] == 0
    assert abs(fields[5] - 12000) <= 12


@pytest.fixture(scope="module")
def quarter_second_clock(device_clock):
    return build_quarter_clock(device_clock, multi=False)


@pytest.fixture(scope="module")
def ring_clock(device_clock):
    return build_quarter_clock(device_clock, multi=True)


def build_quarter_clock(device_clock, multi):
    """Keep the original serialized writer and test a space-driven writer separately."""
    work = device_clock.parent
    binary = work / ("quarter_ring" if multi else "quarter")
    source = binary.with_suffix(".c")
    code = (work / "clock.c").read_text()
    for cursor in ("next_peak", "next_row"):
        original = f"{cursor}*5000000000ull"
        assert code.count(original) == 1
        code = code.replace(original, f"{cursor}*250000000ull")
    if multi:
        original = "sent!=stream.consumed) return;"
        assert code.count(original) == 1
        code = code.replace(original, "sent-stream.consumed+packet>=stream.cap) return;")
    # Check every physical read, including priming and all secondary sources.
    source.write_text(code.replace("    unsigned before=ring_avail();", """
    if(!audio_native_rate() || !output_queue.native_rate) exit(150);
    if(!ppm && output_queue.rate!=1.) exit(151);
    if(ppm && (output_queue.rate<.999 || output_queue.rate>1.001)) exit(152);
    for(OrbitalsAudioSource *s=audio_sources;s;s=s->next)
        if(!ppm && s->queue.rate!=1.) exit(153);
    unsigned before=ring_avail();"""))
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([shutil.which("cc"), "-std=gnu11", "-O2", "-fshort-wchar", "-pthread",
                    "-ffunction-sections", "-fdata-sections", strip, "-I", work / "staged",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", "-I",
                    DEFAULT_UPSTREAM / "runtime", source, "-lm", "-o", binary], check=True)
    return binary


def native_marker(clock, mode, cost, floor, ppm, wake, offset, packet, ring=None):
    marker = 32 * 48000
    args = [0, ppm, packet, 1, 7, 0, 64, marker, 0, 4, mode, 2500, 0, 0, ring or packet, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost), TIMING_BINS="1", WAKE_OFFSET_US=str(offset),
               REPORT_AUDIO_REPAIR="1")
    raw = subprocess.check_output([clock, *map(str, args)], text=True, timeout=30, env=env,
                                  input="0 0\n"*80 + f"{floor//5} {wake}\n"*20)
    (_, rebuffers, _, _, repair, length, dips, _, start, onset, _, faded,
     _, _, missed, short, zeros, _, _) = map(int, raw.split())
    # A clock running 500 ppm slow emits six fewer samples in 250 ms.
    # Test elapsed voice time to within one physical sample.
    assert abs(length - 12000 * (1 + ppm/1e6)) <= 1.00001
    if not ppm:
        assert length == 12000
    assert rebuffers == repair == dips == onset == faded == missed == short == zeros == 0
    return (start / (1 + ppm/1e6) - marker) / 48


@pytest.mark.parametrize("packet", [512, 640, 768, 960, 1024, 1280, 1536])
@pytest.mark.parametrize("cost,floor", [(9000, 25), (10600, 0)])
@pytest.mark.parametrize("wake", [0, 30000])
def test_direct_marker_at_device(quarter_second_clock, packet, cost, floor, wake):
    delay = native_marker(quarter_second_clock, "direct", cost, floor, 0, wake, 0, packet)
    assert 0 < delay <= 46


@pytest.mark.parametrize("cost,floor", [(10500, 25), (10600, 20), (10600, 25)])
@pytest.mark.parametrize("ppm", [-500, 0, 250])
@pytest.mark.parametrize("wake", [0, 23000, 30000])
@pytest.mark.parametrize("offset", [0, 10000])
def test_continuous_repeated_supply_gaps(quarter_second_clock, cost, floor, ppm, wake, offset):
    delay = native_marker(quarter_second_clock, "continuous", cost, floor, ppm, wake, offset, 512)
    assert 0 < delay <= 300


def test_long_backlog_recovery_keeps_quiet_onset(device_clock):
    subprocess.run([device_clock, "deep_trim"], check=True, timeout=5)


@pytest.mark.parametrize("ring", [512, 2048])
def test_direct_partial_read_after_worker_delay(ring_clock, ring):
    """The next packet completes a partial device read before its deadline."""
    delay = native_marker(ring_clock, "direct", 10060, 25, 250, 23000, 0, 512, ring)
    assert 0 < delay <= 46


@pytest.mark.parametrize("ring", [512, 2048])
@pytest.mark.parametrize("floor", [20, 25])
@pytest.mark.parametrize("ppm", [-500, 0, 250])
@pytest.mark.parametrize("wake", [0, 23000, 30000])
@pytest.mark.parametrize("offset", [0, 10000])
def test_direct_timely_source(ring_clock, ring, floor, ppm, wake, offset):
    """Producer sensitivity control for the repeated supply gaps matrix."""
    delay = native_marker(ring_clock, "direct", 10050, floor, ppm, wake, offset, 512, ring)
    assert 0 < delay <= 46


@pytest.mark.parametrize("floor", [20, 25])
@pytest.mark.parametrize("ppm", [-500, 0, 250])
@pytest.mark.parametrize("wake", [0, 23000, 30000])
@pytest.mark.parametrize("offset", [0, 10000])
def test_direct_serial_writer_on_large_ring(quarter_second_clock, floor, ppm, wake, offset):
    """The game can wait for an empty ring even when four packets would fit."""
    delay = native_marker(quarter_second_clock, "direct", 10050, floor, ppm, wake, offset, 512, 2048)
    assert 0 < delay <= 46
