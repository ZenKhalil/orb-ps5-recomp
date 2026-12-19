"""Feed simultaneous device ports into the staged PS5 playback worker."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("staged playback requires a POSIX C compiler")
    work = tmp_path_factory.mktemp("outputs")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    service = (staged / "svc_core.c").read_text()
    start = service.index("#define AOUT_MAX")
    end = service.index("static void aout_tick(void){", start)
    (work / "ports.inc").write_text(service[start:end])
    start = service.index("typedef struct SmxStream {")
    end = service.index("static u32 smx_event_out", start)
    (work / "streams.inc").write_text(service[start:end])
    assert "s->separate=g_smx!=NULL" in service
    assert "orbitals_audio_detach(a)" in service
    assert "orbitals_audio_submit_source(o,pcm" in (staged / "main.c").read_text()
    source = work / "outputs.c"
    source.write_text(r"""
#include <assert.h>
#include "audio.c"
#include "ports.inc"
#include "orbitals_hud_ps5.h"
#include "orbitals_smx_downmix.h"
#include "streams.inc"
volatile int g_quit;
u8 memory[65536], *g_mem=memory;
static u64 now;
u64 guest_ns(void) { return now; }
void orbitals_hud_note_audio_underruns(uint64_t n) {}
static KEvent first, second;
static unsigned expected, other_frames, first_wakes, second_wakes;
void kevent_signal(KEvent *e) {
    if(!expected) return;
    /* The worker can run while this first wake waits for the kernel lock. */
    for(SmxStream *s=g_smx;s;s=s->next){
        unsigned frames=s->data_ev==&first ? expected : other_frames;
        assert(source_queue(s->separate ? s : NULL)->accepted==frames);
    }
    if(e==&first) first_wakes++;
    else { assert(e==&second); second_wakes++; }
}
void kobj_unref(KObj *o) {}
void mem_query(u64 a,MemBlock* block) {
    *block=(MemBlock){.addr=0,.size=sizeof memory,.perm=PERM_R};
}
static u64 mixer_lock_delay;
void pm_lock(PMutex *m) {
    assert(!pthread_mutex_lock(&m->l));
    if(m==&g_smx_lk && mixer_lock_delay){
        now+=mixer_lock_delay;
        mixer_lock_delay=0;
    }
}
void pm_unlock(PMutex *m) { assert(!pthread_mutex_unlock(&m->l)); }
void logf_(int level,const char *fmt,...) {}
void plat_sleep_ns(i64 ns) { exit(90); } /* No polling for room on the mixer thread. */
void orbitals_audio_ps5_close(void) {}
int orbitals_audio_ps5_open(void) { return 1; }
int orbitals_audio_ps5_pad(uint32_t frames) { abort(); }
int orbitals_audio_ps5_defer(uint32_t minimum) { return 0; }
int orbitals_audio_ps5_write_s16(const int16_t *samples,uint32_t frames) { return 0; }
int orbitals_audio_ps5_write_bridge(const int16_t *p,uint32_t n) { abort(); }
uint32_t orbitals_audio_ps5_queued_bytes(void) { return 0; }
uint64_t orbitals_audio_ps5_requested_frames(void){ return 0; }
uint32_t orbitals_audio_ps5_pcm_frames(void) { return 0; }
u64 plat_ns(void) { return 0; }

static void port_frames(AudOut *p, unsigned address, u64 end, unsigned frames) {
    p->started=1; p->channels=2; p->volume=1;
    p->nq=1; p->nrel=0; p->deadline=end;
    p->frames[0]=frames; p->address[0]=address;
    assert(aout_advance(p,end) && p->nrel==1);
}

static void port(AudOut *p, unsigned address, u64 end) {
    port_frames(p,address,end,240);
}

static void fill_stream(SmxStream *s, unsigned frames, float l, float r) {
    unsigned w=gr32(s->buf+4100);
    while(frames--){
        float pair[]={l,r};
        memcpy(GP(s->data+w*8),pair,sizeof pair);
        w=(w+1)%s->cap;
        assert(w!=gr32(s->buf+68));
    }
    gw32(s->buf+4100,w);
}

static int late_wake(int reverse, int retry, unsigned frames){
    pthread_mutex_init(&g_smx_lk.l,NULL);
    SmxStream a={.opened=1,.buf=8192,.data=12544,.cap=241,.format=5,.rate=48000,
                 .bps=4,.channels=2,.stride=8,.gain=1,.data_ev=&first,
                 .late_frames=720,.refill_until=100000000};
    SmxStream b=a;
    b.buf=32768; b.data=37120; b.data_ev=&second; b.separate=1;
    if(retry) a.cap=b.cap=240;
    if(reverse){ g_smx=&a; a.next=&b; } else { g_smx=&b; b.next=&a; }
    now=2500000; g_smx_deadline=5000000;
    fill_stream(&a,frames,.25f,0);
    fill_stream(&b,frames,0,.25f);
    expected=other_frames=frames;
    if(retry) smx_retry_small(); else smx_tick();
    assert(first_wakes==1 && second_wakes==1);
    /* Only the primary has more data on the following poll. */
    fill_stream(&a,frames,.25f,0);
    expected+=frames;
    if(retry) smx_retry_small(); else smx_tick();
    if(retry) smx_retry_small(); else smx_tick();
    assert(first_wakes==2 && second_wakes==1);
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

static int clock_delay(unsigned late_ms, int established) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=5761,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    now=5000000;
    if(established) fill_stream(&s,240,.125f,0);
    smx_tick();
    if(established==2) for(int i=0;i<25;i++){ now+=5000000; smx_tick(); }
    unsigned due=(1+late_ms/5)*240;
    fill_stream(&s,due,.25f,0);
    now+=5000000ull+late_ms*1000000ull;
    unsigned initial=established ? 240 : 0, received=0;
    for(unsigned poll=0;poll<4;poll++){
        smx_tick();
        if(!poll && s.consumed>initial+8*240) return 19;
        while(output_queue.count){
            if(output_queue.pcm[output_queue.head*2]!=(received<initial ? .125f : .25f)) return 20;
            swr_aq_pop(&output_queue);
            received++;
        }
    }
    unsigned expected=initial+(established==1 && late_ms<=100 ? due : 240);
    if(s.consumed!=expected || received!=expected) return 21;
    swr_aq_free(&output_queue);
    return 0;
}

static int full_ring(unsigned packet, unsigned room, int secondary) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=packet+1,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1,.separate=secondary};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    SwrAudioQueue *q=source_queue(secondary ? &s : NULL);
    fill_stream(&s,240,.125f,0);
    now=5000000;
    smx_tick();
    for(int i=0;i<8;i++){ now+=5000000; smx_tick(); }
    q->count=4800-room;
    fill_stream(&s,packet,.25f,0);
    now+=5000000;
    smx_tick();
    unsigned expected=packet<room ? packet : room;
    if(expected>1536) expected=1536;
    if(s.consumed!=240+expected || q->count!=4800-room+expected) return 22;
    if(s.late_frames!=9*240-expected) return 23;
    for(unsigned i=4800-room;i<q->count;i++)
        if(q->pcm[2*i]!=.25f || q->pcm[2*i+1]!=0) return 24;
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

static float sample_at(unsigned i) { return ((int)(i%101)-50)/64.f; }

static int resampled_packets(unsigned rate, unsigned packet, int secondary) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=packet+1,.format=5,
                 .rate=rate,.bps=4,.channels=2,.stride=8,.gain=1,.separate=secondary};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    SwrAudioQueue *q=source_queue(secondary ? &s : NULL);
    unsigned sent=0, received=0, start=packet-2;
    gw32(s.buf+68,start);
    gw32(s.buf+4100,start);
    for(unsigned tick=1;tick<=410;tick++){
        /* The writer waits until the entire next packet fits. Overwrite
           old cells immediately to catch an unretained interpolation tail. */
        unsigned w=gr32(s.buf+4100);
        if(w==gr32(s.buf+68) && tick%41!=0){
            for(unsigned i=0;i<packet;i++){
                float v=sample_at(sent++), pair[]={v,-v};
                memcpy(GP(s.data+w*8),pair,sizeof pair);
                w=(w+1)%s.cap;
            }
            gw32(s.buf+4100,w);
        }
        now=tick*5000000ull;
        s.gain=tick%3 ? 1.f : .5f;
        smx_tick();
        while(q->count){
            u64 position=(u64)received*rate;
            unsigned i=position/48000;
            double frac=(position%48000)/48000.;
            if(i+(frac!=0)>=sent) return 25;
            double expected=(sample_at(i)+(sample_at(i+1)-sample_at(i))*frac)*s.gain;
            if(fabs(q->pcm[2*q->head]-expected)>2e-6 ||
               fabs(q->pcm[2*q->head+1]+expected)>2e-6) return 26;
            swr_aq_pop(q);
            received++;
        }
        if(s.consumed>sent || gr32(s.buf+68)!=(start+s.consumed)%s.cap) return 27;
        if(s.rate_phase!=(u64)received*rate%48000) return 28;
        if(received+s.late_frames!=tick*240 || s.late_frames>480) return 29;
        if(tick>=400 && !s.late_frames) break;
    }
    if(received<96000 || s.late_frames) return 30;
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

static int backpressure(int primary, unsigned room) {
    AudOut p={.started=1,.channels=2,.volume=1,.nq=1,.deadline=5000000,
              .address={64},.tag={123},.frames={240}};
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=1537,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    fill_stream(&s,240,.25f,0);
    for(unsigned i=0;i<240;i++) gw32(64+i*4,8192u);
    SwrAudioQueue *q=source_queue(primary ? NULL : &p);
    if(primary==2) q->capacity=1440;
    unsigned initial=(primary==1 ? 4800 : q->capacity)-room;
    q->count=initial;
    now=5000000;
    if(primary) {
        smx_tick();
        if(s.consumed || gr32(s.buf+68)) return 11;
    } else {
        if(aout_advance(&p,now) || p.nrel || p.played || p.cursor || !p.nq) return 12;
        /* A blocked port must not prevent another stream from advancing. */
        smx_tick();
        if(s.consumed!=240) return 13;
    }
    if(q->count!=initial) return 14;
    for(unsigned i=0;i<720;i++) swr_aq_pop(q);
    now+=5000000;
    if(primary) {
        smx_tick();
        if(s.consumed!=240 || gr32(s.buf+68)!=240) return 15;
    } else {
        if(!aout_advance(&p,now) || p.nrel!=1 || p.rel[0]!=123 || p.played!=240 || p.nq) return 16;
    }
    if(q->count!=initial-720+240) return 17;
    for(unsigned i=0;i<240;i++){
        unsigned at=(initial+i)%q->capacity;
        if(q->pcm[2*at]!=.25f || q->pcm[2*at+1]!=0) return 18;
    }
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

static int delayed_mixer_lock(unsigned delay) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=481,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    fill_stream(&s,480,.25f,0);
    now=5000000;
    smx_tick();
    now+=2500000;
    mixer_lock_delay=delay;
    smx_tick();
    if(mixer_lock_delay || s.consumed!=(delay>=2500000 ? 480 : 240)) return 35;
    swr_aq_free(&output_queue);
    return 0;
}

static int held_tick(unsigned ticks, int secondary) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=641,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1,.separate=secondary};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    output_queue.buffer_frames=4800;
    SmxStream *owner=secondary ? &s : NULL;
    SwrAudioQueue *q=source_queue(owner);
    /* Finish an 80-frame startup fragment and read 400 of the next
       640 frames. The queued output cannot accept another whole tick. */
    fill_stream(&s,80,.125f,0);
    now=5000000;
    smx_tick();
    fill_stream(&s,640,.25f,0);
    now+=5000000;
    smx_tick();
    if(s.consumed!=480 || s.late_frames) return 36;
    unsigned count=q->count;
    q->count+=orbitals_audio_room(owner,4800)-177;
    now+=5000000;
    smx_tick();
    if(s.consumed!=480 || s.late_frames!=240) return 37;
    q->count=count;
    now+=5000000;
    smx_tick();
    if(s.consumed!=720 || s.late_frames!=240) return 38;
    /* Count the 100 ms window from that last successful read. */
    for(unsigned i=1;i<ticks;i++){ now+=5000000; smx_tick(); }
    fill_stream(&s,640,.25f,0);
    now+=5000000;
    smx_tick();
    if(s.consumed!=720+(ticks<=20 ? 640 : 240)) return 39;
    if(q->accepted!=s.consumed || q->skipped) return 40;
    while(audio_sources) free_source(&audio_sources);
    swr_aq_free(&output_queue);
    return 0;
}

static int refill_window(unsigned offset) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=513,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    now=5000000;
    if(!offset){
        /* A partial late drain must report the remaining primary debt. */
        fill_stream(&s,512,.25f,0);
        smx_tick();
        for(int i=0;i<7;i++){ now+=5000000; smx_tick(); }
        unsigned debt=s.late_frames;
        if(debt!=8*240-512 || audio_primary_backlog!=debt) return 31;
        fill_stream(&s,512,.25f,0);
        now+=1000000;
        smx_tick();
        if(s.late_frames!=debt-512 || audio_primary_backlog!=s.late_frames) return 32;
    }else{
        fill_stream(&s,240,.25f,0);
        smx_tick();
        /* The last write was 1.5 ms late. Its 100 ms window ends
           between the 110 ms and 115 ms regular deadlines. */
        now=11500000;
        fill_stream(&s,240,.25f,0);
        smx_tick();
        for(int i=0;i<20;i++){ now=(15+i*5)*1000000ull; smx_tick(); }
        if(s.refill_until!=111500000) return 33;
        now+=offset;
        unsigned before=s.consumed;
        fill_stream(&s,480,.25f,0);
        smx_tick();
        if(s.consumed-before!=(offset<=1500000 ? 480 : 0)) return 34;
    }
    swr_aq_free(&output_queue);
    return 0;
}

static int restart(unsigned empty, unsigned room) {
    SmxStream s={.opened=1,.buf=8192,.data=12544,.cap=1537,.format=5,
                 .rate=48000,.bps=4,.channels=2,.stride=8,.gain=1};
    pthread_mutex_init(&g_smx_lk.l,NULL);
    g_smx=&s;
    fill_stream(&s,240,.25f,0);
    now=5000000;
    smx_tick();
    for(unsigned i=0;i<empty;i++){ now+=5000000; smx_tick(); }
    output_queue.count=4800-room;
    fill_stream(&s,960,.25f,0);
    now+=5000000;
    smx_tick();
    unsigned expected=empty>=20 ? 240 : room<720 ? room : 720;
    if(s.consumed!=240+expected || output_queue.count!=4800-room+expected) return 20;
    if(output_queue.count>4800 || output_queue.skipped) return 21;
    swr_aq_free(&output_queue);
    return 0;
}

static int parallel_streams(int delayed, unsigned partial) {
    pthread_mutex_init(&g_smx_lk.l,NULL);
    SmxStream a={.opened=1,.buf=8192,.data=12544,.cap=1537,.format=5,.rate=48000,
                 .bps=4,.channels=2,.stride=8,.gain=1};
    SmxStream *b=calloc(1,sizeof *b);
    *b=a; b->buf=32768; b->data=37120; b->separate=1; b->next=&a;
    g_smx=b;
    float out[480];
    for(unsigned tick=1;tick<=600;tick++){
        unsigned frames=tick%30==10 ? partial : tick%30==11 ? 480-partial : 240;
        /* Two missed ticks require the full three-packet refill. */
        if(partial==240) frames=tick%30==10 || tick%30==11 ? 0 : tick%30==12 ? 720 : 240;
        fill_stream(&a,delayed ? 240 : frames,.125f,0.f);
        fill_stream(b,delayed ? frames : 240,0.f,.375f);
        now=tick*5000000ull;
        smx_tick();
        render_sources(out,0);
        if(tick>5) for(unsigned i=0;i<240;i++)
            if(out[2*i]!=.125f || out[2*i+1]!=.375f) return 1;
    }
    if(a.consumed!=144000 || b->consumed!=144000) return 2;
    /* With no room for a worst-case refill, leave the guest samples intact. */
    SwrAudioQueue *q=&audio_sources->queue;
    unsigned capacity=q->capacity;
    q->capacity=q->count+239;
    fill_stream(b,240,0.f,.375f);
    now+=5000000ull;
    smx_tick();
    if(b->consumed!=144000) return 3;
    q->capacity=capacity;
    now+=5000000ull;
    smx_tick();
    if(b->consumed!=144240) return 4;
    SvcObj obj={.data=b};
    smx_stream_destroy(&obj);
    if(obj.data || g_smx!=&a) return 5;
    for(unsigned i=0;i<60;i++) render_sources(out,0);
    if(audio_sources) return 6;
    swr_aq_free(&output_queue);
    return 0;
}

int main(int argc,char **argv) {
    int low=atoi(argv[1]), reverse=atoi(argv[2]), warmup=atoi(argv[3]);
    pthread_mutex_init(&queue_lock.l,NULL);
    pthread_mutex_init(&host_lock.l,NULL);
    worker_running=1;
    assert(swr_aq_init(&output_queue,48000));
    swr_audio_set_low_latency(low);
    if(warmup==13) return held_tick(atoi(argv[4]),reverse);
    if(warmup==12) return delayed_mixer_lock(atoi(argv[4]));
    if(warmup==11) return refill_window(atoi(argv[4]));
    if(warmup==10) return late_wake(reverse,atoi(argv[4]),atoi(argv[5]));
    if(warmup==3) return parallel_streams(reverse,atoi(argv[4]));
    if(warmup==4) return backpressure(reverse,atoi(argv[4]));
    if(warmup==5) return restart(reverse,atoi(argv[4]));
    if(warmup==6) return clock_delay(atoi(argv[4]),reverse);
    if(warmup==7) return full_ring(atoi(argv[4]),atoi(argv[5]),reverse);
    if(warmup==8) return resampled_packets(atoi(argv[4]),atoi(argv[5]),reverse);
    AudOut left={0}, right={0};
    float smx[480], out[480];
    for(unsigned i=0;i<240;i++){
        gw32(64+i*4,8192u);
        gw32(2048+i*4,4096u<<16);
        smx[2*i]=smx[2*i+1]=.0625f;
    }
    if(warmup==9){
        for(unsigned i=0;i<100;i++) render_sources(out,0);
        for(unsigned i=1;i<=16;i++){
            if(reverse) port(&right,2048,i*5000000ull);
            port(&left,64,i*5000000ull);
            if(!reverse) port(&right,2048,i*5000000ull);
            swr_audio_submit_at(smx,240,i*5000000ull);
        }
        render_sources(out,0);
        assert(out[0]==.3125f && out[1]==.1875f);
        orbitals_audio_flush_source(&left);
        orbitals_audio_flush_source(&left);
        for(unsigned i=0;i<8;i++){
            render_sources(out,0);
            for(unsigned j=0;j<240;j++) assert(out[2*j]==.0625f && out[2*j+1]==.1875f);
        }
        /* The next packet at the same address must start from fresh state. */
        port(&left,64,100000000ull);
        assert(source_queue(&left)->count==240);
        orbitals_audio_flush_source(&left);
        orbitals_audio_flush_source(&right);
        assert(!audio_sources);
        swr_aq_free(&output_queue);
        return 0;
    }
    if(argc==5){
        unsigned partial=atoi(argv[4]), gaps=0;
        /* A single short buffer while the device still has enough queued audio. */
        for(unsigned tick=1;tick<=60;tick++){
            port_frames(&left,64,tick*5000000ull,tick==30 ? partial : 240);
            render_sources(out,0);
            if(tick>=30) for(unsigned i=0;i<240;i++)
                if(out[2*i]!=.25f || out[2*i+1]!=0.f) gaps++;
        }
        printf("%llu %llu %u\n",(unsigned long long)left.played,
               (unsigned long long)audio_sources->queue.accepted,gaps);
        orbitals_audio_detach(&left);
        for(unsigned i=0;i<60;i++) render_sources(out,0);
        swr_aq_free(&output_queue);
        return 0;
    }
    if(warmup){
        for(unsigned i=0;i<100;i++) {
            if(warmup==2) swr_audio_submit_at(smx,240,(i+1)*5000000ull);
            render_sources(out,0);
        }
        swr_audio_submit_at(smx,240,505000000ull);
        port(&right,2048,505000000ull);
        if(reverse) orbitals_audio_detach(&right);
        render_sources(out,0);
        for(unsigned i=0;i<240;i++){
            assert(out[2*i]==.0625f && out[2*i+1]==.1875f);
        }
        if(!reverse) orbitals_audio_detach(&right);
        for(unsigned i=0;i<5;i++) render_sources(out,0);
        assert(!audio_sources);
        swr_aq_free(&output_queue);
        return 0;
    }
    unsigned audible=0,depth=0;
    for(unsigned tick=1;tick<=2000;tick++){
        u64 end=tick*5000000ull;
        if(reverse) port(&right,2048,end);
        port(&left,64,end);
        if(!reverse) port(&right,2048,end);
        swr_audio_submit_at(smx,240,end);
        pm_lock(&queue_lock);
        depth=render_sources(out,0);
        pm_unlock(&queue_lock);
        assert(depth<=output_queue.reserve);
        for(unsigned i=0;i<240;i++){
            if(!out[2*i] && !out[2*i+1]) { assert(!audible); continue; }
            assert(out[2*i]==.3125f && out[2*i+1]==.1875f);
            audible++;
        }
    }
    assert(audible>=480000-2400 && depth<=output_queue.reserve);
    assert(left.played==480000 && right.played==480000);
    /* Reuse a port address while the retired port still has a tail. */
    orbitals_audio_detach(&left);
    orbitals_audio_detach(&right);
    port(&left,64,10005000000ull);
    assert(audio_sources->queue.count==240);
    orbitals_audio_detach(&left);
    for(unsigned i=0;i<60;i++) render_sources(out,0);
    assert(!audio_sources);
    swr_aq_free(&output_queue);
}
""")
    binary = work / "outputs"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-pthread", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", source, "-lm", "-o", binary],
                   check=True)
    return binary


@pytest.mark.parametrize("reverse", [0, 1])
@pytest.mark.parametrize("retry,frames", [(0, 120), (0, 240), (1, 120), (1, 239)])
def test_late_mixer_submits_both_inputs_before_waking_guests(outputs, reverse, retry, frames):
    subprocess.run([outputs, "1", str(reverse), "10", str(retry), str(frames)], check=True, timeout=5)


@pytest.mark.parametrize("low_latency", [0, 1])
@pytest.mark.parametrize("reverse", [0, 1])
def test_parallel_ports_advance_once_per_tick(outputs, low_latency, reverse):
    subprocess.run([outputs, str(low_latency), str(reverse), "0"], check=True, timeout=10)


@pytest.mark.parametrize("low_latency", [0, 1])
@pytest.mark.parametrize("reverse", [0, 1])
def test_flush_removes_only_the_cancelled_ports_unmixed_audio(outputs, low_latency, reverse):
    subprocess.run([outputs, str(low_latency), str(reverse), "9"], check=True, timeout=5)


@pytest.mark.parametrize("low_latency", [0, 1])
@pytest.mark.parametrize("partial", [1, 120, 239])
def test_partial_port_buffer_does_not_insert_silence(outputs, low_latency, partial):
    result = subprocess.check_output(
        [outputs, str(low_latency), "0", "0", str(partial)], text=True, timeout=10
    )
    played, queued, gaps = map(int, result.split())
    assert played == 59 * 240 + partial
    assert queued == played
    assert gaps == 0


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("ticks", [18, 19, 20, 21])
def test_refill_window_includes_the_final_tick_after_backpressure(outputs, secondary, ticks):
    subprocess.run([outputs, "1", str(secondary), "13", str(ticks)], check=True, timeout=5)


@pytest.mark.parametrize("delay", [2499999, 2500000, 2500001, 7500000])
def test_mixer_samples_clock_after_taking_stream_lock(outputs, delay):
    subprocess.run([outputs, "1", "0", "12", str(delay)], check=True, timeout=5)


@pytest.mark.parametrize("offset", [
    pytest.param(0, id="partial-drain"), pytest.param(1499999, id="before-expiry"),
    pytest.param(1500000, id="at-expiry"), pytest.param(1500001, id="after-expiry"),
])
def test_buffered_refill_window(outputs, offset):
    subprocess.run([outputs, "1", "0", "11", str(offset)], check=True, timeout=5)


@pytest.mark.parametrize("empty", [11, 13, 19, 20, 100])
@pytest.mark.parametrize("room", [240, 241, 719, 720, 1440])
def test_mixer_bounds_refills_and_expires_stale_gaps(outputs, empty, room):
    subprocess.run([outputs, "1", str(empty), "5", str(room)], check=True, timeout=5)


@pytest.mark.parametrize("primary", [0, 1, 2], ids=["direct-port", "mixer-limit", "physical-limit"])
@pytest.mark.parametrize("room", [0, 1, 239])
def test_full_queue_leaves_guest_data_for_the_next_tick(outputs, primary, room):
    subprocess.run([outputs, "1", str(primary), "4", str(room)], check=True, timeout=5)


@pytest.mark.parametrize("delayed", [0, 1], ids=["primary", "secondary"])
@pytest.mark.parametrize("partial", [0, 1, 120, 239, pytest.param(240, id="two-missed-ticks")])
def test_late_stream_recovers_without_cutting_into_the_mix(outputs, delayed, partial):
    subprocess.run([outputs, "1", str(delayed), "3", str(partial)], check=True, timeout=10)


@pytest.mark.parametrize("low_latency", [0, 1])
@pytest.mark.parametrize("close_immediately", [0, 1])
@pytest.mark.parametrize("warmup", [1, 2], ids=["idle", "playing"])
def test_short_port_starts_with_mixer(outputs, low_latency, close_immediately, warmup):
    subprocess.run([outputs, str(low_latency), str(close_immediately), str(warmup)], check=True, timeout=10)


@pytest.mark.parametrize("late_ms", [51, 55, 60, 65, 99, 100, 101])
@pytest.mark.parametrize("established", [0, 1, 2], ids=["idle", "playing", "paused"])
def test_mixer_clock_preserves_bounded_backlog(outputs, late_ms, established):
    subprocess.run([outputs, "1", str(established), "6", str(late_ms)], check=True, timeout=5)


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("packet", [512, 1024, 1536, 2048])
@pytest.mark.parametrize("room", [720, 961, 2400])
def test_full_ring_refill_respects_space_and_buffer_size(outputs, secondary, packet, room):
    subprocess.run([outputs, "1", str(secondary), "7", str(packet), str(room)], check=True, timeout=5)


@pytest.mark.parametrize("secondary", [0, 1])
@pytest.mark.parametrize("rate,packet", [
    (32000, 512), (44100, 512), (44100, 1536), (47995, 512), (48005, 1536),
    (88200, 1024), (96000, 1025), (192000, 1535),
])
def test_resampler_releases_room_for_whole_packets(outputs, secondary, rate, packet):
    subprocess.run([outputs, "1", str(secondary), "8", str(rate), str(packet)], check=True, timeout=5)
