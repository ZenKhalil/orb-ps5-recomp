"""Drive actual AudioOut IPC calls with a single outstanding PCM buffer."""
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def direct_clock(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    work = tmp_path_factory.mktemp("port_clock")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = (staged / "svc_core.c").read_text()
    start = source.index("#define AOUT_MAX")
    end = source.index("/* PCM output can't depend", start)
    dispatch = source.index("static void aout_destroy(", end)
    (work / "ports.inc").write_text(source[start:end] + source[dispatch:source.index("static int audout_disp(", dispatch)])
    kernel = (staged / "kernel.c").read_text()
    ipc = (staged / "ipc.c").read_text()
    (work / "handles.inc").write_text(
        kernel[kernel.index("#define R_BADHANDLE"):kernel.index("#define R_BADSTATE")]
        + kernel[kernel.index("#define MAXH "):kernel.index("static KObj* h_get_nl(")]
        + kernel[kernel.index("int h_close("):kernel.index("/* ===", kernel.index("int h_close("))]
        + kernel[kernel.index("static int ev_sig("):kernel.index("void kevent_signal(")]
        + ipc[ipc.index("SvcObj* svcobj_new("):ipc.index("static void domain_unref(")]
    )
    probe = work / "port.c"
    probe.write_text(r"""
#include <assert.h>
#include <math.h>
#include "audio.h"
static u8 memory[32768];
u8 *g_mem=memory;
static u64 now, submitted, expected;
static unsigned room=48000, release_slots=1, signals, flushes, restarts;
u64 guest_ns(void){ return now; }
#ifdef _WIN32
void pm_lock(PMutex *m){ AcquireSRWLockExclusive(&m->l); }
void pm_unlock(PMutex *m){ ReleaseSRWLockExclusive(&m->l); }
#else
void pm_lock(PMutex *m){ assert(!pthread_mutex_lock(&m->l)); }
void pm_unlock(PMutex *m){ assert(!pthread_mutex_unlock(&m->l)); }
#endif
void logf_(int l,const char *fmt,...){}
PMutex g_klock;
void fatal(const char *fmt,...){ abort(); }
#include "handles.inc"
static unsigned destroyed;
static void track_destroy(KObj *o){ ++destroyed; ev_destroy(o); }
void kevent_signal(KEvent *e){ if(e) e->signaled=1; ++signals; }
int buf_in(IpcCtx *c,int i,u64 *b,u64 *n){ *b=64; *n=32; return 1; }
int buf_out(IpcCtx *c,int i,u64 *b,u64 *n){ *b=128; *n=8*release_slots; return 1; }
void out_copy_h(IpcCtx *c,u32 h){ c->out_copy[c->nout_copy++]=h; }
static u32 ev_handle(KEvent *e){ return h_new(&e->o); }
static int quiet_ok(SvcObj *o,IpcCtx *c){ abort(); }
int orbitals_audio_threaded(void){ return 1; }
unsigned orbitals_audio_room(const void *owner,unsigned limit){ return room; }
int swr_audio_read_pcm16(u64 address,unsigned frames,unsigned ch,float volume,float *pcm){
    assert(ch==2 && address==2048+4*submitted);
    submitted+=frames;
    return 1;
}
void orbitals_audio_submit_source(const void *owner,const float *pcm,unsigned n,u64 end){
    assert(n && n<=240 && end<=now);
    expected+=n;
}
void orbitals_audio_detach(const void *owner){}
#include "ports.inc"
static AudOut port={.channels=2,.volume=1};
static SvcObj obj={.data=&port};
void orbitals_audio_flush_source(const void *owner){ assert(owner==&port); ++flushes; }
void orbitals_audio_restart_source(const void *owner){ assert(owner==&port); ++restarts; }
static unsigned command(unsigned cmd, u64 tag){
    IpcCtx c={.cmd=cmd,.raw=(const u8*)&tag,.raw_size=8};
    assert(!audout_obj(&obj,&c));
    return c.out[0];
}
static void append(unsigned frames, u64 tag){
    submitted=0;
    gw64(72,2048);
    gw64(80,frames*4);
    gw64(88,frames*4);
    command(3,tag);
}
static void flush_test(unsigned released,unsigned queued,int partial){
    command(1,0);
    u64 next=1, oldest=1;
    for(unsigned i=0;i<released;i++){
        append(240,next++);
        now+=5000000;
        assert(aout_advance(&port,now));
    }
    for(unsigned i=0;i<queued;i++) append(241,next++);
    if(partial){
        now+=5000000;
        assert(!aout_advance(&port,now) && port.cursor==240);
        command(2,0);
    }
    u64 before=port.played;
    assert(command(11,0)==(queued!=0) && flushes==1 && signals==(queued!=0));
    assert(!port.nq && !port.deadline && !port.cursor && !port.clock_fraction);
    assert(port.nrel==released+queued && !command(6,next-1));
    assert(!command(11,0) && flushes==2 && signals==(queued!=0));
    command(1,0);
    for(unsigned round=0;round<128;round++){
        /* Repeated flushes without collecting all of the previous batch. */
        while(port.nrel<64){
            unsigned available=64-port.nrel;
            for(unsigned j=0;j<available && j<32;j++) append(241,next++);
            IpcCtx c={.cmd=7,.raw=(const u8*)&next,.raw_size=8};
            assert(audout_obj(&obj,&c)==RC(153,8));
            assert(command(11,0) && !port.nq);
        }
        now+=200000000;
        release_slots=1+round%64;
        assert(command(round%2 ? 5 : 8,0)==release_slots);
        for(unsigned i=0;i<release_slots;i++) assert(gr64(128+i*8)==oldest++);
        assert(!aout_advance(&port,now) && port.played==before && expected==before);
    }
    assert(next==oldest && !port.nrel);
    append(240,next);
    now+=5000000;
    assert(aout_advance(&port,now) && port.played==before+240);
    assert(command(5,0)==1 && gr64(128)==next);
}
int main(int argc,char **argv){
#ifndef _WIN32
    assert(!pthread_mutex_init(&g_aout_lk.l,NULL));
    assert(!pthread_mutex_init(&g_klock.l,NULL));
#endif
    if(argc==3 && !strcmp(argv[1],"event")){
        unsigned mode=atoi(argv[2]);
        SvcObj *o=aout_new(2);
        AudOut *a=o->data;
        a->ev->o.destroy=track_destroy;
        IpcCtx event={.cmd=4};
        if(mode){
            if(o->dispatch(o,&event) || event.nout_copy!=1) return 20;
            if(mode==2){
                if(h_close(event.out_copy[0]) || destroyed) return 21;
                /* A buffer can finish before the client asks for a new handle. */
                a->started=a->nq=1;
                a->address[0]=2048;
                a->frames[0]=240;
                a->deadline=now=5000000;
                aout_tick();
                if(signals!=1 || submitted!=240) return 22;
                event.nout_copy=0;
                if(o->dispatch(o,&event) || !a->ev->signaled || event.nout_copy!=1) return 23;
            }
        }
        svcobj_unref(o);
        if(g_aouts || (mode && (destroyed || h_close(event.out_copy[0])))) return 24;
        return destroyed==1 ? 0 : 25;
    }
    if(argc==2 && !strcmp(argv[1],"busy")){
        g_aouts=&port;
        command(1,0);
        append(2400,42);
        now=50000000;
        pm_lock(&g_aout_lk);
        for(unsigned i=0;i<8;i++) aout_tick();
        pm_unlock(&g_aout_lk);
        if(submitted || signals || port.deadline!=5000000) return 8;
        aout_tick();
        if(submitted!=1920 || signals) return 9;
        aout_tick();
        if(submitted!=2400 || signals!=1) return 10;
        if(command(5,0)!=1 || gr64(128)!=42 || command(5,0)!=0) return 11;
        return 0;
    }
    if(argc==2){
        /* One second of overdue audio must not monopolize the shared
           timer. Keep every sample and release its tag only once. */
        g_aouts=&port;
        command(1,0);
        append(48000,42);
        now=1000000000ull;
        for(unsigned round=1;round<=25;round++){
            aout_tick();
            if(port.played!=round*8*240 || submitted!=port.played) return 2;
            if(signals!=(round==25)) return 3;
        }
        assert(command(5,0)==1 && gr64(128)==42 && command(5,0)==0);
        /* The synchronous release query still accounts for all due
           samples at the time of the IPC. */
        append(48000,43);
        now+=1000000000ull;
        assert(command(5,0)==1 && gr64(128)==43 && submitted==48000);
        /* The fallback clock might only run once per video frame. */
        append(4800,44);
        now+=100000000ull;
        aout_poll(200);
        assert(submitted==4800 && port.nrel==1 && port.rel[0]==44);
        return 0;
    }
    unsigned frames=atoi(argv[1]), delay=atoi(argv[2]), poll_us=atoi(argv[3]);
    if(argc==5){ flush_test(frames,delay,poll_us); return 0; }
    command(1,0);
    for(unsigned i=1;i<=300;i++){
        append(frames,i);
        if(delay && i%25==0 && i<275) now+=delay*1000000ull;
        while(!port.nrel){
            now+=poll_us*1000ull;
            aout_advance(&port,now);
        }
        command(5,0);
        assert(gr64(128)==i && !port.nq && !port.nrel && submitted==frames);
        assert(expected==port.played && expected==(u64)i*frames);
    }
    u64 target=expected*1000000000ull/48000;
    printf("%llu %llu\n",(unsigned long long)now,(unsigned long long)target);
    if(now<target || now>target+7500000ull) return 1;
    assert(!restarts);
    /* An idle port and a stopped or flushed one start new playback clocks. */
    for(unsigned i=0;i<3;i++){
        if(i==0) now+=1000000000ull;
        if(i==1){ command(2,0); command(1,0); }
        if(i==2) command(11,0);
        append(241,400+i);
        assert(restarts==1);
        assert(port.deadline==now+5000000ull);
        now+=5000000;
        room=0;
        assert(!aout_advance(&port,now) && !submitted);
        room=48000;
        assert(!aout_advance(&port,now) && submitted==240);
        now+=5000000;
        assert(aout_advance(&port,now) && submitted==241);
        command(5,0);
    }
}
""")
    binary = work / "port"
    subprocess.run([cc, "-std=gnu11", "-fshort-wchar", "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime",
                    "-I", Path(__file__).resolve().parents[1] / "ps5", probe, "-lm", "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", [0, 1, 2], ids=["no-handle", "port-first", "re-register"])
def test_release_event_lives_until_both_port_and_handles_close(direct_clock, mode):
    subprocess.run([direct_clock, "event", str(mode)], check=True, timeout=5)


def test_busy_pcm_port_does_not_block_the_mixer_timer(direct_clock):
    subprocess.run([direct_clock, "busy"], check=True, timeout=5)


def test_pcm_backlog_yields_between_timer_polls(direct_clock):
    subprocess.run([direct_clock, "backlog"], check=True, timeout=5)


@pytest.mark.parametrize("frames", [120, 239, 240, 241, 256, 480, 512, 1024, 1536])
@pytest.mark.parametrize(("delay", "poll_us"), [(0, 2500), (15, 1000)])
def test_immediate_requeue_preserves_the_sample_clock(direct_clock, frames, delay, poll_us):
    subprocess.run([direct_clock, str(frames), str(delay), str(poll_us)], check=True, timeout=5)


@pytest.mark.parametrize(("released", "queued"), [(0, 32), (31, 2), (32, 32), (32, 1), (1, 1)])
@pytest.mark.parametrize("partial", [0, 1], ids=["playing", "stopped-mid-buffer"])
def test_flush_returns_every_tag_once_without_replaying_audio(direct_clock, released, queued, partial):
    subprocess.run([direct_clock, str(released), str(queued), str(partial), "flush"],
                   check=True, timeout=5)
