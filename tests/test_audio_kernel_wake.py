"""Exercise the staged audio event lock during guest mutex repair."""

import os
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def wake_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("a POSIX host C compiler is required")
    work = tmp_path_factory.mktemp("audio_wake")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    kernel = (staged / "kernel.c").read_text()
    (work / "sync.inc").write_text(
        kernel[kernel.index("static void wake("):kernel.index("/* call with the lock held.")]
        + kernel[kernel.index("static int ev_sig("):kernel.index("static void ev_destroy(")]
        + kernel[kernel.index("void kevent_signal("):kernel.index("/* ===", kernel.index("void kevent_clear("))]
        + kernel[kernel.index("static KThread* g_mwait;"):kernel.index("static u32 svc_arbitrate_unlock(")]
        + kernel[kernel.index("void kernel_heal_mutexes("):kernel.index("/* ===", kernel.index("void kernel_heal_mutexes("))]
    )
    svc = (staged / "svc_core.c").read_text()
    start = svc.index("static void smx_signal_data(")
    (work / "notify.inc").write_text(svc[start:svc.index("\n}", start) + 2])
    reset = kernel.index("  case 0x12: case 0x17: { KObj*")
    (work / "reset.inc").write_text(kernel[reset:kernel.index("  case 0x13:", reset)])
    source = work / "wake.c"
    source.write_text(r"""
#include "rt.h"
#define CHECK(x) do { if(!(x)){ fprintf(stderr,"failed at %d: %s\n",__LINE__,#x); exit(1); } } while(0)
#define HANDLE_WAIT 0x40000000u
#define H_CUR_THREAD 0xFFFF8000u
#define R_BADADDR 1
static u32 memory[8];
u8* g_mem=(u8*)memory;
PMutex g_klock={PTHREAD_MUTEX_INITIALIZER};
static KObj *h_get_nl(u32 h){ return NULL; }
static int sleep_nl(KThread *t, i64 timeout){ exit(2); }
static int locks;
void pm_lock(PMutex *m){ locks++; CHECK(!pthread_mutex_lock(&m->l)); }
void pm_unlock(PMutex *m){ CHECK(!pthread_mutex_unlock(&m->l)); }
void pc_signal(PCond *c){}
#include "sync.inc"
#include "notify.inc"

static KThread writer;
static KThread *waiters[]={&writer};
static KEvent event={.o={.name="sysmix stream data",.waiters=waiters,.nwait=1}};
KObj* h_get(u32 h){ return &event.o; }
static void reset(u32 imm, u64 *x){
    #define R_BADHANDLE 2
    #define R_BADSTATE 3
    switch(imm){
        #include "reset.inc"
    }
}
static int warnings, latest;
void logf_(int level,const char *fmt,...){
    /* A logger stalled on disk must never own the lock the mixer
       needs to wake the game. Run the actual signal during the log. */
    CHECK(!pthread_mutex_trylock(&g_klock.l));
    pm_unlock(&g_klock);
    event.signaled=writer.woken=0;
    kevent_signal(&event);
    CHECK(event.signaled && writer.woken);
    char line[160];
    va_list ap;
    va_start(ap,fmt);
    vsnprintf(line,sizeof line,fmt,ap);
    va_end(ap);
    char *count=strrchr(line,'[');
    CHECK(count && atoi(count+1)>latest);
    latest=atoi(count+1);
    warnings++;
}

int main(int argc,char **argv){
    int mode=atoi(argv[1]);
    KThread w={.wait_kind=2,.wait_addr=4,.wait_tag=7};
    if(mode>=4){
        event.o.type=KO_EVENT;
        if(mode==7) event.o.name="sysmix stream state";
        if(mode==8) event.autoclear=1;
        for(int i=0;i<1000;i++){
            writer.woken=0;
            CHECK(!ev_sig(&event.o));
            int before=locks;
            smx_signal_data(&event);
            CHECK(writer.woken && ev_sig(&event.o) && locks==before+1);
            for(int j=0;j<8;j++){
                if(mode==7) kevent_signal(&event);
                else smx_signal_data(&event);
            }
            CHECK(locks==before+(mode<7 ? 1 : 9));
            if(mode==4) kevent_clear(&event);
            else{
                u64 x[]={0};
                reset(mode==5 ? 0x12 : 0x17,x);
                CHECK(!x[0] && !ev_sig(&event.o));
                reset(0x17,x);
                CHECK(x[0]==R_BADSTATE);
            }
        }
        return 0;
    }
    if(mode<2){
        gw32(4,mode ? 11 : 0);
        wl_add(&w);
        kernel_heal_mutexes();
        CHECK(gr32(4)==(mode ? (11|HANDLE_WAIT) : 7));
        CHECK(w.woken==!mode && wl_has(&w)==mode);
    }else{
        int count=mode==2 ? 1 : 4096;
        for(int i=0;i<count;i++){
            gw32(4,HANDLE_WAIT);
            CHECK(!svc_arbitrate_lock(&w,0,4,7) && gr32(4)==7);
        }
        CHECK(!warnings);
        kernel_heal_mutexes();
    }
    CHECK(latest==(mode==3 ? 4096 : 1));
    CHECK(warnings==(mode==3 ? 21 : 1));
    kernel_heal_mutexes();
    CHECK(warnings==(mode==3 ? 21 : 1));
}
""")
    binary = work / "wake"
    subprocess.run([cc, "-std=gnu11", "-O2", "-pthread", "-I", staged, "-I",
                    DEFAULT_UPSTREAM / "runtime", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", range(4, 9), ids=[
    "clear", "guest-clear", "guest-reset", "other-event", "autoclear",
])
def test_skip_only_pending_manual_mixer_notifications(wake_probe, mode):
    subprocess.run([wake_probe, str(mode)], check=True, timeout=5)


@pytest.mark.parametrize("mode", range(4), ids=["stale-owner", "lost-flag", "request", "burst"])
def test_mutex_repair_does_not_block_audio_events(wake_probe, mode):
    subprocess.run([wake_probe, str(mode)], check=True, timeout=5)
