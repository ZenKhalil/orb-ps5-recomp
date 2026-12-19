"""Exercise the staged guest wait and priority-change paths with a mock scheduler."""

import os
import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def priority_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("a POSIX host C compiler is required")
    work = tmp_path_factory.mktemp("audio_priority")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    kernel = (staged / "kernel.c").read_text()
    wait = kernel.index("static u32 svc_wait_sync(")
    priority = kernel.index("  case 0x0D:", kernel.index("  case 0x0C: { KThread*"))
    (work / "priority.inc").write_text(kernel[:kernel.index("typedef struct { u32 imm, res;")])
    (work / "wait.inc").write_text(kernel[wait:kernel.index("/* ===", wait)])
    (work / "set.inc").write_text(kernel[priority:kernel.index("  case 0x0E:", priority)])
    start = kernel.index("  { u64 wf_ = ", kernel.index("static void thread_body("))
    (work / "startup.inc").write_text(kernel[start:kernel.index("  swr_fpcr_apply(c);", start)])
    source = work / "probe.c"
    source.write_text(r"""
#include "rt.h"
#include "priority.inc"
#define CHECK(cond) do { if(!(cond)){ fprintf(stderr,"failed at %d: %s\n",__LINE__,#cond); exit(1); } } while(0)
static int locked, calls, failures, applied, slept;
static KThread thread;
static KEvent audio, other;
static u8 mem[1024];
u8 *g_mem=mem;
static int ready(KObj* event){ return ((KEvent*)event)->signaled; }
static KObj* h_get_nl(u32 h){ return h==1 ? &audio.o : &other.o; }
KObj* h_get_type(u32 h,int ty){ return h==3 && ty==KO_THREAD ? &thread.o : NULL; }
int guest_span_readable(u64 a,u64 n,u64 align){
    return a<sizeof mem && n<=sizeof mem-a && !(a%align);
}
void *plat_thread_self(void){ static pthread_t host; host=pthread_self(); return &host; }
static void start_thread(KThread *t){
    #include "startup.inc"
}
u64 plat_ns(void){ return 0; }
void logf_(int level,const char *fmt,...){}
void pm_lock(PMutex *m){ CHECK(m==&g_klock && !locked); locked=1; }
void pm_unlock(PMutex *m){ CHECK(m==&g_klock && locked); locked=0; }
void waiter_add(KObj *obj,KThread *t){}
void waiter_del(KObj *obj,KThread *t){}
int sleep_nl(KThread *t,i64 rem){
    CHECK(locked && !slept);
    slept=1;
    audio.signaled=1;
    return 1;
}
int32_t scePthreadSetprio(pthread_t target,int prio){
    CHECK(pthread_equal(target,pthread_self()));
    calls++;
    if(failures){ failures--; return -1; }
    applied=prio;
    return 0;
}
static unsigned offers;
int orbitals_smx_offer(uintptr_t token){
    CHECK(!locked && token==(uintptr_t)&audio);
    ++offers;
    return 0;
}
#include "wait.inc"
static void set_priority(u64 *x){
    switch(0x0D){
        #include "set.inc"
    }
}

int main(int argc,char **argv){
    int mode=atoi(argv[1]);
    pthread_t host=pthread_self();
    thread.host=&host; thread.state=1;
    audio.o.name="sysmix stream data"; audio.o.is_signaled=ready; audio.signaled=1;
    other.o.name="sysmix stream state"; other.o.is_signaled=ready;
    gw32(0,1); gw32(4,2);
    u32 idx=99;
    u64 x[]={3,47};
    if(mode==9){
        gw32(0,2); gw32(4,1);
        CHECK(!svc_wait_sync(&thread,0,2,-1,&idx) && idx==1 && offers==0);
        CHECK(!svc_wait_sync(&thread,0,2,0,&idx) && offers==0);
        other.signaled=1;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && offers==0);
        CHECK(!svc_wait_sync(&thread,0,2,-1,&idx) && idx==0 && offers==1);
        CHECK(!svc_wait_sync(&thread,4,1,-1,&idx) && offers==2);
    }else if(mode>=6){
        thread.host=NULL;
        thread.arg=64;
        thread.entry=mode==8 ? 0x46a00000 : 0x40009000;
        gw64(144,256); gw64(152,256);
        gw64(480,mode==6 ? 0x46a00000 : 0);
        set_priority(x);
        CHECK(!calls && thread.prio==47);
        start_thread(&thread);
        int expected=mode==7 ? 735 : 640;
        CHECK(applied==expected && calls==1 && !locked);
        /* Once running, the stack slot may hold unrelated data. */
        gw64(480,mode==7 ? 0x46a00000 : 0);
        for(int i=0;i<100;i++){
            set_priority(x);
            CHECK(applied==expected && thread.prio==47 && !locked);
        }
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        set_priority(x);
        CHECK(applied==635);
    }else if(mode==0){
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && !slept && applied==635);
        for(int i=0;i<1000;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        CHECK(calls==1);
    }else if(mode==1){
        audio.signaled=0;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && slept && applied==635);
        set_priority(x);
        CHECK(x[0]==0 && thread.prio==47 && applied==635);
    }else if(mode==2){
        failures=1;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && calls==1 && !applied);
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && calls==2 && applied==635);
    }else if(mode==3){
        gw32(0,2); gw32(4,1);
        CHECK(!svc_wait_sync(&thread,0,2,5000000,&idx) && idx==1 && applied==635);
    }else if(mode==4){
        CHECK(!svc_wait_sync(&thread,0,1,0,&idx) && !calls);
        audio.signaled=0; other.signaled=1;
        CHECK(!svc_wait_sync(&thread,0,2,-1,&idx) && idx==1 && !calls);
        thread.cancel=1;
        CHECK(svc_wait_sync(&thread,0,1,-1,&idx)==R_CANCELLED && !calls);
        set_priority(x);
        CHECK(x[0]==0 && thread.prio==47 && applied==735 && calls==1);
    }else{
        thread.state=2;
        set_priority(x);
        CHECK(x[0]==0 && !calls);
    }
    CHECK(!locked);
}
""")
    binary = work / "probe"
    subprocess.run([cc, "-std=gnu11", "-O2", "-pthread", "-I", staged, "-I",
                    DEFAULT_UPSTREAM / "runtime", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", range(10), ids=[
    "already-ready", "preserve-on-priority-change", "retry", "second-handle",
    "poll-other-and-cancel", "exited", "wrapped-audio", "reused-stack", "direct-audio", "writer-handoff",
])
def test_mixer_thread_priority(priority_probe, mode):
    subprocess.run([priority_probe, str(mode)], check=True, timeout=5)
