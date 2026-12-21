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
    start = kernel.index("static int sleep_raw_nl(")
    (work / "sleep.inc").write_text(kernel[start:kernel.index("static int sleep_raw_nl(", start + 1)])
    start = kernel.index("  case 0x34: { u64 a=x[0];")
    (work / "addr.inc").write_text(kernel[start:kernel.index("  case 0x45:", start)])
    (work / "wait.inc").write_text(kernel[wait:kernel.index("/* ===", wait)])
    (work / "set.inc").write_text(kernel[priority:kernel.index("  case 0x0E:", priority)])
    start = kernel.index("  { u64 wf_ = ", kernel.index("static void thread_body("))
    (work / "startup.inc").write_text(kernel[start:kernel.index("  swr_fpcr_apply(c);", start)])
    memory = (staged / "mem.c").read_text()
    (work / "stack.inc").write_text(memory[memory.index("int orbitals_audio_stack("):])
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
    CHECK(!locked);
    return a<sizeof mem && n<=sizeof mem-a && !(a%align);
}
static PMutex g_memlock={PTHREAD_MUTEX_INITIALIZER};
#include "stack.inc"
void *plat_thread_self(void){ static pthread_t host; host=pthread_self(); return &host; }
static void start_thread(KThread *t){
    #include "startup.inc"
}
static u64 tick, cpu_time;
u64 plat_thread_cpu_ns(void){ return cpu_time; }
u64 plat_ns(void){ return tick; }
void logf_(int level,const char *fmt,...){}
void pm_lock(PMutex *m){ CHECK(m==&g_klock && !locked); locked=1; }
void pm_unlock(PMutex *m){ CHECK(m==&g_klock && locked); locked=0; }
void waiter_add(KObj *obj,KThread *t){}
void waiter_del(KObj *obj,KThread *t){}
#include "sleep.inc"
static int sleep_raw_nl(KThread *t,i64 rem){
    CHECK(locked && !slept);
    slept=1; tick+=2000000;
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
static int g_trace_cv, records, counts, waits, signals;
static int wl_count(int kind,u64 a){ CHECK(kind==4 && a==8 && locked); counts++; return 3; }
static void arb_note(u8 op,KThread *t,u64 a,u32 type,i32 val,i64 arg,u32 res,i32 before,int nw){
    CHECK(g_trace_cv && !locked && a==8 && before==81 && val==-17);
    CHECK(op=="wWS"[records] && nw==(op=='S'?3:0));
    CHECK(res==(op=='w'?0:op=='W'?19:23));
    records++;
}
static u32 svc_wait_addr(KThread *t,u64 a,u32 type,i32 val,i64 timeout){
    CHECK(!locked && t==&thread && a==8 && type==2 && val==-17 && timeout==-3);
    waits++;
    return 19;
}
static u32 svc_signal_addr(u64 a,u32 type,i32 val,i32 n){
    CHECK(!locked && a==8 && type==2 && val==-17 && n==-3);
    signals++;
    return 23;
}
static void dispatch(KThread *t,u64 *x,int op){
    switch(op){
        #include "addr.inc"
    }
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
    if(mode==17){
        u64 valid,cpu,late;
        tick=1;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        const u64 readings[]={1,10050001,20100002,0,30000000,29999999,60000000};
        for(unsigned j=0;j<sizeof readings/sizeof *readings;j++){
            tick+=12000000;
            cpu_time=readings[j];
            CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        }
        orbitals_take_writer_cpu(&valid,&cpu,&late);
        CHECK(valid==2 && cpu==20100001 && late==1);
        orbitals_take_writer_cpu(&valid,&cpu,&late);
        CHECK(!valid && !cpu && !late);
    }else if(mode==16){
        gw32(8,81);
        for(int trace=0;trace<2;trace++){
            g_trace_cv=trace;
            u64 args[]={8,2,-17,-3};
            dispatch(&thread,args,0x34);
            CHECK(args[0]==19 && records==2*trace && !counts);
            args[0]=8;
            dispatch(&thread,args,0x35);
            CHECK(args[0]==23 && records==3*trace && counts==trace);
            CHECK(signals==trace+1 && waits==trace+1);
        }
    }else if(mode==15){
        u64 blocked,crossing;
        tick=1;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        for(int j=0;j<3;j++){
            slept=0;
            pm_lock(&g_klock);
            CHECK(sleep_nl(&thread,-1));
            pm_unlock(&g_klock);
            tick+=8050000+j;
            slept=0;
            audio.signaled=0;
            CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        }
        CHECK(!thread.smx_block_ns);
        thread.cancel=1;
        thread.smx_block_ns=12345;
        CHECK(svc_wait_sync(&thread,0,1,-1,&idx)==R_CANCELLED);
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        CHECK(!thread.smx_block_ns);
        orbitals_take_writer_blocks(&blocked,&crossing);
        CHECK(blocked==6000000 && crossing==2);
        orbitals_take_writer_blocks(&blocked,&crossing);
        CHECK(!blocked && !crossing);
    }else if(mode==14){
        u64 count,outside,wait,over,over_10050;
        tick=1;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        tick+=10300000;
        audio.signaled=0;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        tick+=10050000;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        tick+=10050001;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        tick+=10290000;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        thread.cancel=1;
        CHECK(svc_wait_sync(&thread,0,1,-1,&idx)==R_CANCELLED);
        tick+=12000000;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        tick+=1100000000;
        CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
        orbitals_take_writer_stats(&count,&outside,&wait,&over,&over_10050);
        CHECK(count==4 && outside==40690001 && wait==2000000 && over==1 && over_10050==3);
        orbitals_take_writer_stats(&count,&outside,&wait,&over,&over_10050);
        CHECK(!count && !outside && !wait && !over && !over_10050);
    }else if(mode>=10){
        thread.id=19; thread.prio=45;
        thread.cpu.x[30]=0x46a04004;
        thread.cpu.x[31]=128; thread.cpu.x[29]=144; thread.stack_top=1024;
        gw32(0,2); other.signaled=1;
        if(mode==10){
            for(int i=0;i<7;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            CHECK(!calls);
            failures=1;
            CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && !thread.audio_helper);
            CHECK(!svc_wait_sync(&thread,0,1,-1,&idx) && thread.audio_helper && applied==640);
            set_priority(x);
            CHECK(applied==640 && thread.prio==47);
            thread.cpu.x[30]=0;
            for(int i=0;i<40;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            CHECK(applied==735 && !thread.audio_helper && !audio_helpers);
        }else if(mode==11){
            thread.cpu.x[30]=0;
            gw64(144,176); gw64(184,0x469d3004);
            CHECK(orbitals_audio_stack(128,144,1024)==1);
            CHECK(!orbitals_audio_stack(160,144,1024));
            CHECK(!orbitals_audio_stack(128,144,184));
            CHECK(!orbitals_audio_stack(128,152,1024));
            CHECK(!pthread_mutex_lock(&g_memlock.l));
            CHECK(orbitals_audio_stack(128,144,1024)==-1);
            pthread_mutex_unlock(&g_memlock.l);
            for(int i=0;i<23;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            CHECK(applied==640 && calls==1);
            gw32(0,1);
            CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            CHECK(applied==635 && !thread.audio_helper && !audio_helpers);
        }else if(mode==12){
            KThread pool[4]={0};
            for(int i=0;i<4;i++){
                pool[i].prio=44; pool[i].state=1; pool[i].id=10+i;
                pool[i].cpu.x[30]=0x46a00004;
                for(int j=0;j<20;j++) CHECK(!svc_wait_sync(&pool[i],0,1,-1,&idx));
            }
            unsigned active,total;
            orbitals_worker_stats(&active,&total);
            CHECK(active==3 && total==3 && calls==3 && !pool[3].audio_helper);
            pm_lock(&g_klock); audio_forget_nl(&pool[1]); pm_unlock(&g_klock);
            CHECK(!svc_wait_sync(&pool[3],0,1,-1,&idx));
            orbitals_worker_stats(&active,&total);
            CHECK(active==3 && total==4 && pool[3].audio_helper);
        }else{
            for(int i=0;i<40;i++) CHECK(!svc_wait_sync(&thread,0,1,0,&idx));
            thread.prio=42;
            for(int i=0;i<40;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            thread.prio=44; thread.is_main=1;
            for(int i=0;i<40;i++) CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            thread.is_main=0;
            for(int i=0;i<40;i++){
                thread.cpu.x[30]=i%2 ? 0x46b60000 : 0x469d0001;
                CHECK(!svc_wait_sync(&thread,0,1,-1,&idx));
            }
            CHECK(!calls && !audio_helpers);
        }
    }else if(mode==9){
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


@pytest.mark.parametrize("mode", range(18), ids=[
    "already-ready", "preserve-on-priority-change", "retry", "second-handle",
    "poll-other-and-cancel", "exited", "wrapped-audio", "reused-stack", "direct-audio", "writer-handoff",
    "late-worker", "stack-worker", "pool-limit", "exclude-non-workers", "writer-clock",
    "writer-blocking", "address-trace", "writer-cpu-time",
])
def test_mixer_thread_priority(priority_probe, mode):
    subprocess.run([priority_probe, str(mode)], check=True, timeout=5)
