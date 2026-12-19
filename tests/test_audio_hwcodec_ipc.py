"""Exercise hardware codec IPC with the real CMIF parser and handle table."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import (
    DEFAULT_UPSTREAM,
    stage_runtime_sources,
)

ROOT = Path(__file__).resolve().parents[1]


def test_audio_hwcodec_ipc(tmp_path):
    cc = shutil.which("cc")

    if os.name != "posix" or not cc:
        pytest.skip("POSIX compiler and libopus-dev required")

    stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path)

    kernel = (tmp_path / "kernel.c").read_text()

    start = kernel.index(
        "/* ============================================================ handles */"
    )

    end = kernel.index(
        "/* ============================================================ waits */", start
    )

    (tmp_path / "handles.inc").write_text(kernel[start:end])

    svc = (tmp_path / "svc_core.c").read_text()

    start = svc.index("static int hwopus_guest_range(")
    end = svc.index("static int hwopus_valid_rate(", start)

    (tmp_path / "guest_range.inc").write_text(svc[start:end])

    assert '#include "orbitals_hwcodec_service.h"' in svc
    assert "return hwcs_client_call(o,c);" in svc

    harness = tmp_path / "codec_ipc.c"

    harness.write_text(r"""
#include <assert.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include "rt.h"

#undef AS_BASE
#undef AS_SIZE
#define AS_BASE 0x1000ull
#define AS_SIZE 0x30000ull

#define H_CUR_THREAD 0xffff8000u
#define R_BADHANDLE 0xe401u

static _Alignas(64) u8 memory[AS_SIZE];

u8 *g_mem=memory;
u64 g_title_id;
int g_verbose;
PMutex g_klock;

static KThread thread;
static int writable=1;
static unsigned destroyed_transfer;
static unsigned destroyed_event;
static unsigned notifications;

void pm_init(PMutex *m){
    assert(!pthread_mutex_init(&m->l,NULL));
}

void pm_lock(PMutex *m){
    assert(!pthread_mutex_lock(&m->l));
}

void pm_unlock(PMutex *m){
    assert(!pthread_mutex_unlock(&m->l));
}

KThread *kthread_cur(void){ return &thread; }

void logf_(int lvl,const char *fmt,...){}

void fatal(const char *fmt,...){ abort(); }

u64 plat_ns(void){
    static u64 now;
    return now+=1000;
}

void mem_query(u64 a,MemBlock *b){
    memset(b,0,sizeof *b);

    b->addr=AS_BASE;
    b->size=AS_SIZE-AS_BASE;
    b->state=MS_NORMAL;
    b->perm=PERM_R|(writable?PERM_W:0);
}

#include "handles.inc"

static void event_destroy(KObj *o){
    destroyed_event++;
    free(o);
}

KEvent *kevent_new(const char *name,int autoclear){
    KEvent *e=calloc(1,sizeof *e);
    assert(e);

    e->o.type=KO_EVENT;
    e->o.destroy=event_destroy;
    e->o.name=name;
    e->autoclear=autoclear;

    return e;
}

void kevent_signal(KEvent *e){
    e->signaled=1;
    notifications++;
}

static void transfer_destroy(KObj *o){
    destroyed_transfer++;
    free(o);
}

static u32 ev_handle(KEvent *e){
    return h_new(&e->o);
}

#include "ipc.c"
#include "guest_range.inc"
#include "orbitals_hwcodec_manager.h"
static int fail_alloc;
static unsigned allocations;
static void *task_alloc(size_t bytes){
    ++allocations;
    return fail_alloc ? NULL : malloc(bytes);
}
#define malloc task_alloc
#include "orbitals_hwcodec_service.h"
#undef malloc

typedef struct {
    u32 result,value,copy,child;
} Reply;

static void put32(u8 *p,u32 v){
    memcpy(p,&v,4);
}

static u32 get32(const u8 *p){
    u32 v;
    memcpy(&v,p,4);
    return v;
}

/* Construct a real HIPC/CMIF request and pass it through ipc_handle. */
static Reply request(
    u32 handle,u32 type,u32 domain,u32 cmd,
    const void *args,u32 arg_size,
    int buffer_type,u32 address,u32 size,
    const u32 *copies,u32 copy_count)
{
    enum { message=0xb000 };

    u8 *m=GP(message);

    memset(m,0,256);

    u32 w0=type;

    if(buffer_type==1) w0|=1u<<16;
    if(buffer_type==2) w0|=1u<<20;

    put32(m,w0);

    unsigned offset=8;

    if(copy_count){
        put32(m+offset,copy_count<<1);
        offset+=4;

        for(unsigned i=0;i<copy_count;i++){
            put32(m+offset,copies[i]);
            offset+=4;
        }
    }

    if(buffer_type==1){
        put32(m+offset,size<<16);
        put32(m+offset+4,address);
        offset+=8;
    }

    if(buffer_type==2){
        put32(m+offset,size);
        put32(m+offset+4,address);
        put32(m+offset+8,0);
        offset+=12;
    }

    unsigned data_start=offset;
    offset=(offset+15)&~15u;

    if(domain){
        m[offset]=1;

        uint16_t length=16+arg_size;
        memcpy(m+offset+2,&length,2);

        put32(m+offset+4,domain);
        offset+=16;
    }

    put32(m+offset,0x49434653);
    put32(m+offset+8,cmd);

    offset+=16;

    if(arg_size)
        memcpy(m+offset,args,arg_size);

    offset+=arg_size;

    assert(offset<=256);
    assert((offset-data_start)%4==0);

    put32(m+4,
        (offset-data_start)/4 |
        (copy_count?0x80000000u:0));

    ipc_handle(&thread,handle,message);

    assert(thread.cpu.x[0]==0);

    Reply r={0};

    u32 response_header=get32(m+4);
    offset=8;

    if(response_header>>31){
        u32 h=get32(m+offset);
        offset+=4;

        unsigned nc=(h>>1)&15;
        unsigned nm=(h>>5)&15;

        if(nc) r.copy=get32(m+offset);
        offset+=nc*4;

        if(nm) r.child=get32(m+offset);
        offset+=nm*4;
    }

    offset=(offset+15)&~15u;

    unsigned objects=0;

    if(domain){
        objects=get32(m+offset);
        offset+=16;
    }

    assert(get32(m+offset)==0x4f434653);

    r.result=get32(m+offset+8);
    r.value=get32(m+offset+16);

    if(domain && objects){
        assert(objects==1);
        r.child=get32(m+offset+20);
    }

    return r;
}

static void run_service(int domain_mode){
    unsigned initial_transfers=destroyed_transfer;
    unsigned initial_events=destroyed_event;
    unsigned initial_notifications=notifications;

    memset(memory,0,sizeof memory);

    HwcLayout layout={
        .version=1,
        .manager_size=128,
        .manager_offset=0,
        .instances_size=0x10000,
        .instances_offset=0x1000,
        .transfer_queue_size=0x1000,
        .transfer_queue_offset=0x11000,
        .transfer_size=0x12000,
        .io_size=0x5400,
        .io_offset=0,
        .completion_size=0x1000,
        .completion_offset=0x6000,
        .process_size=0x7000,
        .instance_stride=0x8000,
        .instance_count=2,
        .input_stride=1536,
        .output_stride=3840,
        .io_count=4
    };

    HwcParams params={
        .kind=1,
        .rate=48000,
        .channels=2,
        .duration=20000000
    };

    memcpy(GP(0x9000),&params,sizeof params);

    u32 client=session_new(svcobj_new(
        "IHardwareAudioCodecClientSession",
        hwcs_client_call,0));

    u32 client_domain=0;

    if(domain_mode){
        Reply r=request(
            client,5,0,0,NULL,0,0,0,0,NULL,0);

        assert(!r.result && r.value==1);
        client_domain=1;
    }

    /* Query decoder instance size using an X descriptor. */
    Reply r=request(
        client,4,client_domain,0,NULL,0,
        1,0x9000,sizeof params,NULL,0);

    assert(!r.result && r.value==27584);

    u32 count=4;

    r=request(
        client,4,client_domain,1,&count,4,
        0,0,0,NULL,0);

    assert(!r.result && r.value==128);

    KTmem *transfer=calloc(1,sizeof *transfer);

    assert(transfer);

    transfer->o.type=KO_TMEM;
    transfer->o.destroy=transfer_destroy;
    transfer->o.name="test transfer";
    transfer->addr=0x10000;
    transfer->size=0x12000;

    u32 transfer_handle=h_new(&transfer->o);

    u32 handles[2]={
        transfer_handle,HWCS_CURRENT_PROCESS
    };

    u8 open_args[128]={0};
    u64 sizes[4]={0x12000,0x1000,0x7000,1};

    memcpy(open_args,&layout,sizeof layout);
    memcpy(open_args+0x60,sizes,sizeof sizes);

    /* A truncated request must not open a manager. */
    r=request(
        client,4,client_domain,10,open_args,4,
        0,0,0,handles,2);

    assert(r.result==HWC_INVALID_ARGUMENT);
    assert(transfer->o.refs==1);

    /* Failed scratch storage must release the borrowed transfer. */
    fail_alloc=1;
    r=request(
        client,4,client_domain,10,
        open_args,sizeof open_args,0,0,0,handles,2);
    assert(r.result==HWC_ALLOC_FAILED && transfer->o.refs==1);
    fail_alloc=0;

    /* Open the real codec manager. */
    r=request(
        client,4,client_domain,10,
        open_args,sizeof open_args,0,0,0,handles,2);

    assert(!r.result && r.value && r.copy && r.child);

    u16 tag=r.value;
    u32 event_handle=r.copy;

    u32 manager=domain_mode?client:r.child;
    u32 manager_domain=domain_mode?r.child:0;

    KEvent *event=(KEvent*)h_get_type(
        event_handle,KO_EVENT);

    assert(event && !event->signaled);
    assert(transfer->o.refs==2);

    /* Closing the original guest handle must not free transfer memory. */
    assert(!h_close(transfer_handle));
    assert(transfer->o.refs==1);
    assert(destroyed_transfer==initial_transfers);

    u32 instance=0;

    r=request(
        manager,4,manager_domain,0,&instance,4,
        1,0x9000,sizeof params,NULL,0);

    assert(!r.result);

    int err;
    OpusEncoder *encoder=opus_encoder_create(
        48000,2,OPUS_APPLICATION_AUDIO,&err);

    assert(encoder && err==OPUS_OK);

    int16_t input[1920],expected[1920];

    for(int i=0;i<1920;i++)
        input[i]=(i*67)%20000-10000;

    u8 *packet=GP(0x1000);

    int size=opus_encode(
        encoder,input,960,packet+8,1528);

    assert(size>0);

    packet[0]=(u8)(size>>24);
    packet[1]=(u8)(size>>16);
    packet[2]=(u8)(size>>8);
    packet[3]=(u8)size;

    opus_encoder_destroy(encoder);

    OpusDecoder *ref=opus_decoder_create(
        48000,2,&err);

    assert(ref && err==OPUS_OK);

    assert(opus_decode(
        ref,packet+8,size,expected,960,0)==960);

    unsigned before_batches=allocations;
    fail_alloc=1;

    HwcTask task={
        .tag=tag,.instance=0,.io=0,
        .sequence=17,.input_bytes=size+8,
        .notify=1
    };

    memcpy(GP(0xa000),&task,sizeof task);

    /* Execute through a map-alias A descriptor. */
    r=request(
        manager,4,manager_domain,10,NULL,0,
        2,0xa000,sizeof task,NULL,0);

    assert(!r.result);
    assert(event->signaled);
    assert(notifications==initial_notifications+1);

    u8 *ring=GP(0x7000);

    assert(get32(ring+4)==1);

    HwcCompletion completion;

    memcpy(&completion,ring+0x80,sizeof completion);

    assert(completion.tag==tag);
    assert(completion.instance==0);
    assert(completion.io==0);
    assert(completion.sequence==17);
    assert(!completion.result);
    assert(completion.output_bytes==sizeof expected);
    assert(completion.duration_ns==1000);

    assert(!memcmp(
        GP(0x1000+1536),expected,sizeof expected));

    /* Do not finalize while the guest owns a completion. */
    r=request(
        manager,4,manager_domain,1,&instance,4,
        0,0,0,NULL,0);

    assert(r.result==HWC_QUEUE_FULL);

    __atomic_store_n(
        (u32*)(ring+0x44),1,__ATOMIC_RELEASE);

    /* Rotate through the completion ring with fresh descriptors, then
       verify the decoder history and every sample against libopus. */
    for(unsigned i=1;i<=128;i++){
        task.sequence=17+i;
        memcpy(GP(0xa000),&task,sizeof task);
        r=request(manager,4,manager_domain,10,NULL,0,
                  2,0xa000,sizeof task,NULL,0);
        assert(!r.result && allocations==before_batches);
        unsigned slot=i%(layout.io_count+1);
        memcpy(&completion,ring+0x80+slot*sizeof completion,sizeof completion);
        assert(completion.sequence==task.sequence && !completion.result);
        assert(opus_decode(ref,packet+8,size,expected,960,0)==960);
        assert(!memcmp(GP(0x1000+1536),expected,sizeof expected));
        __atomic_store_n((u32*)(ring+0x44),(i+1)%(layout.io_count+1),__ATOMIC_RELEASE);
    }
    fail_alloc=0;
    opus_decoder_destroy(ref);
    uint64_t tasks,peak;
    orbitals_take_codec_stats(&tasks,&peak);
    assert(tasks==129 && peak==3000);
    orbitals_take_codec_stats(&tasks,&peak);
    assert(!tasks && !peak);

    /* Guest mapping must still be writable. */
    writable=0;

    r=request(
        manager,4,manager_domain,1,&instance,4,
        0,0,0,NULL,0);

    assert(r.result==HWC_INVALID_ADDRESS);

    writable=1;

    r=request(
        manager,4,manager_domain,1,&instance,4,
        0,0,0,NULL,0);

    assert(!r.result);

    /* The event also remains retained by the service. */
    assert(event->o.refs==2);
    assert(!h_close(event_handle));
    assert(event->o.refs==1);
    assert(destroyed_event==initial_events);

    if(!domain_mode)
        assert(!h_close(manager));

    assert(!h_close(client));

    assert(destroyed_transfer==initial_transfers+1);
    assert(destroyed_event==initial_events+1);

    printf("%s CMIF session passed\n",
           domain_mode?"Domain":"Ordinary");
}

int main(void){
    pm_init(&g_klock);

    run_service(0);
    run_service(1);

    puts("PCM, event and retained handle comparisons passed");

    return 0;
}
""", encoding="utf-8")

    binary = tmp_path / "codec_ipc"

    subprocess.run([
        cc, "-std=c11", "-D_GNU_SOURCE", "-O2",
        "-pthread",
        "-I", str(tmp_path),
        "-I", str(DEFAULT_UPSTREAM / "runtime"),
        "-I", str(ROOT / "ps5"),
        str(harness), "-lopus",
        "-o", str(binary),
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=20)
