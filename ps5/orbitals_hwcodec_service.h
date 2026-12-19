/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_HWCODEC_SERVICE_H
#define ORBITALS_HWCODEC_SERVICE_H

#include <pthread.h>
#include "orbitals_hwcodec_worker.h"

#define HWCS_INVALID_HANDLE (153u | (1536u << 9))
#define HWCS_CURRENT_PROCESS 0xffff8001u

extern KObj* h_get_type_ref(u32 handle,int type);

typedef struct {
    HwcManager manager;
    HwcParallel *parallel;
    HwcTask *tasks;
    pthread_mutex_t lock;
    KTmem *transfer;
    KEvent *event;
    u64 address,size;
    u16 tag;
    int lock_initialized;
} HwcService;

/* Report from the watchdog instead of formatting logs while a
   decoder owns its manager lock. More than one manager may run. */
static uint64_t hwcs_tasks, hwcs_peak_ns;
void orbitals_take_codec_stats(uint64_t *tasks,uint64_t *peak_ns){
    *tasks=__atomic_exchange_n(&hwcs_tasks,0,__ATOMIC_RELAXED);
    *peak_ns=__atomic_exchange_n(&hwcs_peak_ns,0,__ATOMIC_RELAXED);
}

uint64_t orbitals_take_helper_tasks(void){
    return __atomic_exchange_n(&hwcw_tasks,0,__ATOMIC_RELAXED);
}

static uint8_t hwcs_tags[65536];
static uint32_t hwcs_next_tag;

/* Retain unique tags while their managers are alive. */
static u16 hwcs_acquire_tag(void){
    for(unsigned i=0;i<65535;i++){
        uint32_t n=__atomic_fetch_add(
            &hwcs_next_tag,1,__ATOMIC_RELAXED);

        u16 tag=(u16)(n%65535u+1u);
        uint8_t expected=0;

        if(__atomic_compare_exchange_n(
            &hwcs_tags[tag],&expected,1,0,
            __ATOMIC_ACQ_REL,__ATOMIC_RELAXED))
            return tag;
    }
    return 0;
}

static uint32_t hwcs_read32(const void *p){
    uint32_t value;
    memcpy(&value,p,4);
    return value;
}

/* Validate this service's CMIF requests without relying on the
 * legacy IPC parser's hardcoded raw_size value.
 * shape: 0 = no buffer, 1 = parameters, 2 = tasks.
 */
static int hwcs_request(
    IpcCtx *c,unsigned scalar,unsigned copies,unsigned shape)
{
    const uint8_t *m=c->msg;
    uint32_t w0=hwcs_read32(m);
    uint32_t w1=hwcs_read32(m+4);

    unsigned type=w0&0xffff;
    unsigned nx=(w0>>16)&15;
    unsigned na=(w0>>20)&15;
    unsigned nb=(w0>>24)&15;
    unsigned nw=(w0>>28)&15;

    if((type!=4 && type!=6) || c->tipc ||
       nb || nw || ((w1>>10)&15))
        return 0;

    unsigned offset=8;

    if(w1>>31){
        uint32_t h=hwcs_read32(m+offset);
        offset+=4;

        if((h&1) || ((h>>1)&15)!=copies ||
           ((h>>5)&15)!=0)
            return 0;

        offset+=copies*4;
    } else if(copies) {
        return 0;
    }

    if(c->ncopy!=(int)copies || c->nmove ||
       c->nx!=(int)nx || c->na!=(int)na)
        return 0;

    if(shape==0 && (nx || na))
        return 0;

    if(shape==1 &&
       (nx!=1 || na || c->x[0].size!=sizeof(HwcParams)))
        return 0;

    if(shape==2 &&
       (nx>1 || na>1 || !(nx+na)))
        return 0;

    offset+=nx*8+na*12;

    unsigned end=offset+(w1&0x3ff)*4;
    offset=(offset+15)&~15u;

    if(end>0x100 || offset>end)
        return 0;

    if(c->is_domain){
        if(c->is_domain!=2 || end-offset<16)
            return 0;

        uint16_t length;
        memcpy(&length,m+offset+2,2);

        if(m[offset]!=1 || m[offset+1] ||
           length!=16+scalar)
            return 0;

        offset+=16;
    }

    if(end-offset<16+scalar)
        return 0;

    if(hwcs_read32(m+offset)!=0x49434653 ||
       hwcs_read32(m+offset+4)>1 ||
       hwcs_read32(m+offset+8)!=c->cmd)
        return 0;

    offset+=16;

    if(end-offset-scalar>16 ||
       c->raw!=m+offset)
        return 0;

    return 1;
}

static int hwcs_buffer(
    IpcCtx *c,u64 *address,u64 *size)
{
    if(c->na && c->nx &&
       c->a[0].size && c->x[0].size)
        return 0;

    buf_in(c,0,address,size);

    return !*size ||
        hwopus_guest_range(*address,*size,PERM_R);
}

static int hwcs_process_memory(u64 a,u64 n){
    if(!hwopus_guest_range(a,n,PERM_RW))
        return 0;

    while(n){
        MemBlock b;
        mem_query(a,&b);

        if(b.state!=MS_NORMAL ||
           (b.perm&PERM_RW)!=PERM_RW ||
           a<b.addr || a-b.addr>=b.size)
            return 0;

        u64 step=b.size-(a-b.addr);
        if(step>n) step=n;

        a+=step;
        n-=step;
    }

    return 1;
}

static void hwcs_notify(void *context){
    HwcService *s=context;
    kevent_signal(s->event);
}

static uint64_t hwcs_clock(void *context){
    (void)context;
    return plat_ns();
}

static void hwcs_destroy(SvcObj *object){
    HwcService *s=object->data;

    hwcw_close(s->parallel);
    hwcm_close(&s->manager);
    free(s->tasks);

    if(s->event)
        kobj_unref(&s->event->o);

    if(s->transfer)
        kobj_unref(&s->transfer->o);

    if(s->tag)
        __atomic_store_n(
            &hwcs_tags[s->tag],0,__ATOMIC_RELEASE);

    if(s->lock_initialized)
        pthread_mutex_destroy(&s->lock);
}

static int hwcs_manager_call(SvcObj *object,IpcCtx *c){
    HwcService *s=object->data;
    uint32_t rc=HWC_INVALID_ARGUMENT;
    u64 address=0,size=0;

    uint64_t start=c->cmd==10 ? plat_ns() : 0;
    pthread_mutex_lock(&s->lock);

    if(!hwcs_process_memory(s->address,s->size)){
        rc=HWC_INVALID_ADDRESS;
        goto done;
    }

    switch(c->cmd){
        case 0: {
            if(!hwcs_request(c,4,0,1) ||
               !hwcs_buffer(c,&address,&size) ||
               size!=sizeof(HwcParams))
                break;

            HwcParams parameters;
            memcpy(&parameters,GP(address),sizeof parameters);

            rc=hwcm_initialize(
                &s->manager,in32(c,0),
                &parameters,sizeof parameters);
            break;
        }

        case 1:
            if(hwcs_request(c,4,0,0))
                rc=hwcm_finalize(&s->manager,in32(c,0));
            break;

        case 10: {
            if(!hwcs_request(c,0,0,2) ||
               !hwcs_buffer(c,&address,&size) ||
               size%sizeof(HwcTask) ||
               size/sizeof(HwcTask)>s->manager.layout.io_count)
                break;

            /* Snapshot guest descriptors before decoding. The manager
               lock protects this storage through the last completion. */
            if(size) memcpy(s->tasks,GP(address),(size_t)size);

            rc=hwcm_run(
                &s->manager,s->tasks,size/sizeof(HwcTask),
                hwcs_notify,hwcs_clock,s,s->parallel);

            if(!rc && size){
                uint64_t elapsed=plat_ns()-start;
                __atomic_fetch_add(&hwcs_tasks,size/sizeof(HwcTask),__ATOMIC_RELAXED);
                uint64_t peak=__atomic_load_n(&hwcs_peak_ns,__ATOMIC_RELAXED);
                while(elapsed>peak && !__atomic_compare_exchange_n(
                    &hwcs_peak_ns,&peak,elapsed,0,__ATOMIC_RELAXED,__ATOMIC_RELAXED)){}
            }

            break;
        }

        default:
            rc=HWC_NOT_SUPPORTED;
            break;
    }

done:
    pthread_mutex_unlock(&s->lock);
    return (int)rc;
}

static int hwcs_client_call(SvcObj *object,IpcCtx *c){
    (void)object;

    switch(c->cmd){
        case 0: {
            u64 address=0,size=0;

            if(!hwcs_request(c,0,0,1) ||
               !hwcs_buffer(c,&address,&size) ||
               size!=sizeof(HwcParams))
                return HWC_INVALID_ARGUMENT;

            HwcDecoder decoder={0};

            uint32_t rc=hwc_parse(
                &decoder,GP(address),(size_t)size);

            if(!rc)
                out32(c,decoder.guest_bytes);

            return (int)rc;
        }

        case 1: {
            if(!hwcs_request(c,4,0,0))
                return HWC_INVALID_ARGUMENT;

            uint32_t size=hwc_manager_size(in32(c,0));

            if(!size) return HWC_INVALID_ARGUMENT;

            out32(c,size);
            return 0;
        }

        case 10: {
            if(!hwcs_request(c,0x80,2,0))
                return HWC_INVALID_ARGUMENT;

            HwcLayout layout;
            memcpy(&layout,c->raw,sizeof layout);

            u64 transfer_size=in64(c,0x60);
            u64 address=in64(c,0x68);
            u64 process_size=in64(c,0x70);
            u64 properties=in64(c,0x78);

            uint32_t rc=hwc_validate_layout(
                &layout,transfer_size,address,
                process_size,properties);

            if(rc) return (int)rc;

            /* This runtime implements one guest process. */
            if(c->copy_h[1]!=HWCS_CURRENT_PROCESS)
                return HWCS_INVALID_HANDLE;

            KTmem *transfer=(KTmem*)h_get_type_ref(
                c->copy_h[0],KO_TMEM);

            if(!transfer)
                return HWCS_INVALID_HANDLE;

            if(transfer_size>transfer->size ||
               transfer->addr<AS_BASE ||
               transfer->addr>=AS_SIZE ||
               transfer->size>AS_SIZE-transfer->addr ||
               ((transfer->addr|transfer->size)&4095u) ||
               hwc_overlap(
                   transfer->addr,transfer->size,
                   address,process_size) ||
               !hwcs_process_memory(address,process_size)){
                kobj_unref(&transfer->o);
                return HWC_INVALID_ADDRESS;
            }

            SvcObj *child=svcobj_new(
                "IHardwareAudioCodecManagerSession",
                hwcs_manager_call,sizeof(HwcService));

            child->destroy=hwcs_destroy;

            HwcService *s=child->data;
            s->transfer=transfer;
            s->address=address;
            s->size=process_size;

            if(pthread_mutex_init(&s->lock,NULL)){
                svcobj_unref(child);
                return HWC_ALLOC_FAILED;
            }

            s->lock_initialized=1;
            s->tag=hwcs_acquire_tag();

            if(!s->tag){
                svcobj_unref(child);
                return HWC_ALLOC_FAILED;
            }

            /* The validated layout caps this at 65,536 descriptors. */
            s->tasks=malloc(layout.io_count*sizeof *s->tasks);
            if(!s->tasks){
                svcobj_unref(child);
                return HWC_ALLOC_FAILED;
            }

            rc=hwcm_open(
                &s->manager,&layout,GP(address),
                address,transfer_size,process_size,
                properties,s->tag);

            if(rc){
                svcobj_unref(child);
                return (int)rc;
            }

            if(layout.io_count>=HWC_MIN_BATCH && layout.instance_count>=2)
                s->parallel=hwcw_open(layout.io_count);
            s->event=kevent_new("hardware audio codec",0);
            kobj_ref(&s->event->o);

            out32(c,s->tag);
            out_copy_h(c,ev_handle(s->event));
            out_obj(c,child);

            LOG("hwcodec: opened manager %u, %u instances, %u IO slots\n",
                s->tag,layout.instance_count,layout.io_count);

            return 0;
        }

        default:
            return HWC_NOT_SUPPORTED;
    }
}

#endif
