/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_HWCODEC_WORKER_H
#define ORBITALS_HWCODEC_WORKER_H

#include <pthread.h>
#include "orbitals_hwcodec_manager.h"

/* Up to two managers may reserve lanes. A cancelled lane can finish
   one private decode after its reservation has been released. */
enum { HWC_MIN_BATCH=8, HWC_MAX_BATCH=256, HWC_WIDE_BATCH=32,
       HWC_HELPERS=15, HWC_STATE_BYTES=49152 };
typedef struct HwcWorker {
    HwcParallel parallel;
    struct HwcLane {
        struct HwcWorker *owner;
        pthread_t thread;
        pthread_mutex_t lock;
        pthread_cond_t available;
        int ready, stop, pending;
        void *scratch;
        uint8_t input[2048];
        int16_t output[4096];
    } lanes[HWC_HELPERS];
    unsigned threads, used;
    HwcManager *manager;
    const HwcTask *tasks;
    unsigned count;
    /* Keep the shared ticket off cache lines read by every helper. */
    unsigned char before_claims[128];
    unsigned claims;
    unsigned char after_claims[128];
    HwcClock clock;
    void *context;
    HwcCompletion results[HWC_MAX_BATCH];
} HwcWorker;

static unsigned hwcw_active, hwcw_busy;
static uint64_t hwcw_tasks;

/* One atomic ticket for both ends. The low half counts caller claims
   from the front, the high half counts helper claims from the back.
   The first count claims are disjoint. With at most 256 descriptors
   and one losing claim per thread neither half can overflow. */
enum { HWC_BACK=1u<<16 };
static int hwcw_claim(void *state){
    HwcWorker *w=state;
    unsigned old=__atomic_fetch_add(&w->claims,1,__ATOMIC_RELAXED);
    return (old&0xffffu)+(old>>16)<w->count;
}

/* Called with the lane locked. A wide batch can leave the publisher
   waiting on a descheduled helper. Decode a snapshot privately so the
   publisher can take that packet back. While unlocked, no manager,
   descriptors, clock context or guest memory may be touched. */
static size_t hwcw_drain(HwcWorker *w, struct HwcLane *lane){
    size_t done=0;
    for(;;){
        unsigned old=__atomic_fetch_add(&w->claims,HWC_BACK,__ATOMIC_RELAXED);
        unsigned back=old>>16;
        if((old&0xffffu)+back>=w->count) return done;
        size_t i=w->count-1-back;
        HwcManager *m=w->manager;
        HwcTask t=w->tasks[i];
        HwcDecoder *live=&m->instances[t.instance];
        const HwcParams *p=&live->params;
        int len=0;
        /* Both decoder types are position independent per the bundled
           Opus headers. Always use the linked library's actual size. */
        if(w->count>=HWC_WIDE_BATCH && lane->scratch){
            if(p->kind==1) len=opus_decoder_get_size(p->channels);
            else if(p->kind==2 && p->streams==1)
                len=opus_multistream_decoder_get_size(1,p->coupled);
        }
        uint32_t cap=m->layout.output_stride;
        if(len<=0 || len>HWC_STATE_BYTES || cap>sizeof lane->output ||
           t.input_bytes>sizeof lane->input){
            w->results[i]=hwcm_decode_one(m,&t,w->clock,w->context);
            ++done;
            continue;
        }
        HwcDecoder decoder=*live;
        uint8_t *input=hwcm_input(m,t.io);
        memcpy(lane->scratch,live->decoder,len);
        memcpy(lane->input,input,t.input_bytes);
        decoder.decoder=lane->scratch;
        uint64_t start=w->clock?w->clock(w->context):0;
        lane->pending=(int)i+1; /* zero means committed or reclaimed */
        pthread_mutex_unlock(&lane->lock);
        uint32_t bytes;
        uint32_t rc=hwc_decode(&decoder,lane->input,t.input_bytes,lane->output,cap,t.reset,&bytes);
        pthread_mutex_lock(&lane->lock);
        /* Only this thread can set pending. A new batch may already
           have set ready, so leave it intact and restart on cancellation. */
        if(!lane->pending) return done;
        lane->pending=0;
        uint64_t end=w->clock?w->clock(w->context):start;
        memcpy(live->decoder,lane->scratch,len);
        if(bytes) memcpy(input+m->layout.input_stride,lane->output,bytes);
        int64_t duration=end>=start && end-start<=INT64_MAX ? (int64_t)(end-start) : 0;
        w->results[i]=hwc_completion(&t,rc,bytes,duration);
        ++done;
    }
}

static void *hwcw_main(void *arg){
    struct HwcLane *lane=arg;
    HwcWorker *w=lane->owner;
#ifdef SWR_HAVE_NVN
    extern int32_t scePthreadSetprio(pthread_t,int);
    /* Keep the original five priority slots. Extra helpers yield
       priority to gameplay and the output clock. */
    (void)scePthreadSetprio(pthread_self(),lane-w->lanes<5 ? 640 : 695);
#endif
    pthread_mutex_lock(&lane->lock);
    for(;;){
        while(!lane->ready && !lane->stop)
            pthread_cond_wait(&lane->available,&lane->lock);
        if(lane->stop) break;
        lane->ready=0;
        size_t done=hwcw_drain(w,lane);
        __atomic_fetch_add(&hwcw_tasks,done,__ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&lane->lock);
    return NULL;
}

static unsigned hwcw_wanted(size_t count){
    return count<HWC_WIDE_BATCH ? 1 : count<48 ? 3 : count<64 ? 4 :
           count<96 ? 8 : HWC_HELPERS;
}

static HwcCompletion *hwcw_start(void *state,HwcManager *m,
    const HwcTask *tasks,size_t count,HwcClock clock,void *context,size_t *front)
{
    if(count<HWC_MIN_BATCH || count>HWC_MAX_BATCH) return NULL;
    /* Decoder state, including resets, must follow packet order.
       The input and output slots were already checked for aliasing. */
    /* Keep the first pair for immediate ordered publication. Reserve
       a longer prefix only when a decoder is used more than once. */
    size_t split=2;
    uint64_t seen[4]={0};
    for(size_t i=0;i<count;i++){
        unsigned id=tasks[i].instance;
        if(id>=256) return NULL;
        uint64_t bit=UINT64_C(1)<<(id%64);
        if(seen[id/64]&bit){
            if(i>=count/2) return NULL;
            if(i>=split) split=i+1;
        }
        seen[id/64]|=bit;
    }
    HwcWorker *w=state;
    /* Use extra helpers only for wide batches.
       If the other manager is busy, take the remaining capacity
       without waiting or forcing either caller to give up its CPU. */
    unsigned wanted=hwcw_wanted(count);
    if(wanted>w->threads) wanted=w->threads;
    unsigned busy=__atomic_load_n(&hwcw_busy,__ATOMIC_RELAXED);
    do {
        if(busy>=HWC_HELPERS) return NULL;
        w->used=wanted<HWC_HELPERS-busy ? wanted : HWC_HELPERS-busy;
    } while(!__atomic_compare_exchange_n(&hwcw_busy,&busy,busy+w->used,0,
                                          __ATOMIC_RELAXED,__ATOMIC_RELAXED));

    w->manager=m;
    w->tasks=tasks;
    w->clock=clock;
    w->context=context;
    w->count=(unsigned)count;
    *front=split;
    __atomic_store_n(&w->claims,(unsigned)split,__ATOMIC_RELAXED);
    for(unsigned i=0;i<w->used;i++){
        struct HwcLane *lane=&w->lanes[i];
        /* A cancelled decode may still be returning to its wait loop.
           Dispatch the remaining lanes without waiting for that one. */
        if(pthread_mutex_trylock(&lane->lock)) continue;
        lane->ready=1;
        pthread_cond_signal(&lane->available);
        pthread_mutex_unlock(&lane->lock);
    }
    return w->results;
}

/* Enter with the lane locked. Disarm both a delayed wake and a
   pending scratch result before releasing any borrowed storage. */
static void hwcw_collect(HwcWorker *w,struct HwcLane *lane){
    lane->ready=0;
    int redo=lane->pending;
    lane->pending=0;
    pthread_mutex_unlock(&lane->lock);
    if(redo)
        w->results[redo-1]=hwcm_decode_one(w->manager,&w->tasks[redo-1],
                                           w->clock,w->context);
}

static void hwcw_finish(void *state){
    HwcWorker *w=state;
    /* Recover pending packets while other helpers are committing.
       Join every busy lane before returning, even on publish failure. */
    struct HwcLane *waiting[HWC_HELPERS];
    unsigned count=0;
    for(unsigned i=0;i<w->used;i++){
        struct HwcLane *lane=&w->lanes[i];
        if(pthread_mutex_trylock(&lane->lock)) waiting[count++]=lane;
        else hwcw_collect(w,lane);
    }
    for(unsigned i=0;i<count;i++){
        pthread_mutex_lock(&waiting[i]->lock);
        hwcw_collect(w,waiting[i]);
    }
    __atomic_fetch_sub(&hwcw_busy,w->used,__ATOMIC_RELAXED);
    w->used=0;
}

/* Partial provisioning keeps the helpers that did start. Zero leaves
   the manager on the serial path. No allocations occur in a batch. */
static HwcParallel *hwcw_open(size_t capacity){
    if(__atomic_fetch_add(&hwcw_active,1,__ATOMIC_RELAXED)>=2) goto release;
    HwcWorker *w=calloc(1,sizeof *w);
    if(!w) goto release;
    w->parallel=(HwcParallel){hwcw_start,hwcw_claim,hwcw_finish,w};
    pthread_attr_t attr;
    if(pthread_attr_init(&attr)) goto destroy;
    if(!pthread_attr_setstacksize(&attr,512u*1024u)){
        for(unsigned i=0;i<hwcw_wanted(capacity);i++){
            struct HwcLane *l=&w->lanes[i];
            l->owner=w;
            if(pthread_mutex_init(&l->lock,NULL)) break;
            if(pthread_cond_init(&l->available,NULL)){
                pthread_mutex_destroy(&l->lock);
                break;
            }
            if(pthread_create(&l->thread,&attr,hwcw_main,l)){
                pthread_cond_destroy(&l->available);
                pthread_mutex_destroy(&l->lock);
                break;
            }
            if(capacity>=HWC_WIDE_BATCH) l->scratch=malloc(HWC_STATE_BYTES);
            ++w->threads;
        }
    }
    pthread_attr_destroy(&attr);
    if(w->threads) return &w->parallel;
destroy:
    free(w);
release:
    __atomic_fetch_sub(&hwcw_active,1,__ATOMIC_RELAXED);
    return NULL;
}

static void hwcw_close(HwcParallel *parallel){
    if(!parallel) return;
    HwcWorker *w=parallel->state;
    for(unsigned i=0;i<w->threads;i++){
        struct HwcLane *l=&w->lanes[i];
        pthread_mutex_lock(&l->lock);
        l->stop=1;
        pthread_cond_signal(&l->available);
        pthread_mutex_unlock(&l->lock);
        pthread_join(l->thread,NULL);
        free(l->scratch);
        pthread_cond_destroy(&l->available);
        pthread_mutex_destroy(&l->lock);
    }
    free(w);
    __atomic_fetch_sub(&hwcw_active,1,__ATOMIC_RELAXED);
}
#endif
