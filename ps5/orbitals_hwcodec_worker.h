/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_HWCODEC_WORKER_H
#define ORBITALS_HWCODEC_WORKER_H

#include <pthread.h>
#include "orbitals_hwcodec_manager.h"

/* Up to two managers can own workers. Limit running helpers across
   both managers so a second batch cannot double the CPU demand. */
enum { HWC_MIN_BATCH=8, HWC_MAX_BATCH=256, HWC_HELPERS=5 };
typedef struct HwcWorker {
    HwcParallel parallel;
    struct HwcLane {
        struct HwcWorker *owner;
        pthread_t thread;
        pthread_mutex_t lock;
        pthread_cond_t available;
        int ready, stop;
    } lanes[HWC_HELPERS];
    unsigned threads, used;
    HwcManager *manager;
    const HwcTask *tasks;
    unsigned claims, count;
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

static size_t hwcw_drain(HwcWorker *w){
    size_t done=0;
    for(;;){
        unsigned old=__atomic_fetch_add(&w->claims,HWC_BACK,__ATOMIC_RELAXED);
        unsigned back=old>>16;
        if((old&0xffffu)+back>=w->count) return done;
        size_t i=w->count-1-back;
        w->results[i]=hwcm_decode_one(
            w->manager,w->tasks+i,w->clock,w->context);
        ++done;
    }
}

static void *hwcw_main(void *arg){
    struct HwcLane *lane=arg;
    HwcWorker *w=lane->owner;
#ifdef SWR_HAVE_NVN
    extern int32_t scePthreadSetprio(pthread_t,int);
    (void)scePthreadSetprio(pthread_self(),640);
#endif
    pthread_mutex_lock(&lane->lock);
    for(;;){
        while(!lane->ready && !lane->stop)
            pthread_cond_wait(&lane->available,&lane->lock);
        if(lane->stop) break;
        size_t done=hwcw_drain(w);
        __atomic_fetch_add(&hwcw_tasks,done,__ATOMIC_RELAXED);
        lane->ready=0;
    }
    pthread_mutex_unlock(&lane->lock);
    return NULL;
}

static HwcCompletion *hwcw_start(void *state,HwcManager *m,
    const HwcTask *tasks,size_t count,HwcClock clock,void *context,size_t *front)
{
    if(count<HWC_MIN_BATCH || count>HWC_MAX_BATCH) return NULL;
    /* Decoder state, including resets, must follow packet order.
       The input and output slots were already checked for aliasing. */
    size_t split=4;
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
    /* Wake one helper for a small batch, then one per ~16 voices.
       If the other manager is busy, take the remaining capacity
       without waiting or forcing either caller to give up its CPU. */
    unsigned wanted=count<32 ? 1 : count<48 ? 2 : count<64 ? 3 :
                    count<96 ? 4 : HWC_HELPERS;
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
        pthread_mutex_lock(&lane->lock);
        lane->ready=1;
        pthread_cond_signal(&lane->available);
        pthread_mutex_unlock(&lane->lock);
    }
    return w->results;
}

static void hwcw_finish(void *state){
    HwcWorker *w=state;
    /* Each helper holds its own mutex while touching the descriptors
       or PCM. Acquire it to join work in flight or cancel a late wake
       before the caller reuses storage, including on publish failure. */
    for(unsigned i=0;i<w->used;i++){
        struct HwcLane *lane=&w->lanes[i];
        pthread_mutex_lock(&lane->lock);
        lane->ready=0;
        pthread_mutex_unlock(&lane->lock);
    }
    __atomic_fetch_sub(&hwcw_busy,w->used,__ATOMIC_RELAXED);
    w->used=0;
}

/* Partial provisioning keeps the helpers that did start. Zero leaves
   the manager on the serial path. No allocations occur in a batch. */
static HwcParallel *hwcw_open(void){
    if(__atomic_fetch_add(&hwcw_active,1,__ATOMIC_RELAXED)>=2) goto release;
    HwcWorker *w=calloc(1,sizeof *w);
    if(!w) goto release;
    w->parallel=(HwcParallel){hwcw_start,hwcw_claim,hwcw_finish,w};
    pthread_attr_t attr;
    if(pthread_attr_init(&attr)) goto destroy;
    if(!pthread_attr_setstacksize(&attr,512u*1024u)){
        for(unsigned i=0;i<HWC_HELPERS;i++){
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
        pthread_cond_destroy(&l->available);
        pthread_mutex_destroy(&l->lock);
    }
    free(w);
    __atomic_fetch_sub(&hwcw_active,1,__ATOMIC_RELAXED);
}
#endif
