/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_HWCODEC_WORKER_H
#define ORBITALS_HWCODEC_WORKER_H

#include <pthread.h>
#include "orbitals_hwcodec_manager.h"

/* One helper per busy manager, at most two across the runtime.
   Keep the service thread working on the front half so the first
   completions need not wait for a thread wake or a whole batch. */
enum { HWC_MIN_BATCH=8, HWC_MAX_BATCH=256 };
typedef struct {
    HwcParallel parallel;
    pthread_t thread;
    pthread_mutex_t lock;
    pthread_cond_t changed;
    HwcManager *manager;
    const HwcTask *tasks;
    size_t count, next;
    HwcClock clock;
    void *context;
    int ready, stop;
    HwcCompletion results[HWC_MAX_BATCH/2];
} HwcWorker;

static unsigned hwcw_active;
static uint64_t hwcw_tasks;

/* One claim per independent decoder. If the helper wakes late or loses
   its CPU, the caller can still finish all unclaimed packets. The
   mutex provides publication and a completion barrier, so only the
   index itself needs atomic arbitration inside the batch. */
static size_t hwcw_drain(HwcWorker *w){
    size_t done=0;
    for(;;){
        size_t i=__atomic_fetch_add(&w->next,1,__ATOMIC_RELAXED);
        if(i>=w->count) return done;
        w->results[i]=hwcm_decode_one(
            w->manager,w->tasks+i,w->clock,w->context);
        ++done;
    }
}

static void *hwcw_main(void *arg){
    HwcWorker *w=arg;
#ifdef SWR_HAVE_NVN
    extern int32_t scePthreadSetprio(pthread_t,int);
    (void)scePthreadSetprio(pthread_self(),640);
#endif
    pthread_mutex_lock(&w->lock);
    for(;;){
        while(!w->ready && !w->stop)
            pthread_cond_wait(&w->changed,&w->lock);
        if(w->stop) break;
        size_t done=hwcw_drain(w);
        __atomic_fetch_add(&hwcw_tasks,done,__ATOMIC_RELAXED);
        w->ready=0;
    }
    pthread_mutex_unlock(&w->lock);
    return NULL;
}

static HwcCompletion *hwcw_start(void *state,HwcManager *m,
    const HwcTask *tasks,size_t count,HwcClock clock,void *context)
{
    if(count<HWC_MIN_BATCH || count>HWC_MAX_BATCH) return NULL;
    /* Decoder state, including resets, must follow packet order.
       The input and output slots were already checked for aliasing. */
    size_t split=count/2;
    uint64_t seen[4]={0};
    for(size_t i=0;i<count;i++){
        unsigned id=tasks[i].instance;
        if(id>=256) return NULL;
        uint64_t bit=UINT64_C(1)<<(id%64);
        if(i>=split && (seen[id/64]&bit)) return NULL;
        seen[id/64]|=bit;
    }
    HwcWorker *w=state;
    pthread_mutex_lock(&w->lock);
    w->manager=m;
    w->tasks=tasks+split;
    w->count=count-split;
    __atomic_store_n(&w->next,0,__ATOMIC_RELAXED);
    w->ready=1;
    w->clock=clock;
    w->context=context;
    pthread_cond_signal(&w->changed);
    pthread_mutex_unlock(&w->lock);
    return w->results;
}

static void hwcw_finish(void *state){
    HwcWorker *w=state;
    hwcw_drain(w);
    /* If a claim is still in flight, its owner holds this lock.
       Cancel any unclaimed wake before the descriptors are reused. */
    pthread_mutex_lock(&w->lock);
    w->ready=0;
    pthread_mutex_unlock(&w->lock);
}

/* Failure to provision the optional helper leaves serial decoding intact. */
static HwcParallel *hwcw_open(void){
    if(__atomic_fetch_add(&hwcw_active,1,__ATOMIC_RELAXED)>=2) goto release;
    HwcWorker *w=calloc(1,sizeof *w);
    if(!w) goto release;
    w->parallel=(HwcParallel){hwcw_start,hwcw_finish,w};
    if(pthread_mutex_init(&w->lock,NULL)) goto destroy;
    if(pthread_cond_init(&w->changed,NULL)) goto mutex;
    pthread_attr_t attr;
    if(pthread_attr_init(&attr)) goto cond;
    int failed=pthread_attr_setstacksize(&attr,512u*1024u) ||
               pthread_create(&w->thread,&attr,hwcw_main,w);
    pthread_attr_destroy(&attr);
    if(!failed) return &w->parallel;
cond:
    pthread_cond_destroy(&w->changed);
mutex:
    pthread_mutex_destroy(&w->lock);
destroy:
    free(w);
release:
    __atomic_fetch_sub(&hwcw_active,1,__ATOMIC_RELAXED);
    return NULL;
}

static void hwcw_close(HwcParallel *parallel){
    if(!parallel) return;
    HwcWorker *w=parallel->state;
    pthread_mutex_lock(&w->lock);
    w->stop=1;
    pthread_cond_signal(&w->changed);
    pthread_mutex_unlock(&w->lock);
    pthread_join(w->thread,NULL);
    pthread_cond_destroy(&w->changed);
    pthread_mutex_destroy(&w->lock);
    free(w);
    __atomic_fetch_sub(&hwcw_active,1,__ATOMIC_RELAXED);
}
#endif
