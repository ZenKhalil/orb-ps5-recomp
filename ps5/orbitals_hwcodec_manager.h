/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef ORBITALS_HWCODEC_MANAGER_H
#define ORBITALS_HWCODEC_MANAGER_H

#include "orbitals_hwcodec.h"

/* Manager calls must be serialized by the owning IPC service.
 * Guest memory must remain mapped for the manager's lifetime. */

typedef struct {
    uint32_t occupied, slot, instance;
} HwcLease;

typedef struct {
    HwcLayout layout;
    HwcDecoder *instances;
    HwcLease *leases;
    uint32_t *slot_io;
    uint8_t *seen;
    uint8_t *process;
    uint8_t *ring;

    uint32_t producer, consumer, outstanding;
    uint16_t tag;
    int faulted;
} HwcManager;

typedef void (*HwcNotify)(void *);
typedef uint64_t (*HwcClock)(void *);

static inline uint32_t *hwcm_producer(HwcManager *m){
    return (uint32_t *)(m->ring+4);
}

static inline uint32_t *hwcm_consumer(HwcManager *m){
    return (uint32_t *)(m->ring+0x44);
}

static inline uint8_t *hwcm_input(
    HwcManager *m,uint32_t io)
{
    uint64_t stride=(uint64_t)m->layout.input_stride+
                    m->layout.output_stride;

    return m->process+m->layout.io_offset+io*stride;
}

static inline void hwcm_close(HwcManager *m){
    if(m->instances){
        for(uint32_t i=0;i<m->layout.instance_count;i++)
            hwc_decoder_close(&m->instances[i]);
    }

    free(m->instances);
    free(m->leases);
    free(m->slot_io);
    free(m->seen);

    memset(m,0,sizeof *m);
}

static inline uint32_t hwcm_open(
    HwcManager *m,const HwcLayout *layout,
    uint8_t *process,uint64_t guest_address,
    uint64_t transfer_size,uint64_t process_size,
    uint64_t properties,uint16_t tag)
{
    if(m->instances || !tag || !process ||
       ((uintptr_t)process&63))
        return HWC_INVALID_ARGUMENT;

    uint32_t rc=hwc_validate_layout(
        layout,transfer_size,guest_address,
        process_size,properties);

    if(rc) return rc;

    HwcManager next={0};

    next.layout=*layout;
    next.process=process;
    next.ring=process+layout->completion_offset;
    next.tag=tag;

    if(__atomic_load_n(hwcm_consumer(&next),
                       __ATOMIC_ACQUIRE)!=0)
        return HWC_INVALID_ARGUMENT;

    next.instances=calloc(
        layout->instance_count,sizeof(HwcDecoder));

    next.leases=calloc(
        layout->io_count,sizeof(HwcLease));

    next.slot_io=calloc(
        (size_t)layout->io_count+1,sizeof(uint32_t));

    next.seen=calloc(layout->io_count,1);

    if(!next.instances || !next.leases ||
       !next.slot_io || !next.seen){
        hwcm_close(&next);
        return HWC_ALLOC_FAILED;
    }

    /* Leave the guest-owned consumer cache line intact. */
    memset(next.ring,0,64);
    memset(next.ring+0x80,0,
           ((size_t)layout->io_count+1)*sizeof(HwcCompletion));

    __atomic_store_n(hwcm_producer(&next),0,__ATOMIC_RELEASE);

    *m=next;
    return 0;
}

static inline uint32_t hwcm_reclaim(HwcManager *m){
    if(!m->instances || m->faulted)
        return HWC_INVALID_STATE;

    uint32_t capacity=m->layout.io_count+1;

    uint32_t consumer=__atomic_load_n(
        hwcm_consumer(m),__ATOMIC_ACQUIRE);

    uint32_t producer=__atomic_load_n(
        hwcm_producer(m),__ATOMIC_ACQUIRE);

    if(consumer>=capacity || producer!=m->producer)
        return HWC_INVALID_ARGUMENT;

    uint32_t consumed=
        (consumer+capacity-m->consumer)%capacity;

    if(consumed>m->outstanding)
        return HWC_INVALID_ARGUMENT;

    /* Validate before releasing any leases. */
    for(uint32_t i=0;i<consumed;i++){
        uint32_t slot=(m->consumer+i)%capacity;
        uint32_t io=m->slot_io[slot];

        if(io>=m->layout.io_count ||
           !m->leases[io].occupied ||
           m->leases[io].slot!=slot)
            return HWC_INVALID_STATE;
    }

    for(uint32_t i=0;i<consumed;i++){
        uint32_t slot=(m->consumer+i)%capacity;
        uint32_t io=m->slot_io[slot];

        memset(&m->leases[io],0,sizeof(HwcLease));
    }

    m->consumer=consumer;
    m->outstanding-=consumed;

    return 0;
}

static inline uint32_t hwcm_initialize(
    HwcManager *m,uint32_t id,
    const void *parameters,size_t size)
{
    if(!m->instances || m->faulted)
        return HWC_INVALID_STATE;

    if(id>=m->layout.instance_count ||
       m->instances[id].decoder)
        return HWC_INVALID_ARGUMENT;

    HwcDecoder d={0};
    uint32_t rc=hwc_parse(&d,parameters,size);

    if(rc) return rc;

    rc=hwc_decoder_init(
        &d,m->layout.instance_stride,
        m->layout.output_stride);

    if(rc) return rc;

    m->instances[id]=d;
    return 0;
}

static inline uint32_t hwcm_finalize(
    HwcManager *m,uint32_t id)
{
    uint32_t rc=hwcm_reclaim(m);
    if(rc) return rc;

    if(id>=m->layout.instance_count ||
       !m->instances[id].decoder)
        return HWC_INVALID_ARGUMENT;

    for(uint32_t i=0;i<m->layout.io_count;i++){
        if(m->leases[i].occupied &&
           m->leases[i].instance==id)
            return HWC_QUEUE_FULL;
    }

    hwc_decoder_close(&m->instances[id]);
    return 0;
}

static inline HwcCompletion hwcm_decode_one(
    HwcManager *m,const HwcTask *t,HwcClock clock_ns,void *context)
{
    uint8_t *input=hwcm_input(m,t->io);

    int16_t *output=(int16_t *)(
        input+m->layout.input_stride);

    uint32_t output_bytes=0;

    uint64_t start=clock_ns?clock_ns(context):0;

    uint32_t result=hwc_decode(
        &m->instances[t->instance],
        input,t->input_bytes,
        output,m->layout.output_stride,
        t->reset,&output_bytes);

    uint64_t end=clock_ns?clock_ns(context):start;

    int64_t duration=end>=start &&
        end-start<=INT64_MAX
        ? (int64_t)(end-start) : 0;

    return hwc_completion(t,result,output_bytes,duration);
}

/* The caller owns publication and notifications. A helper may only
   process a disjoint suffix of a previously validated batch. */
typedef struct {
    HwcCompletion *(*start)(void *,HwcManager *,const HwcTask *,size_t,HwcClock,void *,size_t *);
    int (*claim)(void *);
    void (*finish)(void *);
    void *state;
} HwcParallel;

static inline uint32_t hwcm_run(
    HwcManager *m,const HwcTask *tasks,size_t count,
    HwcNotify notify,HwcClock clock_ns,void *context, HwcParallel *parallel)
{
    uint32_t rc=hwcm_reclaim(m);
    if(rc) return rc;

    if(count>m->layout.io_count-m->outstanding)
        return HWC_QUEUE_FULL;

    if(count && !tasks)
        return HWC_INVALID_ARGUMENT;

    memset(m->seen,0,m->layout.io_count);

    /* Reject invalid batches before decoding any packets. */
    for(size_t i=0;i<count;i++){
        const HwcTask *t=&tasks[i];

        if(t->tag!=m->tag ||
           t->instance>=m->layout.instance_count ||
           !m->instances[t->instance].decoder ||
           t->io>=m->layout.io_count ||
           t->input_bytes>m->layout.input_stride ||
           t->reset>1 || t->notify>1 || t->reserved)
            return HWC_INVALID_ARGUMENT;

        if(m->leases[t->io].occupied ||
           m->seen[t->io])
            return HWC_QUEUE_FULL;

        m->seen[t->io]=1;
    }

    size_t front=count;
    HwcCompletion *results=parallel ? parallel->start(
        parallel->state,m,tasks,count,clock_ns,context,&front) : NULL;
    int running=results!=NULL;
    uint32_t capacity=m->layout.io_count+1;

    for(size_t i=0;i<count;i++){
        const HwcTask *t=&tasks[i];
        /* The caller can keep publishing from the front until it
           encounters a slot already claimed from the back. */
        if(running && i>=front && !parallel->claim(parallel->state)){
            parallel->finish(parallel->state);
            running=0;
        }
        HwcCompletion completion=results && !running
            ? results[i] : hwcm_decode_one(m,t,clock_ns,context);

        uint32_t current=m->producer;
        uint32_t next=(current+1)%capacity;

        memcpy(m->ring+0x80+
               (size_t)current*sizeof(HwcCompletion),
               &completion,sizeof completion);

        /* Publish PCM and completion before advancing producer. */
        uint32_t expected=current;

        if(!__atomic_compare_exchange_n(
            hwcm_producer(m),&expected,next,0,
            __ATOMIC_RELEASE,__ATOMIC_RELAXED)){
            if(running) parallel->finish(parallel->state);
            m->faulted=1;
            if(notify) notify(context);
            return HWC_INVALID_STATE;
        }

        m->leases[t->io]=(HwcLease){
            1,current,t->instance
        };

        m->slot_io[current]=t->io;
        m->producer=next;
        m->outstanding++;

        if(t->notify && notify)
            notify(context);
    }

    if(running) parallel->finish(parallel->state);
    return 0;
}

static inline uint32_t hwcm_execute(
    HwcManager *m,const HwcTask *tasks,size_t count,
    HwcNotify notify,HwcClock clock_ns,void *context)
{
    return hwcm_run(m,tasks,count,notify,clock_ns,context,NULL);
}

#endif
