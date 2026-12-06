/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Switch 2 hardware audio codec protocol.
 * Wire format and guest work-buffer requirements informed by the
 * Eden/Lichii hardware audio codec implementation (2026).
 * Decoder state is owned by the host, not guest shared memory.
 */
#ifndef ORBITALS_HWCODEC_H
#define ORBITALS_HWCODEC_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "orbitals_opus_abi.h"

typedef struct {
    uint64_t kind;
    int32_t rate, channels;
    int64_t duration;
    int32_t streams, coupled;
    uint8_t mapping[256];
} HwcParams;

typedef struct {
    uint32_t version;
    uint32_t manager_size, manager_offset;
    uint32_t instances_size, instances_offset;
    uint32_t transfer_queue_size, transfer_queue_offset, transfer_size;
    uint32_t io_size, io_offset;
    uint32_t completion_size, completion_offset, process_size;
    uint32_t instance_stride, instance_count;
    uint32_t input_stride, output_stride, io_count;
    uint32_t reserved[6];
} HwcLayout;

typedef struct {
    uint16_t tag, instance, io, sequence;
    uint32_t input_bytes;
    uint8_t reset, notify;
    uint16_t reserved;
} HwcTask;

typedef struct {
    uint16_t tag, instance, io, sequence;
    int64_t duration_ns;
    uint32_t output_bytes, result;
    uint8_t reserved[40];
} HwcCompletion;

_Static_assert(sizeof(HwcParams)==0x120, "decoder parameters");
_Static_assert(sizeof(HwcLayout)==0x60, "shared memory layout");
_Static_assert(offsetof(HwcLayout,completion_offset)==0x2c,"completion offset");
_Static_assert(offsetof(HwcLayout,instance_stride)==0x34,"instance stride");
_Static_assert(sizeof(HwcTask)==0x10,"task size");
_Static_assert(sizeof(HwcCompletion)==0x40,"completion size");
_Static_assert(offsetof(HwcCompletion,result)==0x14,"completion result");

enum {
    HWC_INVALID_ARGUMENT = 153 | (900 << 9),
    HWC_INVALID_ADDRESS  = 153 | (42 << 9),
    HWC_INVALID_REVISION = 153 | (1537 << 9),
    HWC_NOT_SUPPORTED    = 153 | (513 << 9),
    HWC_QUEUE_FULL       = 153 | (8 << 9),
    HWC_BAD_ARG          = 111 | (2 << 9),
    HWC_SMALL_BUFFER     = 111 | (3 << 9),
    HWC_INTERNAL_ERROR   = 111 | (4 << 9),
    HWC_UNIMPLEMENTED    = 111 | (5 << 9),
    HWC_INVALID_STATE    = 111 | (6 << 9),
    HWC_ALLOC_FAILED     = 111 | (7 << 9),
    HWC_SMALL_INPUT      = 111 | (8 << 9),
    HWC_INVALID_PACKET   = 111 | (17 << 9),
    HWC_INVALID_RATE     = 111 | (1001 << 9),
    HWC_INVALID_CHANNELS = 111 | (1002 << 9)
};

typedef struct {
    HwcParams params;
    uint32_t frame_samples;
    uint32_t guest_bytes;
    void *decoder;
} HwcDecoder;

static inline uint64_t hwc_align(uint64_t n, uint64_t alignment){
    return (n+alignment-1)&~(alignment-1);
}

static inline uint32_t hwc_opus_error(int error){
    switch(error){
        case -1: return HWC_BAD_ARG;
        case -2: return HWC_SMALL_BUFFER;
        case -3: return HWC_INTERNAL_ERROR;
        case -4: return HWC_INVALID_PACKET;
        case -5: return HWC_UNIMPLEMENTED;
        case -6: return HWC_INVALID_STATE;
        case -7: return HWC_ALLOC_FAILED;
        default: return HWC_INTERNAL_ERROR;
    }
}

static inline uint32_t hwc_parse(
    HwcDecoder *d,const void *data,size_t size)
{
    if(!d || !data || size!=sizeof(HwcParams))
        return HWC_INVALID_ARGUMENT;

    HwcParams p;
    memcpy(&p,data,sizeof p);

    if(!p.kind) return HWC_NOT_SUPPORTED;
    if(p.kind!=1 && p.kind!=2)
        return HWC_INVALID_ARGUMENT;

    if(p.rate!=8000 && p.rate!=12000 &&
       p.rate!=16000 && p.rate!=24000 && p.rate!=48000)
        return HWC_INVALID_RATE;

    if(p.channels<1 || p.channels>(p.kind==1?2:255))
        return HWC_INVALID_CHANNELS;

    int64_t us=p.duration/1000;
    if(us!=2500 && us!=5000 && us!=10000 && us!=20000)
        return HWC_INVALID_ARGUMENT;

    uint64_t work;

    if(p.kind==1){
        work=24+(p.channels==1?18468:27236);
    } else {
        if(p.streams<1 || p.streams>255 ||
           p.coupled<0 || p.coupled>p.streams ||
           p.streams+p.coupled>p.channels)
            return HWC_BAD_ARG;

        for(int i=0;i<p.channels;i++){
            if(p.mapping[i]!=255 &&
               p.mapping[i]>=p.streams+p.coupled)
                return HWC_BAD_ARG;
        }

        work=24+272+
             (uint64_t)p.coupled*27240+
             (uint64_t)(p.streams-p.coupled)*18472;
    }

    memset(d,0,sizeof *d);
    d->params=p;
    d->frame_samples=(uint32_t)(
        ((uint64_t)p.rate*p.duration+999999999)/1000000000);

    d->guest_bytes=(uint32_t)(320+hwc_align(work,64));

    return 0;
}

static inline uint32_t hwc_decoder_init(
    HwcDecoder *d,uint32_t instance_stride,uint32_t output_stride)
{
    if(d->decoder) return HWC_INVALID_STATE;

    if(!d->guest_bytes ||
       instance_stride<d->guest_bytes ||
       output_stride<hwc_align(
           (uint64_t)d->frame_samples*d->params.channels*2,64))
        return HWC_SMALL_BUFFER;

    HwcParams *p=&d->params;
    int err=0;

    d->decoder=p->kind==1
        ? (void*)opus_decoder_create(
              p->rate,p->channels,&err)
        : (void*)opus_multistream_decoder_create(
              p->rate,p->channels,p->streams,
              p->coupled,p->mapping,&err);

    if(err || !d->decoder){
        if(d->decoder){
            if(p->kind==1)
                opus_decoder_destroy(d->decoder);
            else
                opus_multistream_decoder_destroy(d->decoder);
        }
        d->decoder=NULL;
        return err ? hwc_opus_error(err) : HWC_ALLOC_FAILED;
    }

    return 0;
}

static inline void hwc_decoder_close(HwcDecoder *d){
    if(d->decoder){
        if(d->params.kind==1)
            opus_decoder_destroy(d->decoder);
        else
            opus_multistream_decoder_destroy(d->decoder);
    }
    memset(d,0,sizeof *d);
}

static inline uint32_t hwc_decode(
    HwcDecoder *d,const uint8_t *packet,size_t input_bytes,
    int16_t *pcm,size_t capacity_bytes,int reset,
    uint32_t *output_bytes)
{
    *output_bytes=0;

    if(!d->decoder) return HWC_INVALID_STATE;
    if(!packet || input_bytes<8) return HWC_SMALL_INPUT;

    uint32_t size=
        (uint32_t)packet[0]<<24 |
        (uint32_t)packet[1]<<16 |
        (uint32_t)packet[2]<<8 |
        packet[3];

    if(!size) return HWC_INVALID_PACKET;

    if(size>INT32_MAX || size>input_bytes-8)
        return HWC_SMALL_BUFFER;

    size_t frames=capacity_bytes/(2u*d->params.channels);

    if(frames>d->frame_samples)
        frames=d->frame_samples;

    if(!pcm || !frames || ((uintptr_t)pcm&1))
        return HWC_SMALL_BUFFER;

    if(reset){
        int err=d->params.kind==1
            ? opus_decoder_ctl(d->decoder,OPUS_RESET_STATE)
            : opus_multistream_decoder_ctl(d->decoder,OPUS_RESET_STATE);

        if(err) return hwc_opus_error(err);
    }

    int samples=d->params.kind==1
        ? opus_decode(
              d->decoder,packet+8,size,pcm,(int)frames,0)
        : opus_multistream_decode(
              d->decoder,packet+8,size,pcm,(int)frames,0);

    if(samples<0) return hwc_opus_error(samples);
    if((size_t)samples>frames) return HWC_INTERNAL_ERROR;

    *output_bytes=(uint32_t)samples*d->params.channels*2;

    return 0;
}

static inline uint32_t hwc_manager_size(uint32_t count){
    if(!count || count>65536) return 0;
    return (uint32_t)hwc_align(64+(uint64_t)count*16,64);
}

static inline int hwc_contains(
    uint64_t total,uint64_t offset,uint64_t size)
{
    return offset<=total && size<=total-offset;
}

static inline int hwc_overlap(
    uint64_t a,uint64_t as,uint64_t b,uint64_t bs)
{
    return a<=b ? b-a<as : a-b<bs;
}

static inline uint32_t hwc_validate_layout(
    const HwcLayout *l,uint64_t transfer_size,
    uint64_t process_address,uint64_t process_size,
    uint64_t properties)
{
    if(l->version!=1) return HWC_INVALID_REVISION;

    for(unsigned i=0;i<6;i++)
        if(l->reserved[i]) return HWC_INVALID_ARGUMENT;

    if(!(properties&7) ||
       !l->instance_count || l->instance_count>65536 ||
       !l->instance_stride || l->instance_stride%64 ||
       l->input_stride<0x600 || l->input_stride%64 ||
       !l->output_stride || l->output_stride%64)
        return HWC_INVALID_ARGUMENT;

    uint32_t manager_bytes=hwc_manager_size(l->io_count);
    if(!manager_bytes) return HWC_INVALID_ARGUMENT;

    if(!transfer_size || transfer_size%4096 ||
       !process_size || process_size%4096 ||
       process_address%4096 ||
       process_size>UINT64_MAX-process_address ||
       l->transfer_size>transfer_size ||
       l->process_size>process_size ||
       l->transfer_size%4096 || l->process_size%4096)
        return HWC_INVALID_ADDRESS;

    uint64_t queue=hwc_align(
        0xc0+(uint64_t)l->io_count*64,4096);

    if(l->manager_size<manager_bytes ||
       l->instances_size<
           (uint64_t)l->instance_count*l->instance_stride ||
       l->io_size<
           (uint64_t)l->io_count*
           ((uint64_t)l->input_stride+l->output_stride) ||
       l->transfer_queue_size<queue ||
       l->completion_size<queue)
        return HWC_SMALL_BUFFER;

    const uint32_t offsets[3]={
        l->manager_offset,l->instances_offset,
        l->transfer_queue_offset
    };

    const uint32_t sizes[3]={
        l->manager_size,l->instances_size,
        l->transfer_queue_size
    };

    for(unsigned i=0;i<3;i++){
        if(offsets[i]%(i==2?4096:64) ||
           !hwc_contains(l->transfer_size,offsets[i],sizes[i]))
            return HWC_INVALID_ADDRESS;

        for(unsigned j=0;j<i;j++)
            if(hwc_overlap(offsets[i],sizes[i],offsets[j],sizes[j]))
                return HWC_INVALID_ADDRESS;
    }

    if(l->io_offset%64 || l->completion_offset%4096 ||
       !hwc_contains(l->process_size,l->io_offset,l->io_size) ||
       !hwc_contains(l->process_size,l->completion_offset,l->completion_size) ||
       hwc_overlap(l->io_offset,l->io_size,
                   l->completion_offset,l->completion_size))
        return HWC_INVALID_ADDRESS;

    return 0;
}

static inline HwcCompletion hwc_completion(
    const HwcTask *task,uint32_t result,
    uint32_t bytes,int64_t duration_ns)
{
    HwcCompletion c={0};

    c.tag=task->tag;
    c.instance=task->instance;
    c.io=task->io;
    c.sequence=task->sequence;
    c.duration_ns=duration_ns>0?duration_ns:0;
    c.result=result;
    c.output_bytes=result?0:bytes;

    return c;
}

#endif
