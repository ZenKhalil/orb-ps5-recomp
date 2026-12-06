"""Exercise hardware codec batch execution and completion ownership."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_audio_hwcodec_manager(tmp_path):
    cc = shutil.which("cc")

    if os.name != "posix" or not cc:
        pytest.skip("POSIX compiler and libopus-dev required")

    harness = tmp_path / "manager.c"

    harness.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include "orbitals_hwcodec_manager.h"

static _Alignas(64) uint8_t memory[0x7000];
static unsigned notifications;
static uint64_t ticks;

static void notify(void *context){
    HwcManager *m=context;

    assert(__atomic_load_n(
        hwcm_producer(m),__ATOMIC_ACQUIRE)<5);

    notifications++;
}

static uint64_t clock_ns(void *context){
    ticks+=1000;
    return ticks;
}

int main(void){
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

    HwcManager m={0};

    assert(!hwcm_open(
        &m,&layout,memory,0x100000,
        0x12000,sizeof memory,1,9));

    HwcParams params={
        .kind=1,
        .rate=48000,
        .channels=2,
        .duration=20000000
    };

    assert(!hwcm_initialize(
        &m,0,&params,sizeof params));

    assert(!hwcm_initialize(
        &m,1,&params,sizeof params));

    assert(hwcm_initialize(
        &m,0,&params,sizeof params)==HWC_INVALID_ARGUMENT);

    int err;
    OpusEncoder *encoder=opus_encoder_create(
        48000,2,OPUS_APPLICATION_AUDIO,&err);

    assert(encoder && err==OPUS_OK);

    int16_t input[1920], expected[1920];
    uint8_t packet[1536]={0};

    for(int i=0;i<1920;i++)
        input[i]=(i*71)%18000-9000;

    int size=opus_encode(
        encoder,input,960,packet+8,sizeof(packet)-8);

    assert(size>0);

    packet[0]=(uint8_t)(size>>24);
    packet[1]=(uint8_t)(size>>16);
    packet[2]=(uint8_t)(size>>8);
    packet[3]=(uint8_t)size;

    opus_encoder_destroy(encoder);

    OpusDecoder *reference=opus_decoder_create(
        48000,2,&err);

    assert(reference && err==OPUS_OK);

    assert(opus_decode(
        reference,packet+8,size,expected,960,0)==960);

    opus_decoder_destroy(reference);

    HwcTask tasks[4]={0};

    for(unsigned i=0;i<4;i++){
        tasks[i].tag=9;
        tasks[i].instance=i%2;
        tasks[i].io=i;
        tasks[i].input_bytes=size+8;
        tasks[i].reset=1;
        tasks[i].notify=i%2;
    }

    /* Invalid batches must not partially execute. */
    HwcTask invalid[2]={tasks[0],tasks[0]};

    assert(hwcm_execute(
        &m,invalid,2,notify,clock_ns,&m)==HWC_QUEUE_FULL);

    assert(!m.producer && !m.outstanding);

    invalid[1]=tasks[1];
    invalid[1].tag=10;

    assert(hwcm_execute(
        &m,invalid,2,notify,clock_ns,&m)==HWC_INVALID_ARGUMENT);

    assert(!m.producer && !notifications);

    for(unsigned round=0;round<100;round++){
        uint32_t start=m.producer;

        for(unsigned i=0;i<4;i++){
            tasks[i].sequence=round*4+i;

            memcpy(hwcm_input(&m,i),packet,size+8);
        }

        assert(!hwcm_execute(
            &m,tasks,4,notify,clock_ns,&m));

        assert(m.outstanding==4);
        assert(m.producer==(start+4)%5);

        for(unsigned i=0;i<4;i++){
            unsigned slot=(start+i)%5;

            HwcCompletion c;

            memcpy(&c,m.ring+0x80+slot*sizeof c,sizeof c);

            assert(c.tag==9);
            assert(c.instance==i%2);
            assert(c.io==i);
            assert(c.sequence==round*4+i);
            assert(c.duration_ns==1000);
            assert(c.output_bytes==sizeof expected);
            assert(!c.result);

            assert(!memcmp(
                hwcm_input(&m,i)+layout.input_stride,
                expected,sizeof expected));
        }

        /* Outstanding buffers cannot be reused or finalized. */
        assert(hwcm_execute(
            &m,tasks,1,notify,clock_ns,&m)==HWC_QUEUE_FULL);

        assert(hwcm_finalize(&m,0)==HWC_QUEUE_FULL);

        /* Consume only the first two completions. */
        __atomic_store_n(
            hwcm_consumer(&m),(start+2)%5,__ATOMIC_RELEASE);

        assert(!hwcm_reclaim(&m));
        assert(m.outstanding==2);

        assert(!m.leases[0].occupied);
        assert(!m.leases[1].occupied);
        assert(m.leases[2].occupied);
        assert(m.leases[3].occupied);

        assert(hwcm_execute(
            &m,&tasks[2],1,notify,clock_ns,&m)==HWC_QUEUE_FULL);

        /* Consume all remaining completions. */
        __atomic_store_n(
            hwcm_consumer(&m),m.producer,__ATOMIC_RELEASE);

        assert(!hwcm_reclaim(&m));
        assert(!m.outstanding);
    }

    assert(notifications==200);

    /* A malformed packet must still produce an error completion. */
    uint32_t slot=m.producer;
    tasks[0].input_bytes=7;
    tasks[0].notify=1;

    assert(!hwcm_execute(
        &m,tasks,1,notify,clock_ns,&m));

    HwcCompletion failure;

    memcpy(&failure,m.ring+0x80+slot*sizeof failure,
           sizeof failure);

    assert(failure.result==HWC_SMALL_INPUT);
    assert(!failure.output_bytes);
    assert(notifications==201);

    /* Reject an invalid consumer index without losing ownership. */
    __atomic_store_n(
        hwcm_consumer(&m),5,__ATOMIC_RELEASE);

    assert(hwcm_reclaim(&m)==HWC_INVALID_ARGUMENT);
    assert(m.outstanding==1);

    __atomic_store_n(
        hwcm_consumer(&m),m.producer,__ATOMIC_RELEASE);

    assert(!hwcm_reclaim(&m));

    assert(!hwcm_finalize(&m,0));
    assert(!hwcm_finalize(&m,1));

    hwcm_close(&m);

    assert(!m.instances);
    assert(!m.leases);

    puts("400 successful packet completions");
    puts("PCM reference comparisons passed");
    puts("Queue wraparound and buffer ownership passed");
    puts("Invalid batches and error completions passed");

    return 0;
}
""", encoding="utf-8")

    binary = tmp_path / "manager"

    subprocess.run([
        cc, "-std=c11", "-O2",
        "-I", str(ROOT / "ps5"),
        str(harness), "-lopus",
        "-o", str(binary),
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=20)
