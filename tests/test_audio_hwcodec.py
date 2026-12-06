"""Validate the Switch 2 hardware codec decoding core."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_audio_hwcodec(tmp_path):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("POSIX compiler and libopus-dev required")

    harness = tmp_path / "hwcodec.c"

    harness.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include "orbitals_hwcodec.h"

static void test_layout(void){
    HwcLayout l={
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

    assert(hwc_manager_size(4)==128);
    assert(!hwc_manager_size(0));
    assert(!hwc_manager_size(65537));

    assert(!hwc_validate_layout(
        &l,0x12000,0x100000,0x7000,1));

    HwcLayout bad=l;
    bad.completion_offset=0x1000;
    assert(hwc_validate_layout(
        &bad,0x12000,0x100000,0x7000,1));

    bad=l;
    bad.instances_offset=0;
    assert(hwc_validate_layout(
        &bad,0x12000,0x100000,0x7000,1));

    bad=l;
    bad.io_size--;
    assert(hwc_validate_layout(
        &bad,0x12000,0x100000,0x7000,1));

    bad=l;
    bad.reserved[2]=1;
    assert(hwc_validate_layout(
        &bad,0x12000,0x100000,0x7000,1));

    assert(hwc_validate_layout(
        &l,0x12000,UINT64_MAX-4095,0x7000,1));
}

int main(void){
    test_layout();

    HwcParams p={
        .kind=1,
        .rate=48000,
        .channels=2,
        .duration=20000000
    };

    HwcDecoder a={0}, b={0};

    assert(!hwc_parse(&a,&p,sizeof p));
    assert(a.frame_samples==960);
    assert(a.guest_bytes==27584);

    assert(!hwc_parse(&b,&p,sizeof p));

    assert(hwc_decoder_init(&a,64,3840)==HWC_SMALL_BUFFER);
    assert(hwc_decoder_init(&a,32768,64)==HWC_SMALL_BUFFER);

    assert(!hwc_decoder_init(&a,32768,3840));
    assert(!hwc_decoder_init(&b,32768,3840));

    int err;
    OpusEncoder* enc=opus_encoder_create(
        48000,2,OPUS_APPLICATION_AUDIO,&err);

    OpusDecoder* ref=opus_decoder_create(48000,2,&err);

    assert(enc && ref && err==OPUS_OK);

    int16_t input[1920], expected[1920];
    int16_t out_a[1920],out_b[1920];

    uint8_t packet[1544]={0};
    uint8_t first[1544];
    int first_size=0;

    for(int frame=0;frame<64;frame++){
        for(int i=0;i<1920;i++)
            input[i]=(i*73+frame*91)%20000-10000;

        int size=opus_encode(
            enc,input,960,packet+8,sizeof(packet)-8);

        assert(size>0);

        packet[0]=(uint8_t)(size>>24);
        packet[1]=(uint8_t)(size>>16);
        packet[2]=(uint8_t)(size>>8);
        packet[3]=(uint8_t)size;

        if(!frame){
            memcpy(first,packet,size+8);
            first_size=size;
        }

        assert(opus_decode(
            ref,packet+8,size,expected,960,0)==960);

        uint32_t na=0,nb=0;

        assert(!hwc_decode(
            &a,packet,size+8,out_a,sizeof out_a,0,&na));

        assert(!hwc_decode(
            &b,packet,size+8,out_b,sizeof out_b,0,&nb));

        assert(na==sizeof expected && nb==na);
        assert(!memcmp(expected,out_a,na));
        assert(!memcmp(expected,out_b,nb));
    }

    /* Reset one instance independently of the other. */
    uint32_t bytes=0;

    assert(!opus_decoder_ctl(ref,OPUS_RESET_STATE));

    assert(opus_decode(
        ref,first+8,first_size,expected,960,0)==960);

    assert(!hwc_decode(
        &a,first,first_size+8,out_a,sizeof out_a,1,&bytes));

    assert(!memcmp(out_a,expected,sizeof expected));

    /* Decode the same packet using coupled multistream stereo. */
    HwcDecoder ms={0};

    p.kind=2;
    p.streams=1;
    p.coupled=1;
    p.mapping[0]=0;
    p.mapping[1]=1;

    assert(!hwc_parse(&ms,&p,sizeof p));
    assert(!hwc_decoder_init(&ms,32768,3840));

    OpusMSDecoder* mr=opus_multistream_decoder_create(
        48000,2,1,1,p.mapping,&err);

    assert(mr && err==OPUS_OK);

    assert(opus_multistream_decode(
        mr,first+8,first_size,expected,960,0)==960);

    assert(!hwc_decode(
        &ms,first,first_size+8,out_a,sizeof out_a,0,&bytes));

    assert(!memcmp(expected,out_a,sizeof expected));

    opus_multistream_decoder_destroy(mr);

    /* Reject malformed or incomplete packets. */
    assert(hwc_decode(
        &a,first,7,out_a,sizeof out_a,0,&bytes)==HWC_SMALL_INPUT);
    assert(!bytes);

    assert(hwc_decode(
        &a,first,8,out_a,sizeof out_a,0,&bytes)==HWC_SMALL_BUFFER);
    assert(!bytes);

    assert(hwc_decode(
        &a,first,first_size+8,out_a,1,0,&bytes)==HWC_SMALL_BUFFER);

    HwcTask t={
        .tag=9,.instance=1,.io=3,.sequence=65535,
        .notify=1
    };

    HwcCompletion c=hwc_completion(&t,0,3840,1000);

    assert(c.tag==9 && c.instance==1 && c.io==3);
    assert(c.sequence==65535 && c.output_bytes==3840);
    assert(c.duration_ns==1000 && !c.result);

    c=hwc_completion(&t,HWC_INVALID_PACKET,3840,-1);

    assert(!c.output_bytes);
    assert(c.result==HWC_INVALID_PACKET);
    assert(!c.duration_ns);

    opus_encoder_destroy(enc);
    opus_decoder_destroy(ref);

    hwc_decoder_close(&a);
    hwc_decoder_close(&b);
    hwc_decoder_close(&ms);

    assert(!a.decoder && !b.decoder && !ms.decoder);

    HwcDecoder bad={0};

    p.mapping[1]=2;
    assert(hwc_parse(&bad,&p,sizeof p)==HWC_BAD_ARG);

    p.mapping[1]=1;
    p.rate=44100;
    assert(hwc_parse(&bad,&p,sizeof p)==HWC_INVALID_RATE);

    assert(hwc_parse(
        &bad,&p,sizeof p-1)==HWC_INVALID_ARGUMENT);

    puts("64 consecutive packets decoded by independent instances");
    puts("PCM, reset and multistream comparisons passed");
    puts("Shared-memory and completion validation passed");

    return 0;
}
""", encoding="utf-8")

    binary = tmp_path / "hwcodec"

    subprocess.run([
        cc, "-std=c11", "-O2",
        "-I", str(ROOT / "ps5"),
        str(harness), "-lopus",
        "-o", str(binary),
    ], check=True, timeout=60)

    subprocess.run([binary], check=True, timeout=15)
