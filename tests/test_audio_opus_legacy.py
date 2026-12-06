"""Exercise native Opus service decoding and guest-memory validation."""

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


def test_audio_opus_legacy(tmp_path):
    cc = shutil.which("cc")

    if os.name != "posix" or not cc:
        pytest.skip("POSIX compiler and libopus-dev required")

    stage_runtime_sources(DEFAULT_UPSTREAM, tmp_path)

    source = (tmp_path / "svc_core.c").read_text()
    start = source.index(
        "typedef struct { void* dec; int ms; u32 rate, ch; } HwOpus;"
    )
    end = source.index('#include "orbitals_hwcodec_service.h"', start)

    (tmp_path / "decoder.inc").write_text(source[start:end])

    harness = tmp_path / "opus_test.c"

    harness.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include "orbitals_opus_abi.h"

typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;

#define OPUS_ERR (111u | (1040u<<9))
#define AS_BASE 4096ull
#define AS_SIZE 65536ull
#define PERM_R 1
#define PERM_W 2

static _Alignas(64) u8 memory[AS_SIZE];
static int writable=1;

#define GP(a) (memory+(a))

typedef struct {
    u64 addr,size;
    u32 perm;
} MemBlock;

static void mem_query(u64 a,MemBlock* b){
    b->addr=AS_BASE;
    b->size=AS_SIZE-AS_BASE;
    b->perm=PERM_R|(writable?PERM_W:0);
}

typedef struct {
    u32 cmd,reset;
    u64 ia,is,oa,os;
    u32 result[4];
    unsigned count;
} IpcCtx;

typedef struct SvcObj {
    void* data;
    void (*destroy)(struct SvcObj*);
} SvcObj;

static SvcObj* svcobj_new(
    const char* name,int (*fn)(SvcObj*,IpcCtx*),size_t size)
{
    SvcObj* o=calloc(1,sizeof *o);
    assert(o);
    o->data=calloc(1,size);
    assert(o->data);
    return o;
}

static void release(SvcObj* o){
    assert(o);
    o->destroy(o);
    free(o->data);
    free(o);
}

static u32 in32(IpcCtx* c,unsigned offset){return c->reset;}

static int buf_in(IpcCtx* c,int i,u64* a,u64* s){
    *a=c->ia; *s=c->is; return 1;
}

static int buf_out(IpcCtx* c,int i,u64* a,u64* s){
    *a=c->oa; *s=c->os; return 1;
}

static void out32(IpcCtx* c,u32 v){
    assert(c->count<4);
    c->result[c->count++]=v;
}

static void out64(IpcCtx* c,u64 v){
    out32(c,(u32)v);
    out32(c,(u32)(v>>32));
}

#define LOG(...) ((void)0)

#include "decoder.inc"

int main(void){
    enum { frames=960, channels=2 };
    int err=0;
    opus_int16 input[frames*channels];
    opus_int16 expected[frames*channels];
    unsigned char packet[4096];

    OpusEncoder* enc=opus_encoder_create(
        48000,channels,OPUS_APPLICATION_AUDIO,&err);

    assert(enc && err==OPUS_OK);

    for(int f=0;f<frames;f++){
        input[f*2]=(f%80)*300-12000;
        input[f*2+1]=-input[f*2];
    }

    int length=opus_encode(
        enc,input,frames,packet,sizeof packet);

    assert(length>0);
    opus_encoder_destroy(enc);

    u64 ia=4096,oa=32768;

    GP(ia)[0]=(u8)(length>>24);
    GP(ia)[1]=(u8)(length>>16);
    GP(ia)[2]=(u8)(length>>8);
    GP(ia)[3]=(u8)length;

    memcpy(GP(ia)+8,packet,length);

    OpusDecoder* reference=opus_decoder_create(
        48000,channels,&err);

    assert(reference && err==OPUS_OK);

    int samples=opus_decode(
        reference,packet,length,expected,frames,0);

    assert(samples==frames);
    opus_decoder_destroy(reference);

    SvcObj* decoder=hwopus_open(
        48000,channels,NULL,0,0);

    assert(decoder);

    IpcCtx c={
        .cmd=0,.ia=ia,.is=length+8,
        .oa=oa,.os=sizeof expected
    };

    assert(hwopus_dec(decoder,&c)==0);
    assert(c.result[0]==(u32)length+8);
    assert(c.result[1]==frames);

    assert(!memcmp(GP(oa),expected,sizeof expected));

    int nonzero=0;
    for(int i=0;i<frames*channels;i++)
        nonzero|=expected[i]!=0;
    assert(nonzero);

    /* A reset must reproduce the fresh decoder output. */
    c.cmd=6;
    c.reset=1;
    c.count=0;

    assert(hwopus_dec(decoder,&c)==0);
    assert(!memcmp(GP(oa),expected,sizeof expected));

    /* Reject invalid or undersized guest buffers. */
    IpcCtx bad=c;
    bad.oa=AS_SIZE-2;
    assert(hwopus_dec(decoder,&bad)==OPUS_ERR);

    bad=c;
    bad.is=7;
    assert(hwopus_dec(decoder,&bad)==OPUS_ERR);

    bad=c;
    bad.oa=ia;
    assert(hwopus_dec(decoder,&bad)==OPUS_ERR);

    bad=c;
    bad.os=1;
    assert(hwopus_dec(decoder,&bad)==OPUS_ERR);

    writable=0;
    assert(hwopus_dec(decoder,&c)==OPUS_ERR);
    writable=1;

    release(decoder);

    /* Exercise the multistream decoder using coupled stereo. */
    u8 parameters[18]={0};
    u32 fields[4]={48000,2,1,1};

    memcpy(parameters,fields,sizeof fields);
    parameters[16]=0;
    parameters[17]=1;

    decoder=hwopus_open(
        0,0,parameters,0,sizeof parameters);

    assert(decoder);

    OpusMSDecoder* multi=opus_multistream_decoder_create(
        48000,2,1,1,parameters+16,&err);

    assert(multi && err==OPUS_OK);

    assert(opus_multistream_decode(
        multi,packet,length,expected,frames,0)==frames);

    opus_multistream_decoder_destroy(multi);

    c.cmd=0;
    c.reset=0;
    c.count=0;

    assert(hwopus_dec(decoder,&c)==0);
    assert(!memcmp(GP(oa),expected,sizeof expected));

    release(decoder);

    assert(!hwopus_open(44100,2,NULL,0,0));
    assert(!hwopus_open(48000,3,NULL,0,0));
    assert(!hwopus_open(0,0,parameters,0,17));

    parameters[17]=2;

    assert(!hwopus_open(
        0,0,parameters,0,sizeof parameters));

    puts("PCM reference comparison passed");
    puts("Decoder reset and multistream comparison passed");
    puts("Invalid guest buffers and parameters rejected");

    return 0;
}
""", encoding="utf-8")

    executable = tmp_path / "opus_test"

    subprocess.run([
        cc, "-std=c11", "-O2",
        "-I", str(ROOT / "ps5"),
        str(harness), "-lopus",
        "-o", str(executable)
    ], check=True, timeout=60)

    subprocess.run([executable], check=True, timeout=10)
