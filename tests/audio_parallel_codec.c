/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <assert.h>
#include <stdio.h>
#include <time.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include "orbitals_hwcodec_worker.h"
#include "orbitals_audio_limiter.h"

enum { N=128, STRIDE=1536+3840, RING=N*STRIDE, BYTES=RING+12288 };
static _Alignas(64) uint8_t buffers[2][BYTES];
static HwcManager managers[2];
static unsigned notified;
static pthread_t caller;
static uint64_t stamp(void *unused){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return (uint64_t)ts.tv_sec*1000000000+ts.tv_nsec;
}
static void notify(void *context){
    assert(pthread_equal(caller,pthread_self()));
    HwcManager *m=context;
    assert(m->producer==__atomic_load_n(hwcm_producer(m),__ATOMIC_ACQUIRE));
    ++notified;
}
static void setup(unsigned k){
    HwcLayout layout={
        .version=1,.manager_size=4096,
        .instances_size=0x8000*N,.instances_offset=4096,
        .transfer_queue_size=12288,.transfer_queue_offset=0x8000*N+4096,
        .transfer_size=0x8000*N+16384,
        .io_size=RING,.completion_size=12288,.completion_offset=RING,
        .process_size=BYTES,.instance_stride=0x8000,.instance_count=N,
        .input_stride=1536,.output_stride=3840,.io_count=N
    };
    HwcManager *m=managers+k;
    assert(!hwcm_open(m,&layout,buffers[k],0x100000,layout.transfer_size,BYTES,1,9));
    for(unsigned i=0;i<N;i++){
        HwcParams p={.kind=1,.rate=48000,.channels=2,.duration=20000000};
        if(i%2){
            p.kind=2;
            p.streams=p.coupled=1;
            p.mapping[1]=1;
        }
        assert(!hwcm_initialize(m,i,&p,sizeof p));
    }
}
int main(int argc,char **argv){
    unsigned rounds=argc==2 ? atoi(argv[1]) : 12;
    caller=pthread_self();
    HwcParallel *worker=hwcw_open(), *second=hwcw_open();
    assert(worker && second && !hwcw_open());
    hwcw_close(second);
    setup(0); setup(1);
    int err;
    OpusEncoder *enc=opus_encoder_create(48000,2,OPUS_APPLICATION_AUDIO,&err);
    assert(enc && !err);
    HwcTask tasks[N];
    for(unsigned i=0;i<N;i++){
        int16_t pcm[1920];
        for(unsigned j=0;j<960;j++){
            pcm[2*j]=18000*sin(6.28318530718*(200+i)*j/48000.);
            pcm[2*j+1]=j%240<20?32000:(int)(j*83%24000)-12000;
        }
        uint8_t *in=hwcm_input(managers,i);
        int n=opus_encode(enc,pcm,960,in+8,1528);
        assert(n>0);
        in[2]=n>>8; in[3]=n;
        memcpy(hwcm_input(managers+1,i),in,1536);
        tasks[i]=(HwcTask){.tag=9,.io=i,.input_bytes=n+8,.notify=i%2};
    }
    opus_encoder_destroy(enc);
    unsigned sizes[]={1,7,8,9,16,32,64,96,128};
    OrbitalsLimiter limiter={0};
    for(size_t z=0;z<sizeof sizes/sizeof *sizes;z++){
        unsigned n=sizes[z];
        for(unsigned r=0;r<rounds;r++){
            for(unsigned i=0;i<n;i++){
                tasks[i].instance=i;
                tasks[i].reset=(r+i)%11==0;
                tasks[i].sequence=r*N+i;
            }
            if(r==1) tasks[n-1].instance=0;
            if(r==2 && n>=8) tasks[2].instance=1;
            if(r==3) tasks[n-1].input_bytes=7;
            unsigned start=managers[0].producer;
            assert(start==managers[1].producer);
            unsigned before=notified;
            uint64_t ns[2];
            for(int j=0;j<2;j++){
                unsigned k=j^(r&1);
                HwcManager *m=managers+k;
                uint64_t t=stamp(NULL);
                assert(!hwcm_run(m,tasks,n,notify,stamp,m,k?worker:NULL));
                ns[k]=stamp(NULL)-t;
                __atomic_store_n(hwcm_consumer(m),m->producer,__ATOMIC_RELEASE);
            }
            assert(notified-before==2*(n/2));
            if(n>=8 && r!=1) assert(((HwcWorker*)worker->state)->tasks==tasks+n/2);
            float mix[1920]={0}, out[1920];
            for(unsigned i=0;i<n;i++){
                HwcCompletion c[2];
                for(int k=0;k<2;k++){
                    memcpy(c+k,managers[k].ring+128+64*((start+i)%(N+1)),64);
                    c[k].duration_ns=0;
                }
                assert(!memcmp(c,c+1,64) && c->sequence==tasks[i].sequence);
                assert(c->output_bytes==((r==3 && i==n-1)?0:3840));
                int16_t *p=(int16_t*)(hwcm_input(managers,i)+1536);
                assert(!memcmp(p,hwcm_input(managers+1,i)+1536,3840));
                for(unsigned j=0;j<c->output_bytes/2;j++) mix[j]+=p[j]/32768.f;
            }
            orbitals_limit(&limiter,mix,out,960);
            float peak=0;
            for(int j=0;j<1920;j++){
                assert(isfinite(out[j]) && fabsf(out[j])<=.9001f);
                peak=fmaxf(peak,fabsf(out[j]));
            }
            printf("%u,%u,%llu,%llu,%.6f\n",n,r,(unsigned long long)ns[0],(unsigned long long)ns[1],peak);
            if(r==3) tasks[n-1].input_bytes=8+256*hwcm_input(managers,n-1)[2]+hwcm_input(managers,n-1)[3];
        }
    }
    fprintf(stderr,"helper packets: %llu\n",(unsigned long long)__atomic_load_n(&hwcw_tasks,__ATOMIC_RELAXED));
    hwcw_close(worker);
    hwcm_close(managers); hwcm_close(managers+1);
    assert(!hwcw_active);
}
