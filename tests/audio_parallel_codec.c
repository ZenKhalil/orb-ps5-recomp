/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <assert.h>
#include <stdio.h>
#include <time.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include <pthread.h>
static pthread_t caller;
#ifdef HWC_STALL_TEST
/* Suspend exactly one multistream helper inside Opus. A caller waiting
   on it will trip the test timeout. No hooks in the production codec. */
#include "orbitals_opus_abi.h"
static pthread_mutex_t gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed=PTHREAD_COND_INITIALIZER;
static int armed, parked, resume;
static int stalled_decode(OpusMSDecoder *decoder,const unsigned char *data,
                          opus_int32 len,opus_int16 *pcm,int frames,int fec){
    if(!pthread_equal(caller,pthread_self())){
        pthread_mutex_lock(&gate);
        if(armed){
            armed=0;
            parked=1;
            pthread_cond_broadcast(&changed);
            while(!resume) pthread_cond_wait(&changed,&gate);
        }
        pthread_mutex_unlock(&gate);
    }
    return opus_multistream_decode(decoder,data,len,pcm,frames,fec);
}
#define opus_multistream_decode stalled_decode
static void await_helper(void *context){
    (void)context;
    pthread_mutex_lock(&gate);
    while(!parked) pthread_cond_wait(&changed,&gate);
    pthread_mutex_unlock(&gate);
}
#endif
#include "orbitals_hwcodec_worker.h"
#include "orbitals_audio_limiter.h"

enum { N=128, STRIDE=1536+3840, RING=N*STRIDE, BYTES=RING+12288 };
static _Alignas(64) uint8_t buffers[2][BYTES];
static HwcManager managers[2];
static unsigned notified;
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
/* Keep a reservation open on the first manager through its first
   notification. A concurrent manager must respect the same cap and
   still complete in order when no helper is free. */
typedef struct {
    HwcParallel *second;
    HwcTask *tasks;
    unsigned reserved, entered;
} Nested;

static void nested_notify(void *context){
    Nested *test=context;
    assert(pthread_equal(caller,pthread_self()));
    if(test->entered++) return;
    assert(hwcw_busy==test->reserved);
    HwcManager *m=managers+1;
    HwcWorker *w=test->second->state;
    w->tasks=NULL;
    assert(!hwcm_run(m,test->tasks,N,notify,stamp,m,test->second));
    assert((w->tasks==NULL)==(test->reserved==HWC_HELPERS));
    assert(!w->used && hwcw_busy==test->reserved);
    __atomic_store_n(hwcm_consumer(m),m->producer,__ATOMIC_RELEASE);
}

static void fault_notify(void *context){
    HwcManager *m=context;
    if(!m->faulted)
        __atomic_store_n(hwcm_producer(m),UINT32_MAX,__ATOMIC_RELEASE);
}

static void contention_and_faults(HwcParallel *worker,HwcTask *tasks){
    HwcParallel *second=hwcw_open(N);
    assert(second);
    for(unsigned i=0;i<N;i++){
        tasks[i].instance=i;
        tasks[i].notify=1;
        tasks[i].reset=1;
        tasks[i].input_bytes=8+256*hwcm_input(managers,i)[2]+hwcm_input(managers,i)[3];
    }
    for(unsigned n=32;n<=N;n*=4){
        Nested test={second,tasks,n==32?3:HWC_HELPERS,0};
        assert(!hwcm_run(managers,tasks,n,nested_notify,stamp,&test,worker));
        assert(test.entered==n && !hwcw_busy);
        __atomic_store_n(hwcm_consumer(managers),managers->producer,__ATOMIC_RELEASE);
        for(unsigned i=0;i<n;i++)
            assert(!memcmp(hwcm_input(managers,i)+1536,hwcm_input(managers+1,i)+1536,3840));
    }
    /* Force a publication conflict with work in flight. Storage and
       reservations must be available immediately when the call fails. */
    assert(hwcm_run(managers,tasks,N,fault_notify,stamp,managers,worker)==HWC_INVALID_STATE);
    assert(managers->faulted && !hwcw_busy);
    assert(!hwcm_run(managers+1,tasks,N,NULL,NULL,NULL,second));
    assert(!hwcw_busy);
    hwcw_close(second);
}

#ifdef HWC_STALL_TEST
static void check_late_helper(HwcTask *tasks){
    HwcParallel *worker=hwcw_open(N);
    assert(worker);
    pthread_mutex_lock(&gate);
    armed=1;
    pthread_mutex_unlock(&gate);
    for(unsigned i=0;i<N;i++) tasks[i].instance=i;
    for(unsigned r=0;r<3;r++){
        /* Reuse the same descriptors, slots and decoder states before
           releasing the helper. Compare a subsequent packet after join. */
        for(unsigned i=0;i<N;i++){
            tasks[i].reset=r==0;
            tasks[i].sequence=r*N+i;
        }
        assert(!hwcm_run(managers,tasks,N,NULL,NULL,NULL,NULL));
        assert(!hwcm_run(managers+1,tasks,N,r?NULL:await_helper,NULL,NULL,worker));
        if(r==1){
            pthread_mutex_lock(&gate);
            assert(parked);
            resume=1;
            pthread_cond_broadcast(&changed);
            pthread_mutex_unlock(&gate);
            hwcw_close(worker);
            worker=NULL;
        }
        for(unsigned i=0;i<N;i++)
            assert(!memcmp(hwcm_input(managers,i)+1536,hwcm_input(managers+1,i)+1536,3840));
        for(unsigned k=0;k<2;k++)
            __atomic_store_n(hwcm_consumer(managers+k),managers[k].producer,__ATOMIC_RELEASE);
    }
}
#endif

int main(int argc,char **argv){
    unsigned rounds=argc==2 ? atoi(argv[1]) : 12;
    caller=pthread_self();
    HwcParallel *worker=hwcw_open(N), *second=hwcw_open(N);
    assert(worker && second && !hwcw_open(N));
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
#ifdef HWC_STALL_TEST
    check_late_helper(tasks);
#endif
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
            if(argc==1 && r==4 && n>=32) tasks[n/2-1].instance=0;
            ((HwcWorker*)worker->state)->tasks=NULL;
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
            assert((((HwcWorker*)worker->state)->tasks==tasks)==(n>=8 && r!=1));
            assert(!hwcw_busy);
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
    contention_and_faults(worker,tasks);
    hwcw_close(worker);
    hwcm_close(managers); hwcm_close(managers+1);
    assert(!hwcw_active && !hwcw_busy);
}
