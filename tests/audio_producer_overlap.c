/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <opus/opus.h>
#include <opus/opus_multistream.h>
#include <pthread.h>
static pthread_t caller;
#include "orbitals_hwcodec_worker.h"
#ifdef NDEBUG
#error Run the audio overlap comparisons with assertions enabled
#endif

/* The three paths use separate persistent decoder and DSP state. The
   original clock provides only a serial time budget, with no description of
   actual game jobs. This optional benchmark supplies a concrete workload. */
enum { N=128, STRIDE=1536+3840, RING=N*STRIDE, BYTES=RING+12288 };
static _Alignas(64) uint8_t buffers[3][BYTES];
static HwcManager managers[3];
static unsigned notified;
static uint64_t stamp(void *unused){
    (void)unused;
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
enum { BLOCK=512, FRAME=960, RUNS=6000 };
typedef struct {
    unsigned used;
    int16_t pcm[FRAME*2];
    float x1[2][2],x2[2][2],y1[2][2],y2[2][2];
    float history[2][128];
    float output[BLOCK*2];
} Voice;
static Voice voice[3][N];
static float mixed[3][BLOCK*2];
static unsigned voices, fir_voices;
static float impulse[128];

/* Optional synthetic 128-tap stereo impulse response on the first group
   of sources. The same causal filter runs in each reference and candidate.
   No future input, cross-voice state, extra samples or playback lookahead. */
static void convolve(Voice *p){
    for(unsigned ch=0;ch<2;ch++){
        float x[128+BLOCK];
        memcpy(x,p->history[ch],128*sizeof(float));
        for(unsigned i=0;i<BLOCK;i++) x[128+i]=p->output[2*i+ch];
        memcpy(p->history[ch],x+BLOCK,128*sizeof(float));
        for(unsigned i=0;i<BLOCK;i++){
            float y=0;
            for(unsigned t=0;t<128;t++) y+=x[128+i-t]*impulse[t];
            p->output[2*i+ch]=y;
        }
    }
}

/* Two stateful biquads per channel, as in the software voice mixer. */
static void render(Voice *v,unsigned out,unsigned count){
    for(unsigned i=0;i<count;i++){
        for(unsigned c=0;c<2;c++){
            float x=v->pcm[2*(v->used+i)+c]/32768.f;
            for(unsigned s=0;s<2;s++){
                float y=.125f*x+.25f*v->x1[c][s]+.125f*v->x2[c][s]
                       +.625f*v->y1[c][s]-.125f*v->y2[c][s];
                v->x2[c][s]=v->x1[c][s]; v->x1[c][s]=x;
                v->y2[c][s]=v->y1[c][s]; v->y1[c][s]=y;
                x=y;
            }
            v->output[2*(out+i)+c]=x;
        }
    }
    v->used+=count;
}
static void prefix(Voice *base){
    for(unsigned v=0;v<voices;v++){
        unsigned left=FRAME-base[v].used;
        render(base+v,0,left<BLOCK ? left : BLOCK);
    }
}
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
enum { IDLE, PREFIX, FILTER, STOP };
static int job;

static void start_job(int kind){
    pthread_mutex_lock(&lock);
    assert(job==IDLE);
    job=kind;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&lock);
}
static void join_job(void){
    pthread_mutex_lock(&lock);
    while(job!=IDLE) pthread_cond_wait(&cv,&lock);
    pthread_mutex_unlock(&lock);
}
static void *prepare(void *unused){
    (void)unused;
    pthread_mutex_lock(&lock);
    for(;;){
        while(job==IDLE) pthread_cond_wait(&cv,&lock);
        int next=job;
        if(next==STOP) break;
        pthread_mutex_unlock(&lock);
        if(next==PREFIX) prefix(voice[2]);
        else for(unsigned v=1;v<fir_voices;v+=2) convolve(&voice[2][v]);
        pthread_mutex_lock(&lock);
        job=IDLE;
        pthread_cond_signal(&cv);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
static void process(unsigned k,HwcTask *batch,unsigned count,HwcParallel *worker,
                    unsigned *tail){
    HwcManager *m=managers+k;
    /* The helper owns only the tail of the last decoded block, never
       the input, live decoder, completion queue or publication order. */
    if(k==2) start_job(PREFIX);
    assert(!hwcm_run(m,batch,count,notify,stamp,m,k?worker:NULL));
    __atomic_store_n(hwcm_consumer(m),m->producer,__ATOMIC_RELEASE);
    if(k==2) join_job();
    else prefix(voice[k]);
    for(unsigned i=0;i<count;i++){
        unsigned v=batch[i].io;
        Voice *p=&voice[k][v];
        assert(p->used==FRAME && tail[v]<BLOCK);
        memcpy(p->pcm,hwcm_input(m,v)+1536,sizeof p->pcm);
        p->used=0;
        render(p,tail[v],BLOCK-tail[v]);
    }
    if(fir_voices){
        if(k==2) start_job(FILTER);
        for(unsigned v=0;v<fir_voices;v+=(k==2 ? 2 : 1)) convolve(&voice[k][v]);
        if(k==2) join_job();
    }
    /* Always sum in voice order, including in the concurrent path. */
    memset(mixed[k],0,sizeof mixed[k]);
    for(unsigned v=0;v<voices;v++)
        for(unsigned f=0;f<2*BLOCK;f++)
            mixed[k][f]+=voice[k][v].output[f]/voices;
}
int main(int argc,char **argv){
    if(argc!=3) return 2;
    voices=atoi(argv[1]);
    fir_voices=atoi(argv[2]);
    assert(voices>=16 && voices<=N && fir_voices<=voices);
    impulse[0]=.75f;
    for(unsigned t=1;t<128;t++) impulse[t]=.004f*expf(-(float)t/32.f)*cosf(t*.31f);
    caller=pthread_self();
    HwcParallel *worker=hwcw_open(N);
    assert(worker);
    setup(0); setup(1); setup(2);
    int err;
    OpusEncoder *enc=opus_encoder_create(48000,2,OPUS_APPLICATION_AUDIO,&err);
    assert(enc && !err);
    HwcTask tasks[N];
    for(unsigned i=0;i<voices;i++){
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
        memcpy(hwcm_input(managers+2,i),in,1536);
        tasks[i]=(HwcTask){.tag=9,.io=i,.input_bytes=n+8,.notify=i%2};
    }
    opus_encoder_destroy(enc);
    HwcTask batch[N];
    unsigned counts[N]={0},tail[N];
    for(unsigned k=0;k<3;k++){
        HwcManager *m=managers+k;
        for(unsigned v=0;v<voices;v++) tasks[v].instance=v;
        assert(!hwcm_run(m,tasks,voices,NULL,NULL,NULL,NULL));
        __atomic_store_n(hwcm_consumer(m),m->producer,__ATOMIC_RELEASE);
        for(unsigned v=0;v<voices;v++){
            voice[k][v].used=(v+1)*FRAME/voices;
            memcpy(voice[k][v].pcm,hwcm_input(m,v)+1536,FRAME*4);
        }
    }
    pthread_t helper;
    assert(!pthread_create(&helper,NULL,prepare,NULL));
    /* Fifteen deadlines consume exactly eight Opus blocks per voice.
       Rotate measurement order to spread cache and scheduler effects. */
    for(unsigned r=0;r<RUNS;r++){
        unsigned n=0, notifications=0;
        for(unsigned v=0;v<voices;v++){
            tail[v]=FRAME-voice[0][v].used;
            if(tail[v]>=BLOCK) continue;
            batch[n]=tasks[v];
            batch[n].sequence=(r+1)*N+v;
            notifications+=batch[n].notify;
            ++counts[v];
            ++n;
        }
        unsigned start=managers[0].producer, before=notified;
        uint64_t ns[3];
        for(unsigned j=0;j<3;j++){
            unsigned k=(j+r)%3;
            assert(start==managers[k].producer);
            uint64_t t=stamp(NULL);
            process(k,batch,n,worker,tail);
            ns[k]=stamp(NULL)-t;
        }
        assert(notified-before==3*notifications && !hwcw_busy);
        for(unsigned i=0;i<n;i++){
            HwcCompletion c[3];
            for(int k=0;k<3;k++){
                memcpy(c+k,managers[k].ring+128+64*((start+i)%(N+1)),64);
                c[k].duration_ns=0;
                assert(!memcmp(c,c+k,64) && c[k].sequence==batch[i].sequence);
                assert(c[k].output_bytes==3840);
            }
        }
        for(unsigned k=1;k<3;k++){
            assert(!memcmp(voice[0],voice[k],voices*sizeof(Voice)));
            assert(!memcmp(mixed[0],mixed[k],sizeof mixed[0]));
        }
        for(unsigned f=0;f<2*BLOCK;f++) assert(isfinite(mixed[0][f]) && fabsf(mixed[0][f])<=1.f);
        printf("%u,%u,%llu,%llu,%llu\n",r,n,(unsigned long long)ns[0],(unsigned long long)ns[1],(unsigned long long)ns[2]);
    }
    for(unsigned v=0;v<voices;v++) assert(counts[v]==3200);
    start_job(STOP);
    assert(!pthread_join(helper,NULL));
    fprintf(stderr,"helper packets: %llu\n",(unsigned long long)__atomic_load_n(&hwcw_tasks,__ATOMIC_RELAXED));
    hwcw_close(worker);
    for(unsigned k=0;k<3;k++) hwcm_close(managers+k);
    assert(!hwcw_active && !hwcw_busy);
    return 0;
}
