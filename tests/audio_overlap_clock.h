/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Test-only writer for the same 64 s, 512-frame quarter-clock schedules.
   No access to device state, mixer rate, ring capacity or future samples. */
enum { PACKETS=6000 };
static struct { u64 before, after; } part[PACKETS];
static int have_profile, alternating;
static unsigned interrupted, edges, previous_edge;
static double min_ms=1e6, max_ms;
static unsigned narrow=~0u, wide;

static void read_profile(void){
    if(packet!=512 || duration!=64 || recovery!=4) abort();
    alternating=getenv("EDGE_TRAIN")!=NULL;
    const char *path=getenv("WORK_PROFILE");
    if(!path) return;
    FILE *f=fopen(path,"r");
    if(!f) abort();
    for(unsigned n=0;n<PACKETS;n++){
        unsigned long long before,after;
        if(fscanf(f,"%llu %llu",&before,&after)!=2 || !before || !after) abort();
        if(before>render_ns || after>1000000000ull) abort();
        part[n].before=before;
        part[n].after=after;
    }
    char extra;
    if(fscanf(f," %c",&extra)!=EOF || ferror(f)) abort();
    fclose(f);
    have_profile=1;
}

static u64 producer_ready(u64 release,u64 cost){
    if(release<2000000000ull || release>=(duration-recovery)*1000000000ull)
        return release+cost;
    if(sent%packet || sent/packet>=PACKETS || cost<render_ns) abort();
    /* The profile replaces only its measured slice of the fixed serial
       budget. It includes dispatch, join and any slowdowns. Both lanes
       start no earlier than the original writer gate. */
    u64 finish=release+render_ns;
    if(have_profile){
        unsigned n=sent/packet;
        finish=release+(render_ns-part[n].before)+part[n].after;
    }
    if(cost>render_ns){
        ++interrupted;
        if(finish<release+cost) finish=release+cost;
    }
    return finish;
}

/* Probe every packet in a separate run. The ordinary 250 ms marker and
   the left-channel fade detector remain unchanged in the first run. */
static void observe_edges(const int16_t *pcm){
    if(!alternating) return;
    for(unsigned i=0;i<256;i++){
        if((edges%2 ? -1 : 1)*pcm[2*i+1]<=4096) continue;
        unsigned sample=grains*256+i;
        double delay=(sample/(1.+ppm/1e6)-packet*++edges)/48.;
        if(delay<min_ms) min_ms=delay;
        if(delay>max_ms) max_ms=delay;
        if(edges>1){
            unsigned width=sample-previous_edge;
            if(width<narrow) narrow=width;
            if(width>wide) wide=width;
        }
        previous_edge=sample;
    }
}
static void finish_profile(void){
    if(interrupted!=20 || sent!=PACKETS*packet) abort();
    if(alternating) fprintf(stderr,"%u %u %u %.9f %.9f\n",edges,narrow,wide,min_ms,max_ms);
}
