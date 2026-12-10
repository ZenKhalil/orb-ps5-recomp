"""A failed unmap must leave the guest's data and ownership available for a retry."""

import os
import shutil
import subprocess
import sys

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def unmap_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("a POSIX host C compiler is required")
    work = tmp_path_factory.mktemp("unmap_callers")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    kernel = (staged / "kernel.c").read_text()
    core = (staged / "svc_core.c").read_text()
    gpu = (staged / "svc_ns2.c").read_text()

    def section(text, first, last):
        start = text.index(first)
        return text[start:text.index(last, start)]

    # Compile the real service cases without pulling in the rest of the emulator.
    (work / "callers.inc").write_text(
        section(kernel, "#define R_TIMEOUT", "#define HANDLE_WAIT")
        + section(kernel, "typedef struct { u8 *to, *from;", "static void shm_destroy")
        + section(kernel, "static u32 svc_unmap_shm(", "static void tmem_destroy")
        + "static u64 g_phys_mapped;\nstatic void svc(int number,u64* x){ switch(number){\n"
        + section(kernel, "case 0x01: { u64 a=mem_heap_set", "case 0x02:")
        + section(kernel, "case 0x2D: { u64 a=x[0]", "case 0x2E:")
        + "}}\n"
        + section(core, "typedef struct { u64 base, size; } RoMap;", "static u64 ro_map(")
        + "static int module(IpcCtx* c){ switch(c->cmd){\n"
        + section(core, "case 1: { u64 a=in64(c,8);", "case 2: case 3:")
        + "} abort(); }\n"
        + section(gpu, "#define K_INVSIZE", "static u32 ev_h(")
        + section(gpu, "typedef struct { u64 gva, size, cpu; } Sparse;", "static u64 sparse_budget_mb")
        + "static int sparse(IpcCtx* c){ switch(c->cmd){\n"
        + section(gpu, "case 215:", "case 213:")
        + "} abort(); }\n"
    )
    source = work / "callers.c"
    source.write_text(r"""
#include "rt.h"
#include <assert.h>

enum { PAGE=4096, MB=1024*1024 };
static u8 original[PAGE], mapped[PAGE], host[PAGE];
static u64 source=AS_BASE, target, length;
static int mode, locks, decommits, detached, signals;
#undef GP
#define GP(addr) ((addr)==source ? original : mapped)
#if !defined(__x86_64__) && !defined(__i386__)
#define __builtin_ia32_pause() ((void)0)
#endif
#include "mem.c"

u64 g_title_id;
void (*g_ww_touch)(u64);
static KShmem shared;
KObj* h_get_type(u32 h,int type){ return &shared.o; }
void logf_(int level,const char *fmt,...){}
void pm_lock(PMutex *m){ locks++; }
void pm_unlock(PMutex *m){ assert(locks>0 && !(g_mem_seq&1)); locks--; }
void fatal(const char *fmt,...){ abort(); }
u64 kernel_mem_total(void){ return 0; }
int plat_vm_commit(u8 *p,u64 bytes){ abort(); }
void plat_vm_decommit(u8 *p,u64 bytes){
    assert(locks && !(g_mem_seq&1) && bytes==length);
    if(mode==0) assert(!memcmp(original,mapped,PAGE));
    if(mode==1) assert(!shared.gaddr && !memcmp(host,mapped,PAGE));
    if(mode==5) assert(detached==1);
    decommits++;
}
void nv_gpu_unmap_raw(u64 gva,u64 bytes){
    assert(locks && !(g_mem_seq&1) && !decommits && gva==0x4000 && bytes==length);
    MemBlock b; mem_query(target,&b);
    assert(b.state==MS_NORMAL);
    detached++;
}
static void ev_sig(u32 idx){ assert(idx==7); signals++; }
#include "callers.inc"

static int unmap(void){
    u64 x[2]={target,length};
    u32 msg[12]={[3]=0x4000,[11]=7};
    IpcCtx c={.cmd=1,.raw=(u8*)x,.raw_size=sizeof x,.msg=(u8*)msg};
    switch(mode){
      case 0: return svc_unmap_memory(target,source,length);
      case 1: return svc_unmap_shm(1,target,length);
      case 2: svc(0x2D,x); return x[0];
      case 3: x[1]=0; svc(1,x); return x[0];
      case 4: x[1]=target; return module(&c);
      default: c.cmd=215; return sparse(&c);
    }
}
int main(int argc,char **argv){
    mode=atoi(argv[1]);
    length=mode==5 ? MB : PAGE;
    target=mode==3 ? HEAP_BASE : AS_BASE+4*PAGE;
    /* The target is strictly inside one mapping. It needs a spare slot. */
    nblk=MEM_MAX_BLK;
    blk[0]=(MemBlock){source,PAGE,MS_NORMAL,PERM_NONE,1};
    blk[1]=(MemBlock){target-PAGE,length+2*PAGE,MS_NORMAL,PERM_RW};
    for(int i=2;i<nblk;i++)
        blk[i]=(MemBlock){target+length+(u64)i*2*PAGE,PAGE,MS_NORMAL,PERM_RW};
    memset(mapped,0x5a,PAGE);
    shared=(KShmem){.size=PAGE,.host=host,.gaddr=target};
    g_phys_mapped=3*PAGE;
    g_heap_size=PAGE;
    g_ro[0]=(RoMap){target,length};
    g_sparse[0]=(Sparse){0x4000,length,target};
    g_nsparse=1; g_sparse_mb=1;
    assert(unmap()!=0);
    assert(!decommits && !locks && !detached && nblk==MEM_MAX_BLK);
    assert(blk[0].perm==PERM_NONE && blk[0].attr==1);
    assert(!original[0] && !host[0] && shared.gaddr==target);
    assert(g_phys_mapped==3*PAGE && g_heap_size==PAGE && g_ro[0].base==target);
    assert(g_nsparse==1 && g_sparse_mb==1 && signals==(mode==5));

    nblk--;  /* Simulate another mapping being released. */
    assert(!unmap() && decommits==1 && !locks);
    MemBlock b; mem_query(target,&b);
    assert(b.state==MS_FREE && b.size==length);
    if(mode==0) assert(original[0]==0x5a && !blk[0].attr && blk[0].perm==PERM_RW);
    if(mode==1) assert(host[0]==0x5a && !shared.gaddr);
    if(mode==2) assert(g_phys_mapped==2*PAGE);
    if(mode==3) assert(!g_heap_size);
    if(mode==4) assert(!g_ro[0].base);
    if(mode==5) assert(!g_nsparse && !g_sparse_mb && detached==1 && signals==2);
}
""")
    binary = work / "callers"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-ffunction-sections", "-fdata-sections", strip,
                    "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", range(6), ids=[
    "alias", "shared", "physical", "heap-to-zero", "module", "sparse-gpu",
])
def test_unmap_failure_and_retry(unmap_probe, mode):
    subprocess.run([unmap_probe, str(mode)], check=True, timeout=5)
