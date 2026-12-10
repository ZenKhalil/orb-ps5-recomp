"""Exercise the staged block table and bound work while memory readers must retry."""

import os
import shutil
import subprocess
import sys

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def memory_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("a POSIX host C compiler is required")
    work = tmp_path_factory.mktemp("memory_compaction")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    source = work / "blocks.c"
    source.write_text(r"""
#include "rt.h"
#include <assert.h>
/* Count copies rather than depending on the speed of the test machine. */
static size_t moved;
static void *move_blocks(void *dst,const void *src,size_t size){
    moved+=size;
    return memmove(dst,src,size);
}
#undef memmove
#define memmove move_blocks
#if !defined(__x86_64__) && !defined(__i386__)
#define __builtin_ia32_pause() ((void)0)
#endif
#undef GP
#define GP(a) ((u8 *)(uintptr_t)(a))
#include "mem.c"

enum { PAGE=4096 };
static int locked, decommits;
static u64 released, length;
void (*g_ww_touch)(u64);
void pm_lock(PMutex *m){ assert(m==&g_memlock && !locked); locked=1; }
void pm_unlock(PMutex *m){ assert(m==&g_memlock && locked && !(g_mem_seq&1)); locked=0; }
void fatal(const char *fmt,...){ abort(); }
void plat_vm_decommit(u8 *p,u64 bytes){
    assert(locked && !(g_mem_seq&1));
    decommits++; released=(uintptr_t)p; length=bytes;
}

static void fill(int count,unsigned pages){
    nblk=count;
    for(int i=0;i<count;i++)
        blk[i]=(MemBlock){AS_BASE+(u64)i*PAGE*pages,PAGE*pages,MS_NORMAL,PERM_RW,(i&1)*32u,0,0};
}
static MemBlock query(u64 addr){
    MemBlock b;
    assert(!locked && !(g_mem_seq&1));
    mem_query(addr,&b);
    return b;
}
int main(int argc,char **argv){
    int mode=atoi(argv[1]);
    if(mode==0){
        fill(MEM_MAX_BLK,1);
        assert(!mem_set_attr(AS_BASE,(u64)nblk*PAGE,32,0));
        assert(nblk==1 && blk[0].addr==AS_BASE && blk[0].size==(u64)MEM_MAX_BLK*PAGE);
        assert(!blk[0].attr && moved<=sizeof blk);
    }else if(mode==1){
        fill(14,1);
        /* Each pair can merge. The boundary after it differs in just one field. */
        for(int i=0;i<nblk;i++){
            if(i>=2) blk[i].state=MS_SHARED;
            if(i>=4) blk[i].perm=PERM_R;
            if(i>=6) blk[i].attr|=1;
            if(i>=8) blk[i].ipc=2;
            if(i>=10) blk[i].dev=3;
            if(i>=12) blk[i].addr+=PAGE;
        }
        assert(!mem_set_attr(AS_BASE,15*PAGE,32,0));
        assert(nblk==7 && query(AS_BASE+12*PAGE).state==MS_FREE);
        for(int i=0;i<nblk;i++){
            MemBlock b=query(AS_BASE+(2*i+(i==6))*PAGE);
            assert(b.size==2*PAGE && b.state==(i>=1?MS_SHARED:MS_NORMAL));
            assert(b.perm==(i>=2?PERM_R:PERM_RW) && b.attr==(i>=3));
            assert(b.ipc==(i>=4?2:0) && b.dev==(i>=5?3:0));
        }
    }else if(mode==2){
        fill(MEM_MAX_BLK,1);
        u64 bytes=(MEM_MAX_BLK-8)*PAGE;
        assert(!mem_unmap(AS_BASE+4*PAGE,bytes));
        assert(nblk==8 && moved<=sizeof blk && decommits==1);
        assert(released==AS_BASE+4*PAGE && length==bytes);
        assert(query(released).state==MS_FREE && query(released).size==bytes);
        for(int i=0;i<8;i++) assert(blk[i].addr==AS_BASE+i*PAGE+(i<4?0:bytes));
    }else if(mode==3){
        /* Both edge blocks survive. No temporary slots are available. */
        fill(MEM_MAX_BLK,3);
        blk[1].ipc=7; blk[4].dev=9;
        assert(!mem_unmap(AS_BASE+4*PAGE,10*PAGE));
        assert(nblk==MEM_MAX_BLK-2 && blk[1].size==PAGE && blk[1].ipc==7);
        assert(blk[2].addr==AS_BASE+14*PAGE && blk[2].size==PAGE && blk[2].dev==9);
        assert(query(AS_BASE+4*PAGE).size==10*PAGE && moved<=sizeof blk);
    }else if(mode==4){
        fill(2,5);
        blk[0].ipc=7; blk[0].dev=9;
        assert(!mem_unmap(AS_BASE+PAGE,PAGE+1));
        assert(nblk==3 && blk[0].size==PAGE && blk[1].size==2*PAGE);
        assert(blk[1].addr==AS_BASE+3*PAGE && blk[1].ipc==7 && blk[1].dev==9);
        assert(!mem_unmap(AS_BASE+PAGE,2*PAGE) && nblk==3);
        assert(!mem_unmap(AS_BASE,10*PAGE) && !nblk);
        assert(query(AS_BASE).state==MS_FREE && decommits==3);
    }else if(mode==5){
        fill(MEM_MAX_BLK,3);
        assert(mem_unmap(AS_BASE+PAGE,PAGE)!=0);
        assert(nblk==MEM_MAX_BLK && blk[0].size==3*PAGE && !decommits);
        assert(!mem_unmap(AS_BASE+PAGE,0) && !decommits);
        assert(!mem_unmap(AS_BASE,PAGE) && nblk==MEM_MAX_BLK && decommits==1);
    }else if(mode==7){
        fill(MEM_MAX_BLK,3);
        u64 a=AS_BASE+PAGE, z=blk[nblk-1].addr+PAGE;
        assert(!mem_set_attr(a,PAGE,32,1));
        assert(!mem_set_attr(z,PAGE,32,33));
        assert(!mem_set_state(a+3,1,MS_NORMAL,0xFFFFFFFFu));
        assert(!mem_set_state(z,PAGE,0xFFFFFFFFu,PERM_RW));
        assert(!mem_set_state(a,z-a,MS_NORMAL,PERM_RW));
        assert(!mem_set_attr(a,z-a,1,32));
        assert(!mem_set_attr(a,0,32,32));
        assert(!g_mem_seq && !moved && nblk==MEM_MAX_BLK);
        assert(query(a).size==3*PAGE && query(z).attr==32);
    }else if(mode==8){
        fill(MEM_MAX_BLK,1);
        int i=nblk/2;
        u64 a=blk[i].addr;
        blk[i].ipc=7; blk[i].dev=3;
        assert(!mem_set_state(a,PAGE,MS_SHARED,PERM_R));
        assert(!mem_set_attr(a,PAGE,1,33));
        MemBlock b=query(a);
        assert(b.state==MS_SHARED && b.perm==PERM_R && b.attr==1);
        assert(b.ipc==7 && b.dev==3 && b.size==PAGE);
        assert(g_mem_seq==4 && !moved && nblk==MEM_MAX_BLK);
        assert(query(a-PAGE).attr==32 && query(a+PAGE).attr==32);
    }else if(mode==9){
        fill(3,1);
        assert(!mem_set_attr(AS_BASE+PAGE,PAGE,32,0));
        assert(nblk==1 && query(AS_BASE).size==3*PAGE);
        assert(!mem_set_state(AS_BASE+PAGE,PAGE,MS_SHARED,PERM_R));
        assert(nblk==3 && query(AS_BASE+PAGE).perm==PERM_R);
        assert(!mem_set_state(AS_BASE+PAGE,PAGE,MS_NORMAL,PERM_RW));
        assert(nblk==1 && query(AS_BASE).size==3*PAGE);
    }else if(mode==10){
        fill(3,2);
        blk[2].addr+=2*PAGE;
        assert(!mem_set_state(AS_BASE+4*PAGE,2*PAGE,MS_SHARED,PERM_R));
        assert(!mem_set_attr(AS_BASE+8*PAGE,PAGE,32,32));
        assert(!g_mem_seq && !moved);
        /* The first block matches, but the next block across a hole changes. */
        assert(!mem_set_attr(AS_BASE+2*PAGE,5*PAGE,32,32));
        assert(nblk==4 && query(AS_BASE+4*PAGE).state==MS_FREE);
        assert(query(AS_BASE+6*PAGE).attr==32 && query(AS_BASE+7*PAGE).attr==0);
    }else if(mode==11){
        for(int side=0;side<=2;side+=2){
            fill(3,1);
            blk[side].dev=1;
            assert(!mem_set_attr(AS_BASE+PAGE,PAGE,32,0));
            assert(nblk==2 && query(AS_BASE+PAGE).size==2*PAGE);
            assert(query(AS_BASE+side*PAGE).dev==1);
        }
    }else{
        fill(1,1);
        assert(mem_unmap(AS_BASE,UINT64_MAX)!=0);
        assert(mem_unmap(UINT64_MAX-4095,2*PAGE)!=0);
        assert(mem_unmap(AS_SIZE-PAGE,PAGE+1)!=0);
        assert(nblk==1 && !decommits && query(AS_BASE).size==PAGE);
        assert(!mem_unmap(AS_SIZE-PAGE,PAGE) && decommits==1 && nblk==1);
    }
    assert(!locked && !(g_mem_seq&1));
}
""")
    binary = work / "blocks"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-ffunction-sections", "-fdata-sections", strip,
                    "-I", staged, "-I", DEFAULT_UPSTREAM / "runtime", source, "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("mode", range(12), ids=[
    "fragmented-merge", "metadata-and-gaps", "fragmented-unmap", "full-table-edges",
    "interior-hole", "capacity-exhaustion", "range-overflow",
    "unchanged-full-table", "whole-block-update", "coalesce-both-neighbors",
    "unchanged-prefix-and-gap", "coalesce-one-neighbor",
])
def test_memory_compaction(memory_probe, mode):
    subprocess.run([memory_probe, str(mode)], check=True, timeout=5)
