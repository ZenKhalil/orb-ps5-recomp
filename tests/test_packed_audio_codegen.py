"""Check packed PCM operations against the independent AdvSIMD interpreter."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import gen_orbitals_code_ps5 as gen


def packed_words():
    for size in range(4):
        for op in (0x4E003800, 0x4E007800):
            for d, n, m in ((0, 1, 2), (1, 1, 2), (2, 1, 2), (31, 31, 31)):
                yield op | size << 22 | m << 16 | n << 5 | d
    for op in (0x4F005400, 0x4F000400, 0x6F000400, 0x6F004400, 0x6F005400):
        for imm in range(16, 64):
            for d in (0, 1):
                yield op | imm << 16 | 1 << 5 | d


def test_narrow_rounding_and_accumulate_fall_back():
    for op in (0x0E423820, 0x0F100420, 0x4F102420, 0x2F105420, 0x4F400420,
               0x4F080420, 0x4E421820, 0x4E422820, 0x4F101420):
        assert gen._packed_audio_op(op) is None


def test_pcm_instructions_and_estimates(tmp_path):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("Requires a POSIX host C compiler")
    inc = gen.stage_ps5_hot_cpu_h(gen.DEFAULT_UPSTREAM, tmp_path)
    runtime = gen.DEFAULT_UPSTREAM / "runtime"
    ops = list(packed_words())
    cases = []
    for op in ops:
        expr = gen._packed_audio_op(op)
        assert expr
        cases.append(f"case {op}u: {expr} break;")
    src = tmp_path / "packed.c"
    src.write_text(r"""
#include "cpu.h"
#include <stdio.h>
static void run(CPU *c, u32 w){
  switch(w){
""" + "\n".join(cases) + """
  }
}
static const u32 ops[]={""" + ",".join(map(str,ops)) + r"""};
static u32 seed=1;
static u32 rnd(void){ return seed=1664525u*seed+1013904223u; }
#define MATCH(fn) do { \
  f32 fast=fn(x), ref=(fn)(x); \
  if(memcmp(&fast,&ref,4)){ fprintf(stderr,#fn " %08x\n",bits); return 2; } \
} while(0)
int main(void){
  CPU a={0}, b={0};
  for(unsigned i=0;i<sizeof(ops)/sizeof(*ops);i++){
    u32 op=ops[i];
    for(unsigned t=0;t<256;t++){
      for(unsigned j=0;j<32;j++) for(unsigned k=0;k<4;k++)
        a.v[j].s[k]=t==0 ? 0x8000ffffu : rnd();
      b=a;
      run(&a,op);
      if(!swr_simd(&b,NULL,op) || memcmp(a.v,b.v,sizeof a.v) || a.fpsr!=b.fpsr){
        fprintf(stderr,"op %08x trial %u\n",op,t); return 1;
      }
    }
  }
  // Both signs and both boundaries of each table bucket at every exponent.
  for(u32 i=0;i<(1u<<18);i++){
    u32 bits=((i>>1)<<15) | ((i&1)?32767u:0);
    f32 x;
    memcpy(&x,&bits,4);
    MATCH(swr_frecpe_32); MATCH(swr_frsqrte_32);
    MATCH(fp_recpe32); MATCH(fp_rsqrte32);
  }
  return 0;
}
""")
    exe = tmp_path / "packed"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-O3", "-std=gnu11", "-ffp-contract=off", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", inc, "-I", runtime, src,
                    runtime / "cpu_helpers.c", "-lm", "-o", exe], check=True)
    subprocess.run([exe], check=True, timeout=20)
