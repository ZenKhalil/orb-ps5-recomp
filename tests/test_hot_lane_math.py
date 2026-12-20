"""Compare PS5 hot code against the original floating-point helper bit for bit."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.gen_orbitals_code_ps5 import stage_ps5_hot_cpu_h


def test_ps5_hot_lanes(tmp_path):
    cc = shutil.which("cc")
    if not cc or sys.platform not in ("darwin", "linux"):
        pytest.skip("Requires a POSIX host C compiler")
    root = Path(__file__).resolve().parents[1] / "third_party/upstream"
    inc = stage_ps5_hot_cpu_h(root, tmp_path)
    src = tmp_path / "compare.c"
    src.write_text(r"""
#include "cpu.h"
#include <stdio.h>
#ifndef swr_fop2_32
#error No hot specialization
#endif
static u32 seed=1;
static u32 next(void){ seed=1664525u*seed+1013904223u; return seed; }
int main(void){
  const u32 edge[]={0,0x80000000,1,0x80000001,0x800000,0x807fffff,0x3f800000,
                    0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
                    0x7fc10001,0xffc10001,0x7f810203,0xff810203};
  for(unsigned i=0;i<100256;i++){
    u32 l=i<256 ? edge[i/16] : next(), r=i<256 ? edge[i%16] : next();
    f32 a,b;
    memcpy(&a,&l,4); memcpy(&b,&r,4);
    for(int op=0;op<=6;op++){
      if(swr_fcmz_32(op,a)!=(swr_fcmz_32)(op,a)) return 2;
    }
    for(int rm=0;rm<=4;rm++) for(int u=0;u<=1;u++){
      if(swr_fcvt_32(a,rm,u)!=(swr_fcvt_32)(a,rm,u)) return 3;
    }
    for(int op=4;op<=11;op++){
      f32 fast=swr_fop2_32(op,a,b), ref=(swr_fop2_32)(op,a,b);
      if(memcmp(&fast,&ref,4)){
        fprintf(stderr,"%d %08x %08x\n",op,l,r);
        return 1;
      }
    }
  }
  const f32 cuts[]={-.5f,.5f,-1.5f,1.5f,2.5f,-2.5f,0x1p31f,-0x1p31f,0x1p32f,
                    0x1.fffffep30f,-0x1.fffffep30f,0x1.fffffep31f,0x1.000002p31f};
  for(unsigned i=0;i<sizeof cuts/sizeof cuts[0];++i)
    for(int mode=0;mode<5;mode++) for(int u=0;u<2;u++)
      if(swr_fcvt_32(cuts[i],mode,u)!=(swr_fcvt_32)(cuts[i],mode,u)) return 4;
  return 0;
}
""")
    exe = tmp_path / "compare"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-O3", "-std=gnu11", "-ffp-contract=off", "-ffunction-sections",
                    "-fdata-sections", strip, "-I", inc, "-I", root / "runtime", src,
                    root / "runtime/cpu_helpers.c", "-o", exe, "-lm"], check=True)
    subprocess.run([exe], check=True, timeout=15)
