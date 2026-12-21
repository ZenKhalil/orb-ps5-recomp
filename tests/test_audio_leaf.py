"""Cross-check generated audio loops against ordinary guest register storage."""
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import gen_orbitals_code_ps5 as gen

PC = 0x46B58180
# LDR/STR Q with post-increment, SSHR, ZIP1/2, then SUBS and a back edge.
BODY = [0x3CC10400, 0x3CC10401, 0x4F1F0402, 0x4E423803, 0x4E427804,
        0x3C810423, 0x3C810424]


def translated(monkeypatch, words, *, interior=False):
    monkeypatch.syspath_prepend(str(gen.DEFAULT_UPSTREAM))
    import a64
    import codegen
    end = PC + 4 * len(words)
    f = codegen.Func(PC, range(PC, end, 4), None)
    f.leaders = {PC, PC + 4} if interior else {PC}

    def decode(pc):
        w = words[(pc - PC) // 4]
        return w, gen._packed_audio_op(w) or a64.emit_static(w, pc)

    return codegen.emit_function(SimpleNamespace(decode=decode), f, {PC: f})


def loop(ops):
    return ops + [0xF1000442, 0x54000001 | ((-(len(ops)+1) & 0x7FFFF) << 5), 0xD65F03C0]


@pytest.mark.parametrize("opcode", [
    0xD4000001,  # SVC
    0xD63F0080,  # BLR
    0x94000001,  # BL
    0xD61F0080,  # BR
    0xD4200000,  # BRK
    0x14000800,  # external tail
    0xFFFFFFFF,  # unallocated
])
def test_escaping_code_uses_original_translation(monkeypatch, opcode):
    original = translated(monkeypatch, loop(BODY + [opcode]))
    assert gen._audio_leaf(original, PC) == original


def test_only_static_audio_loops(monkeypatch):
    once = translated(monkeypatch, BODY + [0xD65F03C0])
    assert gen._audio_leaf(once, PC) == once
    original = translated(monkeypatch, loop(BODY))
    assert gen._audio_leaf(original, 0x41580000) == original
    mixed = translated(monkeypatch, loop(BODY + [0x4E21CC02]))
    assert "v_fmla32" in mixed
    assert gen._audio_leaf(mixed, PC) == mixed
    for unexpected in ("opaque(c);", "c->v[c->x[3]]=c->v[2];", "SETS(4,1.f);",
                       "swr_simd(c,M,0);", "v_fmla32(c,32,1,1,1,0);"):
        modified = original.replace("L_46B58180:", "L_46B58180:\n " + unexpected)
        assert gen._audio_leaf(modified, PC) == modified


def test_leaf_preserves_registers_and_output(tmp_path, monkeypatch):
    cc = shutil.which("cc")
    if sys.platform not in ("darwin", "linux") or not cc:
        pytest.skip("Needs a host C compiler")
    inc = gen.stage_ps5_hot_cpu_h(gen.DEFAULT_UPSTREAM, tmp_path)
    src = tmp_path / "loop.c"
    runtime = gen.DEFAULT_UPSTREAM / "runtime"
    parts = ['#include "cpu.h"', 'GuestFn swr_interp_entry;']
    for i, interior in enumerate((False, True)):
        text = translated(monkeypatch, loop(BODY), interior=interior)
        revised = gen._audio_leaf(text, PC)
        assert "ps5_done:" in revised and "ps5_rf.v[2]" in revised
        for prefix, version in (("normal", text), ("revised", revised)):
            parts.append(version.replace("void F_46B58180", f"void {prefix}{i}"))
    parts.append(r"""
static unsigned char in[16384],out[16384],gold[16384];
static void fallback(CPU *c,u64 e){ c->pc=e; c->x[7]=19; c->v[5].d[1]=0x1234; }
int main(void){
  swr_interp_entry=fallback;
  unsigned seed=444;
  for(unsigned i=0;i<sizeof in;i++){seed=1664525u*seed+1013904223u;in[i]=seed>>24;}
  for(int mode=0;mode<5;mode++) for(int n=1;n<=512;n+=7){
    CPU a={0};
    for(int i=0;i<32;i++) for(int j=0;j<4;j++) a.v[i].s[j]=seed=1664525u*seed+1013904223u;
    a.x[0]=(u64)in; a.x[1]=(u64)out; a.x[2]=n; a.x[30]=0x1234;
    CPU b=a;
    u64 entry=0x46B58180u + (mode==2 ? 4 : mode>=3 ? 100 : 0);
    memset(out,0,sizeof out);
    (mode==0 || mode==3 ? normal0 : normal1)(&a,entry);
    memcpy(gold,out,sizeof out);
    memset(out,0,sizeof out);
    (mode==0 || mode==3 ? revised0 : revised1)(&b,entry);
    if(memcmp(&a,&b,sizeof a) || memcmp(out,gold,sizeof out)) return 1;
  }
}
""")
    src.write_text("\n".join(parts))
    binary = tmp_path / "loop"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-O3", "-std=gnu11", "-ffp-contract=off", "-fno-strict-aliasing",
                    "-ffunction-sections", "-fdata-sections", strip, "-I", inc, "-I", runtime,
                    src, runtime / "cpu_helpers.c", "-lm", "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=15)
