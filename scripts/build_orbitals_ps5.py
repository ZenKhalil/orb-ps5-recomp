#!/usr/bin/env python3
# orbitals-ps5-recomp — Cross-compile OrbitalsPCRecomp runtime for PS5 & link eboot.bin (PPSA99201).
# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds liborbitals_rt_ps5.a without modifying upstream OrbitalsPCRecomp, then links & signs
out/PPSA99201/eboot.bin with libnvn_ps5.a + liborbitals_code_ps5.a + PS5 SDK RADV."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_UPSTREAM = PROJECT_ROOT / "third_party" / "upstream"
SDK_ROOT = PROJECT_ROOT / "third_party" / "ps5-sdk"
PS5_DIR = PROJECT_ROOT / "ps5"
TITLE_ID = "PPSA99201"
PS5_CODE_BASE = 0x40000000

RUNTIME_CORE = [
    "plat",
    "mem",
    "kernel",
    "ipc",
    "svc_core",
    "audio",
    "svc_hid",
    "svc_fs",
    "svc_vi",
    "nvdrv",
    "svc_ns2",
    "sm86",
    "gpu",
    "gpu_engines",
    "gpu_3d",
    "loader",
    "main",
    "nvn_hook",
    "nvn_glue",
    "orbitals_settings",
    "orbitals_input",
    "orbitals_buttons",
    "host1x",
    "gpu_nogl",
    "shader_proc",
    "edenvk_stub",
]


def write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def compute_code_contract(upstream: Path) -> str:
    """Compute a stable SWR_CODE_CONTRACT hash (matches switchrecomp.py style)."""
    h = hashlib.sha256()
    for rel in ("runtime/module_abi.h", "runtime/cpu.h"):
        p = upstream / rel
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def stage_runtime_sources(upstream: Path, staged_dir: Path) -> Path:
    """Stage minimal PS5 overrides into build/runtime_ps5/staged/ without touching upstream."""
    rt = upstream / "runtime"
    staged_dir.mkdir(parents=True, exist_ok=True)

    # 1) rt.h: PS5 FW 13.59 verified 3-window identity VA layout (129 GiB mapped inside 256 GiB):
    #      W1 [  1,   2) GiB: CODE (AS_BASE=0x40000000)
    #      W2 [ 64,  80) GiB: HEAP (HEAP_BASE=0x1000000000, 12 GiB Switch 2 heap region)
    #      W3 [144, 256) GiB: ALIAS (64 GiB) + STACK (4 GiB) + KERN (16 GiB)
    #    Strictly below RADV device memory [256, 512) GiB and well inside Switch 2's 39-bit AS.
    rt_h = (rt / "rt.h").read_text(encoding="utf-8")
    rt_h_patched = rt_h.replace(
        "#define AS_SIZE        0x2000000000ull",
        "#define AS_SIZE        0x4000000000ull",
        1,
    ).replace(
        "#define AS_BASE        0x08000000ull",
        f"#define AS_BASE        0x{PS5_CODE_BASE:08X}ull",
        1,
    ).replace(
        "#define HEAP_BASE      0x100000000ull",
        "#define HEAP_BASE      0x1000000000ull",
        1,
    )
    thread_flag = "  int is_main;"
    if rt_h_patched.count(thread_flag) != 1:
        raise ValueError("Expected one main-thread flag")
    rt_h_patched = rt_h_patched.replace(
        thread_flag, "  int is_main, ps5_smx_boosted, ps5_wwise;\n"
        "  unsigned audio_checks, audio_hits, audio_misses; int audio_helper;\n"
        "  u32 ps5_smx_handle; uintptr_t ps5_smx_event; u64 smx_return_ns, smx_block_ns, smx_cpu_ns;"
    )
    rt_h_patched = rt_h_patched.replace(
        "#include <string.h>\n", """#include <string.h>
static inline int orbitals_audio_trace_enabled(void){
  const char* value=getenv("SWR_AUDIO_IPC_TRACE");
  return value && value[0]=='1' && !value[1];
}
""", 1
    )
    unmap_decl = "int  mem_unmap(u64 addr, u64 size);"
    if rt_h_patched.count(unmap_decl) != 1:
        raise ValueError("Expected one mem_unmap declaration")
    rt_h_patched = rt_h_patched.replace(
        unmap_decl, unmap_decl + "\nint mem_unmap_with(u64 addr,u64 size,void (*before)(void*),void* ctx);"
    )
    write_if_changed(staged_dir / "rt.h", rt_h_patched)

    # Skip the generic first-twelve-commands logger for audio too. It uses
    # the same synchronous file logger as the detailed service trace.
    ipc_c = (rt / "ipc.c").read_text(encoding="utf-8")
    ipc_edits = {
        '&& getenv("SWR_AUDIO_IPC_TRACE"))': '&& orbitals_audio_trace_enabled())',
        'if((g_title_id>>56)==0x04 && !getenv("SWR_TRACE_OFF"))':
            'if((g_title_id>>56)==0x04 && !getenv("SWR_TRACE_OFF") &&\n'
            '     ((strncmp(obj->name,"aud",3) && strncmp(obj->name,"IAudio",6)) || orbitals_audio_trace_enabled()))',
    }
    for old, new in ipc_edits.items():
        if ipc_c.count(old) != 1:
            raise ValueError(f"Expected one IPC trace anchor: {old}")
        ipc_c = ipc_c.replace(old, new)
    write_if_changed(staged_dir / "ipc.c", ipc_c)

    # 1b) mem.c: place alias/stack/kern in W3 [144, 256) GiB and mark OS/RADV/heap holes MS_INACCESSIBLE
    mem_c = (rt / "mem.c").read_text(encoding="utf-8")
    mem_c = mem_c.replace(
        "u64 g_alias_size=0x1000000000ull, g_stack_base=0x1300000000ull, g_kern_base=0x1400000000ull, g_kern_end=0x1800000000ull;",
        "u64 g_alias_size=0x1000000000ull, g_stack_base=0x3400000000ull, g_kern_base=0x3500000000ull, g_kern_end=0x3900000000ull;",
        1,
    ).replace(
        "u64 g_heap_region=0x200000000ull, g_alias_base=0x300000000ull;",
        "u64 g_heap_region=0x200000000ull, g_alias_base=0x2400000000ull;",
        1,
    ).replace(
        "  g_alias_base=HEAP_BASE+g_heap_region;",
        "  g_alias_base=0x2400000000ull; /* PS5 W3 [144,256)GiB */",
        1,
    ).replace(
        'MemBlock h={0x7FFE0000ull,0x10000,MS_INACCESSIBLE,0,0,0,0}; ins_at(0,h); LOG("memory: identity mapped, guest address == host address\\n"); return; }',
        'MemBlock h0={0x7FFE0000ull,0x10000,MS_INACCESSIBLE,0,0,0,0}; ins_at(0,h0); '
        'MemBlock h1={0x0080000000ull,0x0F80000000ull,MS_INACCESSIBLE,0,0,0,0}; ins_at(1,h1); '
        'MemBlock h2={0x1400000000ull,0x1000000000ull,MS_INACCESSIBLE,0,0,0,0}; ins_at(2,h2); '
        'LOG("memory: PS5 3-window identity mapped [1,2)G + [64,80)G + [144,256)G\\n"); return; }',
        1,
    )
    write_if_changed(staged_dir / "mem.c", mem_c)

    # 2) plat.c: PS5 VM, FreeBSD ucontext mc_rip, 4 MiB thread stack cap, DMEM pread backing, no zenity spawn
    plat_c = (rt / "plat.c").read_text(encoding="utf-8")
    plat_c = '#include "orbitals_plat_ps5.h"\n' + plat_c
    plat_c = plat_c.replace(
        "int plat_thread(PThreadFn fn, void* arg, size_t stack){\n"
        "  TArg* a=malloc(sizeof *a); a->fn=fn; a->arg=arg; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at,stack);",
        "int plat_thread(PThreadFn fn, void* arg, size_t stack){\n"
        "  if(stack < ORBITALS_PS5_MIN_STACK_B) stack = ORBITALS_PS5_MIN_STACK_B;\n"
        "  if(stack > ORBITALS_PS5_GUEST_STACK_B) stack = ORBITALS_PS5_GUEST_STACK_B;\n"
        "  TArg* a=malloc(sizeof *a); a->fn=fn; a->arg=arg; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at,stack);",
        1,
    )
    plat_c = plat_c.replace(
        "u8* plat_vm_reserve(u64 size){ void* p=mmap(NULL,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0); return p==MAP_FAILED? NULL : (u8*)p; }",
        "u8* plat_vm_reserve(u64 size){ return (u8*)orbitals_vm_reserve_any(size); }",
        1,
    )
    # A missing per-thread clock must never turn an uninitialized timespec
    # into apparent guest CPU usage. Zero marks an unavailable reading.
    cpu_clock = "struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);"
    if plat_c.count(cpu_clock) != 1:
        raise ValueError("Unexpected thread CPU clock")
    plat_c = plat_c.replace(cpu_clock, "struct timespec ts; if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)) return 0;")
    plat_ns_anchor = "u64 plat_ns(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return (u64)ts.tv_sec*1000000000ull+ts.tv_nsec; }"
    assert plat_ns_anchor in plat_c, "plat.c plat_ns anchor missing"
    plat_c = plat_c.replace(
        plat_ns_anchor,
        "extern uint64_t plat_now_ns(void);\nu64 plat_ns(void){ return (u64)plat_now_ns(); }",
        1,
    )
    plat_c = plat_c.replace(
        "void plat_vm_readonly(u8* p, u64 size){ mprotect(p,size,PROT_READ); }\n"
        "int plat_vm_commit(u8* p, u64 size){ return mprotect(p,size,PROT_READ|PROT_WRITE); }",
        "void plat_vm_readonly(u8* p, u64 size){ (void)orbitals_vm_protect(p,size,1); }\n"
        "int plat_vm_commit(u8* p, u64 size){ return orbitals_vm_commit(p,size); }",
        1,
    )
    plat_c = plat_c.replace(
        "  void* a=mmap((void*)AS_BASE,AS_SIZE-AS_BASE,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE|MAP_FIXED_NOREPLACE,-1,0);\n"
        "  if(a!=(void*)AS_BASE){ if(a!=MAP_FAILED) munmap(a,AS_SIZE-AS_BASE); fatal(\"Could not reserve the game's addresses (%llx-%llx) for renderer=vulkan.\",(unsigned long long)AS_BASE,(unsigned long long)AS_SIZE); }\n"
        "  /* page 0 zeroed, as in the normal mode: games read NULL+offset and expect 0. Linux only allows it when\n"
        "     vm.mmap_min_addr is 0 (sudo sysctl vm.mmap_min_addr=0); otherwise those reads crash */\n"
        "  { void* z=mmap((void*)0,0x10000,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE,-1,0);\n"
        "    if(z!=(void*)0){ if(z!=MAP_FAILED) munmap(z,0x10000); WARN(\"memory: page 0 can't be mapped (vm.mmap_min_addr is not 0): a game that reads through a NULL pointer will crash; run  sudo sysctl vm.mmap_min_addr=0  to allow it\\n\"); }\n"
        "    else LOG(\"memory: page 0 mapped (NULL reads give 0)\\n\"); }",
        "  if(!orbitals_vm_reserve_identity(AS_BASE, AS_SIZE-AS_BASE)){\n"
        "    fatal(\"PS5: could not reserve guest identity range (%llx-%llx) for renderer=vulkan.\",(unsigned long long)AS_BASE,(unsigned long long)AS_SIZE);\n"
        "  }\n"
        "  LOG(\"memory: PS5 DMEM identity range reserved (%llx-%llx)\\n\",(unsigned long long)AS_BASE,(unsigned long long)AS_SIZE);",
        1,
    )
    plat_c = plat_c.replace(
        "void plat_vm_decommit(u8* p, u64 size){ madvise(p,size,MADV_DONTNEED); mprotect(p,size,PROT_NONE); }",
        "void plat_vm_decommit(u8* p, u64 size){ (void)orbitals_vm_decommit(p,size); }",
        1,
    )
    plat_c = plat_c.replace(
        "int plat_pread(FILE* f, void* buf, u64 size, u64 off){ return (int)pread(fileno(f),buf,size,(off_t)off); }",
        "int plat_pread(FILE* f, void* buf, u64 size, u64 off){ (void)orbitals_vm_back_range((uint64_t)(uintptr_t)buf, size, 1); return (int)pread(fileno(f),buf,size,(off_t)off); }",
        1,
    )
    plat_c = plat_c.replace("uc->uc_mcontext.gregs[REG_RIP]", "uc->uc_mcontext.mc_rip")
    plat_c = plat_c.replace("((ucontext_t*)uc)->uc_mcontext.gregs[REG_RIP]", "((ucontext_t*)uc)->uc_mcontext.mc_rip")
    plat_c = plat_c.replace("#include <spawn.h>\n#include <sys/wait.h>", "/* PS5: no spawn/wait */")
    plat_c = re.sub(
        r"static void reap\(void\* p\)\{.*?void plat_message\(const char\* text, int error, int wait\)\{.*?\n  if\(wait\) reap\(\(void\*\)\(size_t\)pid\); else plat_thread\(reap,\(void\*\)\(size_t\)pid,1u<<20\); \}",
        "void plat_message(const char* text, int error, int wait){ (void)error; (void)wait; if(text) orbitals_ps5_klog(text); }",
        plat_c,
        count=1,
        flags=re.S,
    )
    plat_c = plat_c.replace(
        "void plat_install_crash_handler(void){\n"
        "  struct sigaction sa; memset(&sa,0,sizeof sa); sa.sa_sigaction=sighandler; sa.sa_flags=SA_SIGINFO|SA_ONSTACK;\n"
        "  static char altstack[65536]; stack_t ss; ss.ss_sp=altstack; ss.ss_size=sizeof altstack; ss.ss_flags=0; sigaltstack(&ss,NULL);\n"
        "  sigaction(SIGSEGV,&sa,NULL); sigaction(SIGBUS,&sa,NULL); sigaction(SIGILL,&sa,NULL); sigaction(SIGFPE,&sa,NULL); }",
        "void plat_install_crash_handler(void){ orbitals_vm_install_fault_handlers(); }",
        1,
    )
    assert "void plat_thread_low_priority(void){ }" in plat_c, "plat.c low_priority anchor missing"
    assert "void plat_thread_high_priority(void){ }" in plat_c, "plat.c high_priority anchor missing"
    plat_c = plat_c.replace(
        "void plat_thread_low_priority(void){ }",
        "extern int32_t scePthreadSetprio(pthread_t thread, int prio);\n"
        "void plat_thread_low_priority(void){ (void)scePthreadSetprio(pthread_self(), 735); }",
        1,
    )
    plat_c = plat_c.replace(
        "void plat_thread_high_priority(void){ }",
        "void plat_thread_high_priority(void){ (void)scePthreadSetprio(pthread_self(), 630); }",
        1,
    )
    # Avoid synchronous file flushes on every routine log message.
    log_open = 'g_logf=fopen(p,"w");'
    assert plat_c.count(log_open) == 1
    plat_c = plat_c.replace(log_open, r"""
g_logf=fopen(p,"w");
    if(g_logf){
      static char log_buffer[65536];
      setvbuf(g_logf,log_buffer,_IOFBF,sizeof log_buffer);
    }
    """, 1)

    log_flush = "fflush(g_logf);"
    assert plat_c.count(log_flush) == 1
    plat_c = plat_c.replace(log_flush, r"""
    static u64 last_flush;
    const u64 log_flush_interval_ns=250000000ull;
    static int sync_log=-1;
    if(sync_log<0){
      const char* e=getenv("ORBITALS_PS5_SYNC_LOG");
      sync_log=e && *e=='1';
    }
    if(lvl<=0 || g_verbose>=2 || sync_log ||
       !last_flush || now-last_flush>=log_flush_interval_ns){
      if(fflush(g_logf)==0) last_flush=now;
    }
    """, 1)

    # Read the timestamp under the lock to keep it ordered across threads.
    log_clock = "  static u64 t0; u64 now=plat_ns(); if(!t0) t0=now;"
    assert plat_c.count(log_clock) == 1
    plat_c = plat_c.replace(log_clock, "  pm_lock(&g_logm);\n" + log_clock, 1)

    old_lock = "  pm_lock(&g_logm);\n  if(!g_logf)"
    assert plat_c.count(old_lock) == 1
    plat_c = plat_c.replace(old_lock, "  if(!g_logf)", 1)
    write_if_changed(staged_dir / "plat.c", plat_c)

    # 3) audio.c + audio_queue.h: PS5 libSceAudioOut 240<->256 ring, high-priority output worker,
    #    bounded playback correction in both timing modes, gentle catchup, and re-prime
    #    after empty fade-out so queue=0 never buzzes at 100 Hz.
    aq_h = (rt / "audio_queue.h").read_text(encoding="utf-8")
    # Traverse the playback ring without division in the per-frame hot path.
    aq_ring_edits = {
        "  for(unsigned i=0;i<take;i++){\n"
        "    unsigned at=(q->head+q->count+i)%q->capacity;":
            "  if(!take) return 0;\n"
            "  unsigned at=q->head+q->count;\n"
            "  if(at>=q->capacity) at-=q->capacity;\n"
            "  for(unsigned i=0;i<take;i++){",
        "q->pcm[at*2+ch]=isfinite(x)?x:0; }":
            "q->pcm[at*2+ch]=isfinite(x)?x:0; }\n"
            "    if(++at==q->capacity) at=0;",
        "q->head=(q->head+1)%q->capacity;":
            "if(++q->head==q->capacity) q->head=0;",
    }
    for old, new in aq_ring_edits.items():
        if aq_h.count(old) != 1:
            raise ValueError(f"Expected one playback ring anchor: {old}")
        aq_h = aq_h.replace(old, new, 1)
    # The legacy renderer can discard excess startup padding. Live playback
    # uses a separate check under queue_lock with all active sources visible.
    silence = "while(q->count>2*q->reserve &&"
    if aq_h.count(silence) != 1:
        raise ValueError("Expected one audio queue startup padding check")
    aq_h = aq_h.replace(silence, "while(!q->catchup_margin && !q->primed && q->count>2*q->reserve &&")
    aq_anchor = (
        "  double target=smooth?(double)q->count/(double)q->reserve:1.0;\n"
        "  if(target>1) target=1; if(target<.02) target=.02;\n"
        "  if(!smooth) q->rate=1;"
    )
    assert aq_anchor in aq_h, "audio_queue.h target/floor anchor missing"
    # Older installations can keep audio_slowdown=1 in their writable INI.
    # Smooth the transition in that mode, never scale speech to the fill level.
    aq_h = aq_h.replace(
        "  /* 100ms is the adaptive reserve. a producer giving half real time ends up around half speed, playback never\n"
        "     speeds up to throw away backlog */",
        "  /* Both modes use the same small speed corrections. Smooth mode ramps between them. */",
    )
    aq_h = aq_h.replace(
        aq_anchor,
        "  /* Preserve recovered audio during repeated gaps without changing\n"
        "     the normal startup buffer or slowing playback further. */\n"
        "  q->empty_tail=0;\n"
        "  unsigned high=q->reserve+(q->catchup_margin ? q->catchup_margin : q->reserve);\n"
        "  unsigned before=q->since_push;\n"
        "  if((q->primed || q->recovery_frames) && before<2*q->reserve) q->since_push+=frames;\n"
        "  if(!q->catchup_margin){ q->recovery_frames=0; q->stall_frames=0; }\n"
        "  else {\n"
        "    /* Enter recovery after a 60 ms gap. While it is active, another gap\n"
        "       long enough to empty a normal 40 ms queue renews the window. */\n"
        "    if((before<2*q->reserve && q->since_push>=2*q->reserve) ||\n"
        "       (q->stall_frames && before<high && q->since_push>=high)) q->stall_frames=ORBITALS_STALL_WINDOW;\n"
        "    else q->stall_frames=q->stall_frames>frames ? q->stall_frames-frames : 0;\n"
        "    if(q->primed && (before>q->reserve || q->count<q->catchup_margin)) q->recovery_frames=48000;\n"
        "    else q->recovery_frames=q->recovery_frames>frames ? q->recovery_frames-frames : 0;\n"
        "  }\n"
        "  /* Keep 70-80 ms during repeated stalls. After 200 ms without a\n"
        "     shortage, start returning to normal even if the window is open. */\n"
        "  int recent_stall=q->stall_frames && q->recovery_frames>48000-9600;\n"
        "  if(recent_stall) high+=4*q->catchup_margin;\n"
        "  else if(q->recovery_frames) high+=2*q->catchup_margin;\n"
        "  /* After 100 ms without a new shortage, rebuild to 55 ms. This\n"
        "     retains one more 5 ms packet for the next burst while keeping\n"
        "     the 60 ms catch-up threshold and normal startup unchanged. */\n"
        "  unsigned low=q->reserve;\n"
        "  /* Smooth mode already ramps back over many samples. Raising its\n"
        "     target here prolongs the ramp after supply has stabilized. */\n"
        "  if(!smooth && recent_stall) low+=4*q->catchup_margin;\n"
        "  else if(!smooth && q->recovery_frames && q->recovery_frames<48000-4800)\n"
        "    low=high-q->catchup_margin/2;\n"
        "  double target=(q->count > high) ? 1.015 : (q->count < low ? 0.992 : 1.0);\n"
        "  /* Buffered playback leaves speech at its recorded rate inside\n"
        "     the target band. Only correct clock drift outside that band. */\n"
        "  if(q->buffer_frames && q->catchup_margin)\n"
        "    /* Let a 100 ms change of target unwind at clock-drift speed. */\n"
        "    target=!q->auto_reserve && q->count>q->buffer_frames+5760 ? 1.015 :\n"
        "           q->count>q->buffer_frames+480 ? 1.001 :\n"
        "           q->count+240<q->buffer_frames ? .999 : 1.;\n"
        "  /* Near the low end of the reserve, correct drift before the next\n"
        "     full packet is due. Limit the correction to one part per thousand. */\n"
        "  if(q->auto_reserve && q->primed && q->buffer_frames<q->auto_reserve){\n"
        "    double error=(double)q->count-q->buffer_frames;\n"
        "    double band=q->buffer_frames<=20*48 ? 120.0 : 240.0;\n"
        "    target=1.0+(error < -band ? -.001 : error > band ? .001 : error/(1000.0*band));\n"
        "  }\n"
        "  if(q->native_rate) target=q->clock_ratio>0. ? q->clock_ratio : 1.;\n"
        "  if(!smooth || q->native_rate) q->rate=target;",
        1,
    )
    # Catch-up can cross two source frames in one output frame. Keep the interpolation phase fractional.
    aq_step = "    if(q->phase>=1){ q->phase-=1; swr_aq_pop(q); }"
    assert aq_step in aq_h, "audio_queue.h phase step anchor missing"
    aq_h = aq_h.replace(aq_step, "    while(q->phase>=1){ q->phase-=1; if(q->count) swr_aq_pop(q); }", 1)
    # Keep the longer fallback for normal playback. Low-latency streams should
    # resume a partial burst within their configured priming interval.
    policy = {
        "#define SWR_AUDIO_QUEUE_H":
            "#define SWR_AUDIO_QUEUE_H\n\nenum { ORBITALS_STALL_WINDOW = 400 * 48 }; /* 400 ms at 48 kHz */",
        "  unsigned reserve,prime;":
            "  unsigned prime_timeout,catchup_margin,recovery_frames,since_push,stall_frames,empty_tail;\n"
            "  unsigned buffer_frames,auto_reserve,steady_ticks,paired_ticks,start_limit,native_rate;\n  double clock_ratio;\n  unsigned reserve,prime;",
        "      q->waiting++;":
            "      if(!q->buffer_frames || !q->catchup_margin || q->count) q->waiting++;",
        "q->accepted+=take; return take;": "q->accepted+=take; q->since_push=0; return take;",
        "q->prime=2400; return": "q->prime=2400; q->prime_timeout=9600u; return",
        "q->waiting>=q->prime":
            "q->waiting>=q->prime_timeout ||\n"
            "                      (q->start_limit && q->waiting>=q->start_limit)",
        "swr_aq_pop(q); q->primed=1;":
            "swr_aq_pop(q); q->start_limit=0; q->primed=1;",
    }
    for old, new in policy.items():
        if aq_h.count(old) != 1:
            raise ValueError(f"Expected one audio queue priming anchor: {old}")
        aq_h = aq_h.replace(old, new)
    # A fully depleted automatic queue needs a reserve again. Limit the
    # wait once samples return so a late write does not cost a cold start.
    aq_reprime_anchor = "      q->envelope-=1.f/240.f; if(q->envelope<0) q->envelope=0; continue;"
    assert aq_reprime_anchor in aq_h, "audio_queue.h re-prime anchor missing"
    aq_h = aq_h.replace(
        aq_reprime_anchor,
        """      q->envelope-=1.f/240.f;
      if(q->envelope<=0.f){
        q->envelope=0.f; q->primed=0; q->waiting=q->stall_frames ? q->prime_timeout : 0;
        if(q->auto_reserve){
          /* Small writes can take longer to recover from a sustained gap.
             Wait for at most half the startup reserve in that case. */
          unsigned refill=q->auto_reserve>210*48 ? 110*48 : 80*48;
          if(q->since_push>=q->reserve && q->auto_reserve/2>refill)
            refill=q->auto_reserve/2;
          /* The worker can change the startup target on the next tick.
             Measure the restart from returning samples independently. */
          q->waiting=0;
          q->start_limit=refill;
        }
      }
      continue;""",
        1,
    )
    # Crossfade to the real samples as soon as the producer refills the queue.
    # Advancing the source here keeps repeated short underruns from adding delay.
    fade_in = """    if(q->envelope<1){
      q->envelope+=1.f/240.f; if(q->envelope>1) q->envelope=1;
      out[i*2]=q->previous[0]*q->envelope; out[i*2+1]=q->previous[1]*q->envelope;
      continue;
    }"""
    fade_changes = {
        "    if(!q->count){":
            """    /* Finish a stall fade before restarting. A partial packet
       arriving mid-fade must not pulse the output back to full volume. */
    if(!q->count || (q->auto_reserve && q->stall_frames && q->envelope<1.f)){""",
        "      } else { out[i*2]=out[i*2+1]=0; continue; }":
            """      } else {
        /* Count only silence after the source and its fade have run out. */
        if(!q->count) ++q->empty_tail;
        out[i*2]=out[i*2+1]=0; continue;
      }""",
        "  float previous[2],envelope;": "  OrbitalsAudioFade fade; float previous[2],envelope;",
        "      out[i*2]=q->previous[0]*q->envelope;\n      out[i*2+1]=q->previous[1]*q->envelope;":
            "      orbitals_audio_hold(&q->fade,q->previous,q->envelope,out+i*2);",
        "q->envelope=0.f; q->primed=0;": "q->fade.last[0]=q->fade.last[1]=0.f; q->envelope=0.f; q->primed=0;",
        fade_in: "    q->envelope=1.f;",
        "    q->rate+=(target-q->rate)*.0005;":
            "    orbitals_audio_resume(&q->fade,out+i*2);\n    q->rate+=(target-q->rate)*.0005;",
    }
    for old, new in fade_changes.items():
        if aq_h.count(old) != 1:
            raise ValueError(f"Expected one audio queue recovery anchor: {old}")
        aq_h = aq_h.replace(old, new)
    aq_h = '#include "orbitals_audio_fade.h"\n' + aq_h
    write_if_changed(staged_dir / "orbitals_audio_fade.h", (PS5_DIR / "orbitals_audio_fade.h").read_text(encoding="utf-8"))
    write_if_changed(staged_dir / "audio_queue.h", aq_h)

    audio_c = (rt / "audio.c").read_text(encoding="utf-8")
    audio_c = '#include "orbitals_plat_ps5.h"\n' + audio_c
    assert "int g_opt_audio_slowdown=1;" in audio_c, "audio.c g_opt_audio_slowdown anchor missing"
    audio_c = audio_c.replace("int g_opt_audio_slowdown=1;", "int g_opt_audio_slowdown=0;", 1)
    audio_c = audio_c.replace("lossless output queue, adaptive smooth slowdown enabled (F1)",
                              "48 kHz output queue, bounded playback rate")
    prime_mode = "output_queue.prime= on? 960 : 2400;"
    if audio_c.count(prime_mode) != 1:
        raise ValueError("Expected one low-latency audio configuration")
    audio_c = audio_c.replace(prime_mode, prime_mode + "\n  output_queue.prime_timeout=on ? output_queue.prime : 9600u;")
    audio_c = re.sub(
        r"/\* SDL2 is optional and loaded at run time.*?\n#endif",
        "static void device_close(void){ orbitals_audio_ps5_close(); }\n"
        "static int host_open(void){ return orbitals_audio_ps5_open(); }\n"
        "#endif",
        audio_c,
        count=1,
        flags=re.S,
    )
    # Keep the output clock running when the initial port open fails.
    # Alternate upstream mixers may already manage their own device lifecycle.
    port_recovery = {
        "static int host_open(void){ return orbitals_audio_ps5_open(); }": (
            "static int host_open(void){\n"
            "  static u64 retry_at;\n"
            "  u64 now=plat_ns();\n"
            "  if(now<retry_at || audio_stopping()) return 0;\n"
            "  if(orbitals_audio_ps5_open()) return 1;\n"
            "  retry_at=now+1000000000ull;\n"
            "  return 0;\n"
            "}"
        ),
        "static int host_ready,host_tried;": "static int host_ready;",
        "if(!host_tried){ host_tried=1; host_ready=host_open(); }": "if(!host_ready) host_ready=host_open(); ",
        "  host_tried=1; host_ready=host_open();\n  if(host_ready && swr_aq_init(":
            "  host_ready=host_open();\n  if(swr_aq_init(",
        "  if(!host_ready) return;\n  if(!__atomic_load_n(&worker_running":
            "  if(!__atomic_load_n(&worker_running",
    }
    if all(audio_c.count(old) == 1 for old in port_recovery):
        for old, new in port_recovery.items():
            audio_c = audio_c.replace(old, new, 1)
    # Allow catch-up writes to rebuild the device queue after late wakes.
    # This is a high-water mark, not the device's startup threshold.
    audio_c = audio_c.replace(
        "while(sdl.queued(device)>48000*4/20 && !audio_stopping()) plat_sleep_ns(1000000);",
        "while(orbitals_audio_ps5_queued_bytes()>48000*4/25 && !audio_stopping()) plat_sleep_ns(1000000);",
        1,
    )
    audio_c = audio_c.replace(
        "while(sdl.queue(device,dst,frames*4)!=0 && !audio_stopping()) plat_sleep_ns(5000000);",
        """/* Keep the PCM prefix and let late packets replace only the empty tail. */
  unsigned pad=orbitals_limit_padding(&live_limiter,frames,empty_tail);
  for(unsigned i=(frames-pad)*2;i<frames*2;i++) if(dst[i]){ pad=0; break; }
  /* A drain between the two writes needs a complete device grain. */
  if(pad && pad<frames && orbitals_audio_ps5_queued_bytes()<4u*ORB_AUDIO_GRAIN) pad=0;
  if(frames>pad)
    while(orbitals_audio_ps5_write_s16(dst,frames-pad)!=0 && !audio_stopping()) plat_sleep_ns(2000000);
  if(pad)
    while(orbitals_audio_ps5_pad(pad)!=0 && !audio_stopping()) plat_sleep_ns(2000000);""",
        1,
    )
    assert "#if defined(_WIN32)\n  plat_thread_high_priority();\n#endif" in audio_c, "audio.c prio anchor missing"
    audio_c = audio_c.replace(
        "#if defined(_WIN32)\n  plat_thread_high_priority();\n#endif",
        "  plat_thread_high_priority();",
        1,
    )
    # At a fractional position on the last sample, the interpolation partner
    # belongs to the next wave. Peek without advancing the live voice.
    for old, new in (
        ("u8 loop,slot; } Wave;", "u8 loop,slot,end_of_stream; } Wave;"),
        ("w->loop=p[0x18];", "w->loop=p[0x18]; w->end_of_stream=p[0x19];"),
    ):
        if audio_c.count(old) != 1:
            raise ValueError(f"Expected one renderer wave field: {old}")
        audio_c = audio_c.replace(old, new, 1)
    boundary = "  if(n>=w->end) n=w->end-1;"
    if audio_c.count(boundary) != 1:
        raise ValueError("Expected one renderer wave boundary")
    audio_c = audio_c.replace(boundary, r"""  if(n==w->end && (w->loop || (!w->end_of_stream && v->nq>1))){
    if(format==6){
      if(channels!=1) return 0;
      /* Reuse loop context and predictor carry without consuming the wave. */
      Voice peek=*v;
      peek.pos=(double)w->end-w->start;
      normalize(&peek,format,co);
      return ad_sample(&peek,&peek.q[0],peek.q[0].start,co);
    }
    if(!w->loop) w=&v->q[1];
    n=w->start;
  }else if(n>=w->end) n=w->end-1;""", 1)

    # With no speaker mask or routing matrix, use the same channel order
    # as the system mixer. Keep explicit guest routes and 5.1 sink gains.
    audio_c = '#include "orbitals_smx_downmix.h"\nstatic int dialogue_focus;\n' + audio_c
    surround_fallback = """          } else { unsigned side=ch==1 || ch==5?1:0; for(unsigned f=0;f<produced;f++) stereo[f*2+side]+=decoded[ch][f]; }"""
    corrected_fallback = """          } else if(channels>2){
            float gains[2];
            orbitals_voice_gains(channels,ch,gains);
            if(dialogue_focus && channels==6){
              gains[0]*=orbitals_focus_gain(ch); gains[1]*=orbitals_focus_gain(ch);
            }
            for(unsigned f=0;f<produced;f++){
              stereo[f*2]+=decoded[ch][f]*gains[0];
              stereo[f*2+1]+=decoded[ch][f]*gains[1];
            }
          } else { for(unsigned f=0;f<produced;f++) stereo[f*2+ch]+=decoded[ch][f]; }"""
    routing_edits = {
        # An unused or out-of-range sink slot has no signal. Mapping it
        # to input zero would feed the left speaker into the other channels.
        "    for(unsigned j=0;j<ninput;j++) if(inputs[j]>=nbuf[final]) inputs[j]=0;\n": "",
        "for(unsigned j=0;j<ninput;j++) ch[j]=a->mix[(final*NC+inputs[j])*NF+f];":
            "for(unsigned j=0;j<ninput;j++) if(inputs[j]<nbuf[final]) ch[j]=a->mix[(final*NC+inputs[j])*NF+f];",
        "for(unsigned j=0;j<ninput;j++) for(unsigned f=0;f<NF;f++){ float x=fabsf(a->mix[(final*NC+inputs[j])*NF+f]);":
            "for(unsigned j=0;j<ninput;j++) if(inputs[j]<nbuf[final]) for(unsigned f=0;f<NF;f++){ float x=fabsf(a->mix[(final*NC+inputs[j])*NF+f]);",
        surround_fallback: corrected_fallback,
        "    float l=ch[0],r=channels>1?ch[1]:ch[0];":
            "    if(dialogue_focus) orbitals_focus_surround(ch,channels);\n"
            "    float l=ch[0],r=channels>1?ch[1]:ch[0];",
        "    float downmix[4]={1.f,.70710678f,.5f,.70710678f};":
            """    float downmix[4]={1.f,.70710678f,.5f,.70710678f};
    /* A custom sink matrix below always takes precedence. */
    if(dialogue_focus){
      downmix[0]=.70710678f; downmix[2]=.25f; downmix[3]=.5f;
    }""",
        "else if(dest>=0){ routing[ch]":
            "else if(dest>=0 && channels>2 && nbuf[dest]>=2 && nbuf[dest]<=6 && nbuf[dest]!=channels){\n"
            "            orbitals_voice_route(channels,ch,nbuf[dest],routing[ch]);\n"
            "            /* A submix may still feed a surround sink with its own gains. */\n"
            "            if(dialogue_focus && channels==6 && dest==map[0]) for(unsigned k=0;k<nbuf[dest];k++)\n"
            "              routing[ch][k]*=orbitals_focus_gain(ch);\n"
            "          } else if(dest>=0){ routing[ch]",
        "    if(channels==6){ l+=.70710678f*(ch[2]+ch[4])+.5f*ch[3]; r+=.70710678f*(ch[2]+ch[5])+.5f*ch[3]; }":
            "    if(channels>2) orbitals_smx_add_surround(ch,channels,&l,&r);",
        "      stereo[f*2]+=l*volume; stereo[f*2+1]+=r*volume;":
            "      else if(ninput>2) orbitals_smx_add_surround(ch,ninput,&l,&r);\n"
            "      stereo[f*2]+=l*volume; stereo[f*2+1]+=r*volume;",
    }
    for old, new in routing_edits.items():
        if audio_c.count(old) != 1:
            raise ValueError(f"Expected one audio routing anchor: {old}")
        audio_c = audio_c.replace(old, new, 1)
    # Low-latency streams normally start gentle catch-up above 40 ms.
    margin = "output_queue.prime_timeout=on ? output_queue.prime : 9600u;"
    assert audio_c.count(margin) == 1
    audio_c = audio_c.replace(
        margin,
        margin + "\n  /* Time spent idle before OpenStream is not buffered audio. */\n"
        "  if(on && output_queue.buffer_frames && !output_queue.catchup_margin && !output_queue.primed)\n"
        "    output_queue.waiting=0;\n"
        "  if(!on) output_queue.auto_reserve=output_queue.steady_ticks=output_queue.paired_ticks=0;\n"
        "  __atomic_store_n(&audio_small_writer,0,__ATOMIC_RELAXED);\n"
        "  output_queue.catchup_margin=on ? 480u : 0u;\n"
        "  output_queue.native_rate=audio_native_rate();\n"
        "  if(on && output_queue.buffer_frames)\n"
        "    output_queue.prime=output_queue.prime_timeout=output_queue.buffer_frames;",
        1,
    )
    # Direct output ports and renderers run in parallel with the system mixer.
    # Preserve the public submit function for the primary system stream.
    audio_h = (rt / "audio.h").read_text(encoding="utf-8")
    submit = "void swr_audio_submit_at(const float* samples,unsigned frames,u64 sample_end)"
    source_submit = "void orbitals_audio_submit_source(const void* owner,const float* samples,unsigned frames,u64 sample_end)"
    declaration = "void swr_audio_submit_at("
    if audio_h.count(declaration) != 1:
        raise ValueError("Expected one audio submission declaration")
    audio_h = audio_h.replace(
        declaration, source_submit + ";\nvoid orbitals_audio_detach(const void* owner);\n"
        "void orbitals_audio_flush_source(const void* owner);\n"
        "void orbitals_audio_restart_source(const void* owner);\n"
        "int orbitals_audio_threaded(void);\n"
        "int orbitals_audio_can_stage(int large_ring);\n"
        "int orbitals_audio_buffered(void);\n"
        "void orbitals_audio_buffer_option(const char* value);\n"
        "void orbitals_audio_size_buffer(unsigned packet_frames);\n"
        "void orbitals_audio_note_poll(u64 now);\n"
        "void orbitals_audio_note_backlog(unsigned frames);\n"
        "void orbitals_audio_note_retry_poll(void);\n"
        "void orbitals_audio_note_retry(void);\n"
        "void orbitals_audio_note_offer(void);\n"
        "void orbitals_audio_note_writer(unsigned packet);\n"
        "void orbitals_audio_dialogue_option(const char* value);\n"
        "int orbitals_audio_dialogue_enabled(void);\n"
        "unsigned orbitals_audio_room(const void* owner,unsigned limit);\n" + declaration
    )
    write_if_changed(staged_dir / "audio.h", audio_h)
    source_edits = {
        "static void host_write(const float* samples,unsigned frames){":
            "static void host_write_packet(const float* samples,unsigned frames,unsigned empty_tail){",
        "static void audio_output_worker(void* unused){":
            """static void host_write(const float* samples,unsigned frames){
  host_write_packet(samples,frames,0);
}
static void audio_output_worker(void* unused){""",
        "  u64 next=plat_ns();": "  u64 next=plat_ns(),last_render=next,late_until=0,empty_until=0;\n"
            "  AudioDeviceClock device_clock={0};\n  u64 supply_check=0, supply_frames=0;\n  unsigned reliable=0;\n"
            "  unsigned refills=0, restart_mark=0, offer_mark=0, padding=0, silent=0;\n"
            "  int long_gap=0, recovery=RECOVERY_NEW, short_refill=0, drained_bridge=0, reduced=0, trimmed=0, can_pad=0;\n"
            "  u64 restart_by=0, debt_until=0, handoff_start=0, handoff_until=0;\n"
            "  u64 read_until=0, poll_until=0, busy_until=0, rescue_until=0;",
        "    __atomic_store_n(&worker_running,1,__ATOMIC_RELEASE);":
            "    buffer_mode=__atomic_load_n(&requested_mode,__ATOMIC_RELAXED);\n"
            "    output_queue.buffer_frames=__atomic_load_n(&requested_buffer,__ATOMIC_RELAXED);\n"
            "    output_queue.native_rate=audio_native_rate();\n"
            "    __atomic_store_n(&worker_running,1,__ATOMIC_RELEASE);",
        "    host_write(pcm,SWR_AUDIO_FRAMES);": """    /* During the first 20 ms of a stall, set aside overdue worker ticks
       before borrowing from the mixer's 50 ms safety margin. */
    u64 owed=fresh_stall ? (now-next)/5000000ull : 0;
    unsigned target=reserve && queued>=(10+owed)*SWR_AUDIO_FRAMES ? 6*SWR_AUDIO_FRAMES : SWR_AUDIO_FRAMES;
    /* Apply the same device limit at startup and during playback. */
    if(buffered) target=audio_device_target();
    int refill=host_ready && (queued>=2*SWR_AUDIO_FRAMES || (buffered && priming))
               && orbitals_audio_ps5_queued_bytes()<target*4u;
    host_write_packet(pcm,SWR_AUDIO_FRAMES,empty_tail);
    /* The new PCM precedes any unplayed padding in the ring. Retire only
       the silence still owned by this restart, once, after publication. */
    if(padding && !priming){
      if(primary_only && orbitals_audio_ps5_reclaim(padding)) refill=1;
      padding=0;
    }
    /* When a delayed producer catches up, replace a packet of unplayed
       padding with the next full packet without advancing the clock.
       Allow four frames at 1.015x plus the interpolation neighbour. */
    if(!refill && host_ready && !starved && primary_only && queued>=SWR_AUDIO_FRAMES+5 &&
       orbitals_audio_ps5_reclaim(SWR_AUDIO_FRAMES)) refill=1;
    /* Publish the handoff after writing and reclaiming padding. The
       worker takes back the ring under queue_lock before rendering. */
    if(buffered && primary_only && host_ready){
      pm_lock(&queue_lock);
      if(buffer_mode==BUFFER_AUTO && output_queue.auto_reserve>210u*48 &&
         __atomic_load_n(&audio_small_writer,__ATOMIC_RELAXED) &&
         (output_queue.primed || output_queue.start_limit)) safety_polls=3;
      unsigned available=orbitals_audio_ps5_pcm_frames();
      /* A direct queue never reaches the usual seven-read watermark.
         Lend the ring only after the worker finishes its own write. */
      if(!priming && audio_native_rate()){
        handoff_depth=available;
        primary_handoff=HANDOFF_LATE;
      }else if(!priming && (output_queue.auto_reserve || buffer_mode==BUFFER_STABLE) && available>=7u*ORB_AUDIO_GRAIN){
        handoff_depth=available;
        primary_handoff=HANDOFF_RESERVE;
      }
      pm_unlock(&queue_lock);
    }""",
        "    next+=5000000ull;": """    if(buffered && refill && ++refills>=8) refill=0;
    if(!refill){ next+=5000000ull; refills=0; }""",
        "    now=plat_ns(); if(!queued && now>next+100000000ull) next=now;":
            """    now=plat_ns();
    /* A slower device can hold the worker at its 40 ms high-water mark.
       Settle drift only while writing silence into a full device queue. */
    if(starved && now>next+5000000ull && host_ready && orbitals_audio_ps5_queued_bytes()>=48000*4/25) next=now;
    else if(!queued && now>next+100000000ull) next=now;""",
        "static float host_gain=1.f;":
            '#include <stddef.h>\n#include "orbitals_audio_limiter.h"\nstatic OrbitalsLimiter live_limiter;\nstatic float host_gain=1.f;',
        "  host_gain=swr_audio_gain(samples,frames,host_gain);": """  float limited[SWR_AUDIO_FRAMES*2];
  if(__atomic_load_n(&worker_running,__ATOMIC_ACQUIRE)){
    live_limiter.balance=dialogue_focus==2;
    orbitals_limit(&live_limiter,samples,limited,frames);
    samples=limited;
  } else {
    /* The synchronous fallback has no continuous worker to drain a delay line. */
    host_gain=swr_audio_gain(samples,frames,host_gain);
  }""",
        "static int host_stop,worker_running;":
            'static int host_stop,worker_running;\nstatic void audio_poll_primary(void);\n#include "orbitals_audio_sources.h"',
        "swr_aq_render(&output_queue,pcm,SWR_AUDIO_FRAMES,g_opt_audio_slowdown);\n"
        "    unsigned queued=output_queue.count;":
            """
    int primary_only=!secondary_active();
    if(audio_native_rate()) output_queue.clock_ratio=audio_clock_ratio(&device_clock,now);
    /* Never rely on a new packet to complete a grain during a
       persistent source deficit. Require two full seconds of near
       real-time production and clear the history after any restart. */
    if(buffer_mode==BUFFER_DIRECT){
      if(!primary_only || !output_queue.primed || output_queue.accepted<supply_frames){
        reliable=0;
        supply_check=0;
      }else if(!supply_check || now-supply_check>=1000000000ull){
        if(supply_check){
          u64 due=(now-supply_check)*48/1000000;
          if(output_queue.accepted-supply_frames+SWR_AUDIO_FRAMES>=due){
            if(reliable<2) reliable++;
          }else reliable=0;
        }
        supply_frames=output_queue.accepted;
        supply_check=now;
      }
    }
    int late_handoff=primary_handoff==HANDOFF_LATE;
    if(primary_handoff==HANDOFF_RESCUE) rescue_until=now+5000000ull;
    primary_handoff=0; safety_polls=0;
    if(!primary_only || !output_queue.primed ||
       __atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED)<20*SWR_AUDIO_FRAMES) long_gap=0;
    if(output_queue.steady_ticks>=1000 && output_queue.count>SWR_AUDIO_FRAMES){
      recovery=RECOVERY_NEW;
      short_refill=0;
    }
    if(!primary_only || !output_queue.auto_reserve) short_refill=0;
    /* Keep the handoff through repeated shortages, until the same
       stable playback or stream change that ends short-refill mode. */
    if(!short_refill) drained_bridge=0;
    if(!primary_only || !output_queue.primed || !output_queue.auto_reserve || output_queue.envelope!=1.f){
      if(recovery!=RECOVERY_RESTART) recovery=RECOVERY_NEW;
    }
    if(host_ready && output_queue.buffer_frames && output_queue.catchup_margin &&
       output_queue.primed && output_queue.count<=SWR_AUDIO_FRAMES){
      unsigned real=orbitals_audio_ps5_pcm_frames();
      int solo=primary_only && output_queue.auto_reserve && output_queue.envelope==1.f;
      int fast=__atomic_load_n(&audio_fast_poll,__ATOMIC_RELAXED);
      int retry=fast && __atomic_load_n(&audio_retry_window,__ATOMIC_RELAXED);
      if(solo && recovery==RECOVERY_NEW && real<7u*ORB_AUDIO_GRAIN)
        recovery=audio_recovery_mode(&output_queue,real,fast,retry,now>=busy_until);
      if((buffer_mode==BUFFER_SYNC || audio_native_rate()) && solo && real>=ORB_AUDIO_GRAIN && recovery==RECOVERY_NORMAL)
        recovery=RECOVERY_LATE;
      int bridge=solo && recovery==RECOVERY_BRIDGE;
      int large=output_queue.auto_reserve<=ORBITALS_DEFAULT_BUFFER;
      /* A second shortage after a restart may be a partial packet.
         Keep the mixer handoff active while a full device read remains. */
      int returning=solo && recovery==RECOVERY_RESTART &&
                    (large || (fast && output_queue.auto_reserve<=170u*48) ||
                     (drained_bridge && !fast && output_queue.auto_reserve>210u*48 &&
                      real>=ORB_AUDIO_GRAIN));
      /* A confirmed writer can finish the block on its next event.
         Spend the last full device read before starting a fade. */
      int extend=bridge || returning || (solo && audio_small_writer_active(&output_queue)) ||
                 (solo && (recovery==RECOVERY_LATE || recovery==RECOVERY_PARTIAL || recovery==RECOVERY_TIMED));
      unsigned minimum=bridge ? ORB_AUDIO_BRIDGE : (extend ? 1u : 2u)*ORB_AUDIO_GRAIN;
      /* A full read takes 5.33 ms. A partial tail after that read
         can still receive a packet before the next drain. Leave over
         one millisecond for wake jitter. Never renew from a partial. */
      if(solo && !bridge && audio_small_writer_active(&output_queue)){
        u64 last=__atomic_load_n(&audio_last_writer,__ATOMIC_RELAXED);
        /* Keep protecting partial reads until the writer repays the
           backlog from a sustained gap. Isolated late ticks do not qualify. */
        if(last && now>=last+60000000ull) long_gap=1;
        if(real>=ORB_AUDIO_GRAIN && long_gap)
          read_until=now+4000000ull;
        /* A late wake may have missed the last full observation.
           Count the samples we can publish immediately as well. */
        if(real && real<ORB_AUDIO_GRAIN &&
           (now<read_until || (long_gap && real+output_queue.count>ORB_AUDIO_GRAIN)))
          minimum=1;
      }
      /* The poll can finish a partial block while the worker is asleep.
         Count completed reads from the old depth plus that write. The
         first read may be immediate. Allow 5.25 ms per 5.33 ms period
         and leave room for the next sleep. Never renew on an empty poll. */
      if(late_handoff && extend && !bridge && real && real<ORB_AUDIO_GRAIN &&
         handoff_depth>real){
        unsigned drained=handoff_depth-real;
        if(drained%ORB_AUDIO_GRAIN==0)
          handoff_until=handoff_start+drained/ORB_AUDIO_GRAIN*5250000ull;
      }
      if(extend && !bridge && real && real<ORB_AUDIO_GRAIN &&
         now+500000ull<handoff_until) minimum=1;
      /* When the worker wakes late between two reads, count the
         partial grain only within the ordinary low-latency reserve.
         A longer debt needs the existing recovery path. */
      if(buffer_mode==BUFFER_DIRECT && reliable==2 && solo && extend &&
         real>=ORBITALS_LOOKAHEAD && real<ORB_AUDIO_GRAIN &&
         real+output_queue.count+__atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED)
            <=output_queue.reserve &&
         audio_can_finish_read(&device_clock,now)) minimum=1;
      if(extend && recovery==RECOVERY_TIMED && retry){
        /* We saw a full read in the ring. After it drains, use only
           4.5 ms of the 5.33 ms device period, measured from the last
           full observation. A late wake must not renew that deadline. */
        if(real>=ORB_AUDIO_GRAIN) read_until=now+4500000ull;
        if(real<ORB_AUDIO_GRAIN && now<read_until) minimum=1;
      }
      /* Catch-up can consume several mixer ticks in one worker turn.
         For one tick after a rescue, count the partial block too. Six
         complete device reads still cover a late mixer poll. */
      /* A small writer can owe nearly the full startup reserve after
         consecutive late refills. Only borrow device time after a 60 ms
         shortage with half a block still playable. Keep the opportunity
         open over the 400 ms stall window, including partial refills.
         Leave an extra device read if the worker has been late. */
      int deep_stall=buffer_mode==BUFFER_AUTO && output_queue.auto_reserve>210u*48 &&
                     output_queue.buffer_frames==output_queue.auto_reserve &&
                     __atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED)>=
                       output_queue.auto_reserve-2*SWR_AUDIO_FRAMES;
      if(deep_stall && output_queue.since_push>=2*output_queue.reserve &&
         output_queue.count>=SWR_AUDIO_FRAMES/2 && now>=debt_until)
        debt_until=now+400000000ull;
      /* A recent writer can finish a partial block during the next read.
         As after a rescue, keep six full device reads plus a seventh
         across both queues in case the worker is delayed mid-pause. */
      u64 writer=__atomic_load_n(&audio_last_writer,__ATOMIC_RELAXED);
      int recent_writer=writer && now<writer+100000000ull;
      if((buffer_mode==BUFFER_DIRECT && solo && real>=ORB_AUDIO_GRAIN) ||
         (deep_stall && now<debt_until && real>=(now<late_until ? 6u : 5u)*ORB_AUDIO_GRAIN) ||
         ((buffer_mode==BUFFER_SYNC || audio_native_rate()) && !primary_only && real>=3u*ORB_AUDIO_GRAIN) ||
         real>=7u*ORB_AUDIO_GRAIN ||
         (solo && (recent_writer || now<rescue_until) && real>=6u*ORB_AUDIO_GRAIN &&
          real+output_queue.count>=7u*ORB_AUDIO_GRAIN) ||
         (solo && large && output_queue.since_push<3*SWR_AUDIO_FRAMES && real>=5u*ORB_AUDIO_GRAIN) ||
         (solo && (extend || (retry && output_queue.since_push>=3*SWR_AUDIO_FRAMES)) &&
          orbitals_audio_ps5_defer(minimum))){
        /* Publish the last real samples before the next read. Keep one
           interpolation neighbour. Never run a secondary stream ahead. */
        if(extend && (fast || bridge) && output_queue.count>1 && real<2u*ORB_AUDIO_GRAIN){
          unsigned n=output_queue.count-1;
          swr_aq_render(&output_queue,pcm,n,g_opt_audio_slowdown);
          pm_unlock(&queue_lock);
          host_write_packet(pcm,n,0);
          next+=n*1000000000ull/48000;
          continue;
        }
        if((extend && recovery==RECOVERY_PARTIAL) || (bridge && !fast)) short_refill=1;
        if(solo && audio_small_writer_active(&output_queue)) safety_polls=3;
        handoff_start=now;
        handoff_depth=real;
        primary_handoff=buffer_mode==BUFFER_DIRECT && solo ? HANDOFF_LATE :
                        bridge ? HANDOFF_BRIDGE : extend ? HANDOFF_NORMAL :
                        solo ? HANDOFF_WATCH : HANDOFF_NONE;
        pm_unlock(&queue_lock);
        plat_sleep_ns(500000);
        continue;
      }
      /* An exhausted bridge has spent the device lead. An ordinary
         partial write may still need that lead for a second stall. */
      if(bridge && !fast && !real && short_refill && output_queue.auto_reserve>210u*48)
        drained_bridge=1;
    }
    handoff_until=0;
    int starved=primary_only && mixer_starved();
    if(starved) empty_until=now+400000000ull;
    int reserve=primary_only && !output_queue.since_push && now<empty_until && now<late_until &&
                output_queue.stall_frames && output_queue.recovery_frames;
    int fresh_stall=output_queue.stall_frames>ORBITALS_STALL_WINDOW-4*SWR_AUDIO_FRAMES;
    /* A stall restores the target before the last buffered samples play.
       Remember a reduced reserve until the next restart or stream change. */
    int fast_clock=__atomic_load_n(&audio_fast_poll,__ATOMIC_RELAXED);
    if(!primary_only || !output_queue.auto_reserve || output_queue.auto_reserve>ORBITALS_DEFAULT_BUFFER)
      reduced=trimmed=can_pad=0;
    else if(output_queue.buffer_frames<3*SWR_AUDIO_FRAMES){
      if(fast_clock) trimmed=1;
      else reduced=1;
    }
    audio_adjust_reserve(&output_queue,now-last_render,primary_only);
    last_render=now;
    int playing=output_queue.primed;
    /* Count a long wait for the first returning packet against the
       restart interval. Keep at least 40 ms of real audio before using
       this shortcut, even when the 90 ms deadline has passed. */
    if(!playing && restart_by && output_queue.start_limit && now>=restart_by &&
       output_queue.count>=8*SWR_AUDIO_FRAMES)
      output_queue.start_limit=1;
    /* In sync mode a completed fade must not add another full startup
       wait to a word. Allow three mixer ticks from the first return. */
    if((buffer_mode==BUFFER_SYNC || audio_native_rate()) && !playing && output_queue.start_limit>3*SWR_AUDIO_FRAMES)
      output_queue.start_limit=3*SWR_AUDIO_FRAMES;
    if(primary_only && !audio_native_rate()) audio_trim_excess_silence(&output_queue);
    /* An established small writer can resume after a fresh delivery
       and two complete mixer ticks. Other writers still need two
       deliveries and 30 ms of real audio after a fade. */
    if(!playing && primary_only && buffer_mode==BUFFER_AUTO && output_queue.auto_reserve &&
       output_queue.start_limit){
      unsigned delivered=__atomic_load_n(&audio_writer_returns,__ATOMIC_RELAXED)-offer_mark;
      if((delivered>=2 && output_queue.count>=6*SWR_AUDIO_FRAMES) ||
         (delivered && output_queue.count>=2*SWR_AUDIO_FRAMES && audio_small_writer_active(&output_queue)))
        output_queue.start_limit=1;
    }
    /* Small writes need proof of catch-up. A fast clock can lose the
       extra read slots immediately after a successful delivery. */
    if(!playing && primary_only && output_queue.auto_reserve && output_queue.start_limit &&
       output_queue.count>=8*SWR_AUDIO_FRAMES){
      int fast=fast_clock;
      unsigned delivered=__atomic_load_n(&audio_extra_writes,__ATOMIC_RELAXED)-restart_mark;
      int large=output_queue.auto_reserve<=ORBITALS_DEFAULT_BUFFER;
      unsigned refill=(large && reduced ? 21u : 24u)*SWR_AUDIO_FRAMES;
      if(fast && delivered>=2u && output_queue.count>=refill)
        output_queue.start_limit=1;
      /* For writes just below three ticks, a returning burst may
         refill the mixer without using any between-poll slots. Keep
         a full 100 ms of real samples and credit at most four ticks
         against the normal reserve. Never count outstanding debt. */
      else if(fast && output_queue.auto_reserve>170u*48 && output_queue.auto_reserve<=210u*48 &&
              output_queue.count>=20*SWR_AUDIO_FRAMES &&
              output_queue.count+orbitals_audio_ps5_queued_bytes()/4>=
              output_queue.auto_reserve-4*SWR_AUDIO_FRAMES)
        output_queue.start_limit=1;
      else if(large || (fast && output_queue.auto_reserve<=170u*48)){
        /* Start from the observed packet size. Leave two extra blocks on
           a coarse clock. Between-poll bursts can disappear immediately,
           so keep more lead after a burst than after regular writes.
           Backlog contributes to elapsed time, never to the PCM minimum. */
        unsigned goal=output_queue.auto_reserve;
        if(!fast) goal+=2*SWR_AUDIO_FRAMES;
        else if(!large) goal-=SWR_AUDIO_FRAMES;
        else if(!delivered) goal-=2*SWR_AUDIO_FRAMES;
        else if(delivered==1 && goal==ORBITALS_DEFAULT_BUFFER) goal-=SWR_AUDIO_FRAMES;
        else if(goal<ORBITALS_DEFAULT_BUFFER) goal+=SWR_AUDIO_FRAMES;
        unsigned debt=__atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED);
        unsigned lead=output_queue.count+orbitals_audio_ps5_queued_bytes()/4+debt;
        if(lead>=goal) output_queue.start_limit=1;
        /* At the default reserve, finish the wait within this block
           when ordinary writes alone have covered the full backlog.
           Keep the existing deadline for bursts and smaller reserves. */
        else if(output_queue.auto_reserve==ORBITALS_DEFAULT_BUFFER && !debt && !delivered &&
                output_queue.waiting && goal-lead<SWR_AUDIO_FRAMES){
          unsigned cutoff=output_queue.waiting+(goal-lead);
          if(cutoff<output_queue.start_limit) output_queue.start_limit=cutoff;
        }
      }
    }
    /* Require 40 ms of returning PCM before crediting the spent device
       reserve. Backlog measures elapsed time and cannot replace PCM. */
    if(!playing && drained_bridge && output_queue.start_limit &&
       output_queue.auto_reserve>210u*48 && output_queue.count>=8*SWR_AUDIO_FRAMES &&
       output_queue.count+orbitals_audio_ps5_queued_bytes()/4+
       __atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED)>=output_queue.auto_reserve-8*SWR_AUDIO_FRAMES)
      output_queue.start_limit=1;
    /* Once a partial refill has spent the device reserve, avoid waiting
       for it twice. Count at most 80 ms of returning audio or 80 ms
       actually queued. The initial start and other streams are unchanged. */
    if(!playing && short_refill && output_queue.start_limit &&
       (output_queue.count>=16*SWR_AUDIO_FRAMES ||
        (output_queue.auto_reserve>210u*48 && output_queue.count>=8*SWR_AUDIO_FRAMES &&
         silent+output_queue.waiting>=16*SWR_AUDIO_FRAMES)))
      output_queue.start_limit=1;
    /* Give a returning packet up to 1 ms to complete before committing
       another 5 ms of silence. A late wake cannot renew this deadline. */
    if(!playing && primary_only && padding && output_queue.start_limit>1 &&
       output_queue.count>=8*SWR_AUDIO_FRAMES && fast_clock &&
       orbitals_audio_ps5_pcm_frames()>=6u*ORB_AUDIO_GRAIN){
      if(!poll_until) poll_until=now+1000000ull;
      if(now<poll_until){ pm_unlock(&queue_lock); plat_sleep_ns(500000); continue; }
    }
    poll_until=0;
    /* Snapshot the primary and device queues together. The watchdog can
       distinguish queued delay from late supply without taking audio locks. */
    u64 depth=((u64)output_queue.count<<32) | orbitals_audio_ps5_pcm_frames();
    __atomic_store_n(&audio_depth,depth,__ATOMIC_RELAXED);
    unsigned queued=render_sources(pcm,g_opt_audio_slowdown);
    if(playing && !output_queue.primed){
      restart_by=now<debt_until ? now+90000000ull : 0;
      if(short_refill && output_queue.start_limit>16*SWR_AUDIO_FRAMES)
        output_queue.start_limit=16*SWR_AUDIO_FRAMES;
      if(primary_only && output_queue.auto_reserve && output_queue.auto_reserve<=ORBITALS_DEFAULT_BUFFER &&
         output_queue.start_limit>SWR_AUDIO_FRAMES) output_queue.start_limit-=SWR_AUDIO_FRAMES;
      can_pad=trimmed;
      trimmed=0;
      recovery=RECOVERY_RESTART;
      restart_mark=__atomic_load_n(&audio_extra_writes,__ATOMIC_RELAXED);
      offer_mark=__atomic_load_n(&audio_writer_returns,__ATOMIC_RELAXED);
      __atomic_fetch_add(&audio_rebuffers,1,__ATOMIC_RELAXED);
    }
    /* waiting starts at the first returning frame. Include silence already
       written while that ring was empty, without counting the fade twice. */
    if(output_queue.primed || !short_refill) silent=0;
    else if(silent<16*SWR_AUDIO_FRAMES) silent+=output_queue.empty_tail;
    /* This entire block was spent waiting. Mark only its last 3 ms as
       replaceable, once per restart. Leave the limiter's delay line and
       every guest sample intact, including silence in the source. */
    unsigned restart_tail=0;
    if(!playing && !output_queue.primed && primary_only && can_pad &&
       output_queue.start_limit && output_queue.count &&
       output_queue.waiting>=SWR_AUDIO_FRAMES && orbitals_audio_ps5_pcm_frames()>=5u*ORB_AUDIO_GRAIN){
      padding=3u*48;
      restart_tail=padding+ORBITALS_LOOKAHEAD;
      can_pad=0;
    }
    if(!playing && output_queue.primed) reduced=can_pad=0;
    int buffered=output_queue.buffer_frames && output_queue.catchup_margin;
    int priming=!output_queue.primed || !queued;
    unsigned empty_tail=output_queue.auto_reserve ? restart_tail :
                        starved ? SWR_AUDIO_FRAMES : mixer_empty_tail(primary_only);""",
        "swr_aq_free(&output_queue);":
            "while(audio_sources) free_source(&audio_sources); swr_aq_free(&output_queue);",
        submit + "{": submit + "{\n  orbitals_audio_submit_source(NULL,samples,frames,sample_end);\n}\n"
            + source_submit + "{",
        "    unsigned accepted=swr_aq_push(&output_queue,samples+done*2,frames-done);":
            "    SwrAudioQueue* q=source_queue(owner);\n"
            "    if(!q){ pm_unlock(&queue_lock); WARN(\"audio: output queue allocation failed\\n\"); return; }\n"
            """    /* Match a new effect to the primary audio actually waiting
       to play. A worker stall can raise the requested reserve by hundreds
       of milliseconds before any of those samples have arrived. */
    if(owner && !q->count && !q->primed && !q->recovery_frames && !q->stall_frames &&
       output_queue.auto_reserve && output_queue.primed && !output_queue.stall_frames &&
       (output_queue.since_push<output_queue.reserve || output_queue.count>=output_queue.reserve) &&
       output_queue.envelope==1.f &&
       output_queue.count>=SWR_AUDIO_FRAMES){
      q->waiting=0;
      q->start_limit=output_queue.count+1;
    }
    unsigned accepted=swr_aq_push(q,samples+done*2,frames-done);
    if(accepted && !owner && primary_handoff) audio_refill_primary(0);
   """,
        "\n  __atomic_store_n(&worker_running,0,__ATOMIC_RELEASE);":
            "\n  pm_lock(&queue_lock); primary_handoff=0; safety_polls=0; pm_unlock(&queue_lock);\n"
            "  __atomic_store_n(&worker_running,0,__ATOMIC_RELEASE);",
        "void swr_audio_destroy(SvcObj* o){":
            "void swr_audio_destroy(SvcObj* o){ orbitals_audio_detach(o);",
    }
    for old, new in source_edits.items():
        if audio_c.count(old) != 1:
            raise ValueError(f"Expected one audio output anchor: {old}")
        audio_c = audio_c.replace(old, new, 1)
    # The worker and the late-write path must use the identical limiter,
    # mute and volume conversion. Device waits stay in the worker.
    convert_start = audio_c.index("  float limited[SWR_AUDIO_FRAMES*2];")
    convert_end = audio_c.index("#if defined(_WIN32)", convert_start)
    conversion = audio_c[convert_start:convert_end]
    audio_c = audio_c[:convert_start] + "  audio_convert(samples,frames,dst);\n" + audio_c[convert_end:]
    packet = audio_c.index("static void host_write_packet(")
    audio_c = (audio_c[:packet] + "static void audio_convert(const float* samples,unsigned frames,i16* dst){\n"
               + conversion + "}\n" + audio_c[packet:])
    # logf_ takes the same mutex as graphics and can flush synchronously.
    # Leave the raw dump independent and skip peak scans during gameplay.
    worker_trace = {
        "static void audio_output_worker(void* unused){":
            """static int audio_trace;
/* Apply at startup. A live INI reload must not change existing timelines. */
enum { ORBITALS_DEFAULT_BUFFER = 160*48, ORBITALS_STABLE_BUFFER = 170*48 };
enum { BUFFER_FIXED, BUFFER_AUTO, BUFFER_STABLE, BUFFER_SYNC, BUFFER_DIRECT, BUFFER_CONTINUOUS };
enum { ORBITALS_SYNC_BUFFER = 95*48, ORBITALS_DIRECT_BUFFER = 9*48,
       ORBITALS_CONTINUOUS_BUFFER = 240*48 };
static unsigned requested_buffer=ORBITALS_DEFAULT_BUFFER;
static int requested_mode=BUFFER_AUTO,buffer_mode=BUFFER_AUTO;
/* Neither mode uses queue depth to speed up or slow down speech. */
static int audio_native_rate(void){
  return buffer_mode==BUFFER_DIRECT || buffer_mode==BUFFER_CONTINUOUS;
}
/* Measure elapsed device time independently of packet arrivals. A
   worker observation can fall anywhere within a 256-frame read. Use
   the earliest phase in each second to reject late polls. Estimate
   only sustained clock differences, never compensate supply stalls. */
typedef struct {
  u64 start, origin, window, samples;
  double low, baseline, ratio;
  int calibrated;
} AudioDeviceClock;
static double audio_clock_ratio(AudioDeviceClock* c,u64 now){
  u64 frames=orbitals_audio_ps5_requested_frames();
  if(!c->ratio || now<c->window || frames<c->samples){
    *c=(AudioDeviceClock){.start=now,.window=now,.origin=frames,.samples=frames,
                         .low=1e30,.ratio=1.};
    return 1.;
  }
  if(frames==c->samples) return c->ratio;
  c->samples=frames;
  double expected=(double)(frames-c->origin)/48000.;
  double elapsed=(double)(now-c->start)/1e9;
  double phase=elapsed-expected;
  if(now-c->window>=1000000000ull){
    if(c->low<1e29){
      if(!c->calibrated){
        c->baseline=c->low;
        c->calibrated=1;
      }else if(elapsed>=5.){
        double drift=c->low-c->baseline;
        double ratio=1.+drift/(elapsed-1.);
        if(fabs(drift)<.0015) c->ratio=1.;
        else if(ratio>=.999 && ratio<=1.001) c->ratio=ratio;
      }
    }
    c->window=now;
    c->low=phase;
  }else if(phase<c->low) c->low=phase;
  return c->ratio;
}
/* An arriving packet can still complete the current grain between two
   device reads. Require a calibrated clock and leave time for two worker
   polls. Do not renew a deadline as a result of a late worker wake. */
static int audio_can_finish_read(const AudioDeviceClock *c,u64 now){
  if(!c->calibrated || now<c->start || c->samples<c->origin) return 0;
  double elapsed=(double)(now-c->start)/1e9;
  double predicted=c->baseline+((double)(c->samples-c->origin)/48000.)*c->ratio;
  double age=elapsed-predicted;
  return age>=0. && age<.00375;
}
static unsigned audio_device_target(void){
  return (buffer_mode==BUFFER_DIRECT ? 5u : 8u)*SWR_AUDIO_FRAMES;
}
static int requested_dialogue=1;
static int audio_fast_poll;
static unsigned paired_floor;
static unsigned audio_extra_writes, audio_writer_returns;
static u64 audio_last_writer, audio_small_writer;
void orbitals_audio_note_writer(unsigned packet){
  u64 now=plat_ns();
  __atomic_store_n(&audio_last_writer,now,__ATOMIC_RELAXED);
  /* Two matching writes establish the packet size. A prefilled ring
     or a single short tail is not enough to reclassify the stream. */
  int small=packet>2*SWR_AUDIO_FRAMES && packet<640;
  __atomic_store_n(&audio_small_writer,small ? now : 0,__ATOMIC_RELAXED);
}
void orbitals_audio_note_offer(void){
  __atomic_fetch_add(&audio_writer_returns,1,__ATOMIC_RELAXED);
}
static unsigned audio_primary_backlog;
void orbitals_audio_note_backlog(unsigned frames){
  __atomic_store_n(&audio_primary_backlog,frames,__ATOMIC_RELAXED);
}
/* A regular mixer clock can still miss every between-poll opportunity.
   Keep the late delivery window open for one 5 ms tick, including a
   short refill burst that consumes several packets in one worker turn. */
static unsigned audio_retry_window;
void orbitals_audio_note_retry_poll(void){
  __atomic_store_n(&audio_retry_window,3,__ATOMIC_RELAXED);
}
void orbitals_audio_note_retry(void){
  __atomic_fetch_add(&audio_extra_writes,1,__ATOMIC_RELAXED);
}
/* Only the system mixer clock writes these counters. A second poll
   between ticks lets it drain another late guest packet before the
   next 5 ms deadline. Require a full second of reliable service. */
void orbitals_audio_note_poll(u64 now){
  static u64 last;
  static unsigned consecutive;
  unsigned left=__atomic_load_n(&audio_retry_window,__ATOMIC_RELAXED);
  if(left) __atomic_store_n(&audio_retry_window,left-1,__ATOMIC_RELAXED);
  if(last && now>last && now-last<3750000ull){
    if(consecutive<400 && ++consecutive==400)
      __atomic_store_n(&audio_fast_poll,1,__ATOMIC_RELAXED);
  }else if(consecutive){
    if(consecutive==400) __atomic_store_n(&audio_fast_poll,0,__ATOMIC_RELAXED);
    consecutive=0;
  }
  last=now;
}
int orbitals_audio_can_stage(int large_ring){
  pm_lock(&queue_lock);
  int mode_ok=large_ring ? buffer_mode==BUFFER_DIRECT : buffer_mode==BUFFER_AUTO || audio_native_rate();
  int ok=mode_ok && output_queue.primed &&
         output_queue.buffer_frames && !secondary_active();
  pm_unlock(&queue_lock);
  return ok;
}
int orbitals_audio_buffered(void){
  return __atomic_load_n(&output_queue.buffer_frames,__ATOMIC_RELAXED)!=0;
}
void orbitals_audio_dialogue_option(const char* value){
  int mode=!strcmp(value,"2") ? 2 : strcmp(value,"0")!=0;
  __atomic_store_n(&requested_dialogue,mode,__ATOMIC_RELAXED);
}
int orbitals_audio_dialogue_enabled(void){ return dialogue_focus; }
void orbitals_audio_buffer_option(const char* value){
  char* end;
  long ms=strtol(value,&end,10);
  int fixed=!*end && ms>=40 && ms<=300;
  int mode=fixed || !strcmp(value,"0") ? BUFFER_FIXED :
           !strcmp(value,"direct") ? BUFFER_DIRECT :
           !strcmp(value,"continuous") ? BUFFER_CONTINUOUS :
           !strcmp(value,"stable") ? BUFFER_STABLE :
           !strcmp(value,"sync") ? BUFFER_SYNC : BUFFER_AUTO;
  unsigned frames=mode==BUFFER_FIXED ? (unsigned)ms*48u :
                  mode==BUFFER_DIRECT ? ORBITALS_DIRECT_BUFFER :
                  mode==BUFFER_CONTINUOUS ? ORBITALS_CONTINUOUS_BUFFER :
                  mode==BUFFER_SYNC ? ORBITALS_SYNC_BUFFER :
                  mode==BUFFER_STABLE ? ORBITALS_STABLE_BUFFER : ORBITALS_DEFAULT_BUFFER;
  __atomic_store_n(&requested_mode,mode,__ATOMIC_RELAXED);
  __atomic_store_n(&requested_buffer,frames,__ATOMIC_RELAXED);
}
/* Late writes can straddle several deadlines even on a fast clock.
   Use the measured write size before the first sample leaves the queue. */
void orbitals_audio_size_buffer(unsigned packet_frames){
  if(buffer_mode==BUFFER_FIXED || !packet_frames) return;
  int stable=buffer_mode==BUFFER_STABLE;
  unsigned frames=stable ? ORBITALS_STABLE_BUFFER : ORBITALS_DEFAULT_BUFFER;
  if(packet_frames<640) frames=290u*48u;
  else if(packet_frames<3*SWR_AUDIO_FRAMES) frames=(stable ? 210u : 205u)*48u;
  else if(!stable && packet_frames<4*SWR_AUDIO_FRAMES) frames=170u*48u;
  else if(!stable && packet_frames>=6*SWR_AUDIO_FRAMES) frames=150u*48u;
  pm_lock(&queue_lock);
  if(output_queue.buffer_frames && output_queue.catchup_margin){
    output_queue.auto_reserve=stable ? 0 : frames;
    /* Keep the write-size classification for late packet recovery even
       when the user has selected a shorter lip-sync target. */
    if(buffer_mode==BUFFER_SYNC) frames=ORBITALS_SYNC_BUFFER;
    if(buffer_mode==BUFFER_DIRECT) frames=ORBITALS_DIRECT_BUFFER;
    if(buffer_mode==BUFFER_CONTINUOUS) frames=ORBITALS_CONTINUOUS_BUFFER;
    /* Concurrent sources cannot borrow one another's ready samples.
       Smaller writes need more recovery time after a missed deadline. */
    paired_floor=(packet_frames<3*SWR_AUDIO_FRAMES ? 165u :
                  packet_frames<4*SWR_AUDIO_FRAMES ? 150u :
                  packet_frames<6*SWR_AUDIO_FRAMES ? 140u : 130u)*48u;
    output_queue.steady_ticks=output_queue.paired_ticks=0;
    __atomic_store_n(&output_queue.buffer_frames,frames,__ATOMIC_RELAXED);
    output_queue.prime=output_queue.prime_timeout=frames;
  }
  pm_unlock(&queue_lock);
}

/* The device holds about 40 ms of PCM in addition to this reserve.
   Keep the small-ring classification for missed-deadline recovery. */
enum { ORBITALS_WRITER_RESERVE = 100*48 };
static int audio_small_writer_active(const SwrAudioQueue* q){
  if(buffer_mode!=BUFFER_AUTO || q->auto_reserve<=210u*48) return 0;
  u64 writer=__atomic_load_n(&audio_small_writer,__ATOMIC_RELAXED);
  return writer && plat_ns()<writer+150000000ull;
}

/* Only the worker may retire surplus silence, never a speculative device
   write. Leave at least 100 ms of uninterrupted silence before the next
   sound and do not change the relative time of independent sources. */
static void audio_trim_excess_silence(SwrAudioQueue* q){
  const unsigned block=SWR_AUDIO_FRAMES, quiet=20*block;
  if(!q->auto_reserve || !q->primed || q->envelope!=1.f || q->fade.remaining ||
     q->stall_frames || q->previous[0]!=0.f || q->previous[1]!=0.f ||
     q->count<quiet+block) return;
  /* During clean single-stream playback, pay down the startup reserve
     in silent blocks instead of spending minutes correcting clock drift.
     After a stall, trim only a backlog above the restored target. */
  int steady=buffer_mode==BUFFER_AUTO && q->steady_ticks>=1000 && !audio_small_writer_active(q) &&
             q->buffer_frames>=quiet+block && q->count+2*block>=q->buffer_frames;
  if(!steady && q->count<q->buffer_frames+3*block) return;
  /* A 450 ms backlog can survive a whole cutscene. For a single
     stream over 100 ms above target, reclaim up to 40 ms per tick
     from exact silence, preserving both the target and a 100 ms
     silent lead-in. Never scan past the available ring contents. */
  unsigned limit=block;
  if(buffer_mode==BUFFER_AUTO && q->count>q->buffer_frames+quiet){
    limit=8*block;
    if(limit>q->count-quiet) limit=q->count-quiet;
    steady=0;
  }
  unsigned pos=q->head, zeros=0;
  while(zeros<quiet+limit && q->pcm[2*pos]==0.f && q->pcm[2*pos+1]==0.f){
    ++zeros;
    if(++pos==q->capacity) pos=0;
  }
  if(zeros<quiet+block) return;
  unsigned trim=(zeros-quiet)/block*block;
  for(unsigned i=0;i<trim;i++) swr_aq_pop(q);
  q->skipped+=trim;
  if(steady){
    unsigned target=q->buffer_frames-block;
    __atomic_store_n(&q->buffer_frames,target,__ATOMIC_RELAXED);
    q->prime=q->prime_timeout=target;
  }
}

/* Called under queue_lock. Release spare delay only after five seconds
   of uninterrupted supply. Move the target with the real queue depth
   so catch-up stays within the existing 0.1% clock correction. */
static void audio_adjust_reserve(SwrAudioQueue* q,u64 elapsed,int primary_only){
  if(!q->auto_reserve || !q->catchup_margin) return;
  if(buffer_mode==BUFFER_SYNC || audio_native_rate()) return;
  unsigned target=q->buffer_frames;
  if(primary_only) q->paired_ticks=0;
  else if(q->paired_ticks<200) ++q->paired_ticks;
  if(!q->primed || elapsed>=15000000ull || q->since_push>=3*SWR_AUDIO_FRAMES){
    q->steady_ticks=0;
    target=q->auto_reserve;
  }else if(q->steady_ticks<1000){
    ++q->steady_ticks;
  }else if(q->count<=target+3*SWR_AUDIO_FRAMES){
    /* Keep the 40 ms device reserve. For writes of at least 20 ms,
       retain 13 ms in the mixer on the faster clock and 11.5 ms on the
       regular clock. Smaller packets still need three complete blocks. */
    int fast=__atomic_load_n(&audio_fast_poll,__ATOMIC_RELAXED);
    unsigned floor=q->auto_reserve<=ORBITALS_DEFAULT_BUFFER ? (fast ? 624u : 552u) : 3*SWR_AUDIO_FRAMES;
    if(!primary_only)
      floor=fast ? paired_floor : q->auto_reserve;
    /* A one-shot should not raise the target. For sustained overlap,
       rebuild missing lead at the same bounded clock correction. */
    if(target<floor && (primary_only || q->paired_ticks>=200)) target=floor;
    else if(target>floor) --target;
  }
  if(primary_only && audio_small_writer_active(q)) target=ORBITALS_WRITER_RESERVE;
  if(target!=q->buffer_frames){
    __atomic_store_n(&q->buffer_frames,target,__ATOMIC_RELAXED);
    q->prime=q->prime_timeout=target;
  }
}
/* The worker can lend the ring to the primary stream after a completed
   write or while waiting for input. queue_lock serializes the handoff and is
   released before the worker writes or sleeps. A refill uses its existing
   deadline and never opens a port, locks the host or waits for space. */
enum { HANDOFF_NONE, HANDOFF_NORMAL, HANDOFF_BRIDGE, HANDOFF_LATE, HANDOFF_WATCH,
       HANDOFF_RESERVE, HANDOFF_RESCUE };
static int primary_handoff;
static unsigned handoff_depth;
static void audio_refill_primary(int poll){
  /* A returning writer may be the last one before the worker wakes.
     Only a late worker can borrow multiple blocks. Recheck device space
     and source availability before each write and bound time under lock. */
  for(unsigned i=0;i<6;++i){
    SwrAudioQueue* q=&output_queue;
    if(!q->primed || (!q->auto_reserve && buffer_mode!=BUFFER_STABLE) ||
       q->envelope!=1.f || q->count<=1 ||
       secondary_active() || !host_ready || audio_stopping()) return;
    /* A normal 0.5 ms sleep can cross a device read. Two completed reads
       indicate a late worker. Small writes refill more slowly, so wait for
       a third read on those streams unless recovery is already in progress.
       The worker resets the handoff when it reacquires the lock. */
    unsigned current=orbitals_audio_ps5_pcm_frames();
    /* The mixer may cover an imminent missed read while the worker
       sleeps. Leave normal rendering to the worker above two reads. */
    if(audio_native_rate() && current>=2u*ORB_AUDIO_GRAIN) return;
    /* A poll can fall between submissions while the worker is asleep.
       Keep an interpolation neighbour and only spend a partial block
       when it can finish the next read. A large packet may also reach
       this point while its last samples are protecting a bridge. */
    int bridge_partial=primary_handoff==HANDOFF_BRIDGE &&
                       q->auto_reserve<=ORBITALS_DEFAULT_BUFFER && q->count<=SWR_AUDIO_FRAMES;
    unsigned n=SWR_AUDIO_FRAMES;
    if(q->count<=n){
      /* A 512-frame delivery can arrive as two ticks and a 32-frame
         tail. Use the tail on submission or a late poll if it can
         finish a physical read. Keep one interpolation neighbour. */
      int packet_tail=(primary_handoff==HANDOFF_NORMAL || primary_handoff==HANDOFF_LATE) &&
                      (audio_native_rate() || audio_small_writer_active(q));
      if(!packet_tail && (!poll || (primary_handoff!=HANDOFF_NORMAL && !bridge_partial))) return;
      if(current>=2u*ORB_AUDIO_GRAIN || current+q->count<=ORB_AUDIO_GRAIN) return;
      n=q->count-1;
    }
    unsigned target;
    if(primary_handoff==HANDOFF_RESERVE || primary_handoff==HANDOFF_RESCUE){
      /* A worker can stall after a successful write. Wait for seven
         complete reads and less than one left. Refill in whole mixer
         ticks until two reads are covered or the reserve is reached. */
      if(primary_handoff==HANDOFF_RESERVE &&
         (current>=ORB_AUDIO_GRAIN || handoff_depth<current+7u*ORB_AUDIO_GRAIN)) return;
      target=2u;
      /* The 240-frame mixer tick and 256-frame device read can leave
         a short tail. Complete one read while keeping a mixer tick
         plus the maximum four frames of drift and its neighbour. */
      if(q->count<=2u*SWR_AUDIO_FRAMES){
        if(current>=ORB_AUDIO_GRAIN || current+n<ORB_AUDIO_GRAIN) return;
        n=ORB_AUDIO_GRAIN-current;
        if(q->count<=SWR_AUDIO_FRAMES+n+4u) return;
      }
      primary_handoff=HANDOFF_RESCUE;
    }else{
      unsigned reads=primary_handoff==HANDOFF_WATCH && q->auto_reserve>170u*48 ? 3u : 2u;
      if(handoff_depth>=current+reads*ORB_AUDIO_GRAIN) primary_handoff=HANDOFF_LATE;
      int finish_read=primary_handoff==HANDOFF_NORMAL && current<ORB_AUDIO_GRAIN &&
                      (audio_native_rate() || audio_small_writer_active(q));
      if(primary_handoff==HANDOFF_WATCH || (poll && primary_handoff!=HANDOFF_LATE && !finish_read)) return;
      target=primary_handoff==HANDOFF_LATE ? 6u : primary_handoff==HANDOFF_BRIDGE ? 4u : 2u;
    }
    if(current>=target*ORB_AUDIO_GRAIN || orbitals_audio_ps5_queued_bytes()>7u*ORB_AUDIO_GRAIN*4u) return;
    float pcm[SWR_AUDIO_FRAMES*2];
    i16 dst[SWR_AUDIO_FRAMES*2];
    SwrAudioQueue saved=*q;
    OrbitalsLimiter limiter=live_limiter;
    swr_aq_render(q,pcm,n,g_opt_audio_slowdown);
    audio_convert(pcm,n,dst);
    orbitals_limit_padding(&live_limiter,n,0);
    int failed=bridge_partial ? orbitals_audio_ps5_write_bridge(dst,n) :
                                orbitals_audio_ps5_write_s16(dst,n);
    if(failed){
      /* Only the reader can free space after the check above. If a backend
         refuses the write, restore the playback cursor and filter history.
         The running render never changes the shared buffer size or targets. */
      memcpy(q,&saved,offsetof(SwrAudioQueue,buffer_frames));
      live_limiter=limiter;
      primary_handoff=HANDOFF_NONE;
      return;
    }
    /* Only late polls use the old depth to estimate a read deadline.
       Omitting full writes from this count can only shorten it. */
    if(primary_handoff==HANDOFF_LATE && n<SWR_AUDIO_FRAMES) handoff_depth+=n;
    if(primary_handoff!=HANDOFF_LATE && primary_handoff!=HANDOFF_RESCUE) return;
  }
}

/* Only the clock may renew a short safety tail while the output
   worker has relinquished the device. Bound this to one late wake. */
static unsigned safety_polls;
static void audio_poll_primary(void){
  if(primary_handoff) audio_refill_primary(1);
  if(safety_polls && host_ready && orbitals_audio_ps5_queued_bytes()<8u*ORB_AUDIO_GRAIN &&
     !secondary_active() && orbitals_audio_ps5_defer(ORB_AUDIO_SAFETY))
    --safety_polls;
}

enum { RECOVERY_NEW, RECOVERY_NORMAL, RECOVERY_LATE, RECOVERY_PARTIAL, RECOVERY_TIMED, RECOVERY_BRIDGE, RECOVERY_RESTART };
/* Assess the first shortage once. Backlog estimates the original lead.
   Only real samples count toward the next device read. */
static int audio_recovery_mode(const SwrAudioQueue* q,unsigned real,int fast,int retry,int on_time){
  unsigned lead=real+q->count+__atomic_load_n(&audio_primary_backlog,__ATOMIC_RELAXED);
  int small=q->auto_reserve>210u*48;
  if(fast){
    /* Large writes may cover the next read even without an extra
       poll. Leave the full 100 ms refill window plus eight ticks. */
    if(!retry && q->auto_reserve<=170u*48 && lead>=28*SWR_AUDIO_FRAMES)
      return RECOVERY_LATE;
    if(!retry || real+q->count<7u*ORB_AUDIO_GRAIN) return RECOVERY_NORMAL;
    /* Leave room for the limiter and two more reads on small rings.
       The intermediate size can cover two late ticks with a live retry
       and at least one intervening poll of source audio still available. */
    unsigned window=20*SWR_AUDIO_FRAMES+ORBITALS_LOOKAHEAD;
    if(small) window+=2u*ORB_AUDIO_GRAIN;
    if(lead>=window) return RECOVERY_LATE;
    if(!small && q->auto_reserve>=205u*48 && !q->stall_frames &&
       q->count>=SWR_AUDIO_FRAMES/2 && lead+2*SWR_AUDIO_FRAMES>=window)
      return RECOVERY_TIMED;
    /* Only attempt a partial read near the 100 ms delivery window.
       Allow for one device read, one mixer tick and the poll phase. */
    if(q->auto_reserve<=ORBITALS_DEFAULT_BUFFER && q->count>=SWR_AUDIO_FRAMES/2 &&
       q->since_push>=10*SWR_AUDIO_FRAMES && lead+3*SWR_AUDIO_FRAMES>=window)
      return RECOVERY_BRIDGE;
  }else if(q->stall_frames){
    if(!small && lead>=q->auto_reserve) return RECOVERY_LATE;
    /* Small writes can miss the target by the device queue plus one
       mixer tick. Only bridge that interval after 40 ms without a push
       and with a full limiter window still on the source. */
    if(q->auto_reserve>=205u*48 && q->since_push>=8*SWR_AUDIO_FRAMES &&
       q->count>=ORBITALS_LOOKAHEAD && lead<q->auto_reserve &&
       lead+9*SWR_AUDIO_FRAMES>=q->auto_reserve) return RECOVERY_PARTIAL;
    /* Allow one tick of uncertainty around the 200 ms window on
       small writes. Larger debt can span another full writer stall. */
    if(small && lead<=41*SWR_AUDIO_FRAMES && real+q->count>=7u*ORB_AUDIO_GRAIN &&
       q->since_push>=10*SWR_AUDIO_FRAMES && q->count>=SWR_AUDIO_FRAMES/2 &&
       lead+SWR_AUDIO_FRAMES>=40*SWR_AUDIO_FRAMES) return RECOVERY_BRIDGE;
    /* A worker that has kept every 5 ms deadline can wait for a slow
       writer with seven real reads available across the two queues.
       Leave one read and the limiter window for the next handoff. */
    if(on_time && small && real+q->count>7u*ORB_AUDIO_GRAIN &&
       q->count>=ORBITALS_LOOKAHEAD && q->since_push>=8*SWR_AUDIO_FRAMES &&
       lead+ORB_AUDIO_GRAIN+ORBITALS_LOOKAHEAD>=40*SWR_AUDIO_FRAMES)
      return RECOVERY_PARTIAL;
  }
  return RECOVERY_NORMAL;
}
static u64 audio_worker_late_ns, audio_rebuffers, audio_wake_late_ns;
u64 orbitals_take_wake_lateness(void){
  return __atomic_exchange_n(&audio_wake_late_ns,0,__ATOMIC_RELAXED);
}
/* Worker deadlines include intentional waits for input. Measure only
   oversleep here so an empty guest ring isn't mistaken for a CPU stall. */
static void audio_worker_sleep(i64 ns){
  u64 deadline=plat_ns()+ns;
  plat_sleep_ns(ns);
  u64 now=plat_ns();
  if(now>deadline && now-deadline>__atomic_load_n(&audio_wake_late_ns,__ATOMIC_RELAXED))
    __atomic_store_n(&audio_wake_late_ns,now-deadline,__ATOMIC_RELAXED);
}
static u64 audio_depth;
void orbitals_audio_depth_ms(unsigned* mixer,unsigned* device){
  u64 depth=__atomic_load_n(&audio_depth,__ATOMIC_RELAXED);
  *mixer=(unsigned)(depth>>32)/48;
  *device=(unsigned)depth/48;
}
u64 orbitals_take_rebuffers(void){
  return __atomic_exchange_n(&audio_rebuffers,0,__ATOMIC_RELAXED);
}
u64 orbitals_take_worker_lateness(void){
  return __atomic_exchange_n(&audio_worker_late_ns,0,__ATOMIC_RELAXED);
}
static void audio_output_worker(void* unused){""",
        "    float pcm[SWR_AUDIO_FRAMES*2];\n    pm_lock(&queue_lock);":
            """    /* A full device ring can wait. Rendering before a free slot
       exists can fade a packet whose last samples arrive during the wait. */
    if(host_ready && orbitals_audio_buffered() &&
       orbitals_audio_ps5_queued_bytes()>audio_device_target()*4u){
      plat_sleep_ns(1000000); continue;
    }
    /* Immediate refills reuse a deadline. Time already spent rendering
       earlier blocks is not a scheduling delay for this block. */
    u64 delay=now-next;
    if(orbitals_audio_buffered()){
      u64 elapsed=now-last_render;
      u64 late=elapsed>5000000ull ? elapsed-5000000ull : 0;
      if(delay>late) delay=late;
    }
    if(delay>__atomic_load_n(&audio_worker_late_ns,__ATOMIC_RELAXED))
      __atomic_store_n(&audio_worker_late_ns,delay,__ATOMIC_RELAXED);
    if(delay>=20000000ull) late_until=now+1000000000ull;
    if(delay>=5000000ull) busy_until=now+1000000000ull;
    float pcm[SWR_AUDIO_FRAMES*2];
    pm_lock(&queue_lock);""",
        "void swr_audio_init(void){":
            'void swr_audio_init(void){\n  audio_trace=orbitals_audio_trace_enabled();\n'
            '  dialogue_focus=__atomic_load_n(&requested_dialogue,__ATOMIC_RELAXED);',
        "if(ticks%1000==0){ LOG(": "if(ticks%1000==0){ if(audio_trace) LOG(",
        "if(!e->aux_logged){ LOG(": "if(audio_trace && !e->aux_logged){ LOG(",
        "if(!v->was_logged && starts<128)": "if(audio_trace && !v->was_logged && starts<128)",
        "int track=!v->signal_logged": "int track=audio_trace && !v->signal_logged",
        "int diagnostic=active &&": "int diagnostic=audio_trace && active &&",
        "if(active && !a->effect_log)": "if(audio_trace && active && !a->effect_log)",
        "if(active && !a->logged)": "if(audio_trace && active && !a->logged)",
    }
    for old, new in worker_trace.items():
        if audio_c.count(old) != 1:
            raise ValueError(f"Expected one playback trace anchor: {old}")
        audio_c = audio_c.replace(old, new)
    first = audio_c.index("static void audio_output_worker(void* unused){")
    last = audio_c.index("__atomic_store_n(&worker_running,0", first)
    audio_c = audio_c[:first] + audio_c[first:last].replace("plat_sleep_ns(", "audio_worker_sleep(") + audio_c[last:]
    write_if_changed(staged_dir / "audio.c", audio_c)

    # A stick click takes effect immediately. If its partner completes a HUD chord,
    # restore the previous toggle and consume both sticks until release.
    input_c = (rt / "orbitals_input.c").read_text(encoding="utf-8")
    button_edge = "  if(held && !g->button_was){ g->button_t0=now;"
    if button_edge in input_c:
        input_c = '#include "orbitals_hud_ps5.h"\n' + input_c.replace(button_edge, """\
  static int pending_stick_toggle[SLOTS];
  int stick = G.button == 7 || G.button == 8;
  if (!held || !g->button_was) pending_stick_toggle[s] = 0;
  if (stick && orbitals_hud_took_stick_chord(s)) {
    if (pending_stick_toggle[s] == G.button) g->toggled_off = !g->toggled_off;
    pending_stick_toggle[s] = 0;
    g->button_t0 = 0;
    g->button_was = held;
  } else if (stick && held && !g->button_was && G.button_toggle) {
    pending_stick_toggle[s] = G.button;
  }
""" + button_edge, 1)
    write_if_changed(staged_dir / "orbitals_input.c", input_c)

    # 4) main.c: share swr_interp_entry with statically linked module.c & wire swr_dynamic_calls statically
    main_c = (rt / "main.c").read_text(encoding="utf-8")
    assert '{"audio_slowdown","1",' in main_c, "main.c audio_slowdown INI default anchor missing"
    option = '    else if(!strcmp(k,"audio_slowdown"))'
    if main_c.count(option) != 1:
        raise ValueError("Expected one audio option parser")
    main_c = main_c.replace(
        option, '    else if(!strcmp(k,"audio_buffer_ms")) orbitals_audio_buffer_option(v);\n'
        '    else if(!strcmp(k,"audio_dialogue_focus")) orbitals_audio_dialogue_option(v);\n' + option,
    )
    main_c = main_c.replace(
        '{"audio_slowdown","1",',
        '{"audio_buffer_ms","auto","auto = adaptive, direct = short native-rate queue, continuous = deep native-rate queue, sync = shorter delay, stable = extra reserve, 0 = low latency, 40-300 = fixed buffer in ms. Restart to apply."},\n'
        '  {"audio_dialogue_focus","1","0 = original, 1 = surround focus, 2 = also lift quiet dialogue and tame loud stereo effects. Restart to apply."},\n'
        '  {"audio_slowdown","0",', 1,
    )
    main_c = main_c.replace(
        "1 = slow live audio smoothly when the PC cannot keep up; retain every queued sample (F1)",
        "1 = smooth the small playback speed adjustments used to manage the PS5 audio queue",
    )
    # Keep periodic stack walks and file writes off the input loop unless requested.
    # The independent no-progress watchdog still reports genuine stalls.
    dump = "if(tick%900==0){ extern __thread FILE* g_log_redirect;"
    if main_c.count(dump) != 1:
        raise ValueError("Expected one periodic thread dump in main.c")
    main_c = main_c.replace(dump, dump.replace("if(tick", "if(g_opt_diag && tick"))
    main_c = main_c.replace("GuestFn swr_interp_entry;", "extern GuestFn swr_interp_entry;", 1)
    main_c = main_c.replace(
        "int code_dynamic_call(u64 pc){\n"
        "  const u64* l= g_code_dl? (const u64*)plat_dl_sym(g_code_dl,\"swr_dynamic_calls\") : NULL;\n"
        "  for(;l && *l;l++) if(*l==pc) return 1;\n"
        "  return 0;\n"
        "}",
        "extern const u64 swr_dynamic_calls[] __attribute__((weak));\n"
        "int code_dynamic_call(u64 pc){\n"
        "  const u64* l= g_code_dl? (const u64*)plat_dl_sym(g_code_dl,\"swr_dynamic_calls\") : swr_dynamic_calls;\n"
        "  for(;l && *l;l++) if(*l==pc) return 1;\n"
        "  return 0;\n"
        "}",
        1,
    )
    # Support all-in-one .ffpkg (/app0/Orbitals_data) while keeping g_exedir writable in /data/orbitals-ps5/
    datadir_anchor = '  snprintf(g_datadir,sizeof g_datadir,"%s%s_data/",g_exedir,g_exename);'
    assert datadir_anchor in main_c, "main.c g_datadir anchor missing"
    main_c = main_c.replace(
        datadir_anchor,
        '  { const char *gd_=getenv("ORBITALS_PS5_GAME_DATA_DIR");\n'
        '    if(gd_ && *gd_) snprintf(g_datadir,sizeof g_datadir,"%s/",gd_);\n'
        '    else snprintf(g_datadir,sizeof g_datadir,"%s%s_data/",g_exedir,g_exename); }',
        1,
    )
    renderer_submit = "swr_audio_submit_at(pcm,SWR_AUDIO_FRAMES,block_end);"
    if main_c.count(renderer_submit) != 1:
        raise ValueError("Expected one renderer submission")
    main_c = main_c.replace(renderer_submit, "orbitals_audio_submit_source(o,pcm,SWR_AUDIO_FRAMES,block_end);")
    restart = "if(!o->u[6] || (!o->u[7] && starts_voice && now>o->u[6])) o->u[6]=now;"
    if main_c.count(restart) != 1:
        raise ValueError("Expected one idle renderer clock reset")
    main_c = main_c.replace(restart, """if(!o->u[6] || (!o->u[7] && starts_voice && now>o->u[6])){
      if(o->u[6] && now-o->u[6]>5000000ull) orbitals_audio_restart_source(o);
      o->u[6]=now;
    }""")
    write_if_changed(staged_dir / "main.c", main_c)

    # 5) nvn_glue.c: FreeBSD pthread_getthreadid_np & pthread_set_name_np (no Linux SYS_gettid)
    glue_c = (rt / "nvn_glue.c").read_text(encoding="utf-8")
    glue_c = glue_c.replace("#include <sys/syscall.h>", "#include <pthread_np.h>", 1)
    glue_c = glue_c.replace("return (u32)syscall(SYS_gettid);", "return (u32)pthread_getthreadid_np();", 1)
    glue_c = glue_c.replace("pthread_setname_np(pthread_self(),b);", "pthread_set_name_np(pthread_self(),b);", 1)
    write_if_changed(staged_dir / "nvn_glue.c", glue_c)

    # 6) nvn_hook.c: remove posix_spawnp & <spawn.h> on PS5 (always offline cache).
    #    Note: do NOT permanently promote callers of nn::audio::WriteOutputStream — UE5/Wwise
    #    dispatches WriteOutputStream across general TaskGraph worker threads, so promoting
    #    them to 635 causes 9 general UE5 workers to preempt NVN translation (665) & present (655).
    hook_c = (rt / "nvn_hook.c").read_text(encoding="utf-8")
    hook_c = hook_c.replace("#include <spawn.h>", "/* PS5: no spawn.h */")
    hook_c = hook_c.replace(
        "if(!posix_spawnp(&p,py,NULL,NULL,av,environ)) started=1; else LOG(\"nvn: the live shader translator didn't start: is python3 there?\\n\");",
        "(void)p; (void)av; (void)environ; LOG(\"nvn: offline pre-translated shader cache mode (PS5)\\n\");",
        1,
    )
    write_if_changed(staged_dir / "nvn_hook.c", hook_c)

    # 7) svc_fs.c: isolate per-user saves and keep cached files open across concurrent reads.
    fs_c = (rt / "svc_fs.c").read_text(encoding="utf-8")
    fs_c = '#include "orbitals_plat_ps5.h"\n#include <unistd.h>\n' + fs_c
    # Keep each name's original index when sorting wide RomFS directories.
    scan_sort = """    char** idx=malloc(sizeof(char*)*(n?n:1)); int m=0;
    for(int i=0;i<n;i++) if(isdir[i]==(pass==0)) idx[m++]=names[i];
    qsort(idx,m,sizeof(char*),cmpname);
    for(int k=0;k<m;k++){ int i=0; while(names[i]!=idx[k]) i++;
"""
    assert scan_sort in fs_c, "svc_fs.c scan_sort anchor missing"
    fs_c = fs_c.replace(scan_sort, """    /* cmpname compares the first char * in each record. */
    typedef struct { char *name; int index; } ScanEntry;
    ScanEntry *idx=malloc(sizeof(*idx)*(n?n:1)); int m=0;
    for(int i=0;i<n;i++) if(isdir[i]==(pass==0)) idx[m++]=(ScanEntry){names[i],i};
    qsort(idx,m,sizeof(*idx),cmpname);
    for(int k=0;k<m;k++){ int i=idx[k].index;
""", 1)
    assert "#define NOPEN 48" in fs_c, "svc_fs.c NOPEN anchor missing"
    fs_c = fs_c.replace("#define NOPEN 48", "#define NOPEN 256", 1)
    old_open = """static FILE* rf_open(const char* path){
  int lru=0;
  for(int i=0;i<NOPEN;i++){ if(openf[i].path==path){ openf[i].last=++openclk; return openf[i].f; } if(openf[i].last<openf[lru].last) lru=i; }
  if(openf[lru].f) fclose(openf[lru].f);
  openf[lru].f=plat_fopen(path,"rb"); openf[lru].path=path; openf[lru].last=++openclk; return openf[lru].f; }"""
    cache_edits = (
        ("static PMutex g_romlock;", "static PMutex g_romlock;\nstatic PCond rom_idle;"),
        ("pm_init(&g_romlock);", "pm_init(&g_romlock); pc_init(&rom_idle);"),
        ("static struct { const char* path; FILE* f; u64 last; } openf[NOPEN]; static u64 openclk;",
         '#include "orbitals_romfs_cache.h"'),
        (old_open, ""),
    )
    for original, replacement in cache_edits:
        if fs_c.count(original) != 1:
            raise ValueError(f"Unrecognized RomFS cache in svc_fs.c: {original.splitlines()[0]}")
        fs_c = fs_c.replace(original, replacement, 1)
    read_edits = (
        ("#define FS_NOTFOUND RC(2,1)", '#define FS_NOTFOUND RC(2,1)\n#include "orbitals_romfs_read.h"'),
        ("if(off+sz>rtotal)", "if(sz>rtotal-off)"),
        ("romfs_read(off,GP(a),sz); return 0;", "return romfs_read(off,GP(a),sz);"),
    )
    for original, replacement in read_edits:
        if fs_c.count(original) != 1:
            raise ValueError(f"Unrecognized RomFS read path in svc_fs.c: {original}")
        fs_c = fs_c.replace(original, replacement, 1)
    rraw_anchor = "  if(rraw){ pm_lock(&g_romlock); int r=plat_pread(rraw,d,size,off); pm_unlock(&g_romlock); return r<0? -1 : 0; }"
    assert rraw_anchor in fs_c, "svc_fs.c rraw pread anchor missing"
    fs_c = fs_c.replace(
        rraw_anchor,
        "  if(rraw){ (void)orbitals_vm_back_range((uint64_t)(uintptr_t)d, size, 1); return romfs_read_exact(fileno(rraw),d,size,off); }",
        1,
    )
    # Snapshot the first-read flag under the cache lock. The logger may
    # flush to disk, so call it only after releasing that lock.
    first_read = r'    if(!f->logged){ f->logged=1; LOG("romfs: %s (%.1f KB)\n",f->path+g_romdir_len,(double)f->size/1024.0); }'
    romread_anchor = (
        first_read + "\n"
        "    FILE* fp=rf_open(f->path);\n"
        "    /* SWR_TRACE_BK2=1: reads of Bink movies, the first 300 one by one (time, offset in the file, size, host time), then\n"
        "       one summary a second, to see what a movie start waits for */\n"
        "    static int tr_bk2=-1; if(tr_bk2<0){ const char* e=getenv(\"SWR_TRACE_BK2\"); tr_bk2= e && *e>='1' && *e<='2' ? *e-'0' : 0; }\n"
        "    u64 t_rd= tr_bk2? plat_ns() : 0;\n"
        "    if(!fp || plat_pread(fp,d,n,off-f->off)<(int)n){ memset(d,0,n); }"
    )
    assert romread_anchor in fs_c, "svc_fs.c romfs_read pread anchor missing"
    fs_c = fs_c.replace(
        romread_anchor,
        "    RomFileHandle* handle=rom_acquire(f->path);\n"
        "    if(!handle){\n"
        "      int result=(errno==ENOENT || errno==ENOTDIR)? FS_NOTFOUND : RC(2,5000);\n"
        "      pm_unlock(&g_romlock); return result;\n"
        "    }\n"
        "    static int tr_bk2=-1; if(tr_bk2<0){ const char* e=getenv(\"SWR_TRACE_BK2\"); tr_bk2= e && *e>='1' && *e<='2' ? *e-'0' : 0; }\n"
        "    int first_read=!f->logged; f->logged=1;\n"
        "    pm_unlock(&g_romlock);\n"
        '    if(first_read) LOG("romfs: %s (%.1f KB)\\n",f->path+g_romdir_len,(double)f->size/1024.0);\n'
        "    u64 t_rd= tr_bk2? plat_ns() : 0;\n"
        "    (void)orbitals_vm_back_range((uint64_t)(uintptr_t)d, n, 1);\n"
        "    int result=romfs_read_exact(fileno(handle->file),d,n,off-f->off);\n"
        "    pm_lock(&g_romlock);\n"
        "    rom_release(handle,result!=0);\n"
        "    if(result){ pm_unlock(&g_romlock); return result; }",
        1,
    )
    fs_c = fs_c.replace(
        'snprintf(p,sizeof p,"%ssave/%s",g_datadir,kind);',
        '{ const char* ps5_sv=getenv("ORBITALS_PS5_SAVE_DIR"); if(ps5_sv && *ps5_sv) snprintf(p,sizeof p,"%s/%s",ps5_sv,kind); else snprintf(p,sizeof p,"%ssave/%s",g_datadir,kind); }',
        1,
    )
    # Give DeleteDirectory its own nonrecursive handler.
    delete_directory = r"""case 3: {
      read_path(c,0,p,sizeof p);
      const char* entry=p+strspn(p,"/\\");
      while(*entry=='.' && strcspn(entry,"/\\")==1){
        ++entry;
        entry+=strspn(entry,"/\\");
      }
      if(!*entry) return RC(2,6031); /* DirectoryNotDeletable: the mount root */
      host_path(fs,p,hp,sizeof hp);
      if(rmdir(hp)==0) return 0;
      if(errno==ENOTEMPTY || errno==EEXIST) return RC(2,8); /* DirectoryNotEmpty */
      if(errno==ENOENT || errno==ENOTDIR) return FS_NOTFOUND;
      if(errno==EBUSY) return RC(2,7); /* TargetLocked */
      if(errno==EPERM || errno==EACCES || errno==EROFS) return RC(2,6400); /* PermissionDenied */
      return RC(2,5000); /* Unexpected */
    }
    case 4: case 13: {"""
    fs_c, count = re.subn(r"\bcase\s+3\s*:\s*case\s+4\s*:\s*case\s+13\s*:\s*\{",
                          lambda _: delete_directory, fs_c)
    if count != 1:
        raise ValueError(f"Expected one directory deletion handler in svc_fs.c, found {count}")
    fs_c = '#include <errno.h>\n' + fs_c
    write_if_changed(staged_dir / "svc_fs.c", fs_c)

    # 8) shader_proc.c: avoid fork/exec if referenced (check if needed)
    sp_c = (rt / "shader_proc.c").read_text(encoding="utf-8")
    if "posix_spawn" in sp_c or "fork(" in sp_c:
        # Provide minimal headless stubs since PS5 uses Vulkan NVN (never OpenGL shader_proc)
        write_if_changed(
            staged_dir / "shader_proc.c",
            "/* PS5: OpenGL shader helper process unused under Vulkan NVN */\n"
            "#include \"rt.h\"\n"
            "int g_shader_proc = 0;\n"
            "void shader_proc_init(void) {}\n"
            "void shader_proc_shutdown(void) {}\n"
            "int shader_proc_compile(const char* a, const char* b, u8** c, u32* d, u32* e){ (void)a;(void)b;(void)c;(void)d;(void)e; return -1; }\n"
            "int shader_proc_compile_cs(const char* a, u8** b, u32* c, u32* d){ (void)a;(void)b;(void)c;(void)d; return -1; }\n",
        )
    # 8b) kernel.c: Starvation-free PS5 Orbis OS priority hierarchy:
    # Wwise / real-time audio <30 -> 635 (below aout_clock 630, strictly above tid=81 & present 655/aq 665);
    # main GameThread + high-prio <=42 (Render/RHI) -> 685 (strictly above TaskGraph workers);
    # Foreground TaskGraph + Wwise CAkAudioMgr (43..44) -> 700 (fair time-slicing without starvation);
    # Low background / streaming I/O (>=45) -> 735 (never starves 700 workers).
    kern_c = (rt / "kernel.c").read_text(encoding="utf-8")
    # Address history is diagnostic only. Use the same opt-in as condition
    # tracing. A signal used to acquire the kernel lock twice just to count
    # waiters, and every wait took the shared history lock twice.
    for number, call in (
        ("34", "svc_wait_addr(t,a,(u32)x[1],(i32)(u32)x[2],(i64)x[3])"),
        ("35", "svc_signal_addr(a,(u32)x[1],(i32)(u32)x[2],(i32)(u32)x[3])"),
    ):
        anchor = f"  case 0x{number}: {{ u64 a=x[0];"
        if kern_c.count(anchor) != 1 or kern_c.count(f"x[0]={call};") != 1:
            raise ValueError("Unexpected address arbitration dispatch")
        kern_c = kern_c.replace(anchor, anchor + f"\n    if(!g_trace_cv){{ x[0]={call}; return; }}\n   ")
    kern_c = kern_c.replace(
        '      LOG("  address %llx (now %x), %u arbiter calls (last 8):',
        '      if(!g_trace_cv) LOG("  address %llx (now %x), history disabled\\n",'
        '(unsigned long long)a,gr32(a));\n'
        '      else LOG("  address %llx (now %x), %u arbiter calls (last 8):',
    )
    # Time other guest synchronization while the writer is between stream
    # waits. smx_return_ns is cleared before offering data or sleeping on SMX.
    sleeper = "static int sleep_nl(KThread* t, i64 timeout){"
    if kern_c.count(sleeper) != 1:
        raise ValueError("Unexpected kernel wait helper")
    kern_c = kern_c.replace(sleeper, """
static int sleep_raw_nl(KThread* t, i64 timeout);
static int sleep_nl(KThread* t, i64 timeout){
  if(!t->smx_return_ns) return sleep_raw_nl(t,timeout);
  u64 start=plat_ns();
  int ok=sleep_raw_nl(t,timeout);
  u64 end=plat_ns();
  if(end>=start) t->smx_block_ns+=end-start;
  return ok;
}
static int sleep_raw_nl(KThread* t, i64 timeout){""")
    kern_c = (
        "#include <pthread.h>\n"
        "extern int32_t scePthreadSetprio(pthread_t thread, int prio);\n"
        "static inline int ps5_nx_prio_(int p){\n"
        "  if(p < 40) return 635;\n"
        "  if(p <= 42) return 685;\n"
        "  if(p == 43 || p == 45) return 695;\n"
        "  if(p == 44) return 705;\n"
        "  return 735;\n"
        "}\n"
        "static inline u64 ps5_wwise_entry_(const KThread* t){\n"
        "  if(!t) return 0;\n"
        "  if(t->entry >= 0x469D0000ULL && t->entry < 0x46B60000ULL) return t->entry;\n"
        "  u64 arg = t->arg;\n"
        "  if(guest_span_readable(arg + 80, 16, 8)){\n"
        "    u64 sb = gr64(arg + 80), ss = gr64(arg + 88);\n"
        "    if(ss >= 64 && sb + ss > sb && guest_span_readable(sb + ss - 32, 8, 8)){\n"
        "      u64 fn = gr64(sb + ss - 32);\n"
        "      if(fn >= 0x469D0000ULL && fn < 0x46B60000ULL) return fn;\n"
        "    }\n"
        "  }\n"
        "  return 0;\n"
        "}\n"
        r"""
/* Some audio pool threads enter through a common engine wrapper. Classify
   repeated waits, never an isolated call. Read only the current thread's
   saved registers. Do not take the memory lock under the kernel lock. */
extern int orbitals_audio_stack(u64 sp,u64 fp,u64 top);
static unsigned audio_helpers, audio_promotions;
/* Split elapsed wall time between two successful waits on the same stream.
   This includes descheduling and guest work, not just CPU execution. */
static u64 writer_cycles, writer_outside_ns, writer_wait_ns, writer_over_budget, writer_marginal;
static u64 writer_block_ns, writer_block_late;
static u64 writer_cpu_cycles, writer_cpu_ns, writer_cpu_late;
void orbitals_take_writer_cpu(u64* count,u64* cpu,u64* over){
  *count=__atomic_exchange_n(&writer_cpu_cycles,0,__ATOMIC_RELAXED);
  *cpu=__atomic_exchange_n(&writer_cpu_ns,0,__ATOMIC_RELAXED);
  *over=__atomic_exchange_n(&writer_cpu_late,0,__ATOMIC_RELAXED);
}
void orbitals_take_writer_blocks(u64* blocked,u64* crossing){
  *blocked=__atomic_exchange_n(&writer_block_ns,0,__ATOMIC_RELAXED);
  *crossing=__atomic_exchange_n(&writer_block_late,0,__ATOMIC_RELAXED);
}
void orbitals_take_writer_stats(u64* count,u64* outside,u64* wait,u64* over,u64* over_10050){
  *count=__atomic_exchange_n(&writer_cycles,0,__ATOMIC_RELAXED);
  *outside=__atomic_exchange_n(&writer_outside_ns,0,__ATOMIC_RELAXED);
  *wait=__atomic_exchange_n(&writer_wait_ns,0,__ATOMIC_RELAXED);
  *over=__atomic_exchange_n(&writer_over_budget,0,__ATOMIC_RELAXED);
  *over_10050=*over+__atomic_exchange_n(&writer_marginal,0,__ATOMIC_RELAXED);
}
static void audio_writer_return(KThread* t,const KObj* event,u64 prev,u64 entered,u64 cpu_end){
  if((uintptr_t)event!=t->ps5_smx_event) return;
  u64 now=plat_ns();
  u64 cpu_start=t->smx_cpu_ns;
  t->smx_cpu_ns=plat_thread_cpu_ns();
  u64 blocked=t->smx_block_ns;
  t->smx_block_ns=0;
  t->smx_return_ns=now;
  if(!prev || entered<prev || now<entered || now-prev>1000000000ull) return;
  /* Count only valid same-thread readings. Include a small tolerance for
     clock quantization and sampling order at the two wait boundaries. */
  if(cpu_start && cpu_end>=cpu_start && cpu_end-cpu_start<=entered-prev+100000ull){
    __atomic_fetch_add(&writer_cpu_cycles,1,__ATOMIC_RELAXED);
    __atomic_fetch_add(&writer_cpu_ns,cpu_end-cpu_start,__ATOMIC_RELAXED);
    if(cpu_end-cpu_start>10050000ull) __atomic_fetch_add(&writer_cpu_late,1,__ATOMIC_RELAXED);
  }
  if(blocked && blocked<=entered-prev){
    __atomic_fetch_add(&writer_block_ns,blocked,__ATOMIC_RELAXED);
    if(entered-prev>10050000ull && entered-prev-blocked<=10050000ull)
      __atomic_fetch_add(&writer_block_late,1,__ATOMIC_RELAXED);
  }
  __atomic_fetch_add(&writer_cycles,1,__ATOMIC_RELAXED);
  __atomic_fetch_add(&writer_outside_ns,entered-prev,__ATOMIC_RELAXED);
  __atomic_fetch_add(&writer_wait_ns,now-entered,__ATOMIC_RELAXED);
  /* Count disjoint buckets. A late cycle still costs one atomic update. */
  if(entered-prev>10290000ull) __atomic_fetch_add(&writer_over_budget,1,__ATOMIC_RELAXED);
  else if(entered-prev>10050000ull) __atomic_fetch_add(&writer_marginal,1,__ATOMIC_RELAXED);
}
void orbitals_worker_stats(unsigned* active,unsigned* total){
  *active=__atomic_load_n(&audio_helpers,__ATOMIC_RELAXED);
  *total=__atomic_load_n(&audio_promotions,__ATOMIC_RELAXED);
}
static int audio_wait_site(KThread* t){
  if(t->is_main || t->id<=2 || t->ps5_wwise || t->ps5_smx_boosted) return -1;
  u64 lr=t->cpu.x[30];
  if(!(lr&3) && lr>=0x469D0000ULL && lr<0x46B60000ULL) return 1;
  if(++t->audio_checks & 15u) return -1;
  return orbitals_audio_stack(t->cpu.x[31],t->cpu.x[29],t->stack_top);
}
/* All transitions below are serialized by g_klock. The stream writer
   has its own higher priority. Return the slot on exit or a role change. */
static void audio_forget_nl(KThread* t){
  if(t->audio_helper){
    __atomic_fetch_sub(&audio_helpers,1,__ATOMIC_RELAXED);
    t->audio_helper=0;
  }
  t->audio_hits=t->audio_misses=0;
}
static void audio_observe_nl(KThread* t,int site){
  if(site<0 || t->state!=1 || t->ps5_smx_boosted || t->ps5_wwise || t->prio<=42) return;
  if(!site){
    t->audio_hits=0;
    if(t->audio_helper && ++t->audio_misses>=2 &&
       !scePthreadSetprio(pthread_self(),ps5_nx_prio_(t->prio))) audio_forget_nl(t);
    return;
  }
  t->audio_misses=0;
  if(t->audio_hits<8) ++t->audio_hits;
  if(t->audio_hits<8) t->audio_checks=15;
  if(t->audio_hits<8 || t->audio_helper || __atomic_load_n(&audio_helpers,__ATOMIC_RELAXED)>=3) return;
  if(!scePthreadSetprio(pthread_self(),640)){
    t->audio_helper=1;
    t->audio_hits=0;
    __atomic_fetch_add(&audio_helpers,1,__ATOMIC_RELAXED);
    __atomic_fetch_add(&audio_promotions,1,__ATOMIC_RELAXED);
  }
}
"""
        "static inline int ps5_thread_prio_(const KThread* t, int requested){\n"
        "  return t->ps5_wwise || t->audio_helper ? 640 : ps5_nx_prio_(requested);\n"
        "}\n"
        "/* Called under g_klock. Retry a failed promotion on the next audio wait. */\n"
        "static inline void ps5_smx_wait_(KThread* t, const KObj* event, u32 handle){\n"
        '  if(!event->name || strcmp(event->name,"sysmix stream data")) return;\n'
        "  t->ps5_smx_event=(uintptr_t)event; t->ps5_smx_handle=handle;\n"
        "  if(t->ps5_smx_boosted) return;\n"
        "  if(scePthreadSetprio(pthread_self(), 635)==0){ audio_forget_nl(t); t->ps5_smx_boosted=1; }\n"
        "}\n"
        + kern_c
    )
    publish_host = "  __atomic_store_n(&t->host,plat_thread_self(),__ATOMIC_RELEASE);"
    if kern_c.count(publish_host) != 1:
        raise ValueError("Expected one guest thread startup")
    kern_c = kern_c.replace(
        publish_host,
        "  /* The guest wrapper reuses its entry slot after launch. Classify it\n"
        "     once, before guest execution, and serialize the initial priority\n"
        "     with SetThreadPriority so the last request wins. */\n"
        "  { u64 wf_ = ps5_wwise_entry_(t); void* host = plat_thread_self();\n"
        "    pm_lock(&g_klock);\n"
        "    t->ps5_wwise = wf_ != 0;\n"
        "    __atomic_store_n(&t->host,host,__ATOMIC_RELEASE);\n"
        "    (void)scePthreadSetprio(pthread_self(), ps5_thread_prio_(t,t->prio));\n"
        "    pm_unlock(&g_klock);\n"
        '    if(wf_) LOG("[ps5-prio] promoted Wwise engine thread tid=%llu fn=0x%llx -> prio 640\\n", (unsigned long long)t->id, (unsigned long long)wf_); }',
        1,
    )
    svc0d_anchor = "  case 0x0D: { KThread* n=(KThread*)h_get_type((u32)x[0],KO_THREAD); if(!n){ x[0]=R_BADHANDLE; return; } n->prio=(int)(u32)x[1]; x[0]=0; return; }"
    assert svc0d_anchor in kern_c, "kernel.c SVC 0x0D anchor missing"
    kern_c = kern_c.replace(
        svc0d_anchor,
        """  case 0x0D: {
    KThread* n=(KThread*)h_get_type((u32)x[0],KO_THREAD);
    if(!n){ x[0]=R_BADHANDLE; return; }
    int requested=(int)(u32)x[1];
    /* Serialize with audio promotion and the transition to exited, before
       svc_exit_thread frees the host handle. Keep the guest priority visible. */
    pm_lock(&g_klock);
    n->prio=requested;
    if(requested<=42) audio_forget_nl(n);
    if(n->state==1 && !n->ps5_smx_boosted){
      void* hp=__atomic_load_n(&n->host,__ATOMIC_ACQUIRE);
      if(hp) (void)scePthreadSetprio(*(pthread_t*)hp,ps5_thread_prio_(n,requested));
    }
    pm_unlock(&g_klock);
    x[0]=0; return;
  }""",
        1,
    )
    end_thread = "pm_lock(&g_klock); t->state=2; kobj_signal_nl(&t->o);"
    cv = "static u32 svc_wait_cv(KThread* t, u64 maddr, u64 key, u32 tag, i64 timeout){\n  pm_lock(&g_klock);"
    sync = "  if(t->cancel){ t->cancel=0; pm_unlock(&g_klock); return R_CANCELLED; }\n  u64 end="
    if any(kern_c.count(x)!=1 for x in (end_thread, cv, sync)):
        raise ValueError("Unexpected kernel wait or exit implementation")
    kern_c = kern_c.replace(end_thread, end_thread.replace("t->state=2;", "audio_forget_nl(t); t->state=2;"))
    kern_c = kern_c.replace(cv, cv.replace("  pm_lock", "  int site=timeout ? audio_wait_site(t) : -1;\n  pm_lock")
                            + "\n  audio_observe_nl(t,site);")
    kern_c = kern_c.replace(sync, sync.replace("  u64 end=", "  audio_observe_nl(t,site);\n  u64 end="))
    # Repair logging can flush the file and stderr while audio is waiting
    # for g_klock. Capture the sampled details and log from the frontend.
    repair = r'''static void heal_note(const char* what, u64 addr, u32 v){
  if(g_heal_n++<20 || !(g_heal_n&1023)) WARN("kernel: mutex %llx repaired (%s, value %x) [%d times]\n",(unsigned long long)addr,what,v,g_heal_n); }'''
    sweep_end = """    if(!changed) break;
  }
  pm_unlock(&g_klock); }"""
    if kern_c.count(repair) != 1 or kern_c.count(sweep_end) != 1:
        raise ValueError("Expected one mutex repair logger and sweep")
    kern_c = kern_c.replace(repair, r"""/* Under g_klock, retain the first 20 notices and the latest
   periodic sample between frontend sweeps. Reasons are string literals. */
typedef struct { const char* what; u64 addr; u32 value; int count; } HealNotice;
static HealNotice heal_pending[21];
static unsigned heal_used;
static void heal_note(const char* what, u64 addr, u32 v){
  if(++g_heal_n>20 && (g_heal_n&1023)) return;
  unsigned i=heal_used<21 ? heal_used++ : 20;
  heal_pending[i]=(HealNotice){what,addr,v,g_heal_n};
}""")
    kern_c = kern_c.replace(sweep_end, r"""    if(!changed) break;
  }
  HealNotice notes[21];
  unsigned n=heal_used;
  if(n) memcpy(notes,heal_pending,n*sizeof *notes);
  heal_used=0;
  pm_unlock(&g_klock);
  for(unsigned i=0;i<n;i++){
    const HealNotice* p=&notes[i];
    WARN("kernel: mutex %llx repaired (%s, value %x) [%d times]\n",
         (unsigned long long)p->addr,p->what,p->value,p->count);
  }
}""")
    # A repeated mixer notification can race both kernel and guest resets.
    # Keep transitions to ready and all waiter-list changes under g_klock.
    event_access = {
        "return ((KEvent*)o)->signaled;":
            "return __atomic_load_n(&((KEvent*)o)->signaled,__ATOMIC_ACQUIRE);",
        "e->signaled=1; kobj_signal_nl(&e->o);":
            "__atomic_store_n(&e->signaled,1,__ATOMIC_RELEASE); kobj_signal_nl(&e->o);",
        "int was=e->signaled; e->signaled=0;":
            "int was=__atomic_exchange_n(&e->signaled,0,__ATOMIC_ACQ_REL);",
        "pm_lock(&g_klock); e->signaled=0;":
            "pm_lock(&g_klock); __atomic_exchange_n(&e->signaled,0,__ATOMIC_ACQ_REL);",
    }
    for old, new in event_access.items():
        if kern_c.count(old) != 1:
            raise ValueError(f"Expected one event state access: {old}")
        kern_c = kern_c.replace(old, new)
    # An overloaded producer may always find its event ready. Only promote a
    # multi-object waiter when the actual selected event is the audio event.
    ready = "if(objs[i]->is_signaled(objs[i])){ *out_idx=i;"
    if kern_c.count(ready) != 1:
        raise ValueError("Expected one signaled wait result")
    kern_c = kern_c.replace(ready, ready + """
      if(timeout!=0){
        int same=(uintptr_t)objs[i]==writer_event;
        ps5_smx_wait_(t,objs[i],hs[i]);
        audio_writer_return(t,objs[i],same ? writer_prev : 0,writer_entry,writer_cpu_end);
      }""")
    # Never enter the mixer with g_klock held. The saved event is only
    # an identity token. The live stream owns the reference under g_smx_lk.
    handles = "  for(u32 i=0;i<n;i++) hs[i]=gr32(hptr+i*4);"
    if kern_c.count(handles) != 1:
        raise ValueError("Expected one guest wait handle list")
    kern_c = kern_c.replace(handles, handles + """
  int site=timeout && n ? audio_wait_site(t) : -1;
  u64 writer_prev=0, writer_entry=0, writer_cpu_end=0;
  uintptr_t writer_event=t->ps5_smx_event;
  if(timeout!=0 && writer_event){
    extern int orbitals_smx_offer(uintptr_t event);
    for(u32 i=0;i<n;i++) if(hs[i]==t->ps5_smx_handle){
      writer_prev=t->smx_return_ns;
      t->smx_return_ns=0; /* Ignore cancelled, timed-out or unrelated wakeups. */
      writer_entry=plat_ns();
      if(writer_prev) writer_cpu_end=plat_thread_cpu_ns();
      orbitals_smx_offer(t->ps5_smx_event);
      break;
    }
  }""")
    wait_anchor = '    t->woken=0; t->wait_kind=1; t->wait_name= n? objs[0]->name : "sleep"; t->wait_timeout=timeout;'
    assert wait_anchor in kern_c, "kernel.c svc_wait_sync wait_name anchor missing"
    kern_c = kern_c.replace(
        wait_anchor,
        wait_anchor + "\n    if(n==1) ps5_smx_wait_(t,objs[0],hs[0]);",
        1,
    )
    kern_c += """
/* Lock-free guest PC/LR hot-bucket sampler for PS5 selective -O2 PGO */
void orbitals_ps5_sample_hot_chunks(const char *out_path, int duration_ms) {
    enum { NB = 2560 }; /* 2560 x 64 KiB = 160 MiB covering [0x40000000 .. 0x4A000000) */
    uint32_t *hits = (uint32_t *)calloc(NB, sizeof(uint32_t));
    if (!hits) return;
    uint64_t total = 0, active_hits = 0;
    int iters = duration_ms / 2;
    if (iters < 100) iters = 100;
    for (int it = 0; it < iters; ++it) {
        int nt = g_nthreads;
        if (nt > 256) nt = 256;
        for (int i = 0; i < nt; ++i) {
            KThread *t = g_threads[i];
            if (!t || t->state != 1 || t->wait_kind != 0) continue;
            u64 a = t->cpu.x[30];
            if (a < 0x40000000ULL || a >= 0x4A000000ULL) a = t->cpu.pc;
            if (a >= 0x40000000ULL && a < 0x4A000000ULL) {
                hits[(a - 0x40000000ULL) >> 16]++;
                active_hits++;
            }
            total++;
        }
        plat_sleep_ns(2000000ULL); /* 2 ms */
    }
    FILE *f = fopen(out_path, "w");
    if (f) {
        fprintf(f, "# PS5 guest hot-bucket profile: total=%llu active=%llu\\n",
                (unsigned long long)total, (unsigned long long)active_hits);
        for (int b = 0; b < NB; ++b) {
            if (hits[b] > 0) {
                fprintf(f, "0x%08llx %u\\n", (unsigned long long)(0x40000000ULL + ((u64)b << 16)), hits[b]);
            }
        }
        fclose(f);
    }
    free(hits);
}
"""
    # Retain handle objects atomically with the handle-table lookup.
    ref_anchor = "int h_close(u32 h){"
    assert kern_c.count(ref_anchor) == 1

    kern_c = kern_c.replace(ref_anchor, r"""
KObj* h_get_type_ref(u32 h,int type){
  pm_lock(&g_klock);
  KObj* o=h_get_nl(h);
  if(o && o->type==type)
    kobj_ref(o);
  else
    o=NULL;
  pm_unlock(&g_klock);
  return o;
}

""" + ref_anchor,1)
    # The memory table may be full. Copy back only after the unmap can
    # commit, and keep the old ownership and accounting on failure.
    kernel_unmaps = {
        """static u32 svc_unmap_memory(u64 dst, u64 src, u64 size){
  if((dst|src|size)&0xFFF || !size) return R_BADADDR;
  memcpy(GP(src),GP(dst),size);
  mem_unmap(dst,size);""":
        """typedef struct { u8 *to, *from; u64 size; KShmem* shared; } UnmapCopy;
static void unmap_copy(void* ctx){
  UnmapCopy* copy=ctx;
  memcpy(copy->to,copy->from,copy->size);
  if(copy->shared) copy->shared->gaddr=0;
}
static u32 svc_unmap_memory(u64 dst, u64 src, u64 size){
  if((dst|src|size)&0xFFF || !size || !guest_range_valid(src,size) || !guest_range_valid(dst,size)) return R_BADADDR;
  UnmapCopy copy={GP(src),GP(dst),size,NULL};
  if(mem_unmap_with(dst,size,unmap_copy,&copy)) return R_OUTOFMEM;""",
        """  if(s->gaddr==addr){ memcpy(s->host,GP(addr),s->size); s->gaddr=0; }
  mem_unmap(addr,size); return 0; }""":
        """  if(!size || !guest_range_valid(addr,size)) return R_BADADDR;
  if(s->gaddr==addr){
    if(!guest_range_valid(addr,s->size)) return R_BADADDR;
    UnmapCopy copy={s->host,GP(addr),s->size,s};
    if(mem_unmap_with(addr,size,unmap_copy,&copy)) return R_OUTOFMEM;
  } else if(mem_unmap(addr,size)) return R_OUTOFMEM;
  return 0; }""",
        "case 0x2D: { u64 a=x[0], s=x[1];":
            "case 0x2D: { u64 a=x[0], s=x[1], removed=0;\n"
            "    if(!guest_range_valid(a,s)){ x[0]=R_BADADDR; return; }",
        "if(b.state==MS_NORMAL){ u64 n=e-p; g_phys_mapped= g_phys_mapped>n? g_phys_mapped-n : 0; }":
            "if(b.state==MS_NORMAL) removed+=e-p;",
        "    mem_unmap(a,s); x[0]=0; return; }":
            "    if(mem_unmap(a,s)){ x[0]=R_OUTOFMEM; return; }\n"
            "    g_phys_mapped=g_phys_mapped>removed ? g_phys_mapped-removed : 0;\n"
            "    x[0]=0; return; }",
    }
    for old, new in kernel_unmaps.items():
        if kern_c.count(old) != 1:
            raise ValueError(f"Expected one kernel unmap anchor: {old}")
        kern_c = kern_c.replace(old, new)
    # mem_heap_set returns HEAP_BASE even on a successful shrink to zero.
    if kern_c.count("!a && x[1]") != 3:
        raise ValueError("Expected the SetHeapSize result checks")
    kern_c = kern_c.replace("!a && x[1]", "!a")
    write_if_changed(staged_dir / "kernel.c", kern_c)

    # 8c) svc_core.c: publish live Switch 2 audsmx underrun counter, high-priority aout_clock,
    # and never inject zero-filled silence holes on partial/empty smx_pull underruns (lets
    # audio.c adaptive slowdown & 240-sample fade envelope work cleanly without crackling).
    svc_c = (rt / "svc_core.c").read_text(encoding="utf-8")
    svc_c = '#include "orbitals_hud_ps5.h"\n#include "orbitals_smx_downmix.h"\n' + svc_c
    # Avoid per-frame division in the audio stream ring traversal.
    smx_cursor_before = (
        "  for(u32 i=0;i<take;i++){\n"
        "    const u8* f=base+(u64)((r+i)%s->cap)*s->stride;\n"
        "    float ch[8]={0}; u32 n=s->channels<8? s->channels : 8;"
    )
    smx_cursor_after = (
        "  u32 cursor=r;\n"
        "  const u32 n=s->channels<8? s->channels : 8;\n"
        "  for(u32 i=0;i<take;i++){\n"
        "    const u8* f=base+(u64)cursor*s->stride;\n"
        "    if(++cursor==s->cap) cursor=0;\n"
        "    float ch[8]={0};"
    )
    assert svc_c.count(smx_cursor_before) == 1, "stream cursor anchor missing"
    svc_c = svc_c.replace(smx_cursor_before, smx_cursor_after, 1)
    smx_commit_before = "if(take){ gw32(rp,(r+take)%s->cap); s->consumed+=take; }"
    smx_commit_after = "if(take){ gw32(rp,cursor); s->consumed+=take; }"
    assert svc_c.count(smx_commit_before) == 1, "stream read pointer anchor missing"
    svc_c = svc_c.replace(smx_commit_before, smx_commit_after, 1)
    smx_surround = "    if(n>=6){ l+=.70710678f*(ch[2]+ch[4])+.5f*ch[3]; rr+=.70710678f*(ch[2]+ch[5])+.5f*ch[3]; }"
    if svc_c.count(smx_surround) != 1:
        raise ValueError("expected one stereo downmix in svc_core.c")
    svc_c = svc_c.replace(smx_surround, "    if(n>2) orbitals_smx_add_surround(ch, n, &l, &rr);", 1)
    fronts = "    float l=ch[0], rr= n>1? ch[1] : ch[0];"
    if svc_c.count(fronts) != 1:
        raise ValueError("Expected one system mixer front pair")
    svc_c = svc_c.replace(fronts, "    if(s->dialogue_focus) orbitals_focus_surround(ch,n);\n" + fronts)
    svc_c = svc_c.replace(
        "  if(take<frames) s->underruns++;",
        "  if(take<frames){ s->underruns++; orbitals_hud_note_audio_underruns(s->underruns); }",
        1,
    )
    # The guest may require room for a complete 512-frame write. Two device
    # packets leave a 32-frame tail blocking that write on a one-packet ring.
    # The output worker can drain late writes independently. Synchronous
    # playback still needs its shorter window to avoid blocking the timer.
    refill = r"""
enum { SMX_BURST_TICKS=3, SMX_SYNC_TICKS=11, SMX_QUEUE_TICKS=20, SMX_PACKET_MAX=1536 };
enum SmxMode { SMX_SHARED, SMX_SYNC, SMX_BUFFERED };

/* Time changes of the primary write cursor, not reads of the same
   packet. Use the existing mixer clock. A delayed poll can also delay
   observation, so report mixer lateness alongside the longest gap. */
static u64 smx_input_gap, smx_writes, smx_busy_offers;
static u32 smx_packet, smx_capacity;
/* Accumulate energy once per primary submission, before output processing.
   The watchdog never locks the mixer or records the soundtrack. */
static u32 smx_channels, smx_gain_pct, smx_max_debt, smx_focus_mode;
static u64 smx_power, smx_mid_power, smx_slow_writes;
void orbitals_take_mix_stats(u32* channels,u32* gain,u32* debt,u64* energy,u64* mid,u64* slow,u32* focus){
  *focus=__atomic_load_n(&smx_focus_mode,__ATOMIC_RELAXED);
  *channels=__atomic_exchange_n(&smx_channels,0,__ATOMIC_RELAXED);
  *gain=__atomic_exchange_n(&smx_gain_pct,0,__ATOMIC_RELAXED);
  *debt=__atomic_exchange_n(&smx_max_debt,0,__ATOMIC_RELAXED);
  *energy=__atomic_exchange_n(&smx_power,0,__ATOMIC_RELAXED);
  *mid=__atomic_exchange_n(&smx_mid_power,0,__ATOMIC_RELAXED);
  *slow=__atomic_exchange_n(&smx_slow_writes,0,__ATOMIC_RELAXED);
}
void orbitals_take_input_stats(u64* gap,u64* writes,u64* busy,u32* packet,u32* capacity){
  *gap=__atomic_exchange_n(&smx_input_gap,0,__ATOMIC_RELAXED);
  *writes=__atomic_exchange_n(&smx_writes,0,__ATOMIC_RELAXED);
  *busy=__atomic_exchange_n(&smx_busy_offers,0,__ATOMIC_RELAXED);
  *packet=__atomic_exchange_n(&smx_packet,0,__ATOMIC_RELAXED);
  *capacity=__atomic_exchange_n(&smx_capacity,0,__ATOMIC_RELAXED);
}
static u32 smx_pull_timed(SmxStream* s,float* mix,u32 frames,u64 now){
  u64 before=s->observed_end;
  u32 got=smx_pull(s,mix,frames);
  if(got && s->consumed==s->observed_end) s->drained_ns=now;
  if(!s->separate && s->observed_end>before){
    u64 last=s->last_input_ns;
    if(last && now>last && now-last>__atomic_load_n(&smx_input_gap,__ATOMIC_RELAXED))
      __atomic_store_n(&smx_input_gap,now-last,__ATOMIC_RELAXED);
    if(last && now>last && s->retry_packet==512 && s->rate==48000 && now-last>12500000ull)
      __atomic_fetch_add(&smx_slow_writes,1,__ATOMIC_RELAXED);
    if(s->late_frames>__atomic_load_n(&smx_max_debt,__ATOMIC_RELAXED))
      __atomic_store_n(&smx_max_debt,s->late_frames,__ATOMIC_RELAXED);
    __atomic_store_n(&smx_focus_mode,s->dialogue_focus,__ATOMIC_RELAXED);
    __atomic_store_n(&smx_channels,s->channels,__ATOMIC_RELAXED);
    __atomic_store_n(&smx_gain_pct,(u32)(s->gain*100.f+.5f),__ATOMIC_RELAXED);
    s->last_input_ns=now;
    __atomic_fetch_add(&smx_writes,1,__ATOMIC_RELAXED);
    __atomic_store_n(&smx_packet,s->retry_packet,__ATOMIC_RELAXED);
    __atomic_store_n(&smx_capacity,s->cap-1,__ATOMIC_RELAXED);
  }
  return got;
}

static u64 smx_available_output(const SmxStream* s, u32 filled){
  if(!s->rate || s->rate==48000 || s->rate>192000) return filled;
  filled+=s->held;
  if(!filled) return 0;
  /* The last interpolated position must have both neighbours. The read
     pointer after that frame must also remain within the written data. */
  u64 last=(u64)(filled-1)*48000;
  if(last<s->rate_phase) return 0;
  u64 positions=1+(last-s->rate_phase)/s->rate;
  u64 advances=((u64)filled*48000+47999-s->rate_phase)/s->rate;
  return positions<advances ? positions : advances;
}

/* A writer may need every slot for its next packet. Retain the final
   interpolation neighbour (or up to three frames for a 192 kHz source)
   locally when no more output can be produced without another write. */
static void smx_release_tail(SmxStream* s){
  if(!s->opened || !s->stride || !s->rate || s->rate==48000 || s->rate>192000) return;
  u32 r=gr32(s->buf+68), w=gr32(s->buf+4100);
  if(r>=s->cap || w>=s->cap) return;
  u32 left=w>=r ? w-r : s->cap-r+w;
  if(!left || left>3-s->held || smx_available_output(s,left)) return;
  for(u32 i=0;i<left;i++){
    float* frame=s->history[s->held++];
    smx_read_stereo(s,r,&frame[0],&frame[1]);
    if(++r==s->cap) r=0;
  }
  gw32(s->buf+68,r);
  s->consumed+=left;
}

/* Give an established small writer 200 ms to repay missed frames.
   This bounds the age of the credit without queuing extra samples. */
static u32 smx_history(const SmxStream* s){
  if(!s->wait_writer || s->consumed<48000 || s->retry_packet<=2*SWR_AUDIO_FRAMES ||
     s->retry_packet>SMX_PACKET_MAX) return SMX_QUEUE_TICKS;
  return s->retry_packet<640 ? 40u : 30u;
}

static u32 smx_refill(SmxStream* s, float* mix, u32 frames, u64 deadline, u64 now,
                      enum SmxMode mode, u32 room){
  /* Consecutive short interruptions can accumulate more missed samples
     than one gap. Count those separately from playback queue space. */
  u32 history=mode==SMX_BUFFERED ? smx_history(s) : SMX_SYNC_TICKS;
  /* A series of short writes can leave more than 300 ms outstanding.
     Remember up to half a second without increasing any read or queue
     limit. Expire the credit when the writer goes idle. */
  u32 max_late=mode==SMX_BUFFERED ? 48000/2 : history*frames;
  if(mode==SMX_SHARED || deadline>s->refill_until){
    s->late_frames=0;
    s->refill_until=0;
  }
  /* The writer can reuse its ring while the remaining samples wait for
     their original deadlines. Drain that prefix before touching new PCM. */
  u32 pending=0;
  if(s->staged && room>=frames){
    pending=s->staged<frames ? s->staged : frames;
    for(u32 j=0;j<pending*2;j++) mix[j]+=s->pending[s->staged_pos*2+j];
    s->staged-=pending;
    s->staged_pos+=pending;
    if(pending==frames){
      s->refill_until=deadline+history*5000000ull;
      return pending;
    }
  }
  u32 requested=frames;
  if(room>frames && s->late_frames && s->cap){
    u32 r=gr32(s->buf+68), w=gr32(s->buf+4100);
    if(r<s->cap && w<s->cap){
      u32 filled=w>=r ? w-r : s->cap-r+w;
      u64 available=smx_available_output(s,filled);
      if(available>frames){
        u64 extra=available-frames;
        if(extra>s->late_frames) extra=s->late_frames;
        if(extra>room-frames) extra=room-frames;
        /* The next whole write can be blocked even with a few free
           slots. Only drain frames already owed, bounded by room. */
        u32 maximum=SMX_BURST_TICKS*frames;
        if(mode==SMX_BUFFERED && (filled==s->cap-1 || s->packet_frames>=s->cap-filled) &&
           (s->late_frames>=SMX_PACKET_MAX+frames || orbitals_audio_buffered()))
          maximum=SMX_PACKET_MAX;
        if(extra>maximum-frames) extra=maximum-frames;
        requested+=(u32)extra;
      }
    }
  }
  /* A full output queue is a missed tick too. Don't move the guest cursor
     until space returns, and account for the missed time exactly once. */
  u32 got=room<frames ? 0 : pending+smx_pull_timed(s,mix+2*pending,requested-pending,now);
  if(room>=frames && got<(u64)frames+s->late_frames) smx_release_tail(s);
  if(mode!=SMX_SHARED){
    if(got>frames) s->late_frames-=got-frames;
    /* A partial packet starts playback, but empty ticks before it do not. */
    if(got<frames && (got || s->refill_until)){
      s->late_frames+=frames-got;
      if(s->late_frames>max_late) s->late_frames=max_late;
    }
    /* Start the refill window at delivery, including when a full
       queue held back just the final tick of a larger write. Ordinary
       tick-sized writes must not preserve stale debt forever. */
    int finished_packet=mode==SMX_BUFFERED && s->rate==48000 &&
                        s->previous_write>frames && s->consumed==s->observed_end;
    if(got && (!s->late_frames || got!=frames || finished_packet)){
      u64 received=mode==SMX_BUFFERED && now>deadline ? now : deadline;
      s->refill_until=received+history*5000000ull;
    }
  }
  return got;
}

static u64 primary_frames, offer_frames;
void orbitals_take_delivery_stats(u64* supplied,u64* offered){
  *supplied=__atomic_exchange_n(&primary_frames,0,__ATOMIC_RELAXED);
  *offered=__atomic_exchange_n(&offer_frames,0,__ATOMIC_RELAXED);
}

/* Split a refill into whole 5 ms packets with a possible shorter first
   packet. The device rejects any single submission larger than 240 frames. */
static void smx_submit(SmxStream* owner, const float* pcm, u32 frames, u64 end){
  if(!owner && frames){
    float power=0, mid=0;
    for(u32 i=0;i<frames;i++){
      float l=pcm[2*i], r=pcm[2*i+1];
      power+=.5f*(l*l+r*r);
      mid+=.25f*(l+r)*(l+r);
    }
    if(isfinite(power) && power<1e9f && isfinite(mid) && mid<1e9f){
      __atomic_fetch_add(&smx_power,(u64)(power*1000000.f+.5f),__ATOMIC_RELAXED);
      __atomic_fetch_add(&smx_mid_power,(u64)(mid*1000000.f+.5f),__ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&primary_frames,frames,__ATOMIC_RELAXED);
  }
  while(frames){
    u32 take=(frames-1)%SWR_AUDIO_FRAMES+1;
    frames-=take;
    u64 timestamp=end-(frames/SWR_AUDIO_FRAMES)*5000000ull;
    if(owner) orbitals_audio_submit_source(owner,pcm,take,timestamp);
    else swr_audio_submit_at(pcm,take,timestamp);
    pcm+=2*take;
  }
}

/* The watchdog reads these without ever taking an audio lock. Empty
   ticks count running streams that had room but supplied no frames. */
static u64 smx_max_late_ns, smx_empty_ticks, smx_longest_empty, smx_retry_frames;
void orbitals_take_supply_stats(u64* longest,u64* recovered){
  *longest=__atomic_exchange_n(&smx_longest_empty,0,__ATOMIC_RELAXED);
  *recovered=__atomic_exchange_n(&smx_retry_frames,0,__ATOMIC_RELAXED);
}
void orbitals_take_mixer_stats(u64* late_ns,u64* empty){
  *late_ns=__atomic_exchange_n(&smx_max_late_ns,0,__ATOMIC_RELAXED);
  *empty=__atomic_exchange_n(&smx_empty_ticks,0,__ATOMIC_RELAXED);
}

/* Spare ring space does not increase the size of a writer's packet.
   Use capacity only until the first write has been observed. */
static u32 smx_write_size(const SmxStream* s){
  if(s->retry_packet) return s->retry_packet;
  return s->packet_frames ? s->packet_frames : s->cap-1;
}

/* Only the mixer clock sets and consumes this hint. Retry between
   polls only when we already owe at least one full write. */
static int smx_retry;
static int smx_small_debt(const SmxStream* s){
  if(s->rate!=48000 || s->cap<=1 || s->late_frames<SWR_AUDIO_FRAMES) return 0;
  if(s->cap<=SWR_AUDIO_FRAMES) return 1;
  u32 packet=smx_write_size(s);
  return packet<=SMX_PACKET_MAX && s->late_frames>=packet && orbitals_audio_buffered();
}
static void smx_request_retry(const SmxStream* s){
  if(!smx_small_debt(s)) return;
  /* If at least 30 ms is missing, a 512-frame writer may need ten
     handoffs within 10 ms. Never run this faster cadence at steady state. */
  int slots=1;
  if(s->late_frames>=6*SWR_AUDIO_FRAMES && orbitals_audio_buffered()){
    slots=3;
    /* A small ring close to expiry may have only 5 ms left to catch up.
       Back off as soon as the writer cannot use the faster cadence. */
    if(s->late_frames>=16*SWR_AUDIO_FRAMES && smx_write_size(s)<=512) slots=7;
  }
  if(slots>smx_retry) smx_retry=slots;
}

/* g_smx_lk keeps the event alive. A pending manual-reset signal has
   already woken its waiters. Publish the new cursor in the same atomic
   operation that verifies no reset intervened. */
static void smx_signal_data(KEvent* e){
  int ready=1;
  if(!e->autoclear && __atomic_compare_exchange_n(&e->signaled,&ready,1,0,
       __ATOMIC_ACQ_REL,__ATOMIC_RELAXED)) return;
  kevent_signal(e);
}

/* At the intervening timer poll, a guest may already have refilled a
   one-packet ring. Only transfer frames owed by a previous tick. */
static int smx_drain_late(u64 end,u64 now,int small_only){
  int notify=0, delivered=0;
  for(SmxStream* s=g_smx;s;s=s->next){
    s->late_notify=0;
    if(small_only && !smx_small_debt(s)) continue;
    /* A late tick can put expiry between two regular deadlines. The
       intervening poll can still take a packet before credit expires. */
    if(s->staged || !s->opened || !s->cap || !s->late_frames || s->rate!=48000 ||
       (s->refill_until<end && s->refill_until<now)) continue;
    u32 r=gr32(s->buf+68), w=gr32(s->buf+4100);
    if(r>=s->cap || w>=s->cap || r==w) continue;
    u32 n=w>=r ? w-r : s->cap-r+w;
    SmxStream* owner=s->separate ? s : NULL;
    u32 room=orbitals_audio_room(owner,SMX_QUEUE_TICKS*SWR_AUDIO_FRAMES);
    if(n>room) n=room;
    if(n>s->late_frames) n=s->late_frames;
    if(n>SMX_PACKET_MAX) n=SMX_PACKET_MAX;
    if(!n) continue;
    float pcm[SMX_PACKET_MAX*2]={0};
    u32 got=smx_pull_timed(s,pcm,n,now);
    if(!got) continue;
    s->late_frames-=got;
    s->refill_until=(now>end ? now : end)+smx_history(s)*5000000ull;
    if(!owner){
      /* As on the regular tick, only count a single large-packet writer. */
      u32 owed=s==g_smx && !s->next && smx_write_size(s)>2*SWR_AUDIO_FRAMES ? s->late_frames : 0;
      orbitals_audio_note_backlog(owed);
    }
    if(!small_only) smx_request_retry(s);
    smx_submit(owner,pcm,got,end);
    if(small_only && !owner) orbitals_audio_note_retry();
    s->empty_run=0;
    if(!owner) __atomic_fetch_add(&smx_retry_frames,got,__ATOMIC_RELAXED);
    delivered=1;
    if(s->data_ev) notify=s->late_notify=1;
  }
  /* A wake can block on the kernel lock. Submit every late input first,
     as on a regular mixer tick. Only wake streams we actually drained. */
  if(notify) for(SmxStream* s=g_smx;s;s=s->next)
    if(s->late_notify) smx_signal_data(s->data_ev);
  return delivered;
}

static int smx_retry_small(void){
  extern u64 guest_ns(void);
  orbitals_audio_note_retry_poll();
  pm_lock(&g_smx_lk);
  u64 now=guest_ns();
  int delivered=orbitals_audio_threaded() && now<=g_smx_deadline+100000000ull &&
                smx_drain_late(g_smx_deadline,now,1);
  pm_unlock(&g_smx_lk);
  return delivered;
}

/* A one-packet writer cannot begin its next block until we advance the
   read cursor. Collect an overdue write at the writer's wait boundary,
   without advancing the mixer deadline or taking a future tick. */
int orbitals_smx_offer(uintptr_t event){
  extern u64 guest_ns(void);
  if(!event || !orbitals_audio_threaded()) return 0;
  if(pthread_mutex_trylock(&g_smx_lk.l)){
    __atomic_fetch_add(&smx_busy_offers,1,__ATOMIC_RELAXED);
    return 0;
  }
  SmxStream* s=g_smx;
  int delivered=0;
  if(s && !s->next && s->opened && !s->separate && (uintptr_t)s->data_ev==event &&
     s->rate==48000 && orbitals_audio_buffered()){
    s->wait_writer=1;
    orbitals_audio_note_writer(s->retry_packet);
    u64 now=guest_ns();
    /* Two 240-frame reads leave a 32-frame tail. A writer can wait
       for that tail even on a four-packet ring. Only release a single
       complete packet. Keep its samples on their original mixer ticks.
       A refill just before the second tick can miss the same
       handoff as one after it. In Direct mode, open that last poll
       only if at least half a mixer tick is already owed. Otherwise
       keep normal pacing. Always leave a poll before the deadline. */
    u64 refill_ns=s->drained_ns && now>=s->drained_ns ? now-s->drained_ns : 0;
    int single=s->cap==513;
    const u64 poll_ns=500000ull, two_ticks_ns=2*5000000ull;
    int last_poll=refill_ns>=two_ticks_ns-poll_ns && s->late_frames>=SWR_AUDIO_FRAMES/2;
    int four=s->cap==2049 && (refill_ns>two_ticks_ns || last_poll) &&
             refill_ns<=512ull*1000000000ull/48000-poll_ns;
    if(!s->staged && s->retry_packet==512 && (single || four) && s->consumed>=48000 &&
       s->late_frames<512 && now<=s->refill_until && now<=g_smx_deadline &&
       (gr32(s->buf+68)+512)%s->cap==gr32(s->buf+4100) &&
       orbitals_audio_can_stage(four) &&
       orbitals_audio_room(NULL,SMX_QUEUE_TICKS*SWR_AUDIO_FRAMES)>=512){
      memset(s->pending,0,sizeof s->pending);
      u32 got=smx_pull_timed(s,s->pending,512,now);
      if(got){
        s->refill_until=g_smx_deadline+smx_history(s)*5000000ull;
        u32 due=got<s->late_frames ? got : s->late_frames;
        s->staged_pos=due;
        s->staged=got-due;
        s->late_frames-=due;
        smx_submit(NULL,s->pending,due,g_smx_deadline);
        smx_signal_data(s->data_ev);
      }
    }else if(!s->staged && smx_small_debt(s) && now<=s->refill_until && now<=g_smx_deadline+100000000ull){
      u64 before=s->consumed;
      delivered=smx_drain_late(g_smx_deadline,now,1);
      if(delivered){
        __atomic_fetch_add(&offer_frames,s->consumed-before,__ATOMIC_RELAXED);
        orbitals_audio_note_offer();
      }
    }
  }
  pthread_mutex_unlock(&g_smx_lk.l);
  return delivered;
}

"""
    tick_edits = {
        # Stream updates can hold the lock across the next mixer deadline.
        # Keep one clock sample for all catch-up rounds in the same poll.
        "u64 now=guest_ns();": "u64 now=0;",
        "    pm_lock(&g_smx_lk);": "    pm_lock(&g_smx_lk);\n    if(!round) now=guest_ns();",
        "if(s->data_ev) kevent_signal(s->data_ev);": "if(s->data_ev) smx_signal_data(s->data_ev);",
        "    if(now<g_smx_deadline){ pm_unlock(&g_smx_lk); return; }": r"""    if(now<g_smx_deadline){
      if(!round && g_smx_deadline-now<5000000ull && orbitals_audio_threaded())
        smx_drain_late(g_smx_deadline,now,0);
      pm_unlock(&g_smx_lk);
      return;
    }""",
        "    float mix[SWR_AUDIO_FRAMES*2];": "    float mix[SMX_PACKET_MAX*2];",
        "if(s->opened) active=1;": "if(s->opened) active++;",
        "if(!active){ g_smx_deadline=0;": "if(!active){ orbitals_audio_note_backlog(0); g_smx_deadline=0;",
        # Keep short scheduling stalls on the active playback clock. Each
        # poll still services at most eight ticks. Rebase after a long pause.
        "    if(!g_smx_deadline || now>g_smx_deadline+50000000ull) g_smx_deadline=now;": r"""    if(!round && orbitals_audio_threaded()) orbitals_audio_note_poll(now);
    if(!round && g_smx_deadline && now>g_smx_deadline){
      u64 delay=now-g_smx_deadline;
      if(delay>__atomic_load_n(&smx_max_late_ns,__ATOMIC_RELAXED))
        __atomic_store_n(&smx_max_late_ns,delay,__ATOMIC_RELAXED);
    }
    if(!g_smx_deadline || now>g_smx_deadline+50000000ull){
      int recover=0;
      if(g_smx_deadline && now<=g_smx_deadline+100000000ull && orbitals_audio_threaded())
        for(SmxStream* s=g_smx;s;s=s->next)
          if(s->opened && s->refill_until>=g_smx_deadline){ recover=1; break; }
      if(!recover) g_smx_deadline=now;
    }""",
        "    memset(mix,0,sizeof mix);":
            "    memset(mix,0,sizeof mix);\n    u32 pulled=0, backlog=0;\n    int threaded=orbitals_audio_threaded();",
        "      smx_pull(s,mix,SWR_AUDIO_FRAMES);": r"""      /* A stalled consumer leaves the samples on the guest ring. Limit the
         normal mixer backlog to 100 ms, with extra room for late writes. */
      enum SmxMode mode=threaded ? SMX_BUFFERED : active==1 ? SMX_SYNC : SMX_SHARED;
      SmxStream* owner=s->separate && threaded ? s : NULL;
      u32 room=threaded ? orbitals_audio_room(owner,SMX_QUEUE_TICKS*SWR_AUDIO_FRAMES)
                        : SMX_BURST_TICKS*SWR_AUDIO_FRAMES;
      if(room>SMX_PACKET_MAX) room=SMX_PACKET_MAX;
      u32 got;
      if(owner){
        /* One stream running short must not insert zeros into another's packet. */
        float packet[SMX_PACKET_MAX*2]={0};
        got=smx_refill(s,packet,SWR_AUDIO_FRAMES,g_smx_deadline,now,mode,room);
        smx_submit(s,packet,got,g_smx_deadline+5000000ull);
      }else{
        got=smx_refill(s,mix,SWR_AUDIO_FRAMES,g_smx_deadline,now,mode,room);
        if(threaded && s->rate==48000 && s->packet_frames!=s->sized_frames){
          orbitals_audio_size_buffer(s->packet_frames);
          s->sized_frames=s->packet_frames;
        }
        /* At two ticks per write or less, an already late producer cannot
           refill a 100 ms gap within the next 100 ms of normal service. */
        if(threaded && active==1 && s->rate==48000 && smx_write_size(s)>2*SWR_AUDIO_FRAMES)
          backlog=s->late_frames;
        if(got>pulled) pulled=got;
      }
      /* Near the end of the 100 ms refill window, a writer can wake
         just after an empty tick. Check for its packet before the next
         regular poll. Never add retries for idle streams without debt. */
      if(threaded && (got || (s->late_frames>=16*SWR_AUDIO_FRAMES && s->data_ev &&
                              orbitals_audio_buffered()))) smx_request_retry(s);
      /* Check once between polls after 30 ms of missed primary audio.
         Reserve the faster retry cadence for a returning writer or a
         ring near expiry. Idle and steady streams need no extra wake. */
      else if(threaded && !got && !smx_retry && !owner && s->data_ev &&
              s->late_frames>=6*SWR_AUDIO_FRAMES && orbitals_audio_buffered() &&
              smx_small_debt(s)) smx_retry=1;
      if(!got && s->consumed && room>=SWR_AUDIO_FRAMES){
        __atomic_fetch_add(&smx_empty_ticks,1,__ATOMIC_RELAXED);
        /* Separate a sustained primary shortage from isolated misses
           on other streams. A full output queue breaks the streak. */
        if(!s->separate && ++s->empty_run>__atomic_load_n(&smx_longest_empty,__ATOMIC_RELAXED))
          __atomic_store_n(&smx_longest_empty,s->empty_run,__ATOMIC_RELAXED);
      }else s->empty_run=0;""",
        "      /* the SDK writes when its data event says there is room */":
            """    }
    /* Signaling an event waits on the global kernel lock. Make every
       threaded stream available to the worker before the first wakeup. */
    orbitals_audio_note_backlog(backlog);
    if(threaded) smx_submit(NULL,mix,pulled,g_smx_deadline+5000000ull);
    for(SmxStream* s=g_smx;s;s=s->next){
      if(!s->opened) continue;""",
        "    swr_audio_submit_at(mix,SWR_AUDIO_FRAMES,end);":
            "    if(!threaded) smx_submit(NULL,mix,pulled,end);",
    }
    tick_start = svc_c.index("static void smx_tick(void)")
    tick_end = svc_c.index("static void smx_stream_destroy", tick_start)
    tick = svc_c[tick_start:tick_end]
    for old, new in tick_edits.items():
        if tick.count(old) != 1:
            raise ValueError(f"Expected one system mixer tick anchor: {old}")
        tick = tick.replace(old, new, 1)
    svc_c = svc_c[:tick_start] + refill + tick + svc_c[tick_end:]
    # Keep fractional source positions across audio packets.
    rate_field = "  u32 format, channels, rate, frames, cap, bps, stride;"
    assert svc_c.count(rate_field) == 1
    svc_c = svc_c.replace(
        rate_field, rate_field + "\n  u32 rate_phase, late_frames; u64 refill_until; int separate, dialogue_focus, late_notify;"
        "\n  u32 packet_frames, sized_frames, previous_write, retry_packet; u64 observed_end, empty_run, last_input_ns; int wait_writer;"
        "\n  u64 drained_ns; u32 staged, staged_pos; float pending[512*2];"
        "\n  u32 held; float history[3][2];", 1
    )
    # Assign a bus once. Removing an older stream must not strand queued
    # samples or make an existing stream jump to a different output clock.
    stream_link = "pm_lock(&g_smx_lk); s->next=g_smx; g_smx=s;"
    stream_free = "  free(s); o->data=NULL; }"
    if svc_c.count(stream_link) != 1 or svc_c.count(stream_free) != 1:
        raise ValueError("Expected system mixer stream creation and release")
    svc_c = svc_c.replace(stream_link, "pm_lock(&g_smx_lk); s->separate=g_smx!=NULL; s->next=g_smx; g_smx=s;")
    svc_c = svc_c.replace(stream_free, "  if(s->separate) orbitals_audio_detach(s);\n" + stream_free)

    rate_helper = r"""
static void smx_read_stereo(const SmxStream* s, u32 cursor,
                            float* left, float* right){
  const u8* f=GP(s->data)+(u64)cursor*s->stride;
  float ch[8]={0};
  u32 n=s->channels<8?s->channels:8;
  for(u32 j=0;j<n;j++)
    ch[j]=smx_sample(f+j*s->bps,s->format);
  if(s->dialogue_focus) orbitals_focus_surround(ch,n);
  *left=ch[0];
  *right=n>1?ch[1]:ch[0];
  if(n>2) orbitals_smx_add_surround(ch,n,left,right);
}

/* Resample non-48 kHz streams using an exact rational clock.
   The read pointer advances in source frames, not output frames. */
static u32 smx_pull_resampled(SmxStream* s,float* mix,u32 frames,
                              u32 cursor,u32 filled,u64 rp){
  u32 produced=0,consumed=0;
  u32 phase=s->rate_phase;
  u32 from_history=0;
  filled+=s->held;

  while(produced<frames && filled){
    u32 next=phase+s->rate;
    u32 advance=next/48000u;

    /* Do not read unavailable input or consume unwritten frames. */
    if(advance>filled || (phase && filled<2)) break;

    float l,rr;
    u32 pending=s->held-from_history;
    if(pending){
      l=s->history[from_history][0];
      rr=s->history[from_history][1];
    }else smx_read_stereo(s,cursor,&l,&rr);

    if(phase){
      float l2,r2;
      if(pending>1){
        l2=s->history[from_history+1][0];
        r2=s->history[from_history+1][1];
      }else{
        u32 adjacent=cursor+(pending==0);
        if(adjacent==s->cap) adjacent=0;
        smx_read_stereo(s,adjacent,&l2,&r2);
      }
      float fraction=(float)phase/48000.f;
      l+=(l2-l)*fraction;
      rr+=(r2-rr)*fraction;
    }

    l*=s->gain;
    rr*=s->gain;
    mix[produced*2]+=l;
    mix[produced*2+1]+=rr;

    float peak=fmaxf(fabsf(l),fabsf(rr));
    if(peak>s->peak) s->peak=peak;

    phase=next%48000u;
    filled-=advance;
    u32 cached=advance<pending ? advance : pending;
    from_history+=cached;
    advance-=cached;
    if(advance>=s->cap-cursor)
      cursor=advance-(s->cap-cursor);
    else
      cursor+=advance;

    consumed+=advance;
    produced++;
  }

  s->rate_phase=phase;
  if(from_history){
    s->held-=from_history;
    if(s->held) memmove(s->history,s->history+from_history,s->held*sizeof s->history[0]);
  }

  if(consumed){
    gw32(rp,cursor);
    s->consumed+=consumed;
  }

  if(produced<frames){
    s->underruns++;
    orbitals_hud_note_audio_underruns(s->underruns);
  }

  return produced;
}

"""
    pull_anchor = "static u32 smx_pull(SmxStream* s, float* mix, u32 frames){"
    assert svc_c.count(pull_anchor) == 1
    # Specialize packed streams once per pull. Preserve the general path for padded frames.
    start = svc_c.index("  for(u32 i=0;i<take;i++){", svc_c.index(smx_cursor_after))
    end = svc_c.index("  " + smx_commit_after, start)
    loop = svc_c[start:end].replace("s->bps", "bps").replace("s->format", "format")
    mix_frames = """
static inline __attribute__((always_inline)) u32 smx_mix_frames(SmxStream* s,float* mix,const u8* base,
                                 u32 cursor,u32 take,u32 n,u32 bps,u32 format){
""" + loop + """  return cursor;
}

/* Two packed F32 stereo frames at a time. Never load across a ring wrap.
   Use unaligned copies, zero non-finite inputs before gain, and keep the
   same separate multiply/add and the pre-accumulation peak as smx_mix_frames. */
static u32 smx_mix_stereo(SmxStream* s,float* mix,const u8* base,u32 cursor,u32 take){
  typedef float F4 __attribute__((vector_size(16)));
  typedef u32 U4 __attribute__((vector_size(16)));
  U4 maxima={0};
  F4 gain={s->gain,s->gain,s->gain,s->gain};
  while(take){
    u32 span=s->cap-cursor;
    if(span>take) span=take;
    const u8* src=base+(u64)cursor*8;
    u32 j=0;
    for(;j+1<span;j+=2){
      U4 raw; F4 val,acc;
      memcpy(&raw,src+(u64)j*8,16);
      raw&=(U4)((raw & 0x7fffffffu)<0x7f800000u);
      memcpy(&val,&raw,16);
      val*=gain;
      memcpy(&acc,mix+(u64)j*2,16);
      acc+=val;
      memcpy(mix+(u64)j*2,&acc,16);
      memcpy(&raw,&val,16);
      raw&=0x7fffffffu;
      /* Nonnegative IEEE floats sort by their unsigned bit patterns. */
      U4 mask=(U4)(raw>maxima);
      maxima=(mask&raw)|(~mask&maxima);
    }
    if(j<span) smx_mix_frames(s,mix+(u64)j*2,base,cursor+j,1,2,4,5);
    cursor+=span;
    if(cursor==s->cap) cursor=0;
    mix+=(u64)span*2;
    take-=span;
  }
  F4 peak; memcpy(&peak,&maxima,16);
  for(unsigned k=0;k<4;k++) if(peak[k]>s->peak) s->peak=peak[k];
  return cursor;
}

"""
    dispatch = """  if(s->format==5 && s->bps==4 && n==2 && s->stride==8 && isfinite(s->gain) && s->peak>=0)
    cursor=smx_mix_stereo(s,mix,base,cursor,take);
  else if(s->format==5 && s->bps==4 && n==2)
    cursor=smx_mix_frames(s,mix,base,cursor,take,2,4,5);
  else if(s->format==5 && s->bps==4 && n==6)
    cursor=smx_mix_frames(s,mix,base,cursor,take,6,4,5);
  else if(s->format==5 && s->bps==4 && n==8)
    cursor=smx_mix_frames(s,mix,base,cursor,take,8,4,5);
  else
    cursor=smx_mix_frames(s,mix,base,cursor,take,n,s->bps,s->format);
"""
    svc_c = svc_c[:start] + dispatch + svc_c[end:]
    svc_c = svc_c.replace(pull_anchor, rate_helper + mix_frames + pull_anchor, 1)

    filled_anchor = "  u32 filled= w>=r? w-r : w+s->cap-r;"
    assert svc_c.count(filled_anchor) == 1
    svc_c = svc_c.replace(
        filled_anchor,
        filled_anchor +
        "\n  if(s->rate && s->rate<=192000u && s->rate!=48000u)"
        "\n    return smx_pull_resampled(s,mix,frames,r,filled,rp);" + r"""
  /* A writer may prefill several packets before the first poll. Keep
     the startup maximum for sizing the reserve, but use two matching
     increments for retries, even if the initial fill lasted over 100 ms. */
  if(filled && ((!s->separate && s->consumed<4800) ||
                (orbitals_audio_threaded() && orbitals_audio_buffered()))){
    u64 end=s->consumed+filled;
    if(end>s->observed_end){
      u64 added=end-s->observed_end;
      if(added<s->cap){
        if(s->consumed<4800 && added>s->packet_frames) s->packet_frames=(u32)added;
        if(added==s->previous_write) s->retry_packet=(u32)added;
        s->previous_write=(u32)added;
      }
      s->observed_end=end;
    }
  }""",
        1,
    )

    reset_anchor = "s->opened=1; s->consumed=0; s->underruns=0;"
    assert svc_c.count(reset_anchor) == 1
    svc_c = svc_c.replace(
        reset_anchor, reset_anchor + " s->rate_phase=0; s->held=0; s->late_frames=0; s->refill_until=0;"
        "\n      s->packet_frames=s->sized_frames=s->previous_write=s->retry_packet=0;"
        "\n      s->observed_end=s->empty_run=s->last_input_ns=s->drained_ns=0; s->wait_writer=0; s->staged=s->staged_pos=0;"
        "\n      s->dialogue_focus=orbitals_audio_dialogue_enabled();", 1
    )

    rate_log = '      if(rate!=48000) LOG("ns2 audio: stream %u asks for %u Hz, the mixer plays 48000 Hz\\n",s->id,rate);'
    assert svc_c.count(rate_log) == 1
    svc_c = svc_c.replace(
        rate_log,
        '      if(rate && rate<=192000u && rate!=48000u) LOG("ns2 audio: stream %u resampling %u Hz to 48000 Hz\\n",s->id,rate);\n'
        '      else if(rate!=48000u) LOG("ns2 audio: stream %u unsupported rate %u Hz, using 48000 Hz fallback\\n",s->id,rate);',
        1,
    )

    # Use the same scheduling policy for both audio timers. Limit the shared
    # timer's PCM catch-up to 40 ms per port. The next poll continues from
    # the original deadline. Release queries and the slower frontend fallback
    # need the full budget even when the game renders below 25 FPS.
    timer_edits = {
        "static void audio_clock(void* arg){ (void)arg;":
            "static void audio_clock(void* arg){ (void)arg; plat_thread_high_priority();",
        "static int aout_advance(AudOut* a, u64 now){":
            "static int aout_advance_limit(AudOut* a, u64 now, unsigned limit){",
        "tick<200 && a->nq": "tick<limit && a->nq",
        "static void aout_tick(void){":
            "static int aout_advance(AudOut* a, u64 now){ return aout_advance_limit(a,now,200); }\n"
            "static void aout_poll(unsigned limit);\n"
            "static void aout_tick(void){ aout_poll(8); }\n"
            "static void aout_poll(unsigned limit){",
        "  pm_lock(&g_aout_lk);\n  for(AudOut* a=g_aouts;a;a=a->next){":
            """  /* A guest release query can process up to a second of PCM under
     this lock. Never delay the next mixer tick behind it. A busy port
     keeps its deadline and the next poll can continue from that sample. */
  if(limit==8){
#if defined(_WIN32)
    if(!TryAcquireSRWLockExclusive(&g_aout_lk.l)) return;
#else
    if(pthread_mutex_trylock(&g_aout_lk.l)) return;
#endif
  }else pm_lock(&g_aout_lk);
  for(AudOut* a=g_aouts;a;a=a->next){""",
        "if(aout_advance(a,now)) kevent_signal(a->ev);":
            "if(aout_advance_limit(a,now,limit)) kevent_signal(a->ev);",
    }
    for old, new in timer_edits.items():
        if svc_c.count(old) != 1:
            raise ValueError(f"Expected one audio timer anchor: {old}")
        svc_c = svc_c.replace(old, new, 1)

    # Keep upstream smx_tick() signaling s->data_ev every 5 ms tick (do NOT apply closed/unmerged PR #44
    # notify_mode==2 / 1536-frame gate, which starved Wwise down to 512 frames = 10.6 ms in heavy 3D gameplay).
    aout_anchor = "static void aout_clock(void* arg){ (void)arg; for(;;){ aout_tick(); smx_tick(); plat_sleep_ns(2500000); } }"
    assert aout_anchor in svc_c, "svc_core.c aout_clock anchor missing"
    svc_c = svc_c.replace(
        aout_anchor,
        r"""static void aout_clock(void* arg){
  (void)arg;
  plat_thread_high_priority();
  const u64 interval=2500000ull;
  u64 next=plat_ns(),fast_until=0;
  for(;;){
    /* An oversleep has already skipped whole polls. Keep its phase
       separate from the time spent doing work in the current slot. */
    u64 start=plat_ns();
    if(start>=next+interval) next+=(start-next)/interval*interval;
    smx_retry=0;
    smx_tick();
    renderer_fallback_tick();
    aout_tick();
    /* Include mixing and wake-up jitter in the poll period. Skip missed
       slots after a long stall instead of spinning on a backlog of polls. */
    next+=interval;
    u64 now=plat_ns();
    if(now>=next){
      /* Direct output used the retry slots. Drain a waiting packet
         before yielding. After three lost polls on a small ring, allow
         one more handoff only if the first one delivered audio. */
      if(smx_retry>=3){
        u64 done=now;
        int got=smx_retry_small();
        now=plat_ns();
        if(got && smx_retry==7 && done-start>=3*interval && now-done<250000ull){
          plat_sleep_ns((i64)(250000ull-(now-done)));
          now=plat_ns();
          if(now-done<interval){
            smx_retry_small();
            now=plat_ns();
          }
        }
      }
      /* A busy poll can use its entire slot. Yield without spending a
         second slot asleep while the writer waits for another event. */
      u64 remaining=interval-(now-next)%interval;
      next=now+(remaining<250000ull ? remaining : 250000ull);
    }else if(smx_retry){
      /* Reserve sub-millisecond polls for a writer that has recently
         supplied consecutive packets. Back off when it stops responding. */
      int slots=smx_retry, stride=1, consecutive=0;
      if(slots==7 && now>=fast_until) slots=3;
      u64 step=interval/(slots+1);
      for(int slot=slots;slot>0;--slot){
        if(slot%stride) continue;
        u64 at=next-slot*step;
        if(now>=at) continue;
        plat_sleep_ns((i64)(at-now));
        now=plat_ns();
        if(now>=next) break;
        int got=smx_retry_small();
        if(!got && slots==7 && stride<4) stride*=2;
        if(got && stride==1){
          if(++consecutive==2) fast_until=now+125000000ull;
        }else consecutive=0;
        now=plat_ns();
      }
    }
    if(now<next) plat_sleep_ns((i64)(next-now));
  }
}""",
        1,
    )
    # The frontend always services direct ports. If the clock failed to start
    # it also owns the system mixer, which otherwise has no polling path.
    pump = "void swr_audout_tick(void){ aout_tick(); }"
    clock_start = "if(plat_thread(aout_clock,NULL,256*1024))"
    renderer_start = "if(plat_thread(audio_clock,NULL,1u<<20))"
    if any(svc_c.count(anchor) != 1 for anchor in (pump, clock_start, renderer_start)):
        raise ValueError("Expected one frontend pump and one audio clock startup")
    svc_c = svc_c.replace(
        pump,
        """static int aout_frontend_clock, renderer_fallback;
/* Use exactly one remaining clock to wake a waiting renderer. The
   renderer processes elapsed quanta itself after a delayed wakeup. */
static void renderer_fallback_tick(void){
  if(!renderer_fallback) return;
  extern u64 guest_ns(void);
  static u64 next;
  u64 now=guest_ns();
  if(!next || now>=next){
    if(!next || now-next>=5000000ull) next=now;
    next+=5000000ull;
    kevent_signal(g_aud_ev);
  }else if(__atomic_load_n(&g_aud_catchup,__ATOMIC_ACQUIRE)) kevent_signal(g_aud_ev);
}
void swr_audout_tick(void){
  if(aout_frontend_clock){ smx_tick(); renderer_fallback_tick(); aout_poll(200); }
  else aout_tick();
}""",
    ).replace(
        renderer_start,
        "renderer_fallback=plat_thread(audio_clock,NULL,1u<<20)!=0;\n  if(renderer_fallback)",
    ).replace(
        clock_start,
        "aout_frontend_clock=plat_thread(aout_clock,NULL,256*1024)!=0;\n  if(aout_frontend_clock)",
    )
    # Upstream PR #46 (2fff13e5): ContinuousAdjustmentTimePoint (17.0+) entries are 0x38 bytes with clock_source_id at +0x28
    # (fixes save timestamps showing 01/01/1970 on PS5/PC).
    time_anchor = "for(int k=0;k<2;k++){ u8* e=p+0xD8+k*0x48; memset(e,0,0x48); memcpy(e+0x18+8,g_clock_id,16); memcpy(e+0x30+8,g_clock_id,16); }"
    assert time_anchor in svc_c, "svc_core.c ContinuousAdjustmentTimePoint anchor missing"
    svc_c = svc_c.replace(
        time_anchor,
        "for(int k=0;k<2;k++){ u8* e=p+0xD8+k*0x38; memset(e,0,0x38); memcpy(e+0x28,g_clock_id,16); }",
        1,
    )
    # Use the decoder ABI supplied by the existing PS5 SDK.
    opus_headers = '#include "opus.h"\n#include "opus_multistream.h"'
    assert svc_c.count(opus_headers) == 1
    svc_c = svc_c.replace(
        opus_headers, '#include "orbitals_opus_abi.h"', 1)
    # Validate guest buffers before passing them to the native Opus decoder.
    start = svc_c.index("static int hwopus_dec(")
    end = svc_c.index("static int hwacod_client_disp(", start)

    svc_c = svc_c[:start] + r"""
static int hwopus_guest_range(u64 a, u64 n, u32 perm){
  if(!a || a<AS_BASE || a>=AS_SIZE || !n || n>AS_SIZE-a)
    return 0;

  while(n){
    MemBlock b;
    mem_query(a,&b);

    if((b.perm&perm)!=perm || a<b.addr || a-b.addr>=b.size)
      return 0;

    u64 step=b.size-(a-b.addr);
    if(step>n) step=n;
    a+=step;
    n-=step;
  }

  return 1;
}

static int hwopus_valid_rate(u32 rate){
  return rate==8000 || rate==12000 || rate==16000 ||
         rate==24000 || rate==48000;
}

static int hwopus_dec(SvcObj* o, IpcCtx* c){
  HwOpus* h=(HwOpus*)o->data;

  switch(c->cmd){
    case 0: case 2: case 4: case 5:
    case 6: case 7: case 8: case 9:
      break;
    default:
      return 0;
  }

  if(!h || !h->dec || !h->ch)
    return OPUS_ERR;

  int perf=c->cmd>=4;
  int reset=c->cmd>=6 && (in32(c,0)&1);

  u64 ia=0,is=0,oa=0,os=0;
  buf_in(c,0,&ia,&is);
  buf_out(c,0,&oa,&os);

  if(!ia && !is){
    out32(c,0);
    out32(c,0);
    if(perf) out64(c,0);
    return 0;
  }

  if(is<8 || !hwopus_guest_range(ia,8,PERM_R))
    return OPUS_ERR;

  const u8* in=GP(ia);
  u32 size=be32(in);

  if(size>INT32_MAX || (u64)size+8>is ||
     !hwopus_guest_range(ia,(u64)size+8,PERM_R))
    return OPUS_ERR;

  u64 cap=os/(2u*h->ch);
  u64 maximum=(u64)h->rate*120/1000;
  if(cap>maximum) cap=maximum;

  u64 bytes=cap*h->ch*2;

  if(!cap || (oa&1) ||
     !hwopus_guest_range(oa,bytes,PERM_W))
    return OPUS_ERR;

  /* Do not let decoded PCM overwrite the compressed input packet. */
  if(ia<oa+bytes && oa<ia+(u64)size+8)
    return OPUS_ERR;

  if(reset){
    int err=h->ms
      ? opus_multistream_decoder_ctl(
          (OpusMSDecoder*)h->dec,OPUS_RESET_STATE)
      : opus_decoder_ctl(
          (OpusDecoder*)h->dec,OPUS_RESET_STATE);

    if(err!=0) return OPUS_ERR;
  }

  int smp=h->ms
    ? opus_multistream_decode(
        (OpusMSDecoder*)h->dec,in+8,(opus_int32)size,
        (opus_int16*)GP(oa),(int)cap,0)
    : opus_decode(
        (OpusDecoder*)h->dec,in+8,(opus_int32)size,
        (opus_int16*)GP(oa),(int)cap,0);

  if(smp<0 || (u64)smp>cap)
    return OPUS_ERR;

  out32(c,size+8);
  out32(c,(u32)smp);
  if(perf) out64(c,0);

  return 0;
}

static SvcObj* hwopus_open(
    u32 rate,u32 ch,const u8* ms,int ex,u64 ms_size)
{
  u32 streams=0,coupled=0;
  const u8* mapping=NULL;

  if(ms){
    u32 offset=ex?24:16;

    if(ms_size<offset)
      return NULL;

    memcpy(&rate,ms,4);
    memcpy(&ch,ms+4,4);
    memcpy(&streams,ms+8,4);
    memcpy(&coupled,ms+12,4);

    if(!ch || ch>255 || !streams || streams>255 ||
       coupled>streams || streams+coupled>255 ||
       ms_size<(u64)offset+ch)
      return NULL;

    mapping=ms+offset;

    for(u32 i=0;i<ch;i++)
      if(mapping[i]!=255 && mapping[i]>=streams+coupled)
        return NULL;
  } else {
    if(!rate) rate=48000;
    if(!ch) ch=2;
    if(ch>2) return NULL;
  }

  if(!hwopus_valid_rate(rate))
    return NULL;

  int err=0;

  void* decoder=ms
    ? (void*)opus_multistream_decoder_create(
        rate,ch,streams,coupled,mapping,&err)
    : (void*)opus_decoder_create(rate,ch,&err);

  if(!decoder || err){
    if(decoder){
      if(ms) opus_multistream_decoder_destroy(decoder);
      else opus_decoder_destroy(decoder);
    }
    return NULL;
  }

  SvcObj* o=svcobj_new(
      "IHardwareOpusDecoder",hwopus_dec,sizeof(HwOpus));

  o->destroy=hwopus_destroy;

  HwOpus* h=(HwOpus*)o->data;
  h->rate=rate;
  h->ch=ch;
  h->ms=ms!=NULL;
  h->dec=decoder;

  return o;
}

""" + svc_c[end:]

    old = """    case 0: case 4: out_obj(c,hwopus_open(in32(c,0),in32(c,4),NULL,0)); return 0;
    case 2: case 6: buf_in(c,0,&a,&s); out_obj(c,hwopus_open(0,0,(a && s>=16)? GP(a) : NULL,c->cmd==6)); return 0;"""

    new = """    case 0: case 4: {
      if(c->raw_size<8) return OPUS_ERR;
      SvcObj* decoder=hwopus_open(in32(c,0),in32(c,4),NULL,0,0);
      if(!decoder) return OPUS_ERR;
      out_obj(c,decoder);
      return 0;
    }
    case 2: case 6: {
      buf_in(c,0,&a,&s);
      if(s>280 || !hwopus_guest_range(a,s,PERM_R))
        return OPUS_ERR;
      SvcObj* decoder=hwopus_open(0,0,GP(a),c->cmd==6,s);
      if(!decoder) return OPUS_ERR;
      out_obj(c,decoder);
      return 0;
    }"""

    assert svc_c.count(old) == 1
    svc_c = svc_c.replace(old,new,1)
    # Replace the empty Switch 2 hardware codec manager with real decoding.
    start=svc_c.index("static int hwacod_client_disp(")
    end=svc_c.index("static int hwopus_disp(",start)

    svc_c=svc_c[:start]+r"""
#include "orbitals_hwcodec_service.h"

static int hwacod_client_disp(SvcObj* o,IpcCtx* c){
  return hwcs_client_call(o,c);
}

"""+svc_c[end:]
    port_submit = "swr_audio_submit_at(pcm,SWR_AUDIO_FRAMES,a->deadline);"
    port_close = "  o->data=NULL; free(a); }"
    if svc_c.count(port_submit) != 1 or svc_c.count(port_close) != 1:
        raise ValueError("Expected direct output submission and close")
    # The same clock pumps the other ports and system mixer. Never sleep
    # waiting for this port's queue while holding the shared port lock.
    port_tick = "    float pcm[SWR_AUDIO_FRAMES*2]={0}; unsigned used=0;"
    if svc_c.count(port_tick) != 1:
        raise ValueError("Expected one direct output tick")
    svc_c = svc_c.replace(
        port_tick,
        "    if(orbitals_audio_threaded() && orbitals_audio_room(a,0)<SWR_AUDIO_FRAMES) break;\n"
        + port_tick,
    )
    # A full playback queue can coexist with a full batch of uncollected
    # tags. Reserve a release slot at append time so every flush is atomic,
    # including a second flush before the client has collected the first.
    port_release = {
        "#define AOUT_MAX 32": "#define AOUT_MAX 32\n#define AOUT_RELEASE_MAX (2*AOUT_MAX)",
        "u64 rel[AOUT_MAX];": "u64 rel[AOUT_RELEASE_MAX];",
        "if(a->nq==AOUT_MAX)": "if(a->nq>=AOUT_MAX || a->nrel+a->nq>=AOUT_RELEASE_MAX)",
        "while(used<SWR_AUDIO_FRAMES && a->nq && a->nrel<AOUT_MAX)":
            "while(used<SWR_AUDIO_FRAMES && a->nq && a->nrel<AOUT_RELEASE_MAX)",
        "while(a->nq && a->nrel<AOUT_MAX) aout_pop(a);":
            "while(a->nq) aout_pop(a);\n      orbitals_audio_flush_source(a);",
    }
    for old, new in port_release.items():
        if svc_c.count(old) != 1:
            raise ValueError(f"Expected one direct output release anchor: {old}")
        svc_c = svc_c.replace(old, new, 1)
    # A client can append the next buffer as soon as the previous one is
    # released. Charge only submitted frames, including the tail of a tick.
    # Preserve the fractional nanosecond and deadline across short refills.
    direct_clock = {
        "  u64 deadline, cursor;": "  u32 clock_fraction;\n  u64 deadline, cursor;",
        "    a->deadline+=5000000ull;\n    if(!a->nq) a->deadline=0;": r"""    u64 elapsed=(u64)used*1000000000ull+a->clock_fraction;
    a->deadline+=elapsed/48000;
    a->clock_fraction=(u32)(elapsed%48000);""",
        "if(a->started && !a->deadline){ extern u64 guest_ns(void); a->deadline=guest_ns()+5000000ull; }":
            r"""if(a->started && a->nq==1){
        extern u64 guest_ns(void);
        u64 now=guest_ns();
        if(!a->deadline || now>a->deadline+50000000ull){
          if(a->deadline) orbitals_audio_restart_source(a);
          a->clock_fraction=0;
          a->deadline=now+5000000ull;
        }
      }""",
        "a->started=0; a->deadline=0;": "a->started=0; a->deadline=0; a->clock_fraction=0;",
        "a->deadline=0; if(any)": "a->deadline=0; a->clock_fraction=0; if(any)",
    }
    for old, new in direct_clock.items():
        if svc_c.count(old) != 1:
            raise ValueError(f"Expected one direct output clock anchor: {old}")
        svc_c = svc_c.replace(old, new, 1)
    # The port may run out of real PCM partway through a device tick.
    svc_c = svc_c.replace(port_submit, "orbitals_audio_submit_source(a,pcm,used,a->deadline);")
    # A guest may close and re-register its release handle while the port
    # is still playing. Keep the event alive until the timer loses the port.
    port_event = 'a->ev=kevent_new("audout buffers",0);'
    if svc_c.count(port_event) != 1:
        raise ValueError("Expected one direct output event")
    svc_c = svc_c.replace(port_event, port_event + " kobj_ref(&a->ev->o);")
    svc_c = svc_c.replace(port_close, "  orbitals_audio_detach(a); kobj_unref(&a->ev->o); o->data=NULL; free(a); }")
    # The same timer services direct output and the system stream. A log
    # under either lock can prevent the next guest write on both paths.
    service_trace = {
        "static SmxStream* g_smx;": "static int smx_trace;\nstatic SmxStream* g_smx;",
        "static AudOut* g_aouts;": "static int aout_trace;\nstatic AudOut* g_aouts;",
        "  swr_audio_init();":
            '  smx_trace=aout_trace=ns2a_verbose=orbitals_audio_trace_enabled();\n  swr_audio_init();',
        "if(!s->stat_time || now-s->stat_time>=5000000000ull)":
            "if(smx_trace && (!s->stat_time || now-s->stat_time>=5000000000ull))",
        "if(!a->status_time || now-a->status_time>=5000000000ull)":
            "if(aout_trace && (!a->status_time || now-a->status_time>=5000000000ull))",
        "static void ns2a_trace(": "static int ns2a_verbose;\nstatic void ns2a_trace(",
        'static int verbose=-1; static u32 count;\n  if(verbose<0) verbose=getenv("SWR_AUDIO_IPC_TRACE")!=NULL;':
            "static u32 count;",
        'LOG("ns2 audio: stream %u open,': 'if(smx_trace) LOG("ns2 audio: stream %u open,',
        'if(rate && rate<=192000u && rate!=48000u) LOG(':
            'if(rate && rate<=192000u && rate!=48000u){ if(smx_trace) LOG(',
        'resampling %u Hz to 48000 Hz\\n",s->id,rate);':
            'resampling %u Hz to 48000 Hz\\n",s->id,rate); }',
        'LOG("ns2 audio: CreateStream': 'if(smx_trace) LOG("ns2 audio: CreateStream',
        "if(__atomic_fetch_add(&count,1,__ATOMIC_RELAXED)>=(verbose? 4000u : 160u))":
            "if(!ns2a_verbose || __atomic_fetch_add(&count,1,__ATOMIC_RELAXED)>=4000u)",
        'LOG("audout: command': 'if(aout_trace) LOG("audout: command',
        'LOG("audout: START': 'if(aout_trace) LOG("audout: START',
        'LOG("audout: STOP': 'if(aout_trace) LOG("audout: STOP',
        'LOG("audout: playing': 'if(aout_trace) LOG("audout: playing',
    }
    for old, new in service_trace.items():
        if svc_c.count(old) != 1:
            raise ValueError(f"Expected one audio service trace anchor: {old}")
        svc_c = svc_c.replace(old, new)
    ro_unmap = "mem_unmap(a,g_ro[i].size); g_ro[i].base=0;"
    if svc_c.count(ro_unmap) != 1:
        raise ValueError("Expected one module unmap")
    svc_c = svc_c.replace(
        ro_unmap, "if(mem_unmap(a,g_ro[i].size)){ pm_unlock(&g_ro_lk); return RC(22,4); } g_ro[i].base=0;"
    )
    write_if_changed(staged_dir / "svc_core.c", svc_c)

    ns2_c = (rt / "svc_ns2.c").read_text(encoding="utf-8")
    sparse_type = "typedef struct { u64 gva, size, cpu; } Sparse;"
    sparse_unmap = "nv_gpu_unmap_raw(b,g_sparse[i].size); mem_unmap(g_sparse[i].cpu,g_sparse[i].size);"
    if ns2_c.count(sparse_type) != 1 or ns2_c.count(sparse_unmap) != 1:
        raise ValueError("Expected one sparse GPU region unmap")
    ns2_c = ns2_c.replace(sparse_type, sparse_type + """
static void sparse_detach(void* ctx){
  Sparse* region=ctx;
  nv_gpu_unmap_raw(region->gva,region->size);
}
""").replace(sparse_unmap, """if(mem_unmap_with(g_sparse[i].cpu,g_sparse[i].size,sparse_detach,&g_sparse[i])){
        ev_sig(W(c,11)); return K_OUTOFRES;
      }""")
    write_if_changed(staged_dir / "svc_ns2.c", ns2_c)

    # 8d) mem.c: lock-free seqlock mem_query() with fixed blk[16384] table (builds on 1b staged mem.c).
    # PS5 host-RIP profiling (v65_rip_prof) showed 64.9% of all 4 hottest UE5 threads
    # (68.8% of critical path tid=82) contended on libkernel mutex lock + 5.3% in mem_query.
    mem_c = (staged_dir / "mem.c").read_text(encoding="utf-8")
    blk_anchor = "static MemBlock* blk; static int nblk, capblk;\nstatic PMutex g_memlock;"
    assert blk_anchor in mem_c, "mem.c blk/g_memlock anchor missing"
    mem_c = mem_c.replace(
        blk_anchor,
        "enum { MEM_MAX_BLK = 16384 };\n"
        "static MemBlock blk[MEM_MAX_BLK]; static int nblk;\n"
        "static PMutex g_memlock;\n"
        "static volatile u32 g_mem_seq = 0;\n"
        "#define MEM_SEQ_BEGIN() do { __atomic_fetch_add(&g_mem_seq, 1u, __ATOMIC_RELEASE); __atomic_thread_fence(__ATOMIC_SEQ_CST); } while (0)\n"
        "#define MEM_SEQ_END()   do { __atomic_fetch_add(&g_mem_seq, 1u, __ATOMIC_RELEASE); } while (0)",
        1,
    )
    ins_anchor = (
        "static void ins_at(int i, MemBlock b){\n"
        "  if(nblk==capblk){ capblk=capblk? capblk*2 : 256; blk=realloc(blk,sizeof(MemBlock)*capblk); }\n"
        "  memmove(blk+i+1,blk+i,sizeof(MemBlock)*(nblk-i)); blk[i]=b; nblk++; }"
    )
    assert ins_anchor in mem_c, "mem.c ins_at anchor missing"
    mem_c = mem_c.replace(
        ins_anchor,
        "static void ins_at(int i, MemBlock b){\n"
        "  if(nblk>=MEM_MAX_BLK) fatal(\"mem: exceeded %d blocks\", MEM_MAX_BLK);\n"
        "  memmove(blk+i+1,blk+i,sizeof(MemBlock)*(nblk-i)); blk[i]=b; __atomic_store_n(&nblk, nblk+1, __ATOMIC_RELEASE); }",
        1,
    )
    del_anchor = "static void del_at(int i){ memmove(blk+i,blk+i+1,sizeof(MemBlock)*(nblk-i-1)); nblk--; }"
    # Readers, including the audio timer, spin while the sequence is odd.
    # Compact once instead of moving the entire tail for every removed block.
    merge_anchor = """static void merge(void){
  for(int i=0;i+1<nblk;){ MemBlock* a=&blk[i], *b=&blk[i+1];
    if(a->addr+a->size==b->addr && a->state==b->state && a->perm==b->perm && a->attr==b->attr && a->ipc==b->ipc && a->dev==b->dev){ a->size+=b->size; del_at(i+1); }
    else i++; } }"""
    if mem_c.count(del_anchor) != 1 or mem_c.count(merge_anchor) != 1:
        raise ValueError("Expected one block deletion and merge implementation")
    mem_c = mem_c.replace(del_anchor, "").replace(merge_anchor, """static int mergeable(const MemBlock* a,const MemBlock* b){
  return a->addr+a->size==b->addr && a->state==b->state && a->perm==b->perm &&
         a->attr==b->attr && a->ipc==b->ipc && a->dev==b->dev;
}

static void merge(void){
  if(nblk<2) return;
  int out=1;
  for(int i=1;i<nblk;i++){
    MemBlock* a=&blk[out-1];
    const MemBlock* b=&blk[i];
    if(mergeable(a,b)){
      a->size+=b->size;
    } else {
      if(out!=i) blk[out]=*b;
      out++;
    }
  }
  if(out!=nblk) __atomic_store_n(&nblk,out,__ATOMIC_RELEASE);
}

/* Under g_memlock, avoid splitting and remerging unchanged ranges. A full
   table has no room for even a temporary split. Update a whole block in
   place only if neither neighbor can coalesce with its new metadata. */
static int try_update_blocks(u64 a,u64 size,u32 state,u32 perm,u32 mask,u32 attr){
  if(!size || a+size<a) return 1;
  int first=0,last=nblk;
  while(first<last){
    int mid=first+(last-first)/2;
    if(blk[mid].addr+blk[mid].size<=a) first=mid+1;
    else last=mid;
  }
  for(int i=first;i<nblk && blk[i].addr<a+size;i++){
    const MemBlock* b=&blk[i];
    MemBlock next=*b;
    if(state!=0xFFFFFFFFu) next.state=state;
    if(perm!=0xFFFFFFFFu) next.perm=perm;
    next.attr=(b->attr&~mask)|(attr&mask);
    if(next.state==b->state && next.perm==b->perm && next.attr==b->attr) continue;
    if(b->addr!=a || b->size!=size ||
       (i && mergeable(&blk[i-1],&next)) ||
       (i+1<nblk && mergeable(&next,&blk[i+1]))) return 0;
    MEM_SEQ_BEGIN();
    blk[i].state=next.state;
    blk[i].perm=next.perm;
    blk[i].attr=next.attr;
    MEM_SEQ_END();
    return 1;
  }
  return 1;
}""")
    # Bracket all mutators of blk[]/nblk with MEM_SEQ_BEGIN() / MEM_SEQ_END() under g_memlock
    map_anchor = "  int i=0; while(i<nblk && blk[i].addr<a) i++;\n  MemBlock b={a,s,state,perm,0,0,0}; ins_at(i,b); merge();\n  pm_unlock(&g_memlock); return 0; }"
    assert map_anchor in mem_c, "mem.c mem_map anchor missing"
    mem_c = mem_c.replace(
        map_anchor,
        "  MEM_SEQ_BEGIN();\n"
        "  int i=0; while(i<nblk && blk[i].addr<a) i++;\n"
        "  MemBlock b={a,s,state,perm,0,0,0}; ins_at(i,b); merge();\n"
        "  MEM_SEQ_END();\n"
        "  pm_unlock(&g_memlock); return 0; }",
        1,
    )
    unmap_anchor = (
        "int mem_unmap(u64 a, u64 s){\n"
        "  a&=~0xFFFull; s=(s+0xFFF)&~0xFFFull;\n"
        "  pm_lock(&g_memlock);\n"
        "  split_at(a); split_at(a+s);\n"
        "  for(int i=0;i<nblk;){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s) del_at(i); else i++; }\n"
        "  plat_vm_decommit(GP(a),s);"
    )
    if mem_c.count(unmap_anchor) != 1:
        raise ValueError("Expected one memory unmap implementation")
    mem_c = mem_c.replace(unmap_anchor, """int mem_unmap(u64 a, u64 s){
  return mem_unmap_with(a,s,NULL,NULL);
}

/* before runs with the memory writer lock held after every failure check.
   It may copy a mapping or detach GPU pages, but cannot change the block table. */
int mem_unmap_with(u64 a,u64 s,void (*before)(void*),void* ctx){
  if(!s) return 0;
  a&=~0xFFFull;
  if(!guest_range_valid(a,s)) return -1;
  s=(s+0xFFF)&~0xFFFull;
  u64 end=a+s;
  pm_lock(&g_memlock);
  int first=0;
  while(first<nblk && blk[first].addr+blk[first].size<=a) first++;
  int trim=first<nblk && blk[first].addr<a;
  int split=trim && blk[first].addr+blk[first].size>end;
  if(split && nblk==MEM_MAX_BLK){ pm_unlock(&g_memlock); return -1; }
  if(before) before(ctx);
  MEM_SEQ_BEGIN();
  if(trim){
    if(split) split_at(end);
    blk[first].size=a-blk[first].addr;
    first++;
  }
  int last=first;
  while(last<nblk && blk[last].addr+blk[last].size<=end) last++;
  if(last<nblk && blk[last].addr<end){
    blk[last].size-=end-blk[last].addr;
    blk[last].addr=end;
  }
  if(last>first){
    memmove(blk+first,blk+last,sizeof *blk*(nblk-last));
    __atomic_store_n(&nblk,nblk-(last-first),__ATOMIC_RELEASE);
  }
  MEM_SEQ_END();
  plat_vm_decommit(GP(a),s);""")
    st_anchor = (
        "  pm_lock(&g_memlock); split_at(a); split_at(a+s);\n"
        "  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s){ if(state!=0xFFFFFFFFu) b->state=state; if(perm!=0xFFFFFFFFu) b->perm=perm; } }\n"
        "  merge(); pm_unlock(&g_memlock); return 0; }"
    )
    assert st_anchor in mem_c, "mem.c mem_set_state anchor missing"
    mem_c = mem_c.replace(
        st_anchor,
        "  pm_lock(&g_memlock);\n"
        "  if(try_update_blocks(a,s,state,perm,0,0)){ pm_unlock(&g_memlock); return 0; }\n"
        "  MEM_SEQ_BEGIN(); split_at(a); split_at(a+s);\n"
        "  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s){ if(state!=0xFFFFFFFFu) b->state=state; if(perm!=0xFFFFFFFFu) b->perm=perm; } }\n"
        "  merge(); MEM_SEQ_END(); pm_unlock(&g_memlock); return 0; }",
        1,
    )
    at_anchor = (
        "  pm_lock(&g_memlock); split_at(a); split_at(a+s);\n"
        "  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s) b->attr=(b->attr&~mask)|(attr&mask); }\n"
        "  merge(); pm_unlock(&g_memlock); return 0; }"
    )
    assert at_anchor in mem_c, "mem.c mem_set_attr anchor missing"
    mem_c = mem_c.replace(
        at_anchor,
        "  pm_lock(&g_memlock);\n"
        "  if(try_update_blocks(a,s,0xFFFFFFFFu,0xFFFFFFFFu,mask,attr)){ pm_unlock(&g_memlock); return 0; }\n"
        "  MEM_SEQ_BEGIN(); split_at(a); split_at(a+s);\n"
        "  for(int i=0;i<nblk;i++){ MemBlock* b=&blk[i]; if(b->addr>=a && b->addr+b->size<=a+s) b->attr=(b->attr&~mask)|(attr&mask); }\n"
        "  merge(); MEM_SEQ_END(); pm_unlock(&g_memlock); return 0; }",
        1,
    )
    shrink = "    mem_unmap(HEAP_BASE+size,g_heap_size-size);"
    if mem_c.count(shrink) != 1:
        raise ValueError("Expected one heap unmap")
    mem_c = mem_c.replace(shrink, "    if(mem_unmap(HEAP_BASE+size,g_heap_size-size)) return 0;")
    heap_anchor = (
        "    if(ok){\n"
        "      int found=0;\n"
        "      for(int i=0;i<nblk;i++) if(blk[i].addr+blk[i].size==HEAP_BASE+g_heap_size && blk[i].state==MS_NORMAL && g_heap_size){ blk[i].size+=add; found=1; break; }\n"
        "      if(!found){ int i=0; while(i<nblk && blk[i].addr<HEAP_BASE+g_heap_size) i++; MemBlock b={HEAP_BASE+g_heap_size,add,MS_NORMAL,PERM_RW,0,0,0}; ins_at(i,b); }\n"
        "      merge();\n"
        "    }"
    )
    assert heap_anchor in mem_c, "mem.c mem_heap_set anchor missing"
    mem_c = mem_c.replace(
        heap_anchor,
        "    if(ok){\n"
        "      MEM_SEQ_BEGIN();\n"
        "      int found=0;\n"
        "      for(int i=0;i<nblk;i++) if(blk[i].addr+blk[i].size==HEAP_BASE+g_heap_size && blk[i].state==MS_NORMAL && g_heap_size){ blk[i].size+=add; found=1; break; }\n"
        "      if(!found){ int i=0; while(i<nblk && blk[i].addr<HEAP_BASE+g_heap_size) i++; MemBlock b={HEAP_BASE+g_heap_size,add,MS_NORMAL,PERM_RW,0,0,0}; ins_at(i,b); }\n"
        "      merge();\n"
        "      MEM_SEQ_END();\n"
        "    }",
        1,
    )
    query_anchor = (
        "void mem_query(u64 a, MemBlock* o){\n"
        "  pm_lock(&g_memlock);\n"
        "  if(a>=AS_SIZE){ o->addr=AS_SIZE; o->size=0-AS_SIZE; o->state=MS_INACCESSIBLE; o->perm=0; o->attr=o->ipc=o->dev=0; pm_unlock(&g_memlock); return; }\n"
        "  /* blocks are sorted and don't overlap. find the last start <= a, its next block gives the same free gap as a\n"
        "     full scan. the lock stays, map/unmap and permission changes can split or reallocate this array */\n"
        "  int first=0,last=nblk;\n"
        "  while(first<last){ int mid=first+(last-first)/2; if(blk[mid].addr<=a) first=mid+1; else last=mid; }\n"
        "  u64 lo=0, hi=first<nblk?blk[first].addr:AS_SIZE;\n"
        "  if(first){ MemBlock* b=&blk[first-1]; lo=b->addr+b->size;\n"
        "    if(a<lo){ *o=*b; pm_unlock(&g_memlock); return; }}\n"
        "  if(a<AS_BASE){ hi= hi<AS_BASE? hi : AS_BASE; o->addr=0; o->size=hi; o->state=MS_INACCESSIBLE; o->perm=0; o->attr=o->ipc=o->dev=0; pm_unlock(&g_memlock); return; }\n"
        "  if(lo<AS_BASE) lo=AS_BASE;\n"
        "  o->addr=lo; o->size=hi-lo; o->state=MS_FREE; o->perm=0; o->attr=o->ipc=o->dev=0;\n"
        "  pm_unlock(&g_memlock); }"
    )
    assert query_anchor in mem_c, "mem.c mem_query anchor missing"
    mem_c = mem_c.replace(
        query_anchor,
        "void mem_query(u64 a, MemBlock* o){\n"
        "  if(a>=AS_SIZE){ o->addr=AS_SIZE; o->size=0-AS_SIZE; o->state=MS_INACCESSIBLE; o->perm=0; o->attr=o->ipc=o->dev=0; return; }\n"
        "  for(;;){\n"
        "    u32 s1=__atomic_load_n(&g_mem_seq, __ATOMIC_ACQUIRE);\n"
        "    if(UNLIKELY(s1 & 1u)){ __builtin_ia32_pause(); continue; }\n"
        "    int nb=__atomic_load_n(&nblk, __ATOMIC_RELAXED);\n"
        "    if(nb<0) nb=0; else if(nb>MEM_MAX_BLK) nb=MEM_MAX_BLK;\n"
        "    MemBlock res;\n"
        "    int first=0, last=nb;\n"
        "    while(first<last){ int mid=first+(last-first)/2; if(blk[mid].addr<=a) first=mid+1; else last=mid; }\n"
        "    u64 lo=0, hi=(first<nb)? blk[first].addr : AS_SIZE;\n"
        "    int hit=0;\n"
        "    if(first){ MemBlock b=blk[first-1]; lo=b.addr+b.size; if(a<lo){ res=b; hit=1; } }\n"
        "    if(!hit){\n"
        "      if(a<AS_BASE){ hi=(hi<AS_BASE)? hi : AS_BASE; res.addr=0; res.size=hi; res.state=MS_INACCESSIBLE; res.perm=0; res.attr=res.ipc=res.dev=0; }\n"
        "      else { if(lo<AS_BASE) lo=AS_BASE; res.addr=lo; res.size=hi-lo; res.state=MS_FREE; res.perm=0; res.attr=res.ipc=res.dev=0; }\n"
        "    }\n"
        "    __atomic_thread_fence(__ATOMIC_ACQUIRE);\n"
        "    u32 s2=__atomic_load_n(&g_mem_seq, __ATOMIC_RELAXED);\n"
        "    if(LIKELY(s1==s2)){ *o=res; return; }\n"
        "  }\n"
        "}",
        1,
    )
    # Sample only a live stack. Avoid waiting on a concurrent mapping change.
    mem_c += r"""
int orbitals_audio_stack(u64 sp,u64 fp,u64 top){
  if(!sp || sp>fp || fp>=top || top>AS_SIZE || (fp&15)) return 0;
  if(pthread_mutex_trylock(&g_memlock.l)) return -1;
  int hit=0;
  for(unsigned depth=0;depth<6 && fp<top && top-fp>=16;depth++){
    if(!guest_span_readable(fp,16,16)) break;
    u64 lr=gr64(fp+8);
    if(!(lr&3) && lr>=0x469D0000ULL && lr<0x46B60000ULL){ hit=1; break; }
    u64 prev=gr64(fp);
    if(prev<=fp || prev-fp>0x100000 || (prev&15)) break;
    fp=prev;
  }
  pthread_mutex_unlock(&g_memlock.l);
  return hit;
}
"""
    write_if_changed(staged_dir / "mem.c", mem_c)

    return staged_dir


def runtime_source_cflags(
    base_cflags: list[str],
    src: Path,
    staged_dir: Path,
    ps5_dir: Path = PS5_DIR,
) -> list[str]:
    """Build per-TU cflags, forcing staged PS5 rt.h for all upstream/staged RUNTIME_CORE TUs.

    Clang resolves `#include "rt.h"` in the including file's own directory before `-I` flags,
    so unstaged upstream `.c` files (e.g. `svc_core.c`, `kernel.c`) and staged files that
    include upstream headers (e.g. `audio.c` -> `audio.h` -> `rt.h`) would otherwise pick up
    upstream's 128 GiB `AS_SIZE` / `0x08000000` `AS_BASE` / `0x100000000` `HEAP_BASE`.
    Pre-including `staged_dir/rt.h` defines `SWR_RT_H` first across every TU.
    """
    flags = list(base_cflags)
    if src.resolve().parent != ps5_dir.resolve():
        if "-D_GNU_SOURCE" not in flags:
            flags.append("-D_GNU_SOURCE")
        flags.extend(["-include", str(staged_dir / "rt.h")])
    return flags


def runtime_release(root: Path) -> str:
    version_file = root / "builder" / "preview-version.txt"
    if not version_file.is_file():
        return "ps5-source"
    version = version_file.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version):
        raise ValueError("Invalid Builder preview version")
    return f"ps5-builder-{version}"


def build_runtime(upstream: Path, out_dir: Path, sdk_root: Path, jobs: int) -> Path:
    kit = sdk_root / "kit"
    tools = sdk_root / "tools" / "bin"
    info = json.loads((kit / "kit.json").read_text(encoding="utf-8"))
    place = lambda s: s.replace("{kit}", str(kit))

    clang = str(tools / "clang")
    ar = str(tools / "llvm-ar") if (tools / "llvm-ar").is_file() else (shutil.which("llvm-ar") or "ar")

    out_dir.mkdir(parents=True, exist_ok=True)
    staged_dir = stage_runtime_sources(upstream, out_dir / "staged")
    rt_dir = upstream / "runtime"
    contract = compute_code_contract(upstream)

    target_flags = [place(f) for f in info["target_flags"]]
    cflags = target_flags + [
        "-std=gnu17",
        "-march=znver2",
        "-mavx2",
        "-mfma",
        "-ffp-contract=off",
        "-O2",
        "-g0",
        "-w",
        "-fno-strict-aliasing",
        "-ffunction-sections",
        "-fdata-sections",
        "-DSWR_HAVE_NVN=1",
        "-DSWR_NO_H264=1",
        f'-DSWR_RELEASE="{runtime_release(PROJECT_ROOT)}"',
        f'-DSWR_CODE_CONTRACT="{contract}"',
        f"-I{staged_dir}",
        f"-I{PS5_DIR}",
        f"-I{rt_dir}",
    ]

    sources: list[Path] = []
    for name in RUNTIME_CORE:
        st = staged_dir / f"{name}.c"
        sources.append(st if st.is_file() else (rt_dir / f"{name}.c"))
    for ps5_src in (
        "orbitals_vm_ps5.c",
        "orbitals_audio_ps5.c",
        "orbitals_hud_ps5.c",
        "orbitals_backend_ps5.c",
        "orbitals_watchdog_ps5.c",
        "orbitals_entry_ps5.c",
    ):
        sources.append(PS5_DIR / ps5_src)

    t0 = time.time()

    def _compile_one(src: Path) -> tuple[Path, str | None]:
        obj = out_dir / (src.stem + ".o")
        tu_cflags = runtime_source_cflags(cflags, src, staged_dir, PS5_DIR)
        cmd = [clang, *tu_cflags, "-c", str(src), "-o", str(obj)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return obj, f"{src}:\n{(res.stdout + res.stderr)[-3000:]}"
        return obj, None

    print(f"[rt] Cross-compiling {len(sources)} runtime + PS5 files (jobs={jobs})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        results = list(ex.map(_compile_one, sources))

    bad = [err for _, err in results if err]
    if bad:
        print("\n".join(bad[:5]), file=sys.stderr)
        raise SystemExit(f"[rt] {len(bad)} runtime files failed to compile")

    objs = [obj for obj, _ in results]
    lib = out_dir / "liborbitals_rt_ps5.a"
    rsp = out_dir / "rt_objs.rsp"
    rsp.write_text("\n".join(f'"{o.as_posix()}"' for o in objs) + "\n", encoding="utf-8")
    tmp = out_dir / "liborbitals_rt_ps5.a.tmp"
    tmp.unlink(missing_ok=True)
    subprocess.run([ar, "rcs", str(tmp), f"@{rsp}"], check=True)
    tmp.replace(lib)
    print(f"[ok] {lib} ready ({len(objs)} objects, {lib.stat().st_size / (1024*1024):.1f} MiB, {time.time() - t0:.1f}s)")
    return lib


def link_and_sign(
    rt_lib: Path,
    nvn_lib: Path,
    code_lib: Path,
    sdk_root: Path,
    out_dir: Path,
    link_dir: Path | None = None,
) -> Path:
    kit = sdk_root / "kit"
    tools = sdk_root / "tools" / "bin"
    info = json.loads((kit / "kit.json").read_text(encoding="utf-8"))
    place = lambda s: s.replace("{kit}", str(kit))

    lld = str(tools / "ld.lld")
    nm = str(tools / "llvm-nm")
    native_tool = str(tools / "ps5-native-tool")

    lk = info["link"]
    sdk_lib = kit / "sdk" / "target" / "lib"
    stubs = [str(kit / "lib" / "stubs" / n) for n in ("libSceAgc.so", "libSceAgcDriver.so")]

    out_dir.mkdir(parents=True, exist_ok=True)
    link_dir = link_dir if link_dir is not None else (PROJECT_ROOT / "build" / "link_ps5")
    link_dir.mkdir(parents=True, exist_ok=True)
    elf = link_dir / "orbitals-ps5.elf"
    eboot_elf = link_dir / "eboot.elf.new"
    fself = out_dir / "eboot.bin"

    # The SDK ships compiled Opus objects but does not necessarily
    # list them directly in its normal linker inputs.
    opus_objects = sorted((kit / "obj").glob("opus_*.o"))
    if not opus_objects:
        raise SystemExit("PS5 SDK is missing Opus decoder objects")

    opus_archive = link_dir / "liborbitals_opus.a"
    opus_archive.unlink(missing_ok=True)

    ar = str(tools / "llvm-ar") if (tools / "llvm-ar").is_file() else (shutil.which("llvm-ar") or "ar")

    subprocess.run(
        [ar, "rcs", str(opus_archive), *map(str, opus_objects)],
        check=True,
    )

    print(f"[audio] Opus archive ready ({len(opus_objects)} objects)")
    link_args = (
        [
            "-m",
            "elf_x86_64",
            "-pie",
            "--eh-frame-hdr",
            "-z",
            "max-page-size=0x4000",
            "-mllvm",
            "-emulated-tls",
            "-T",
            str(PS5_DIR / "ps5-orbitals.ld"),
            "-L",
            str(kit / "link" / "native"),
        ]
        + [place(a) for a in lk["flags"]]
        + [
            "--version-script",
            str(kit / "link" / "native" / "app-symbols.map"),
            "--exclude-libs=ALL",
            "--gc-sections",
            "-e",
            "_start",
            "-o",
            str(elf),
            str(kit / "obj" / "app_crt.o"),
            "--whole-archive",
            str(rt_lib),
            "--no-whole-archive",
            str(nvn_lib),
            str(code_lib),
        ]
        + stubs
        + [place(a) for a in lk["inputs"]]
        + [str(opus_archive)]
        + ["--as-needed"]
        + sorted(str(sdk_lib / f) for f in os.listdir(sdk_lib) if f.endswith(".so"))
        + ["--hash-style=gnu"]
    )
    rsp = link_dir / "link.rsp"
    rsp.write_text("\n".join(f'"{a}"' for a in link_args) + "\n", encoding="utf-8")

    t0 = time.time()
    print(f"[ld] Linking {elf} ...")
    res = subprocess.run([lld, f"@{rsp}"], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-4000:], file=sys.stderr)
        print(res.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"ld.lld failed (rc={res.returncode})")

    exported = set((kit / "link" / "exported.txt").read_text(encoding="utf-8").split())

    def undefined(kinds: tuple[str, ...]) -> list[str]:
        nm_res = subprocess.run([nm, "-D", "--undefined-only", str(elf)], capture_output=True, text=True, check=True)
        syms: set[str] = set()
        for ln in nm_res.stdout.splitlines():
            parts = ln.split()
            if len(parts) == 2 and parts[0] in kinds:
                syms.add(parts[1].split("@", 1)[0])
        return sorted(syms)

    weak_unexported = [s for s in undefined(("w", "v")) if s not in exported]
    if weak_unexported:
        rsp.write_text("\n".join(f'"{a}"' for a in (link_args + [f"--defsym={s}=0" for s in weak_unexported])) + "\n", encoding="utf-8")
        subprocess.run([lld, f"@{rsp}"], check=True)

    unresolved = [s for s in undefined(("U",)) if s not in exported]
    if unresolved:
        print(f"[ERROR] Unresolved non-exported U symbols ({len(unresolved)}):\n  " + "\n  ".join(unresolved[:40]), file=sys.stderr)
        raise SystemExit(1)

    print(f"[ld] Linked {elf} ({elf.stat().st_size / (1024*1024):.1f} MiB, {time.time() - t0:.1f}s) — 0 unresolved U symbols!")

    subprocess.run(
        [
            native_tool,
            "link",
            "--in",
            str(elf),
            "--out",
            str(eboot_elf),
            "--stub-dir",
            str(sdk_lib),
            "--stub",
            str(kit / "lib" / "stubs" / "libSceAgc.so"),
            "--stub",
            str(kit / "lib" / "stubs" / "libSceAgcDriver.so"),
            "--module-sdk",
            "0x02000009",
            "--companion-sdk",
            "0x08050001",
            "--file-name",
            "eboot.elf",
        ],
        check=True,
    )
    subprocess.run(
        [
            native_tool,
            "self",
            "--sign",
            "--in",
            str(eboot_elf),
            "--out",
            str(fself),
            "--magic",
            "0x1D3D154F",
        ],
        check=True,
    )
    insp = subprocess.run([native_tool, "self", "--inspect", "--file", str(fself)], capture_output=True, text=True, check=True)
    insp_text = (insp.stdout + "\n" + insp.stderr).strip()
    print(insp_text)
    if not re.search(r"\bvalid\b", insp_text, re.IGNORECASE) or re.search(r"\binvalid\b", insp_text, re.IGNORECASE):
        raise SystemExit(f"Signed FSELF failed inspection:\n{insp_text}")

    sce_mod_out = out_dir / "sce_module"
    sce_mod_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kit / "title" / "sce_module" / "libc.prx", sce_mod_out / "libc.prx")
    print(f"[ok] Signed FSELF ready: {fself} ({fself.stat().st_size / (1024*1024):.1f} MiB)")
    return fself


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Orbitals PS5 runtime and link eboot.bin.")
    ap.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--sdk", type=Path, default=SDK_ROOT)
    ap.add_argument("--runtime-only", action="store_true", help="Compile liborbitals_rt_ps5.a only (skip final link)")
    ap.add_argument("--nvn-lib", type=Path, default=PROJECT_ROOT / "build" / "nvn_ps5" / "libnvn_ps5.a")
    ap.add_argument("--code-lib", type=Path, default=PROJECT_ROOT / "build" / "game_obj_ps5" / "liborbitals_code_ps5.a")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "out" / TITLE_ID)
    ap.add_argument("--build-dir", type=Path, default=PROJECT_ROOT / "build")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv)

    build_dir = args.build_dir.resolve()
    rt_lib = build_runtime(args.upstream.resolve(), build_dir / "runtime_ps5", args.sdk.resolve(), args.jobs)
    if args.runtime_only:
        return 0
    link_and_sign(
        rt_lib,
        args.nvn_lib.resolve(),
        args.code_lib.resolve(),
        args.sdk.resolve(),
        args.out_dir.resolve(),
        link_dir=build_dir / "link_ps5",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
