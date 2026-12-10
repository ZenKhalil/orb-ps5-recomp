"""Exercise periodic texture reports with a populated texture table."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


@pytest.fixture(scope="module")
def stats_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is required for the texture statistics probe")
    work = tmp_path_factory.mktemp("texture-stats")
    src = DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_tex.c"
    staged = stage_patched_nvn_file(src, work).read_text()
    start = staged.index("void vkt_log_stats(void) {")
    end = staged.index("static void view_free_cb", start)
    body = staged[start:end].replace("g_share.vals[i]", "entry(i)")
    (work / "stats.inc").write_text(body)
    entry = (Path(__file__).resolve().parents[1] / "ps5/orbitals_entry_ps5.c").read_text()
    start = entry.index('        const char *vb = getenv("ORBITALS_PS5_VERBOSE");')
    end = entry.index("\n    }", start)
    (work / "verbose.inc").write_text(entry[start:end])
    source = work / "stats.c"
    source.write_text(r"""
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#define ORBITALS_PS5_DATA_ROOT "."
#define freopen(...) ((void)0)
#define atomic_load(value) 0
#define VKLOG(...) ((void)0)
#define VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT 1
#define VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT 2
#define VK_IMAGE_USAGE_STORAGE_BIT 4
#define VKF_COMPRESSED 1
#define VKT_STORAGE 1
typedef struct { int flags; } format;
typedef struct {
    int sp, usage, cls;
    uint64_t last_frame;
    struct {int sys; uint64_t size;} alloc;
    format *fi;
} vkt_image;
typedef struct {uint64_t fast_ns,fast_texels;} vka_stats_t;
typedef struct {uint64_t staging_waits;} vkm_stats_t;
static struct {unsigned cap;} g_share={32768};
static int visits, locks, held, waits, reports, pools, gpu, memory;
static uint64_t g_frame;
int orbitals_ps5_verbose, g_verbose=1, g_opt_diag;
static format fmt;
static vkt_image *entry(unsigned i){
    static vkt_image image={.fi=&fmt};
    if(!held || i>=g_share.cap) exit(2);
    visits++;
    return &image;
}
#define pthread_rwlock_rdlock(m) (locks++,held++)
#define pthread_rwlock_unlock(m) (held--)
void vks_wait_report(void){ waits++; }
void kernel_svc_report(void){ reports++; }
void vk_memreport_log(void){ memory++; }
#define vka_stats(st) (*(st)=(vka_stats_t){0})
#define vkm_stats(st) (pools++)
#define vk_budget(a,b) (gpu++)
#define vka_prefetch_stats(a,b,c,d) (*(a)=*(b)=*(c)=*(d)=0)
#define vka_pack_stats(a,b,c,d) (*(a)=*(b)=*(c)=*(d)=0)
#include "stats.inc"
int main(int argc,char **argv){
#include "verbose.inc"
    g_verbose=atoi(argv[1]);
    for(int i=0;i<3;i++){
        g_opt_diag=argv[2][i]=='1';
        vkt_log_stats();
        if(held || waits!=i+1 || reports!=i+1 || memory!=i+1 || pools!=i+1) return 3;
    }
    printf("%d %d %d\n",locks,visits,gpu);
}
""")
    runner = work / "stats"
    subprocess.run([cc, "-std=c11", source, "-o", runner], check=True)
    return runner


@pytest.mark.parametrize("mode,details", [
    ("normal", 0), ("toggle", 1), ("verbose-log", 3), ("verbose.flag", 3),
    ("ORBITALS_PS5_VERBOSE", 3), ("NXRT_VK_MEMREPORT", 3),
    ("SWR_NVN_STACKS", 3), ("SWR_NVN_CENSUS", 3),
])
def test_detailed_scans_are_opt_in(stats_probe, tmp_path, mode, details):
    env = {k: v for k, v in os.environ.items() if k not in (
        "ORBITALS_PS5_VERBOSE", "NXRT_VK_MEMREPORT", "SWR_NVN_STACKS", "SWR_NVN_CENSUS"
    )}
    if mode == "verbose.flag":
        (tmp_path / mode).touch()
    elif mode.isupper():
        env[mode] = "1"
    log = "2" if mode == "verbose-log" else "1"
    diag = "010" if mode == "toggle" else "000"
    raw = subprocess.check_output([stats_probe, log, diag], cwd=tmp_path, env=env, text=True)
    assert tuple(map(int, raw.split())) == (2 * details, 65536 * details, 3 + details)
