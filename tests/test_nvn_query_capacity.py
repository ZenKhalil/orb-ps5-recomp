"""Simulate delayed GPU completions using the PS5 renderer's actual slot allocator."""
import shutil
import subprocess

import pytest

from scripts import build_nvn_ps5 as build


def test_query_allocator_late_completion_and_fallback(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    src = build.DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_replay.c"
    staged = build.stage_patched_nvn_file(src, tmp_path).read_text()
    decl = next(line for line in staged.splitlines() if "NQ = " in line)
    busy = next(line for line in staged.splitlines() if "g_qbusy[NQ]" in line)
    alloc = staged.index("static int q_alloc(void) {")
    create = staged.index("    VkQueryPoolCreateInfo qci = ")
    reset = "vkResetQueryPool(g_vk.dev, R0.qp, 0, g_qcount);"
    assert "atomic_store(&g_qbusy[p->q], 0);" in staged
    probe = tmp_path / "slots.c"
    probe.write_text(r"""
#include <stdint.h>
#include <stdatomic.h>
#include <assert.h>
#include <stddef.h>
#define RED_ONCE(...) ((void)0)
#define VKLOG(...) ((void)0)
#define VK_NULL_HANDLE 0
#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO 11
#define VK_QUERY_TYPE_OCCLUSION 13
typedef struct {int type; void *next; int flags, kind; unsigned queryCount, stats;} VkQueryPoolCreateInfo;
static struct {int dev, qp;} g_vk, R0;
static unsigned limit, capacity;
static int vkCreateQueryPool(int d, VkQueryPoolCreateInfo *ci, void *a, int *pool) {
    if (ci->queryCount > limit) return -1;
    capacity=ci->queryCount;
    *pool=34;
    return 0;
}
static void vkResetQueryPool(int d, int pool, unsigned first, unsigned count) {
    assert(pool==34 && first+count<=capacity);
}
""" + decl + "\n" + busy + "\n" + staged[alloc:staged.index("\n}", alloc)+2] +
                     "\nstatic int create(void) {\n" + staged[create:staged.index(reset, create)+len(reset)] + r"""
    return 0;
}
int main(void) {
    for (limit=32768; limit>=4096; limit/=2) {
        assert(create()==0 && g_qcount==limit);
        for (int i=0; i<limit; ++i) assert(q_alloc()==i);
        assert(q_alloc()==-1);
        for (unsigned i=1; i<limit; i+=2) atomic_store(&g_qbusy[i],0);
        for (unsigned i=1; i<limit; i+=2) assert(q_alloc()==i);
        assert(q_alloc()==-1);
    }
    assert(create()==-1 && !R0.qp);
}
""")
    exe = tmp_path / "slots"
    subprocess.run([cc, "-std=c11", probe, "-o", exe], check=True)
    subprocess.run([exe], check=True, timeout=10)
