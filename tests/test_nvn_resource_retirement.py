"""Exercise the staged retirement queue with deterministic slot interleavings."""
import shutil
import subprocess

import pytest

from scripts import build_nvn_ps5 as build


@pytest.fixture(scope="module")
def retirement_probe(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("Host C compiler required")
    work = tmp_path_factory.mktemp("retirement")
    vk = build.DEFAULT_UPSTREAM / "runtime/nvn/vk"
    device = build.stage_patched_nvn_file(vk / "vk_dev.c", work).read_text()
    submit = build.stage_patched_nvn_file(vk / "vk_submit.c", work).read_text()
    (work / "retire.inc").write_text(device[device.index("typedef struct { uint64_t at, presents, seq;"):])
    start = submit.index("uint64_t vks_take_seq(void) {")
    end = submit.index("\n}", submit.index("uint64_t vks_oldest_recording(", start)) + 2
    commit = submit.index("static uint64_t commit_locked(int i) {")
    (work / "submit.inc").write_text(submit[start:end] + "\n" + submit[commit:submit.index("\n}", commit) + 2])
    source = work / "probe.c"
    source.write_text(r"""
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

typedef int SRWLOCK;
#define SRWLOCK_INIT 0
static SRWLOCK g_lk;
static SRWLOCK *locked;
static void after_snapshot(void);
static void AcquireSRWLockExclusive(SRWLOCK *lk) { CHECK(!locked); locked = lk; }
static void ReleaseSRWLockExclusive(SRWLOCK *lk) { CHECK(locked == lk); locked = NULL; }
#define AcquireSRWLockShared AcquireSRWLockExclusive
static void ReleaseSRWLockShared(SRWLOCK *lk) { ReleaseSRWLockExclusive(lk); after_snapshot(); }
static struct { int dev; _Atomic uint64_t tl_assigned, tl_submitted, presents; _Atomic int presenting; } g_vk;
static uint64_t completed;
static uint64_t vk_tl_value(void) { return completed; }

enum { S_FREE, S_RECORDING, S_PENDING, S_SUBMITTED, NSLOT = 2 };
typedef struct { int state, up_used, deferred, up, main; uint64_t take_seq, value, t_commit, trace_commit; } slot_t;
static slot_t g_slot[NSLOT];
static int g_order[NSLOT], g_norder, g_swr_trace_on;
static _Atomic uint64_t g_take_seq, g_subs;
#define vk_mem_barrier(...) ((void)0)
#define vkd_end(...) ((void)0)
#define vkEndCommandBuffer(...) ((void)0)
#define now_ns() 0
#define swr_trace_ts() 0
void vkm_committed(int i, uint64_t v) { CHECK(locked == &g_lk && g_slot[i].value == v); }
#include "submit.inc"
#include "retire.inc"

static int mode, first, second, injected;
static void begin(int i) {
    AcquireSRWLockExclusive(&g_lk);
    g_slot[i].state = S_RECORDING;
    g_slot[i].take_seq = atomic_fetch_add(&g_take_seq, 1) + 1;
    ReleaseSRWLockExclusive(&g_lk);
}
static void commit(int i) {
    AcquireSRWLockExclusive(&g_lk);
    CHECK(g_slot[i].state == S_RECORDING);
    commit_locked(i);
    ReleaseSRWLockExclusive(&g_lk);
}
static void submit(int i) {
    CHECK(g_slot[i].state == S_PENDING);
    g_slot[i].state = S_SUBMITTED;
    g_vk.tl_submitted = g_slot[i].value;
}
static void free_second(void *arg) { CHECK(!locked); ++second; }
static void interleave(void) {
    CHECK(!injected++);
    begin(0);
    vk_retire(free_second, NULL);
    if (mode >= 2 && mode != 5) commit(0);
    if (mode == 3) vk_retire_poll();  // A nested poll already knows the new fence.
}
static void after_snapshot(void) { if (mode != 1 && !injected) interleave(); }
static void free_first(void *arg) { CHECK(!locked); ++first; if (mode == 1) interleave(); }

int main(int argc, char **argv) {
    CHECK(argc == 3);
    mode = atoi(argv[1]);
    g_vk.presenting = atoi(argv[2]);
    g_retire_old = mode == 4;
    g_vk.dev = 1;
    g_take_seq = g_vk.tl_assigned = g_vk.tl_submitted = completed = 1;
    if (mode == 5) g_vk.tl_assigned = g_vk.tl_submitted = 2;
    vk_retire(free_first, NULL);
    if (mode == 5) {
        // The old snapshot need not be idle to incorrectly assign a stale fence.
        vk_retire_poll();
        CHECK(!first && !second && g_nret == 2);
        completed = 2;
        g_vk.presents = 3;
    }
    vk_retire_poll();
    CHECK(first == 1 && second == 0 && g_nret == 1 && g_ret_pending);
    if (mode < 2 || mode == 5) {
        vk_retire_poll();
        CHECK(!second && !g_ret[0].known);
        // A later one-shot finishes while the original command buffer is recording.
        begin(1);
        commit(1);
        submit(1);
        completed = g_slot[1].value;
        vk_retire_poll();
        CHECK(!second && !g_ret[0].known);
        commit(0);
    }
    vk_retire_poll();
    CHECK(!second && g_ret[0].known && g_ret[0].at == g_slot[0].value);
    submit(0);
    vk_retire_poll();
    CHECK(!second);
    completed = g_slot[0].value;
    vk_retire_poll();
    vk_retire_poll();
    CHECK(first == 1 && second == 1 && !g_nret && !g_ret_pending && !locked);
    free(g_ret);
}
""")
    binary = work / "probe"
    subprocess.run([cc, "-std=c11", str(source), "-o", str(binary)], check=True)
    return binary


@pytest.mark.parametrize("mode", range(6), ids=[
    "snapshot", "callback", "pending", "nested-poll", "legacy-rule", "busy-timeline",
])
@pytest.mark.parametrize("presenting", [0, 1])
def test_retirement_waits_for_the_recording_that_owns_the_resource(retirement_probe, mode, presenting):
    subprocess.run([retirement_probe, str(mode), str(presenting)], check=True, timeout=5)
