import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


def test_layout_creation_leaves_cached_pipelines_accessible(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    staged = stage_patched_nvn_file(DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_pipe.c", tmp_path)
    source = staged.read_text()
    helper = source[source.index("static VkPipelineLayout cached_layout("):source.index("VkPipelineLayout vkp_layout(")]
    (tmp_path / "layout.inc").write_text(helper)
    harness = tmp_path / "probe.c"
    harness.write_text(r"""
#include <assert.h>
#include <stddef.h>
typedef void *VkPipelineLayout;
typedef int VkDescriptorSetLayout;
typedef int VkPipelineLayoutCreateInfo;
typedef struct { void *entry[3]; } vk_hmap;
#define VK_NULL_HANDLE NULL
#define VK_SUCCESS 0
static int locked, calls, destroyed, g_pl, fail, race;
static int handles[4];
static vk_hmap map;
static struct { int dev; } g_vk;
static struct { int layouts; } g_st;
static void lock(int *p) { assert(!locked); locked = 1; }
static void unlock(int *p) { assert(locked); locked = 0; }
#define AcquireSRWLockShared lock
#define AcquireSRWLockExclusive lock
#define ReleaseSRWLockShared unlock
#define ReleaseSRWLockExclusive unlock
static void *vk_hm_get(vk_hmap *m,const int *k) { assert(locked); return m->entry[*k]; }
static void vk_hm_put(vk_hmap *m,const int *k,void *v) { assert(locked); m->entry[*k]=v; }
static int vkCreatePipelineLayout(int dev,const int *ci,void *alloc,void **out);
static void vkDestroyPipelineLayout(int dev,void *v,void *alloc) {
    assert(!locked && v==&handles[2]); destroyed++;
}
#include "layout.inc"
static int vkCreatePipelineLayout(int dev,const int *ci,void *alloc,void **out) {
    int idx=++calls, hit=0, same=1;
    assert(!locked && cached_layout(&map,&hit,ci)==&handles[0]);
    if (race) {
        race=0;
        assert(cached_layout(&map,&same,ci)==&handles[3]);
    }
    *out=&handles[idx];
    return fail==idx ? -1 : VK_SUCCESS;
}
int main(int argc,char **argv) {
    int key=1, info=0;
    map.entry[0]=&handles[0];
    fail=1;
    assert(!cached_layout(&map,&key,&info) && !map.entry[key]);
    race=1;
    fail=argc>1 ? 2 : 0;
    assert(cached_layout(&map,&key,&info)==&handles[3]);
    assert(cached_layout(&map,&key,&info)==&handles[3]);
    assert(calls==3 && destroyed==(fail==0) && g_st.layouts==1 && !locked);
}
""")
    exe = tmp_path / "probe"
    subprocess.run([cc, "-std=c11", harness, "-o", exe], check=True)
    subprocess.run([exe], check=True)
    subprocess.run([exe, "outer-fails"], check=True)
