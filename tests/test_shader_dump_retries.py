import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


def test_failed_capture_is_rate_limited_per_shader(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    src = DEFAULT_UPSTREAM / "runtime/nvn/gfx/nxs_rt.c"
    runtime = stage_patched_nvn_file(src, tmp_path).read_text()
    table = runtime[runtime.index("enum { E_UNKNOWN"):runtime.index("enum { NB")]
    lookup = runtime[runtime.index("static const nxs_shader *get("):runtime.index("const nxs_shader *nxs_get(")]
    (tmp_path / "table.inc").write_text(table)
    (tmp_path / "lookup.inc").write_text(lookup)
    harness = tmp_path / "probe.c"
    harness.write_text(r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
typedef int NVNshaderData;
typedef int nxs_shader;
#include "table.inc"
static ent entries[2];
static uint64_t clock_ns;
static int attempts[2], writable, available, requests, g_on=1;
static char g_tool[]="translator";
static struct { int lookups,found,missing_keys,dumped,requested; } g_n;
#define init() ((void)0)
#define AcquireSRWLockExclusive(x) ((void)0)
#define ReleaseSRWLockExclusive(x) ((void)0)
#define LOG(...) ((void)0)
static uint64_t now_ns(void) { return clock_ns; }
static ent *find(const char *key,int make) { return &entries[*key-'A']; }
static int load(ent *e) { if (available) e->state=E_FOUND; return available; }
static int dump(const char *key,const NVNshaderData *sd,int first) {
    attempts[*key-'A']++; return writable;
}
static void request(const char *key) { requests++; }
#include "lookup.inc"
int main(void) {
    NVNshaderData sd=1;
    int pending=0;
    get("A",NULL,NULL);
    for (int i=0;i<1000;i++) get("A",&sd,&pending);
    assert(attempts[0]==1 && !requests && !pending);
    get("B",&sd,&pending);
    assert(attempts[1]==1);
    clock_ns=499999999; writable=1;
    get("A",&sd,&pending);
    assert(attempts[0]==1);
    clock_ns++;
    get("A",&sd,&pending);
    assert(attempts[0]==2 && requests==1 && pending);
    clock_ns*=2;
    get("A",&sd,&pending);
    assert(attempts[0]==2 && requests==1);
    available=1;
    assert(get("B",&sd,NULL)==&entries[1].sh && attempts[1]==1);
}
""")
    exe = tmp_path / "probe"
    subprocess.run([cc, "-std=c11", harness, "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True)


@pytest.mark.skipif(os.name != "posix", reason="PS5 startup fixture uses POSIX setenv")
def test_packaged_cache_captures_to_writable_data(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")
    entry = (Path(__file__).resolve().parents[1] / "ps5/orbitals_entry_ps5.c").read_text()
    start = entry.index('    if (access(ORBITALS_PS5_DATA_ROOT "/Orbitals_nvn/cache/')
    end = entry.index('    if (access(ORBITALS_PS5_DATA_ROOT "/Orbitals_nvn/pipeline_seed', start)
    (tmp_path / "paths.inc").write_text(entry[start:end])
    harness = tmp_path / "paths.c"
    harness.write_text(r"""
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#define ORBITALS_PS5_DATA_ROOT "/data/game"
static int loose;
#define access(path, mode) ((loose || strstr(path,"/app0/")) ? 0 : -1)
static void configure(void) {
#include "paths.inc"
}
int main(void) {
    unsetenv("NXRT_SHADER_CACHE"); unsetenv("NXRT_SHADER_DUMP");
    configure();
    assert(!strcmp(getenv("NXRT_SHADER_CACHE"),"/app0/Orbitals_nvn/cache"));
    assert(getenv("NXRT_SHADER_DUMP") && !strcmp(getenv("NXRT_SHADER_DUMP"),"/data/game/Orbitals_nvn/cache/dumps"));
    setenv("NXRT_SHADER_DUMP","/custom",1); configure();
    assert(!strcmp(getenv("NXRT_SHADER_DUMP"),"/custom"));
    unsetenv("NXRT_SHADER_DUMP"); setenv("NXRT_SHADER_CACHE","/custom-cache",1);
    configure(); assert(!getenv("NXRT_SHADER_DUMP"));
    unsetenv("NXRT_SHADER_CACHE"); loose=1; configure();
    assert(!getenv("NXRT_SHADER_DUMP"));
    assert(!strcmp(getenv("NXRT_SHADER_CACHE"),"/data/game/Orbitals_nvn/cache"));
}
""")
    exe = tmp_path / "paths"
    subprocess.run([cc, "-std=c11", harness, "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True)
