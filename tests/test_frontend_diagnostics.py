"""Run the packaged 60 Hz loop's diagnostic paths with a writable data directory."""

import shutil
import subprocess

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def frontend(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("a C compiler is needed for the frontend loop")
    work = tmp_path_factory.mktemp("frontend")
    main = (stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged") / "main.c").read_text()
    start = main.index("    if(++tick%300==0) save_hints();")
    end = main.index("    next+=16666667ull;", start)
    (work / "diagnostics.inc").write_text(main[start:end])
    source = work / "frontend.c"
    source.write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#define LOG(...) ((void)0)
#define fatal(...) exit(2)
volatile int g_driver_recovered;
int g_opt_diag;
__thread FILE *g_log_redirect;
static const char *g_exedir="./";
static int tick, g_frames, hints, reports, snapshots, stalls, render_dumps;
void save_hints(void){ hints++; }
void gpu_gl_stall_report(void){ reports++; }
void gpu_gl_dump_rts(void){ render_dumps++; }
void kernel_dump_threads(void){
    if(!g_log_redirect) exit(3);
    fprintf(g_log_redirect,"snapshot %d\n",++snapshots);
}
void kernel_dump_threads_stall(void){
    if(g_log_redirect || tick!=361+900*stalls) exit(4);
    stalls++;
}
int main(int argc, char **argv){
    int mode=atoi(argv[1]), frozen=atoi(argv[2]);
    while(tick<2700){
        if(!frozen) g_frames++;
        /* Simulate changing the diagnostic option while the game is running. */
        g_opt_diag=mode==1 || (mode==2 && tick>=900 && tick<1800);
#include "diagnostics.inc"
        if(g_log_redirect) return 5;
    }
    printf("%d %d %d %d %d\n",reports,snapshots,stalls,render_dumps,hints);
}
""")
    runner = work / "frontend"
    subprocess.run([cc, "-std=gnu11", source, "-o", runner], check=True)
    return runner


@pytest.mark.parametrize("mode", [0, 1, 2], ids=["disabled", "enabled", "toggle"])
@pytest.mark.parametrize("frozen", [0, 1], ids=["playing", "stalled"])
def test_only_periodic_snapshots_require_diagnostics(frontend, tmp_path, mode, frozen):
    path = tmp_path / "threads.txt"
    path.write_text("previous snapshot\n")
    result = subprocess.check_output([frontend, str(mode), str(frozen)], cwd=tmp_path, text=True)
    snapshots = (0, 3, 1)[mode]
    assert tuple(map(int, result.split())) == (snapshots, snapshots, 3 * frozen, (0, 2, 1)[mode], 9)
    if mode == 0:
        assert path.read_text() == "previous snapshot\n"
    else:
        second = 45 if mode == 1 else 30
        frames = 0 if frozen else second * 60
        assert path.read_text() == f"second {second}, frames {frames}\nsnapshot {snapshots}\n"
