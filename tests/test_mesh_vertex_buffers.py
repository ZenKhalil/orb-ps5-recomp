import shutil
import subprocess

import pytest

from scripts.build_nvn_ps5 import DEFAULT_UPSTREAM, stage_patched_nvn_file


def test_mesh_draw_skips_vertex_inputs_and_streams(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("host C compiler required")

    replay = stage_patched_nvn_file(
        DEFAULT_UPSTREAM / "runtime/nvn/vk/vk_replay.c", tmp_path
    ).read_text()
    prepare, = (line for line in replay.splitlines() if "set_vertex_input(cb," in line)
    bind, = (line for line in replay.splitlines() if "bind_vertex_buffers(cb," in line)
    # Exercise the staged draw's two call sites with observable buffer operations.
    harness = """
#include <assert.h>
#include <stdint.h>
static unsigned prepared, bound;
static void set_vertex_input(int cb, int shader, int *key, uint32_t *used, int *zero) {
    ++prepared; *used = 1u << 7; *zero = 1;
}
static void bind_vertex_buffers(int cb, uint32_t used, int zero) {
    ++bound; assert(used == (1u << 7) && zero == 1);
}
static void draw(int mesh) {
    int cb = 0, sh[] = {0}, k = 0;
    uint32_t used = 0; int use_zero = 0;
""" + prepare + "\n" + bind + """
}
int main(void) {
    draw(1); assert(!prepared && !bound);
    draw(0); draw(1); draw(0);
    assert(prepared == 2 && bound == 2);
}
"""
    source = tmp_path / "mesh.c"
    source.write_text(harness)
    exe = tmp_path / "mesh"
    subprocess.run([cc, "-std=c11", source, "-o", exe], check=True)
    subprocess.run([exe], cwd=tmp_path, check=True, timeout=10)
