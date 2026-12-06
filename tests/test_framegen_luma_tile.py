"""Check texture reads in the compiled optical-flow pass."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SHADER = Path(__file__).resolve().parents[1] / "ps5" / "shaders" / "fg_flow.comp"


def test_search_reuses_workgroup_luma(tmp_path):
    glslang = shutil.which("glslang") or shutil.which("glslangValidator")
    disassembler = shutil.which("spirv-dis")
    if not glslang or not disassembler:
        pytest.skip("glslang and spirv-dis are required to inspect the shader")
    binary = tmp_path / "flow.spv"
    subprocess.run([glslang, "-V", "--target-env", "vulkan1.3", "-o", binary, SHADER], check=True)
    code = subprocess.check_output([disassembler, binary], text=True)
    functions = dict(re.findall(r"^\s*%(\w+) = OpFunction (.*?)OpFunctionEnd", code, re.M | re.S))
    search = next(body for name, body in functions.items() if name.startswith("block_sad_"))
    assert "OpImageSample" not in search
    load = next(body for name, body in functions.items() if name.startswith("load_luma_tile_"))
    assert load.count("OpImageSample") == 2
    assert "OpControlBarrier" in load


def test_partial_workgroups_fill_the_tile_before_pixels_return():
    main = SHADER.read_text().split("void main()", 1)[1]
    load = main.index("load_luma_tile(")
    bounds = main.index("if (gid.x >= w || gid.y >= h) return;")
    assert load < bounds < main.index("block_sad(")


def test_bounded_scores_preserve_candidate_selection(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("host C++ compiler required")
    shader = SHADER.read_text()
    score = shader[shader.index("float block_sad("):shader.index("// A 5x5 block")]
    main = shader.split("void main()", 1)[1]
    calls = [line for line in main.splitlines() if "= block_sad(" in line]
    assert len(calls) == 7
    assert all("origin, full_block)" in line for line in [calls[0], *calls[3:]])
    assert all("origin, best_sad)" in line for line in calls[1:3])
    source = tmp_path / "scores.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
using std::abs;
using std::clamp;
struct ivec2 { int x,y; };
struct { float x,y; } luma_tile[36][36];
""" + score + r"""
int main() {
    std::mt19937 rng(1701);
    bool pruned = false;
    for (auto &row : luma_tile) for (auto &v : row) {
        v.x = (rng()%256)/255.f;
        v.y = (rng()%256)/255.f;
    }
    for (int x=10; x<26; ++x) for (int y=10; y<26; ++y) {
        ivec2 p{x,y}, origin{0,0};
        int lo=x<18 ? 0 : 18, hi=x<18 ? 17 : 35;
        for (int dx=-7; dx<=7; ++dx) for (int dy=-7; dy<=7; ++dy) {
            ivec2 d{dx,dy};
            float full=block_sad(p,d,lo,hi,35,origin,26.f);
            float penalty=.012f*(abs(dx)+abs(dy));
            float exact=full+penalty;
            for (float best : {0.f, penalty, full/2, full, exact,
                               std::nextafter(exact,INFINITY),26.f}) {
                float bounded=block_sad(p,d,lo,hi,35,origin,best);
                pruned |= bounded<full;
                bool wins=penalty<best && bounded+penalty<best;
                assert(wins==(exact<best));
                if (wins) assert(bounded==full);
            }
        }
    }
    assert(pruned);
}
""")
    exe = tmp_path / "scores"
    subprocess.run([cxx, "-std=c++17", "-O2", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
