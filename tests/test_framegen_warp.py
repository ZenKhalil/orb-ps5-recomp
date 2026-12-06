# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that zero-motion synthesis reuses identical history samples."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_warp_reuses_zero_motion_history(tmp_path):
    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("Host C++ compiler required")

    shader = (ROOT / "ps5/shaders/fg_warp.comp").read_text()
    start = shader.index("vec4 wp = prev_raw;")
    end = shader.index("/* Disocclusion", start)
    block = shader[start:end]

    source = tmp_path / "warp.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>

struct vec2 {
    float x, y;
    vec2(float a): x(a), y(a) {}
    vec2(float a,float b): x(a), y(b) {}
};

struct vec4 {
    float x,y,z,w;
};

vec2 operator+(vec2 a,vec2 b) {
    return {a.x+b.x,a.y+b.y};
}
vec2 operator-(vec2 a,vec2 b) {
    return {a.x-b.x,a.y-b.y};
}
vec2 operator*(float a,vec2 b) {
    return {a*b.x,a*b.y};
}

vec2 clamp(vec2 v,vec2 lo,vec2 hi) {
    return {
        std::clamp(v.x,lo.x,hi.x),
        std::clamp(v.y,lo.y,hi.y)
    };
}

static unsigned reads;
enum { u_hist_prev=1, u_hist_curr=2 };

vec4 texture(int image,vec2 uv) {
    ++reads;
    return {uv.x,uv.y,image*0.25f,1.f};
}

bool equal(vec4 a,vec4 b) {
    return a.x==b.x && a.y==b.y &&
           a.z==b.z && a.w==b.w;
}

int main() {
    const float motion[] = {-0.25f,0.f,0.125f};
    const float positions[] = {0.f,0.25f,0.5f,0.75f,1.f};

    for(float x:positions)
    for(float y:positions)
    for(float dx:motion)
    for(float dy:motion) {
        vec2 uv(x,y), v(dx,dy);

        vec4 prev_raw=texture(u_hist_prev,uv);
        vec4 curr_raw=texture(u_hist_curr,uv);

        vec4 expected_p=texture(
            u_hist_prev,
            clamp(uv-0.5f*v,vec2(0.f),vec2(1.f))
        );
        vec4 expected_c=texture(
            u_hist_curr,
            clamp(uv+0.5f*v,vec2(0.f),vec2(1.f))
        );

        reads=0;
""" + block + r"""
        assert(equal(wp,expected_p));
        assert(equal(wc,expected_c));
        assert(reads==((dx==0 && dy==0)?0:2));
    }

    return 0;
}
""")

    runner = tmp_path / "warp"
    subprocess.run([
        cxx, "-std=c++17", "-O2",
        str(source), "-o", str(runner),
    ], check=True, timeout=60)

    subprocess.run([runner], check=True, timeout=10)
