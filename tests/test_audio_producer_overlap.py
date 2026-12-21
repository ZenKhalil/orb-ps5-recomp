"""Keep the serial 54 as controls. Replay the same loads with independent jobs.

Timing profiles represent only a part of production. The rest of the original
10.50/10.60 ms stays serial, including all work that depends on both jobs.
The real game supplies mixed PCM. This test makes no claim about which parts
of its production are independent.
"""

import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from test_audio_device_reserve import (
    DEFAULT_UPSTREAM, device_clock, native_marker, quarter_second_clock,
)

# Preserve case numbers from the release report, including both offsets
# when the wake delay is zero.
CASES = [
    ((cost, floor), ppm, wake, offset)
    for cost, ppm, floor, wake, offset in itertools.product(
        [10500, 10600], [-500, 0, 250], [20, 25], [0, 23000, 30000], [0, 10000],
    )
    if (cost, floor) != (10500, 20)
]
RINGS = (512, 2048)
HERE = Path(__file__).resolve().parent


def build_overlap(clock):
    # Derive a second binary from the original native clock. Leave the
    # consumption gate, release deadline, delayed wakes and all checks intact.
    work = clock.parent
    binary = work / "overlap"
    source = binary.with_suffix(".c")
    code = clock.with_suffix(".c").read_text()
    for old, new in [
        ("static void publish_packet(void){",
         '#include "audio_overlap_clock.h"\nstatic void publish_packet(void){'),
        ("sent+i>=marker && sent+i<marker+12000 ?",
         "(alternating ? ((sent+i)/packet)%2 : (sent+i>=marker && sent+i<marker+12000)) ?"),
        ("u64 ready=at+cost;", "u64 ready=producer_ready(at,cost);"),
        ('render_ns=1000ull*atoi(getenv("PACKET_US"));',
         'render_ns=1000ull*atoi(getenv("PACKET_US")); read_profile();'),
        ("    ring_drain(pcm,256);\n    if(tone",
         "    ring_drain(pcm,256);\n    observe_edges(pcm);\n    if(tone"),
        ("        u64 supplied, offered;", "        finish_profile();\n        u64 supplied, offered;"),
    ]:
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    source.write_text(code)
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([shutil.which("cc"), "-std=gnu11", "-O2", "-fshort-wchar", "-pthread",
                    "-ffunction-sections", "-fdata-sections", strip, "-I", work / "staged",
                    "-I", HERE, "-I", HERE.parent / "ps5", "-I", DEFAULT_UPSTREAM / "runtime",
                    source, "-lm", "-o", binary], check=True)
    return binary


def replay(clock, case, ring, profile=None, edges=False):
    (cost, floor), ppm, wake, offset = case
    args = [0, ppm, 512, 1, 7, 0, 64, 32*48000, 0, 4, "direct", 2500, 0, 0, ring, 2, 1, 0, "retries"]
    env = dict(os.environ, PACKET_US=str(cost), TIMING_BINS="1", WAKE_OFFSET_US=str(offset),
               REPORT_AUDIO_REPAIR="1")
    env.pop("EDGE_TRAIN", None)
    env.pop("WORK_PROFILE", None)
    if profile:
        env["WORK_PROFILE"] = str(profile)
    if edges:
        env["EDGE_TRAIN"] = "1"
    result = subprocess.run([clock, *map(str, args)], text=True, timeout=30, check=True,
                            env=env, capture_output=True,
                            input="0 0\n"*80 + f"{floor//5} {wake}\n"*20)
    values = tuple(map(int, result.stdout.split()))
    assert len(values) == 19
    if not edges:
        return values
    count, lo, hi, first, last = result.stderr.split()
    return int(count), int(lo), int(hi), float(first), float(last)


def check_edges(stats, ppm):
    count, lo, hi, low_ms, high_ms = stats
    # 64 seconds of device reads end with ~40 ms still in the queue.
    assert count == 5996
    assert 512 - (ppm < 0) <= lo <= hi <= 512 + (ppm > 0)
    assert 0 < low_ms <= high_ms <= 46


@pytest.fixture(scope="module")
def overlap_clock(quarter_second_clock):
    return build_overlap(quarter_second_clock)


@pytest.fixture(scope="module")
def independent_jobs(overlap_clock):
    # Two independent 650 us jobs plus 100 us for dispatch and join.
    # No job starts before release. At 10.60 ms this leaves 10.05 ms.
    regular = overlap_clock.parent / "fork-join.txt"
    a, b, handoff = 650_000, 650_000, 100_000
    regular.write_text(f"{a+b} {max(a,b)+handoff}\n" * 6000)

    # Reproduce the large-ring regression. Outside the burst two 1 ms
    # jobs take 1.1 ms together. Replay 13 consecutive measured changes
    # in elapsed time, rounded to 0.1 ms, including the 14.6 ms overrun.
    jitter = overlap_clock.parent / "jitter.txt"
    deltas = [-9] * 6000
    deltas[3111:3124] = [4, -6, -6, 2, -10, 3, 51, -9, 14, 5, 7, -2, 146]
    jitter.write_text("".join(f"2000000 {2_000_000 + d*100_000}\n" for d in deltas))
    return regular, jitter


@pytest.mark.parametrize("case", CASES)
def test_overlapping_production(quarter_second_clock, overlap_clock, independent_jobs,
                                case, monkeypatch):
    (cost, floor), ppm, wake, offset = case
    monkeypatch.delenv("EDGE_TRAIN", raising=False)
    for ring in RINGS:
        # A disabled fork must reproduce all 19 serial outputs exactly.
        assert replay(quarter_second_clock, case, ring) == replay(overlap_clock, case, ring)
        for profile in independent_jobs:
            monkeypatch.setenv("WORK_PROFILE", str(profile))
            delay = native_marker(overlap_clock, "direct", cost, floor, ppm, wake, offset, 512, ring)
            assert 0 < delay <= 46
            check_edges(replay(overlap_clock, case, ring, profile, edges=True), ppm)
