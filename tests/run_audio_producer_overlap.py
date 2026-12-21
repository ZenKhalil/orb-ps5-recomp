"""Replay a native workload trace against only the 54 fixed packet schedules.

Run from the checkout with PYTHONPATH=. and a compiler with libopus installed.
No trace samples are averaged or shuffled. Supply a trace to reproduce a run
on another machine, or measure fresh batches with --voices and --fir-voices.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import statistics
import subprocess
import tempfile

from test_audio_producer_overlap import (
    CASES, HERE, RINGS, build_overlap, check_edges, device_clock, replay,
)
from test_audio_device_reserve import build_quarter_clock


def measure(dest, voices, fir_voices):
    binary = dest.parent / "producer"
    subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-pthread",
                    "-I", HERE.parent / "ps5", HERE / "audio_producer_overlap.c",
                    "-lopus", "-lm", "-o", binary], check=True)
    with dest.open("w") as out:
        subprocess.run([binary, str(voices), str(fir_voices)], stdout=out, check=True, timeout=300)


def make_profile(trace, profile, before, after):
    with trace.open() as f:
        rows = [list(map(int, row)) for row in csv.reader(f)]
    assert len(rows) == 6000 and all(len(r) == 5 and r[0] == i for i, r in enumerate(rows))
    savings = []
    with profile.open("w") as out:
        for row in rows:
            a, b = row[before], row[after]
            # Do not let a descheduled reference buy arbitrary time back.
            # Credit at most 1 ms. Charge every negative saving in full.
            credited = min(a, b + 1_000_000, 10_500_000)
            assert a > 0 and b > 0
            savings.append(credited-b)
            print(credited, b, file=out)
    print(profile.stem, "median saving (us)", statistics.median(savings)/1000,
          "slower packets", sum(d < 0 for d in savings), "worst (us)", min(savings)/1000)


def score(clock, case, ring, profile):
    (cost, floor), ppm, wake, offset = case
    raw = replay(clock, case, ring, profile)
    (_, rebuffers, _, _, repair, length, dips, _, start, onset, target, faded,
     _, _, missed, short, zeros, _, _) = raw
    delay = (start/(1+ppm/1e6)-32*48000)/48
    passed = (0 < delay <= 46 and target == 432
              and abs(length-12000*(1+ppm/1e6)) <= 1.00001
              and (ppm != 0 or length == 12000)
              and not any((rebuffers, repair, dips, onset, faded, missed, short, zeros)))
    # A bad serial run may miss edges. Only an otherwise clean run can pass,
    # and it must also pass the test at every packet boundary.
    edges = [None]*5
    if passed:
        edges = replay(clock, case, ring, profile, edges=True)
        try:
            check_edges(edges, ppm)
        except AssertionError:
            passed = False
    return [ring, cost, floor, ppm, wake, offset, round(delay, 6), length, target, rebuffers,
            repair, dips, onset, faded, missed, short, zeros, *edges, int(passed)]


def run(dest, trace):
    class Temp:
        def mktemp(self, name):
            return work

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        work = Path(tmp)
        control = build_quarter_clock(device_clock.__wrapped__(Temp()), multi=False)
        overlap = build_overlap(control)
        assert len(set(CASES)) == 54
        fields = ("profile case ring cost_us floor_ms ppm wake_us offset_us marker_ms voice_frames "
                  "target_frames rebuffers repair dips onset faded missed short zeros edges "
                  "min_width max_width min_ms max_ms passed").split()
        with (dest / "results.csv").open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(fields)
            for name, a, b in [("serial_control", None, None), ("codec_only", 2, 3),
                               ("combined", 2, 4), ("added_overlap", 3, 4)]:
                profile = None
                if a is not None:
                    profile = work / (name + ".txt")
                    make_profile(trace, profile, a, b)
                passed = set(range(1, 55))
                highs = []
                for ring in RINGS:
                    clock = overlap if profile else control
                    rows = pool.map(lambda case: score(clock, case, ring, profile), CASES)
                    for i, row in enumerate(rows, 1):
                        writer.writerow([name, i, *row])
                        if not row[-1]:
                            passed.discard(i)
                        else:
                            highs.append(row[-2])
                out.flush()
                print(name, len(passed), "/54 clean on both rings, peak ms among clean runs",
                      max(highs, default=None), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--voices", type=int, default=64)
    parser.add_argument("--fir-voices", type=int, default=0)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    trace = args.trace
    if trace is None:
        trace = args.dest / "timings.csv"
        measure(trace, args.voices, args.fir_voices)
    run(args.dest, trace)
