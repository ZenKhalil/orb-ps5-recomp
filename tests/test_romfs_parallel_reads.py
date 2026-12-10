import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_orbitals_ps5 import DEFAULT_UPSTREAM, stage_runtime_sources


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("a POSIX host C compiler is required for the RomFS reader")
    work = tmp_path_factory.mktemp("romfs_reader")
    staged = stage_runtime_sources(DEFAULT_UPSTREAM, work / "staged")
    root = Path(__file__).resolve().parents[1]
    binary = work / "reader"
    strip = "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections"
    subprocess.run([cc, "-std=gnu11", "-O2", "-fshort-wchar", "-ffunction-sections", "-fdata-sections", strip,
                    "-I", staged, "-I", root / "ps5", "-I", DEFAULT_UPSTREAM / "runtime",
                    root / "tests/native/romfs_parallel_reads.c", "-pthread", "-o", binary], check=True)
    return binary


@pytest.mark.parametrize("args", [
    pytest.param([], id="cache-eviction"),
    pytest.param(["64"], id="descriptor-pressure"),
    pytest.param(["64", "61"], id="last-descriptor"),
    pytest.param(["259", "256"], id="full-cache-last-descriptor"),
    pytest.param(["4", "1"], id="single-descriptor"),
])
def test_cached_asset_reads(reader, tmp_path, args):
    run = subprocess.run([reader, *args], cwd=tmp_path, timeout=15)
    if run.returncode == 77:
        pytest.skip("the child process cannot set the descriptor limit needed by this scenario")
    run.check_returncode()


@pytest.mark.parametrize("scenario", ["open", "probe", "evict", "missing", "log"])
def test_cached_reads_continue_during_slow_open(reader, tmp_path, scenario):
    subprocess.run([reader, "open", scenario], cwd=tmp_path, check=True, timeout=10)


def test_staging_preserves_adjacent_romfs_helpers(tmp_path):
    upstream = tmp_path / "upstream"
    runtime = shutil.copytree(DEFAULT_UPSTREAM / "runtime", upstream / "runtime")
    source = runtime / "svc_fs.c"
    signature = "int romfs_read(u64 off, void* dst, u64 size){"
    helper = "static int read_needed(u64 size){ return size != 0; }"
    replacement = helper + "\n" + signature + "\n  if(!read_needed(size)) return 0;"
    original = source.read_text()
    assert original.count(signature) == 1
    source.write_text(original.replace(signature, replacement))
    staged = stage_runtime_sources(upstream, tmp_path / "staged")
    assert replacement in (staged / "svc_fs.c").read_text()
