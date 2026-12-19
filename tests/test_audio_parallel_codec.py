"""Compare serial and parallel batches with stateful stereo and multistream Opus."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_parallel_codec(tmp_path):
    cc = shutil.which("cc")
    if os.name != "posix" or not cc:
        pytest.skip("POSIX compiler and libopus-dev required")
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "codec"
    subprocess.run([
        cc, "-std=c11", "-O2", "-pthread", "-I", root / "ps5",
        root / "tests/audio_parallel_codec.c", "-lopus", "-lm", "-o", binary,
    ], check=True, timeout=60)
    subprocess.run([binary], check=True, timeout=30)
