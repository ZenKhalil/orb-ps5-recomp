"""Install the packaged Linux SDK in the current WSL user's cache."""
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

from builder import PROJECT_ROOT

ARCHIVE = "ps5-kit-v1.tar.zst"
DIGEST = "57f1c2a98b915eae28435387452bb91979a6b14847ffc9cc42a94903a4596081"
URL = "https://github.com/Cloudiny/dkb-ps5-recomp/releases/download/ps5-kit-v1/" + ARCHIVE


def installed_sdk():
    archive = PROJECT_ROOT / ARCHIVE
    if not archive.is_file():
        return None
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "orbitals-builder"
    destination = cache / DIGEST
    if destination.is_dir():
        return destination
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        stage = Path(temp) / "sdk"
        stage.mkdir()
        with archive.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != DIGEST:
                raise ValueError("Bundled SDK checksum failed. Extract a fresh copy of the Windows ZIP.")
            stream.seek(0)
            proc = subprocess.run(["tar", "-x", "--zstd", "-f", "-", "-C", str(stage)],
                                  stdin=stream, stderr=subprocess.PIPE, text=True)
            if proc.returncode:
                raise RuntimeError(f"Unable to extract the bundled SDK. Check disk space and install zstd in WSL. {proc.stderr.strip()}")
        try:
            stage.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return destination
