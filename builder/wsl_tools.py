"""Private Debian host tools for the packaged x86-64 Ubuntu WSL worker."""
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

from builder import PROJECT_ROOT

PACKAGES = (
    ("pool/main/g/glslang/glslang-tools_12.0.0-2_amd64.deb",
     "28e8cd493ccc83a7e803c637b5d96536400583730f3a70e7cc1431fa1585f819"),
    ("pool/main/v/vulkan-loader/libvulkan-dev_1.3.239.0-1_amd64.deb",
     "1a3dcf32a47524edfe5eef97bfdb0766fe656f4ae6c5e999291c6a7eb2f07655"),
    ("pool/main/libz/libzstd/zstd_1.5.4+dfsg2-5_amd64.deb",
     "3f6f833ae2fd533a0c9238310aef1148f51a64aa5d5f1278451ddc793d4d6d15"),
)


def activate():
    packages = PROJECT_ROOT / "wsl-packages"
    if not packages.is_dir():
        return
    version = hashlib.sha256("".join(digest for _, digest in PACKAGES).encode()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "orbitals-builder"
    root = cache / ("host-" + version)
    if not root.is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            stage = Path(temp) / "host"
            for name, digest in PACKAGES:
                archive = packages / Path(name).name
                if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Damaged {archive.name}. Extract a fresh Windows Builder ZIP.")
                subprocess.run(["dpkg-deb", "--extract", str(archive), str(stage)], check=True)
            try:
                stage.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
    os.environ["PATH"] = str(root / "usr/bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ["ORBITALS_VULKAN_INCLUDE"] = str(root / "usr/include")
    subprocess.run([str(root / "usr/bin/glslangValidator"), "--version"],
                   check=True, stdout=subprocess.DEVNULL)
