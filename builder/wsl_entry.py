"""Linux worker for the Windows GUI. Requests arrive as JSON over stdin."""

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

from scripts.setup_ps5_sdk import verify_ps5_sdk
from builder import cli
from builder.bundled_sdk import installed_sdk
from builder.wsl_backend import PROGRESS, RESULT


def convert(direction, path):
    if direction == "-u":
        win = PureWindowsPath(path)
        share = win.drive.split(chr(92))
        if len(share) == 4 and share[2].lower() in ("wsl$", "wsl.localhost"):
            if share[3].casefold() != os.environ.get("WSL_DISTRO_NAME", "").casefold():
                raise ValueError(f"Select the SDK and files from the active WSL distribution: {win}")
            return str(PurePosixPath("/", *win.parts[1:]))
    return subprocess.check_output(["wslpath", direction, str(path)], encoding="utf-8").rstrip("\r\n")


def dispatch(action, options):
    if action not in ("check", "build", "artwork"):
        raise ValueError("Unknown WSL operation")
    if "wsl2" not in platform.release().lower() or platform.machine() != "x86_64":
        raise RuntimeError("Select an x86-64 WSL2 distribution for the Linux PS5 SDK.")
    for key in ("sdk_dir", "game_input", "title_dir", "shader_cache_dir", "cover_image", "logo_image"):
        if options.get(key) is not None:
            options[key] = Path(convert("-u", options[key]))
    os.environ["ORBITALS_DESKTOP_OUTPUT"] = str(options["title_dir"].parent)
    # The private image uses its own native Ubuntu packages, not foreign Debian binaries.
    if Path("/etc/orbitals-builder-image").read_text(encoding="ascii").strip() != "orbitals-builder-image-v2":
        raise RuntimeError("Unexpected Linux environment; use the private OrbitalsBuilder image.")
    if action == "artwork":
        from builder.artwork_task import generate_artwork
        def artwork_progress(pct, message):
            print(PROGRESS + json.dumps([pct, message]), flush=True)
        result = generate_artwork(**options, progress_cb=artwork_progress, require_native=True)
        return convert("-w", result)
    required = ("gcc", "g++", "zstd", "tar", "glslangValidator", "spirv-val", "spirv-opt", "dotnet")
    missing = [tool for tool in required if not shutil.which(tool)]
    if missing:
        raise RuntimeError("Offline Linux image is missing: " + ", ".join(missing))
    from PIL import Image  # noqa: F401
    from backports import zstd  # noqa: F401
    runtimes = subprocess.check_output(["dotnet", "--list-runtimes"], text=True)
    if not any(line.startswith("Microsoft.NETCore.App 10.") for line in runtimes.splitlines()):
        raise RuntimeError("Offline Linux image is missing .NET 10 runtime.")
    subprocess.run(["glslangValidator", "--version"], check=True, stdout=subprocess.DEVNULL)
    sdk = options.get("sdk_dir") or installed_sdk()
    if sdk is None:
        raise RuntimeError("Bundled PS5 SDK is missing. Extract the entire release ZIP.")
    options["sdk_dir"] = sdk
    verify_ps5_sdk(sdk)
    if not (shutil.which("glslangValidator") or shutil.which("glslang")):
        raise RuntimeError("Install glslang-tools inside WSL.")
    from scripts.build_nvn_ps5 import verify_vulkan_headers
    vk_root = verify_vulkan_headers(cli.resolve_upstream_root(), sdk)
    os.environ["ORBITALS_VULKAN_INCLUDE"] = str(vk_root)
    print(f"[ok] Compatible Vulkan headers verified: {vk_root}", flush=True)
    if action == "check":
        return cli.collect_readiness(**options)

    def progress(pct, message):
        print(PROGRESS + json.dumps([pct, message]), flush=True)

    # Also unbuffer Python subprocesses launched by the build pipeline.
    os.environ["PYTHONUNBUFFERED"] = "1"
    game = cli.run_full_build(**options, progress_cb=progress)
    return convert("-w", game)


if __name__ == "__main__":
    try:
        result = dispatch(sys.argv[1], json.loads(sys.stdin.readline()))
        print(RESULT + json.dumps(result), flush=True)
    except Exception as exc:
        sys.exit(str(exc))
