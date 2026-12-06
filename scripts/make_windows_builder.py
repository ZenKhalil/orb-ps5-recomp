"""Package the Windows x64 desktop Builder with Pillow and lief==0.17.6."""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from builder import __version__, RELEASE_TAG, bundled_sdk
from scripts.make_appimage import _file_sha256, stage_appdir

APP = "PS5 Orbitals Builder"
LOCK = ROOT / "scripts" / "windows_runtime.lock"
DEFAULT_OUTPUT = ROOT / "out" / f"PS5OrbitalsBuilder-{RELEASE_TAG}-windows-x64-offline.zip"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)


def verified_download(cache: Path, url: str, expected_digest: str) -> Path:
    path = cache / url.rsplit("/", 1)[-1]
    cache.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if _file_sha256(path) != expected_digest:
            raise ValueError(f"Incorrect SHA-256 for cached file {path}. Remove it and retry.")
        return path
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        candidate = Path(temp) / path.name
        with urllib.request.urlopen(url, timeout=60) as response, candidate.open("wb") as target:
            shutil.copyfileobj(response, target)
        if _file_sha256(candidate) != expected_digest:
            raise ValueError(f"Incorrect SHA-256 for download {url}")
        candidate.replace(path)
    return path



def version_resource(language: int, notices: dict) -> bytes:
    import struct

    def align(data):
        return data + bytes((-len(data)) % 4)

    def block(key, value=b"", children=(), text=False):
        name = (key + "\0").encode("utf-16-le")
        value_length = len(value) // 2 if text else len(value)
        data = align(struct.pack("<HHH", 0, value_length, int(text)) + name)
        data += value
        for child in children:
            data = align(data) + child
        return struct.pack("<H", len(data)) + data[2:]

    major, minor, patch = map(int, __version__.split("."))
    ms = (major << 16) | minor
    ls = patch << 16

    fixed = struct.pack(
        "<13I",
        0xFEEF04BD, 0x00010000,
        ms, ls, ms, ls,
        0x3F, 2, 0x00040004,
        1, 0, 0, 0,
    )

    strings = {
        **notices,
        "FileDescription": "PS5 Orbitals Builder",
        "FileVersion": __version__ + ".0",
        "InternalName": "PS5OrbitalsBuilder",
        "OriginalFilename": APP + ".exe",
        "ProductName": "PS5 Orbitals Builder",
        "ProductVersion": __version__,
        "Comments": "Windows Offline Builder desktop preview",
    }

    entries = [
        block(key, (value + "\0").encode("utf-16-le"), text=True)
        for key, value in strings.items()
    ]

    table = block(f"{language:04X}04B0", children=entries, text=True)
    string_info = block("StringFileInfo", children=[table], text=True)
    translation = block("Translation", struct.pack("<HH", language, 1200))
    var_info = block("VarFileInfo", children=[translation], text=True)

    return block("VS_VERSION_INFO", fixed, [string_info, var_info])


def brand_version(binary):
    import lief

    manager = binary.resources_manager
    notices = {}

    for version in manager.version:
        info = version.string_file_info
        if info is not None:
            for table in info.children:
                for entry in table.entries:
                    if entry.key in ("LegalCopyright", "LegalTrademarks"):
                        notices[entry.key] = entry.value

    root = manager.get_node_type(lief.PE.ResourcesManager.TYPE.VERSION)

    if root is None:
        raise RuntimeError("Launcher version resource is missing")

    for directory in list(root.childs):
        for old in list(directory.childs):
            language = old.id
            payload = version_resource(language, notices)
            new = lief.PE.ResourceData(list(payload), 1200)
            new.id = language
            directory.delete_child(language)
            directory.add_child(new)



def write_windows_version(launcher: Path, binary) -> None:
    import ctypes
    from ctypes import wintypes

    notices = {}

    for version in binary.resources_manager.version:
        info = version.string_file_info
        if info is not None:
            for table in info.children:
                for entry in table.entries:
                    if entry.key in ("LegalCopyright", "LegalTrademarks"):
                        notices[entry.key] = entry.value

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    begin = kernel32.BeginUpdateResourceW
    begin.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    begin.restype = wintypes.HANDLE

    update = kernel32.UpdateResourceW
    update.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.WORD,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    update.restype = wintypes.BOOL

    end = kernel32.EndUpdateResourceW
    end.argtypes = [wintypes.HANDLE, wintypes.BOOL]
    end.restype = wintypes.BOOL

    handle = begin(str(launcher.resolve()), False)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        # Replace existing VERSIONINFO resources only.
        # All icons and manifests remain untouched.
        import lief
        root = binary.resources_manager.get_node_type(
            lief.PE.ResourcesManager.TYPE.VERSION
        )

        if root is not None:
            for directory in root.childs:
                for old in directory.childs:
                    if directory.id == 1 and old.id == 0x0409:
                        continue
                    if not update(handle, 16, directory.id,
                                  old.id, None, 0):
                        raise ctypes.WinError(ctypes.get_last_error())

        payload = version_resource(0x0409, notices)
        buffer = ctypes.create_string_buffer(payload)

        if not update(handle, 16, 1, 0x0409,
                      buffer, len(payload)):
            raise ctypes.WinError(ctypes.get_last_error())

    except BaseException:
        end(handle, True)
        raise

    if not end(handle, False):
        raise ctypes.WinError(ctypes.get_last_error())


def brand_launcher(stub: bytes, image_path: Path, launcher: Path) -> None:
    import lief
    from PIL import Image

    binary = lief.PE.parse(stub)
    manager = binary.resources_manager
    # Keep the original group's resource IDs and languages so Explorer finds every size.
    with Image.open(image_path) as source:
        for old, size in zip(list(manager.icons), ICON_SIZES, strict=True):
            image = source.resize((size, size), Image.Resampling.LANCZOS)
            ico = io.BytesIO()
            image.save(ico, format="ICO", sizes=[(size, size)])
            new = lief.PE.ResourceIcon.from_serialization(ico.getvalue())
            new.id, new.lang, new.sublang = old.id, old.lang, old.sublang
            manager.change_icon(old, new)
    if sys.platform == "win32":
        binary.write(str(launcher))
        write_windows_version(launcher, binary)
    else:
        brand_version(binary)
        binary.write(str(launcher))


def write_launcher(folder: Path, distlib: zipfile.ZipFile) -> None:
    launcher = folder / f"{APP}.exe"
    brand_launcher(distlib.read("distlib/w64.exe"), ROOT / "builder/assets/builder-icon.png", launcher)
    # distlib's GUI stub runs the appended zipapp with a relocatable interpreter.
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as entry:
        entry.write(ROOT / "scripts" / "windows_gui.py", "__main__.py")
    with launcher.open("ab") as exe:
        exe.write(b"#!<launcher_dir>\\runtime\\pythonw.exe\n")
        exe.write(payload.getvalue())
    license_path = next(name for name in distlib.namelist() if name.endswith("/licenses/LICENSE.txt"))
    (folder / "distlib-LICENSE.txt").write_bytes(distlib.read(license_path))


def build(cache: Path, output: Path, *, rootfs: Path | None = None,
          rootfs_sha256: Path | None = None, package_manifest: Path | None = None,
          sdk_archive: Path | None = None) -> None:
    # No-rootfs mode is retained only for the existing synthetic packaging tests.
    # The public command-line entry always requires the complete private image.
    digest = None
    if rootfs is not None:
        if rootfs_sha256 is None or package_manifest is None:
            raise ValueError("Rootfs checksum and installed-package manifest are required.")
        digest = rootfs_sha256.read_text(encoding="ascii").split()[0].lower()
        if len(digest) != 64 or _file_sha256(rootfs) != digest:
            raise ValueError("Private WSL rootfs SHA-256 mismatch.")
        if not package_manifest.is_file() or not package_manifest.stat().st_size:
            raise ValueError("Missing installed-package manifest.")
        if sdk_archive is None:
            sdk_archive = verified_download(cache, bundled_sdk.URL, bundled_sdk.DIGEST)
        if _file_sha256(sdk_archive) != bundled_sdk.DIGEST:
            raise ValueError("Bundled SDK SHA-256 mismatch.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        folder = work / APP
        folder.mkdir()
        appdir = stage_appdir(work / "AppDir", bundle_sdk=False, bundle_runtime_lib=False)
        (appdir / "usr" / "share" / "orbitals-ps5-recomp").rename(folder / "project")
        if rootfs is not None:
            project = folder / "project"
            shutil.copyfile(ROOT / "docs/windows-offline-release.md", project / "docs/windows-offline-release.md")
            shutil.copyfile(rootfs, project / "wsl-rootfs.tar")
            (project / "wsl-rootfs.tar.sha256").write_text(digest + "\n", encoding="ascii")
            shutil.copyfile(package_manifest, project / "wsl-rootfs-packages.txt")
            shutil.copyfile(sdk_archive, project / bundled_sdk.ARCHIVE)
        shutil.copyfile(ROOT / "scripts" / "windows_runtime_sources.txt", folder / "RUNTIME-NOTICES.txt")
        runtime = folder / "runtime"
        for line in LOCK.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            digest, url = line.split()
            dependency = verified_download(cache, url, digest)
            with zipfile.ZipFile(dependency) as archive:
                if dependency.name.startswith("distlib-"):
                    write_launcher(folder, archive)
                elif dependency.suffix == ".whl":
                    archive.extractall(runtime / "packages")
                else:
                    archive.extractall(runtime)
        # Isolated mode ignores system Python, the working directory and user site.
        (runtime / "python314._pth").write_bytes(b"python314.zip\r\n.\r\npackages\r\n..\\project\r\n")
        archive = Path(shutil.make_archive(str(work / "release"), "zip", work, APP))
        archive.replace(output)
    Path(str(output) + ".sha256").write_text(
        f"{_file_sha256(output)}  {output.name}\n", encoding="ascii", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "windows-downloads")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rootfs", required=True, type=Path)
    parser.add_argument("--rootfs-sha256", required=True, type=Path)
    parser.add_argument("--package-manifest", required=True, type=Path)
    parser.add_argument("--sdk-archive", type=Path, help="Use an existing verified SDK archive; otherwise download it.")
    args = parser.parse_args()
    build(args.cache, args.out, rootfs=args.rootfs, rootfs_sha256=args.rootfs_sha256,
          package_manifest=args.package_manifest, sdk_archive=args.sdk_archive)
    print(args.out)


if __name__ == "__main__":
    main()
