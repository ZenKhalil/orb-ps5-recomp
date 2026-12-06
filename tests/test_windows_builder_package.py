import hashlib
import io
import sys
import zipfile
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import make_windows_builder as package
from scripts import windows_gui


def test_pack_verified_dependencies_offline(tmp_path, monkeypatch):
    publisher = tmp_path / "publisher"
    publisher.mkdir()
    fixtures = {
        "distlib-test.whl": {"distlib/w64.exe": b"MZstub", "distlib.dist-info/licenses/LICENSE.txt": b"notice"},
        "python-embed.zip": {"pythonw.exe": b"MZpython", "python314._pth": b"original", "LICENSE.txt": b"PSF"},
        "qt-test.whl": {"PyQt6/Qt6/plugins/platforms/qwindows.dll": b"Qt", "qt.dist-info/LICENSE": b"LGPL"},
    }
    manifest = tmp_path / "lock"
    lines = []
    for name, members in fixtures.items():
        file = publisher / name
        with zipfile.ZipFile(file, "w") as archive:
            for entry, payload in members.items():
                archive.writestr(entry, payload)
        lines.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()} {file.as_uri()}")
    manifest.write_text("\n".join(lines))
    monkeypatch.setattr(package, "LOCK", manifest)

    def stage(path, *, bundle_sdk, bundle_runtime_lib):
        assert not bundle_sdk and not bundle_runtime_lib
        source = path / "usr/share/orbitals-ps5-recomp"
        source.mkdir(parents=True)
        (source / "NOTICE.txt").write_text("project notice")
        return path

    monkeypatch.setattr(package, "stage_appdir", stage)
    monkeypatch.setattr(package, "brand_launcher", lambda stub, image, dest: dest.write_bytes(stub))
    cache, output = tmp_path / "cache", tmp_path / "release.zip"
    package.build(cache, output)
    # A cached build succeeds even after the publisher files disappear.
    for file in publisher.iterdir():
        file.unlink()
    (cache / "stray.keys").write_bytes(b"private")
    package.build(cache, output)
    prefix = f"{package.APP}/"
    with zipfile.ZipFile(output) as bundle:
        assert not any(name.endswith(".keys") for name in bundle.namelist())
        assert bundle.read(prefix + "project/NOTICE.txt") == b"project notice"
        assert bundle.read(prefix + "runtime/LICENSE.txt") == b"PSF"
        assert bundle.read(prefix + "distlib-LICENSE.txt") == b"notice"
        assert bundle.read(prefix + "runtime/packages/qt.dist-info/LICENSE") == b"LGPL"
        assert bundle.read(prefix + "runtime/packages/PyQt6/Qt6/plugins/platforms/qwindows.dll") == b"Qt"
        assert bundle.read(prefix + "runtime/python314._pth").splitlines() == [
            b"python314.zip", b".", b"packages", b"..\\project",
        ]
        exe = bundle.read(prefix + package.APP + ".exe")
        stub = b"MZstub#!<launcher_dir>\\runtime\\pythonw.exe\n"
        assert exe.startswith(stub)
        with zipfile.ZipFile(io.BytesIO(exe[len(stub):])) as entry:
            assert entry.read("__main__.py") == (package.ROOT / "scripts/windows_gui.py").read_bytes()

    previous = output.read_bytes()
    expected = f"{hashlib.sha256(previous).hexdigest()}  {output.name}\n"
    assert Path(str(output) + ".sha256").read_bytes() == expected.encode("ascii")
    (cache / "qt-test.whl").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        package.build(cache, output)
    assert output.read_bytes() == previous


def test_unverified_download_never_enters_cache(tmp_path: Path):
    file = tmp_path / "download.zip"
    file.write_bytes(b"bad")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA-256"):
        package.verified_download(cache, file.as_uri(), "0" * 64)
    assert list(cache.iterdir()) == []


def test_explorer_icon_resources_match_the_master(tmp_path):
    lief = pytest.importorskip("lief")
    from PIL import Image

    distlib = pytest.importorskip("pip._vendor.distlib")
    stub = files(distlib).joinpath("w64.exe").read_bytes()
    exe = tmp_path / "Builder.exe"
    master = package.ROOT / "builder/assets/builder-icon.png"
    package.brand_launcher(stub, master, exe)
    pe = lief.PE.parse(str(exe))
    icons = list(pe.resources_manager.icons)
    assert len(icons) == len(package.ICON_SIZES)
    assert pe.resources_manager.has_manifest and pe.resources_manager.has_version
    with Image.open(master) as image:
        for size, icon in zip(package.ICON_SIZES, icons, strict=True):
            assert (icon.width or 256, icon.height or 256) == (size, size)
            with Image.open(io.BytesIO(bytes(icon.pixels))) as embedded:
                target = image.resize((size, size), Image.Resampling.LANCZOS)
                assert embedded.convert("RGBA").tobytes() == target.convert("RGBA").tobytes()


@pytest.mark.parametrize("error,show_extraction_hint", [(ValueError("invalid setting"), False),
                                                         (ModuleNotFoundError("missing Qt"), True)])
def test_startup_error_includes_diagnostic(tmp_path, monkeypatch, error, show_extraction_hint):
    shell, user = Mock(), Mock()
    monkeypatch.setattr(windows_gui.ctypes, "windll", SimpleNamespace(shell32=shell, user32=user), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("ORBITALS_DESKTOP_OUTPUT", raising=False)
    monkeypatch.setitem(sys.modules, "builder.gui", SimpleNamespace(main=Mock(side_effect=error)))
    assert windows_gui.main() == 1
    shell.SetCurrentProcessExplicitAppUserModelID.assert_called_once_with("PS5Orbitals.Builder.Desktop")
    message = user.MessageBoxW.call_args.args[1]
    log = tmp_path / package.APP / "startup-error.log"
    assert str(error) in message and str(log) in message
    assert str(error) in log.read_text(encoding="utf-8")
    assert ("Extract the entire ZIP" in message) == show_extraction_hint


@pytest.mark.skipif(sys.platform != "win32", reason="Windows executable version properties")
def test_explorer_version_matches_builder(tmp_path):
    import json
    import subprocess
    from builder import __version__

    pytest.importorskip("lief")
    distlib = pytest.importorskip("pip._vendor.distlib")

    stub = files(distlib).joinpath("w64.exe").read_bytes()
    exe = tmp_path / "Builder.exe"

    package.brand_launcher(
        stub,
        package.ROOT / "builder/assets/builder-icon.png",
        exe,
    )

    command = (
        "(Get-Item -LiteralPath '"
        + str(exe).replace("'", "''")
        + "').VersionInfo | Select-Object FileVersion, ProductVersion, "
        "ProductName, FileDescription, OriginalFilename | ConvertTo-Json -Compress"
    )

    result = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", command],
        text=True,
    )

    info = json.loads(result)

    assert info["FileVersion"] == __version__ + ".0"
    assert info["ProductVersion"] == __version__
    assert info["ProductName"] == package.APP
    assert info["FileDescription"] == package.APP
    assert info["OriginalFilename"] == package.APP + ".exe"
