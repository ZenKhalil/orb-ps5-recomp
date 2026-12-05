# SPDX-License-Identifier: GPL-3.0-or-later
import json

import pytest

from builder import TITLE_ID, cli


@pytest.mark.parametrize("appimage", [False, True])
def test_cli_checks_selected_build_outputs(tmp_path, monkeypatch, capsys, appimage):
    checkout = tmp_path / "source"
    monkeypatch.setattr(cli, "PROJECT_ROOT", checkout)
    if appimage:
        monkeypatch.setenv("ORBITALS_APPIMAGE_ROOT", str(checkout))
    else:
        monkeypatch.delenv("ORBITALS_APPIMAGE_ROOT", raising=False)
    title = tmp_path / "output" / TITLE_ID
    shaders = tmp_path / "separate shader cache"
    build = title.parent / "_work" if appimage else checkout / "build"
    paths = {
        "runtime": build / "runtime_ps5/liborbitals_rt_ps5.a",
        "nvn": build / "nvn_ps5/libnvn_ps5.a",
        "code": build / "game_obj_ps5/liborbitals_code_ps5.a",
        "shaders": shaders / "orbitals_shaders.pack",
        "eboot": title / "eboot.bin",
    }
    args = ["--check", "--json", "--title-dir", str(title), "--shader-cache-dir", str(shaders)]
    for exists in (False, True):
        if exists:
            for path in paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        assert cli.main(args) == 0
        report = json.loads(capsys.readouterr().out)
        for key, path in paths.items():
            assert report[key] == {"ok": exists, "path": str(path)}


def test_cli_checks_shader_pack_supplied_as_a_file(tmp_path, capsys):
    pack = tmp_path / "custom.pack"
    pack.touch()
    assert cli.main(["--check", "--json", "--shader-cache-dir", str(pack)]) == 0
    assert json.loads(capsys.readouterr().out)["shaders"] == {"ok": True, "path": str(pack)}


def test_verify_kit_follows_gui_output_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    from builder.gui import PS5OrbitalsBuilderWindow

    app = qt.QApplication.instance() or qt.QApplication([])
    window = PS5OrbitalsBuilderWindow(lang="en", auto_connect_modal=False)
    import sys

    if sys.platform == "win32":
        from builder import wsl_backend

        def invoke(action, options, progress=None, cancel_file=None):
            assert action == "check"
            assert options["title_dir"] == window._bundle_paths()[0]
            assert options["shader_cache_dir"] == window._bundle_paths()[1]
            return cli.collect_readiness(**options)

        monkeypatch.setattr(wsl_backend, "_invoke", invoke)

    built = tmp_path / "completed output"
    for path in (built / TITLE_ID / "eboot.bin", built / "shader_cache/orbitals_shaders.pack"):
        path.parent.mkdir(parents=True)
        path.touch()
    try:
        for directory, status in ((built, "[BUILT"), (tmp_path / "empty output", "[NOT BUILT")):
            window.out_edit.setText(str(directory))
            window.log_box.clear()
            window.btn_verify.click()
            _wait_for_verification(window)
            lines = window.log_box.toPlainText().splitlines()
            for filename in ("eboot.bin", "orbitals_shaders.pack"):
                assert any(line.strip().startswith(status) and filename in line for line in lines)
    finally:
        window.close()
        app.processEvents()


def test_installed_desktop_uses_writable_output(tmp_path, monkeypatch):
    output = tmp_path / "User Data"
    monkeypatch.setenv("ORBITALS_DESKTOP_OUTPUT", str(output))
    monkeypatch.delenv("ORBITALS_APPIMAGE_ROOT", raising=False)
    assert cli.default_title_dir() == output / TITLE_ID
    assert cli.default_shaders_dir() == output / "shader_cache"
    selected = tmp_path / "External Drive" / TITLE_ID
    assert cli._build_work_root(selected) == selected.parent / "_work"
    report = cli.collect_readiness(selected)
    assert report["code"]["path"] == str(selected.parent / "_work/game_obj_ps5/liborbitals_code_ps5.a")


@pytest.mark.parametrize("host", ["linux", "darwin", "win32"])
def test_linux_compiler_matches_host_before_extracting(host, tmp_path, monkeypatch):
    kit = tmp_path / "My SDK"
    for filename in ("kit/kit.json", "tools/bin/clang", "tools/bin/ld.lld", "tools/bin/ps5-native-tool"):
        item = kit / filename
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(b"\x7fELF")
    from types import SimpleNamespace

    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform=host))
    status = cli.collect_readiness(sdk_dir=kit)
    assert status["sdk"]["path"] == str(kit)
    assert status["sdk"]["ok"] == (host == "linux")
    if host != "linux":
        assert "Linux" in cli.format_readiness(status, "es")
        with pytest.raises(RuntimeError, match="Linux compiler"):
            cli.run_full_build(sdk_dir=kit, game_dir=tmp_path / "missing", title_dir=tmp_path / "out")


def test_offline_startup_sdk_picker_and_small_window(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.delenv("ORBITALS_PS5_SDK_SRC", raising=False)
    qt = pytest.importorskip("PyQt6.QtWidgets")
    core = pytest.importorskip("PyQt6.QtCore")
    from builder import gui

    app = qt.QApplication.instance() or qt.QApplication([])
    settings = core.QSettings(str(tmp_path / "builder.ini"), core.QSettings.Format.IniFormat)
    original_settings = core.QSettings
    monkeypatch.setattr(core, "QSettings", lambda *args: settings)
    cls = gui._get_window_cls()
    monkeypatch.setattr(core, "QSettings", original_settings)
    dialogs = []
    monkeypatch.setattr(cls, "_open_connect_dialog", lambda self: dialogs.append("connect"))
    sdk = tmp_path / "SDK folder"
    sdk.mkdir()
    monkeypatch.setattr(qt.QFileDialog, "getExistingDirectory", lambda *args: str(sdk))
    monkeypatch.setattr(cls, "screen", lambda self: None)
    monkeypatch.setattr(qt.QApplication, "primaryScreen", lambda: None)
    window = cls()
    assert window.size() == core.QSize(1024, 680)
    try:
        window.show()
        window.resize(800, 550)
        loop = core.QEventLoop()
        core.QTimer.singleShot(240, loop.quit)
        loop.exec()
        assert dialogs == []
        assert window.action_bar.direction() == qt.QBoxLayout.Direction.TopToBottom
        window.btn_sdk.click()
        assert window._selected_sdk() == sdk
        assert settings.value("sdkDirectory") == str(sdk)
        captured = []

        def check(*paths, sdk_dir):
            captured.append(sdk_dir)
            return cli.collect_readiness(*paths, sdk_dir=sdk_dir)

        import sys

        if sys.platform == "win32":
            from builder import wsl_backend

            def invoke(action, options, progress=None, cancel_file=None):
                assert action == "check"
                return check(
                    options["title_dir"],
                    options["shader_cache_dir"],
                    sdk_dir=options["sdk_dir"],
                )

            monkeypatch.setattr(wsl_backend, "_invoke", invoke)
        else:
            monkeypatch.setattr(gui, "collect_readiness", check)

        window.btn_verify.click()
        _wait_for_verification(window)
        assert captured == [sdk]
        window.resize(1280, 780)
        app.processEvents()
        assert window.action_bar.direction() == qt.QBoxLayout.Direction.LeftToRight
        reopened = cls()
        assert reopened._selected_sdk() == sdk
        reopened.close()
    finally:
        window.close()
        app.processEvents()


def _wait_for_verification(window):
    import time
    from PyQt6.QtTest import QTest

    deadline = time.monotonic() + 10
    while window._is_busy():
        if time.monotonic() >= deadline:
            raise AssertionError("Verify Kit worker timed out")
        QTest.qWait(20)

    assert "[err]" not in window.log_box.toPlainText()
