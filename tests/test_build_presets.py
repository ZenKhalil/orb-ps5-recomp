# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import pytest

from builder import cli
from scripts import prepare_ps5_assets as assets


@pytest.mark.parametrize("args,expected", [([], 30), (["--ue-fps", "60"], 60)])
def test_cli_build_uses_the_desktop_rate_unless_overridden(tmp_path, monkeypatch, args, expected):
    builds = []

    def build(**options):
        builds.append(options)
        return options["game_dir"]

    monkeypatch.setattr(cli, "run_full_build", build)
    assert cli.main(["--build", "--game-dir", str(tmp_path), *args]) == 0
    assert len(builds) == 1
    assert builds[0]["ue_fps"] == expected


@pytest.mark.parametrize(
    ("framegen", "layout", "language", "expected_language"),
    [("1", "playstation", "Español (es-419)", "14"), ("0", "playstation_jp", "日本語", "0")],
)
def test_build_writes_selected_presets_before_packaging(tmp_path, monkeypatch, framegen, layout, language, expected_language):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    from builder.gui import PS5OrbitalsBuilderWindow

    sdk = tmp_path / "sdk"
    title_template = sdk / "kit" / "title"
    (title_template / "sce_module").mkdir(parents=True)
    (title_template / "sce_module" / "libc.prx").touch()
    (title_template / "sce_sys").mkdir()
    (title_template / "sce_sys" / "param.json").write_text("{}")
    monkeypatch.setattr(cli, "resolve_sdk_dir", lambda: sdk)
    monkeypatch.setattr(cli, "_is_valid_sdk", lambda _path: True)
    monkeypatch.setattr(cli, "_is_valid_upstream", lambda _path: True)
    (tmp_path / "game" / "romfs").mkdir(parents=True)
    picture = tmp_path / "cover.png"
    picture.touch()
    monkeypatch.setattr(assets, "write_icon0", lambda *args: None)
    monkeypatch.setattr(assets, "generate_ps5_home_dds", lambda *args, **kwargs: {})

    def run(cmd, *, check):
        if Path(cmd[1]).name == "prepare_ps5_assets.py":
            assert assets.main(cmd[2:]) == 0

    settings = {}

    def package(title_dir, **kwargs):
        for line in (title_dir / "Orbitals.ini").read_text().splitlines():
            if line and not line.startswith(";"):
                key, value = line.split("=", 1)
                settings[key] = value

    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(cli, "build_ffpkg", package)

    import sys
    if sys.platform == "win32":
        from builder import wsl_backend

        def invoke(action, options, progress=None, cancel_file=None):
            assert action == "build"
            assert options["ue_fps"] == 30
            assert options["framegen"] == (framegen == "1")
            assert options["accept_bottom"] == (layout == "playstation")
            assert options["game_language"] == int(expected_language)
            assert options["pack_ffpkg"] is True
            assert cancel_file is not None
            return str(cli.run_full_build(
                **options, progress_cb=progress
            ))

        monkeypatch.setattr(wsl_backend, "_invoke", invoke)
    app = widgets.QApplication.instance() or widgets.QApplication([])
    window = PS5OrbitalsBuilderWindow(lang="en", auto_connect_modal=False)
    try:
        window.sdk_edit.setText(str(sdk))
        window.game_edit.setText(str(tmp_path / "game"))
        window.out_edit.setText(str(tmp_path / "output"))
        window.cover_edit.setText(str(picture))
        window.logo_edit.setText(str(picture))
        window.chk_pretranslate.setChecked(False)
        window.chk_ffpkg.setChecked(True)
        window.fg_combo.setCurrentIndex(window.fg_combo.findData(framegen))
        window.layout_combo.setCurrentIndex(window.layout_combo.findData(layout))
        window.lang_game_combo.setCurrentIndex(window.lang_game_combo.findText(language))
        window.btn_build.click()
        assert window._worker.wait(3000)
        app.processEvents()
        assert settings["ps5_framegen"] == framegen
        assert settings["ue_fps"] == "30"
        assert settings["button_layout"] == "playstation"
        assert settings["button_accept_bottom"] == ("1" if layout == "playstation" else "0")
        assert settings["language"] == expected_language
    finally:
        window.close()


def test_asset_defaults_without_desktop_presets(tmp_path):
    ini = assets.write_orbitals_ini(tmp_path / "Orbitals.ini").read_text().splitlines()
    assert "ue_fps=30" in ini
    assert "ps5_framegen=1" in ini
    assert "button_accept_bottom=1" in ini
    assert not any(line.startswith("language=") for line in ini)
