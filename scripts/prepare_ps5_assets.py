#!/usr/bin/env python3
# orbitals-ps5-recomp — Generate PS5 sce_sys/ (param.json, icon0.png, 4K BC7 pic0/pic1.dds) & Orbitals.ini.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generates PS5 Home Screen 4K artwork (exact shadowmount 4-file schema) and default PS5 Orbitals.ini."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from builder.artwork import ArtworkOptions, _fit_cover_image, _overlay_logo
from builder.bc7_dds import generate_ps5_home_dds

TITLE_ID = "PPSA99201"
DEFAULT_SDK = PROJECT_ROOT / "third_party" / "ps5-sdk"


def write_param_json(sce_sys: Path, sdk_root: Path) -> Path:
    kit_param = sdk_root / "kit" / "title" / "sce_sys" / "param.json"
    param = json.loads(kit_param.read_text(encoding="utf-8-sig"))
    param["titleId"] = TITLE_ID
    param["conceptId"] = "99201"
    param["contentId"] = f"UP9000-{TITLE_ID}_00-PS5ORBITALS00001"
    param["attribute3"] = 0x140040
    param.setdefault("kernel", {})["flexibleMemorySize"] = 1073741824  # 1 GiB max PS5 FMEM (leaves 11,712 MiB DMEM)
    param["localizedParameters"] = {
        "defaultLanguage": "en-US",
        "en-US": {"titleName": "Orbitals"},
        "es-MX": {"titleName": "Orbitals"},
        "es-ES": {"titleName": "Orbitals"},
    }
    dst = sce_sys / "param.json"
    dst.write_text(json.dumps(param, indent=2) + "\n", encoding="utf-8")
    return dst


def write_icon0(sce_sys: Path, cover: Path | None, logo: Path | None) -> Path:
    from PIL import Image, ImageDraw  # noqa: PLC0415

    dst = sce_sys / "icon0.png"
    if cover is not None and cover.is_file():
        im = _fit_cover_image(Image.open(cover).convert("RGBA"), 512, 512, fit_mode="cover", zoom=1.0)
        if logo is not None and logo.is_file():
            _overlay_logo(im, Image.open(logo).convert("RGBA"), scale_frac=0.78, offset_x=0.0, offset_y=0.22)
        im.convert("RGB").save(dst, "PNG")
    else:
        im = Image.new("RGB", (512, 512), (10, 14, 28))
        draw = ImageDraw.Draw(im)
        draw.ellipse((96, 96, 416, 416), outline=(240, 185, 65), width=14)
        draw.ellipse((156, 156, 356, 356), outline=(92, 196, 255), width=10)
        im.save(dst, "PNG")
    return dst


def write_orbitals_ini(
    out_path: Path,
    *,
    resolution: str = "1080",
    ue_fps: int = 30,
    framegen: bool = True,
    accept_bottom: bool = True,
    game_language: int | None = None,
) -> Path:
    res_int = int(resolution) if str(resolution).isdigit() else 1080
    disp_res = res_int if res_int in (1440, 2160) else 0
    scene_res = 1080 if res_int >= 1080 else res_int
    text = (
        "; Orbitals PS5-Port (PPSA99201) — PlayStation 5 default configuration\n"
        "docked=1\n"
        f"display_resolution={disp_res}\n"
        "renderer=vulkan\n"
        "button_layout=playstation\n"
        f"button_accept_bottom={int(accept_bottom)}\n"
        f"ue_fps={ue_fps}\n"
        "fps_limit=1\n"
        f"scene_resolution={scene_res}\n"
        f"ps5_framegen={int(framegen)}\n"
        "lsfg=0\n"
        "audio_slowdown=0\n"
        "audio_buffer_ms=auto\n"
        "audio_dialogue_focus=1\n"
        "resolution=1\n"
        "game_dynamic_resolution=0\n"
        "log=0\n"
    )
    if game_language is not None:
        text += f"language={game_language}\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare PS5 sce_sys/ artwork, param.json, and Orbitals.ini.")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "out" / TITLE_ID)
    ap.add_argument("--sdk", type=Path, default=DEFAULT_SDK)
    ap.add_argument("--cover", type=Path, default=None, help="Optional user-supplied cover image (local only, never committed)")
    ap.add_argument("--logo", type=Path, default=None, help="Optional user-supplied logo PNG (local only, never committed)")
    ap.add_argument("--resolution", default="1080", choices=("720", "1080", "1440", "2160"))
    ap.add_argument("--ue-fps", type=int, default=30)
    ap.add_argument("--framegen", type=int, choices=(0, 1), default=1)
    ap.add_argument("--accept-bottom", type=int, choices=(0, 1), default=1)
    ap.add_argument("--game-language", type=int)
    args = ap.parse_args(argv)

    sce_sys = args.out_dir / "sce_sys"
    sce_mod = args.out_dir / "sce_module"
    sce_sys.mkdir(parents=True, exist_ok=True)
    sce_mod.mkdir(parents=True, exist_ok=True)

    shutil.copy2(args.sdk / "kit" / "title" / "sce_module" / "libc.prx", sce_mod / "libc.prx")
    write_param_json(sce_sys, args.sdk)
    write_icon0(sce_sys, args.cover, args.logo)

    if args.cover is not None and args.cover.is_file():
        opts = ArtworkOptions(cover_image=args.cover, logo_image=args.logo, fit_mode="cover", cover_zoom=1.0, logo_scale=1.0)
        written = generate_ps5_home_dds(sce_sys, options=opts)
        for name, p in written.items():
            print(f"[art] {name}: {p} ({p.stat().st_size:,} bytes)")
    # Remove any conflicting pic0.png / pic1.png per Golden Rule 6.1
    for stale in ("pic0.png", "pic1.png"):
        (sce_sys / stale).unlink(missing_ok=True)

    ini_path = write_orbitals_ini(
        args.out_dir / "Orbitals.ini",
        resolution=args.resolution,
        ue_fps=args.ue_fps,
        framegen=bool(args.framegen),
        accept_bottom=bool(args.accept_bottom),
        game_language=args.game_language,
    )
    print(f"[ok] PS5 assets prepared in {args.out_dir} (ini={ini_path.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
