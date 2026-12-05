"""Shared, Qt-free artwork generation task."""
from pathlib import Path
from tempfile import TemporaryDirectory
from builder.artwork import ArtworkOptions, generate_orbitals_artwork
from builder.bc7_dds import generate_ps5_home_dds, _ensure_native_encoder


def generate_artwork(title_dir, cover_image, logo_image=None, *, progress_cb=None, require_native=False):
    def emit(pct, msg):
        if progress_cb is not None:
            progress_cb(pct, msg)
    sce_sys = Path(title_dir) / "sce_sys"
    cover = Path(cover_image)
    logo = Path(logo_image) if logo_image is not None else None
    if not cover.is_file():
        raise FileNotFoundError(f"Cover image not found: {cover}")
    if logo is not None and not logo.is_file():
        raise FileNotFoundError(f"Logo image not found: {logo}")
    if require_native:
        emit(10, "[art] Preparing native BC7 encoder...")
        if _ensure_native_encoder() is None:
            raise RuntimeError("Private Linux BC7 encoder unavailable; check the bundled GCC and cache permissions.")
    opts = ArtworkOptions(cover_image=cover, logo_image=logo)
    sce_sys.mkdir(parents=True, exist_ok=True)
    # Keep existing artwork intact if rendering or encoding fails.
    with TemporaryDirectory(prefix=".artwork-", dir=sce_sys) as folder:
        staging = Path(folder)
        emit(20, "[art] Composing game icon and cover...")
        generate_orbitals_artwork(staging, options=opts)
        emit(45, "[art] Encoding two 4K BC7 DDS backgrounds...")
        generate_ps5_home_dds(staging, options=opts)
        emit(90, "[art] Publishing generated artwork...")
        names = ("icon0.png", "pic0.dds", "pic1.dds")
        for name in names:
            if not (staging / name).is_file() or not (staging / name).stat().st_size:
                raise RuntimeError(f"Missing generated artwork: {name}")
        for name in names:
            (staging / name).replace(sce_sys / name)
        for stale in ("pic0.png", "pic1.png"):
            (sce_sys / stale).unlink(missing_ok=True)
    return sce_sys
