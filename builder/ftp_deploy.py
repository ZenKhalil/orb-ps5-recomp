# orbitals-ps5-recomp — Full, save-safe, incremental PS5 FTP deployer for PPSA99201.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Safe incremental FTP deployer for the full Orbitals PS5-Port bundle."""

from __future__ import annotations

import ftplib
import posixpath
import re
import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from builder import PROJECT_ROOT, REMOTE_DATA_ROOT, REMOTE_TITLE_ROOT, TITLE_ID, bundled_pipeline_seed
from builder.game_source import EXEFS_REQUIRED

DEFAULT_TITLE_DIR = PROJECT_ROOT / "out" / TITLE_ID
DEFAULT_SHADER_CACHE_DIR = PROJECT_ROOT / "build" / "shader_cache"

ALWAYS_UPLOAD_NAMES: frozenset[str] = frozenset(
    {
        "Orbitals.ini",
        "param.json",
        "manifest.tsv",
        "pipeline_seed.tsv",
    }
)
SIZE_SKIP_MIN_BYTES = 65536  # 64 KiB

SUPPORTED_STORAGE_ROOTS: tuple[str, ...] = (
    "/data",
    "/mnt/ext1",
    "/mnt/usb0",
    "/mnt/usb1",
    "/mnt/usb2",
)

TITLE_ARTWORK_NAMES = ("icon0.png", "pic0.dds", "pic1.dds")
TITLE_ARTWORK_PATHS = frozenset(
    f"{root}/homebrew/{TITLE_ID}/sce_sys/{name}"
    for root in SUPPORTED_STORAGE_ROOTS
    for name in TITLE_ARTWORK_NAMES
)

ALLOWED_REMOTE_PREFIXES: tuple[str, ...] = tuple(
    p
    for root in SUPPORTED_STORAGE_ROOTS
    for p in (
        f"{root}/homebrew/{TITLE_ID}",
        f"{root}/homebrew/{TITLE_ID}.ffpkg",
        f"{root}/orbitals-ps5",
    )
)

# The entry table maps offsets for the deployed executable. Rebuilding can change
# either file without changing its length.
RUNTIME_BUILD_PATHS = frozenset(
    path
    for root in SUPPORTED_STORAGE_ROOTS
    for path in (
        f"{root}/homebrew/{TITLE_ID}/eboot.bin",
        f"{root}/orbitals-ps5/Orbitals_data/ent_table.bin",
    )
)

PROTECTED_SAVE_PREFIX = f"{REMOTE_DATA_ROOT}/saves"
PROTECTED_SAVE_PREFIXES: tuple[str, ...] = tuple(f"{root}/orbitals-ps5/saves" for root in SUPPORTED_STORAGE_ROOTS)


# nxloader loads the optional subsdk0 through subsdk9 alongside the required ExeFS files.
_EXEFS_BOOT_FILES = (*EXEFS_REQUIRED, *(f"subsdk{i}" for i in range(10)))

# Same-size rebuilds of these artifacts must replace the installed file as a unit.
STAGED_UPLOAD_PATHS = frozenset(
    f"{root}/orbitals-ps5/{member}"
    for root in SUPPORTED_STORAGE_ROOTS
    for member in (
        "Orbitals_data/romfs.bin",
        "Orbitals_nvn/cache/orbitals_shaders.pack",
        *(f"Orbitals_data/exefs/{name}" for name in _EXEFS_BOOT_FILES),
    )
)


@dataclass(frozen=True)
class PS5StorageTarget:
    """Detected PS5 storage mount point (Internal SSD, M.2 NVMe, or USB)."""

    root: str
    kind: str  # "internal" | "m2" | "usb"
    label_en: str
    label_es: str

    @property
    def title_root(self) -> str:
        return f"{self.root}/homebrew/{TITLE_ID}"

    @property
    def data_root(self) -> str:
        return f"{self.root}/orbitals-ps5"

    def label(self, lang: str = "en") -> str:
        return self.label_es if lang == "es" else self.label_en


def default_storage_targets() -> list[PS5StorageTarget]:
    """Return the built-in internal SSD target used when offline."""
    return [
        PS5StorageTarget(
            root="/data",
            kind="internal",
            label_en="Internal SSD (/data) — default PS5 storage",
            label_es="SSD Interno (/data) — almacenamiento PS5 por defecto",
        )
    ]


def detect_ps5_storage(
    host: str,
    port: int = 2121,
    *,
    timeout: float = 8.0,
    ftp_factory: Callable[[], Any] | None = None,
) -> list[PS5StorageTarget]:
    """Connect to PS5 ftpsrv and probe Internal SSD, M.2 NVMe (/mnt/ext1), and USB drives."""
    if not host or not host.strip():
        raise ValueError("PS5 IP / host is required")
    factory = ftp_factory or ftplib.FTP
    ftp = factory()
    ftp.connect(host.strip(), int(port), timeout=timeout)
    targets: list[PS5StorageTarget] = []
    try:
        ftp.login()
        ftp.set_pasv(True)
        candidates = (
            (
                "/data",
                "internal",
                "Internal SSD (/data) — default PS5 storage",
                "SSD Interno (/data) — almacenamiento PS5 por defecto",
            ),
            (
                "/mnt/ext1",
                "m2",
                "M.2 NVMe SSD (/mnt/ext1) — survives PS5 format",
                "SSD M.2 NVMe (/mnt/ext1) — sobrevive formateo PS5",
            ),
            (
                "/mnt/usb0",
                "usb",
                "USB Drive 0 (/mnt/usb0) — external USB",
                "Unidad USB 0 (/mnt/usb0) — USB externo",
            ),
            (
                "/mnt/usb1",
                "usb",
                "USB Drive 1 (/mnt/usb1) — external USB",
                "Unidad USB 1 (/mnt/usb1) — USB externo",
            ),
            (
                "/mnt/usb2",
                "usb",
                "USB Drive 2 (/mnt/usb2) — external USB",
                "Unidad USB 2 (/mnt/usb2) — USB externo",
            ),
        )
        for root, kind, en, es in candidates:
            if root == "/data":
                targets.append(PS5StorageTarget(root=root, kind=kind, label_en=en, label_es=es))
                continue
            try:
                ftp.cwd(root)
                targets.append(PS5StorageTarget(root=root, kind=kind, label_en=en, label_es=es))
            except Exception:
                continue
    finally:
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass
    return targets or default_storage_targets()

PLANNED_REMOTE_DIRS: tuple[str, ...] = (
    REMOTE_DATA_ROOT,
    f"{REMOTE_DATA_ROOT}/logs",
    f"{REMOTE_DATA_ROOT}/Orbitals_data",
    f"{REMOTE_DATA_ROOT}/Orbitals_nvn",
    f"{REMOTE_DATA_ROOT}/Orbitals_nvn/cache",
    f"{REMOTE_DATA_ROOT}/Orbitals_nvn/vk",
    PROTECTED_SAVE_PREFIX,
    REMOTE_TITLE_ROOT,
    f"{REMOTE_TITLE_ROOT}/sce_module",
    f"{REMOTE_TITLE_ROOT}/sce_sys",
)


def _always_upload(remote_path: str) -> bool:
    # Fixed-size BC7 artwork and paired runtime binaries must always refresh on incremental deploy.
    return (
        remote_path in TITLE_ARTWORK_PATHS
        or remote_path in RUNTIME_BUILD_PATHS
        or posixpath.basename(remote_path) in ALWAYS_UPLOAD_NAMES
    )


def _is_deferred_romfs_module(local: Path, remote: str, data_dir: str, size: int) -> bool:
    # Match the candidate checks in nxloader.romfs_nros without reading the whole module.
    if (
        size > 256 << 20
        or not remote.lower().endswith(".nro")
        or not remote.startswith(f"{data_dir}/romfs/")
    ):
        return False
    with local.open("rb") as source:
        source.seek(0x10)
        return source.read(4) == b"NRO0"


def should_skip_by_size(
    remote_path: str,
    local_size: int,
    remote_size: int | None,
    *,
    force: bool = False,
) -> bool:
    """Return True if *remote_path* may be skipped by matching FTP SIZE.

    Small files (<= 64 KiB) and the mutable files in ALWAYS_UPLOAD_NAMES
    are always uploaded, even when their size matches.
    """
    if force or remote_size is None:
        return False
    if local_size <= SIZE_SKIP_MIN_BYTES or remote_path in STAGED_UPLOAD_PATHS:
        return False
    if _always_upload(remote_path):
        return False
    return remote_size == local_size


class ProtectedSavePathError(PermissionError, ValueError):
    """Raised when an operation attempts to write or delete inside /data/orbitals-ps5/saves/."""


@dataclass
class DeployResult:
    """Summary returned by :func:`deploy_full_title`."""

    uploaded: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    dirs: list[str] = field(default_factory=list)
    dry_run: bool = False


def assert_safe_remote(remote_path: str) -> str:
    """Validate and normalize *remote_path*, restricting it to Orbitals PS5 prefixes."""
    if not isinstance(remote_path, str) or not remote_path:
        raise ValueError(f"Unsafe empty remote path: {remote_path!r}")
    if "\\" in remote_path:
        raise ValueError(f"Backslashes are not allowed in remote path: {remote_path!r}")
    if "\x00" in remote_path or any(ord(ch) < 32 or ord(ch) == 127 for ch in remote_path):
        raise ValueError(f"Control characters are not allowed in remote path: {remote_path!r}")
    if not remote_path.startswith("/"):
        raise ValueError(f"Remote path must be absolute: {remote_path!r}")

    segments = remote_path.split("/")
    if any(seg in (".", "..") for seg in segments):
        raise ValueError(f"Dot traversal segments are not allowed in remote path: {remote_path!r}")

    norm = posixpath.normpath(remote_path)
    # A staged package sits beside the final file under homebrew.
    title, marker, suffix = norm.partition(".ffpkg.")
    if (
        marker
        and f"{title}.ffpkg" in ALLOWED_REMOTE_PREFIXES
        and re.fullmatch(r"[0-9a-f]{32}\.part", suffix)
    ):
        return norm
    if not any(norm == prefix or norm.startswith(prefix + "/") for prefix in ALLOWED_REMOTE_PREFIXES):
        raise ValueError(
            f"Remote path {norm!r} is outside allowed prefixes {ALLOWED_REMOTE_PREFIXES}"
        )
    return norm


def is_protected_save_path(remote_path: str) -> bool:
    """Return True if *remote_path* targets any ``<root>/orbitals-ps5/saves`` directory."""
    norm = assert_safe_remote(remote_path)
    return any(norm == p or norm.startswith(p + "/") for p in PROTECTED_SAVE_PREFIXES)


def _assert_writable_remote(remote_path: str) -> str:
    norm = assert_safe_remote(remote_path)
    if is_protected_save_path(norm):
        raise ProtectedSavePathError(
            f"Refusing to write or delete under protected save directory: {norm!r}"
        )
    return norm


def _matching_prefix(norm_path: str) -> str:
    for prefix in ALLOWED_REMOTE_PREFIXES:
        if norm_path == prefix or norm_path.startswith(prefix + "/"):
            return prefix
    raise ValueError(f"Remote path {norm_path!r} does not match allowed prefixes")


class DkbFullFtpDeployer:
    """Passive, save-safe, incremental FTP client confined to Orbitals PS5 paths."""

    def __init__(
        self,
        host: str,
        port: int = 2121,
        timeout: float = 60.0,
        ftp_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._ftp_factory: Callable[[], Any] = ftp_factory or ftplib.FTP
        self._ftp: Any | None = None

    def connect(self) -> None:
        if self._ftp is not None:
            return
        ftp = self._ftp_factory()
        ftp.connect(self.host, self.port, timeout=self.timeout)
        try:
            ftp.login()
            ftp.set_pasv(True)
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass
            raise
        self._ftp = ftp

    def __enter__(self) -> DkbFullFtpDeployer:
        self.connect()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _require_ftp(self) -> Any:
        if self._ftp is None:
            raise RuntimeError("FTP connection is not open")
        return self._ftp

    def mkdir_p(self, remote_dir: str) -> None:
        """Create *remote_dir* starting from its allowed prefix without touching parent dirs."""
        norm = assert_safe_remote(remote_dir)
        if norm.startswith(PROTECTED_SAVE_PREFIX + "/"):
            raise ProtectedSavePathError(
                f"Refusing to create subdirectories inside protected save path: {norm!r}"
            )
        prefix = _matching_prefix(norm)
        ftp = self._require_ftp()

        targets = [prefix]
        rel = norm[len(prefix) :].strip("/")
        if rel:
            cur = prefix
            for part in rel.split("/"):
                cur = f"{cur}/{part}"
                targets.append(cur)

        for target in targets:
            safe_target = assert_safe_remote(target)
            try:
                ftp.mkd(safe_target)
            except ftplib.error_perm as mkd_exc:
                try:
                    ftp.cwd(safe_target)
                except ftplib.error_perm:
                    raise mkd_exc

    def chmod_777(self, remote_path: str) -> None:
        safe = assert_safe_remote(remote_path)
        if safe.startswith(PROTECTED_SAVE_PREFIX + "/"):
            raise ProtectedSavePathError(
                f"Refusing to chmod inside protected save directory: {safe!r}"
            )
        ftp = self._require_ftp()
        try:
            ftp.sendcmd(f"SITE CHMOD 777 {safe}")
        except ftplib.error_perm:
            pass

    def size_if_exists(self, remote_path: str) -> int | None:
        """Query remote file size via FTP ``SIZE``; return ``None`` if absent or unsupported."""
        safe = assert_safe_remote(remote_path)
        ftp = self._require_ftp()
        try:
            if hasattr(ftp, "size"):
                res = ftp.size(safe)
                return int(res) if res is not None else None
            resp = ftp.sendcmd(f"SIZE {safe}")
            parts = str(resp).split()
            if parts and parts[0] == "213" and len(parts) >= 2:
                return int(parts[1])
        except (ftplib.error_perm, ftplib.error_reply, ValueError, OSError):
            return None
        return None

    def delete_quiet(self, remote_path: str) -> None:
        safe = _assert_writable_remote(remote_path)
        ftp = self._require_ftp()
        try:
            ftp.delete(safe)
        except ftplib.error_perm:
            pass
        except ftplib.error_reply as exc:
            if not str(exc).startswith("226"):
                raise

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        blocksize: int = 512 * 1024,
    ) -> str:
        safe = _assert_writable_remote(remote_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing local artifact: {local_path}")
        ftp = self._require_ftp()

        self.delete_quiet(safe)
        with local_path.open("rb") as fp:
            ftp.storbinary(f"STOR {safe}", fp, blocksize=blocksize)
        self.chmod_777(safe)
        return safe

    def upload_staged(self, source: Path, remote: str) -> str:
        remote = _assert_writable_remote(remote)
        expected = source.stat().st_size
        if expected == 0:
            raise ValueError(f"Empty deployment artifact: {source}")
        temporary = f"{remote}.{uuid.uuid4().hex}.part"
        try:
            self.upload_file(source, temporary)
            received = self.size_if_exists(temporary)
            if source.stat().st_size != expected or (received is not None and received != expected):
                raise OSError(f"FTP transfer size mismatch: {remote}")
            self._require_ftp().rename(temporary, remote)
        except BaseException:
            with suppress(*ftplib.all_errors):
                self.delete_quiet(temporary)
            raise
        return remote

    def check_loose_romfs_destination(self, data_dir: str) -> None:
        # Some ftpsrv versions report size zero for a missing file. List the
        # directory instead, from CWD because ftpsrv's MLSD ignores its argument.
        self.mkdir_p(data_dir)
        ftp = self._require_ftp()
        ftp.cwd(data_dir)
        lines: list[str] = []
        try:
            ftp.retrlines("MLSD", lines.append)
            names = [entry.partition(" ")[2] for entry in lines]
        except ftplib.error_perm as exc:
            if not str(exc).startswith(("500", "501", "502", "504")):
                raise
            names = []
            ftp.retrlines("NLST", names.append)
        if any(posixpath.basename(name) == "romfs.bin" for name in names):
            raise ValueError(f"Move {data_dir}/romfs.bin aside before deploying loose RomFS files; "
                             "the game opens the image first.")

    def close(self) -> None:
        if self._ftp is None:
            return
        ftp = self._ftp
        self._ftp = None
        try:
            ftp.quit()
        except Exception:
            try:
                ftp.close()
            except Exception:
                pass


def _collect_tree_uploads(
    local_root: Path,
    remote_root: str,
) -> tuple[list[str], list[tuple[Path, str]]]:
    """Collect subdirectories and file upload pairs under *local_root*."""
    if not local_root.is_dir():
        return [], []
    extra_dirs: list[str] = []
    uploads: list[tuple[Path, str]] = []
    seen_dirs: set[str] = set()
    for path in sorted(local_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(local_root).as_posix()
        remote_file = _assert_writable_remote(f"{remote_root}/{rel}")
        remote_parent = posixpath.dirname(remote_file)
        if remote_parent not in seen_dirs:
            seen_dirs.add(remote_parent)
            extra_dirs.append(remote_parent)
        uploads.append((path, remote_file))
    return extra_dirs, uploads


def _build_full_upload_plan(
    title_dir: Path,
    *,
    orbitals_ini: Path | None = None,
    shader_cache_dir: Path | None = None,
    game_dir: Path | None = None,
    include_shaders: bool = False,
    include_ini: bool = True,
    include_romfs: bool = True,
    storage_root: str = "/data",
) -> tuple[list[str], list[tuple[Path, str]]]:
    """Build directory creation list and ordered upload plan with ``param.json`` strictly LAST."""
    if storage_root not in SUPPORTED_STORAGE_ROOTS:
        raise ValueError(f"Unsupported PS5 storage root: {storage_root!r}")
    title_remote = f"{storage_root}/homebrew/{TITLE_ID}"
    data_remote = f"{storage_root}/orbitals-ps5"
    eboot = title_dir / "eboot.bin"
    libc_prx = title_dir / "sce_module" / "libc.prx"
    param_json = title_dir / "sce_sys" / "param.json"

    for required in (eboot, libc_prx, param_json):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required deployment artifact: {required}")

    planned_dirs = (
        data_remote,
        f"{data_remote}/logs",
        f"{data_remote}/Orbitals_data",
        f"{data_remote}/Orbitals_nvn",
        f"{data_remote}/Orbitals_nvn/cache",
        f"{data_remote}/Orbitals_nvn/vk",
        f"{data_remote}/saves",
        title_remote,
        f"{title_remote}/sce_module",
        f"{title_remote}/sce_sys",
    )
    dirs: list[str] = [assert_safe_remote(d) for d in planned_dirs]
    plan: list[tuple[Path, str]] = [
        (eboot, _assert_writable_remote(f"{title_remote}/eboot.bin")),
        (libc_prx, _assert_writable_remote(f"{title_remote}/sce_module/libc.prx")),
    ]

    for art_name in TITLE_ARTWORK_NAMES:
        art_path = title_dir / "sce_sys" / art_name
        if art_path.is_file():
            plan.append((art_path, _assert_writable_remote(f"{title_remote}/sce_sys/{art_name}")))

    seed = bundled_pipeline_seed()
    if seed is not None:
        seed_dir = f"{title_remote}/Orbitals_nvn"
        dirs.append(assert_safe_remote(seed_dir))
        plan.append((seed, _assert_writable_remote(f"{seed_dir}/pipeline_seed.tsv")))

    if include_ini:
        ini_path = Path(orbitals_ini) if orbitals_ini is not None else (title_dir / "Orbitals.ini")
        if ini_path.is_file():
            plan.append((ini_path, _assert_writable_remote(f"{data_remote}/Orbitals.ini")))

    if include_shaders and shader_cache_dir is not None:
        sc = Path(shader_cache_dir)
        pack = sc if sc.is_file() else (sc / "orbitals_shaders.pack")
        if pack.is_file():
            if pack.stat().st_size == 0:
                raise ValueError(f"Empty shader pack: {pack}")
            plan.append((pack, _assert_writable_remote(f"{data_remote}/Orbitals_nvn/cache/orbitals_shaders.pack")))
        elif sc.is_dir():
            extra_dirs, shader_uploads = _collect_tree_uploads(sc, f"{data_remote}/Orbitals_nvn/cache")
            dirs.extend(extra_dirs)
            plan.extend(shader_uploads)

    if game_dir is not None and Path(game_dir).is_dir():
        if include_romfs:
            image = Path(game_dir) / "romfs.bin"
            subdirs = ("exefs", "romfs")
            if image.is_file():
                if image.stat().st_size == 0:
                    raise ValueError(f"Empty RomFS image: {image}")
                # The runtime opens romfs.bin before checking the loose directory.
                plan.insert(0, (image, _assert_writable_remote(f"{data_remote}/Orbitals_data/romfs.bin")))
                subdirs = ("exefs",)
            for sub in subdirs:
                sub_dir = Path(game_dir) / sub
                if sub_dir.is_dir():
                    extra_dirs, sub_uploads = _collect_tree_uploads(
                        sub_dir,
                        f"{data_remote}/Orbitals_data/{sub}",
                    )
                    dirs.extend(extra_dirs)
                    plan.extend(sub_uploads)
        ent_tbl = Path(game_dir) / "ent_table.bin"
        if ent_tbl.is_file():
            plan.append((ent_tbl, _assert_writable_remote(f"{data_remote}/Orbitals_data/ent_table.bin")))

    # param.json MUST be uploaded strictly LAST so shadowmount only registers a complete bundle.
    plan.append((param_json, _assert_writable_remote(f"{title_remote}/sce_sys/param.json")))

    dedup_dirs = list(dict.fromkeys(dirs))
    return dedup_dirs, plan


def deploy_full_title(
    host: str,
    port: int = 2121,
    title_dir: Path = DEFAULT_TITLE_DIR,
    *,
    orbitals_ini: Path | None = None,
    shader_cache_dir: Path | None = DEFAULT_SHADER_CACHE_DIR,
    game_dir: Path | None = None,
    include_shaders: bool = False,
    include_ini: bool = True,
    include_romfs: bool = True,
    storage_root: str = "/data",
    force: bool = False,
    dry_run: bool = False,
    ftp_factory: Callable[[], Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> DeployResult:
    """Deploy the complete PPSA99201 bundle and PS5 data layout over passive FTP."""
    resolved_title = Path(title_dir)
    dirs, plan = _build_full_upload_plan(
        resolved_title,
        orbitals_ini=orbitals_ini,
        shader_cache_dir=shader_cache_dir,
        game_dir=game_dir,
        include_shaders=include_shaders,
        include_ini=include_ini,
        include_romfs=include_romfs,
        storage_root=storage_root,
    )

    if dry_run:
        return DeployResult(
            uploaded=[remote for _, remote in plan],
            skipped=[],
            dirs=dirs,
            dry_run=True,
        )

    if not host or not host.strip():
        raise ValueError("PS5 host is required when dry_run is False")

    def _log(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    uploaded: list[str] = []
    skipped: list[str] = []

    data_dir = f"{storage_root}/orbitals-ps5/Orbitals_data"
    with DkbFullFtpDeployer(host=host.strip(), port=port, ftp_factory=ftp_factory) as deployer:
        if any(remote.startswith(f"{data_dir}/romfs/") for _, remote in plan):
            deployer.check_loose_romfs_destination(data_dir)
        for remote_dir in dirs:
            deployer.mkdir_p(remote_dir)
            deployer.chmod_777(remote_dir)
            _log(f"mkdir {remote_dir}")

        for local_path, remote_path in plan:
            local_size = local_path.stat().st_size
            if remote_path in STAGED_UPLOAD_PATHS or _is_deferred_romfs_module(
                local_path, remote_path, data_dir, local_size
            ):
                _log(f"upload ({local_size:,} B): {remote_path}")
                uploaded.append(deployer.upload_staged(local_path, remote_path))
                continue
            if not force and local_size > SIZE_SKIP_MIN_BYTES and not _always_upload(remote_path):
                remote_size = deployer.size_if_exists(remote_path)
                if should_skip_by_size(remote_path, local_size, remote_size, force=force):
                    skipped.append(remote_path)
                    _log(f"skip (SIZE={local_size}): {remote_path}")
                    continue
            _log(f"upload ({local_size:,} B): {remote_path}")
            uploaded.append(deployer.upload_file(local_path, remote_path))

    return DeployResult(
        uploaded=uploaded,
        skipped=skipped,
        dirs=dirs,
        dry_run=False,
    )


def deploy_ffpkg(
    host: str,
    port: int = 2121,
    ffpkg_path: Path | None = None,
    *,
    storage_root: str = "/mnt/ext1",
    force: bool = True,
    dry_run: bool = False,
    ftp_factory: Callable[[], Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> DeployResult:
    """Safely upload a single all-in-one PPSA99201.ffpkg image for ShadowMountPlus."""
    if storage_root not in SUPPORTED_STORAGE_ROOTS:
        raise ValueError(f"Unsupported PS5 storage root: {storage_root!r}")
    src = Path(ffpkg_path) if ffpkg_path is not None else (DEFAULT_TITLE_DIR.parent / f"{TITLE_ID}.ffpkg")
    if not src.is_file():
        raise FileNotFoundError(f"Missing .ffpkg image: {src}")

    size_bytes = src.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"Empty .ffpkg image: {src}")

    remote_ffpkg = _assert_writable_remote(f"{storage_root}/homebrew/{TITLE_ID}.ffpkg")
    if dry_run:
        return DeployResult(uploaded=[remote_ffpkg], skipped=[], dirs=[], dry_run=True)

    if not host or not host.strip():
        raise ValueError("PS5 FTP host is required for deployment")

    emit = progress_cb or (lambda _msg: None)
    client = DkbFullFtpDeployer(host=host.strip(), port=port, ftp_factory=ftp_factory)
    client.connect()
    try:
        # Ensure <storage_root>/homebrew exists without traversing outside allowed roots
        if client._ftp is not None:
            try:
                client._ftp.mkd(f"{storage_root}/homebrew")
            except Exception:
                pass
        if not force and client.size_if_exists(remote_ffpkg) == size_bytes:
            emit(f"[ftp] Skipping unchanged {src.name} ({size_bytes / (1024 * 1024):.1f} MiB)")
            return DeployResult(uploaded=[], skipped=[remote_ffpkg], dirs=[], dry_run=False)
        emit(f"[ftp] Uploading {src.name} ({size_bytes / (1024 * 1024):.1f} MiB) -> {remote_ffpkg} ...")
        client.upload_staged(src, remote_ffpkg)
        return DeployResult(
            uploaded=[remote_ffpkg],
            skipped=[],
            dirs=[],
            dry_run=False,
        )
    finally:
        client.close()
