# SPDX-License-Identifier: GPL-3.0-or-later
import ftplib
import posixpath
import struct
from unittest.mock import Mock

import pytest

from builder import TITLE_ID
from builder.ftp_deploy import SUPPORTED_STORAGE_ROOTS, assert_safe_remote, deploy_ffpkg, deploy_full_title


@pytest.fixture
def layout(tmp_path):
    title = tmp_path / TITLE_ID
    for name in ("eboot.bin", "sce_module/libc.prx", "sce_sys/param.json"):
        path = title / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"title")
    game = tmp_path / "game"
    (game / "exefs").mkdir(parents=True)
    (game / "exefs/main").write_bytes(b"program")
    (game / "ent_table.bin").write_bytes(b"table")
    return title, game


class Server:
    def __init__(self):
        self.files = {}
        self.cwd = "/"
        self.ftp = Mock(spec=ftplib.FTP)
        self.ftp.cwd.side_effect = lambda path: setattr(self, "cwd", path)
        self.ftp.size.side_effect = lambda path: len(self.files[path]) if path in self.files else None
        self.ftp.delete.side_effect = lambda path: self.files.pop(path, None)
        self.ftp.rename.side_effect = lambda src, dst: self.files.__setitem__(dst, self.files.pop(src))
        self.ftp.storbinary.side_effect = self.store
        self.ftp.retrlines.side_effect = self.list_files

    def list_files(self, command, callback):
        assert command in ("MLSD", "NLST")
        for path in self.files:
            if posixpath.dirname(path) == self.cwd:
                callback(("type=file; " if command == "MLSD" else "") + posixpath.basename(path))
        return "226 Transfer complete"

    def store(self, command, source, blocksize):
        assert command.startswith("STOR ")
        self.files[command[5:]] = source.read()
        return "226 Transfer complete"

    def deploy(self, layout, **kwargs):
        title, game = layout
        return deploy_full_title("localhost", title_dir=title, game_dir=game, ftp_factory=lambda: self.ftp, **kwargs)


@pytest.mark.parametrize("failure", ["disk-full", "short-transfer", "rename-denied"])
def test_failed_ffpkg_redeploy_keeps_installed_package_and_can_retry(tmp_path, failure):
    package = tmp_path / "new.ffpkg"
    package.write_bytes(b"rebuilt package")
    remote = f"/mnt/ext1/homebrew/{TITLE_ID}.ffpkg"
    server = Server()
    installed = {remote: b"installed package", remote + "." + "a" * 32 + ".part": b"other upload"}
    server.files.update(installed)
    rename = server.ftp.rename.side_effect

    def incomplete(command, source, blocksize):
        server.files[command[5:]] = source.read(2)
        if failure == "disk-full":
            raise ftplib.error_temp("452 Insufficient storage")
        return "226 Transfer complete"

    if failure == "rename-denied":
        server.ftp.rename.side_effect = ftplib.error_perm("550 Cannot replace destination")
    else:
        server.ftp.storbinary.side_effect = incomplete
    with pytest.raises((ftplib.Error, OSError)):
        deploy_ffpkg("localhost", ffpkg_path=package, ftp_factory=lambda: server.ftp)
    assert server.files == installed

    server.ftp.rename.side_effect = rename
    server.ftp.storbinary.side_effect = server.store
    result = deploy_ffpkg("localhost", ffpkg_path=package, ftp_factory=lambda: server.ftp)
    assert result.uploaded == [remote]
    assert server.files == {**installed, remote: package.read_bytes()}
    first, retry = [call.args[0] for call in server.ftp.storbinary.call_args_list]
    assert first != retry
    assert all(call.args[0] != remote for call in server.ftp.delete.call_args_list)


@pytest.mark.parametrize("mount", SUPPORTED_STORAGE_ROOTS)
def test_ffpkg_skips_equal_size_only_if_requested_and_supports_servers_without_size(tmp_path, mount):
    package = tmp_path / "new.ffpkg"
    package.write_bytes(b"new")
    remote = f"{mount}/homebrew/{TITLE_ID}.ffpkg"
    server = Server()
    server.files[remote] = b"old"
    options = dict(ffpkg_path=package, storage_root=mount, ftp_factory=lambda: server.ftp)
    assert deploy_ffpkg("localhost", force=False, **options).skipped == [remote]
    server.ftp.storbinary.assert_not_called()
    server.ftp.delete.assert_not_called()
    assert server.files == {remote: b"old"}

    server.ftp.size.side_effect = ftplib.error_perm("502 SIZE unsupported")
    assert deploy_ffpkg("localhost", **options).uploaded == [remote]
    assert server.files == {remote: b"new"}
    published_from, published_to = server.ftp.rename.call_args.args
    assert published_from.startswith(remote + ".") and published_from.endswith(".part")
    assert published_to == remote


@pytest.mark.parametrize("dry_run", [True, False])
def test_empty_ffpkg_is_rejected_before_connection(tmp_path, dry_run):
    package = tmp_path / "empty.ffpkg"
    package.touch()
    server = Server()
    with pytest.raises(ValueError, match="Empty .ffpkg"):
        deploy_ffpkg("localhost", ffpkg_path=package, dry_run=dry_run, ftp_factory=lambda: server.ftp)
    server.ftp.connect.assert_not_called()


def test_package_staging_paths_do_not_grant_access_to_other_homebrew_files():
    suffix = "a" * 32 + ".part"
    package = f"/data/homebrew/{TITLE_ID}.ffpkg"
    assert assert_safe_remote(f"{package}.{suffix}") == f"{package}.{suffix}"
    for path in (f"{package}.notes.part", f"{package}.{suffix}/file", f"/data/homebrew/other.ffpkg.{suffix}"):
        with pytest.raises(ValueError):
            assert_safe_remote(path)


def test_ffpkg_truncated_locally_during_transfer_keeps_installed_package(tmp_path):
    package = tmp_path / "new.ffpkg"
    package.write_bytes(b"rebuilt package")
    remote = f"/mnt/ext1/homebrew/{TITLE_ID}.ffpkg"
    server = Server()
    server.files[remote] = b"installed"
    server.ftp.size.side_effect = ftplib.error_perm("502 SIZE unsupported")

    def truncate_source(command, source, blocksize):
        package.write_bytes(b"")
        return server.store(command, source, blocksize)

    server.ftp.storbinary.side_effect = truncate_source
    with pytest.raises(OSError, match="size mismatch"):
        deploy_ffpkg("localhost", ffpkg_path=package, ftp_factory=lambda: server.ftp)
    assert server.files == {remote: b"installed"}
    server.ftp.rename.assert_not_called()


@pytest.mark.parametrize("mount", SUPPORTED_STORAGE_ROOTS)
@pytest.mark.parametrize("mixed", [False, True])
def test_ftp_publishes_image_even_if_the_previous_size_matches(layout, mount, mixed):
    _, game = layout
    if mixed:
        (game / "romfs").mkdir()
        (game / "romfs/loose").write_bytes(b"unused")
    payload = b"A" * 70000
    (game / "romfs.bin").write_bytes(payload)
    remote = f"{mount}/orbitals-ps5/Orbitals_data/romfs.bin"
    server = Server()
    server.files[remote] = b"B" * len(payload)
    result = server.deploy(layout, storage_root=mount)
    assert remote in result.uploaded and server.files[remote] == payload
    assert not any("/romfs/" in p for p in result.uploaded)
    assert any(p.endswith("/exefs/main") for p in result.uploaded)
    assert result.uploaded[-1].endswith("/sce_sys/param.json")
    assert set(server.files) == set(result.uploaded)


@pytest.mark.parametrize("failure", ["transfer", "rename", "truncated"])
def test_ftp_keeps_previous_image_after_failed_publish_and_allows_retry(layout, failure):
    _, game = layout
    (game / "romfs.bin").write_bytes(b"fresh image")
    remote = "/data/orbitals-ps5/Orbitals_data/romfs.bin"
    server = Server()
    server.files[remote] = b"previous image"
    if failure == "rename":
        server.ftp.rename.side_effect = ftplib.error_perm("550 Rename denied")
    else:
        def store(command, source, blocksize):
            server.files[command[5:]] = source.read(3)
            if failure == "transfer":
                raise ftplib.error_temp("426 Transfer aborted")
            return "226 Transfer complete"
        server.ftp.storbinary.side_effect = store
    with pytest.raises((OSError, ftplib.Error)):
        server.deploy(layout)
    assert server.files == {remote: b"previous image"}
    server.ftp.rename.side_effect = lambda src, dst: server.files.__setitem__(dst, server.files.pop(src))
    server.ftp.storbinary.side_effect = server.store
    assert remote in server.deploy(layout).uploaded
    assert server.files[remote] == b"fresh image"


@pytest.mark.parametrize("fallback", [False, True])
def test_old_remote_image_cannot_shadow_loose_upload(layout, fallback):
    _, game = layout
    (game / "romfs").mkdir()
    (game / "romfs/chapter").write_bytes(b"chapter")
    server = Server()
    remote = "/data/orbitals-ps5/Orbitals_data/romfs.bin"
    server.files[remote] = b"old"
    def listing(command, callback):
        if command == "MLSD" and fallback:
            raise ftplib.error_perm("502 Unknown command")
        return server.list_files(command, callback)
    server.ftp.retrlines.side_effect = listing
    server.ftp.size.side_effect = ftplib.error_perm("550 SIZE unavailable")
    with pytest.raises(ValueError, match="romfs.bin"):
        server.deploy(layout, force=True)
    assert server.files == {remote: b"old"}
    server.ftp.storbinary.assert_not_called()
    server.ftp.rename.assert_not_called()
    del server.files[remote]
    assert any(p.endswith("/romfs/chapter") for p in server.deploy(layout).uploaded)


def test_ambiguous_directory_listing_error_propagates_before_upload(layout):
    _, game = layout
    (game / "romfs").mkdir()
    (game / "romfs/chapter").write_bytes(b"chapter")
    server = Server()
    server.ftp.retrlines.side_effect = ftplib.error_perm("550 Listing denied")
    with pytest.raises(ftplib.error_perm, match="Listing denied"):
        server.deploy(layout)
    server.ftp.storbinary.assert_not_called()


def test_partial_upload_does_not_inspect_or_replace_installed_image(layout):
    _, game = layout
    remote = "/data/orbitals-ps5/Orbitals_data/romfs.bin"
    server = Server()
    server.files[remote] = b"installed"
    for options in ({}, {"include_romfs": False}):
        if options:
            (game / "romfs.bin").write_bytes(b"not selected")
        result = server.deploy(layout, **options)
        assert remote not in result.uploaded and server.files[remote] == b"installed"
        assert any(p.endswith("/ent_table.bin") for p in result.uploaded)
    server.ftp.retrlines.assert_not_called()
    assert remote not in [call.args[1] for call in server.ftp.rename.call_args_list]


def test_empty_image_rejected_before_connection(layout):
    _, game = layout
    (game / "romfs.bin").touch()
    server = Server()
    with pytest.raises(ValueError, match="romfs.bin"):
        server.deploy(layout)
    server.ftp.connect.assert_not_called()


@pytest.mark.parametrize("mount", SUPPORTED_STORAGE_ROOTS)
@pytest.mark.parametrize("direct", [True, False])
def test_requested_shader_pack_replaces_equal_size_content(layout, tmp_path, mount, direct):
    from builder.ftp_deploy import should_skip_by_size

    _, game = layout
    cache = tmp_path / "cache"
    cache.mkdir()
    pack = cache / ("selected.pack" if direct else "orbitals_shaders.pack")
    payload = b"A" * 70000
    pack.write_bytes(payload)
    remote = f"{mount}/orbitals-ps5/Orbitals_nvn/cache/orbitals_shaders.pack"
    asset = game / "romfs" / "orbitals_shaders.pack"
    asset.parent.mkdir()
    asset.write_bytes(payload)
    asset_remote = f"{mount}/orbitals-ps5/Orbitals_data/romfs/orbitals_shaders.pack"
    server = Server()
    previous = b"B" * len(payload)
    server.files.update({remote: previous, asset_remote: previous})
    source = pack if direct else cache

    untouched = server.deploy(layout, storage_root=mount, shader_cache_dir=source, include_shaders=False)
    assert remote not in untouched.uploaded and server.files[remote] == previous
    result = server.deploy(layout, storage_root=mount, shader_cache_dir=source, include_shaders=True)
    assert remote in result.uploaded and server.files[remote] == payload
    assert asset_remote in result.skipped and server.files[asset_remote] == previous
    assert result.uploaded[-1].endswith("/sce_sys/param.json")
    assert not should_skip_by_size(remote, len(payload), len(payload))
    assert should_skip_by_size(asset_remote, len(payload), len(payload))
    assert not any(path.endswith(".part") for path in server.files)


@pytest.mark.parametrize("failure", ["transfer", "truncated", "rename"])
def test_failed_shader_pack_publish_preserves_installed_pack(layout, tmp_path, failure):
    pack = tmp_path / "new.pack"
    pack.write_bytes(b"new shader pack")
    remote = "/data/orbitals-ps5/Orbitals_nvn/cache/orbitals_shaders.pack"
    server = Server()
    server.files[remote] = b"previous pack"

    def store(command, source, blocksize):
        if command.startswith("STOR " + remote + "."):
            server.files[command[5:]] = source.read(2)
            if failure == "transfer":
                raise ftplib.error_temp("426 Transfer aborted")
            return "226 Transfer complete"
        return server.store(command, source, blocksize)

    if failure == "rename":
        server.ftp.rename.side_effect = ftplib.error_perm("550 Rename denied")
    else:
        server.ftp.storbinary.side_effect = store
    with pytest.raises((OSError, ftplib.Error)):
        server.deploy(layout, shader_cache_dir=pack, include_shaders=True)
    assert server.files[remote] == b"previous pack"
    assert not any(path.endswith((".part", "/param.json")) for path in server.files)


def test_empty_selected_shader_pack_rejected_before_connection(layout, tmp_path):
    pack = tmp_path / "empty.pack"
    pack.touch()
    server = Server()
    with pytest.raises(ValueError, match="Empty shader pack"):
        server.deploy(layout, shader_cache_dir=pack, include_shaders=True)
    server.ftp.connect.assert_not_called()


@pytest.mark.parametrize("mount", SUPPORTED_STORAGE_ROOTS)
def test_incremental_deploy_refreshes_exefs_modules_and_metadata(layout, mount):
    _, game = layout
    server = Server()
    data = f"{mount}/orbitals-ps5/Orbitals_data"
    modules = ["main", "rtld", "sdk", "main.npdm"] + [f"subsdk{i}" for i in range(10)]
    selected = [f"exefs/{name}" for name in modules]
    other = ["romfs/main", "exefs/notes", "exefs/subsdk10", "exefs/backup/main"]
    previous = b"A" * 70000
    updated = b"B" * len(previous)
    for name in selected + other:
        local = game / name
        local.parent.mkdir(exist_ok=True, parents=True)
        local.write_bytes(updated)
        server.files[f"{data}/{name}"] = previous

    partial = server.deploy(layout, storage_root=mount, include_romfs=False)
    assert all(f"{data}/{name}" not in partial.uploaded for name in selected)
    assert all(server.files[f"{data}/{name}"] == previous for name in selected)

    result = server.deploy(layout, storage_root=mount)
    for name in selected:
        remote = f"{data}/{name}"
        assert remote in result.uploaded and server.files[remote] == updated
    for name in other:
        remote = f"{data}/{name}"
        assert remote in result.skipped and server.files[remote] == previous
    assert result.uploaded[-1].endswith("/sce_sys/param.json")


@pytest.mark.parametrize("name", ["exefs/main", "romfs/modules/later.NRO"])
def test_failed_module_transfer_keeps_installed_bytes_for_retry(layout, name):
    _, game = layout
    updated = bytearray(70000)
    updated[0x10:0x14] = b"NRO0"
    previous = b"A" * len(updated)
    local = game / name
    local.parent.mkdir(exist_ok=True, parents=True)
    local.write_bytes(updated)
    remote = f"/data/orbitals-ps5/Orbitals_data/{name}"
    server = Server()
    server.files[remote] = previous

    def abort_module(command, source, blocksize):
        if command[5:].startswith(remote):
            server.files[command[5:]] = source.read(256)
            raise ftplib.error_temp("426 Transfer aborted")
        return server.store(command, source, blocksize)

    server.ftp.storbinary.side_effect = abort_module
    with pytest.raises(ftplib.error_temp, match="Transfer aborted"):
        server.deploy(layout)
    assert server.files[remote] == previous
    assert not any(path.endswith((".part", "/param.json")) for path in server.files)

    server.ftp.storbinary.side_effect = server.store
    assert remote in server.deploy(layout).uploaded
    assert server.files[remote] == updated


@pytest.mark.parametrize("suffix", [".nro", ".NRO"])
def test_incremental_deploy_refreshes_deferred_romfs_modules(layout, suffix):
    from third_party.upstream.nxloader import romfs_nros

    _, game = layout
    romfs = game / "romfs"
    (romfs / "modules").mkdir(parents=True)
    module = romfs / "modules" / ("later" + suffix)
    payload = bytearray(70000)
    payload[0x10:0x14] = b"NRO0"
    struct.pack_into("<I", payload, 0x18, len(payload))
    struct.pack_into("<6I", payload, 0x20, 128, 4, 132, 0, 132, 0)
    struct.pack_into("<I", payload, 128, 0xD65F03C0)  # RET
    payload[0x40:0x60] = b"A" * 32
    module.write_bytes(payload)
    (romfs / "plain.nro").write_bytes(bytes(len(payload)))
    (romfs / "module.bin").write_bytes(payload)
    (game / "exefs/extra.nro").write_bytes(payload)
    large = romfs / "oversize.nro"
    with large.open("wb") as stream:
        stream.write(payload[:0x80])
        stream.truncate((256 << 20) + 1)

    data = "/data/orbitals-ps5/Orbitals_data"
    remote = f"{data}/romfs/modules/{module.name}"
    server = Server()
    for name in ("romfs/plain.nro", "romfs/module.bin", "exefs/extra.nro"):
        server.files[f"{data}/{name}"] = bytes(len(payload))
    server.files[remote] = bytes(payload)
    large_remote = f"{data}/romfs/{large.name}"
    get_size = server.ftp.size.side_effect
    server.ftp.size.side_effect = lambda path: large.stat().st_size if path == large_remote else get_size(path)
    payload[0x40:0x60] = b"B" * 32
    module.write_bytes(payload)
    assert [(m.name, m.build_id) for m in romfs_nros(str(romfs))] == [
        (f"romfs/modules/{module.name}", b"B" * 32)
    ]

    result = server.deploy(layout)
    assert remote in result.uploaded and server.files[remote] == payload
    assert set(result.skipped) == {
        f"{data}/romfs/plain.nro", f"{data}/romfs/module.bin", f"{data}/exefs/extra.nro", large_remote
    }
