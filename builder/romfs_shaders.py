# SPDX-License-Identifier: GPL-3.0-or-later
"""Feed the shader extractor paired IoStore members directly from a RomFS image."""

import hashlib
import os
import tempfile
from pathlib import Path

from builder.romfs_image import RomfsFile, iter_romfs_files


def image_version(path: Path, info: os.stat_result) -> str:
    identity = (str(path.resolve()), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return hashlib.sha256(repr(identity).encode('utf-8')).hexdigest()


def image_extractions(image, write_chunks, max_bytes):
    path = Path(image)
    with path.open('rb') as stream:
        version = image_version(path, os.fstat(stream.fileno()))
        members = {}
        for name, offset, size in iter_romfs_files(stream):
            if name.endswith(('.utoc', '.ucas')):
                if name in members:
                    raise ValueError(f'Duplicate RomFS member: {name}')
                members[name] = offset, size
    for toc in sorted(members):
        data = toc[:-5] + '.ucas'
        if not toc.endswith('.utoc') or data not in members:
            continue
        # Containers in different directories may have the same basename.
        key = hashlib.sha256(toc.encode('utf-8')).hexdigest()
        stamp = f'romfs-iostore-v1:{version}:{key}'

        def extract(out, toc_span=members[toc], data_span=members[data]):
            with path.open('rb') as stream, tempfile.TemporaryDirectory(dir=Path(out).parent) as work:
                if image_version(path, os.fstat(stream.fileno())) != version:
                    raise ValueError(f'RomFS image changed before shader extraction: {path}')
                result = Path(work) / 'chunks'
                result.mkdir()
                report = write_chunks(RomfsFile(stream, *toc_span), toc_span[1],
                                      RomfsFile(stream, *data_span), data_span[1], result, max_bytes)
                # Reopen by name to detect replacements. Use handle metadata on
                # both sides because Windows path and handle stat fields can differ.
                with path.open('rb') as current:
                    if image_version(path, os.fstat(current.fileno())) != version:
                        raise ValueError(f'RomFS image changed during shader extraction: {path}')
                result.rename(out)
                return report

        yield key, stamp, extract
