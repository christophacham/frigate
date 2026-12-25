"""Streaming ZIP archive helpers for export case downloads."""

import datetime
import zipfile
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from frigate.models import Export
from frigate.util.time import get_normalized_tz_name

_ZIP_STREAM_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class _StreamingZipBuffer:
    """File-like sink for ZipFile that exposes written bytes via drain()."""

    def __init__(self) -> None:
        self._queue: deque[bytes] = deque()
        self._offset = 0

    def write(self, data: bytes) -> int:
        if data:
            self._queue.append(bytes(data))
            self._offset += len(data)
        return len(data)

    def tell(self) -> int:
        return self._offset

    def flush(self) -> None:
        pass

    def drain(self) -> Iterator[bytes]:
        while self._queue:
            yield self._queue.popleft()


def _unique_archive_name(export: Export, used: set[str]) -> str:
    """Return a unique zip entry filename for export within used."""
    source = Path(export.video_path)
    candidate = source.name
    counter = 1
    while candidate in used:
        candidate = f"{source.stem}_{counter}{source.suffix}"
        counter += 1
    used.add(candidate)
    return candidate


def _archive_entry(
    export: Export, arcname: str, tz_name: str | None
) -> zipfile.ZipInfo:
    """Build a ZipInfo stamped with the export's recording start time."""
    tz = None
    if tz_name:
        try:
            tz = ZoneInfo(get_normalized_tz_name(tz_name))
        except (ValueError, ZoneInfoNotFoundError):
            pass
    start = datetime.datetime.fromtimestamp(float(export.date), tz=tz)
    date_time = max(start.timetuple()[:6], (1980, 1, 1, 0, 0, 0))
    return zipfile.ZipInfo(arcname, date_time=date_time)


def _stream_case_archive(exports: list[Export], tz_name: str | None) -> Iterator[bytes]:
    """Yield bytes of an uncompressed zip archive containing exports' mp4 files."""
    buffer = _StreamingZipBuffer()
    used_names: set[str] = set()

    with zipfile.ZipFile(
        buffer, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for export in exports:
            source = Path(export.video_path)
            if not source.exists():
                continue
            zinfo = _archive_entry(
                export, _unique_archive_name(export, used_names), tz_name
            )
            with (
                archive.open(zinfo, mode="w", force_zip64=True) as entry,
                source.open("rb") as src,
            ):
                while chunk := src.read(_ZIP_STREAM_CHUNK_SIZE):
                    entry.write(chunk)
                    yield from buffer.drain()
            yield from buffer.drain()

    yield from buffer.drain()


def _content_disposition(filename: str, ascii_fallback: str) -> str:
    """Build an RFC 6266 attachment Content-Disposition header."""
    ascii_name = filename if filename.isascii() else ascii_fallback
    return (
        f'attachment; filename="{ascii_name}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )
