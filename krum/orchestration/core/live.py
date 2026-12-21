"""Lightweight intra-job progress forwarding for inline and child jobs."""

from __future__ import annotations

from pathlib import Path

__all__ = ["read_complete_lines"]


def read_complete_lines(path: Path | str, offset: int = 0) -> tuple[int, list[str]]:
    """Read complete newline-terminated lines appended after byte ``offset``."""
    file = Path(path)
    if not file.is_file():
        return offset, []
    try:
        size = file.stat().st_size
        if size < offset:
            offset = 0
        if size == offset:
            return offset, []
        with file.open("rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return offset, []
    last_newline = data.rfind(b"\n")
    if last_newline < 0:
        return offset, []
    complete = data[: last_newline + 1]
    new_offset = offset + len(complete)
    lines: list[str] = []
    for raw in complete.splitlines():
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if line.strip():
            lines.append(line)
    return new_offset, lines
