"""Lightweight intra-job progress forwarding for inline and child jobs."""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

__all__ = [
    "ProgressMetric",
    "progress_callback",
    "read_complete_lines",
    "read_progress_items",
    "report_metric",
    "write_progress_item",
]

type ProgressMetric = Callable[[str, Any, Any], None]

_CURRENT: ContextVar[ProgressMetric | None] = ContextVar("krum_progress_callback", default=None)


@contextmanager
def progress_callback(callback: ProgressMetric) -> Generator[None, None, None]:
    """Install a metric progress callback for the current context."""
    token = _CURRENT.set(callback)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def report_metric(name: str, step: Any, value: Any) -> None:
    """Forward one metric push to the active progress callback, if any."""
    callback = _CURRENT.get()
    if callback is not None:
        callback(name, step, value)


def write_progress_item(path: Path | str, name: str, step: Any, value: Any) -> None:
    """Append one progress item to a child's JSONL progress file."""
    line = json.dumps({"name": name, "step": step, "value": value}, default=str) + "\n"
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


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


def read_progress_items(path: Path | str, offset: int = 0) -> tuple[int, list[tuple[str, Any, Any]]]:
    """Read complete new progress lines from ``path`` starting at byte ``offset``."""
    offset, lines = read_complete_lines(path, offset)
    items: list[tuple[str, Any, Any]] = []
    for line in lines:
        try:
            payload = json.loads(line)
            items.append((str(payload["name"]), payload.get("step"), payload.get("value")))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return offset, items
