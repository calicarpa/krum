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


def read_progress_items(path: Path | str, offset: int = 0) -> tuple[int, list[tuple[str, Any, Any]]]:
    """Read complete new progress lines from ``path`` starting at byte ``offset``."""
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
    offset += len(complete)
    items: list[tuple[str, Any, Any]] = []
    for raw in complete.splitlines():
        try:
            payload = json.loads(raw.decode("utf-8"))
            items.append((str(payload["name"]), payload.get("step"), payload.get("value")))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
            continue
    return offset, items
