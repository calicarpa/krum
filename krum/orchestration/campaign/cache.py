"""Inspect and prune cached job folders of a campaign's independent stores."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Any

__all__ = ["CacheEntry", "campaign_cache_entries", "clean_cache", "current_keys_from_campaign"]


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """One job folder inside an experiment's store."""

    phase: str
    experiment: str
    store: Path
    key: str
    path: Path
    status: str
    bytes: int
    mtime: float
    age_seconds: float


def _folder_size(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _status(path: Path) -> str:
    if (path / "DONE").is_file():
        return "done"
    if (path / "FAILED").is_file():
        return "failed"
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        return str(manifest.get("status") or "unknown")
    except (OSError, json.JSONDecodeError):
        return "unknown"


def campaign_cache_entries(directory: Path | str, manifest: Mapping[str, Any]) -> list[CacheEntry]:
    """List all cached job folders recorded by a campaign manifest."""
    now = time()
    entries: list[CacheEntry] = []
    seen: set[tuple[Path, str, str]] = set()
    for phase in manifest.get("phases") or []:
        if not isinstance(phase, Mapping):
            continue
        phase_name = str(phase.get("name") or "phase")
        for experiment in phase.get("experiments") or []:
            if not isinstance(experiment, Mapping):
                continue
            name = str(experiment.get("name") or "experiment")
            store_value = experiment.get("store")
            if not store_value:
                continue
            store = Path(str(store_value))
            if not store.is_dir():
                continue
            for folder in sorted(store.iterdir()):
                if not folder.is_dir() or folder.name.startswith("."):
                    continue
                marker = (folder.resolve(), phase_name, name)
                if marker in seen:
                    continue
                seen.add(marker)
                try:
                    stat = folder.stat()
                    mtime = stat.st_mtime
                except OSError:
                    mtime = 0.0
                entries.append(
                    CacheEntry(
                        phase=phase_name,
                        experiment=name,
                        store=store,
                        key=folder.name,
                        path=folder,
                        status=_status(folder),
                        bytes=_folder_size(folder),
                        mtime=mtime,
                        age_seconds=max(0.0, now - mtime),
                    )
                )
    entries.sort(key=lambda entry: (entry.phase, entry.experiment, -entry.mtime))
    return entries


def current_keys_from_campaign(campaign: Any, manifest: Mapping[str, Any]) -> dict[str, set[str]]:
    """Compute the currently valid job keys for every experiment in a manifest."""
    wanted: dict[str, set[str]] = {}
    for phase in manifest.get("phases") or []:
        if not isinstance(phase, Mapping):
            continue
        for experiment in phase.get("experiments") or []:
            if isinstance(experiment, Mapping) and experiment.get("name"):
                wanted.setdefault(str(phase.get("name")), set()).add(str(experiment.get("name")))
    keys: dict[str, set[str]] = {}
    for phase in campaign.phases:
        names = wanted.get(phase.name, set())
        for experiment in phase.experiments:
            if experiment.name not in names:
                continue
            orchestrator = experiment.build()
            decisions = orchestrator.plan()
            keys[experiment.name] = {decision.key for decision in decisions}
    return keys


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def clean_cache(
    entries: Iterable[CacheEntry],
    *,
    older_than_days: float | None = None,
    phases: Iterable[str] | None = None,
    experiments: Iterable[str] | None = None,
    stale_keys: Mapping[str, set[str]] | None = None,
    dry_run: bool = False,
) -> tuple[list[CacheEntry], int]:
    """Remove matching cache folders; return what was (or would be) removed."""
    phase_names = set(phases) if phases else None
    names = set(experiments) if experiments else None
    cutoff = older_than_days * 86400.0 if older_than_days is not None else None
    selected: list[CacheEntry] = []
    for entry in entries:
        if cutoff is not None and entry.age_seconds < cutoff:
            continue
        if phase_names is not None and entry.phase not in phase_names:
            continue
        if names is not None and entry.experiment not in names:
            continue
        if stale_keys is not None:
            current = stale_keys.get(entry.experiment)
            if current is None or entry.key in current:
                continue
        selected.append(entry)
    removed_bytes = 0
    for entry in selected:
        if dry_run:
            removed_bytes += entry.bytes
            continue
        try:
            shutil.rmtree(entry.path)
            removed_bytes += entry.bytes
        except OSError:
            pass
    return selected, removed_bytes


def format_cache_entry(entry: CacheEntry) -> str:
    """Render one cache entry as a line for CLI output."""
    days = entry.age_seconds / 86400.0
    return (
        f"{entry.phase:<16} {entry.experiment:<24} {entry.status:<7} {entry.key[:16]} "
        f"{_format_bytes(entry.bytes):>10} {days:6.1f}d  {entry.path}"
    )
