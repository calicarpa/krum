"""Attach to or replay a campaign from its persisted JSONL event stream."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from ..ui.progress import Failure, Progress, make_progress, progress_stream
from .campaign import CampaignEvent
from .report import build_report

__all__ = ["EventTailer", "iter_campaign_logs", "watch_campaign"]


class EventTailer:
    """Incrementally read complete JSONL event lines from an events directory."""

    def __init__(self, events_dir: Path | str) -> None:
        """Bind to one campaign's events directory."""
        self.events_dir = Path(events_dir)
        self._offsets: dict[str, int] = {}

    def poll(self) -> list[CampaignEvent]:
        """Return events appended since the previous poll, merged by timestamp."""
        if not self.events_dir.is_dir():
            return []
        events: list[CampaignEvent] = []
        for path in sorted(self.events_dir.glob("*.jsonl")):
            name = path.name
            try:
                size = path.stat().st_size
            except OSError:
                continue
            offset = self._offsets.get(name, 0)
            if size < offset:
                offset = 0
            if size == offset:
                continue
            try:
                with path.open("rb") as handle:
                    handle.seek(offset)
                    data = handle.read()
            except OSError:
                continue
            if not data:
                continue
            last_newline = data.rfind(b"\n")
            if last_newline < 0:
                continue
            complete = data[: last_newline + 1]
            self._offsets[name] = offset + len(complete)
            for raw_line in complete.splitlines():
                if not raw_line.strip():
                    continue
                try:
                    events.append(CampaignEvent.from_json(raw_line.decode("utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
        events.sort(key=lambda event: event.timestamp)
        return events


def _manifest_totals(directory: Path) -> tuple[int, int, str]:
    """Read planned job/run totals and title from a campaign manifest."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return 0, 0, directory.name
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0, directory.name
    jobs = 0
    runs = 0
    for phase in manifest.get("phases", []):
        for experiment in phase.get("experiments", []):
            jobs += int(experiment.get("jobs") or 0)
            runs += int(experiment.get("runs") or 0)
    return jobs, runs, str(manifest.get("title") or directory.name)


def _call_ui(ui: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(ui, name, None)
    if not callable(method):
        return None
    if kwargs:
        try:
            parameters = list(inspect.signature(method).parameters.values())
        except (TypeError, ValueError):
            parameters = None
        if parameters is not None and not any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        ):
            accepted = {parameter.name for parameter in parameters}
            kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    return method(*args, **kwargs)


def _set_attr(obj: Any, name: str, value: Any) -> None:
    setattr(obj, name, value)


def watch_campaign(
    directory: Path | str,
    *,
    progress: bool | Any = True,
    poll_interval: float = 0.15,
) -> dict[str, Any]:
    """Replay and tail a campaign's events in the shared progress display.

    The watch is read-only: it never touches control files or resubmits work.
    ``q`` detaches and closes the display; the campaign keeps running.
    """
    root = Path(directory)
    events_dir = root / "events"
    total_jobs, total_runs, title = _manifest_totals(root)
    if isinstance(progress, Progress):
        ui: Any = progress
    else:
        stream = progress_stream(progress)
        ui = make_progress(total_jobs, total_runs, stream=stream)
    if hasattr(ui, "heading"):
        _set_attr(ui, "heading", title)
    if hasattr(ui, "summary_title"):
        _set_attr(ui, "summary_title", f"Campaign {title} complete")

    started = False
    remaining = 0
    tailer = EventTailer(events_dir)
    try:
        while True:
            quit_requested = getattr(ui, "quit_requested", None)
            if callable(quit_requested) and quit_requested():
                break
            events = tailer.poll()
            if events:
                for event in events:
                    data = event.data
                    if event.kind == "campaign_started":
                        if hasattr(ui, "_start"):
                            _set_attr(ui, "_start", perf_counter() - max(0.0, time.time() - event.timestamp))
                        started = True
                        remaining += 1
                    elif event.kind == "job_started":
                        key = str(data.get("key") or "")
                        description = str(data.get("description") or "")
                        path = Path(data["path"]) if data.get("path") else None
                        mark = getattr(ui, "mark_running", None)
                        if callable(mark):
                            _call_ui(
                                ui,
                                "mark_running",
                                key,
                                description,
                                path,
                                phase=event.phase,
                                experiment=event.experiment,
                                host=data.get("host"),
                                slurm_job_id=data.get("slurm_job_id"),
                                gpus=data.get("gpus"),
                            )
                        else:
                            _call_ui(ui, "describe", description)
                    elif event.kind == "job_cached":
                        key = str(data.get("key") or "")
                        description = str(data.get("description") or "")
                        _call_ui(
                            ui,
                            "mark_cached",
                            key,
                            description,
                            phase=event.phase,
                            experiment=event.experiment,
                        )
                        _call_ui(ui, "advance", ran=False, description=description, key=key)
                    elif event.kind == "job_done":
                        _call_ui(
                            ui,
                            "advance",
                            ran=True,
                            rerun=bool(data.get("rerun")),
                            duration=float(data.get("seconds") or 0.0),
                            description=str(data.get("description") or ""),
                            key=str(data.get("key") or ""),
                        )
                    elif event.kind == "job_failed":
                        raw_params = data.get("params")
                        params = dict(raw_params) if isinstance(raw_params, dict) else {}
                        raw_path = data.get("path")
                        failure = Failure(
                            key=str(data.get("key") or ""),
                            params=params,
                            error=str(data.get("error") or "job failed"),
                            path=Path(raw_path) if raw_path else None,
                            campaign=event.campaign,
                            phase=event.phase,
                            experiment=event.experiment,
                        )
                        ui.fail(failure)
                    elif event.kind == "job_retry":
                        _call_ui(ui, "retry_job", str(data.get("key") or ""))
                    elif event.kind == "job_progress":
                        key = str(data.get("key") or "")
                        job_metric = getattr(ui, "job_metric", None)
                        if callable(job_metric) and key:
                            job_metric(key, data.get("name"), data.get("step"), data.get("value"))
                        else:
                            _call_ui(
                                ui,
                                "metric",
                                data.get("name"),
                                data.get("step"),
                                data.get("value"),
                                key=key or None,
                            )
                    elif event.kind == "log":
                        _call_ui(ui, "log", str(data.get("line") or ""))
                    elif event.kind == "campaign_finished":
                        status = str(data.get("status") or "")
                        if hasattr(ui, "_start") and data.get("seconds") is not None:
                            _set_attr(ui, "_start", perf_counter() - float(data["seconds"]))
                        if status in {"done", "failed", "stopped", "cancelled", "interrupted"}:
                            remaining = 0
                        started = True
                        break
                if remaining == 0 and started:
                    # The campaign_finished event was consumed in this batch.
                    if any(event.kind == "campaign_finished" for event in events):
                        break
            if remaining == 0 and started:
                break
            if events:
                continue
            time.sleep(poll_interval)
    finally:
        ui.close()
    return build_report(root)


def iter_campaign_logs(
    directory: Path | str,
    *,
    phases: Sequence[str] | None = None,
    experiments: Sequence[str] | None = None,
    follow: bool = False,
    prefix: bool = True,
    poll_interval: float = 0.15,
) -> Iterator[str]:
    """Yield log lines from a campaign's event stream, optionally following it."""
    root = Path(directory)
    tailer = EventTailer(root / "events")
    phase_filter = set(phases) if phases else None
    experiment_filter = set(experiments) if experiments else None
    while True:
        events = tailer.poll()
        finished = False
        for event in events:
            if event.kind == "campaign_finished":
                finished = True
            if event.kind != "log":
                continue
            if phase_filter is not None and event.phase not in phase_filter:
                continue
            if experiment_filter is not None and event.experiment not in experiment_filter:
                continue
            line = str(event.data.get("line") or "")
            if prefix and (event.phase or event.experiment):
                yield f"[{event.phase or '?'}/{event.experiment or '?'}] {line}"
            else:
                yield line
        if not follow or finished:
            break
        if not events:
            time.sleep(poll_interval)
