"""Campaigns of independent orchestrators with one shared progress display.

A campaign is a declaration of phases, each holding independent experiments.
Every experiment builds its own :class:`~krum.orchestration.Orchestrator` with
its own store, cache, queue and provenance: campaigns share the display and
the event log, never execution state.

The campaign runner emits typed events for every phase, experiment and job.
A local run drives the terminal panel through the same event contract that a
future ``krum watch`` or Slurm worker will consume from JSONL files, so the
display and the execution backend stay independent.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TextIO, cast, runtime_checkable

from ..backends import CampaignControl
from ..ui.progress import Failure, Progress, describe_params, make_progress, progress_stream

__all__ = [
    "Campaign",
    "CampaignEvent",
    "CampaignResult",
    "EventSink",
    "Experiment",
    "JsonlEventSink",
    "Phase",
    "StageResult",
    "read_events",
]


def _json_safe(value: Any) -> Any:
    """Make a value JSON-serialisable for the event log, preserving scalars."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(item) for item in value]
    if isinstance(value, type):
        return value.__qualname__
    return repr(value)


@dataclass(frozen=True, slots=True)
class CampaignEvent:
    """One fact about a campaign, serialisable on its own.

    ``phase`` and ``experiment`` identify the scope, and ``data`` carries the
    flat details each event kind needs. Times are wall-clock seconds so that
    events written by different processes can be merged and replayed.
    """

    kind: str
    campaign: str
    timestamp: float
    phase: str | None = None
    experiment: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Render the event as a JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "kind": self.kind,
            "campaign": self.campaign,
            "timestamp": self.timestamp,
            "data": dict(self.data),
        }
        if self.phase is not None:
            payload["phase"] = self.phase
        if self.experiment is not None:
            payload["experiment"] = self.experiment
        return payload

    def to_json(self) -> str:
        """Render the event as one compact JSON line."""
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"), default=str)

    @classmethod
    def from_json(cls, line: str) -> CampaignEvent:
        """Parse one JSON line written by :meth:`to_json`."""
        payload = json.loads(line)
        return cls(
            kind=str(payload["kind"]),
            campaign=str(payload["campaign"]),
            timestamp=float(payload["timestamp"]),
            phase=payload.get("phase"),
            experiment=payload.get("experiment"),
            data=payload.get("data") or {},
        )


@runtime_checkable
class EventSink(Protocol):
    """Where campaign events are delivered."""

    def emit(self, event: CampaignEvent) -> None:
        """Persist or forward one event."""


class JsonlEventSink:
    """Append events as JSONL, rotating chatty ``log`` events in bounded files."""

    def __init__(
        self,
        path: Path | str,
        *,
        log_max_bytes: int = 10 * 1024 * 1024,
        log_backups: int = 3,
    ) -> None:
        """Open the event file, creating its parent directory.

        ``log`` events are written to a sibling ``<name>.logs.jsonl`` file that
        is rotated once it exceeds ``log_max_bytes``; at most ``log_backups``
        older log segments are kept. Control events stay in ``path`` and are
        never rotated.
        """
        self.path = Path(path)
        self.log_path = self.path.with_name(f"{self.path.stem}.logs.jsonl")
        self._log_max_bytes = max(0, int(log_max_bytes))
        self._log_backups = max(0, int(log_backups))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")
        self._log_handle: Any = None
        self._log_size = 0

    def _log_archive(self, index: int) -> Path:
        """Return the archive path for one retained log segment."""
        return self.log_path.with_name(f"{self.log_path.stem}.{index}.jsonl")

    def _open_log(self) -> None:
        try:
            self._log_size = self.log_path.stat().st_size
        except OSError:
            self._log_size = 0
        self._log_handle = self.log_path.open("a", encoding="utf-8")

    def _rotate_logs(self) -> None:
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        if self._log_backups > 0:
            self._log_archive(self._log_backups).unlink(missing_ok=True)
            for index in range(self._log_backups - 1, 0, -1):
                source = self._log_archive(index)
                if source.exists():
                    os.replace(source, self._log_archive(index + 1))
            if self.log_path.exists():
                os.replace(self.log_path, self._log_archive(1))
        else:
            self.log_path.unlink(missing_ok=True)
        self._open_log()

    def _emit_log(self, line: str) -> None:
        if self._log_handle is None:
            self._open_log()
        encoded_size = len(line.encode("utf-8"))
        if self._log_max_bytes > 0 and self._log_size > 0 and self._log_size + encoded_size > self._log_max_bytes:
            self._rotate_logs()
        self._log_handle.write(line)
        self._log_handle.flush()
        self._log_size += encoded_size

    def emit(self, event: CampaignEvent) -> None:
        """Append one event and flush so watchers can tail the file."""
        line = event.to_json() + "\n"
        if event.kind == "log":
            self._emit_log(line)
        else:
            self._handle.write(line)
            self._handle.flush()

    def close(self) -> None:
        """Close the underlying files."""
        self._handle.close()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def __repr__(self) -> str:
        """Render the sink with its path."""
        return f"{type(self).__qualname__}({str(self.path)!r})"


def read_events(path: Path | str) -> list[CampaignEvent]:
    """Read events from one JSONL file or every JSONL file in a directory.

    Events from several files are merged in timestamp order; blank lines are
    ignored so a partially written last line does not break a replay.
    """
    target = Path(path)
    files = sorted(target.glob("*.jsonl")) if target.is_dir() else [target]
    events: list[CampaignEvent] = []
    for file in files:
        if not file.is_file():
            continue
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(CampaignEvent.from_json(line))
    events.sort(key=lambda event: event.timestamp)
    return events


def _slugify(text: str, limit: int = 32) -> str:
    """Build a filesystem-friendly slug from a campaign or experiment name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return (slug or "krum")[:limit]


def _new_campaign_id(title: str) -> str:
    """Generate a readable, unique campaign identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{_slugify(title, 24)}-{stamp}-{secrets.token_hex(2)}"


def _resolve_campaign_id(campaign_id: str | None, title: str) -> str:
    """Validate an explicit campaign id or generate one from the title."""
    resolved = campaign_id or _new_campaign_id(title)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", resolved):
        raise ValueError(f"invalid campaign id: {resolved!r}")
    return resolved


def _emit_event(
    sink: EventSink,
    campaign_id: str,
    kind: str,
    *,
    phase: str | None = None,
    experiment: str | None = None,
    **data: Any,
) -> None:
    """Emit one campaign event with JSON-safe details."""
    sink.emit(
        CampaignEvent(
            kind=kind,
            campaign=campaign_id,
            timestamp=time.time(),
            phase=phase,
            experiment=experiment,
            data=_json_safe(data),
        )
    )


def _prepare_campaign(
    campaign: Campaign,
    phases: Sequence[str] | None,
    experiments: Sequence[str] | None,
    force: bool | None,
) -> list[tuple[str, list[tuple[Experiment, Any, list[Any]]]]]:
    """Build the selected experiments' orchestrators and plans."""
    prepared: list[tuple[str, list[tuple[Experiment, Any, list[Any]]]]] = []
    for phase_name, phase_experiments in campaign._select(phases, experiments):
        built: list[tuple[Experiment, Any, list[Any]]] = []
        for experiment in phase_experiments:
            orchestrator = experiment.build()
            built.append((experiment, orchestrator, orchestrator.plan(force)))
        prepared.append((phase_name, built))
    return prepared


def _manifest_document(
    campaign: Campaign,
    campaign_id: str,
    backend: str,
    profile_name: str,
    definition_path: str | None,
    prepared: Sequence[tuple[str, list[tuple[Experiment, Any, list[Any]]]]],
) -> dict[str, Any]:
    """Build the manifest persisted in a campaign directory."""
    return {
        "schema": 1,
        "campaign": campaign_id,
        "title": campaign.title,
        "backend": backend,
        "profile": profile_name,
        "definition": definition_path,
        "created": datetime.now(timezone.utc).isoformat(),
        "phases": [
            {
                "name": phase_name,
                "experiments": [
                    {
                        "name": experiment.name,
                        "description": experiment.description,
                        "tags": list(experiment.tags),
                        "expected_seconds": experiment.expected_seconds,
                        "store": str(orchestrator.store.root),
                        "jobs": len(plan),
                        "runs": sum(1 for decision in plan if decision.runs),
                        "resources": _json_safe(dict(experiment.resources)),
                    }
                    for experiment, orchestrator, plan in stages
                ],
            }
            for phase_name, stages in prepared
        ],
    }


def _initial_state(
    campaign: Campaign,
    campaign_id: str,
    backend: str,
    profile_name: str,
    *,
    status: str,
    total_jobs: int,
    total_runs: int,
) -> dict[str, Any]:
    """Build the initial control state written when a campaign starts."""
    return {
        "campaign": campaign_id,
        "title": campaign.title,
        "backend": backend,
        "profile": profile_name,
        "status": status,
        "paused": False,
        "pid": os.getpid(),
        "phase": None,
        "experiment": None,
        "current_job": None,
        "completed": 0,
        "total_jobs": total_jobs,
        "total_runs": total_runs,
        "runs_done": 0,
        "cached": 0,
        "failed": 0,
        "elapsed": 0.0,
        "started": time.time(),
    }


def _summary_counts(summary: Any) -> dict[str, int]:
    """Extract status counts from a :class:`~krum.orchestration.RunSummary`."""
    return {
        "done": int(summary.count("done")),
        "skipped": int(summary.count("skipped")),
        "failed": int(summary.count("failed")),
        "pending": int(summary.pending),
    }


@dataclass(slots=True)
class Experiment:
    """One independent experiment in a campaign.

    Args:
        name: Human-readable name shown in the campaign display.
        build: Callable returning a fresh, independent ``Orchestrator`` with
            its jobs already enqueued. It must not drain the orchestrator.
        finalize: Optional callback called with the orchestrator only when its
            whole drain succeeded, typically to write result artifacts.
        resources: Optional backend-specific resource request (for example
            Slurm partition/GPU options); ignored by the local runner.
        description: Optional researcher-facing description.
        tags: Optional labels for grouping/filtering.
        expected_seconds: Optional rough expected duration used by planning
            when no historical job durations exist yet.
    """

    name: str
    build: Callable[[], Any]
    finalize: Callable[[Any], Any] | None = None
    resources: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    tags: Sequence[str] = ()
    expected_seconds: float | None = None


@dataclass(slots=True)
class Phase:
    """A named group of experiments, executed in order."""

    name: str
    experiments: Sequence[Experiment]
    description: str = ""
    tags: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class StageResult:
    """The outcome of one experiment's drain inside a campaign."""

    phase: str
    experiment: str
    status: str
    seconds: float
    summary: Any | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CampaignResult:
    """The outcome of a complete or stopped campaign drain."""

    campaign_id: str
    directory: Path
    status: str
    seconds: float
    stages: tuple[StageResult, ...]

    def report(self) -> str:
        """Render a compact per-stage report for the end of a campaign."""
        lines = [f"Campaign {self.campaign_id} · {self.status} · {self.seconds:.3f} s"]
        for stage in self.stages:
            detail = ""
            if stage.summary is not None:
                detail = f"  ({stage.summary})"
            if stage.error:
                detail = f"  ({stage.error.splitlines()[0]})"
            lines.append(f"  {stage.status:<7} {stage.phase}/{stage.experiment}  {stage.seconds:.3f} s{detail}")
        return "\n".join(lines)


class _CapturedStream:
    """Replace stdout/stderr during a job and forward lines as log events."""

    def __init__(self, stage: StageProgress, original: TextIO) -> None:
        self._stage = stage
        self._original = original
        self._buffer = ""

    def write(self, text: str) -> int:
        """Buffer text and emit each completed line."""
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._stage._captured_line(line.rstrip("\r"), self._original)
        return len(text)

    def flush(self) -> None:
        """Emit a trailing partial line."""
        if self._buffer:
            self._stage._captured_line(self._buffer.rstrip("\r"), self._original)
            self._buffer = ""

    def isatty(self) -> bool:
        """Jobs writing to stdout see a non-terminal capture stream."""
        return False


class StageProgress:
    """Translate one experiment's drain callbacks into campaign events.

    Each orchestrator owns its own drain lifecycle, but its progress calls are
    forwarded to the campaign's single display and event sink. The orchestrator
    never sees the campaign state, only this per-stage adapter.
    """

    def __init__(
        self,
        ui: Progress,
        sink: EventSink,
        campaign: str,
        phase: str,
        experiment: str,
        total: int,
        runs_total: int,
        control: CampaignControl | None = None,
        base_counts: Mapping[str, int] | None = None,
        index: int = 0,
        total_stages: int = 1,
        event_context: Mapping[str, Any] | None = None,
    ) -> None:
        """Bind the stage adapter to the shared UI and its event sink."""
        self._ui = ui
        self._sink = sink
        self._campaign = campaign
        self._phase = phase
        self._experiment = experiment
        self._label = f"{phase}/{experiment}"
        self.total = total
        self.runs_total = runs_total
        self._control = control
        self._base_counts = dict(base_counts or {})
        self._local_completed = 0
        self._local_runs = 0
        self._local_failed = 0
        self._active_key: str | None = None
        self._pending_cached: tuple[str, str] | None = None
        self._last_description = ""
        self._event_context = dict(event_context or {})
        self._attempts: dict[str, int] = {}
        self.skip_requested = False
        set_context = getattr(ui, "set_context", None)
        if callable(set_context):
            set_context(phase, experiment, index, total_stages)

    def _sync_state(self, **changes: Any) -> None:
        """Mirror progress into the campaign state file for control commands."""
        if self._control is None:
            return
        ui_completed = getattr(self._ui, "completed", None)
        ui_runs = getattr(self._ui, "runs_done", None)
        ui_cached = getattr(self._ui, "cached", None)
        ui_failed = getattr(self._ui, "failed", None)
        completed = (
            ui_completed
            if isinstance(ui_completed, int)
            else self._base_counts.get("completed", 0) + self._local_completed
        )
        runs_done = ui_runs if isinstance(ui_runs, int) else self._base_counts.get("runs_done", 0) + self._local_runs
        cached = ui_cached if isinstance(ui_cached, int) else max(completed - runs_done, 0)
        failed = ui_failed if isinstance(ui_failed, int) else self._base_counts.get("failed", 0) + self._local_failed
        payload: dict[str, Any] = {
            "phase": self._phase,
            "experiment": self._experiment,
            "completed": completed,
            "runs_done": runs_done,
            "cached": cached,
            "failed": failed,
        }
        elapsed = getattr(self._ui, "elapsed", None)
        if callable(elapsed):
            payload["elapsed"] = round(float(elapsed()), 6)
        payload.update(changes)
        self._control.update(**{key: value for key, value in payload.items() if value is not None})

    def _emit(self, kind: str, **data: Any) -> None:
        payload = dict(data)
        for key, value in self._event_context.items():
            payload.setdefault(key, value)
        _emit_event(
            self._sink,
            self._campaign,
            kind,
            phase=self._phase,
            experiment=self._experiment,
            **payload,
        )

    @property
    def interactive(self) -> bool:
        """Whether the shared display is an interactive terminal panel."""
        return bool(getattr(self._ui, "interactive", False))

    def _prefixed(self, description: str) -> str:
        return f"{self._label} · {description}" if description else self._label

    def describe(self, description: str = "") -> None:
        """Record the current job label and refresh the shared display."""
        self._last_description = description
        self._ui.describe(self._prefixed(description))

    def mark_running(self, key: str, description: str, path: Path | None = None) -> None:
        """Emit ``job_started`` and show the job in the shared panel."""
        self._active_key = key
        self._pending_cached = None
        self._last_description = description
        attempt = self._attempts.get(key, 0) + 1
        self._attempts[key] = attempt
        self._emit("job_started", key=key, description=description, path=path, attempt=attempt)
        mark = getattr(self._ui, "mark_running", None)
        if callable(mark):
            mark(key, self._prefixed(description), path)
        else:
            self._ui.describe(self._prefixed(description))
        self._sync_state(status="running", current_job=description)

    def mark_cached(self, key: str, description: str) -> None:
        """Remember a cached job until ``advance`` records its count."""
        self._pending_cached = (key, description)
        self._last_description = description
        mark = getattr(self._ui, "mark_cached", None)
        if callable(mark):
            mark(key, self._prefixed(description))

    def advance(self, *, ran: bool, rerun: bool = False, duration: float = 0.0, description: str = "") -> None:
        """Emit one completion event and update the global counters."""
        if ran:
            self._emit(
                "job_done",
                key=self._active_key,
                description=description or self._last_description,
                seconds=duration,
                rerun=rerun,
                attempt=self._attempts.get(self._active_key or "", 0) or None,
            )
        else:
            if self._pending_cached is not None:
                key, cached_description = self._pending_cached
            else:
                key, cached_description = None, description
            self._emit("job_cached", key=key, description=cached_description)
        self._pending_cached = None
        self._local_completed += 1
        if ran:
            self._local_runs += 1
        self._ui.advance(
            ran=ran,
            rerun=rerun,
            duration=duration,
            description=self._prefixed(description),
        )
        self._sync_state(current_job=None)

    def fail(self, failure: Failure) -> None:
        """Emit ``job_failed`` and display the failure in the shared panel."""
        contextual = replace(
            failure,
            campaign=failure.campaign or self._campaign,
            phase=failure.phase or self._phase,
            experiment=failure.experiment or self._experiment,
        )
        self._emit(
            "job_failed",
            key=contextual.key,
            description=describe_params(contextual.params, limit=None),
            params=_json_safe(dict(contextual.params)),
            error=contextual.error,
            path=contextual.path,
            attempt=self._attempts.get(contextual.key, 1),
        )
        self._local_failed += 1
        self._ui.fail(contextual)
        self._sync_state(current_job=contextual.key)

    def failure_action(self) -> str:
        """Ask the shared panel whether to retry, skip or quit after a failure."""
        decide = getattr(self._ui, "failure_action", None)
        action = str(decide()) if callable(decide) else "quit"
        if action == "skip":
            self.skip_requested = True
        return action

    def metric(self, name: str, step: Any, value: Any) -> None:
        """Emit a live job-progress event and forward it to the shared UI."""
        self._emit(
            "job_progress",
            key=self._active_key,
            name=str(name),
            step=_json_safe(step),
            value=_json_safe(value),
            attempt=self._attempts.get(self._active_key or "", 1),
        )
        forward_job = getattr(self._ui, "job_metric", None)
        if callable(forward_job):
            forward_job(self._active_key or "", str(name), step, value)
            return
        forward = getattr(self._ui, "metric", None)
        if callable(forward):
            forward(str(name), step, value)

    def retry_job(self, key: str) -> None:
        """Emit ``job_retry`` and reset the job in the shared panel."""
        self._emit("job_retry", key=key, attempt=self._attempts.get(key, 1))
        self._local_failed = max(self._local_failed - 1, 0)
        retry = getattr(self._ui, "retry_job", None)
        if callable(retry):
            retry(key)
        self._sync_state(status="running", current_job=key)

    def quit_requested(self) -> bool:
        """Whether the user asked the campaign to stop after the current job."""
        check = getattr(self._ui, "quit_requested", None)
        ui_quit = bool(check()) if callable(check) else False
        return ui_quit or (self._control is not None and self._control.cancel_requested())

    def pause(self) -> None:
        """Block before the next job while a pause request is pending.

        Cancelling or asking the UI to quit also releases the wait. Pausing is
        cooperative: the job already running always finishes first.
        """
        if self._control is None or not self._control.pause_requested():
            return
        self._control.update(status="paused", paused=True)
        self._emit("campaign_paused", campaign=self._campaign)
        set_paused = getattr(self._ui, "set_paused", None)
        if callable(set_paused):
            set_paused(True)
        show = getattr(self._ui, "log", None)
        if self.interactive and callable(show):
            show(f"paused · run `krum resume {self._campaign}` to continue")
        try:
            while self._control.pause_requested() and not self._control.cancel_requested():
                if _ui_quit_requested(self._ui):
                    break
                time.sleep(0.1)
        finally:
            if callable(set_paused):
                set_paused(False)
        self._control.update(status="running", paused=False)
        self._emit("campaign_resumed", campaign=self._campaign, cancelled=self._control.cancel_requested())
        self._sync_state()

    def log(self, line: str) -> None:
        """Emit one log line and show it above the panel when interactive."""
        self._emit("log", line=line)
        show = getattr(self._ui, "log", None)
        if self.interactive and callable(show):
            show(line)

    def _captured_line(self, line: str, original: TextIO) -> None:
        self.log(line)
        if not self.interactive:
            original.write(line + "\n")
            original.flush()

    @contextmanager
    def capture_output(self) -> Generator[None, None, None]:
        """Capture a running job's stdout/stderr as campaign log events."""
        out = _CapturedStream(self, sys.stdout)
        err = _CapturedStream(self, sys.stderr)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            out.flush()
            err.flush()

    def close(self) -> None:
        """Do nothing: the campaign owns the shared display's lifecycle."""


class Campaign:
    """A sequence of phases and independent experiments with shared progress."""

    def __init__(
        self,
        title: str,
        phases: Sequence[Phase],
        *,
        root: Path | str = Path(".krum/campaigns"),
    ) -> None:
        """Declare a campaign and where its event logs are written."""
        self.title = title
        self.phases = tuple(phases)
        self.root = Path(root)

    def __repr__(self) -> str:
        """Render the campaign with its title and phase count."""
        return f"{type(self).__qualname__}({self.title!r}, phases={len(self.phases)})"

    def _select(
        self,
        phases: Sequence[str] | None,
        experiments: Sequence[str] | None,
    ) -> list[tuple[str, list[Experiment]]]:
        known_phases = {phase.name for phase in self.phases}
        if phases is not None:
            missing = sorted(set(phases) - known_phases)
            if missing:
                raise ValueError(f"unknown phase(s): {', '.join(missing)}")
        selected_phase_names = set(phases) if phases is not None else known_phases
        known_experiments = {
            experiment.name
            for phase in self.phases
            if phase.name in selected_phase_names
            for experiment in phase.experiments
        }
        if experiments is not None:
            missing_experiments = sorted(set(experiments) - known_experiments)
            if missing_experiments:
                raise ValueError(f"unknown experiment(s): {', '.join(missing_experiments)}")
        selected_experiment_names = set(experiments) if experiments is not None else None
        selected: list[tuple[str, list[Experiment]]] = []
        for phase in self.phases:
            if phase.name not in selected_phase_names:
                continue
            chosen = [
                experiment
                for experiment in phase.experiments
                if selected_experiment_names is None or experiment.name in selected_experiment_names
            ]
            if chosen:
                selected.append((phase.name, chosen))
        if not selected:
            raise ValueError("no experiment selected by the requested filters")
        return selected

    def run(
        self,
        *,
        phases: Sequence[str] | None = None,
        experiments: Sequence[str] | None = None,
        force: bool | None = None,
        progress: bool | TextIO | Progress = True,
        campaign_id: str | None = None,
        backend: str = "local",
        profile: str | None = None,
        definition: Path | str | None = None,
        keep_going: bool = False,
    ) -> CampaignResult:
        """Run every selected phase and experiment in order.

        Args:
            phases: Restrict the run to these phase names.
            experiments: Restrict the run to these experiment names.
            force: Override every orchestrator's own force setting.
            progress: How to draw the campaign display, with the same meaning
                as on ``Orchestrator``.
            campaign_id: Explicit identifier for the event log directory.
            backend: Execution backend name; only ``local`` executes inline.
            profile: Profile name recorded with the campaign for control commands.
            definition: Path of the declaration file, recorded so ``krum retry``
                can reload the same campaign later.
            keep_going: Continue with later experiments after a failure instead
                of stopping the campaign immediately.

        Returns:
            The per-stage campaign result.

        Raises:
            RunFailed: If an experiment failed; the failure is re-raised after
                the display and campaign event log have been closed.
        """
        backend = backend.lower()
        profile_name = profile or "local"
        if backend != "local":
            raise ValueError(f"backend {backend!r} cannot run synchronously in this version; only 'local' is supported")
        prepared = _prepare_campaign(self, phases, experiments, force)
        total_jobs = sum(len(plan) for _, stages in prepared for _, _, plan in stages)
        total_runs = sum(
            sum(1 for decision in plan if decision.runs) for _, stages in prepared for _, _, plan in stages
        )
        total_stages = sum(len(batch) for _, batch in prepared)
        campaign_id = _resolve_campaign_id(campaign_id, self.title)
        directory = self.root / campaign_id
        events_dir = directory / "events"
        events_dir.mkdir(parents=True, exist_ok=True)
        definition_path = str(Path(definition).resolve()) if definition is not None else None
        manifest = _manifest_document(self, campaign_id, backend, profile_name, definition_path, prepared)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        control = CampaignControl(directory)
        control.reset(
            _initial_state(
                self,
                campaign_id,
                backend,
                profile_name,
                status="running",
                total_jobs=total_jobs,
                total_runs=total_runs,
            )
        )

        if isinstance(progress, Progress):
            ui = progress
        else:
            stream = progress_stream(progress)
            ui = make_progress(total_jobs, total_runs, stream=stream)
        if hasattr(ui, "heading"):
            setattr(ui, "heading", self.title)  # noqa: B010
        if hasattr(ui, "summary_title"):
            setattr(ui, "summary_title", f"Campaign {self.title} complete")  # noqa: B010
        set_control = getattr(ui, "set_campaign_control", None)
        if callable(set_control):
            set_control(control)

        campaign_sink = JsonlEventSink(events_dir / "campaign.jsonl")
        sinks: list[JsonlEventSink] = [campaign_sink]

        def emit(
            target: JsonlEventSink, kind: str, *, phase: str | None = None, experiment: str | None = None, **data: Any
        ) -> None:
            _emit_event(target, campaign_id, kind, phase=phase, experiment=experiment, **data)

        started = perf_counter()
        stages: list[StageResult] = []

        def record_stage(
            sink: JsonlEventSink,
            phase_name: str,
            experiment: Experiment,
            *,
            status: str,
            seconds: float,
            summary: Any,
            error: str | None = None,
        ) -> None:
            details: dict[str, Any] = {"status": status, "seconds": seconds, **_summary_counts(summary)}
            if error is not None:
                details["error"] = error
            emit(sink, "experiment_finished", phase=phase_name, experiment=experiment.name, **details)
            stages.append(StageResult(phase_name, experiment.name, status, seconds, summary, error))

        failure: BaseException | None = None
        status = "done"
        stopped = False
        processed = 0
        had_failure = False
        try:
            emit(
                campaign_sink,
                "campaign_started",
                title=self.title,
                total_jobs=total_jobs,
                total_runs=total_runs,
                phases=[name for name, _ in prepared],
            )
            for phase_name, batch in prepared:
                if stopped or _stop_requested(ui, control):
                    stopped = True
                    if control.cancel_requested():
                        status = "cancelled"
                    break
                control.update(phase=phase_name, experiment=None, current_job=None, status="running")
                emit(campaign_sink, "phase_started", phase=phase_name)
                phase_started = perf_counter()
                phase_status = "done"
                phase_completed = 0
                for experiment, orchestrator, plan in batch:
                    if stopped or _stop_requested(ui, control):
                        stopped = True
                        cancelled = control.cancel_requested()
                        phase_status = "cancelled" if cancelled else "stopped"
                        if cancelled:
                            status = "cancelled"
                        break
                    control.update(phase=phase_name, experiment=experiment.name, current_job=None, status="running")
                    sink = JsonlEventSink(events_dir / f"{_slugify(phase_name)}--{_slugify(experiment.name)}.jsonl")
                    sinks.append(sink)
                    runs = sum(1 for decision in plan if decision.runs)
                    emit(
                        sink,
                        "experiment_started",
                        phase=phase_name,
                        experiment=experiment.name,
                        total_jobs=len(plan),
                        total_runs=runs,
                        index=processed,
                        resources=_json_safe(dict(experiment.resources)),
                    )
                    stage_started = perf_counter()
                    done_before = sum(stage.summary.count("done") for stage in stages if stage.summary)
                    skipped_before = sum(stage.summary.count("skipped") for stage in stages if stage.summary)
                    failed_before = sum(stage.summary.count("failed") for stage in stages if stage.summary)
                    stage_progress = StageProgress(
                        ui,
                        sink,
                        campaign_id,
                        phase_name,
                        experiment.name,
                        len(plan),
                        runs,
                        control,
                        {
                            "completed": done_before + skipped_before,
                            "runs_done": done_before,
                            "failed": failed_before,
                        },
                        index=processed,
                        total_stages=total_stages,
                    )
                    try:
                        summary = orchestrator.drain(force, progress=stage_progress)
                    except RunFailed as error:
                        summary = error.summary
                        seconds = perf_counter() - stage_started
                        record_stage(
                            sink,
                            phase_name,
                            experiment,
                            status="failed",
                            seconds=seconds,
                            summary=summary,
                            error=str(error),
                        )
                        had_failure = True
                        phase_status = "failed"
                        keep = keep_going or stage_progress.skip_requested
                        if not keep:
                            failure = error
                            status = "failed"
                            stopped = True
                            control.update(status="failed", phase=phase_name, experiment=experiment.name)
                            break
                        control.update(status="running", phase=phase_name, experiment=experiment.name)
                        continue
                    seconds = perf_counter() - stage_started
                    if summary.pending:
                        cancelled = control.cancel_requested()
                        stage_status = "cancelled" if cancelled else "stopped"
                        status = stage_status
                        phase_status = stage_status
                        stopped = True
                        record_stage(
                            sink, phase_name, experiment, status=stage_status, seconds=seconds, summary=summary
                        )
                        control.update(status=stage_status, phase=phase_name, experiment=experiment.name)
                        break
                    if experiment.finalize is not None:
                        try:
                            experiment.finalize(orchestrator)
                        except Exception as error:
                            record_stage(
                                sink,
                                phase_name,
                                experiment,
                                status="failed",
                                seconds=seconds,
                                summary=summary,
                                error=f"finalize failed: {error}",
                            )
                            had_failure = True
                            phase_status = "failed"
                            if not keep_going:
                                failure = error
                                status = "failed"
                                stopped = True
                                control.update(status="failed", phase=phase_name, experiment=experiment.name)
                                break
                            control.update(status="running", phase=phase_name, experiment=experiment.name)
                            continue
                    record_stage(sink, phase_name, experiment, status="done", seconds=seconds, summary=summary)
                    phase_completed += 1
                    processed += 1
                    if _stop_requested(ui, control):
                        stopped = True
                        if len(stages) < total_stages:
                            cancelled = control.cancel_requested()
                            status = "cancelled" if cancelled else "stopped"
                            phase_status = status
                emit(
                    campaign_sink,
                    "phase_finished",
                    phase=phase_name,
                    status=phase_status if not stopped or phase_status != "done" else "stopped",
                    seconds=perf_counter() - phase_started,
                    completed=phase_completed,
                )
                if stopped:
                    break
        except KeyboardInterrupt as error:
            failure = error
            status = "interrupted"
        except BaseException as error:
            failure = error
            status = "failed"
        finally:
            seconds = perf_counter() - started
            if had_failure and status == "done":
                status = "failed"
            if status in {"done", "stopped", "cancelled"} and control.cancel_requested() and len(stages) < total_stages:
                status = "cancelled"
            emit(
                campaign_sink,
                "campaign_finished",
                status=status,
                seconds=seconds,
                **cast(dict[str, Any], _campaign_counts(stages)),
            )
            control.update(
                status=status,
                paused=False,
                seconds=round(seconds, 6),
                completed=getattr(ui, "completed", None),
                runs_done=getattr(ui, "runs_done", None),
                cached=getattr(ui, "cached", None),
                failed=getattr(ui, "failed", None),
            )
            summary_document = {
                "schema": 1,
                "campaign": campaign_id,
                "title": self.title,
                "backend": backend,
                "profile": profile_name,
                "definition": definition_path,
                "status": status,
                "seconds": round(seconds, 6),
                "totals": _campaign_counts(stages),
                "experiments": [
                    {
                        "phase": stage.phase,
                        "experiment": stage.experiment,
                        "status": stage.status,
                        "seconds": round(stage.seconds, 6),
                        "counts": _summary_counts(stage.summary) if stage.summary is not None else None,
                        "error": stage.error,
                    }
                    for stage in stages
                ],
            }
            (directory / "summary.json").write_text(
                json.dumps(summary_document, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            for sink in sinks:
                sink.close()
            ui.close()
        if failure is not None:
            raise failure
        return CampaignResult(campaign_id, directory, status, seconds, tuple(stages))


def _ui_quit_requested(ui: Progress) -> bool:
    """Read the shared display's quit request when it has one."""
    check = getattr(ui, "quit_requested", None)
    return bool(check()) if callable(check) else False


def _stop_requested(ui: Progress, control: CampaignControl) -> bool:
    """Whether the display or a control command asked the campaign to stop."""
    return _ui_quit_requested(ui) or control.cancel_requested()


def _campaign_counts(stages: Sequence[StageResult]) -> dict[str, int]:
    """Aggregate outcome counts over all recorded campaign stages."""
    counts = {"done": 0, "skipped": 0, "failed": 0, "pending": 0}
    for stage in stages:
        if stage.summary is not None:
            for key, value in _summary_counts(stage.summary).items():
                counts[key] += value
    return counts


# Imported late to keep the module importable while the orchestrator package
# is still initializing; it is only needed when a drain actually fails.
from ..core.orchestrator import RunFailed  # noqa: E402
