"""Campaign control backends and the local control protocol.

A backend knows how to pause, resume, cancel and report campaigns for one
execution system. The local backend coordinates with a foreground ``krum run``
through small control files inside the campaign directory. Future cluster
backends (Slurm, SSH, Kubernetes, ...) implement the same protocol and can be
registered by third-party packages under the ``krum.backends`` entry point
group.
"""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from ..config import Profile

__all__ = [
    "Backend",
    "CampaignControl",
    "CampaignHandle",
    "ExperimentSubmission",
    "LocalBackend",
    "PhaseSubmission",
    "SubmitBackend",
    "SubmissionRequest",
    "get_backend",
    "register_backend",
]


@dataclass(frozen=True, slots=True)
class ExperimentSubmission:
    """One experiment selected for submission to an execution backend."""

    name: str
    resources: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PhaseSubmission:
    """One phase of a submitted campaign."""

    name: str
    experiments: tuple[ExperimentSubmission, ...]


@dataclass(frozen=True, slots=True)
class SubmissionRequest:
    """A generic, backend-independent campaign submission."""

    campaign_id: str
    title: str
    directory: Path
    root: Path
    definition: Path
    profile: Profile
    phases: tuple[PhaseSubmission, ...]
    dry_run: bool = False


_STATE_FILE = "state.json"
_CONTROL_DIR = "control"
_PAUSE_FILE = "pause"
_CANCEL_FILE = "cancel"
_TERMINAL_STATUSES = {"done", "failed", "stopped", "cancelled", "interrupted"}


@dataclass(frozen=True, slots=True)
class CampaignHandle:
    """What a control command knows about an existing campaign."""

    campaign_id: str
    directory: Path
    manifest: Mapping[str, Any]
    profile: Profile


class CampaignControl:
    """Read and write a campaign's local control files and state snapshot."""

    def __init__(self, directory: Path | str) -> None:
        """Bind to one campaign directory."""
        self.directory = Path(directory)
        self.control_dir = self.directory / _CONTROL_DIR
        self.pause_file = self.control_dir / _PAUSE_FILE
        self.cancel_file = self.control_dir / _CANCEL_FILE
        self.state_file = self.directory / _STATE_FILE
        self._state: dict[str, Any] = self.read_state()

    def read_state(self) -> dict[str, Any]:
        """Read the last state snapshot, or an empty mapping if absent."""
        if not self.state_file.is_file():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return dict(data) if isinstance(data, Mapping) else {}

    def reset(self, initial: Mapping[str, Any]) -> None:
        """Clear stale control requests and write the initial state."""
        self.control_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.pause_file, self.cancel_file):
            path.unlink(missing_ok=True)
        self._state = dict(initial)
        self._write()

    def update(self, **changes: Any) -> dict[str, Any]:
        """Merge fields into the state snapshot and persist it atomically."""
        if not self._state:
            self._state = self.read_state()
        self._state.update(changes)
        self._state["updated"] = datetime.now(timezone.utc).isoformat()
        self._write()
        return dict(self._state)

    def _write(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.state_file)

    def request_pause(self) -> None:
        """Ask the running controller to pause before its next job."""
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.pause_file.touch()

    def request_resume(self) -> None:
        """Remove a pause request so the controller can continue."""
        self.pause_file.unlink(missing_ok=True)

    def request_cancel(self) -> None:
        """Ask the running controller to stop after its current job."""
        self.control_dir.mkdir(parents=True, exist_ok=True)
        self.cancel_file.touch()

    def pause_requested(self) -> bool:
        """Whether a pause request is currently pending."""
        return self.pause_file.exists()

    def cancel_requested(self) -> bool:
        """Whether a cancel request is currently pending."""
        return self.cancel_file.exists()


class Backend(Protocol):
    """Control interface implemented by local and future remote backends."""

    name: str

    def pause(self, handle: CampaignHandle) -> str:
        """Request that a campaign pause before its next job."""

    def resume(self, handle: CampaignHandle) -> str:
        """Resume a paused campaign."""

    def cancel(self, handle: CampaignHandle, *, force: bool = False) -> str:
        """Request that a campaign stop."""

    def status(self, handle: CampaignHandle) -> Mapping[str, Any]:
        """Return a JSON-serializable snapshot of the campaign state."""


class SubmitBackend(Protocol):
    """Optional execution interface for backends that accept new campaigns."""

    name: str

    def submit(self, request: SubmissionRequest) -> str:
        """Submit a campaign definition and return a human-readable summary."""


def _pid_alive(pid: Any) -> bool:
    """Whether a numeric process id still refers to a live process."""
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class LocalBackend:
    """Control foreground local campaigns through their control files."""

    name = "local"

    def _control(self, handle: CampaignHandle) -> CampaignControl:
        return CampaignControl(handle.directory)

    def _snapshot(self, handle: CampaignHandle) -> dict[str, Any]:
        control = self._control(handle)
        state = control.read_state()
        status = str(state.get("status") or "unknown")
        pid = state.get("pid")
        alive = _pid_alive(pid)
        if status in {"running", "paused"} and not alive:
            status = "stale"
        return {
            "campaign": handle.campaign_id,
            "title": handle.manifest.get("title"),
            "backend": handle.manifest.get("backend", self.name),
            "profile": handle.manifest.get("profile") or handle.profile.name,
            "status": status,
            "pid": pid,
            "alive": alive,
            "phase": state.get("phase"),
            "experiment": state.get("experiment"),
            "current_job": state.get("current_job"),
            "completed": state.get("completed"),
            "total_jobs": state.get("total_jobs"),
            "runs_done": state.get("runs_done"),
            "cached": state.get("cached"),
            "failed": state.get("failed"),
            "elapsed": state.get("elapsed"),
            "pause_requested": control.pause_requested(),
            "cancel_requested": control.cancel_requested(),
            "updated": state.get("updated"),
        }

    def pause(self, handle: CampaignHandle) -> str:
        """Ask a running local campaign to pause after the current job."""
        control = self._control(handle)
        status = self._snapshot(handle)
        if status["status"] in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is already {status['status']}"
        if status["status"] == "stale":
            return f"campaign {handle.campaign_id} is not running (stale pid {status['pid']})"
        if not status["alive"] and status["status"] not in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is not running"
        if control.pause_requested():
            return f"pause already requested for campaign {handle.campaign_id}"
        control.request_pause()
        return f"pause requested for campaign {handle.campaign_id}; it will stop before the next job"

    def resume(self, handle: CampaignHandle) -> str:
        """Remove a pending pause request from a local campaign."""
        control = self._control(handle)
        status = self._snapshot(handle)
        if status["status"] in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is already {status['status']}"
        if status["status"] == "stale":
            return f"campaign {handle.campaign_id} is not running (stale pid {status['pid']})"
        if not status["alive"] and status["status"] not in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is not running"
        if not control.pause_requested() and status["status"] != "paused":
            return f"campaign {handle.campaign_id} is not paused"
        control.request_resume()
        return f"resume requested for campaign {handle.campaign_id}"

    def cancel(self, handle: CampaignHandle, *, force: bool = False) -> str:
        """Ask a running local campaign to stop after the current job."""
        control = self._control(handle)
        status = self._snapshot(handle)
        if status["status"] in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is already {status['status']}"
        if status["status"] == "stale":
            return f"campaign {handle.campaign_id} is not running (stale pid {status['pid']})"
        if not status["alive"] and status["status"] not in _TERMINAL_STATUSES:
            return f"campaign {handle.campaign_id} is not running"
        control.request_cancel()
        control.request_resume()
        if force:
            pid = status.get("pid")
            if isinstance(pid, int) and _pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGINT)
                except OSError:
                    pass
            return f"force cancel sent to campaign {handle.campaign_id}"
        return f"cancel requested for campaign {handle.campaign_id}; it will stop after the current job"

    def status(self, handle: CampaignHandle) -> Mapping[str, Any]:
        """Return a snapshot of a local campaign and its running process."""
        return self._snapshot(handle)


_BACKENDS: dict[str, Backend] = {}


def register_backend(backend: Backend) -> None:
    """Register a backend instance under its lower-case name.

    Third-party packages can expose backends automatically as Python entry
    points in the ``krum.backends`` group; direct registration is also useful
    for applications and tests.
    """
    name = str(getattr(backend, "name", "")).lower()
    if not name:
        raise ValueError("a backend must define a non-empty name")
    _BACKENDS[name] = backend


def get_backend(name: str) -> Backend:
    """Resolve a backend by name, including installed ``krum.backends`` plugins."""
    key = name.lower()
    if key in _BACKENDS:
        return _BACKENDS[key]
    if key == "slurm":
        from .slurm import SlurmBackend

        backend = SlurmBackend()
        register_backend(backend)
        return backend
    try:
        from importlib.metadata import entry_points

        for entry in entry_points(group="krum.backends"):
            if entry.name.lower() != key:
                continue
            loaded = entry.load()
            backend = loaded() if isinstance(loaded, type) else loaded
            register_backend(backend)
            return _BACKENDS[key]
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"could not load backend {name!r} from entry points: {error}") from error
    available = ", ".join(sorted(_BACKENDS)) or "(none)"
    raise ValueError(
        f"unknown backend {name!r}; available backends: {available}. "
        "Custom backends can be registered through the 'krum.backends' entry point group."
    )


register_backend(LocalBackend())
