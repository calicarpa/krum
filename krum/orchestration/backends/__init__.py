"""Campaign control files and state snapshots."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["CampaignControl"]

_STATE_FILE = "state.json"
_CONTROL_DIR = "control"
_PAUSE_FILE = "pause"
_CANCEL_FILE = "cancel"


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
