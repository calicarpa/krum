"""Live progress display for orchestrator drains.

A drain runs a queue of jobs. On an interactive terminal it can show how far
the sweep has got, the elapsed time and an estimated time remaining. The
estimate is based on the jobs that actually executed, so a sweep that mostly
reuses cached results does not overstate how long is left.

The display degrades gracefully. ``rich`` ships with krum and powers the
interactive panel on a wide terminal, while a plain ANSI line takes over on
narrow or non-interactive streams, and nothing at all is drawn when the output
is not a terminal. ``rich`` is imported lazily, only when a drain needs it.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import threading
import time
from collections import deque
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TextIO, runtime_checkable

from krum import __version__

__all__ = [
    "Failure",
    "NullProgress",
    "Progress",
    "describe_params",
    "failure_json",
    "failure_markdown",
    "failure_prompt",
    "make_progress",
    "progress_stream",
]

_BANNER_LOGO = (
    "██╗  ██╗██████╗ ██╗   ██╗███╗   ███╗",
    "██║ ██╔╝██╔══██╗██║   ██║████╗ ████║",
    "█████╔╝ ██████╔╝██║   ██║██╔████╔██║",
    "██╔═██╗ ██╔══██╗██║   ██║██║╚██╔╝██║",
    "██║  ██╗██║  ██║╚██████╔╝██║ ╚═╝ ██║",
    "╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═╝",
)
_TUI_MARK = "◈"
_BANNER_WIDTH = max(len(line) for line in _BANNER_LOGO)
_BANNER = tuple("    " + line for line in _BANNER_LOGO) + (
    "    " + f"the Library · v{__version__}".center(_BANNER_WIDTH).rstrip(),
)
_TUI_MIN_WIDTH = 60


def _banner_lines() -> tuple[str, ...]:
    """The krum wordmark printed once when a drain starts interactively."""
    return _BANNER


def _is_tty(stream: TextIO) -> bool:
    """Whether a stream claims to be an interactive terminal."""
    return bool(getattr(stream, "isatty", lambda: False)())


def _tui_allowed(stream: TextIO) -> bool:
    """Whether the interactive panel should be used for ``stream``."""
    if not _is_tty(stream):
        return False
    term = os.environ.get("TERM", "").lower()
    if term in {"dumb", "unknown"} or os.environ.get("TTY_COMPATIBLE") == "0" or os.environ.get("FORCE_COLOR") == "":
        return False
    if (
        os.environ.get("CI")
        or os.environ.get("KRUM_NO_TUI")
        or os.environ.get("KRUM_TUI", "").lower()
        in {
            "0",
            "false",
            "plain",
            "off",
        }
    ):
        return False
    return shutil.get_terminal_size(fallback=(80, 24)).columns >= _TUI_MIN_WIDTH


def describe_params(params: Mapping[str, Any], limit: int | None = 80) -> str:
    """Render a job's parameters as a ``k=v · k=v`` string.

    Class values are shortened to their qualified name, and the whole string
    is capped so a wide sweep does not fill the terminal. Pass ``limit=None``
    to keep every parameter, which is what a failure report does.
    """
    parts: list[str] = []
    for name, value in params.items():
        if isinstance(value, type):
            value = value.__qualname__
        parts.append(f"{name}={value}")
    text = " · ".join(parts)
    if limit is not None and len(text) > limit:
        text = text[: limit - 1] + "…"
    return text or "(no params)"


@dataclass(frozen=True, slots=True)
class Failure:
    """What a failed job needs to be diagnosed from the console.

    Carries the job's identity, the parameters it ran with, the folder its
    traceback was written to, and the traceback itself.
    """

    key: str
    params: Mapping[str, Any]
    error: str
    path: Path | None = None
    campaign: str | None = None
    phase: str | None = None
    experiment: str | None = None


def failure_markdown(failure: Failure) -> str:
    """Render a failure as Markdown for pasting into an issue or a chat."""
    lines = [f"# Job failed: `{failure.key}`", ""]
    if failure.campaign is not None:
        lines.append(f"- **Campaign:** `{failure.campaign}`")
    if failure.phase is not None or failure.experiment is not None:
        lines.append(f"- **Phase / experiment:** `{failure.phase or '?'} / {failure.experiment or '?'}`")
    if failure.path is not None:
        lines.append(f"- **Folder:** `{failure.path}`")
    lines.append(f"- **Params:** `{describe_params(failure.params, limit=None)}`")
    lines.extend(["", "```text", failure.error.rstrip(), "```"])
    return "\n".join(lines)


def failure_json(failure: Failure) -> str:
    """Render a failure as indented JSON for tooling and agents."""
    payload: dict[str, Any] = {
        "key": failure.key,
        "params": dict(failure.params),
        "folder": None if failure.path is None else str(failure.path),
        "error": failure.error,
    }
    if failure.campaign is not None:
        payload["campaign"] = failure.campaign
    if failure.phase is not None:
        payload["phase"] = failure.phase
    if failure.experiment is not None:
        payload["experiment"] = failure.experiment
    return json.dumps(payload, indent=2, default=str)


def failure_prompt(failure: Failure) -> str:
    """Render a failure as a short agent prompt for diagnosing and fixing it."""
    lines = ["A krum job failed. Diagnose the failure and propose a fix.", ""]
    if failure.campaign is not None:
        lines.append(f"- Campaign: {failure.campaign}")
    if failure.phase is not None or failure.experiment is not None:
        lines.append(f"- Phase / experiment: {failure.phase or '?'} / {failure.experiment or '?'}")
    lines.append(f"- Job key: {failure.key}")
    lines.append(f"- Parameters: {describe_params(failure.params, limit=None)}")
    if failure.path is not None:
        lines.append(f"- Job folder: {failure.path}")
    if failure.campaign is not None:
        lines.append(f"- After fixing, retry with: krum retry {failure.campaign}")
    lines.extend([
        "",
        "Traceback:",
        "```text",
        failure.error.rstrip(),
        "```",
        "",
        "Use the traceback to locate the failing source line, explain the root cause, "
        "and make the minimal fix. If the failure is transient, explain what to retry.",
    ])
    return "\n".join(lines)


def _fold_error(error: str, keep: int = 3) -> str:
    """Fold all but the last ``keep`` traceback frames into one marker line."""
    lines = error.rstrip().splitlines()
    frames: list[tuple[int, int]] = []
    index = 0
    while index < len(lines):
        if lines[index].startswith('  File "'):
            end = index + 1
            while end < len(lines) and lines[end].startswith("    "):
                end += 1
            frames.append((index, end))
            index = end
        else:
            index += 1
    if len(frames) <= keep:
        return "\n".join(lines)
    dropped = frames[:-keep]
    dropped_lines = {line for start, end in dropped for line in range(start, end)}
    marker_at = dropped[0][0]
    out: list[str] = []
    for line_no, line in enumerate(lines):
        if line_no in dropped_lines:
            if line_no == marker_at:
                out.append(f"  ... {len(dropped)} earlier frames folded")
            continue
        out.append(line)
    return "\n".join(out)


_FAILURE_COPY_FORMATS: tuple[tuple[str, Any], ...] = (
    ("Markdown", failure_markdown),
    ("agent prompt", failure_prompt),
    ("JSON", failure_json),
)


@runtime_checkable
class Progress(Protocol):
    """A live progress display for a single drain."""

    def describe(self, description: str = "") -> None:
        """Show a job about to start, without advancing the counter."""

    def advance(self, *, ran: bool, rerun: bool = False, duration: float = 0.0, description: str = "") -> None:
        """Record one completed job.

        Args:
            ran: Whether the job actually executed, as opposed to being reused
                from the cache.
            rerun: Whether the job is being retried after a previous failed
                attempt.
            duration: How long the job took to execute, in seconds. Ignored
                when ``ran`` is false.
            description: A short label for the job just finished.
        """

    def fail(self, failure: Failure) -> None:
        """Record the job that stopped the drain."""

    def close(self) -> None:
        """Finish the display, leaving the terminal in a clean state."""


class NullProgress:
    """A progress display that renders nothing."""

    def describe(self, description: str = "") -> None:
        """No-op."""

    def advance(self, *, ran: bool, rerun: bool = False, duration: float = 0.0, description: str = "") -> None:
        """No-op."""

    def fail(self, failure: Failure) -> None:
        """No-op."""

    def close(self) -> None:
        """No-op."""


def _fmt_duration(seconds: float | None) -> str:
    """Render a duration with adaptive precision, or a placeholder when unknown."""
    if seconds is None:
        return "--:--"
    if seconds < 1.0:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 60.0:
        return f"{seconds:.3f} s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes):02d}:{secs:06.3f}"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"


def _fmt_per_job(seconds: float) -> str:
    """Render an average duration per job with adaptive precision."""
    return f"{_fmt_duration(seconds)}/job"


def _bar(completed: int, total: int, width: int = 20) -> str:
    """An ASCII progress bar ``[#####-----]``."""
    if total <= 0:
        return "[" + "-" * width + "]"
    filled = round(width * completed / total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


@dataclass(slots=True)
class _JobEntry:
    """One job as tracked for the interactive views."""

    key: str
    description: str
    status: str = "running"
    seconds: float | None = None
    path: Path | None = None
    error: str | None = None
    started_at: float = 0.0
    finished_at: float | None = None
    events: list[tuple[str, float]] = field(default_factory=list)
    last_metric: tuple[str, Any, Any] | None = None
    phase: str | None = None
    experiment: str | None = None
    host: str | None = None
    slurm_job_id: str | None = None
    gpus: str | None = None


_ARROW_KEYS = {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT"}


def _decode_escape(sequence: bytes) -> str | None:
    """Decode a lone Escape or an arrow-key escape sequence."""
    if sequence == b"\x1b":
        return "\x1b"
    if sequence.startswith((b"\x1b[", b"\x1bO")) and len(sequence) >= 3 and 0x40 <= sequence[-1] <= 0x7E:
        return _ARROW_KEYS.get(chr(sequence[-1]))
    return None


class _KeyReader:
    """Read single keys from a terminal in cbreak mode on a daemon thread."""

    def __init__(self, callback: Any) -> None:
        self._callback = callback
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._old_mode: Any = None

    @property
    def active(self) -> bool:
        """Whether the reader owns the terminal."""
        return self._thread is not None

    def start(self) -> None:
        """Start reading keys when standard input is a real terminal."""
        try:
            if not sys.stdin.isatty():
                return
            self._fd = sys.stdin.fileno()
            if not os.isatty(self._fd):
                return
            import termios

            self._old_mode = termios.tcgetattr(self._fd)
            mode = termios.tcgetattr(self._fd)
            mode[3] &= ~(termios.ICANON | termios.ECHO)
            mode[6][termios.VMIN] = 1
            mode[6][termios.VTIME] = 0
            termios.tcsetattr(self._fd, termios.TCSADRAIN, mode)
        except Exception:
            self._fd = None
            self._old_mode = None
            return
        self._thread = threading.Thread(target=self._loop, name="krum-progress-keys", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import select

        assert self._fd is not None
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.1)
            except Exception:
                break
            if not ready:
                continue
            try:
                data = os.read(self._fd, 1)
            except OSError:
                break
            if not data:
                break
            if data == b"\x1b":
                # A lone Escape closes the current view; CSI/SS3 sequences
                # (arrow keys, Home/End, function keys) are decoded together.
                sequence = bytearray(data)
                while True:
                    try:
                        more, _, _ = select.select([self._fd], [], [], 0.02)
                    except Exception:
                        more = []
                    if not more:
                        break
                    try:
                        chunk = os.read(self._fd, 1)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        break
                    sequence.extend(chunk)
                    if len(sequence) == 2 and sequence[1:2] not in (b"[", b"O"):
                        break
                    if len(sequence) >= 3 and 0x40 <= sequence[-1] <= 0x7E:
                        break
                    if len(sequence) > 8:
                        break
                decoded = _decode_escape(bytes(sequence))
                if decoded is None:
                    continue
                text = decoded
            else:
                text = data.decode(errors="ignore")
            try:
                self._callback(text)
            except Exception:
                pass

    def stop(self) -> None:
        """Stop the reader and restore the terminal mode."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._fd is not None and self._old_mode is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_mode)
            except Exception:
                pass
        self._fd = None
        self._old_mode = None


class _Tracker:
    """Shared accounting: completion, run durations and the time left."""

    def __init__(self, total: int, runs_total: int) -> None:
        self.total = total
        self.runs_total = runs_total
        self.heading = "sweep"
        self.summary_title = "Sweep complete"
        self.completed = 0
        self.runs_done = 0
        self.reruns = 0
        self.failed = 0
        self.failure: Failure | None = None
        self.run_time = 0.0
        self.jobs: list[_JobEntry] = []
        self.current: _JobEntry | None = None
        self.logs: deque[str] = deque(maxlen=500)
        self.last_metric: tuple[str, Any, Any] | None = None
        self._quit = False
        self._start = perf_counter()
        self._pause_started: float | None = None
        self._paused_total = 0.0
        self._finished_elapsed: float | None = None

    @property
    def _pause_active(self) -> bool:
        """Whether the pause timer is currently frozen."""
        return self._pause_started is not None

    def set_paused(self, paused: bool) -> None:
        """Freeze or resume elapsed-time accounting while the campaign is paused."""
        now = perf_counter()
        if paused:
            if self._pause_started is None:
                self._pause_started = now
        elif self._pause_started is not None:
            self._paused_total += max(0.0, now - self._pause_started)
            self._pause_started = None

    def _find_job(self, key: str) -> _JobEntry | None:
        return next((job for job in reversed(self.jobs) if job.key == key), None)

    def running_jobs(self) -> list[_JobEntry]:
        """All jobs currently marked running, oldest first."""
        return [job for job in self.jobs if job.status == "running"]

    def metric(self, name: str, step: Any, value: Any, *, key: str | None = None) -> None:
        """Record the latest metric pushed by a job and refresh."""
        metric = (str(name), step, value)
        entry = self._find_job(key) if key is not None else self.current
        if entry is not None:
            entry.last_metric = metric
        self.last_metric = metric
        self.render("")

    def job_metric(self, key: str, name: str, step: Any, value: Any) -> None:
        """Record a metric for a specific job key."""
        self.metric(name, step, value, key=key)

    def describe(self, description: str = "") -> None:
        """Refresh the display with a job about to run."""
        self.render(description)

    def mark_running(
        self,
        key: str,
        description: str,
        path: Path | None = None,
        *,
        phase: str | None = None,
        experiment: str | None = None,
        host: str | None = None,
        slurm_job_id: str | None = None,
        gpus: str | None = None,
    ) -> None:
        """Record a job as about to start."""
        entry = _JobEntry(
            key=key,
            description=description,
            path=path,
            started_at=self.elapsed(),
            phase=phase,
            experiment=experiment,
            host=host,
            slurm_job_id=slurm_job_id,
            gpus=gpus,
        )
        entry.events.append(("started", entry.started_at))
        self.jobs.append(entry)
        self.current = entry
        self.last_metric = None
        self.render(description)

    def mark_cached(
        self,
        key: str,
        description: str,
        *,
        phase: str | None = None,
        experiment: str | None = None,
    ) -> None:
        """Record a job that is reused from the cache."""
        now = self.elapsed()
        entry = _JobEntry(
            key=key,
            description=description,
            status="cached",
            seconds=0.0,
            started_at=now,
            finished_at=now,
            events=[("cache hit", now)],
            phase=phase,
            experiment=experiment,
        )
        self.jobs.append(entry)
        self.current = entry

    def advance(
        self,
        *,
        ran: bool,
        rerun: bool = False,
        duration: float = 0.0,
        description: str = "",
        key: str | None = None,
    ) -> None:
        """Record one completed job and refresh the display."""
        target = self._find_job(key) if key is not None else self.current
        if target is not None and target.status == "running":
            target.status = "done"
            target.seconds = duration
            target.finished_at = self.elapsed()
            target.events.append(("done", target.finished_at))
        self.completed += 1
        if ran:
            self.runs_done += 1
            self.run_time += duration
        if rerun:
            self.reruns += 1
        self.render(description)

    def fail(self, failure: Failure) -> None:
        """Record the job that stopped the drain and refresh the display."""
        self.failed += 1
        self.failure = failure
        now = self.elapsed()
        entry = self._find_job(failure.key)
        if entry is None:
            entry = _JobEntry(key=failure.key, description=describe_params(failure.params), started_at=now)
            self.jobs.append(entry)
        if entry.status != "running" and entry.finished_at is None:
            entry.started_at = now
        entry.status = "failed"
        entry.seconds = now - entry.started_at
        entry.finished_at = now
        entry.path = failure.path
        entry.error = failure.error
        entry.events.append(("failed", now))
        self.current = entry
        self.render("")

    def retry_job(self, key: str) -> None:
        """Move a failed job back to running after the user asked to retry it."""
        if self.failure is not None:
            self.failure = None
            if self.failed > 0:
                self.failed -= 1
        now = self.elapsed()
        entry = self._find_job(key)
        if entry is None:
            entry = _JobEntry(key=key, description="", started_at=now)
            self.jobs.append(entry)
        entry.status = "running"
        entry.seconds = None
        entry.error = None
        entry.finished_at = None
        entry.started_at = now
        entry.events.append(("retry", now))
        self.current = entry
        self.render("")

    def log(self, line: str) -> None:
        """Keep one line of job output in the log history."""
        self.logs.append(line)

    def quit_requested(self) -> bool:
        """Whether the user asked the drain to stop after the current job."""
        return self._quit

    def finish_clock(self, seconds: float | None = None) -> None:
        """Freeze elapsed time for a finished campaign, optionally at a known duration."""
        self._finished_elapsed = max(0.0, self.elapsed() if seconds is None else float(seconds))

    def elapsed(self) -> float:
        """Seconds since the display was created, excluding paused time."""
        if self._finished_elapsed is not None:
            return self._finished_elapsed
        now = perf_counter()
        paused = self._paused_total
        if self._pause_started is not None:
            paused += max(0.0, now - self._pause_started)
        return max(0.0, now - self._start - paused)

    def eta(self) -> float | None:
        """Estimated seconds until the last run completes."""
        if self.runs_done == 0:
            return None
        average = self.run_time / self.runs_done
        return average * (self.runs_total - self.runs_done)

    def seconds_per_job(self) -> float:
        """Average seconds per completed job, or zero before the first."""
        if self.completed == 0:
            return 0.0
        return self.elapsed() / self.completed

    @property
    def cached(self) -> int:
        """Jobs reused from the cache."""
        return self.completed - self.runs_done

    def statuses(self) -> list[tuple[str, int]]:
        """Non-zero status counts as ``(label, count)`` pairs."""
        statuses = [("run", self.runs_done)]
        if self.reruns:
            statuses.append(("rerun", self.reruns))
        if self.cached:
            statuses.append(("cached", self.cached))
        if self.failed:
            statuses.append(("failed", self.failed))
        return statuses

    def failure_lines(self) -> list[str]:
        """The failing job's identity, parameters and traceback, as plain lines."""
        failure = self.failure
        if failure is None:
            return []
        lines = [f"job {failure.key} failed"]
        if failure.path is not None:
            lines.append(f"  folder {failure.path}")
        lines.append(f"  params {describe_params(failure.params, limit=None)}")
        lines.extend(f"  {line}" for line in _fold_error(failure.error).splitlines())
        return lines

    def focus_job(self) -> _JobEntry | None:
        """The running job, or the most recently seen one."""
        if self.current is not None and self.current.status == "running":
            return self.current
        running = self.running_jobs()
        if running:
            return running[-1]
        return self.jobs[-1] if self.jobs else None

    def render(self, description: str) -> None:
        """Draw the current state; implemented by each renderer."""
        raise NotImplementedError


class PlainProgress(_Tracker):
    """A single ANSI line, cleared and rewritten on every advance."""

    _CODES = {"run": "36", "rerun": "33", "cached": "2", "failed": "31"}

    def __init__(self, total: int, runs_total: int, *, stream: TextIO) -> None:
        super().__init__(total, runs_total)
        self._stream = stream
        self._colors = not os.environ.get("NO_COLOR") and os.environ.get("TERM", "").lower() not in {"dumb", "unknown"}

    def _colored(self, label: str, count: int) -> str:
        """Color a status count for an ANSI terminal."""
        if not self._colors:
            return f"{count} {label}"
        return f"\x1b[{self._CODES[label]}m{count} {label}\x1b[0m"

    def render(self, description: str) -> None:
        """Draw one progress line."""
        counts = " · ".join(self._colored(label, count) for label, count in self.statuses())
        line = f"\r\x1b[K{_bar(self.completed, self.total)} {self.completed}/{self.total} · {counts}"
        line += (
            f" · elapsed {_fmt_duration(self.elapsed())} · ETA {_fmt_duration(self.eta())} · "
            f"{_fmt_per_job(self.seconds_per_job())}"
        )
        if description:
            line += f" · {description}"
        if self.last_metric is not None:
            metric_name, metric_step, metric_value = self.last_metric
            line += f" · {metric_name}={metric_value} @ {metric_step}"
        self._stream.write(line)
        self._stream.flush()

    def close(self) -> None:
        """Replace the bar with the failure report and the summary."""
        lines: list[str] = []
        if self.failure is not None:
            lines = self.failure_lines()
            if self._colors:
                lines[0] = f"\x1b[{self._CODES['failed']}m{lines[0]}\x1b[0m"
            lines.append("")
        lines.extend([
            self.summary_title,
            f"  {self._colored('run', self.runs_done)}",
        ])
        if self.reruns:
            lines.append(f"  {self._colored('rerun', self.reruns)}")
        lines.append(f"  {self._colored('cached', self.cached)}")
        lines.append(f"  {self._colored('failed', self.failed)}")
        lines.append(f"  elapsed {_fmt_duration(self.elapsed())} · {_fmt_per_job(self.seconds_per_job())}")
        self._stream.write("\r\x1b[K" + "\n".join(lines) + "\n")
        self._stream.flush()


class _LogWriter:
    """A stdout/stderr replacement that forwards complete lines to the UI."""

    def __init__(self, sink: Any) -> None:
        self._sink = sink
        self._buffer = ""

    def write(self, text: str) -> int:
        """Buffer text and forward each complete line."""
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._sink(line.rstrip("\r"))
        return len(text)

    def flush(self) -> None:
        """Forward any partial line still buffered."""
        if self._buffer:
            self._sink(self._buffer.rstrip("\r"))
            self._buffer = ""

    def isatty(self) -> bool:
        """Jobs writing to stdout see a non-terminal sink."""
        return False


class RichProgress(_Tracker):
    """An interactive rich panel pinned to the bottom of the terminal."""

    _COLORS = {"run": "cyan", "rerun": "yellow", "cached": "dim", "failed": "red"}
    _STATUS_COLORS = {"running": "cyan", "done": "green", "cached": "dim", "failed": "red"}

    def __init__(self, total: int, runs_total: int, *, stream: TextIO) -> None:
        super().__init__(total, runs_total)
        self._stream = stream
        self._tui = _tui_allowed(stream)
        self._view = "status"
        self._notice = ""
        self._waiting_failure = False
        self._control: Any = None
        self._campaign_dir: Path | None = None
        self._manual_paused = False
        self._selected_key: str | None = None
        self._timeline_key: str | None = None
        self._stage_context: tuple[str, str, int, int] | None = None
        self._log_filter = ""
        self._search_mode = False
        self._search_buffer = ""
        self._copy_cycle = 0
        self._failure_decision: str | None = None
        self._failure_event = threading.Event()
        self._keys = _KeyReader(self._on_key)
        self._live: Any = None
        self._console: Any = None

        from rich.console import Console
        from rich.live import Live

        self._console = Console(file=stream)
        if self._tui:
            self._console.print()
            for line in _banner_lines():
                self._console.print(line, style="cyan", highlight=False)
            self._console.print()
            self._live = Live(
                get_renderable=self._renderable,
                console=self._console,
                auto_refresh=True,
                refresh_per_second=8,
                transient=True,
                screen=True,
                vertical_overflow="ellipsis",
                redirect_stdout=False,
                redirect_stderr=False,
            )
            self._live.start()
            self._keys.start()

    @property
    def interactive(self) -> bool:
        """Whether the panel is driving an interactive terminal."""
        return self._tui

    def set_campaign_control(self, control: Any) -> None:
        """Bind campaign control files so ``space`` can pause/resume."""
        self._control = control
        self._campaign_dir = Path(control.directory)

    def set_context(self, phase: str, experiment: str, index: int, total: int) -> None:
        """Update the terminal title with the current campaign stage."""
        self._stage_context = (phase, experiment, index, total)
        self._write_title()

    def _write_title(self) -> None:
        if not self._tui:
            return
        title = "Krum · the Library"
        if self._stage_context is not None:
            phase, experiment, index, total = self._stage_context
            title = f"Krum · {phase} · {experiment} · {index + 1}/{total}"
        try:
            self._stream.write(f"\x1b]0;{title}\x07")
            self._stream.flush()
        except Exception:
            pass

    def pause(self) -> None:
        """Cooperative pause hook for a standalone interactive drain."""
        if not self._manual_paused:
            return
        self.set_paused(True)
        self._refresh()
        try:
            while self._manual_paused and not self._quit:
                time.sleep(0.1)
        finally:
            self.set_paused(False)
        self._refresh()

    def _open_path(self, path: Path) -> None:
        """Open a result or job folder with the platform file manager."""
        import subprocess

        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            elif os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])
            self._notice = f"opened {path}"
        except Exception as error:
            self._notice = f"cannot open {path}: {error}"

    def _move_selection(self, delta: int) -> None:
        if not self.jobs:
            return
        entries = self._listed_jobs()
        if not entries:
            return
        keys = [job.key for job in entries]
        if self._selected_key not in keys:
            index = len(keys) - 1
        else:
            index = keys.index(self._selected_key)
        index = max(0, min(len(keys) - 1, index + delta))
        self._selected_key = keys[index]

    def _listed_jobs(self) -> list[Any]:
        limit = max(2, min(10, shutil.get_terminal_size(fallback=(80, 24)).lines - 6))
        return self.jobs[-limit:]

    def _selected_job(self) -> Any:
        if not self.jobs:
            return None
        for job in self._listed_jobs():
            if job.key == self._selected_key:
                return job
        return self.focus_job() or self.jobs[-1]

    def _timeline_job(self) -> Any:
        if self._timeline_key is not None:
            for job in reversed(self.jobs):
                if job.key == self._timeline_key:
                    return job
        return self.focus_job()

    def _filtered_logs(self) -> list[str]:
        lines = list(self.logs)
        if self._log_filter:
            needle = self._log_filter.lower()
            lines = [line for line in lines if needle in line.lower()]
        return lines

    def _refresh(self) -> None:
        """Ask the live display to redraw now."""
        if self._live is not None:
            self._live.refresh()

    def render(self, description: str) -> None:
        """Refresh the panel; its contents are read from the tracker state."""
        if self._tui:
            self._refresh()

    def log(self, line: str) -> None:
        """Keep a log line and redraw it above the pinned panel."""
        super().log(line)
        if self._tui:
            self._refresh()

    @contextmanager
    def capture_output(self) -> Generator[None, None, None]:
        """Route prints made by the running job above the panel."""
        if not self._tui:
            yield
            return
        out, err = _LogWriter(self.log), _LogWriter(self.log)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err
            out.flush()
            err.flush()

    def _copy(self, text: str) -> None:
        """Copy text to the terminal clipboard with an OSC 52 sequence."""
        payload = base64.b64encode(text.encode()).decode()
        try:
            self._stream.write(f"\x1b]52;c;{payload}\x07")
            self._stream.flush()
        except Exception:
            pass

    def _on_key(self, key: str) -> None:
        """Handle one keypress from the terminal reader thread."""
        if self._search_mode:
            if key == "\x1b":
                self._search_mode = False
                self._search_buffer = ""
            elif key in {"\r", "\n"}:
                self._search_mode = False
                self._log_filter = self._search_buffer
            elif key in {"\x7f", "\b"}:
                self._search_buffer = self._search_buffer[:-1]
            elif len(key) == 1 and key.isprintable():
                self._search_buffer += key
            self._refresh()
            return
        self._notice = ""
        if key in {"\x1b"}:
            self._view = "status"
            self._search_mode = False
            self._refresh()
            return
        if key in {"\r", "\n"}:
            if self._waiting_failure:
                self._failure_decision = "quit"
                self._failure_event.set()
            elif self._view == "jobs" and self.jobs:
                job = self._selected_job()
                target = job.key if job is not None else self._selected_key
                if target:
                    self._timeline_key = target
                    self._view = "timeline"
                else:
                    self._view = "status"
            else:
                self._view = "status"
            self._refresh()
            return
        if key == "q":
            self._quit = True
            if self._waiting_failure:
                self._failure_decision = "quit"
                self._failure_event.set()
        elif key == "?":
            self._view = "status" if self._view == "help" else "help"
        elif key == "p":
            if self._view == "jobs":
                self._view = "status"
            else:
                self._view = "jobs"
                focus = self.focus_job()
                if focus is not None:
                    self._selected_key = focus.key
        elif key == "l":
            self._view = "status" if self._view == "logs" else "logs"
        elif key == "e":
            self._view = "status" if self._view == "error" else "error"
        elif key == "t":
            if self._view == "timeline":
                self._view = "status"
            else:
                self._timeline_key = None
                self._view = "timeline"
        elif key in {"j", "DOWN"} and self._view == "jobs":
            self._move_selection(1)
        elif key in {"k", "UP"} and self._view == "jobs":
            self._move_selection(-1)
        elif key == "/":
            self._view = "logs"
            self._search_mode = True
            self._search_buffer = self._log_filter
        elif key == "y":
            logs = self._filtered_logs()
            if logs:
                self._copy(logs[-1])
                self._notice = "copied last log line"
            else:
                self._notice = "no log line to copy"
        elif key == " ":
            if self._control is not None:
                if self._control.pause_requested():
                    self._control.request_resume()
                    self.set_paused(False)
                    self._notice = "resume requested"
                else:
                    self._control.request_pause()
                    self._notice = "pausing before next job"
            else:
                self._manual_paused = not self._manual_paused
                if self._manual_paused:
                    self._notice = "pausing before next job"
                else:
                    self.set_paused(False)
                    self._notice = "resumed"
        elif key == "o":
            failure = self.failure
            job = self._timeline_job() if self._view in {"timeline", "jobs"} else self.focus_job()
            target = failure.path if failure is not None and failure.path is not None else None
            if target is None and job is not None:
                target = job.path
            if target is None:
                target = self._campaign_dir
            if target is None:
                self._notice = "no result folder to open"
            else:
                self._open_path(target)
        elif key == "r":
            if self._waiting_failure:
                self._failure_decision = "retry"
                self._failure_event.set()
            else:
                self._notice = "r retries a job when the drain stops on a failure"
        elif key == "s" and self._waiting_failure:
            self._failure_decision = "skip"
            self._failure_event.set()
        elif key == "c":
            if self.failure is None:
                self._notice = "no failure to copy"
            else:
                index = self._copy_cycle % len(_FAILURE_COPY_FORMATS)
                label, formatter = _FAILURE_COPY_FORMATS[index]
                next_label = _FAILURE_COPY_FORMATS[(index + 1) % len(_FAILURE_COPY_FORMATS)][0]
                self._copy(formatter(self.failure))
                self._copy_cycle = (index + 1) % len(_FAILURE_COPY_FORMATS)
                self._notice = f"copied failure as {label} · next: {next_label}"
        elif key == "C":
            if self.failure is None:
                self._notice = "no failure to copy"
            else:
                self._copy(failure_json(self.failure))
                self._notice = "copied failure as JSON"
        self._refresh()

    def failure_action(self) -> str:
        """Wait for ``r`` or ``q`` after a failure in an interactive terminal."""
        if not self._tui or not self._keys.active:
            return "quit"
        self._waiting_failure = True
        self._failure_decision = None
        self._failure_event.clear()
        self._view = "error"
        self._refresh()
        while self._failure_decision is None:
            self._failure_event.wait(0.1)
        decision = self._failure_decision
        self._waiting_failure = False
        self._view = "status"
        return decision

    def _counts_text(self) -> Any:
        """The status breakdown as colored rich text."""
        from rich.text import Text

        text = Text()
        for index, (label, count) in enumerate(self.statuses()):
            if index:
                text.append(" · ", "dim")
            text.append(f"{count} {label}", self._COLORS[label])
        return text

    def _link(self, path: Path) -> Any:
        """Render a folder path as a clickable link when possible."""
        from rich.text import Text

        text = Text(str(path))
        try:
            text.stylize(f"link {path.resolve().as_uri()}")
        except Exception:
            pass
        return text

    def _shortcut_lines(self) -> list[str]:
        """Wrap the footer shortcuts into lines that fit the terminal width."""
        if self._waiting_failure:
            items = [
                "r retry",
                "s skip",
                "q quit",
                "e error",
                "p jobs",
                "l logs",
                "t timeline",
                "c copy cycle",
                "C JSON",
                "? help",
            ]
        else:
            items = [
                "q quit",
                "p jobs",
                "l logs",
                "t timeline",
                "e error",
                "r retry",
                "space pause",
                "o open",
                "c copy cycle",
                "C JSON",
                "? help",
            ]
        try:
            width = self._console.size.width
        except Exception:
            width = 80
        available = max(20, width - 4)
        lines: list[str] = []
        current = ""
        for item in items:
            candidate = item if not current else f"{current}   {item}"
            if len(candidate) > available and current:
                lines.append(current)
                current = item
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines or [""]

    def _state(self) -> str:
        """Current panel state word such as starting, running, pausing or failed."""
        if self._waiting_failure:
            return "failed"
        if self._quit or (self._control is not None and self._control.cancel_requested()):
            return "stopping"
        if self._pause_active:
            return "paused"
        if self._manual_paused or (self._control is not None and self._control.pause_requested()):
            return "pausing"
        if self.failure is not None and not self.running_jobs() and self.failed:
            return "failed"
        if self.total > 0 and self.completed >= self.total:
            return "done"
        if not self.jobs and self.completed == 0:
            return "starting"
        return "running"

    def _footer_height(self) -> int:
        """Number of terminal rows occupied by the pinned status panel."""
        return 6 + (1 if self._notice else 0) + len(self._shortcut_lines())

    def _status_panel(self) -> Any:
        """The pinned bottom panel with counts, timing, current job and keys."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        state = self._state()
        state_style = {
            "starting": "yellow",
            "running": "cyan",
            "pausing": "yellow",
            "paused": "yellow",
            "failed": "red",
            "stopping": "yellow",
            "done": "green",
        }.get(state, "cyan")
        bar_width = max(12, min(40, shutil.get_terminal_size(fallback=(80, 24)).columns // 3))
        progress = Table.grid(padding=(0, 1))
        progress.add_column(no_wrap=True)
        progress.add_column(no_wrap=True)
        progress.add_column(no_wrap=True)
        counts = Text("· ")
        counts.append_text(self._counts_text())
        progress.add_row(
            ProgressBar(
                total=max(self.total, 1),
                completed=min(self.completed, max(self.total, 1)),
                width=bar_width,
            ),
            Text(f"{self.completed}/{self.total}"),
            counts,
        )
        lines: list[Any] = [
            Text.assemble(
                (self.heading, "bold cyan"),
                " · ",
                (f"{self.total} jobs", "bold"),
                " · ",
                f"{self.cached} cached",
            ),
            progress,
        ]
        lines.append(
            Text(
                f"elapsed {_fmt_duration(self.elapsed())} · ETA {_fmt_duration(self.eta())} · "
                f"{_fmt_per_job(self.seconds_per_job())}",
                style="dim",
            )
        )
        job = self.focus_job()
        running = self.running_jobs()
        if self._waiting_failure:
            lines.append(Text("job failed · press r to retry or q to quit", style="bold red"))
        elif job is not None and job.status == "running":
            current = Text("▶ ", style="cyan")
            if len(running) > 1:
                current.append(f"{len(running)} running · ", style="bold cyan")
            current.append(job.description, style="bold")
            current.append(f" · {job.key[:12]} · {_fmt_duration(self.elapsed() - job.started_at)}", style="dim")
            if self._quit:
                current.append(" · stopping after this job", style="yellow")
            metric = job.last_metric
            if metric is not None:
                metric_name, metric_step, metric_value = metric
                current.append(f" · {metric_name}={metric_value} @ {metric_step}", style="cyan")
            lines.append(current)
        elif self._quit:
            lines.append(Text("stopping after this job", style="yellow"))
        else:
            lines.append(Text("▶ waiting", style="dim"))
        if self._notice:
            lines.append(Text(self._notice, style="yellow", no_wrap=True, overflow="ellipsis"))
        for shortcut_line in self._shortcut_lines():
            lines.append(Text(shortcut_line, style="dim", no_wrap=True, overflow="ellipsis"))
        return Panel(
            Group(*lines),
            title=f"[bold cyan]{_TUI_MARK} Krum[/] {__version__} · [{state_style}]{state}[/]",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    def _help_panel(self) -> Any:
        """The keyboard shortcuts reference view, laid out in two compact columns."""
        from rich.panel import Panel
        from rich.table import Table

        table = Table.grid(padding=(0, 2))
        for _ in range(2):
            table.add_column(style="bold cyan", no_wrap=True)
            table.add_column(no_wrap=True)
        rows = [
            ("q", "stop after current job"),
            ("e", "last failure"),
            ("l", "log history"),
            ("/", "search logs"),
            ("y", "copy last log line"),
            ("p", "jobs and states"),
            ("j / k / ↑↓", "select job in jobs view"),
            ("Enter", "open selected job timeline"),
            ("t", "current/last timeline"),
            ("r", "retry failed job"),
            ("s", "skip failed experiment (when waiting)"),
            ("space", "pause / resume"),
            ("o", "open results folder"),
            ("c", "copy cycle: MD → prompt → JSON"),
            ("C", "copy JSON"),
            ("Esc", "close this view"),
            ("?", "toggle help"),
        ]
        for index in range(0, len(rows), 2):
            pair = rows[index : index + 2]
            cells: list[str] = []
            for key, action in pair:
                cells.extend((key, action))
            while len(cells) < 4:
                cells.append("")
            table.add_row(*cells)
        return Panel(
            table,
            title="Shortcuts",
            subtitle="Esc back · q quit",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    def _jobs_panel(self) -> Any:
        """The list of jobs seen so far, with their state and duration."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        table = Table(show_header=True, header_style="bold dim", box=None, pad_edge=False)
        table.add_column("", no_wrap=True)
        table.add_column("state", no_wrap=True)
        table.add_column("key", no_wrap=True)
        table.add_column("params", overflow="ellipsis", no_wrap=True, max_width=48)
        table.add_column("where", overflow="ellipsis", no_wrap=True, max_width=24)
        table.add_column("time", justify="right", no_wrap=True)
        entries = self._listed_jobs()
        selected_job = self._selected_job()
        selected_key = selected_job.key if selected_job is not None else None
        if not entries:
            body: Any = Text("No jobs have started yet.", style="dim")
        else:
            for job in entries:
                if job.status == "running":
                    timing = _fmt_duration(self.elapsed() - job.started_at)
                elif job.seconds is None:
                    timing = ""
                else:
                    timing = _fmt_duration(job.seconds)
                selected = job.key == selected_key
                where_parts = []
                if job.host:
                    where_parts.append(job.host)
                if job.gpus:
                    where_parts.append(f"gpu:{job.gpus}")
                if not where_parts and job.experiment:
                    where_parts.append(job.experiment)
                table.add_row(
                    Text("›" if selected else " ", style="bold cyan"),
                    Text(job.status, style=self._STATUS_COLORS.get(job.status, "")),
                    job.key[:12],
                    job.description,
                    " · ".join(where_parts),
                    timing,
                    style="reverse" if selected else "",
                )
            body = table
        parts: list[Any] = []
        if len(self.jobs) > len(entries):
            parts.append(Text(f"… {len(self.jobs) - len(entries)} earlier jobs", style="dim"))
        parts.append(body)
        remaining = max(self.total - self.completed, 0)
        if remaining:
            parts.append(Text(f"{remaining} jobs not completed yet", style="dim"))
        return Panel(
            Group(*parts),
            title="Jobs",
            subtitle="j/k/↑/↓ select · Enter timeline · Esc back · q quit",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    def _logs_panel(self) -> Any:
        """The captured log history view."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.text import Text

        limit = max(3, min(14, shutil.get_terminal_size(fallback=(80, 24)).lines - 6))
        all_lines = self._filtered_logs()
        lines = all_lines[-limit:]
        title = "Logs"
        if self._log_filter:
            title = f"Logs · filter {self._log_filter!r}"
        body_parts: list[Any] = []
        if self._search_mode:
            body_parts.append(Text(f"/ {self._search_buffer}▏", style="bold yellow"))
        if lines:
            body_parts.append(Text("\n".join(lines)))
        elif self.logs:
            body_parts.append(Text("No log line matches the filter.", style="dim"))
        else:
            body_parts.append(Text("No job logs captured yet.", style="dim"))
        return Panel(
            Group(*body_parts) if self._search_mode else body_parts[0],
            title=title,
            subtitle="Esc back · / search · y copy · q quit",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    def _error_panel(self, *, title: str = "Last error", interactive: bool = False) -> Any:
        """A failure report with folded traceback and clickable folder."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        failure = self.failure
        if failure is None:
            return Panel(
                Text("No error recorded.", style="dim"),
                title=title,
                subtitle="Esc back · q quit" if interactive else None,
                title_align="left",
                border_style="dim",
            )
        details = Table.grid(padding=(0, 2))
        details.add_column(style="dim", no_wrap=True)
        details.add_column(overflow="fold")
        if failure.campaign is not None:
            details.add_row("campaign", Text(failure.campaign))
        if failure.phase is not None or failure.experiment is not None:
            details.add_row("scope", Text(f"{failure.phase or '?'} / {failure.experiment or '?'}"))
        details.add_row("key", Text(failure.key))
        if failure.path is not None:
            details.add_row("folder", self._link(failure.path))
        details.add_row("params", Text(describe_params(failure.params, limit=None)))
        error_lines = _fold_error(failure.error).splitlines() or [""]
        body_parts: list[Any] = [
            details,
            Text(""),
            Text("\n".join(error_lines[:-1]), style="red"),
            Text(error_lines[-1], style="bold red"),
            Text(""),
            Text("c copy cycle (MD → prompt → JSON) · C JSON · o open folder", style="dim"),
        ]
        return Panel(
            Group(*body_parts),
            title=f"[bold red]{title}[/]",
            subtitle="Esc back · q quit" if interactive else None,
            title_align="left",
            border_style="red",
            padding=(0, 1),
        )

    def _timeline_panel(self) -> Any:
        """Details and phase timeline for the current or last job."""
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        job = self._timeline_job()
        if job is None:
            return Panel(
                Text("No job has started yet.", style="dim"),
                title="Timeline",
                subtitle="Esc back · q quit",
                title_align="left",
            )
        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim", no_wrap=True)
        table.add_column(overflow="fold")
        table.add_row("key", Text(job.key))
        table.add_row("state", Text(job.status, style=self._STATUS_COLORS.get(job.status, "")))
        if job.phase is not None or job.experiment is not None:
            table.add_row("scope", Text(f"{job.phase or '?'} / {job.experiment or '?'}"))
        if any(value is not None for value in (job.host, job.slurm_job_id, job.gpus)):
            parts = []
            if job.host:
                parts.append(f"host={job.host}")
            if job.slurm_job_id:
                parts.append(f"job={job.slurm_job_id}")
            if job.gpus:
                parts.append(f"gpus={job.gpus}")
            table.add_row("slurm", Text(" · ".join(parts)))
        table.add_row("params", Text(job.description or "(no params)"))
        if job.last_metric is not None:
            metric_name, metric_step, metric_value = job.last_metric
            table.add_row("metric", Text(f"{metric_name}={metric_value} @ {metric_step}", style="cyan"))
        if job.status == "running":
            duration = _fmt_duration(self.elapsed() - job.started_at)
        elif job.seconds is not None:
            duration = _fmt_duration(job.seconds)
        else:
            duration = "--"
        table.add_row("duration", Text(duration))
        if job.path is not None:
            table.add_row("folder", self._link(job.path))
        events = Text("\n".join(f"+{stamp:8.3f} s  {name}" for name, stamp in job.events))
        logs = list(self.logs)[-3:]
        log_text = Text("\n".join(logs) if logs else "(no logs captured)", style="" if logs else "dim")
        return Panel(
            Group(
                table,
                Text(""),
                Text("Phases", style="bold cyan"),
                events,
                Text(""),
                Text("Recent logs", style="bold cyan"),
                log_text,
            ),
            title="Timeline",
            subtitle="Esc back · q quit",
            title_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    def _status_view(self, main_height: int) -> Any:
        """Build the scrolling log area shown above the pinned status panel."""
        from rich.console import Group
        from rich.text import Text

        parts: list[Any] = [
            Text.assemble(
                (f"{_TUI_MARK} Krum", "bold cyan"),
                f" {__version__} · the Library · ",
                (self.heading, "bold"),
            )
        ]
        if self.logs:
            capacity = max(main_height - 1, 0)
            for line in list(self.logs)[-capacity:] if capacity else []:
                parts.append(Text(f"  {line}", no_wrap=True, overflow="ellipsis"))
        else:
            parts.append(Text("  waiting for job logs…", style="dim"))
        return Group(*parts)

    def _renderable(self) -> Any:
        """Build the full-height layout: content above, commands pinned at bottom."""
        from rich.layout import Layout

        footer_height = self._footer_height()
        try:
            total_height = self._console.size.height
        except Exception:
            total_height = shutil.get_terminal_size(fallback=(80, 24)).lines
        main_height = max(1, total_height - footer_height)

        if self._view == "help":
            main: Any = self._help_panel()
        elif self._view == "jobs":
            main = self._jobs_panel()
        elif self._view == "logs":
            main = self._logs_panel()
        elif self._view == "error":
            main = self._error_panel(interactive=True)
        elif self._view == "timeline":
            main = self._timeline_panel()
        else:
            main = self._status_view(main_height)

        layout = Layout()
        layout.split_column(
            Layout(main, name="main"),
            Layout(self._status_panel(), name="footer", size=footer_height),
        )
        return layout

    def close(self) -> None:
        """Stop the panel, report the failure if there was one, then summarize."""
        self._keys.stop()
        if self._live is not None:
            self._live.stop()
        if self.failure is not None:
            self._print_failure()
        self._print_summary()
        if self._tui:
            try:
                self._stream.write("\x1b]0;Krum · the Library\x07")
                self._stream.flush()
            except Exception:
                pass

    def _print_failure(self) -> None:
        """Render the failing job once as a red panel."""
        self._console.print(self._error_panel(title="Job failed"))

    def _print_summary(self) -> None:
        """Print the counts, elapsed time and pace of the whole drain."""
        from rich.table import Table

        table = Table(
            title=self.summary_title, title_justify="left", show_header=False, border_style="dim", padding=(0, 1)
        )
        table.add_column(style="dim", no_wrap=True)
        table.add_column(justify="right")
        table.add_row("[cyan]Run[/]", f"[cyan]{self.runs_done}[/]")
        if self.reruns:
            table.add_row("[yellow]Rerun[/]", f"[yellow]{self.reruns}[/]")
        table.add_row("[dim]Cached[/]", f"[dim]{self.cached}[/]")
        table.add_row("[red]Failed[/]", f"[red]{self.failed}[/]")
        table.add_row("Elapsed", _fmt_duration(self.elapsed()))
        table.add_row("Throughput", _fmt_per_job(self.seconds_per_job()))
        self._console.print(table)


@contextmanager
def capture_job_output(progress: Progress) -> Generator[None, None, None]:
    """Capture a running job's stdout/stderr when the display supports it."""
    factory = getattr(progress, "capture_output", None)
    if callable(factory):
        with factory():
            yield
    else:
        yield


def progress_stream(enabled: bool | TextIO) -> TextIO | None:
    """The stream a display would draw on, or None when it would draw nothing.

    ``True`` means the default stream, standard error, and only when it is a
    terminal: a sweep whose output is redirected gets no escape codes. A stream
    passed explicitly is always drawn on, since asking for one is the point.
    """
    if enabled is False:
        return None
    if enabled is True:
        return sys.stderr if sys.stderr.isatty() else None
    return enabled


def make_progress(total: int, runs_total: int, *, stream: TextIO | None = None) -> Progress:
    """Build the best display writing to ``stream``, or a no-op without one.

    Args:
        total: The number of jobs in the drain.
        runs_total: How many of them will actually execute, the rest being
            reused from the cache.
        stream: The stream to draw on, as returned by :func:`progress_stream`.
            ``None`` disables the display.

    Returns:
        A no-op without a stream, a rich interactive panel on a wide terminal,
        and a plain ANSI line otherwise.
    """
    if stream is None:
        return NullProgress()
    if not _tui_allowed(stream):
        return PlainProgress(total, runs_total, stream=stream)
    return RichProgress(total, runs_total, stream=stream)
