"""Tests for the live progress display."""

import io
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from krum.orchestration import Metric, Orchestrator
from krum.orchestration.progress import (
    Failure,
    NullProgress,
    PlainProgress,
    RichProgress,
    _fmt_duration,
    _fmt_per_job,
    _fold_error,
    failure_json,
    failure_markdown,
    failure_prompt,
    make_progress,
    progress_stream,
)


class FakeTTY(io.StringIO):
    """A string stream that claims to be an interactive terminal."""

    def isatty(self) -> bool:
        """Claim an interactive terminal so the plain renderer is exercised."""
        return True


def record(seed: int) -> None:
    """Write one metric, so the job has something to store."""
    Metric("loss", dtype=float).push(seed, float(seed))


def flaky_once(seed: int, marker: str) -> None:
    """Fail once while the marker exists, then record like any other job."""
    flag = Path(marker)
    if flag.exists():
        flag.unlink()
        raise RuntimeError("transient failure")
    record(seed)


class _QuitAfterOneProgress(PlainProgress):
    """Ask the orchestrator to stop right after the first completed job."""

    def advance(self, *, ran: bool, rerun: bool = False, duration: float = 0.0, description: str = "") -> None:
        """Complete one job, then request a clean stop."""
        super().advance(ran=ran, rerun=rerun, duration=duration, description=description)
        self._quit = True


class _RetryOnceProgress(PlainProgress):
    """Retry the first failure once, then let the next failure stop the drain."""

    def __init__(self, total: int, runs_total: int, *, stream: io.StringIO) -> None:
        super().__init__(total, runs_total, stream=stream)
        self.decisions = 0

    def failure_action(self) -> str:
        """Ask for a retry on the first failure and quit afterwards."""
        self.decisions += 1
        return "retry" if self.decisions == 1 else "quit"


class ProgressTest(unittest.TestCase):
    """Exercise the progress display builders and the plain renderer."""

    def test_no_stream_returns_null(self) -> None:
        """Without a stream there is nowhere to draw, so nothing is drawn."""
        self.assertIsInstance(make_progress(10, 10), NullProgress)

    def test_disabled_stream_returns_none(self) -> None:
        """Turning progress off yields no stream at all."""
        self.assertIsNone(progress_stream(False))

    def test_explicit_stream_is_kept_even_when_not_a_terminal(self) -> None:
        """A stream the caller passed is drawn on, terminal or not."""
        stream = io.StringIO()
        self.assertIs(progress_stream(stream), stream)
        self.assertNotIsInstance(make_progress(10, 10, stream=stream), NullProgress)

    def test_duration_format_adapts_precision(self) -> None:
        """Elapsed and ETA use the same adaptive scale as the per-job pace."""
        self.assertEqual(_fmt_duration(None), "--:--")
        self.assertEqual(_fmt_duration(0.0125), "12.5 ms")
        self.assertEqual(_fmt_duration(1.2345), "1.234 s")
        self.assertEqual(_fmt_duration(75.5), "01:15.500")
        self.assertEqual(_fmt_duration(3723.25), "01:02:03.250")

    def test_per_job_format_adapts_precision(self) -> None:
        """Very fast jobs use milliseconds, slow ones minutes and hours."""
        self.assertEqual(_fmt_per_job(0.0125), "12.5 ms/job")
        self.assertEqual(_fmt_per_job(0.314), "314.0 ms/job")
        self.assertEqual(_fmt_per_job(1.2345), "1.234 s/job")
        self.assertEqual(_fmt_per_job(75.5), "01:15.500/job")
        self.assertEqual(_fmt_per_job(3723.25), "01:02:03.250/job")

    def test_plain_progress_skips_the_banner_even_on_a_terminal(self) -> None:
        """The fallback line stays clean; only the interactive panel draws the wordmark."""
        stream = FakeTTY()
        PlainProgress(1, 1, stream=stream)
        self.assertEqual(stream.getvalue(), "")

    def test_dumb_terminal_falls_back_to_the_plain_line(self) -> None:
        """A terminal that cannot move the cursor gets no Rich live panel."""
        with unittest.mock.patch.dict(os.environ, {"TERM": "dumb", "CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": ""}):
            progress = make_progress(2, 2, stream=FakeTTY())
        self.assertIsInstance(progress, PlainProgress)

    def test_rich_progress_draws_the_banner_and_captured_logs(self) -> None:
        """The interactive panel prints the wordmark once and forwards job logs."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            stream = FakeTTY()
            progress = RichProgress(1, 1, stream=stream)
            progress.mark_running("abc123", "seed=1")
            with progress.capture_output():
                print("hello from the job")
            progress.close()
        text = stream.getvalue()
        self.assertIn("the Library", text)
        self.assertIn("hello from the job", progress.logs)
        rendered = io.StringIO()
        from rich.console import Console

        Console(file=rendered, width=160).print(progress._renderable())
        self.assertIn("hello from the job", rendered.getvalue())

    def test_folded_error_keeps_the_last_frames_and_the_exception(self) -> None:
        """Long traces are folded down to the frames closest to the failure."""
        frames = "".join(
            f'  File "/tmp/job.py", line {line}, in step{line}\n    do_something()\n' for line in range(1, 6)
        )
        error = "Traceback (most recent call last):\n" + frames + "RuntimeError: boom"
        folded = _fold_error(error)
        self.assertIn("2 earlier frames folded", folded)
        self.assertIn("step5", folded)
        self.assertNotIn("step1", folded)
        self.assertTrue(folded.endswith("RuntimeError: boom"))

    def test_failure_formats_are_copyable(self) -> None:
        """Markdown, prompt and JSON include identity, context, params and traceback."""
        failure = Failure(
            "abc123",
            {"seed": 2},
            "RuntimeError: boom",
            Path("/tmp/jobs/abc123"),
            campaign="demo-1",
            phase="theory",
            experiment="e1",
        )
        markdown = failure_markdown(failure)
        payload = failure_json(failure)
        prompt = failure_prompt(failure)
        self.assertIn("# Job failed: `abc123`", markdown)
        self.assertIn("RuntimeError: boom", markdown)
        self.assertIn("demo-1", markdown)
        self.assertIn("theory / e1", markdown)
        self.assertIn('"key": "abc123"', payload)
        self.assertIn('"folder": "/tmp/jobs/abc123"', payload)
        self.assertIn('"campaign": "demo-1"', payload)
        self.assertIn("A krum job failed", prompt)
        self.assertIn("krum retry demo-1", prompt)
        self.assertIn("theory / e1", prompt)
        self.assertIn("RuntimeError: boom", prompt)

    def test_copy_key_cycles_markdown_prompt_and_json(self) -> None:
        """Pressing c copies the failure in rotating formats."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = RichProgress(1, 1, stream=FakeTTY())
            progress.failure = Failure("abc123", {"seed": 2}, "RuntimeError: boom", Path("/tmp/abc"))
            copied: list[str] = []
            progress._copy = copied.append  # ty:ignore[invalid-assignment]
            progress._on_key("c")
            progress._on_key("c")
            progress._on_key("c")
            progress.close()
        self.assertEqual(len(copied), 3)
        self.assertIn("# Job failed: `abc123`", copied[0])
        self.assertIn("A krum job failed", copied[1])
        self.assertIn('"key": "abc123"', copied[2])
        self.assertIn("copied failure as JSON", progress._notice)
        self.assertIn("next: Markdown", progress._notice)

    def test_retry_action_runs_the_failed_job_again(self) -> None:
        """A renderer asking to retry turns a transient failure into a done job."""
        store = Path(tempfile.mkdtemp(prefix="krum-progress-retry-"))
        marker = store / "fail-once"
        marker.touch()
        renderer = _RetryOnceProgress(1, 1, stream=FakeTTY())
        orchestrator = Orchestrator(store, progress=renderer)
        orchestrator.run(flaky_once, seed=1, marker=str(marker))
        summary = orchestrator.drain()
        self.assertEqual(summary.count("done"), 1)
        self.assertEqual(summary.count("failed"), 0)
        self.assertEqual(renderer.decisions, 1)
        self.assertEqual(renderer.failed, 0)
        self.assertEqual(renderer.reruns, 1)

    def test_quit_request_stops_after_the_current_job(self) -> None:
        """A quit request leaves the remaining queue for a later drain."""
        store = Path(tempfile.mkdtemp(prefix="krum-progress-quit-"))
        renderer = _QuitAfterOneProgress(2, 2, stream=FakeTTY())
        orchestrator = Orchestrator(store, progress=renderer)
        orchestrator.run(record, seed=1)
        orchestrator.run(record, seed=2)
        summary = orchestrator.drain()
        self.assertEqual(summary.count("done"), 1)
        self.assertEqual(summary.pending, 1)
        self.assertEqual(renderer.completed, 1)

    def test_plain_progress_skips_the_banner_on_a_plain_stream(self) -> None:
        """Redirected output stays free of the decorative wordmark."""
        stream = io.StringIO()
        progress = PlainProgress(1, 1, stream=stream)
        progress.advance(ran=True, duration=1.0)
        self.assertNotIn("the Library", stream.getvalue())

    def test_plain_progress_renders_a_line(self) -> None:
        """The plain renderer draws the count, ETA and description."""
        stream = FakeTTY()
        progress = PlainProgress(2, 2, stream=stream)
        progress.advance(ran=True, duration=1.0, description="abc")
        text = stream.getvalue()
        self.assertIn("1/2", text)
        self.assertIn("ETA", text)
        self.assertIn("abc", text)

    def test_plain_progress_closes_with_a_newline(self) -> None:
        """Closing leaves the terminal on a fresh line without a pointless ETA."""
        stream = FakeTTY()
        progress = PlainProgress(1, 1, stream=stream)
        progress.advance(ran=True, duration=1.0)
        progress.close()
        text = stream.getvalue()
        self.assertTrue(text.endswith("\n"))
        summary = text.rsplit("\r\x1b[K", 1)[-1]
        self.assertNotIn("ETA", summary)

    def test_eta_ignores_cached_jobs(self) -> None:
        """A cached job must not drag the estimate down.

        The ETA is built from the durations of the jobs that actually executed,
        so a burst of instant cached jobs leaves it unchanged.
        """
        progress = PlainProgress(4, 2, stream=FakeTTY())
        progress.advance(ran=False, duration=0.0)
        progress.advance(ran=True, duration=10.0)
        self.assertEqual(progress.runs_done, 1)
        eta = progress.eta()
        assert eta is not None
        self.assertAlmostEqual(eta, 10.0)

    def test_rerun_is_tracked_separately(self) -> None:
        """A retried job counts as both run and rerun."""
        progress = PlainProgress(3, 2, stream=FakeTTY())
        progress.advance(ran=True, rerun=True, duration=1.0)
        progress.advance(ran=True, duration=1.0)
        progress.advance(ran=False)
        self.assertEqual(progress.runs_done, 2)
        self.assertEqual(progress.reruns, 1)
        self.assertEqual(progress.cached, 1)

    def test_failure_reports_the_job_that_stopped_the_drain(self) -> None:
        """The closing report names the job, its parameters and its traceback."""
        stream = FakeTTY()
        progress = PlainProgress(3, 1, stream=stream)
        failure = Failure(
            key="abc123",
            params={"seed": 2, "lr": 0.1},
            error="Traceback (most recent call last):\nRuntimeError: boom",
            path=Path("/tmp/store/abc123"),
        )
        progress.fail(failure)
        progress.close()
        text = stream.getvalue()
        self.assertIn("job abc123 failed", text)
        self.assertIn("seed=2 · lr=0.1", text)
        self.assertIn("/tmp/store/abc123", text)
        self.assertIn("RuntimeError: boom", text)
        self.assertEqual(progress.failed, 1)

    def test_an_injected_renderer_receives_the_drain(self) -> None:
        """A renderer passed to the orchestrator is the one that is driven."""
        renderer = PlainProgress(1, 1, stream=FakeTTY())
        orchestrator = Orchestrator(Path(tempfile.mkdtemp(prefix="krum-progress-inject-")), progress=renderer)
        orchestrator.run(record, seed=1)
        orchestrator.drain()
        self.assertEqual(renderer.runs_done, 1)
        self.assertEqual(renderer.completed, 1)

    def test_an_empty_drain_draws_nothing(self) -> None:
        """Draining an empty queue prints no progress bar and no summary.

        Reading several metrics back with `get` drains once per metric, so a
        drain of nothing must not print a bare "Sweep complete" each time.
        """
        stream = FakeTTY()
        orchestrator = Orchestrator(Path(tempfile.mkdtemp(prefix="krum-progress-empty-")), progress=stream)
        summary = orchestrator.drain()
        self.assertEqual(len(summary.outcomes), 0)
        self.assertEqual(stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
