"""Tests for TUI navigation/search, cache tools, profiles and doctor."""

import contextlib
import io
import json
import os
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from typing import Any

from krum import __version__
from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase
from krum.orchestration.campaign.cache import campaign_cache_entries
from krum.orchestration.cli import main
from krum.orchestration.plan import build_plan
from krum.orchestration.progress import Failure, PlainProgress, RichProgress


class FakeTTY(io.StringIO):
    """An interactive string stream."""

    def isatty(self) -> bool:
        """Claim an interactive terminal."""
        return True


def record(seed: int) -> None:
    """Record one metric."""
    Metric("loss", dtype=float).push(0, float(seed))


def _write_definition(directory: Path) -> Path:
    path = directory / "experiment.py"
    path.write_text(
        "\n".join([
            "from pathlib import Path",
            "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
            "def job(seed: int) -> None:",
            "    Metric('loss', dtype=float).push(0, float(seed))",
            "def build() -> Orchestrator:",
            "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
            "    orch.run(job, seed=1)",
            "    orch.run(job, seed=2)",
            "    return orch",
            "def campaign() -> Campaign:",
            "    return Campaign('tui-cache', [Phase('phase', [Experiment('exp', build, description='demo', tags=('fast',), expected_seconds=2.0)])])",
        ])
        + "\n",
        encoding="utf-8",
    )
    return path


class TuiControlsTest(unittest.TestCase):
    """Test keyboard navigation, log search, pause, title and copy."""

    def _progress(self) -> RichProgress:
        return RichProgress(2, 2, stream=FakeTTY())

    def test_jobs_selection_enter_timeline_and_title(self) -> None:
        """Jobs view supports j/k and arrows, Enter opens timeline and context sets the title."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            stream = FakeTTY()
            progress = RichProgress(2, 2, stream=stream)
            progress.mark_running("k1", "seed=1")
            progress.advance(ran=True, duration=0.1, description="seed=1")
            progress.mark_running("k2", "seed=2")
            progress.advance(ran=True, duration=0.1, description="seed=2")
            progress._on_key("p")
            self.assertEqual(progress._view, "jobs")
            progress._on_key("UP")
            self.assertEqual(progress._selected_key, "k1")
            progress._on_key("DOWN")
            self.assertEqual(progress._selected_key, "k2")
            progress._on_key("k")
            self.assertEqual(progress._selected_key, "k1")
            progress._on_key("\r")
            self.assertEqual(progress._view, "timeline")
            self.assertEqual(progress._timeline_key, "k1")
            progress._on_key("\x1b")
            self.assertEqual(progress._view, "status")
            progress.set_context("theory", "e1", 0, 2)
            self.assertIn("\x1b]0;Krum · theory · e1 · 1/2\x07", stream.getvalue())
            progress.close()

    def test_escape_sequences_decode_arrow_keys(self) -> None:
        """CSI/SS3 arrow sequences decode to named keys; lone Escape stays Escape."""
        from krum.orchestration.ui.progress import _decode_escape

        self.assertEqual(_decode_escape(b"\x1b[A"), "UP")
        self.assertEqual(_decode_escape(b"\x1b[B"), "DOWN")
        self.assertEqual(_decode_escape(b"\x1b[C"), "RIGHT")
        self.assertEqual(_decode_escape(b"\x1b[D"), "LEFT")
        self.assertEqual(_decode_escape(b"\x1bOA"), "UP")
        self.assertEqual(_decode_escape(b"\x1b[1;5B"), "DOWN")
        self.assertEqual(_decode_escape(b"\x1b"), "\x1b")
        self.assertIsNone(_decode_escape(b"\x1b[5~"))

    def test_log_search_and_copy(self) -> None:
        """Slash searches logs, Enter applies and y copies the last match."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = self._progress()
            progress.log("alpha")
            progress.log("beta")
            progress.log("error gamma")
            copied: list[str] = []
            progress._copy = copied.append  # ty:ignore[invalid-assignment]
            progress._on_key("l")
            progress._on_key("/")
            self.assertTrue(progress._search_mode)
            for char in "beta":
                progress._on_key(char)
            progress._on_key("\r")
            self.assertEqual(progress._log_filter, "beta")
            self.assertEqual(progress._filtered_logs(), ["beta"])
            progress._on_key("y")
            self.assertEqual(copied, ["beta"])
            progress._on_key("/")
            progress._on_key("\x1b")
            self.assertFalse(progress._search_mode)
            progress.close()

    def test_space_toggles_pause_and_open_folder_hook(self) -> None:
        """Space toggles pause and o uses the job or result folder."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = self._progress()
            progress.mark_running("k1", "seed=1", Path("/tmp/job-k1"))
            progress._on_key(" ")
            self.assertTrue(progress._manual_paused)
            self.assertIn("pausing", progress._notice)
            progress._on_key(" ")
            self.assertFalse(progress._manual_paused)
            opened: list[Path] = []
            progress._open_path = opened.append  # ty:ignore[invalid-assignment]
            progress._on_key("p")
            progress._on_key("o")
            self.assertEqual(opened, [Path("/tmp/job-k1")])
            progress.close()

    def test_concurrent_jobs_are_tracked_by_key(self) -> None:
        """Interleaved jobs keep separate statuses, timings, metrics and metadata."""
        from rich.console import Console

        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = RichProgress(4, 4, stream=FakeTTY())
            progress.mark_running("ka", "A", phase="theory", experiment="a", host="node1", slurm_job_id="101", gpus="0")
            progress.mark_running(
                "kb", "B", phase="applied", experiment="b", host="node2", slurm_job_id="102", gpus="1"
            )
            progress.job_metric("ka", "loss", 1, 0.5)
            progress.job_metric("kb", "loss", 1, 0.25)
            self.assertEqual([job.key for job in progress.running_jobs()], ["ka", "kb"])

            def rendered(renderable: object) -> str:
                output = io.StringIO()
                Console(file=output, width=140).print(renderable)
                return output.getvalue()

            self.assertIn("2 running", rendered(progress._status_panel()))
            progress.advance(ran=True, duration=2.0, description="B", key="kb")
            self.assertEqual([job.key for job in progress.running_jobs()], ["ka"])
            self.assertIn("loss=0.5 @ 1", rendered(progress._status_panel()))
            progress.advance(ran=True, duration=3.0, description="A", key="ka")
            self.assertEqual(progress.completed, 2)
            self.assertEqual(progress.runs_done, 2)
            by_key = {job.key: job for job in progress.jobs}
            self.assertEqual(by_key["ka"].status, "done")
            self.assertEqual(by_key["kb"].status, "done")
            self.assertEqual(by_key["ka"].seconds, 3.0)
            self.assertEqual(by_key["kb"].seconds, 2.0)
            self.assertEqual(by_key["ka"].last_metric, ("loss", 1, 0.5))
            self.assertEqual(by_key["kb"].last_metric, ("loss", 1, 0.25))
            progress._timeline_key = "kb"
            timeline = rendered(progress._timeline_panel())
            self.assertIn("applied / b", timeline)
            self.assertIn("host=node2", timeline)
            self.assertIn("job=102", timeline)
            self.assertIn("gpus=1", timeline)
            self.assertIn("metric", timeline)
            progress.close()

    def test_watch_replays_interleaved_parallel_jobs_by_key(self) -> None:
        """Watch tails interleaved events and attaches them to the matching job key."""
        from krum.orchestration.watch import watch_campaign

        directory = Path(tempfile.mkdtemp(prefix="krum-watch-")) / "parallel"
        events = directory / "events"
        events.mkdir(parents=True)
        manifest = {
            "campaign": "parallel",
            "title": "parallel",
            "backend": "slurm",
            "profile": "test",
            "phases": [
                {
                    "name": "theory",
                    "experiments": [
                        {"name": "a", "jobs": 1, "runs": 1},
                        {"name": "b", "jobs": 1, "runs": 1},
                    ],
                }
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        records = [
            ("campaign_started", 1.0, None, None, {"total_jobs": 2, "total_runs": 2}),
            (
                "job_started",
                1.1,
                "theory",
                "a",
                {"key": "ka", "description": "A", "host": "node1", "slurm_job_id": "101", "gpus": "0"},
            ),
            (
                "job_started",
                1.2,
                "theory",
                "b",
                {"key": "kb", "description": "B", "host": "node2", "slurm_job_id": "102", "gpus": "1"},
            ),
            ("job_progress", 1.3, "theory", "a", {"key": "ka", "name": "loss", "step": 1, "value": 0.5}),
            ("job_progress", 1.4, "theory", "b", {"key": "kb", "name": "loss", "step": 1, "value": 0.25}),
            ("job_done", 1.8, "theory", "b", {"key": "kb", "description": "B", "seconds": 0.6}),
            ("job_done", 2.1, "theory", "a", {"key": "ka", "description": "A", "seconds": 0.9}),
            ("campaign_finished", 2.2, None, None, {"status": "done", "seconds": 1.2}),
        ]
        lines = [
            json.dumps({
                "kind": kind,
                "campaign": "parallel",
                "timestamp": stamp,
                "phase": phase,
                "experiment": experiment,
                "data": data,
            })
            for kind, stamp, phase, experiment, data in records
        ]
        (events / "campaign.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with unittest.mock.patch.dict(os.environ, {"KRUM_NO_TUI": "1"}):
            progress = RichProgress(2, 2, stream=FakeTTY())
            report = watch_campaign(directory, progress=progress)
        self.assertEqual(report["status"], "done")
        by_key = {job.key: job for job in progress.jobs}
        self.assertEqual(by_key["ka"].status, "done")
        self.assertEqual(by_key["kb"].status, "done")
        self.assertEqual(by_key["ka"].host, "node1")
        self.assertEqual(by_key["kb"].host, "node2")
        self.assertEqual(by_key["ka"].gpus, "0")
        self.assertEqual(by_key["kb"].seconds, 0.6)
        self.assertEqual(by_key["ka"].seconds, 0.9)
        self.assertEqual(by_key["ka"].last_metric, ("loss", 1, 0.5))
        self.assertEqual(by_key["kb"].last_metric, ("loss", 1, 0.25))

    def test_status_panel_shows_logo_version_and_state(self) -> None:
        """The pinned panel shows the Krum mark, version and lifecycle state."""
        from rich.console import Console

        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = RichProgress(1, 1, stream=FakeTTY())

            def rendered() -> str:
                output = io.StringIO()
                Console(file=output, width=140).print(progress._status_panel())
                return output.getvalue()

            text = rendered()
            self.assertIn("◈ Krum", text)
            self.assertIn(__version__, text)
            self.assertIn("starting", text)
            progress.mark_running("k1", "seed=1")
            self.assertIn("running", rendered())
            progress._on_key(" ")
            self.assertIn("pausing", rendered())
            progress._on_key(" ")
            progress.fail(Failure("k1", {"seed": 1}, "RuntimeError: boom"))
            self.assertIn("failed", rendered())
            progress.retry_job("k1")
            self.assertIn("running", rendered())
            progress.advance(ran=True, duration=0.1, description="seed=1", key="k1")
            self.assertIn("done", rendered())
            progress.close()

    def test_watch_keeps_interactive_panel_open_after_finish(self) -> None:
        """An interactive watch stays open on a finished campaign until q, with logs browsable."""
        from krum.orchestration.watch import watch_campaign

        directory = Path(tempfile.mkdtemp(prefix="krum-watch-finished-"))
        events = directory / "events"
        events.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            json.dumps({
                "campaign": "finished",
                "title": "finished",
                "backend": "local",
                "profile": "local",
                "phases": [{"name": "p", "experiments": [{"name": "e", "jobs": 1, "runs": 1}]}],
            }),
            encoding="utf-8",
        )
        records = [
            ("campaign_started", 1.0, None, {"total_jobs": 1, "total_runs": 1}),
            ("job_started", 1.1, "p", {"key": "k1", "description": "seed=1"}),
            ("log", 1.2, "p", {"line": "hello finished watch"}),
            ("job_done", 1.5, "p", {"key": "k1", "description": "seed=1", "seconds": 0.4}),
            ("campaign_finished", 1.6, None, {"status": "done", "seconds": 0.6}),
        ]
        (events / "campaign.jsonl").write_text(
            "\n".join(
                json.dumps({
                    "kind": kind,
                    "campaign": "finished",
                    "timestamp": stamp,
                    "phase": phase,
                    "data": data,
                })
                for kind, stamp, phase, data in records
            )
            + "\n",
            encoding="utf-8",
        )
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = RichProgress(1, 1, stream=FakeTTY())
            holder: dict[str, Any] = {}
            thread = threading.Thread(
                target=lambda: holder.setdefault(
                    "report", watch_campaign(directory, progress=progress, poll_interval=0.01)
                ),
                daemon=True,
            )
            thread.start()
            deadline = time.time() + 2.0
            while (
                len(progress.jobs) < 1 or progress._state() != "done" or progress._finished_elapsed is None
            ) and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(thread.is_alive())
            self.assertEqual(progress._state(), "done")
            self.assertAlmostEqual(progress.elapsed(), 0.6, places=3)
            time.sleep(0.05)
            self.assertAlmostEqual(progress.elapsed(), 0.6, places=3)
            progress._on_key("l")
            self.assertEqual(progress._view, "logs")
            self.assertIn("hello finished watch", progress._filtered_logs())
            progress._on_key("q")
            thread.join(timeout=2.0)
            self.assertFalse(thread.is_alive())
            self.assertEqual(holder["report"]["status"], "done")

    def test_pause_freezes_timers_only_when_pause_hook_runs(self) -> None:
        """Requesting pause keeps timers running until the current job's pause hook starts."""
        clock = [100.0]
        with (
            unittest.mock.patch.dict(
                os.environ,
                {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"},
            ),
            unittest.mock.patch("krum.orchestration.ui.progress.perf_counter", side_effect=lambda: clock[0]),
        ):
            progress = RichProgress(1, 1, stream=FakeTTY())
            progress.mark_running("k1", "seed=1")
            clock[0] = 110.0
            progress.advance(ran=True, duration=10.0, description="seed=1", key="k1")
            self.assertAlmostEqual(progress.elapsed(), 10.0)
            self.assertAlmostEqual(progress.seconds_per_job(), 10.0)
            progress._on_key(" ")
            self.assertEqual(progress._state(), "pausing")
            clock[0] = 130.0
            self.assertAlmostEqual(progress.elapsed(), 30.0)
            self.assertAlmostEqual(progress.seconds_per_job(), 30.0)
            with unittest.mock.patch.object(progress, "_refresh"):
                thread = threading.Thread(target=progress.pause, daemon=True)
                thread.start()
                deadline = time.time() + 2.0
                while not progress._pause_active and time.time() < deadline:
                    time.sleep(0.005)
                self.assertTrue(progress._pause_active)
                self.assertEqual(progress._state(), "paused")
                clock[0] = 150.0
                self.assertAlmostEqual(progress.elapsed(), 30.0)
                self.assertAlmostEqual(progress.seconds_per_job(), 30.0)
                progress._on_key(" ")
                thread.join(timeout=2.0)
                self.assertFalse(thread.is_alive())
            clock[0] = 160.0
            self.assertAlmostEqual(progress.elapsed(), 40.0)
            self.assertAlmostEqual(progress.seconds_per_job(), 40.0)
            progress.close()

    def test_plain_progress_honours_no_color(self) -> None:
        """The plain fallback emits no ANSI colors under NO_COLOR."""
        with unittest.mock.patch.dict(os.environ, {"NO_COLOR": "1", "TERM": "xterm-256color"}):
            stream = FakeTTY()
            progress = PlainProgress(1, 1, stream=stream)
            progress.advance(ran=True, duration=1.0, description="job")
            progress.close()
        text = stream.getvalue()
        self.assertIn("1 run", text)
        self.assertNotIn("\x1b[36m", text)


class CacheCliTest(unittest.TestCase):
    """Test cache listing/cleaning, metadata, profiles and doctor."""

    def setUp(self) -> None:
        """Run a small campaign once for cache and metadata tests."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-tui-cache-"))
        self.definition = _write_definition(self.root)
        self.campaigns = self.root / "campaigns"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main([
                "run",
                str(self.definition),
                "--root",
                str(self.campaigns),
                "--campaign-id",
                "c1",
                "--no-progress",
            ])
        self.assertEqual(code, 0)

    def test_manifest_metadata_store_and_expected_estimate(self) -> None:
        """Manifest keeps metadata/store and plans use expected_seconds as fallback."""
        manifest = json.loads((self.campaigns / "c1" / "manifest.json").read_text(encoding="utf-8"))
        experiment = manifest["phases"][0]["experiments"][0]
        self.assertEqual(experiment["description"], "demo")
        self.assertEqual(experiment["tags"], ["fast"])
        self.assertEqual(experiment["expected_seconds"], 2.0)
        self.assertEqual(Path(experiment["store"]).resolve(), (self.root / "store").resolve())
        campaign = Campaign(
            "expected-only",
            [
                Phase(
                    "p",
                    [
                        Experiment(
                            "e",
                            lambda: _empty_orchestrator(self.root / "fresh-store"),
                            expected_seconds=3.5,
                        )
                    ],
                )
            ],
        )
        plan = build_plan(campaign)
        self.assertEqual(plan.experiments[0].estimated_seconds, 7.0)  # type: ignore[union-attr]

    def test_cache_list_filters_phases_experiments_keys_and_titles(self) -> None:
        """Cache list covers whole campaigns and filters by phase, experiment, key or title."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["cache", "list", "c1", "--root", str(self.campaigns), "--json"]), 0)
        entries = json.loads(output.getvalue())
        self.assertEqual(len(entries), 2)
        self.assertEqual({entry["phase"] for entry in entries}, {"phase"})
        self.assertEqual({entry["experiment"] for entry in entries}, {"exp"})
        # Campaign title resolves to the most recently created matching campaign.
        old_dir = self.campaigns / "tui-cache-old"
        old_dir.mkdir()
        old_store = self.root / "old-store"
        (old_store / "oldkey1234567890").mkdir(parents=True)
        (old_dir / "manifest.json").write_text(
            json.dumps({
                "campaign": "tui-cache-old",
                "title": "tui-cache",
                "created": "2000-01-01T00:00:00+00:00",
                "phases": [{"name": "phase", "experiments": [{"name": "exp", "store": str(old_store)}]}],
            }),
            encoding="utf-8",
        )
        title_output = io.StringIO()
        with contextlib.redirect_stdout(title_output):
            self.assertEqual(main(["cache", "list", "tui-cache", "--root", str(self.campaigns), "--json"]), 0)
        title_entries = json.loads(title_output.getvalue())
        self.assertEqual(len(title_entries), 2)
        self.assertNotIn("oldkey1234567890", {entry["key"] for entry in title_entries})
        phase_output = io.StringIO()
        with contextlib.redirect_stdout(phase_output):
            self.assertEqual(
                main(["cache", "list", "c1", "--root", str(self.campaigns), "--phase", "phase", "--json"]),
                0,
            )
        self.assertEqual(len(json.loads(phase_output.getvalue())), 2)
        other_output = io.StringIO()
        with contextlib.redirect_stdout(other_output):
            self.assertEqual(
                main(["cache", "list", "c1", "--root", str(self.campaigns), "--phase", "other", "--json"]),
                0,
            )
        self.assertEqual(json.loads(other_output.getvalue()), [])
        key_prefix = entries[0]["key"][:8]
        key_output = io.StringIO()
        with contextlib.redirect_stdout(key_output):
            self.assertEqual(
                main(["cache", "list", "c1", "--root", str(self.campaigns), "--key", key_prefix, "--json"]),
                0,
            )
        keyed = json.loads(key_output.getvalue())
        self.assertEqual(len(keyed), 1)
        self.assertEqual(keyed[0]["key"], entries[0]["key"])
        text_output = io.StringIO()
        with contextlib.redirect_stdout(text_output):
            self.assertEqual(main(["cache", "list", "c1", "--root", str(self.campaigns)]), 0)
        self.assertIn("phase", text_output.getvalue())
        self.assertIn("experiment", text_output.getvalue())
        self.assertIn("status", text_output.getvalue())
        self.assertIn("exp", text_output.getvalue())
        store_a, store_b = self.root / "store-a", self.root / "store-b"
        (store_a / "aaaa").mkdir(parents=True)
        (store_b / "bbbb").mkdir(parents=True)
        manifest = {
            "phases": [
                {"name": "one", "experiments": [{"name": "e1", "store": str(store_a)}]},
                {"name": "two", "experiments": [{"name": "e2", "store": str(store_b)}]},
            ]
        }
        all_entries = campaign_cache_entries(self.root, manifest)
        self.assertEqual([(entry.phase, entry.experiment) for entry in all_entries], [("one", "e1"), ("two", "e2")])
        clean_output = io.StringIO()
        with contextlib.redirect_stdout(clean_output):
            self.assertEqual(
                main(["cache", "clean", "c1", "--root", str(self.campaigns), "--phase", "phase", "--dry-run"]),
                0,
            )
        self.assertIn("would remove 2", clean_output.getvalue())

    def test_cache_list_clean_older_and_stale(self) -> None:
        """Cache list reports entries; clean filters by stale, experiment and age."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["cache", "list", "c1", "--root", str(self.campaigns), "--json"]), 0)
        entries = json.loads(output.getvalue())
        self.assertEqual(len(entries), 2)
        # Add a stale folder manually and clean only it.
        store = self.root / "store"
        stale = store / "deadbeefdeadbeef"
        stale.mkdir()
        (stale / "DONE").write_text("", encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["cache", "clean", "c1", "--root", str(self.campaigns), "--stale"]), 0)
        self.assertIn("removed 1", output.getvalue())
        self.assertFalse(stale.exists())
        job_dirs = [item for item in store.iterdir() if item.name != ".staging"]
        self.assertEqual(len(job_dirs), 2)
        # Clean by experiment and age.
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                main([
                    "cache",
                    "clean",
                    "c1",
                    "--root",
                    str(self.campaigns),
                    "--experiment",
                    "exp",
                    "--older-than",
                    "365",
                ]),
                0,
            )
        self.assertIn("removed 0", output.getvalue())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                main([
                    "cache",
                    "clean",
                    "c1",
                    "--root",
                    str(self.campaigns),
                    "--experiment",
                    "exp",
                    "--dry-run",
                ]),
                0,
            )
        self.assertIn("would remove 2", output.getvalue())
        job_dirs = [item for item in store.iterdir() if item.name != ".staging"]
        self.assertEqual(len(job_dirs), 2)

    def test_cache_clean_requires_filter(self) -> None:
        """Cleaning without any selector is refused."""
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            code = main(["cache", "clean", "c1", "--root", str(self.campaigns)])
        self.assertEqual(code, 2)
        self.assertIn("requires at least one", error.getvalue())
        self.assertIn("--stale --dry-run", error.getvalue())
        self.assertIn("✗ Error · krum cache clean", error.getvalue())

    def test_profiles_cli_and_doctor(self) -> None:
        """Profiles list/show and doctor report configuration status."""
        config = self.root / "krum.toml"
        config.write_text('[profiles.work]\nbackend = "local"\npartition = "cpu_p1"\n', encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["profiles", "list", "--config", str(config), "--json"]), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["profiles"]["work"]["backend"], "local")
        self.assertEqual(data["profiles"]["work"]["options"]["partition"], "cpu_p1")
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(main(["profiles", "show", "work", "--config", str(config)]), 0)
        self.assertIn("Profile · work", shown.getvalue())
        self.assertIn("backend", shown.getvalue())
        self.assertIn("local", shown.getvalue())
        self.assertIn("partition", shown.getvalue())
        listed = io.StringIO()
        with contextlib.redirect_stdout(listed):
            self.assertEqual(main(["profiles", "list", "--config", str(config)]), 0)
        self.assertIn("Profiles", listed.getvalue())
        self.assertIn("config files:", listed.getvalue())
        doctor_out = io.StringIO()
        with contextlib.redirect_stdout(doctor_out):
            code = main(["doctor", str(self.definition), "--config", str(config), "--profile", "work"])
        self.assertEqual(code, 0)
        doctor_text = doctor_out.getvalue()
        self.assertIn("Doctor · Krum", doctor_text)
        self.assertIn("definition", doctor_text)
        self.assertIn("✓ ok", doctor_text)
        status_out = io.StringIO()
        with contextlib.redirect_stdout(status_out):
            self.assertEqual(main(["status", "c1", "--root", str(self.campaigns)]), 0)
        status_text = status_out.getvalue()
        self.assertIn("Status · c1", status_text)
        self.assertIn("completed", status_text)
        self.assertIn("done", status_text)
        stale_error = io.StringIO()
        with contextlib.redirect_stderr(stale_error):
            code = main(["profiles", "show", "missing", "--config", str(config)])
        self.assertEqual(code, 2)


def _empty_orchestrator(root: Path) -> Orchestrator:
    orchestrator = Orchestrator(root, progress=False)
    orchestrator.run(record, seed=1)
    orchestrator.run(record, seed=2)
    return orchestrator


if __name__ == "__main__":
    unittest.main()
