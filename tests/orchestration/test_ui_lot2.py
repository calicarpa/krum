"""Tests for Lot 2: TUI navigation/search, cache tools, profiles and doctor."""

import contextlib
import io
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase
from krum.orchestration.cli import main
from krum.orchestration.plan import build_plan
from krum.orchestration.progress import PlainProgress, RichProgress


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
            "    return Campaign('lot2', [Phase('phase', [Experiment('exp', build, description='demo', tags=('fast',), expected_seconds=2.0)])])",
        ])
        + "\n",
        encoding="utf-8",
    )
    return path


class TuiLot2Test(unittest.TestCase):
    """Test keyboard navigation, log search, pause, title and copy."""

    def _progress(self) -> RichProgress:
        return RichProgress(2, 2, stream=FakeTTY())

    def test_jobs_selection_enter_timeline_and_title(self) -> None:
        """Jobs view supports j/k, Enter opens timeline and context sets the title."""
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
            self.assertIn("paused", progress._notice)
            progress._on_key(" ")
            self.assertFalse(progress._manual_paused)
            opened: list[Path] = []
            progress._open_path = opened.append  # ty:ignore[invalid-assignment]
            progress._on_key("p")
            progress._on_key("o")
            self.assertEqual(opened, [Path("/tmp/job-k1")])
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
        self.root = Path(tempfile.mkdtemp(prefix="krum-lot2-"))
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
        self.assertIn("backend: local", shown.getvalue())
        doctor_out = io.StringIO()
        with contextlib.redirect_stdout(doctor_out):
            code = main(["doctor", str(self.definition), "--config", str(config), "--profile", "work"])
        self.assertEqual(code, 0)
        self.assertIn("[ok  ] definition", doctor_out.getvalue())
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
