"""Tests for campaigns of independent orchestrators and their event logs."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from krum.orchestration import (
    Campaign,
    Experiment,
    Metric,
    Orchestrator,
    Phase,
    RunFailed,
    read_events,
)
from krum.orchestration.cli import main


def record(seed: int) -> None:
    """Record one metric for a job."""
    Metric("loss", dtype=float).push(seed, float(seed))


def flaky(seed: int, marker: str) -> None:
    """Fail while the marker file exists."""
    flag = Path(marker)
    if flag.exists():
        flag.unlink()
        raise RuntimeError("campaign boom")
    record(seed)


def talkative(seed: int) -> None:
    """Write a line before recording a metric."""
    print(f"job log {seed}", flush=True)
    record(seed)


def _store(root: Path, name: str) -> Orchestrator:
    """Create an independent orchestrator in its own store."""
    return Orchestrator(Path(tempfile.mkdtemp(prefix=f"krum-{name}-", dir=root)), progress=False)


class CampaignTest(unittest.TestCase):
    """Exercise local campaign execution, events, caching and failures."""

    def setUp(self) -> None:
        """Create an isolated campaign root for each test."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-campaign-test-"))
        self.stores = self.root / "stores"
        self.stores.mkdir()
        self.events_root = self.root / "campaigns"

    def _single_campaign(self, build: Any, *, title: str = "demo") -> Campaign:
        return Campaign(title, [Phase("one", [Experiment("exp", build)])], root=self.events_root)

    def test_campaign_runs_phases_in_order_with_independent_orchestrators(self) -> None:
        """Each experiment owns its store while the campaign shares events and display."""
        order: list[str] = []
        built: list[int] = []

        def build_one() -> Orchestrator:
            orchestrator = _store(self.stores, "one")
            built.append(id(orchestrator))
            orchestrator.run(record, seed=1)
            return orchestrator

        def build_two() -> Orchestrator:
            orchestrator = _store(self.stores, "two")
            built.append(id(orchestrator))
            orchestrator.run(record, seed=2)
            return orchestrator

        def finalize_one(orchestrator: Orchestrator) -> None:
            order.append("one")
            self.assertEqual(orchestrator.store.root.parent, self.stores)

        def finalize_two(orchestrator: Orchestrator) -> None:
            order.append("two")
            self.assertEqual(orchestrator.store.root.parent, self.stores)

        campaign = Campaign(
            "demo",
            [
                Phase("theory", [Experiment("e1", build_one, finalize_one)]),
                Phase("applied", [Experiment("e2", build_two, finalize_two)]),
            ],
            root=self.events_root,
        )
        result = campaign.run(progress=False, campaign_id="demo")
        self.assertEqual(result.status, "done")
        self.assertEqual(
            [(stage.phase, stage.experiment, stage.status) for stage in result.stages],
            [
                ("theory", "e1", "done"),
                ("applied", "e2", "done"),
            ],
        )
        self.assertEqual(order, ["one", "two"])
        self.assertEqual(len(set(built)), 2)
        self.assertNotEqual(built[0], built[1])
        self.assertTrue((result.directory / "manifest.json").is_file())
        self.assertIn("Campaign demo", result.report())

        events = read_events(result.directory / "events")
        kinds = [event.kind for event in events]
        self.assertEqual(kinds[0], "campaign_started")
        self.assertEqual(kinds[-1], "campaign_finished")
        self.assertLess(kinds.index("phase_started", 0, 4), kinds.index("phase_finished"))
        self.assertIn("experiment_started", kinds)
        self.assertIn("job_started", kinds)
        self.assertIn("job_done", kinds)
        self.assertIn("experiment_finished", kinds)
        self.assertEqual(sum(1 for kind in kinds if kind == "job_done"), 2)
        self.assertEqual(len(list((result.directory / "events").glob("*.jsonl"))), 3)

    def test_selection_skips_unselected_builders(self) -> None:
        """Phase and experiment filters restrict both execution and construction."""
        built: list[str] = []

        def make(name: str) -> Any:
            def build() -> Orchestrator:
                built.append(name)
                orchestrator = _store(self.stores, name)
                orchestrator.run(record, seed=1)
                return orchestrator

            return build

        campaign = Campaign(
            "demo",
            [
                Phase("theory", [Experiment("e1", make("e1")), Experiment("e2", make("e2"))]),
                Phase("applied", [Experiment("e7", make("e7"))]),
            ],
            root=self.events_root,
        )
        result = campaign.run(phases=["applied"], progress=False, campaign_id="selected")
        self.assertEqual(built, ["e7"])
        self.assertEqual([(stage.phase, stage.experiment) for stage in result.stages], [("applied", "e7")])
        with self.assertRaises(ValueError):
            campaign.run(phases=["missing"], progress=False)
        with self.assertRaises(ValueError):
            campaign.run(experiments=["missing"], progress=False)

    def test_second_run_reuses_cache_and_emits_cached_events(self) -> None:
        """A repeated campaign skips completed jobs and still finalizes."""
        finalizes: list[int] = []
        store = self.stores / "cache-store"

        def build() -> Orchestrator:
            orchestrator = Orchestrator(store, progress=False)
            orchestrator.run(record, seed=1)
            orchestrator.run(record, seed=2)
            return orchestrator

        def finalize(_: Any) -> None:
            finalizes.append(1)

        campaign = self._single_campaign(build)
        # Bind finalize on the experiment for this test.
        campaign.phases[0].experiments[0].finalize = finalize
        first = campaign.run(progress=False, campaign_id="first")
        second = campaign.run(progress=False, campaign_id="second")
        self.assertEqual(first.stages[0].summary.count("done"), 2)
        self.assertEqual(second.stages[0].summary.count("skipped"), 2)
        self.assertEqual(finalizes, [1, 1])
        kinds = [event.kind for event in read_events(second.directory / "events")]
        self.assertEqual(kinds.count("job_cached"), 2)
        self.assertNotIn("job_done", kinds)

    def test_failure_stops_later_experiments_and_records_events(self) -> None:
        """A failed job aborts the campaign after emitting failure events."""
        marker = self.stores / "fail-once"
        marker.touch()
        finalizes: list[str] = []

        def build_failing() -> Orchestrator:
            orchestrator = _store(self.stores, "failing")
            orchestrator.run(flaky, seed=1, marker=str(marker))
            return orchestrator

        def build_later() -> Orchestrator:
            orchestrator = _store(self.stores, "later")
            orchestrator.run(record, seed=2)
            return orchestrator

        campaign = Campaign(
            "failing",
            [
                Phase(
                    "theory",
                    [
                        Experiment("broken", build_failing, lambda _: finalizes.append("broken")),
                        Experiment("later", build_later, lambda _: finalizes.append("later")),
                    ],
                )
            ],
            root=self.events_root,
        )
        with self.assertRaises(RunFailed) as caught:
            campaign.run(progress=False, campaign_id="failed")
        self.assertEqual(caught.exception.summary.count("failed"), 1)
        self.assertEqual(finalizes, [])
        events = read_events(self.events_root / "failed" / "events")
        kinds = [event.kind for event in events]
        self.assertIn("job_failed", kinds)
        self.assertIn("experiment_finished", kinds)
        self.assertEqual(kinds.count("job_started"), 1)
        failed = next(event for event in events if event.kind == "job_failed")
        self.assertEqual(failed.data["params"]["seed"], 1)
        self.assertIn("campaign boom", failed.data["error"])
        finished = next(event for event in events if event.kind == "campaign_finished")
        self.assertEqual(finished.data["status"], "failed")
        self.assertEqual(finished.data["failed"], 1)

    def test_job_logs_are_captured_as_events_and_stdout_is_restored(self) -> None:
        """Campaign capture emits log events without leaking the stream."""
        original = sys.stdout

        def build() -> Orchestrator:
            orchestrator = _store(self.stores, "talkative")
            orchestrator.run(talkative, seed=3)
            return orchestrator

        campaign = self._single_campaign(build)
        result = campaign.run(progress=False, campaign_id="logs")
        self.assertIs(sys.stdout, original)
        logs = [event.data["line"] for event in read_events(result.directory / "events") if event.kind == "log"]
        self.assertIn("job log 3", logs)

    def test_cli_run_loads_a_definition_and_filters(self) -> None:
        """The krum CLI loads campaign(), passes filters and prints the report."""
        project = self.root / "project"
        project.mkdir()
        definition = project / "experiment.py"
        definition.write_text(
            "\n".join([
                "from pathlib import Path",
                "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
                "",
                "def job(seed: int) -> None:",
                "    Metric('loss', dtype=float).push(seed, float(seed))",
                "",
                "def build() -> Orchestrator:",
                "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
                "    orch.run(job, seed=1)",
                "    return orch",
                "",
                "def campaign() -> Campaign:",
                "    return Campaign(",
                "        'cli-demo',",
                "        [",
                "            Phase('theory', [Experiment('e1', build)]),",
                "            Phase('applied', [Experiment('e7', build)]),",
                "        ],",
                "        root=Path(__file__).with_name('campaigns'),",
                "    )",
            ])
            + "\n",
            encoding="utf-8",
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["run", str(definition), "--phase", "theory", "--no-progress", "--campaign-id", "cli"])
        self.assertEqual(code, 0)
        self.assertIn("Campaign cli", output.getvalue())
        self.assertIn("theory/e1", output.getvalue())
        self.assertNotIn("applied/e7", output.getvalue())
        directories = list((project / "campaigns" / "cli" / "events").glob("*.jsonl"))
        self.assertTrue(directories)
        self.assertTrue((project / "store").is_dir())

    def test_cli_unknown_phase_returns_usage_error(self) -> None:
        """A bad filter exits with code 2 instead of running anything."""
        definition = self.root / "bad.py"
        definition.write_text(
            "from krum.orchestration import Campaign, Experiment, Phase, Orchestrator\n"
            "def build():\n    return Orchestrator('unused', progress=False)\n"
            "def campaign():\n    return Campaign('bad', [Phase('one', [Experiment('e', build)])])\n",
            encoding="utf-8",
        )
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            code = main(["run", str(definition), "--phase", "missing", "--no-progress"])
        self.assertEqual(code, 2)
        self.assertIn("unknown phase", output.getvalue())


if __name__ == "__main__":
    unittest.main()
