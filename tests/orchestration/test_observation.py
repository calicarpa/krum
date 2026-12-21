"""Tests for campaign watch and log streaming."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from krum.orchestration import Metric
from krum.orchestration.cli import main
from krum.orchestration.watch import iter_campaign_logs, watch_campaign


def record(seed: int) -> None:
    """Record one metric quickly."""
    Metric("loss", dtype=float).push(0, float(seed))


def _write_definition(directory: Path, body: str | None = None) -> Path:
    """Write a minimal campaign declaration file."""
    path = directory / "experiment.py"
    if body is None:
        body = "\n".join([
            "from pathlib import Path",
            "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
            "def job(seed: int) -> None:",
            "    print(f'hello log {seed}', flush=True)",
            "    Metric('loss', dtype=float).push(0, float(seed))",
            "def build() -> Orchestrator:",
            "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
            "    orch.run(job, seed=1)",
            "    orch.run(job, seed=2)",
            "    return orch",
            "def campaign() -> Campaign:",
            "    return Campaign('cli-obs', [Phase('phase', [Experiment('exp', build)])])",
        ])
    path.write_text(body + "\n", encoding="utf-8")
    return path


class ObservationCliTest(unittest.TestCase):
    """Exercise logs and watch from the CLI."""

    def setUp(self) -> None:
        """Create a temporary project directory and campaign root."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-observation-test-"))
        self.campaigns = self.root / "campaigns"

    def _run_definition(self, definition: Path, campaign_id: str, extra: list[str] | None = None) -> int:
        args = ["run", str(definition), "--root", str(self.campaigns), "--campaign-id", campaign_id, "--no-progress"]
        if extra:
            args.extend(extra)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(args)

    def test_logs_command_and_watch_replay(self) -> None:
        """Logs can be printed/filtered and watch replays events through the display."""
        definition = _write_definition(self.root)
        self.assertEqual(self._run_definition(definition, "logs"), 0)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["logs", "logs", "--root", str(self.campaigns)]), 0)
        self.assertIn("[phase/exp] hello log 1", output.getvalue())
        self.assertIn("[phase/exp] hello log 2", output.getvalue())
        filtered = io.StringIO()
        with contextlib.redirect_stdout(filtered):
            self.assertEqual(main(["logs", "logs", "--root", str(self.campaigns), "--experiment", "other"]), 0)
        self.assertEqual(filtered.getvalue(), "")
        raw = "\n".join(iter_campaign_logs(self.campaigns / "logs", experiments=["exp"], prefix=False))
        self.assertIn("hello log 1", raw)

        watch_logs = io.StringIO()
        with contextlib.redirect_stdout(watch_logs):
            self.assertEqual(
                main(["watch", "logs", "--root", str(self.campaigns), "--logs", "--no-prefix"]),
                0,
            )
        self.assertIn("hello log 1", watch_logs.getvalue())
        self.assertNotIn("[phase/exp]", watch_logs.getvalue())
        watch_filtered = io.StringIO()
        with contextlib.redirect_stdout(watch_filtered):
            self.assertEqual(
                main(["watch", "logs", "--root", str(self.campaigns), "--logs", "--experiment", "other"]),
                0,
            )
        self.assertEqual(watch_filtered.getvalue(), "")
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertEqual(
                main(["watch", "logs", "--root", str(self.campaigns), "--logs", "--summary-json"]),
                2,
            )
        self.assertIn("--logs cannot be combined with --summary-json", error.getvalue())

        stream = io.StringIO()
        report = watch_campaign(self.campaigns / "logs", progress=stream)
        self.assertEqual(report["status"], "done")
        rendered = stream.getvalue()
        self.assertIn("Campaign cli-obs complete", rendered)
        self.assertIn("seed=1", rendered)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["watch", "logs", "--root", str(self.campaigns), "--no-tui"]), 0)

        listing = io.StringIO()
        with contextlib.redirect_stdout(listing):
            self.assertEqual(main(["campaign", "list", "--root", str(self.campaigns)]), 0)
        self.assertIn("Campaigns", listing.getvalue())
        self.assertIn("logs", listing.getvalue())
        self.assertIn("done", listing.getvalue())
        self.assertIn("cli-obs", listing.getvalue())
        listing_json = io.StringIO()
        with contextlib.redirect_stdout(listing_json):
            self.assertEqual(main(["campaign", "list", "--root", str(self.campaigns), "--json"]), 0)
        parsed = json.loads(listing_json.getvalue())
        self.assertEqual(parsed[0]["campaign"], "logs")
        self.assertEqual(parsed[0]["status"], "done")
        self.assertEqual(parsed[0]["title"], "cli-obs")
        self.assertEqual(parsed[0]["backend"], "local")
        self.assertEqual(parsed[0]["profile"], "local")
        self.assertEqual(Path(parsed[0]["directory"]), self.campaigns / "logs")
        empty = io.StringIO()
        with contextlib.redirect_stdout(empty):
            self.assertEqual(main(["campaign", "list", "--root", str(self.root / "missing")]), 0)
        self.assertIn("no campaigns found", empty.getvalue())

    def test_watch_follow_reads_live_events(self) -> None:
        """The event tailer handles appended chunks and incomplete lines."""
        from krum.orchestration.watch import EventTailer

        events_dir = self.root / "live" / "events"
        events_dir.mkdir(parents=True)
        path = events_dir / "campaign.jsonl"
        path.write_text('{"kind":"campaign_started","campaign":"x","timestamp":1,"data":{}}\n', encoding="utf-8")
        tailer = EventTailer(events_dir)
        first = tailer.poll()
        self.assertEqual([event.kind for event in first], ["campaign_started"])
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"kind":"campaign_finished","campaign":"x","timestamp":2,"data":{"status":"done"}}')
        self.assertEqual(tailer.poll(), [])
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        self.assertEqual(tailer.poll()[0].kind, "campaign_finished")


if __name__ == "__main__":
    unittest.main()
