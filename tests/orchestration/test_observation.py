"""Tests for campaign planning, watch, logs, retry, reports and summary JSON."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase
from krum.orchestration.cli import main
from krum.orchestration.plan import build_plan, plan_to_dict, render_plan
from krum.orchestration.report import build_report, render_html, render_markdown, report_json
from krum.orchestration.watch import iter_campaign_logs, watch_campaign


def record(seed: int) -> None:
    """Record one metric quickly."""
    Metric("loss", dtype=float).push(0, float(seed))


def talkative(seed: int) -> None:
    """Print a job log and record a metric."""
    print(f"hello log {seed}", flush=True)
    record(seed)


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


class PlanTest(unittest.TestCase):
    """Dry-run planning with cache reasons and duration estimates."""

    def setUp(self) -> None:
        """Create an isolated campaign root."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-plan-test-"))
        self.store = self.root / "store"
        self.campaigns = self.root / "campaigns"

    def _campaign(self, *, count: int = 2) -> Campaign:
        def build() -> Orchestrator:
            orchestrator = Orchestrator(self.store, progress=False)
            for seed in range(count):
                orchestrator.run(record, seed=seed)
            return orchestrator

        return Campaign("plan-demo", [Phase("theory", [Experiment("e1", build)])], root=self.campaigns)

    def test_plan_counts_cache_reasons_and_estimates(self) -> None:
        """Plan reports misses, then cache reuse, then forced reruns with estimates."""
        campaign = self._campaign()
        fresh = build_plan(campaign)
        self.assertEqual(fresh.total_jobs, 2)
        self.assertEqual(fresh.runs, 2)
        self.assertEqual(fresh.cached, 0)
        experiment = fresh.experiments[0]
        self.assertEqual(experiment.reasons, {"no recorded result": 2})
        self.assertIsNone(experiment.estimated_seconds)
        self.assertIsNone(fresh.estimated_seconds)
        self.assertIn("no recorded result", render_plan(fresh))
        self.assertEqual(plan_to_dict(fresh)["runs"], 2)

        campaign.run(progress=False, campaign_id="first")
        cached = build_plan(campaign)
        self.assertEqual(cached.runs, 0)
        self.assertEqual(cached.cached, 2)
        self.assertEqual(cached.experiments[0].reasons, {})
        self.assertEqual(cached.experiments[0].estimated_seconds, 0.0)

        forced = build_plan(campaign, force=True)
        self.assertEqual(forced.runs, 2)
        self.assertEqual(forced.experiments[0].reasons, {"forced": 2})
        self.assertIsNotNone(forced.experiments[0].estimated_seconds)
        estimate = forced.experiments[0].estimated_seconds
        assert estimate is not None
        self.assertGreaterEqual(estimate, 0.0)
        self.assertIn("forced (2)", render_plan(forced, verbose=True))

    def test_plan_cli_json_and_text(self) -> None:
        """The plan command renders human and machine-readable plans."""
        definition = _write_definition(self.root)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["plan", str(definition), "--json"])
        self.assertEqual(code, 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["title"], "cli-obs")
        self.assertEqual(data["total_jobs"], 2)
        self.assertEqual(data["runs"], 2)
        text_output = io.StringIO()
        with contextlib.redirect_stdout(text_output):
            self.assertEqual(main(["plan", str(definition)]), 0)
        self.assertIn("Campaign plan", text_output.getvalue())
        self.assertIn("no recorded result", text_output.getvalue())
        self.assertIn("Total:", text_output.getvalue())


class ObservationCliTest(unittest.TestCase):
    """Exercise summary JSON, report, logs, watch and retry from the CLI."""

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

    def test_summary_json_and_report_formats(self) -> None:
        """A run writes summary.json; report renders md/json/html and output file."""
        definition = _write_definition(self.root)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = main([
                "run",
                str(definition),
                "--root",
                str(self.campaigns),
                "--campaign-id",
                "summary",
                "--no-progress",
                "--summary-json",
            ])
        self.assertEqual(code, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["campaign"], "summary")
        self.assertEqual(summary["status"], "done")
        self.assertEqual(summary["experiments"][0]["status"], "done")
        self.assertEqual(summary["experiments"][0]["done"], 2)
        saved = json.loads((self.campaigns / "summary" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["campaign"], "summary")
        self.assertEqual(saved["definition"], str(definition.resolve()))

        report_json_output = io.StringIO()
        with contextlib.redirect_stdout(report_json_output):
            self.assertEqual(main(["report", "summary", "--root", str(self.campaigns), "--format", "json"]), 0)
        parsed = json.loads(report_json_output.getvalue())
        self.assertEqual(parsed["campaign"], "summary")
        self.assertEqual(parsed["totals"]["done"], 2)
        self.assertEqual(parsed["experiments"][0]["experiment"], "exp")

        for fmt, expected in (("md", "# Campaign summary"), ("html", "<!doctype html>")):
            out = self.root / f"report.{fmt}"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main([
                        "report",
                        "summary",
                        "--root",
                        str(self.campaigns),
                        "--format",
                        fmt,
                        "--output",
                        str(out),
                    ]),
                    0,
                )
            self.assertIn(expected, out.read_text(encoding="utf-8"))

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

    def test_report_failure_content(self) -> None:
        """A failed report includes the failed experiment and job failure details."""
        definition = _write_definition(
            self.root,
            "\n".join([
                "from pathlib import Path",
                "from krum.orchestration import Campaign, Experiment, Orchestrator, Phase",
                "def broken(seed: int) -> None:",
                "    raise RuntimeError('report boom')",
                "def build() -> Orchestrator:",
                "    orch = Orchestrator(Path(__file__).with_name('fail-store'), progress=False)",
                "    orch.run(broken, seed=1)",
                "    return orch",
                "def campaign() -> Campaign:",
                "    return Campaign('failing', [Phase('phase', [Experiment('bad', build)])])",
            ]),
        )
        self.assertEqual(self._run_definition(definition, "failing"), 1)
        report = build_report(self.campaigns / "failing")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["experiments"][0]["status"], "failed")
        self.assertIn("report boom", report["failures"][0]["error"])
        markdown = render_markdown(report)
        self.assertIn("## Failures", markdown)
        self.assertIn("report boom", markdown)
        self.assertIn("report boom", render_html(report))
        self.assertIn("report boom", report_json(report))

    def test_retry_reruns_failed_job_and_reuses_completed_jobs(self) -> None:
        """Retry reloads the stored definition, creates a new campaign and reuses done work."""
        project = self.root / "project"
        project.mkdir()
        marker = project / "fail-once"
        marker.touch()
        definition = project / "experiment.py"
        definition.write_text(
            "\n".join([
                "from pathlib import Path",
                "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
                "def job(seed: int, marker: str) -> None:",
                "    flag = Path(marker)",
                "    if flag.exists():",
                "        flag.unlink()",
                "        raise RuntimeError('transient failure')",
                "    Metric('loss', dtype=float).push(0, float(seed))",
                "def build() -> Orchestrator:",
                "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
                "    orch.run(job, seed=1, marker=str(Path(__file__).with_name('ok-marker')))",
                "    orch.run(job, seed=2, marker=str(Path(__file__).with_name('fail-once')))",
                "    return orch",
                "def campaign() -> Campaign:",
                "    return Campaign('retry-demo', [Phase('phase', [Experiment('exp', build)])])",
            ])
            + "\n",
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()):
            first = self._run_definition(definition, "first")
        self.assertEqual(first, 1)
        self.assertFalse(marker.exists())
        directories_before = {path.name for path in self.campaigns.iterdir() if path.is_dir()}
        self.assertEqual(directories_before, {"first"})

        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            second = main([
                "retry",
                "first",
                "--root",
                str(self.campaigns),
                "--no-progress",
                "--campaign-id",
                "retried",
                "--summary-json",
            ])
        self.assertEqual(second, 0)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["campaign"], "retried")
        self.assertEqual(summary["status"], "done")
        self.assertEqual(summary["experiments"][0]["done"], 1)
        self.assertEqual(summary["experiments"][0]["skipped"], 1)
        self.assertTrue((self.campaigns / "retried" / "summary.json").is_file())
        self.assertEqual(build_report(self.campaigns / "first")["status"], "failed")

    def test_retry_without_definition_is_rejected(self) -> None:
        """Old manifests without a definition path fail cleanly on retry."""
        directory = self.campaigns / "legacy"
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(
            json.dumps({"campaign": "legacy", "title": "Legacy", "backend": "local", "profile": "local"}),
            encoding="utf-8",
        )
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            code = main(["retry", "legacy", "--root", str(self.campaigns), "--no-progress"])
        self.assertEqual(code, 2)
        self.assertIn("no definition path", error.getvalue())

    def test_cli_help_includes_descriptions_and_examples(self) -> None:
        """Root and nested command help explain purpose, options and usage examples."""
        cases = [
            (["--help"], ("Run, observe and control", "krum watch", "KRUM_NO_TUI")),
            (["run", "--help"], ("Run a campaign declaration", "krum run campaign.py --force")),
            (["cache", "--help"], ("Inspect and prune", "krum cache clean")),
            (["cache", "clean", "--help"], ("At least one selector", "--stale --dry-run")),
            (["watch", "--help"], ("replay a completed one", "krum watch study-1 --logs --follow")),
            (["campaign", "list", "--help"], ("List campaigns discovered", "--json")),
            (["profiles", "show", "--help"], ("Show one profile's backend", "krum profiles show jean-zay")),
        ]
        for argv, snippets in cases:
            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as caught:
                main(argv)
            self.assertEqual(caught.exception.code, 0)
            text = output.getvalue()
            for snippet in snippets:
                self.assertIn(snippet, text)

    def test_cli_without_command_prints_command_list(self) -> None:
        """Bare krum and bare command groups print help with one line per command."""
        for argv, expected in (
            (
                [],
                (
                    "USAGE krum",
                    "OPTIONS",
                    "COMMANDS",
                    "Run a campaign declaration file locally",
                    "Use krum <command> --help for more information about a command.",
                ),
            ),
            (["cache"], ("USAGE krum cache", "COMMANDS", "List cached job folders", "Prune cached job folders")),
            (["campaign"], ("USAGE krum campaign", "COMMANDS", "List campaigns under a campaign root")),
            (["profiles"], ("USAGE krum profiles", "COMMANDS", "Show one profile")),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(argv), 0)
            text = output.getvalue()
            for snippet in expected:
                self.assertIn(snippet, text)
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            self.assertEqual(main(["not-a-command"]), 2)
        self.assertIn("Unknown command", error.getvalue())
        self.assertIn("✗ Error · krum", error.getvalue())
        missing = io.StringIO()
        with contextlib.redirect_stderr(missing):
            self.assertEqual(main(["cache", "clean"]), 2)
        self.assertIn("Missing required argument(s): campaign_id", missing.getvalue())
        self.assertIn("krum cache clean --help", missing.getvalue())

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
