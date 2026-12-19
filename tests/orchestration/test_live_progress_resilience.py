"""Tests for live metric progress, keep-going, heartbeats and Slurm retry/sacct."""

import contextlib
import io
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase, read_events
from krum.orchestration.backends import CampaignHandle
from krum.orchestration.campaign import CampaignEvent, JsonlEventSink
from krum.orchestration.cli import main
from krum.orchestration.config import Profile
from krum.orchestration.profiles import load_config
from krum.orchestration.progress import RichProgress
from krum.orchestration.slurm import SlurmBackend
from krum.orchestration.submit import submit_campaign
from krum.orchestration.worker import run_worker


class FakeTTY(io.StringIO):
    """An interactive string stream."""

    def isatty(self) -> bool:
        """Claim a TTY."""
        return True


class Recorder:
    """Minimal Progress implementation recording live metrics."""

    def __init__(self) -> None:
        """Initialize an empty metric recorder."""
        self.metrics: list[tuple[str, Any, Any]] = []
        self.completed = 0

    def describe(self, description: str = "") -> None:
        """No-op."""

    def advance(self, *, ran: bool, rerun: bool = False, duration: float = 0.0, description: str = "") -> None:
        """Count a completed job."""
        self.completed += 1

    def fail(self, failure: Any) -> None:
        """No-op."""

    def close(self) -> None:
        """No-op."""

    def metric(self, name: str, step: Any, value: Any) -> None:
        """Record a metric push."""
        self.metrics.append((name, step, value))


def metric_job(seed: int) -> None:
    """Push two metrics for progress reporting."""
    loss = Metric("loss", dtype=float)
    loss.push(0, float(seed))
    loss.push(1, float(seed) / 2.0)


def failing_job(seed: int) -> None:
    """Always fail."""
    raise RuntimeError("simulated job failure")


def _write_slurm_config(root: Path) -> Path:
    config = root / "krum.toml"
    config.write_text(
        "\n".join([
            "[profiles.slurm]",
            'backend = "slurm"',
            'partition = "cpu_p1"',
            'sbatch = "fake-sbatch"',
            'squeue = "fake-squeue"',
            'sacct = "fake-sacct"',
            'scancel = "fake-scancel"',
            'scontrol = "fake-scontrol"',
        ])
        + "\n",
        encoding="utf-8",
    )
    return config


def _write_definition(root: Path, *, fail_first: bool = False) -> Path:
    path = root / "experiment.py"
    lines = [
        "from pathlib import Path",
        "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
        "def job(seed: int) -> None:",
        "    Metric('loss', dtype=float).push(seed, float(seed))",
        "def broken(seed: int) -> None:",
        "    raise RuntimeError('bad experiment')",
        "def build(name: str):",
        "    def _build() -> Orchestrator:",
        "        orch = Orchestrator(Path(__file__).with_name('store') / name, progress=False)",
        "        orch.run(broken if name == 'bad' else job, seed=1)",
        "        return orch",
        "    return _build",
        "def campaign() -> Campaign:",
        "    return Campaign('live-progress', [Phase('phase', [",
        "        Experiment('bad' if True else 'x', build('bad')),",
        "        Experiment('good', build('good')),",
        "    ])])",
    ]
    if not fail_first:
        lines[-4:] = ["    return Campaign('live-progress', [Phase('phase', [Experiment('good', build('good'))])])"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class MetricProgressTest(unittest.TestCase):
    """Metric pushes reach progress callbacks inline and through subprocess IPC."""

    def setUp(self) -> None:
        """Create a temporary workspace."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-progress-resilience-"))

    def test_inline_metric_progress(self) -> None:
        """Inline jobs forward Metric.push values to Progress.metric."""
        recorder = Recorder()
        orchestrator = Orchestrator(self.root / "inline", progress=recorder)
        orchestrator.run(metric_job, seed=4)
        orchestrator.drain()
        self.assertEqual(recorder.metrics, [("loss", 0, 4), ("loss", 1, 2.0)])

    def test_subprocess_metric_progress(self) -> None:
        """Isolated jobs stream Metric.push values through the progress file."""
        recorder = Recorder()
        orchestrator = Orchestrator(self.root / "isolated", progress=recorder, isolate=True)
        orchestrator.run(metric_job, seed=3)
        orchestrator.drain()
        self.assertEqual(recorder.metrics, [("loss", 0, 3), ("loss", 1, 1.5)])

    def test_campaign_emits_job_progress_events(self) -> None:
        """StageProgress persists metric pushes as job_progress events."""
        campaigns = self.root / "campaigns"

        def build() -> Orchestrator:
            orchestrator = Orchestrator(self.root / "campaign-store", progress=False)
            orchestrator.run(metric_job, seed=2)
            return orchestrator

        campaign = Campaign("metrics", [Phase("p", [Experiment("e", build)])], root=campaigns)
        result = campaign.run(progress=False, campaign_id="metrics")
        progress_events = [event for event in read_events(result.directory / "events") if event.kind == "job_progress"]
        self.assertEqual(len(progress_events), 2)
        self.assertEqual(progress_events[0].data["name"], "loss")
        self.assertEqual(progress_events[0].data["step"], 0)
        self.assertEqual(progress_events[0].data["attempt"], 1)


class KeepGoingTest(unittest.TestCase):
    """Failure skip/keep-going semantics."""

    def setUp(self) -> None:
        """Create a temporary keep-going workspace."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-keep-going-"))

    def _campaign(self) -> Campaign:
        def fail_build() -> Orchestrator:
            orchestrator = Orchestrator(self.root / "bad-store", progress=False)
            orchestrator.run(failing_job, seed=1)
            return orchestrator

        def good_build() -> Orchestrator:
            orchestrator = Orchestrator(self.root / "good-store", progress=False)
            orchestrator.run(metric_job, seed=2)
            return orchestrator

        return Campaign(
            "keep",
            [Phase("phase", [Experiment("bad", fail_build), Experiment("good", good_build)])],
            root=self.root / "campaigns",
        )

    def test_keep_going_continues_after_failed_experiment(self) -> None:
        """--keep-going records the failure but runs later experiments."""
        result = self._campaign().run(progress=False, campaign_id="kg", keep_going=True)
        self.assertEqual(result.status, "failed")
        self.assertEqual([stage.status for stage in result.stages], ["failed", "done"])
        events = read_events(result.directory / "events")
        failed = [event for event in events if event.kind == "job_failed"]
        self.assertEqual(failed[0].data["attempt"], 1)
        finished = next(event for event in events if event.kind == "campaign_finished")
        self.assertEqual(finished.data["status"], "failed")
        self.assertEqual(finished.data["done"], 1)
        self.assertEqual(finished.data["failed"], 1)

    def test_interactive_s_skips_failed_experiment(self) -> None:
        """Pressing s while waiting on a failure asks the campaign to skip it."""
        with unittest.mock.patch.dict(
            os.environ, {"CI": "", "KRUM_NO_TUI": "", "KRUM_TUI": "", "TERM": "xterm-256color", "TTY_COMPATIBLE": "1"}
        ):
            progress = RichProgress(2, 2, stream=FakeTTY())
            progress._waiting_failure = True
            progress._failure_event.clear()
            progress._on_key("s")
            self.assertEqual(progress._failure_decision, "skip")
            self.assertTrue(progress._failure_event.is_set())
            progress._waiting_failure = False
            progress.close()


class SlurmResilienceTest(unittest.TestCase):
    """Test heartbeat files, sacct fallback status and Slurm retry submission."""

    def setUp(self) -> None:
        """Create a temporary Slurm workspace."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-slurm-resilience-"))
        self.config = _write_slurm_config(self.root)
        self.profile = load_config(self.config).profiles["slurm"]
        self.campaigns = self.root / "campaigns"

    def test_worker_heartbeat_file_and_finalizer(self) -> None:
        """A worker writes a heartbeat file while running an experiment."""
        definition = _write_definition(self.root)
        campaigns = self.root / "worker-campaigns"

        def build() -> Orchestrator:
            orchestrator = Orchestrator(self.root / "dummy-store", progress=False)
            orchestrator.run(metric_job, seed=1)
            return orchestrator

        campaign = Campaign("hb", [Phase("phase", [Experiment("good", build)])], root=campaigns)
        with unittest.mock.patch("krum.orchestration.slurm._run_command"):
            _, directory, _ = submit_campaign(
                campaign,
                definition if False else _write_worker_definition(self.root),
                profile_name="slurm",
                config=self.config,
                root=campaigns,
                campaign_id="hb",
                dry_run=True,
            )
        with unittest.mock.patch.dict(
            os.environ,
            {
                "SLURMD_NODENAME": "node7",
                "SLURM_JOB_ID": "4242",
                "SLURM_JOB_PARTITION": "gpu_p1",
                "CUDA_VISIBLE_DEVICES": "0,1",
            },
        ):
            self.assertEqual(run_worker(directory, _write_worker_definition(self.root), "phase", "good"), 0)
        heartbeat = directory / "heartbeats" / "phase--good.json"
        self.assertTrue(heartbeat.is_file())
        payload = json.loads(heartbeat.read_text(encoding="utf-8"))
        self.assertEqual(payload["phase"], "phase")
        self.assertEqual(payload["experiment"], "good")
        self.assertEqual(payload["host"], "node7")
        self.assertEqual(payload["slurm_job_id"], "4242")
        self.assertEqual(payload["partition"], "gpu_p1")
        self.assertEqual(payload["gpus"], "0,1")
        self.assertIn("updated", payload)
        self.assertTrue((directory / "events" / "phase--good.jsonl").is_file())
        started = next(event for event in read_events(directory / "events") if event.kind == "job_started")
        self.assertEqual(started.data["host"], "node7")
        self.assertEqual(started.data["slurm_job_id"], "4242")
        self.assertEqual(started.data["gpus"], "0,1")

    def test_sacct_fallback_and_heartbeat_age(self) -> None:
        """Status uses sacct for missing squeue ids and reports heartbeat age."""
        directory = self.campaigns / "sacct-test"
        (directory / "heartbeats").mkdir(parents=True)
        manifest = {
            "campaign": "sacct-test",
            "title": "sacct",
            "backend": "slurm",
            "profile": "slurm",
            "phases": [],
            "slurm_jobs": [
                {"phase": "p", "experiment": "a", "role": "experiment", "job_id": "100"},
                {"phase": "p", "experiment": "b", "role": "experiment", "job_id": "101"},
                {"phase": "p", "experiment": "c", "role": "experiment", "job_id": "102"},
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (directory / "heartbeats" / "p--a.json").write_text(
            json.dumps({"updated": __import__("time").time() - 5, "pid": 123}), encoding="utf-8"
        )
        calls: list[list[str]] = []

        def fake_run(arguments: Any) -> SimpleNamespace:
            args = list(arguments)
            calls.append(args)
            if args[0] == "fake-squeue":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if args[0] == "fake-sacct":
                return SimpleNamespace(returncode=0, stdout="101|TIMEOUT|0:0\n102|OUT_OF_MEMORY|0:0\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with unittest.mock.patch("krum.orchestration.slurm._run_command", side_effect=fake_run):
            snapshot = dict(SlurmBackend().status(CampaignHandle("sacct-test", directory, manifest, self.profile)))
        states = {job["job_id"]: job["state"] for job in snapshot["jobs"]}
        self.assertEqual(states, {"100": "UNKNOWN", "101": "TIMEOUT", "102": "OUT_OF_MEMORY"})
        self.assertIn("p--a", snapshot["heartbeats"])
        self.assertGreater(snapshot["heartbeats"]["p--a"]["age_seconds"], 4)
        self.assertTrue(any(call[0] == "fake-sacct" for call in calls))

    def test_status_alerts_stalled_workers_and_flags_retryable_jobs(self) -> None:
        """Status raises stalled heartbeat alerts and flags timeout/OOM terminal states."""
        directory = self.campaigns / "stalled"
        (directory / "heartbeats").mkdir(parents=True)
        manifest = {
            "campaign": "stalled",
            "title": "stalled",
            "backend": "slurm",
            "profile": "slurm",
            "phases": [],
            "slurm_jobs": [
                {"phase": "p", "experiment": "a", "role": "experiment", "job_id": "100"},
                {"phase": "p", "experiment": "b", "role": "experiment", "job_id": "101"},
                {"phase": "p", "experiment": "c", "role": "experiment", "job_id": "102"},
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        now = __import__("time").time()
        (directory / "heartbeats" / "p--a.json").write_text(
            json.dumps({"updated": now - 600, "pid": 10}), encoding="utf-8"
        )
        (directory / "heartbeats" / "p--b.json").write_text(
            json.dumps({"updated": now - 1, "pid": 11}), encoding="utf-8"
        )
        profile = Profile(
            name="slurm",
            backend="slurm",
            options={**self.profile.options, "heartbeat_timeout": 120},
        )

        def fake_run(arguments: Any) -> SimpleNamespace:
            args = list(arguments)
            if args[0] == "fake-squeue":
                return SimpleNamespace(returncode=0, stdout="100 RUNNING node1 gpu:1\n101 RUNNING node2 gpu:0\n")
            if args[0] == "fake-sacct":
                return SimpleNamespace(returncode=0, stdout="102|OUT_OF_MEMORY|0:0\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with unittest.mock.patch("krum.orchestration.slurm._run_command", side_effect=fake_run):
            snapshot = dict(SlurmBackend().status(CampaignHandle("stalled", directory, manifest, profile)))
        jobs = {job["job_id"]: job for job in snapshot["jobs"]}
        self.assertTrue(jobs["100"]["stalled"])
        self.assertGreater(jobs["100"]["heartbeat_age_seconds"], 120)
        self.assertFalse(jobs["101"]["stalled"])
        self.assertTrue(jobs["102"]["retryable"])
        self.assertEqual(snapshot["heartbeat_timeout"], 120.0)
        self.assertEqual(len(snapshot["alerts"]), 1)
        self.assertEqual(snapshot["alerts"][0]["kind"], "stalled_worker")
        self.assertEqual(snapshot["alerts"][0]["experiment"], "a")

    def test_cli_auto_retry_resubmits_slurm_timeout_or_oom(self) -> None:
        """Attached submit auto-retries unfinished work after a Slurm TIMEOUT/OOM."""
        definition = _write_definition(self.root)
        reports = [
            {
                "status": "stopped",
                "experiments": [{"phase": "phase", "experiment": "good", "status": "pending"}],
            },
            {
                "status": "done",
                "experiments": [{"phase": "phase", "experiment": "good", "status": "done"}],
            },
        ]
        watched: list[Path] = []

        def fake_watch(directory: Path, *, progress: Any = True) -> dict[str, Any]:
            watched.append(Path(directory))
            return reports[len(watched) - 1]

        counter = iter(str(100 + index) for index in range(20))

        def fake_run(arguments: Any) -> SimpleNamespace:
            args = list(arguments)
            if args[0] == "fake-sbatch":
                return SimpleNamespace(returncode=0, stdout=next(counter), stderr="")
            if args[0] == "fake-squeue":
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if args[0] == "fake-sacct":
                return SimpleNamespace(returncode=0, stdout="100|TIMEOUT|0:0\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        output = io.StringIO()
        with (
            unittest.mock.patch("krum.orchestration.slurm._run_command", side_effect=fake_run),
            unittest.mock.patch("krum.orchestration.cli.main.watch_campaign", side_effect=fake_watch),
            contextlib.redirect_stdout(output),
        ):
            code = main([
                "submit",
                str(definition),
                "--profile",
                "slurm",
                "--config",
                str(self.config),
                "--root",
                str(self.campaigns),
                "--campaign-id",
                "orig",
                "--auto-retry",
                "1",
            ])
        self.assertEqual(code, 0)
        self.assertIn("auto-retry 1/1: TIMEOUT", output.getvalue())
        self.assertEqual(len(watched), 2)
        self.assertNotEqual(watched[0], watched[1])
        self.assertTrue((watched[0] / "manifest.json").is_file())
        self.assertTrue((watched[1] / "manifest.json").is_file())
        retried = json.loads((watched[1] / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            [experiment["name"] for phase in retried["phases"] for experiment in phase["experiments"]],
            ["good"],
        )

    def test_slurm_retry_resubmits_only_failed_experiments(self) -> None:
        """Krum retry on a Slurm campaign submits only failed/unstarted experiments."""
        definition = _write_definition(self.root, fail_first=True)
        from krum.orchestration.loader import load_campaign

        campaign = load_campaign(definition)
        with unittest.mock.patch("krum.orchestration.slurm._run_command") as run:
            _, directory, _ = submit_campaign(
                campaign,
                definition,
                profile_name="slurm",
                config=self.config,
                root=self.campaigns,
                campaign_id="orig",
                dry_run=True,
            )
        self.assertFalse(run.called)
        sink = JsonlEventSink(directory / "events" / "p--x.jsonl")
        for phase_name, experiment, status in (("phase", "bad", "failed"), ("phase", "good", "done")):
            sink.emit(
                CampaignEvent(
                    kind="experiment_finished",
                    campaign="orig",
                    timestamp=__import__("time").time(),
                    phase=phase_name,
                    experiment=experiment,
                    data={"status": status, "done": 0, "skipped": 0, "failed": 1, "pending": 0},
                )
            )
        sink.close()
        calls: list[list[str]] = []

        def fake_run(arguments: Any) -> SimpleNamespace:
            args = list(arguments)
            calls.append(args)
            if args[0] == "fake-sbatch":
                return SimpleNamespace(returncode=0, stdout=f"2{len(calls)}", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        output = io.StringIO()
        with unittest.mock.patch("krum.orchestration.slurm._run_command", side_effect=fake_run):
            with contextlib.redirect_stdout(output):
                code = main([
                    "retry",
                    "orig",
                    "--root",
                    str(self.campaigns),
                    "--profile",
                    "slurm",
                    "--config",
                    str(self.config),
                    "--campaign-id",
                    "retried",
                    "--detach",
                ])
        self.assertEqual(code, 0)
        self.assertIn("retried", output.getvalue())
        manifest = json.loads((self.campaigns / "retried" / "manifest.json").read_text(encoding="utf-8"))
        experiments = [exp["name"] for phase in manifest["phases"] for exp in phase["experiments"]]
        self.assertEqual(experiments, ["bad"])
        self.assertEqual(len(calls), 2)  # one experiment job + finalizer
        self.assertTrue(any(call[0] == "fake-sbatch" for call in calls))


def _write_worker_definition(root: Path) -> Path:
    path = root / "worker_experiment.py"
    path.write_text(
        "\n".join([
            "from pathlib import Path",
            "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
            "def job(seed: int) -> None:",
            "    Metric('loss', dtype=float).push(seed, float(seed))",
            "def build() -> Orchestrator:",
            "    orch = Orchestrator(Path(__file__).with_name('worker-store'), progress=False)",
            "    orch.run(job, seed=1)",
            "    return orch",
            "def campaign() -> Campaign:",
            "    return Campaign('hb', [Phase('phase', [Experiment('good', build)])])",
        ])
        + "\n",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    unittest.main()
