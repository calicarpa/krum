"""Tests for the generic submission contract, Slurm backend and worker."""

import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from krum.orchestration.backends import CampaignHandle, get_backend
from krum.orchestration.cli import main
from krum.orchestration.profiles import load_config
from krum.orchestration.report import build_report
from krum.orchestration.slurm import SlurmBackend
from krum.orchestration.submit import submit_campaign
from krum.orchestration.worker import finalize_campaign, run_worker


def _write_project(root: Path, *, two_phases: bool = False) -> Path:
    path = root / "experiment.py"
    lines = [
        "from pathlib import Path",
        "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
        "def job(seed: int) -> None:",
        "    print(f'worker job {seed}', flush=True)",
        "    Metric('loss', dtype=float).push(0, float(seed))",
        "def build() -> Orchestrator:",
        "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
        "    orch.run(job, seed=1)",
        "    return orch",
        "def campaign() -> Campaign:",
    ]
    if two_phases:
        lines.extend([
            "    return Campaign('slurm-demo', [",
            "        Phase('theory', [Experiment('a', build), Experiment('b', build)]),",
            "        Phase('applied', [Experiment('c', build)]),",
            "    ])",
        ])
    else:
        lines.append("    return Campaign('slurm-demo', [Phase('phase', [Experiment('exp', build)])])")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_config(root: Path) -> Path:
    config = root / "krum.toml"
    config.write_text(
        "\n".join([
            "[profiles.test-slurm]",
            'backend = "slurm"',
            'partition = "cpu_p1"',
            'account = "test_project"',
            'time = "00:10:00"',
            'modules = ["python/3.14"]',
            'setup = ["echo setup"]',
            f'work_dir = "{root}"',
            'squeue = "fake-squeue"',
            'sbatch = "fake-sbatch"',
            'scancel = "fake-scancel"',
            'scontrol = "fake-scontrol"',
        ])
        + "\n",
        encoding="utf-8",
    )
    return config


class SlurmBackendTest(unittest.TestCase):
    """Exercise dry-run scripts, submission dependencies, control and status."""

    def setUp(self) -> None:
        """Create a temporary project, config and campaign root."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-slurm-test-"))
        self.config = _write_config(self.root)
        self.profile = load_config(self.config).profiles["test-slurm"]
        self.definition = _write_project(self.root, two_phases=True)
        self.campaigns = self.root / "campaigns"

    def test_dry_run_generates_dependency_scripts(self) -> None:
        """Dry-run writes one script per experiment and a finalizer, without sbatch."""
        from krum.orchestration.loader import load_campaign

        campaign = load_campaign(self.definition)
        with unittest.mock.patch("krum.orchestration.slurm._run_command") as run:
            campaign_id, directory, message = submit_campaign(
                campaign,
                self.definition,
                profile_name="test-slurm",
                config=self.config,
                root=self.campaigns,
                campaign_id="dry",
                dry_run=True,
            )
        self.assertEqual(campaign_id, "dry")
        self.assertIn("dry run", message)
        run.assert_not_called()
        scripts = sorted((directory / "slurm").glob("*.sh"))
        names = {script.name for script in scripts}
        self.assertEqual(names, {"theory--a.sh", "theory--b.sh", "applied--c.sh", "finalize.sh"})
        theory = (directory / "slurm" / "theory--a.sh").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --partition=cpu_p1", theory)
        self.assertIn("#SBATCH --account=test_project", theory)
        self.assertIn("module load python/3.14", theory)
        self.assertIn("echo setup", theory)
        self.assertIn("--phase theory --experiment a", theory)
        self.assertIn("krum.orchestration.worker", theory)
        applied = (directory / "slurm" / "applied--c.sh").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --dependency=afterok:", applied)
        finalizer = (directory / "slurm" / "finalize.sh").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --dependency=afterany:", finalizer)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["backend"], "slurm")
        self.assertEqual(manifest["profile"], "test-slurm")
        self.assertEqual(len(manifest["slurm_jobs"]), 4)
        self.assertTrue(all(job["job_id"] is None for job in manifest["slurm_jobs"]))

    def test_submit_records_sbatch_ids_and_controls(self) -> None:
        """Submit assigns job ids; pause/resume/cancel/status call scheduler commands."""
        from krum.orchestration.loader import load_campaign

        campaign = load_campaign(self.definition)
        calls: list[list[str]] = []
        counter = iter(["100", "101", "102", "103"])

        def fake_run(arguments: Any) -> SimpleNamespace:
            args = list(arguments)
            calls.append(args)
            if args[0] == "fake-sbatch":
                return SimpleNamespace(returncode=0, stdout=next(counter), stderr="")
            if args[0] == "fake-squeue":
                return SimpleNamespace(
                    returncode=0,
                    stdout="100 RUNNING node-1 gpu:1\n101 PENDING\n",
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with unittest.mock.patch("krum.orchestration.slurm._run_command", side_effect=fake_run):
            campaign_id, directory, message = submit_campaign(
                campaign,
                self.definition,
                profile_name="test-slurm",
                config=self.config,
                root=self.campaigns,
                campaign_id="sub",
            )
            self.assertEqual(campaign_id, "sub")
            self.assertIn("submitted 3 experiment job(s)", message)
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            jobs = manifest["slurm_jobs"]
            self.assertEqual([job["job_id"] for job in jobs], ["100", "101", "102", "103"])
            self.assertIn("afterok:100:101", (directory / "slurm" / "applied--c.sh").read_text(encoding="utf-8"))
            self.assertIn("afterany:100:101:102", (directory / "slurm" / "finalize.sh").read_text(encoding="utf-8"))

            backend = get_backend("slurm")
            self.assertIsInstance(backend, SlurmBackend)
            handle = CampaignHandle("sub", directory, manifest, self.profile)
            snapshot = dict(backend.status(handle))
            self.assertEqual(snapshot["status"], "submitted")
            self.assertEqual({job["job_id"]: job["state"] for job in snapshot["jobs"]}["100"], "RUNNING")
            first_job = next(job for job in snapshot["jobs"] if job["job_id"] == "100")
            self.assertEqual(first_job["node"], "node-1")
            self.assertEqual(first_job["gres"], "gpu:1")
            self.assertIsNone(next(job for job in snapshot["jobs"] if job["job_id"] == "101")["node"])
            self.assertIn("suspended 4", backend.pause(handle))
            self.assertIn("resumed 4", backend.resume(handle))
            self.assertEqual(dict(backend.status(handle))["status"], "running")
            snapshot = dict(backend.status(handle))
            states = {job["job_id"]: job["state"] for job in snapshot["jobs"]}
            self.assertEqual(states["100"], "RUNNING")
            self.assertEqual(states["101"], "PENDING")
            self.assertEqual(states["103"], "UNKNOWN")
            self.assertIn("cancelled 4", backend.cancel(handle))
        scancel = next(call for call in calls if call[0] == "fake-scancel")
        self.assertEqual(scancel[1:], ["100", "101", "102", "103"])
        self.assertIn(["fake-scontrol", "suspend", "100", "101", "102", "103"], calls)
        self.assertIn(["fake-scontrol", "resume", "100", "101", "102", "103"], calls)
        self.assertTrue(any(call[0] == "fake-squeue" for call in calls))

    def test_per_experiment_resources_override_profile_options(self) -> None:
        """Mixed CPU/GPU campaigns apply each experiment's resource request to its script."""
        definition = self.root / "mixed.py"
        definition.write_text(
            "\n".join([
                "from pathlib import Path",
                "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
                "def job(seed: int) -> None:",
                "    Metric('loss', dtype=float).push(0, float(seed))",
                "def build() -> Orchestrator:",
                "    orch = Orchestrator(Path(__file__).with_name('mixed-store'), progress=False)",
                "    orch.run(job, seed=1)",
                "    return orch",
                "def campaign() -> Campaign:",
                "    return Campaign('mixed', [Phase('main', [",
                "        Experiment('theory', build, resources={'partition': 'cpu_p1', 'cpus_per_task': 2}),",
                "        Experiment('applied', build, resources={",
                "            'partition': 'gpu_p1', 'gres': 'gpu:1', 'qos': 'qos_gpu',",
                "            'time': '02:00:00', 'sbatch_options': ['--exclusive'],",
                "        }),",
                "    ])])",
            ])
            + "\n",
            encoding="utf-8",
        )
        from krum.orchestration.loader import load_campaign

        campaign = load_campaign(definition)
        with unittest.mock.patch("krum.orchestration.slurm._run_command"):
            _, directory, _ = submit_campaign(
                campaign,
                definition,
                profile_name="test-slurm",
                config=self.config,
                root=self.campaigns,
                campaign_id="mixed",
                dry_run=True,
            )
        theory = (directory / "slurm" / "main--theory.sh").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --partition=cpu_p1", theory)
        self.assertIn("#SBATCH --cpus-per-task=2", theory)
        self.assertNotIn("--gres", theory)
        self.assertNotIn("--qos", theory)
        applied = (directory / "slurm" / "main--applied.sh").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --partition=gpu_p1", applied)
        self.assertIn("#SBATCH --gres=gpu:1", applied)
        self.assertIn("#SBATCH --qos=qos_gpu", applied)
        self.assertIn("#SBATCH --time=02:00:00", applied)
        self.assertIn("#SBATCH --exclusive", applied)
        self.assertIn("#SBATCH --account=test_project", applied)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        jobs = {job["experiment"]: job for job in manifest["slurm_jobs"] if job["role"] == "experiment"}
        self.assertEqual(jobs["theory"]["resources"], {"partition": "cpu_p1", "cpus_per_task": 2})
        self.assertEqual(jobs["applied"]["resources"]["gres"], "gpu:1")
        with unittest.mock.patch(
            "krum.orchestration.slurm._run_command",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
        ):
            snapshot = SlurmBackend().status(CampaignHandle("mixed", directory, manifest, self.profile))
        snapshot_jobs = {job["experiment"]: job for job in snapshot["jobs"] if job["role"] == "experiment"}
        self.assertEqual(snapshot_jobs["applied"]["gres"], "gpu:1")

    def test_worker_runs_experiment_and_finalizer_closes_campaign(self) -> None:
        """Worker writes experiment events; finalizer marks the campaign done."""
        definition = _write_project(self.root, two_phases=False)
        campaigns = self.root / "worker-campaigns"
        from krum.orchestration.loader import load_campaign

        campaign = load_campaign(definition)
        with unittest.mock.patch("krum.orchestration.slurm._run_command"):
            _, directory, _ = submit_campaign(
                campaign,
                definition,
                profile_name="test-slurm",
                config=self.config,
                root=campaigns,
                campaign_id="worker",
                dry_run=True,
            )
        self.assertEqual(run_worker(directory, definition, "phase", "exp"), 0)
        self.assertEqual(finalize_campaign(directory), 0)
        report = build_report(directory)
        self.assertEqual(report["status"], "done")
        self.assertEqual(report["experiments"][0]["status"], "done")
        self.assertEqual(report["totals"]["done"], 1)
        self.assertTrue((directory / "summary.json").is_file())
        events = [
            event.kind
            for event in __import__("krum.orchestration", fromlist=["read_events"]).read_events(directory / "events")
        ]
        self.assertIn("experiment_finished", events)
        self.assertIn("campaign_finished", events)
        self.assertIn(
            "worker job 1",
            "\n".join(
                str(event.data.get("line", ""))
                for event in __import__("krum.orchestration", fromlist=["read_events"]).read_events(
                    directory / "events"
                )
                if event.kind == "log"
            ),
        )

    def test_cli_submit_dry_run(self) -> None:
        """The submit command prepares backend scripts and reports the campaign."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            code = main([
                "submit",
                str(self.definition),
                "--profile",
                "test-slurm",
                "--config",
                str(self.config),
                "--root",
                str(self.campaigns),
                "--campaign-id",
                "cli-dry",
                "--phase",
                "theory",
                "--dry-run",
            ])
        self.assertEqual(code, 0)
        text = output.getvalue()
        self.assertIn("dry run", text)
        self.assertIn("campaign: cli-dry", text)
        directory = self.campaigns / "cli-dry"
        self.assertTrue((directory / "slurm" / "theory--a.sh").is_file())
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual([phase["name"] for phase in manifest["phases"]], ["theory"])
        self.assertEqual(len(manifest["phases"][0]["experiments"]), 2)


if __name__ == "__main__":
    unittest.main()
