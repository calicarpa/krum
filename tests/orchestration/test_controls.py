"""Tests for profiles, campaign control backends and pause/cancel commands."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from krum.orchestration import (
    Campaign,
    CampaignControl,
    CampaignHandle,
    Experiment,
    Orchestrator,
    Phase,
    Profile,
    load_config,
    register_backend,
    resolve_profile,
)
from krum.orchestration.cli import main


def slow_job(seed: int, delay: float, log_path: str) -> None:
    """Record job start/end and sleep long enough to send control commands."""
    path = Path(log_path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"start {seed}\n")
        handle.flush()
    time.sleep(delay)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"end {seed}\n")
        handle.flush()


def _wait_for(predicate: Any, *, timeout: float = 5.0) -> None:
    """Poll until a test condition becomes true."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


def _make_slow_campaign(root: Path, logs: Path, *, count: int = 4, delay: float = 0.2) -> Campaign:
    """Create a campaign whose experiment runs ``count`` slow jobs."""
    store = root / "store"

    def build() -> Orchestrator:
        orchestrator = Orchestrator(store, progress=False)
        for seed in range(count):
            orchestrator.run(slow_job, seed=seed, delay=delay, log_path=str(logs))
        return orchestrator

    return Campaign("slow", [Phase("phase", [Experiment("exp", build)])], root=root)


class ProfileTest(unittest.TestCase):
    """Load named profiles from config files and resolve precedence."""

    def setUp(self) -> None:
        """Create a temporary config directory."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-profile-test-"))

    def test_toml_profiles_default_and_env_expansion(self) -> None:
        """TOML profiles expose backend, options and expanded campaign_dir."""
        config = self.root / "profile.toml"
        config.write_text(
            "\n".join([
                'default_profile = "work"',
                "",
                "[profiles.work]",
                'backend = "local"',
                'campaign_dir = "$KRUM_TEST_WORK/campaigns"',
                'partition = "cpu_p1"',
                "",
                "[profiles.cluster]",
                'backend = "slurm"',
                'campaign_dir = "/shared/campaigns"',
            ])
            + "\n",
            encoding="utf-8",
        )
        work = self.root / "work"
        old = os.environ.get("KRUM_TEST_WORK")
        os.environ["KRUM_TEST_WORK"] = str(work)
        try:
            loaded = load_config(config)
            self.assertEqual(loaded.default_profile, "work")
            self.assertEqual(set(loaded.profiles), {"work", "cluster"})
            self.assertEqual(loaded.profiles["work"].backend, "local")
            self.assertEqual(loaded.profiles["work"].campaign_dir, work / "campaigns")
            self.assertEqual(loaded.profiles["cluster"].backend, "slurm")
            default = resolve_profile(config=config)
            self.assertEqual(default.name, "work")
            self.assertEqual(resolve_profile("cluster", config=config).backend, "slurm")
            self.assertEqual(resolve_profile("local", config=config).backend, "local")
            with self.assertRaisesRegex(ValueError, "unknown profile"):
                resolve_profile("missing", config=config)
        finally:
            if old is None:
                os.environ.pop("KRUM_TEST_WORK", None)
            else:
                os.environ["KRUM_TEST_WORK"] = old

    def test_json_profiles_are_supported(self) -> None:
        """JSON profile files use the same profiles mapping."""
        config = self.root / "profile.json"
        config.write_text(
            json.dumps({"default_profile": "j", "profiles": {"j": {"backend": "local", "campaign_dir": "/tmp/j"}}}),
            encoding="utf-8",
        )
        loaded = load_config(config)
        self.assertEqual(loaded.profiles["j"].backend, "local")
        self.assertEqual(loaded.profiles["j"].campaign_dir, Path("/tmp/j"))

    def test_yaml_profiles_optional_or_explicit_error(self) -> None:
        """YAML works with PyYAML, otherwise the error explains what is missing."""
        config = self.root / "profile.yaml"
        config.write_text("profiles:\n  y:\n    backend: local\n", encoding="utf-8")
        if importlib.util.find_spec("yaml") is None:
            with self.assertRaisesRegex(ValueError, "PyYAML"):
                load_config(config)
        else:
            self.assertEqual(load_config(config).profiles["y"].backend, "local")

    def test_project_and_user_files_merge_with_user_winning(self) -> None:
        """User config overrides fields of a same-named project profile."""
        project = self.root / "project"
        home = self.root / "home"
        project.mkdir()
        (home / ".config" / "krum").mkdir(parents=True)
        (project / "krum.toml").write_text(
            '[profiles.work]\nbackend = "local"\npartition = "cpu_p1"\naccount = "project_account"\n',
            encoding="utf-8",
        )
        (home / ".config" / "krum" / "profiles.toml").write_text(
            '[profiles.work]\naccount = "personal_account"\n',
            encoding="utf-8",
        )
        old_home = os.environ.get("HOME")
        old_xdg = os.environ.get("XDG_CONFIG_HOME")
        os.environ["HOME"] = str(home)
        os.environ.pop("XDG_CONFIG_HOME", None)
        try:
            loaded = load_config(cwd=project)
            work = loaded.profiles["work"]
            self.assertEqual(work.backend, "local")
            self.assertEqual(work.option("partition"), "cpu_p1")
            self.assertEqual(work.option("account"), "personal_account")
        finally:
            if old_home is not None:
                os.environ["HOME"] = old_home
            if old_xdg is not None:
                os.environ["XDG_CONFIG_HOME"] = old_xdg


class LocalControlTest(unittest.TestCase):
    """Exercise pause, resume, cancel and status on a live local campaign."""

    def setUp(self) -> None:
        """Create isolated roots for a live campaign."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-control-test-"))
        self.logs = self.root / "jobs.log"
        self.campaigns = self.root / "campaigns"

    def _start(self, campaign: Campaign, campaign_id: str) -> tuple[threading.Thread, dict[str, Any]]:
        holder: dict[str, Any] = {}

        def run() -> None:
            holder["result"] = campaign.run(
                progress=False,
                campaign_id=campaign_id,
                backend="local",
                profile="local",
            )

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, holder

    def test_pause_resume_and_status(self) -> None:
        """Pause blocks before the next job; resume lets the drain finish."""
        campaign = _make_slow_campaign(self.campaigns, self.logs, count=4, delay=0.2)
        thread, holder = self._start(campaign, "pausable")
        _wait_for(lambda: self.logs.exists() and "start 0" in self.logs.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["pause", "pausable", "--root", str(self.campaigns)])
        self.assertEqual(code, 0)
        self.assertIn("pause requested", output.getvalue())
        control = CampaignControl(self.campaigns / "pausable")
        _wait_for(lambda: control.read_state().get("status") == "paused")
        time.sleep(0.35)
        lines = self.logs.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(sum(1 for line in lines if line.startswith("start ")), 1)

        status_output = io.StringIO()
        with contextlib.redirect_stdout(status_output):
            code = main(["status", "pausable", "--root", str(self.campaigns), "--json"])
        self.assertEqual(code, 0)
        snapshot = json.loads(status_output.getvalue())
        self.assertEqual(snapshot["status"], "paused")
        self.assertTrue(snapshot["pause_requested"])
        self.assertEqual(snapshot["total_jobs"], 4)

        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["resume", "pausable", "--root", str(self.campaigns)])
        self.assertEqual(code, 0)
        self.assertIn("resume requested", output.getvalue())
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        result = holder["result"]
        self.assertEqual(result.status, "done")
        self.assertEqual(result.stages[0].summary.count("done"), 4)
        self.assertEqual(len(self.logs.read_text(encoding="utf-8").splitlines()), 8)
        self.assertEqual(control.read_state().get("status"), "done")

    def test_cancel_stops_after_current_job(self) -> None:
        """Cancel keeps completed results and prevents queued jobs from starting."""
        campaign = _make_slow_campaign(self.campaigns, self.logs, count=5, delay=0.15)
        thread, holder = self._start(campaign, "cancellable")
        _wait_for(lambda: self.logs.exists() and "start 0" in self.logs.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["cancel", "cancellable", "--root", str(self.campaigns)])
        self.assertEqual(code, 0)
        self.assertIn("cancel requested", output.getvalue())
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        result = holder["result"]
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.stages[0].status, "cancelled")
        self.assertLess(result.stages[0].summary.pending, 5)
        self.assertEqual(result.stages[0].summary.count("done"), 1)
        starts = [line for line in self.logs.read_text(encoding="utf-8").splitlines() if line.startswith("start ")]
        self.assertLess(len(starts), 5)
        snapshot = CampaignControl(self.campaigns / "cancellable").read_state()
        self.assertEqual(snapshot["status"], "cancelled")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["cancel", "cancellable", "--root", str(self.campaigns)])
        self.assertEqual(code, 0)
        self.assertIn("already cancelled", output.getvalue())

    def test_cancel_while_paused_releases_the_wait(self) -> None:
        """Cancelling a paused campaign wakes the controller and stops it."""
        campaign = _make_slow_campaign(self.campaigns, self.logs, count=3, delay=0.15)
        thread, holder = self._start(campaign, "paused-cancel")
        _wait_for(lambda: self.logs.exists() and "start 0" in self.logs.read_text(encoding="utf-8"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["pause", "paused-cancel", "--root", str(self.campaigns)]), 0)
        control = CampaignControl(self.campaigns / "paused-cancel")
        _wait_for(lambda: control.read_state().get("status") == "paused")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["cancel", "paused-cancel", "--root", str(self.campaigns)]), 0)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(holder["result"].status, "cancelled")
        self.assertGreaterEqual(holder["result"].stages[0].summary.pending, 1)

    def test_unknown_campaign_returns_usage_error(self) -> None:
        """A missing campaign id is reported cleanly."""
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            code = main(["status", "missing", "--root", str(self.campaigns)])
        self.assertEqual(code, 2)
        self.assertIn("not found", output.getvalue())


class ProfileCliTest(unittest.TestCase):
    """Check profile-driven CLI runs and custom backend registration."""

    def setUp(self) -> None:
        """Create a temporary project directory."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-profile-cli-test-"))

    def test_run_uses_profile_campaign_dir_and_records_profile(self) -> None:
        """A profile's backend and campaign_dir drive krum run."""
        definition = self.root / "experiment.py"
        definition.write_text(
            "\n".join([
                "from pathlib import Path",
                "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
                "def job(seed: int) -> None:",
                "    Metric('loss', dtype=float).push(seed, float(seed))",
                "def build() -> Orchestrator:",
                "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
                "    orch.run(job, seed=1)",
                "    return orch",
                "def campaign() -> Campaign:",
                "    return Campaign('cli-profile', [Phase('one', [Experiment('e', build)])])",
            ])
            + "\n",
            encoding="utf-8",
        )
        campaign_dir = self.root / "profile-campaigns"
        config = self.root / "krum.toml"
        config.write_text(f'[profiles.work]\nbackend = "local"\ncampaign_dir = "{campaign_dir}"\n', encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([
                "run",
                str(definition),
                "--config",
                str(config),
                "--profile",
                "work",
                "--no-progress",
                "--campaign-id",
                "run1",
            ])
        self.assertEqual(code, 0)
        directory = campaign_dir / "run1"
        self.assertTrue((directory / "manifest.json").is_file())
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["backend"], "local")
        self.assertEqual(manifest["profile"], "work")

    def test_non_local_backend_cannot_run_inline(self) -> None:
        """Choosing a Slurm profile for krum run gives a clear error for now."""
        definition = self.root / "experiment.py"
        definition.write_text(
            "from krum.orchestration import Campaign, Experiment, Orchestrator, Phase\n"
            "def build():\n    return Orchestrator('unused', progress=False)\n"
            "def campaign():\n    return Campaign('x', [Phase('p', [Experiment('e', build)])])\n",
            encoding="utf-8",
        )
        config = self.root / "krum.toml"
        config.write_text('[profiles.cluster]\nbackend = "slurm"\n', encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stderr(output):
            code = main(["run", str(definition), "--config", str(config), "--profile", "cluster", "--no-progress"])
        self.assertEqual(code, 2)
        self.assertIn("only the local backend", output.getvalue())

    def test_custom_backend_from_profile_dispatch(self) -> None:
        """A profile selecting a registered custom backend receives control commands."""

        class FakeBackend:
            name = "fake-test-backend"

            def __init__(self) -> None:
                self.calls: list[tuple[str, str, bool]] = []

            def pause(self, handle: CampaignHandle) -> str:
                self.calls.append(("pause", handle.campaign_id, False))
                return "fake paused"

            def resume(self, handle: CampaignHandle) -> str:
                self.calls.append(("resume", handle.campaign_id, False))
                return "fake resumed"

            def cancel(self, handle: CampaignHandle, *, force: bool = False) -> str:
                self.calls.append(("cancel", handle.campaign_id, force))
                return "fake cancelled"

            def status(self, handle: CampaignHandle) -> dict[str, Any]:
                self.calls.append(("status", handle.campaign_id, False))
                return {"campaign": handle.campaign_id, "backend": self.name, "status": "paused"}

        backend = FakeBackend()
        register_backend(backend)
        config = self.root / "profiles.toml"
        config.write_text('[profiles.fake]\nbackend = "fake-test-backend"\n', encoding="utf-8")
        campaigns = self.root / "campaigns"
        campaign_dir = campaigns / "custom1"
        campaign_dir.mkdir(parents=True)
        (campaign_dir / "manifest.json").write_text(
            json.dumps({"campaign": "custom1", "title": "Custom", "backend": "fake-test-backend", "profile": "fake"}),
            encoding="utf-8",
        )
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = main(["pause", "custom1", "--config", str(config), "--profile", "fake", "--root", str(campaigns)])
        self.assertEqual(code, 0)
        self.assertIn("fake paused", output.getvalue())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main(["resume", "custom1", "--config", str(config), "--profile", "fake", "--root", str(campaigns)]),
                0,
            )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                main([
                    "cancel",
                    "custom1",
                    "--config",
                    str(config),
                    "--profile",
                    "fake",
                    "--root",
                    str(campaigns),
                    "--force",
                ]),
                0,
            )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                main([
                    "status",
                    "custom1",
                    "--config",
                    str(config),
                    "--profile",
                    "fake",
                    "--root",
                    str(campaigns),
                    "--json",
                ]),
                0,
            )
        self.assertEqual(json.loads(output.getvalue())["status"], "paused")
        self.assertEqual(
            backend.calls,
            [
                ("pause", "custom1", False),
                ("resume", "custom1", False),
                ("cancel", "custom1", True),
                ("status", "custom1", False),
            ],
        )
        self.assertIsInstance(backend.status(CampaignHandle("custom1", campaign_dir, {}, Profile("fake"))), dict)


if __name__ == "__main__":
    unittest.main()
