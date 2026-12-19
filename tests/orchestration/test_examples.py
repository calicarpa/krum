"""Smoke-test the documented orchestration examples."""

import contextlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

from krum.orchestration.backends import CampaignHandle, SubmissionRequest
from krum.orchestration.campaign.loader import load_campaign
from krum.orchestration.campaign.plan import build_plan
from krum.orchestration.profiles import load_config, resolve_profile

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExampleTest(unittest.TestCase):
    """Ensure example campaigns parse, plan and custom backend compiles."""

    def setUp(self) -> None:
        """Use a temporary working directory for relative example roots."""
        self.tmp = Path(tempfile.mkdtemp(prefix="krum-examples-"))

    def test_campaign_demo_plans(self) -> None:
        """The single demo declares five slow jobs across two independent experiments."""
        with contextlib.chdir(self.tmp):
            campaign = load_campaign(EXAMPLES / "campaign_demo.py")
            plan = build_plan(campaign)
        self.assertEqual(plan.total_jobs, 5)
        self.assertEqual(plan.runs, 5)
        self.assertEqual([item.experiment for item in plan.experiments], ["e1", "e2"])
        self.assertEqual(plan.experiments[0].estimated_seconds, 90.0)
        self.assertEqual(plan.experiments[1].estimated_seconds, 60.0)

    def test_campaign_multi_phase_has_two_phases(self) -> None:
        """Multi-phase example groups theory and applied experiments."""
        with contextlib.chdir(self.tmp):
            campaign = load_campaign(EXAMPLES / "campaign_multi_phase.py")
            plan = build_plan(campaign)
        self.assertEqual([phase for phase, _ in plan.phases], ["theory", "applied"])
        self.assertEqual(plan.total_jobs, 4)
        self.assertEqual([item.experiment for item in plan.experiments], ["e1 exactness", "e2 scaling", "e7 fedfusion"])

    def test_slurm_profile_example(self) -> None:
        """Example Slurm profile loads local and remote presets."""
        loaded = load_config(EXAMPLES / "campaign_slurm.toml")
        self.assertIn("jean-zay", loaded.profiles)
        profile = loaded.profiles["jean-zay"]
        self.assertEqual(profile.backend, "slurm")
        self.assertEqual(profile.option("partition"), "cpu_p1")
        self.assertIsNone(profile.option("gres"))
        self.assertEqual(loaded.profiles["jean-zay-gpu"].option("gres"), "gpu:1")
        self.assertEqual(resolve_profile("local", config=EXAMPLES / "campaign_slurm.toml").backend, "local")

    def test_custom_backend_skeleton(self) -> None:
        """Custom backend example implements control and submit protocols."""
        module = _load_module("custom_backend_skeleton", EXAMPLES / "custom_backend_skeleton.py")
        backend = module.ExampleBackend()
        self.assertEqual(backend.name, "example")
        directory = self.tmp / "campaign"
        directory.mkdir()
        profile = resolve_profile("local")
        handle = CampaignHandle("demo", directory, {"campaign": "demo", "title": "Demo"}, profile)
        self.assertIn("pause", backend.pause(handle))
        self.assertIn("resume", backend.resume(handle))
        self.assertIn("cancel", backend.cancel(handle, force=True))
        state = backend.status(handle)
        self.assertTrue(state["custom"])
        request = SubmissionRequest(
            campaign_id="demo",
            title="Demo",
            directory=directory,
            root=self.tmp,
            definition=self.tmp / "campaign.py",
            profile=profile,
            phases=(),
            dry_run=True,
        )
        self.assertIn("dry-run", backend.submit(request))


if __name__ == "__main__":
    unittest.main()
