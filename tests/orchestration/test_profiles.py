"""Tests for loading and resolving named profiles."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from krum.orchestration import load_config, resolve_profile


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


if __name__ == "__main__":
    unittest.main()
