"""Tests for shell completion candidates and generated completion scripts."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from krum.orchestration.cli import main


class CompletionTest(unittest.TestCase):
    """Exercise dynamic completion candidates and shell script generation."""

    def setUp(self) -> None:
        """Create a temporary campaign root and config."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-completion-"))
        self.campaigns = self.root / "campaigns"
        campaign = self.campaigns / "demo-study-20261220-010101-abcd"
        campaign.mkdir(parents=True)
        (campaign / "manifest.json").write_text(
            json.dumps({
                "campaign": campaign.name,
                "title": "demo-study",
                "phases": [
                    {
                        "name": "theory",
                        "experiments": [{"name": "e1 exactness"}, {"name": "e2 scaling"}],
                    },
                    {"name": "applied", "experiments": [{"name": "e7"}]},
                ],
            }),
            encoding="utf-8",
        )
        self.config = self.root / "krum.toml"
        self.config.write_text(
            '[profiles.work]\nbackend = "local"\n\n[profiles.remote]\nbackend = "slurm"\n',
            encoding="utf-8",
        )

    def _complete(self, *words: str) -> list[str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["__complete", "--", *words]), 0)
        return [line for line in output.getvalue().splitlines() if line]

    def test_commands_groups_and_options(self) -> None:
        """Root commands, group subcommands and options complete by prefix."""
        self.assertIn("completion", self._complete(""))
        self.assertEqual(self._complete("profiles", ""), ["list", "show"])
        options = self._complete("retry", "demo-study", "--")
        self.assertIn("--root", options)
        self.assertIn("--profile", options)

    def test_dynamic_campaigns(self) -> None:
        """Campaign ids and titles complete from manifests."""
        campaign = self._complete("status", "--root", str(self.campaigns), "")
        self.assertIn("demo-study", campaign)
        self.assertIn("demo-study-20261220-010101-abcd", campaign)

    def test_profile_and_definition_completion(self) -> None:
        """Profiles complete from configuration; definitions complete as Python files."""
        profiles = self._complete("profiles", "show", "--config", str(self.config), "")
        self.assertEqual(profiles, ["local", "remote", "work"])
        self.assertEqual(
            self._complete("profiles", "show", "--config", str(self.config), "w"),
            ["work"],
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["__complete", "--", "run", "krum.toml"]), 0)
        self.assertEqual(output.getvalue(), "")

    def test_completion_scripts(self) -> None:
        """Generated scripts call the hidden completion endpoint for each shell."""
        for shell, markers in (
            ("zsh", ("#compdef krum", "compdef _krum_complete krum", "__complete")),
            ("bash", ("complete -o default -F _krum_complete krum", "__complete")),
            ("fish", ("complete -c krum", "__krum_complete")),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["completion", shell]), 0)
            text = output.getvalue()
            for marker in markers:
                self.assertIn(marker, text)


if __name__ == "__main__":
    unittest.main()
