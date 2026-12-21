"""Integration tests driving the full-screen TUI through a pseudo-terminal."""

import fcntl
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-?]*[ -/]*[@-~]")


def _plain(text: str) -> str:
    """Strip terminal control sequences for readable assertions."""
    return _ANSI_RE.sub("", text).replace("\r", "")


class _PTYSession:
    """Run a subprocess attached to a real pseudo-terminal."""

    def __init__(self, argv: list[str], *, cwd: Path, env: dict[str, str]) -> None:
        self.master, slave = os.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 120, 0, 0))
        self.process = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        self.output = bytearray()

    def _read_chunk(self, timeout: float) -> bytes:
        ready, _, _ = select.select([self.master], [], [], timeout)
        if not ready:
            return b""
        try:
            chunk = os.read(self.master, 8192)
        except OSError:
            return b""
        if chunk:
            self.output.extend(chunk)
        return chunk

    def read_until(self, marker: str, timeout: float = 10.0) -> str:
        """Wait for newly rendered output containing marker."""
        deadline = time.time() + timeout
        recent = bytearray()
        needle = marker.lower()
        while time.time() < deadline:
            if needle in _plain(recent.decode("utf-8", errors="replace")).lower():
                return _plain(recent.decode("utf-8", errors="replace"))
            chunk = self._read_chunk(0.05)
            if chunk:
                recent.extend(chunk)
            elif self.process.poll() is not None:
                break
        return _plain(recent.decode("utf-8", errors="replace"))

    def send(self, text: str) -> None:
        """Type text into the pseudo-terminal."""
        os.write(self.master, text.encode("utf-8"))

    def wait(self, timeout: float = 15.0) -> int:
        """Wait for process exit while draining terminal output."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                while self._read_chunk(0.02):
                    pass
                return self.process.returncode
            self._read_chunk(0.05)
        self.process.kill()
        return self.process.wait()

    def close(self) -> None:
        """Terminate a leftover process and close the pseudo-terminal."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        try:
            os.close(self.master)
        except OSError:
            pass


def _write_campaign(root: Path, release: Path) -> Path:
    """Write a campaign whose job waits for a release file."""
    definition = root / "campaign.py"
    definition.write_text(
        "\n".join([
            "import time",
            "from pathlib import Path",
            "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
            f"RELEASE = Path({str(release)!r})",
            "def job(seed: int) -> None:",
            "    Metric('loss', dtype=float).push(0, float(seed))",
            "    while not RELEASE.exists():",
            "        time.sleep(0.02)",
            "def build() -> Orchestrator:",
            "    orch = Orchestrator(Path(__file__).with_name('store'), progress=False)",
            "    orch.run(job, seed=7)",
            "    return orch",
            "def campaign() -> Campaign:",
            "    return Campaign('pty-demo', [Phase('phase', [Experiment('exp', build)])])",
        ])
        + "\n",
        encoding="utf-8",
    )
    return definition


def _write_retry_campaign(root: Path, marker: Path) -> Path:
    """Write a campaign whose first attempt fails and whose retry succeeds."""
    definition = root / "retry_campaign.py"
    definition.write_text(
        "\n".join([
            "from pathlib import Path",
            "from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase",
            f"MARKER = Path({str(marker)!r})",
            "def job(seed: int) -> None:",
            "    if not MARKER.exists():",
            "        MARKER.write_text('failed once', encoding='utf-8')",
            "        raise RuntimeError('transient failure')",
            "    Metric('loss', dtype=float).push(0, float(seed))",
            "def build() -> Orchestrator:",
            "    orch = Orchestrator(Path(__file__).with_name('retry-store'), progress=False)",
            "    orch.run(job, seed=1)",
            "    return orch",
            "def campaign() -> Campaign:",
            "    return Campaign('pty-retry', [Phase('phase', [Experiment('exp', build)])])",
        ])
        + "\n",
        encoding="utf-8",
    )
    return definition


@unittest.skipUnless(hasattr(os, "openpty"), "requires a POSIX pseudo-terminal")
class FullscreenTuiPtyTest(unittest.TestCase):
    """Exercise the real full-screen TUI in a child process attached to a PTY."""

    def _environment(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in ("CI", "KRUM_NO_TUI", "KRUM_TUI", "KRUM_PROFILE", "NO_COLOR"):
            env.pop(key, None)
        env["TERM"] = "xterm-256color"
        env["COLUMNS"] = "120"
        env["LINES"] = "30"
        return env

    def _argv(self, definition: Path, root: Path, campaign_id: str) -> list[str]:
        return [
            sys.executable,
            "-c",
            "import sys; from krum.orchestration.cli import main; raise SystemExit(main(sys.argv[1:]))",
            "run",
            str(definition),
            "--root",
            str(root / "campaigns"),
            "--campaign-id",
            campaign_id,
        ]

    def test_launch_navigation_search_and_completion_in_pty(self) -> None:
        """The TUI starts, handles help/jobs/timeline/log search keys and exits cleanly."""
        root = Path(tempfile.mkdtemp(prefix="krum-tui-pty-"))
        release = root / "release"
        definition = _write_campaign(root, release)
        session = _PTYSession(self._argv(definition, root, "pty"), cwd=root, env=self._environment())
        try:
            self.assertIn("pty-demo", session.read_until("pty-demo").lower())
            session.send("?")
            self.assertIn("Shortcuts", session.read_until("Shortcuts"))
            session.send("?")
            self.assertIn("pty-demo", session.read_until("pty-demo").lower())
            session.send("p")
            self.assertIn("j/k/↑/↓ select", session.read_until("j/k/↑/↓ select"))
            session.send("\r")
            self.assertIn("Phases", session.read_until("Phases"))
            session.send("t")
            self.assertIn("pty-demo", session.read_until("pty-demo").lower())
            session.send("l")
            self.assertIn("No job logs captured yet.", session.read_until("No job logs captured yet."))
            session.send("/seed\r")
            self.assertIn("filter 'seed'", session.read_until("filter 'seed'"))
            release.touch()
            self.assertEqual(session.wait(), 0)
            output = _plain(session.output.decode("utf-8", errors="replace"))
            self.assertIn("Campaign pty-demo complete", output)
        finally:
            release.touch()
            session.close()

    def test_failure_prompt_retries_selected_job_in_pty(self) -> None:
        """Pressing r at the interactive failure prompt retries the job and completes."""
        root = Path(tempfile.mkdtemp(prefix="krum-tui-retry-pty-"))
        marker = root / "failed-once"
        definition = _write_retry_campaign(root, marker)
        session = _PTYSession(self._argv(definition, root, "pty-retry"), cwd=root, env=self._environment())
        try:
            output = session.read_until("press r to retry")
            self.assertIn("press r to retry", output)
            session.send("r")
            self.assertEqual(session.wait(), 0)
            self.assertTrue(marker.is_file())
            rendered = _plain(session.output.decode("utf-8", errors="replace"))
            self.assertIn("Campaign pty-retry complete", rendered)
            self.assertIn("1 run", rendered)
        finally:
            session.close()


if __name__ == "__main__":
    unittest.main()
