"""Tests for automatic bounded retention of chatty log events."""

import tempfile
import unittest
from pathlib import Path

from krum.orchestration import read_events
from krum.orchestration.campaign.campaign import JsonlEventSink
from krum.orchestration.watch import EventTailer, iter_campaign_logs


def _event(kind: str, timestamp: float, **data):
    from krum.orchestration.campaign import CampaignEvent

    return CampaignEvent(kind=kind, campaign="retention", timestamp=timestamp, phase="p", experiment="e", data=data)


class LogRetentionTest(unittest.TestCase):
    """Rotate log event files while preserving control events and replay."""

    def setUp(self) -> None:
        """Create a temporary campaign events directory."""
        self.root = Path(tempfile.mkdtemp(prefix="krum-retention-"))
        self.events = self.root / "events"

    def test_rotation_bounds_log_files_without_touching_control_events(self) -> None:
        """Only log events rotate into numbered archives; report events stay complete."""
        sink = JsonlEventSink(self.events / "campaign.jsonl", log_max_bytes=300, log_backups=2)
        try:
            sink.emit(_event("campaign_started", 1.0, title="retention"))
            for index in range(12):
                sink.emit(_event("log", 2.0 + index, line=f"line {index:03d} " + "x" * 50))
            sink.emit(_event("campaign_finished", 20.0, status="done"))
        finally:
            sink.close()
        self.assertFalse((self.events / "campaign.logs.3.jsonl").exists())
        self.assertTrue((self.events / "campaign.logs.jsonl").is_file())
        self.assertTrue((self.events / "campaign.logs.1.jsonl").is_file())
        self.assertTrue((self.events / "campaign.logs.2.jsonl").is_file())
        control = [event for event in read_events(self.events) if event.kind != "log"]
        self.assertEqual([event.kind for event in control], ["campaign_started", "campaign_finished"])
        retained = [event.data["line"] for event in read_events(self.events) if event.kind == "log"]
        self.assertLess(len(retained), 12)
        self.assertIn("line 011 " + "x" * 50, retained)
        self.assertNotIn("line 000 " + "x" * 50, retained)
        streamed = list(iter_campaign_logs(self.root, prefix=False))
        self.assertIn("line 011 " + "x" * 50, streamed)
        self.assertEqual(len(streamed), len(retained))

    def test_event_tailer_follows_rotated_files_without_duplicates(self) -> None:
        """Renamed log archives keep their offsets; new active files start at zero."""
        sink = JsonlEventSink(self.events / "campaign.jsonl", log_max_bytes=120, log_backups=5)
        tailer = EventTailer(self.events)
        try:
            sink.emit(_event("campaign_started", 1.0))
            self.assertEqual([event.kind for event in tailer.poll()], ["campaign_started"])
            sink.emit(_event("log", 2.0, line="line 0 " + "x" * 40))
            self.assertEqual([event.data["line"] for event in tailer.poll()], ["line 0 " + "x" * 40])
            for index in range(1, 5):
                sink.emit(_event("log", 2.0 + index, line=f"line {index} " + "x" * 40))
            first = [event.data["line"] for event in tailer.poll()]
            self.assertEqual(len(first), 4)
            self.assertEqual(len(set(first)), 4)
            sink.emit(_event("log", 7.0, line="line 5 " + "x" * 40))
            self.assertEqual([event.data["line"] for event in tailer.poll()], ["line 5 " + "x" * 40])
        finally:
            sink.close()


if __name__ == "__main__":
    unittest.main()
