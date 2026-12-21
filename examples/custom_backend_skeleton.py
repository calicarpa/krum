"""Minimal custom backend skeleton for krum.

Register it in a package with::

    [project.entry-points."krum.backends"]
    example = "custom_backend_skeleton:ExampleBackend"

Then select a profile with ``backend = "example"``. Control methods receive a
``CampaignHandle`` with the campaign directory/manifest/profile; submission
receives a ``SubmissionRequest``. A real backend would call its scheduler and
write job metadata to the manifest; this skeleton only records messages.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from krum.orchestration.backends import CampaignHandle, SubmissionRequest
from krum.orchestration.report import build_report


class ExampleBackend:
    """In-memory skeleton illustrating the backend contract."""

    name = "example"

    def pause(self, handle: CampaignHandle) -> str:
        """Request a pause through the custom scheduler."""
        return f"example backend: pause requested for {handle.campaign_id}"

    def resume(self, handle: CampaignHandle) -> str:
        """Request a resume through the custom scheduler."""
        return f"example backend: resume requested for {handle.campaign_id}"

    def cancel(self, handle: CampaignHandle, *, force: bool = False) -> str:
        """Request cancellation through the custom scheduler."""
        mode = "force " if force else ""
        return f"example backend: {mode}cancel requested for {handle.campaign_id}"

    def status(self, handle: CampaignHandle) -> Mapping[str, Any]:
        """Return campaign state plus a custom backend marker."""
        report = build_report(handle.directory)
        return {
            "campaign": handle.campaign_id,
            "backend": self.name,
            "status": report.get("status"),
            "totals": report.get("totals"),
            "custom": True,
        }

    def submit(self, request: SubmissionRequest) -> str:
        """Pretend to submit the request to a custom scheduler."""
        experiments = sum(len(phase.experiments) for phase in request.phases)
        if request.dry_run:
            return f"example backend dry-run: would submit {experiments} experiment(s)"
        return f"example backend accepted {experiments} experiment(s) for {request.campaign_id}"
