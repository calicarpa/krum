"""Prepare and submit campaigns through a selected execution backend."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..backends import (
    CampaignControl,
    ExperimentSubmission,
    PhaseSubmission,
    SubmissionRequest,
    get_backend,
)
from ..config import Profile, resolve_profile
from .campaign import Campaign, CampaignEvent, JsonlEventSink, _json_safe, _new_campaign_id

__all__ = ["submit_campaign"]


def submit_campaign(
    campaign: Campaign,
    definition: Path | str,
    *,
    phases: list[str] | None = None,
    experiments: list[str] | None = None,
    root: Path | str | None = None,
    campaign_id: str | None = None,
    profile_name: str | None = None,
    config: Path | str | None = None,
    dry_run: bool = False,
    force: bool | None = None,
) -> tuple[str, Path, str]:
    """Prepare campaign metadata/events and hand the submission to its backend."""
    profile: Profile = resolve_profile(profile_name, config=config)
    backend = get_backend(profile.backend)
    submit = getattr(backend, "submit", None)
    if not callable(submit):
        raise ValueError(f"backend {profile.backend!r} does not support submit")
    selected = campaign._select(phases, experiments)
    prepared: list[tuple[str, list[tuple[Any, Any, list[Any]]]]] = []
    for phase_name, phase_experiments in selected:
        built = []
        for experiment in phase_experiments:
            orchestrator = experiment.build()
            built.append((experiment, orchestrator, orchestrator.plan(force)))
        prepared.append((phase_name, built))
    total_jobs = sum(len(plan) for _, stages in prepared for _, _, plan in stages)
    total_runs = sum(sum(1 for decision in plan if decision.runs) for _, stages in prepared for _, _, plan in stages)
    campaign_id = campaign_id or _new_campaign_id(campaign.title)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", campaign_id):
        raise ValueError(f"invalid campaign id: {campaign_id!r}")
    definition_path = Path(definition).resolve()
    campaign_root = Path(root) if root is not None else (profile.campaign_dir or campaign.root)
    directory = campaign_root / campaign_id
    events_dir = directory / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1,
        "campaign": campaign_id,
        "title": campaign.title,
        "backend": profile.backend,
        "profile": profile.name,
        "definition": str(definition_path),
        "created": datetime.now(timezone.utc).isoformat(),
        "phases": [
            {
                "name": phase_name,
                "experiments": [
                    {
                        "name": experiment.name,
                        "description": experiment.description,
                        "tags": list(experiment.tags),
                        "expected_seconds": experiment.expected_seconds,
                        "store": str(orchestrator.store.root),
                        "jobs": len(plan),
                        "runs": sum(1 for decision in plan if decision.runs),
                        "resources": _json_safe(dict(experiment.resources)),
                    }
                    for experiment, orchestrator, plan in stages
                ],
            }
            for phase_name, stages in prepared
        ],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    control = CampaignControl(directory)
    control.reset({
        "campaign": campaign_id,
        "title": campaign.title,
        "backend": profile.backend,
        "profile": profile.name,
        "status": "submitted",
        "paused": False,
        "pid": os.getpid(),
        "phase": None,
        "experiment": None,
        "current_job": None,
        "completed": 0,
        "total_jobs": total_jobs,
        "total_runs": total_runs,
        "runs_done": 0,
        "cached": 0,
        "failed": 0,
        "elapsed": 0.0,
        "started": time.time(),
    })
    sink = JsonlEventSink(events_dir / "campaign.jsonl")
    try:
        sink.emit(
            CampaignEvent(
                kind="campaign_started",
                campaign=campaign_id,
                timestamp=time.time(),
                data={
                    "title": campaign.title,
                    "total_jobs": total_jobs,
                    "total_runs": total_runs,
                    "phases": [name for name, _ in prepared],
                },
            )
        )
    finally:
        sink.close()
    request = SubmissionRequest(
        campaign_id=campaign_id,
        title=campaign.title,
        directory=directory,
        root=campaign_root,
        definition=definition_path,
        profile=profile,
        phases=tuple(
            PhaseSubmission(
                name=phase_name,
                experiments=tuple(
                    ExperimentSubmission(experiment.name, dict(experiment.resources)) for experiment, _, _ in stages
                ),
            )
            for phase_name, stages in prepared
        ),
        dry_run=dry_run,
    )
    message = str(submit(request))
    return campaign_id, directory, message
