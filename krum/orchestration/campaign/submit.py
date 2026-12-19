"""Prepare and submit campaigns through a selected execution backend."""

from __future__ import annotations

import json
from pathlib import Path

from ..backends import (
    CampaignControl,
    ExperimentSubmission,
    PhaseSubmission,
    SubmissionRequest,
    get_backend,
)
from ..config import Profile, resolve_profile
from .campaign import (
    Campaign,
    JsonlEventSink,
    _emit_event,
    _initial_state,
    _manifest_document,
    _prepare_campaign,
    _resolve_campaign_id,
)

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
    prepared = _prepare_campaign(campaign, phases, experiments, force)
    total_jobs = sum(len(plan) for _, stages in prepared for _, _, plan in stages)
    total_runs = sum(sum(1 for decision in plan if decision.runs) for _, stages in prepared for _, _, plan in stages)
    campaign_id = _resolve_campaign_id(campaign_id, campaign.title)
    definition_path = Path(definition).resolve()
    campaign_root = Path(root) if root is not None else (profile.campaign_dir or campaign.root)
    directory = campaign_root / campaign_id
    events_dir = directory / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    (directory / "logs").mkdir(parents=True, exist_ok=True)
    manifest = _manifest_document(campaign, campaign_id, profile.backend, profile.name, str(definition_path), prepared)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    control = CampaignControl(directory)
    control.reset(
        _initial_state(
            campaign,
            campaign_id,
            profile.backend,
            profile.name,
            status="submitted",
            total_jobs=total_jobs,
            total_runs=total_runs,
        )
    )
    sink = JsonlEventSink(events_dir / "campaign.jsonl")
    try:
        _emit_event(
            sink,
            campaign_id,
            "campaign_started",
            title=campaign.title,
            total_jobs=total_jobs,
            total_runs=total_runs,
            phases=[name for name, _ in prepared],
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
