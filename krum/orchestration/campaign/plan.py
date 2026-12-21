"""Dry-run planning and cache-aware cost estimates for a campaign."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .campaign import Campaign

__all__ = ["CampaignPlan", "ExperimentPlan", "build_plan", "render_plan", "plan_to_dict"]


@dataclass(slots=True)
class ExperimentPlan:
    """Planned work for one campaign experiment."""

    phase: str
    experiment: str
    total_jobs: int
    runs: int
    cached: int
    reasons: dict[str, int] = field(default_factory=dict)
    estimated_seconds: float | None = None
    decisions: list[Any] = field(default_factory=list)


@dataclass(slots=True)
class CampaignPlan:
    """A complete dry run of a campaign, grouped by phase."""

    title: str
    phases: list[tuple[str, list[ExperimentPlan]]]

    @property
    def experiments(self) -> list[ExperimentPlan]:
        """Flatten all planned experiments."""
        return [plan for _, plans in self.phases for plan in plans]

    @property
    def total_jobs(self) -> int:
        """Total planned jobs."""
        return sum(plan.total_jobs for plan in self.experiments)

    @property
    def runs(self) -> int:
        """Total jobs that will execute."""
        return sum(plan.runs for plan in self.experiments)

    @property
    def cached(self) -> int:
        """Total jobs reused from cache."""
        return sum(plan.cached for plan in self.experiments)

    @property
    def estimated_seconds(self) -> float | None:
        """Best-effort total duration, or None when no history exists yet."""
        estimates = [plan.estimated_seconds for plan in self.experiments]
        if any(value is None for value in estimates) and any(plan.runs > 0 for plan in self.experiments):
            return None
        return sum(value or 0.0 for value in estimates)


def _historical_average(orchestrator: Any) -> tuple[float | None, int]:
    """Average duration of completed historical jobs in this experiment's store."""
    durations: list[float] = []
    try:
        folders = list(orchestrator.store)
    except Exception:
        folders = []
    for folder in folders:
        try:
            if folder.status != "done":
                continue
            seconds = folder.manifest().get("timings", {}).get("seconds")
            if isinstance(seconds, (int, float)) and seconds >= 0:
                durations.append(float(seconds))
        except Exception:
            continue
    if not durations:
        return None, 0
    return sum(durations) / len(durations), len(durations)


def build_plan(
    campaign: Campaign,
    *,
    phases: Sequence[str] | None = None,
    experiments: Sequence[str] | None = None,
    force: bool | None = None,
) -> CampaignPlan:
    """Inspect what a campaign would execute without creating anything."""
    selected = campaign._select(phases, experiments)
    planned_phases: list[tuple[str, list[ExperimentPlan]]] = []
    for phase_name, phase_experiments in selected:
        plans: list[ExperimentPlan] = []
        for experiment in phase_experiments:
            orchestrator = experiment.build()
            decisions = orchestrator.plan(force)
            runs = sum(1 for decision in decisions if decision.runs)
            reasons: Counter[str] = Counter()
            for decision in decisions:
                if not decision.runs:
                    continue
                for reason in decision.reasons or ("unknown reason",):
                    reasons[reason] += 1
            average, samples = _historical_average(orchestrator)
            if runs == 0:
                estimate: float | None = 0.0
            elif average is not None:
                estimate = average * runs
            elif experiment.expected_seconds is not None:
                estimate = float(experiment.expected_seconds) * runs
            else:
                estimate = None
            plans.append(
                ExperimentPlan(
                    phase=phase_name,
                    experiment=experiment.name,
                    total_jobs=len(decisions),
                    runs=runs,
                    cached=len(decisions) - runs,
                    reasons=dict(reasons),
                    estimated_seconds=estimate,
                    decisions=list(decisions),
                )
            )
        planned_phases.append((phase_name, plans))
    return CampaignPlan(title=campaign.title, phases=planned_phases)


def _fmt_estimate(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, secs = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes):02d}:{secs:06.3f}"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"


def render_plan(plan: CampaignPlan, *, verbose: bool = False) -> str:
    """Render a dry-run plan for a terminal."""
    lines = [f"Campaign plan · {plan.title}"]
    for phase_name, experiments in plan.phases:
        lines.append(f"  phase {phase_name}")
        for item in experiments:
            estimate = _fmt_estimate(item.estimated_seconds)
            lines.append(
                f"    {item.experiment}: {item.total_jobs} jobs · {item.runs} to run · "
                f"{item.cached} cached · estimate {estimate}"
            )
            for reason, count in sorted(item.reasons.items()):
                lines.append(f"      - {reason} ({count})")
            if verbose:
                for decision in item.decisions:
                    lines.append(f"      · {decision}")
    estimate = _fmt_estimate(plan.estimated_seconds)
    lines.append(f"Total: {plan.total_jobs} jobs · {plan.runs} to run · {plan.cached} cached · estimate {estimate}")
    return "\n".join(lines)


def plan_to_dict(plan: CampaignPlan) -> dict[str, Any]:
    """Render a plan as a JSON-compatible dictionary."""
    return {
        "schema": 1,
        "title": plan.title,
        "total_jobs": plan.total_jobs,
        "runs": plan.runs,
        "cached": plan.cached,
        "estimated_seconds": plan.estimated_seconds,
        "phases": [
            {
                "name": phase_name,
                "experiments": [
                    {
                        "name": item.experiment,
                        "total_jobs": item.total_jobs,
                        "runs": item.runs,
                        "cached": item.cached,
                        "reasons": dict(item.reasons),
                        "estimated_seconds": item.estimated_seconds,
                    }
                    for item in experiments
                ],
            }
            for phase_name, experiments in plan.phases
        ],
    }
