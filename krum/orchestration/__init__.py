"""Run experiments over parameter ranges, persisting their metrics.

The user writes an experiment as a single run, sweeps it with ordinary Python
loops, and reads the results back per metric as a tidy
:class:`~krum.orchestration.metrics.MetricTable`, which holds plain Python
lists and converts to whichever dataframe library the reader prefers.

Each run is a *job*, identified by its parameters and by the code it executes
(see :mod:`krum.orchestration.hashing`), and owning a folder under the
orchestrator's root (see :mod:`krum.orchestration.storage`). A job is
re-executed only when it has no recorded result, when its last attempt failed,
when the environment it was recorded in no longer matches, or when one of the
functions it called has since changed; otherwise its stored output stands.
`Orchestrator.plan` reports what a sweep would do, and why, without running
any of it.

Execution is synchronous and fail-fast: the first failing job stops the sweep,
and the remaining jobs stay queued. One process per job, and re-running a job
whose dependencies changed, are the next two steps in
`notes/adr-2026-10-02-orchestrator-v2-a-design.md`.

Example::

    from krum.orchestration import Metric, Orchestrator
    from krum.primitives.aggregators.average import Average
    from krum.primitives.aggregators.krum import Krum
    from krum.primitives.attacks.alie import ALIEAttack
    from krum.primitives.attacks.sign_flip import SignFlipAttack

    def my_experiment(n, f, aggregator, attack, seed):
        simulation = ...  # e.g. a krum.simulations class
        loss = Metric("loss", dtype=float)
        for step in range(100):
            simulation.step()
            if step % 10 == 0:
                test_loss, _accuracy = simulation.evaluate()
                loss.push(step, test_loss)

    with Orchestrator("byzantine_study") as orch:
        for n, f in [(10, 2), (20, 3)]:
            for aggregator in [Average, Krum]:
                for attack in [ALIEAttack, SignFlipAttack]:
                    orch.run(my_experiment, n=n, f=f, aggregator=aggregator, attack=attack, seed=42)

    loss = orch.get("loss")  # columns: step, value, n, f, aggregator, attack, seed, job_key
    loss["value"]            # one column, as a list
    frame = loss.to_pandas() # or: polars.DataFrame(loss.to_dict())
    frame.groupby(["aggregator", "attack", "step"])["value"].mean()
"""

from __future__ import annotations

from .backends import (
    Backend,
    CampaignControl,
    CampaignHandle,
    ExperimentSubmission,
    LocalBackend,
    PhaseSubmission,
    SubmissionRequest,
    SubmitBackend,
    get_backend,
    register_backend,
)
from .campaign import (
    Campaign,
    CampaignEvent,
    CampaignResult,
    EventSink,
    Experiment,
    JsonlEventSink,
    Phase,
    StageResult,
    read_events,
)
from .campaign.plan import CampaignPlan, ExperimentPlan, build_plan, plan_to_dict, render_plan
from .campaign.report import build_report, render_html, render_markdown, report_json
from .campaign.watch import EventTailer, iter_campaign_logs, watch_campaign
from .config import Profile, ProfileConfig, load_config, resolve_profile
from .core.execution import Executed, InlineRunner, SubprocessRunner, execute_job
from .core.hashing import Hash, Hasher, HashError, Location, Modules, static_key
from .core.metrics import InMemoryTable, Metric, MetricTable, NoActiveJob
from .core.orchestrator import (
    JobDecision,
    JobOutcome,
    Orchestrator,
    PendingRun,
    RunFailed,
    RunSummary,
    owned_for,
)
from .core.storage import JobFolder, JobStore, bind_job, current_job
from .core.tracing import DependencyTracker, TracingUnavailable

__all__ = [
    "Backend",
    "Campaign",
    "CampaignControl",
    "CampaignEvent",
    "CampaignHandle",
    "CampaignPlan",
    "CampaignResult",
    "EventSink",
    "EventTailer",
    "Experiment",
    "ExperimentPlan",
    "ExperimentSubmission",
    "InMemoryTable",
    "DependencyTracker",
    "Executed",
    "Hash",
    "HashError",
    "Hasher",
    "InlineRunner",
    "JobDecision",
    "JobFolder",
    "JobOutcome",
    "JobStore",
    "JsonlEventSink",
    "LocalBackend",
    "Location",
    "Metric",
    "MetricTable",
    "Modules",
    "NoActiveJob",
    "Orchestrator",
    "PendingRun",
    "Phase",
    "PhaseSubmission",
    "Profile",
    "ProfileConfig",
    "RunFailed",
    "RunSummary",
    "StageResult",
    "SubmissionRequest",
    "SubmitBackend",
    "SubprocessRunner",
    "TracingUnavailable",
    "bind_job",
    "build_plan",
    "build_report",
    "current_job",
    "execute_job",
    "get_backend",
    "iter_campaign_logs",
    "load_config",
    "plan_to_dict",
    "read_events",
    "render_html",
    "render_markdown",
    "render_plan",
    "report_json",
    "register_backend",
    "resolve_profile",
    "static_key",
    "watch_campaign",
    "owned_for",
]
