"""Demonstrate a transient failure, failure copy formats and retry in campaigns.

Run in an interactive terminal:

    env -u NO_COLOR TERM=xterm-256color uv run krum run examples/campaign_failing_demo.py --force

The first execution fails on the ``seed=2`` job. While the panel waits on the
failure, press ``c`` repeatedly to copy Markdown, an agent prompt, then JSON;
press ``r`` to retry in place, or ``q`` to stop and retry from the shell:

    krum retry <campaign-id> --root /tmp/krum-campaign-failing-events

To make the demo fail again, remove its state directory:

    rm -rf /tmp/krum-campaign-failing-state
"""

from __future__ import annotations

import time
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase

STORE = Path("/tmp/krum-campaign-failing-store")
EVENTS = Path("/tmp/krum-campaign-failing-events")
STATE = Path("/tmp/krum-campaign-failing-state")
TRIGGER = STATE / "trigger"
FAILED_ONCE = STATE / "failed-once"


def work(seed: int, seconds: float) -> None:
    """Pretend to train, pushing a metric each step."""
    print(f"running seed={seed}", flush=True)
    for step in range(4):
        time.sleep(seconds)
        Metric("loss", dtype=float).push(step, 1.0 / (step + seed + 1))
    print(f"done seed={seed}", flush=True)


def flaky_job(seed: int, seconds: float) -> None:
    """Fail once on seed 2 when the trigger file exists, then train normally."""
    if seed == 2 and TRIGGER.exists():
        TRIGGER.unlink()
        FAILED_ONCE.touch()
        raise RuntimeError("transient demo failure: retry with r or krum retry")
    work(seed, seconds)


def build() -> Orchestrator:
    """Build the independent demo orchestrator and arm the one-shot failure."""
    STATE.mkdir(parents=True, exist_ok=True)
    if not FAILED_ONCE.exists():
        TRIGGER.touch()
    orch = Orchestrator(STORE, progress=False)
    orch.run(work, seed=1, seconds=1.0)
    orch.run(flaky_job, seed=2, seconds=1.0)
    orch.run(work, seed=3, seconds=1.0)
    return orch


def finalize(orch: Orchestrator) -> None:
    """Print once the experiment completed successfully."""
    print(f"finalized {orch.store.root} — retry fixed the transient failure", flush=True)


def campaign() -> Campaign:
    """Return the failing demo campaign."""
    return Campaign(
        "failing-campaign",
        root=EVENTS,
        phases=[
            Phase(
                "theory",
                [
                    Experiment(
                        "flaky experiment",
                        build=build,
                        finalize=finalize,
                        description="one transient failure on seed=2 for copy/retry testing",
                        tags=("demo", "failure"),
                        expected_seconds=4.0,
                    )
                ],
            )
        ],
    )
