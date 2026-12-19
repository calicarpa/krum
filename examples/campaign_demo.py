"""Single demo campaign for trying the krum CLI, TUI, retry and copy flows.

Runs in the first experiment take about 10 seconds each. The first job crashes
after 5 seconds; retry it with ``r`` (or ``s``/``q`` for skip and shell
``krum retry``) and the retry runs 10 seconds and succeeds. The second
experiment's two jobs are quick 2-second fillers to end the demo cleanly.
Logs and live metric updates are printed throughout.

Run from the repository root in an interactive terminal:

    env -u NO_COLOR TERM=xterm-256color uv run krum run examples/campaign_demo.py --force
    uv run krum plan examples/campaign_demo.py --verbose
    uv run krum campaign list
    uv run krum watch <campaign-id>
    uv run krum logs <campaign-id>

To re-arm the transient failure after a successful run:

    rm -rf results/demo/.demo-state
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase

ROOT = Path(os.environ.get("KRUM_EXAMPLE_ROOT", "results/demo"))
STATE = ROOT / ".demo-state"
FAILED_ONCE = STATE / "failed-once"
JOB_SECONDS = 10.0
FAILURE_DELAY = 5.0
E2_SECONDS = 2.0


def work(seed: int, seconds: float = JOB_SECONDS) -> None:
    """Run a slow fake training job that pushes metrics and log lines."""
    loss = Metric("loss", dtype=float)
    print(f"running seed={seed} for {seconds:.0f}s", flush=True)
    step_seconds = seconds / 4.0
    for step in range(4):
        time.sleep(step_seconds)
        value = 1.0 / (step + seed + 1)
        loss.push(step, value)
        print(f"seed={seed} step={step} loss={value:.4f}", flush=True)
    print(f"done seed={seed}", flush=True)


def flaky_job(seed: int, seconds: float = JOB_SECONDS) -> None:
    """Fail once on the first job, then succeed on retry."""
    if seed == 1 and not FAILED_ONCE.exists():
        STATE.mkdir(parents=True, exist_ok=True)
        FAILED_ONCE.touch()
        time.sleep(FAILURE_DELAY)
        raise RuntimeError("transient demo failure: press r to retry, or use krum retry")
    work(seed, seconds)


def build_e1() -> Orchestrator:
    """Independent orchestrator for the demo experiment with the transient failure."""
    orch = Orchestrator(ROOT / "stores" / "e1")
    for seed in (1, 2, 3):
        orch.run(flaky_job, seed=seed)
    return orch


def build_e2() -> Orchestrator:
    """Independent orchestrator for the normal demo experiment."""
    orch = Orchestrator(ROOT / "stores" / "e2")
    for seed in (1, 2):
        orch.run(work, seed=seed, seconds=E2_SECONDS)
    return orch


def finalize_e1(orch: Orchestrator) -> None:
    """Run once the first experiment completes."""
    print(f"finalized e1 — retry fixed the transient failure ({orch.store.root})", flush=True)


def campaign() -> Campaign:
    """Return the single demo campaign."""
    return Campaign(
        "demo-study",
        root=ROOT / "campaigns",
        phases=[
            Phase(
                "main",
                [
                    Experiment(
                        "e1",
                        build=build_e1,
                        finalize=finalize_e1,
                        description="three slow seeds; first job fails once for retry/copy testing",
                        tags=("demo", "failure"),
                        expected_seconds=JOB_SECONDS,
                    ),
                    Experiment(
                        "e2",
                        build=build_e2,
                        description="two quick seeds without failure",
                        tags=("demo",),
                        expected_seconds=E2_SECONDS,
                    ),
                ],
            )
        ],
    )
