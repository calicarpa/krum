"""Minimal runnable campaign for trying the krum CLI and panel.

Run from the repository root:

    uv run krum run examples/campaign_minimal.py --force
    uv run krum plan examples/campaign_minimal.py --verbose
    uv run krum watch <campaign-id> --root results/campaigns

Use ``KRUM_EXAMPLE_ROOT`` to redirect stores/campaigns elsewhere.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase

ROOT = Path(os.environ.get("KRUM_EXAMPLE_ROOT", "results"))


def train(seed: int, steps: int = 4, delay: float = 0.08) -> None:
    """Tiny fake training loop pushing one loss metric per step."""
    loss = Metric("loss", dtype=float)
    print(f"running seed={seed}", flush=True)
    for step in range(steps):
        time.sleep(delay)
        loss.push(step, 1.0 / (step + seed + 1))
    print(f"done seed={seed}", flush=True)


def build_e1() -> Orchestrator:
    """Independent orchestrator for the first experiment."""
    orch = Orchestrator(ROOT / "stores" / "e1")
    for seed in (1, 2, 3):
        orch.run(train, seed=seed)
    return orch


def build_e2() -> Orchestrator:
    """Independent orchestrator for the second experiment."""
    orch = Orchestrator(ROOT / "stores" / "e2")
    for seed in (1, 2):
        orch.run(train, seed=seed)
    return orch


def campaign() -> Campaign:
    """Declare the minimal two-experiment campaign."""
    return Campaign(
        "minimal-study",
        root=ROOT / "campaigns",
        phases=[
            Phase(
                "theory",
                [
                    Experiment(
                        "e1",
                        build=build_e1,
                        description="three seeds, four steps",
                        tags=("demo",),
                        expected_seconds=1.5,
                    ),
                    Experiment("e2", build=build_e2),
                ],
            )
        ],
    )
