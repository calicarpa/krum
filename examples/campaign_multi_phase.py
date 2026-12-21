"""Two-phase campaign showing ordering, metadata and finalizers."""

from __future__ import annotations

import os
import time
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase

ROOT = Path(os.environ.get("KRUM_EXAMPLE_ROOT", "results"))


def job(seed: int, steps: int = 3, delay: float = 0.05) -> None:
    """Record a small metric curve."""
    loss = Metric("loss", dtype=float)
    for step in range(steps):
        time.sleep(delay)
        loss.push(step, 1.0 / (step + seed + 1))


def make_builder(name: str, seeds: tuple[int, ...]):
    """Return a builder creating one independent orchestrator."""

    def build() -> Orchestrator:
        orch = Orchestrator(ROOT / "stores" / name)
        for seed in seeds:
            orch.run(job, seed=seed)
        return orch

    return build


def finalize(name: str, orch: Orchestrator) -> None:
    """Runs only after the whole experiment succeeds."""
    print(f"finalized {name} with {len(orch.get('loss'))} metric rows", flush=True)


def campaign() -> Campaign:
    """Theory phase runs before applied phase; experiments stay independent."""
    return Campaign(
        "multi-phase-study",
        root=ROOT / "campaigns",
        phases=[
            Phase(
                "theory",
                [
                    Experiment("e1 exactness", build=make_builder("e1", (1, 2)),
                               finalize=lambda orch: finalize("e1", orch),
                               description="exactness baseline", tags=("theory",)),
                    Experiment("e2 scaling", build=make_builder("e2", (1,)),
                               finalize=lambda orch: finalize("e2", orch),
                               description="scaling sweep", tags=("theory",)),
                ],
            ),
            Phase(
                "applied",
                [
                    Experiment("e7 fedfusion", build=make_builder("e7", (1,)),
                               finalize=lambda orch: finalize("e7", orch),
                               description="applied demo", tags=("applied",),
                               resources={"partition": "cpu_p1", "time": "00:10:00"}),
                ],
            ),
        ],
    )
