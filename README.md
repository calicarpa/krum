# Krum

**Byzantine-resilient aggregation rules for distributed machine learning.**

Krum is a modular Python framework for implementing, comparing, and evaluating
Byzantine-resilient Gradient Aggregation Rules (GARs). It provides
aggregators, attack strategies, IID and non-IID data partitioners, experiment
orchestration, caching, and Slurm-style campaign execution with an interactive
terminal UI.

## Installation

Requires Python **3.12 to 3.14**.

With `uv` (recommended):

```bash
uv add krum
uv add "krum[experiments]"  # optional experiment and plotting dependencies
```

With `pip`:

```bash
pip install krum
pip install "krum[experiments]"
```

The base install includes PyTorch, torchvision, and Rich. The `experiments`
extra adds Matplotlib, NumPy, pandas, and Seaborn for experiments and
visualisations.

From source:

```bash
git clone https://github.com/calicarpa/krum.git
cd krum
uv sync --all-extras --all-groups
```

## Quickstart

Aggregate gradients with Krum and compare against the plain average:

```python
import torch

from krum.primitives.aggregators.average import Average
from krum.primitives.aggregators.krum import Krum
from krum.primitives.attacks.gaussian import GaussianAttack

# Simulate gradients from 10 workers (8 honest, 2 Byzantine)
honest = torch.randn(8, 100)
byzantine = GaussianAttack.generate(honest, f=2, std=10.0)
gradients = torch.cat([honest, byzantine], dim=0)

# Compare robust vs naive aggregation
robust = Krum.aggregate(gradients, n=10, f=2)
naive = Average.aggregate(gradients)

print(f"Krum result norm:    {robust.norm().item():.4f}")
print(f"Average result norm: {naive.norm().item():.4f}")
```

## Campaign Orchestration

Krum includes orchestration for running sweeps of independent experiments with
metrics, caching, event logs, a Rich TUI, and remote execution backends such as
Slurm.

Declare a campaign in `campaign.py`:

```python
from pathlib import Path

from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase


def job(seed: int) -> None:
    Metric("loss", dtype=float).push(0, 1.0 / seed)


def build() -> Orchestrator:
    orchestrator = Orchestrator(Path("results/store"), progress=False)
    orchestrator.run(job, seed=1)
    orchestrator.run(job, seed=2)
    return orchestrator


def campaign() -> Campaign:
    return Campaign(
        "demo-study",
        [Phase("main", [Experiment("e1", build)])],
        root=Path("results/campaigns"),
    )
```

Run and inspect campaigns from the CLI:

```bash
uv run krum plan campaign.py --verbose
uv run krum run campaign.py
uv run krum campaign list --root results/campaigns
uv run krum watch <campaign-id> --root results/campaigns
uv run krum logs <campaign-id> --root results/campaigns
uv run krum cache list <campaign-id> --root results/campaigns
uv run krum report <campaign-id> --root results/campaigns --format md
uv run krum submit campaign.py --profile jean-zay --dry-run
uv run krum completion zsh > ~/.zfunc/_krum
```

Resources can be overridden per experiment (for example CPU theory jobs and
GPU applied jobs in the same campaign):

```python
Experiment(
    "applied",
    build=build_applied,
    resources={"partition": "gpu_p1", "gres": "gpu:1", "time": "04:00:00"},
)
```

Runnable examples are in [`examples/`](examples/). The repository root also
ships a default `krum.toml` local profile pointing at `results/demo/campaigns`
for the demo campaign.

## Features

- **11 aggregation rules**: Average, Median, Trimmed Mean, Krum, MultiKrum,
  Bulyan, Brute, GeometricMedian, Medoid, Aksel, Nearest Neighbor Average
- **5 attack strategies**: SignFlip, ALIE, Gaussian, FullGradientNegation,
  SmallPerturbation
- **Data partitioning**: IID and non-IID per-worker splits via a single
  `DataPartitioner` interface (`IidPartitioner`, `DirichletPartitioner`,
  `PerLabelsPartitioner`, `MixingPartitioner`), returning a
  `Sequence[Dataset]` per worker from a stateless `partition()` classmethod
- **Model wrapper**: flat parameter/gradient views via `krum.primitives.Model`
- **Experiment orchestration**: tasks, metrics, caching, events, reports,
  retries, and historical timing estimates
- **Campaign CLI and TUI**: plan, run, campaign list, watch, logs, report,
  cache/profile/doctor tools, Rich tables and error panels, and interactive
  TUI controls
- **Execution backends**: local execution and generic Slurm submission with
  phase dependencies, heartbeats, `squeue`/`sacct` status, and per-experiment
  resources
- **Stateless primitives**: aggregators, attacks, and partitioners are
  classmethods, no instantiation required

## Documentation

Documentation, tutorials and API reference are available at
[calicarpa.github.io/krum](https://calicarpa.github.io/krum/).

Start with:

- [Campaign concepts](docs/tutorials/orchestration_concepts.rst)
- [First campaign](docs/tutorials/first_campaign.rst)
- [TUI guide](docs/tutorials/tui_guide.rst)
- [Profiles and backends](docs/tutorials/profiles_and_backends.rst)
- [Slurm and Jean Zay runbook](docs/tutorials/slurm_jean_zay.rst)
- [CLI reference](docs/reference/orchestration/cli.rst)

## Development

Lint, format, type-check, and test with `uv`:

```bash
uv run ruff format .
uv run ruff check .
uv run ty check
uv run pytest tests/ -q
```

Install pre-commit hooks:

```bash
pre-commit install
```

Build the documentation locally:

```bash
cd docs
make html   # build HTML documentation
make watch  # watch for changes and rebuild
make serve  # build and serve on port 8000
make clean  # remove generated files
```

Tests run automatically on every push and pull request via GitHub Actions on
Python 3.12 to 3.14.

## License

MIT License. See [LICENSE](LICENSE).
