---
name: krum-experiments
description: Use when running sweeps or benchmarks with the `krum` library's `krum.orchestration` package — writing an experiment function, recording metrics with `Metric`, sweeping parameters (aggregators × attacks × f × seeds) with `Orchestrator`, reading results back as a `MetricTable` or pandas frame, and understanding why a job re-ran, was skipped, or failed. Also use when comparing Byzantine-robust aggregators across configurations or seeds.
---

# krum experiments

`krum.orchestration` turns one experiment function into a cached, reproducible
sweep. Written against krum 0.10. For the simulations an experiment usually
drives, see the `krum-simulations` skill.

## The model in four sentences

1. You write **one run** as a plain function whose parameters describe it.
2. Inside it, you create `Metric("name")` objects and `push(step, value)`.
   They find the running job by themselves.
3. `Orchestrator(root).run(fn, **params)` only **enqueues**. Jobs execute on
   `drain()`, on the first `get()`, or when a `with Orchestrator(...)` block
   exits.
4. Each job is keyed by its parameters **and the code it reaches**, and stored
   in `root/<key>/`. A job already recorded is **skipped**, so re-running a
   sweep only computes what changed.

## Canonical sweep

```python
import tempfile

import torch
from torch.utils.data import TensorDataset

from krum.orchestration import Metric, Orchestrator
from krum.primitives.aggregators.average import Average
from krum.primitives.aggregators.median import Median
from krum.primitives.attacks.sign_flip import SignFlipAttack
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.primitives.models.mlp import Krum2017MLPSpambase
from krum.simulations.centralised.krum_nips_2017 import KrumSimulation


def make_data(seed):
    # Stand-in for a real loader: build data *inside* the job, from parameters
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(600, 57, generator=generator)
    y = (x[:, 0] > 0).long()
    return TensorDataset(x[:500], y[:500]), TensorDataset(x[500:], y[500:])


def experiment(aggregator, attack, n, f, seed, rounds=30, attack_kwargs=None):
    train_set, test_set = make_data(seed)
    sim = KrumSimulation(
        model_cls=Krum2017MLPSpambase,
        train_datasets=IidPartitioner.partition(train_set, n=n, seed=seed),
        test_set=test_set,
        aggregator=aggregator, attack=attack, attack_kwargs=attack_kwargs,
        n=n, f=f, rounds=rounds, batch_size=32, lr=1.0,
        device=torch.device("cpu"), seed=seed,
    )
    sim.setup()
    accuracy = Metric("test_accuracy", dtype=float)
    for step in range(rounds):
        sim.step()
        if step % 5 == 4:
            accuracy.push(step, sim.evaluate()[1])


with tempfile.TemporaryDirectory() as root:              # use e.g. "results/robustness" for real
    with Orchestrator(root, progress=False) as orch:      # drains on leaving the block
        for aggregator in [Average, Median]:
            for seed in [0, 1]:
                orch.run(experiment, aggregator=aggregator, attack=SignFlipAttack,
                         n=7, f=2, seed=seed, attack_kwargs={"scale": 4.0})

    table = orch.get("test_accuracy")
    # columns: step, value, aggregator, attack, n, f, seed, rounds, attack_kwargs, job_key
    final = [row for row in table if row["step"] == 29]
    by_rule = {rule: [r["value"] for r in final if r["aggregator"] == rule] for rule in ("Average", "Median")}
    # by_rule: Average stays near chance (~0.5) under the attack, Median learns (~0.9)
```

Then analyse with whichever dataframe library you prefer:

```py
df = orch.get("test_accuracy").to_pandas()          # needs pandas (the `experiments` extra)
final = df[df["step"] == df["step"].max()]
final.groupby(["aggregator", "attack"], dropna=False)["value"].agg(["mean", "std"])
```

## Rules for the experiment function

- **Parameters name the run; they are not its materials.** Pass `"mnist"`,
  `n=10`, `seed=0`, `aggregator=Krum`, not a dataset, a tensor or a model.
  Every parameter is hashed into the key, and a dataset passed in is hashed by
  content on every enqueue. Load and partition data inside the function.
- **Pass the seed as a parameter** and seed everything from it. Jobs run in
  the same process by default, so global RNG state carries over from one job to
  the next unless you reseed (or use `isolate=True`).
- **Create metrics inside the function.** `Metric(...)` outside a running job
  raises `NoActiveJob`. The return value of the function is ignored.
- **Don't name a parameter `step`, `value` or `job_key`.** These are the
  table's own columns, and `run()` raises `ValueError`.
- **Classes, numbers, strings, `None`, and small dicts or lists are good
  parameters.** They read back as follows: a class becomes its short name
  (`"Krum"`), `None` stays `None`, a dict becomes a JSON string
  (`'{"scale": 2.0}'`), and defaults you didn't pass still get a column.

## Pitfalls

- **`None` parameters vanish from pandas `groupby`** (e.g. `attack=None` for
  the no-attack baseline) unless you pass `dropna=False`. A string label such
  as `attack_name="none"` avoids the problem.
- **`get()` reads only the jobs this `Orchestrator` enqueued**, in this
  process. To reload results later, rebuild the same sweep (the jobs are
  skipped, so this costs nothing) and call `get()`. To read every job ever
  stored under `root`, use `collect(orch.store, "metric")` from
  `krum.orchestration.metrics`, but that mixes code versions.
- **One failure stops the sweep** (`RunFailed`; `err.summary` lists what ran).
  Completed jobs stay recorded. Fix the problem and run the sweep again: the
  failed job is retried and the finished ones are skipped. The traceback is in
  the error message and in the job's folder.
- **Changing code gives new keys**, so editing the experiment, a helper module
  next to it, or krum itself re-runs the affected jobs into new folders, and the
  old folders stay on disk. Comment-only and whitespace edits don't re-run.
  Run `orch.plan()` before a long sweep to see what will run and why.
- **Results from a dirty git tree** trigger a warning: the recorded commit
  won't reproduce them. Commit before a sweep whose results you'll publish.

## Going further

`references/orchestration.md` covers:
- what makes a job re-run, and `plan()`, `force`, `trace`;
- `isolate=True` (one process per job) and its requirements;
- the on-disk layout, progress display and failure handling;
- recipes for analysing a `MetricTable` (final values, mean ± std over seeds, curves).

Tutorial: https://calicarpa.github.io/krum/tutorials/structured_experiments.html
