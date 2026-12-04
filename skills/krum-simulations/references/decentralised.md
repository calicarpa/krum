# Decentralised (peer-to-peer) simulations

Module `krum.simulations.decentralised`. Each honest worker keeps its own
model: `sim.parameters` is an `(n − f, d)` tensor, one row per honest worker.

API reference: https://calicarpa.github.io/krum/reference/simulations/decentralised/index.html
Tutorial: https://calicarpa.github.io/krum/tutorials/decentralised_simulation_walkthrough.html

## What one `step()` does

1. **Batches**: each honest worker takes the next mini-batch from its loader
   (a new epoch starts automatically when it runs out).
2. **Gradients**: computed at each worker's own parameters, loaded one at a
   time into the shared `Model`.
3. **Local update** (`local_update`): for MoNNA, momentum SGD
   `m ← β·m + (1 − β)·(g + weight_decay·θ)`, then `θ½ = θ − lr·m`.
4. **Byzantine models**: `attack.generate(θ½_honest, f=f, **attack_kwargs)`.
   The attack forges **models**, not gradients, from the post-update honest
   models.
5. **Mixing**: for each honest worker, `gather_received_models` builds its
   received set (its own model first), then
   `aggregator.aggregate(received, pivot=own_model, **aggregator_kwargs)`.
6. **Commit**: the mixed models become `sim.parameters`; `step_index` advances.

`step()` returns a snapshot dict and `run(rounds)` a list of them. The
snapshot keys are `step`, `parameters`, `honest_gradients`, `local_parameters`,
`byzantine_parameters` `(f, d)`, `mixed_parameters`, `losses` `(n − f,)`, plus
`momentum` for MoNNA. Every tensor is a detached clone, so keeping 1000
snapshots of a large model keeps 1000 × (several `(n − f, d)` tensors) in
memory. Keep only what you need, e.g. `snap["losses"].mean().item()`.

## `MonnaSimulation`

Farhadkhani et al., ICML 2023. Keyword-only arguments:

| Argument | Meaning |
|---|---|
| `model` | a `Model` instance; its current parameters initialise every worker. Its device is the simulation's device |
| `train_datasets` | `n` datasets |
| `train_batch_size`, `test_batch_size` | loader batch sizes (evaluation is batched, unlike the centralised simulation) |
| `test_set`, `loss_fn` | `loss_fn` is required, e.g. `nn.CrossEntropyLoss()` |
| `n`, `f` | requires `n − f > f`; **`attack` is required when `f > 0`** |
| `learning_rate`, `beta=0.99`, `weight_decay=0.0` | momentum SGD |
| `aggregator`, `aggregator_kwargs` | default: `NearestNeighborAverage` with `num_closest = n − 2f` |
| `byzantine_reach` | `"all"` (default, worst case: every worker receives all `f` Byzantine models) or `"sampled"` (`n − f − 1` responders drawn from all other nodes, so 0 to `f` Byzantine) |
| `seed` | seeds responder sampling and loader shuffling; `None` = unseeded |

Every worker's received set has `n − f` models.

### Swapping the mixing aggregator

Only `pivot` is injected. Rules that take no `n`/`f` (`Median`, `Average`,
`TrimmedMean` with `f`, `Aksel` with `f`) work directly or with `{"f": f}`.
Rules that need `n` must be told the **received-set size**:

```py
MonnaSimulation(..., n=n, f=f, aggregator=Krum, aggregator_kwargs={"n": n - f, "f": f})
```

Check the rule's requirement against `n − f`, not `n`: Krum needs
`n − f ≥ 2f + 3`.

### Sharing a `Model` across simulations

The simulation copies the model's parameters at construction and later loads
each worker's parameters into that same `Model` to compute gradients. So
after a run, `model.parameters` holds whichever worker was loaded last, not a
meaningful "final model": read results from `sim.parameters` (per worker).
A simulation constructed from a `Model` that another simulation has already
run starts from those leftover weights. To compare configurations from the
same initialisation, build every simulation before running any, or give each
its own `Model(copy.deepcopy(module))`.

## A custom decentralised protocol

Subclass `DecentralisedSimulation` and implement four methods:
`local_update` (optimiser), `gather_received_models` (topology),
`build_step_result` (snapshot) and `evaluate`. Example: plain SGD on a ring,
where each worker hears its two neighbours plus all Byzantine models.

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from krum.primitives.aggregators.median import Median
from krum.primitives.attacks.gaussian import GaussianAttack
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.primitives.models import Model
from krum.simulations.decentralised import DecentralisedSimulation, StepResult


class RingSGD(DecentralisedSimulation[StepResult]):
    def __init__(self, *, learning_rate: float, **kwargs):
        super().__init__(**kwargs)
        self.learning_rate = learning_rate

    def local_update(self, gradients):
        return self.parameters - self.learning_rate * gradients

    def gather_received_models(self, honest_vectors, byzantine_parameters, *, worker_index):
        h = honest_vectors.shape[0]
        neighbours = [(worker_index - 1) % h, (worker_index + 1) % h]
        own = honest_vectors[worker_index : worker_index + 1]
        return torch.cat([own, honest_vectors[neighbours], byzantine_parameters])

    def build_step_result(self, **tensors) -> StepResult:
        snapshot = {key: value.detach().clone() for key, value in tensors.items()}
        return {"step": self.step_index, "parameters": self.parameters.clone(), **snapshot}

    @torch.no_grad()
    def evaluate(self):
        accuracies = []
        for worker_parameters in self.parameters:
            self.copy_parameters_to_model(worker_parameters)
            correct = total = 0
            for x, y in self.test_loader:
                correct += (self.model.module(x).argmax(dim=1) == y).sum().item()
                total += y.numel()
            accuracies.append(correct / total)
        return (sum(accuracies) / len(accuracies),)


x = torch.randn(600, 10)
y = (x[:, 0] > 0).long()
n, f = 7, 1
sim = RingSGD(
    model=Model(nn.Linear(10, 2)),
    train_datasets=IidPartitioner.partition(TensorDataset(x[:500], y[:500]), n=n),
    train_batch_size=16,
    test_set=TensorDataset(x[500:], y[500:]),
    test_batch_size=100,
    loss_fn=nn.CrossEntropyLoss(),
    n=n, f=f,
    attack=GaussianAttack,
    aggregator=Median,
    learning_rate=0.5,
    seed=0,
)
sim.run(30)
(accuracy,) = sim.evaluate()
```

The received set must lead with the worker's own model. Pivot-anchored rules
also receive it as `pivot`.
