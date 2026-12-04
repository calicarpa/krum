---
name: krum-simulations
description: Use when training a model under Byzantine attack with the `krum` library's simulations — the parameter-server `CentralisedSimulation` (KrumSimulation for NIPS 2017, HiddenVulnerabilitySimulation for ICML 2018) or the peer-to-peer `DecentralisedSimulation` (MonnaSimulation for ICML 2023) — including configuring n, f, aggregator, attack and data, writing the training/evaluation loop, debugging a simulation that raises or diverges, or subclassing a simulation for a custom protocol.
---

# krum simulations

`krum.simulations` runs distributed SGD with `n` workers, `f` of them
Byzantine. Written against krum 0.10. For the aggregators, attacks,
partitioners and `Model` used here, see the `krum-primitives` skill.

## Pick the architecture

| | Centralised (parameter server) | Decentralised (peer-to-peer) |
|---|---|---|
| Classes | `centralised.krum_nips_2017.KrumSimulation`, `centralised.hidden_vulnerability_icml_2018.HiddenVulnerabilitySimulation` | `decentralised.monna_icml_2023.MonnaSimulation` |
| Model | one shared model; pass the **class** `model_cls=` | one model per honest worker; pass an **instance** `model=Model(module)` |
| What the attack forges | gradients | models (parameter vectors) |
| Aggregator receives | all `n` gradients, with `n` and `f` injected | each worker's `n − f` received models, with `pivot` injected (**not** `n`/`f`) |
| Loop | `setup()`, then call `step()` yourself; **no `run()`** | `run(rounds)` or `step()`; no `setup()` |
| `evaluate()` | `KrumSimulation` → `(loss, accuracy)`; `HiddenVulnerabilitySimulation` → `(loss, error, accuracy)` | `(mean loss, mean accuracy)` over honest workers |

Shared conventions:
- Aggregators and attacks are passed as **classes**; extra settings go through
  `aggregator_kwargs={...}` and `attack_kwargs={...}`.
- `train_datasets` must hold **exactly `n`** datasets (one per worker,
  Byzantine included); only the first `n − f` are trained on. Build them with a
  partitioner: `IidPartitioner.partition(train_set, n=n)`.
- Every constructor argument is keyword-only.

## Centralised: canonical loop

```python
import torch
from torch.utils.data import TensorDataset

from krum.primitives.aggregators.krum import Krum
from krum.primitives.attacks.alie import ALIEAttack
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.primitives.models.mlp import Krum2017MLPSpambase
from krum.simulations.centralised.krum_nips_2017 import KrumSimulation

# Synthetic stand-in for Spambase (57 features, 2 classes)
x = torch.randn(1200, 57)
y = (x[:, 0] > 0).long()
train_set, test_set = TensorDataset(x[:1000], y[:1000]), TensorDataset(x[1000:], y[1000:])

n, f = 9, 2
sim = KrumSimulation(
    model_cls=Krum2017MLPSpambase,       # the class, instantiated by setup()
    train_datasets=IidPartitioner.partition(train_set, n=n, seed=0),
    test_set=test_set,
    aggregator=Krum,
    attack=ALIEAttack,
    attack_kwargs={"z": 1.0},
    n=n,
    f=f,
    rounds=50,                           # stored only; you drive the loop
    batch_size=32,
    lr=0.1,
    device=torch.device("cpu"),          # default auto-detects CUDA, then MPS
    seed=0,
)
sim.setup()                              # required before step(); resets everything
for t in range(50):
    sim.step()
    if t % 10 == 9:
        loss, accuracy = sim.evaluate()
```

`HiddenVulnerabilitySimulation` takes the same arguments plus a required
`r_eta` (Robbins–Monro schedule `lr · r_eta / (t + r_eta)`). It defaults to
Xavier initialisation and `weight_decay=1e-4`, and accepts `stop_attack_at=`.
Details: `references/centralised.md`.

## Decentralised: canonical loop

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from krum.primitives.attacks.sign_flip import SignFlipAttack
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.primitives.models import Model
from krum.simulations.decentralised.monna_icml_2023 import MonnaSimulation

x = torch.randn(1200, 20)
y = (x[:, 0] > 0).long()
train_set, test_set = TensorDataset(x[:1000], y[:1000]), TensorDataset(x[1000:], y[1000:])

n, f = 8, 2
sim = MonnaSimulation(
    model=Model(nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 2))),  # an instance
    train_datasets=IidPartitioner.partition(train_set, n=n, seed=0),
    train_batch_size=32,
    test_set=test_set,
    test_batch_size=200,
    loss_fn=nn.CrossEntropyLoss(),
    n=n,
    f=f,
    learning_rate=0.1,
    attack=SignFlipAttack,               # required whenever f > 0
    seed=0,
)
for _ in range(5):
    snapshots = sim.run(10)              # continues from the previous call
    loss, accuracy = sim.evaluate()      # never called by run(); costs a full test pass per worker
```

The simulation runs on the device the model is on: move the module
(`.to(device)`) before wrapping it. Snapshots, `byzantine_reach`, custom
aggregators and custom protocols: `references/decentralised.md`.

## Pitfalls

- **Decentralised + an aggregator that needs `n`/`f`.** Nothing is injected
  except `pivot`. Each worker aggregates `n − f` received models, so pass
  `aggregator_kwargs={"n": n - f, "f": f}` (e.g. `Krum` then needs
  `n − f ≥ 2f + 3`). Passing the global `n` raises `Expected n gradients, got n − f`.
- **Centralised, `f > 0` without an attack** submits only `n − f` gradients, so
  any aggregator that checks `n` (Krum, MultiKrum, Bulyan, …) raises. To model
  Byzantine workers that send zeros, pass any attack together with
  `stop_attack_at=0`.
- **`SmallPerturbationAttack` needs its target**: `attack_kwargs={"aggregator": Bulyan, "n": n}`
  (plus `"aggregator_kwargs": {"m": m}` if the run sets `m`).
- **`MultiKrum` at `n = 2f + 3`** needs `aggregator_kwargs={"m": ...}`.
- **Declared vs. real `f`.** The centralised simulation injects its real `f`
  into the aggregator. To configure the rule for a different budget (e.g.
  Bulyan defending against 9 while 0 attack), pass
  `aggregator_kwargs={"f": 9}`.
- **The base `CentralisedSimulation` has no `evaluate()`**: use one of the paper
  subclasses, or subclass it (see `references/centralised.md`).
- **Empty worker datasets raise** at construction (common with
  `DirichletPartitioner` at small `alpha`).
- **Full-batch evaluation (centralised).** `evaluate()` puts the whole test
  set in one batch, and `evaluate_train()` the whole training set. Fine for
  MNIST-size data on CPU, but may exhaust GPU memory on larger sets: pass a
  subset as `test_set`.
- **MPS is picked automatically on Apple Silicon** and is not bit-reproducible.
  Pass `device=torch.device("cpu")` for exact reproducibility.

## Going further

- `references/centralised.md`: all constructor options, learning-rate schedules, what `step()` does, subclassing.
- `references/decentralised.md`: the round structure, snapshots, `byzantine_reach`, custom aggregators and protocols.
- Sweeping configurations and saving metrics: `krum.orchestration` (`Orchestrator`, `Metric`), see
  the [structured experiments tutorial](https://calicarpa.github.io/krum/tutorials/structured_experiments.html).
