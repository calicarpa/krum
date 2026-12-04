# Centralised (parameter-server) simulations

Module `krum.simulations.centralised`. One instance is one configuration
(model, data, aggregator, attack, `n`, `f`, hyperparameters).

API reference: https://calicarpa.github.io/krum/reference/simulations/centralised/index.html
Tutorial: https://calicarpa.github.io/krum/tutorials/centralised_simulation_walkthrough.html

## What one `step()` does

1. (Robbins–Monro only) set this round's learning rate.
2. Each of the `n − f` honest workers draws **one mini-batch** from its own
   `DataLoader` and computes a gradient at the shared model.
3. If `f > 0` and an attack is set: `attack.generate(honest, f=f, **attack_kwargs)`
   produces `f` gradients. After `stop_attack_at`, the `f` Byzantine workers
   send zero vectors instead. For `FullGradientNegationAttack`, the simulation
   computes and injects `full_gradient` itself.
4. `aggregator.aggregate(all_gradients, n=n, f=f, **aggregator_kwargs)`, where
   `aggregator_kwargs` can override the injected `n`/`f`. With
   `aggregator=None`, the gradients are simply averaged.
5. Plain SGD on the flat parameters (with `weight_decay` if set), then
   exponential decay of the learning rate if that schedule is active.

`sim.model` is the `Model` wrapper (after `setup()`), so `sim.model.module` is
the trained `nn.Module`. `setup()` reseeds and rebuilds everything, so calling
it again restarts the run from scratch.

## Constructor

Common to every centralised simulation (all keyword-only):

| Argument | Meaning |
|---|---|
| `model_cls` | `nn.Module` subclass, instantiated with no arguments by `setup()`. For a model needing arguments, pass `functools.partial(MyNet, hidden=64)` |
| `train_datasets` | `n` datasets; the first `n − f` are the honest workers' |
| `test_set` | evaluated in a single full batch |
| `aggregator`, `aggregator_kwargs` | class plus extra keywords (`{"m": 3}`, or `{"f": 9}` to override the injected `f`) |
| `attack`, `attack_kwargs` | class plus extra keywords |
| `n`, `f` | total and **real** Byzantine count |
| `rounds` | required but only stored; the loop is yours |
| `batch_size`, `lr` | per-worker mini-batch, initial step size |
| `lr_schedule` | `"exponential"` (base default, decays by `lr_decay=0.99` per round), `"robbins_monro"` (needs `r_eta`), `"none"` |
| `weight_decay` | L2 on the flat parameters, default `0.0` |
| `xavier_init` | Glorot-uniform weights, zero biases |
| `stop_attack_at` | round from which Byzantine workers send zeros |
| `loss_fn` | default `torch.nn.functional.cross_entropy` |
| `device` | default: CUDA, then MPS, then CPU |
| `seed` | default `42`; `setup()` is deterministic given it (on CPU/CUDA) |
| `eval_every` | a hint for scripts; not used by the simulation |

## The paper presets

**`krum_nips_2017.KrumSimulation`** (Blanchard et al., NIPS 2017): constant
learning rate (`lr_schedule="none"`). `evaluate()` returns
`(test_loss, test_accuracy)`; `evaluate_train()` returns the loss over all
training data.

**`hidden_vulnerability_icml_2018.HiddenVulnerabilitySimulation`** (El Mhamdi
et al., ICML 2018): requires `r_eta`; defaults to `lr_schedule="robbins_monro"`,
`weight_decay=1e-4`, `xavier_init=True`. `evaluate()` returns
`(test_loss, test_error, test_accuracy)`. The paper's setups pair it with
`Bulyan` and `SmallPerturbationAttack`:

```py
sim = HiddenVulnerabilitySimulation(
    model_cls=Krum2017MLPMnist, train_datasets=train_datasets, test_set=test_set,
    aggregator=Bulyan,
    attack=SmallPerturbationAttack, attack_kwargs={"aggregator": Bulyan, "n": 39},
    n=39, f=9, r_eta=10_000, rounds=100, batch_size=32, lr=0.1,
)
```

## A custom centralised protocol

Subclass `CentralisedSimulation` to change evaluation (the base class has
none) or to override `step()`. Internals you can rely on in a subclass:
`self._model` (the `Model`), `self._test_loader` and `self._full_loader`
(single-batch loaders), `self.device`, `self.loss_fn`.

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from krum.primitives.aggregators.median import Median
from krum.primitives.attacks.sign_flip import SignFlipAttack
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.simulations.centralised import CentralisedSimulation


class AccuracySimulation(CentralisedSimulation):
    @torch.no_grad()
    def evaluate(self) -> float:
        module = self.model.module.eval()
        x, y = next(iter(self._test_loader))
        x, y = x.to(self.device), y.to(self.device)
        return (module(x).argmax(dim=1) == y).float().mean().item()


class Net(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(10, 2))


x = torch.randn(600, 10)
y = (x[:, 0] > 0).long()
sim = AccuracySimulation(
    model_cls=Net,
    train_datasets=IidPartitioner.partition(TensorDataset(x[:500], y[:500]), n=5),
    test_set=TensorDataset(x[500:], y[500:]),
    aggregator=Median, attack=SignFlipAttack,
    n=5, f=1, rounds=20, batch_size=16, lr=0.5, lr_schedule="none",
    device=torch.device("cpu"),
)
sim.setup()
for _ in range(20):
    sim.step()
accuracy = sim.evaluate()
```
