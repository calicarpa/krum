---
name: krum-primitives
description: Use when writing or debugging Python code that uses the `krum` library's building blocks for Byzantine-resilient distributed learning — gradient aggregators (Average, Median, TrimmedMean, Krum, MultiKrum, Bulyan, Brute, GeometricMedian, Medoid, Aksel, NearestNeighborAverage), Byzantine attacks (SignFlip, ALIE, Gaussian, FullGradientNegation, SmallPerturbation), data partitioners (IID, Dirichlet, PerLabels, Mixing) or the zero-copy `Model` wrapper. Also use when choosing an aggregator for a given number of workers n and Byzantine workers f.
---

# krum primitives

`krum` (PyPI: `krum`, Python 3.12–3.14, PyTorch) provides the primitives of
Byzantine-resilient distributed learning. Written against krum 0.10; full docs
at https://calicarpa.github.io/krum/.

## The design in four rules

1. **Everything is stateless. Never instantiate.** Call the classmethod on the
   class: `Krum.aggregate(...)`, `ALIEAttack.generate(...)`,
   `IidPartitioner.partition(...)`. Pass the *class* (not an instance) wherever
   another API expects an aggregator, attack or partitioner.
2. **Import from the leaf module.** There is no flat re-export:
   ```python
   from krum.primitives.aggregators.krum import Krum
   from krum.primitives.attacks.alie import ALIEAttack, Direction
   from krum.primitives.data_partitioners.dirichlet import DirichletPartitioner
   from krum.primitives.models import Model
   ```
   Module names are snake_case of the class: `trimmed_mean.TrimmedMean`,
   `geometric_median.GeometricMedian`, `nearest_neighbor_average.NearestNeighborAverage`,
   `sign_flip.SignFlipAttack`, `full_gradient_negation.FullGradientNegationAttack`,
   `small_perturbation.SmallPerturbationAttack`, `per_labels.PerLabelsPartitioner`,
   `mixing.MixingPartitioner`, `iid.IidPartitioner`, `multikrum.MultiKrum`.
3. **Data in, hyperparameters keyword-only.** The first argument (gradients,
   honest gradients, dataset) is positional-only; everything else (`n`, `f`,
   `m`, `alpha`, …) must be passed by keyword.
4. **Shapes.** Gradients are flat: one `(d,)` vector per worker, passed either
   as an `(n, d)` tensor or a sequence of `(d,)` tensors.
   - `Aggregator.aggregate(gradients, *, ...) -> (d,)`
   - `Attack.generate(honest, *, f, ...) -> (f, d)` (`(0, d)` when `f = 0`)
   - `DataPartitioner.partition(dataset, *, n, seed=42, ...) -> list of n datasets`

## Canonical pattern: one aggregation round under attack

```python
import torch
from krum.primitives.aggregators.average import Average
from krum.primitives.aggregators.krum import Krum
from krum.primitives.attacks.alie import ALIEAttack

n, f, d = 10, 2, 100
honest = torch.randn(n - f, d)                 # (n - f, d): honest workers only
byzantine = ALIEAttack.generate(honest, f=f)   # (f, d)
gradients = torch.cat([honest, byzantine])     # (n, d): the aggregator sees all n

robust = Krum.aggregate(gradients, n=n, f=f)   # (d,)
naive = Average.aggregate(gradients)           # (d,)
```

Attacks see **only the honest gradients**; aggregators see **all n**. Get this
split wrong and `n`-checking aggregators raise `Expected n gradients, got …`.

To loop over aggregators generically, pass `n` and `f` to all of them: extra
keyword arguments are accepted and ignored by rules that don't need them
(`Average.aggregate(g, n=n, f=f)` works).

## Choosing an aggregator for (n, f)

Minimum `n` enforced by the code (a `ValueError` otherwise):

| Aggregator | Keywords | Requires |
|---|---|---|
| `Average` | — | no robustness, baseline |
| `Median` (coordinate-wise) | — | none checked; robust while `f < n/2` |
| `GeometricMedian` | `n, f`, `nu=0.1, tol=1e-6, max_iter=100` | `f ≤ n`; `f` unused |
| `Medoid` | `n, f` | `f ≤ n` |
| `TrimmedMean` | `f` | `n ≥ 2f + 1` |
| `Aksel` | `f` | `n ≥ 2f + 1` |
| `Brute` | `n, f` | `n ≥ 2f + 1`; cost `C(n, n−f)`, small `n` only |
| `Krum` | `n, f` | `n ≥ 2f + 3` |
| `MultiKrum` | `n, f, m=n−2f−3` | `n ≥ 2f + 3` **and** `m ≥ 1`, so `n ≥ 2f + 4` unless you pass `m` |
| `Bulyan` | `n, f, m=n−f` | `n ≥ 4f + 3` |
| `NearestNeighborAverage` | `num_closest, pivot` | model-mixing rule for decentralised learning, not a drop-in gradient GAR |

Details, semantics and references: `references/aggregators.md`.

## Attacks at a glance

All take `(honest, *, f, ...)` and return `(f, d)`.

| Attack | Extra keywords |
|---|---|
| `SignFlipAttack` | `scale=1.0` |
| `GaussianAttack` | `mu=0.0, std=200.0` |
| `ALIEAttack` | `z="max"` or a float ≥ 0, `direction=Direction.NEGATIVE` |
| `FullGradientNegationAttack` | `full_gradient` (required, `(d,)`), `kappa=100.0` |
| `SmallPerturbationAttack` | `aggregator` (class), `n`, `p=2`, `aggregator_kwargs`, … — `f ≥ 1`, and `honest` must have exactly `n − f` rows |

Details: `references/attacks.md`.

## Pitfalls

- **Typos are silent.** Because every rule accepts `**specialized`, a
  misspelled keyword (`F=2`, `num_byzantine=2`) is swallowed without error.
  Rules that need the value raise `missing required keyword-only argument`, but
  optional ones (`m`, `z`, `std`) silently fall back to their defaults.
- **`n` must equal the number of rows** for rules that take `n`.
- **`MultiKrum` at `n = 2f + 3`** fails with `m=0` unless you pass `m`
  explicitly (`Krum` itself works there).
- **`ALIEAttack(direction=...)` takes the enum** `Direction.POSITIVE` /
  `Direction.NEGATIVE`, not a string. `z="max"` raises when the Byzantine share
  is too large to admit a factor.
- **Float tensors only.** Attacks raise `TypeError` on integer gradients.
- **`Model.gradients` is a view.** It shares memory with each `.grad`; the next
  `backward()` overwrites it. `.clone()` before storing a worker's gradient.
  After `optimizer.zero_grad()` (which sets `.grad` to `None`), call
  `model.relink_gradients()` instead of reading `.gradients`. See
  `references/data-and-models.md`.
- **Dirichlet can produce empty workers** at small `alpha`; guard for
  `len(dataset) == 0` before building a `DataLoader`.

## Going further

- `references/aggregators.md`: every aggregator: semantics, parameters, papers.
- `references/attacks.md`: every attack: mechanics and parameters.
- `references/data-and-models.md`: partitioners, the `Model` wrapper, the bundled paper models.
- Full training loops: the `krum.simulations` package and the
  [centralised walkthrough](https://calicarpa.github.io/krum/tutorials/centralised_simulation_walkthrough.html).
- Writing a custom rule or attack: subclass `Aggregator` / `Attack` and
  implement the classmethod, see the
  [aggregator tutorial](https://calicarpa.github.io/krum/tutorials/implement_aggregator.html).
