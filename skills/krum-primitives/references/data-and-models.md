# Data partitioners and models

## Data partitioners

Module `krum.primitives.data_partitioners`. Split one
`torch.utils.data.Dataset` into `n` per-worker datasets:

```py
Partitioner.partition(dataset, /, *, n, seed=42, <keywords>) -> list[Dataset]  # length n
```

They return datasets, not `DataLoader`s. Batching and shuffling belong to
the caller (or the `krum.simulations` classes, which take this list
directly). Label-aware partitioners read `dataset.targets` when present
(torchvision datasets), otherwise they index every sample.

| Partitioner | Keywords | Behaviour |
|---|---|---|
| `iid.IidPartitioner` | — | shuffle, equal shards; drops `len(dataset) % n` samples |
| `dirichlet.DirichletPartitioner` | `alpha > 0` | per-class `Dirichlet(alpha)` proportions. Large `alpha` is near-IID; `alpha ≤ 0.1` is extreme skew. Drops nothing; **a worker may get 0 samples** |
| `per_labels.PerLabelsPartitioner` | `lambda_ ∈ [0, 1]` (note the underscore) | sort by label, cut into shards, round-robin. `0` = near single-label per worker, `1` = IID. Geometric interpolation |
| `mixing.MixingPartitioner` | `p1, p2` (classes), `gamma ∈ [0, 1]`, `p1_kwargs, p2_kwargs` | a `1 − gamma` fraction split by `p1`, a `gamma` fraction by `p2`, concatenated per worker |

```py
from krum.primitives.data_partitioners.dirichlet import DirichletPartitioner
from krum.primitives.data_partitioners.iid import IidPartitioner
from krum.primitives.data_partitioners.mixing import MixingPartitioner

workers = DirichletPartitioner.partition(train_set, n=10, alpha=0.5, seed=0)
mixed = MixingPartitioner.partition(
    train_set, n=10, p1=IidPartitioner, p2=DirichletPartitioner,
    gamma=0.3, p2_kwargs={"alpha": 0.5},
)
```

The `krum.simulations` classes expect exactly `n` datasets (honest and
Byzantine) and train only on the first `n − f`. Byzantine gradients come from
the attack. They raise if an honest worker's dataset is empty, which
`DirichletPartitioner` can produce at small `alpha`: change the `seed` or
raise `alpha`.

Tutorial: https://calicarpa.github.io/krum/tutorials/working_with_data_partitioners.html

## The `Model` wrapper

`from krum.primitives.models import Model` wraps any `nn.Module` and exposes
its parameters and gradients as **flat `(d,)` views that share memory** with
the module (no copy):

```py
model = Model(module)
model.parameters          # (d,) view of all parameters, in module.parameters() order
model.gradients           # (d,) view of all .grad (zero-filled if missing)
model.gradients = agg     # relink every .grad to the flat tensor `agg`
model.parameters = flat   # relink every parameter to `flat`
model.module              # the wrapped nn.Module
```

Because these are views:

- **Clone before keeping a gradient.** `g = model.gradients` is overwritten by
  the next `backward()`. To collect several workers' gradients with one shared
  model, store `model.gradients.clone()`.
- **Writing to the view writes to the model.** `model.parameters[:] = 0`
  zeroes the module's weights.
- **`zero_grad()` breaks the view.** PyTorch's default
  `zero_grad(set_to_none=True)` replaces `.grad` with `None`. Afterwards call
  `model.relink_gradients()` (it returns the restored flat view) instead of
  reading `model.gradients`. Likewise, call `model.relink_parameters()` after
  anything replaces a parameter's `.data`.

Typical honest-worker step:

```py
optimizer.zero_grad()
model.relink_gradients()
loss_fn(model.module(x), y).backward()
grad = model.gradients.clone()   # (d,) for this worker
```

And applying an aggregate:

```py
model.gradients = Krum.aggregate(all_grads, n=n, f=f)
optimizer.step()
```

## Bundled models

Fixed architectures from the papers, no constructor arguments. Import from
the submodule (`krum.primitives.models` itself only exports `Model`):

```python
from krum.primitives.models.mlp import Krum2017MLPMnist, Krum2017MLPSpambase, Monna2023SmallMnist
from krum.primitives.models.cnn import Krum2017CNN, Monna2023CNNMnist, Monna2023CNNCifar10
```

| Model | Data | Paper |
|---|---|---|
| `Krum2017MLPMnist` | MNIST (784 → 100 → 10) | Krum, NIPS 2017 |
| `Krum2017MLPSpambase` | Spambase (57 → 20 → 20 → 2) | Krum, NIPS 2017 |
| `Krum2017CNN` | CIFAR-10 | Hidden Vulnerability, ICML 2018 |
| `Monna2023SmallMnist` | MNIST (784 → 128 → 10) | MoNNA, ICML 2023 |
| `Monna2023CNNMnist` | MNIST | MoNNA, ICML 2023 |
| `Monna2023CNNCifar10` | CIFAR-10 | MoNNA, ICML 2023 |

Tutorial: https://calicarpa.github.io/krum/tutorials/working_with_models.html
