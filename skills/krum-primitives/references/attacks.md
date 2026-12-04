# Attacks

Module `krum.primitives.attacks`. Every attack is a subclass of `Attack` with
the signature

```py
SomeAttack.generate(honest_gradients, /, out=None, *, f, <attack keywords>, **specialized) -> Tensor  # (f, d)
```

`honest_gradients` contains **only the honest workers' gradients**, `(h, d)`
or a sequence of `(d,)` tensors, and must be floating-point. The result is
concatenated with the honest gradients before aggregation:

```py
byzantine = SignFlipAttack.generate(honest, f=f)
gradients = torch.cat([honest, byzantine])  # (h + f, d)
```

API reference: https://calicarpa.github.io/krum/reference/primitives/attacks/index.html

## The attacks

**`sign_flip.SignFlipAttack`**, `scale=1.0`: every Byzantine worker sends
`-scale × mean(honest)` (Xie et al., UAI 2020). Simple, effective baseline.

**`gaussian.GaussianAttack`**, `mu=0.0, std=200.0`: isotropic Gaussian noise,
independent of the honest gradients. Easy for most robust rules; mostly a
sanity check. Returns `(0, d)` when `f = 0`.

**`alie.ALIEAttack`**, `z="max"`, `direction=Direction.NEGATIVE`: "A Little
Is Enough" (Baruch et al., NeurIPS 2019). Sends `mean ± z·std` per coordinate
(statistics-oracle variant: the attacker knows the exact honest mean and std).
- `z="max"` picks the largest factor that still lands within a majority of
  the honest distribution; it raises `ValueError` when `f` is too large
  relative to `h` for any such factor to exist.
- `direction` must be the enum: `from krum.primitives.attacks.alie import
  Direction`, then `Direction.NEGATIVE` or `Direction.POSITIVE`. A string
  raises `TypeError`.
- Effective against coordinate-wise and distance-based rules alike, so it is a
  good default "strong" attack.

**`full_gradient_negation.FullGradientNegationAttack`**,
`full_gradient` (required, 1-D `(d,)`), `kappa=100.0`: sends
`-kappa × full_gradient`. Needs the gradient over the whole dataset, which
you compute yourself. Unbounded by design: large `kappa` can produce
`inf`/`NaN` in training; lower `kappa` for a bounded adversary.

**`small_perturbation.SmallPerturbationAttack`**, `aggregator`, `n`,
`p=2`, `coordinate=None`, `aggregator_kwargs=None`, `gamma=None`, … (El Mhamdi
et al., ICML 2018). An aggregator-aware attack: searches for the largest
perturbation `γ` the target aggregator still accepts.
- `aggregator` is the target **class** (e.g. `Krum`), `n` the total number of
  workers.
- Requires `f ≥ 1`, `n ≥ 2f + 1`, and exactly `n − f` honest gradients.
- `p` is `2` or `math.inf`; `coordinate` is an index, `"max"`, or `"all"`
  (only with `p=math.inf`).
- For MultiKrum targets, pass the run's `m` through
  `aggregator_kwargs={"m": m}` so the attack tests the same selection size.
- `gamma=<float>` skips the search and uses a fixed strength (useful to
  compare aggregators at equal attack strength).
- The search calls the aggregator many times: noticeably slower than the
  other attacks.

## Common mistakes

- Passing all `n` gradients (honest + Byzantine) to `generate`. Pass only the
  honest ones.
- Integer tensors raise `TypeError`; use float.
- Misspelled keywords are silently ignored (`sdt=10` leaves `std=200`).

## Writing your own

Subclass `krum.primitives.attacks.Attack` and implement `generate` as a
`@classmethod`, returning `(f, d)`. Tutorial:
https://calicarpa.github.io/krum/tutorials/implement_attack.html
