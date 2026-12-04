# Aggregators

Module `krum.primitives.aggregators`. Every rule is a subclass of
`Aggregator` with the signature

```py
Rule.aggregate(gradients, /, out=None, *, <rule keywords>, **specialized) -> Tensor  # (d,)
```

`gradients` is an `(n, d)` tensor or a sequence of `(d,)` tensors (stacked
internally). `out` is an optional preallocated `(d,)` tensor. Unknown keywords
are ignored.

API reference: https://calicarpa.github.io/krum/reference/primitives/aggregators/index.html

## Coordinate-wise rules

**`average.Average`**: mean of all gradients. Non-robust baseline: a single
Byzantine worker can move it arbitrarily. No keywords.

**`median.Median`**: coordinate-wise median (Yin et al., ICML 2018). For an
even number of workers it averages the two middle values (uses
`torch.quantile(q=0.5)`), as in the paper. No keywords.

**`trimmed_mean.TrimmedMean`**, keyword `f`: per coordinate, drops the `f`
smallest and `f` largest values and averages the rest (Yin et al., ICML 2018).
Requires at least `2f + 1` gradients.

## Distance-based selection rules

**`krum.Krum`**, keywords `n, f`: scores each gradient by the sum of squared
distances to its `n − f − 2` nearest peers and returns the gradient with the
lowest score (Blanchard et al., NIPS 2017). Requires `n ≥ 2f + 3`. Returns one
of the submitted vectors.

**`multikrum.MultiKrum`**, keywords `n, f, m=None`: same scoring, averages
the `m` lowest-scored gradients. Default `m = n − 2f − 3`; this is `0` at
`n = 2f + 3`, which raises, so either use `n ≥ 2f + 4` or pass `m`. `m = 1` is
`Krum`.

**`bulyan.Bulyan`**, keywords `n, f, m=None`: iteratively applies MultiKrum
(default `m = n − f`) to select `θ = n − 2f − 2` vectors, then applies
`TrimmedMean` with the same `f` to them (El Mhamdi et al., ICML 2018). Krum
scores are recomputed every iteration. Requires `n ≥ 4f + 3`. The strongest
guarantee but the most demanding on `n`.

**`brute.Brute`**, keywords `n, f`: among all subsets of size `n − f`, picks
the one with the smallest diameter and returns its mean. Exact but enumerates
`C(n, n−f)` subsets; only feasible for small `n` (the reference setup is 11
workers). Requires `n ≥ 2f + 1`.

**`aksel.Aksel`**, keyword `f`: coordinate-wise median as a pivot, then the
mean of the `n − f` gradients closest to it (Boussetta et al., OPODIS 2020).
`O(nd)`, optimal breakdown point. Requires at least `2f + 1` gradients.

## Geometric rules

**`geometric_median.GeometricMedian`**, keywords `n, f, nu=0.1, tol=1e-6,
max_iter=100`: approximate geometric median (minimiser of the sum of
Euclidean distances) via smoothed Weiszfeld iterations starting from the mean.
`f` is validated (`0 ≤ f ≤ n`) but not used. Returns a synthetic point, not
one of the inputs.

**`medoid.Medoid`**, keywords `n, f`: the submitted gradient minimising the
sum of distances to all others (ties → smallest index). Literature baseline
with no formal resilience guarantee.

## Model-mixing rule

**`nearest_neighbor_average.NearestNeighborAverage`**, keywords
`num_closest, pivot`: mean of the `num_closest` vectors closest to `pivot`
(`(d,)` tensor). Used for decentralised model mixing (MoNNA, Farhadkhani et
al., ICML 2023), where each worker uses its own parameters as `pivot`.
Typical `num_closest`: `n − f` (plain nearest-neighbour averaging) or
`n − 2f` (MoNNA). Does not take `n` or `f`.

## Picking a rule

- You need a non-robust reference: `Average`.
- Cheapest robust rules: `Median`, `TrimmedMean`, `Aksel`, all `O(nd)`.
- Classical robust baselines from the literature: `Krum`, `MultiKrum`.
- Strongest guarantee, if `n ≥ 4f + 3`: `Bulyan`.
- Maximum tolerated `f` for a given `n`:
  - `TrimmedMean`, `Aksel`, `Brute`: `(n − 1) // 2`
  - `Krum`: `(n − 3) // 2`
  - `Bulyan`: `(n − 3) // 4`

## Writing your own

Subclass `krum.primitives.aggregators.Aggregator` and implement
`aggregate` as a `@classmethod` with the same signature (positional-only
gradients, keyword-only hyperparameters, keep `**specialized`). Tutorial:
https://calicarpa.github.io/krum/tutorials/implement_aggregator.html
