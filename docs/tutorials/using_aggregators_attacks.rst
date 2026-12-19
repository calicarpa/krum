Using Aggregators and Attacks
=============================

**Problem:** You need to pick an aggregation rule and an attack strategy
for your experiment, but the library offers many options. How do you
choose the right ones and understand their resilience guarantees?

This tutorial covers all built-in aggregation rules and attack strategies
available in Krum.

Aggregators
-----------

Aggregators are **stateless** gradient aggregation rules. Call them as classmethods:

.. code-block:: python

   from krum.primitives.aggregators.average import Average
   from krum.primitives.aggregators.median import Median
   from krum.primitives.aggregators.trimmed_mean import TrimmedMean
   from krum.primitives.aggregators.krum import Krum
   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.aggregators.bulyan import Bulyan
   from krum.primitives.aggregators.aksel import Aksel
   from krum.primitives.aggregators.geometric_median import GeometricMedian
   from krum.primitives.aggregators.nearest_neighbor_average import NearestNeighborAverage

   # Simple average (baseline, no resilience)
   result = Average.aggregate(gradients)

   # Coordinate-wise median (basic resilience)
   result = Median.aggregate(gradients)

   # Geometric median (basic resilience; n and f accepted for API uniformity)
   result = GeometricMedian.aggregate(gradients, n=10, f=2)

   # Trimmed mean (basic resilience, requires 2f+1 workers)
   result = TrimmedMean.aggregate(gradients, f=2)

   # Krum (moderate resilience, requires 2f+3 workers)
   result = Krum.aggregate(gradients, n=10, f=2)

   # Multi-Krum (moderate resilience, averages m = n - 2f - 3 gradients by default)
   result = MultiKrum.aggregate(gradients, n=10, f=2)

   # Bulyan (strong resilience, two-stage, requires 4f+3 workers)
   result = Bulyan.aggregate(gradients, n=15, f=2)

   # Aksel (optimal breakdown point, requires n > 2f)
   result = Aksel.aggregate(gradients, f=2)

   # Nearest-neighbor average (model-mixing rule, requires a pivot)
   result = NearestNeighborAverage.aggregate(gradients, pivot=gradients[0], num_closest=3)

.. seealso::

   :doc:`/reference/primitives/aggregators/index` for the full list with
   resilience guarantees, algorithmic details, and literature references.

Input shape
~~~~~~~~~~~

All aggregators expect a 2D tensor of shape ``(n, d)`` where:

* ``n``: number of workers
* ``d``: gradient dimension (total number of parameters)

The output is a 1D tensor of shape ``(d,)``.

Resilience guarantees
~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Aggregator
     - Resilience
     - Requirement
   * - :class:`~krum.primitives.aggregators.average.Average`
     - None (baseline)
     - ``n >= 1``
   * - :class:`~krum.primitives.aggregators.median.Median`
     - ``f < n / 2``
     - ``n >= 1``
   * - :class:`~krum.primitives.aggregators.geometric_median.GeometricMedian`
     - ``f < n / 2``
     - ``n >= 1``
   * - :class:`~krum.primitives.aggregators.trimmed_mean.TrimmedMean`
     - ``f < n / 2``
     - ``n >= 2f + 1``
   * - :class:`~krum.primitives.aggregators.aksel.Aksel`
     - ``f < n / 2`` (optimal breakdown point)
     - ``n > 2f``
   * - :class:`~krum.primitives.aggregators.krum.Krum`
     - ``2f + 2 < n``
     - ``n >= 2f + 3``
   * - :class:`~krum.primitives.aggregators.multikrum.MultiKrum`
     - ``2f + 2 < n``
     - ``n >= 2f + 3``
   * - :class:`~krum.primitives.aggregators.brute.Brute`
     - ``f < n / 2`` (exact, exponential cost)
     - ``n >= 2f + 1`` and ``f >= 1``
   * - :class:`~krum.primitives.aggregators.bulyan.Bulyan`
     - ``4f + 2 < n``
     - ``n >= 4f + 3``
   * - :class:`~krum.primitives.aggregators.nearest_neighbor_average.NearestNeighborAverage`
     - ``f < (n - num_closest) / 2``
     - ``n > num_closest``

Two rules deserve a caveat:

* :class:`~krum.primitives.aggregators.brute.Brute` enumerates all
  :math:`\binom{n}{n-f}` subsets to find the most clumped one. It is exact but
  only feasible for small worker counts.
* :class:`~krum.primitives.aggregators.nearest_neighbor_average.NearestNeighborAverage`
  is a **model-mixing** rule, not a gradient aggregator. It averages the
  ``num_closest`` vectors nearest to a per-worker ``pivot``. It is the default
  mixing rule of the decentralised MoNNA simulation and also works
  in the parameter-server setting when passed as ``aggregator``.

**Binary (one-bit) aggregation.** :class:`~krum.primitives.aggregators.sign.Sign`
parameterizes over any existing aggregation rule ``F``. It signs the worker
gradients, applies ``F`` to those signs, signs the result, and resolves exact
ties with a shared policy: a deterministic ``tie`` sign (``+1`` by default, or
``-1``), or a biased tie probability ``q`` in ``[0, 1]`` of returning ``+1``
(for example ``Fraction(3, 4)`` or ``0.75``). Its
``expected(total, voters, ...)`` classmethod returns the exact expected sign
in fractions instead of sampling, for analysis.

.. code-block:: python

   from fractions import Fraction
   from krum.primitives.aggregators.average import Average
   from krum.primitives.aggregators.aksel import Aksel
   from krum.primitives.aggregators.bulyan import Bulyan
   from krum.primitives.aggregators.geometric_median import GeometricMedian
   from krum.primitives.aggregators.median import Median
   from krum.primitives.aggregators.medoid import Medoid
   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.aggregators.sign import Sign
   from krum.primitives.aggregators.trimmed_mean import TrimmedMean

   # Majority vote over signs, deterministic tie to +1
   result = Sign[Average].aggregate(gradients)

   # Tied coordinates to -1
   result = Sign[Average].aggregate(gradients, tie=-1)

   # Tied coordinates drawn as +1 with probability 1/4
   generator = torch.Generator().manual_seed(0)
   result = Sign[Average].aggregate(gradients, tie=Fraction(1, 4), generator=generator)

   # A biased tie can also be written as a float
   result = Sign[Average].aggregate(gradients, tie=0.75, generator=generator)

   # Rule-specific configuration is forwarded to the krum base
   result = Sign[MultiKrum].aggregate(gradients, n=10, f=2)
   result = Sign[TrimmedMean].aggregate(gradients, f=2)
   result = Sign[Bulyan].aggregate(gradients, n=10, f=1)

   # The same generic class covers median, medoid, AKSEL and geometric median
   result = Sign[Median].aggregate(gradients)
   result = Sign[Medoid].aggregate(gradients, n=10, f=2)
   result = Sign[Aksel].aggregate(gradients, f=2)
   result = Sign[GeometricMedian].aggregate(gradients, n=10, f=2)

   # Exact expected sign on one coordinate with 3 +1 votes out of 5
   expected = Sign[Average].expected(3, 5)  # Fraction(1, 1)

.. note::

   On the sign alphabet, :class:`~krum.primitives.aggregators.median.Median`
   and :class:`~krum.primitives.aggregators.trimmed_mean.TrimmedMean` collapse to
   :class:`~krum.primitives.aggregators.average.Average`. Each ``Sign[F]`` variant
   still delegates to its own krum base rule rather than sharing a count formula.

   Common one-bit rule names map directly onto the generic wrapper:

   - majority vote: ``Sign[Average]``;
   - median vote: ``Sign[Median]``;
   - trimmed majority: ``Sign[TrimmedMean]`` with ``f``.

Attacks
-------

Attacks generate Byzantine gradients from honest worker gradients:

.. code-block:: python

   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.attacks.sign_flip import SignFlipAttack
   from krum.primitives.attacks.alie import ALIEAttack
   from krum.primitives.attacks.gaussian import GaussianAttack
   from krum.primitives.attacks.small_perturbation import SmallPerturbationAttack
   from krum.primitives.attacks.full_gradient_negation import FullGradientNegationAttack

   # Sign flip attack
   byzantine = SignFlipAttack.generate(honest_gradients, f=2, scale=1.5)

   # ALIE (A Little Is Enough) attack
   byzantine = ALIEAttack.generate(honest_gradients, f=2, z=2.0)

   # Gaussian attack
   byzantine = GaussianAttack.generate(honest_gradients, f=2, std=10.0)

   # Full gradient negation attack (requires the full-dataset gradient)
   byzantine = FullGradientNegationAttack.generate(
       honest_gradients, f=2, full_gradient=full_grad
   )

   # Small perturbation attack (targets a specific aggregator)
   byzantine = SmallPerturbationAttack.generate(
       honest_gradients, f=2, aggregator=MultiKrum, n=10
   )

All attacks follow the same pattern: pass the honest gradients and the number
of Byzantine workers ``f``, and they return a tensor of shape ``(f, d)``.

.. seealso::

   :doc:`/reference/primitives/attacks/index` for the full list with
   attack mechanics, parameters, and literature references.

Combining everything
--------------------

The example below generates a SignFlip attack and compares a robust
aggregator (MultiKrum) against a non-robust baseline (Average):

.. code-block:: python

   import torch
   from krum.primitives.aggregators.average import Average
   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.attacks.sign_flip import SignFlipAttack

   n_workers, n_byzantine, dim = 10, 2, 100

   honest = torch.randn(n_workers - n_byzantine, dim)
   malicious = SignFlipAttack.generate(honest, f=n_byzantine, scale=1.5)
   all_grads = torch.cat([honest, malicious], dim=0)

   result = MultiKrum.aggregate(all_grads, n=n_workers, f=n_byzantine)
   baseline = Average.aggregate(all_grads)

   print(f"MultiKrum: {result.norm():.4f}")
   print(f"Average:   {baseline.norm():.4f}")

With a SignFlip attack, the Average gradient norm is much larger than
MultiKrum's because Average includes the flipped values directly,
while MultiKrum discards the outlier gradients before averaging.

Next steps
----------

* :doc:`working_with_models`: how aggregators access flat gradient tensors
  and the standard models bundled with Krum.
* :doc:`centralised_simulation_walkthrough`: run aggregators and attacks
  inside a full training loop.
* :doc:`structured_experiments`: compare configurations systematically
  with ``Orchestrator`` and ``Metric``.
* :doc:`implement_aggregator`: write your own aggregation rule.
* :doc:`implement_attack`: write your own Byzantine attack.
* :doc:`/reference/primitives/aggregators/index`: full API reference.
* :doc:`/reference/primitives/attacks/index`: full API reference.
