"""Tests for the generic Sign binary aggregator."""

import unittest
from fractions import Fraction
from typing import Any

import torch

from krum.primitives.aggregators import Aggregator
from krum.primitives.aggregators.aksel import Aksel
from krum.primitives.aggregators.average import Average
from krum.primitives.aggregators.bulyan import Bulyan
from krum.primitives.aggregators.geometric_median import GeometricMedian
from krum.primitives.aggregators.median import Median
from krum.primitives.aggregators.medoid import Medoid
from krum.primitives.aggregators.multikrum import MultiKrum
from krum.primitives.aggregators.sign import Sign
from krum.primitives.aggregators.trimmed_mean import TrimmedMean


class SignParameterizationTest(unittest.TestCase):
    """Test Sign[F] parameterization and delegation."""

    def test_parameterizes_by_krum_aggregator(self) -> None:
        """Sign is bound to any Aggregator subclass and is itself an Aggregator."""
        self.assertTrue(issubclass(Sign[Average], Sign))
        self.assertTrue(issubclass(Sign[Average], Aggregator))
        for base in (Average, Median, TrimmedMean, MultiKrum, Medoid, Aksel, Bulyan, GeometricMedian):
            self.assertIs(Sign[base].base, base)
            self.assertTrue(issubclass(Sign[base], Sign))

    def test_variants_are_cached(self) -> None:
        """The same base returns the same Sign variant."""
        self.assertIs(Sign[Average], Sign[Average])
        self.assertIsNot(Sign[Average], Sign[Median])

    def test_rejects_non_aggregator_parameter(self) -> None:
        """Only Aggregator subclasses parameterize Sign."""
        with self.assertRaises(TypeError):
            Sign[object]  # ty: ignore[invalid-argument-type]
        with self.assertRaises(TypeError):
            Sign[Average()]  # ty: ignore[invalid-argument-type]

    def test_rejects_unparameterized_sign(self) -> None:
        """Sign must be parameterized before aggregate or expected."""
        with self.assertRaises(TypeError):
            Sign.aggregate(torch.ones(2, 1))
        with self.assertRaises(TypeError):
            Sign.expected(1, 2)


class SignPolicyTest(unittest.TestCase):
    """Test the shared tie policy and expected values."""

    def test_expected_rejects_impossible_count(self) -> None:
        """The vote count must be between 0 and voters."""
        with self.assertRaises(ValueError):
            Sign[Average].expected(4, 3)
        with self.assertRaises(ValueError):
            Sign[Average].expected(0, 0)

    def test_expected_rejects_invalid_tie_policy(self) -> None:
        """Invalid tie or coin values and combined policies are rejected."""
        with self.assertRaises(ValueError):
            Sign[Average].expected(1, 2, tie=0)
        with self.assertRaises(ValueError):
            Sign[Average].expected(1, 2, coin=1.5)
        with self.assertRaises(ValueError):
            Sign[Average].expected(1, 2, tie=-1, coin=0.5)
        with self.assertRaises(ValueError):
            Sign[Average].expected(1, 2, tie=1, coin=0.5)

    def test_rejects_bad_tie_policy(self) -> None:
        """Invalid tie policy is rejected on the tensor path too."""
        grads = torch.tensor([[1.0], [1.0]])
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(grads, tie=0)
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(grads, coin=1.5)
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(grads, tie=-1, coin=0.5)
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(grads, tie=1, coin=0.5)

    def test_rejects_bad_input(self) -> None:
        """Empty, non-2-D and non-floating inputs are rejected."""
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(torch.empty(0, 3))
        with self.assertRaises(ValueError):
            Sign[Average].aggregate(torch.zeros(3))
        with self.assertRaises(ValueError):
            Sign[Average].aggregate([])
        with self.assertRaises(TypeError):
            Sign[Average].aggregate(torch.ones(3, 2, dtype=torch.int64))

    def test_expected_values(self) -> None:
        """Expected returns exact expected signs for deterministic and coin ties."""
        cases: tuple[tuple[int, int, dict[str, Any], Fraction], ...] = (
            (3, 5, {}, Fraction(1)),
            (2, 5, {}, Fraction(-1)),
            (2, 4, {}, Fraction(1)),
            (2, 4, {"tie": -1}, Fraction(-1)),
            (0, 5, {}, Fraction(-1)),
            (5, 5, {}, Fraction(1)),
            (2, 4, {"coin": Fraction(1, 2)}, Fraction(0)),
            (2, 4, {"coin": Fraction(1, 4)}, Fraction(-1, 2)),
        )
        for total, voters, options, expected in cases:
            self.assertEqual(Sign[Average].expected(total, voters, **options), expected, (total, voters, options))


class SignAggregateTest(unittest.TestCase):
    """Test tensor aggregation over signs."""

    def test_aggregate_on_known_messages(self) -> None:
        """Each coordinate follows the strict majority of signs."""
        gradients = torch.tensor([
            [1.0, 1.0, -1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, -1.0, 0.0],
            [-1.0, 1.0, 1.0, -1.0, 0.0],
        ])
        expected = torch.tensor([1.0, 1.0, 1.0, -1.0, 1.0])
        self.assertTrue(torch.equal(Sign[Average].aggregate(gradients), expected))

    def test_zero_votes_positive(self) -> None:
        """Zero is signed +1, matching sign(0) = +1."""
        gradients = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        self.assertEqual(Sign[Average].aggregate(gradients).tolist(), [1.0, 1.0])

    def test_magnitudes_are_ignored(self) -> None:
        """Only the sign of each worker gradient counts."""
        gradients = torch.tensor([[1e-9], [100.0]])
        self.assertEqual(Sign[Average].aggregate(gradients).tolist(), [1.0])

    def test_deterministic_ties(self) -> None:
        """A tied coordinate returns tie, defaulting to +1."""
        gradients = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
        self.assertEqual(Sign[Average].aggregate(gradients).tolist(), [1.0, 1.0])
        self.assertEqual(Sign[Average].aggregate(gradients, tie=-1).tolist(), [-1.0, -1.0])

    def test_coin_extremes_are_deterministic(self) -> None:
        """Coins 0 and 1 resolve ties deterministically."""
        gradients = torch.tensor([[1.0], [-1.0]])
        self.assertEqual(Sign[Average].aggregate(gradients, coin=0.0).item(), -1.0)
        self.assertEqual(Sign[Average].aggregate(gradients, coin=1.0).item(), 1.0)

    def test_coin_draws_at_the_tie(self) -> None:
        """The coin is sampled only on tied coordinates."""
        gradients = torch.tensor([[1.0] * 4000, [-1.0] * 4000])
        generator = torch.Generator().manual_seed(0)
        output = Sign[Average].aggregate(gradients, coin=Fraction(1, 4), generator=generator)
        positives = int((output > 0).sum())
        self.assertGreaterEqual(positives, 850)
        self.assertLessEqual(positives, 1150)

    def test_coin_is_reproducible_with_generator(self) -> None:
        """The same generator seed reproduces the same draws."""
        gradients = torch.tensor([[1.0] * 32, [-1.0] * 32])
        first = torch.Generator().manual_seed(7)
        second = torch.Generator().manual_seed(7)
        first_out = Sign[Average].aggregate(gradients, coin=Fraction(1, 2), generator=first)
        second_out = Sign[Average].aggregate(gradients, coin=Fraction(1, 2), generator=second)
        self.assertTrue(torch.equal(first_out, second_out))

    def test_preserves_dtype_and_writes_into_out(self) -> None:
        """The output keeps the input dtype and honors an out buffer."""
        grads = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
        out = torch.empty(2, dtype=torch.float64)
        result = Sign[Average].aggregate(grads, out=out)
        self.assertIs(result, out)
        self.assertEqual(result.dtype, torch.float64)
        self.assertEqual(result.tolist(), [1.0, 1.0])

    def test_accepts_a_sequence(self) -> None:
        """A sequence of per-worker gradients gives the same result as a tensor."""
        output = Sign[Average].aggregate([torch.tensor([-1.0]), torch.tensor([-2.0])])
        self.assertEqual(output.item(), -1.0)


class SignRuleDelegationTest(unittest.TestCase):
    """Test forwarding to the specific krum base rules."""

    def test_median_and_trimmed_collapse_to_average(self) -> None:
        """On signs, the median and trimmed mean agree with majority vote."""
        coin = Fraction(1, 3)
        for voters in range(2, 13):
            trim = {"f": (voters - 1) // 2}
            for total in range(voters + 1):
                expected = Sign[Average].expected(total, voters)
                self.assertEqual(Sign[Median].expected(total, voters), expected, (total, voters))
                self.assertEqual(Sign[TrimmedMean].expected(total, voters, **trim), expected, (total, voters))
                expected_coin = Sign[Average].expected(total, voters, coin=coin)
                self.assertEqual(Sign[Median].expected(total, voters, coin=coin), expected_coin, (total, voters))
                self.assertEqual(
                    Sign[TrimmedMean].expected(total, voters, coin=coin, **trim), expected_coin, (total, voters)
                )

    def test_trimmed_forwards_f(self) -> None:
        """The trimming budget is forwarded to TrimmedMean."""
        gradients = torch.tensor([[1.0], [1.0], [1.0], [-1.0], [-1.0]])
        self.assertEqual(Sign[TrimmedMean].aggregate(gradients, f=1).tolist(), [1.0])

    def test_multikrum_ties_and_collapse(self) -> None:
        """Binary MultiKrum follows the tie policy and matches majority on one coordinate."""
        gradients = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
        self.assertEqual(Sign[MultiKrum].aggregate(gradients, n=4, f=0, m=2).item(), 1.0)
        self.assertEqual(Sign[MultiKrum].aggregate(gradients, n=4, f=0, m=2, tie=-1).item(), -1.0)
        for n, f in ((7, 1), (9, 2)):
            m = n - 2 * f - 3
            for total in range(n + 1):
                self.assertEqual(
                    Sign[MultiKrum].expected(total, n, n=n, f=f, m=m),
                    Sign[Average].expected(total, n),
                    (total, n, f),
                )
                self.assertEqual(
                    Sign[MultiKrum].expected(total, n, coin=Fraction(1, 2), n=n, f=f, m=m),
                    Sign[Average].expected(total, n, coin=Fraction(1, 2)),
                    (total, n, f),
                )

    def test_medoid_selects_central_sign_vector(self) -> None:
        """The binary medoid returns the submitted sign vector closest to the others."""
        gradients = torch.tensor([[1.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
        self.assertEqual(Sign[Medoid].aggregate(gradients, n=3, f=1).tolist(), [1.0, 1.0])
        self.assertEqual(Sign[Medoid].expected(2, 3, n=3, f=1), 1)
        self.assertEqual(Sign[Medoid].expected(1, 3, n=3, f=1), -1)

    def test_aksel_ties_and_validation(self) -> None:
        """Binary AKSEL follows the tie policy and requires n > 2f."""
        gradients = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
        self.assertEqual(Sign[Aksel].aggregate(gradients, f=0).item(), 1.0)
        self.assertEqual(Sign[Aksel].aggregate(gradients, f=0, tie=-1).item(), -1.0)
        self.assertEqual(Sign[Aksel].expected(2, 4, f=0), 1)
        self.assertEqual(Sign[Aksel].expected(2, 4, f=0, coin=Fraction(1, 4)), Fraction(-1, 2))
        with self.assertRaises(ValueError):
            Sign[Aksel].aggregate(torch.ones(4, 1), f=2)

    def test_bulyan_signs_the_base_output(self) -> None:
        """The Bulyan variant signs Bulyan's mean on signs and forwards its config."""
        gradients = torch.tensor([
            [1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
        ])
        signs = torch.where(gradients >= 0, 1.0, -1.0)
        values = Bulyan.aggregate(signs, n=7, f=1, m=4)
        expected = torch.where(values > 0, 1.0, torch.where(values < 0, -1.0, 1.0))
        self.assertTrue(torch.equal(Sign[Bulyan].aggregate(gradients, n=7, f=1, m=4), expected))
        with self.assertRaises(ValueError):
            Sign[Bulyan].aggregate(torch.ones(5, 1), n=5, f=1)

    def test_geometric_median_signs_and_ties(self) -> None:
        """The geometric median variant signs the median and resolves symmetry."""
        positive = torch.tensor([[1.0], [1.0], [1.0], [-1.0]])
        self.assertEqual(Sign[GeometricMedian].aggregate(positive, n=4, f=0).item(), 1.0)
        symmetric = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
        self.assertEqual(Sign[GeometricMedian].aggregate(symmetric, n=4, f=0).item(), 1.0)
        self.assertEqual(Sign[GeometricMedian].aggregate(symmetric, n=4, f=0, tie=-1).item(), -1.0)
        self.assertEqual(Sign[GeometricMedian].expected(2, 4, n=4, f=0), 1)
        self.assertEqual(Sign[GeometricMedian].expected(2, 4, n=4, f=0, tie=-1), -1)


if __name__ == "__main__":
    unittest.main()
