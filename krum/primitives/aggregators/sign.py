"""Generic binary (one-bit) aggregation over any krum aggregation rule.

``Sign[F]`` applies the existing :class:`~krum.primitives.aggregators.Aggregator`
rule ``F`` to the coordinate-wise signs of the worker gradients, signs the
result, and resolves exact ties with a shared policy: a deterministic ``tie``
sign, or a :class:`Coin` drawn with probability ``q`` of returning ``+1``. On
the binary alphabet average, median and trimmed mean collapse to a count of
``+1`` votes, but each variant still delegates to the requested krum base rule.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar

from torch import (
    Generator,
    Tensor,
    float64,
    is_floating_point,
    ones,
    rand,
    stack,
    where,
)

from krum.primitives.aggregators import Aggregator


@dataclass(frozen=True)
class Coin:
    """Random tie policy returning ``+1`` with probability ``q``.

    Args:
        q: Probability of returning ``+1`` on a tied coordinate, in
            :math:`[0, 1]`.
    """

    q: Fraction | float

    def __post_init__(self) -> None:
        """Reject probabilities outside [0, 1]."""
        if not 0 <= self.q <= 1:
            msg = f"Invalid coin probability, got {self.q!r}, expected 0 <= q <= 1"
            raise ValueError(msg)


def _check(tie: int | Coin) -> None:
    """Validate the tie policy shared by every binary rule."""
    if isinstance(tie, Coin):
        return
    if tie not in (-1, 1):
        msg = f"Invalid tie convention, got {tie!r}, expected 1 or -1 or a Coin"
        raise ValueError(msg)


class Sign(Aggregator):
    r"""Apply a krum aggregation rule to the signs of the worker gradients.

    Parameterize :class:`Sign` by any existing
    :class:`~krum.primitives.aggregators.Aggregator` subclass::

        Sign[Average].aggregate(gradients)
        Sign[MultiKrum].aggregate(gradients, n=10, f=2)
        Sign[TrimmedMean].aggregate(gradients, f=2)

    The result is a sign vector, and an exactly tied coordinate is resolved by
    the ``tie`` policy: a deterministic ``1`` or ``-1``, or a :class:`Coin`.
    Each parameterization is cached, so ``Sign[Average] is Sign[Average]``.
    """

    base: ClassVar[type[Aggregator]]
    _variants: ClassVar[dict[type[Aggregator], type[Sign]]] = {}

    def __class_getitem__(cls, base: type[Aggregator]) -> type[Sign]:
        """Return the ``Sign`` variant bound to ``base``."""
        if not (isinstance(base, type) and issubclass(base, Aggregator)):
            msg = f"Expected an Aggregator subclass, got {base!r}"
            raise TypeError(msg)
        variant = cls._variants.get(base)
        if variant is None:
            variant = type(
                f"Sign[{base.__name__}]",
                (cls,),
                {"base": base, "__module__": cls.__module__},
            )
            cls._variants[base] = variant
        return variant

    @classmethod
    def _base(cls) -> type[Aggregator]:
        """Return the base rule, rejecting an unparameterized ``Sign``."""
        base = getattr(cls, "base", None)
        if base is None:
            msg = "Parameterize Sign by an Aggregator subclass, e.g. Sign[Average]"
            raise TypeError(msg)
        return base

    @classmethod
    def aggregate(
        cls,
        gradients: Sequence[Tensor] | Tensor,
        /,
        out: Tensor | None = None,
        *,
        tie: int | Coin = 1,
        generator: Generator | None = None,
        **specialized: Any,
    ) -> Tensor:
        r"""Return the sign chosen per coordinate, resolving ties by policy.

        Args:
            gradients: Sequence of 1-D tensors containing one gradient per
                worker, or a pre-stacked 2-D tensor of shape :math:`(n, d)`.
                Magnitudes are ignored; already signed inputs are valid.
            out: Optional pre-allocated tensor of shape :math:`(d,)` to write
                the result into and return. It must have the input ``dtype``
                and ``device``.
            tie: Tie policy for an exactly tied coordinate: deterministic
                ``1`` (the default, matching ``sign(0) = +1``), deterministic
                ``-1``, or :class:`Coin` for a random draw.
            generator: Optional generator used for a :class:`Coin` draw. It
                must live on the input device.
            **specialized: Keyword-only arguments forwarded to the base rule,
                such as :math:`f` for the trimmed mean.

        Returns:
            Sign vector of shape ``(d,)`` with the input ``dtype`` and
            ``device``.

        Raises:
            TypeError: If the gradients do not use a floating-point dtype, or
                if ``Sign`` is not parameterized by an
                :class:`~krum.primitives.aggregators.Aggregator` subclass.
            ValueError: If the tie policy is invalid, or if the input is empty
                or not a batch of gradients.
        """
        _check(tie)
        base = cls._base()
        if not isinstance(gradients, Tensor):
            items = list(gradients)
            if not items:
                msg = "Expected a nonempty batch of worker gradients of shape (n, d)"
                raise ValueError(msg)
            gradients = stack(items)
        if gradients.ndim != 2 or gradients.shape[0] == 0:
            msg = "Expected a nonempty batch of worker gradients of shape (n, d)"
            raise ValueError(msg)
        if not is_floating_point(gradients):
            raise TypeError("Expected worker gradients to use a floating-point dtype")

        signs = where(gradients >= 0, gradients.new_tensor(1), gradients.new_tensor(-1))
        values = base.aggregate(signs, **specialized)
        held = values > 0
        tied = values == 0
        if isinstance(tie, Coin):
            draw = rand(tied.shape, generator=generator, device=values.device) < float(tie.q)
            held = where(tied, draw, held)
        elif tie == 1:
            held = held | tied
        return where(held, signs.new_tensor(1), signs.new_tensor(-1), out=out)

    @classmethod
    def expected(
        cls,
        total: int,
        voters: int,
        *,
        tie: int | Coin = 1,
        **specialized: Any,
    ) -> Fraction:
        r"""Return the expectation of the sign at ``total`` +1 votes out of ``voters``.

        This is the analysis path: it answers in exact fractions instead of
        drawing, so the worst-case damage can be computed without sampling.

        Args:
            total: Number of ``+1`` votes in the column, from ``0`` to
                ``voters``.
            voters: Total number of workers voting in the column.
            tie: Tie policy for an exactly tied coordinate: deterministic
                ``1`` (the default), deterministic ``-1``, or :class:`Coin`
                for expected sign :math:`2q - 1`.
            **specialized: Keyword-only arguments forwarded to the base rule.

        Returns:
            Expected sign of the coordinate, as an exact :class:`~fractions.Fraction`.

        Raises:
            TypeError: If ``Sign`` is not parameterized by an
                :class:`~krum.primitives.aggregators.Aggregator` subclass.
            ValueError: If the tie policy is invalid, or if ``total`` is not
                between ``0`` and ``voters``.
        """
        _check(tie)
        cls._base()
        value = cls._value(total, voters, **specialized)
        if value > 0:
            return Fraction(1)
        if value < 0:
            return Fraction(-1)
        if isinstance(tie, Coin):
            return 2 * Fraction(tie.q) - 1
        return Fraction(tie)

    @classmethod
    def _value(cls, total: int, voters: int, **specialized: Any) -> float:
        """Return the base rule's real output on a column with ``total`` +1 votes."""
        if voters < 1 or not 0 <= total <= voters:
            msg = f"Invalid vote count, got {total!r} out of {voters!r}"
            raise ValueError(msg)
        signs = ones(voters, 1, dtype=float64)
        signs[total:] = -1
        return float(cls._base().aggregate(signs, **specialized)[0])
