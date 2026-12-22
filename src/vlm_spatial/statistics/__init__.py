"""Question-weighted inference with correlated images and repeated seeds."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..data.spinbench import components as connected_components


def components(keys: Sequence[tuple[str, str]]) -> list[list[int]]:
    """Connect rows sharing an image or base ID, including transitive links.

    Return positions in lexical source-ID order for reproducible random draws.
    """
    order = sorted(range(len(keys)), key=keys.__getitem__)
    groups = connected_components(
        (("base", keys[i][0].partition("_")[0]), ("image", keys[i][1])) for i in order
    )
    return [[order[j] for j in group] for group in groups]


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


class GroupedBootstrap:
    """Reuse the same draws for all paired contrasts in an experiment."""

    def __init__(
        self, groups: Sequence[Sequence[int]], *, draws: int = 10_000, seed: int = 4542
    ):
        ordered = [i for g in groups for i in g]
        if (
            not groups
            or any(not g for g in groups)
            or sorted(ordered) != list(range(len(ordered)))
        ):
            raise ValueError(
                "Groups must partition the question positions exactly once"
            )
        if draws < 1 or seed < 0:
            raise ValueError("Expected a positive draw count and nonnegative seed")
        self.count = len(ordered)
        self.groups = len(groups)
        self.draws = draws
        self.seed = seed
        self._positions = np.array(ordered)
        sizes = np.array(list(map(len, groups)))
        self._starts = np.cumsum(sizes) - sizes
        self._index = np.random.default_rng(seed).integers(
            self.groups, size=(draws, self.groups)
        )
        self._denominator = sizes[self._index].sum(axis=1)

    def estimate(self, trials: ArrayLike) -> Interval:
        """Average within question, then resample entire groups with replacement."""
        scores = np.asarray(trials, dtype=float)
        if (
            scores.ndim != 2
            or scores.shape[0] != self.count
            or not scores.shape[1]
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Expected a complete question by seed matrix")
        means = scores.mean(axis=1)
        totals = np.add.reduceat(means[self._positions], self._starts)
        samples = totals[self._index].sum(axis=1) / self._denominator
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return Interval(float(means.mean()), float(lo), float(hi))

    def paired(self, first: ArrayLike, second: ArrayLike) -> Interval:
        left, right = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        if left.shape != right.shape:
            raise ValueError("Unmatched trial matrices")
        return self.estimate(left - right)
