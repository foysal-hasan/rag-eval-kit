"""Ranking metrics. `gains` maps a relevant id to its grade, which is above 0."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from math import fsum, log2, sqrt

from pydantic import BaseModel

ROUNDS = 1000


class Stat(BaseModel):
    """A mean with its 95% interval."""

    mean: float
    low: float
    high: float
    n: int


def recall_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    return len(set(ranked[:k]) & gains.keys()) / len(gains)


def precision_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Divides by k, so returning fewer than k results is not rewarded."""
    return len(set(ranked[:k]) & gains.keys()) / k


def reciprocal_rank(ranked: Sequence[str], gains: Mapping[str, float]) -> float:
    return next((1 / i for i, d in enumerate(ranked, 1) if d in gains), 0.0)


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """A repeated id earns nothing extra."""
    ideal = _dcg(sorted(gains.values(), reverse=True)[:k])
    return _dcg([gains.get(d, 0.0) for d in list(dict.fromkeys(ranked))[:k]]) / ideal if ideal else 0.0


def _dcg(values: Sequence[float]) -> float:
    return sum(g / log2(i + 1) for i, g in enumerate(values, 1))


def share(values: Sequence[float]) -> Stat:
    """For values from 0 to 1, with Wilson's interval. A bootstrap would claim certainty when all values are
    equal: three good answers out of three do not show that all answers are good."""
    n, z = len(values), 1.96
    mean = fsum(values) / n
    middle = (mean + z * z / (2 * n)) / (1 + z * z / n)
    reach = z * sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Stat(mean=mean, low=max(0.0, min(mean, middle - reach)), high=min(1.0, max(mean, middle + reach)), n=n)


def percent(value: float) -> str:
    """Never 100% for something that is less."""
    return f"{min(99, round(value * 100)) if value < 1 else 100}%"


def stat(values: Sequence[float]) -> Stat:
    """With a bootstrap interval, for values without fixed ends. `values` must not be empty. The same values
    always give the same interval."""
    n = len(values)
    center = fsum(values) / n
    if n < 2:
        return Stat(mean=center, low=center, high=center, n=n)
    rng = random.Random(0)  # noqa: S311
    means = sorted(fsum(rng.choices(values, k=n)) / n for _ in range(ROUNDS))
    return Stat(mean=center, low=means[int(ROUNDS * 0.025)], high=means[int(ROUNDS * 0.975) - 1], n=n)
