"""Decide the claims of the analysis protocol from paired differences between two models.

A difference is score(first) - score(second) per isotope; below zero the first is better.
Whole elements are resampled, because isotopes of one element resemble each other.
"""

from collections.abc import Sequence

import numpy as np

HOLDS, OPEN, CONTRADICTED = "holds", "not shown", "contradicted"


def element_interval(
    values: Sequence[float], labels: Sequence[str], level: float, draws: int, seed: int
) -> tuple[float, float, float]:
    """Median of ``values`` and its interval from resampled elements (labels like 'Sn-120')."""
    v = np.asarray(values, float)
    if not np.isfinite(v).all():
        msg = "missing scores: all models must be scored on the same isotopes"
        raise ValueError(msg)
    elements, member = np.unique([x.split("-")[0] for x in labels], return_inverse=True)
    n = len(elements)
    order = np.argsort(v)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    running = np.cumsum(counts[:, member[order]], axis=1)
    total = running[:, -1]
    # the median of the resampled values is the mean of the two middle ranks
    middle = [
        np.argmax(running > rank[:, None], axis=1) for rank in ((total - 1) // 2, total // 2)
    ]
    medians = (v[order][middle[0]] + v[order][middle[1]]) / 2
    low, high = np.quantile(medians, [(1 - level) / 2, (1 + level) / 2])
    return float(np.median(v)), float(low), float(high)


def decide(rule: str, low: float, high: float, margin: float = 0.0) -> str:
    """Verdict on one comparison from its interval."""
    if rule == "better":
        return HOLDS if high < 0 else CONTRADICTED if low > 0 else OPEN
    if rule == "no_useful_gain":
        return HOLDS if low > -margin else CONTRADICTED if high < -margin else OPEN
    msg = f"rule '{rule}' is not decided by an interval"
    raise ValueError(msg)


def combine(verdicts: Sequence[str]) -> str:
    """A claim holds only if every part holds; one contradicted part contradicts it."""
    if not verdicts:
        msg = "a claim needs at least one comparison"
        raise ValueError(msg)
    if CONTRADICTED in verdicts:
        return CONTRADICTED
    return HOLDS if all(v == HOLDS for v in verdicts) else OPEN
