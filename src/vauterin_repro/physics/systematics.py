"""Fit the global resonance formula again, with or without one element.

The formula of ``physics/gdr.py`` has five coefficients. Its authors obtained them "by the
least-square fitting the recommended experimental GDR parameters in spherical and deformed
nuclei in the ranges 150<A<190 and 220<A<253" (RIPL-4, readme of the table of systematics).
That table contains most nuclei used here. To test a prediction for an element, its rows must
be absent from the fit.

What the readme leaves open is a field of ``Recipe``. The defaults were chosen by comparing
coefficients with the published ones, before any (gamma,n) score was computed with them.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from vauterin_repro.physics.constants import ALPHA2_PER_BETA2, DANOS_INTERCEPT, DANOS_SLOPE
from vauterin_repro.physics.gdr import PUBLISHED, LorentzianModel, SystematicsCoefficients

START = PUBLISHED[LorentzianModel.SMLO]
DEFORMED_RANGES = ((150, 190), (220, 253))  # open intervals of A
# errors below the rounding of the table would give a single nucleus unlimited weight
SMALLEST_ERROR_MEV = 0.01
SMALLEST_ERROR_STRENGTH = 0.003


@dataclass(frozen=True)
class Recipe:
    """Choices the readme does not settle."""

    natural: bool = True  # also use entries of natural elements
    a_min: float = 20.0  # lighter nuclei have no single resonance peak
    two_peaks_everywhere: bool = False  # False: two-peak fits only in DEFORMED_RANGES
    width_on_formula: bool = True  # widths against formula energies, not measured ones


def mean_energy(e1: float, e2: float, z: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The formula for the mean resonance energy, for arrays and non-integer masses."""
    a13 = a ** (-1 / 3)
    return e1 * np.sqrt(4 * (a - z) * z / a**2) * a13 / np.sqrt(1 + e2 * a13)


def _selected(table: pd.DataFrame, recipe: Recipe, without_z: int | None) -> pd.DataFrame:
    a, two = table["mass"], table["e2"].notna()
    keep = a >= recipe.a_min
    if not recipe.natural:
        keep &= table["a"] > 0
    if not recipe.two_peaks_everywhere:
        deformed = pd.Series(False, index=table.index)
        for low, high in DEFORMED_RANGES:
            deformed |= (a > low) & (a < high)
        keep &= ~two | deformed
    if without_z is not None:
        keep &= table["z"] != without_z
    return table[keep]


def _component_energies(
    mean: np.ndarray, t: pd.DataFrame, beta2: Mapping[tuple[int, int], float]
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and higher resonance energy from the formula and the deformation."""
    beta = np.array(
        [beta2.get((int(z), round(a)), 0.0) for z, a in zip(t["z"], t["mass"], strict=True)]
    )
    alpha = ALPHA2_PER_BETA2 * beta
    ratio = DANOS_SLOPE * (1 + alpha) / (1 - alpha / 2) + DANOS_INTERCEPT
    along = 3 * mean / (1 + 2 * ratio)
    return np.minimum(along, ratio * along), np.maximum(along, ratio * along)


def fit(
    table: pd.DataFrame,
    beta2: Mapping[tuple[int, int], float],
    without_z: int | None = None,
    recipe: Recipe | None = None,
) -> SystematicsCoefficients:
    """Coefficients from ``sources.ripl.read_resonances``; element ``without_z`` is not used."""
    recipe = recipe or Recipe()
    t = _selected(table, recipe, without_z)
    two = t["e2"].notna().to_numpy()
    z, a = t["z"].to_numpy(float), t["mass"].to_numpy(float)
    c = {k: t[k].to_numpy(float) for k in t.columns if k not in {"z", "a", "mass"}}
    # mean energy of two peaks: weighted by their strengths
    energy, error = c["e1"].copy(), c["d_e1"].copy()
    energy[two] = ((c["e1"] * c["s1"] + c["e2"] * c["s2"]) / c["s"])[two]
    error[two] = (np.hypot(c["d_e1"] * c["s1"], c["d_e2"] * c["s2"]) / c["s"])[two]
    error = np.maximum(error, SMALLEST_ERROR_MEV)
    e1, e2 = least_squares(
        lambda p: (mean_energy(p[0], p[1], z, a) - energy) / error,
        [START.e1, START.e2],
        x_scale=[100, 10],
    ).x
    low, high = c["e1"], c["e2"]
    if recipe.width_on_formula:
        mean = mean_energy(e1, e2, z, a)
        lower, high = _component_energies(mean, t, beta2)
        low = np.where(two, lower, mean)
    at = np.concatenate([low, high[two]])
    width = np.concatenate([c["w1"], c["w2"][two]])
    error = np.maximum(np.concatenate([c["d_w1"], c["d_w2"][two]]), SMALLEST_ERROR_MEV)
    width_c, width_d = least_squares(
        lambda p: (p[0] * at ** p[1] - width) / error, [START.width_c, START.width_d]
    ).x
    weight = 1 / np.maximum(c["d_s"], SMALLEST_ERROR_STRENGTH) ** 2
    strength = np.average(c["s"], weights=weight)
    return SystematicsCoefficients(*map(float, (e1, e2, width_c, width_d, strength)))
