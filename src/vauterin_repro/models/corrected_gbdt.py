"""Corrected second stage: boosted trees for ln(sigma / sigma_phys).

Differences from the paper:

* The target is the *correction* to the physics baseline. Where the trees know nothing they
  return a value near the average correction, so a prediction far from the data falls back
  towards physics instead of towards the curve of some training nucleus.
* Targets exist only where the isotope was measured (S_n and above). There are no zeros
  below threshold to learn and no extrapolated tails.
* Each target is weighted by the spread of the PINN ensemble, and each isotope has the same
  total weight.
* Nine features with a clear meaning instead of 34 that repeat each other.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from vauterin_repro.config.corrected import CorrectedGbdtConfig
from vauterin_repro.physics.baseline import REFITTED
from vauterin_repro.physics.gdr import SystematicsCoefficients, mean_gdr_energy

FEATURES = (
    "z", "n", "s_n", "s_2n", "s_p", "beta2", "e_minus_s_n", "e_minus_s_2n", "e_over_e_gdr",
)  # fmt: skip


@dataclass(frozen=True)
class Settings:
    """Tuned settings."""

    max_depth: int
    min_child_weight: float
    learning_rate: float
    n_trees: int


def feature_matrix(
    energy: np.ndarray, nuclide: pd.Series, coefficients: SystematicsCoefficients = REFITTED
) -> np.ndarray:
    """(n, 9) features at photon energies of one nuclide (a row of ``baseline_inputs``)."""
    z, a = int(nuclide["z"]), int(nuclide["a"])
    fixed = [z, a - z, *(float(nuclide[k]) for k in ("s_n", "s_2n", "s_p", "beta2"))]
    e = np.asarray(energy, float)
    resonance = mean_gdr_energy(z, a, coefficients=coefficients)
    moving = [e - nuclide["s_n"], e - nuclide["s_2n"], e / resonance]
    return np.column_stack([np.tile(fixed, (len(e), 1)), *moving])


def build_targets(
    ensemble: pd.DataFrame,
    points: pd.DataFrame,
    nuclides: pd.DataFrame,
    config: CorrectedGbdtConfig,
    coefficients: SystematicsCoefficients = REFITTED,
) -> pd.DataFrame:
    """Training table: one row per isotope and energy inside the measured range.

    Columns: label, the features, ``y`` (ensemble mean of the log-ratio), ``weight`` and
    ``y0 ... y<M-1>`` (the members).
    """
    limits = points.groupby("label")["energy_mev"].agg(["min", "max"])
    rows = nuclides.set_index(["z", "a"], drop=False)
    parts = []
    for (z, a, label), group in ensemble.groupby(["z", "a", "label"]):
        low, high = limits.loc[label]
        wide = group.pivot(index="energy_mev", columns="member", values="sigma_mb")
        phys = group.drop_duplicates("energy_mev").set_index("energy_mev")["phys_mb"]
        every = max(1, round(config.target_step_mev / np.diff(wide.index[:2]).item()))
        inside = wide[(wide.index >= low) & (wide.index <= high)].iloc[::every]
        if inside.empty:
            continue
        y = np.log(inside.to_numpy() / phys.loc[inside.index].to_numpy()[:, None])
        weight = 1.0 / (y.var(axis=1, ddof=1) + config.target_floor**2)
        part = pd.DataFrame(
            feature_matrix(inside.index.to_numpy(), rows.loc[(z, a)], coefficients),
            columns=FEATURES,
        )
        part.insert(0, "label", label)
        part["y"], part["weight"] = y.mean(axis=1), weight / weight.sum()
        members = pd.DataFrame(y, columns=[f"y{m}" for m in range(y.shape[1])])
        parts.append(pd.concat([part, members], axis=1))
    return pd.concat(parts, ignore_index=True)


def train(
    table: pd.DataFrame,
    settings: Settings,
    config: CorrectedGbdtConfig,
    *,
    target: str = "y",
    isotope_weight: pd.Series | None = None,
    seed: int = 0,
) -> xgb.Booster:
    """Boosted trees on ``table``; ``isotope_weight`` (by label) multiplies the weights."""
    weight = table["weight"].to_numpy()
    if isotope_weight is not None:
        weight = weight * table["label"].map(isotope_weight).fillna(0.0).to_numpy()
    keep = weight > 0
    # the mean weight is set to 1, which gives min_child_weight and reg_lambda a fixed meaning
    weight = weight[keep] / weight[keep].mean()
    data = xgb.DMatrix(
        table.loc[keep, list(FEATURES)].to_numpy(),
        table.loc[keep, target],
        weight=weight,
        nthread=config.n_jobs,
    )
    params = {
        "max_depth": settings.max_depth,
        "min_child_weight": settings.min_child_weight,
        "eta": settings.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "lambda": config.reg_lambda,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "nthread": config.n_jobs,
        "seed": config.seed + seed,
    }
    return xgb.train(params, data, num_boost_round=settings.n_trees)


def predict(model: xgb.Booster, features: np.ndarray) -> np.ndarray:
    """Model output, by default ln(sigma / sigma_phys)."""
    return model.predict(xgb.DMatrix(features, nthread=1))


def staged_predictions(
    model: xgb.Booster, features: np.ndarray, steps: Sequence[int]
) -> np.ndarray:
    """(len(steps), n) outputs after the first 25, 50, ... trees."""
    data = xgb.DMatrix(features, nthread=1)
    return np.array([model.predict(data, iteration_range=(0, n)) for n in steps])


def bootstrap_weights(labels: Sequence[str], rng: np.random.Generator) -> pd.Series:
    """How often each isotope occurs in a resample of whole isotopes."""
    names = sorted(set(labels))
    counts = rng.multinomial(len(names), np.full(len(names), 1 / len(names)))
    return pd.Series(counts, index=names, dtype=float)
