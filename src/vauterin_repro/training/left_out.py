"""Scores on data that a fit has not seen, for one isotope at a time.

Whole data sets are left out, because points of one experiment share its errors. For an
isotope with a single data set, contiguous energy blocks are left out instead. That is an
easier test (the scale of the experiment is known), so the two cases are reported apart.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vauterin_repro.config.corrected import CorrectedPinnConfig
from vauterin_repro.config.models import PinnConfig
from vauterin_repro.models.corrected_pinn import CorrectedProblem, point_weights
from vauterin_repro.models.pinn import IsotopeProblem
from vauterin_repro.training import pinn_batched
from vauterin_repro.training.corrected_fit import best_fit_draw, fit, groups, pick_device, subset

MAX_FOLDS = 5
MIN_TRAINING_POINTS = 5
Curve = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class LeftOut:
    """One fit with part of an isotope's data left out."""

    problem: CorrectedProblem  # all data of the isotope
    fold: int
    test: np.ndarray  # mask of the points left out

    @property
    def training(self) -> CorrectedProblem:
        """What the fit may see."""
        return subset(self.problem, ~self.test)


def left_out_folds(problem: CorrectedProblem, block_mev: float) -> list[LeftOut]:
    """At most five folds; every point is left out at most once.

    Groups are dealt out in order of their size, so that folds have similar sizes. Folds
    that would leave fewer than five points for training are skipped.
    """
    index = np.unique(groups(problem, block_mev), return_inverse=True)[1]
    sizes = np.bincount(index)
    n_folds = min(MAX_FOLDS, len(sizes))
    fold_of = np.empty(len(sizes), int)
    load = np.zeros(n_folds)
    for g in np.argsort(-sizes, kind="stable"):
        fold_of[g] = np.argmin(load)
        load[fold_of[g]] += sizes[g]
    folds = [LeftOut(problem, k, fold_of[index] == k) for k in range(n_folds)]
    return [f for f in folds if (~f.test).sum() >= MIN_TRAINING_POINTS and f.test.any()]


def region(energy: np.ndarray, s_n: float, s_2n: float) -> np.ndarray:
    """``threshold`` (up to S_n + 2 MeV), ``above_s2n`` or ``peak`` (between the two)."""
    names = np.where(energy <= s_n + 2.0, "threshold", "peak").astype(object)
    names[energy > s_2n] = "above_s2n"
    return names


def score_points(
    folds: Sequence[LeftOut],
    curves: Sequence[Curve],
    s_2n: dict[str, float],
    config: CorrectedPinnConfig,
    model: str,
) -> pd.DataFrame:
    """One row per left-out point: measurement, prediction, weight and log score.

    ``nll`` is the Student-t negative log density. The uncertainty includes the scale of the
    unseen experiment, so a model is not punished for an unknown normalisation.
    """
    parts = []
    for item, curve in zip(folds, curves, strict=True):
        p, t = item.problem, item.test
        prediction = curve(p.energy_mev[t])
        top = np.array([np.abs(p.sigma_mb[p.dataset == k]).max() for k in range(p.n_datasets)])
        error = np.sqrt(
            p.d_sigma_mb[t] ** 2
            + (config.error_floor * top[p.dataset[t]]) ** 2
            + (p.norm_sd[p.dataset[t]] * p.phys_mb[t]) ** 2
        )
        r = (p.sigma_mb[t] - prediction) / error
        nu = config.t_dof
        weight = point_weights(p.energy_mev, p.dataset, config.point_spacing_mev)[t]
        parts.append(
            pd.DataFrame(
                {
                    "model": model, "label": p.label, "a": p.a, "fold": item.fold,
                    "n_datasets": p.n_datasets, "energy_mev": p.energy_mev[t],
                    "region": region(p.energy_mev[t], p.s_n, s_2n[p.label]),
                    "sigma_mb": p.sigma_mb[t], "prediction_mb": prediction, "weight": weight,
                    "peak_mb": np.quantile(p.sigma_mb, 0.98),
                    "nll": np.log(error) + (nu + 1) / 2 * np.log1p(r**2 / nu),
                }
            )
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def per_isotope(points: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Weighted RMSE relative to the isotope's peak, and mean log score, per isotope."""
    work = points.assign(
        square=points["weight"]
        * ((points["prediction_mb"] - points["sigma_mb"]) / points["peak_mb"]) ** 2,
        score=points["weight"] * points["nll"],
    )
    total = work.groupby(["model", "label", "n_datasets", *by])[
        ["square", "score", "weight"]
    ].sum()
    return pd.DataFrame(
        {
            "relative_rmse": np.sqrt(total["square"] / total["weight"]),
            "nll": total["score"] / total["weight"],
        }
    ).reset_index()


def corrected_curves(folds: Sequence[LeftOut], config: CorrectedPinnConfig) -> list[Curve]:
    """Best fits of the corrected network to the training part of each fold."""
    problems = [f.training for f in folds]
    return [f.predict for f in fit(problems, [best_fit_draw(p, config) for p in problems], config)]


def paper_curves(folds: Sequence[LeftOut], config: PinnConfig, device: str) -> list[Curve]:
    """The paper's PINN, with all its rules, fitted to the same training parts."""
    problems = []
    for item in folds:
        t = item.training
        keep = t.sigma_mb > 0  # the paper removes the others
        problems.append(
            IsotopeProblem.build(
                t.label, t.z, t.a, t.s_n, t.energy_mev[keep], t.sigma_mb[keep], config
            )
        )
    curves: list[Curve] = []
    for first in range(0, len(problems), 150):
        for f in pinn_batched.fit_all_batched(
            problems[first : first + 150], config, pick_device(device)
        ):
            grid, sigma = f.curve["energy_mev"].to_numpy(), f.curve["sigma_mb"].to_numpy()
            curves.append(lambda e, grid=grid, sigma=sigma: np.interp(e, grid, sigma))
    return curves
