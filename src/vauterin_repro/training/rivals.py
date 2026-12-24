"""Models that the claims of the analysis protocol compare, all with one element held out.

Every function returns predictions (mb) for the measured points of the held-out isotopes.
Nothing about any isotope of that element is used, also not of isotopes that only the paper's
selection of data contains.

Matched pair for the question whether a network helps: ``same_energies`` replaces the
measured value of every training point by the value of the network curve at the same energy.
Weights, features, target form, tuning, seeds and number of models stay the same.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import least_squares

from vauterin_repro.config.corrected import CorrectedGbdtConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation.protocol import isotope_folds
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.models import corrected_gbdt as cg, gbdt as paper_gbdt
from vauterin_repro.physics.branching import one_neutron_probability
from vauterin_repro.physics.gdr import (
    PUBLISHED,
    LorentzianModel,
    SystematicsCoefficients,
    gdr_systematics,
    photoabsorption_cross_section,
)
from vauterin_repro.training import nested

NINE = list(cg.FEATURES)
# widths of the smoother: in Z and N, and in units of the resonance energy
WIDTHS = tuple((zn, e) for zn in (2.0, 4.0, 8.0, 16.0) for e in (0.03, 0.06, 0.12))


def element(label: str) -> str:
    """'Sn' of 'Sn-120'."""
    return label.split("-")[0]


def outside(frame: pd.DataFrame, held: Sequence[str]) -> pd.DataFrame:
    """Rows of all elements that are not in ``held``."""
    return frame[~frame["label"].map(element).isin({element(x) for x in held})]


# --- trees on the ratio to the formula ------------------------------------------------------


def same_energies(
    direct: pd.DataFrame, points: pd.DataFrame, curves: pd.DataFrame
) -> pd.DataFrame:
    """``direct`` with every measured ratio replaced by the ratio of the network curve.

    ``points`` are the rows ``direct`` was made from; ``curves`` holds the ensemble mean
    (label, energy_mev, sigma_mb, phys_mb). The ratio is interpolated, not the cross section,
    because it is smooth at the threshold.
    """
    rows = points[points["phys_mb"] > 0].reset_index(drop=True)
    if not np.array_equal(rows["label"], direct["label"]):
        msg = "targets and points do not belong together"
        raise ValueError(msg)
    out = direct.copy()
    c = curves[curves["phys_mb"] > 0]
    by_label = {k: g.sort_values("energy_mev") for k, g in c.groupby("label")}
    for label, index in rows.groupby("label").groups.items():
        g = by_label[label]
        ratio = (g["sigma_mb"] / g["phys_mb"]).to_numpy()
        out.loc[index, "y"] = np.interp(rows.loc[index, "energy_mev"], g["energy_mev"], ratio)
    return out


def own_grid(targets: pd.DataFrame) -> pd.DataFrame:
    """Network curves on their own even grid and with their own weights, as a ratio."""
    out = targets[["label", *NINE, "y", "weight"]].copy()
    out["y"] = np.exp(out["y"])
    return out


def ratio_trees(
    points: pd.DataFrame, table: pd.DataFrame, held: Sequence[str],
    config: CorrectedGbdtConfig, fold: int, repeat: int,
) -> np.ndarray:  # fmt: skip
    """Tuned trees for sigma / formula, trained on ``table``; one model per repeat."""
    config = replace(config, seed=config.seed + 1000 * repeat)
    known = outside(points, held)
    use = outside(table, held)
    train = sorted(use["label"].unique())
    tables = nested.Tables(pd.DataFrame(), use, known, pd.DataFrame(), config)
    settings = nested.tune(tables, use, "ratio", train, fold + 100 * repeat)
    test = points[points["label"].isin(held)]
    factor = cg.predict(cg.train(use, settings, config), test[NINE].to_numpy())
    return test["phys_mb"].to_numpy() * np.clip(factor, 0.0, None)


# --- the published method -------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One setting of the trees for the tuned version of the published method."""

    max_depth: int
    min_child_weight: float
    eta: float
    trees: int
    subsample: float
    colsample_bytree: float


def candidates(ours: CorrectedGbdtConfig, paper: GbdtConfig) -> list[Candidate]:
    """The settings our trees choose from, and the published ones."""
    own = [
        Candidate(d, c, r, ours.max_trees, ours.subsample, ours.colsample_bytree)
        for d, c, r in ours.candidates
    ]
    published = Candidate(paper.max_depth, 1.0, paper.learning_rate, paper.n_estimators,
                          paper.subsample, paper.colsample_bytree)  # fmt: skip
    return [*own, published]


def _booster(
    data: xgb.DMatrix, c: Candidate, trees: int, reg_lambda: float, seed: int
) -> xgb.Booster:
    params = {
        "max_depth": c.max_depth, "min_child_weight": c.min_child_weight, "eta": c.eta,
        "subsample": c.subsample, "colsample_bytree": c.colsample_bytree, "lambda": reg_lambda,
        "objective": "reg:squarederror", "tree_method": "hist", "nthread": 1, "seed": seed,
    }  # fmt: skip
    return xgb.train(params, data, num_boost_round=trees)


def _matrix(table: pd.DataFrame) -> xgb.DMatrix:
    return xgb.DMatrix(
        table[FEATURE_COLUMNS].to_numpy(float), table["sigma_mb"].to_numpy(), nthread=1
    )


def published(
    table: pd.DataFrame, points: pd.DataFrame, held: Sequence[str],
    config: GbdtConfig, seed: int, columns: Sequence[str] = tuple(FEATURE_COLUMNS),
) -> np.ndarray:  # fmt: skip
    """The published second stage: its settings, its split 80/10/10, its early stopping."""
    use = outside(table, held)
    keys = use.drop_duplicates("label")
    isotopes = [(int(z), int(a)) for z, a in zip(keys["z"], keys["a"], strict=True)]
    split = paper_gbdt.split_isotopes(isotopes, config, config.seed + seed)
    train, stop = (paper_gbdt.rows_of(use, s) for s in (split.train, split.validation))
    model = paper_gbdt.make_model(config, config.seed + seed)
    columns = list(columns)
    model.fit(train[columns], train["sigma_mb"], verbose=False,
              eval_set=[(stop[columns], stop["sigma_mb"])])  # fmt: skip
    test = points[points["label"].isin(held)]
    return np.clip(model.predict(test[columns]), 0.0, None)


def published_tuned(
    table: pd.DataFrame, points: pd.DataFrame, held: Sequence[str],
    config: CorrectedGbdtConfig, options: Sequence[Candidate], fold: int, repeat: int,
) -> tuple[np.ndarray, Candidate]:  # fmt: skip
    """The published curves, features and target, with the tuning our trees get.

    Same inner folds, same measure (mean relative error on measured points of the inner
    held-out isotopes), same steps in the number of trees. The published settings are offered
    as well. The final model uses all training isotopes.
    """
    use = outside(table, held)
    known = outside(points, held)
    seed = config.seed + 1000 * repeat
    train = sorted(use["label"].unique())
    errors: dict[Candidate, list[float]] = {}
    for inner in isotope_folds(train, 1000 + fold + 100 * repeat, config.inner_folds):
        test = known[known["label"].isin(inner)].sort_values("label", kind="stable")
        if test.empty:
            continue
        fit_on = use[~use["label"].isin(inner)]
        data = _matrix(fit_on)
        x_test = test[FEATURE_COLUMNS].to_numpy(float)
        sigma, weight, peak = (test[c].to_numpy() for c in ("sigma_mb", "weight", "peak_mb"))
        starts = np.unique(test["label"], return_index=True)[1]
        total = np.add.reduceat(weight, starts)
        for c in options:
            steps = range(config.tree_step, c.trees + 1, config.tree_step)
            model = _booster(data, c, c.trees, config.reg_lambda, seed)
            staged = np.clip(cg.staged_predictions(model, x_test, steps), 0.0, None)
            square = np.add.reduceat(weight * ((staged - sigma) / peak) ** 2, starts, axis=1)
            for n, row in zip(steps, np.sqrt(square / total), strict=True):
                errors.setdefault(replace(c, trees=n), []).extend(row)
    best = min(errors, key=lambda c: float(np.mean(errors[c])))
    model = _booster(_matrix(use), best, best.trees, config.reg_lambda, seed)
    test = points[points["label"].isin(held)]
    return np.clip(cg.predict(model, test[FEATURE_COLUMNS].to_numpy(float)), 0.0, None), best


# --- simple rivals --------------------------------------------------------------------------


def _lorentzian(points: pd.DataFrame, k: SystematicsCoefficients) -> np.ndarray:
    out = np.zeros(len(points))
    energy = points["energy_mev"].to_numpy()
    for (z, n), index in points.groupby(["z", "n"]).indices.items():
        shape = gdr_systematics(int(z), int(z + n), 0.0, LorentzianModel.SLO, k)
        first = points.iloc[index[0]]
        out[index] = photoabsorption_cross_section(
            energy[index], shape, LorentzianModel.SLO
        ) * one_neutron_probability(energy[index], first["s_n"], first["s_2n"], int(z + n))
    return out


def fitted_lorentzian(points: pd.DataFrame, held: Sequence[str]) -> np.ndarray:
    """One Lorentzian per nucleus, its five global parameters fitted to the (gamma,n) points.

    No deformation and a constant width. The emission of a second neutron is described as in
    the physics formula; without it the comparison would only show that this factor is needed.
    The fit minimises the mean relative RMSE of the training isotopes, the measure all other
    models are tuned with. Squared errors would let a few light nuclei decide the result.
    """
    train = outside(points, held).sort_values("label", kind="stable").reset_index(drop=True)
    starts = np.unique(train["label"], return_index=True)[1]
    weight, sigma, peak = (train[c].to_numpy() for c in ("weight", "sigma_mb", "peak_mb"))
    total = np.add.reduceat(weight, starts)
    start = PUBLISHED[LorentzianModel.SLO]
    a13 = 120 ** (-1 / 3)

    def coefficients(x: np.ndarray) -> SystematicsCoefficients:
        # x: energy factor at A = 120, e2, width factor at 15 MeV, width_d, strength; the
        # original pairs (e1, e2) and (width_c, width_d) nearly cancel and hinder the solver
        e2, d = start.e2 * x[1], start.width_d * x[3]
        e1 = start.e1 * x[0] * np.sqrt((1 + e2 * a13) / (1 + start.e2 * a13))
        c = start.width_c * x[2] * 15 ** (start.width_d - d)
        return SystematicsCoefficients(e1, e2, c, d, start.total_strength * x[4])

    def root_error(x: np.ndarray) -> np.ndarray:
        guess = _lorentzian(train, coefficients(x))
        square = np.add.reduceat(weight * ((guess - sigma) / peak) ** 2, starts) / total
        # the solver squares this again: the sum is that of the relative RMSE
        return square**0.25

    best = least_squares(root_error, np.ones(5), bounds=(0.1, 5.0), ftol=1e-5).x
    test = points[points["label"].isin(held)].reset_index(drop=True)
    return _lorentzian(test, coefficients(best))


def _smooth(
    train: tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray, widths: tuple[float, float]
) -> np.ndarray:
    known, y, weight = train
    scale = np.array([widths[0], widths[0], widths[1]])
    a, b = x / scale, known / scale
    square = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    # subtracting the smallest distance avoids 0/0 far away from all training points
    kernel = np.exp(-0.5 * (square - square.min(axis=1, keepdims=True))) * weight
    return kernel @ y / kernel.sum(axis=1)


def smooth_ratio(
    points: pd.DataFrame, direct: pd.DataFrame, held: Sequence[str], fold: int, inner_folds: int
) -> np.ndarray:
    """Weighted mean of measured / formula over neighbours in Z, N and E / E_resonance."""
    axes = ["z", "n", "e_over_e_gdr"]
    known, use = outside(points, held), outside(direct, held)

    def arrays(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return t[axes].to_numpy(float), t["y"].to_numpy(), t["weight"].to_numpy()

    errors: dict[tuple[float, float], list[float]] = {w: [] for w in WIDTHS}
    for inner in isotope_folds(sorted(use["label"].unique()), 1000 + fold, inner_folds):
        fit_on = arrays(use[~use["label"].isin(inner)])
        test = known[known["label"].isin(inner)]
        for w in WIDTHS:
            guess = test["phys_mb"] * np.clip(_smooth(fit_on, test[axes].to_numpy(float), w), 0, None)  # fmt: skip
            square = test["weight"] * ((guess - test["sigma_mb"]) / test["peak_mb"]) ** 2
            by = test["label"]
            errors[w].extend(np.sqrt(square.groupby(by).sum() / test["weight"].groupby(by).sum()))
    best = min(errors, key=lambda w: float(np.mean(errors[w])))
    test = points[points["label"].isin(held)]
    factor = _smooth(arrays(use), test[axes].to_numpy(float), best)
    return test["phys_mb"].to_numpy() * np.clip(factor, 0.0, None)


def library_values(points: pd.DataFrame, curves: pd.DataFrame) -> np.ndarray:
    """(gamma,n) of one evaluated library at the points; missing isotopes give NaN."""
    ground = curves[curves["isomer"] == 0]
    by_nuclide = {k: g.sort_values("energy_mev") for k, g in ground.groupby(["z", "a"])}
    out = np.full(len(points), np.nan)
    energy = points["energy_mev"].to_numpy()
    for (z, a), index in points.groupby(["z", "a"]).indices.items():
        g = by_nuclide.get((int(z), int(a)))
        if g is not None:
            out[index] = np.interp(energy[index], g["energy_mev"], g["gamma_n_mb"], right=np.nan)
    return out
