"""From the paper to the corrected version one step at a time, and back by one step.

Every variant is one combination of five choices (``Variant``). ``ADDED`` puts the
corrections in one after the other; ``REMOVED`` takes a single one out of the complete
version, because the effect of a step depends on the steps before it. All variants predict
the same measured points of held-out isotopes. Each uses one model per fold; averaging over
an ensemble is the last step and comes from the main evaluation.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger as log

from vauterin_repro.config.corrected import CorrectedGbdtConfig, CorrectedPinnConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation.protocol import isotope_folds
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.models import corrected_gbdt as cg, gbdt as paper_gbdt
from vauterin_repro.models.corrected_pinn import CorrectedProblem, Draw

PAPER, CORRECTED = "paper", "corrected"
# a logarithm needs a positive curve; the paper's network can return 0
SMALLEST_RATIO = 0.01


@dataclass(frozen=True)
class Variant:
    """One combination of choices."""

    name: str
    curves: str  # key of the table of first-stage curves
    measured_only: bool  # targets inside the measured range, weighted; else the whole grid
    all_features: bool  # the paper's 34 features; else the nine
    ratio: bool  # target ln(sigma / sigma_phys); else sigma
    tuned: bool  # settings from inner folds; else the paper's


ADDED = (
    Variant("+ data", "paper network", False, True, False, False),
    Variant("+ physics", "equal weights", False, True, False, False),
    Variant("+ likelihood", "corrected", False, True, False, False),
    Variant("+ targets", "corrected", True, True, False, False),
    Variant("+ features", "corrected", True, False, True, False),
    Variant("+ tuning", "corrected", True, False, True, True),
)
FULL = ADDED[-1]
REMOVED = (
    Variant("- data", "corrected, paper's data", True, False, True, True),
    Variant("- likelihood", "equal weights", True, False, True, True),
    Variant("- first stage", "paper network", True, False, True, True),
    Variant("- targets", "corrected", False, False, True, True),
    Variant("- nine features", "corrected", True, True, True, True),
    Variant("- physics as target", "corrected", True, False, False, True),
)


def equal_weights(
    problem: CorrectedProblem, config: CorrectedPinnConfig
) -> tuple[CorrectedProblem, Draw]:
    """The corrected network with the paper's view of the data: every point counts the same.

    Uncertainties are 10 % of the largest value for all points, and there are no scale
    factors. Together with ``gaussian`` the data term is a mean squared error.
    """
    n = len(problem.energy_mev)
    plain = replace(
        problem,
        d_sigma_mb=np.full(n, 0.1 * np.abs(problem.sigma_mb).max()),
        dataset=np.zeros(n, int),
        norm_sd=np.array([1e-3]),
    )
    return plain, Draw(np.ones(n), np.zeros(1), 0.0, np.zeros(len(problem.grid_mev)))


def gaussian(config: CorrectedPinnConfig) -> CorrectedPinnConfig:
    """Settings that turn the Student-t errors into normal ones."""
    return replace(config, t_dof=1e4, error_floor=0.0)


@dataclass(frozen=True)
class Inputs:
    """Tables shared by all variants. Both feature sets are columns of the two tables."""

    curves: dict[str, pd.DataFrame]  # label, energy_mev, sigma_mb, spread, phys_mb, features
    limits: pd.DataFrame  # measured range: index label, columns min and max
    points: pd.DataFrame  # evaluation points with both feature sets
    gbdt: CorrectedGbdtConfig
    paper: GbdtConfig


def known_labels(table: pd.DataFrame, held: Sequence[str]) -> list[str]:
    """Isotopes of ``table`` that may be used: none of an element that is held out.

    The paper's selection has isotopes that are not scored; removing ``held`` is not enough.
    """
    elements = {x.split("-")[0] for x in held}
    return sorted(x for x in set(table["label"]) if x.split("-")[0] not in elements)


def columns_of(variant: Variant) -> list[str]:
    """Input columns of the trees."""
    return list(FEATURE_COLUMNS) if variant.all_features else list(cg.FEATURES)


def training_rows(inputs: Inputs, variant: Variant) -> pd.DataFrame:
    """Rows of all isotopes with ``y`` and ``weight``; the caller removes held-out isotopes."""
    rows = inputs.curves[variant.curves]
    if variant.measured_only:
        limits = inputs.limits.reindex(rows["label"])
        energy = rows["energy_mev"].to_numpy()
        step = inputs.gbdt.target_step_mev
        on_step = np.isclose(energy / step, np.round(energy / step), atol=1e-6)
        inside = (energy >= limits["min"].to_numpy()) & (energy <= limits["max"].to_numpy())
        rows = rows[inside & on_step & (rows["phys_mb"].to_numpy() > 0)]
    elif variant.ratio:
        rows = rows[rows["phys_mb"] > 0]
    rows = rows.copy()
    if variant.ratio:
        ratio = rows["sigma_mb"] / rows["phys_mb"]
        rows["y"] = np.log(ratio.clip(lower=SMALLEST_RATIO))
    else:
        rows["y"] = rows["sigma_mb"]
    rows["weight"] = 1.0
    if variant.measured_only:
        weight = 1.0 / (rows["spread"] ** 2 + inputs.gbdt.target_floor**2)
        rows["weight"] = weight / weight.groupby(rows["label"]).transform("sum")
    return rows


def _to_sigma(raw: np.ndarray, phys: np.ndarray, variant: Variant) -> np.ndarray:
    return phys * np.exp(raw) if variant.ratio else np.clip(raw, 0.0, None)


def _booster(
    table: pd.DataFrame, columns: Sequence[str], settings: cg.Settings, cfg: CorrectedGbdtConfig
) -> xgb.Booster:
    weight = table["weight"].to_numpy()
    data = xgb.DMatrix(
        table[columns].to_numpy(float), table["y"], weight=weight / weight.mean(), nthread=1
    )
    params = {
        "max_depth": settings.max_depth, "min_child_weight": settings.min_child_weight,
        "eta": settings.learning_rate, "subsample": cfg.subsample,
        "colsample_bytree": cfg.colsample_bytree, "lambda": cfg.reg_lambda,
        "objective": "reg:squarederror", "tree_method": "hist", "nthread": 1, "seed": cfg.seed,
    }  # fmt: skip
    return xgb.train(params, data, num_boost_round=settings.n_trees)


def tuned_prediction(
    inputs: Inputs, variant: Variant, table: pd.DataFrame, held: Sequence[str], seed: int
) -> np.ndarray:
    """Settings from inner folds of the training isotopes, then one model (mb)."""
    cfg, columns = inputs.gbdt, columns_of(variant)
    train = known_labels(table, held)
    main = inputs.points[inputs.points["set"] == inputs.points["set"].iloc[0]]
    steps = range(cfg.tree_step, cfg.max_trees + 1, cfg.tree_step)
    errors: dict[cg.Settings, list[float]] = {}
    for inner in isotope_folds(train, 1000 + seed, cfg.inner_folds):
        fit_on = table[table["label"].isin(set(train) - set(inner))]
        test = main[main["label"].isin(inner)]
        if test.empty:
            continue
        x, phys = test[columns].to_numpy(float), test["phys_mb"].to_numpy()
        for depth, child, rate in cfg.candidates:
            model = _booster(fit_on, columns, cg.Settings(depth, child, rate, cfg.max_trees), cfg)
            for n, raw in zip(steps, cg.staged_predictions(model, x, steps), strict=True):
                difference = (_to_sigma(raw, phys, variant) - test["sigma_mb"]) / test["peak_mb"]
                square = (test["weight"] * difference**2).groupby(test["label"]).sum()
                total = test["weight"].groupby(test["label"]).sum()
                key = cg.Settings(depth, child, rate, n)
                errors.setdefault(key, []).extend(np.sqrt(square / total))
    best = min(errors, key=lambda s: float(np.mean(errors[s])))
    model = _booster(table[table["label"].isin(train)], columns, best, cfg)
    test = inputs.points[inputs.points["label"].isin(held)]
    raw = cg.predict(model, test[columns].to_numpy(float))
    return _to_sigma(raw, test["phys_mb"].to_numpy(), variant)


def paper_prediction(
    inputs: Inputs, variant: Variant, table: pd.DataFrame, held: Sequence[str], seed: int
) -> np.ndarray:
    """The paper's settings, split and early stopping (mb)."""
    cfg, columns = inputs.paper, columns_of(variant)
    keys = table.drop_duplicates("label")
    known = set(known_labels(table, held))
    isotopes = [
        (int(z), int(a))
        for z, a, name in zip(keys["z"], keys["a"], keys["label"], strict=True)
        if name in known
    ]
    split = paper_gbdt.split_isotopes(isotopes, cfg, cfg.seed + seed)
    train = paper_gbdt.rows_of(table, split.train)
    stop = paper_gbdt.rows_of(table, split.validation)
    model = paper_gbdt.make_model(cfg, cfg.seed + seed, early_stopping=len(stop) > 0)
    model.fit(
        train[columns], train["y"], sample_weight=train["weight"] / train["weight"].mean(),
        eval_set=[(stop[columns], stop["y"])] if len(stop) else None, verbose=False,
    )  # fmt: skip
    test = inputs.points[inputs.points["label"].isin(held)]
    raw = model.get_booster().inplace_predict(test[columns].to_numpy(float),
                                              iteration_range=(0, _rounds(model)))  # fmt: skip
    return _to_sigma(np.asarray(raw), test["phys_mb"].to_numpy(), variant)


def _rounds(model: xgb.XGBRegressor) -> int:
    best = getattr(model, "best_iteration", None)
    return model.get_booster().num_boosted_rounds() if best is None else best + 1


_INPUTS: Inputs | None = None


def _start_worker(inputs: Inputs) -> None:
    global _INPUTS
    _INPUTS = inputs


def _job(variant: Variant, held: list[str], seed: int) -> np.ndarray:
    if _INPUTS is None:
        msg = "worker was not initialised"
        raise RuntimeError(msg)
    return tuned_prediction(_INPUTS, variant, training_rows(_INPUTS, variant), held, seed)


def run_ladder(
    inputs_of: Callable[[int], Inputs], folds: Sequence[tuple[int, int, list[str]]],
    variants: Sequence[Variant], split: str,
) -> pd.DataFrame:  # fmt: skip
    """Predictions of every variant for every fold.

    ``folds`` holds (group, index, held-out isotopes). ``inputs_of(group)`` gives the tables
    of a group: folds whose training isotopes led to the same first-stage settings.
    """
    kept = ["set", "label", "a", "energy_mev", "phys_mb", "sigma_mb", "error_mb", "weight",
            "peak_mb", "energy_region"]  # fmt: skip
    frames = []

    def keep(inputs: Inputs, variant: Variant, held: list[str], sigma: np.ndarray) -> None:
        test = inputs.points[inputs.points["label"].isin(held)]
        frames.append(test[kept].assign(model=variant.name, split=split, prediction_mb=sigma))

    for group in sorted({g for g, _, _ in folds}):
        inputs = inputs_of(group)
        mine = [(i, held) for g, i, held in folds if g == group]
        for variant in (v for v in variants if not v.tuned):
            table = training_rows(inputs, variant)
            for i, held in mine:
                keep(inputs, variant, held, paper_prediction(inputs, variant, table, held, i))
            log.info("Ladder: '{}' done", variant.name)
        tuned = [v for v in variants if v.tuned]
        with ProcessPoolExecutor(
            inputs.gbdt.workers, mp_context=get_context("spawn"),
            initializer=_start_worker, initargs=(inputs,),
        ) as pool:  # fmt: skip
            jobs = [(v, held, pool.submit(_job, v, held, i)) for v in tuned for i, held in mine]
            for variant, held, future in jobs:
                keep(inputs, variant, held, future.result())
        log.info("Ladder: tuned variants done")
    return pd.concat(frames, ignore_index=True)
