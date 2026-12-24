"""Nested evaluation of the corrected second stage and its simple rivals.

For every list of held-out isotopes: tune on inner folds of the other isotopes, calibrate
the uncertainty bands on the same inner folds, train, and only then predict the held-out
isotopes. The rivals see exactly the same training isotopes.

Models
    corrected         trees on the PINN curves (``models/corrected_gbdt.py``)
    direct trees      the same trees and features on the measured points, without the PINN
    nearest isotope   PINN curve of the closest measured isotope in the (Z, N) plane
    physics baseline  sigma_phys, nothing learnt
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger as log

from vauterin_repro.config.corrected import CorrectedGbdtConfig, CorrectedPinnConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation.calibration import conformal_scale, nucleus_scores
from vauterin_repro.evaluation.protocol import PRIMARY_SPLIT, isotope_folds, isotope_scores
from vauterin_repro.models import corrected_gbdt as cg, gbdt as paper_gbdt
from vauterin_repro.models.corrected_pinn import point_weights
from vauterin_repro.physics.baseline import REFITTED, sigma_phys
from vauterin_repro.physics.gdr import SystematicsCoefficients
from vauterin_repro.training.left_out import region

# columns of the evaluation points kept with the predictions
_KEPT = ["z", "n", "set", "label", "a", "energy_mev", "phys_mb", "sigma_mb", "error_mb",
         "norm_sd", "weight", "peak_mb", "energy_region"]  # fmt: skip
# point set without measurements: energies at which curves are wanted
GRID_SET = "grid"
# features permuted together, because the members of a group determine each other
FEATURE_GROUPS = {
    "Z and N": ("z", "n"),
    "separation energies": ("s_n", "s_2n", "s_p"),
    "deformation": ("beta2",),
    "energy": ("e_minus_s_n", "e_minus_s_2n", "e_over_e_gdr"),
}
PERMUTATIONS = 10
# smallest relative uncertainty of a predicted cross section before calibration
SPREAD_FLOOR = 0.05


@dataclass(frozen=True)
class Tables:
    """Everything a fold needs. ``points`` may hold several sets (column ``set``)."""

    targets: pd.DataFrame  # from build_targets
    direct: pd.DataFrame  # from direct_targets
    points: pd.DataFrame  # from evaluation_points
    curves: pd.DataFrame  # label, z, n, energy_mev, sigma_mb: ensemble means
    config: CorrectedGbdtConfig


def evaluation_points(
    points: pd.DataFrame,
    nuclides: pd.DataFrame,
    config: CorrectedPinnConfig,
    name: str,
    coefficients: SystematicsCoefficients = REFITTED,
) -> pd.DataFrame:
    """Measured points with their features, baseline, uncertainty and weight."""
    rows = nuclides.set_index(["z", "a"], drop=False)
    parts = []
    for (z, a), group in points.groupby(["z", "a"]):
        if (z, a) not in rows.index:
            continue
        g = group.sort_values(["dataset_id", "energy_mev"])
        nuclide = rows.loc[(z, a)]
        energy = g["energy_mev"].to_numpy(float)
        codes = pd.factorize(g["dataset_id"])[0]
        top = g.groupby("dataset_id")["sigma_mb"].transform(lambda s: s.abs().max())
        phys = sigma_phys(
            energy, z, a, nuclide["beta2"], nuclide["s_n"], nuclide["s_2n"],
            coefficients=coefficients,
        )  # fmt: skip
        features = cg.feature_matrix(energy, nuclide, coefficients)
        part = pd.DataFrame(features, columns=cg.FEATURES)
        part["set"], part["label"], part["a"] = name, g["label"].iloc[0], a
        part["energy_region"] = region(energy, nuclide["s_n"], nuclide["s_2n"])
        part["energy_mev"], part["phys_mb"] = energy, phys
        part["sigma_mb"] = g["sigma_mb"].to_numpy(float)
        part["error_mb"] = np.hypot(g["d_sigma_mb"], config.error_floor * top).to_numpy()
        lcs = g["source_class"].to_numpy() == "LCS"
        part["norm_sd"] = np.where(lcs, config.norm_sd_lcs, config.norm_sd_other)
        part["weight"] = point_weights(energy, codes, config.point_spacing_mev)
        part["peak_mb"] = np.quantile(part["sigma_mb"], 0.98)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def grid_points(nuclides: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    """Rows of the set ``grid``: 0.1 MeV steps to 30 MeV for the given nuclides."""
    energy = np.round(np.arange(0.0, 30.05, 0.1), 6)
    parts = []
    for _, nuclide in nuclides[nuclides["label"].isin(labels)].iterrows():
        z, a = int(nuclide["z"]), int(nuclide["a"])
        part = pd.DataFrame(cg.feature_matrix(energy, nuclide), columns=cg.FEATURES)
        part["phys_mb"] = sigma_phys(
            energy, z, a, nuclide["beta2"], nuclide["s_n"], nuclide["s_2n"]
        )
        parts.append(
            part.assign(set=GRID_SET, label=nuclide["label"], a=a, energy_mev=energy,
                        sigma_mb=np.nan, error_mb=0.0, norm_sd=0.0, weight=0.0, peak_mb=np.nan)
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def permutation_importance(
    model: xgb.Booster, table: pd.DataFrame, test: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Rise of the relative RMSE of held-out isotopes when one group of features is wrong.

    The values of the group are replaced by those of a random training row. Unlike Shapley
    values read as physics, this only says what the model uses.
    """
    x = test[list(cg.FEATURES)].to_numpy()
    frame = test.assign(model="m", split="s")

    def error(features: np.ndarray) -> pd.Series:
        prediction = frame["phys_mb"] * np.exp(cg.predict(model, features))
        scores = isotope_scores(frame.assign(prediction_mb=prediction))
        return scores.set_index("label")["relative_rmse"]

    right = error(x)
    donors = table[list(cg.FEATURES)].to_numpy()
    parts = []
    for name, group in FEATURE_GROUPS.items():
        columns = [cg.FEATURES.index(c) for c in group]
        rises = []
        for _ in range(PERMUTATIONS):
            wrong = x.copy()
            wrong[:, columns] = donors[rng.integers(0, len(donors), len(x))][:, columns]
            rises.append(error(wrong) - right)
        parts.append(pd.concat(rises, axis=1).mean(axis=1).rename("rise").reset_index().assign(group=name))  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def direct_targets(points: pd.DataFrame) -> pd.DataFrame:
    """Targets sigma / sigma_phys at the measured points (they may be negative)."""
    p = points[points["phys_mb"] > 0]
    relative_error = np.hypot(p["error_mb"] / p["phys_mb"], p["norm_sd"])
    weight = p["weight"] / relative_error**2
    out = p[["label", *cg.FEATURES]].copy()
    out["y"] = p["sigma_mb"] / p["phys_mb"]
    out["weight"] = weight / weight.groupby(p["label"]).transform("sum")
    return out.reset_index(drop=True)


def _apply(kind: str, raw: np.ndarray) -> np.ndarray:
    """Model output -> factor on sigma_phys."""
    return np.exp(raw) if kind == "log" else np.clip(raw, 0.0, None)


def _inner(
    tables: Tables, train: Sequence[str], fold_seed: int
) -> list[tuple[list[str], list[str]]]:
    folds = isotope_folds(train, 1000 + fold_seed, tables.config.inner_folds)
    return [(sorted(set(train) - set(held)), held) for held in folds]


def _with_labels(frame: pd.DataFrame, labels: Sequence[str]) -> pd.DataFrame:
    return frame[frame["label"].isin(set(labels))]


def tune(
    tables: Tables, table: pd.DataFrame, kind: str, train: Sequence[str], fold_seed: int
) -> cg.Settings:
    """Settings with the lowest mean relative RMSE over the inner held-out isotopes.

    The mean is used here instead of the median of the final score, because the median jumps
    when settings are compared on few isotopes.
    """
    cfg = tables.config
    steps = range(cfg.tree_step, cfg.max_trees + 1, cfg.tree_step)
    inner = _inner(tables, train, fold_seed)
    main = tables.points[tables.points["set"] == tables.points["set"].iloc[0]]
    scores: dict[cg.Settings, list[float]] = {}
    for fit_on, held in inner:
        test = _with_labels(main, held).sort_values("label", kind="stable")
        x = test[list(cg.FEATURES)].to_numpy()
        phys, sigma, weight, peak = (
            test[c].to_numpy() for c in ("phys_mb", "sigma_mb", "weight", "peak_mb")
        )
        starts = np.unique(test["label"], return_index=True)[1]
        weight_totals = np.add.reduceat(weight, starts)
        fit_table = _with_labels(table, fit_on)
        for depth, child, rate in cfg.candidates:
            model = cg.train(fit_table, cg.Settings(depth, child, rate, cfg.max_trees), cfg)
            factors = _apply(kind, cg.staged_predictions(model, x, steps))
            error = weight * ((phys * factors - sigma) / peak) ** 2
            # relative RMSE of each isotope, as in ``protocol.isotope_scores``
            totals = np.add.reduceat(error, starts, axis=1)
            for n, row in zip(steps, np.sqrt(totals / weight_totals), strict=True):
                key = cg.Settings(depth, child, rate, n)
                scores.setdefault(key, []).extend(row)
    return min(scores, key=lambda s: float(np.mean(scores[s])))


def _members(
    tables: Tables, settings: cg.Settings, train: Sequence[str], x: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of the log-ratio over ensemble member x resampled isotopes."""
    cfg = tables.config
    table = _with_labels(tables.targets, train)
    available = sum(c.startswith("y") and c != "y" for c in table.columns)
    rng = np.random.default_rng(seed)
    logs = []
    for m in range(cfg.members):
        model = cg.train(
            table, settings, cfg, target=f"y{m % available}",
            isotope_weight=cg.bootstrap_weights(train, rng), seed=m,
        )  # fmt: skip
        logs.append(cg.predict(model, x))
    return np.mean(logs, axis=0), np.std(logs, axis=0, ddof=1)


def measurement_sd(frame: pd.DataFrame, spread: np.ndarray) -> np.ndarray:
    """Expected scatter of a new measurement around the prediction (mb)."""
    model = np.hypot(np.maximum(spread, SPREAD_FLOOR), frame["norm_sd"]) * frame["prediction_mb"]
    return np.hypot(model, frame["error_mb"]).to_numpy()


def paper_predictions(
    tables: Tables,
    splits: dict[str, list[list[str]]],
    paper_curves: pd.DataFrame,
    features: pd.DataFrame,
    config: GbdtConfig,
) -> pd.DataFrame:
    """The paper's second stage, unchanged, trained without the held-out isotopes.

    It uses the paper's PINN curves of all other isotopes, its 34 features and its settings.
    If whole elements are held out, isotopes that only the paper's selection has go with them.
    """
    table = paper_gbdt.training_table(paper_curves, features)
    by_label = table.drop_duplicates("label").set_index("label")[["z", "a"]]
    everyone = [tuple(k) for k in by_label.to_numpy()]
    keys = ["z", "a"]
    frames = []
    for name, folds in splits.items():
        for i, held in enumerate(folds):
            test = _with_labels(tables.points, held)
            exclude = set(zip(test["z"].astype(int), test["a"].astype(int), strict=True))
            if name == PRIMARY_SPLIT:
                exclude |= {(z, a) for z, a in everyone if z in {k[0] for k in exclude}}
            split = paper_gbdt.split_isotopes(everyone, config, config.seed + i, exclude)
            split = replace(split, test=[])
            model, _ = paper_gbdt.fit(table, split, config, config.seed + i)
            rows = test[["z", "a", "energy_mev"]].astype({"z": int, "a": int})
            rows = rows.merge(features, on=keys, how="left").assign(ERG=lambda d: d["energy_mev"])
            frames.append(
                test[_KEPT].assign(
                    model="paper", split=name, prediction_mb=paper_gbdt.predict(model, rows)
                )
            )
        log.info("Paper's pipeline: split {} done", name)
    return pd.concat(frames, ignore_index=True)


def nearest_prediction(tables: Tables, train: Sequence[str], test: pd.DataFrame) -> np.ndarray:
    """PINN curve of the training isotope closest in (Z, N); ties: the lighter one."""
    curves = _with_labels(tables.curves, train)
    positions = curves.drop_duplicates("label").set_index("label")[["z", "n"]]
    out = pd.Series(0.0, index=test.index)
    for _, group in test.groupby("label"):
        first = group.iloc[0]
        distance = (positions["z"] - first["z"]) ** 2 + (positions["n"] - first["n"]) ** 2
        best = positions.assign(d=distance, total=positions.sum(axis=1)).sort_values(
            ["d", "total"]
        )
        curve = curves[curves["label"] == best.index[0]]
        out[group.index] = np.interp(
            group["energy_mev"], curve["energy_mev"], curve["sigma_mb"], left=0.0
        )
    return out.to_numpy()


def run_fold(
    tables: Tables, split: str, held: Sequence[str], seed: int
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Predictions for the held-out isotopes, the settings used, and feature importance."""
    train = sorted(set(tables.targets["label"]) - set(held))
    test = _with_labels(tables.points, held).reset_index(drop=True)
    x = test[list(cg.FEATURES)].to_numpy()
    frames = []

    settings = tune(tables, tables.targets, "log", train, seed)
    mean, spread = _members(tables, settings, train, x, seed)
    corrected = test.assign(model="corrected", prediction_mb=test["phys_mb"] * np.exp(mean))
    corrected["spread"] = spread
    corrected["sd_mb"] = measurement_sd(corrected, spread)
    # calibration: the same procedure on inner folds, isotopes as the unit
    main = tables.points[tables.points["set"] == tables.points["set"].iloc[0]]
    z_labels, z_values = [], []
    for fit_on, inner_held in _inner(tables, train, seed):
        part = _with_labels(main, inner_held)
        m, s = _members(tables, settings, fit_on, part[list(cg.FEATURES)].to_numpy(), seed + 1)
        part = part.assign(prediction_mb=part["phys_mb"] * np.exp(m))
        z_values.append((part["sigma_mb"] - part["prediction_mb"]) / measurement_sd(part, s))
        z_labels.append(part["label"])
    z, labels = np.concatenate(z_values), np.concatenate(z_labels)
    scales = {}
    for level in tables.config.levels:
        q = conformal_scale(nucleus_scores(labels, z, 1 - level), 1 - level)
        scales[f"scale_{round(100 * level)}"] = q
        corrected[f"scale_{round(100 * level)}"] = q
    frames.append(corrected)

    measured = test[test["set"] == tables.points["set"].iloc[0]]
    importance = pd.DataFrame()
    if len(measured):
        table = _with_labels(tables.targets, train)
        importance = permutation_importance(
            cg.train(table, settings, tables.config), table, measured, np.random.default_rng(seed)
        ).assign(split=split)

    rival = tune(tables, tables.direct, "ratio", train, seed)
    model = cg.train(_with_labels(tables.direct, train), rival, tables.config)
    factor = _apply("ratio", cg.predict(model, x))
    frames.append(test.assign(model="direct trees", prediction_mb=test["phys_mb"] * factor))
    frames.append(test.assign(model="nearest isotope", prediction_mb=nearest_prediction(tables, train, test)))  # fmt: skip
    frames.append(test.assign(model="physics baseline", prediction_mb=test["phys_mb"]))
    info = {"split": split, "held_out": ",".join(held), **vars(settings), **scales}
    info |= {f"direct_{k}": v for k, v in vars(rival).items()}
    drop = [c for c in cg.FEATURES if c not in {"z", "n"}]
    return (
        pd.concat(frames, ignore_index=True).drop(columns=drop).assign(split=split),
        info,
        importance,
    )


_TABLES: Tables | None = None


def _start_worker(tables: Tables) -> None:
    global _TABLES
    _TABLES = tables


def _job(split: str, held: list[str], seed: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    if _TABLES is None:
        msg = "worker was not initialised"
        raise RuntimeError(msg)
    return run_fold(_TABLES, split, held, seed)


def run_all(
    tables: Tables, splits: dict[str, list[list[str]]]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """All folds in parallel: predictions, settings, feature importance. The result does not depend on the number of workers."""
    jobs = [(name, held, i) for name, folds in splits.items() for i, held in enumerate(folds)]
    results = []
    with ProcessPoolExecutor(
        tables.config.workers, mp_context=get_context("spawn"),
        initializer=_start_worker, initargs=(tables,),
    ) as pool:  # fmt: skip
        futures = [pool.submit(_job, *job) for job in jobs]
        for i, future in enumerate(futures, 1):
            results.append(future.result())
            if i % 10 == 0 or i == len(jobs):
                log.info("{} of {} outer folds done", i, len(jobs))
    return (
        pd.concat([r[0] for r in results], ignore_index=True),
        pd.DataFrame([r[1] for r in results]),
        pd.concat([r[2] for r in results], ignore_index=True),
    )
