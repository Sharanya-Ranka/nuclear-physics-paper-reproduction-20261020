"""Train, evaluate and interpret the XGBoost model; predict the showcase isotopes.

Steps (paper Sec. 4.2-4.4):
1. join the PINN curves with the Table 2 features (one row per isotope x grid energy);
2. split the isotopes 80/10/10 (train / validation / test) and train with early stopping
   on the validation RMSE (learning curves = Fig. 9);
3. score each subset twice: against the PINN curves (what the paper's Fig. 10 shows) and
   against the raw EXFOR points of those isotopes (what matters physically);
4. SHAP values on a sample of training rows (Fig. 11);
5. predictions for the showcase isotopes on the 0-30 MeV grid, with a confidence band from
   ``ci_runs`` retrainings on random train/validation sets (Figs. 12-16).
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.models import GbdtConfig, PinnConfig, Showcase
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.models import gbdt
from vauterin_repro.physics.nuclide import parse_label
from vauterin_repro.training.pinn_fit import prediction_grid
from vauterin_repro.training.shares import Share
from vauterin_repro.utils.inspect import log_frame

SHAP_SAMPLE_ROWS = 5000


@dataclass
class GbdtResult:
    """Everything the GBDT stage produces."""

    split: gbdt.Split
    model: object
    learning_curves: pd.DataFrame  # round, train, validation
    metrics: pd.DataFrame  # subset x reference (pinn / exfor)
    validation_rows: pd.DataFrame  # label, A, energy, true, pred (Fig. 10)
    shap: pd.DataFrame  # SHAP values of a sample of training rows
    shap_features: pd.DataFrame  # the matching feature values
    showcase: pd.DataFrame  # label, energy_mev, main, ci_median, ci_low, ci_high
    split_table: pd.DataFrame  # z, a, label, subset (Fig. 8)


def _exfor_scores(
    model: object, points: pd.DataFrame, features: pd.DataFrame, keys: list[tuple[int, int]]
) -> dict[str, float]:
    """Scores of the model at the measured energies of the isotopes ``keys``."""
    pts = gbdt.rows_of(points, keys).merge(features, on=["z", "a"], how="left")
    if pts.empty:
        return {"n": 0}
    pts["ERG"] = pts["energy_mev"]
    return gbdt.scores(pts["sigma_mb"].to_numpy(), gbdt.predict(model, pts))


def _metrics(
    model: object,
    table: pd.DataFrame,
    split: gbdt.Split,
    points: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for subset in ("train", "validation", "test"):
        keys = getattr(split, subset)
        sub = gbdt.rows_of(table, keys)
        if len(sub):
            rows.append(
                {
                    "subset": subset,
                    "reference": "PINN curves (0-30 MeV grid)",
                    "n_isotopes": len(keys),
                    **gbdt.scores(sub[gbdt.TARGET].to_numpy(), gbdt.predict(model, sub)),
                }
            )
        rows.append(
            {
                "subset": subset,
                "reference": "EXFOR points",
                "n_isotopes": len(keys),
                **_exfor_scores(model, points, features, keys),
            }
        )
    frame = pd.DataFrame(rows)
    for row in frame.itertuples():
        log.info(
            "GBDT {:<10} vs {:<28} isotopes {:>3}  n {:>6}  RMSE {:7.2f} mb  MAE {:6.2f} mb  R2 {:.3f}",
            row.subset, row.reference, row.n_isotopes, row.n, row.rmse_mb, row.mae_mb, row.r2,
        )  # fmt: skip
    return frame


def _showcase_keys(showcase: Showcase) -> list[tuple[str, int, int]]:
    out = []
    for label in showcase.all_gbdt():
        nuc = parse_label(label)
        out.append((label, nuc.z, nuc.a))
    return out


def _predict_showcase(
    model: object, features: pd.DataFrame, keys: list[tuple[str, int, int]], grid: np.ndarray
) -> dict[str, np.ndarray]:
    preds = {}
    for label, z, a in keys:
        try:
            preds[label] = gbdt.predict(model, gbdt.feature_rows(features, z, a, grid))
        except KeyError:
            log.warning("{}: no Table 2 features, cannot predict", label)
    return preds


def join_runs(parts: list[dict[str, list[np.ndarray]]], runs: int) -> dict[str, list[np.ndarray]]:
    """Predictions of all parts per isotope; each must have been predicted ``runs`` times."""
    out: dict[str, list[np.ndarray]] = {}
    for part in parts:
        for label, predictions in part.items():
            out.setdefault(label, []).extend(predictions)
    wrong = {label: len(p) for label, p in out.items() if len(p) != runs}
    if wrong or not out:
        msg = f"expected {runs} retrainings per isotope, found {wrong or 'none'}"
        raise RuntimeError(msg)
    return out


def run_share(
    curves: pd.DataFrame,
    features: pd.DataFrame,
    config: GbdtConfig,
    showcase: Showcase,
    pinn_config: PinnConfig,
    share: Share,
) -> dict[str, list[np.ndarray]]:
    """One part of the retrainings behind the confidence bands."""
    table = gbdt.training_table(curves, features)
    isotopes = sorted({(int(z), int(a)) for z, a in table[["z", "a"]].itertuples(index=False)})
    grid = prediction_grid(pinn_config)
    return _confidence_runs(
        table, isotopes, features, _showcase_keys(showcase), grid, config, share
    )


def run_gbdt(
    curves: pd.DataFrame,
    features: pd.DataFrame,
    points: pd.DataFrame,
    config: GbdtConfig,
    showcase: Showcase,
    pinn_config: PinnConfig,
    parts: list[dict[str, list[np.ndarray]]] | None = None,
) -> GbdtResult:
    """Run the whole GBDT stage; ``parts`` are retrainings that were computed elsewhere."""
    table = gbdt.training_table(curves, features)
    isotopes = sorted({(int(z), int(a)) for z, a in table[["z", "a"]].itertuples(index=False)})
    labels = table.groupby(["z", "a"])["label"].first().to_dict()

    # ---- main model ----------------------------------------------------------------
    log.info("XGBoost device: {}", gbdt.resolve_device(config.device))
    split = gbdt.split_isotopes(isotopes, config, config.seed)
    log.info(
        "Isotope split (seed {}): {} train, {} validation, {} test",
        config.seed,
        len(split.train),
        len(split.validation),
        len(split.test),
    )
    log.debug("validation isotopes: {}", [labels[k] for k in split.validation])
    log.debug("test isotopes: {}", [labels[k] for k in split.test])
    start = time.perf_counter()
    model, curves_lc = gbdt.fit(table, split, config, config.seed)
    log.info(
        "Main XGBoost model trained in {:.1f} s; best iteration {} of {}",
        time.perf_counter() - start,
        getattr(model, "best_iteration", None),
        config.n_estimators,
    )
    learning = pd.DataFrame(curves_lc).rename_axis("round").reset_index()
    metrics = _metrics(model, table, split, points, features)

    val = gbdt.rows_of(table, split.validation)
    validation_rows = pd.DataFrame(
        {
            "label": val["label"],
            "A": val["A"],
            "energy_mev": val["energy_mev"],
            "true_mb": val[gbdt.TARGET],
            "pred_mb": gbdt.predict(model, val),
        }
    )
    log_frame(validation_rows, "Validation predictions (Fig. 10)")

    train = gbdt.rows_of(table, split.train)
    sample = train.sample(min(SHAP_SAMPLE_ROWS, len(train)), random_state=config.seed)
    shap = gbdt.shap_values(model, sample)
    ranking = shap.abs().mean().sort_values(ascending=False)
    log.info(
        "SHAP ranking (mean |SHAP|, mb): {}",
        ", ".join(f"{k}={v:.2f}" for k, v in ranking.head(10).items()),
    )

    # ---- showcase predictions with confidence bands -----------------------------------
    grid = prediction_grid(pinn_config)
    keys = _showcase_keys(showcase)
    main_preds = _predict_showcase(model, features, keys, grid)
    if parts is None:
        ci = _confidence_runs(table, isotopes, features, keys, grid, config)
    else:
        ci = join_runs(parts, config.ci_runs)
    lo_q, hi_q = (1 - config.ci_level) / 2, 1 - (1 - config.ci_level) / 2
    rows = []
    for label, pred in main_preds.items():
        runs = np.array(ci.get(label, []))
        frame = pd.DataFrame({"label": label, "energy_mev": grid, "main": pred})
        if len(runs):
            frame["ci_median"] = np.median(runs, axis=0)
            frame["ci_low"] = np.quantile(runs, lo_q, axis=0)
            frame["ci_high"] = np.quantile(runs, hi_q, axis=0)
        rows.append(frame)
    showcase_frame = pd.concat(rows, ignore_index=True)
    log_frame(showcase_frame, "Showcase predictions")

    split_table = pd.DataFrame(
        [
            {"z": z, "a": a, "label": labels[(z, a)], "subset": split.subset_of(z, a)}
            for z, a in isotopes
        ]
    )
    return GbdtResult(
        split=split,
        model=model,
        learning_curves=learning,
        metrics=metrics,
        validation_rows=validation_rows,
        shap=shap,
        shap_features=sample[FEATURE_COLUMNS],
        showcase=showcase_frame,
        split_table=split_table,
    )


def confidence_groups(
    keys: list[tuple[str, int, int]], isotopes: list[tuple[int, int]], mode: str
) -> list[tuple[str, set[tuple[int, int]], list[tuple[str, int, int]]]]:
    """(name, isotopes held out, isotopes predicted) of each ensemble of retrainings.

    ``per_isotope``: each shown isotope with a PINN curve is held out alone; those without
    data share one ensemble that holds out nothing. ``joint``: one ensemble without any of
    the shown isotopes that have a curve.
    """
    fitted = set(isotopes)
    measured = [k for k in keys if (k[1], k[2]) in fitted]
    if mode == "joint":
        return [("joint", {(z, a) for _, z, a in measured}, keys)]
    if mode != "per_isotope":
        msg = f"unknown ci_mode '{mode}'"
        raise ValueError(msg)
    others = [k for k in keys if k not in measured]
    groups = [(k[0], {(k[1], k[2])}, [k]) for k in measured]
    return [*groups, ("isotopes without data", set(), others)] if others else groups


def _confidence_runs(
    table: pd.DataFrame,
    isotopes: list[tuple[int, int]],
    features: pd.DataFrame,
    keys: list[tuple[str, int, int]],
    grid: np.ndarray,
    config: GbdtConfig,
    share: Share | None = None,
) -> dict[str, list[np.ndarray]]:
    """Retrain ``ci_runs`` times on random splits, never on the isotope being predicted."""
    if config.ci_runs <= 0:
        log.info("Confidence bands disabled (ci_runs = 0)")
        return {}
    groups = [g for g in confidence_groups(keys, isotopes, config.ci_mode) if g[2]]
    tasks = [(group, run) for group in groups for run in range(config.ci_runs)]
    if share is not None:
        tasks = share.of(tasks)
    out: dict[str, list[np.ndarray]] = {}
    start = time.perf_counter()
    log.info("Confidence bands: {} retrainings for {} groups", len(tasks), len(groups))
    for done, ((name, held_out, group_keys), run) in enumerate(tasks, start=1):
        seed = config.seed + 1 + run
        split = gbdt.split_isotopes(isotopes, config, seed, exclude=held_out)
        model, _ = gbdt.fit(table, split, config, seed)
        for label, pred in _predict_showcase(model, features, group_keys, grid).items():
            out.setdefault(label, []).append(pred)
        log.trace("'{}' run {} (best iteration {})", name, run, getattr(model, "best_iteration", None))  # fmt: skip
        if done % 10 == 0 or done == len(tasks):
            log.info(
                "  ... {}/{} retrainings ({:.0f} s), now '{}'",
                done, len(tasks), time.perf_counter() - start, name,
            )  # fmt: skip
    return out
