"""XGBoost model of sigma(gamma,n)(nucleus features, E) trained on the PINN curves (paper Sec. 4).

Each row of the training table is one (isotope, grid energy) pair:
    features = Table 2 features of the isotope and its daughter + ERG (the energy)
    target   = PINN prediction at that energy (mb)
No EXFOR value and no evaluated library enters the training (paper Sec. 4.1).

The split is by *isotope* (80 / 10 / 10 % train / validation / test), never by row: rows
of one isotope are 301 points of one smooth curve, so a row split would leak the curve.
"""

import shutil
import subprocess
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger as log

from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.utils.inspect import log_frame

TARGET = "sigma_mb"


def training_table(curves: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Join PINN curves (z, a, label, energy_mev, sigma_mb) with the Table 2 features."""
    table = curves[["z", "a", "label", "energy_mev", TARGET]].merge(
        features, on=["z", "a"], how="left", validate="many_to_one"
    )
    table["ERG"] = table["energy_mev"]
    missing = table.loc[table["Z"].isna(), "label"].unique()
    if len(missing):
        log.warning("No feature row for {} isotopes: {}", len(missing), list(missing)[:10])
    log_frame(table[["label", *FEATURE_COLUMNS, TARGET]], "GBDT training table", n=4)
    return table


def feature_rows(features: pd.DataFrame, z: int, a: int, energies: np.ndarray) -> pd.DataFrame:
    """Feature matrix of one nuclide on an energy grid (for predictions)."""
    row = features[(features["z"] == z) & (features["a"] == a)]
    if row.empty:
        msg = f"No Table 2 features for Z={z}, A={a}"
        raise KeyError(msg)
    frame = pd.concat([row] * len(energies), ignore_index=True)
    frame["ERG"] = energies
    return frame[FEATURE_COLUMNS]


@dataclass(frozen=True)
class Split:
    """Isotopes (as (z, a) tuples) of each subset."""

    train: list[tuple[int, int]]
    validation: list[tuple[int, int]]
    test: list[tuple[int, int]]

    def subset_of(self, z: int, a: int) -> str:
        """Name of the subset containing (z, a)."""
        key = (z, a)
        if key in self.train:
            return "train"
        return "validation" if key in self.validation else "test"


def split_isotopes(
    isotopes: list[tuple[int, int]],
    config: GbdtConfig,
    seed: int,
    exclude: set[tuple[int, int]] = frozenset(),  # type: ignore[assignment]
) -> Split:
    """Random 80/10/10 split of isotopes; ``exclude`` isotopes are put in the test set."""
    pool = sorted(set(isotopes) - set(exclude))
    rng = np.random.default_rng(seed)
    order = [pool[i] for i in rng.permutation(len(pool))]
    n_train = round(config.train_fraction * len(order))
    n_val = round(config.validation_fraction * len(order))
    return Split(
        train=order[:n_train],
        validation=order[n_train : n_train + n_val],
        test=order[n_train + n_val :] + sorted(exclude & set(isotopes)),
    )


def rows_of(table: pd.DataFrame, keys: list[tuple[int, int]]) -> pd.DataFrame:
    """Rows of ``table`` belonging to the isotopes ``keys``."""
    index = pd.MultiIndex.from_frame(table[["z", "a"]])
    return table[index.isin(keys)]


def resolve_device(name: str) -> str:
    """``auto`` -> ``cuda`` if XGBoost has CUDA support and ``nvidia-smi`` finds a GPU."""
    if name != "auto":
        return name
    has_cuda_build = bool(xgb.build_info().get("USE_CUDA"))
    smi = shutil.which("nvidia-smi")
    if has_cuda_build and smi:
        ok = subprocess.run([smi, "-L"], capture_output=True, text=True, check=False)
        if ok.returncode == 0 and "GPU" in ok.stdout:
            return "cuda"
    return "cpu"


def make_model(config: GbdtConfig, seed: int, *, early_stopping: bool = True) -> xgb.XGBRegressor:
    """XGBoost regressor with the paper's hyper-parameters."""
    return xgb.XGBRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        objective=config.objective,
        eval_metric=config.eval_metric,
        early_stopping_rounds=config.early_stopping_rounds if early_stopping else None,
        random_state=seed,
        n_jobs=config.n_jobs or -1,
        tree_method="hist",
        device=resolve_device(config.device),
    )


def fit(
    table: pd.DataFrame, split: Split, config: GbdtConfig, seed: int
) -> tuple[xgb.XGBRegressor, dict[str, list[float]]]:
    """Train on the train isotopes, early-stop on the validation isotopes.

    Returns the model and the learning curves ``{"train": [...], "validation": [...]}``
    (RMSE per boosting round, the paper's Fig. 9).
    """
    train, val = rows_of(table, split.train), rows_of(table, split.validation)
    model = make_model(config, seed, early_stopping=len(val) > 0)
    eval_set = [(train[FEATURE_COLUMNS], train[TARGET])]
    if len(val):
        eval_set.append((val[FEATURE_COLUMNS], val[TARGET]))
    model.fit(train[FEATURE_COLUMNS], train[TARGET], eval_set=eval_set, verbose=False)
    results = model.evals_result()
    curves = {"train": results["validation_0"]["rmse"]}
    if len(val):
        curves["validation"] = results["validation_1"]["rmse"]
    log.debug(
        "XGBoost (seed {}): {} train rows, {} validation rows, best iteration {}",
        seed,
        len(train),
        len(val),
        getattr(model, "best_iteration", None),
    )
    return model, curves


def predict(model: xgb.XGBRegressor, frame: pd.DataFrame) -> np.ndarray:
    """Predictions in mb (negative values clamped to 0, as no cross section is negative)."""
    if len(frame) == 0:
        return np.zeros(0)
    with warnings.catch_warnings():
        # a GPU model predicting on a CPU DataFrame warns about the copy; harmless here
        warnings.filterwarnings("ignore", message=".*mismatched devices.*")
        return np.clip(model.predict(frame[FEATURE_COLUMNS]), 0.0, None)


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE (mb), MAE (mb) and R^2."""
    resid = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": len(y),
        "rmse_mb": float(np.sqrt(np.mean(resid**2))),
        "mae_mb": float(np.mean(np.abs(resid))),
        "r2": 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan"),
    }


def shap_values(model: xgb.XGBRegressor, frame: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (XGBoost's built-in ``pred_contribs``), one column per
    feature; the bias column is dropped.
    """
    booster = model.get_booster()
    matrix = xgb.DMatrix(frame[FEATURE_COLUMNS], feature_names=FEATURE_COLUMNS)
    contribs = booster.predict(matrix, pred_contribs=True)
    return pd.DataFrame(contribs[:, :-1], columns=FEATURE_COLUMNS, index=frame.index)
