"""How the corrected model and every baseline are judged. Written before the first score.

* Truth: measured EXFOR points of isotopes the model has not seen, never fitted curves.
* Splits: (a) isotopes in 5 folds, repeated 5 times with different shuffles;
  (b) all isotopes of one element left out, the honest test for an unmeasured nucleus.
  Settings are tuned, and uncertainty bands calibrated, inside the training isotopes only.
* Every isotope counts once, whatever its number of points; inside an isotope, dense tables
  are limited to one independent point per 0.25 MeV and data set.
* Primary score: median over isotopes of (weighted RMSE / peak), with split (b).
* Secondary scores: the same with split (a); RMS of ln(prediction / measurement) where the
  measurement exceeds 10 % of the peak; chi-square per point; the primary score by energy
  region and by mass region.
* Difference of two models: paired over isotopes, 95 % bootstrap interval of the median
  difference. An interval that contains 0 means: no difference shown.
* Two sets of points: the corrected selection, and the paper's selection, so that the choice
  of test data cannot decide the result.
* All models are scored on the same isotopes and points.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

N_FOLDS = 5
N_REPEATS = 5
PRIMARY_SPLIT = "element"
PRIMARY_METRIC = "relative_rmse"
LOG_RATIO_ABOVE = 0.1  # of the peak
MASS_REGIONS = ((30, 70), (70, 120), (120, 170), (170, 220), (220, 251))
N_BOOTSTRAP = 10_000
LEVEL = 0.95


def isotope_folds(labels: Sequence[str], seed: int, n_folds: int = N_FOLDS) -> list[list[str]]:
    """Shuffle the isotopes and deal them into folds whose sizes differ by at most one."""
    shuffled = np.random.default_rng(seed).permutation(sorted(set(labels)))
    return [sorted(shuffled[k::n_folds].tolist()) for k in range(n_folds)]


def element_folds(labels: Sequence[str]) -> list[list[str]]:
    """One fold per element, with all its isotopes."""
    by_element: dict[str, list[str]] = {}
    for label in sorted(set(labels)):
        by_element.setdefault(label.split("-")[0], []).append(label)
    return list(by_element.values())


def outer_splits(labels: Sequence[str]) -> dict[str, list[list[str]]]:
    """Name of each split -> its lists of held-out isotopes."""
    splits = {f"isotope-{r}": isotope_folds(labels, seed=r) for r in range(N_REPEATS)}
    return {**splits, PRIMARY_SPLIT: element_folds(labels)}


def mass_region(a: int) -> str:
    """Label of the mass region of A."""
    for low, high in MASS_REGIONS:
        if low <= a < high:
            return f"{low}-{high - 1}"
    msg = f"A = {a} is outside the scope"
    raise ValueError(msg)


def isotope_scores(points: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Scores per model, split and isotope.

    ``points`` needs model, split, label, sigma_mb, error_mb, prediction_mb, weight, peak_mb.
    """
    p = points
    ratio_ok = (p["sigma_mb"] > LOG_RATIO_ABOVE * p["peak_mb"]) & (p["prediction_mb"] > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ln = np.log(p["prediction_mb"].where(ratio_ok) / p["sigma_mb"].where(ratio_ok))
    difference = p["prediction_mb"] - p["sigma_mb"]
    work = p.assign(
        rel=p["weight"] * (difference / p["peak_mb"]) ** 2,
        chi=p["weight"] * (difference / p["error_mb"]) ** 2,
        ln=(p["weight"] * ln**2).fillna(0.0),
        ln_weight=p["weight"].where(ratio_ok, 0.0),
    )
    keys = ["model", "split", "label", *by]
    total = work.groupby(keys)[["rel", "chi", "ln", "ln_weight", "weight"]].sum()
    return pd.DataFrame(
        {
            "relative_rmse": np.sqrt(total["rel"] / total["weight"]),
            "chi2_per_point": total["chi"] / total["weight"],
            "ln_rms": np.sqrt(total["ln"] / total["ln_weight"].where(total["ln_weight"] > 0)),
            "weight": total["weight"],
        }
    ).reset_index()


def average_repeats(scores: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Mean over the repeated isotope splits, so that each isotope appears once per scheme."""
    scheme = scores["split"].str.replace(r"-\d+$", "", regex=True)
    metrics = ["relative_rmse", "chi2_per_point", "ln_rms"]
    keys = ["model", "scheme", "label", *by]
    return scores.assign(scheme=scheme).groupby(keys)[metrics].mean().reset_index()


def _bootstrap_median(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    v = values[np.isfinite(values)]
    if not len(v):
        return np.nan, np.nan, np.nan
    index = np.random.default_rng(seed).integers(0, len(v), (N_BOOTSTRAP, len(v)))
    low, high = np.quantile(np.median(v[index], axis=1), [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return float(np.median(v)), float(low), float(high)


def summary(scores: pd.DataFrame, metric: str = PRIMARY_METRIC, seed: int = 0) -> pd.DataFrame:
    """Median over isotopes with its 95 % interval, per model and scheme."""
    rows = [
        (*key, group[metric].notna().sum(), *_bootstrap_median(group[metric].to_numpy(), seed))
        for key, group in scores.groupby(["model", "scheme"])
    ]
    return pd.DataFrame(rows, columns=["model", "scheme", "n_isotopes", "median", "low", "high"])


def compare(
    scores: pd.DataFrame, model: str, reference: str, metric: str = PRIMARY_METRIC, seed: int = 0
) -> pd.DataFrame:
    """Median paired difference model - reference (negative: ``model`` is better)."""
    rows = []
    for scheme, group in scores.groupby("scheme"):
        table = group.pivot(index="label", columns="model", values=metric)
        difference = (table[model] - table[reference]).dropna().to_numpy()
        middle, low, high = _bootstrap_median(difference, seed)
        better = "yes" if high < 0 else "no, worse" if low > 0 else "not shown"
        rows.append((model, reference, scheme, len(difference), middle, low, high, better))
    return pd.DataFrame(
        rows,
        columns=[
            "model",
            "reference",
            "scheme",
            "n_isotopes",
            "difference",
            "low",
            "high",
            "better",
        ],
    )
