# Copied from the author's project "neural-network-nuclear-cross-section-personal"
# (commit 29c979b, src/nn_nuclear_xs/evaluation/metrics.py) and adapted; reused here with the author's permission.

"""Metrics per nucleus and energy window, bootstrap over nuclei, paired comparisons.

**Unit of statistics = the nucleus.** Points of one nucleus are correlated (shared
physics, shared experiments), and nuclei have 9 to 1,400 points. Every metric is
therefore first computed per (nucleus, window) and then summarised over nuclei; confidence
intervals come from resampling *nuclei* (not points).

Per (nucleus, window), on points with prediction ``pred`` and measurement ``y`` +- ``dy``:

* ``chi2_per_point`` = mean of ((pred - y) / dy)^2;
* ``ln_rms`` = RMS of ln(pred / y) and ``ln_bias`` = mean of ln(pred / y), on points with
  y > ``min_significance`` * dy (a ratio to a value consistent with zero is meaningless)
  and pred > 0;
* ``coverage`` and ``mean_width``, when prediction intervals are given.

Bootstrap: percentile interval of the statistic over nuclei resampled with replacement
(Efron & Tibshirani, An Introduction to the Bootstrap, 1993, ch. 13). Paired comparison
of two models: per-nucleus differences, their bootstrap interval, and the Wilcoxon
signed-rank test (SciPy ``wilcoxon``; ``zero_method='wilcox'`` drops zero differences).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger as log
from scipy.stats import wilcoxon

ALL_WINDOWS = "all"
MIN_SIGNIFICANCE_DEFAULT = 2.0
BOOTSTRAP_DEFAULT = 10_000
CI_LEVEL_DEFAULT = 0.95
METRICS = ("chi2_per_point", "ln_rms", "ln_bias")
# Wilcoxon needs a handful of non-zero differences to say anything
MIN_PAIRS_FOR_WILCOXON = 6


def point_residuals(
    pred: npt.ArrayLike, y: npt.ArrayLike, dy: npt.ArrayLike, min_significance: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Normalised residuals (pred - y)/dy and ln(pred/y) (NaN where not defined)."""
    p = np.asarray(pred, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    d = np.asarray(dy, dtype=np.float64)
    chi = (p - yy) / d
    usable = (yy > min_significance * d) & (p > 0) & (yy > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_ratio = np.where(
            usable, np.log(np.where(usable, p, 1.0) / np.where(usable, yy, 1.0)), np.nan
        )
    return chi, ln_ratio


def per_nucleus_metrics(
    frame: pd.DataFrame,
    pred_column: str = "pred_mb",
    *,
    min_significance: float = MIN_SIGNIFICANCE_DEFAULT,
    interval_columns: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """One row per (nucleus, window), plus a window ``"all"`` per nucleus.

    ``frame`` needs ``nucleus``, ``window``, ``sigma_norm_mb``, ``dy`` and ``pred_column``.
    """
    chi, ln_ratio = point_residuals(
        frame[pred_column], frame["sigma_norm_mb"], frame["dy"], min_significance
    )
    work = pd.DataFrame(
        {
            "nucleus": frame["nucleus"].to_numpy(),
            "window": frame["window"].to_numpy(),
            "chi2": chi**2,
            "ln_ratio": ln_ratio,
        }
    )
    if interval_columns is not None:
        lo, hi = (frame[c].to_numpy(dtype=np.float64) for c in interval_columns)
        y = frame["sigma_norm_mb"].to_numpy(dtype=np.float64)
        work["covered"] = ((y >= lo) & (y <= hi)).astype(float)
        work["width"] = hi - lo
    both = pd.concat([work, work.assign(window=ALL_WINDOWS)], ignore_index=True)
    grouped = both.groupby(["nucleus", "window"])
    out = grouped.agg(
        n_points=("chi2", "size"),
        chi2_per_point=("chi2", "mean"),
        n_ratio_points=("ln_ratio", "count"),
        ln_rms=(
            "ln_ratio",
            lambda s: float(np.sqrt(np.nanmean(s**2))) if s.notna().any() else np.nan,
        ),
        ln_bias=("ln_ratio", lambda s: float(np.nanmean(s)) if s.notna().any() else np.nan),
    )
    if interval_columns is not None:
        out["coverage"] = grouped["covered"].mean()
        out["mean_width"] = grouped["width"].mean()
    return out.reset_index()


def bootstrap_ci(
    values: npt.ArrayLike,
    *,
    statistic: str = "mean",
    n_boot: int = BOOTSTRAP_DEFAULT,
    level: float = CI_LEVEL_DEFAULT,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Statistic of ``values`` (one per nucleus) and its percentile bootstrap interval.

    NaNs are dropped first. Returns (estimate, low, high); all NaN if no value is left.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    func = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    samples = func(v[rng.integers(0, v.size, size=(n_boot, v.size))], axis=1)
    alpha = (1 - level) / 2
    return (
        float(func(v)),
        float(np.quantile(samples, alpha)),
        float(np.quantile(samples, 1 - alpha)),
    )


def summarise(
    per_nucleus: pd.DataFrame,
    *,
    n_boot: int = BOOTSTRAP_DEFAULT,
    seed: int = 0,
    metrics: tuple[str, ...] = METRICS,
) -> pd.DataFrame:
    """Median and mean over nuclei of each metric per window, with bootstrap intervals."""
    rows = []
    for window, grp in per_nucleus.groupby("window"):
        for metric in metrics:
            if metric not in grp:
                continue
            median, med_lo, med_hi = bootstrap_ci(
                grp[metric], statistic="median", n_boot=n_boot, seed=seed
            )
            mean, mean_lo, mean_hi = bootstrap_ci(
                grp[metric], statistic="mean", n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "window": window,
                    "metric": metric,
                    "n_nuclei": int(grp[metric].notna().sum()),
                    "median": median,
                    "median_lo": med_lo,
                    "median_hi": med_hi,
                    "mean": mean,
                    "mean_lo": mean_lo,
                    "mean_hi": mean_hi,
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PairedComparison:
    """Model A minus model B on one metric and window, over common nuclei."""

    metric: str
    window: str
    n_nuclei: int
    mean_difference: float
    ci_low: float
    ci_high: float
    wilcoxon_p: float

    @property
    def significant(self) -> bool:
        """The bootstrap interval of the mean difference excludes 0."""
        return bool(self.ci_low > 0 or self.ci_high < 0)


def paired_comparison(
    a: pd.DataFrame,
    b: pd.DataFrame,
    metric: str,
    window: str = ALL_WINDOWS,
    *,
    n_boot: int = BOOTSTRAP_DEFAULT,
    seed: int = 0,
) -> PairedComparison:
    """Compare two models' per-nucleus metrics (A - B; negative = A better for errors)."""
    key = ["nucleus", "window"]
    merged = a.loc[a["window"] == window, [*key, metric]].merge(
        b.loc[b["window"] == window, [*key, metric]], on=key, suffixes=("_a", "_b")
    )
    diff = (merged[f"{metric}_a"] - merged[f"{metric}_b"]).dropna().to_numpy()
    mean, lo, hi = bootstrap_ci(diff, statistic="mean", n_boot=n_boot, seed=seed)
    nonzero = diff[diff != 0]
    p_value = (
        float(wilcoxon(nonzero, zero_method="wilcox").pvalue)
        if nonzero.size >= MIN_PAIRS_FOR_WILCOXON
        else np.nan
    )
    result = PairedComparison(metric, window, int(diff.size), mean, lo, hi, p_value)
    log.debug(
        "Paired {} ({}): A - B = {:.4g} [{:.4g}, {:.4g}] over {} nuclei, Wilcoxon p = {:.3g}",
        metric,
        window,
        mean,
        lo,
        hi,
        diff.size,
        p_value,
    )
    return result
