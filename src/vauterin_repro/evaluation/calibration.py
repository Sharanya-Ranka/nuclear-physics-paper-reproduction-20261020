# Copied from the author's project "neural-network-nuclear-cross-section-personal"
# (commit 29c979b, src/nn_nuclear_xs/evaluation/calibration.py) and adapted; reused here with the author's permission.

"""Calibration of predictive uncertainties.

Inputs are measured values ``y``, predicted means ``mu`` and the standard deviation ``sd``
of a *measurement* around ``mu`` (models.uq.MeasurementModel.measurement_sd), with the
nucleus of each point. Nuclei are the units throughout, as in the point metrics:

* **coverage** of the central 68 / 95 % Gaussian intervals, per point and per nucleus;
  the *nucleus-level* coverage is the mean over nuclei of each nucleus's fraction of
  covered points (each nucleus counts the same);
* the Gaussian **NLL**, per nucleus and nucleus-balanced;
* a **reliability curve** (nominal vs observed nucleus-level coverage);
* **variance temperature**: one scalar T with sd -> T sd minimising the nucleus-balanced
  NLL (closed form T^2 = nucleus-balanced mean of z^2), fitted on inner folds only;
* **split conformal over nuclei**: the score of a nucleus is the (1 - alpha) quantile of
  its |z|; with K calibration nuclei, q = the ceil((K + 1)(1 - alpha))-th smallest score.
  If nuclei are exchangeable, a new nucleus satisfies S <= q with probability >= 1 - alpha
  (Angelopoulos & Bates, arXiv:2107.07511, finite-sample quantile), and then at least a
  fraction 1 - alpha of its points lie within q sd. This is stronger (and more
  conservative) than marginal point coverage.
* **quantile recalibration** (Kuleshov, Fenner & Ermon, ICML 2018): the predicted CDF
  Phi(z) is mapped through the empirical CDF of the calibration z (nucleus-balanced). With
  one global map this amounts to replacing the Gaussian interval +-z_level by the
  empirical quantiles [q_((1-L)/2), q_((1+L)/2)] of the calibration z: it corrects a
  *shape* mismatch (e.g. residuals more peaked and heavier-tailed than a Gaussian), which no
  single variance factor can (see the reliability curve).
"""

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

FloatArray = npt.NDArray[np.float64]
LEVELS: tuple[float, ...] = (0.68, 0.95)


def z_scores(y: npt.ArrayLike, mu: npt.ArrayLike, sd: npt.ArrayLike) -> FloatArray:
    """Normalised residuals (y - mu) / sd."""
    sd_a = np.asarray(sd, dtype=np.float64)
    if np.any(sd_a <= 0):
        msg = "standard deviations must be positive"
        raise ValueError(msg)
    return (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sd_a


def half_width(level: float) -> float:
    """Half-width in standard deviations of the central Gaussian interval at ``level``."""
    return float(stats.norm.ppf(0.5 + level / 2))


def per_nucleus_calibration(
    nuclei: npt.ArrayLike, z: npt.ArrayLike, sd: npt.ArrayLike, levels: tuple[float, ...] = LEVELS
) -> pd.DataFrame:
    """Per nucleus: points, coverage at each level, mean NLL and mean z^2."""
    z_a = np.asarray(z, dtype=np.float64)
    frame = pd.DataFrame({"nucleus": np.asarray(nuclei), "z": z_a})
    frame["nll"] = 0.5 * (np.log(2 * np.pi) + 2 * np.log(np.asarray(sd)) + z_a**2)
    for level in levels:
        frame[f"cov_{round(100 * level)}"] = np.abs(z_a) <= half_width(level)
    out = frame.groupby("nucleus").agg(
        n_points=("z", "size"),
        mean_z2=("z", lambda v: float(np.mean(v**2))),
        nll=("nll", "mean"),
        **{f"cov_{round(100 * lv)}": (f"cov_{round(100 * lv)}", "mean") for lv in levels},
    )
    return out.reset_index()


def calibration_summary(
    nuclei: npt.ArrayLike, z: npt.ArrayLike, sd: npt.ArrayLike, levels: tuple[float, ...] = LEVELS
) -> pd.DataFrame:
    """Per level: nominal, point-level and nucleus-level coverage; nucleus-balanced NLL."""
    per = per_nucleus_calibration(nuclei, z, sd, levels)
    z_a = np.asarray(z, dtype=np.float64)
    rows = [
        {
            "level": level,
            "point_coverage": float(np.mean(np.abs(z_a) <= half_width(level))),
            "nucleus_coverage": float(per[f"cov_{round(100 * level)}"].mean()),
            "nll": float(per["nll"].mean()),
            "n_nuclei": len(per),
            "n_points": len(z_a),
        }
        for level in levels
    ]
    return pd.DataFrame(rows)


def reliability_curve(nuclei: npt.ArrayLike, z: npt.ArrayLike, n_levels: int = 19) -> pd.DataFrame:
    """Nominal level vs nucleus-level observed coverage (levels 0.05 ... 0.95)."""
    levels = tuple(np.linspace(0.05, 0.95, n_levels))
    keys = np.asarray(nuclei)
    z_a = np.abs(np.asarray(z, dtype=np.float64))
    frame = pd.DataFrame({"nucleus": keys})
    rows = []
    for level in levels:
        frame["cov"] = z_a <= half_width(level)
        rows.append(
            {"nominal": level, "observed": float(frame.groupby("nucleus")["cov"].mean().mean())}
        )
    return pd.DataFrame(rows)


def fit_variance_temperature(nuclei: npt.ArrayLike, z: npt.ArrayLike) -> float:
    """T minimising the nucleus-balanced NLL of sd -> T sd: sqrt(balanced mean of z^2)."""
    frame = pd.DataFrame({"nucleus": np.asarray(nuclei), "z2": np.asarray(z) ** 2})
    return float(math.sqrt(frame.groupby("nucleus")["z2"].mean().mean()))


def nucleus_scores(nuclei: npt.ArrayLike, z: npt.ArrayLike, alpha: float) -> pd.Series:
    """Conformal score per nucleus: the (1 - alpha) quantile of its |z| (method "higher")."""
    frame = pd.DataFrame({"nucleus": np.asarray(nuclei), "abs_z": np.abs(np.asarray(z))})
    return frame.groupby("nucleus")["abs_z"].quantile(1 - alpha, interpolation="higher")


def conformal_scale(scores: npt.ArrayLike, alpha: float) -> float:
    """Split-conformal threshold from K calibration scores (inf if K is too small)."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    return float(s[k - 1]) if k <= len(s) else math.inf


def weighted_quantile(values: npt.ArrayLike, weights: npt.ArrayLike, q: float) -> float:
    """Quantile of a weighted sample (inverse of the weighted empirical CDF, lower value)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v)
    cum = np.cumsum(w[order]) / np.sum(w)
    i = int(np.searchsorted(cum, q, side="left"))
    return float(v[order][min(i, len(v) - 1)])


def quantile_interval(
    nuclei: npt.ArrayLike, z: npt.ArrayLike, level: float
) -> tuple[float, float]:
    """Central ``level`` interval of z from its nucleus-balanced empirical distribution."""
    keys = np.asarray(nuclei)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    lo = weighted_quantile(z, weights, (1 - level) / 2)
    hi = weighted_quantile(z, weights, (1 + level) / 2)
    return lo, hi
