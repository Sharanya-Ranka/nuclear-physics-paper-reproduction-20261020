# Copied from the author's project "neural-network-nuclear-cross-section-personal"
# (commit 29c979b, tests/unit/models/test_calibration.py); reused with the author's permission.
"""Calibration metrics, variance temperature and split conformal over nuclei."""

import math

import numpy as np
import pytest

from vauterin_repro.evaluation.calibration import (
    calibration_summary,
    conformal_scale,
    fit_variance_temperature,
    half_width,
    nucleus_scores,
    per_nucleus_calibration,
    reliability_curve,
    z_scores,
)


def test_half_widths() -> None:
    """The central 68.27 / 95 % Gaussian intervals are +-1 / +-1.96 sd."""
    assert half_width(0.6827) == pytest.approx(1.0, abs=1e-3)
    assert half_width(0.95) == pytest.approx(1.959964, abs=1e-6)


def test_nucleus_coverage_weights_nuclei_equally() -> None:
    """A nucleus with 90 covered points and one with 10 uncovered: point 0.9, nucleus 0.5."""
    nuclei = np.array(["a"] * 90 + ["b"] * 10)
    z = np.concatenate([np.zeros(90), np.full(10, 5.0)])
    sd = np.ones(100)
    summary = calibration_summary(nuclei, z, sd).set_index("level")
    assert summary.loc[0.68, "point_coverage"] == pytest.approx(0.9)
    assert summary.loc[0.68, "nucleus_coverage"] == pytest.approx(0.5)
    per = per_nucleus_calibration(nuclei, z, sd).set_index("nucleus")
    assert per.loc["b", "n_points"] == 10
    assert per.loc["a", "cov_95"] == 1.0


def test_well_specified_gaussians_are_calibrated() -> None:
    """For z ~ N(0, 1): coverage at nominal, reliability curve on the diagonal, T = 1."""
    rng = np.random.default_rng(0)
    nuclei = np.repeat(np.arange(200), 50)
    z = rng.normal(size=len(nuclei))
    summary = calibration_summary(nuclei, z, np.ones_like(z)).set_index("level")
    assert summary.loc[0.68, "nucleus_coverage"] == pytest.approx(0.68, abs=0.01)
    assert summary.loc[0.95, "nucleus_coverage"] == pytest.approx(0.95, abs=0.005)
    curve = reliability_curve(nuclei, z)
    np.testing.assert_allclose(curve["observed"], curve["nominal"], atol=0.015)
    assert fit_variance_temperature(nuclei, z) == pytest.approx(1.0, abs=0.01)


def test_variance_temperature_recovers_a_scale_error() -> None:
    """If every sd is half the true one, T = 2."""
    rng = np.random.default_rng(1)
    nuclei = np.repeat(np.arange(100), 30)
    z = rng.normal(scale=2.0, size=len(nuclei))
    assert fit_variance_temperature(nuclei, z) == pytest.approx(2.0, rel=0.02)


def test_z_scores_reject_non_positive_sd() -> None:
    """A zero standard deviation is an error, not an infinite z."""
    with pytest.raises(ValueError, match="positive"):
        z_scores([1.0], [0.0], [0.0])


def test_conformal_scale_is_the_finite_sample_quantile() -> None:
    """The threshold q is the ceil((K+1)(1-alpha))-th smallest score; inf when K is too small."""
    scores = np.arange(1.0, 20.0)  # K = 19
    assert conformal_scale(scores, alpha=0.1) == 18.0  # ceil(20 * 0.9) = 18
    assert conformal_scale(scores[:5], alpha=0.1) == math.inf  # ceil(6 * 0.9) = 6 > 5


def test_conformal_coverage_over_random_splits() -> None:
    """T4.5: with exchangeable, mis-calibrated nuclei the guarantee holds over 200 splits.

    100 nuclei, each with its own error scale (log-normal) and heavy tails (t, 3 dof), so
    the nominal Gaussian sd is wrong. Over 200 random splits into 50 calibration and 50 test
    nuclei, the fraction of test nuclei whose score is <= q lies in
    [1 - alpha, 1 - alpha + 1/(K + 1)] up to Monte-Carlo error, and those nuclei have at
    least a fraction 1 - alpha of their points within q sd.
    """
    rng = np.random.default_rng(2)
    alpha = 0.1
    n_nuclei, n_points = 100, 25
    scale = np.exp(rng.normal(0.3, 0.4, n_nuclei))
    nuclei = np.repeat(np.arange(n_nuclei), n_points)
    z = rng.standard_t(3, size=n_nuclei * n_points) * scale[nuclei]
    scores = nucleus_scores(nuclei, z, alpha)
    hits = []
    for _ in range(200):
        order = rng.permutation(n_nuclei)
        calib, test = order[:50], order[50:]
        q = conformal_scale(scores.loc[calib].to_numpy(), alpha)
        hits.append(np.mean(scores.loc[test].to_numpy() <= q))
        covered = scores.loc[test][scores.loc[test] <= q].index
        point_cov = [np.mean(np.abs(z[nuclei == n]) <= q) for n in covered]
        assert min(point_cov) >= 1 - alpha
    mean_hit = float(np.mean(hits))
    assert 1 - alpha - 0.02 <= mean_hit <= 1 - alpha + 1 / 51 + 0.02
