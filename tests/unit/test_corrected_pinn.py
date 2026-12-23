"""The corrected network on data generated from known curves."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import minimize

from vauterin_repro.config.corrected import CorrectedPinnConfig
from vauterin_repro.models import corrected_pinn as cp
from vauterin_repro.physics.baseline import sigma_phys
from vauterin_repro.training import corrected_fit as cf

CONFIG = CorrectedPinnConfig(device="cpu", grid_step_mev=0.2)
NUCLIDE = pd.Series({"z": 60, "a": 144, "beta2": 0.0, "s_n": 7.8, "s_2n": 13.9})


def physics(e):
    return sigma_phys(e, 60, 144, 0.0, 7.8, 13.9)


def dataset(truth, name="A", lo=8.0, hi=20.0, n=60, scale=1.0, noise=0.03, source="ARAD", seed=0):
    e = np.linspace(lo, hi, n)
    sd = noise * 300.0
    y = scale * truth(e) + np.random.default_rng(seed).normal(0, sd, n)
    return pd.DataFrame(
        {"dataset_id": name, "label": "Nd-144", "source_class": source,
         "energy_mev": e, "sigma_mb": y, "d_sigma_mb": sd}
    )  # fmt: skip


def problem(*frames, config=CONFIG):
    return cf.build_problem(pd.concat(frames), NUCLIDE, config)


def best(*problems, config=CONFIG):
    return cf.fit(problems, [cf.best_fit_draw(p, config) for p in problems], config)


def test_smoothness_loss_is_the_stated_prior():
    p = problem(dataset(physics))
    draw = replace(cf.best_fit_draw(p, CONFIG), f_mean=np.sin(p.grid_mev))
    other = replace(p, label="wide", grid_mev=p.grid_mev[10:], grid_phys_mb=p.grid_phys_mb[10:])
    batch = cp.make_batch(
        [p, other], [draw, cf.best_fit_draw(other, CONFIG)], CONFIG, torch.device("cpu")
    )
    net = cp.BatchedResidualNet(2, 1, CONFIG, torch.Generator().manual_seed(0))
    with torch.no_grad():
        net.weights[-1].normal_(0, 0.3)
        f = net.f(batch.grid).numpy()
        got = cp.negative_log_posterior(net, batch, CONFIG)["smooth"].numpy()
    for i, (grid, mean) in enumerate(
        [(p.grid_mev, draw.f_mean), (other.grid_mev, np.zeros(len(other.grid_mev)))]
    ):
        q = cp.smoothness_precision(len(grid), 0.2, CONFIG.f_sd, CONFIG.f_length_mev)
        x = f[i, : len(grid)] - mean
        assert got[i] == pytest.approx(0.5 * x @ q @ x, rel=2e-2)


def test_prior_draws_have_the_configured_size():
    rng = np.random.default_rng(1)
    draws = np.array([cp.sample_prior_function(150, 0.2, 0.5, 2.0, rng) for _ in range(800)])
    assert draws[:, 60:90].std() == pytest.approx(0.5, rel=0.08)
    steps = np.abs(np.diff(draws, axis=1)).max()
    assert steps < 0.5  # smooth on the scale of one grid step


def test_dense_tables_are_limited():
    e = np.r_[np.linspace(8, 10, 401), np.linspace(8, 20, 13)]
    w = cp.point_weights(e, np.r_[np.zeros(401, int), np.ones(13, int)], 0.25)
    assert w[:401].sum() == pytest.approx(9) and (w[401:] == 1).all()


def test_threshold_positivity_and_start_at_the_baseline():
    p = problem(dataset(physics))
    (start,) = cf.fit(
        [p], [cf.best_fit_draw(p, CONFIG)], replace(CONFIG, epochs=1, learning_rate=0)
    )
    assert start.sigma_mb == pytest.approx(p.grid_phys_mb, rel=1e-5)
    (fit,) = best(p)
    assert (fit.sigma_mb > 0).all() and p.grid_mev[0] > 7.8
    assert fit.predict(np.array([0.0, 7.0, 7.7])).tolist() == [0, 0, 0]


def two_peaks(e):
    return 250 * np.exp(-(((e - 12) / 1.3) ** 2)) + 180 * np.exp(-(((e - 16) / 1.3) ** 2)) + 10


def lowest_loss(p):
    """Minimum of the same loss over free values of f on the grid, without any network."""
    m, h = len(p.grid_mev), CONFIG.grid_step_mev
    q = cp.smoothness_precision(m, h, CONFIG.f_sd, CONFIG.f_length_mev)
    weight = cp.point_weights(p.energy_mev, p.dataset, CONFIG.point_spacing_mev)
    error = np.hypot(p.d_sigma_mb, CONFIG.error_floor * np.abs(p.sigma_mb).max())
    onto_points = np.array([np.interp(p.energy_mev, p.grid_mev, row) for row in np.eye(m)]).T
    dof = CONFIG.t_dof

    def loss(v):
        f, a, c = v[:m], v[m], v[m + 1]
        model = p.phys_mb * np.exp(a + c + onto_points @ f)
        r = (p.sigma_mb - model) / error
        slope = -weight * (dof + 1) * r / (dof + r**2) * model / error
        value = (weight * (dof + 1) / 2 * np.log1p(r**2 / dof)).sum()
        value += 0.5 * (f @ q @ f + a**2 + (c / CONFIG.norm_sd_other) ** 2)
        last = [slope.sum() + a, slope.sum() + c / CONFIG.norm_sd_other**2]
        return value, np.concatenate([onto_points.T @ slope + q @ f, last])

    options = {"maxiter": 20000, "maxfun": 40000}
    return minimize(loss, np.zeros(m + 2), jac=True, method="L-BFGS-B", options=options).fun


@pytest.mark.parametrize("truth", [physics, two_peaks])
def test_network_reaches_the_optimum_of_its_loss(truth):
    p = problem(dataset(truth, n=120))
    (fit,) = best(p)
    assert fit.loss["sum_rule"] < 0.01  # not part of lowest_loss
    assert sum(fit.loss.values()) == pytest.approx(lowest_loss(p), rel=0.02)


def test_recovers_a_two_peak_curve():
    (fit,) = best(problem(dataset(two_peaks, n=120)))
    e = np.linspace(9, 19.5, 100)
    assert np.sqrt(np.mean((fit.predict(e) - two_peaks(e)) ** 2)) < 13
    middle = fit.predict(np.array([12.0, 14.0, 16.0]))
    assert middle[1] < 0.85 * middle[2]  # the second peak survives


def test_recovers_relative_scales_and_trusts_laser_compton_data():
    def truth(e):
        return 1.2 * physics(e)

    lcs = dataset(truth, "L", source="LCS", noise=0.01)
    high = dataset(truth, "H", scale=1.25, noise=0.01, seed=1)
    (fit,) = best(problem(high, lcs))
    ratio = fit.norm[0] / fit.norm[1]  # data sets are in alphabetical order: H, L
    assert ratio == pytest.approx(1.25, rel=0.03)
    e = np.linspace(10, 19, 50)
    assert np.mean(fit.predict(e) / truth(e)) == pytest.approx(1.0, abs=0.07)


def test_negative_values_of_a_vanishing_cross_section_do_not_raise_the_fit():
    frame = dataset(lambda e: np.where(e < 17, physics(e), 0.0), hi=29, n=150)
    assert (frame["sigma_mb"] < 0).sum() > 20
    positive = frame[frame["sigma_mb"] > 0]
    with_all, without = best(problem(frame), problem(positive))
    e = np.linspace(22, 28, 30)
    assert with_all.predict(e).mean() < without.predict(e).mean()


def test_outliers_move_the_fit_less_than_with_gaussian_errors():
    frame = dataset(physics)
    spoiled = frame.copy()
    spoiled.loc[[20, 21, 22], "sigma_mb"] += 200.0
    e = np.linspace(9, 19, 60)

    def shift(config):
        clean, dirty = best(
            problem(frame, config=config), problem(spoiled, config=config), config=config
        )
        return np.abs(clean.predict(e) - dirty.predict(e)).max()

    assert shift(CONFIG) < 0.4 * shift(replace(CONFIG, t_dof=1e4))


def test_returns_to_the_baseline_far_from_the_data():
    def truth(e):
        return physics(e) * np.exp(0.4 * np.sin(e))

    p = problem(dataset(truth, hi=15))
    (fit,) = best(p)
    ratio = fit.sigma_mb / p.grid_phys_mb / np.exp(fit.amplitude)
    assert np.abs(np.log(ratio[p.grid_mev > 26])).max() < 0.06


def test_sum_rule_limits_an_absurd_scale():
    p = problem(dataset(lambda e: 4 * physics(e), noise=0.3))
    free, bound = (
        best(p, config=replace(CONFIG, trk_limit=limit))[0].sigma_mb.sum() for limit in (99, 1.3)
    )
    assert bound < 0.8 * free


def test_networks_in_a_batch_do_not_influence_each_other():
    a, b = problem(dataset(physics)), problem(dataset(lambda e: 2 * physics(e), n=20))
    alone = best(a, config=replace(CONFIG, epochs=150))[0]
    # the first network of a batch gets the same random start as a network trained alone
    # only if it is first in the internal order, so compare the converged curves
    together = best(a, b)[0]
    assert together.sigma_mb == pytest.approx(best(a)[0].sigma_mb, rel=0.05)
    assert alone.label == together.label


def test_ensemble_spreads_where_there_are_no_data():
    config = CONFIG
    p = problem(dataset(physics, hi=15), dataset(physics, "B", hi=15, seed=3), config=config)
    rng = np.random.default_rng(0)
    fits = cf.fit([p] * 12, [cf.random_draw(p, config, rng) for _ in range(12)], config)
    logs = np.log([f.sigma_mb for f in fits]).std(axis=0)
    inside = (p.grid_mev > 9) & (p.grid_mev < 14.5)
    assert logs[p.grid_mev > 24].mean() > 2.5 * logs[inside].mean()


def test_subset_and_groups():
    p = problem(dataset(physics, n=10), dataset(physics, "B", n=5, source="LCS"))
    assert np.array_equal(cf.groups(p, 2.0), p.dataset)
    only_b = cf.subset(p, p.dataset == 1)
    assert only_b.n_datasets == 1 and only_b.norm_sd.tolist() == [CONFIG.norm_sd_lcs]
    assert set(only_b.dataset) == {0} and len(only_b.energy_mev) == 5
    assert set(cf.groups(only_b, 2.0)) == {0, 1, 3, 4, 6}


def test_diverged_training_is_an_error():
    p = problem(dataset(physics))
    broken = replace(p, sigma_mb=np.full(len(p.sigma_mb), np.nan))
    with pytest.raises(FloatingPointError, match="Nd-144"):
        best(broken, config=replace(CONFIG, epochs=2))
