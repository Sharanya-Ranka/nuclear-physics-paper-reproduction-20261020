import numpy as np
import pandas as pd
import pytest

from tests.unit.test_corrected_pinn import CONFIG, dataset, physics, problem
from vauterin_repro.corrected_pipeline import choose_settings
from vauterin_repro.training import left_out as lo


def test_whole_data_sets_are_left_out():
    p = problem(
        *(dataset(physics, name, n=n) for name, n in zip("ABCDEFG", range(10, 17), strict=True))
    )
    folds = lo.left_out_folds(p, 2.0)
    assert len(folds) == 5
    assert (np.sum([f.test for f in folds], axis=0) == 1).all()
    for f in folds:
        assert not set(p.dataset[f.test]) & set(p.dataset[~f.test])
        assert len(f.training.energy_mev) == (~f.test).sum()


def test_blocks_are_left_out_for_a_single_data_set():
    p = problem(dataset(physics, n=61))
    folds = lo.left_out_folds(p, 2.0)
    assert (np.sum([f.test for f in folds], axis=0) == 1).all()
    for f in folds:
        blocks = np.floor((p.energy_mev - p.energy_mev.min()) / 2.0)
        assert not set(blocks[f.test]) & set(blocks[~f.test])


def test_folds_without_enough_training_data_are_skipped():
    p = problem(dataset(physics, n=30), dataset(physics, "B", n=4))
    assert [int(f.test.sum()) for f in lo.left_out_folds(p, 2.0)] == [4]


def test_changing_left_out_data_does_not_change_the_fit():
    clean = [dataset(physics, "A", n=25), dataset(physics, "B", n=25, seed=1)]
    altered = [clean[0], clean[1].assign(sigma_mb=lambda d: 5 * d["sigma_mb"] + 100)]
    e = np.linspace(8, 25, 50)
    curves = []
    for frames in (clean, altered):
        p = problem(*frames)
        (fold,) = [f for f in lo.left_out_folds(p, 2.0) if set(p.dataset[f.test]) == {1}]
        curves.append(lo.corrected_curves([fold], CONFIG)[0](e))
    assert np.array_equal(*curves)


def test_regions():
    names = lo.region(np.array([8.0, 9.8, 9.9, 13.9, 14.0]), 7.8, 13.9)
    assert names.tolist() == ["threshold", "threshold", "peak", "peak", "above_s2n"]


def test_scores():
    p = problem(dataset(physics, "A", n=25, noise=1e-9), dataset(physics, "B", n=25, noise=1e-9))
    folds = lo.left_out_folds(p, 2.0)
    s_2n = {"Nd-144": 13.9}
    good = lo.score_points(folds, [physics] * 2, s_2n, CONFIG, "good")
    bad = lo.score_points(folds, [lambda e: 1.2 * physics(e)] * 2, s_2n, CONFIG, "bad")
    table = lo.per_isotope(pd.concat([good, bad])).set_index("model")
    assert table.loc["good", "relative_rmse"] == pytest.approx(0, abs=1e-6)
    expected = 0.2 * np.sqrt(np.mean(physics(np.linspace(8, 20, 25)) ** 2))
    peak = np.quantile(p.sigma_mb, 0.98)
    assert table.loc["bad", "relative_rmse"] == pytest.approx(expected / peak, rel=1e-3)
    assert table.loc["good", "nll"] < table.loc["bad", "nll"]


def test_settings_use_only_the_given_isotopes():
    rows = [("a", 0.5, 1.0), ("a", 1.0, 3.0), ("b", 0.5, 9.0), ("b", 1.0, 2.0)]
    scores = pd.DataFrame(rows, columns=["label", "f_sd", "nll"]).assign(f_length_mev=2.0)
    assert choose_settings(scores) == (1.0, 2.0)
    assert choose_settings(scores, {"a"}) == (0.5, 2.0)
