import numpy as np
import pandas as pd
import pytest

from vauterin_repro.verification import marker_bias, prediction_scores as ps
from vauterin_repro.verification.report import compare_curves

GRID = np.round(np.linspace(0, 30, 301), 6)


def bump(height, centre=14.0):
    return height * np.exp(-((GRID - centre) ** 2) / 8)


@pytest.fixture
def scored():
    showcase = pd.concat(
        pd.DataFrame({"label": k, "energy_mev": GRID, "main": bump(100), "ci_median": bump(80)})
        for k in ("Aa-1", "Bb-2", "Cc-3", "Dd-4")
    )
    split = pd.DataFrame(
        {"label": ["Aa-1", "Bb-2", "Cc-3"], "subset": ["train", "validation", "test"]}
    )
    paper = {
        k: pd.DataFrame({"x": GRID, "y": bump(100)}) for k in ("Aa-1", "Bb-2", "Cc-3", "Dd-4")
    }
    return ps.score_curves(showcase, split, paper, compare_curves).set_index(["label", "curve"])


def test_a_trained_isotope_is_never_called_a_prediction(scored):
    main = scored.xs("main", level="curve")["is_prediction"]
    assert main.to_dict() == {"Aa-1": False, "Bb-2": False, "Cc-3": True, "Dd-4": True}
    assert scored.xs("held-out", level="curve")["is_prediction"].all()


def test_both_curves_are_scored_and_the_headline_is_not_the_better_one(scored):
    assert scored.loc[("Aa-1", "main"), "rel_rmse"] == pytest.approx(0, abs=1e-9)
    assert scored.loc[("Aa-1", ps.HEADLINE), "rel_rmse"] > 0.03
    assert ps.HEADLINE == "held-out"


def test_weighted_median():
    assert marker_bias.weighted_median(np.array([5.0, 1.0, 9.0]), np.array([1, 5, 1])) == 1.0
    assert marker_bias.weighted_median(np.array([3.0, 1.0, 2.0]), np.ones(3)) == 2.0


def test_digitising_recovers_isolated_markers(tmp_path):
    a = np.array([20.0, 60, 100, 140, 180, 220])
    y = np.array([10.0, 150, 60, 100, 30, 80])
    blobs = marker_bias.digitise_own(a, y, tmp_path).sort_values("x")
    assert blobs["x"].to_numpy() == pytest.approx(a, abs=1.0)
    assert blobs["y"].to_numpy() == pytest.approx(y, abs=1.0)
    assert (blobs["n_markers"] == 1).all()


def test_weighting_repairs_the_median_of_crowded_markers(tmp_path):
    rng = np.random.default_rng(0)
    a = np.arange(10, 240, 1.6)
    y = np.clip(rng.exponential(12, len(a)) * a / 120, 0.3, 190)
    blobs = marker_bias.digitise_own(a, y, tmp_path)
    truth = np.median(y)
    weighted, naive = marker_bias.median_of_blobs(blobs), blobs["y"].median()
    assert abs(weighted - truth) < abs(naive - truth)
    assert weighted == pytest.approx(truth, rel=0.35)
