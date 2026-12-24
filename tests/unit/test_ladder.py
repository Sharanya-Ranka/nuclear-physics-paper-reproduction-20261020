"""Steps of the correction ladder on the invented chart of nuclei."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from invented_chart import CONFIG, world

from vauterin_repro.ablation import add_inputs, ensemble_curves
from vauterin_repro.config.corrected import CorrectedPinnConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.models.corrected_pinn import CorrectedProblem
from vauterin_repro.training import ladder, nested
from vauterin_repro.training.corrected_fit import best_fit_draw, fit, grid_for

HELD = ["Mo-94", "Sn-116", "Te-120"]


def inputs_from(nuclides, points, ensemble):
    names = [c for c in FEATURE_COLUMNS if c != "ERG"]
    features = nuclides[["z", "a"]].copy()
    for i, c in enumerate(names):  # invented, but smooth in Z and A
        features[c] = features["z"] * (i + 1) + features["a"]
    curves = add_inputs(ensemble_curves(ensemble), nuclides, features)
    evaluation = nested.evaluation_points(points, nuclides, CorrectedPinnConfig(), "corrected")
    evaluation = evaluation.merge(features, on=["z", "a"]).assign(ERG=lambda d: d["energy_mev"])
    limits = points.groupby("label")["energy_mev"].agg(["min", "max"])
    names = {v.curves for v in (*ladder.ADDED, *ladder.REMOVED)}
    paper = GbdtConfig(n_estimators=60, learning_rate=0.1, device="cpu", n_jobs=2)
    return ladder.Inputs(dict.fromkeys(names, curves), limits, evaluation, CONFIG, paper)


@pytest.fixture(scope="module")
def inputs():
    return inputs_from(*world())


def test_each_step_changes_one_thing():
    fields = ("curves", "measured_only", "all_features", "ratio", "tuned")
    changes = [
        [f for f in fields if getattr(a, f) != getattr(b, f)]
        for a, b in zip(ladder.ADDED, ladder.ADDED[1:], strict=False)
    ]
    assert changes == [
        ["curves"], ["curves"], ["measured_only"], ["all_features", "ratio"], ["tuned"]
    ]  # fmt: skip
    for v in ladder.REMOVED:
        assert sum(getattr(v, f) != getattr(ladder.FULL, f) for f in fields) == 1


def test_targets_of_the_variants(inputs):
    whole = ladder.training_rows(inputs, ladder.ADDED[0])
    assert whole.groupby("label").size().eq(301).all()
    assert (whole.loc[whole["phys_mb"] == 0, "y"] == 0).all()
    inside = ladder.training_rows(inputs, ladder.FULL)
    assert inside["energy_mev"].between(9, 20).all()
    assert np.allclose(np.exp(inside["y"]) * inside["phys_mb"], inside["sigma_mb"])
    assert inside.groupby("label")["weight"].sum().to_numpy() == pytest.approx(1)


@pytest.mark.parametrize("variant", [ladder.ADDED[0], ladder.ADDED[4], ladder.FULL],
                         ids=lambda v: v.name)  # fmt: skip
def test_no_variant_sees_the_held_out_isotopes(inputs, variant):
    predict = ladder.tuned_prediction if variant.tuned else ladder.paper_prediction
    table = ladder.training_rows(inputs, variant)
    before = predict(inputs, variant, table, HELD, 0)
    spoiled_table = table.copy()
    spoiled_table.loc[table["label"].isin(HELD), "y"] = 99.0
    points = inputs.points.copy()
    points.loc[points["label"].isin(HELD), "sigma_mb"] = 1e4
    after = predict(replace(inputs, points=points), variant, spoiled_table, HELD, 0)
    np.testing.assert_array_equal(before, after)


def test_run_gives_every_variant_every_point(inputs):
    variants = (ladder.ADDED[0], ladder.FULL)
    folds = [(0, 0, HELD[:1]), (0, 1, HELD[1:])]
    out = ladder.run_ladder(lambda _: inputs, folds, variants, "element")
    n = inputs.points["label"].isin(HELD).sum()
    assert out.groupby("model").size().to_dict() == {v.name: n for v in variants}
    assert np.isfinite(out["prediction_mb"]).all()


def test_equal_weights_follow_the_mean_and_the_corrected_fit_does_not():
    """90 points of a low table and 10 of a high one: the squared error goes with the crowd."""
    config = CorrectedPinnConfig(epochs=400, device="cpu", f_sd=0.25, f_length_mev=4.0)
    grid = grid_for(8.0, config)
    energy = np.concatenate([np.linspace(12, 16, 90), np.linspace(12, 16, 10)])
    sigma = np.where(np.arange(100) < 90, 80.0, 120.0)
    p = CorrectedProblem(
        "X-100", 45, 100, 8.0, energy, sigma, 0.03 * sigma, (np.arange(100) >= 90).astype(int),
        np.array([0.15, 0.15]), np.full(100, 100.0), grid, np.full(len(grid), 100.0), 1e9,
    )  # fmt: skip
    plain, draw = ladder.equal_weights(p, config)
    crowd = fit([plain], [draw], ladder.gaussian(config))[0].predict(np.array([14.0]))[0]
    fair = fit([p], [best_fit_draw(p, config)], config)[0].predict(np.array([14.0]))[0]
    assert crowd == pytest.approx(84, abs=2)
    assert fair > crowd + 5


def test_ensemble_curves_are_zero_below_threshold():
    members = pd.DataFrame({"z": 1, "a": 2, "label": "X", "member": [0, 1],
                            "energy_mev": 10.0, "sigma_mb": [1.0, 4.0]})  # fmt: skip
    out = ensemble_curves(members).set_index("energy_mev")
    assert out.loc[10.0, "sigma_mb"] == pytest.approx(2)
    assert out["sigma_mb"].drop(10.0).eq(0).all()


def test_isotopes_that_are_not_scored_leave_with_their_element(inputs):
    table = ladder.training_rows(inputs, ladder.FULL)
    known = ladder.known_labels(table, ["Sn-116"])
    assert {"Sn-112", "Sn-116"} <= set(table["label"])
    assert not any(x.startswith("Sn-") for x in known) and "Te-120" in known
