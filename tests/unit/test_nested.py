"""Second stage on an invented chart of nuclei with a known correction to the baseline."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from invented_chart import CONFIG, world

from vauterin_repro.config.corrected import CorrectedPinnConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation import protocol
from vauterin_repro.evaluation.applicability import dissimilarity
from vauterin_repro.models import corrected_gbdt as cg
from vauterin_repro.physics.nuclide import Nuclide
from vauterin_repro.training import nested


def tables(nuclides, points, ensemble):
    evaluation = nested.evaluation_points(points, nuclides, CorrectedPinnConfig(), "corrected")
    curves = ensemble.groupby(["label", "z", "a", "energy_mev"])["sigma_mb"].mean().reset_index()
    curves["n"] = curves["a"] - curves["z"]
    return nested.Tables(
        cg.build_targets(ensemble, points, nuclides, CONFIG),
        nested.direct_targets(evaluation), evaluation, curves, CONFIG,
    )  # fmt: skip


@pytest.fixture(scope="module")
def known():
    return tables(*world())


def scores_of(frame):
    out = protocol.isotope_scores(frame)
    return out.groupby("model")["relative_rmse"].median()


def test_targets_stay_inside_the_measured_range(known):
    energy = known.targets["e_minus_s_n"] + known.targets["s_n"]
    assert energy.between(9, 20).all() and (known.targets["e_minus_s_n"] > 0).all()
    assert known.targets.groupby("label")["weight"].sum().to_numpy() == pytest.approx(1)


def test_learns_a_real_correction_and_covers_it(known):
    held = ["Mo-94", "Sn-116", "Nd-138", "Te-120"]
    frame, info, _ = nested.run_fold(known, "element", held, 0)
    assert set(frame["label"]) == set(held)
    score = scores_of(frame)
    assert score["corrected"] < 0.6 * score["physics baseline"]
    assert info["scale_95"] >= info["scale_68"] > 0
    c = frame[frame["model"] == "corrected"]
    inside = np.abs(c["sigma_mb"] - c["prediction_mb"]) <= c["scale_95"] * c["sd_mb"]
    assert inside.mean() > 0.9


def test_no_skill_when_the_correction_is_random():
    frame, _, _ = nested.run_fold(tables(*world(1, truth=False)), "element", ["Mo-94", "Sn-116", "Nd-138", "Te-120", "Pd-107"], 0)  # fmt: skip
    score = scores_of(frame)
    assert score["corrected"] > 0.8 * score["physics baseline"]


def test_held_out_data_change_nothing_that_was_fitted(known):
    """Tuning, calibration and predictions must not depend on held-out measurements."""
    held = ["Sn-112", "Sn-116"]

    def spoil(frame, columns, factor):
        out = frame.copy()
        rows = out["label"].isin(held)
        out.loc[rows, columns] = out.loc[rows, columns] * factor + 7
        return out

    y = [c for c in known.targets if c.startswith("y")]
    spoiled = replace(
        known,
        targets=spoil(known.targets, y, 3), direct=spoil(known.direct, ["y"], 3),
        points=spoil(known.points, ["sigma_mb", "error_mb"], 2),
        curves=spoil(known.curves, ["sigma_mb"], 2),
    )  # fmt: skip
    clean, info, _ = nested.run_fold(known, "element", held, 0)
    dirty, info_dirty, _ = nested.run_fold(spoiled, "element", held, 0)
    assert info == info_dirty
    assert np.array_equal(clean["prediction_mb"], dirty["prediction_mb"])
    assert np.array_equal(clean["spread"].dropna(), dirty["spread"].dropna())


def test_nearest_isotope(known):
    test = known.points[known.points["label"] == "Sn-112"]
    train = sorted(set(known.points["label"]) - {"Sn-112"})
    # Cd-111 is 2 protons and 1 neutron away, Sn-116 is 4 neutrons away
    curve = known.curves[known.curves["label"] == "Cd-111"]
    expected = np.interp(test["energy_mev"], curve["energy_mev"], curve["sigma_mb"])
    assert nested.nearest_prediction(known, train, test) == pytest.approx(expected)


def test_result_is_independent_of_the_number_of_workers(known):
    splits = {"isotope-0": [["Sn-112"], ["Mo-94"]]}
    small = replace(known, config=replace(CONFIG, candidates=((2, 1.0, 0.1),), members=2))
    one, two = (
        nested.run_all(replace(small, config=replace(small.config, workers=w)), splits)[0]
        for w in (1, 2)
    )
    pd.testing.assert_frame_equal(one, two)


def test_curves_are_predicted_without_measurements(known):
    nuclides = world()[0].assign(
        label=lambda d: [Nuclide(z, a).label for z, a in zip(d["z"], d["a"], strict=True)]
    )
    extra = nested.grid_points(nuclides, ["Sn-112"])
    with_grid = replace(known, points=pd.concat([known.points, extra], ignore_index=True))
    plain, info, importance = nested.run_fold(known, "showcase", ["Sn-112"], 0)
    frame, info_grid, _ = nested.run_fold(with_grid, "showcase", ["Sn-112"], 0)
    assert info == info_grid
    grid = frame[(frame["set"] == nested.GRID_SET) & (frame["model"] == "corrected")]
    assert len(grid) == 301 and (grid.loc[grid["energy_mev"] < 7, "prediction_mb"] == 0).all()
    measured = frame[(frame["set"] != nested.GRID_SET) & (frame["model"] == "corrected")]
    expected = plain.loc[plain["model"] == "corrected", "prediction_mb"]
    assert np.array_equal(measured["prediction_mb"], expected)
    rise = importance.set_index("group")["rise"]
    assert rise["Z and N"] > 0.02 and rise["Z and N"] > 3 * rise["deformation"]


def test_distance_to_the_training_isotopes():
    training = world()[0].assign(n=lambda d: d["a"] - d["z"])
    new = pd.DataFrame(
        [dict(training.iloc[3]), {**training.iloc[3], "z": 37, "n": 57, "s_n": 3.0, "s_2n": 9.0}],
        index=["same", "exotic"],
    )
    index, limit = dissimilarity(training, new)
    assert index["same"] == 0 and index["exotic"] > limit > 0


def test_the_paper_method_loses_all_isotopes_of_a_held_out_element(known, monkeypatch):
    points = known.points.assign(z=known.points["z"].astype(int), a=known.points["a"].astype(int))
    curves = points.drop_duplicates("label")[["z", "a", "label"]].assign(
        energy_mev=10.0, sigma_mb=1.0
    )
    extra = pd.DataFrame({"z": [50], "a": [120], "label": "Sn-120", "energy_mev": 10.0, "sigma_mb": 1.0})  # fmt: skip
    curves = pd.concat([curves, extra], ignore_index=True)
    seen = []

    def fit(table, split, *_):
        seen.append({k for part in (split.train, split.validation, split.test) for k in part})
        return None, None

    monkeypatch.setattr(nested.paper_gbdt, "fit", fit)
    monkeypatch.setattr(nested.paper_gbdt, "predict", lambda _, rows: np.zeros(len(rows)))
    monkeypatch.setattr(nested.paper_gbdt, "training_table", lambda c, _: c)
    held = ["Sn-112", "Sn-116"]
    splits = {"element": [held], "isotope-0": [held]}
    nested.paper_predictions(replace(known, points=points), splits, curves, curves[["z", "a"]], GbdtConfig())  # fmt: skip
    assert not any(z == 50 for z, _ in seen[0])
    assert (50, 120) in seen[1]  # single isotopes held out: relatives may stay
