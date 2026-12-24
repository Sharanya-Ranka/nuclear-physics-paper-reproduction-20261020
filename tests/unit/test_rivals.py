"""Rivals of the protocol: nothing leaks, the pair for C2 is matched, runs can continue."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tests.helpers.invented_chart import CONFIG, world
from tests.unit.test_independence import both
from vauterin_repro import comparison
from vauterin_repro.config.corrected import CorrectedConfig, CorrectedPinnConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation import protocol
from vauterin_repro.evaluation.decisions import CONTRADICTED, HOLDS
from vauterin_repro.experiments import rivals as ex
from vauterin_repro.experiments.independence import Inputs
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.physics.gdr import (
    LorentzianModel,
    SystematicsCoefficients,
    gdr_systematics,
    photoabsorption_cross_section,
)
from vauterin_repro.registry.protocol import load_protocol
from vauterin_repro.training import nested, rivals

RULES = load_protocol()
HELD = ["Sn-112", "Sn-116"]
EXTRA = "Sn-120"  # only the paper's selection knows it


@pytest.fixture(scope="module")
def data():
    nuclides, points, ensemble = world()
    points = points.reset_index(drop=True)
    extra = nuclides[nuclides["z"] == 50].iloc[[1]].assign(a=120)
    nuclides = pd.concat([nuclides, extra], ignore_index=True)
    features = nuclides[["z", "a"]].copy()
    for i, c in enumerate(c for c in FEATURE_COLUMNS if c != "ERG"):
        features[c] = features["z"] * (i + 1) + features["a"]
    ensemble = ensemble.assign(f_sd=0.25, f_length_mev=1.0)
    curves = ensemble[ensemble["member"] == 0][["z", "a", "label", "energy_mev", "sigma_mb"]]
    copy = curves[curves["label"] == HELD[1]].assign(a=120, label=EXTRA)
    folds = protocol.element_folds(points["label"].unique())
    return ex.Everything(
        Inputs(points, nuclides, both()[0], CorrectedConfig(gbdt=replace(CONFIG, workers=1))),
        features, pd.concat([curves, copy], ignore_index=True), ensemble,
        pd.DataFrame({"fold": range(len(folds)), "f_sd": 0.25, "f_length_mev": 1.0}),
        GbdtConfig(n_estimators=60, learning_rate=0.1, device="cpu", n_jobs=1),
    )  # fmt: skip


def fold_of(data):
    folds = protocol.element_folds(data.base.points["label"].unique())
    return next(i for i, f in enumerate(folds) if f == HELD), folds


def scaled(frame, rows, factor=3.0):
    return frame.assign(sigma_mb=frame["sigma_mb"].where(~rows, frame["sigma_mb"] * factor))


@pytest.fixture(scope="module")
def predictions(data):
    return ex.run_job(data, fold_of(data)[0], HELD, 0)


def spoiled(data, element):
    """``data`` with every measurement, curve and resonance of one element changed."""

    def rows(t):
        return t["label"].str.startswith(f"{element}-")

    r, z = data.base.resonances, {"Sn": 50, "Zr": 40}[element]
    base = replace(data.base, points=scaled(data.base.points, rows(data.base.points)),
                   resonances=r.assign(e1=r["e1"].where(r["z"] != z, r["e1"] * 1.2)))  # fmt: skip
    return replace(data, base=base, ensemble=scaled(data.ensemble, rows(data.ensemble)),
                   paper_curves=scaled(data.paper_curves, rows(data.paper_curves)))  # fmt: skip


def test_no_model_knows_anything_about_the_held_out_element(data, predictions):
    after = ex.run_job(spoiled(data, "Sn"), fold_of(data)[0], HELD, 0)
    assert set(after["model"]) == {*ex.SEEDED, ex.FORMULA, ex.LORENTZIAN, ex.SMOOTH}
    np.testing.assert_array_equal(predictions["prediction_mb"], after["prediction_mb"])
    # the same change to a training element is noticed by every model
    other = ex.run_job(spoiled(data, "Zr"), fold_of(data)[0], HELD, 0)
    same = np.isclose(predictions["prediction_mb"], other["prediction_mb"], rtol=1e-6)
    assert not pd.Series(same).groupby(predictions["model"]).all().any()


def test_isotopes_only_the_paper_knows_are_removed_with_their_element(data):
    assert EXTRA in set(data.paper_curves["label"])
    assert not rivals.outside(data.paper_curves, HELD)["label"].str.startswith("Sn-").any()


def test_other_seeds_repeat_only_the_trained_models(data, predictions):
    again = ex.run_job(data, fold_of(data)[0], HELD, 1)
    assert set(again["model"]) == set(ex.SEEDED)
    for model, group in again.groupby("model"):
        first = predictions.loc[predictions["model"] == model, "prediction_mb"]
        assert not np.allclose(first, group["prediction_mb"]), model


def evaluation(data):
    b = data.base
    return nested.evaluation_points(b.points, b.nuclides, CorrectedPinnConfig(), "corrected")


def test_matched_pair_differs_only_in_the_target(data):
    points = evaluation(data)
    direct = nested.direct_targets(points)
    curves = ex.mean_curves(data.ensemble, data.base.nuclides, nested.REFITTED)
    matched = rivals.same_energies(direct, points, curves)
    others = [c for c in direct if c != "y"]
    pd.testing.assert_frame_equal(matched[others], direct[others])
    # both describe the same invented truth, the curves with less noise
    truth = np.exp((points.loc[points["phys_mb"] > 0, "a"].to_numpy() - 113) / 60)
    assert np.std(matched["y"] / truth) < np.std(direct["y"] / truth)
    assert np.allclose(matched["y"], truth, rtol=0.1)
    with pytest.raises(ValueError, match="belong together"):
        rivals.same_energies(direct.iloc[::-1].reset_index(drop=True), points, curves)


def test_published_method_may_choose_everything_our_trees_may():
    paper = GbdtConfig()
    options = rivals.candidates(CONFIG, paper)
    assert [(c.max_depth, c.min_child_weight, c.eta) for c in options[:-1]] == list(CONFIG.candidates)  # fmt: skip
    assert all(c.trees == CONFIG.max_trees for c in options[:-1])
    last = options[-1]
    assert (last.max_depth, last.eta, last.trees) == (8, 0.008, 1200)


def test_lorentzian_finds_the_parameters_behind_the_points(data):
    true = SystematicsCoefficients(120.0, 8.0, 0.4, 0.95, 1.1)
    points = evaluation(data).assign(sigma_mb=lambda p: rivals._lorentzian(p, true))
    test = points[points["label"].isin(HELD)]
    assert np.allclose(rivals.fitted_lorentzian(points, HELD), test["sigma_mb"], rtol=0.02, atol=1)
    # one neutron only: a pure Lorentzian between the two thresholds, less above the second
    row = test[test["label"] == HELD[0]]
    pure = photoabsorption_cross_section(
        row["energy_mev"].to_numpy(),
        gdr_systematics(50, 112, 0.0, LorentzianModel.SLO, true), LorentzianModel.SLO,
    )  # fmt: skip
    between = (row["e_minus_s_n"] > 0) & (row["e_minus_s_2n"] < 0)
    assert np.allclose(row["sigma_mb"][between], pure[between])
    assert (row["sigma_mb"] <= pure + 1e-9).all()


def test_smoother_keeps_a_constant_and_follows_neighbours(data):
    points = evaluation(data)
    direct = nested.direct_targets(points)
    held = points["label"].isin(HELD)
    flat = rivals.smooth_ratio(points, direct.assign(y=1.3), HELD, 0, 3)
    assert np.allclose(flat, 1.3 * points.loc[held, "phys_mb"])
    smooth = rivals.smooth_ratio(points, direct, HELD, 0, 3)
    sigma, phys = points.loc[held, "sigma_mb"], points.loc[held, "phys_mb"]
    assert np.mean((smooth - sigma) ** 2) < np.mean((phys - sigma) ** 2)


def test_library_values_come_from_the_ground_state_and_gaps_stay_gaps():
    curve = {"z": 50, "a": 112, "energy_mev": [10.0, 12.0, 14.0], "gamma_n_mb": [0.0, 10.0, np.nan]}  # fmt: skip
    curves = pd.concat([pd.DataFrame(curve).assign(isomer=0),
                        pd.DataFrame(curve).assign(isomer=1, gamma_n_mb=99.0)])  # fmt: skip
    points = pd.DataFrame({"z": 50, "a": [112, 112, 112, 116], "energy_mev": [11, 13, 20, 11]})
    values = rivals.library_values(points, curves)
    assert values[0] == 5.0
    assert np.isnan(values[1:]).all()


def test_an_isotope_a_library_covers_partly_is_not_scored():
    points = pd.DataFrame(
        {"z": 50, "a": [112, 112, 116], "label": ["Sn-112", "Sn-112", "Sn-116"],
         "energy_mev": [11.0, 29.0, 11.0], "sigma_mb": 5.0, "error_mb": 1.0, "weight": 1.0,
         "peak_mb": 5.0}
    )  # fmt: skip
    curves = pd.concat(
        pd.DataFrame({"z": 50, "a": a, "isomer": 0, "energy_mev": [10.0, 12.0],
                      "gamma_n_mb": 5.0, "library": "L"}) for a in (112, 116)
    )  # fmt: skip
    assert list(ex.library_scores(points, curves)["label"]) == ["Sn-116"]


def test_points_the_log_score_cannot_use_are_counted():
    rows = pd.DataFrame(
        {"model": "m", "split": "element", "repeat": 0, "label": "Sn-112", "error_mb": 1.0,
         "weight": 1.0, "peak_mb": 10.0, "sigma_mb": [10.0, 10.0, 0.5],
         "prediction_mb": [10.0, 0.0, 0.0]}
    )  # fmt: skip
    scores = ex.scores_per_seed(rows)
    assert scores["log_omitted"].item() == 0.5  # 0.5 mb is below 10 % of the peak
    assert scores["ln_rms"].item() == 0


def invented_scores(better):
    """35 elements x 2 isotopes; the measured-point trees win by ``better``."""
    rng = np.random.default_rng(0)
    labels = [f"E{e}-{100 + i}" for e in range(35) for i in range(2)]
    level = {ex.MEASURED: 0.09, ex.NETWORK: 0.09, ex.OWN_GRID: 0.09}
    rows = [
        {"model": m, "label": x, "relative_rmse": value + rng.normal(0, 0.002),
         "ln_rms": 3 * value + rng.normal(0, 0.002)}
        for m in (*ex.SEEDED, ex.FORMULA, ex.LORENTZIAN, ex.SMOOTH)
        for value in [level.get(m, 0.09 + better)]
        for x in labels
    ]  # fmt: skip
    return pd.DataFrame(rows), pd.Series({x: int(x.split("-")[1]) for x in labels})


@pytest.mark.parametrize(("better", "c4"), [(0.02, HOLDS), (-0.02, CONTRADICTED)])
def test_claims_follow_from_the_scores(better, c4):
    scores, mass = invented_scores(better)
    table = ex.differences(scores, mass, RULES, [])
    assert ex.verdicts(table) == {"C1": HOLDS, "C2": HOLDS, "C4": c4}
    main = table[(table["scope"] == "main") & (table["unit"] == "element")]
    assert (main["claim"] != "").sum() == 1 + 2 + 6
    assert (main["low_deciding"] <= main["low"]).all()


def test_the_protocol_names_models_that_exist():
    for _, _, first, second in ex._pairs(RULES):
        assert {first, second} <= {*ex.SEEDED, ex.FORMULA}


def test_missing_scores_of_a_model_are_an_error():
    scores, mass = invented_scores(0.02)
    gone = (scores["model"] == ex.PAPER) & (scores["label"] == "E3-100")
    with pytest.raises(ValueError, match="missing"):
        ex.differences(scores[~gone], mass, RULES, [])


def test_run_continues_and_refuses_folds_made_with_other_inputs(data, tmp_path, monkeypatch):
    calls = []

    def quick(_, fold, held, repeat):
        calls.append((fold, repeat))
        return pd.DataFrame({"label": held, "fold": fold, "repeat": repeat})

    class Here:
        """Runs the jobs in this process."""

        def __init__(self, *_, initializer, initargs, **__):
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def submit(self, function, *args):
            function(*args)
            return self

        def result(self):
            return None

    monkeypatch.setattr(ex, "run_job", quick)
    monkeypatch.setattr(ex, "ProcessPoolExecutor", Here)
    monkeypatch.setattr(ex, "as_completed", list)
    folds = [["Sn-112"], ["Zr-90"]]
    first = ex.predict_all(data, folds, 2, tmp_path)
    assert len(calls) == 4 and len(first) == 4
    (tmp_path / "folds/1-00.parquet").unlink()
    pd.testing.assert_frame_equal(ex.predict_all(data, folds, 2, tmp_path), first)
    assert calls[4:] == [(0, 1)]
    with pytest.raises(RuntimeError, match="other inputs"):
        ex.predict_all(spoiled(data, "Sn"), folds, 2, tmp_path)


def test_a_few_odd_nuclei_do_not_decide_the_lorentzian(data):
    true = SystematicsCoefficients(120.0, 8.0, 0.4, 0.95, 1.1)
    points = evaluation(data).assign(sigma_mb=lambda p: rivals._lorentzian(p, true))
    odd = scaled(points, points["label"].isin(["Zr-90", "Mo-94"]), 4.0)
    test = points[points["label"].isin(HELD)]
    guess = rivals.fitted_lorentzian(odd, HELD)
    assert np.sqrt(np.mean((guess - test["sigma_mb"]) ** 2)) < 0.05 * test["sigma_mb"].max()


def test_report_shows_every_part_of_a_claim():
    scores, mass = invented_scores(0.02)
    table = ex.differences(scores, mass, RULES, [])
    outcomes = comparison.claim_outcomes(table)
    assert outcomes["C4"][0].count("against") == 6 and outcomes["C4"][1] == HOLDS
    assert outcomes["C4"][0].endswith("On the full range of masses: holds.")
    middle = ex.medians(scores.assign(log_omitted=0.0), mass, RULES)
    seeds = pd.DataFrame({"model": ex.PAPER, "repeat": [0, 1], "peak": [0.1, 0.12], "log": 0.3})
    numbers = comparison.rival_numbers(middle, table, seeds)
    assert numbers["riv paper seeds peak"] == "10.0 to 12.0"
    key = "riv trees on measured points - paper, tuned peak main element"
    assert numbers[key].startswith("$-2.") and " to " in numbers[f"{key} range"]
