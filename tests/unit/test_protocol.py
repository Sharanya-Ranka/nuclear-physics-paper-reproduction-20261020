import numpy as np
import pandas as pd
import pytest

from vauterin_repro.evaluation import protocol as pr

LABELS = [
    "Sn-112",
    "Sn-120",
    "Pb-208",
    "Pb-206",
    "Ni-60",
    "Ni-58",
    "S-34",
    "Y-89",
    "Zr-90",
    "Au-197",
    "U-238",
]


@pytest.mark.parametrize("name", ["isotope-0", "isotope-4", "element"])
def test_every_isotope_is_held_out_once(name):
    held = [x for fold in pr.outer_splits(LABELS)[name] for x in fold]
    assert sorted(held) == sorted(LABELS)


def test_elements_are_never_split_and_similar_names_not_mixed():
    folds = pr.element_folds(LABELS)
    assert len(folds) == 8
    assert ["S-34"] in folds and ["Sn-112", "Sn-120"] in folds


def test_folds_depend_on_the_seed_only():
    assert pr.isotope_folds(LABELS, 1) == pr.isotope_folds(LABELS[::-1], 1)
    assert pr.isotope_folds(LABELS, 1) != pr.isotope_folds(LABELS, 2)


def points(prediction, sigma, label="A-1", model="m", split="element", error=2.0, weight=1.0):
    return pd.DataFrame(
        {"model": model, "split": split, "label": label, "sigma_mb": sigma, "error_mb": error,
         "prediction_mb": prediction, "weight": weight, "peak_mb": 100.0}
    )  # fmt: skip


def test_scores_by_hand():
    row = pr.isotope_scores(points([110.0, 0.0, 5.0], [100.0, 50.0, 1.0])).iloc[0]
    assert row["relative_rmse"] == pytest.approx(np.sqrt((0.1**2 + 0.5**2 + 0.04**2) / 3))
    assert row["chi2_per_point"] == pytest.approx((25 + 625 + 4) / 3)
    assert row["ln_rms"] == pytest.approx(np.log(1.1))  # zero prediction and small value left out


def test_weights():
    row = pr.isotope_scores(points([110.0, 200.0], [100.0, 100.0], weight=[1.0, 0.0])).iloc[0]
    assert row["relative_rmse"] == pytest.approx(0.1)


def test_isotopes_count_equally_and_repeats_are_averaged():
    frames = [points([110.0] * 500, [100.0] * 500, "A-1", split=f"isotope-{i}") for i in range(2)]
    frames += [points([130.0 + 20 * i], [100.0], "B-1", split=f"isotope-{i}") for i in range(2)]
    scores = pr.average_repeats(pr.isotope_scores(pd.concat(frames)))
    assert len(scores) == 2
    out = pr.summary(scores).iloc[0]
    assert out["scheme"] == "isotope" and out["median"] == pytest.approx((0.1 + 0.4) / 2)


def test_comparison():
    rng = np.random.default_rng(0)
    frames = []
    for i in range(40):
        noise = rng.normal(0, 10)
        for model, extra in (("ref", 0.0), ("same", 0.0), ("worse", 5.0)):
            frames.append(points([100 + abs(noise) + extra], [100.0], f"X-{i}", model))
    scores = pr.average_repeats(pr.isotope_scores(pd.concat(frames)))
    assert pr.compare(scores, "same", "ref")["better"].item() == "not shown"
    worse = pr.compare(scores, "worse", "ref").iloc[0]
    assert worse["better"] == "no, worse" and worse["difference"] == pytest.approx(0.05)
    assert pr.compare(scores, "ref", "worse")["better"].item() == "yes"


def test_mass_regions_cover_the_scope():
    assert pr.mass_region(30) == "30-69" and pr.mass_region(70) == "70-119"
    assert pr.mass_region(250) == "220-250"
    with pytest.raises(ValueError, match="outside"):
        pr.mass_region(29)
