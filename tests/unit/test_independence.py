"""The refitted physics formula: does the fit work, and is the held-out element really absent?"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tests.helpers.invented_chart import CONFIG, world
from vauterin_repro.config.corrected import CorrectedConfig
from vauterin_repro.experiments import independence as ind
from vauterin_repro.physics import systematics as sy
from vauterin_repro.physics.gdr import SystematicsCoefficients, gdr_systematics

TRUE = SystematicsCoefficients(e1=120.0, e2=7.0, width_c=0.5, width_d=0.85, total_strength=1.1)


def resonances(nuclides, beta2=0.2):
    """A table of resonances that follow ``TRUE`` exactly."""
    rows = []
    for z, a in nuclides:
        parts = gdr_systematics(z, a, beta2, coefficients=TRUE).components
        row = {"z": z, "a": a, "mass": float(a), "s": sum(p.strength for p in parts), "d_s": 0.02}
        for i in (1, 2):
            p = parts[i - 1] if i <= len(parts) else None
            row |= {f"e{i}": p.energy if p else np.nan, f"w{i}": p.width if p else np.nan,
                    f"s{i}": p.strength if p else np.nan}  # fmt: skip
            row |= {f"d_{k}{i}": 0.1 if p else np.nan for k in ("e", "w", "s")}
        rows.append(row)
    return pd.DataFrame(rows)


SPHERICAL = [(20, 44), (28, 60), (40, 90), (50, 120), (60, 144), (82, 208)]
DEFORMED = [(66, 162), (68, 166), (74, 184), (92, 238)]


def both():
    table = pd.concat([resonances(SPHERICAL, 0.0), resonances(DEFORMED)], ignore_index=True)
    beta2 = dict.fromkeys(SPHERICAL, 0.0) | dict.fromkeys(DEFORMED, 0.2)
    return table, beta2


@pytest.mark.parametrize("on_formula", [True, False])
def test_fit_finds_the_coefficients_behind_the_data(on_formula):
    k = sy.fit(*both(), recipe=sy.Recipe(width_on_formula=on_formula))
    assert (k.e1, k.e2) == pytest.approx((TRUE.e1, TRUE.e2), rel=1e-3)
    assert (k.width_c, k.width_d) == pytest.approx((TRUE.width_c, TRUE.width_d), rel=1e-2)
    assert k.total_strength == pytest.approx(TRUE.total_strength)


def test_element_left_out_cannot_influence_its_own_coefficients():
    table, beta2 = both()
    wrong = table.copy()
    lead = wrong["z"] == 82
    wrong.loc[lead, ["e1", "w1", "s"]] *= 1.5
    assert sy.fit(table, beta2, 82) == sy.fit(wrong, beta2, 82)
    # the same change is noticed when the element is (wrongly) kept
    assert sy.fit(table, beta2) != sy.fit(wrong, beta2)


def test_natural_entries_of_the_element_are_left_out_too():
    table, beta2 = both()
    natural = table[table["z"] == 82].assign(a=0, mass=207.2, e1=20.0)
    assert sy.fit(pd.concat([table, natural]), beta2, 82) == sy.fit(table, beta2, 82)


def test_light_nuclei_and_two_peaks_outside_the_ranges_are_not_used():
    table, _ = both()
    extra = resonances([(8, 16), (48, 110)])
    used = sy._selected(pd.concat([table, extra]), sy.Recipe(), None)
    assert {(8, 16), (48, 110)}.isdisjoint(zip(used["z"], used["a"], strict=True))
    assert (66, 162) in set(zip(used["z"], used["a"], strict=True))


def invented_inputs(table):
    nuclides, points, _ = world()
    config = CorrectedConfig(gbdt=replace(CONFIG, workers=1))
    return ind.Inputs(points.reset_index(drop=True), nuclides, table, config)


def test_predictions_for_an_element_do_not_know_its_resonances():
    table, _ = both()
    wrong = table.copy()
    wrong.loc[wrong["z"] == 50, "e1"] *= 1.3
    labels = invented_inputs(table).points["label"]
    held = sorted(labels[labels.str.startswith("Sn-")].unique())
    one, other = (
        [ind.run_fold(invented_inputs(t), f, 0, held, 1)["prediction_mb"] for t in (table, wrong)]
        for f in ("left out", "all")
    )
    assert np.array_equal(*one)
    assert not np.allclose(*other)  # a leak on purpose is seen


def summary_row(what, formula, median, high, score="peak"):
    return {"scope": "main", "score": score, "formula": formula, "what": what,
            "median": median, "low_deciding": -0.05, "high_deciding": high}  # fmt: skip


@pytest.mark.parametrize(
    ("error", "high", "small", "c4"),
    [(0.104, -0.01, True, "holds"), (0.106, -0.01, False, "holds"), (0.104, 0.01, True, "not shown")],
)  # fmt: skip
def test_both_conditions_are_needed(error, high, small, c4):
    rows = [summary_row("formula", "published", 0.1, 0), summary_row("formula", "left out", error, 0)]  # fmt: skip
    for score in ("peak", "log"):
        rows.append(summary_row("trees - formula", "left out", -0.02, high, score))
        rows.append(summary_row("trees - paper", "left out", -0.02, -0.01, score))
    v = ind.verdict(pd.DataFrame(rows))
    assert (v["small_change"], v["c4"]) == (small, c4)
    assert v["independent"] == (small and c4 == "holds")
