import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from vauterin_repro.physics import branching as br
from vauterin_repro.physics.baseline import REFITTED, baseline_inputs, sigma_phys
from vauterin_repro.physics.gdr import PUBLISHED, LorentzianModel

SN, S2N, A = 7.368, 14.106, 208


@pytest.mark.parametrize("energy", [14.2, 16.0, 20.0, 30.0])
def test_closed_form_equals_numerical_integration(energy):
    t = float(br.temperature(energy, SN, A))

    def spectrum(e):
        return e * np.exp(-e / t)

    single = quad(spectrum, energy - S2N, energy - SN)[0]
    total = quad(spectrum, 0, energy - SN)[0]
    assert br.one_neutron_probability(energy, SN, S2N, A, nonstatistical=0) == pytest.approx(
        single / total
    )


def test_limits():
    e = np.array([0.0, SN, SN + 1e-6, 10.0, S2N, 100.0])
    p = br.one_neutron_probability(e, SN, S2N, A)
    assert p[:2] == pytest.approx([0, 0]) and p[2:5] == pytest.approx([1, 1, 1])
    assert p[-1] == pytest.approx(br.NONSTATISTICAL_FRACTION, abs=0.01)


def test_decreases_above_s2n():
    p = br.one_neutron_probability(np.linspace(S2N, 30, 200), SN, S2N, A)
    assert (np.diff(p) < 0).all() and (p > br.NONSTATISTICAL_FRACTION).all()


def test_series_joins_the_closed_form():
    x = np.array([0.9999e-3, 1.0001e-3])
    low, high = br.evaporation_integral(x)
    assert high / low == pytest.approx((x[1] / x[0]) ** 2, rel=1e-5)


def test_wrong_thresholds_are_refused():
    with pytest.raises(ValueError, match="S_2n"):
        br.one_neutron_probability(10.0, 8.0, 7.0, 100)


def test_baseline_threshold_and_size():
    e = np.linspace(0, 30, 301)
    s = sigma_phys(e, 82, A, 0.0, SN, S2N)
    assert (s[e <= SN] == 0).all() and (s[e > SN + 0.1] > 0).all()
    assert 12.5 < e[s.argmax()] < 14.5 and 400 < s.max() < 800


def test_baseline_inputs():
    row = {"z": 28, "a": 60, "beta_deformation": np.nan, "Deform": 0.1, "Sn": 11.4,
           "S2n": 20.4, "Sp": 9.5, "Sp_daughter": 8.6}  # fmt: skip
    table = baseline_inputs(pd.DataFrame([row, {**row, "S2n": np.nan}]))
    assert len(table) == 1
    assert table.loc[0, "beta2"] == 0.1 and table.loc[0, "s_np"] == pytest.approx(20.0)


def test_baseline_uses_our_fit_unless_told_otherwise():
    e = np.linspace(9, 20, 30)
    args = (e, 82, 208, 0.0, 7.37, 14.11)
    assert np.array_equal(sigma_phys(*args), sigma_phys(*args, coefficients=REFITTED))
    published = PUBLISHED[LorentzianModel.SMLO]
    change = sigma_phys(*args, coefficients=published) / sigma_phys(*args) - 1
    assert 0.001 < np.abs(change).max() < 0.2
