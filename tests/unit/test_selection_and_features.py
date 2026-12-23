"""Selection rules (both profiles) and the mass-derived Table 2 features."""

from dataclasses import replace

import pandas as pd
import pytest

from vauterin_repro.config.data import DataConfig, ExforSelection, SelectionProfile
from vauterin_repro.datasets.exfor_selection import _drop_reasons
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS, build_nuclide_features


def points() -> pd.DataFrame:
    base = {
        "z": 28,
        "a": 60,
        "energy_heading": "EN",
        "sf5": "",
        "sf8": "",
        "sf9": "",
        "dataset_id": "X-001-0",
        "entry": "X",
        "energy_mev": 15.0,
        "sigma_mb": 50.0,
    }
    rows = [
        {**base, "quantity": "gn"},  # kept
        {**base, "quantity": "gn-par"},  # partial
        {**base, "quantity": "gn", "sf9": "EVAL"},  # evaluated
        {**base, "quantity": "gn", "sf8": "BRA"},  # flux average
        {**base, "quantity": "gn", "energy_heading": "EN-MAX"},  # end-point energy only
        {**base, "quantity": "gn", "energy_mev": 35.0},  # above 30 MeV
        {**base, "quantity": "gn", "a": 4},  # too light
        {**base, "quantity": "gn", "dataset_id": "G0003-003-0"},  # excluded by hand
    ]
    return pd.DataFrame(rows)


def test_paper_profile_keeps_partial_and_evaluated() -> None:
    reasons = _drop_reasons(points(), DataConfig()).tolist()
    assert reasons[:3] == ["", "", ""]
    assert reasons[3].startswith("SF8")
    assert reasons[4].startswith("no photon energy")
    assert reasons[5].startswith("energy outside")
    assert reasons[6].startswith("A outside")
    assert reasons[7].startswith("excluded by hand")


def test_clean_profile_drops_partial_and_evaluated() -> None:
    cfg = replace(DataConfig(), selection=ExforSelection.for_profile(SelectionProfile.CLEAN))
    reasons = _drop_reasons(points(), cfg).tolist()
    assert reasons[0] == ""
    assert reasons[1].startswith("profile: partial")
    assert reasons[2].startswith("profile: evaluated")


@pytest.fixture
def features() -> pd.DataFrame:
    # mass excesses (MeV) of a small chain, enough for Ni-60 and its neighbours
    me = {
        (28, 58): -60.228,
        (28, 59): -61.156,
        (28, 60): -64.472,
        (28, 61): -64.221,
        (27, 59): -62.229,
        (29, 61): -61.984,
        (26, 58): -62.153,
        (27, 58): -59.846,
    }
    ame = pd.DataFrame(
        [{"z": z, "a": a, "mass_excess_mev": v, "bea_mev": 8.7} for (z, a), v in me.items()]
    )
    nubase = pd.DataFrame(
        {"z": [28], "a": [60], "spin": [0.0], "parity": [1.0], "decay_const_per_s": [0.0]}
    )
    frdm = pd.DataFrame({"z": [28], "a": [60], "frdm_emic_mev": [0.12], "frdm_beta2": [0.0]})
    bskg3 = pd.DataFrame(
        {
            "z": [28],
            "a": [60],
            "bskg3_beta20": [0.17],
            "bskg3_beta22": [0.0],
            "bskg3_gamma_deg": [30.0],
            "bskg3_rch_fm": [3.83],
        }
    )
    rms = pd.DataFrame(
        {"z": [28], "a": [60], "rms_radius_n_fm": [3.79], "rms_radius_p_fm": [3.75]}
    )
    return build_nuclide_features(ame, nubase, frdm, bskg3, rms)


def test_features_ni60(features: pd.DataFrame) -> None:
    ni60 = features[(features["z"] == 28) & (features["a"] == 60)].iloc[0]
    assert set(FEATURE_COLUMNS) - {"ERG"} <= set(features.columns)
    assert ni60["Sn"] == pytest.approx(-61.156 + 8.07131806 + 64.472, abs=1e-6)  # 11.387
    # even N: the odd-even mass difference is positive
    assert ni60["n_gap_erg"] > 0
    # Fermi energy is minus the average of S_n(N) and S_n(N+1)
    sn61 = -64.472 + 8.07131806 + 64.221
    assert ni60["n_chem_erg"] == pytest.approx(-(ni60["Sn"] + sn61) / 2)
    # daughter of Ni-60 is Ni-59
    assert ni60["Sn_daughter"] == pytest.approx(-60.228 + 8.07131806 + 61.156, abs=1e-6)
    assert ni60["Asymmetry"] == pytest.approx(4 / 60)
