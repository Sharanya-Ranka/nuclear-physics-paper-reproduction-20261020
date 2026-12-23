import pandas as pd
import pytest

from vauterin_repro import corrected_pipeline
from vauterin_repro.config.app_config import cfg
from vauterin_repro.config.data import DataConfig, ExforSelection, Scope, SelectionProfile
from vauterin_repro.datasets.exfor_selection import select_points, training_points
from vauterin_repro.datasets.uncertainties import fill_missing, typical_relative_uncertainty
from vauterin_repro.sources.exfor_json import source_class

PROFILE = SelectionProfile.CORRECTED
CONFIG = DataConfig(
    selection=ExforSelection.for_profile(PROFILE), scope=Scope.for_profile(PROFILE)
)
THRESHOLDS = pd.DataFrame(
    {"z": [28, 42, 6], "a": [60, 92, 13], "Sn": [11.4, 12.7, 4.9], "Snp": [20.0, 19.0, 20.9]}
)


def point(**changes):
    row = {
        "dataset_id": "L0001-002-0", "entry": "L0001", "quantity": "gn", "z": 28, "a": 60,
        "sf8": "", "sf9": "", "energy_heading": "EN", "energy_mev": 16.0, "sigma_mb": 50.0,
        "d_sigma_mb": 5.0,
    }  # fmt: skip
    return {**row, **changes}


@pytest.mark.parametrize(
    ("changes", "kept"),
    [
        ({}, True),
        ({"sigma_mb": -1.0}, True),
        ({"energy_mev": 11.4}, False),  # at S_n
        ({"energy_mev": 11.5}, True),
        ({"quantity": "gn-par"}, False),
        ({"quantity": "gn-isomer"}, False),
        ({"sf9": "EVAL"}, False),
        ({"sf9": "DERIV"}, True),
        ({"sf9": "DERIV", "entry": "M0768"}, False),
        ({"quantity": "gn+gnp", "energy_mev": 20.0}, True),  # light, at S_np
        ({"quantity": "gn+gnp", "energy_mev": 20.1}, False),
        ({"quantity": "gn", "energy_mev": 25.0}, True),
        ({"quantity": "gn+gnp", "energy_mev": 25.0, "z": 42, "a": 92}, True),
        ({"z": 6, "a": 13}, False),
        ({"z": 42, "a": 80}, False),  # no S_n known
    ],
)
def test_rules(changes, kept):
    result = select_points(pd.DataFrame([point(**changes)]), THRESHOLDS, CONFIG)
    assert len(result.points) == kept
    assert (result.all_points["drop_reason"] != "").sum() == (not kept)
    assert len(training_points(result.points, CONFIG)) == kept


def test_paper_profile_ignores_the_new_rules():
    rows = [point(energy_mev=5.0), point(quantity="gn+gnp", energy_mev=25.0), point(entry="M0768")]
    assert len(select_points(pd.DataFrame(rows), THRESHOLDS, DataConfig()).points) == 3


def test_missing_uncertainties():
    frame = pd.DataFrame(
        {
            "dataset_id": ["a"] * 3 + ["b"] * 3,
            "source_class": ["LCS"] * 3 + ["BREMS"] * 3,
            "sigma_mb": [100.0, 50.0, 1.0, 100.0, 200.0, 2.0],
            "d_sigma_mb": [4.0, None, 0.0, 20.0, 40.0, None],
        }
    )
    typical = typical_relative_uncertainty(frame)
    assert typical["LCS"] == pytest.approx(0.04) and typical["BREMS"] == pytest.approx(0.2)
    out = fill_missing(frame)
    assert out["d_sigma_mb"].tolist() == pytest.approx([4, 2, 0.4, 20, 40, 4])
    assert out["d_sigma_filled"].tolist() == [False, True, True, False, False, True]
    assert fill_missing(frame, 2)["d_sigma_mb"].tolist() == pytest.approx([4, 4, 0.8, 20, 40, 8])


@pytest.mark.parametrize(
    ("own", "general", "expected"),
    [
        ("(LCS)", "(BRST)", "LCS"),
        (None, "(QMPH,ARAD)", "ARAD"),
        ("(BRST) (QMPH,ARAD)", None, "ARAD"),
        ("(BRST,KINDT)", None, "BREMS"),
        ("(MPH=(3-LI-7(P,G)4-BE-8))", None, "OTHER"),
        (None, None, ""),
    ],
)
def test_source_class(own, general, expected):
    entry = {
        "experimental_conditions": {
            key: {"0": {"inc-source": [{"x4_code": code}]}}
            for key, code in (("002", own), ("001", general))
            if code
        }
    }
    assert source_class(entry, "002") == expected


def test_a_quick_run_never_reads_the_results_of_a_full_one():
    for quick, name in ((False, "paper"), (True, "paper-quick")):
        paths = corrected_pipeline.corrected_config(cfg, quick=quick).data.paths
        assert corrected_pipeline.paper_results(paths) == paths.results.parent / name
