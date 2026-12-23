import numpy as np
import pandas as pd
import pytest

from vauterin_repro.figures import libraries as lf


def curves(library, value, a=100, mt5=True):
    e = np.arange(0, 30.1, 1.0)
    return pd.DataFrame({"library": library, "z": 50, "a": a, "isomer": 0, "energy_mev": e,
                         "mt5_mb": value if mt5 else np.nan, "gamma_n_mb": 1.0})  # fmt: skip


def test_rmse_between_libraries():
    frame = pd.concat([curves("JENDL-5", 10.0), curves("ENDF/B-VIII.1", 13.0),
                       curves("JENDL-5", 5.0, a=101), curves("TENDL-2023", 0.0)])  # fmt: skip
    out = lf.pairwise_rmse(frame)
    assert out["pair"].tolist() == ["ENDF/B-VIII.1 / JENDL-5"]  # empty MT=5 is not compared
    assert out["rmse_mb"].tolist() == pytest.approx([3.0])


def test_report_with_all_and_with_one_library(tmp_path):
    coverage = pd.DataFrame(
        {
            "library": ["JENDL-5"] * 4,
            "mt50": [True, False, False, False],
            "mt4": False,
            "mt5": True,
        }
    )
    frame = pd.concat([curves("JENDL-5", 10.0), curves("ENDF/B-VIII.1", 13.0)])
    lf.library_report(frame, coverage, tmp_path / "all")
    assert (tmp_path / "all/fig01_library_rmse.png").is_file()
    assert (tmp_path / "all/fig02_library_maximum.png").is_file()
    row = pd.read_csv(tmp_path / "all/table1.csv").iloc[0]
    assert (row["n"], row["mt50"], row["paper_n"]) == (4, 25.0, 2684)
    lf.library_report(curves("TENDL-2023", 0.0), coverage, tmp_path / "one")
    assert not list((tmp_path / "one").glob("*.png"))


def test_a_reaction_filed_elsewhere_is_no_difference():
    """Same (gamma,n), but one library keeps it out of MT=5."""
    out = lf.differences(pd.concat([curves("JENDL-5", 100.0), curves("ENDF/B-VIII.1", 1.0)]))
    assert out["mt5_rmse_mb"].tolist() == pytest.approx([99.0])
    assert out["gamma_n_rmse_mb"].tolist() == pytest.approx([0.0])
