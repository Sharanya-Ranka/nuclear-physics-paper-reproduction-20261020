"""Counts on the real tables: corrected selection and evaluated libraries."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from vauterin_repro.config.app_config import cfg
from vauterin_repro.corrected_pipeline import corrected_config, selection_thresholds
from vauterin_repro.datasets.exfor_selection import select_points
from vauterin_repro.figures.libraries import PAPER_TABLE1
from vauterin_repro.physics import systematics
from vauterin_repro.physics.baseline import REFITTED, baseline_inputs
from vauterin_repro.sources.ripl import read_resonances

pytestmark = pytest.mark.data
INTERIM = cfg.data.paths.interim


def table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        pytest.skip(f"{path} is missing: run the command that writes it")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


@pytest.fixture(scope="module")
def selected() -> pd.DataFrame:
    raw = table(INTERIM / "exfor_gamma_n_points.parquet")
    features = table(INTERIM / "nuclide_features.parquet")
    return select_points(raw, selection_thresholds(features), corrected_config(cfg).data).points


def test_corrected_selection(selected):
    counts = selected.groupby("label").size()
    enough = selected[selected["label"].isin(counts[counts > 20].index)]
    assert (len(selected), enough["label"].nunique(), enough["z"].nunique()) == (14005, 114, 54)
    assert selected["a"].between(30, 250).all()
    assert (selected["energy_mev"] > selected["s_n"]).all()
    assert (selected["sigma_mb"] <= 0).any()  # values at or below zero are kept


def test_sums_with_proton_emission_stop_at_its_threshold(selected):
    light = selected[(selected["z"] < 40) & (selected["quantity"] == "gn+gnp")]
    assert len(light) > 0
    assert (light["energy_mev"] <= light["s_np"]).all()


def test_neutron_proton_separation_energies():
    """AME2020: 19.99 MeV for Ni-60 and 19.00 MeV for V-51."""
    s = selection_thresholds(table(INTERIM / "nuclide_features.parquet")).set_index(["z", "a"])
    assert s.loc[(28, 60), "Snp"] == pytest.approx(19.99, abs=0.01)
    assert s.loc[(23, 51), "Snp"] == pytest.approx(19.00, abs=0.01)


def test_library_counts_agree_with_table_1_of_the_paper():
    counts = table(INTERIM / "library_coverage.csv").groupby("library").size()
    whole = counts.drop("TENDL-2023", errors="ignore")  # fetched only for compared nuclides
    assert whole.to_dict() == {name: PAPER_TABLE1[name][0] for name in whole.index}


def test_default_formula_is_the_fit_to_all_elements():
    features = table(INTERIM / "nuclide_features.parquet")
    if not (cfg.data.paths.ripl4_dir / cfg.data.ripl4.resonance_file).is_file():
        pytest.skip("resonance table is missing: run `vrepro fetch`")
    n = baseline_inputs(features)
    beta2 = dict(zip(zip(n["z"], n["a"], strict=True), n["beta2"], strict=True))
    fitted = systematics.fit(read_resonances(cfg.data), beta2)
    assert asdict(fitted) == pytest.approx(asdict(REFITTED), rel=1e-4)
