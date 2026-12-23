"""The paper reproduction must not change unintentionally."""

import copy
import json
from pathlib import Path

import pytest

from vauterin_repro.config.app_config import cfg
from vauterin_repro.verification import golden

VALUES = json.loads((Path(__file__).parents[1] / "golden/paper.json").read_text())


@pytest.mark.data
def test_selection_counts():
    if not (cfg.data.paths.interim / "exfor_gamma_n_points.parquet").is_file():
        pytest.skip("no parsed data: run `vrepro fetch` and `vrepro build`")
    assert golden.differences({"data": VALUES["data"]}, {"data": golden.collect_data(cfg)}) == []


@pytest.mark.data
def test_stored_results():
    if not (cfg.data.paths.results / "gbdt/gbdt_metrics.csv").is_file():
        pytest.skip("no results: run `vrepro pinn` and `vrepro gbdt`")
    assert golden.differences(VALUES, golden.collect_models(cfg)) == []


@pytest.mark.parametrize("group", ["data", "pinn", "pinn_curves", "gbdt"])
def test_a_changed_value_is_reported(group):
    changed = copy.deepcopy(VALUES)
    name = max(changed[group], key=lambda k: changed[group][k])
    changed[group][name] = changed[group][name] * 1.2 + 2
    assert len(golden.differences(VALUES, changed)) == 1


def test_missing_and_extra_values_are_reported():
    changed = copy.deepcopy(VALUES)
    changed["data"]["new"] = changed["data"].pop("raw_points")
    assert len(golden.differences(VALUES, changed)) == 2
