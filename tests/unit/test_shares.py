from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from vauterin_repro import cli
from vauterin_repro.config.models import GbdtConfig, PinnConfig, Showcase
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.training import gbdt_train, shares
from vauterin_repro.training.shares import Share


@pytest.mark.parametrize("total", [1, 3, 20, 50])
def test_every_item_is_in_exactly_one_part(total):
    parts = [Share(n, total).of(range(41)) for n in range(1, total + 1)]
    assert sorted(x for p in parts for x in p) == list(range(41))
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


@pytest.mark.parametrize("text", ["3", "0/4", "5/4", "a/4", "-1/4", "1/"])
def test_a_wrong_share_is_refused(text):
    with pytest.raises(ValueError, match=r"part|look like"):
        Share.parse(text)


def test_parts_are_joined_only_if_complete_and_alike(tmp_path):
    config = GbdtConfig()
    with pytest.raises(RuntimeError, match="none"):
        shares.load(tmp_path, config)
    shares.save(tmp_path, Share(2, 2), config, "b")
    with pytest.raises(RuntimeError, match="part 1 of 2 is missing"):
        shares.load(tmp_path, config)
    shares.save(tmp_path, Share(1, 2), replace(config, device="cpu"), "a")
    assert shares.load(tmp_path, config) == ["a", "b"]  # the device is no setting of the model
    with pytest.raises(RuntimeError, match="other settings"):
        shares.load(tmp_path, replace(config, max_depth=3))
    shares.save(tmp_path, Share(1, 3), config, "c")
    with pytest.raises(RuntimeError, match="one division"):
        shares.load(tmp_path, config)


def test_retrainings_in_parts_equal_those_in_one_piece():
    rng = np.random.default_rng(0)
    nuclides = [(z, 2 * z + 5) for z in range(20, 40)]
    features = pd.DataFrame(rng.normal(size=(20, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    features = features.drop(columns="ERG").assign(
        z=[z for z, _ in nuclides], a=[a for _, a in nuclides]
    )
    curves = pd.DataFrame(
        [(z, a, f"X{a}", e, z * np.exp(-((e - 15) ** 2))) for z, a in nuclides
         for e in np.arange(5.0, 25.0)],
        columns=["z", "a", "label", "energy_mev", "sigma_mb"],
    )  # fmt: skip
    config = GbdtConfig(n_estimators=5, ci_runs=3, device="cpu")
    shown = Showcase(
        gbdt_with_data=("Mn-55",), gbdt_yttrium=(), gbdt_uranium=(), gbdt_actinides=(),
        gbdt_exotic=("Fe-57",),
    )  # fmt: skip
    pinn = PinnConfig(grid_step_mev=1.0)

    def bands(total):
        parts = [
            gbdt_train.run_share(curves, features, config, shown, pinn, Share(n, total))
            for n in range(1, total + 1)
        ]
        joined = gbdt_train.join_runs(parts, config.ci_runs)
        return {k: np.sort(np.array(v), axis=0) for k, v in joined.items()}

    whole, divided = bands(1), bands(4)
    assert whole.keys() == divided.keys() == {"Mn-55", "Fe-57"}
    for label, values in whole.items():
        assert np.array_equal(values, divided[label])


def test_a_lost_retraining_is_noticed():
    with pytest.raises(RuntimeError, match="expected 3"):
        gbdt_train.join_runs([{"Y-89": [np.zeros(2)] * 2}], 3)


@pytest.mark.parametrize("words", [["build", "--share", "1/2"], ["pinn", "--share", "9/2"],
                                   ["gbdt", "--share", "1/2", "--join"]])  # fmt: skip
def test_options_that_make_no_sense_are_refused(words):
    with pytest.raises(SystemExit):
        cli.main(words)
