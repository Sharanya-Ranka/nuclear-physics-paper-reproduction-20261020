from dataclasses import asdict, replace

import pandas as pd
import pytest
import torch

from vauterin_repro.config.app_config import cfg
from vauterin_repro.experiments import sensitivity as s
from vauterin_repro.models.pinn import resonance_prior
from vauterin_repro.registry.assumptions import load_assumptions
from vauterin_repro.training.gbdt_train import confidence_groups

ISOTOPES = [(39, 89), (82, 208), (28, 60)]
KEYS = [("Y-88", 39, 88), ("Y-89", 39, 89), ("Pb-208", 82, 208), ("Rb-94", 37, 94)]


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out |= _flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {prefix + k: str(v)}
    return out


@pytest.mark.parametrize("variant", s.VARIANTS, ids=lambda v: v.name)
def test_each_variant_changes_one_assumption(variant):
    before, after = _flat(asdict(cfg)), _flat(asdict(variant.change(cfg)))
    changed = {k.split(".", 1)[1] for k in before if before[k] != after[k]}
    if variant.name in {s.BASELINE, "above_threshold"}:
        assert changed == set()
        return
    classes = {
        "selection": "ExforSelection", "scope": "Scope", "pinn": "PinnConfig", "gbdt": "GbdtConfig",
    }  # fmt: skip
    names = {f"{classes[k.split('.')[-2]]}.{k.split('.')[-1]}" for k in changed}
    owners = {a.id for a in load_assumptions().items if names & a.values.keys()}
    assert len(owners) == 1


def test_every_sensitivity_run_of_the_register_exists():
    named = {a.sensitivity for a in load_assumptions().items if a.sensitivity}
    assert named <= {v.name for v in s.VARIANTS} | {"pinn_seed", "gbdt_split"}


def test_an_isotope_is_held_out_only_from_its_own_ensemble():
    groups = confidence_groups(KEYS, ISOTOPES, "per_isotope")
    held = {k[0]: out for _, out, keys in groups for k in keys}
    assert held == {"Y-89": {(39, 89)}, "Pb-208": {(82, 208)}, "Y-88": set(), "Rb-94": set()}


def test_running_one_variant_keeps_the_stored_others():
    stored = pd.DataFrame({"variant": ["baseline", "e0_median", "lr_1e-4"]})
    named = {v.name: v for v in s.VARIANTS}
    todo, kept = s.still_to_run([named["baseline"], named["lr_1e-4"]], stored)
    assert [v.name for v in todo] == ["lr_1e-4"]
    assert kept["variant"].tolist() == ["baseline", "e0_median"]
    # this one trains on the curves of the baseline, which are not stored
    todo, kept = s.still_to_run([named["baseline"], named["a_min_30"]], stored)
    assert [v.name for v in todo] == ["baseline", "a_min_30"]
    assert kept["variant"].tolist() == ["e0_median", "lr_1e-4"]


def test_joint_mode_holds_out_every_measured_isotope():
    ((_, held, keys),) = confidence_groups(KEYS, ISOTOPES, "joint")
    assert held == {(39, 89), (82, 208)} and keys == KEYS
    with pytest.raises(ValueError, match="ci_mode"):
        confidence_groups(KEYS, ISOTOPES, "other")


def test_width_in_mev_is_scaled_by_the_energy_range():
    e = torch.tensor([0.5, 0.505])
    pinn = replace(cfg.model.pinn, lorentz_gamma_mev=0.1)
    prior = resonance_prior(e, 0.5, 10.0, 20.0, pinn)  # 0.005 normalised = 0.1 MeV
    assert prior.tolist() == pytest.approx([1.0, 0.5], rel=1e-4)


def test_summary_compares_equal_splits_and_ignores_the_order():
    runs = pd.DataFrame(
        {
            "variant": ["baseline"] * 3 + ["no_partial"] * 2,
            "split_seed": [1, 2, 3, 1, 2],
            "isotopes": 5,
            "pinn_median_rmse_mb": 9.0,
            "distance_to_paper_fits": 0.05,
            "train_rmse_mb": 3.0,
            "validation_rmse_mb": [10.0, 20.0, 90.0, 12.0, 19.0],
            "test_rmse_exfor_mb": 1.0,
        }
    )
    table = s.summarise(runs).set_index("variant")
    assert table.loc["no_partial", "baseline_validation_rmse_mb"] == 15.0
    assert table.loc["no_partial", "worse_splits"] == 1
    shuffled = s.summarise(runs.sample(frac=1, random_state=0)).set_index("variant")
    pd.testing.assert_frame_equal(table, shuffled)
    assert (
        "validation error 15.0 to 15.5 mb" in s.effect_sentences(s.summarise(runs))["no_partial"]
    )
