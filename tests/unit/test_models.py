"""PINN pieces (normalisation, priors, loss terms, masking) and GBDT helpers."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from vauterin_repro.config.models import (
    GbdtConfig,
    PinnConfig,
    ResonancePrior,
    SigmaNormalisation,
)
from vauterin_repro.models.gbdt import scores, split_isotopes
from vauterin_repro.models.pinn import (
    IsotopeProblem,
    Normaliser,
    PinnLoss,
    lorentzian,
    peak_energy_norm,
    predict_mb,
    resonance_prior,
    smlo,
)
from vauterin_repro.training.pinn_fit import prediction_grid, r2_score
from vauterin_repro.verification.digitize import _clusters, calibration


class Constant(nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return 0.0 * e + self.value  # keeps the autograd graph (the mono term needs d/dE)


class Line(nn.Module):
    def __init__(self, slope: float) -> None:
        super().__init__()
        self.slope = slope

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.slope * e


def problem(config: PinnConfig | None = None) -> IsotopeProblem:
    e = np.linspace(10, 30, 41)
    s = 100 * 4 / ((e - 18) ** 2 + 4)
    return IsotopeProblem.build("Xx-1", 28, 60, 11.0, e, s, config or PinnConfig())


def test_normaliser_round_trip() -> None:
    norm = Normaliser.fit(
        np.array([10.0, 30.0]), np.array([5.0, 105.0]), SigmaNormalisation.MIN_TO_MAX
    )
    assert norm.energy(20.0) == pytest.approx(0.5)
    assert norm.sigma_inverse(norm.sigma(np.array([55.0])))[0] == pytest.approx(55.0)
    zero = Normaliser.fit(
        np.array([10.0, 30.0]), np.array([5.0, 105.0]), SigmaNormalisation.ZERO_TO_MAX
    )
    assert zero.sigma(np.array([0.0]))[0] == 0.0


def test_peak_ignores_single_outlier() -> None:
    e = np.linspace(0, 1, 101)
    s = np.exp(-((e - 0.4) ** 2) / 0.01)
    s[90] = 5.0  # one wild point
    # the running median is flat over a few points at the top: within half a window
    assert peak_energy_norm(e, s, window=15) == pytest.approx(0.4, abs=0.05)


def test_lorentzian_peak_and_half_width() -> None:
    x = torch.tensor([0.3, 0.4])
    values = lorentzian(x, 0.3, 0.1)
    assert values[0].item() == pytest.approx(1.0)
    assert values[1].item() == pytest.approx(0.5)


# SMLO prior: NOT part of the paper (extra option), see models/pinn.py
def test_smlo_peak_width_and_skew() -> None:
    e = torch.tensor([10.0, 15.0, 20.0])
    values = smlo(e, 15.0, 4.0)
    assert values[1].item() == pytest.approx(1.0)  # sigma_r = 1 at E0
    # energy-dependent width: the high-energy side lies above the low-energy side
    assert values[2].item() > values[0].item()
    # FWHM ~ width at the peak (narrow resonance)
    half = smlo(torch.tensor([15.0 - 0.5, 15.0 + 0.5]), 15.0, 1.0)
    assert half.mean().item() == pytest.approx(0.5, abs=0.02)
    assert smlo(torch.tensor([0.0]), 15.0, 4.0).item() == 0.0


def test_default_prior_is_the_papers_lorentzian() -> None:
    assert PinnConfig().resonance_prior is ResonancePrior.LORENTZIAN
    x = torch.linspace(0, 1, 11)
    assert torch.allclose(
        resonance_prior(x, 0.3, 10.0, 20.0, PinnConfig()), lorentzian(x, 0.3, 0.1)
    )
    # SMLO keeps E0 and the width at the peak: close to the Lorentzian near E0
    near = torch.tensor([0.28, 0.3, 0.32])
    s = resonance_prior(near, 0.3, 10.0, 20.0, PinnConfig(resonance_prior=ResonancePrior.SMLO))
    assert torch.allclose(s, lorentzian(near, 0.3, 0.1), atol=0.05)


def test_mono_penalises_only_rising_tail() -> None:
    p = problem()
    loss = PinnLoss(p, PinnConfig(), torch.Generator().manual_seed(0))
    assert loss.components(Line(-1.0))["mono"].item() == pytest.approx(0.0)
    assert loss.components(Line(+2.0))["mono"].item() == pytest.approx(4.0)


def test_threshold_term_zero_for_zero_output() -> None:
    loss = PinnLoss(problem(), PinnConfig(), torch.Generator().manual_seed(0))
    comps = loss.components(Constant(0.0))
    assert comps["threshold"].item() == 0.0
    assert loss.e_below is not None and len(loss.e_below) == PinnConfig().threshold_points


def test_unconstrained_total_is_data_only() -> None:
    loss = PinnLoss(problem(), PinnConfig(), torch.Generator().manual_seed(0), constrained=False)
    comps = loss.components(Constant(0.3))
    assert loss.total(comps).item() == pytest.approx(comps["data"].item())


def test_predict_mask_and_clamp() -> None:
    p = problem()
    e = np.array([5.0, 20.0])
    masked = predict_mb(Constant(-0.1), p, e, mask=True)
    assert (masked == 0).all()
    raw = predict_mb(Constant(0.5), p, e, mask=False)
    assert raw[0] > 0  # without the mask the network is non-zero below S_n


def test_prediction_grid() -> None:
    grid = prediction_grid(PinnConfig())
    assert len(grid) == 301 and grid[0] == 0.0 and grid[-1] == 30.0 and grid[1] == 0.1


def test_split_is_disjoint_and_sized() -> None:
    isotopes = [(z, 2 * z) for z in range(10, 110)]
    split = split_isotopes(isotopes, GbdtConfig(), seed=1, exclude={(10, 20)})
    sets = [set(split.train), set(split.validation), set(split.test)]
    assert sum(map(len, sets)) == 100
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert (10, 20) in sets[2]
    assert len(sets[0]) == 79 and len(sets[1]) == 10


def test_scores() -> None:
    y = np.array([1.0, 2.0, 3.0])
    assert scores(y, y)["rmse_mb"] == 0.0
    assert r2_score(y, y) == 1.0


def test_digitizer_calibration() -> None:
    assert _clusters(np.array([3, 4, 5, 10, 11])) == [4.0, 10.5]
    slope, intercept = calibration([100.0, 200.0, 300.0], first=0.0, step=10.0)
    assert slope * 250 + intercept == pytest.approx(15.0)


def test_pandas_available() -> None:  # keeps the import used (pandas is the table library)
    assert pd.__version__
