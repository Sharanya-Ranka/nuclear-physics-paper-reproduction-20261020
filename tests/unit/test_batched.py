"""The batched (GPU) PINN must behave exactly like separate per-isotope networks."""

import numpy as np
import pytest
import torch

from vauterin_repro.config.models import PinnConfig, ResonancePrior
from vauterin_repro.models.pinn import IsotopeProblem, PinnLoss, PinnNet
from vauterin_repro.training.pinn_batched import BatchedMLP, fit_all_batched


def test_batched_forward_and_gradients_match_separate_networks() -> None:
    torch.manual_seed(0)
    nets = [PinnNet(5, 64), PinnNet(5, 64)]
    batched = BatchedMLP(nets)
    x = torch.rand(2, 7, 1)
    out = batched(x)
    for b, net in enumerate(nets):
        assert torch.allclose(out[b], net(x[b]), atol=1e-6)
    # loss = sum of per-isotope losses -> each block of the gradient is that isotope's own
    out.pow(2).sum().backward()
    nets[1](x[1]).pow(2).sum().backward()
    first = next(m for m in nets[1].net if isinstance(m, torch.nn.Linear))
    assert torch.allclose(batched.weights[0].grad[1], first.weight.grad.T, atol=1e-5)
    # and the weights can be copied back
    copy = batched.single(1, PinnNet(5, 64))
    assert torch.allclose(copy(x[1]), nets[1](x[1]), atol=1e-6)


def test_batched_fit_runs_on_cpu() -> None:
    cfg = PinnConfig(epochs=3)
    e = np.linspace(10, 30, 30)
    problems = [
        IsotopeProblem.build(f"X-{i}", 28, 60 + i, 11.0, e, 50 / (1 + (e - 17 - i) ** 2), cfg)
        for i in range(2)
    ]
    fits = fit_all_batched(problems, cfg, torch.device("cpu"))
    assert [f.label for f in fits] == ["X-0", "X-1"]
    assert len(fits[0].history) == 3 and len(fits[0].curve) == 301
    assert (fits[0].curve.loc[fits[0].curve["energy_mev"] < 11.0, "sigma_mb"] == 0).all()


def test_batched_smlo_prior_matches_single_isotope_loss() -> None:
    # SMLO prior: NOT part of the paper (extra option)
    cfg = PinnConfig(epochs=1, resonance_prior=ResonancePrior.SMLO)
    e = np.linspace(9, 30, 25)
    p = IsotopeProblem.build("X-0", 28, 60, 11.0, e, 50 / (1 + (e - 17) ** 2), cfg)
    torch.manual_seed(cfg.seed + 1000 * 28 + 60)
    net = PinnNet(cfg.hidden_layers, cfg.hidden_width)
    single = PinnLoss(p, cfg, torch.Generator().manual_seed(0)).components(net)["lorentz"]
    fits = fit_all_batched([p], cfg, torch.device("cpu"))
    assert fits[0].history["lorentz"].iloc[0] == pytest.approx(single.item(), rel=1e-4)
