"""Fit *all* isotopes' PINNs at once on a GPU, as one batched network.

Each isotope keeps its own, independent network. The B networks are stored as stacked
weight tensors (B, fan_in, fan_out), and one batched matrix product (``torch.baddbmm``)
evaluates all of them in a single GPU call.

Why this is the same as fitting each isotope separately (``pinn_fit.fit_isotope``):
* the total loss is the *sum* of the per-isotope losses, so the gradient with respect to
  isotope b's weights is exactly the gradient of isotope b's own loss;
* Adam is element-wise (its moments are kept per parameter element), so the update of
  isotope b's weights only ever sees isotope b's gradients;
* each isotope's weights are initialised by building the CPU ``PinnNet`` with the same
  per-isotope seed and copying its weights.
So the result equals the per-process CPU fits, up to floating-point summation order (GPU
vs CPU arithmetic) and the random numbers of the threshold points.

Isotopes have different numbers of points; their tensors are padded to the largest and
every mean is taken over a mask of the real points only.
"""

import time

import numpy as np
import pandas as pd
import torch
from loguru import logger as log
from torch import nn

from vauterin_repro.config.models import LorentzPoints, PinnConfig
from vauterin_repro.models.pinn import IsotopeProblem, PinnNet, predict_mb, resonance_prior
from vauterin_repro.training.pinn_fit import PinnFit, _seed_for, prediction_grid, r2_score


class BatchedMLP(nn.Module):
    """B independent MLPs 1 -> [H, Tanh] x L -> 1, evaluated with batched matmuls."""

    def __init__(self, nets: list[PinnNet]) -> None:
        """Stack the weights of B already initialised ``PinnNet``s."""
        super().__init__()
        linears = [[m for m in net.net if isinstance(m, nn.Linear)] for net in nets]
        n_layers = len(linears[0])
        # nn.Linear stores (out, in); batched matmul wants (in, out)
        self.weights = nn.ParameterList(
            nn.Parameter(torch.stack([lin[k].weight.detach().T for lin in linears]))
            for k in range(n_layers)
        )
        self.biases = nn.ParameterList(
            nn.Parameter(torch.stack([lin[k].bias.detach()[None, :] for lin in linears]))
            for k in range(n_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n, 1) normalised energies -> (B, n, 1) normalised cross sections."""
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = torch.baddbmm(b, x, w)
            if k < last:
                x = torch.tanh(x)
        return x

    def single(self, b: int, template: PinnNet) -> PinnNet:
        """Copy network ``b`` back into a CPU ``PinnNet`` (for prediction and saving)."""
        linears = [m for m in template.net if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for k, lin in enumerate(linears):
                lin.weight.copy_(self.weights[k][b].T.cpu())
                lin.bias.copy_(self.biases[k][b, 0].cpu())
        return template


def _pad(arrays: list[np.ndarray], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, n_max, 1) zero-padded values and the (B, n_max) mask of real entries."""
    n_max = max(len(a) for a in arrays)
    values = np.zeros((len(arrays), n_max), dtype=np.float32)
    mask = np.zeros((len(arrays), n_max), dtype=np.float32)
    for i, a in enumerate(arrays):
        values[i, : len(a)] = a
        mask[i, : len(a)] = 1.0
    return torch.tensor(values, device=device)[..., None], torch.tensor(mask, device=device)


def _masked_mean(sq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-isotope mean of ``sq`` (B, n, 1) over the real entries -> (B,)."""
    return (sq[..., 0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def fit_all_batched(
    problems: list[IsotopeProblem],
    config: PinnConfig,
    device: torch.device,
    *,
    constrained: bool = True,
) -> list[PinnFit]:
    """Fit every problem together on ``device``; returns one ``PinnFit`` per isotope."""
    start = time.perf_counter()
    n_iso = len(problems)
    nets = []
    for p in problems:
        torch.manual_seed(_seed_for(config, p.z, p.a))  # same initial weights as on the CPU
        nets.append(PinnNet(config.hidden_layers, config.hidden_width))
    model = BatchedMLP(nets).to(device)
    log.info(
        "Batched PINN on {}: {} isotopes, {} parameters in total, up to {} points per isotope",
        device, n_iso, sum(p.numel() for p in model.parameters()), max(len(p.energy_mev) for p in problems),
    )  # fmt: skip

    # ---- fixed tensors (B, n, 1) ---------------------------------------------------------
    e_data, m_data = _pad([np.asarray(p.norm.energy(p.energy_mev)) for p in problems], device)
    s_data, _ = _pad([p.norm.sigma(p.sigma_mb) for p in problems], device)
    e0 = torch.tensor([p.e0_norm for p in problems], device=device, dtype=torch.float32)[
        :, None, None
    ]
    if config.lorentz_points is LorentzPoints.DATA:
        e_lor, m_lor = e_data, m_data
    else:
        e_lor = torch.linspace(0, 1, config.lorentz_grid_size, device=device).expand(n_iso, -1)[
            ..., None
        ]
        m_lor = torch.ones(n_iso, config.lorentz_grid_size, device=device)
    # tail points from E0 to 1 (per isotope); isotopes whose peak is the last point get none
    frac = torch.linspace(0, 1, config.mono_points, device=device)[None, :, None]
    e_tail = e0 + (1.0 - e0) * frac
    has_tail = (e0[:, 0, 0] < 1.0).float()
    s_n = torch.tensor([p.s_n or 0.0 for p in problems], device=device)[:, None, None]
    has_sn = torch.tensor([p.s_n is not None for p in problems], device=device).float()
    e_lo = torch.tensor([p.norm.e_min for p in problems], device=device)[:, None, None]
    e_span = torch.tensor([p.norm.e_max - p.norm.e_min for p in problems], device=device)[
        :, None, None
    ]
    # Lorentzian (paper) or SMLO (extra, not in the paper) depending on resonance_prior
    l_target = resonance_prior(e_lor, e0, e_lo, e_span, config)
    gen = torch.Generator(device=device).manual_seed(config.seed)

    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = torch.zeros(config.epochs, n_iso, 5, device=device)
    nan_mono = torch.zeros(n_iso, device=device)
    weights = (
        (config.lambda_data, config.lambda_lorentz, config.lambda_mono, config.lambda_threshold)
        if constrained
        else (config.lambda_data, 0.0, 0.0, 0.0)
    )
    for epoch in range(config.epochs):
        optimiser.zero_grad()
        data = _masked_mean((model(e_data) - s_data) ** 2, m_data)
        lor = _masked_mean((model(e_lor) - l_target) ** 2, m_lor)
        tail = e_tail.clone().requires_grad_(True)
        (ds_de,) = torch.autograd.grad(model(tail).sum(), tail, create_graph=True)
        mono = (torch.relu(ds_de) ** 2).mean(dim=(1, 2)) * has_tail
        bad = ~torch.isfinite(mono)
        if bad.any():  # "temporarily disabled" for the isotopes concerned
            nan_mono += bad.float()
            mono = torch.where(bad, torch.zeros_like(mono), mono)
        u = torch.rand(n_iso, config.threshold_points, 1, device=device, generator=gen)
        e_below = (u * s_n - e_lo) / e_span
        thr = (model(e_below) ** 2).mean(dim=(1, 2)) * has_sn
        per_iso = weights[0] * data + weights[1] * lor + weights[2] * mono + weights[3] * thr
        per_iso.sum().backward()
        optimiser.step()
        history[epoch] = torch.stack([data, lor, mono, thr, per_iso], dim=1).detach()
        if epoch % config.log_every_epochs == 0 or epoch == config.epochs - 1:
            log.debug(
                "batched epoch {:>4}: median over isotopes: data {:.5f} lorentz {:.5f} mono {:.6f} "
                "threshold {:.6f} ({:.0f} s)",
                epoch, data.median().item(), lor.median().item(), mono.median().item(),
                thr.median().item(), time.perf_counter() - start,
            )  # fmt: skip
    seconds = time.perf_counter() - start
    log.info("Batched training of {} isotopes done in {:.1f} s", n_iso, seconds)

    # ---- back to per-isotope results (same format as the CPU path) -------------------
    hist = history.cpu().numpy()
    grid = prediction_grid(config)
    fits = []
    for b, p in enumerate(problems):
        net = model.single(b, PinnNet(config.hidden_layers, config.hidden_width)).eval()
        curve = pd.DataFrame(
            {
                "energy_mev": grid,
                "sigma_mb": predict_mb(net, p, grid, mask=config.output_mask),
                "sigma_raw_mb": predict_mb(net, p, grid, mask=False),
            }
        )
        fitted = predict_mb(net, p, p.energy_mev, mask=config.output_mask)
        fits.append(
            PinnFit(
                label=p.label, z=p.z, a=p.a, s_n=p.s_n, e0_mev=p.e0_mev,
                n_points=len(p.energy_mev), constrained=constrained,
                history=pd.DataFrame(hist[:, b, :], columns=["data", "lorentz", "mono", "threshold", "total"])
                .rename_axis("epoch").reset_index(),
                curve=curve,
                metrics={
                    "rmse_mb": float(np.sqrt(np.mean((fitted - p.sigma_mb) ** 2))),
                    "r2": r2_score(p.sigma_mb, fitted),
                    "final_data_loss": float(hist[-1, b, 0]),
                    "final_lorentz_loss": float(hist[-1, b, 1]),
                    "peak_mb": float(curve["sigma_mb"].max()),
                    "peak_energy_mev": float(curve["energy_mev"][curve["sigma_mb"].idxmax()]),
                },
                state_dict={k: v.detach().clone() for k, v in net.state_dict().items()},
                nan_mono_epochs=int(nan_mono[b].item()),
                seconds=seconds / n_iso,
            )
        )  # fmt: skip
        if fits[-1].nan_mono_epochs:
            log.warning(
                "{}: monotonicity term was NaN in {} epochs", p.label, fits[-1].nan_mono_epochs
            )
    return fits
