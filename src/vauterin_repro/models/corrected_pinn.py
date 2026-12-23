"""Corrected physics-informed network for one isotope's (gamma,n) cross section.

    sigma(E) = sigma_phys(E) exp(a + f(E)),      E > S_n;      sigma = 0 below

``sigma_phys`` is the physics baseline (``physics/baseline.py``), ``a`` an amplitude and
``f`` a small tanh network. The cross section is therefore positive and has the right
threshold by construction; no output needs to be masked or clamped.

The loss is a negative log posterior, so every weight has a meaning and a unit:

* data        Student-t errors, with the reported uncertainty of each point. Data set k may
              be off by a common factor exp(c_k). The factor multiplies the *model*, not the
              data, which avoids the downward bias of rescaled data (D'Agostini 1994).
* c_k         normal prior, 5 % for laser-Compton data and 15 % otherwise.
* f           (c h / l) / (2 s^2) sum_j [ (f_j - g_j)^2 + l^4 (f''_j - g''_j)^2 ] on a grid
              from S_n to 30 MeV: a Gaussian prior for smooth functions of size s that vary
              over energies l (c = 1 / (2 sqrt 2) makes s the standard deviation far from
              the ends). Without data f returns to g.
* a           normal prior.
* sum rule    soft upper bound on the integrated cross section, in TRK units.

One best fit uses g = 0. The members of an ensemble use random draws of g and of the prior
means of a and c_k, and random weights of the data sets. Where there are data the members
agree; where there are none they spread as widely as the prior.

All tensors carry a leading batch dimension B: networks of different isotopes, members and
left-out data sets are trained together. The total loss is the sum of the individual
losses, so the networks do not influence each other.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from vauterin_repro.config.corrected import CorrectedPinnConfig

PRIOR_NORM = 1.0 / (2.0 * math.sqrt(2.0))


@dataclass(frozen=True)
class CorrectedProblem:
    """Training data of one network."""

    label: str
    z: int
    a: int
    s_n: float
    energy_mev: np.ndarray  # measured points, all above S_n
    sigma_mb: np.ndarray
    d_sigma_mb: np.ndarray  # complete, > 0
    dataset: np.ndarray  # index 0 ... n_datasets - 1 of each point
    norm_sd: np.ndarray  # per data set
    phys_mb: np.ndarray  # sigma_phys at the points
    grid_mev: np.ndarray  # uniform, from just above S_n to 30 MeV
    grid_phys_mb: np.ndarray
    trk_mb_mev: float

    @property
    def n_datasets(self) -> int:
        """Number of data sets."""
        return len(self.norm_sd)


@dataclass(frozen=True)
class Draw:
    """What differs between the members of an ensemble."""

    weight: np.ndarray  # per point
    norm_mean: np.ndarray  # per data set
    amplitude_mean: float
    f_mean: np.ndarray  # g on the grid


def point_weights(energy: np.ndarray, dataset: np.ndarray, spacing_mev: float) -> np.ndarray:
    """Weights <= 1 that limit a data set to one independent point per ``spacing_mev``."""
    weight = np.ones(len(energy))
    for k in np.unique(dataset):
        mine = dataset == k
        independent = 1.0 + np.ptp(energy[mine]) / spacing_mev
        weight[mine] = min(1.0, independent / mine.sum())
    return weight


def smoothness_precision(n: int, step_mev: float, sd: float, length_mev: float) -> np.ndarray:
    """Precision matrix of the prior of f on a grid of ``n`` points."""
    d2 = np.diff(np.eye(n), 2, axis=0) / step_mev**2
    scale = PRIOR_NORM * step_mev / length_mev / sd**2
    return scale * (np.eye(n) + length_mev**4 * d2.T @ d2)


def sample_prior_function(
    n: int, step_mev: float, sd: float, length_mev: float, rng: np.random.Generator
) -> np.ndarray:
    """One random draw of f from its prior."""
    chol = np.linalg.cholesky(smoothness_precision(n, step_mev, sd, length_mev))
    return np.linalg.solve(chol.T, rng.standard_normal(n))


class BatchedResidualNet(nn.Module):
    """B independent networks f, amplitudes a and normalisations c."""

    def __init__(
        self, batch: int, n_datasets: int, config: CorrectedPinnConfig, generator: torch.Generator
    ) -> None:
        """Random hidden layers; the output layer starts at zero, so sigma = sigma_phys."""
        super().__init__()
        self.config = config
        sizes = [1] + [config.hidden_width] * config.hidden_layers + [1]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for i, (fan_in, fan_out) in enumerate(itertools.pairwise(sizes)):
            bound = 0.0 if i == len(sizes) - 2 else math.sqrt(6.0 / (fan_in + fan_out)) * 5 / 3
            w = (2 * torch.rand(batch, fan_in, fan_out, generator=generator) - 1) * bound
            # kinks of the first layer are spread over the energy range
            b = 2 * torch.rand(batch, 1, fan_out, generator=generator) - 1
            self.weights.append(nn.Parameter(w))
            self.biases.append(nn.Parameter(b * (2.0 if i == 0 else 0.0)))
        self.amplitude = nn.Parameter(torch.zeros(batch))
        self.norm = nn.Parameter(torch.zeros(batch, n_datasets))

    def f(self, energy: torch.Tensor) -> torch.Tensor:
        """F at energies (B, n) in MeV."""
        c = self.config
        x = ((energy - c.energy_centre_mev) / c.energy_scale_mev)[..., None]
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            x = torch.baddbmm(b, x, w)
            if i < last:
                x = torch.tanh(x)
        return c.f_sd * x[..., 0]


@dataclass
class Batch:
    """Padded tensors of B problems."""

    energy: torch.Tensor  # (B, n)
    sigma: torch.Tensor
    error: torch.Tensor
    phys: torch.Tensor
    weight: torch.Tensor  # 0 for padding
    dataset: torch.Tensor  # (B, n) index
    norm_sd: torch.Tensor  # (B, K)
    norm_mean: torch.Tensor
    grid: torch.Tensor  # (B, m)
    grid_phys: torch.Tensor
    grid_mask: torch.Tensor
    f_mean: torch.Tensor
    amplitude_mean: torch.Tensor  # (B,)
    trk: torch.Tensor


def make_batch(
    problems: list[CorrectedProblem],
    draws: list[Draw],
    config: CorrectedPinnConfig,
    device: torch.device,
) -> Batch:
    """Pad and stack."""

    def pad(rows: list[np.ndarray], fill: float = 0.0) -> torch.Tensor:
        out = np.full((len(rows), max(len(r) for r in rows)), fill, dtype=np.float32)
        for i, row in enumerate(rows):
            out[i, : len(row)] = row
        return torch.tensor(out, device=device)

    def error(p: CorrectedProblem) -> np.ndarray:
        top = np.array([np.abs(p.sigma_mb[p.dataset == k]).max() for k in range(p.n_datasets)])
        return np.hypot(p.d_sigma_mb, config.error_floor * top[p.dataset])

    return Batch(
        energy=pad([p.energy_mev for p in problems], config.energy_centre_mev),
        sigma=pad([p.sigma_mb for p in problems]),
        error=pad([error(p) for p in problems], 1.0),
        phys=pad([p.phys_mb for p in problems]),
        weight=pad([d.weight for d in draws]),
        dataset=pad([p.dataset for p in problems]).long(),
        norm_sd=pad([p.norm_sd for p in problems], 1.0),
        norm_mean=pad([d.norm_mean for d in draws]),
        grid=pad([p.grid_mev for p in problems], config.energy_centre_mev),
        grid_phys=pad([p.grid_phys_mb for p in problems]),
        grid_mask=pad([np.ones(len(p.grid_mev)) for p in problems]),
        f_mean=pad([d.f_mean for d in draws]),
        amplitude_mean=torch.tensor(
            [d.amplitude_mean for d in draws], device=device, dtype=torch.float32
        ),
        trk=torch.tensor([p.trk_mb_mev for p in problems], device=device, dtype=torch.float32),
    )


def negative_log_posterior(
    net: BatchedResidualNet, batch: Batch, config: CorrectedPinnConfig
) -> dict[str, torch.Tensor]:
    """The loss terms, each of shape (B,)."""
    c, h = config, config.grid_step_mev
    log_scale = net.amplitude[:, None] + net.f(batch.energy)
    model = batch.phys * torch.exp(log_scale + torch.gather(net.norm, 1, batch.dataset))
    r2 = ((batch.sigma - model) / batch.error) ** 2
    data = (batch.weight * 0.5 * (c.t_dof + 1) * torch.log1p(r2 / c.t_dof)).sum(1)

    f = net.f(batch.grid)
    excess = (f - batch.f_mean) * batch.grid_mask
    inner = batch.grid_mask[:, 2:]  # the grid starts at index 0: a point needs both neighbours
    curvature = (excess[:, 2:] - 2 * excess[:, 1:-1] + excess[:, :-2]) / h**2 * inner
    scale = PRIOR_NORM * h / c.f_length_mev / c.f_sd**2
    smooth = 0.5 * scale * ((excess**2).sum(1) + c.f_length_mev**4 * (curvature**2).sum(1))

    sigma = batch.grid_phys * torch.exp(net.amplitude[:, None] + f) * batch.grid_mask
    integral = sigma.sum(1) * h / batch.trk
    return {
        "data": data,
        "smooth": smooth,
        "amplitude": 0.5 * ((net.amplitude - batch.amplitude_mean) / c.amplitude_sd) ** 2,
        "norm": 0.5 * (((net.norm - batch.norm_mean) / batch.norm_sd) ** 2).sum(1),
        "sum_rule": 0.5 * (torch.relu(integral - c.trk_limit) / c.trk_softness) ** 2,
    }
