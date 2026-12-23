"""Train corrected networks in batches: best fits, ensembles and left-out data."""

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch
from loguru import logger as log

from vauterin_repro.config.corrected import CorrectedPinnConfig
from vauterin_repro.models.corrected_pinn import (
    BatchedResidualNet,
    CorrectedProblem,
    Draw,
    make_batch,
    negative_log_posterior,
    point_weights,
    sample_prior_function,
)
from vauterin_repro.physics.baseline import sigma_phys
from vauterin_repro.physics.gdr import trk_sum_rule


@dataclass(frozen=True)
class CorrectedFit:
    """One trained network."""

    label: str
    grid_mev: np.ndarray
    sigma_mb: np.ndarray
    amplitude: float
    norm: np.ndarray  # exp(c_k): measured scale of data set k relative to the model
    loss: dict[str, float]

    def predict(self, energy_mev: np.ndarray) -> np.ndarray:
        """Cross section at energies on or between the grid points; 0 below S_n."""
        return np.interp(energy_mev, self.grid_mev, self.sigma_mb, left=0.0)


def grid_for(s_n: float, config: CorrectedPinnConfig) -> np.ndarray:
    """Multiples of the grid step above S_n, up to 30 MeV."""
    step = config.grid_step_mev
    first = int(np.floor(s_n / step + 1e-9)) + 1
    return np.round(np.arange(first, round(config.grid_max_mev / step) + 1) * step, 6)


def build_problem(
    points: pd.DataFrame, nuclide: pd.Series, config: CorrectedPinnConfig
) -> CorrectedProblem:
    """Problem of one isotope from its points and its row of ``baseline_inputs``."""
    pts = points.sort_values(["dataset_id", "energy_mev"])
    codes, ids = pd.factorize(pts["dataset_id"])
    source = pts.groupby("dataset_id")["source_class"].first().reindex(ids)
    energy = pts["energy_mev"].to_numpy(float)
    grid = grid_for(nuclide["s_n"], config)
    z, a = int(nuclide["z"]), int(nuclide["a"])
    nucleus = (z, a, float(nuclide["beta2"]), float(nuclide["s_n"]), float(nuclide["s_2n"]))
    return CorrectedProblem(
        label=pts["label"].iloc[0], z=z, a=a, s_n=float(nuclide["s_n"]),
        energy_mev=energy,
        sigma_mb=pts["sigma_mb"].to_numpy(float),
        d_sigma_mb=pts["d_sigma_mb"].to_numpy(float),
        dataset=codes,
        norm_sd=np.where(source == "LCS", config.norm_sd_lcs, config.norm_sd_other),
        phys_mb=sigma_phys(energy, *nucleus),
        grid_mev=grid,
        grid_phys_mb=sigma_phys(grid, *nucleus),
        trk_mb_mev=trk_sum_rule(z, a),
    )  # fmt: skip


def subset(problem: CorrectedProblem, keep: np.ndarray) -> CorrectedProblem:
    """The same isotope with some points only; data sets are renumbered."""
    old, new = np.unique(problem.dataset[keep], return_inverse=True)
    return replace(
        problem,
        energy_mev=problem.energy_mev[keep],
        sigma_mb=problem.sigma_mb[keep],
        d_sigma_mb=problem.d_sigma_mb[keep],
        phys_mb=problem.phys_mb[keep],
        dataset=new,
        norm_sd=problem.norm_sd[old],
    )


def energy_blocks(problem: CorrectedProblem, block_mev: float) -> np.ndarray:
    """Index of the contiguous energy block of each point."""
    return np.floor((problem.energy_mev - problem.energy_mev.min()) / block_mev).astype(int)


def groups(problem: CorrectedProblem, block_mev: float) -> np.ndarray:
    """What is resampled or left out as a whole: data sets, or energy blocks if only one."""
    return problem.dataset if problem.n_datasets > 1 else energy_blocks(problem, block_mev)


def best_fit_draw(problem: CorrectedProblem, config: CorrectedPinnConfig) -> Draw:
    """No randomness: all prior means zero."""
    return Draw(
        point_weights(problem.energy_mev, problem.dataset, config.point_spacing_mev),
        np.zeros(problem.n_datasets), 0.0, np.zeros(len(problem.grid_mev)),
    )  # fmt: skip


def random_draw(
    problem: CorrectedProblem, config: CorrectedPinnConfig, rng: np.random.Generator
) -> Draw:
    """Random prior means, and Bayesian-bootstrap weights (mean 1) of the groups."""
    base = best_fit_draw(problem, config)
    _, index = np.unique(groups(problem, config.block_mev), return_inverse=True)
    n = index.max() + 1
    group_weight = rng.dirichlet(np.ones(n)) * n
    return Draw(
        weight=base.weight * group_weight[index],
        norm_mean=rng.normal(0.0, problem.norm_sd),
        amplitude_mean=rng.normal(0.0, config.amplitude_sd),
        f_mean=sample_prior_function(
            len(problem.grid_mev), config.grid_step_mev, config.f_sd, config.f_length_mev, rng
        ),
    )


def pick_device(name: str) -> torch.device:
    """``auto``: the GPU if there is one."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def fit(
    problems: Sequence[CorrectedProblem], draws: Sequence[Draw], config: CorrectedPinnConfig
) -> list[CorrectedFit]:
    """Train one network per (problem, draw); results are in the given order."""
    if len(problems) != len(draws):
        msg = "one draw per problem is needed"
        raise ValueError(msg)
    start = time.perf_counter()
    device = pick_device(config.device)
    # similar sizes together, so that little is wasted on padding
    order = sorted(range(len(problems)), key=lambda i: len(problems[i].energy_mev))
    results: dict[int, CorrectedFit] = {}
    for first in range(0, len(order), config.max_batch):
        part = order[first : first + config.max_batch]
        fits = _fit_batch([problems[i] for i in part], [draws[i] for i in part], config, device)
        results.update(zip(part, fits, strict=True))
    log.info("{} networks trained on {} in {:.0f} s", len(problems), device, time.perf_counter() - start)  # fmt: skip
    return [results[i] for i in range(len(problems))]


def _fit_batch(
    problems: list[CorrectedProblem],
    draws: list[Draw],
    config: CorrectedPinnConfig,
    device: torch.device,
) -> list[CorrectedFit]:
    batch = make_batch(problems, draws, config, device)
    generator = torch.Generator().manual_seed(config.seed)
    net = BatchedResidualNet(len(problems), batch.norm_sd.shape[1], config, generator).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, config.epochs, eta_min=config.learning_rate / 100
    )
    for _ in range(config.epochs):
        optimiser.zero_grad()
        total = sum(negative_log_posterior(net, batch, config).values())
        total.sum().backward()
        optimiser.step()
        schedule.step()
    with torch.no_grad():
        terms = {k: v.cpu().numpy() for k, v in negative_log_posterior(net, batch, config).items()}
        f = net.f(batch.grid)
        sigma = (batch.grid_phys * torch.exp(net.amplitude[:, None] + f)).cpu().numpy()
        amplitude, norm = net.amplitude.cpu().numpy(), torch.exp(net.norm).cpu().numpy()
    bad = [
        p.label for p, v in zip(problems, sum(terms.values()), strict=True) if not np.isfinite(v)
    ]
    if bad:
        msg = f"training diverged for {sorted(set(bad))}"
        raise FloatingPointError(msg)
    return [
        CorrectedFit(
            p.label, p.grid_mev, sigma[i, : len(p.grid_mev)].astype(float), float(amplitude[i]),
            norm[i, : p.n_datasets], {k: float(v[i]) for k, v in terms.items()},
        )
        for i, p in enumerate(problems)
    ]  # fmt: skip
