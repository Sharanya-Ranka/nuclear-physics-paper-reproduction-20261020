"""Fit one PINN per qualifying isotope (paper Sec. 3.3), in parallel processes.

For each isotope:
1. build the normalised problem from its training points (``IsotopeProblem``);
2. train for ``epochs`` full-batch Adam steps, recording the four unweighted loss
   components at every epoch (the paper's Fig. 5);
3. predict on the 0-30 MeV grid (0.1 MeV steps), clamp and mask (the GBDT targets);
4. score the fit against the training points: RMSE (mb) and R^2 (the paper's Fig. 7).

A failure of one isotope is logged as an ERROR and does not stop the others.
"""

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from loguru import logger as log

from vauterin_repro.config.logs import LogConfig
from vauterin_repro.config.models import PinnConfig
from vauterin_repro.models.pinn import IsotopeProblem, PinnLoss, PinnNet, predict_mb
from vauterin_repro.utils.inspect import log_frame
from vauterin_repro.utils.logger_setup import setup_worker_logging


@dataclass
class PinnFit:
    """Result of fitting one isotope."""

    label: str
    z: int
    a: int
    s_n: float | None
    e0_mev: float
    n_points: int
    constrained: bool
    history: pd.DataFrame  # epoch, data, lorentz, mono, threshold, total
    curve: pd.DataFrame  # energy_mev, sigma_mb (masked), sigma_raw_mb (network as is)
    metrics: dict[str, float] = field(default_factory=dict)
    state_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    nan_mono_epochs: int = 0
    seconds: float = 0.0


def prediction_grid(config: PinnConfig) -> np.ndarray:
    """0, 0.1, ..., 30 MeV (301 points), rounded so the energies compare exactly."""
    n = round((config.grid_max_mev - config.grid_min_mev) / config.grid_step_mev) + 1
    return np.round(np.linspace(config.grid_min_mev, config.grid_max_mev, n), 6)


def resolve_device(name: str) -> torch.device:
    """``auto`` -> ``cuda`` when PyTorch sees a GPU, else ``cpu``; explicit names are checked."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        msg = (
            "device 'cuda' requested but PyTorch sees no GPU (install with `uv sync --extra cuda`)"
        )
        raise RuntimeError(msg)
    return torch.device(name)


def _seed_for(config: PinnConfig, z: int, a: int) -> int:
    """Per-isotope seed: results do not depend on the order or the number of workers."""
    return config.seed + 1000 * z + a


def r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination."""
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan


def fit_isotope(
    problem: IsotopeProblem, config: PinnConfig, *, constrained: bool = True
) -> PinnFit:
    """Train the PINN of one isotope and return curve, history and metrics."""
    start = time.perf_counter()
    seed = _seed_for(config, problem.z, problem.a)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = PinnNet(config.hidden_layers, config.hidden_width)
    loss_fn = PinnLoss(problem, config, generator, constrained=constrained)
    optimiser = torch.optim.Adam(net.parameters(), lr=config.learning_rate)
    log.debug(
        "{}: {} points, E {:.2f}-{:.2f} MeV, sigma_max {:.1f} mb, S_n {}, E0 {:.2f} MeV "
        "(norm {:.3f}), seed {}, constrained={}",
        problem.label,
        len(problem.energy_mev),
        problem.norm.e_min,
        problem.norm.e_max,
        problem.norm.s_max,
        f"{problem.s_n:.3f} MeV" if problem.s_n else "unknown",
        problem.e0_mev,
        problem.e0_norm,
        seed,
        constrained,
    )

    history = np.zeros((config.epochs, 5))
    nan_mono = 0
    for epoch in range(config.epochs):
        optimiser.zero_grad()
        comps = loss_fn.components(net)
        if not torch.isfinite(comps["mono"]):
            # paper: "In rare cases where the monotonicity term becomes unstable (e.g.,
            # producing NaNs), the term is temporarily disabled"
            nan_mono += 1
            comps["mono"] = torch.zeros(())
            if nan_mono == 1:
                log.warning(
                    "{}: monotonicity term is NaN at epoch {}; disabled", problem.label, epoch
                )
        total = loss_fn.total(comps)
        total.backward()
        optimiser.step()
        history[epoch] = [
            comps["data"].item(),
            comps["lorentz"].item(),
            comps["mono"].item(),
            comps["threshold"].item(),
            total.item(),
        ]
        log.trace("{} epoch {}: {}", problem.label, epoch, np.round(history[epoch], 6))
        if epoch % config.log_every_epochs == 0 or epoch == config.epochs - 1:
            d, lo, mo, th, to = history[epoch]
            log.debug(
                "{} epoch {:>4}: data {:.5f} lorentz {:.5f} mono {:.5f} threshold {:.5f} "
                "total {:.5f}",
                problem.label, epoch, d, lo, mo, th, to,
            )  # fmt: skip

    grid = prediction_grid(config)
    curve = pd.DataFrame(
        {
            "energy_mev": grid,
            "sigma_mb": predict_mb(net, problem, grid, mask=config.output_mask),
            "sigma_raw_mb": predict_mb(net, problem, grid, mask=False),
        }
    )
    fitted = predict_mb(net, problem, problem.energy_mev, mask=config.output_mask)
    metrics = {
        "rmse_mb": float(np.sqrt(np.mean((fitted - problem.sigma_mb) ** 2))),
        "r2": r2_score(problem.sigma_mb, fitted),
        "final_data_loss": float(history[-1, 0]),
        "final_lorentz_loss": float(history[-1, 1]),
        "peak_mb": float(curve["sigma_mb"].max()),
        "peak_energy_mev": float(curve["energy_mev"][curve["sigma_mb"].idxmax()]),
    }
    return PinnFit(
        label=problem.label,
        z=problem.z,
        a=problem.a,
        s_n=problem.s_n,
        e0_mev=problem.e0_mev,
        n_points=len(problem.energy_mev),
        constrained=constrained,
        history=pd.DataFrame(history, columns=["data", "lorentz", "mono", "threshold", "total"])
        .rename_axis("epoch")
        .reset_index(),
        curve=curve,
        metrics=metrics,
        state_dict={k: v.detach().clone() for k, v in net.state_dict().items()},
        nan_mono_epochs=nan_mono,
        seconds=time.perf_counter() - start,
    )


def build_problems(
    train_points: pd.DataFrame, isotopes: pd.DataFrame, config: PinnConfig
) -> list[IsotopeProblem]:
    """One ``IsotopeProblem`` per qualifying isotope (sorted by Z, A)."""
    problems = []
    qualifying = isotopes[isotopes["qualifies"]].sort_values(["z", "a"])
    for row in qualifying.itertuples():
        pts = train_points[(train_points["z"] == row.z) & (train_points["a"] == row.a)]
        problems.append(
            IsotopeProblem.build(
                label=row.label,
                z=int(row.z),
                a=int(row.a),
                s_n=None if pd.isna(row.s_n) else float(row.s_n),
                energy_mev=pts["energy_mev"].to_numpy(float),
                sigma_mb=pts["sigma_mb"].to_numpy(float),
                config=config,
            )
        )
    log.info("Built {} PINN problems", len(problems))
    return problems


# --- parallel execution -------------------------------------------------------------------


def _init_worker(log_config: LogConfig, file_level: str) -> None:
    """Worker start-up: logging, and one torch thread per process (parallelism is across
    isotopes; nested threading would only oversubscribe the CPUs).
    """
    setup_worker_logging(log_config, file_level)
    torch.set_num_threads(1)


def _fit_job(problem: IsotopeProblem, config: PinnConfig, constrained: bool) -> PinnFit:
    return fit_isotope(problem, config, constrained=constrained)


def fit_all(
    problems: list[IsotopeProblem],
    config: PinnConfig,
    log_config: LogConfig,
    file_level: str,
    *,
    constrained: bool = True,
) -> list[PinnFit]:
    """Fit every problem: batched on a GPU if one is configured/available, otherwise in
    ``config.n_workers`` CPU processes (0 = CPUs - 1).
    """
    device = resolve_device(config.device)
    if device.type == "cuda":
        from vauterin_repro.training.pinn_batched import fit_all_batched

        log.info("Using {} ({})", device, torch.cuda.get_device_name(device))
        return fit_all_batched(problems, config, device, constrained=constrained)
    n_workers = config.n_workers or max(1, (os.cpu_count() or 2) - 1)
    n_workers = min(n_workers, len(problems)) or 1
    log.info(
        "Fitting {} PINNs ({} epochs each, constrained={}) on {} worker processes",
        len(problems),
        config.epochs,
        constrained,
        n_workers,
    )
    fits: list[PinnFit] = []
    start = time.perf_counter()
    if n_workers == 1:
        torch.set_num_threads(1)
        for problem in problems:
            fits.append(_fit_job(problem, config, constrained))
            _report(fits[-1], len(fits), len(problems))
        return fits
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=get_context("spawn"),  # fork + torch threads can deadlock
        initializer=_init_worker,
        initargs=(log_config, file_level),
    ) as pool:
        futures = {pool.submit(_fit_job, p, config, constrained): p for p in problems}
        for future in as_completed(futures):
            problem = futures[future]
            try:
                fits.append(future.result())
            except Exception:
                log.exception("PINN fit of {} failed", problem.label)
                continue
            _report(fits[-1], len(fits), len(problems))
    log.info("All PINN fits done in {:.1f} min", (time.perf_counter() - start) / 60)
    return sorted(fits, key=lambda f: (f.z, f.a))


def _report(fit: PinnFit, done: int, total: int) -> None:
    m = fit.metrics
    log.info(
        "[{}/{}] {:<7} n={:<4} RMSE {:7.2f} mb  R2 {:6.3f}  peak {:6.1f} mb @ {:5.1f} MeV  ({:.0f} s)",
        done, total, fit.label, fit.n_points, m["rmse_mb"], m["r2"], m["peak_mb"],
        m["peak_energy_mev"], fit.seconds,
    )  # fmt: skip
    if fit.nan_mono_epochs:
        log.warning("{}: monotonicity term was NaN in {} epochs", fit.label, fit.nan_mono_epochs)


def fits_to_tables(fits: list[PinnFit]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(curves, metrics, histories) as long tables keyed by z, a, label."""
    curves = pd.concat(
        [f.curve.assign(z=f.z, a=f.a, label=f.label, s_n=f.s_n) for f in fits], ignore_index=True
    )
    metrics = pd.DataFrame(
        [
            {
                "z": f.z, "a": f.a, "label": f.label, "n_points": f.n_points, "s_n": f.s_n,
                "e0_mev": f.e0_mev, "nan_mono_epochs": f.nan_mono_epochs, "seconds": f.seconds,
                **f.metrics,
            }
            for f in fits
        ]
    )  # fmt: skip
    histories = pd.concat(
        [f.history.assign(z=f.z, a=f.a, label=f.label) for f in fits], ignore_index=True
    )
    log_frame(curves, "PINN curves on the grid (GBDT targets)")
    log_frame(metrics.sort_values("r2"), "PINN fit metrics (worst R2 first)")
    return curves, metrics, histories
