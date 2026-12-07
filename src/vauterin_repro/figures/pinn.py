"""Figures of the PINN stage, drawn like the paper's Figs. 3-7.

* ``plot_fit``                 one isotope: data + PINN curve (Figs. 3 and 4);
* ``plot_loss_history``        unweighted loss components per epoch (Fig. 5);
* ``plot_constrained_vs_free`` constrained vs data-only fit (Fig. 6);
* ``plot_metric_histograms``   R^2 and RMSE over all isotopes (Fig. 7).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vauterin_repro.utils.plotting import DATA_COLOR, FIT_COLOR, apply_style, save


def _data(points: pd.DataFrame, label: str) -> pd.DataFrame:
    return points[points["label"] == label]


def plot_fit(
    points: pd.DataFrame,
    curve: pd.DataFrame,
    label: str,
    path: Path,
    *,
    ax: plt.Axes | None = None,
) -> Path | None:
    """Data (blue dots) and PINN fit (red line) of one isotope, 0-30 MeV."""
    apply_style()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.8, 4.5))
    data = _data(points, label)
    ax.scatter(
        data["energy_mev"], data["sigma_mb"], s=9, alpha=0.4, color=DATA_COLOR, label="Data"
    )
    ax.plot(curve["energy_mev"], curve["sigma_mb"], color=FIT_COLOR, lw=1.8, label="PINN Fit")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
    ax.set_title(rf"$\sigma_{{\gamma,n}}$ for {label} - PINN")
    ax.legend(loc="upper right")
    if own:
        return save(fig, path)
    return None


def plot_loss_history(
    history: pd.DataFrame, label: str, path: Path, weights: dict[str, float]
) -> Path:
    """The four *unweighted* loss components; the legend shows the weight (as in Fig. 5)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(history["epoch"], history["data"], color="red", lw=2.2, label="Data Loss")
    ax.plot(
        history["epoch"], history["lorentz"], color="blue", lw=2.2,
        label=f"Physics Loss (× {weights['lorentz']:g})",
    )  # fmt: skip
    ax.plot(
        history["epoch"], history["mono"], color="green", lw=2.2,
        label=f"Decay Penalty (× {weights['mono']:g})",
    )  # fmt: skip
    ax.plot(
        history["epoch"], history["threshold"], color="orange", lw=2.2,
        label=f"Threshold Penalty (× {weights['threshold']:g})",
    )  # fmt: skip
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss Curves ({label})")
    ax.legend(loc="upper right")
    return save(fig, path)


def plot_constrained_vs_free(
    points: pd.DataFrame,
    constrained: pd.DataFrame,
    free: pd.DataFrame,
    label: str,
    s_n: float | None,
    path: Path,
) -> Path:
    """Fig. 6: constrained (dashed orange) vs data-only (red) fit, plus the raw network."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    data = _data(points, label)
    ax.scatter(
        data["energy_mev"], data["sigma_mb"], s=9, alpha=0.35, color=DATA_COLOR, label="Data"
    )
    ax.plot(free["energy_mev"], free["sigma_mb"], color="red", lw=1.8, label="PINN Fit (raw)")
    ax.plot(
        free["energy_mev"], free["sigma_raw_mb"], color="red", lw=0.8, ls=":", alpha=0.7,
        label="raw, without output mask",
    )  # fmt: skip
    ax.plot(
        constrained["energy_mev"], constrained["sigma_mb"], color="darkorange", lw=2, ls="--",
        label="PINN Fit (constrained)",
    )  # fmt: skip
    if s_n:
        ax.axvline(s_n, color="k", lw=0.7, ls=":")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
    ax.set_title(f"{label}: with and without physical constraints")
    ax.legend(loc="upper right", fontsize=9)
    return save(fig, path)


def plot_metric_histograms(metrics: pd.DataFrame, path: Path) -> Path:
    """Fig. 7: R^2 (left) and RMSE (right) of every PINN fit."""
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    r2 = metrics["r2"].clip(lower=-1)
    ax1.hist(r2, bins=np.linspace(min(-0.05, r2.min()), 1, 30), color="tab:blue", edgecolor="k")
    ax1.set_xlabel(r"$R^2$")
    ax1.set_ylabel("Number of isotopes")
    ax1.set_title(f"R² of PINN fits (median {metrics['r2'].median():.3f})")
    ax2.hist(metrics["rmse_mb"], bins=30, color="tab:red", edgecolor="k")
    ax2.set_xlabel("RMSE (mb)")
    ax2.set_title(f"RMSE of PINN fits (median {metrics['rmse_mb'].median():.1f} mb)")
    return save(fig, path)
