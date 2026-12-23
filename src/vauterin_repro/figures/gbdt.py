"""Figures of the GBDT stage, drawn like the paper's Figs. 8-16.

* ``plot_split_chart``        isotopes on the nuclear chart, by subset (Fig. 8);
* ``plot_learning_curve``     train / validation RMSE per boosting round (Fig. 9);
* ``plot_validation_scatter`` predicted vs PINN value, validation set (Fig. 10);
* ``plot_shap_summary``       SHAP beeswarm of the top features (Fig. 11);
* ``plot_showcase``           predictions with confidence bands (Figs. 12-16).

As in the paper, curves of the evaluated libraries are shown for comparison where they are
available (``vrepro libraries``). No model is trained on them. The PINN curve is drawn too
where the isotope was fitted.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vauterin_repro.utils.plotting import DATA_COLOR, FIT_COLOR, apply_style, save

# colour and dash pattern together, so that the curves differ without colour too
LIBRARY_STYLE = {
    "TENDL-2023": {"color": "#008a17", "ls": "-."},
    "ENDF/B-VIII.1": {"color": "#6a4ce2", "ls": ":"},
    "JENDL-5": {"color": "#f2a600", "ls": (0, (5, 1))},
    "IAEA-2019": {"color": "#00b894", "ls": (0, (3, 1, 1, 1))},
}
_SUBSET_COLORS = {"train": "tab:blue", "validation": "tab:orange", "test": "tab:green"}


def plot_split_chart(split_table: pd.DataFrame, path: Path) -> Path:
    """Fig. 8: (N, Z) of every PINN-fitted isotope, coloured by subset."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for subset, group in split_table.groupby("subset"):
        ax.scatter(
            group["a"] - group["z"], group["z"], s=26, marker="s",
            color=_SUBSET_COLORS[subset], label=f"{subset} ({len(group)})",
        )  # fmt: skip
    ax.set_xlabel("Neutron number N")
    ax.set_ylabel("Proton number Z")
    ax.set_title("Isotopic distribution of the dataset")
    ax.legend(loc="upper left")
    return save(fig, path)


def plot_learning_curve(learning: pd.DataFrame, best_iteration: int | None, path: Path) -> Path:
    """Fig. 9: RMSE per boosting round."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(learning["round"], learning["train"], color="red", label="Train RMSE")
    if "validation" in learning:
        ax.plot(learning["round"], learning["validation"], color="blue", label="Validation RMSE")
    if best_iteration is not None:
        ax.axvline(
            best_iteration, color="grey", ls=":", lw=1, label=f"best round {best_iteration}"
        )
    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("RMSE")
    ax.set_title("Learning Curve: Training and Validation RMSE")
    ax.legend(loc="upper right")
    return save(fig, path)


def plot_validation_scatter(rows: pd.DataFrame, path: Path) -> Path:
    """Fig. 10: predicted vs true (PINN) cross sections, colour = mass number."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sc = ax.scatter(
        rows["true_mb"], rows["pred_mb"], c=rows["A"], cmap="plasma", s=40, alpha=0.6,
        edgecolors="k", linewidths=0.3,
    )  # fmt: skip
    top = float(max(rows["true_mb"].max(), rows["pred_mb"].max()))
    ax.plot([0, top], [0, top], "r--", lw=1.8, label="Perfect Agreement")
    fig.colorbar(sc, ax=ax, label="Mass Number (A)")
    ax.set_xlabel("True Cross Section (mb)")
    ax.set_ylabel("Predicted Cross Section (mb)")
    ax.set_title("Predicted vs. True Cross Section on Validation Set")
    ax.legend(loc="upper left")
    return save(fig, path)


def plot_shap_summary(shap: pd.DataFrame, values: pd.DataFrame, path: Path, top: int = 20) -> Path:
    """Fig. 11: one row per feature (ranked by mean |SHAP|), one dot per prediction,
    x = SHAP value, colour = feature value (blue low, red high; per-feature quantiles).
    """
    apply_style()
    order = shap.abs().mean().sort_values(ascending=False).index[:top]
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(order) + 1.5))
    rng = np.random.default_rng(0)
    for i, feat in enumerate(reversed(order)):
        x = shap[feat].to_numpy()
        v = values[feat].rank(pct=True).to_numpy()  # robust colour scale, NaN stays grey
        y = i + rng.uniform(-0.3, 0.3, len(x))
        ax.scatter(x, y, c=np.nan_to_num(v, nan=0.5), cmap="coolwarm", s=4, alpha=0.6)
    ax.set_yticks(range(len(order)), list(reversed(order)))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("SHAP value (impact on model output, mb)")
    ax.set_title("SHAP summary (colour: feature value, blue low → red high)")
    return save(fig, path)


def plot_showcase(
    showcase: pd.DataFrame,
    points: pd.DataFrame,
    curves: pd.DataFrame,
    labels: tuple[str, ...],
    path: Path,
    ncols: int = 2,
    title: str = "",
    libraries: pd.DataFrame | None = None,
) -> Path:
    """Figs. 12-16: GBDT prediction (red) with confidence band, EXFOR data, PINN curve.

    ``libraries`` has columns library, label, energy_mev and gamma_n_mb.
    """
    apply_style()
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.1 * nrows), squeeze=False)
    for ax, label in zip(axes.ravel(), labels, strict=False):
        pred = showcase[showcase["label"] == label]
        data = points[points["label"] == label]
        pinn = curves[curves["label"] == label]
        if len(data):
            ax.scatter(
                data["energy_mev"], data["sigma_mb"], s=8, alpha=0.35, color=DATA_COLOR,
                label="EXFOR data",
            )  # fmt: skip
        if len(pinn):
            ax.plot(
                pinn["energy_mev"], pinn["sigma_mb"], color="k", lw=1, ls="--", label="PINN fit"
            )
        if libraries is not None:
            for library, curve in libraries[libraries["label"] == label].groupby("library"):
                ax.plot(
                    curve["energy_mev"], curve["gamma_n_mb"], lw=1.2, label=library,
                    **LIBRARY_STYLE[library],
                )  # fmt: skip
        if len(pred):
            if "ci_low" in pred:
                ax.fill_between(
                    pred["energy_mev"], pred["ci_low"], pred["ci_high"], color=FIT_COLOR,
                    alpha=0.18, label="CI band",
                )  # fmt: skip
            ax.plot(pred["energy_mev"], pred["main"], color=FIT_COLOR, lw=1.8, label="Prediction")
        else:
            ax.text(0.5, 0.5, "no features", transform=ax.transAxes, ha="center")
        ax.set_xlim(0, 30)
        ax.set_title(label)
        ax.set_xlabel("Energy (MeV)")
        ax.set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes.ravel()[len(labels) :]:
        ax.set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return save(fig, path)
