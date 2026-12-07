"""Figures that show the *structure* of the constructed data (written by ``vrepro build``).

* ``selection_overview.png``   how many points each selection rule removed, per quantity;
* ``nuclear_chart_data.png``   which isotopes have data, and which qualify for a PINN fit;
* ``data_<isotope>.png``       every kept point of an isotope, coloured by EXFOR data set,
                               marker by quantity (the paper's Figs. 3, 4 data clouds);
* ``feature_coverage.png``     fraction of nuclides with each Table 2 feature, and the
                               correlation matrix of the features over the fitted isotopes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vauterin_repro.utils.plotting import apply_style, save

_QUANTITY_MARKERS = {"gn": "o", "gn+gnp": "s", "gn-par": "^", "gn-isomer": "v"}


def plot_selection_overview(all_points: pd.DataFrame, path: Path) -> Path:
    """Horizontal stacked bars: points per drop reason, split by quantity."""
    apply_style()
    table = (
        all_points.assign(reason=all_points["drop_reason"].replace("", "KEPT"))
        .groupby(["reason", "quantity"])
        .size()
        .unstack(fill_value=0)
    )
    table = table.loc[table.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(table) + 1.5))
    table.plot.barh(stacked=True, ax=ax, width=0.75)
    for i, total in enumerate(table.sum(axis=1)):
        ax.text(total, i, f" {total}", va="center", fontsize=9)
    ax.set_xlabel("number of EXFOR points")
    ax.set_ylabel("")
    ax.set_title("What the selection rules keep and remove")
    ax.legend(title="quantity", frameon=False)
    return save(fig, path)


def plot_nuclear_chart(isotopes: pd.DataFrame, path: Path) -> Path:
    """N-Z chart of isotopes with kept data; filled = qualifies for a PINN fit."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    n = isotopes["a"] - isotopes["z"]
    ok = isotopes["qualifies"]
    sc = ax.scatter(
        n[ok], isotopes["z"][ok], c=np.log10(isotopes["n_train_points"][ok]), cmap="viridis",
        s=22, marker="s", label=f"qualifies ({int(ok.sum())})",
    )  # fmt: skip
    ax.scatter(
        n[~ok], isotopes["z"][~ok], facecolors="none", edgecolors="grey", s=22, marker="s",
        label=f"too few points ({int((~ok).sum())})",
    )  # fmt: skip
    fig.colorbar(sc, ax=ax, label="log10(number of training points)")
    ax.set_xlabel("N")
    ax.set_ylabel("Z")
    ax.set_title("Isotopes with (γ,n) data after selection")
    ax.legend(loc="upper left")
    return save(fig, path)


def plot_isotope_data(points: pd.DataFrame, label: str, path: Path) -> Path:
    """Every kept point of one isotope, one colour per EXFOR data set."""
    apply_style()
    data = points[points["label"] == label]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for ds, group in data.groupby("dataset_id"):
        first = group.iloc[0]
        tags = "/".join(t for t in (first["quantity"], first["sf8"], first["sf9"]) if t)
        ax.scatter(
            group["energy_mev"], group["sigma_mb"], s=12, alpha=0.7,
            marker=_QUANTITY_MARKERS.get(first["quantity"], "o"),
            label=f"{ds} [{tags}] n={len(group)}",
        )  # fmt: skip
    s_n = data["s_n"].iloc[0] if len(data) else np.nan
    if np.isfinite(s_n):
        ax.axvline(s_n, color="k", lw=0.8, ls=":", label=f"S_n = {s_n:.2f} MeV")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
    ax.set_title(
        f"{label}: {len(data)} kept EXFOR points in {data['dataset_id'].nunique()} data sets"
    )
    ax.legend(fontsize=6.5, loc="upper right", frameon=True, framealpha=0.85)
    return save(fig, path)


def plot_feature_coverage(features: pd.DataFrame, fitted: pd.DataFrame, path: Path) -> Path:
    """Left: share of nuclides with each feature. Right: feature correlations (fitted set)."""
    apply_style()
    cols = [c for c in features.columns if c not in {"z", "a"}]
    sub = features.merge(fitted[["z", "a"]], on=["z", "a"])[cols]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1, 2.2]})
    coverage = pd.DataFrame(
        {"all nuclides": features[cols].notna().mean(), "fitted isotopes": sub.notna().mean()}
    )
    coverage.plot.barh(ax=ax1, width=0.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("fraction with a value")
    ax1.set_title("Feature coverage")
    corr = sub.corr().to_numpy()
    im = ax2.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax2.set_yticks(range(len(cols)), cols, fontsize=7)
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.04, label="Pearson correlation")
    ax2.set_title(f"Correlations over the {len(sub)} PINN-fitted isotopes")
    return save(fig, path)
