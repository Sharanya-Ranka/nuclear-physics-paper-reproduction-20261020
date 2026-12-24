"""Figures of the comparison document: paper, reproduction and corrected version together.

Each version keeps its colour in every figure (the same as in the document's style file), and
a second mark (dashes, marker or label), so that nothing depends on colour alone.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from vauterin_repro.physics.baseline import REFITTED, sigma_phys
from vauterin_repro.physics.gdr import gdr_systematics, photoabsorption_cross_section
from vauterin_repro.utils.plotting import save

PAPER, REPRODUCTION, CORRECTED = "#3D4657", "#1D76CA", "#DF2166"
OTHER, LIBRARY, MARK = "#9AA0AC", "#2C7A4B", "#945EB2"
STYLE = {
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.grid": True,
    "axes.edgecolor": "#5A5A66", "xtick.color": "#5A5A66", "ytick.color": "#5A5A66",
    "xtick.labelcolor": "#1F1F24", "ytick.labelcolor": "#1F1F24", "text.color": "#1F1F24",
    "mathtext.fontset": "dejavusans", "grid.color": "#EDE3F1", "grid.linestyle": "-", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5, "savefig.bbox": "tight",
}  # fmt: skip
MODEL_NAMES = {
    "corrected": "Corrected version",
    "direct trees": "Trees on measured points,\nno first stage",
    "nearest isotope": "Curve of the nearest\nmeasured isotope",
    "physics baseline": "Physics baseline,\nnothing learnt",
    "paper": "Paper's second stage",
}
MODEL_COLOURS = {"corrected": CORRECTED, "paper": PAPER}


def _intervals(ax: plt.Axes, table: pd.DataFrame, colours: Sequence[str]) -> None:
    """Median and 95 % interval per row, in percent, first row on top."""
    y = np.arange(len(table))[::-1]
    for yi, (_, row), colour in zip(y, table.iterrows(), colours, strict=True):
        ax.plot([100 * row["low"], 100 * row["high"]], [yi, yi], color=colour, lw=2)
        ax.plot(100 * row["median"], yi, "o", color=colour, ms=7, mec="white", mew=1.2)
        ax.annotate(f"{100 * row['median']:.1f}", (100 * row["median"], yi), (0, 7),
                    textcoords="offset points", ha="center", fontsize=8)  # fmt: skip
    ax.set_yticks(y)
    ax.set_ylim(-0.6, len(table) - 0.3)
    ax.grid(axis="y", visible=False)


def anatomy(label: str, points: pd.DataFrame, nuclide: pd.Series, path: Path) -> Path:
    """One measured isotope with the words used for its parts."""
    own = points[(points["label"] == label) & points["energy_mev"].between(5, 25)]
    peak = own.loc[own["sigma_mb"].idxmax()]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.8, 2.9))
        for i, (_, part) in enumerate(own.groupby("dataset_id")):
            ax.plot(part["energy_mev"], part["sigma_mb"], ".", ms=4, alpha=0.7,
                    color=(REPRODUCTION, MARK, OTHER, LIBRARY)[i % 4])  # fmt: skip
        top = float(peak["sigma_mb"])
        ax.set(xlim=(5, 25), ylim=(-0.03 * top, 1.2 * top), title=label,
               xlabel="Photon energy (MeV)", ylabel=r"$\sigma(\gamma,\mathrm{n})$ (mb)")  # fmt: skip
        names = {"s_n": "$S_n$: one neutron\ncan leave", "s_2n": "$S_{2n}$: two can\nleave"}
        for key, name in names.items():
            ax.axvline(nuclide[key], color=PAPER, lw=1, ls="--")
            ax.annotate(
                name, (nuclide[key], 1.17 * top), (4, 0), textcoords="offset points", va="top"
            )
        ax.annotate("largest single point", (peak["energy_mev"], top), (-10, -4),
                    textcoords="offset points", ha="right", va="top")  # fmt: skip
        ax.plot(peak["energy_mev"], top, "o", ms=8, mfc="none", mec=CORRECTED, mew=1.4)
        fig.tight_layout()
        return save(fig, path)


def baseline_parts(
    labels: Sequence[str], points: pd.DataFrame, nuclides: pd.DataFrame, path: Path
) -> Path:
    """Absorption, one-neutron probability and their product, next to the measurements."""
    energy = np.arange(5.0, 25.01, 0.05)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(6.4, 2.8))
        for ax, label in zip(axes, labels, strict=True):
            own = points[points["label"] == label]
            n = nuclides.set_index(["z", "a"]).loc[(own["z"].iloc[0], own["a"].iloc[0])]
            z, a = n.name
            absorbed = photoabsorption_cross_section(
                energy, gdr_systematics(z, a, n["beta2"], coefficients=REFITTED)
            )
            product = sigma_phys(energy, z, a, n["beta2"], n["s_n"], n["s_2n"])
            ax.plot(own["energy_mev"], own["sigma_mb"], ".", ms=3, color=OTHER, label="Measured")
            ax.plot(energy, absorbed, "--", color=PAPER, lw=1.3, label="Absorbed")
            ax.plot(energy, product, color=CORRECTED, lw=1.8, label="Formula: exactly one neutron")
            ax.axvline(n["s_2n"], color=MARK, lw=1, ls=":")
            top = max(float(own["sigma_mb"].quantile(0.995)), float(absorbed.max()))
            ax.annotate("$S_{2n}$", (n["s_2n"], 1.12 * top), (3, 0), textcoords="offset points")
            ax.set(xlim=(5, 25), ylim=(0, 1.22 * top), xlabel="Photon energy (MeV)",
                   title=f"{label} (deformation {n['beta2']:.2f})")  # fmt: skip
        axes[0].set_ylabel(r"Cross section (mb)")
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
        return save(fig, path)


def split_errors(errors: pd.Series, paper_mb: float, path: Path) -> Path:
    """Validation error of the same method on many random splits."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.4, 2.3))
        ax.hist(
            errors,
            bins=np.arange(10, 54, 4),
            color=REPRODUCTION,
            edgecolor="white",
            label="Our repeats",
        )
        ax.axvline(paper_mb, color=PAPER, lw=1.6, ls="--", label="Reported in the paper")
        ax.set(xlabel="Validation error (mb)", ylabel="Number of random splits", xlim=(8, 54))
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right")
        fig.tight_layout()
        return save(fig, path)


def model_scores(scores: pd.DataFrame, path: Path) -> Path:
    """Error of all models on held-out isotopes, for both ways of holding out."""
    use = scores[(scores["metric"] == "relative_rmse") & (scores["set"] == "corrected")]
    titles = {"element": "Whole element held out", "isotope": "Single isotopes held out"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, sharex=True)
        for ax, (scheme, title) in zip(axes, titles.items(), strict=True):
            table = use[use["scheme"] == scheme].set_index("model").loc[list(MODEL_NAMES)]
            _intervals(ax, table, [MODEL_COLOURS.get(m, OTHER) for m in table.index])
            ax.set_title(title)
            ax.set_xlabel("Median error (% of the peak)")
            ax.set_xlim(left=0)
        axes[0].set_yticklabels(MODEL_NAMES.values())
        fig.tight_layout()
        return save(fig, path)


def ladder_steps(scores: pd.DataFrame, added: Sequence[str], path: Path) -> Path:
    """Error after each correction, starting from the paper's method."""
    use = scores[(scores["metric"] == "relative_rmse") & (scores["set"] == "corrected")]
    names = ["paper", *added, "corrected"]
    shown = ["Paper's method", *added, "+ averaging\n= corrected version"]
    table = use.set_index("model").loc[names]
    colours = [PAPER, *[OTHER] * len(added), CORRECTED]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        _intervals(ax, table, colours)
        ax.set_yticklabels(shown)
        ax.set_xlabel("Median error for held-out elements (% of the peak)")
        ax.set_xlim(left=0)
        fig.tight_layout()
        return save(fig, path)


def first_stage(scores: pd.DataFrame, path: Path) -> Path:
    """Error on left-out data sets, one point per isotope: paper's network against ours."""
    table = scores.pivot(index="label", columns="model", values="relative_rmse") * 100
    several = scores.drop_duplicates("label").set_index("label")["n_datasets"] > 1
    top = float(np.nanmax(table[["paper", "corrected"]].to_numpy())) * 1.15
    low = float(np.nanmin(table[["paper", "corrected"]].to_numpy())) / 1.15
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.0, 3.8))
        ax.plot([low, top], [low, top], color=OTHER, lw=1)
        for flag, marker, name in ((True, "o", "whole data sets left out"),
                                   (False, "^", "one data set only: energy blocks")):  # fmt: skip
            part = table[several.reindex(table.index) == flag]
            ax.scatter(part["paper"], part["corrected"], s=26, marker=marker, color=CORRECTED,
                       edgecolor="white", linewidth=0.6, label=name)  # fmt: skip
        ax.set(xscale="log", yscale="log", xlim=(low, top), ylim=(low, top),
               xlabel="Paper's network: error (% of the peak)",
               ylabel="Corrected network: error (% of the peak)")  # fmt: skip
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if low <= t <= top]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_locator(NullLocator())
        ax.set_title("Below the line: corrected network better")
        ax.legend(loc="upper left")
        fig.tight_layout()
        return save(fig, path)


def repeated_fits(
    labels: Sequence[str], points: pd.DataFrame, fits: Sequence[pd.DataFrame], path: Path
) -> Path:
    """The same network fitted several times to the same points."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(labels), figsize=(6.6, 2.9))
        for ax, label in zip(axes, labels, strict=True):
            own = points[(points["label"] == label) & ~points["nonpositive"]]
            partial = own["quantity"].isin(["gn-par", "gn-isomer"])
            for part, marker, name in ((own[~partial], "o", "total cross section"),
                                       (own[partial], "^", "one final state only")):  # fmt: skip
                if len(part):
                    ax.plot(part["energy_mev"], part["sigma_mb"], marker, color=PAPER, ms=4,
                            mec="white", mew=0.4, label=name, clip_on=False)  # fmt: skip
            for i, fit in enumerate(fits):
                curve = fit[fit["label"] == label]
                ax.plot(curve["energy_mev"], curve["sigma_mb"], color=REPRODUCTION, lw=1.1,
                        alpha=0.75, zorder=4,
                        label=f"{len(fits)} fits" if i == 0 else None)  # fmt: skip
            ax.set(title=label, xlim=(5, 30), xlabel="Photon energy (MeV)")
            ax.set_ylim(0, 1.35 * ax.get_ylim()[1])
            ax.legend(loc="upper right")
        axes[0].set_ylabel(r"$\sigma(\gamma,\mathrm{n})$ (mb)")
        fig.tight_layout()
        return save(fig, path)


def coverage(table: pd.DataFrame, path: Path) -> Path:
    """Share of held-out measurements inside the bands, against what was promised."""
    use = table.assign(scheme=table["split"].str.replace(r"-\d+$", "", regex=True))
    use = use.groupby(["scheme", "level"])["isotope_mean"].mean().unstack("level") * 100
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 1.7))
        for y, scheme in enumerate(("isotope", "element")):
            for level, marker in ((68, "o"), (95, "D")):
                ax.plot(use.loc[scheme, level], y, marker, color=CORRECTED, ms=7, mec="white", clip_on=False,
                        label=f"{level} % band" if y == 0 else None)  # fmt: skip
        for level in (68, 95):
            ax.axvline(level, color=PAPER, lw=1, ls="--")
        ax.set(yticks=[0, 1], ylim=(-0.6, 1.6), xlim=(50, 101),
               xlabel="Measured points inside the band (%); dashed: promised")  # fmt: skip
        ax.set_yticklabels(["Single isotopes held out", "Whole element held out"])
        ax.grid(axis="y", visible=False)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        return save(fig, path)


def shown_isotopes(
    labels: Sequence[str],
    points: pd.DataFrame,
    curves: dict[str, pd.DataFrame],
    libraries: pd.DataFrame,
    flagged: set[str],
    path: Path,
    columns: int = 2,
) -> Path:
    """Measured points and all predictions, one panel per isotope.

    ``curves``: tables with label, energy_mev and sigma_mb under the keys ``paper``,
    ``reproduction`` and ``corrected``; the last one also has low and high (95 % band).
    """
    rows = -(-len(labels) // columns)
    styles = {
        "paper": (PAPER, "--", "Paper"),
        "reproduction": (REPRODUCTION, "-.", "Reproduction"),
        "corrected": (CORRECTED, "-", "Corrected, 95 % band"),
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(rows, columns, figsize=(6.8, 2.15 * rows + 0.3), squeeze=False)
        for ax, label in zip(axes.flat, labels, strict=False):
            top = 0.0
            own = points[points["label"] == label]
            ax.plot(own["energy_mev"], own["sigma_mb"], ".", color=OTHER, ms=3.5,
                    label="EXFOR, totals only", zorder=1)  # fmt: skip
            known = libraries[libraries["label"] == label].dropna(subset=["gamma_n_mb"])
            if len(known):
                span = known.groupby("energy_mev")["gamma_n_mb"].agg(["min", "max"])
                ax.fill_between(span.index, span["min"], span["max"], color=LIBRARY, alpha=0.3,
                                lw=1.2, label="Evaluated libraries, range")  # fmt: skip
                top = max(top, span["max"].max())
            for key, (colour, dash, name) in styles.items():
                c = curves[key]
                c = c[c["label"] == label].sort_values("energy_mev")
                if c.empty:
                    continue
                if "low" in c:
                    ax.fill_between(c["energy_mev"], c["low"], c["high"], color=colour, alpha=0.18, lw=0)  # fmt: skip
                ax.plot(c["energy_mev"], c["sigma_mb"], dash, color=colour, lw=1.7, label=name)
                top = max(top, c["sigma_mb"].max())
            if len(own):
                top = max(top, own["sigma_mb"].quantile(0.99))
            ax.set(xlim=(5, 30), ylim=(-0.04 * top, 1.35 * top))
            ax.set_title(label + (" (far from measured nuclei)" if label in flagged else ""))
        for ax in axes.flat[len(labels) :]:
            ax.set_axis_off()
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$\sigma(\gamma,n)$ (mb)")
        for i in range(columns):
            last = [ax for ax in axes[:, i] if ax.axison][-1]
            last.set_xlabel("Photon energy (MeV)")
        named = {}
        for ax in axes.flat:
            handles, names = ax.get_legend_handles_labels()
            named.update(dict(zip(names, handles, strict=True)))
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / (2.15 * rows + 0.3)))
        fig.legend(named.values(), named.keys(), loc="upper center", ncol=min(len(named), 5),
                   columnspacing=1.0, handlelength=1.6)  # fmt: skip
        return save(fig, path)
