"""The paper's comparison of evaluated libraries: Table 1, Fig. 1 and Fig. 2.

Fig. 1 and Fig. 2 use MT=5 "(gamma, anything)" as the paper does. What a library puts there
is its own choice: TENDL-2023 lists most reactions one by one and leaves only the rest in
MT=5, and ENDF/B-VIII.1 does so for a few nuclides. Fig. 1 therefore gets a second panel that
compares the same reaction, (gamma,n), for the same nuclides.
"""

from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.utils.plotting import PAPER_STYLE, apply_style, save

# paper, Table 1: isotopes and per cent with MT=50, MT=4, MT=5
PAPER_TABLE1 = {
    "TENDL-2023": (2825, 98.69, 99.75, 99.96),
    "JENDL-5": (2684, 0.04, 0.00, 99.96),
    "ENDF/B-VIII.1": (222, 6.31, 4.95, 96.85),
    "IAEA-2019": (219, 5.02, 3.20, 97.26),
}
RANGE_MEV = (5.0, 30.0)


def table1(coverage: pd.DataFrame) -> pd.DataFrame:
    """Our count next to the paper's, for the complete libraries that are present."""
    rows = []
    for library, group in coverage.groupby("library"):
        share = [round(100 * group[c].mean(), 2) for c in ("mt50", "mt4", "mt5")]
        rows.append((library, len(group), *share, *PAPER_TABLE1[library]))
    names = ["n", "mt50", "mt4", "mt5"]
    return pd.DataFrame(rows, columns=["library", *names, *(f"paper_{n}" for n in names)])


def pairwise_rmse(curves: pd.DataFrame, value: str = "mt5_mb") -> pd.DataFrame:
    """RMSE (mb) between the curves of two libraries per nuclide, 5 to 30 MeV."""
    use = curves[curves["energy_mev"].between(*RANGE_MEV) & (curves["isomer"] == 0)]
    use = use[use[value].notna()]
    has_strength = use.groupby("library")[value].transform("max") > 0
    wide = use[has_strength].pivot_table(
        index=["z", "a", "energy_mev"], columns="library", values=value
    )
    parts = []
    for one, two in combinations(wide.columns, 2):
        square = ((wide[one] - wide[two]) ** 2).dropna()
        rmse = np.sqrt(square.groupby(["z", "a"]).mean()).rename("rmse_mb").reset_index()
        parts.append(rmse.assign(pair=f"{one} / {two}"))
    columns = ["z", "a", "rmse_mb", "pair"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def differences(curves: pd.DataFrame) -> pd.DataFrame:
    """RMSE of MT=5 and of (gamma,n) side by side, per nuclide and pair of libraries."""
    keys = ["z", "a", "pair"]
    lumped = pairwise_rmse(curves).rename(columns={"rmse_mb": "mt5_rmse_mb"})
    same = pairwise_rmse(curves, "gamma_n_mb").rename(columns={"rmse_mb": "gamma_n_rmse_mb"})
    return lumped.merge(same, on=keys, how="outer")


# the pairs of the paper's Fig. 1
PAIRS = {
    "ENDF/B-VIII.1 / TENDL-2023": ("#9AA0AC", "^", "ENDF/B / TENDL"),
    "JENDL-5 / TENDL-2023": ("#1D76CA", ".", "JENDL / TENDL"),
    "ENDF/B-VIII.1 / JENDL-5": ("#DF2166", "x", "ENDF/B / JENDL"),
}


def difference_figure(
    table: pd.DataFrame,
    path: Path,
    style: Mapping[str, Any] = PAPER_STYLE,
    figsize: tuple[float, float] = (11, 4),
) -> Path:
    """Fig. 1 as in the paper (MT=5), and the same for (gamma,n)."""
    panels = {"mt5_rmse_mb": "MT=5, as in the paper", "gamma_n_rmse_mb": "Same reaction: (γ,n)"}
    with plt.rc_context(dict(style)):
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
        for ax, (column, title) in zip(axes, panels.items(), strict=True):
            for pair, (colour, marker, name) in PAIRS.items():
                part = table[table["pair"] == pair]
                if len(part):
                    ax.scatter(
                        part["a"], part[column], s=16, marker=marker, color=colour, label=name
                    )
            ax.set(title=title, xlabel="Nucleon number A")
        axes[0].set_ylabel("Difference, 5-30 MeV (RMS, mb)")
        axes[0].legend(loc="upper left")
        fig.tight_layout()
        return save(fig, path)


def library_report(curves: pd.DataFrame, coverage: pd.DataFrame, out: Path) -> None:
    """Write Table 1 and, where the libraries allow it, Figs. 1 and 2."""
    out.mkdir(parents=True, exist_ok=True)
    table1(coverage).to_csv(out / "table1.csv", index=False)
    table = differences(curves)
    table.to_csv(out / "fig01_rmse.csv", index=False)
    if table["pair"].isin(PAIRS).any():
        difference_figure(table, out / "fig01_library_rmse.png")
    apply_style()
    maps = [x for x in ("ENDF/B-VIII.1", "JENDL-5") if x in set(curves["library"])]
    if maps:
        fig, axes = plt.subplots(1, len(maps), figsize=(6.5 * len(maps), 5), squeeze=False)
        for ax, library in zip(axes[0], maps, strict=True):
            mine = curves[(curves["library"] == library) & (curves["isomer"] == 0)]
            top = mine.groupby(["z", "a"])["mt5_mb"].max().reset_index()
            dots = ax.scatter(
                top["a"] - top["z"], top["z"], c=top["mt5_mb"], s=6, marker="s", cmap="Blues"
            )
            fig.colorbar(dots, ax=ax, label="Largest MT=5 cross section (mb)")
            ax.set(title=library, xlabel="Neutron number N", ylabel="Proton number Z")
        save(fig, out / "fig02_library_maximum.png")
    if len(maps) < 2:
        log.warning("Figs. 1 and 2 are incomplete: archives missing (see the warnings above)")
