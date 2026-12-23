"""The paper's comparison of evaluated libraries: Table 1, Fig. 1 and Fig. 2.

Fig. 1 and Fig. 2 use MT=5 "(gamma, anything)" as the paper does. Its text calls Fig. 2 a
map of "(gamma,n)" cross sections, but MT=5 is the lumped cross section of all reactions.
TENDL-2023 is fetched only for the compared nuclides, and its MT=5 is zero below 30 MeV
because it lists the reactions one by one. It therefore appears in neither figure here.
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.utils.plotting import apply_style, save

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


def pairwise_rmse(curves: pd.DataFrame) -> pd.DataFrame:
    """RMSE (mb) between the MT=5 curves of two libraries per nuclide, 5 to 30 MeV."""
    use = curves[curves["energy_mev"].between(*RANGE_MEV) & (curves["isomer"] == 0)]
    use = use[use["mt5_mb"].notna()]
    has_strength = use.groupby("library")["mt5_mb"].transform("max") > 0
    wide = use[has_strength].pivot_table(
        index=["z", "a", "energy_mev"], columns="library", values="mt5_mb"
    )
    parts = []
    for one, two in combinations(wide.columns, 2):
        square = ((wide[one] - wide[two]) ** 2).dropna()
        rmse = np.sqrt(square.groupby(["z", "a"]).mean()).rename("rmse_mb").reset_index()
        parts.append(rmse.assign(pair=f"{one} / {two}"))
    columns = ["z", "a", "rmse_mb", "pair"]
    return pd.concat(parts, ignore_index=True)[columns] if parts else pd.DataFrame(columns=columns)


def library_report(curves: pd.DataFrame, coverage: pd.DataFrame, out: Path) -> None:
    """Write Table 1 and, where the libraries allow it, Figs. 1 and 2."""
    out.mkdir(parents=True, exist_ok=True)
    table1(coverage).to_csv(out / "table1.csv", index=False)
    rmse = pairwise_rmse(curves)
    rmse.to_csv(out / "fig01_rmse.csv", index=False)
    apply_style()
    if len(rmse):
        pairs = list(rmse.groupby("pair"))
        fig, axes = plt.subplots(
            1, len(pairs), figsize=(5 * len(pairs), 4), squeeze=False, sharey=True
        )
        for ax, (pair, group) in zip(axes[0], pairs, strict=True):
            ax.scatter(group["a"], group["rmse_mb"], s=12, color="#257de0")
            ax.set(title=pair, xlabel="Nucleon number A")
        axes[0][0].set_ylabel("RMSE of MT=5, 5-30 MeV (mb)")
        save(fig, out / "fig01_library_rmse.png")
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
