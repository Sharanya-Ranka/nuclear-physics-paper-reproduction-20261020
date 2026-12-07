"""Plot candidate EXFOR subsets for the paper's example nuclei, to compare with its figures.

Usage: uv run --project <lanthanides_project> --with matplotlib python subsets.py <exfor_json_dir> <outdir>
"""

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nn_nuclear_xs.config.data import DataConfig, Scope
from nn_nuclear_xs.sources.exfor_json import iter_entry_points

root, out = Path(sys.argv[1]), Path(sys.argv[2])
cfg = dataclasses.replace(DataConfig(), scope=Scope(z_min=1, z_max=100))
recs = []
for path in sorted((root / "json").glob("*/*.json")):
    entry = json.loads(path.read_text(encoding="utf-8"))
    for r in iter_entry_points(entry, cfg):
        if (r["z"], r["a"]) in {(28, 60), (82, 208), (92, 233), (23, 51), (14, 30)}:
            recs.append(r)
df = pd.DataFrame(recs)
df = df[(df.energy_heading == "EN") | (df.energy_heading == "EN-MEAN") | df.energy_heading.isna()] if "energy_heading" in df else df
df = df.dropna(subset=["energy_mev", "sigma_mb"])
df = df[(df.energy_mev <= 30) & (df.energy_mev > 0)]
df["is_eval"] = df.sf9.fillna("").str.contains("EVAL")
df.to_csv(out / "paper_nuclei_points.csv", index=False)

subsets = {
    "A: (G,N) only [≈ your filter]": lambda d: d[(d.quantity == "gn")],
    "B: + (G,N)+(G,N+P) sums": lambda d: d[d.quantity.isin(["gn", "gn+gnp"])],
    "C: B without EVAL": lambda d: d[d.quantity.isin(["gn", "gn+gnp"]) & ~d.is_eval],
    "D: B + neutron yields (G,X)/(G,SN)": lambda d: d[d.quantity.isin(["gn", "gn+gnp", "xn", "sn"])],
}
for (z, a, name) in [(28, 60, "Ni-60"), (82, 208, "Pb-208"), (92, 233, "U-233"), (23, 51, "V-51"), (14, 30, "Si-30")]:
    d0 = df[(df.z == z) & (df.a == a)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharey=True)
    for ax, (title, f) in zip(axes, subsets.items()):
        d = f(d0)
        for ds, g in d.groupby("dataset_id"):
            ax.scatter(g.energy_mev, g.sigma_mb, s=8, alpha=0.6, label=f"{ds} {g.quantity.iloc[0]} {g.sf8.iloc[0]} {g.sf9.iloc[0]}".strip())
        ax.set_title(f"{name} {title}\nN={len(d)} (>0: {(d.sigma_mb > 0).sum()})", fontsize=9)
        ax.set_xlim(0, 30)
        ax.set_xlabel("E (MeV)")
        ax.grid(alpha=0.3)
        if len(d) and d.dataset_id.nunique() <= 12:
            ax.legend(fontsize=5, loc="upper right")
    axes[0].set_ylabel("sigma (mb)")
    fig.tight_layout()
    fig.savefig(out / f"subsets_{name}.png", dpi=110)
    print(name, {t: len(f(d0)) for t, f in subsets.items()})
