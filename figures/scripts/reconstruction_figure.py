"""Clean 3-panel figure: EXFOR selection that reproduces the paper's Fig. 3/4 data clouds.

Usage: uv run --project <lanthanides_project> --with matplotlib python reconstruction_figure.py <exfor_json_dir> <points_csv> <out_png>
"""
import json, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nn_nuclear_xs.sources.exfor_json import _Columns

root, pts, out = Path(sys.argv[1]) / "json", pd.read_csv(sys.argv[2]), sys.argv[3]
par = []
for p in sorted(root.glob("*/*.json")):
    e = json.loads(p.read_text())
    for sub, ptrs in (e.get("reactions") or {}).items():
        for ptr, r in ptrs.items():
            m = re.fullmatch(r"\((\d+)-[A-Z]+-(\d+)\(G,N\)[^,]*,PAR,SIG\)", r.get("x4_code", ""))
            if not m:
                continue
            z, a = int(m.group(1)), int(m.group(2))
            d = _Columns.from_block(((e.get("data_tables") or {}).get(sub) or {}).get("data"))
            ec, dc = d.find(["EN"], ptr), d.find(["DATA"], ptr)
            if ec and dc:
                f = 1000 if d.units[dc[0]] == "B" else 1
                par += [(z, a, x, y * f) for x, y in zip(d.cells[ec[0]], d.cells[dc[0]]) if x is not None and y is not None and x <= 30]
par = pd.DataFrame(par, columns=["z", "a", "energy_mev", "sigma_mb"])

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
cats = [("gn", "(G,N)", "#1f77b4"), ("gn+gnp", "(G,N)+(G,N+P)", "#ff7f0e")]
for ax, (z, a, nm) in zip(axes, [(28, 60, "Ni-60"), (82, 208, "Pb-208"), (92, 233, "U-233")]):
    d = pts[(pts.z == z) & (pts.a == a)]
    n = 0
    for q, lab, c in cats:
        g = d[d.quantity == q]
        n += len(g)
        ax.scatter(g.energy_mev, g.sigma_mb, s=7, alpha=0.55, c=c, label=f"{lab}: {len(g)}")
    g = par[(par.z == z) & (par.a == a)]
    if len(g):
        n += len(g)
        ax.scatter(g.energy_mev, g.sigma_mb, s=7, alpha=0.55, c="#d62728", label=f"(G,N),PAR: {len(g)}")
    ax.set_title(f"{nm}: {n} points", fontsize=11)
    ax.set_xlim(0, 30); ax.set_xlabel("Energy (MeV)"); ax.grid(alpha=0.3, ls="--")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
axes[0].set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
fig.tight_layout(); fig.savefig(out, dpi=200)
