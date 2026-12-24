import json, sys, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nn_nuclear_xs.sources.exfor_json import _Columns, energy_heading
root = Path(sys.argv[1]) / "json"
df = pd.read_csv(Path(sys.argv[2]) / "paper_nuclei_points.csv")
b = df[(df.z == 82) & (df.a == 208) & df.quantity.isin(["gn", "gn+gnp"])]
par = []
for p in sorted(root.glob("*/*.json")):
    e = json.loads(p.read_text())
    for sub, ptrs in (e.get("reactions") or {}).items():
        for ptr, r in ptrs.items():
            code = r.get("x4_code", "")
            if re.fullmatch(r"\(82-PB-208\(G,N\)82-PB-207,PAR,SIG\)", code):
                t = (e.get("data_tables") or {}).get(sub) or {}
                d = _Columns.from_block(t.get("data"))
                ec, dc = d.find(["EN"], ptr), d.find(["DATA"], ptr)
                if ec and dc:
                    for x, y in zip(d.cells[ec[0]], d.cells[dc[0]]):
                        if x is not None and y is not None and x <= 30:
                            par.append((f"{e['entry']}-{sub}", x, y * (1000 if d.units[dc[0]] == "B" else 1)))
par = pd.DataFrame(par, columns=["ds", "e", "s"])
print(par.groupby("ds").agg(n=("e", "size"), emin=("e", "min"), emax=("e", "max"), smax=("s", "max")))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(b.energy_mev, b.sigma_mb, s=8, alpha=0.5, label=f"(G,N) + sums, N={len(b)}")
ax.scatter(par.e, par.s, s=8, alpha=0.5, c="r", label=f"(G,N) PAR, N={len(par)}")
ax.set_xlim(0, 30); ax.legend(); ax.grid(alpha=.3); ax.set_title("Pb-208: B + PAR (compare paper Fig. 3)")
fig.savefig(Path(sys.argv[2]) / "pb208_with_par.png", dpi=110)
