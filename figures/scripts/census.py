"""Tally every photonuclear (G,...) SIG-type reaction for chosen targets in exfor_json.

Usage: uv run --project <lanthanides_project> python census.py <exfor_json_dir>
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from nn_nuclear_xs.sources.exfor_json import _Columns, classify_reaction

TARGETS = {(28, 60), (92, 233), (82, 208), (23, 51), (14, 30)}
root = Path(sys.argv[1]) / "json"

rows = defaultdict(lambda: [0, 0, set(), 99.0, 0.0])  # (target, code, cls) -> [subents, pts, entries, emin, emax]
for path in sorted(root.glob("*/*.json")):
    entry = json.loads(path.read_text(encoding="utf-8"))
    for sub, pointers in (entry.get("reactions") or {}).items():
        for ptr, reaction in pointers.items():
            rc = classify_reaction(reaction)
            if (rc.z, rc.a) not in TARGETS:
                continue
            tables = (entry.get("data_tables") or {}).get(sub) or {}
            data = _Columns.from_block(tables.get("data"))
            dcols = data.find(["DATA"], ptr)
            n = 0
            emin, emax = 99.0, 0.0
            if dcols:
                n = sum(v is not None for v in data.cells[dcols[0]])
                for name in ("EN", "EN-MEAN", "EN-MAX", "EN-RES"):
                    ec = data.find([name], ptr)
                    if ec:
                        vals = [v for v in data.cells[ec[0]] if v is not None]
                        if vals:
                            emin, emax = min(vals), max(vals)
                        break
            code = reaction.get("x4_code", "")
            key = (f"{rc.z}-{rc.a}", code, rc.quantity.value if rc.quantity else f"REJ: {rc.reason}")
            r = rows[key]
            r[0] += 1
            r[1] += n
            r[2].add(entry["entry"])
            r[3] = min(r[3], emin)
            r[4] = max(r[4], emax)

for key in sorted(rows, key=lambda k: (k[0], -rows[k][1])):
    s, n, ents, lo, hi = rows[key]
    print(f"{key[0]:7s} pts={n:5d} sub={s:3d} E=[{lo:5.1f},{hi:6.1f}] {key[2][:45]:45s} {key[1][:70]}  {sorted(ents)[:6]}")
