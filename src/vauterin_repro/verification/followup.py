"""Data selection of the authors' next paper, compared with our selection for this one.

Al Khouri et al., NIM B 577, 166148 (2026) name every EXFOR table they used for six
isotopes (their Fig. 18). The first paper has no such list, so this is the only direct look
at how the group reads EXFOR.
"""

from pathlib import Path

import pandas as pd

LIST = Path("reference/followup_2026_exfor.csv")


def _short(dataset: pd.Series) -> pd.Series:
    """``L0010-002-0`` -> ``L0010002``, the form used in the paper."""
    return dataset.str.replace("-", "").str[:8]


def compare(listed: pd.DataFrame, points: pd.DataFrame, census: pd.DataFrame) -> pd.DataFrame:
    """One row per table used by either side: ``theirs``, ``ours``, kind of quantity."""
    nuclides = listed[["z", "a"]].drop_duplicates()
    kept = points[points["drop_reason"].fillna("") == ""].merge(nuclides, on=["z", "a"])
    kept = kept.assign(dataset=_short(kept["dataset_id"]))
    ours = kept.groupby("dataset").agg(quantity=("quantity", "first"), sf9=("sf9", "first"))
    known = census.assign(dataset=_short(census["dataset_id"])).drop_duplicates("dataset")
    known = known.set_index("dataset")
    out = pd.DataFrame(index=sorted(set(listed["dataset"]) | set(ours.index)))
    out["theirs"] = out.index.isin(listed["dataset"])
    out["ours"] = out.index.isin(ours.index)
    out["quantity"] = ours["quantity"].reindex(out.index)
    out["evaluated"] = ours["sf9"].reindex(out.index) == "EVAL"
    # reactions other than (g,n): neutron yields, (g,np), (g,2n), ...
    reason = known["reject_reason"].reindex(out.index).fillna("")
    out["other_reaction"] = reason.str.startswith(("process", "sum of"))
    return out


def numbers(listed: pd.DataFrame, points: pd.DataFrame, census: pd.DataFrame) -> dict[str, str]:
    """Counts for the comparison document."""
    t = compare(listed, points, census)
    both = t[t["theirs"] & t["ours"]]
    count = {
        "next-isotopes": len(listed.drop_duplicates(["z", "a"])),
        "next-tables": int(t["theirs"].sum()),
        "next-shared": len(both),
        "next-shared-partial": int(both["quantity"].isin(["gn-par", "gn-isomer"]).sum()),
        "next-shared-sums": int((both["quantity"] == "gn+gnp").sum()),
        "next-other-reaction": int((t["theirs"] & t["other_reaction"]).sum()),
        "next-only-ours": int((t["ours"] & ~t["theirs"]).sum()),
        "next-evaluated-ours": int((t["ours"] & t["evaluated"]).sum()),
        "next-evaluated-theirs": int((t["theirs"] & t["evaluated"]).sum()),
    }
    return {k: str(v) for k, v in count.items()}
