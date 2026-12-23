"""Golden values of the paper reproduction: a guard against unintended changes.

``collect`` reduces the outputs of the paper profile to a small dictionary of numbers;
``differences`` compares two such dictionaries with the tolerance of each group. The
committed values are in ``tests/golden/paper.json``. Rewrite them (only after an intended
change, with the reason in the commit message) with::

    uv run python -m vauterin_repro.verification.golden

Data counts must agree exactly. Model results depend on the device: a GPU and a CPU fit of
the same network differ in rounding and in the threshold random numbers, and XGBoost
builds slightly different histograms, hence the tolerances below.

A curve value may differ by 10 % of itself or by 3 % of the highest point of its curve,
whichever is larger. The second limit is for the tails, where few points hold the network:
fitting U-238 again with other seeds, on a CPU and on a GPU, gave 2 to 11 mb at 25 MeV
(up to 2.8 % of the peak) where the stored curve is 0.
"""

import json
import math
from pathlib import Path

import pandas as pd

from vauterin_repro.config.app_config import AppConfig, cfg as default_cfg
from vauterin_repro.datasets.exfor_selection import select_points

GOLDEN_FILE = Path("tests/golden/paper.json")

# relative tolerance per group of values
TOLERANCES = {"data": 0.0, "pinn": 0.05, "pinn_curves": 0.10, "gbdt": 0.15}
CURVE_FLOOR = 0.03  # share of the peak
CURVE_ENERGIES = (10.0, 13.5, 17.0, 20.0, 25.0)
CURVE_ISOTOPES = ("Ni-60", "V-51", "Y-89", "Pb-208", "U-238")


def collect_data(cfg: AppConfig) -> dict[str, float]:
    """Counts of the EXFOR selection, recomputed from the parsed tables."""
    interim = cfg.data.paths.interim
    raw = pd.read_parquet(interim / "exfor_gamma_n_points.parquet")
    features = pd.read_parquet(interim / "nuclide_features.parquet")
    result = select_points(raw, features[["z", "a", "Sn"]], cfg.data)
    kept, iso = result.points, result.isotopes
    qualified = iso[iso["qualifies"]]
    out: dict[str, float] = {
        "raw_points": len(raw),
        "kept_points": len(kept),
        "kept_datasets": int(kept["dataset_id"].nunique()),
        "nonpositive_points": int(kept["nonpositive"].sum()),
        "qualified_isotopes": len(qualified),
        "nuclides_with_features": len(features),
    }
    dropped = result.all_points["drop_reason"].replace("", "kept").value_counts()
    out |= {f"reason: {k}": int(v) for k, v in dropped.sort_index().items()}
    for label in CURVE_ISOTOPES:
        out[f"points {label}"] = int((kept["label"] == label).sum())
    return out


def collect_models(cfg: AppConfig) -> dict[str, dict[str, float]]:
    """Fit quality, a few curve values and the GBDT scores of the stored results."""
    res = cfg.data.paths.results
    metrics = pd.read_csv(res / "pinn/pinn_metrics.csv")
    curves = pd.read_parquet(res / "pinn/pinn_curves.parquet")
    scores = pd.read_csv(res / "gbdt/gbdt_metrics.csv")
    pinn = {
        "median_rmse_mb": float(metrics["rmse_mb"].median()),
        "median_r2": float(metrics["r2"].median()),
        "share_rmse_below_50mb": float((metrics["rmse_mb"] < 50).mean()),
    }
    points = {}
    for label in CURVE_ISOTOPES:
        curve = curves[curves["label"] == label].set_index("energy_mev")["sigma_mb"]
        points |= {f"{label} @ {e:g} MeV": float(curve.loc[e]) for e in CURVE_ENERGIES}
        points[f"{label} peak"] = float(curve.max())
    gbdt = {
        f"{r.subset} rmse_mb vs {r.reference.split()[0]}": float(r.rmse_mb)
        for r in scores.itertuples()
    }
    return {"pinn": pinn, "pinn_curves": points, "gbdt": gbdt}


def differences(golden: dict, current: dict) -> list[str]:
    """Values of ``golden`` that ``current`` misses or that are outside the tolerance.

    Curve values may always differ by ``CURVE_FLOOR`` of the peak, so that a tail near zero
    does not count as a large relative change.
    """
    out = []
    for group, values in golden.items():
        if group not in current:
            continue
        tol = TOLERANCES[group]
        for name, expected in values.items():
            floor = 0.0
            if group == "pinn_curves":
                floor = CURVE_FLOOR * values[f"{name.split()[0]} peak"]
            got = current[group].get(name, math.nan)
            if not abs(got - expected) <= max(tol * abs(expected), floor):
                out.append(f"{group} / {name}: expected {expected:.6g}, got {got:.6g}")
        out += [f"{group} / {k}: not in the golden values" for k in current[group].keys() - values]
    return out


def main() -> None:
    """Rewrite the golden file from the current results."""
    golden = {"data": collect_data(default_cfg), **collect_models(default_cfg)}
    GOLDEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_FILE.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
