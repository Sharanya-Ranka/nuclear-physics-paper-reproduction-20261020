"""Does the reproduction give the same answer when it is run again?

Two kinds of repeats are compared with the stored results in ``results/paper``:

- the complete run on GitHub's computers (artifact ``reproduction`` of the workflow
  ``full-run``, unpacked into ``results/paper-github``);
- new fits of a few isotopes with other seeds, on the CPU and on the GPU
  (``results/repeats``).

The summary is kept in ``reference/repeats.json``, because the runs themselves are not in git::

    uv run python -m vauterin_repro.experiments.repeats fit cuda 1234,1,2
    uv run python -m vauterin_repro.experiments.repeats summary
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig, cfg as default_cfg
from vauterin_repro.datasets.exfor_selection import training_points
from vauterin_repro.training import pinn_fit

ISOTOPES = ("Ni-60", "V-51", "Y-89", "Xe-129", "Pb-208", "U-238", "Am-241")
STORED = Path("results/paper")
GITHUB = Path("results/paper-github")
REPEATS = Path("results/repeats")
SUMMARY = Path("reference/repeats.json")
SCORED = ("close", "moderate", "different")
LAST_EPOCHS = 300


def fit(cfg: AppConfig, device: str, seeds: list[int]) -> None:
    """Fit ``ISOTOPES`` again, once per seed."""
    folder = cfg.data.paths.processed
    points = training_points(pd.read_parquet(folder / "exfor_points.parquet"), cfg.data)
    isotopes = pd.read_csv(folder / "isotopes.csv")
    problems = pinn_fit.build_problems(points, isotopes, cfg.model.pinn)
    problems = [p for p in problems if p.label in ISOTOPES]
    REPEATS.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        config = replace(cfg.model.pinn, seed=seed, device=device)
        curves = pinn_fit.fits_to_tables(pinn_fit.fit_all(problems, config, cfg.log))[0]
        curves.assign(seed=seed, dev=device).to_parquet(REPEATS / f"{device}_{seed}.parquet")
        log.info("Seed {} on {} done", seed, device)


def largest_change(stored: pd.DataFrame, other: pd.DataFrame) -> pd.Series:
    """Largest distance between two curves, per isotope, as a share of the stored peak."""
    keys = ["label", "energy_mev"]
    both = stored[[*keys, "sigma_mb"]].merge(other[[*keys, "sigma_mb"]], on=keys)
    change = (both["sigma_mb_x"] - both["sigma_mb_y"]).abs().groupby(both["label"]).max()
    return change / both.groupby("label")["sigma_mb_x"].max()


def final_loss_ratio(histories: pd.DataFrame) -> pd.Series:
    """Data loss of the last epoch divided by the median of the last epochs, per isotope."""
    loss = histories.sort_values("epoch").groupby("label")["data"]
    return loss.last() / loss.apply(lambda s: s.tail(LAST_EPOCHS).median())


def summarise() -> dict:
    """All numbers about the repeats."""
    curves = pd.read_parquet(STORED / "pinn/pinn_curves.parquet")
    manifest = json.loads((GITHUB / "manifest_pinn.json").read_text(encoding="utf-8"))
    verdicts = [
        pd.read_csv(p / "verification/summary.csv").set_index("check")["verdict"]
        for p in (STORED, GITHUB)
    ]
    scored = verdicts[0][verdicts[0].isin(SCORED)]
    again = verdicts[1].reindex(scored.index)
    fits = [pd.read_csv(p / "pinn/pinn_metrics.csv")["rmse_mb"].median() for p in (STORED, GITHUB)]
    tests = []
    for p in (STORED, GITHUB):
        m = pd.read_csv(p / "gbdt/gbdt_metrics.csv")
        row = m[(m["subset"] == "test") & m["reference"].str.startswith("EXFOR")]
        tests.append(float(row["rmse_mb"].iloc[0]))
    change = largest_change(curves, pd.read_parquet(GITHUB / "pinn/pinn_curves.parquet"))
    refits = pd.DataFrame(
        {p.stem: largest_change(curves, pd.read_parquet(p)) for p in REPEATS.glob("*.parquet")}
    )
    ends = [
        final_loss_ratio(pd.read_parquet(p / "pinn/pinn_loss_histories.parquet"))
        for p in (STORED, GITHUB)
    ]
    return {
        "github_revision": manifest["code_git_revision"],
        "github_finished_utc": manifest["finished_utc"],
        "checks": len(scored),
        "checks_same": int((scored == again).sum()),
        "checks_changed": {
            k: [scored[k], again[k]] for k in scored.index if scored[k] != again[k]
        },
        "median_fit_error_mb": fits,
        "test_error_mb": tests,
        "curves": len(change),
        "curve_change_median": float(change.median()),
        "curve_change_above_10_percent": sorted(change[change > 0.10].index),
        "refits": refits.shape[1],
        "refit_change": {k: [float(r.min()), float(r.max())] for k, r in refits.iterrows()},
        "final_loss_above_twice_typical": {
            name: {k: float(v) for k, v in e[e > 2].items()}
            for name, e in zip(("stored", "github"), ends, strict=True)
        },
    }


def main(argv: list[str]) -> None:
    """``fit <device> <seeds>`` or ``summary``."""
    if argv[0] == "fit":
        fit(default_cfg, argv[1], [int(s) for s in argv[2].split(",")])
    else:
        SUMMARY.write_text(json.dumps(summarise(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
