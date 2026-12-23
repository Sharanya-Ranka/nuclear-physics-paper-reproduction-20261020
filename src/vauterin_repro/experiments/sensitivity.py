"""How much do the reproduction's results depend on seeds, splits and assumptions?

Each *variant* changes one assumption of the paper configuration and nothing else. Its
PINNs are refitted when the change concerns them, and the GBDT is trained on ``SPLITS``
random splits. The same split seeds are used everywhere, so variants with the same isotopes
are compared split by split. Outputs (``results/sensitivity/``):

* ``runs.csv``      one row per variant and split;
* ``effects.csv``   one row per variant: medians, and the change against the baseline;
* ``effects.json``  the same as sentences, shown by ``vrepro assumptions``.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.models import LorentzPoints, SigmaNormalisation
from vauterin_repro.datasets.exfor_selection import select_points, training_points
from vauterin_repro.models import gbdt
from vauterin_repro.training import pinn_fit
from vauterin_repro.verification import paper_reference as ref

SPLITS = 10
BASELINE = "baseline"
PINN_FIGURES = ("fig03_Ni-60", "fig03_Pb-208", "fig04_Si-30", "fig04_U-233")


@dataclass(frozen=True)
class Variant:
    """One changed assumption."""

    name: str
    what: str
    change: Callable[[AppConfig], AppConfig] = lambda cfg: cfg
    refit: bool = True  # whether the PINNs change
    above_threshold: bool = False  # train the GBDT on E >= S_n only
    splits: int = SPLITS


def _pinn(**kw: object) -> Callable[[AppConfig], AppConfig]:
    return lambda c: replace(c, model=replace(c.model, pinn=replace(c.model.pinn, **kw)))


def _gbdt(**kw: object) -> Callable[[AppConfig], AppConfig]:
    return lambda c: replace(c, model=replace(c.model, gbdt=replace(c.model.gbdt, **kw)))


def _selection(**kw: object) -> Callable[[AppConfig], AppConfig]:
    return lambda c: replace(c, data=replace(c.data, selection=replace(c.data.selection, **kw)))


def _scope(**kw: object) -> Callable[[AppConfig], AppConfig]:
    return lambda c: replace(c, data=replace(c.data, scope=replace(c.data.scope, **kw)))


VARIANTS: tuple[Variant, ...] = (
    Variant(BASELINE, "the reproduction as configured", splits=50),
    Variant("pinn_seed_1", "another PINN seed", _pinn(seed=1)),
    Variant("pinn_seed_2", "another PINN seed", _pinn(seed=2)),
    Variant("pinn_seed_3", "another PINN seed", _pinn(seed=3)),
    Variant("pinn_seed_4", "another PINN seed", _pinn(seed=4)),
    Variant(
        "no_partial",
        "no partial cross sections",
        _selection(include_partial_par=False, include_isomer_partial=False),
    ),
    Variant("no_evaluated", "no evaluated tables", _selection(include_evaluated=False)),
    Variant("a_min_30", "only A >= 30", _scope(a_min=30), refit=False),
    Variant(
        "keep_nonpositive",
        "zero and negative values fitted",
        _scope(drop_nonpositive_for_training=False),
    ),
    Variant("gamma_mev", "Lorentzian width 0.1 MeV", _pinn(lorentz_gamma_mev=0.1)),
    Variant("e0_median", "centre from a 15-point running median", _pinn(peak_smoothing_points=15)),
    Variant("lorentz_grid", "Lorentzian on a grid", _pinn(lorentz_points=LorentzPoints.GRID)),
    Variant("lr_1e-4", "learning rate 0.0001", _pinn(learning_rate=1e-4)),
    Variant("lr_5e-5", "learning rate 0.00005", _pinn(learning_rate=5e-5)),
    Variant(
        "sigma_min_max",
        "literal min-max normalisation",
        _pinn(sigma_normalisation=SigmaNormalisation.MIN_TO_MAX),
    ),
    Variant(
        "above_threshold", "GBDT targets only above S_n", refit=False, above_threshold=True
    ),
    Variant(
        "colsample_literal",
        "column subsampling 0.18236 per tree",
        _gbdt(colsample_bytree=0.18236),
        refit=False,
    ),
)  # fmt: skip


def fit_pinns(cfg: AppConfig, raw: pd.DataFrame, features: pd.DataFrame) -> tuple:
    """(curves, metrics, training points) of the PINN stage under ``cfg``."""
    selected = select_points(raw, features[["z", "a", "Sn"]], cfg.data)
    train = training_points(selected.points, cfg.data)
    problems = pinn_fit.build_problems(train, selected.isotopes, cfg.model.pinn)
    fits = pinn_fit.fit_all(problems, cfg.model.pinn, cfg.log, "WARNING")
    curves, metrics, _ = pinn_fit.fits_to_tables(fits)
    return curves, metrics, train


def paper_curve_distance(curves: pd.DataFrame, reference: Path) -> float:
    """Mean relative RMSE to the paper's four published PINN fits (Figs. 3 and 4)."""
    out = []
    for figure in PINN_FIGURES:
        name, label = ref.CURVE_FIGURES[figure]
        paper = ref.digitized(reference, figure, name)
        mine = curves[curves["label"] == label]
        if paper is None or mine.empty:
            continue
        ours = np.interp(paper["x"], mine["energy_mev"], mine["sigma_mb"])
        out.append(float(np.sqrt(np.mean((ours - paper["y"]) ** 2)) / paper["y"].max()))
    return float(np.mean(out)) if out else float("nan")


def split_scores(
    table: pd.DataFrame, features: pd.DataFrame, points: pd.DataFrame, config, seeds: range
) -> list[dict]:
    """GBDT errors on each random split: last round of Fig. 9, and against EXFOR points."""
    isotopes = sorted({(int(z), int(a)) for z, a in table[["z", "a"]].itertuples(index=False)})
    measured = points.merge(features, on=["z", "a"], how="left")
    measured["ERG"] = measured["energy_mev"]
    rows = []
    for seed in seeds:
        split = gbdt.split_isotopes(isotopes, config, seed)
        model, learning = gbdt.fit(table, split, config, seed)
        blind = gbdt.rows_of(measured, split.test)
        rows.append(
            {
                "split_seed": seed,
                "rounds": len(learning["train"]),
                "train_rmse_mb": learning["train"][-1],
                "validation_rmse_mb": learning["validation"][-1],
                "test_rmse_exfor_mb": gbdt.scores(
                    blind["sigma_mb"].to_numpy(), gbdt.predict(model, blind)
                )["rmse_mb"],
            }
        )
    return rows


def run_variant(
    variant: Variant, cfg: AppConfig, raw: pd.DataFrame, features: pd.DataFrame, base: tuple | None
) -> tuple[pd.DataFrame, tuple]:
    """All splits of one variant; returns the rows and the PINN outputs."""
    changed = variant.change(cfg)
    if variant.refit or base is None:
        pinn = fit_pinns(changed, raw, features)
    else:
        scope = changed.data.scope
        pinn = tuple(t[t["a"].between(scope.a_min, scope.a_max)] for t in base)
    curves, metrics, points = pinn
    targets = curves[curves["energy_mev"] >= curves["s_n"]] if variant.above_threshold else curves
    table = gbdt.training_table(targets, features)
    gc = changed.model.gbdt
    rows = split_scores(table, features, points, gc, range(gc.seed, gc.seed + variant.splits))
    frame = pd.DataFrame(rows).assign(
        variant=variant.name,
        isotopes=metrics["label"].nunique(),
        pinn_median_rmse_mb=float(metrics["rmse_mb"].median()),
        distance_to_paper_fits=paper_curve_distance(curves, cfg.data.paths.reference),
    )
    return frame, pinn


def summarise(runs: pd.DataFrame, variants: tuple[Variant, ...] = VARIANTS) -> pd.DataFrame:
    """Medians per variant, compared with the baseline on the same split seeds."""
    base = runs[runs["variant"] == BASELINE].set_index("split_seed")
    rows = []
    for v in variants:
        mine = runs[runs["variant"] == v.name].set_index("split_seed")
        if mine.empty:
            continue
        same = base.loc[base.index.intersection(mine.index)]
        val = "validation_rmse_mb"
        paired = mine["isotopes"].iloc[0] == base["isotopes"].iloc[0]
        delta = (mine[val] - same[val]) if paired else pd.Series(dtype=float)
        rows.append(
            {
                "variant": v.name,
                "what": v.what,
                "isotopes": int(mine["isotopes"].iloc[0]),
                "splits": len(mine),
                "pinn_median_rmse_mb": mine["pinn_median_rmse_mb"].iloc[0],
                "distance_to_paper_fits": mine["distance_to_paper_fits"].iloc[0],
                "train_rmse_mb": mine["train_rmse_mb"].median(),
                "validation_rmse_mb": mine[val].median(),
                "validation_q05": mine[val].quantile(0.05),
                "validation_q95": mine[val].quantile(0.95),
                "test_rmse_exfor_mb": mine["test_rmse_exfor_mb"].median(),
                "baseline_validation_rmse_mb": same[val].median(),
                "worse_splits": int((delta > 0).sum()) if paired else None,
            }
        )
    return pd.DataFrame(rows)


def effect_sentences(effects: pd.DataFrame) -> dict[str, str]:
    """Variant -> one sentence for the assumptions listing."""
    base = effects.set_index("variant").loc[BASELINE]
    out = {
        "gbdt_split": (
            f"validation error {base.validation_rmse_mb:.1f} mb (median of {base.splits:.0f} splits), "
            f"5-95 % range {base.validation_q05:.1f}-{base.validation_q95:.1f} mb"
        )
    }
    seeds = effects[effects["variant"].str.startswith("pinn_seed")]
    if len(seeds):
        values = [base.pinn_median_rmse_mb, *seeds["pinn_median_rmse_mb"]]
        out["pinn_seed"] = (
            f"median fit error {min(values):.1f}-{max(values):.1f} mb over {len(values)} seeds"
        )
    for r in effects.itertuples():
        if r.variant == BASELINE or r.variant.startswith("pinn_seed"):
            continue
        out[r.variant] = (
            f"median fit error {base.pinn_median_rmse_mb:.1f} to {r.pinn_median_rmse_mb:.1f} mb; "
            f"distance to the paper's fits {base.distance_to_paper_fits:.1%} to "
            f"{r.distance_to_paper_fits:.1%}; GBDT training error {base.train_rmse_mb:.1f} to "
            f"{r.train_rmse_mb:.1f} mb; validation error {r.baseline_validation_rmse_mb:.1f} to "
            f"{r.validation_rmse_mb:.1f} mb"
        )
    return out


def still_to_run(
    chosen: list[Variant], stored: pd.DataFrame
) -> tuple[list[Variant], pd.DataFrame]:
    """Variants to run and the stored rows to keep, when only some variants are asked for.

    The stored baseline is used again unless a variant needs the baseline's PINN curves.
    """
    if BASELINE in set(stored["variant"]) and all(v.refit for v in chosen):
        chosen = [v for v in chosen if v.name != BASELINE]
    return chosen, stored[~stored["variant"].isin([v.name for v in chosen])]


def run(cfg: AppConfig, only: list[str] | None = None, splits: int | None = None) -> pd.DataFrame:
    """Run the variants (or ``only`` some of them) and write the tables."""
    out = cfg.data.paths.results.parent / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(cfg.data.paths.interim / "exfor_gamma_n_points.parquet")
    features = pd.read_parquet(cfg.data.paths.interim / "nuclide_features.parquet")
    chosen = [v for v in VARIANTS if not only or v.name in {BASELINE, *only}]
    base, frames = None, []
    if only and (out / "runs.csv").exists():
        chosen, kept = still_to_run(chosen, pd.read_csv(out / "runs.csv"))
        frames.append(kept)
    for variant in chosen:
        v = replace(variant, splits=splits) if splits else variant
        start = time.perf_counter()
        frame, pinn = run_variant(v, cfg, raw, features, base)
        base = base if base is not None else pinn
        frames.append(frame)
        pd.concat(frames).to_csv(out / "runs.csv", index=False)
        log.success(
            "{}: validation RMSE {:.1f} mb (median of {} splits), {:.0f} s",
            v.name, frame["validation_rmse_mb"].median(), len(frame), time.perf_counter() - start,
        )  # fmt: skip
    effects = summarise(pd.concat(frames))
    effects.to_csv(out / "effects.csv", index=False)
    (out / "effects.json").write_text(json.dumps(effect_sentences(effects), indent=2) + "\n")
    return effects
