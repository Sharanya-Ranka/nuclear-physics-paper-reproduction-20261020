"""Effect of each correction: tables for ``training/ladder.py`` and its scores.

Reads the results of the corrected pipeline and writes ``results/ablation``. Only the
protocol's main split is used: all isotopes of one element held out.
"""

import itertools
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.corrected import CorrectedConfig, CorrectedPinnConfig
from vauterin_repro.config.data import DataPaths, SelectionProfile
from vauterin_repro.config.models import PinnConfig
from vauterin_repro.corrected_pipeline import (
    corrected_config,
    fit_ensemble,
    paper_selection,
    problems_of,
)
from vauterin_repro.datasets.uncertainties import fill_missing
from vauterin_repro.evaluation import protocol
from vauterin_repro.features.nuclear_features import FEATURE_COLUMNS
from vauterin_repro.models import corrected_gbdt as cg
from vauterin_repro.models.corrected_pinn import CorrectedProblem
from vauterin_repro.models.pinn import IsotopeProblem
from vauterin_repro.physics.baseline import baseline_inputs, sigma_phys
from vauterin_repro.pipeline import _manifest, _read, _write
from vauterin_repro.training import ladder, nested, pinn_batched
from vauterin_repro.training.corrected_fit import fit, pick_device

GRID = np.round(np.arange(0.0, 30.05, 0.1), 6)
BATCH = 150


def paper_network(
    problems: list[CorrectedProblem], config: PinnConfig, device: str
) -> pd.DataFrame:
    """The paper's network fitted to the points of ``problems``."""
    items = [
        IsotopeProblem.build(p.label, p.z, p.a, p.s_n, p.energy_mev, p.sigma_mb, config)
        for p in problems
    ]
    parts = []
    for first in range(0, len(items), BATCH):
        chunk = items[first : first + BATCH]
        fits = pinn_batched.fit_all_batched(chunk, config, pick_device(device))
        for p, f in zip(problems[first : first + BATCH], fits, strict=True):
            sigma = np.interp(GRID, f.curve["energy_mev"], f.curve["sigma_mb"])
            parts.append(_on_grid(p, sigma, 0.0))
    return pd.concat(parts, ignore_index=True)


def _on_grid(p: CorrectedProblem, sigma: np.ndarray, spread: np.ndarray | float) -> pd.DataFrame:
    return pd.DataFrame(
        {"z": p.z, "a": p.a, "label": p.label, "energy_mev": GRID, "sigma_mb": sigma,
         "spread": spread}
    )  # fmt: skip


def equal_weight_network(
    problems: list[CorrectedProblem], config: CorrectedPinnConfig
) -> pd.DataFrame:
    """Corrected network with a plain squared error."""
    pairs = [ladder.equal_weights(p, config) for p in problems]
    fits = fit([p for p, _ in pairs], [d for _, d in pairs], ladder.gaussian(config))
    return pd.concat(
        [_on_grid(p, f.predict(GRID), 0.0) for p, f in zip(problems, fits, strict=True)],
        ignore_index=True,
    )


def ensemble_curves(ensemble: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean and spread of the members on the whole grid; 0 below threshold."""
    logs = ensemble.assign(log=np.log(ensemble["sigma_mb"]))
    table = logs.groupby(["z", "a", "label", "energy_mev"])["log"].agg(["mean", "std"])
    parts = []
    for (z, a, label), group in table.groupby(level=["z", "a", "label"]):
        g = group.droplevel(["z", "a", "label"]).reindex(GRID)
        parts.append(
            pd.DataFrame({"z": z, "a": a, "label": label, "energy_mev": GRID,
                          "sigma_mb": np.exp(g["mean"]).fillna(0.0).to_numpy(),
                          "spread": g["std"].fillna(0.0).to_numpy()})
        )  # fmt: skip
    return pd.concat(parts, ignore_index=True)


def add_inputs(
    frame: pd.DataFrame, nuclides: pd.DataFrame, features: pd.DataFrame
) -> pd.DataFrame:
    """Both feature sets and the baseline for rows with z, a and energy_mev."""
    rows = nuclides.set_index(["z", "a"], drop=False)
    parts = []
    for key, group in frame.groupby(["z", "a"], sort=False):
        n = rows.loc[key]
        energy = group["energy_mev"].to_numpy(float)
        nine = pd.DataFrame(
            cg.feature_matrix(energy, n), columns=cg.FEATURES, index=group.index
        ).drop(columns="z")
        phys = sigma_phys(energy, int(n["z"]), int(n["a"]), n["beta2"], n["s_n"], n["s_2n"])
        parts.append(pd.concat([group, nine], axis=1).assign(phys_mb=phys))
    out = pd.concat(parts, ignore_index=True)
    out = out.merge(features, on=["z", "a"], how="left", validate="many_to_one")
    out["ERG"] = out["energy_mev"]
    return out


def score(predictions: pd.DataFrame, out: Path) -> None:
    """Scores of every variant, each step against the one before, each removal against full."""
    summaries, steps = [], []
    added = ["paper", *(v.name for v in ladder.ADDED), "corrected"]
    pairs = [("added", b, a) for a, b in itertools.pairwise(added)]
    pairs += [("removed", v.name, ladder.FULL.name) for v in ladder.REMOVED]
    for name, group in predictions.groupby("set"):
        scores = protocol.average_repeats(protocol.isotope_scores(group))
        for metric in ("relative_rmse", "ln_rms"):
            summaries.append(protocol.summary(scores, metric).assign(set=name, metric=metric))
            steps += [
                protocol.compare(scores, model, reference, metric).assign(
                    kind=kind, set=name, metric=metric
                )
                for kind, model, reference in pairs
            ]
    _write(pd.concat(summaries, ignore_index=True), out / "scores.csv")
    _write(pd.concat(steps, ignore_index=True), out / "steps.csv")


def run(cfg: AppConfig, config: CorrectedConfig | None = None, *, quick: bool = False) -> None:
    """The whole ladder; ``quick`` reads the quick results and only tests the program."""
    start = time.perf_counter()
    config = config or CorrectedConfig()
    cfg = corrected_config(cfg, quick=quick)
    paths = cfg.data.paths
    out = paths.results.with_name("ablation-quick" if quick else "ablation")
    if quick:
        config = replace(
            config,
            pinn=replace(config.pinn, epochs=60, members=2, device="cpu"),
            gbdt=replace(config.gbdt, candidates=config.gbdt.candidates[:1], max_trees=50,
                         inner_folds=3, workers=2),
        )  # fmt: skip
        cfg = replace(
            cfg,
            model=replace(
                cfg.model,
                pinn=replace(cfg.model.pinn, epochs=60),
                gbdt=replace(cfg.model.gbdt, n_estimators=20, device="cpu"),
            ),
        )
    split = protocol.PRIMARY_SPLIT
    features = _read(paths.interim / "nuclide_features.parquet")
    features = features[["z", "a", *(c for c in FEATURE_COLUMNS if c != "ERG")]]
    nuclides = baseline_inputs(_read(paths.interim / "nuclide_features.parquet"))
    ensemble = _read(paths.results / "pinn" / "ensemble.parquet")
    labels = sorted(ensemble["label"].unique())
    choices = _read(paths.results / "pinn" / "settings_per_split.csv")
    choices = choices[choices["split"] == split]
    points = _read(paths.processed / "exfor_points.parquet")
    own = points[points["label"].isin(labels)]
    minimum = cfg.data.scope.min_valid_points
    problems = problems_of(own, nuclides, minimum, config.pinn)

    # the paper's points, light nuclei included, wherever the baseline is defined
    theirs = _read(
        DataPaths.for_profile(SelectionProfile.PAPER).processed / "exfor_points.parquet"
    )
    theirs = fill_missing(theirs).merge(nuclides[["z", "a"]], on=["z", "a"])
    theirs = theirs[theirs["energy_mev"] > theirs["s_n"]]
    if quick:
        theirs = theirs[theirs["label"].isin(labels)]
    their_problems = problems_of(theirs, nuclides, minimum, config.pinn)

    evaluation = pd.concat(
        [
            nested.evaluation_points(own, nuclides, config.pinn, "corrected"),
            nested.evaluation_points(paper_selection(set(labels)), nuclides, config.pinn, "paper"),
        ],
        ignore_index=True,
    )
    evaluation = evaluation.merge(features, on=["z", "a"], how="left", validate="many_to_one")
    evaluation["ERG"] = evaluation["energy_mev"]
    old_network = paper_network(problems, cfg.model.pinn, config.pinn.device)
    settings = sorted(set(zip(choices["f_sd"], choices["f_length_mev"], strict=True)))

    def inputs_of(group: int) -> ladder.Inputs:
        sd, length = settings[group]
        chosen = ensemble[(ensemble["f_sd"] == sd) & (ensemble["f_length_mev"] == length)]
        candidate = replace(config.pinn, f_sd=sd, f_length_mev=length)
        curves = {
            "paper network": old_network,
            "equal weights": equal_weight_network(problems, candidate),
            "corrected": ensemble_curves(chosen),
            "corrected, paper's data": ensemble_curves(
                fit_ensemble(their_problems, config.pinn, sd, length)
            ),
        }
        # the measured range of an isotope depends on the selection only for the light ones
        limits = pd.concat([own, theirs[~theirs["label"].isin(labels)]])
        return ladder.Inputs(
            {k: add_inputs(v, nuclides, features) for k, v in curves.items()},
            limits.groupby("label")["energy_mev"].agg(["min", "max"]),
            evaluation, config.gbdt, cfg.model.gbdt,
        )  # fmt: skip

    held_out = protocol.element_folds(labels)
    folds = [
        (settings.index((row.f_sd, row.f_length_mev)), row.fold, held_out[row.fold])
        for row in choices.itertuples()
    ]
    predictions = ladder.run_ladder(inputs_of, folds, (*ladder.ADDED, *ladder.REMOVED), split)
    ends = _read(paths.results / "gbdt" / "predictions.parquet")
    ends = ends[
        ends["model"].isin(["paper", "corrected"])
        & (ends["split"] == split)
        & (ends["set"] != nested.GRID_SET)
    ]
    predictions = pd.concat([predictions, ends[list(predictions.columns)]], ignore_index=True)
    _write(predictions, out / "predictions.parquet")
    score(predictions, out)
    _manifest(
        replace(cfg, data=replace(cfg.data, paths=replace(paths, results=out))),
        "ablation",
        {"isotopes": len(labels), "variants": len(ladder.ADDED) + len(ladder.REMOVED) + 2},
    )
    log.success("Ladder finished in {:.0f} s", time.perf_counter() - start)
