"""The corrected version of the paper's analysis: data, PINN stage and its scores.

It reads the same downloaded sources as the reproduction and writes to its own folders,
``data/processed/corrected`` and ``results/corrected``.
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.corrected import CorrectedConfig, CorrectedPinnConfig
from vauterin_repro.config.data import DataPaths, ExforSelection, Scope, SelectionProfile
from vauterin_repro.datasets.exfor_selection import select_points, selection_thresholds
from vauterin_repro.datasets.uncertainties import fill_missing
from vauterin_repro.evaluation import protocol
from vauterin_repro.evaluation.applicability import dissimilarity
from vauterin_repro.models import corrected_gbdt as cg
from vauterin_repro.models.corrected_pinn import CorrectedProblem
from vauterin_repro.physics.baseline import baseline_inputs
from vauterin_repro.physics.nuclide import Nuclide
from vauterin_repro.pipeline import _manifest, _read, _write
from vauterin_repro.sources.exfor_json import read_exfor_gamma_n
from vauterin_repro.training import left_out, nested
from vauterin_repro.training.corrected_fit import build_problem, fit, random_draw

SHOWCASE_SPLIT = "showcase"
# the quick mode needs enough isotopes for the inner folds of the second stage
QUICK_ISOTOPES = ("Ni-60", "V-51", "Y-89", "Zr-90", "Mo-94", "Sn-116", "Sn-118", "Nd-144",
                  "Sm-148", "Au-197", "Pb-208", "U-238")  # fmt: skip


def corrected_config(cfg: AppConfig, *, quick: bool = False) -> AppConfig:
    """``cfg`` with the corrected selection, scope and folders."""
    profile = SelectionProfile.CORRECTED
    paths = DataPaths.for_profile(profile)
    if quick:
        paths = replace(
            paths,
            processed=paths.processed.with_name("corrected-quick"),
            results=paths.results.with_name("corrected-quick"),
        )
    data = replace(
        cfg.data,
        selection=ExforSelection.for_profile(profile),
        scope=Scope.for_profile(profile),
        paths=paths,
    )
    return replace(cfg, data=data)


def build(cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Points with complete uncertainties, and the baseline inputs of every nuclide."""
    paths = cfg.data.paths
    features = _read(paths.interim / "nuclide_features.parquet")
    nuclides = baseline_inputs(features)
    result = select_points(read_exfor_gamma_n(cfg.data), selection_thresholds(features), cfg.data)
    points = fill_missing(result.points)
    known = points.merge(nuclides[["z", "a"]], on=["z", "a"])["label"].unique()
    unknown = sorted(set(points["label"]) - set(known))
    if unknown:
        log.warning("No baseline (missing S_2n or deformation), left out: {}", unknown)
    points = points[points["label"].isin(known)].reset_index(drop=True)
    isotopes = result.isotopes[result.isotopes["label"].isin(known)]
    _write(result.all_points, paths.processed / "exfor_points_with_reasons.parquet")
    _write(points, paths.processed / "exfor_points.parquet")
    _write(isotopes, paths.processed / "isotopes.csv")
    return points, nuclides


def problems_of(
    points: pd.DataFrame, nuclides: pd.DataFrame, min_points: int, config: CorrectedPinnConfig
) -> list[CorrectedProblem]:
    """One problem per isotope with at least ``min_points`` points, sorted by Z and A."""
    rows = nuclides.set_index(["z", "a"], drop=False)
    return [
        build_problem(group, rows.loc[key], config)
        for key, group in points.groupby(["z", "a"])
        if len(group) >= min_points
    ]


def choose_settings(scores: pd.DataFrame, isotopes: set[str] | None = None) -> tuple[float, float]:
    """(f_sd, f_length_mev) with the lowest mean log score over ``isotopes`` (default all)."""
    use = scores if isotopes is None else scores[scores["label"].isin(isotopes)]
    mean = use.groupby(["f_sd", "f_length_mev"])["nll"].mean()
    return mean.idxmin()


def pinn_stage(
    cfg: AppConfig, config: CorrectedConfig, points: pd.DataFrame, nuclides: pd.DataFrame
) -> None:
    """Left-out scores for every setting and for the paper's PINN, then the final ensemble."""
    out = cfg.data.paths.results / "pinn"
    problems = problems_of(points, nuclides, cfg.data.scope.min_valid_points, config.pinn)
    keys = zip(nuclides["z"], nuclides["a"], strict=True)
    s_2n_of = dict(zip(keys, nuclides["s_2n"], strict=True))
    s_2n = {p.label: s_2n_of[(p.z, p.a)] for p in problems}
    folds = [f for p in problems for f in left_out.left_out_folds(p, config.pinn.block_mev)]
    log.info("{} isotopes, {} fits with data left out", len(problems), len(folds))

    tables, setting_scores = {}, []
    for sd, length in config.settings:
        candidate = replace(config.pinn, f_sd=sd, f_length_mev=length)
        curves = left_out.corrected_curves(folds, candidate)
        table = left_out.score_points(folds, curves, s_2n, config.pinn, "corrected")
        tables[(sd, length)] = table
        score = left_out.per_isotope(table).assign(f_sd=sd, f_length_mev=length)
        setting_scores.append(score)
        log.info(
            "f_sd {} f_length {} MeV: mean log score {:.3f}, median relative RMSE {:.3f}",
            sd, length, score["nll"].mean(), score["relative_rmse"].median(),
        )  # fmt: skip
    scores = pd.concat(setting_scores, ignore_index=True)
    _write(scores, out / "settings_scores.csv")
    chosen = choose_settings(scores)
    log.info("Chosen for all isotopes: f_sd {}, f_length {} MeV", *chosen)

    baseline = [lambda e, p=f.problem: np.interp(e, p.grid_mev, p.grid_phys_mb) for f in folds]
    paper = left_out.paper_curves(folds, cfg.model.pinn, config.pinn.device)
    compared = pd.concat(
        [
            tables[chosen],
            left_out.score_points(folds, paper, s_2n, config.pinn, "paper"),
            left_out.score_points(folds, baseline, s_2n, config.pinn, "physics baseline"),
        ],
        ignore_index=True,
    )
    _write(compared, out / "left_out_points.parquet")
    _write(left_out.per_isotope(compared), out / "left_out_scores.csv")
    _write(left_out.per_isotope(compared, ["region"]), out / "left_out_scores_by_region.csv")

    # The settings used for a held-out isotope may not depend on its own data. Every outer
    # split therefore gets the choice made on its training isotopes; ensembles are trained
    # for each choice that occurs.
    everyone = {p.label for p in problems}
    rows = [
        (name, i, *choose_settings(scores, everyone - set(held)))
        for name, folds_ in all_splits(sorted(everyone), cfg).items()
        for i, held in enumerate(folds_)
    ]
    choices = pd.DataFrame(rows, columns=["split", "fold", "f_sd", "f_length_mev"])
    _write(choices, out / "settings_per_split.csv")
    wanted = {chosen, *zip(choices["f_sd"], choices["f_length_mev"], strict=True)}
    log.info("Settings needed: {}", sorted(wanted))
    ensembles = [fit_ensemble(problems, config.pinn, *setting) for setting in sorted(wanted)]
    _write(pd.concat(ensembles, ignore_index=True), out / "ensemble.parquet")
    _manifest(
        cfg,
        "pinn",
        {"isotopes": len(problems), "left_out_fits": len(folds), "f_sd": chosen[0],
         "f_length_mev": chosen[1], "members": config.pinn.members},
    )  # fmt: skip


def all_splits(labels: list[str], cfg: AppConfig) -> dict[str, list[list[str]]]:
    """The splits of the protocol, and one per isotope shown in the paper's figures."""
    shown = [[label] for label in cfg.model.showcase.all_gbdt()]
    return {**protocol.outer_splits(labels), SHOWCASE_SPLIT: shown}


def fit_ensemble(
    problems: list[CorrectedProblem], config: CorrectedPinnConfig, sd: float, length: float
) -> pd.DataFrame:
    """Curves of all members for all isotopes with one choice of settings."""
    final = replace(config, f_sd=sd, f_length_mev=length)
    rng = np.random.default_rng(final.seed)
    jobs = [(p, m) for p in problems for m in range(final.members)]
    fits = fit([p for p, _ in jobs], [random_draw(p, final, rng) for p, _ in jobs], final)
    return pd.concat(
        [
            pd.DataFrame(
                {"z": p.z, "a": p.a, "label": p.label, "member": m, "energy_mev": f.grid_mev,
                 "sigma_mb": f.sigma_mb, "phys_mb": p.grid_phys_mb, "f_sd": sd,
                 "f_length_mev": length}
            )
            for (p, m), f in zip(jobs, fits, strict=True)
        ],
        ignore_index=True,
    )  # fmt: skip


def paper_results(paths: DataPaths) -> Path:
    """Results of the paper's method; a quick run uses those of the quick reproduction."""
    return paths.results.with_name(paths.results.name.replace("corrected", "paper"))


def paper_selection(labels: set[str]) -> pd.DataFrame:
    """The paper's choice of points for the same isotopes, with complete uncertainties."""
    path = DataPaths.for_profile(SelectionProfile.PAPER).processed / "exfor_points.parquet"
    out = _read(path)
    if "source_class" not in out:
        msg = f"{path} was built by an older version; run `vrepro build` again"
        raise RuntimeError(msg)
    return fill_missing(out[out["label"].isin(labels)])


def gbdt_stage(
    cfg: AppConfig, config: CorrectedConfig, points: pd.DataFrame, nuclides: pd.DataFrame
) -> None:
    """Nested evaluation of the second stage and its rivals; curves of the shown isotopes."""
    paths = cfg.data.paths
    out = paths.results / "gbdt"
    ensemble = _read(paths.results / "pinn" / "ensemble.parquet")
    choices = _read(paths.results / "pinn" / "settings_per_split.csv")
    labels = sorted(ensemble["label"].unique())
    named = nuclides.assign(
        label=[
            Nuclide(int(z), int(a)).label
            for z, a in zip(nuclides["z"], nuclides["a"], strict=True)
        ]
    )
    own = points[points["label"].isin(labels)]
    evaluation = pd.concat(
        [
            nested.evaluation_points(own, nuclides, config.pinn, "corrected"),
            nested.evaluation_points(paper_selection(set(labels)), nuclides, config.pinn, "paper"),
            nested.grid_points(named, cfg.model.showcase.all_gbdt()),
        ],
        ignore_index=True,
    )
    main = evaluation[evaluation["set"] == "corrected"]
    splits = all_splits(labels, cfg)
    results = []
    for (sd, length), part in choices.groupby(["f_sd", "f_length_mev"]):
        chosen = ensemble[(ensemble["f_sd"] == sd) & (ensemble["f_length_mev"] == length)]
        curves = chosen.groupby(["label", "z", "a", "energy_mev"])["sigma_mb"].mean().reset_index()
        curves["n"] = curves["a"] - curves["z"]
        tables = nested.Tables(
            cg.build_targets(chosen, own, nuclides, config.gbdt),
            nested.direct_targets(main), evaluation, curves, config.gbdt,
        )  # fmt: skip
        subset = {
            name: [splits[name][i] for i in sorted(group["fold"])]
            for name, group in part.groupby("split")
        }
        results.append(nested.run_all(tables, subset))
    predictions, settings, importance = (
        pd.concat([r[k] for r in results], ignore_index=True) for k in range(3)
    )
    paper = nested.paper_predictions(
        tables, splits,
        _read(paper_results(paths) / "pinn/pinn_curves.parquet"),
        _read(paths.interim / "nuclide_features.parquet"), cfg.model.gbdt,
    )  # fmt: skip
    predictions = pd.concat([predictions, paper], ignore_index=True)
    _write(predictions, out / "predictions.parquet")
    _write(settings, out / "settings.csv")
    _write(importance, out / "permutation_importance.csv")
    write_scores(predictions, out)
    training = named[named["label"].isin(labels)].assign(n=lambda d: d["a"] - d["z"])
    shown = named[named["label"].isin(cfg.model.showcase.all_gbdt())].assign(
        n=lambda d: d["a"] - d["z"]
    )
    index, limit = dissimilarity(training, shown.set_index("label"))
    # a shown isotope that was measured is judged without itself
    for label in set(shown["label"]) & set(labels):
        one = shown[shown["label"] == label].set_index("label")
        index[label] = dissimilarity(training[training["label"] != label], one)[0][label]
    table = index.rename("dissimilarity").reset_index().assign(limit=limit)
    _write(table.assign(flagged=table["dissimilarity"] > limit), out / "applicability.csv")
    _manifest(cfg, "gbdt", {"isotopes": len(labels), "outer_folds": len(choices)})


def write_scores(predictions: pd.DataFrame, out: Path) -> None:
    """All tables of the evaluation protocol."""
    use = predictions[
        (predictions["set"] != nested.GRID_SET) & (predictions["split"] != SHOWCASE_SPLIT)
    ].copy()
    use["mass_region"] = use["a"].map(protocol.mass_region)
    summaries, comparisons, isotopes = [], [], []
    for name, group in use.groupby("set"):
        scores = protocol.average_repeats(protocol.isotope_scores(group))
        isotopes.append(scores.assign(set=name))
        for metric in ("relative_rmse", "ln_rms", "chi2_per_point"):
            summaries.append(protocol.summary(scores, metric).assign(set=name, metric=metric))
            comparisons += [
                protocol.compare(scores, "corrected", rival, metric).assign(
                    set=name, metric=metric
                )
                for rival in ("paper", "direct trees", "nearest isotope", "physics baseline")
            ]
    _write(pd.concat(isotopes, ignore_index=True), out / "scores_per_isotope.csv")
    _write(pd.concat(summaries, ignore_index=True), out / "scores.csv")
    _write(pd.concat(comparisons, ignore_index=True), out / "comparisons.csv")
    for column in ("mass_region", "energy_region"):
        parts = []
        for (name, value), group in use.groupby(["set", column]):
            scores = protocol.average_repeats(protocol.isotope_scores(group))
            parts.append(protocol.summary(scores).assign(set=name, **{column: value}))
        _write(pd.concat(parts, ignore_index=True), out / f"scores_by_{column}.csv")
    own = use[(use["model"] == "corrected") & (use["set"] == "corrected")]
    rows = []
    for split, group in own.groupby("split"):
        for level in (68, 95):
            z = (group["sigma_mb"] - group["prediction_mb"]).abs() / group["sd_mb"]
            covered = z <= group[f"scale_{level}"]
            by_isotope = covered.groupby(group["label"]).mean()
            rows.append((split, level, covered.mean(), by_isotope.mean(), (by_isotope >= level / 100).mean()))  # fmt: skip
    columns = ["split", "level", "points_covered", "isotope_mean", "isotopes_reaching_level"]
    _write(pd.DataFrame(rows, columns=columns), out / "coverage.csv")


def run(
    cfg: AppConfig,
    config: CorrectedConfig | None = None,
    *,
    stage: str = "all",
    quick: bool = False,
) -> None:
    """The corrected pipeline or one ``stage``; ``quick`` only tests that the program works."""
    start = time.perf_counter()
    config = config or CorrectedConfig()
    cfg = corrected_config(cfg, quick=quick)
    points, nuclides = build(cfg)
    if quick:
        points = points[points["label"].isin(QUICK_ISOTOPES)]
        config = replace(
            config,
            pinn=replace(config.pinn, epochs=60, members=3, device="cpu"),
            gbdt=replace(
                config.gbdt,
                candidates=config.gbdt.candidates[:1],
                max_trees=50,
                members=2,
                inner_folds=3,
            ),
            settings=config.settings[3:5],
        )
        cfg = replace(
            cfg,
            model=replace(
                cfg.model,
                pinn=replace(cfg.model.pinn, epochs=60),
                gbdt=replace(cfg.model.gbdt, n_estimators=20, device="cpu"),
            ),
        )
    if stage in {"all", "pinn"}:
        pinn_stage(cfg, config, points, nuclides)
    if stage in {"all", "gbdt"}:
        gbdt_stage(cfg, config, points, nuclides)
    log.success("Corrected pipeline finished in {:.0f} s", time.perf_counter() - start)
