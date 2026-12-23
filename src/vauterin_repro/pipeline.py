"""The pipeline stages, in the order they run.

    fetch  -> data/raw/                 pinned downloads, checked against sources.lock.json
    build  -> data/interim/, data/processed/<profile>/
                                        EXFOR points + selection, Table 2 features
    pinn   -> results/<profile>/pinn/   one PINN per isotope: curves, metrics, losses
    gbdt   -> results/<profile>/gbdt/   XGBoost on the PINN curves, SHAP, predictions
    verify -> results/<profile>/verification/
                                        side-by-side comparison with the paper

Each stage reads only files written by earlier stages, so any stage can be re-run alone.
"""

import json
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import torch
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.models import ResonancePrior
from vauterin_repro.datasets.exfor_selection import (
    select_points,
    selection_thresholds,
    training_points,
)
from vauterin_repro.datasets.schemas import kept_points_schema, pinn_curves_schema
from vauterin_repro.features.nuclear_features import build_nuclide_features
from vauterin_repro.figures import (
    data as data_figs,
    gbdt as gbdt_figs,
    libraries as library_figs,
    pinn as pinn_figs,
)
from vauterin_repro.physics.nuclide import Nuclide, parse_label
from vauterin_repro.sources import amdc, ripl
from vauterin_repro.sources.download import LockFile
from vauterin_repro.sources.exfor_json import fetch_exfor_json, reaction_census, read_exfor_gamma_n
from vauterin_repro.training import gbdt_train, pinn_fit, shares
from vauterin_repro.training.shares import Share
from vauterin_repro.utils.inspect import log_frame

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _write(frame: pd.DataFrame, path: Path) -> Path:
    """Write a table (parquet, or csv by extension) and log its size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    log.info("Wrote {} ({} rows)", path, len(frame))
    return path


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        msg = f"{path} does not exist; run the earlier pipeline stage first"
        raise FileNotFoundError(msg)
    frame = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    log.debug("Read {} ({} rows)", path, len(frame))
    return frame


def _git_revision() -> str:
    git = shutil.which("git")
    if git is None:
        return "unknown"
    result = subprocess.run(
        [git, "-c", f"safe.directory={Path.cwd()}", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown (not a git checkout)"


def _working_tree_clean() -> bool:
    """True if every tracked or new source file is committed."""
    git = shutil.which("git")
    if git is None:
        return False
    result = subprocess.run(
        [git, "-c", f"safe.directory={Path.cwd()}", "status", "--porcelain", "--", "src",
         "pyproject.toml", "uv.lock", "data/sources.lock.json"],
        check=False, capture_output=True, text=True,
    )  # fmt: skip
    return result.returncode == 0 and not result.stdout.strip()


def _manifest(cfg: AppConfig, stage: str, counts: dict) -> None:
    """Record what was run, with which configuration, code and inputs."""
    path = cfg.data.paths.results / f"manifest_{stage}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "stage": stage,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_git_revision": _git_revision(),
        "code_committed": _working_tree_clean(),
        "torch": torch.__version__,
        "config": json.loads(json.dumps(asdict(cfg), default=str)),
        "source_checksums": LockFile(cfg.data.paths.lock_file).entries,
        "counts": counts,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("Manifest: {}", path)


# --------------------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------------------


def fetch(cfg: AppConfig) -> None:
    """Download every external input at its pinned version (~300 MB, a few minutes)."""
    lock = LockFile(cfg.data.paths.lock_file)
    try:
        fetch_exfor_json(cfg.data)
        amdc.fetch_amdc(cfg.data, lock)
        ripl.fetch_ripl4(cfg.data, lock)
    finally:
        lock.save()  # keep checksums recorded so far even if a later download fails
    log.success(
        "All sources fetched into {} ({} checksummed files)", cfg.data.paths.raw, len(lock.entries)
    )


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------


def build(cfg: AppConfig) -> None:
    """EXFOR points + selection, and the Table 2 feature table."""
    paths = cfg.data.paths
    start = time.perf_counter()

    # ---- nuclear properties -> Table 2 features ---------------------------------------
    log.info("Step 1/3: nuclear properties (AME2020, NUBASE2020, FRDM2012, BSkG3)")
    features = build_nuclide_features(
        amdc.read_ame2020(cfg.data),
        amdc.read_nubase2020(cfg.data),
        ripl.read_frdm2012(cfg.data),
        ripl.read_bskg3(cfg.data),
        ripl.read_bskg3_rms_radii(cfg.data),
    )
    _write(features, paths.interim / "nuclide_features.parquet")

    # ---- EXFOR ----------------------------------------------------------------------
    log.info("Step 2/3: EXFOR (gamma,n) points")
    raw = read_exfor_gamma_n(cfg.data)
    log_frame(
        raw,
        "Raw EXFOR (gamma,n) points",
        columns=[
            "dataset_id",
            "quantity",
            "z",
            "a",
            "sf5",
            "sf8",
            "sf9",
            "energy_heading",
            "energy_mev",
            "sigma_mb",
        ],
    )
    _write(raw, paths.interim / "exfor_gamma_n_points.parquet")
    _write(reaction_census(cfg.data), paths.interim / "exfor_reaction_census.parquet")

    # ---- selection --------------------------------------------------------------------
    log.info("Step 3/3: selection (profile '{}')", cfg.data.selection.profile)
    result = select_points(raw, selection_thresholds(features), cfg.data)
    kept = kept_points_schema(cfg.data).validate(result.points)
    _write(result.all_points, paths.processed / "exfor_points_with_reasons.parquet")
    _write(kept, paths.processed / "exfor_points.parquet")
    _write(result.isotopes, paths.processed / "isotopes.csv")
    reasons = (
        result.all_points.assign(reason=result.all_points["drop_reason"].replace("", "KEPT"))
        .groupby(["reason", "quantity"])
        .size()
        .rename("n_points")
        .reset_index()
    )
    _write(reasons, paths.reports / "drop_reasons.csv")
    datasets = (
        kept.groupby("dataset_id")
        .agg(
            label=("label", "first"), quantity=("quantity", "first"), reaction=("reaction_code", "first"),
            sf8=("sf8", "first"), sf9=("sf9", "first"), first_author=("first_author", "first"),
            year=("year", "first"), n_points=("row", "size"), e_min=("energy_mev", "min"),
            e_max=("energy_mev", "max"), n_nonpositive=("nonpositive", "sum"),
        )
        .reset_index()
    )  # fmt: skip
    _write(datasets, paths.reports / "datasets.csv")

    # ---- figures showing the structure of the data -------------------------------------
    figs = paths.figures / "data"
    data_figs.plot_selection_overview(result.all_points, figs / "selection_overview.png")
    data_figs.plot_nuclear_chart(result.isotopes, figs / "nuclear_chart_data.png")
    qualified = result.isotopes[result.isotopes["qualifies"]]
    data_figs.plot_feature_coverage(features, qualified, figs / "feature_coverage.png")
    sc = cfg.model.showcase
    # isotopes that the paper shows *with* experimental data: missing data here is a problem
    expected = {*sc.pinn_well_measured, *sc.pinn_sparse, sc.pinn_loss_example,
                *sc.gbdt_with_data, *sc.gbdt_uranium, "Y-89"}  # fmt: skip
    for label in dict.fromkeys(
        (*sc.pinn_well_measured, *sc.pinn_sparse, sc.pinn_loss_example, *sc.all_gbdt())
    ):
        if (kept["label"] == label).any():
            data_figs.plot_isotope_data(kept, label, figs / f"data_{label}.png")
        elif label in expected:
            log.warning("{} has no kept EXFOR data, but the paper shows data for it", label)
        else:
            log.info("{} has no EXFOR data (as in the paper: a pure prediction)", label)
    _manifest(
        cfg,
        "build",
        {
            "raw_points": len(raw),
            "kept_points": len(kept),
            "kept_isotopes": len(result.isotopes),
            "qualified_isotopes": int(result.isotopes["qualifies"].sum()),
        },
    )
    log.success("Build finished in {:.0f} s", time.perf_counter() - start)


# --------------------------------------------------------------------------------------
# PINN
# --------------------------------------------------------------------------------------


def pinn(
    cfg: AppConfig,
    only: list[str] | None = None,
    file_log_level: str = "DEBUG",
    *,
    share: Share | None = None,
    join: bool = False,
) -> None:
    """Fit one PINN per qualifying isotope (or only the ``only`` isotopes).

    With ``share`` only that part is fitted and stored; ``join`` reads the stored parts.
    """
    paths = cfg.data.paths
    pc = cfg.model.pinn
    points = _read(paths.processed / "exfor_points.parquet")
    isotopes = _read(paths.processed / "isotopes.csv")
    out = paths.results / ("pinn" if not only else "pinn-subset")
    if only:
        wanted = {parse_label(x).label for x in only}
        isotopes = isotopes[isotopes["label"].isin(wanted)]
        log.warning("Fitting only {} (outputs in {}; GBDT inputs untouched)", sorted(wanted), out)
    if pc.epochs != 4000:
        log.warning("epochs = {} (the paper uses 4000)", pc.epochs)

    train = training_points(points, cfg.data)
    problems = pinn_fit.build_problems(train, isotopes, pc)
    parts = paths.results / "parts" / "pinn"
    if share is not None:
        part = pinn_fit.fit_all(share.of(problems), pc, cfg.log, file_log_level)
        shares.save(parts, share, pc, part)
        return
    if join:
        fits = sorted((f for p in shares.load(parts, pc) for f in p), key=lambda f: (f.z, f.a))
        if [f.label for f in fits] != [p.label for p in problems]:
            msg = "the joined parts do not contain every isotope exactly once"
            raise RuntimeError(msg)
    else:
        fits = pinn_fit.fit_all(problems, pc, cfg.log, file_log_level)
    curves, metrics, histories = pinn_fit.fits_to_tables(fits)
    curves = pinn_curves_schema().validate(curves)
    _write(curves, out / "pinn_curves.parquet")
    _write(metrics, out / "pinn_metrics.csv")
    _write(histories, out / "pinn_loss_histories.parquet")
    torch.save(
        {f.label: {"state_dict": f.state_dict, "e0_mev": f.e0_mev} for f in fits},
        out / "pinn_models.pt",
    )
    log.info("Saved {} network weights to {}", len(fits), out / "pinn_models.pt")

    # ---- figures ----------------------------------------------------------------------
    figs = out / "figures"
    log.info("Drawing {} PINN fit figures", len(fits))
    for fit in fits:
        pinn_figs.plot_fit(points, fit.curve, fit.label, figs / "fits" / f"{fit.label}.png")
    pinn_figs.plot_metric_histograms(metrics, figs / "fig07_metrics_histograms.png")
    sc = cfg.model.showcase
    by_label = {f.label: f for f in fits}
    for i, label in enumerate((*sc.pinn_well_measured, *sc.pinn_sparse)):
        fig_no = "03" if i < len(sc.pinn_well_measured) else "04"
        if label in by_label:
            pinn_figs.plot_fit(
                points, by_label[label].curve, label, figs / f"fig{fig_no}_{label}.png"
            )
    loss_example = by_label.get(sc.pinn_loss_example)
    if loss_example is not None:
        weights = {
            "lorentz": pc.lambda_lorentz,
            "mono": pc.lambda_mono,
            "threshold": pc.lambda_threshold,
        }
        pinn_figs.plot_loss_history(
            loss_example.history,
            loss_example.label,
            figs / f"fig05_losses_{loss_example.label}.png",
            weights,
        )
        # Fig. 6 needs a second, unconstrained fit of the same isotope
        problem = next(p for p in problems if p.label == loss_example.label)
        log.info("Fitting {} once more without physics constraints (Fig. 6)", problem.label)
        free = pinn_fit.fit_isotope(problem, pc, constrained=False)
        _write(free.curve.assign(label=free.label), out / "pinn_unconstrained_curve.parquet")
        _write(free.history.assign(label=free.label), out / "pinn_unconstrained_history.parquet")
        pinn_figs.plot_constrained_vs_free(
            points, loss_example.curve, free.curve, problem.label, problem.s_n,
            figs / f"fig06_constraints_{problem.label}.png",
        )  # fmt: skip
    _manifest(
        cfg,
        "pinn" if not only else "pinn-subset",
        {
            "isotopes_fitted": len(fits),
            "median_r2": float(metrics["r2"].median()),
            "median_rmse_mb": float(metrics["rmse_mb"].median()),
            "share_r2_above_0.95": float((metrics["r2"] > 0.95).mean()),
            "share_rmse_below_50mb": float((metrics["rmse_mb"] < 50).mean()),
        },
    )
    log.success("PINN stage done: {} isotopes", len(fits))


# --------------------------------------------------------------------------------------
# GBDT
# --------------------------------------------------------------------------------------


def gbdt(cfg: AppConfig, *, share: Share | None = None, join: bool = False) -> None:
    """Train XGBoost on the PINN curves; evaluate, explain, predict the showcase isotopes.

    With ``share`` only that part of the retrainings is computed; ``join`` reads the parts.
    """
    paths = cfg.data.paths
    curves = _read(paths.results / "pinn" / "pinn_curves.parquet")
    features = _read(paths.interim / "nuclide_features.parquet")
    mc, folder = cfg.model, paths.results / "parts" / "gbdt"
    if share is not None:
        part = gbdt_train.run_share(curves, features, mc.gbdt, mc.showcase, mc.pinn, share)
        shares.save(folder, share, mc.gbdt, part)
        return
    parts = shares.load(folder, mc.gbdt) if join else None
    points = training_points(_read(paths.processed / "exfor_points.parquet"), cfg.data)
    result = gbdt_train.run_gbdt(curves, features, points, mc.gbdt, mc.showcase, mc.pinn, parts)
    out = paths.results / "gbdt"
    _write(result.metrics, out / "gbdt_metrics.csv")
    _write(result.learning_curves, out / "gbdt_learning_curves.csv")
    _write(result.validation_rows, out / "gbdt_validation_predictions.parquet")
    _write(result.showcase, out / "gbdt_showcase_predictions.csv")
    _write(result.split_table, out / "gbdt_isotope_split.csv")
    ranking = result.shap.abs().mean().sort_values(ascending=False).rename("mean_abs_shap_mb")
    _write(ranking.rename_axis("feature").reset_index(), out / "gbdt_shap_ranking.csv")
    result.model.save_model(out / "gbdt_model.json")
    log.info("Saved the XGBoost model to {}", out / "gbdt_model.json")

    figs = out / "figures"
    gbdt_figs.plot_split_chart(result.split_table, figs / "fig08_isotope_split.png")
    gbdt_figs.plot_learning_curve(
        result.learning_curves,
        getattr(result.model, "best_iteration", None),
        figs / "fig09_learning_curve.png",
    )
    gbdt_figs.plot_validation_scatter(
        result.validation_rows, figs / "fig10_validation_scatter.png"
    )
    gbdt_figs.plot_shap_summary(result.shap, result.shap_features, figs / "fig11_shap_summary.png")
    sc = cfg.model.showcase
    library_file = paths.interim / "library_curves.parquet"
    overlay = library_curves(library_file) if library_file.is_file() else None
    for name, labels, ncols in (
        ("fig12_with_data", sc.gbdt_with_data, 2),
        ("fig13_yttrium", sc.gbdt_yttrium, 3),
        ("fig14_uranium", sc.gbdt_uranium, 2),
        ("fig15_actinides", sc.gbdt_actinides, 2),
        ("fig16_exotic", sc.gbdt_exotic, 2),
    ):
        gbdt_figs.plot_showcase(
            result.showcase, points, curves, labels, figs / f"{name}.png", ncols,
            libraries=overlay,
        )  # fmt: skip
    val = result.metrics[
        (result.metrics["subset"] == "validation")
        & (result.metrics["reference"].str.startswith("PINN"))
    ]
    _manifest(
        cfg,
        "gbdt",
        {
            "best_iteration": getattr(result.model, "best_iteration", None),
            "validation_rmse_mb": float(val["rmse_mb"].iloc[0]) if len(val) else None,
            "validation_r2": float(val["r2"].iloc[0]) if len(val) else None,
        },
    )
    log.success("GBDT stage done")


# --------------------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------------------


def verify(cfg: AppConfig) -> None:
    """Compare the reproduction with the paper (figures side by side + quoted numbers)."""
    from vauterin_repro.verification.report import build_report

    build_report(cfg)


def library_curves(path: Path) -> pd.DataFrame:
    """Ground-state library curves with isotope labels."""
    curves = _read(path)
    curves = curves[(curves["isomer"] == 0) & curves["gamma_n_mb"].notna()]
    names = {
        (z, a): Nuclide(int(z), int(a)).label
        for z, a in curves[["z", "a"]].drop_duplicates().itertuples(index=False)
    }
    keys = zip(curves["z"], curves["a"], strict=True)
    return curves.assign(label=[names[k] for k in keys])


def quick_config(cfg: AppConfig) -> AppConfig:
    """Very short training on all isotopes, with its own folders: only tests the program."""
    p = cfg.data.paths
    paths = replace(
        p,
        interim=p.interim.with_name("interim-quick"),
        processed=p.processed.with_name(f"{p.processed.name}-quick"),
        results=p.results.with_name(f"{p.results.name}-quick"),
    )
    pinn = replace(cfg.model.pinn, epochs=20, device="cpu")
    trees = replace(cfg.model.gbdt, n_estimators=20, ci_runs=2, device="cpu")
    return replace(
        cfg,
        data=replace(cfg.data, paths=paths),
        model=replace(cfg.model, pinn=pinn, gbdt=trees),
    )


def reproduce(cfg: AppConfig, file_log_level: str = "DEBUG", *, quick: bool = False) -> None:
    """Everything needed to reproduce the paper, in order; ``quick`` leaves out the libraries."""
    if quick:
        cfg = quick_config(cfg)
    if not _working_tree_clean():
        log.warning("The code has uncommitted changes: the manifests will say so")
    fetch(cfg)
    build(cfg)
    if not quick:
        libraries(cfg)
    pinn(cfg, file_log_level=file_log_level)
    gbdt(cfg)
    verify(cfg)
    assumptions(cfg)


def libraries(cfg: AppConfig) -> None:
    """Fetch the evaluated libraries where possible and reduce them to curves on a grid."""
    from vauterin_repro.sources import libraries as lib

    paths = cfg.data.paths
    isotopes = _read(paths.processed / "isotopes.csv")
    labels = {*isotopes.loc[isotopes["qualifies"], "label"], *cfg.model.showcase.all_gbdt()}
    lock = LockFile(paths.library_lock_file)
    try:
        lib.fetch_tendl(sorted(labels), paths.raw, lock, cfg.data.http_timeout_s)
        curves, coverage = lib.build_tables(paths.raw, lock)
    finally:
        lock.save()
    _write(curves, paths.interim / "library_curves.parquet")
    _write(coverage, paths.interim / "library_coverage.csv")
    library_figs.library_report(curves, coverage, paths.results / "libraries")


def assumptions(cfg: AppConfig) -> str:
    """Write the assumptions register as Markdown and LaTeX; returns the Markdown."""
    from vauterin_repro.registry.assumptions import load_assumptions, to_latex, to_markdown

    register = load_assumptions()
    out = cfg.data.paths.results
    out.mkdir(parents=True, exist_ok=True)
    effects_file = out.parent / "sensitivity" / "effects.json"
    effects = json.loads(effects_file.read_text()) if effects_file.is_file() else {}
    text = to_markdown(register.items, effects)
    (out / "assumptions.md").write_text(text, encoding="utf-8")
    (out / "assumptions.tex").write_text(to_latex(register.items, effects), encoding="utf-8")
    log.info("Assumptions written to {}", out / "assumptions.md")
    return text


def with_overrides(cfg: AppConfig, **pinn_overrides: object) -> AppConfig:
    """Copy of ``cfg`` with some PINN settings replaced (CLI flags)."""
    clean = {k: v for k, v in pinn_overrides.items() if v is not None}
    if not clean:
        return cfg
    return replace(cfg, model=replace(cfg.model, pinn=replace(cfg.model.pinn, **clean)))


def with_prior_results(cfg: AppConfig) -> AppConfig:
    """Send the results of a non-paper resonance prior to ``results/<profile>-<prior>/``.

    NOT PART OF THE PAPER: the SMLO prior is an extra option. Its PINN, GBDT and
    verification outputs get their own folder so they never overwrite the paper
    reproduction; data/ (fetch, build) is shared. The default (Lorentzian) is unchanged.
    """
    prior = cfg.model.pinn.resonance_prior
    if prior is ResonancePrior.LORENTZIAN:
        return cfg
    results = cfg.data.paths.results
    paths = replace(cfg.data.paths, results=results.with_name(f"{results.name}-{prior.value}"))
    log.info(
        "Resonance prior '{}' (not in the paper): results go to {}", prior.value, paths.results
    )
    return replace(cfg, data=replace(cfg.data, paths=paths))
