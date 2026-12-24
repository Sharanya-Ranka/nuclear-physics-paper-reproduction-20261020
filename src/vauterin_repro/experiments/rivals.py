"""All models of the analysis protocol on the same points, with whole elements held out.

Claims C1, C2 and C4 are decided here by the rules of ``registry/protocol.toml``::

    uv run vrepro rivals

* The formula never knows the held-out element (coefficients fitted without it).
* No model trains on any isotope of the held-out element. The published method knows some
  isotopes that our selection lacks; they are removed too when their element is held out.
* Trees are repeated with 5 seeds. Scores are averaged per isotope before models are compared.
* Evaluated libraries are listed for scale only: their authors could use these measurements.
* The network curves of the training isotopes were fitted with a formula whose coefficients
  include the held-out element. This can only favour the network in C2.

Every finished job is saved, so an interrupted run continues where it stopped.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.corrected import MAX_WORKERS, CorrectedConfig
from vauterin_repro.config.models import GbdtConfig
from vauterin_repro.evaluation import protocol
from vauterin_repro.evaluation.decisions import combine, decide, element_interval
from vauterin_repro.experiments.independence import KEPT, METRICS, Inputs, coefficients_for
from vauterin_repro.models import corrected_gbdt as cg
from vauterin_repro.models.gbdt import training_table
from vauterin_repro.physics.baseline import sigma_phys
from vauterin_repro.physics.gdr import SystematicsCoefficients
from vauterin_repro.registry.protocol import AnalysisProtocol, load_protocol
from vauterin_repro.sources.ripl import read_resonances
from vauterin_repro.training import nested, rivals

OUT = Path("results/rivals")
FORMULA, PAPER, TUNED = "physics baseline", "paper", "paper, tuned"
NINE = "paper, nine features"
MEASURED, NETWORK = "trees on measured points", "trees on network curves"
OWN_GRID = "trees on network curves, own grid"
LORENTZIAN, SMOOTH = "fitted Lorentzian", "smooth regression"
SEEDED = (MEASURED, NETWORK, OWN_GRID, PAPER, TUNED, NINE)
# comparisons reported besides those the claims ask for
EXTRA = (
    (OWN_GRID, MEASURED), (TUNED, PAPER), (NINE, PAPER), (TUNED, FORMULA), (NINE, FORMULA),
    (MEASURED, NINE), (MEASURED, LORENTZIAN), (MEASURED, SMOOTH), (SMOOTH, FORMULA),
)  # fmt: skip


@dataclass(frozen=True)
class Everything:
    """Everything a worker needs."""

    base: Inputs
    features: pd.DataFrame  # the paper's 33 nuclide features
    paper_curves: pd.DataFrame  # z, a, label, energy_mev, sigma_mb
    ensemble: pd.DataFrame  # corrected networks, all settings
    choices: pd.DataFrame  # fold, f_sd, f_length_mev
    paper: GbdtConfig


def _formula(
    frame: pd.DataFrame, nuclides: pd.DataFrame, k: SystematicsCoefficients
) -> np.ndarray:
    """The formula with coefficients ``k`` at the rows (z, a, energy_mev) of ``frame``."""
    rows = nuclides.set_index(["z", "a"])
    out = np.zeros(len(frame))
    energy = frame["energy_mev"].to_numpy(float)
    for (z, a), index in frame.groupby(["z", "a"]).indices.items():
        n = rows.loc[(z, a)]
        out[index] = sigma_phys(
            energy[index], int(z), int(a), n["beta2"], n["s_n"], n["s_2n"], coefficients=k
        )
    return out


def with_nine(
    table: pd.DataFrame, nuclides: pd.DataFrame, k: SystematicsCoefficients
) -> pd.DataFrame:
    """The paper's training table with our nine features added.

    A few light isotopes have no deformation or S_2n; their features stay empty (NaN), which
    the trees can handle, so that the training isotopes remain those of the paper.
    """
    rows = nuclides.set_index(["z", "a"], drop=False)
    nine = np.full((len(table), len(cg.FEATURES)), np.nan)
    energy = table["energy_mev"].to_numpy(float)
    for key, index in table.groupby(["z", "a"]).indices.items():
        if key in rows.index:
            nine[index] = cg.feature_matrix(energy[index], rows.loc[key], k)
    extra = pd.DataFrame(nine, columns=cg.FEATURES, index=table.index).drop(columns="z")
    return pd.concat([table, extra], axis=1)


def mean_curves(
    ensemble: pd.DataFrame, nuclides: pd.DataFrame, k: SystematicsCoefficients
) -> pd.DataFrame:
    """Geometric mean of the networks with the formula of this fold."""
    logs = ensemble.assign(log=np.log(ensemble["sigma_mb"]))
    mean = logs.groupby(["z", "a", "label", "energy_mev"])["log"].mean().reset_index()
    mean["sigma_mb"] = np.exp(mean["log"])
    return mean.assign(phys_mb=_formula(mean, nuclides, k)).drop(columns="log")


def run_job(data: Everything, fold: int, held: list[str], repeat: int) -> pd.DataFrame:
    """Predictions of all models for one held-out element and one seed."""
    base, config = data.base, data.base.config
    held_z = int(base.points.loc[base.points["label"].isin(held), "z"].iloc[0])
    k = coefficients_for(base, "left out", held_z)
    points = nested.evaluation_points(base.points, base.nuclides, config.pinn, "corrected", k)
    points = points.merge(data.features, on=["z", "a"], how="left", validate="many_to_one")
    points["ERG"] = points["energy_mev"]
    direct = nested.direct_targets(points)
    choice = data.choices.set_index("fold").loc[fold]
    e = data.ensemble
    e = e[(e["f_sd"] == choice["f_sd"]) & (e["f_length_mev"] == choice["f_length_mev"])]
    curves = mean_curves(e, base.nuclides, k)
    e = e.assign(phys_mb=_formula(e.reset_index(drop=True), base.nuclides, k))
    e = e[e["phys_mb"] > 0]
    grid = rivals.own_grid(cg.build_targets(e, base.points, base.nuclides, config.gbdt, k))
    published = with_nine(training_table(data.paper_curves, data.features), base.nuclides, k)
    own = config.gbdt
    # another seed also means another split into training and stopping isotopes
    seed = fold + 1000 * repeat
    tuned, setting = rivals.published_tuned(
        published, points, held, own, rivals.candidates(own, data.paper), fold, repeat
    )
    out = {
        MEASURED: rivals.ratio_trees(points, direct, held, own, fold, repeat),
        NETWORK: rivals.ratio_trees(
            points, rivals.same_energies(direct, points, curves), held, own, fold, repeat
        ),
        OWN_GRID: rivals.ratio_trees(points, grid, held, own, fold, repeat),
        PAPER: rivals.published(published, points, held, data.paper, seed),
        NINE: rivals.published(published, points, held, data.paper, seed, cg.FEATURES),
        TUNED: tuned,
    }
    test = points[points["label"].isin(held)]
    if repeat == 0:
        out |= {
            FORMULA: test["phys_mb"].to_numpy(),
            LORENTZIAN: rivals.fitted_lorentzian(points, held),
            SMOOTH: rivals.smooth_ratio(points, direct, held, fold, own.inner_folds),
        }
    log.debug("Fold {} seed {}: {}", fold, repeat, setting)
    settings = {f"tuned_{name}": value for name, value in asdict(setting).items()}
    return pd.concat(
        [
            test[["z", *KEPT]].assign(
                model=name, repeat=repeat, fold=fold, split="element", prediction_mb=value,
                **(settings if name == TUNED else {}),
            )
            for name, value in out.items()
        ],
        ignore_index=True,
    )  # fmt: skip


# --- scores -----------------------------------------------------------------------------------


def scores_per_seed(predictions: pd.DataFrame) -> pd.DataFrame:
    """Scores per model, seed and isotope, with the share of points the log score omits.

    ln(prediction / measurement) does not exist where a model predicts 0.
    """
    parts = []
    for repeat, group in predictions.groupby("repeat"):
        part = protocol.isotope_scores(group).assign(repeat=repeat)
        high = group[group["sigma_mb"] > protocol.LOG_RATIO_ABOVE * group["peak_mb"]]
        zero = (high["prediction_mb"] <= 0).groupby([high["model"], high["label"]]).mean()
        parts.append(part.merge(zero.rename("log_omitted").reset_index(), how="left"))
    return pd.concat(parts, ignore_index=True)


def library_scores(points: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Scores of every library for the isotopes it covers at all measured energies."""
    parts = []
    for name, group in curves.groupby("library"):
        p = points.assign(prediction_mb=rivals.library_values(points, group), model=name)
        complete = p.groupby("label")["prediction_mb"].transform(lambda s: s.notna().all())
        parts.append(protocol.isotope_scores(p[complete].assign(split="element")))
    return pd.concat(parts, ignore_index=True)


def averaged(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean over the seeds for every model and isotope."""
    columns = [*METRICS.values(), *(["log_omitted"] if "log_omitted" in scores else [])]
    return scores.groupby(["model", "label"])[columns].mean().reset_index()


def _pairs(rules: AnalysisProtocol) -> list[tuple[str, str, str, str]]:
    """(claim, score, first, second) of all claims decided by intervals."""
    return [
        (c.id, score, c.first, second)
        for c in (rules.claims[i] for i in rules.interval["family"])
        for score in c.scores
        for second in c.second
    ]


def differences(
    scores: pd.DataFrame, mass: pd.Series, rules: AnalysisProtocol, libraries: list[str]
) -> pd.DataFrame:
    """Paired differences for both mass ranges, resampling elements and single isotopes."""
    wanted = [(claim, score, a, b) for claim, score, a, b in _pairs(rules)]
    asked = {(score, a, b) for _, score, a, b in wanted}
    more = [*EXTRA, *((MEASURED, lib) for lib in libraries)]
    wanted += [("", s, a, b) for s in METRICS for a, b in more if (s, a, b) not in asked]
    rows = []
    draws, seed = rules.interval["draws"], rules.interval["seed"]
    for claim, score, first, second in wanted:
        wide = scores.pivot(index="label", columns="model", values=METRICS[score])
        # libraries do not cover every isotope; all other models must
        both = wide[[first, second]]
        if second in libraries:
            both = both.dropna()
        for scope in ("main", "full"):
            use = both if scope == "full" else both[both.index.map(mass).map(rules.in_main_scope)]
            values = (use[first] - use[second]).to_numpy()
            units = {
                "element": list(use.index),
                "isotope": [x.replace("-", "") + "-" for x in use.index],
            }
            for unit, labels in units.items():
                row = {"claim": claim, "score": score, "first": first, "second": second,
                       "scope": scope, "unit": unit, "n": len(use)}  # fmt: skip
                for level, tag in ((rules.interval["level"], ""), (rules.deciding_level, "_deciding")):  # fmt: skip
                    middle, low, high = element_interval(values, labels, level, draws, seed)
                    row |= {"median": middle, f"low{tag}": low, f"high{tag}": high}
                if claim:
                    c = rules.claims[claim]
                    row["verdict"] = decide(
                        c.rule, row["low_deciding"], row["high_deciding"], rules.margin[score]
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def verdicts(table: pd.DataFrame, scope: str = "main", unit: str = "element") -> dict[str, str]:
    """Verdict on every claim; the protocol decides with the main range and elements."""
    t = table[(table["scope"] == scope) & (table["unit"] == unit) & (table["claim"] != "")]
    return {claim: combine(list(group["verdict"])) for claim, group in t.groupby("claim")}


def medians(scores: pd.DataFrame, mass: pd.Series, rules: AnalysisProtocol) -> pd.DataFrame:
    """Median score of every model with its interval over elements."""
    rows = []
    interval = rules.interval
    for scope in ("main", "full"):
        for model, group in scores.groupby("model"):
            g = group.set_index("label")
            if scope == "main":
                g = g[g.index.map(mass).map(rules.in_main_scope)]
            row = {"model": model, "scope": scope, "n": len(g),
                   "log_omitted": g["log_omitted"].mean()}  # fmt: skip
            for score, column in METRICS.items():
                row[score], row[f"{score}_low"], row[f"{score}_high"] = element_interval(
                    g[column].to_numpy(), list(g.index), interval["level"], interval["draws"],
                    interval["seed"],
                )  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def seed_spread(scores: pd.DataFrame, mass: pd.Series, rules: AnalysisProtocol) -> pd.DataFrame:
    """Median score of every trained model for each seed alone (main range)."""
    inside = scores["label"].map(mass).map(rules.in_main_scope) & scores["model"].isin(SEEDED)
    grouped = scores[inside].groupby(["model", "repeat"])[list(METRICS.values())]
    return grouped.median().rename(columns={v: k for k, v in METRICS.items()}).reset_index()


def evaluate(predictions: pd.DataFrame, curves: pd.DataFrame, out: Path = OUT) -> pd.DataFrame:
    """All tables made from the predictions; returns the differences."""
    rules = load_protocol()
    per_seed = scores_per_seed(predictions)
    points = predictions[predictions["model"] == FORMULA].assign(
        a=lambda d: d["a"].astype(int), z=lambda d: d["z"].astype(int)
    )
    library = library_scores(points, curves)
    scores = pd.concat([averaged(per_seed), averaged(library)], ignore_index=True)
    mass = points.drop_duplicates("label").set_index("label")["a"]
    names = sorted(library["model"].unique())
    table = differences(scores, mass, rules, names)
    per_seed.to_csv(out / "scores_per_seed.csv", index=False)
    scores.to_csv(out / "scores_per_isotope.csv", index=False)
    medians(scores, mass, rules).to_csv(out / "medians.csv", index=False)
    seed_spread(per_seed, mass, rules).to_csv(out / "seeds.csv", index=False)
    table.to_csv(out / "differences.csv", index=False)
    return table


# --- running ----------------------------------------------------------------------------------

_DATA: Everything | None = None


def _start_worker(data: Everything) -> None:
    global _DATA
    _DATA = data


def _job(fold: int, held: list[str], repeat: int, path: Path) -> Path:
    if _DATA is None:
        msg = "worker was not initialised"
        raise RuntimeError(msg)
    # written under another name first: a file with the final name is always complete
    unfinished = path.with_suffix(".tmp")
    run_job(_DATA, fold, held, repeat).to_parquet(unfinished, index=False)
    unfinished.replace(path)
    return path


def fingerprint(data: Everything) -> str:
    """Changes with the inputs, the settings or the code that makes predictions."""
    digest = hashlib.sha256()
    tables = (data.base.points, data.base.nuclides, data.base.resonances, data.features,
              data.paper_curves, data.ensemble, data.choices)  # fmt: skip
    for table in tables:
        digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    settings = replace(data.base.config.gbdt, workers=0)
    digest.update(repr((data.base.config.pinn, settings, data.paper)).encode())
    package = Path(__file__).parents[1]
    for part in ("training/rivals.py", "training/nested.py", "models/corrected_gbdt.py",
                 "models/gbdt.py", "physics", "experiments/rivals.py"):  # fmt: skip
        path = package / part
        for file in sorted(path.glob("*.py")) if path.is_dir() else [path]:
            digest.update(file.read_bytes())
    return digest.hexdigest()


def predict_all(
    data: Everything, folds: list[list[str]], repeats: int, out: Path, workers: int = MAX_WORKERS
) -> pd.DataFrame:
    """Predictions of all jobs; finished ones are read from ``out/folds``."""
    folder = out / "folds"
    folder.mkdir(parents=True, exist_ok=True)
    key, now = folder / "made_with.txt", fingerprint(data)
    if key.is_file() and key.read_text() != now:
        msg = f"{folder} was made with other inputs or code; move it away to start again"
        raise RuntimeError(msg)
    key.write_text(now)
    # one complete seed after the other, so that a stopped run is still usable
    jobs = {
        folder / f"{repeat}-{fold:02d}.parquet": (fold, held, repeat)
        for repeat in range(repeats)
        for fold, held in enumerate(folds)
    }
    missing = {path: job for path, job in jobs.items() if not path.is_file()}
    log.info("{} jobs, {} already done", len(jobs), len(jobs) - len(missing))
    if missing:
        with ProcessPoolExecutor(
            workers, mp_context=get_context("spawn"),
            initializer=_start_worker, initargs=(data,),
        ) as pool:  # fmt: skip
            pending = [pool.submit(_job, *job, path) for path, job in missing.items()]
            for i, done in enumerate(as_completed(pending), 1):
                done.result()
                if i % 10 == 0 or i == len(missing):
                    log.info("{} of {} jobs done", i, len(missing))
    return pd.concat([pd.read_parquet(p) for p in jobs], ignore_index=True)


def read_everything(cfg: AppConfig) -> tuple[Everything, list[list[str]]]:
    """Inputs from the finished stages, and the held-out elements."""
    from vauterin_repro.corrected_pipeline import build, corrected_config, paper_results

    data = corrected_config(cfg)
    paths = data.data.paths
    points, nuclides = build(data)
    ensemble = pd.read_parquet(paths.results / "pinn/ensemble.parquet")
    points = points[points["label"].isin(ensemble["label"].unique())].reset_index(drop=True)
    choices = pd.read_csv(paths.results / "pinn/settings_per_split.csv")
    base = Inputs(points, nuclides, read_resonances(cfg.data), CorrectedConfig())
    curves = pd.read_parquet(paper_results(paths) / "pinn/pinn_curves.parquet")
    everything = Everything(
        base,
        pd.read_parquet(paths.interim / "nuclide_features.parquet"),
        curves[["z", "a", "label", "energy_mev", "sigma_mb"]],
        ensemble,
        choices[choices["split"] == "element"].reset_index(drop=True),
        # one thread on the CPU: jobs run in parallel, and the result does not depend on a GPU
        replace(cfg.model.gbdt, device="cpu", n_jobs=1),
    )
    return everything, protocol.element_folds(points["label"].unique())


def run(cfg: AppConfig, repeats: int | None = None) -> None:
    """All fits, scores and verdicts, written to ``results/rivals``."""
    data, folds = read_everything(cfg)
    predictions = predict_all(data, folds, repeats or load_protocol().interval["seeds"], OUT)
    predictions.to_parquet(OUT / "predictions.parquet", index=False)
    curves = pd.read_parquet(cfg.data.paths.interim / "library_curves.parquet")
    table = evaluate(predictions, curves)
    log.success("Main range, elements resampled: {}", verdicts(table))
