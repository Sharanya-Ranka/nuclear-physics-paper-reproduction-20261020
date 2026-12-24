"""Has the physics formula seen the nuclei it is tested on, and does it matter?

The coefficients of the formula were fitted by others to measured resonances, also of our
nuclei. Here they are fitted again with each held-out element absent. The formula and the
trees on measured points (which use the formula) are then scored again. Whole elements are
held out. The reading of the result was fixed before (``registry/protocol.toml``)::

    uv run vrepro independence

Three formulas are compared:
    published   the coefficients as published
    all         our fit to all elements: shows what our way of fitting changes (formula only)
    left out    our fit without the held-out element: the independent formula
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.config.corrected import MAX_WORKERS, CorrectedConfig, CorrectedGbdtConfig
from vauterin_repro.evaluation import protocol
from vauterin_repro.evaluation.decisions import combine, decide, element_interval
from vauterin_repro.models import corrected_gbdt as cg
from vauterin_repro.physics import systematics
from vauterin_repro.physics.gdr import SystematicsCoefficients
from vauterin_repro.physics.systematics import START, Recipe
from vauterin_repro.registry.protocol import AnalysisProtocol, load_protocol
from vauterin_repro.sources.ripl import read_resonances
from vauterin_repro.training import nested

FORMULAS = ("published", "all", "left out")
ALLOWED_CHANGE = 0.005  # of the peak; from the protocol's text
METRICS = {"peak": "relative_rmse", "log": "ln_rms"}
KEPT = ["label", "a", "energy_mev", "sigma_mb", "error_mb", "weight", "peak_mb"]
OUT = Path("results/independence")
# other readings of the readme, one change each
RECIPES = {
    "main": Recipe(),
    "without natural elements": Recipe(natural=False),
    "from A = 40": Recipe(a_min=40),
    "from A = 60": Recipe(a_min=60),
    "all two-peak fits": Recipe(two_peaks_everywhere=True),
    "widths at measured energies": Recipe(width_on_formula=False),
}


@dataclass(frozen=True)
class Inputs:
    """Everything a worker needs."""

    points: pd.DataFrame
    nuclides: pd.DataFrame
    resonances: pd.DataFrame
    config: CorrectedConfig

    @property
    def beta2(self) -> dict[tuple[int, int], float]:
        """Deformation by (Z, A)."""
        n = self.nuclides
        return dict(zip(zip(n["z"], n["a"], strict=True), n["beta2"], strict=True))


def coefficients_for(
    inputs: Inputs, formula: str, held_z: int, recipe: Recipe | None = None
) -> SystematicsCoefficients:
    """Coefficients used when element ``held_z`` is held out."""
    if formula == "published":
        return START
    without = held_z if formula == "left out" else None
    return systematics.fit(inputs.resonances, inputs.beta2, without, recipe)


def _seeded(config: CorrectedGbdtConfig, repeat: int) -> CorrectedGbdtConfig:
    return replace(config, seed=config.seed + 1000 * repeat)


def run_fold(
    inputs: Inputs, formula: str, fold: int, held: list[str], repeats: int
) -> pd.DataFrame:
    """Predictions of the formula and of the trees for one held-out element."""
    held_z = int(inputs.points.loc[inputs.points["label"].isin(held), "z"].iloc[0])
    k = coefficients_for(inputs, formula, held_z)
    points = nested.evaluation_points(
        inputs.points, inputs.nuclides, inputs.config.pinn, "corrected", k
    )
    test = points[points["label"].isin(held)]
    train = sorted(set(points["label"]) - set(held))
    direct = nested.direct_targets(points)
    x = test[list(cg.FEATURES)].to_numpy()
    frames = [test[KEPT].assign(model="physics baseline", repeat=0, prediction_mb=test["phys_mb"])]
    for repeat in range(repeats):
        config = _seeded(inputs.config.gbdt, repeat)
        # tune() reads only the points and the settings of the tables
        tables = nested.Tables(pd.DataFrame(), direct, points, pd.DataFrame(), config)
        settings = nested.tune(tables, direct, "ratio", train, fold + 100 * repeat)
        model = cg.train(direct[direct["label"].isin(train)], settings, config)
        factor = np.clip(cg.predict(model, x), 0.0, None)
        frames.append(
            test[KEPT].assign(
                model="direct trees", repeat=repeat, prediction_mb=test["phys_mb"] * factor
            )
        )
    return pd.concat(frames, ignore_index=True).assign(formula=formula, split="element")


def scores_of(predictions: pd.DataFrame) -> pd.DataFrame:
    """Scores per formula, model and isotope, averaged over the repeats."""
    parts = []
    for (formula, _), group in predictions.groupby(["formula", "repeat"]):
        parts.append(protocol.isotope_scores(group).assign(formula=formula))
    keys = ["formula", "model", "label"]
    metrics = list(METRICS.values())
    return pd.concat(parts).groupby(keys)[metrics].mean().reset_index()


def reading_scores(inputs: Inputs, folds: list[list[str]]) -> pd.DataFrame:
    """Median error of the formula alone for every reading of the readme."""
    rows = []
    n = inputs.points.drop_duplicates("label").set_index("label")[["z", "a"]]
    main = load_protocol()
    for name, recipe in RECIPES.items():
        fit_all = coefficients_for(inputs, "all", 0, recipe)
        parts = []
        for held in folds:
            k = coefficients_for(inputs, "left out", int(n.loc[held[0], "z"]), recipe)
            own = inputs.points[inputs.points["label"].isin(held)]
            p = nested.evaluation_points(own, inputs.nuclides, inputs.config.pinn, "corrected", k)
            parts.append(p.assign(model="m", split="element", prediction_mb=p["phys_mb"]))
        scores = protocol.isotope_scores(pd.concat(parts))
        inside = scores["label"].map(n["a"]).map(main.in_main_scope)
        rows.append(
            {"reading": name, **asdict(fit_all),
             **{f"{m}_{scope}": scores.loc[use, column].median()
                for m, column in METRICS.items()
                for scope, use in (("main", inside), ("full", inside | True))}}
        )  # fmt: skip
    return pd.DataFrame(rows)


def summarise(
    scores: pd.DataFrame, paper: pd.DataFrame, mass: pd.Series, rules: AnalysisProtocol
) -> pd.DataFrame:
    """Medians and paired differences with the intervals of the protocol, for both ranges.

    ``paper`` holds the scores of the published method, which do not depend on the formula.
    """
    rows = []
    draws, seed = rules.interval["draws"], rules.interval["seed"]
    for scope in ("main", "full"):
        for key, column in METRICS.items():
            wide = scores.pivot(index="label", columns=["formula", "model"], values=column)
            other = paper.set_index("label")[column].reindex(wide.index)
            if scope == "main":
                wide = wide[wide.index.map(mass).map(rules.in_main_scope)]
                other = other[wide.index]
            for formula in scores["formula"].unique():
                phys = wide[formula, "physics baseline"]
                pairs = {
                    "formula": (phys, None),
                    "formula - published formula": (phys, wide["published", "physics baseline"]),
                    "paper - formula": (other, phys),
                }
                if formula == "left out" and ("all", "physics baseline") in wide:
                    # same way of fitting: only the absence of the element differs
                    pairs["formula - all"] = (phys, wide["all", "physics baseline"])
                if (formula, "direct trees") in wide:
                    trees = wide[formula, "direct trees"]
                    pairs |= {
                        "trees": (trees, None),
                        "trees - published trees": (trees, wide["published", "direct trees"]),
                        "trees - formula": (trees, phys),
                        "trees - paper": (trees, other),
                    }
                for name, (first, second) in pairs.items():
                    values = first if second is None else first - second
                    row = {"scope": scope, "score": key, "formula": formula, "what": name,
                           "n": len(values)}  # fmt: skip
                    for level, tag in ((rules.interval["level"], ""), (rules.deciding_level, "_deciding")):  # fmt: skip
                        middle, low, high = element_interval(
                            values.to_numpy(), list(values.index), level, draws, seed
                        )
                        row |= {"median": middle, f"low{tag}": low, f"high{tag}": high}
                    rows.append(row)
    return pd.DataFrame(rows)


def verdict(summary: pd.DataFrame, scope: str = "main") -> dict[str, object]:
    """The protocol's reading: small change of the formula, and C4 with the refitted formula."""
    s = summary[summary["scope"] == scope].set_index(["score", "formula", "what"])
    medians = [float(s.loc[("peak", f, "formula"), "median"]) for f in ("published", "left out")]
    change = medians[1] - medians[0]
    parts = {}
    for score in METRICS:
        for rival in ("trees - formula", "trees - paper"):
            r = s.loc[(score, "left out", rival)]
            parts[f"{score}: {rival}"] = decide("better", r["low_deciding"], r["high_deciding"])
    c4 = combine(list(parts.values()))
    return {
        "change": change,
        "small_change": abs(change) < ALLOWED_CHANGE,
        "parts": parts,
        "c4": c4,
        "independent": abs(change) < ALLOWED_CHANGE and c4 == "holds",
    }


_INPUTS: Inputs | None = None


def _start_worker(inputs: Inputs) -> None:
    global _INPUTS
    _INPUTS = inputs


def _job(formula: str, fold: int, held: list[str], repeats: int) -> pd.DataFrame:
    if _INPUTS is None:
        msg = "worker was not initialised"
        raise RuntimeError(msg)
    return run_fold(_INPUTS, formula, fold, held, repeats)


def run(cfg: AppConfig, repeats: int | None = None) -> None:
    """All fits, scores and the verdict, written to ``results/independence``."""
    from vauterin_repro.corrected_pipeline import build, corrected_config

    rules = load_protocol()
    repeats = repeats or rules.interval["seeds"]
    config = CorrectedConfig()
    data = corrected_config(cfg)
    points, nuclides = build(data)
    stored = pd.read_csv(data.data.paths.results / "gbdt/scores_per_isotope.csv")
    paper = stored[(stored["model"] == "paper") & (stored["scheme"] == "element")
                   & (stored["set"] == "corrected")]  # fmt: skip
    points = points[points["label"].isin(paper["label"])]
    inputs = Inputs(points, nuclides, read_resonances(cfg.data), config)
    folds = protocol.element_folds(points["label"].unique())
    OUT.mkdir(parents=True, exist_ok=True)

    rows = [{"formula": "published", "without": "", **asdict(START)},
            {"formula": "all", "without": "", **asdict(coefficients_for(inputs, "all", 0))}]  # fmt: skip
    for held in folds:
        z = int(points.loc[points["label"] == held[0], "z"].iloc[0])
        k = coefficients_for(inputs, "left out", z)
        rows.append({"formula": "left out", "without": held[0].split("-")[0], **asdict(k)})
    pd.DataFrame(rows).to_csv(OUT / "coefficients.csv", index=False)
    reading_scores(inputs, folds).to_csv(OUT / "readings.csv", index=False)

    jobs = [
        (f, i, held, 0 if f == "all" else repeats)
        for f in FORMULAS
        for i, held in enumerate(folds)
    ]
    with ProcessPoolExecutor(
        MAX_WORKERS, mp_context=get_context("spawn"),
        initializer=_start_worker, initargs=(inputs,),
    ) as pool:  # fmt: skip
        parts = []
        for i, part in enumerate(pool.map(_job, *zip(*jobs, strict=True)), 1):
            parts.append(part)
            if i % 20 == 0 or i == len(jobs):
                log.info("{} of {} folds done", i, len(jobs))
    predictions = pd.concat(parts, ignore_index=True)
    predictions.to_parquet(OUT / "predictions.parquet", index=False)
    scores = scores_of(predictions)
    scores.to_csv(OUT / "scores_per_isotope.csv", index=False)
    mass = points.drop_duplicates("label").set_index("label")["a"]
    summary = summarise(scores, paper, mass, rules)
    summary.to_csv(OUT / "summary.csv", index=False)
    log.success("Independence of the formula: {}", verdict(summary))
