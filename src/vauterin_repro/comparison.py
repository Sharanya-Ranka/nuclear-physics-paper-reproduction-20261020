r"""Everything the comparison document takes from result files: numbers, tables, figures, PDF.

No result is typed into the text. ``numbers.tex`` defines one name per value
(``\val{name}``), and a name that does not exist stops the LaTeX build.
"""

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.document import HEADER, write_static
from vauterin_repro.evaluation import protocol
from vauterin_repro.experiments import independence, repeats, rivals
from vauterin_repro.figures import compare as figures, libraries as library_figs
from vauterin_repro.physics.baseline import REFITTED, baseline_inputs
from vauterin_repro.physics.branching import (
    evaporation_integral,
    one_neutron_probability,
    temperature,
)
from vauterin_repro.physics.gdr import mean_gdr_energy, trk_sum_rule
from vauterin_repro.pipeline import _read, library_curves
from vauterin_repro.registry.assumptions import tex_escape
from vauterin_repro.training import ladder, nested
from vauterin_repro.verification import followup
from vauterin_repro.verification.paper_reference import digitized

VERDICTS = ("close", "moderate", "different")
RIVALS = ("paper", "direct trees", "nearest isotope", "physics baseline")
MODEL_KEYS = {"corrected": "corr", "paper": "paper", "direct trees": "direct",
              "nearest isotope": "nearest", "physics baseline": "phys"}  # fmt: skip
SHOWN = {
    "measured": ("Sc-45", "Mn-55", "Cu-65", "Pb-208"),
    "yttrium": ("Y-87", "Y-88", "Y-89", "Y-90", "Y-91", "Y-92"),
    "actinides": ("U-235", "U-238", "Pa-231", "Am-243", "Cm-247", "Pu-240"),
    "exotic": ("Rb-94", "I-137"),
}
PAPER_FIGURE = {"measured": "fig12", "yttrium": "fig13", "exotic": "fig16"}


def _percent(x: float) -> str:
    return f"{100 * x:.1f}"


def _signed(x: float) -> str:
    text = f"{100 * x:+.1f}"
    return "$0.0$" if float(text) == 0 else f"${text}$"


def score_numbers(scores: pd.DataFrame, comparisons: pd.DataFrame) -> dict[str, str]:
    """Median errors and paired differences, in percent of the peak."""
    out = {}
    use = scores[scores["metric"] == protocol.PRIMARY_METRIC]
    for row in use.itertuples():
        key = f"{MODEL_KEYS[row.model]}-{row.scheme}-{row.set}"
        out[key] = _percent(row.median)
        out[f"{key}-range"] = f"{_percent(row.low)} to {_percent(row.high)}"
        out[f"n-{row.scheme}-{row.set}"] = str(row.n_isotopes)
    for row in comparisons[comparisons["metric"] == protocol.PRIMARY_METRIC].itertuples():
        key = f"vs-{MODEL_KEYS[row.reference]}-{row.scheme}-{row.set}"
        out[key] = _signed(row.difference)
        out[f"{key}-range"] = f"{_signed(row.low)} to {_signed(row.high)}"
        out[f"{key}-shown"] = row.better
    return out


def first_stage_numbers(scores: pd.DataFrame) -> dict[str, str]:
    """Errors on left-out data for the two networks and the baseline."""
    out = {}
    several = scores["n_datasets"] > 1
    for name, part in (("all", scores), ("sets", scores[several]), ("blocks", scores[~several])):
        table = part.pivot(index="label", columns="model", values="relative_rmse")
        frame = part.assign(split="x", scheme="x")
        out[f"fit-n-{name}"] = str(len(table))
        for model in ("corrected", "paper", "physics baseline"):
            out[f"fit-{MODEL_KEYS[model]}-{name}"] = _percent(table[model].median())
        out[f"fit-better-{name}"] = str(int((table["corrected"] < table["paper"]).sum()))
        for rival in ("paper", "physics baseline"):
            row = protocol.compare(frame, "corrected", rival).iloc[0]
            key = f"fit-vs-{MODEL_KEYS[rival]}-{name}"
            out[key] = _signed(row["difference"])
            out[f"{key}-range"] = f"{_signed(row['low'])} to {_signed(row['high'])}"
    return out


def coverage_numbers(table: pd.DataFrame) -> dict[str, str]:
    """Measured share of points inside the bands."""
    use = table.assign(scheme=table["split"].str.replace(r"-\d+$", "", regex=True))
    mean = use.groupby(["scheme", "level"])["isotope_mean"].mean()
    return {f"cover-{level}-{scheme}": f"{100 * v:.0f}" for (scheme, level), v in mean.items()}


def step_numbers(steps: pd.DataFrame, scores: pd.DataFrame) -> dict[str, str]:
    """Ladder: error of each variant and its difference to the reference."""
    out = {}
    s = scores[(scores["metric"] == protocol.PRIMARY_METRIC) & (scores["set"] == "corrected")]
    for row in s.itertuples():
        out[f"step {row.model}"] = _percent(row.median)
    d = steps[(steps["metric"] == protocol.PRIMARY_METRIC) & (steps["set"] == "corrected")]
    for row in d.itertuples():
        out[f"change {row.model}"] = _signed(row.difference)
        out[f"change {row.model} range"] = f"{_signed(row.low)} to {_signed(row.high)}"
    for row in steps[(steps["metric"] == "ln_rms") & (steps["set"] == "corrected")].itertuples():
        out[f"ln-change {row.model}"] = f"${row.difference:+.3f}$"
        out[f"ln-change {row.model} range"] = f"${row.low:+.3f}$ to ${row.high:+.3f}$"
    return out


def reproduction_numbers(
    summary: pd.DataFrame, runs: pd.DataFrame, paper_validation_mb: float
) -> dict[str, str]:
    """Count of verdicts, and the spread over random splits."""
    counts = summary["verdict"].value_counts()
    out = {f"n-{v}": str(int(counts.get(v, 0))) for v in VERDICTS}
    out["n-checks"] = str(int(sum(counts.get(v, 0) for v in VERDICTS)))
    base = runs[runs["variant"] == "baseline"]["validation_rmse_mb"]
    fits = runs.groupby("variant")["pinn_median_rmse_mb"].first()
    out |= {f"fit-error {name}": f"{value:.1f}" for name, value in fits.items()}
    out |= {
        "split-n": str(len(base)),
        "split-median": f"{base.median():.1f}",
        "split-low": f"{base.quantile(0.05):.1f}",
        "split-high": f"{base.quantile(0.95):.1f}",
        "split-as-good": str(int((base <= paper_validation_mb).sum())),
        "paper-validation": f"{paper_validation_mb:.1f}",
    }
    return out


def repeat_numbers(repeats: dict) -> dict[str, str]:
    """How far the reproduction moves when it is run again."""
    fits, tests = repeats["median_fit_error_mb"], repeats["test_error_mb"]
    ends = repeats["final_loss_above_twice_typical"]
    out = {
        "again-checks-same": str(repeats["checks_same"]),
        "again-fit-stored": f"{fits[0]:.1f}",
        "again-fit-github": f"{fits[1]:.1f}",
        "again-test-stored": f"{tests[0]:.1f}",
        "again-test-github": f"{tests[1]:.1f}",
        "again-curves": str(repeats["curves"]),
        "again-curve-median": _percent(repeats["curve_change_median"]),
        "again-curve-large": str(len(repeats["curve_change_above_10_percent"])),
        "again-refits": str(repeats["refits"]),
        "again-loss-Te-130": f"{ends['stored']['Te-130']:.1f}",
        "again-loss-Xe-129": f"{ends['github']['Xe-129']:.1f}",
    }
    for label, (low, high) in repeats["refit_change"].items():
        out[f"again-{label}"] = f"{100 * low:.0f} to {100 * high:.0f}"
    return out


def library_numbers(table: pd.DataFrame, large_mb: float = 40.0) -> dict[str, str]:
    """How much of the difference between libraries is left for the same reaction."""
    out = {}
    names = {"endf-jendl": "ENDF/B-VIII.1 / JENDL-5", "endf-tendl": "ENDF/B-VIII.1 / TENDL-2023",
             "jendl-tendl": "JENDL-5 / TENDL-2023"}  # fmt: skip
    for key, pair in names.items():
        both = table[table["pair"] == pair].dropna()
        for kind, column in (("mt5", "mt5_rmse_mb"), ("gn", "gamma_n_rmse_mb")):
            out[f"lib-{key}-{kind}"] = f"{both[column].median():.1f}"
            out[f"lib-{key}-{kind}-large"] = str(int((both[column] > large_mb).sum()))
        out[f"lib-{key}-n"] = str(len(both))
        out[f"lib-{key}-same"] = f"{100 * (both['gamma_n_rmse_mb'] < 0.1).mean():.0f}"
    return out


def detail_numbers(
    scores: pd.DataFrame,
    comparisons: pd.DataFrame,
    by_mass: pd.DataFrame,
    importance: pd.DataFrame,
) -> dict[str, str]:
    """Second metric, mass regions and feature importance, whole elements held out."""
    out = {}
    use = scores[(scores["metric"] == "ln_rms") & (scores["set"] == "corrected")]
    for row in use[use["scheme"] == "element"].itertuples():
        out[f"ln-{MODEL_KEYS[row.model]}"] = f"{row.median:.2f}"
    use = comparisons[(comparisons["metric"] == "ln_rms") & (comparisons["set"] == "corrected")]
    for row in use[use["scheme"] == "element"].itertuples():
        key = f"ln-vs-{MODEL_KEYS[row.reference]}"
        out[key] = f"${row.difference:+.3f}$"
        out[f"{key}-range"] = f"${row.low:+.3f}$ to ${row.high:+.3f}$"
        out[f"{key}-shown"] = row.better
    use = by_mass[(by_mass["set"] == "corrected") & (by_mass["scheme"] == "element")]
    for row in use.itertuples():
        out[f"mass-{MODEL_KEYS[row.model]}-{row.mass_region}"] = _percent(row.median)
        out[f"mass-n-{row.mass_region}"] = str(row.n_isotopes)
    use = importance[importance["split"] == "element"]
    for group, rise in use.groupby("group")["rise"].median().items():
        out[f"importance {group}"] = _percent(rise)
    return out


def shown_numbers(peaks: pd.DataFrame) -> dict[str, str]:
    """Peak heights (mb) of the shown isotopes: paper, reproduction held out and not."""
    out = {}
    for row in peaks.itertuples():
        out[f"peak-{row.label}-paper"] = f"{row.paper_peak:.0f}"
        out[f"peak-{row.label}-{row.curve}"] = f"{row.ours_peak:.0f}"
        out[f"off-{row.label}-{row.curve}"] = _percent(row.rel_rmse)
    return out


def scored_points(folder: Path) -> pd.DataFrame:
    """Points of the isotopes that have enough of them to be scored."""
    isotopes = _read(folder / "isotopes.csv")
    points = _read(folder / "exfor_points.parquet")
    return points[points["label"].isin(isotopes.loc[isotopes["qualifies"], "label"])]


def example_numbers(
    points: pd.DataFrame, nuclides: pd.DataFrame, runs: pd.DataFrame, z: int = 82, a: int = 208
) -> dict[str, str]:
    """Size of the data, and the worked example of the physics chapter (Pb-208 at 16 MeV)."""
    n = nuclides.set_index(["z", "a"]).loc[(z, a)]
    energy, labels = 16.0, points["label"]
    temp = float(temperature(energy, n["s_n"], a))
    split = runs[runs["variant"] == "baseline"]["validation_rmse_mb"]
    return {
        "n-points": f"{len(points):,}",
        "n-elements": str(labels.str.split("-").str[0].nunique()),
        "median-points": f"{labels.value_counts().median():.0f}",
        "ex-sn": f"{n['s_n']:.2f}",
        "ex-s2n": f"{n['s_2n']:.2f}",
        "ex-trk": f"{trk_sum_rule(z, a):,.0f}",
        "ex-energy": f"{mean_gdr_energy(z, a, coefficients=REFITTED):.1f}",
        "ex-temperature": f"{temp:.2f}",
        "ex-second": f"{float(evaporation_integral((energy - n['s_2n']) / temp)):.2f}",
        "ex-p1n": f"{float(one_neutron_probability(energy, n['s_n'], n['s_2n'], a)):.2f}",
        "split-min": f"{split.min():.1f}",
        "split-max": f"{split.max():.1f}",
    }


def independence_numbers(
    summary: pd.DataFrame, coefficients: pd.DataFrame, readings: pd.DataFrame
) -> dict[str, str]:
    """The formula fitted again without the tested element: coefficients, scores, intervals."""
    names = {"published": "pub", "all": "all", "left out": "out"}
    whats = {"formula": "formula", "trees": "trees", "trees - formula": "vs-formula",
             "trees - paper": "vs-paper", "paper - formula": "paper-vs-formula",
             "formula - all": "vs-all", "trees - published trees": "trees-vs-pub"}  # fmt: skip
    out = {}
    for row in summary[summary["what"].isin(whats)].itertuples():
        key = f"ind-{names[row.formula]}-{whats[row.what]}-{row.score}-{row.scope}"
        difference = " - " in row.what
        if row.score == "peak":
            show = (lambda x: f"${100 * x:+.2f}$") if difference else _percent
        else:
            show = (lambda x: f"${x:+.3f}$") if difference else (lambda x: f"{x:.3f}")
        out[key] = show(row.median)
        low, high = (row.low_deciding, row.high_deciding) if difference else (row.low, row.high)
        out[f"{key}-range"] = f"{show(low)} to {show(high)}"
        out[f"ind-n-{row.scope}"] = str(row.n)
    for scope in ("main", "full"):
        result = independence.verdict(summary, scope)
        out[f"ind-change-{scope}"] = f"${100 * result['change']:+.2f}$"
    digits = {"e1": 1, "e2": 2, "width_c": 2, "width_d": 2, "total_strength": 2}
    left = coefficients[coefficients["formula"] == "left out"]
    for name, d in digits.items():
        for formula in ("published", "all"):
            value = coefficients.loc[coefficients["formula"] == formula, name].iloc[0]
            out[f"ind-{names[formula]}-{name}"] = f"{value:.{d}f}"
        out[f"ind-out-{name}"] = f"{left[name].min():.{d}f} to {left[name].max():.{d}f}"
    for scope in ("main", "full"):
        other = readings[f"peak_{scope}"]
        out[f"ind-readings-{scope}"] = f"{_percent(other.min())} to {_percent(other.max())}"
    return out


def _show(score: str, x: float, *, signed: bool) -> str:
    """Points of the peak with one decimal, or the log score with three."""
    value = 100 * x if score == "peak" else x
    digits = 1 if score == "peak" else 3
    return f"${value:+.{digits}f}$" if signed else f"{value:.{digits}f}"


def rival_numbers(
    medians: pd.DataFrame, differences: pd.DataFrame, seeds: pd.DataFrame
) -> dict[str, str]:
    """All models on the same points: medians, paired differences, spread between seeds."""
    out = {}
    for m in medians.to_dict("records"):
        key = f"riv {m['model']} {m['scope']}"
        out[f"{key} n"] = str(m["n"])
        for score in independence.METRICS:
            low, high = (_show(score, m[f"{score}_{k}"], signed=False) for k in ("low", "high"))
            out[f"{key} {score}"] = _show(score, m[score], signed=False)
            out[f"{key} {score} range"] = f"{low} to {high}"
    # a pair can serve two claims with different rules; its numbers are the same
    for d in differences.to_dict("records"):
        key = f"riv {d['first']} - {d['second']} {d['score']} {d['scope']} {d['unit']}"
        out[key] = _show(d["score"], d["median"], signed=True)
        low, high = (_show(d["score"], d[f"{k}_deciding"], signed=True) for k in ("low", "high"))
        out[f"{key} range"] = f"{low} to {high}"
    for model, group in seeds.groupby("model"):
        for score in independence.METRICS:
            low, high = (_show(score, f(group[score]), signed=False) for f in (min, max))
            out[f"riv {model} seeds {score}"] = f"{low} to {high}"
    return out


def claim_outcomes(differences: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """Result and verdict of every claim that the rivals decide, for the protocol's cards."""
    use = differences[(differences["scope"] == "main") & (differences["unit"] == "element")]
    names = {"peak": "at the peak", "log": "on the logarithmic score"}
    found = rivals.verdicts(differences)
    full = rivals.verdicts(differences, scope="full")
    out = {}
    for claim, verdict in found.items():
        parts = []
        for d in use[use["claim"] == claim].to_dict("records"):
            middle, low, high = (
                _show(d["score"], d[k], signed=True)
                for k in ("median", "low_deciding", "high_deciding")
            )
            parts.append(
                f"against {d['second']} {names[d['score']]} {middle} ({low} to {high}), {d['verdict']}"
            )
        first = differences.loc[differences["claim"] == claim, "first"].iloc[0]
        text = f"{first[0].upper()}{first[1:]}: {'; '.join(parts)}."
        # the protocol asks for the full range next to every decision
        text += rf"\measured{{}} On the full range of masses: {full[claim]}."
        out[claim] = (text, verdict)
    return out


def mass_table(numbers: dict[str, str]) -> str:
    """Median error per mass region, one column per model."""
    regions = sorted((k.removeprefix("mass-n-") for k in numbers if k.startswith("mass-n-")),
                     key=lambda r: int(r.split("-")[0]))  # fmt: skip
    keys = list(MODEL_KEYS.values())
    lines = [HEADER + r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"\tableheadrow " + " & ".join(rf"\tablehead{{{h}}}" for h in ("$A$", "Isotopes", "Corrected",
             "Paper", "Direct", "Nearest", "Formula")) + r" \\ \midrule"]  # fmt: skip
    for region in regions:
        cells = [numbers.get(f"mass-{k}-{region}", "") for k in keys]
        name = region.replace("-", "--")
        lines.append(f"{name} & {numbers[f'mass-n-{region}']} & {' & '.join(cells)} \\\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def numbers_tex(numbers: dict[str, str]) -> str:
    r"""Definitions for ``\val``."""
    lines = [f"\\setval{{{k}}}{{{v}}}" for k, v in sorted(numbers.items())]
    return HEADER + "\n".join(lines) + "\n"


def verdict_table(summary: pd.DataFrame) -> str:
    """All checks of the reproduction as a long table."""
    names = {"close": "close", "moderate": "moderate", "different": r"\textbf{different}"}
    head = (
        r"\toprule\tableheadrow \tablehead{Check} & \tablehead{Paper} & \tablehead{Reproduction} & "
        r"\tablehead{Agreement} \\ \midrule "
    )
    lines = [
        HEADER + r"\rowcolors{2}{white}{IcyBlue!25}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.27\textwidth}"
        r">{\raggedright\arraybackslash}p{0.25\textwidth}>{\raggedright\arraybackslash}p{0.25\textwidth}l@{}}",
        r"\caption{All checks of the reproduction.}\label{tab:verdicts}\\",
        head + r"\endfirsthead",
        head + r"\endhead",
        r"\bottomrule \endfoot",
    ]
    for row in summary[summary["verdict"].isin(VERDICTS)].itertuples():
        check = str(row.check).replace("²", "$^2$")
        check = check if "$" in check else tex_escape(check)
        check = check.replace(r"fig0", "Fig. ").replace(r"fig1", "Fig. 1").replace(r"\_", " ")
        cells = (tex_escape(str(v)) for v in (row.paper, row.reproduction))
        lines.append(f"{check} & {' & '.join(cells)} & {names[row.verdict]} \\\\")
    return "\n".join([*lines, r"\end{longtable}", ""])


def corrected_curves(predictions: pd.DataFrame) -> pd.DataFrame:
    """Curves of the shown isotopes, each held out, with their 95 % bands."""
    p = predictions[
        (predictions["set"] == nested.GRID_SET)
        & (predictions["split"] == "showcase")
        & (predictions["model"] == "corrected")
    ]
    half = p["scale_95"] * p["sd_mb"]
    return p[["label", "energy_mev"]].assign(
        sigma_mb=p["prediction_mb"],
        low=(p["prediction_mb"] - half).clip(lower=0.0),
        high=p["prediction_mb"] + half,
    )


def _paper_curve(reference: Path, label: str) -> pd.DataFrame:
    for figure in ("fig12", "fig13", "fig14", "fig15", "fig16"):
        curve = digitized(reference, f"{figure}_{label}", "prediction")
        if curve is not None:
            return pd.DataFrame({"label": label, "energy_mev": curve["x"], "sigma_mb": curve["y"]})
    return pd.DataFrame({"label": [], "energy_mev": [], "sigma_mb": []})


def _draw(cfg: AppConfig, results: Path, tables: dict[str, Any], out: Path) -> None:
    library_figs.difference_figure(
        _read(results / "paper/libraries/fig01_rmse.csv"),
        out / "libraries.pdf",
        style=figures.STYLE,
        figsize=(6.4, 2.8),
    )
    figures.model_scores(tables["scores"], out / "model_scores.pdf")
    figures.ladder_steps(tables["ladder"], [v.name for v in ladder.ADDED], out / "ladder.pdf")
    figures.first_stage(tables["fit"], out / "first_stage.pdf")
    figures.coverage(tables["coverage"], out / "coverage.pdf")
    ours = _read(results / "paper/gbdt/gbdt_showcase_predictions.csv")
    curves = {
        "paper": pd.concat(
            [_paper_curve(Path("reference"), s) for g in SHOWN.values() for s in g]
        ),
        "reproduction": ours.assign(sigma_mb=ours["ci_median"]),
        "corrected": corrected_curves(_read(results / "corrected/gbdt/predictions.parquet")),
    }
    if any(repeats.REPEATS.glob("*.parquet")):
        fits = [pd.read_parquet(p) for p in sorted(repeats.REPEATS.glob("*.parquet"))]
        fits.append(_read(results / "paper/pinn/pinn_curves.parquet"))
        measured = _read(Path("data/processed/paper/exfor_points.parquet"))
        figures.repeated_fits(("Y-89", "Am-241"), measured, fits, out / "repeats.pdf")
    points = _read(Path("data/processed/corrected/exfor_points.parquet"))
    nuclides = baseline_inputs(_read(cfg.data.paths.interim / "nuclide_features.parquet"))
    lead = nuclides[(nuclides["z"] == 82) & (nuclides["a"] == 208)].iloc[0]
    figures.anatomy("Pb-208", points, lead, out / "anatomy.pdf")
    figures.baseline_parts(("Pb-208", "Ta-181"), points, nuclides, out / "baseline.pdf")
    figures.split_errors(*tables["splits"], out / "splits.pdf")
    libraries = library_curves(cfg.data.paths.interim / "library_curves.parquet")
    near = _read(results / "corrected/gbdt/applicability.csv")
    flagged = set(near.loc[near["flagged"], "label"])
    for name, labels in SHOWN.items():
        figures.shown_isotopes(
            labels, points, curves, libraries, flagged, out / f"shown_{name}.pdf"
        )


def compile_pdf(folder: Path, out: Path) -> Path:
    """Run latexmk; a LaTeX error or an undefined reference is an error here too."""
    out.mkdir(parents=True, exist_ok=True)
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               f"-outdir={out.resolve()}", "main.tex"]  # fmt: skip
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=False)
    text = (out / "main.log").read_text(encoding="utf-8", errors="replace")
    bad = [s for s in text.splitlines() if s.startswith("!") or "undefined" in s]
    if done.returncode or bad:
        msg = "the document does not compile: " + "; ".join(bad[:5])
        raise RuntimeError(msg)
    return out / "main.pdf"


def run(cfg: AppConfig) -> Path:
    """Numbers, tables and figures from the stored results, then the PDF."""
    results = Path("results")
    folder = Path("docs/comparison")
    tables = {
        "scores": _read(results / "corrected/gbdt/scores.csv"),
        "coverage": _read(results / "corrected/gbdt/coverage.csv"),
        "fit": _read(results / "corrected/pinn/left_out_scores.csv"),
        "ladder": _read(results / "ablation/scores.csv"),
    }
    summary = _read(results / "paper/verification/summary.csv")
    paper_error = float(
        summary.set_index("check").loc["Fig. 9 final validation RMSE (mb)", "paper"]
    )
    runs = _read(results / "sensitivity/runs.csv")
    tables["splits"] = (runs[runs["variant"] == "baseline"]["validation_rmse_mb"], paper_error)
    pairs = _read(results / "corrected/gbdt/comparisons.csv")
    # the rivals are a separate, long run; until it is finished its claims stay undecided
    finished = (rivals.OUT / "differences.csv").is_file()
    names = ("medians", "differences", "seeds") if finished else ()
    rival_tables = [_read(rivals.OUT / f"{name}.csv") for name in names]
    numbers = (
        score_numbers(tables["scores"], pairs)
        | detail_numbers(
            tables["scores"],
            pairs,
            _read(results / "corrected/gbdt/scores_by_mass_region.csv"),
            _read(results / "corrected/gbdt/permutation_importance.csv"),
        )
        | shown_numbers(_read(results / "paper/verification/prediction_scores.csv"))
        | first_stage_numbers(tables["fit"])
        | coverage_numbers(tables["coverage"])
        | step_numbers(_read(results / "ablation/steps.csv"), tables["ladder"])
        | library_numbers(_read(results / "paper/libraries/fig01_rmse.csv"))
        | repeat_numbers(json.loads(repeats.SUMMARY.read_text(encoding="utf-8")))
        | followup.numbers(
            pd.read_csv(followup.LIST, comment="#"),
            _read(Path("data/processed/paper/exfor_points_with_reasons.parquet")),
            _read(cfg.data.paths.interim / "exfor_reaction_census.parquet"),
        )
        | independence_numbers(
            *(
                _read(independence.OUT / f"{name}.csv")
                for name in ("summary", "coefficients", "readings")
            )
        )
        | (rival_numbers(*rival_tables) if rival_tables else {})
        | reproduction_numbers(summary, runs, paper_error)
        | example_numbers(
            scored_points(Path("data/processed/corrected")),
            baseline_inputs(_read(cfg.data.paths.interim / "nuclide_features.parquet")),
            runs,
        )
    )
    generated = folder / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "numbers.tex").write_text(numbers_tex(numbers), encoding="utf-8")
    (generated / "verdicts.tex").write_text(verdict_table(summary), encoding="utf-8")
    (generated / "mass_regions.tex").write_text(mass_table(numbers), encoding="utf-8")
    effects = json.loads((results / "sensitivity/effects.json").read_text(encoding="utf-8"))
    outcomes = claim_outcomes(rival_tables[1]) if rival_tables else {}
    write_static(folder, effects, outcomes)
    _draw(cfg, results, tables, results / "comparison" / "figures")
    pdf = compile_pdf(folder, results / "comparison")
    log.success("Comparison document: {}", pdf)
    return pdf
