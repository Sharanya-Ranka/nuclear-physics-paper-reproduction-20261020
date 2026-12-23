"""Verification report: how close is the reproduction to the paper?

``vrepro verify`` writes ``results/<profile>/verification/``:
* ``report.md``           the report (tables + figures), readable on GitHub or any viewer;
* ``summary.csv``         every comparison as one row (check, paper, ours, verdict);
* ``figures/*.png``       overlays (our curve on the paper's digitised curve) and
                          side-by-side images (paper figure | reproduced figure).

Curve comparisons use the digitised paper curves (``reference/digitized``). For a curve,
``rel. RMSE`` is the RMS difference between our curve and the paper's on the energies
where both exist, divided by the paper curve's maximum. Verdicts:
    close      rel. RMSE <= 10 %
    moderate   rel. RMSE <= 25 %
    different  rel. RMSE  > 25 %
Text claims (e.g. "a GDR centered around 13.5 MeV") are checked as ranges.
Every stage is optional: sections whose inputs are missing say so instead of failing.
"""

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger as log
from PIL import Image

from vauterin_repro.config.app_config import AppConfig
from vauterin_repro.utils.plotting import DATA_COLOR, apply_style, save
from vauterin_repro.verification import comparison_table, paper_reference as ref
from vauterin_repro.verification.marker_bias import digitise_own, median_of_blobs
from vauterin_repro.verification.paper_figures import extract_paper_figures
from vauterin_repro.verification.prediction_scores import HEADLINE, score_curves

CLOSE, MODERATE = 0.10, 0.25


@dataclass
class Report:
    """Markdown being assembled, plus the summary rows."""

    out: Path
    lines: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)

    def md(self, *text: str) -> None:
        """Append markdown lines."""
        self.lines.extend(text)

    def image(self, path: Path, caption: str) -> None:
        """Embed an image (path relative to the report)."""
        self.md(f"![{caption}]({path.relative_to(self.out).as_posix()})", f"*{caption}*", "")

    def check(
        self, section: str, check: str, paper: object, ours: object, verdict: str, note: str = ""
    ) -> None:
        """Record one comparison."""
        self.rows.append(
            {
                "section": section,
                "check": check,
                "paper": paper,
                "reproduction": ours,
                "verdict": verdict,
                "note": note,
            }
        )


def _scalar_verdict(ours: float, paper: float) -> str:
    """Single numbers (a final loss, a final RMSE): relative difference <= 25 % is close,
    <= 60 % moderate. Wider than for curves because these numbers are noisier.
    """
    rel = abs(ours - paper) / max(abs(paper), 1e-12)
    return "close" if rel <= 0.25 else ("moderate" if rel <= 0.6 else "different")


def _verdict(rel: float) -> str:
    if not np.isfinite(rel):
        return "n/a"
    return "close" if rel <= CLOSE else ("moderate" if rel <= MODERATE else "different")


def _fmt(value: object, digits: int = 3) -> str:
    if isinstance(value, float):
        return "n/a" if not np.isfinite(value) else f"{value:.{digits}g}"
    return str(value)


def _table(frame: pd.DataFrame) -> list[str]:
    """DataFrame -> markdown table lines."""
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return [*lines, ""]


def compare_curves(
    ours_x: np.ndarray, ours_y: np.ndarray, paper: pd.DataFrame
) -> dict[str, float]:
    """RMSE of our curve against the digitised paper curve, and both peaks."""
    paper = paper.sort_values("x")
    lo, hi = max(paper["x"].min(), ours_x.min()), min(paper["x"].max(), ours_x.max())
    px = paper["x"].to_numpy()
    inside = (px >= lo) & (px <= hi)
    ours_at = np.interp(px[inside], ours_x, ours_y)
    diff = ours_at - paper["y"].to_numpy()[inside]
    paper_peak = float(paper["y"].max())
    rmse = float(np.sqrt(np.mean(diff**2))) if inside.any() else float("nan")
    i_ours = int(np.argmax(ours_y))
    return {
        "rmse": rmse,
        "rel_rmse": rmse / paper_peak if paper_peak > 0 else float("nan"),
        "paper_peak": paper_peak,
        "paper_peak_e": float(paper["x"].iloc[int(np.argmax(paper["y"].to_numpy()))]),
        "ours_peak": float(ours_y[i_ours]),
        "ours_peak_e": float(ours_x[i_ours]),
    }


def _side_by_side(paper_png: Path, ours_png: Path, out_png: Path, title: str) -> Path | None:
    if not (paper_png.is_file() and ours_png.is_file()):
        return None
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, path, name in ((axes[0], paper_png, "paper"), (axes[1], ours_png, "reproduction")):
        ax.imshow(Image.open(path))
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title)
    return save(fig, out_png)


def _overlay(
    label: str,
    ours: pd.DataFrame,
    paper: pd.DataFrame,
    points: pd.DataFrame,
    out_png: Path,
    what: str,
    band: pd.DataFrame | None = None,
) -> Path:
    """Our curve (red) on top of the paper's digitised curve (black dashed) and the data."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    data = points[points["label"] == label]
    if len(data):
        ax.scatter(
            data["energy_mev"],
            data["sigma_mb"],
            s=7,
            alpha=0.25,
            color=DATA_COLOR,
            label="EXFOR data",
        )
    if band is not None and "ci_low" in band:
        ax.fill_between(
            band["energy_mev"],
            band["ci_low"],
            band["ci_high"],
            color="red",
            alpha=0.15,
            label="our CI",
        )
    ax.plot(paper["x"], paper["y"], "k--", lw=1.6, label=f"paper {what} (digitised)")
    ax.plot(ours["x"], ours["y"], color="red", lw=1.6, label=f"our {what}")
    ax.set_xlim(0, 30)
    ax.set_xlabel("Energy (MeV)")
    ax.set_ylabel(r"$\sigma_{\gamma,n}$ (mb)")
    ax.set_title(label)
    ax.legend(fontsize=8, loc="upper right")
    return save(fig, out_png)


# ---------------------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------------------


def _data_section(rep: Report, cfg: AppConfig) -> None:
    paths = cfg.data.paths
    rep.md("## 1. Data (EXFOR selection)", "")
    iso_path = paths.processed / "isotopes.csv"
    if not iso_path.is_file():
        rep.md("*Not available: run `vrepro build`.*", "")
        return
    iso = pd.read_csv(iso_path)
    ours = {
        (int(z), int(a - z))
        for z, a in iso.loc[iso["qualifies"], ["z", "a"]].itertuples(index=False)
    }
    markers = [ref.digitized(paths.reference, "fig08_isotope_split", s) for s in ref.FIG8_SUBSETS]
    if all(m is not None for m in markers):
        paper = pd.concat(markers)  # type: ignore[arg-type]
        single = paper[paper["n_markers"] == 1]
        pset = {(round(x), round(y)) for x, y in zip(single["x"], single["y"], strict=True)}
        found = len(pset & ours)
        est_total = int(paper["n_markers"].sum())
        rep.md(
            "The paper's Fig. 8 shows every PINN-fitted isotope as a marker at (Z, N). "
            "Isolated markers were digitised and rounded to integers.",
            "",
            f"* isolated paper markers that are also in our qualifying set: **{found} / {len(pset)}**",
            f"* isotopes qualifying for a PINN fit here: **{len(ours)}**; paper (marker area, a lower "
            f"bound because markers overlap): **~{est_total}**",
            f"* paper markers missing here: {sorted(pset - ours)}",
            "",
        )
        recall = found / len(pset) if pset else float("nan")
        rep.check(
            "data",
            "Fig. 8 isotopes recovered",
            len(pset),
            found,
            "close" if recall >= 0.9 else "moderate",
        )
        rep.check(
            "data", "number of fitted isotopes", f"~{est_total} (lower bound)", len(ours), "info"
        )
    rep.md("Data clouds of the showcase isotopes are visible in the PINN overlays below.", "")


def _pinn_section(rep: Report, cfg: AppConfig, figs: Path) -> None:
    paths = cfg.data.paths
    rep.md("## 2. PINN fits (paper Section 3)", "")
    pinn_dir = paths.results / "pinn"
    curves_path = pinn_dir / "pinn_curves.parquet"
    if not curves_path.is_file():
        rep.md("*Not available: run `vrepro pinn`.*", "")
        return
    curves = pd.read_parquet(curves_path)
    metrics = pd.read_csv(pinn_dir / "pinn_metrics.csv")
    points = pd.read_parquet(paths.processed / "exfor_points.parquet")

    # ---- Figs. 3 and 4 ------------------------------------------------------------------
    rep.md("### Figs. 3 and 4: PINN fits of Ni-60, Pb-208, Si-30, U-233", "")
    rows = []
    for figure in ("fig03_Ni-60", "fig03_Pb-208", "fig04_Si-30", "fig04_U-233"):
        curve_name, label = ref.CURVE_FIGURES[figure]
        paper = ref.digitized(paths.reference, figure, curve_name)
        mine = curves[curves["label"] == label]
        if paper is None or mine.empty:
            rep.md(f"* {label}: missing ({'no paper curve' if paper is None else 'not fitted'})")
            continue
        m = compare_curves(mine["energy_mev"].to_numpy(), mine["sigma_mb"].to_numpy(), paper)
        rows.append(
            {
                "isotope": label,
                **{k: round(v, 3) for k, v in m.items()},
                "verdict": _verdict(m["rel_rmse"]),
            }
        )
        rep.check("PINN", f"{figure} curve", f"peak {m['paper_peak']:.1f} mb @ {m['paper_peak_e']:.1f} MeV",
                  f"peak {m['ours_peak']:.1f} mb @ {m['ours_peak_e']:.1f} MeV", _verdict(m["rel_rmse"]),
                  f"rel. RMSE {m['rel_rmse']:.1%}")  # fmt: skip
        png = _overlay(label, mine.rename(columns={"energy_mev": "x", "sigma_mb": "y"}), paper, points,
                       figs / f"overlay_{figure}.png", "PINN fit")  # fmt: skip
        rep.image(png, f"{label}: our PINN fit (red) vs the paper's (black dashed)")
    if rows:
        rep.md(*_table(pd.DataFrame(rows)))

    # ---- Fig. 5 -------------------------------------------------------------------------
    rep.md("### Fig. 5: loss components of V-51", "")
    hist = pd.read_parquet(pinn_dir / "pinn_loss_histories.parquet")
    hist = hist[hist["label"] == cfg.model.showcase.pinn_loss_example]
    names = {"data": "data", "lorentz": "lorentz", "mono": "mono", "threshold": "threshold"}
    paper_curves = {k: ref.digitized(paths.reference, "fig05_losses_V-51", k) for k in names}
    if len(hist) and all(v is not None for v in paper_curves.values()):
        apply_style()
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        colours = {"data": "red", "lorentz": "blue", "mono": "green", "threshold": "orange"}
        table = []
        for key, paper in paper_curves.items():
            ax.plot(hist["epoch"], hist[key], color=colours[key], lw=1.4, label=f"ours: {key}")
            ax.plot(
                paper["x"], paper["y"], color=colours[key], lw=1.4, ls="--", label=f"paper: {key}"
            )
            for epoch in (0, 100, 500, 1000, 2000, 3999):
                p_val = float(np.interp(epoch, paper["x"], paper["y"]))
                table.append({"component": key, "epoch": epoch, "paper": round(p_val, 4),
                              "ours": round(float(hist[key].iloc[min(epoch, len(hist) - 1)]), 4)})  # fmt: skip
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (unweighted)")
        ax.legend(fontsize=7, ncol=2)
        png = save(fig, figs / "overlay_fig05_losses.png")
        rep.image(png, "V-51 loss components: ours (solid) vs paper (dashed)")
        tab = pd.DataFrame(table).pivot_table(
            index="epoch", columns="component", values=["paper", "ours"]
        )
        tab.columns = [f"{b} {a}" for a, b in tab.columns]
        rep.md(*_table(tab.reset_index()))
        for key in ("data", "lorentz"):
            p_end = float(paper_curves[key]["y"].iloc[-1])  # type: ignore[index]
            o_end = float(hist[key].iloc[-1])
            rep.check("PINN", f"Fig. 5 final {key} loss", round(p_end, 4), round(o_end, 4),
                      _scalar_verdict(o_end, p_end))  # fmt: skip

    # ---- Fig. 6 -------------------------------------------------------------------------
    rep.md("### Fig. 6: V-51 with and without constraints", "")
    free_path = pinn_dir / "pinn_unconstrained_curve.parquet"
    p_con = ref.digitized(paths.reference, "fig06_constraints_V-51", "constrained")
    p_raw = ref.digitized(paths.reference, "fig06_constraints_V-51", "raw")
    v51 = curves[curves["label"] == cfg.model.showcase.pinn_loss_example]
    if free_path.is_file() and p_con is not None and p_raw is not None and len(v51):
        free = pd.read_parquet(free_path)
        apply_style()
        fig, ax = plt.subplots(figsize=(7, 4.4))
        data = points[points["label"] == cfg.model.showcase.pinn_loss_example]
        ax.scatter(data["energy_mev"], data["sigma_mb"], s=7, alpha=0.25, color=DATA_COLOR)
        ax.plot(
            p_con["x"], p_con["y"], color="darkorange", ls="--", lw=1.5, label="paper: constrained"
        )
        ax.plot(p_raw["x"], p_raw["y"], color="k", ls="--", lw=1.2, label="paper: raw")
        ax.plot(
            v51["energy_mev"],
            v51["sigma_mb"],
            color="darkorange",
            lw=1.6,
            label="ours: constrained",
        )
        ax.plot(free["energy_mev"], free["sigma_mb"], color="red", lw=1.4, label="ours: data only")
        ax.set_xlim(0, 30)
        ax.legend(fontsize=8)
        png = save(fig, figs / "overlay_fig06_constraints.png")
        rep.image(png, "V-51: constrained and unconstrained fits, ours vs the paper's")
        for name, paper, mine in (("constrained", p_con, v51), ("raw", p_raw, free)):
            m = compare_curves(mine["energy_mev"].to_numpy(), mine["sigma_mb"].to_numpy(), paper)
            rep.check("PINN", f"Fig. 6 {name} curve", f"peak {m['paper_peak']:.1f}", f"peak {m['ours_peak']:.1f}",
                      _verdict(m["rel_rmse"]), f"rel. RMSE {m['rel_rmse']:.1%}")  # fmt: skip

    # ---- Fig. 7 -------------------------------------------------------------------------
    rep.md("### Fig. 7: fit quality over all isotopes", "")
    share_rmse = float((metrics["rmse_mb"] < ref.PINN_RMSE_THRESHOLD_MB).mean())
    share_r2 = float((metrics["r2"] > ref.PINN_R2_THRESHOLD).mean())
    p_rmse = ref.digitized(paths.reference, "fig07_rmse_vs_A", "pinn")
    rep.md(
        '* paper: "The majority of fits achieve RMSE below 50 mb and R² scores above 0.95"',
        f"* ours: {share_rmse:.0%} of fits have RMSE < 50 mb, {share_r2:.0%} have R² > 0.95 "
        f"(median RMSE {metrics['rmse_mb'].median():.1f} mb, median R² {metrics['r2'].median():.3f})",
        "",
    )
    rep.check("PINN", "share of fits with RMSE < 50 mb", "majority", f"{share_rmse:.0%}",
              "close" if share_rmse > 0.5 else "different")  # fmt: skip
    rep.check("PINN", "share of fits with R² > 0.95", "majority", f"{share_r2:.0%}",
              "close" if share_r2 > 0.5 else "different")  # fmt: skip
    if p_rmse is not None:
        apply_style()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        ax1.scatter(
            p_rmse["x"], p_rmse["y"], s=14, color="k", marker="x", label="paper (digitised)"
        )
        ax1.scatter(metrics["a"], metrics["rmse_mb"], s=12, color="red", alpha=0.7, label="ours")
        ax1.set_xlabel("Nucleon number A")
        ax1.set_ylabel("RMSE (mb)")
        ax1.legend()
        p_lnr2 = ref.digitized(paths.reference, "fig07_ln_r2_vs_A", "pinn")
        if p_lnr2 is not None:
            ax2.scatter(
                p_lnr2["x"], p_lnr2["y"], s=14, color="k", marker="x", label="paper (digitised)"
            )
        pos = metrics[metrics["r2"] > 0]
        ax2.scatter(
            pos["a"], np.abs(np.log(pos["r2"])), s=12, color="red", alpha=0.7, label="ours"
        )
        ax2.set_xlabel("Nucleon number A")
        ax2.set_ylabel(r"$|\ln(R^2)|$")
        ax2.legend()
        png = save(fig, figs / "overlay_fig07_metrics.png")
        rep.image(png, "PINN fit quality versus A: ours (red) vs the paper (black)")
        own = digitise_own(
            metrics["a"].to_numpy(), metrics["rmse_mb"].to_numpy(), figs / "digitised"
        )
        paper_median, our_median = median_of_blobs(p_rmse), median_of_blobs(own)
        rep.md(
            "Markers overlap at small RMSE, so both figures are digitised in the same way and "
            f"each blob counts as often as it has markers: paper **{paper_median:.1f} mb**, ours "
            f"**{our_median:.1f} mb** (true median of ours: {metrics['rmse_mb'].median():.1f} mb).",
            "",
        )
        rep.check("PINN", "median RMSE over isotopes (mb)", round(paper_median, 1),
                  round(our_median, 1), _scalar_verdict(our_median, paper_median),
                  "both read from equally drawn figures, blobs weighted by marker count")  # fmt: skip


def _gbdt_section(rep: Report, cfg: AppConfig, figs: Path) -> None:
    paths = cfg.data.paths
    rep.md("## 3. GBDT (paper Section 4)", "")
    gdir = paths.results / "gbdt"
    if not (gdir / "gbdt_showcase_predictions.csv").is_file():
        rep.md("*Not available: run `vrepro gbdt`.*", "")
        return
    showcase = pd.read_csv(gdir / "gbdt_showcase_predictions.csv")
    learning = pd.read_csv(gdir / "gbdt_learning_curves.csv")
    metrics = pd.read_csv(gdir / "gbdt_metrics.csv")
    shap = pd.read_csv(gdir / "gbdt_shap_ranking.csv")
    points = pd.read_parquet(paths.processed / "exfor_points.parquet")

    # ---- Fig. 9 -------------------------------------------------------------------------
    rep.md("### Fig. 9: learning curve", "")
    p_tr = ref.digitized(paths.reference, "fig09_learning_curve", "train")
    p_va = ref.digitized(paths.reference, "fig09_learning_curve", "validation")
    if p_tr is not None and p_va is not None:
        apply_style()
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.plot(p_tr["x"], p_tr["y"], "r--", label="paper train")
        ax.plot(p_va["x"], p_va["y"], "b--", label="paper validation")
        ax.plot(learning["round"], learning["train"], "r", label="ours train")
        if "validation" in learning:
            ax.plot(learning["round"], learning["validation"], "b", label="ours validation")
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("RMSE (mb)")
        ax.legend()
        png = save(fig, figs / "overlay_fig09_learning.png")
        rep.image(png, "Learning curves: ours (solid) vs paper (dashed)")
        for name, paper, col in (("train", p_tr, "train"), ("validation", p_va, "validation")):
            if col in learning:
                p_end, o_end = float(paper["y"].iloc[-1]), float(learning[col].iloc[-1])
                rep.check("GBDT", f"Fig. 9 final {name} RMSE (mb)", round(p_end, 1), round(o_end, 1),
                          _scalar_verdict(o_end, p_end))  # fmt: skip
        rep.check("GBDT", "Fig. 9 initial train RMSE (mb)", round(float(p_tr["y"].iloc[0]), 1),
                  round(float(learning["train"].iloc[0]), 1), "info",
                  "≈ standard deviation of the targets")  # fmt: skip
    rep.md(*_table(metrics))

    # ---- Figs. 8, 10, 11: side by side ----------------------------------------------------
    rep.md("### Figs. 8, 10, 11: split, validation scatter, SHAP", "")
    pairs = (
        ("fig08_isotope_split", "fig08_isotope_split"),
        ("fig10_validation_scatter", "fig10_validation_scatter"),
        ("fig11_shap_summary", "fig11_shap_summary"),
    )
    for paper_name, ours_name in pairs:
        png = _side_by_side(paths.reference / "paper_figures" / f"{paper_name}.png",
                            gdir / "figures" / f"{ours_name}.png", figs / f"side_{paper_name}.png", paper_name)  # fmt: skip
        if png:
            rep.image(png, f"{paper_name}: paper (left) and reproduction (right)")
    top = list(shap["feature"].head(10))
    ranks = {f: (top.index(f) + 1 if f in top else ">10") for f in ref.SHAP_ORDER_TEXT}
    rep.md(
        "SHAP: the text ranks ERG first, then Radius, A and Z, then S2n, Sp and Sn.",
        f"Our top 10: {', '.join(top)}.",
        "Ranks of the text's features in ours: "
        + ", ".join(f"{k}: {v}" for k, v in ranks.items()),
        "",
    )
    rep.check("GBDT", "SHAP: most important feature", "ERG", top[0] if top else "n/a",
              "close" if top and top[0] == "ERG" else "different")  # fmt: skip

    # ---- Figs. 12-16 -----------------------------------------------------------------------
    rep.md(
        "### Figs. 12-16: predictions",
        "",
        "The headline curve is the median of the retrainings that never saw the isotope. The "
        "single main model is listed too; where the isotope was in its training or validation "
        "set, that curve is not a prediction.",
        "",
    )
    figures = {
        label: figure
        for figure, (_, label) in ref.CURVE_FIGURES.items()
        if figure.startswith(("fig12", "fig13", "fig14", "fig15", "fig16"))
    }
    paper_curves = {
        label: ref.digitized(paths.reference, figure, "prediction")
        for label, figure in figures.items()
    }
    paper_curves = {k: v for k, v in paper_curves.items() if v is not None}
    split = pd.read_csv(gdir / "gbdt_isotope_split.csv")
    scored = score_curves(showcase, split, paper_curves, compare_curves)
    scored.to_csv(rep.out / "prediction_scores.csv", index=False)
    by_curve = {name: part.set_index("label") for name, part in scored.groupby("curve")}
    headline = by_curve.get(HEADLINE, by_curve["main"])
    rows = []
    for label, m in headline.iterrows():
        figure, main = figures[label], by_curve["main"].loc[label]
        rows.append({"figure": figure, "isotope": label, "paper peak (mb)": round(m["paper_peak"], 1),
                     "paper peak E": round(m["paper_peak_e"], 1), "held-out peak (mb)": round(m["ours_peak"], 1),
                     "held-out peak E": round(m["ours_peak_e"], 1), "held-out rel. RMSE": f"{m['rel_rmse']:.0%}",
                     "verdict": _verdict(m["rel_rmse"]), "main model peak (mb)": round(main["ours_peak"], 1),
                     "main rel. RMSE": f"{main['rel_rmse']:.0%}", "isotope in main model": m["status"]})  # fmt: skip
        rep.check("GBDT", f"{figure} prediction", f"peak {m['paper_peak']:.0f} mb @ {m['paper_peak_e']:.1f} MeV",
                  f"peak {m['ours_peak']:.0f} mb @ {m['ours_peak_e']:.1f} MeV", _verdict(m["rel_rmse"]),
                  f"rel. RMSE {m['rel_rmse']:.1%}; main model ({m['status']}) {main['rel_rmse']:.1%}")  # fmt: skip
        mine = showcase[showcase["label"] == label]
        column = "ci_median" if HEADLINE in by_curve else "main"
        _overlay(label, mine.rename(columns={"energy_mev": "x", column: "y"}), paper_curves[label], points,
                 figs / "predictions" / f"overlay_{figure}.png", "held-out prediction", band=mine)  # fmt: skip
    if rows:
        rep.md(*_table(pd.DataFrame(rows)))
        grid = _grid(
            [figs / "predictions" / f"overlay_{r['figure']}.png" for r in rows],
            figs / "overlay_predictions_all.png",
        )
        rep.image(
            grid, "All prediction overlays: ours (red, with CI band) vs the paper (black dashed)"
        )

    rep.md("### Text claims about the predicted GDR peaks", "")
    claim_rows = []
    for claim in ref.PEAK_CLAIMS:
        mine = showcase[showcase["label"] == claim.label]
        if mine.empty:
            continue
        column = "ci_median" if HEADLINE in by_curve else "main"
        e_peak = float(mine["energy_mev"].iloc[int(np.argmax(mine[column].to_numpy()))])
        ok = claim.e_low - 0.5 <= e_peak <= claim.e_high + 0.5
        claim_rows.append({"isotope": claim.label, "paper (line)": f"\"{claim.quote}\" ({claim.line})",
                           "our peak (MeV)": e_peak, "verdict": "close" if ok else "different"})  # fmt: skip
        rep.check("GBDT", f"{claim.label} GDR peak position", f"{claim.e_low:g}-{claim.e_high:g} MeV",
                  f"{e_peak:.1f} MeV", "close" if ok else "different", "±0.5 MeV tolerance")  # fmt: skip
    if claim_rows:
        rep.md(*_table(pd.DataFrame(claim_rows)))


def _grid(paths: list[Path], out: Path, ncols: int = 4) -> Path:
    images = [Image.open(p) for p in paths if p.is_file()]
    w, h = images[0].size
    nrows = int(np.ceil(len(images) / ncols))
    sheet = Image.new("RGB", (ncols * w, nrows * h), "white")
    for i, im in enumerate(images):
        sheet.paste(im.resize((w, h)), ((i % ncols) * w, (i // ncols) * h))
    sheet.save(out)
    return out


def build_report(cfg: AppConfig) -> Path:
    """Write the verification report and return its path."""
    paths = cfg.data.paths
    out = paths.results / "verification"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    extract_paper_figures(paths.paper_pdf, paths.reference / "paper_figures")
    rep = Report(out=out)
    rep.md(
        "# Verification against Besnard-Vauterin et al. (2025)",
        "",
        f"Selection profile: **{cfg.data.selection.profile.value}**. "
        "How the comparisons work: see the docstring of `verification/report.py` and README.",
        "",
    )
    _data_section(rep, cfg)
    _pinn_section(rep, cfg, figs)
    _gbdt_section(rep, cfg, figs)
    summary = pd.DataFrame(rep.rows)
    if len(summary):
        counts = summary["verdict"].value_counts().to_dict()
        rep.lines[3:3] = [
            "## Summary",
            "",
            "Verdict counts: " + ", ".join(f"**{k}** {v}" for k, v in counts.items()),
            "",
            *_table(summary),
        ]
        summary.to_csv(out / "summary.csv", index=False)
        table = comparison_table.build(summary, paths.results.as_posix())
        comparison_table.write(table, out)
        rep.lines[3:3] = [
            "## At a glance: which figures to compare",
            "",
            "Full table with files: `comparison_table.md` (also `.csv`, and LaTeX versions).",
            "",
            *_table(
                table[["figure", "quantity", "paper", "reproduction", "difference", "verdict"]]
            ),
        ]
        log.info("Verification verdicts: {}", counts)
    report = out / "report.md"
    report.write_text("\n".join(rep.lines) + "\n", encoding="utf-8")
    log.success("Verification report: {}", report)
    return report
