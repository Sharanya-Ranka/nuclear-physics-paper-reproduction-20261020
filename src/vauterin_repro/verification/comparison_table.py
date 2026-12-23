"""At-a-glance comparison table: for every check, which figures to compare and by how much
the values differ.

Written by ``vrepro verify`` next to the report:
* ``comparison_table.csv`` / ``.md``      one row per check, with figure files;
* ``comparison_values.tex``               LaTeX table of values (for the notes in ``docs/``);
* ``comparison_files.tex``                LaTeX table: paper figure -> our figure -> overlay.

Figure paths are relative to the project root: paper figures under ``reference/``, ours under
``results/<profile>/``.
"""

import re
from pathlib import Path

import pandas as pd

_PEAK = re.compile(r"peak ([\d.]+)(?: mb)?(?: @ ([\d.]+) MeV)?")
_RANGE = re.compile(r"([\d.]+)-([\d.]+) MeV")

# figure id -> (title, paper image, our image, comparison image); {p} = profile results dir
FIGURES: dict[str, tuple[str, str, str, str]] = {
    "fig01": (
        "Fig. 1: RMSE between evaluated libraries",
        "reference/paper_figures/fig01_rmse_libraries.png",
        "not reproduced (evaluated libraries)",
        "",
    ),
    "fig02": (
        "Fig. 2: max. cross section, ENDF/JENDL",
        "reference/paper_figures/fig02_endf_chart.png",
        "not reproduced (evaluated libraries)",
        "",
    ),
    "fig05": (
        "Fig. 5: V-51 loss components",
        "reference/paper_figures/fig05_losses_V-51.png",
        "{p}/pinn/figures/fig05_losses_V-51.png",
        "{p}/verification/figures/overlay_fig05_losses.png",
    ),
    "fig06": (
        "Fig. 6: V-51 with/without constraints",
        "reference/paper_figures/fig06_constraints_V-51.png",
        "{p}/pinn/figures/fig06_constraints_V-51.png",
        "{p}/verification/figures/overlay_fig06_constraints.png",
    ),
    "fig07": (
        "Fig. 7: fit quality vs A",
        "reference/paper_figures/fig07_rmse_vs_A.png",
        "{p}/pinn/figures/fig07_metrics_histograms.png",
        "{p}/verification/figures/overlay_fig07_metrics.png",
    ),
    "fig08": (
        "Fig. 8: isotope split",
        "reference/paper_figures/fig08_isotope_split.png",
        "{p}/gbdt/figures/fig08_isotope_split.png",
        "{p}/verification/figures/side_fig08_isotope_split.png",
    ),
    "fig09": (
        "Fig. 9: learning curve",
        "reference/paper_figures/fig09_learning_curve.png",
        "{p}/gbdt/figures/fig09_learning_curve.png",
        "{p}/verification/figures/overlay_fig09_learning.png",
    ),
    "fig10": (
        "Fig. 10: validation scatter",
        "reference/paper_figures/fig10_validation_scatter.png",
        "{p}/gbdt/figures/fig10_validation_scatter.png",
        "{p}/verification/figures/side_fig10_validation_scatter.png",
    ),
    "fig11": (
        "Fig. 11: SHAP summary",
        "reference/paper_figures/fig11_shap_summary.png",
        "{p}/gbdt/figures/fig11_shap_summary.png",
        "{p}/verification/figures/side_fig11_shap_summary.png",
    ),
}
_PRED_FIG = {"fig12": "fig12_with_data", "fig13": "fig13_yttrium", "fig14": "fig14_uranium",
             "fig15": "fig15_actinides", "fig16": "fig16_exotic"}  # fmt: skip
_LABEL_FIG = {"Sc-45": "fig12", "Mn-55": "fig12", "Cu-65": "fig12", "Pb-208": "fig12",
              "Pa-231": "fig15", "Rb-94": "fig16", "I-137": "fig16"}  # fmt: skip


def _figure_of(check: str) -> tuple[str, str, str, str]:
    """(figure title, paper image, our image, comparison image) for a check name."""
    m = re.match(r"(fig\d\d)_([A-Za-z]+-\d+) (curve|prediction)", check)
    if m:
        fig, label, kind = m.groups()
        name = f"{fig}_{label}"
        if kind == "curve":  # PINN fit, Figs. 3-4
            return (f"Fig. {int(fig[3:])}: PINN fit {label}", f"reference/paper_figures/{name}.png",
                    f"{{p}}/pinn/figures/{name}.png", f"{{p}}/verification/figures/overlay_{name}.png")  # fmt: skip
        return (f"Fig. {int(fig[3:])}: prediction {label}", f"reference/paper_figures/{name}.png",
                f"{{p}}/gbdt/figures/{_PRED_FIG[fig]}.png",
                f"{{p}}/verification/figures/predictions/overlay_{name}.png")  # fmt: skip
    m = re.match(r"([A-Za-z]+-\d+) GDR peak position", check)
    if m:
        label = m.group(1)
        fig = _LABEL_FIG.get(label, "fig12")
        name = f"{fig}_{label}"
        return (f"Text, Sec. 4.4 ({label})", f"reference/paper_figures/{name}.png",
                f"{{p}}/gbdt/figures/{_PRED_FIG[fig]}.png",
                f"{{p}}/verification/figures/predictions/overlay_{name}.png")  # fmt: skip
    for key, words in (("fig05", "Fig. 5"), ("fig06", "Fig. 6"), ("fig08", "Fig. 8"),
                       ("fig09", "Fig. 9"), ("fig11", "SHAP")):  # fmt: skip
        if words in check:
            return FIGURES[key]
    if "fitted isotopes" in check:
        return FIGURES["fig08"]
    if "share of fits" in check or "median RMSE" in check:
        return FIGURES["fig07"]
    return ("", "", "", "")


def _number(value: object) -> float | None:
    try:
        return float(str(value))
    except ValueError:
        return None


def _difference(paper: object, ours: object, note: str) -> str:
    """Human-readable difference between the paper's and our value."""
    p_peak, o_peak = _PEAK.search(str(paper)), _PEAK.search(str(ours))
    if p_peak and o_peak:
        parts = []
        if "rel. RMSE" in note:
            parts.append(f"curve {note.replace('rel. RMSE ', '')}")
        pv, ov = float(p_peak.group(1)), float(o_peak.group(1))
        parts.append(f"peak {(ov - pv) / pv:+.0%}")
        if p_peak.group(2) and o_peak.group(2):
            parts.append(f"E {float(o_peak.group(2)) - float(p_peak.group(2)):+.1f} MeV")
        return ", ".join(parts)
    rng = _RANGE.search(str(paper))
    o_val = _number(str(ours).replace(" MeV", ""))
    if rng and o_val is not None:
        lo, hi = float(rng.group(1)), float(rng.group(2))
        if lo <= o_val <= hi:
            return "inside range"
        return f"{o_val - hi:+.1f} MeV outside" if o_val > hi else f"{o_val - lo:+.1f} MeV outside"
    pv, ov = _number(paper), _number(ours)
    if pv is not None and ov is not None and pv != 0:
        return f"{ov - pv:+.4g} ({(ov - pv) / abs(pv):+.0%})"
    return "-"


def _quantity(check: str) -> str:
    """Drop the figure prefix that the Figure column already shows."""
    check = re.sub(r"^fig\d\d_[A-Za-z]+-\d+ curve$", "PINN curve", check)
    check = re.sub(r"^fig\d\d_[A-Za-z]+-\d+ prediction$", "GBDT prediction", check)
    check = re.sub(r"^[A-Za-z]+-\d+ GDR peak position$", "GDR peak energy (text claim)", check)
    return re.sub(r"^Fig\. \d+ ", "", check)


def build(summary: pd.DataFrame, results_dir: str) -> pd.DataFrame:
    """Add figure files and the difference to every summary row; add visual-only rows."""
    rows = []
    for row in summary.itertuples(index=False):
        title, p_img, o_img, cmp_img = _figure_of(row.check)
        rows.append({
            "figure": title or row.section, "quantity": _quantity(row.check), "paper": row.paper,
            "reproduction": row.reproduction, "difference": _difference(row.paper, row.reproduction, str(row.note or "")),
            "verdict": row.verdict, "paper_image": p_img, "our_image": o_img.format(p=results_dir),
            "comparison_image": cmp_img.format(p=results_dir),
        })  # fmt: skip
    for key in ("fig01", "fig02", "fig10"):  # figures compared by eye only
        title, p_img, o_img, cmp_img = FIGURES[key]
        rows.append({
            "figure": title, "quantity": "visual comparison only", "paper": "-", "reproduction": "-",
            "difference": "-", "verdict": "not reproduced" if "not reproduced" in o_img else "visual",
            "paper_image": p_img, "our_image": o_img.format(p=results_dir), "comparison_image": cmp_img.format(p=results_dir),
        })  # fmt: skip
    table = pd.DataFrame(rows)
    order = table["figure"].str.extract(r"Fig\. (\d+)")[0].astype(float).fillna(99)
    return (
        table.assign(_o=order)
        .sort_values(["_o"], kind="stable")
        .drop(columns="_o")
        .reset_index(drop=True)
    )


_TEX = [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
        ("R²", "$R^2$"), ("±", r"$\pm$"), ("≈", r"$\approx$"), ("~", r"$\sim$"), ("→", r"$\to$"),
        ("<", r"$<$"), (">", r"$>$"), ("|", r"$|$")]  # fmt: skip


def _tex(value: object) -> str:
    text = str(value)
    for a, b in _TEX:
        text = text.replace(a, b)
    return text


_VERDICT_COLOUR = {"close": "ForestGreen", "moderate": "BurntOrange", "different": "BrickRed"}


def write(table: pd.DataFrame, out: Path) -> None:
    """CSV, Markdown and the two LaTeX tables."""
    table.to_csv(out / "comparison_table.csv", index=False)
    md = ["| Figure | Quantity | Paper | Reproduction | Difference | Verdict | Compare (paper / ours / overlay) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in table.itertuples(index=False):
        files = " / ".join(f"`{f}`" for f in (r.paper_image, r.our_image, r.comparison_image) if f)
        md.append(
            f"| {r.figure} | {r.quantity} | {r.paper} | {r.reproduction} | {r.difference} | **{r.verdict}** | {files} |"
        )
    (out / "comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    values = [r"\begin{longtable}{*{6}{>{\raggedright\arraybackslash}p{2.45cm}}}",
              r"\toprule Figure & Quantity & Paper & Reproduction & Difference & Verdict \\ \midrule \endhead"]  # fmt: skip
    for r in table.itertuples(index=False):
        colour = _VERDICT_COLOUR.get(r.verdict)
        verdict = (
            rf"\textcolor{{{colour}}}{{\textbf{{{r.verdict}}}}}" if colour else _tex(r.verdict)
        )
        values.append(" & ".join(_tex(v) for v in (r.figure, r.quantity, r.paper, r.reproduction, r.difference))
                      + f" & {verdict} \\\\")  # fmt: skip
    values += [r"\bottomrule", r"\end{longtable}"]
    (out / "comparison_values.tex").write_text("\n".join(values) + "\n", encoding="utf-8")

    figs = table.drop_duplicates("paper_image")
    files = [r"\begin{longtable}{>{\raggedright\arraybackslash}p{2.9cm}*{3}{>{\raggedright\arraybackslash}p{4.25cm}}}",
             r"\toprule Figure & Paper image & Our image & Comparison image \\ \midrule \endhead"]  # fmt: skip
    for r in figs.itertuples(index=False):
        if not r.paper_image:
            continue
        cells = [_tex(r.figure)] + [
            r"\texttt{" + _tex(f).replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}") + "}" if f and "not reproduced" not in f else _tex(f or "-")
            for f in (r.paper_image, r.our_image, r.comparison_image)
        ]  # fmt: skip
        files.append(" & ".join(cells) + r" \\")
    files += [r"\bottomrule", r"\end{longtable}"]
    (out / "comparison_files.tex").write_text("\n".join(files) + "\n", encoding="utf-8")
