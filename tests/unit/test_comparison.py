import json
import re

import pandas as pd
import pytest

from vauterin_repro import comparison as c
from vauterin_repro.experiments import repeats
from vauterin_repro.figures import compare as figures


def frame(rows, columns):
    return pd.DataFrame(rows, columns=columns.split())


def test_score_numbers_are_percentages_with_their_direction():
    scores = frame([("corrected", "element", 50, 0.1234, 0.1, 0.15, "corrected", "relative_rmse"),
                    ("corrected", "element", 50, 9.0, 8.0, 10.0, "corrected", "chi2_per_point")],
                   "model scheme n_isotopes median low high set metric")  # fmt: skip
    pairs = frame([("corrected", "paper", "element", 50, -0.05, -0.08, -0.02, "yes", "corrected",
                    "relative_rmse")],
                  "model reference scheme n_isotopes difference low high better set metric")  # fmt: skip
    n = c.score_numbers(scores, pairs)
    assert n["corr-element-corrected"] == "12.3"
    assert n["n-element-corrected"] == "50"
    assert n["vs-paper-element-corrected"] == "$-5.0$"
    assert n["vs-paper-element-corrected-range"] == "$-8.0$ to $-2.0$"


def test_reproduction_numbers_count_verdicts_and_lucky_splits():
    summary = frame([("a", "close"), ("b", "close"), ("c", "different"), ("d", "info")],
                    "check verdict")  # fmt: skip
    runs = frame([("baseline", 10.0), ("baseline", 20.0), ("baseline", 30.0), ("other", 1.0)],
                 "variant validation_rmse_mb").assign(pinn_median_rmse_mb=8.94)  # fmt: skip
    n = c.reproduction_numbers(summary, runs, 13.8)
    assert (n["n-close"], n["n-moderate"], n["n-different"], n["n-checks"]) == ("2", "0", "1", "3")
    assert n["fit-error other"] == "8.9"
    assert (n["split-n"], n["split-median"], n["split-as-good"]) == ("3", "20.0", "1")


def test_repeat_numbers_come_from_the_stored_summary():
    stored = json.loads(repeats.SUMMARY.read_text(encoding="utf-8"))
    n = c.repeat_numbers(stored)
    assert n["again-checks-same"] == str(stored["checks_same"])
    low, high = stored["refit_change"]["Am-241"]
    assert n["again-Am-241"] == f"{100 * low:.0f} to {100 * high:.0f}"


def test_curve_change_is_a_share_of_the_stored_peak():
    a = frame([("A", 1.0, 10.0), ("A", 2.0, 40.0), ("B", 1.0, 5.0)], "label energy_mev sigma_mb")
    b = a.assign(sigma_mb=[14.0, 38.0, 5.0])
    assert repeats.largest_change(a, b).to_dict() == {"A": 0.1, "B": 0.0}


def test_a_loss_spike_at_the_last_epoch_is_seen():
    rows = [("calm", e, 1.0) for e in range(50)] + [("spike", e, 1.0) for e in range(49)]
    ratio = repeats.final_loss_ratio(frame([*rows, ("spike", 49, 6.0)], "label epoch data"))
    assert ratio.to_dict() == {"calm": 1.0, "spike": 6.0}


def test_numbers_file_defines_every_name_once():
    text = c.numbers_tex({"b": "2", "a": "1"})
    assert re.findall(r"\\setval\{(\w)\}\{(\d)\}", text) == [("a", "1"), ("b", "2")]


def test_verdict_table_leaves_out_what_has_no_verdict():
    summary = frame([("fig12_Sc-45 prediction", "37 mb @ 18", "32 mb", "different"),
                     ("other", "1", "2", "info")], "check paper reproduction verdict")  # fmt: skip
    text = c.verdict_table(summary)
    assert "Fig. 12 Sc-45 prediction" in text
    assert "other" not in text


def test_band_is_never_negative():
    p = pd.DataFrame({"set": "grid", "split": "showcase", "model": "corrected", "label": "X",
                      "energy_mev": [10.0], "prediction_mb": [5.0], "sd_mb": [4.0],
                      "scale_95": [2.0]})  # fmt: skip
    row = c.corrected_curves(p).iloc[0]
    assert (row["low"], row["high"]) == (0.0, 13.0)


def test_document_with_an_unknown_number_does_not_compile(tmp_path):
    pytest.importorskip("shutil").which("latexmk") or pytest.skip("no LaTeX")
    folder = tmp_path / "doc"
    folder.mkdir()
    head = r"\documentclass{article}\makeatletter\newcommand{\val}[1]{\@ifundefined{val@#1}{\errmessage{unknown number}}{\csname val@#1\endcsname}}\makeatother\begin{document}"
    (folder / "main.tex").write_text(head + r"\val{nothing}\end{document}")
    with pytest.raises(RuntimeError, match="does not compile"):
        c.compile_pdf(folder, tmp_path / "out")


def test_mass_table_is_ordered_by_mass():
    by_mass = frame([("corrected", "element", 3, 0.2, "corrected", "120-169"),
                     ("corrected", "element", 5, 0.1, "corrected", "30-69"),
                     ("corrected", "isotope", 5, 0.9, "corrected", "30-69")],
                    "model scheme n_isotopes median set mass_region")  # fmt: skip
    scores = frame([("corrected", "element", 0.37, "corrected", "ln_rms")], "model scheme median set metric")  # fmt: skip
    pairs = frame([("paper", "element", 0.01, -0.02, 0.04, "not shown", "corrected", "ln_rms")],
                  "reference scheme difference low high better set metric")  # fmt: skip
    importance = frame([("element", "energy", 0.05), ("isotope", "energy", 0.5)], "split group rise")  # fmt: skip
    n = c.detail_numbers(scores, pairs, by_mass, importance)
    assert (n["ln-corr"], n["ln-vs-paper"], n["importance energy"]) == ("0.37", "$+0.010$", "5.0")
    rows = [s for s in c.mass_table(n).splitlines() if "--" in s]
    assert rows[0].startswith("30--69 & 5 & 10.0")
    assert rows[1].startswith("120--169 & 3 & 20.0")


def test_shown_numbers_keep_held_out_and_trained_apart():
    peaks = frame([("Y-89", "held-out", 0.2, 201.3, 104.1), ("Y-89", "main", 0.02, 201.3, 194.2)],
                  "label curve rel_rmse paper_peak ours_peak")  # fmt: skip
    n = c.shown_numbers(peaks)
    assert (n["peak-Y-89-paper"], n["peak-Y-89-held-out"], n["peak-Y-89-main"]) == (
        "201", "104", "194")  # fmt: skip


def test_step_numbers_keep_the_two_metrics_apart():
    columns = "model reference difference low high set metric"
    steps = frame([("- data", "x", 0.011, -0.001, 0.02, "corrected", "relative_rmse"),
                   ("- data", "x", 0.043, 0.016, 0.068, "corrected", "ln_rms"),
                   ("- data", "x", 9.0, 9.0, 9.0, "paper", "ln_rms")], columns)  # fmt: skip
    scores = frame([("- data", 0.12, "corrected", "relative_rmse")], "model median set metric")
    n = c.step_numbers(steps, scores)
    assert (n["step - data"], n["change - data"]) == ("12.0", "$+1.1$")
    assert n["ln-change - data range"] == "$+0.016$ to $+0.068$"


def test_a_difference_that_rounds_to_zero_has_no_sign():
    assert [c._signed(x) for x in (-0.0002, 0.0003, -0.017)] == ["$0.0$", "$0.0$", "$-1.7$"]


LEAD = {"z": 82, "a": 208, "beta2": 0.0, "s_n": 7.368, "s_2n": 14.11}


def test_example_in_the_text_agrees_with_a_calculation_by_hand():
    points = pd.DataFrame({"label": ["Pb-208", "Pb-208", "Pb-207", "Bi-209"]})
    runs = frame([("baseline", 10.0), ("baseline", 30.0)], "variant validation_rmse_mb")
    n = c.example_numbers(points, pd.DataFrame([LEAD]), runs)
    # T = sqrt(8.632 / 20.8) = 0.644; x = 1.89 / T = 2.934; F = 1 - 3.934 exp(-2.934) = 0.791
    assert (n["ex-temperature"], n["ex-second"], n["ex-p1n"]) == ("0.64", "0.79", "0.31")
    assert (n["ex-trk"], n["n-elements"], n["n-points"]) == ("2,980", "2", "4")
    assert (n["split-min"], n["split-max"]) == ("10.0", "30.0")


def test_explaining_figures_are_drawn(tmp_path):
    points = frame([(82, 208, "Pb-208", "x", e, 100.0 + e) for e in range(8, 24)],
                   "z a label dataset_id energy_mev sigma_mb")  # fmt: skip
    nuclides = pd.DataFrame([LEAD])
    written = [
        figures.anatomy("Pb-208", points, nuclides.iloc[0], tmp_path / "a.pdf"),
        figures.baseline_parts(("Pb-208", "Pb-208"), points, nuclides, tmp_path / "b.pdf"),
        figures.split_errors(pd.Series([14.0, 22.0]), 13.8, tmp_path / "c.pdf"),
    ]
    assert all(p.stat().st_size > 1000 for p in written)


def test_differences_get_signs_and_the_deciding_interval():
    rows = []
    for formula, median in (("published", 0.0937), ("all", 0.0994), ("left out", 0.0995)):
        for scope in ("main", "full"):
            base = {"scope": scope, "score": "peak", "formula": formula, "n": 85,
                    "low": 0.08, "high": 0.11, "low_deciding": -0.02, "high_deciding": -0.005}  # fmt: skip
            rows.append(base | {"what": "formula", "median": median})
            for score in ("peak", "log"):
                for what in ("trees - formula", "trees - paper"):
                    rows.append(base | {"score": score, "what": what, "median": -0.0183})
    names = ["formula", "e1", "e2", "width_c", "width_d", "total_strength"]
    fits = [("published", 128, 8.5, 0.42, 0.9, 1.2), ("all", 127, 8, 0.5, 0.8, 1.2),
            ("left out", 126, 8, 0.5, 0.8, 1.2), ("left out", 129, 8, 0.5, 0.8, 1.2)]  # fmt: skip
    readings = pd.DataFrame({"peak_main": [0.088, 0.101], "peak_full": [0.106, 0.112]})
    n = c.independence_numbers(pd.DataFrame(rows), pd.DataFrame(fits, columns=names), readings)
    assert n["ind-change-main"] == "$+0.58$"
    assert n["ind-out-vs-formula-peak-main"] == "$-1.83$"
    assert n["ind-out-vs-formula-peak-main-range"] == "$-2.00$ to $-0.50$"
    assert n["ind-out-vs-formula-log-main"] == "$-0.018$"
    assert n["ind-out-e1"] == "126.0 to 129.0"
    assert n["ind-readings-main"] == "8.8 to 10.1"
