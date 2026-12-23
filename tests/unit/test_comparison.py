import re

import pandas as pd
import pytest

from vauterin_repro import comparison as c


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
                 "variant validation_rmse_mb")  # fmt: skip
    n = c.reproduction_numbers(summary, runs, 13.8)
    assert (n["n-close"], n["n-moderate"], n["n-different"], n["n-checks"]) == ("2", "0", "1", "3")
    assert (n["split-n"], n["split-median"], n["split-as-good"]) == ("3", "20.0", "1")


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
