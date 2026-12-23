"""Scores of the predicted curves (Figs. 12-16) against the paper's digitised curves.

Two of our curves can be compared with each published one:

* **held-out**: the median of the retrainings, none of which saw the isotope. This is a
  prediction, and it is the headline for every isotope: the paper describes "a fixed test
  isotope". One rule is used throughout; the better of the two is never picked.
* **main**: the single main model. For an isotope in its training set this is a fit, not a
  prediction, and it is labelled as such.
"""

import numpy as np
import pandas as pd

HEADLINE = "held-out"
CURVES = {"held-out": "ci_median", "main": "main"}


def status_in_main_model(label: str, split: pd.DataFrame) -> str:
    """``train`` / ``validation`` / ``test``, or ``no data`` for isotopes never fitted."""
    row = split.loc[split["label"] == label, "subset"]
    return str(row.iloc[0]) if len(row) else "no data"


def is_prediction(curve: str, status: str) -> bool:
    """Whether the curve was made without the isotope's own data.

    The validation set steers early stopping, so the main model is not blind to it either.
    """
    return curve == "held-out" or status in {"test", "no data"}


def score_curves(
    showcase: pd.DataFrame, split: pd.DataFrame, paper: dict[str, pd.DataFrame], compare
) -> pd.DataFrame:
    """One row per isotope and curve: peaks, relative RMSE, and whether it is a prediction.

    ``compare(x, y, paper_curve)`` returns the measures of ``report.compare_curves``.
    """
    rows = []
    for label, reference in paper.items():
        mine = showcase[showcase["label"] == label]
        if mine.empty:
            continue
        status = status_in_main_model(label, split)
        for curve, column in CURVES.items():
            if column not in mine:
                continue
            y = mine[column].to_numpy(float)
            if np.isnan(y).all():
                continue
            rows.append(
                {
                    "label": label,
                    "curve": curve,
                    "status": status,
                    "is_prediction": is_prediction(curve, status),
                    **compare(mine["energy_mev"].to_numpy(), y, reference),
                }
            )
    return pd.DataFrame(rows)
