"""Uncertainties of the measured points, with missing ones filled in and flagged.

A weighted fit needs an uncertainty for every point. Where EXFOR gives none (or zero), the
typical relative uncertainty of points from the same kind of photon source is used:

    d_sigma = r_class * max(|sigma|, FLOOR_FRACTION * largest sigma of the data set)

The floor keeps points near zero from getting a vanishing uncertainty. r_class is the
median of d_sigma / sigma over the points that have an uncertainty and lie above the same
floor. It uses reported uncertainties only, not how far points scatter around any model.
"""

import numpy as np
import pandas as pd
from loguru import logger as log

FLOOR_FRACTION = 0.1


def _scale(points: pd.DataFrame) -> pd.Series:
    top = points.groupby("dataset_id")["sigma_mb"].transform(lambda s: s.abs().max())
    return np.maximum(points["sigma_mb"].abs(), FLOOR_FRACTION * top)


def typical_relative_uncertainty(points: pd.DataFrame) -> pd.Series:
    """Median relative uncertainty per ``source_class``; the overall median is under ``"*"``."""
    d, scale = points["d_sigma_mb"], _scale(points)
    usable = (d > 0) & (points["sigma_mb"] >= scale)
    relative = (d / scale)[usable]
    out = relative.groupby(points.loc[usable, "source_class"]).median()
    out["*"] = relative.median()
    return out


def fill_missing(points: pd.DataFrame, factor: float = 1.0) -> pd.DataFrame:
    """Copy with ``d_sigma_mb`` complete and a flag ``d_sigma_filled``.

    ``factor`` scales the filled values only, to test how much the choice matters.
    """
    typical = typical_relative_uncertainty(points)
    missing = ~(points["d_sigma_mb"] > 0)  # NaN, zero
    relative = points["source_class"].map(typical).fillna(typical["*"])
    out = points.copy()
    out["d_sigma_mb"] = points["d_sigma_mb"].where(~missing, factor * relative * _scale(points))
    out["d_sigma_filled"] = missing
    log.info(
        "{} of {} uncertainties filled; typical relative values {}",
        int(missing.sum()), len(points), typical.round(3).to_dict(),
    )  # fmt: skip
    return out
