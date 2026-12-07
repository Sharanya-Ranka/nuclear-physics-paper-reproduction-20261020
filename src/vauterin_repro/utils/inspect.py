"""Helpers that log the *structure and a sample* of the data at every construction step.

The goal: anybody reading the log can see what each intermediate table looks like
(shape, columns, types, missing values, a few rows) without opening a notebook.
"""

from collections.abc import Sequence

import pandas as pd
from loguru import logger as log

_MAX_COLS_IN_SAMPLE = 14


def frame_summary(frame: pd.DataFrame) -> str:
    """One-paragraph description: shape, then ``column:dtype(n_missing)`` for every column."""
    parts = []
    for col in frame.columns:
        n_missing = int(frame[col].isna().sum())
        missing = f", {n_missing} missing" if n_missing else ""
        parts.append(f"{col}:{frame[col].dtype}{missing}")
    return f"{frame.shape[0]} rows x {frame.shape[1]} cols [" + "; ".join(parts) + "]"


def log_frame(
    frame: pd.DataFrame,
    name: str,
    n: int = 5,
    columns: Sequence[str] | None = None,
    level: str = "DEBUG",
) -> None:
    """Log the structure of ``frame`` and its first ``n`` rows (optionally some columns)."""
    log.log(level, "{} -> {}", name, frame_summary(frame))
    if frame.empty:
        log.warning("{} is empty", name)
        return
    view = frame[list(columns)] if columns else frame
    if view.shape[1] > _MAX_COLS_IN_SAMPLE:
        view = view.iloc[:, :_MAX_COLS_IN_SAMPLE]
    with pd.option_context("display.width", 250, "display.max_columns", _MAX_COLS_IN_SAMPLE):
        log.log(level, "{} sample (first {} rows):\n{}", name, n, view.head(n).to_string())


def log_counts(series: pd.Series, name: str, top: int = 15, level: str = "DEBUG") -> None:
    """Log the most frequent values of a column (a quick histogram)."""
    counts = series.value_counts(dropna=False).head(top)
    text = ", ".join(f"{k!s}={v}" for k, v in counts.items())
    log.log(level, "{} ({} distinct): {}", name, series.nunique(dropna=False), text)
