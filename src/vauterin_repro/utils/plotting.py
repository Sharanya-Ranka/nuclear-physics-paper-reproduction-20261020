"""Shared matplotlib settings and a figure-saving helper.

The style imitates the paper's figures (serif font, dashed grey grid, red fit curve, blue
semi-transparent data points) so reproduced and original figures can be compared side by
side without the eye being distracted by styling differences.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # no display needed; must come before pyplot is imported
import matplotlib.pyplot as plt
from loguru import logger as log

PAPER_STYLE = {
    "font.family": "serif",
    "font.size": 11,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "axes.titlesize": 13,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}

DATA_COLOR = "tab:blue"
FIT_COLOR = "red"


def apply_style() -> None:
    """Apply the paper-like style globally."""
    mpl.rcParams.update(PAPER_STYLE)


def save(fig: plt.Figure, path: Path) -> Path:
    """Save ``fig`` to ``path`` (creating folders), close it, and log where it went."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    log.debug("Figure written: {}", path)
    return path
