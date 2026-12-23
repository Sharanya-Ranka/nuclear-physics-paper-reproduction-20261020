"""Fair comparison of scatter plots that are only available as images (paper Fig. 7).

Markers that overlap merge into one blob when a scatter plot is digitised. In Fig. 7 most
isotopes have a small RMSE and overlap there, so the median over *blobs* is far too high.
Two measures make the comparison fair:

* blobs are weighted with their estimated number of markers;
* our own values are drawn in the paper's style (same size, axes and markers) and digitised
  with the same code, so whatever bias is left affects both sides alike.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vauterin_repro.verification.digitize import MarkerSpec, digitize_markers

# geometry of the paper's image: 693 x 473 pixels, axes box in pixels (left, bottom, w, h)
_SIZE_PX = (693, 473)
_BOX_PX = (97, 84, 564, 373)
_DPI = 100
_XLIM = (-5.6, 250.4)
_YLIM = (-9.5, 210.5)
_TICKS = (0, 50)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` in which each value counts ``weights`` times."""
    order = np.argsort(values)
    cumulative = np.cumsum(np.asarray(weights, float)[order])
    return float(np.asarray(values)[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def digitise_own(a: np.ndarray, rmse_mb: np.ndarray, out_dir: Path) -> pd.DataFrame:
    """Draw (A, RMSE) like the paper's Fig. 7 and digitise the image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "own_fig07_rmse"
    w, h = _SIZE_PX
    left, bottom, bw, bh = _BOX_PX
    with plt.rc_context({"savefig.bbox": None, "axes.grid": False}):
        fig = plt.figure(figsize=(w / _DPI, h / _DPI), dpi=_DPI)
        ax = fig.add_axes((left / w, bottom / h, bw / w, bh / h))
        ax.scatter(a, rmse_mb, marker="X", s=21, color="red", linewidths=0)
        ax.set(xlim=_XLIM, ylim=_YLIM)
        ax.set_xticks(range(0, 251, 50))
        ax.set_yticks(range(0, 201, 50))
        for side in ax.spines.values():
            side.set(color="black", linewidth=1.4)
        ax.tick_params(length=6, width=1.4, color="black")
        fig.savefig(out_dir / f"{name}.png", dpi=_DPI)
        plt.close(fig)
    spec = MarkerSpec(name, _TICKS, _TICKS, (("red", "own"),))
    return digitize_markers(spec, out_dir, out_dir)["own"]


def median_of_blobs(blobs: pd.DataFrame) -> float:
    """Marker-weighted median RMSE of a digitised scatter plot."""
    return weighted_median(blobs["y"].to_numpy(), blobs["n_markers"].to_numpy())
