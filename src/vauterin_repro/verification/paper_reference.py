"""What the paper states, in numbers: the reference the reproduction is compared with.

Three kinds of reference values:
* ``QUOTED``: numbers or ranges written in the text (with the line number in the HAL PDF);
* digitised curves and markers from the figures (``reference/digitized/*.csv``, produced
  by :mod:`vauterin_repro.verification.digitize`);
* the figures themselves (``reference/paper_figures/*.png``) for side-by-side viewing.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PeakClaim:
    """A statement about where an isotope's GDR peak lies (paper Sec. 4.4)."""

    label: str
    e_low: float
    e_high: float
    quote: str
    line: int


# Sec. 4.4: GDR peak positions of the GBDT predictions, as described in the text
PEAK_CLAIMS: tuple[PeakClaim, ...] = (
    PeakClaim("Sc-45", 18.0, 20.0, "broad GDR centered around 18-20 MeV", 360),
    PeakClaim("Mn-55", 16.5, 17.5, "a relatively narrow GDR, peaking near 17 MeV", 366),
    PeakClaim(
        "Cu-65", 15.5, 17.5, "slight deviation from the experimental maximum around 16-17 MeV", 373
    ),
    PeakClaim("Pb-208", 13.0, 14.0, "a prominent, symmetric GDR centered around 13.5 MeV", 390),
    PeakClaim("Pa-231", 11.5, 12.5, "captures a narrow GDR peak centered around 12 MeV", 497),
    PeakClaim("Rb-94", 12.0, 14.0, "a pronounced GDR peak around 12-14 MeV", 527),
    PeakClaim("I-137", 11.0, 12.0, "a typical GDR shape with a peak just above 11 MeV", 535),
)

# Sec. 3.3 (line 232): "The majority of fits achieve RMSE below 50 mb and R2 scores above 0.95"
PINN_RMSE_THRESHOLD_MB = 50.0
PINN_R2_THRESHOLD = 0.95

# Sec. 4.3 (lines 311-321): SHAP ranking described in the text, in order
SHAP_ORDER_TEXT: tuple[str, ...] = ("ERG", "Radius", "A", "Z", "S2n", "Sp", "Sn")

# Sec. 4.2: hyper-parameters
GBDT_HYPERPARAMETERS = {
    "n_estimators": 1200,
    "max_depth": 8,
    "learning_rate": 0.008,
    "subsample": 0.18236,
    "colsample_bytree": 0.18236,
}

# Fig. 7 / Fig. 8 marker counts estimated from the digitised marker areas (lower bounds,
# because overlapping markers merge)
FIG8_SUBSETS = ("train", "validation", "test")

# Figures whose curves were digitised: figure name -> (curve name, isotope label)
CURVE_FIGURES: dict[str, tuple[str, str]] = {
    "fig03_Ni-60": ("pinn", "Ni-60"),
    "fig03_Pb-208": ("pinn", "Pb-208"),
    "fig04_Si-30": ("pinn", "Si-30"),
    "fig04_U-233": ("pinn", "U-233"),
    "fig12_Sc-45": ("prediction", "Sc-45"),
    "fig12_Mn-55": ("prediction", "Mn-55"),
    "fig12_Cu-65": ("prediction", "Cu-65"),
    "fig12_Pb-208": ("prediction", "Pb-208"),
    "fig13_Y-87": ("prediction", "Y-87"),
    "fig13_Y-88": ("prediction", "Y-88"),
    "fig13_Y-89": ("prediction", "Y-89"),
    "fig13_Y-90": ("prediction", "Y-90"),
    "fig13_Y-91": ("prediction", "Y-91"),
    "fig13_Y-92": ("prediction", "Y-92"),
    "fig14_U-235": ("prediction", "U-235"),
    "fig14_U-238": ("prediction", "U-238"),
    "fig15_Pa-231": ("prediction", "Pa-231"),
    "fig15_Am-243": ("prediction", "Am-243"),
    "fig15_Cm-247": ("prediction", "Cm-247"),
    "fig15_Pu-240": ("prediction", "Pu-240"),
    "fig16_Rb-94": ("prediction", "Rb-94"),
    "fig16_I-137": ("prediction", "I-137"),
}


def digitized(reference: Path, figure: str, curve: str) -> pd.DataFrame | None:
    """A digitised curve or marker set (columns x, y[, n_markers]); None if absent."""
    path = reference / "digitized" / f"{figure}__{curve}.csv"
    return pd.read_csv(path) if path.is_file() else None
