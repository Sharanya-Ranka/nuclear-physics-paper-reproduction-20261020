"""Physics baseline of sigma(gamma,n): photoabsorption times the one-neutron probability.

    sigma_phys(E) = sigma_abs(E) * P_1n(E)

sigma_abs is the SMLO photoabsorption cross section with *global* systematics of the form of
Plujko et al. (2018), P_1n the evaporation branching of ``physics.branching``. The inputs
are Z, A, the ground-state deformation and the separation energies. The global
coefficients ``REFITTED`` are our own fit (``physics/systematics.py``) to the measured resonances
of all elements, also of nuclei held out here. ``experiments/independence.py`` measures how much
that matters: it leaves the tested element out of the fit.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd

from vauterin_repro.physics.branching import LEVEL_DENSITY_DIVISOR, one_neutron_probability
from vauterin_repro.physics.gdr import (
    SystematicsCoefficients,
    gdr_systematics,
    photoabsorption_cross_section,
)

# ``systematics.fit`` on all elements; an integration test repeats the fit. They replace the
# published values, because the rule for keeping those (registry/protocol.toml) was not met.
REFITTED = SystematicsCoefficients(
    e1=127.28398583500766,
    e2=8.156478471847187,
    width_c=0.5358070936697347,
    width_d=0.8319728596032783,
    total_strength=1.2005740387197679,
)


def sigma_phys(
    energy: npt.ArrayLike,
    z: int,
    a: int,
    beta2: float,
    s_n: float,
    s_2n: float,
    divisor: float = LEVEL_DENSITY_DIVISOR,
    coefficients: SystematicsCoefficients = REFITTED,
) -> npt.NDArray[np.float64]:
    """Baseline (gamma,n) cross section in mb; exactly 0 at and below S_n."""
    e = np.asarray(energy, float)
    absorption = photoabsorption_cross_section(
        e, gdr_systematics(z, a, beta2, coefficients=coefficients)
    )
    return absorption * one_neutron_probability(e, s_n, s_2n, a, divisor)


def baseline_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """z, a, beta2, s_n, s_2n, s_p, s_np of every nuclide with known S_n and S_2n.

    beta2 is the BSkG3 value, or the FRDM2012 value where BSkG3 has none.
    S_np is the threshold of (gamma,np): S_n(Z, A) + S_p(Z, A - 1).
    """
    out = pd.DataFrame(
        {
            "z": features["z"],
            "a": features["a"],
            "beta2": features["beta_deformation"].fillna(features["Deform"]),
            "s_n": features["Sn"].astype(float),
            "s_2n": features["S2n"].astype(float),
            "s_p": features["Sp"].astype(float),
            "s_np": features["Sn"].astype(float) + features["Sp_daughter"].astype(float),
        }
    )
    usable = (out["s_n"] > 0) & (out["s_2n"] > out["s_n"]) & out["beta2"].notna()
    return out[usable].reset_index(drop=True)
