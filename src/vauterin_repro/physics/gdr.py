# Copied from the author's project "neural-network-nuclear-cross-section-personal"
# (commit 29c979b, src/nn_nuclear_xs/physics/gdr.py) and adapted; reused here with the author's permission.

"""Giant dipole resonance (GDR): global systematics and photoabsorption cross sections.

The systematics are those of Plujko et al., At. Data Nucl. Data Tables 123-124, 1 (2018),
as documented in the RIPL-4 readme ``gdr-parameters_exp&systematics_slo&smlo.readme``:

    E_r = e1 sqrt(4NZ/A^2) A^(-1/3) / sqrt(1 + e2 A^(-1/3))         (mean GDR energy)
    a/b = (1 + alpha2) / (1 - alpha2/2),   D = E_b/E_a = 0.911 a/b + 0.089
    E_a = 3 E_r / (1 + 2D),   E_b = D E_a                         (deformed split)
    Gamma_j = c E_j^d,   S = S1 + S2 = 1.2 (TRK units), S1:S2 = 1:2 (prolate) or 2:1 (oblate)

These need only (Z, A) and a ground-state deformation. The global coefficients themselves were
fitted by their authors to measured resonances of many nuclei, among them most of ours;
``physics/systematics.py`` fits them again without a chosen element.

The j in Gamma_j denotes the component - first peak or second peak (only present for
non-spherical nuclei).

a/b is the axis ratio.

alpha2 is obtained from the fixed ratio between alpha2 and beta2. See physics/constants.py.
``c`` and ``d`` are the global width systematics: c = 0.42, d = 0.90 for SMLO and c = 0.32,
d = 0.98 for SLO; ``e1``, ``e2`` are the coefficients of the mean-energy formula.

The splitting D = 0.911 a/b + 0.089 is the hydrodynamic relation of Danos (Nucl. Phys. 5,
23 (1958)) and Okamoto (Phys. Rev. 110, 143 (1958)) between the ratio of the GDR
energies along/perpendicular to the symmetry axis and the axis ratio a/b.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt
from loguru import logger as log

from vauterin_repro.physics.constants import (
    ALPHA2_PER_BETA2,
    DANOS_INTERCEPT,
    DANOS_SLOPE,
    PSF_TO_SIGMA_MB_MEV2,
    SPHERICAL_BETA2_MAX,
    TRK_MB_MEV,
)

FloatArray = npt.NDArray[np.float64]


class LorentzianModel(StrEnum):
    """Photoabsorption line shapes."""

    SLO = "slo"  # standard Lorentzian, constant width
    SMLO = "smlo"  # simplified modified Lorentzian, Gamma(E) = Gamma_r E / E_r at T = 0


@dataclass(frozen=True)
class SystematicsCoefficients:
    """Global parameters of the formula; see the module docstring."""

    e1: float
    e2: float
    width_c: float
    width_d: float
    total_strength: float = 1.2


# Plujko et al., ADNDT 123-124, 1 (2018), as given in the RIPL-4 readme (module docstring)
PUBLISHED = {
    LorentzianModel.SLO: SystematicsCoefficients(e1=130.0, e2=9.0, width_c=0.32, width_d=0.98),
    LorentzianModel.SMLO: SystematicsCoefficients(e1=128.0, e2=8.5, width_c=0.42, width_d=0.90),
}


@dataclass(frozen=True)
class GdrComponent:
    """One Lorentzian component: energy and width in MeV, strength in TRK units."""

    energy: float
    width: float
    strength: float


@dataclass(frozen=True)
class GdrParameters:
    """GDR of a nucleus: one component (spherical) or two (axially deformed)."""

    z: int
    a: int
    components: tuple[GdrComponent, ...]

    @property
    def trk(self) -> float:
        """TRK sum rule 60 NZ/A in mb MeV."""
        return trk_sum_rule(self.z, self.a)

    def peak_cross_sections(self) -> tuple[float, ...]:
        """Peak cross section of each component (mb), RIPL convention 2 S TRK / (pi W)."""
        return tuple(2.0 * c.strength * self.trk / (math.pi * c.width) for c in self.components)


def trk_sum_rule(z: int, a: int) -> float:
    """Thomas-Reiche-Kuhn sum rule 60 NZ/A (mb MeV)."""
    return TRK_MB_MEV * (a - z) * z / a


def mean_gdr_energy(
    z: int,
    a: int,
    model: LorentzianModel = LorentzianModel.SMLO,
    coefficients: SystematicsCoefficients | None = None,
) -> float:
    """Systematic (mean) GDR energy in MeV."""
    k = coefficients or PUBLISHED[model]
    n = a - z
    a13 = a ** (-1.0 / 3.0)
    return k.e1 * math.sqrt(4.0 * n * z / a**2) * a13 / math.sqrt(1.0 + k.e2 * a13)


def gdr_systematics(
    z: int,
    a: int,
    beta2: float,
    model: LorentzianModel = LorentzianModel.SMLO,
    coefficients: SystematicsCoefficients | None = None,
) -> GdrParameters:
    """GDR parameters from global systematics for deformation ``beta2``.

    ``|beta2| < SPHERICAL_BETA2_MAX`` gives a single (spherical) component, as in RIPL.
    """
    k = coefficients or PUBLISHED[model]
    e_mean = mean_gdr_energy(z, a, model, k)
    log.trace("GDR systematics Z={} A={} beta2={}: mean energy {:.3f} MeV", z, a, beta2, e_mean)
    # if the nucleus is spherical
    if abs(beta2) < SPHERICAL_BETA2_MAX:
        width = k.width_c * e_mean**k.width_d
        return GdrParameters(z, a, (GdrComponent(e_mean, width, k.total_strength),))

    # if the nucleus is not spherical
    alpha2 = ALPHA2_PER_BETA2 * beta2
    axis_ratio = (1.0 + alpha2) / (1.0 - alpha2 / 2.0)
    d = DANOS_SLOPE * axis_ratio + DANOS_INTERCEPT
    e_a = 3.0 * e_mean / (1.0 + 2.0 * d)  # vibration along the symmetry axis
    e_b = d * e_a  # vibration perpendicular to the symmetry axis (two modes)
    s = k.total_strength
    if e_a < e_b:  # prolate: low mode along the axis carries 1/3 of the strength
        low, high, s_low, s_high = e_a, e_b, s / 3.0, 2.0 * s / 3.0
    else:  # oblate
        low, high, s_low, s_high = e_b, e_a, 2.0 * s / 3.0, s / 3.0
    return GdrParameters(
        z,
        a,
        (
            GdrComponent(low, k.width_c * low**k.width_d, s_low),
            GdrComponent(high, k.width_c * high**k.width_d, s_high),
        ),
    )


def photoabsorption_cross_section(
    energy: FloatArray | float,
    params: GdrParameters,
    model: LorentzianModel = LorentzianModel.SMLO,
) -> FloatArray:
    """Ground-state E1 photoabsorption cross section (mb) at photon energies (MeV).

    SMLO at T = 0:  sigma = sum_j s_j G_j E^2 G_j(E) / ((E^2 - E_j^2)^2 + E^2 G_j(E)^2),
    with G_j(E) = G_j E / E_j; SLO uses the constant width G_j(E) = G_j.
    """
    e = np.asarray(energy, dtype=np.float64)
    sigma = np.zeros_like(e)
    for comp, peak in zip(params.components, params.peak_cross_sections(), strict=True):
        if model is LorentzianModel.SMLO:
            width_e = comp.width * e / comp.energy
        else:
            width_e = np.full_like(e, comp.width)
        sigma += (
            peak * comp.width * e**2 * width_e / ((e**2 - comp.energy**2) ** 2 + e**2 * width_e**2)
        )
    return sigma


def psf_to_cross_section(energy: FloatArray | float, f_e1: FloatArray | float) -> FloatArray:
    """Convert an E1 photon strength function (MeV^-3) to a photoabsorption cross section (mb)."""
    return PSF_TO_SIGMA_MB_MEV2 * np.asarray(energy, dtype=np.float64) * np.asarray(f_e1)
