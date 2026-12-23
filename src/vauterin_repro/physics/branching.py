"""Probability that exactly one neutron leaves the nucleus after photoabsorption.

Most decays are statistical (evaporation picture). The excited nucleus emits a neutron of kinetic energy e with the
spectrum e exp(-e/T), 0 <= e <= E - S_n. The residual nucleus keeps E - S_n - e. It can
emit a second neutron if this exceeds S_2n - S_n, that is if e < E - S_2n, and is then
assumed to do so. With F(x) = 1 - (1 + x/T) exp(-x/T), the integral of the spectrum,

    P_evap(E) = 1 - F(E - S_2n) / F(E - S_n)      for E > S_2n,
    P_evap(E) = 1                                 for S_n < E <= S_2n.

A fraction d of the decays is nonstatistical: a fast neutron leaves with most of the
energy, and no second one follows. Berman and Fultz (1975, Sec. V.E) report typically 10 %
to 15 % for medium and heavy nuclei, with little dependence on mass. Without this part the
cross section a few MeV above S_2n would be too small by orders of magnitude. Together

    P_1n(E) = d + (1 - d) P_evap(E)  for E > S_n,   0 below.

The temperature is T = sqrt((E - S_n) / a) with the level-density parameter
a = A / LEVEL_DENSITY_DIVISOR (MeV^-1).

Left out: proton and alpha emission, fission, gamma emission above S_2n, and any energy
dependence of d. The amplitude fitted per isotope absorbs a constant loss, not
an energy-dependent one.
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# a = A / 10 MeV^-1; the usual range of the divisor is about 8 to 12
LEVEL_DENSITY_DIVISOR: float = 10.0
# middle of the 10-15 % given by Berman and Fultz; not fitted here
NONSTATISTICAL_FRACTION: float = 0.125


def evaporation_integral(x: FloatArray) -> FloatArray:
    """F(x) = 1 - (1 + x) exp(-x), x = energy / T, accurate for small x too."""
    x = np.asarray(x, float)
    # series x^2/2 - x^3/3 + x^4/8 where the closed form loses digits
    small = x**2 / 2 - x**3 / 3 + x**4 / 8
    return np.where(x < 1e-3, small, 1.0 - (1.0 + x) * np.exp(-x))


def temperature(
    energy: npt.ArrayLike, s_n: float, a: int, divisor: float = LEVEL_DENSITY_DIVISOR
) -> FloatArray:
    """Nuclear temperature (MeV) after emission of a slow neutron; 0 at or below S_n."""
    excess = np.clip(np.asarray(energy, float) - s_n, 0.0, None)
    return np.sqrt(excess * divisor / a)


def one_neutron_probability(
    energy: npt.ArrayLike,
    s_n: float,
    s_2n: float,
    a: int,
    divisor: float = LEVEL_DENSITY_DIVISOR,
    nonstatistical: float = NONSTATISTICAL_FRACTION,
) -> FloatArray:
    """P_1n at photon energies in MeV."""
    if not 0 < s_n < s_2n:
        msg = f"need 0 < S_n < S_2n, got {s_n} and {s_2n}"
        raise ValueError(msg)
    e = np.asarray(energy, float)
    t = np.where(e > s_n, temperature(e, s_n, a, divisor), 1.0)
    first = evaporation_integral(np.clip(e - s_n, 0, None) / t)
    second = evaporation_integral(np.clip(e - s_2n, 0, None) / t)
    ratio = np.divide(second, first, out=np.zeros_like(first), where=first > 0)
    return np.where(e > s_n, 1.0 - (1.0 - nonstatistical) * ratio, 0.0)
