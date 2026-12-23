"""Physical constants (AME2020 values)."""

import math

# AME2020 (Wang et al., Chin. Phys. C 45, 030003 (2021)) mass excesses
NEUTRON_MASS_EXCESS_MEV: float = 8.07131806
HYDROGEN_MASS_EXCESS_MEV: float = 7.28897061

LN2: float = math.log(2.0)

# hbar * c in MeV fm (CODATA 2018)
HBAR_C_MEV_FM: float = 197.3269804
FM2_TO_MB: float = 10.0

# sigma_abs(E) [mb] = PSF_TO_SIGMA * E [MeV] * f_E1(E) [MeV^-3]
# from f_E1 = sigma_abs / (3 (pi hbar c)^2 E); the usual 8.674e-8 mb^-1 MeV^-2 is 1/this
PSF_TO_SIGMA_MB_MEV2: float = 3.0 * (math.pi * HBAR_C_MEV_FM) ** 2 * FM2_TO_MB

# Thomas-Reiche-Kuhn sum rule: integral of sigma_E1 dE = TRK_MB_MEV * N Z / A
TRK_MB_MEV: float = 60.0

# alpha2 = sqrt(5 / 4 pi) * beta2 (first-order relation between the deformation measures)
ALPHA2_PER_BETA2: float = math.sqrt(5.0 / (4.0 * math.pi))

# RIPL treats |beta2| <= 0.001 as spherical (single GDR component); the smallest deformation
# given two components in the RIPL table is 0.002. Not a setting: it is RIPL's convention, and
# changing it would make our systematics disagree with the RIPL table they are verified against.
SPHERICAL_BETA2_MAX: float = 0.0015

# Danos-Okamoto ratio of the two GDR energies of a deformed nucleus,
# E_b / E_a = 0.911 R + 0.089, R the ratio of the semi-axes (Danos 1958; Okamoto 1958)
DANOS_SLOPE: float = 0.911
DANOS_INTERCEPT: float = 0.089
