"""Particle separation energies (reaction thresholds) from atomic mass excesses.

Copied unchanged from the lanthanides project (``nn_nuclear_xs.physics.thresholds``).

The mass excess is:
    Delta(Z, A) = Mass_actual(Z, A) - (A x u)
where u is the unified atomic mass unit (amu) obtained by setting the mass excess
of C-12 to be 0 (Delta(12, 6) = 0).
This is why even neutrons and protons have a mass excess.

The (gamma, n) reaction equation is:
    S_n + mass_actual(Z, A) = mass_actual(n) + mass_actual(Z, A-1)
This describes a gamma photon hitting the target nucleus producing a neutron and
the daughter nucleus.

For a nucleus (Z, A) with mass excess Delta(Z, A):

    S_n  = Delta(Z, A-1) + Delta_n     - Delta(Z, A)    threshold of (gamma,n)
    S_2n = Delta(Z, A-2) + 2 Delta_n   - Delta(Z, A)    threshold of (gamma,2n)
    S_p  = Delta(Z-1, A-1) + Delta_H   - Delta(Z, A)    threshold of (gamma,p)
"""

from collections.abc import Mapping
from typing import NamedTuple

from vauterin_repro.physics.constants import HYDROGEN_MASS_EXCESS_MEV, NEUTRON_MASS_EXCESS_MEV
from vauterin_repro.physics.nuclide import Nuclide

# `collections.abc.Mapping` is an abstract base class in Python's standard library
# that defines the interface for read-only key-value containers.
MassTable = Mapping[Nuclide, float]


class SeparationEnergies(NamedTuple):
    """Separation energies in MeV; ``None`` when a required mass is unknown."""

    s_n: float | None
    s_2n: float | None
    s_p: float | None


def _diff(
    table: MassTable, products: tuple[Nuclide, ...], extra: float, parent: Nuclide
) -> float | None:
    try:
        return sum(table[p] for p in products) + extra - table[parent]
    except KeyError:
        return None


def separation_energies(table: MassTable, nuclide: Nuclide) -> SeparationEnergies:
    """Compute S_n, S_2n and S_p of ``nuclide`` from a mass-excess table (MeV)."""
    z, a = nuclide
    return SeparationEnergies(
        s_n=_diff(table, (Nuclide(z, a - 1),), NEUTRON_MASS_EXCESS_MEV, nuclide),
        s_2n=_diff(table, (Nuclide(z, a - 2),), 2 * NEUTRON_MASS_EXCESS_MEV, nuclide),
        s_p=_diff(table, (Nuclide(z - 1, a - 1),), HYDROGEN_MASS_EXCESS_MEV, nuclide),
    )
