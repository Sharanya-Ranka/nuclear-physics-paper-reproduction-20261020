"""Nuclide identity helpers and the target/residual relation of (gamma,n).

Copied from the lanthanides project (``nn_nuclear_xs.physics.nuclide``); ``parse_label``
was added for this project.
"""

import re
from typing import NamedTuple

# fmt: off
ELEMENTS: tuple[str, ...] = (
    "n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P",
    "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
    "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
    "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
# fmt: on

# EXFOR nuclide code, e.g. "62-SM-148", "49-IN-114-M", "60-ND-0"
# (?P<name>...) creates a named capture group.
# (?: ... ) is a non-capturing group.
# (...)? means zero or one matches.
_EXFOR_NUCLIDE_RE = re.compile(r"^(?P<z>\d+)-(?P<sym>[A-Z]+)-(?P<a>\d+)(?:-(?P<iso>[A-Z0-9+]+))?$")


class Nuclide(NamedTuple):
    """A nuclide (ground state) identified by proton number Z and mass number A."""

    z: int
    a: int

    @property
    def n(self) -> int:
        """Neutron number."""
        return self.a - self.z

    @property
    def symbol(self) -> str:
        """Element symbol."""
        return ELEMENTS[self.z]

    @property
    def label(self) -> str:
        """Human-readable label such as ``Sm-149``."""
        return f"{self.symbol}-{self.a}"

    def gamma_n_residual(self) -> "Nuclide":
        """Residual nucleus of the (gamma,n) reaction on this target."""
        return Nuclide(self.z, self.a - 1)


class ExforNuclide(NamedTuple):
    """A parsed EXFOR nuclide code; ``isomer`` is e.g. ``"M"``, ``"G"`` or ``None``."""

    z: int
    a: int
    isomer: str | None


def parse_exfor_nuclide(code: str) -> ExforNuclide | None:
    """Parse an EXFOR nuclide code such as ``62-SM-148`` (``None`` if not a nuclide)."""
    match = _EXFOR_NUCLIDE_RE.match(code.strip())
    if match is None:
        return None
    return ExforNuclide(int(match["z"]), int(match["a"]), match["iso"])


# "Ni-60", "ni60", "60Ni" ... -> Nuclide; used for the CLI and the showcase lists
_LABEL_RE = re.compile(
    r"^(?:(?P<sym1>[A-Za-z]{1,2})-?(?P<a1>\d+)|(?P<a2>\d+)-?(?P<sym2>[A-Za-z]{1,2}))$"
)


def parse_label(label: str) -> Nuclide:
    """Parse a human label such as ``Ni-60``, ``Ni60`` or ``60Ni`` (added for this project)."""
    match = _LABEL_RE.match(label.strip())
    if match is None:
        msg = f"Cannot parse nuclide label {label!r} (expected e.g. 'Ni-60')"
        raise ValueError(msg)
    symbol = (match["sym1"] or match["sym2"]).capitalize()
    mass = int(match["a1"] or match["a2"])
    if symbol not in ELEMENTS:
        msg = f"Unknown element symbol {symbol!r} in {label!r}"
        raise ValueError(msg)
    return Nuclide(ELEMENTS.index(symbol), mass)
