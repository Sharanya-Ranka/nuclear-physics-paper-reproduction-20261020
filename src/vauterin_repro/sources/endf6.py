"""Minimal ENDF-6 reader: photonuclear cross sections and residual-production yields.

Only what the library comparison needs is read:

* MF3 (cross sections, TAB1 records) of any reaction number MT;
* MF6/MT5 (products of the lumped reaction), of which only the energy-dependent *yields*
  are kept. The angular and energy distributions are skipped, but their records have to be
  parsed to find the next product.

sigma(gamma,n) is MF3/MT4 when the file gives it. Otherwise it is the lumped cross section
MT5 times the yield of the residual nucleus (Z, A-1), summed over its isomeric states: the
production of (Z, A-1), which is how such files represent (gamma,n).

Record formats and interpolation laws: ENDF-6 Formats Manual, Secs. 0.5 and 6.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_EXPONENT = re.compile(r"(?<=[\d.])([+-]\d+)$")


def parse_float(text: str) -> float:
    """ENDF number: the exponent may come without an ``E`` (``1.2345+6``)."""
    text = text.replace(" ", "")
    if not text:
        return 0.0
    if "e" in text.lower() or "d" in text.lower():
        return float(text.lower().replace("d", "e"))
    return float(_EXPONENT.sub(r"e\1", text))


@dataclass(frozen=True)
class Tab1:
    """One-dimensional function with the interpolation law of each region."""

    x: np.ndarray
    y: np.ndarray
    breaks: tuple[int, ...]  # last point (1-based) of each region
    laws: tuple[int, ...]

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Values at ``points``; zero outside the tabulated range."""
        points = np.asarray(points, float)
        out = np.zeros_like(points)
        first = 0
        for last, law in zip(self.breaks, self.laws, strict=True):
            x, y = self.x[first:last], self.y[first:last]
            first = last - 1  # regions share their boundary point
            if len(x) < 2:
                continue
            inside = (points >= x[0]) & (points <= x[-1])
            out[inside] = _interpolate(points[inside], x, y, law)
        return out


def _interpolate(p: np.ndarray, x: np.ndarray, y: np.ndarray, law: int) -> np.ndarray:
    """Laws 1 histogram, 2 lin-lin, 3 y linear in ln x, 4 ln y linear in x, 5 log-log."""
    i = np.clip(np.searchsorted(x, p, side="right") - 1, 0, len(x) - 2)
    x0, x1, y0, y1 = x[i], x[i + 1], y[i], y[i + 1]
    if law == 1:
        return np.where(p >= x[-1], y[-1], y0)
    if law not in {2, 3, 4, 5}:
        msg = f"interpolation law {law} is not supported"
        raise ValueError(msg)
    width = np.where(x1 > x0, x1 - x0, 1.0)
    linear = y0 + (y1 - y0) * (p - x0) / width
    log_x = law in {3, 5}
    log_y = law in {4, 5}
    usable = np.ones(len(p), bool)
    if log_x:
        usable &= (x0 > 0) & (x1 > x0)
    if log_y:
        usable &= (y0 > 0) & (y1 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.log(p / x0) / np.log(x1 / x0) if log_x else (p - x0) / width
        value = y0 * (y1 / y0) ** t if log_y else y0 + (y1 - y0) * t
    return np.where(usable, value, linear)  # logarithms of zero: fall back to lin-lin


class _Section:
    """Sequential reader of the records of one MF/MT section."""

    def __init__(self, lines: list[str]) -> None:
        self.lines, self.pos = lines, 0

    def _fields(self) -> list[str]:
        line = self.lines[self.pos].ljust(66)
        self.pos += 1
        return [line[i : i + 11] for i in range(0, 66, 11)]

    def cont(self) -> tuple[float, float, int, int, int, int]:
        f = self._fields()
        ints = [int(parse_float(v)) for v in f[2:]]
        return parse_float(f[0]), parse_float(f[1]), *ints  # type: ignore[return-value]

    def _numbers(self, n: int) -> list[float]:
        out: list[float] = []
        while len(out) < n:
            out += [parse_float(v) for v in self._fields()]
        return out[:n]

    def _regions(self, nr: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        pairs = [int(v) for v in self._numbers(2 * nr)]
        return tuple(pairs[::2]), tuple(pairs[1::2])

    def tab1(self) -> tuple[tuple, Tab1]:
        head = self.cont()
        breaks, laws = self._regions(head[4])
        xy = np.array(self._numbers(2 * head[5]))
        return head, Tab1(xy[::2], xy[1::2], breaks, laws)

    def tab2(self) -> tuple:
        head = self.cont()
        self._regions(head[4])
        return head

    def list(self) -> None:
        head = self.cont()
        self._numbers(head[4])

    def skip_distribution(self, law: int) -> None:
        """Pass over the distribution of one MF6 product."""
        if law in {0, 3, 4} or law < 0:
            return
        if law in {1, 2, 5}:
            for _ in range(self.tab2()[5]):
                self.list()
        elif law == 6:
            self.cont()
        elif law == 7:
            for _ in range(self.tab2()[5]):
                for _ in range(self.tab2()[5]):
                    self.tab1()
        else:
            msg = f"MF6 law {law} is not supported"
            raise ValueError(msg)


@dataclass(frozen=True)
class Material:
    """One evaluated nuclide."""

    z: int
    a: int
    isomer: int
    sections: dict[tuple[int, int], list[str]]

    @property
    def mf3_reactions(self) -> set[int]:
        """Reaction numbers with a cross section."""
        return {mt for mf, mt in self.sections if mf == 3}

    def cross_section(self, mt: int) -> Tab1 | None:
        """MF3 cross section (eV, b), or None."""
        lines = self.sections.get((3, mt))
        if lines is None:
            return None
        section = _Section(lines)
        section.cont()
        return section.tab1()[1]

    def yields(self, za: int, mt: int = 5) -> list[Tab1]:
        """MF6 yields of the product ``za`` = 1000 Z + A, one per isomeric state."""
        lines = self.sections.get((6, mt))
        if lines is None:
            return []
        section = _Section(lines)
        n_products = section.cont()[4]
        found = []
        for _ in range(n_products):
            (zap, _, _, law, _, _), y = section.tab1()
            section.skip_distribution(law)
            if round(zap) == za:
                found.append(y)
        return found

    def gamma_n(self, energy_mev: np.ndarray) -> tuple[np.ndarray | None, str]:
        """sigma(gamma,n) in mb and its origin (``MT4``, ``MT50-91``, ``MT5 x yield`` or ``""``).

        MT50 to MT91 are the transitions to single states and to the continuum of the
        residual nucleus; their sum is MT4.
        """
        e = np.asarray(energy_mev, float) * 1e6
        direct = self.cross_section(4)
        if direct is not None:
            return direct(e) * 1e3, "MT4"
        levels = [self.cross_section(mt) for mt in range(50, 92)]
        levels = [s for s in levels if s is not None]
        if levels:
            return sum(s(e) for s in levels) * 1e3, "MT50-91"
        lumped = self.cross_section(5)
        parts = self.yields(1000 * self.z + self.a - 1)
        if lumped is None or not parts:
            return None, ""
        return lumped(e) * sum(y(e) for y in parts) * 1e3, "MT5 x yield"

    def lumped(self, energy_mev: np.ndarray) -> np.ndarray | None:
        """MF3/MT5 "(gamma, anything)" in mb."""
        table = self.cross_section(5)
        return None if table is None else table(np.asarray(energy_mev, float) * 1e6) * 1e3


def read_materials(text: str) -> Iterator[Material]:
    """Every material of an ENDF-6 file; keeps MF1, MF3 and MF6/MT5 only."""
    sections: dict[tuple[int, int], list[str]] = {}
    current = 0
    for line in text.splitlines():
        if len(line) < 75:
            continue
        mat, mf, mt = (int(line[a:b].strip() or 0) for a, b in ((66, 70), (70, 72), (72, 75)))
        if mat != current:
            if sections:
                yield _material(sections)
            sections, current = {}, mat
        if mat > 0 and mt > 0 and (mf in {1, 3} or (mf, mt) == (6, 5)):
            sections.setdefault((mf, mt), []).append(line)
    if sections:
        yield _material(sections)


def _material(sections: dict[tuple[int, int], list[str]]) -> Material:
    head = _Section(sections[(1, 451)])
    za = round(head.cont()[0])
    isomer = head.cont()[3]
    return Material(za // 1000, za % 1000, isomer, sections)


def read_file(path: Path) -> list[Material]:
    """Materials of one ENDF-6 file."""
    return list(read_materials(path.read_text(encoding="latin-1")))
