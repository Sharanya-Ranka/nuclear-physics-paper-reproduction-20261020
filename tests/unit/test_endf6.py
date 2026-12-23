import numpy as np
import pytest

from vauterin_repro.sources import endf6
from vauterin_repro.sources.endf6 import Tab1


def _num(v):
    if isinstance(v, int):
        return f"{v:11d}"
    mantissa, exponent = f"{v:.5e}".split("e")
    return f"{mantissa}{int(exponent):+d}".rjust(11)


def _records(mat, mf, mt, rows):
    out = []
    for row in rows:
        for i in range(0, len(row), 6):
            cells = "".join(_num(v) for v in row[i : i + 6]).ljust(66)
            out.append(f"{cells}{mat:4d}{mf:2d}{mt:3d}{len(out) + 1:5d}")
    return [*out, f"{'':66}{mat:4d}{mf:2d}{0:3d}"]


def _tab1(c1, c2, l1, l2, law, x, y):
    flat = [v for pair in zip(x, y, strict=True) for v in pair]
    return [[c1, c2, l1, l2, 1, len(x)], [len(x), law], [float(v) for v in flat]]


def material_text(with_mt4=False):
    """Pb-208: MT5 = 0.5 b, products n (law 1), Pb-207 ground (law 0) and isomer (law 7)."""
    e = [8e6, 30e6]
    lines = _records(1, 1, 451, [[82208.0, 206.0, 0, 0, 0, 0], [0.0, 0.0, 0, 0, 0, 6]])
    lines += _records(
        1, 3, 5, [[82208.0, 206.0, 0, 0, 0, 0], *_tab1(0.0, -7e6, 0, 0, 2, e, [0.5, 0.5])]
    )
    if with_mt4:
        lines += _records(
            1, 3, 4, [[82208.0, 206.0, 0, 0, 0, 0], *_tab1(0.0, -7e6, 0, 0, 2, e, [0.1, 0.3])]
        )
    listing = [[0.0, 8e6, 0, 0, 8, 4], [0.1] * 8]
    law1 = [[0.0, 0.0, 1, 2, 1, 2], [2, 2], *listing, *listing]
    inner = _tab1(0.0, 0.0, 0, 0, 2, [0.0, 1.0], [1.0, 1.0])
    law7 = [[0.0, 0.0, 0, 0, 1, 1], [1, 2], [0.0, 8e6, 0, 0, 1, 2], [2, 2], *inner, *inner]
    products = [[82208.0, 206.0, 0, 2, 3, 0]]
    products += [*_tab1(1.0, 1.0, 0, 1, 2, e, [1.0, 1.0]), *law1]
    products += [*_tab1(82207.0, 205.0, 1, 7, 2, e, [0.2, 0.0]), *law7]
    products += _tab1(82207.0, 205.0, 0, 0, 2, e, [0.6, 0.4])
    lines += _records(1, 6, 5, products)
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("text", "value"),
    [(" 1.234567+6", 1.234567e6), ("-7.36787-10", -7.36787e-10), ("1.5E+03", 1.5e3), ("", 0.0),
     ("         12", 12.0), (" 1.0D-2", 0.01), ("-3.0", -3.0)],
)  # fmt: skip
def test_parse_float(text, value):
    assert endf6.parse_float(text) == pytest.approx(value)


@pytest.mark.parametrize(
    ("law", "expected"),
    [(1, 1.0), (2, 2.5), (3, 1 + 3 * np.log(2.5) / np.log(4)), (4, 2.0), (5, 2.5)],
)
def test_interpolation_laws(law, expected):
    table = Tab1(np.array([1.0, 4.0]), np.array([1.0, 4.0]), (2,), (law,))
    assert table(np.array([2.5]))[0] == pytest.approx(expected)
    assert table(np.array([1.0, 4.0, 0.9, 4.1])) == pytest.approx([1, 4, 0, 0])


def test_regions_use_their_own_law():
    table = Tab1(np.array([0.0, 1, 2]), np.array([5.0, 1, 3]), (2, 3), (1, 2))
    assert table(np.array([0.5, 1.5])) == pytest.approx([5.0, 2.0])


def test_gamma_n_is_the_production_of_the_residual_in_all_states():
    (m,) = endf6.read_materials(material_text())
    assert (m.z, m.a, m.isomer, m.mf3_reactions) == (82, 208, 0, {5})
    sigma, origin = m.gamma_n(np.array([8.0, 19.0, 30.0, 40.0]))
    assert origin == "MT5 x yield"
    assert sigma == pytest.approx([400.0, 300.0, 200.0, 0.0])
    assert (sigma <= m.lumped(np.array([8.0, 19.0, 30.0, 40.0])) + 1e-9).all()


def test_mt4_is_preferred():
    (m,) = endf6.read_materials(material_text(with_mt4=True))
    sigma, origin = m.gamma_n(np.array([8.0, 19.0]))
    assert origin == "MT4" and sigma == pytest.approx([100.0, 200.0])


def test_unsupported_laws_are_an_error():
    with pytest.raises(ValueError, match="law 6"):
        Tab1(np.array([1.0, 2]), np.array([1.0, 2]), (2,), (6,))(np.array([1.5]))
