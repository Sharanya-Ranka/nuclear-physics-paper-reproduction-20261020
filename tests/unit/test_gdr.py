# Copied from the author's project "neural-network-nuclear-cross-section-personal"
# (commit 29c979b, tests/unit/physics/test_physics.py); reused with the author's permission.
"""GDR systematics and line shapes against values published in RIPL-4."""

import numpy as np
import pytest

from vauterin_repro.physics.gdr import (
    GdrComponent,
    GdrParameters,
    LorentzianModel,
    gdr_systematics,
    photoabsorption_cross_section,
    psf_to_cross_section,
    trk_sum_rule,
)


@pytest.mark.parametrize(
    ("z", "a", "beta", "expected"),
    [
        # rows with In=0 of RIPL-4 gdr-parameters_exp&systematics_smlo.dat; beta from the
        # header of the matching smlo_E1 table: (E1, W1, S1, E2, W2, S2)
        (62, 149, 0.192, (13.202, 4.284, 0.400, 15.527, 4.957, 0.800)),  # prolate
        (50, 121, -0.008, (15.422, 4.927, 0.800, 15.529, 4.958, 0.400)),  # oblate
        (50, 123, 0.0, (15.361, 4.909, 1.200, None, None, None)),  # spherical
        (13, 34, 0.001, (20.173, 6.274, 1.200, None, None, None)),  # |beta| = 0.001: spherical
    ],
)
def test_gdr_systematics_reproduce_ripl(
    z: int, a: int, beta: float, expected: tuple[float | None, ...]
) -> None:
    """The SMLO systematics formulas reproduce the tabulated RIPL values."""
    params = gdr_systematics(z, a, beta, LorentzianModel.SMLO)
    got = [(c.energy, c.width, c.strength) for c in params.components]
    assert got[0] == pytest.approx(expected[:3], abs=1.5e-3)
    if expected[3] is None:
        assert len(got) == 1
    else:
        assert got[1] == pytest.approx(expected[3:], abs=1.5e-3)


def test_peak_cross_section_ripl_convention() -> None:
    """CSp = 2 S TRK / (pi W): 129.124 mb for the first 149Sm component in RIPL."""
    params = gdr_systematics(62, 149, 0.192)
    assert params.peak_cross_sections()[0] == pytest.approx(129.124, rel=2e-3)


def test_smlo_cross_section_matches_ripl_table() -> None:
    """SMLO photoabsorption equals the RIPL smlo_E1 table (149Sm, T=0) converted to mb."""
    params = gdr_systematics(62, 149, 0.192)
    # (E [MeV], f_E1 [MeV^-3]) from smlo_E1/fe1_the_062_149_photoabs_h_SMLO.dat
    table = np.array(
        [
            [4.1, 0.208e-07],
            [8.1, 0.148e-06],
            [12.1, 0.115e-05],
            [14.1, 0.170e-05],
            [16.1, 0.139e-05],
            [20.1, 0.377e-06],
            [28.1, 0.940e-07],
        ]
    )
    expected = psf_to_cross_section(table[:, 0], table[:, 1])
    got = photoabsorption_cross_section(table[:, 0], params, LorentzianModel.SMLO)
    # the table has three significant digits
    np.testing.assert_allclose(got, expected, rtol=6e-3)


def test_psf_conversion_constant() -> None:
    """Sigma = E f / 8.674e-8 (the standard conversion constant)."""
    assert psf_to_cross_section(1.0, 8.674e-8) == pytest.approx(1.0, rel=1e-3)


def test_slo_integral_obeys_trk_sum_rule() -> None:
    """The SLO integral is (pi/2) sigma_r Gamma_r = S x TRK."""
    params = GdrParameters(62, 148, (GdrComponent(15.0, 5.0, 1.2),))
    energy = np.linspace(1e-3, 2000.0, 400_001)
    integral = np.trapezoid(
        photoabsorption_cross_section(energy, params, LorentzianModel.SLO), energy
    )
    assert integral == pytest.approx(1.2 * trk_sum_rule(62, 148), rel=5e-3)


def test_cross_section_is_non_negative_and_zero_at_zero_energy() -> None:
    """Photoabsorption is physical: >= 0 everywhere and vanishing as E -> 0."""
    params = gdr_systematics(66, 162, 0.292)
    energy = np.linspace(0.0, 40.0, 401)
    sigma = photoabsorption_cross_section(energy, params)
    assert np.all(sigma >= 0)
    assert sigma[0] == 0.0
