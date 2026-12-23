"""Physics-informed neural network for one isotope's (gamma,n) cross section (paper Sec. 3).

The network maps a normalised photon energy to a normalised cross section and is trained
on the full data set of one isotope (no batches) with

    L = l_data L_data + l_lorentz L_lorentz + l_mono L_mono + l_threshold L_threshold

* ``L_data``      MSE between network and (normalised) EXFOR points;
* ``L_lorentz``   MSE between network and the fixed Cauchy prior
                  ``L(E) = G^2 / ((E - E0)^2 + G^2)`` (peak value 1, normalised units);
                  optionally (NOT in the paper, extra) an SMLO prior instead, see ``smlo``;
* ``L_mono``      mean of ``relu(d sigma / d E)^2`` on points above the peak E0 (a rising
                  tail is penalised, a falling one is free), derivative by autograd;
* ``L_threshold`` mean of ``sigma^2`` on 100 random energies below S_n.

Everything here is in *normalised* units:
    E_norm     = (E - E_min) / (E_max - E_min)        over this isotope's training data
    sigma_norm = sigma / sigma_max                    (ZERO_TO_MAX, default) or
                 (sigma - sigma_min) / (sigma_max - sigma_min)   (MIN_TO_MAX)
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from vauterin_repro.config.models import (
    LorentzPoints,
    PinnConfig,
    ResonancePrior,
    SigmaNormalisation,
)


@dataclass(frozen=True)
class Normaliser:
    """Min-max maps between physical units (MeV, mb) and the network's [0, 1] units."""

    e_min: float
    e_max: float
    s_min: float
    s_max: float

    @classmethod
    def fit(cls, energy: np.ndarray, sigma: np.ndarray, mode: SigmaNormalisation) -> "Normaliser":
        """Normaliser of one isotope's training data."""
        s_min = float(sigma.min()) if mode is SigmaNormalisation.MIN_TO_MAX else 0.0
        return cls(float(energy.min()), float(energy.max()), s_min, float(sigma.max()))

    def energy(self, e_mev: np.ndarray | float) -> np.ndarray | float:
        """MeV -> normalised energy (values outside the data range fall outside [0, 1])."""
        return (e_mev - self.e_min) / (self.e_max - self.e_min)

    def sigma(self, s_mb: np.ndarray) -> np.ndarray:
        """Mb -> normalised cross section."""
        return (s_mb - self.s_min) / (self.s_max - self.s_min)

    def sigma_inverse(self, s_norm: np.ndarray) -> np.ndarray:
        """Normalised cross section -> mb."""
        return s_norm * (self.s_max - self.s_min) + self.s_min


def peak_energy_norm(e_norm: np.ndarray, s_norm: np.ndarray, window: int) -> float:
    """E0: normalised energy where a running median of the data peaks.

    The paper only says "E0 is the normalised peak energy". A plain argmax would lock onto
    the largest single (possibly outlying) point; the running median over ``window``
    neighbouring points (in energy order) is robust to that.
    """
    order = np.argsort(e_norm)
    s_sorted = s_norm[order]
    half = window // 2
    smoothed = np.array(
        [np.median(s_sorted[max(0, i - half) : i + half + 1]) for i in range(len(s_sorted))]
    )
    return float(e_norm[order][int(np.argmax(smoothed))])


def lorentzian(e_norm: torch.Tensor, e0: float, gamma: float) -> torch.Tensor:
    """Cauchy (Lorentzian) prior with peak value 1 at e0 and half width gamma."""
    return gamma**2 / ((e_norm - e0) ** 2 + gamma**2)


# NOTE: NOT PART OF THE PAPER. The SMLO prior below is an extra option added on top of the
# reproduction (config: PinnConfig.resonance_prior = ResonancePrior.SMLO, CLI --prior smlo).
# The paper only uses the Lorentzian above.
def smlo(
    e_mev: torch.Tensor, e0_mev: torch.Tensor | float, width_mev: torch.Tensor | float
) -> torch.Tensor:
    """Simplified Modified Lorentzian (SMLO, RIPL-3 / Plujko et al.) with peak value 1 at e0.

    sigma(E) = W E^2 G(E) / ((E^2 - E0^2)^2 + E^2 G(E)^2),  G(E) = W E / E0  (T = 0 limit),
    i.e. the photo-absorption SMLO with sigma_r = 1, W = Gamma_r the FWHM at the peak. Unlike
    the symmetric Cauchy prior it needs *absolute* energies (MeV), because the width scales
    with E: the low-energy side falls faster and the high-energy tail is wider.
    Same formula as PR #2 of the original repository (``standard_modified_lorentzian``).
    """
    e = torch.clamp(e_mev, min=0.0)
    e2 = e**2
    width = width_mev * e / e0_mev
    num = width_mev * e2 * width
    den = (e2 - e0_mev**2) ** 2 + e2 * width**2
    return torch.where(den > 0, num / den.clamp(min=1e-30), torch.zeros_like(e))


def resonance_prior(
    e_norm: torch.Tensor,
    e0_norm: torch.Tensor | float,
    e_min_mev: torch.Tensor | float,
    e_span_mev: torch.Tensor | float,
    config: PinnConfig,
) -> torch.Tensor:
    """Prior target at normalised energies ``e_norm`` (shape set by ``config.resonance_prior``).

    LORENTZIAN (paper): the Cauchy prior in normalised units, half width lorentz_gamma_norm.
    SMLO (extra, not in the paper): same peak position (E0) and same width at the peak, i.e.
    FWHM = 2 * lorentz_gamma_norm * (E_max - E_min) in MeV, but evaluated in MeV with the
    SMLO's energy-dependent width. All arguments broadcast (floats for one isotope, (B,1,1)
    tensors in the batched GPU trainer).
    """
    if config.resonance_prior is ResonancePrior.LORENTZIAN:
        gamma = config.lorentz_gamma_norm
        if config.lorentz_gamma_mev is not None:
            gamma = config.lorentz_gamma_mev / e_span_mev  # type: ignore[assignment]
        return lorentzian(e_norm, e0_norm, gamma)  # type: ignore[arg-type]
    e_mev = e_min_mev + e_norm * e_span_mev
    e0_mev = e_min_mev + e0_norm * e_span_mev
    fwhm_mev = 2.0 * config.lorentz_gamma_norm * e_span_mev
    return smlo(e_mev, e0_mev, fwhm_mev)


class PinnNet(nn.Module):
    """Fully connected network: 1 -> [width, Tanh] x layers -> 1 (linear output)."""

    def __init__(self, layers: int, width: int) -> None:
        """Build the MLP (PyTorch default initialisation)."""
        super().__init__()
        modules: list[nn.Module] = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(layers - 1):
            modules += [nn.Linear(width, width), nn.Tanh()]
        modules.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*modules)

    def forward(self, e_norm: torch.Tensor) -> torch.Tensor:
        """Normalised energy (n, 1) -> normalised cross section (n, 1)."""
        return self.net(e_norm)


@dataclass
class IsotopeProblem:
    """Everything the loss of one isotope needs, already normalised."""

    label: str
    z: int
    a: int
    s_n: float | None  # MeV; None when no AME2020 mass is known
    energy_mev: np.ndarray
    sigma_mb: np.ndarray
    norm: Normaliser
    e0_norm: float

    @classmethod
    def build(
        cls,
        label: str,
        z: int,
        a: int,
        s_n: float | None,
        energy_mev: np.ndarray,
        sigma_mb: np.ndarray,
        config: PinnConfig,
    ) -> "IsotopeProblem":
        """Normalise the data and locate the peak."""
        norm = Normaliser.fit(energy_mev, sigma_mb, config.sigma_normalisation)
        e0 = peak_energy_norm(
            np.asarray(norm.energy(energy_mev)), norm.sigma(sigma_mb), config.peak_smoothing_points
        )
        s_n_ok = s_n if s_n is not None and np.isfinite(s_n) and s_n > 0 else None
        return cls(label, z, a, s_n_ok, energy_mev, sigma_mb, norm, e0)

    @property
    def e0_mev(self) -> float:
        """Peak energy in MeV."""
        return self.norm.e_min + self.e0_norm * (self.norm.e_max - self.norm.e_min)


class PinnLoss:
    """The four loss components of one isotope (unweighted) and their weighted sum."""

    def __init__(
        self,
        problem: IsotopeProblem,
        config: PinnConfig,
        generator: torch.Generator,
        *,
        constrained: bool = True,
    ) -> None:
        """Pre-compute the fixed tensors (data, prior, tail points)."""
        self.problem, self.config, self.generator = problem, config, generator
        self.constrained = constrained
        norm = problem.norm
        self.e_data = torch.tensor(norm.energy(problem.energy_mev), dtype=torch.float32).view(
            -1, 1
        )
        self.s_data = torch.tensor(norm.sigma(problem.sigma_mb), dtype=torch.float32).view(-1, 1)
        # Lorentz prior: at the data energies, or on a uniform grid over the data range
        if config.lorentz_points is LorentzPoints.DATA:
            self.e_lorentz = self.e_data
        else:
            self.e_lorentz = torch.linspace(0.0, 1.0, config.lorentz_grid_size).view(-1, 1)
        # Lorentzian (paper) or SMLO (extra, not in the paper) depending on resonance_prior
        self.l_target = resonance_prior(
            self.e_lorentz, problem.e0_norm, norm.e_min, norm.e_max - norm.e_min, config
        )
        # monotonicity: uniform points from the peak to the top of the data range. If the
        # peak is the last point there is no tail to constrain (term = 0, never NaN).
        n_tail = config.mono_points if problem.e0_norm < 1.0 else 0
        self.e_tail = torch.linspace(problem.e0_norm, 1.0, max(n_tail, 1)).view(-1, 1)
        self.has_tail = n_tail > 0
        self.e_below = self._threshold_points()

    def _threshold_points(self) -> torch.Tensor | None:
        """``threshold_points`` uniform random energies in [0, S_n), normalised."""
        if self.problem.s_n is None:
            return None
        u = torch.rand(self.config.threshold_points, 1, generator=self.generator)
        return torch.as_tensor(
            self.problem.norm.energy(u.numpy() * self.problem.s_n), dtype=torch.float32
        )

    def components(self, net: nn.Module) -> dict[str, torch.Tensor]:
        """Unweighted loss components (these are what the paper's Fig. 5 plots)."""
        zero = torch.zeros(())
        out = {"data": torch.mean((net(self.e_data) - self.s_data) ** 2)}
        out["lorentz"] = torch.mean((net(self.e_lorentz) - self.l_target) ** 2)
        if self.has_tail:
            e_tail = self.e_tail.clone().requires_grad_(True)
            s_tail = net(e_tail)
            (ds_de,) = torch.autograd.grad(s_tail.sum(), e_tail, create_graph=True)
            out["mono"] = torch.mean(torch.relu(ds_de) ** 2)
        else:
            out["mono"] = zero
        if self.e_below is not None:
            if self.config.resample_threshold_points:
                self.e_below = self._threshold_points()
            out["threshold"] = torch.mean(net(self.e_below) ** 2)
        else:
            out["threshold"] = zero
        return out

    def total(self, comps: dict[str, torch.Tensor]) -> torch.Tensor:
        """Weighted sum. Unconstrained fits (paper Fig. 6, red curve) use the data term only."""
        c = self.config
        if not self.constrained:
            return c.lambda_data * comps["data"]
        return (
            c.lambda_data * comps["data"]
            + c.lambda_lorentz * comps["lorentz"]
            + c.lambda_mono * comps["mono"]
            + c.lambda_threshold * comps["threshold"]
        )


@torch.no_grad()
def predict_mb(
    net: nn.Module, problem: IsotopeProblem, energy_mev: np.ndarray, *, mask: bool
) -> np.ndarray:
    """Network prediction in mb at ``energy_mev``.

    With ``mask``: negative values are clamped to 0 and sigma = 0 below S_n (the paper's
    curves are exactly 0 below threshold and jump at S_n, which a smooth Tanh network
    cannot do on its own).
    """
    e = torch.tensor(problem.norm.energy(energy_mev), dtype=torch.float32).view(-1, 1)
    sigma = problem.norm.sigma_inverse(net(e).numpy().ravel())
    if mask:
        sigma = np.clip(sigma, 0.0, None)
        if problem.s_n is not None:
            sigma = np.where(energy_mev < problem.s_n, 0.0, sigma)
    return sigma
