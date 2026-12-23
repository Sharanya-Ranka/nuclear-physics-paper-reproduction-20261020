"""Model configuration: the PINN (paper Section 3) and the GBDT (paper Section 4).

Values quoted in the paper are marked "paper". Values the paper does not give but that we
inferred from its figures are marked "inferred" (see DECISIONS.md). Values
that are our own choice are marked "choice". DECISIONS.md discusses each of them.
"""

from dataclasses import dataclass, field
from enum import StrEnum


class LorentzPoints(StrEnum):
    """Where the Lorentzian prior is compared with the network output."""

    DATA = "data"  # at the (normalised) energies of the measured points
    GRID = "grid"  # on a uniform grid over the normalised data range [0, 1]


class ResonancePrior(StrEnum):
    """Shape of the resonance prior that the network is pulled towards.

    NOTE: only LORENTZIAN is part of the paper. SMLO is an extra option added on top of
    the reproduction (it is NOT in Besnard-Vauterin et al. 2025); see ``models/pinn.py``.
    """

    # paper: symmetric Cauchy G^2 / ((E - E0)^2 + G^2) in normalised energy
    LORENTZIAN = "lorentzian"
    # NOT in the paper (extra): Simplified Modified Lorentzian (RIPL-3 / Plujko et al.),
    # sigma(E) = G_r E^2 G(E) / ((E^2 - E0^2)^2 + E^2 G(E)^2), G(E) = G_r E / E0 (T = 0),
    # evaluated in MeV. Its width grows with energy, so the prior has a skewed high tail.
    SMLO = "smlo"


class SigmaNormalisation(StrEnum):
    """How the cross section is mapped to [0, 1]."""

    # sigma / max(sigma): 0 still means "no cross section", which is what the threshold
    # penalty pushes towards. Matches the epoch-0 data loss of the paper's Fig. 5.
    ZERO_TO_MAX = "zero_to_max"
    # (sigma - min) / (max - min): the literal reading of "min-max normalised"
    MIN_TO_MAX = "min_to_max"


@dataclass(frozen=True)
class PinnConfig:
    """Physics-informed neural network fitted to one isotope's EXFOR data."""

    # --- architecture -------------------------------------------------------------
    hidden_layers: int = 5  # paper: "five hidden layers"
    hidden_width: int = 64  # paper: "of 64 neurons each"
    # paper: Tanh. The output layer is linear (choice); the paper's figures show exact
    # zeros below S_n, so the prediction is clamped and masked (see output_mask below)
    # --- optimisation ---------------------------------------------------------------
    learning_rate: float = 1.0e-3  # paper
    epochs: int = 4000  # paper
    # full batch, no shuffling: paper
    # --- loss weights: L = L_data + l1 L_lorentz + l2 L_mono + l3 L_threshold -------
    lambda_data: float = 1.0  # inferred (Fig. 5 legend)
    lambda_lorentz: float = 0.1  # inferred (Fig. 5 legend "x 0.1")
    lambda_mono: float = 1.0  # inferred (Fig. 5 legend "x 1")
    lambda_threshold: float = 1.0  # inferred (Fig. 5 legend "x 1")
    # --- Lorentzian prior L(E) = G^2 / ((E - E0)^2 + G^2) ---------------------------
    # paper: "a fixed width (typically 0.1 MeV)". Fig. 5's epoch-0 Lorentz loss (~0.18)
    # is only reproduced with 0.1 in *normalised* energy units (0.01 with 0.1 MeV).
    lorentz_gamma_norm: float = 0.1  # inferred
    # the literal reading, a width in MeV; replaces lorentz_gamma_norm when set (e.g. 0.1)
    lorentz_gamma_mev: float | None = None
    lorentz_points: LorentzPoints = LorentzPoints.DATA  # inferred (0.20 data vs 0.16 grid)
    lorentz_grid_size: int = 300  # used only with LorentzPoints.GRID
    # --- shape of the resonance prior -------------------------------------------------
    # NOT PART OF THE PAPER (extra, added on top of the reproduction). The paper uses the
    # Lorentzian above; LORENTZIAN (default) reproduces it unchanged. ResonancePrior.SMLO
    # (CLI: --prior smlo) swaps in a Simplified Modified Lorentzian with the same E0, peak
    # value 1 and the same width at the peak (FWHM = 2 * lorentz_gamma_norm * data range in
    # MeV); only the shape changes. Every other loss term, weight and setting is unchanged
    # (lambda_lorentz then weights the SMLO term), and the results go to
    # results/<profile>-smlo/ so they never overwrite the paper reproduction.
    resonance_prior: ResonancePrior = ResonancePrior.LORENTZIAN  # paper (SMLO: extra)
    # E0 = "normalised peak energy". Inferred: the energy of the *largest data point*
    # (window 1). With it, V-51 reproduces all of Fig. 5: Lorentz loss 0.184 -> 0.0331
    # (paper ~0.18 -> ~0.034), data loss -> 0.0050 (paper ~0.0055). A 15-point running
    # median gives a final Lorentz loss of 0.0157, half the paper's. The paper's fitted
    # peaks also sit at the largest point's energy (Ni-60 17.8 vs 18.0 MeV, Pb-208 13.57 vs
    # 13.64). Set > 1 for a running median (robust to outliers, our earlier choice).
    peak_smoothing_points: int = 1  # inferred
    # --- monotonicity penalty: mean(relu(d sigma / d E)^2) above the peak -------------
    mono_points: int = 200  # choice: uniform points between E0 and the top of the data
    # --- threshold penalty ----------------------------------------------------------------
    threshold_points: int = 100  # paper: "a synthetic set of 100 energy points below S_n"
    resample_threshold_points: bool = True  # choice: new random points every epoch
    # --- normalisation ------------------------------------------------------------------
    sigma_normalisation: SigmaNormalisation = SigmaNormalisation.ZERO_TO_MAX  # choice
    # --- prediction ------------------------------------------------------------------------
    grid_min_mev: float = 0.0  # paper: "uniform grid from 0 to 30 MeV"
    grid_max_mev: float = 30.0
    grid_step_mev: float = 0.1  # paper: "sampled every 0.1 MeV"
    # clamp negative outputs to 0 and set sigma = 0 below S_n in the *predictions*
    # (inferred: the paper's curves are exactly 0 below S_n and jump at S_n)
    output_mask: bool = True
    # --- bookkeeping -----------------------------------------------------------------------
    seed: int = 1234  # choice (the paper gives no seed)
    log_every_epochs: int = 500  # DEBUG log of the loss components
    n_workers: int = 0  # 0 = number of CPUs - 1 (one isotope per process)
    # "auto": a CUDA GPU if PyTorch sees one (all isotopes trained together as one batched
    # network, see training/pinn_batched.py), otherwise parallel CPU processes
    device: str = "auto"


@dataclass(frozen=True)
class GbdtConfig:
    """XGBoost regression on the PINN curves (paper Section 4.2, taken from its ref. [17])."""

    n_estimators: int = 1200  # paper
    max_depth: int = 8  # paper
    learning_rate: float = 0.008  # paper
    subsample: float = 0.18236  # paper ("row and column subsampling")
    # paper: "Row and column subsampling: 0.18236". Read literally that is also
    # colsample_bytree = 0.18236, but then each tree sees ~6 of the 34 features (often not
    # the energy) and the final *training* RMSE stays at 19 mb, against 4.3 mb in Fig. 9.
    # Row subsampling alone gives 2.8-3.0 mb (stable across splits), and colsample_bylevel /
    # _bynode = 0.18 give 9-10 mb. So we infer rows only. Set 0.18236 for the literal reading.
    colsample_bytree: float = 1.0  # inferred
    objective: str = "reg:squarederror"  # paper: "Objective: RMSE"
    eval_metric: str = "rmse"
    # paper: "Early stopping based on validation RMSE"; the patience is not given (choice)
    early_stopping_rounds: int = 100
    # paper: 80 / 10 / 10 % of isotopes for train / validation / test
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    seed: int = 42  # choice
    # confidence bands: "retrained 100 times ... a fixed test isotope and a different
    # surrounding set of training/validation nuclides ... a different random seed"
    ci_runs: int = 100  # paper
    ci_level: float = 0.99  # paper: the legends of Figs. 12 and 14 say "99% CI"
    # "per_isotope": the paper's procedure. Each shown isotope with data is held out alone;
    # isotopes without data need nothing held out. "joint": every run holds out *all* shown
    # isotopes with data at once, so one ensemble serves every figure (8x faster), but
    # Y-88, for example, is then predicted without its neighbour Y-89. See DECISIONS.md.
    ci_mode: str = "per_isotope"  # paper
    n_jobs: int = 0  # 0 = all CPUs
    # "auto": the GPU if XGBoost was built with CUDA and an NVIDIA GPU is present (~90x
    # faster here: 4 s instead of 6 min per model); "cpu" / "cuda" force one. GPU and CPU
    # "hist" trees differ slightly (validation RMSE 23.7 vs 23.0 mb on the same split).
    device: str = "auto"


@dataclass(frozen=True)
class Showcase:
    """Isotopes the paper shows; the verification step reproduces each of these figures."""

    # Figs. 3 and 4 (PINN fits) and Figs. 5 and 6 (V-51 loss curves, constrained vs not)
    pinn_well_measured: tuple[str, ...] = ("Ni-60", "Pb-208")
    pinn_sparse: tuple[str, ...] = ("Si-30", "U-233")
    pinn_loss_example: str = "V-51"
    # Fig. 12: isotopes with experimental data
    gbdt_with_data: tuple[str, ...] = ("Sc-45", "Mn-55", "Cu-65", "Pb-208")
    # Fig. 13: yttrium chain
    gbdt_yttrium: tuple[str, ...] = ("Y-87", "Y-88", "Y-89", "Y-90", "Y-91", "Y-92")
    # Fig. 14 and 15: actinides
    gbdt_uranium: tuple[str, ...] = ("U-235", "U-238")
    gbdt_actinides: tuple[str, ...] = ("Pa-231", "Am-243", "Cm-247", "Pu-240")
    # Fig. 16: far from stability
    gbdt_exotic: tuple[str, ...] = ("Rb-94", "I-137")

    def all_gbdt(self) -> tuple[str, ...]:
        """Every isotope that gets a GBDT prediction figure."""
        return (
            *self.gbdt_with_data,
            *self.gbdt_yttrium,
            *self.gbdt_uranium,
            *self.gbdt_actinides,
            *self.gbdt_exotic,
        )


@dataclass(frozen=True)
class ModelConfig:
    """All model settings."""

    pinn: PinnConfig = field(default_factory=PinnConfig)
    gbdt: GbdtConfig = field(default_factory=GbdtConfig)
    showcase: Showcase = field(default_factory=Showcase)
