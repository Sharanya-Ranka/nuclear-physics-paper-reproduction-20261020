"""Settings of the corrected model. Nothing here affects the reproduction of the paper."""

from dataclasses import dataclass, field

# more parallel fits than this overheat the laptop this project runs on
MAX_WORKERS = 4


@dataclass(frozen=True)
class CorrectedPinnConfig:
    """sigma(E) = sigma_phys(E) exp(a + f(E)); see ``models/corrected_pinn.py``."""

    # --- network f ---------------------------------------------------------------------
    hidden_layers: int = 2
    hidden_width: int = 32
    # fixed energy scale, the same for every isotope: x = (E - centre) / scale
    energy_centre_mev: float = 15.0
    energy_scale_mev: float = 7.5
    # --- prior on f: a smooth random function around 0 -----------------------------------
    f_sd: float = 0.5  # typical size of f, a log-ratio (0.5: a factor of 1.6)
    f_length_mev: float = 2.0  # energies over which f varies
    # --- prior on the amplitude a, wide because it stands in for losses to protons,
    # alphas and fission, which sigma_phys leaves out
    amplitude_sd: float = 1.0
    # --- likelihood ----------------------------------------------------------------------
    t_dof: float = 4.0  # Student-t degrees of freedom
    # added in quadrature to every uncertainty, as a fraction of the data set's largest value
    error_floor: float = 0.02
    # normalisation uncertainty of a data set, by photon source
    norm_sd_lcs: float = 0.05
    norm_sd_other: float = 0.15
    # a data set counts as at most one independent point per this energy step
    point_spacing_mev: float = 0.25
    # --- sum rule: soft upper bound on the integral from S_n to 30 MeV, in TRK units
    trk_limit: float = 1.3
    trk_softness: float = 0.1
    # --- optimisation ----------------------------------------------------------------------
    epochs: int = 1500
    learning_rate: float = 3.0e-2  # decays to 1 % of this value (cosine)
    # --- ensemble ----------------------------------------------------------------------------
    members: int = 20
    seed: int = 2025
    # width of the energy blocks resampled or left out if an isotope has one data set only
    block_mev: float = 2.0
    # networks trained together on one device
    max_batch: int = 600
    device: str = "auto"
    # --- prediction grid -----------------------------------------------------------------------
    grid_step_mev: float = 0.1
    grid_max_mev: float = 30.0


@dataclass(frozen=True)
class CorrectedGbdtConfig:
    """Trees that predict ln(sigma / sigma_phys); see ``models/corrected_gbdt.py``."""

    # tuned on inner folds: (max_depth, min_child_weight, learning_rate)
    candidates: tuple[tuple[int, float, float], ...] = tuple(
        (depth, child, rate) for depth in (2, 3, 5) for child in (1.0, 5.0) for rate in (0.03, 0.1)
    )
    max_trees: int = 600  # the number used is tuned too, on the same inner folds
    tree_step: int = 25  # ... in steps of this size
    subsample: float = 0.7
    colsample_bytree: float = 0.7
    reg_lambda: float = 1.0
    inner_folds: int = 5
    # targets are thinned to this energy step: neighbouring grid points say the same thing
    target_step_mev: float = 0.5
    # smallest uncertainty of a target ln(sigma / sigma_phys)
    target_floor: float = 0.1
    # models per prediction: ensemble member x resampled isotopes
    members: int = 20
    levels: tuple[float, ...] = (0.68, 0.95)
    seed: int = 7
    n_jobs: int = 1  # threads per model; folds run in parallel instead
    workers: int = MAX_WORKERS


@dataclass(frozen=True)
class CorrectedConfig:
    """All settings of the corrected pipeline."""

    pinn: CorrectedPinnConfig = field(default_factory=CorrectedPinnConfig)
    gbdt: CorrectedGbdtConfig = field(default_factory=CorrectedGbdtConfig)
    # Candidates (f_sd, f_length_mev) for the prior of f. One pair is used for all isotopes:
    # the one with the lowest mean over isotopes of the log score on left-out data (``nll`` in
    # ``training/left_out.py``), every isotope counting once.
    settings: tuple[tuple[float, float], ...] = tuple(
        (sd, length) for sd in (0.25, 0.5, 1.0) for length in (1.0, 2.0, 4.0)
    )
