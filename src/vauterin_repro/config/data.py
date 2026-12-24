"""Data configuration: pinned sources, directory layout and the EXFOR selection rules.

Every external input is pinned to an immutable version (a git commit, or a SHA-256
checksum recorded in ``data/sources.lock.json``), so a fresh clone fetches byte-identical
inputs. Every data decision is a named, documented setting in this file; nothing is
hidden inside the readers. ``DECISIONS.md`` explains why each value was chosen.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

# --------------------------------------------------------------------------------------
# Source pins
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExforJsonSource:
    """EXFOR as one JSON document per entry (IAEA-NDS/exfor_json), pinned to a commit.

    Only the EXFOR areas that hold photonuclear data are fetched with a sparse git checkout
    (~52 MB): G, K, L and M.
    """

    repo_url: str = "https://github.com/IAEA-NDS/exfor_json.git"
    commit: str = "36b38778d9feb27d0142cd052f078ad2452c2e31"  # 2026-09-08
    areas: tuple[str, ...] = ("G", "K", "L", "M")


@dataclass(frozen=True)
class AmdcSource:
    """AME2020 mass table and NUBASE2020 from the Atomic Mass Data Center (IAEA mirror).

    These are fixed publications (the 2020 evaluation is never revised in place);
    their SHA-256 is still checked against the lock file so that any change on the
    server stops the fetch.
    """

    base_url: str = "https://www-nds.iaea.org/amdc/ame2020"
    mass_file: str = "mass_1.mas20.txt"  # mass excess, binding energy per nucleon
    nubase_file: str = "nubase_4.mas20.txt"  # ground-state spin, parity, half-life


@dataclass(frozen=True)
class Ripl4Source:
    """Individual files of the RIPL-4 GitHub release (IAEA-NDS/RIPL-4) at a fixed commit.

    Only the model tables needed for the paper's Table 2 features are downloaded:
    * FRDM2012: microscopic (shell + pairing) energy, quadrupole deformation beta2;
    * BSkG3 (HFB): axial and triaxial deformation (beta20, gamma) and charge radius;
    * BSkG3 neutron/proton densities, one file per Z, for the neutron and proton rms radii.
    """

    raw_base_url: str = "https://raw.githubusercontent.com/IAEA-NDS/RIPL-4"
    commit: str = "9fab0be31484d5c920e243524153b8f565b03693"  # 2026-11-13
    frdm_file: str = "masses/mass-frdm12.dat"
    bskg3_file: str = "masses/mass-bskg3.dat"
    # measured resonances (first entry of a nuclide = recommended one), and the abundances that
    # give natural elements a mean mass number: only to fit the global formula again
    resonance_file: str = "gamma/gdr_parameters&errors_exp_smlo.dat"
    abundance_file: str = "masses/abundance.dat"
    density_template: str = "masses/Density-bskg3/z{z:03d}.dat"
    # densities are needed for every Z that can appear as a target or a daughter:
    # the PINN scope (A >= 30 means Z >= ~12) up to the heaviest prediction (Cm, Z = 96)
    density_z_min: int = 8
    density_z_max: int = 100


# --------------------------------------------------------------------------------------
# EXFOR selection
# --------------------------------------------------------------------------------------


class SelectionProfile(StrEnum):
    """Which EXFOR tables count as "(gamma,n) cross-section" data.

    ``PAPER`` is what reproduces the data clouds of the paper's figures (point for point
    for Ni-60, Pb-208 and U-233). ``CLEAN`` is the physically consistent alternative
    (total cross sections only, no evaluations). ``CORRECTED`` adds the rules of the
    corrected model: see ``ExforSelection.for_profile`` and ``Scope.for_profile``.
    """

    PAPER = "paper"
    CLEAN = "clean"
    CORRECTED = "corrected"


@dataclass(frozen=True)
class ExforSelection:
    """Rules deciding which EXFOR data points enter the PINN fits.

    The defaults are the ``paper`` profile; ``for_profile`` builds either profile.
    """

    profile: SelectionProfile = SelectionProfile.PAPER
    # SF5 "PAR" = partial cross section, e.g. (gamma,n0) to the residual ground state.
    # Physically a subset of the total, but the paper's Pb-208 figure contains it (L0243).
    include_partial_par: bool = True
    # isomer/level-specific residual (e.g. 47-AG-106-M): also a partial cross section; a
    # plain "(G,N) + SIG" filter in x4i3 keeps it, so the paper profile keeps it too
    include_isomer_partial: bool = True
    # SF9 = EVAL (e.g. Varlamov evaluations): present in the paper's Ni-60 and V-51 clouds
    include_evaluated: bool = True
    # ((G,N)+(G,N+P)) sums: the classic Livermore/Saclay "(gamma,1n)" data. Without them
    # V-51 and Si-30 would have no data at all, yet the paper fits both.
    include_n_plus_np_sum: bool = True
    # SF8 values accepted. None: monoenergetic / tagged / annihilation photons.
    # BRS: cross section unfolded from bremsstrahlung yields, given versus photon energy,
    # so a genuine sigma(E). BRA / AV / SPA (flux averages) and REL (relative) are rejected.
    accepted_sf8: tuple[str | None, ...] = (None, "BRS")
    # only data given versus photon energy (EN / EN-MEAN); tables given versus a
    # bremsstrahlung end-point energy only (EN-MAX) are flux averages, not sigma(E)
    require_photon_energy: bool = True
    # individual data sets excluded by hand, each with the reason (see DECISIONS.md):
    # G0003-003-0: one Pb-208 point coded at EN = 262 keV (far below S_n = 7.37 MeV). It
    # is not in the paper's Fig. 3, and keeping it would stretch Pb-208's energy
    # normalisation from 6.7-30 MeV to 0.26-30 MeV (changing Gamma in MeV by 30%).
    exclude_datasets: tuple[str, ...] = ("G0003-003-0",)
    # whole entries excluded although not coded EVAL (none for the paper's profile)
    exclude_entries: tuple[str, ...] = ()
    # (g,n)+(g,np) sums of nuclei with Z below this value are kept only up to the (g,np)
    # threshold S_np; for heavier nuclei the Coulomb barrier suppresses (g,np). None: no cut
    np_sum_z_cut: int | None = None
    # drop points at or below S_n (beam resolution, not cross section) and nuclei without S_n
    require_above_threshold: bool = False
    # data units understood, with their factor to millibarn
    accepted_data_units: dict[str, float] = field(
        default_factory=lambda: {"MB": 1.0, "B": 1.0e3, "MILLI-B": 1.0, "MICRO-B": 1.0e-3}
    )

    @classmethod
    def for_profile(cls, profile: SelectionProfile) -> "ExforSelection":
        """Selection rules of a named profile."""
        if profile is SelectionProfile.CLEAN:
            return cls(
                profile=profile,
                include_partial_par=False,
                include_isomer_partial=False,
                include_evaluated=False,
            )
        if profile is SelectionProfile.CORRECTED:
            return cls(
                profile=profile,
                include_partial_par=False,
                include_isomer_partial=False,
                include_evaluated=False,
                # M0768 (Varlamov 2009, Sn isotopes) is coded DERIV, but its EXFOR comment
                # says "the evaluated data for (g,n) and (g,2n) ... were obtained"
                exclude_entries=("M0768",),
                np_sum_z_cut=40,
                require_above_threshold=True,
            )
        return cls(profile=profile)


@dataclass(frozen=True)
class Scope:
    """Which nuclei and energies are kept (paper Section 3.1)."""

    # The text says "Only isotopes within the mass range 30 <= A <= 250", but the paper's
    # Figs. 7 and 8 contain ~150 isotopes down to Li-6 (Z = 3), which is what we get when
    # only H and He are excluded (A >= 6: 148 isotopes; A >= 30: 125). We follow the
    # figures; `--a-min 30` follows the text. See DECISIONS.md.
    a_min: int = 6
    a_max: int = 250
    # "... more than 20 valid measurement points were retained for PINN fitting"
    min_valid_points: int = 21
    # the PINN predictions are made on 0-30 MeV, and all figures stop at 30 MeV
    e_max_mev: float = 30.0
    # "Zero or negative cross-section values were removed" (text of Section 3.1). The
    # paper's figures still *show* negative points, so they are kept in the data table
    # (flagged) and removed only from the PINN training set.
    drop_nonpositive_for_training: bool = True

    @classmethod
    def for_profile(cls, profile: SelectionProfile) -> "Scope":
        """Scope of a named profile.

        The corrected profile takes A >= 30 from the paper's text (light nuclei have no
        single collective resonance) and keeps values <= 0: a measured value scatters
        around a small true value, and removing the negative half biases the mean upwards.
        """
        if profile is SelectionProfile.CORRECTED:
            return cls(a_min=30, drop_nonpositive_for_training=False)
        return cls()


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataPaths:
    """Directory layout: raw (fetched, immutable) -> interim -> processed -> results."""

    root: Path = Path("data")
    raw: Path = Path("data/raw")
    interim: Path = Path("data/interim")
    # processed data and results are kept per selection profile (paper / clean), so the
    # two can be compared; ``for_profile`` sets them
    processed: Path = Path("data/processed/paper")
    results: Path = Path("results/paper")
    lock_file: Path = Path("data/sources.lock.json")
    # checksums of the evaluated libraries (comparison only)
    library_lock_file: Path = Path("data/libraries.lock.json")
    # reference material taken from the paper (committed): extracted figures, digitised
    # curves, and the numbers quoted in the text
    reference: Path = Path("reference")
    paper_pdf: Path = Path(
        "docs/2025-vauterin-data-driven-model-n-pred-of-xs-c-NN-n-grad-boost-dt.pdf"
    )

    @classmethod
    def for_profile(cls, profile: "SelectionProfile") -> "DataPaths":
        """Paths with the processed/results folders of one selection profile."""
        return cls(
            processed=Path(f"data/processed/{profile.value}"),
            results=Path(f"results/{profile.value}"),
        )

    @property
    def reports(self) -> Path:
        """Tables explaining the processed data (drop reasons, per-isotope counts)."""
        return self.processed / "reports"

    @property
    def exfor_json_dir(self) -> Path:
        """Sparse checkout of exfor_json."""
        return self.raw / "exfor_json"

    @property
    def amdc_dir(self) -> Path:
        """AME2020 / NUBASE2020 text files."""
        return self.raw / "amdc"

    @property
    def ripl4_dir(self) -> Path:
        """RIPL-4 subset, keeping the repository's directory layout."""
        return self.raw / "ripl4"

    @property
    def figures(self) -> Path:
        """All generated figures."""
        return self.results / "figures"


@dataclass(frozen=True)
class DataConfig:
    """Complete data configuration."""

    paths: DataPaths = field(default_factory=DataPaths)
    exfor_json: ExforJsonSource = field(default_factory=ExforJsonSource)
    amdc: AmdcSource = field(default_factory=AmdcSource)
    ripl4: Ripl4Source = field(default_factory=Ripl4Source)
    selection: ExforSelection = field(default_factory=ExforSelection)
    scope: Scope = field(default_factory=Scope)
    http_timeout_s: float = 120.0
