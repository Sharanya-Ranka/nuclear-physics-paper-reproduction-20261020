"""The GBDT input features of the paper's Table 2, for every nuclide.

Table 2 lists feature *names* but not their sources. Each feature below is computed from a
pinned, data-independent table (no feature is fitted to photonuclear data, so there is no
target leakage; see the sister repository's llm_discussion/data-leakage.md):

=====================  =====================================================  ==============
Table 2 name           what we use                                             source
=====================  =====================================================  ==============
Z, A, N                proton, mass, neutron number                            -
ERG                    photon energy (added per grid point, not here)          -
ME, ME_daughter        atomic mass excess (MeV)                                AME2020
BEA, BEA_daughter      binding energy per nucleon (MeV)                        AME2020
Sn, Sp, S2n, S2p       separation energies (MeV) from mass excesses            AME2020
Sn/Sp/S2n_daughter     same, for the daughter (Z, A-1)                         AME2020
beta_deformation       axial quadrupole deformation beta20                     BSkG3 (HFB)
gamma_deformation      triaxiality angle gamma (degrees)                       BSkG3 (HFB)
Deform, _daughter      quadrupole deformation beta2 of a second model          FRDM2012
Shell                  microscopic (shell + pairing) energy E_mic (MeV)        FRDM2012
Spin, Spin_daughter    ground-state spin J                                     NUBASE2020
Parity                 ground-state parity (+1 / -1)                           NUBASE2020
n_chem_erg, p_chem_erg Fermi energies lambda_n, lambda_p (MeV), from masses    AME2020
n_gap_erg, p_gap_erg   3-point odd-even mass differences Delta_n, Delta_p      AME2020
Decay_Const, _daughter ln 2 / T1/2 (1/s), 0 for stable nuclides                NUBASE2020
Radius                 charge radius (fm)                                      BSkG3 (HFB)
n_rms/p_rms_radius     rms radii of the neutron / proton densities (fm)        BSkG3 densities
Asymmetry, _daughter   (N - Z) / A                                             -
=====================  =====================================================  ==============

Formulas (B = binding energy, E = -B, everything in MeV):
* lambda_n(Z, N) = -(S_n(Z, N) + S_n(Z, N + 1)) / 2           (midpoint Fermi energy)
* lambda_p(Z, N) = -(S_p(Z, N) + S_p(Z + 1, N)) / 2
* Delta_n(Z, N)  = (-1)^N / 2 * (S_n(Z, N) - S_n(Z, N + 1))   ( = 3-point formula on E )
* Delta_p(Z, N)  = (-1)^Z / 2 * (S_p(Z, N) - S_p(Z + 1, N))
Missing inputs give NaN; XGBoost handles missing values natively (the paper names this as
one reason for choosing GBDTs), so no imputation is done.
"""

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.physics.constants import HYDROGEN_MASS_EXCESS_MEV
from vauterin_repro.physics.nuclide import Nuclide
from vauterin_repro.physics.thresholds import separation_energies
from vauterin_repro.utils.inspect import log_frame

# the paper's Table 2, in its order (ERG is the photon energy, added per grid point)
TABLE2_FEATURES: dict[str, list[str]] = {
    "Basic Properties": ["Z", "A", "N"],
    "Energy": ["ERG"],
    "Mass & Binding": ["ME", "BEA", "BEA_daughter", "ME_daughter"],
    "Separation Energies": [
        "Sn",
        "Sp",
        "S2n",
        "S2p",
        "Sn_daughter",
        "Sp_daughter",
        "S2n_daughter",
    ],
    "Deformation": ["beta_deformation", "gamma_deformation", "Deform", "Deform_daughter"],
    "Nuclear Shell": ["Shell", "Parity", "Spin", "Spin_daughter"],
    "Chemical Properties": ["n_chem_erg", "p_chem_erg", "n_gap_erg", "p_gap_erg"],
    "Decay": ["Decay_Const", "Decay_daughter"],
    "Radius": ["Radius", "n_rms_radius", "p_rms_radius"],
    "Isospin/Asymmetry": ["Asymmetry", "Asymmetry_daughter"],
}
FEATURE_COLUMNS: list[str] = [c for cols in TABLE2_FEATURES.values() for c in cols]


def _per_nuclide(
    ame: pd.DataFrame,
    nubase: pd.DataFrame,
    frdm: pd.DataFrame,
    bskg3: pd.DataFrame,
    rms: pd.DataFrame,
) -> pd.DataFrame:
    """Properties of single nuclides (no daughter columns yet), keyed by (z, a)."""
    masses = {
        Nuclide(int(z), int(a)): float(me)
        for z, a, me in ame[["z", "a", "mass_excess_mev"]].dropna().itertuples(index=False)
    }
    keys = sorted(
        {(int(z), int(a)) for z, a in ame[["z", "a"]].itertuples(index=False)}
        | {(int(z), int(a)) for z, a in bskg3[["z", "a"]].itertuples(index=False)}
    )
    sep = {(z, a): separation_energies(masses, Nuclide(z, a)) for z, a in keys}
    s2p = {}
    for z, a in keys:  # S2p is not in the copied thresholds module: computed here
        try:
            s2p[(z, a)] = (
                masses[Nuclide(z - 2, a - 2)]
                + 2 * HYDROGEN_MASS_EXCESS_MEV
                - masses[Nuclide(z, a)]
            )
        except KeyError:
            s2p[(z, a)] = None
    base = pd.DataFrame(
        {
            "z": [k[0] for k in keys],
            "a": [k[1] for k in keys],
            "s_n": [sep[k].s_n for k in keys],
            "s_2n": [sep[k].s_2n for k in keys],
            "s_p": [sep[k].s_p for k in keys],
            "s_2p": [s2p[k] for k in keys],
        }
    )
    frame = (
        base.merge(ame[["z", "a", "mass_excess_mev", "bea_mev"]], on=["z", "a"], how="left")
        .merge(
            nubase[["z", "a", "spin", "parity", "decay_const_per_s"]], on=["z", "a"], how="left"
        )
        .merge(frdm, on=["z", "a"], how="left")
        .merge(bskg3, on=["z", "a"], how="left")
        .merge(rms, on=["z", "a"], how="left")
    )
    frame["n"] = frame["a"] - frame["z"]
    frame["asymmetry"] = (frame["n"] - frame["z"]) / frame["a"]

    # neighbours for the Fermi energies and the odd-even mass differences
    by_key = frame.set_index(["z", "a"])
    sn_next = by_key["s_n"].reindex(list(zip(frame["z"], frame["a"] + 1, strict=True))).to_numpy()
    sp_next = (
        by_key["s_p"].reindex(list(zip(frame["z"] + 1, frame["a"] + 1, strict=True))).to_numpy()
    )
    s_n, s_p = frame["s_n"].to_numpy(float), frame["s_p"].to_numpy(float)
    frame["lambda_n"] = -(s_n + sn_next.astype(float)) / 2.0
    frame["lambda_p"] = -(s_p + sp_next.astype(float)) / 2.0
    sign_n = np.where(frame["n"] % 2 == 0, 1.0, -1.0)
    sign_p = np.where(frame["z"] % 2 == 0, 1.0, -1.0)
    frame["delta_n"] = sign_n / 2.0 * (s_n - sn_next.astype(float))
    frame["delta_p"] = sign_p / 2.0 * (s_p - sp_next.astype(float))
    return frame


def build_nuclide_features(
    ame: pd.DataFrame,
    nubase: pd.DataFrame,
    frdm: pd.DataFrame,
    bskg3: pd.DataFrame,
    rms: pd.DataFrame,
) -> pd.DataFrame:
    """Table 2 features (without ERG) for every nuclide, including daughter columns.

    The result has one row per (z, a) with ``z``/``a`` keys plus the Table 2 column names.
    """
    single = _per_nuclide(ame, nubase, frdm, bskg3, rms)
    log_frame(single, "Single-nuclide properties (before daughter join)")
    table = pd.DataFrame(
        {
            "z": single["z"],
            "a": single["a"],
            "Z": single["z"],
            "A": single["a"],
            "N": single["n"],
            "ME": single["mass_excess_mev"],
            "BEA": single["bea_mev"],
            "Sn": single["s_n"],
            "Sp": single["s_p"],
            "S2n": single["s_2n"],
            "S2p": single["s_2p"],
            "beta_deformation": single["bskg3_beta20"],
            "gamma_deformation": single["bskg3_gamma_deg"],
            "Deform": single["frdm_beta2"],
            "Shell": single["frdm_emic_mev"],
            "Parity": single["parity"],
            "Spin": single["spin"],
            "n_chem_erg": single["lambda_n"],
            "p_chem_erg": single["lambda_p"],
            "n_gap_erg": single["delta_n"],
            "p_gap_erg": single["delta_p"],
            "Decay_Const": single["decay_const_per_s"],
            "Radius": single["bskg3_rch_fm"],
            "n_rms_radius": single["rms_radius_n_fm"],
            "p_rms_radius": single["rms_radius_p_fm"],
            "Asymmetry": single["asymmetry"],
        }
    )
    # daughter of (gamma,n) on (Z, A) is (Z, A - 1): shift the daughter table by one in A
    daughter = table[["z", "a", "BEA", "ME", "Sn", "Sp", "S2n", "Deform", "Spin"]].copy()
    daughter = daughter.assign(
        Decay_daughter=table["Decay_Const"], Asymmetry_daughter=table["Asymmetry"]
    ).rename(
        columns={
            "BEA": "BEA_daughter",
            "ME": "ME_daughter",
            "Sn": "Sn_daughter",
            "Sp": "Sp_daughter",
            "S2n": "S2n_daughter",
            "Deform": "Deform_daughter",
            "Spin": "Spin_daughter",
        }
    )
    daughter["a"] = daughter["a"] + 1  # row (Z, A-1) now joins target (Z, A)
    table = table.merge(daughter, on=["z", "a"], how="left")
    table = table[["z", "a", *[c for c in FEATURE_COLUMNS if c != "ERG"]]]
    coverage = table.drop(columns=["z", "a"]).notna().mean().sort_values()
    log.info(
        "Table 2 features for {} nuclides; least covered: {}",
        len(table),
        ", ".join(f"{k}={v:.0%}" for k, v in coverage.head(5).items()),
    )
    log_frame(table, "Nuclide feature table (Table 2)")
    return table
