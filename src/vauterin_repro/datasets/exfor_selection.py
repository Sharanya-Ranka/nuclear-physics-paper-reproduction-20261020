"""Selection of the EXFOR points the PINNs are fitted to (paper Section 3.1).

Every extracted point gets a ``drop_reason`` ("" when kept), so the final data set can be
explained rule by rule (``data/processed/reports/drop_reasons.csv``). The rules, in order:

0. data sets excluded by hand (``ExforSelection.exclude_datasets``, each with a reason);
1. profile rules: partial ``PAR`` tables, isomer-specific residuals, ``EVAL`` tables and
   ``(G,N)+(G,N+P)`` sums are kept or dropped according to the selection profile;
2. ``SF8`` must be empty or ``BRS`` (flux-averaged ``BRA``/``AV``/``SPA`` and relative
   ``REL`` data are not sigma(E));
3. the table must be given versus photon energy (``EN``), not a bremsstrahlung end point;
4. the value must exist and be in a cross-section unit;
5. 0 < E <= 30 MeV;
6. a_min <= A <= a_max (6 and 250 by default; see ``Scope``);
7. corrected profile only: E > S_n, and (G,N)+(G,N+P) sums of nuclei with Z below
   ``np_sum_z_cut`` only for E <= S_np, where the sum equals (G,N).

Kept points with sigma <= 0 stay in the table (flag ``nonpositive``): the paper's figures
show them, but its text says they were removed before fitting, which is done in
:func:`training_points`.

An isotope *qualifies* for a PINN fit when it has more than 20 training points.
"""

from dataclasses import dataclass

import pandas as pd
from loguru import logger as log

from vauterin_repro.config.data import DataConfig
from vauterin_repro.physics.nuclide import Nuclide
from vauterin_repro.sources.exfor_json import Quantity
from vauterin_repro.utils.inspect import log_counts, log_frame


@dataclass(frozen=True)
class SelectionResult:
    """Output of the selection step."""

    all_points: pd.DataFrame  # every extracted point, with drop_reason
    points: pd.DataFrame  # kept points (drop_reason == "")
    isotopes: pd.DataFrame  # one row per target isotope with kept data


def selection_thresholds(features: pd.DataFrame) -> pd.DataFrame:
    """z, a, Sn and Snp = S_n(Z, A) + S_p(Z, A - 1) from the nuclide feature table (MeV)."""
    out = features[["z", "a", "Sn"]].copy()
    out["Snp"] = features["Sn"] + features["Sp_daughter"]
    return out


def _drop_reasons(points: pd.DataFrame, config: DataConfig) -> pd.Series:
    """The first rule each point violates ("" if none). Vectorised, rules applied in order."""
    sel, scope = config.selection, config.scope
    reason = pd.Series("", index=points.index, dtype=object)

    def apply(mask: pd.Series, text: str) -> None:
        # only points without a reason yet get this one (first failing rule wins)
        reason.loc[mask & (reason == "")] = text

    apply(points["dataset_id"].isin(sel.exclude_datasets), "excluded by hand (DECISIONS.md)")
    apply(points["entry"].isin(sel.exclude_entries), "entry is an evaluation (by its own text)")
    q = points["quantity"]
    if not sel.include_partial_par:
        apply(q == Quantity.GN_PAR.value, "profile: partial cross section (SF5=PAR)")
    if not sel.include_isomer_partial:
        apply(q == Quantity.GN_ISOMER.value, "profile: isomer-specific residual")
    if not sel.include_n_plus_np_sum:
        apply(q == Quantity.GN_NP.value, "profile: (G,N)+(G,N+P) sum")
    if not sel.include_evaluated:
        apply(points["sf9"].str.contains("EVAL", na=False), "profile: evaluated (SF9=EVAL)")
    accepted_sf8 = {s or "" for s in sel.accepted_sf8}
    apply(~points["sf8"].isin(accepted_sf8), "SF8 not a cross section vs energy")
    if sel.require_photon_energy:
        apply(points["energy_heading"] != "EN", "no photon energy (end-point or none)")
    apply(points["sigma_mb"].isna(), "missing value or unit not a cross section")
    apply(points["energy_mev"].isna(), "missing energy")
    apply(
        (points["energy_mev"] <= 0) | (points["energy_mev"] > scope.e_max_mev),
        f"energy outside (0, {scope.e_max_mev:g}] MeV",
    )
    apply(
        ~points["a"].between(scope.a_min, scope.a_max),
        f"A outside [{scope.a_min}, {scope.a_max}]",
    )
    if sel.require_above_threshold:
        apply(points["s_n"].isna(), "no S_n known")
        apply(points["energy_mev"] <= points["s_n"], "at or below S_n")
    if sel.np_sum_z_cut is not None:
        light_sum = (q == Quantity.GN_NP.value) & (points["z"] < sel.np_sum_z_cut)
        below_s_np = points["energy_mev"] <= points["s_np"]  # False where S_np is unknown
        apply(light_sum & ~below_s_np, "(G,N)+(G,N+P) sum above S_np of a light nucleus")
    return reason


def select_points(raw: pd.DataFrame, s_n: pd.DataFrame, config: DataConfig) -> SelectionResult:
    """Apply the selection rules and summarise the result per isotope.

    ``s_n`` has columns z, a, Sn and optionally Snp (MeV); see ``selection_thresholds``. The
    paper's profile uses them only to annotate the isotopes.
    """
    log.info(
        "Selecting EXFOR points with profile '{}' ({} raw points)",
        config.selection.profile,
        len(raw),
    )
    log_counts(raw["quantity"], "raw points per quantity", level="INFO")
    thresholds = s_n.rename(columns={"Sn": "s_n", "Snp": "s_np"})
    if "s_np" not in thresholds:
        thresholds["s_np"] = float("nan")
    all_points = raw.merge(thresholds, on=["z", "a"], how="left")
    all_points["drop_reason"] = _drop_reasons(all_points, config)
    all_points["nonpositive"] = all_points["sigma_mb"] <= 0
    log_counts(
        all_points["drop_reason"].replace("", "KEPT"), "points per drop reason", level="INFO"
    )

    points = all_points[all_points["drop_reason"] == ""].copy()
    points["label"] = [
        Nuclide(int(z), int(a)).label for z, a in zip(points["z"], points["a"], strict=True)
    ]
    points = points.sort_values(["z", "a", "energy_mev", "dataset_id"]).reset_index(drop=True)
    log_frame(
        points,
        "Kept EXFOR points",
        columns=["label", "dataset_id", "quantity", "sf8", "sf9", "energy_mev", "sigma_mb", "s_n"],
    )

    isotopes = _isotope_summary(points, config)
    log.info(
        "{} kept points on {} isotopes; {} isotopes qualify for a PINN fit (> {} points)",
        len(points),
        len(isotopes),
        int(isotopes["qualifies"].sum()),
        config.scope.min_valid_points - 1,
    )
    return SelectionResult(all_points=all_points, points=points, isotopes=isotopes)


def training_points(points: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Points used to fit the PINNs: kept points, minus sigma <= 0 if configured."""
    if config.scope.drop_nonpositive_for_training:
        return points[points["sigma_mb"] > 0]
    return points


def _isotope_summary(points: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """One row per target isotope: counts, energy range, data sets, qualification."""
    train = training_points(points, config)
    grouped = points.groupby(["z", "a"])
    summary = pd.DataFrame(
        {
            "label": grouped["label"].first(),
            "s_n": grouped["s_n"].first(),
            "n_points": grouped.size(),
            "n_nonpositive": grouped["nonpositive"].sum(),
            "n_datasets": grouped["dataset_id"].nunique(),
            "quantities": grouped["quantity"].agg(lambda s: ",".join(sorted(set(s)))),
            "e_min_mev": grouped["energy_mev"].min(),
            "e_max_mev": grouped["energy_mev"].max(),
            "sigma_max_mb": grouped["sigma_mb"].max(),
        }
    )
    summary["n_train_points"] = train.groupby(["z", "a"]).size().reindex(summary.index).fillna(0)
    summary["n_train_points"] = summary["n_train_points"].astype(int)
    summary["qualifies"] = summary["n_train_points"] >= config.scope.min_valid_points
    summary = summary.reset_index()
    missing_sn = summary[summary["qualifies"] & summary["s_n"].isna()]
    for row in missing_sn.itertuples():
        log.warning("{} qualifies but has no S_n (no AME2020 mass): threshold loss off", row.label)
    log_frame(summary.sort_values("n_points", ascending=False), "Isotope summary (largest first)")
    return summary
