"""Read (gamma,n) cross sections from the IAEA ``exfor_json`` representation of EXFOR.

* this project must reproduce what the paper used, which (from its figures) includes the
  partial ``PAR`` tables and isomer-specific residuals, but no neutron yields. So partial
  data are *classified* here (``Quantity.GN_PAR`` / ``Quantity.GN_ISOMER``) and the decision
  to keep them is made, visibly and per profile, in
  :mod:`vauterin_repro.datasets.exfor_selection`.

Why ``exfor_json`` rather than ``x4i3`` (the paper's tool) or ``exfortables_py`` (the
original reproduction): ``exfortables_py`` has no summed ``((G,N)+(G,N+P))`` tables at all
(they hold most of the Livermore/Saclay data, and all of V-51 and Si-30). ``exfor_json``
keeps every subentry with its full reaction algebra and is pinned to a git commit.

EXFOR vocabulary used below (REACTION = (target(process)residual,SF5,SF6,SF7,SF8,SF9)):
* SF5  "branch": ``PAR`` partial (e.g. to the ground state only), ``EP``/``MP`` polarised;
* SF6  quantity: ``SIG`` cross section (``INT`` integral, ``DA`` angular distribution ...);
* SF8  modifier: ``BRS`` unfolded from bremsstrahlung, ``BRA``/``AV``/``SPA`` flux averages;
* SF9  data type: ``EVAL`` evaluated, ``DERIV`` derived.
"""

import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger as log

from vauterin_repro.config.data import DataConfig
from vauterin_repro.physics.nuclide import parse_exfor_nuclide
from vauterin_repro.sources.download import sparse_git_checkout


class Quantity(StrEnum):
    """(gamma,n)-type quantities extracted from EXFOR."""

    GN = "gn"  # (G,N) total cross section
    GN_NP = "gn+gnp"  # (G,N)+(G,N+P): the "(gamma,1n)" of positron-annihilation experiments
    GN_PAR = "gn-par"  # (G,N) with SF5=PAR: partial, e.g. (gamma,n0) to the ground state
    GN_ISOMER = "gn-isomer"  # (G,N) to a specific isomer/level of the residual (e.g. -M)


ENERGY_UNITS: dict[str, float] = {"MEV": 1.0, "KEV": 1.0e-3, "EV": 1.0e-6}
_TOTAL_ERROR_HEADS = ("ERR-T", "DATA-ERR")
_PARTIAL_ERROR_PREFIXES = ("ERR-S", "ERR-SYS", "ERR-", "DATA-ERR")


@dataclass(frozen=True)
class ReactionClass:
    """Classification of one EXFOR reaction (one pointer of a subentry)."""

    quantity: Quantity | None
    reason: str  # why it is not a (gamma,n) cross section ("" if it is one)
    z: int = 0
    a: int = 0
    sf5: str | None = None
    sf8: str | None = None
    sf9: str | None = None


def fetch_exfor_json(config: DataConfig) -> Path:
    """Sparse-checkout the photonuclear EXFOR areas of exfor_json at the pinned commit."""
    src = config.exfor_json
    patterns = [f"/json/{area}*/" for area in src.areas]
    log.info("EXFOR: exfor_json @ {} areas {}", src.commit[:12], ",".join(src.areas))
    return sparse_git_checkout(src.repo_url, src.commit, patterns, config.paths.exfor_json_dir)


def _leaf_quantity(child: Mapping[str, Any]) -> tuple[Quantity | None, str]:
    """Classify one elementary reaction (a leaf of the reaction algebra)."""
    process = child.get("process") or ""
    if not process.startswith("G,"):
        return None, "not photon-induced"
    if child.get("sf6") != "SIG":
        return None, f"quantity {child.get('sf6')} is not SIG"
    if process != "G,N":
        return None, f"process {process} is not (G,N)"
    residual = parse_exfor_nuclide((child.get("sf4") or "").strip())
    sf5 = child.get("sf5")
    if sf5 == "PAR":
        return Quantity.GN_PAR, ""
    if sf5 is not None:
        # EP / MP (polarised photons) and other branches: not a cross section of
        # unpolarised photons, never part of the paper's clouds
        return None, f"branch {sf5}"
    if residual is not None and residual.isomer is not None:
        return Quantity.GN_ISOMER, ""
    return Quantity.GN, ""


def classify_reaction(reaction: Mapping[str, Any]) -> ReactionClass:
    """Classify an exfor_json reaction record (one pointer of a subentry).

    The structure of children dictionary is obtained from the exfor_json
    entry itself. One example is:
    "children": [{
        "target": "42-MO-92",
        "process": "G,N",
        "sf49": "42-MO-91-M/G,,SIG/RAT",
        "sf4": "42-MO-91-M/G",
        "sf5": null,
        "sf6": "SIG/RAT",
        "sf7": null,
        "sf8": null,
        "sf9": null,
        "operator": null,
        "x4_code": "(42-MO-92(G,N)42-MO-91-M/G,,SIG/RAT)"
    }],
    """
    children = reaction.get("children") or []
    if not children:
        return ReactionClass(None, "no reaction")
    targets = {c.get("target") for c in children}
    if len(targets) != 1:
        return ReactionClass(None, "several targets (ratio to another nuclide)")
    target = parse_exfor_nuclide(targets.pop() or "")
    if target is None:
        # regex matching fails
        return ReactionClass(None, "unparsable target")
    if target.a == 0:
        # some natural mix of isotopes of the element is used as target rather
        # than a pure isotope
        return ReactionClass(None, "natural (elemental) target", target.z, 0)
    common = {
        "z": target.z,
        "a": target.a,
        # if the key is not available, this gives None
        "sf5": children[0].get("sf5"),
        "sf8": children[0].get("sf8"),
        "sf9": children[0].get("sf9"),
    }
    operator = reaction.get("operator")
    if operator is None and len(children) == 1:
        quantity, reason = _leaf_quantity(children[0])
        return ReactionClass(quantity, reason, **common)
    if operator == "Add":
        processes = sorted(c.get("process") or "" for c in children)
        if processes == ["G,N", "G,N+P"]:
            if any(c.get("sf6") != "SIG" for c in children):
                return ReactionClass(None, "sum of non-SIG quantities", **common)
            if any(c.get("sf5") is not None for c in children):
                return ReactionClass(None, "sum with a partial component", **common)
            return ReactionClass(Quantity.GN_NP, "", **common)
        return ReactionClass(None, f"sum of {processes}", **common)
    return ReactionClass(None, f"reaction combination: {operator}", **common)


# ---------------------------------------------------------------------------------------
# column handling
# ---------------------------------------------------------------------------------------


def _split_head(head: str) -> tuple[str, str]:
    """Split an EXFOR heading (10 characters of name + 1 character of pointer)."""
    return head[:10].strip(), head[10:].strip()


@dataclass(frozen=True)
class _Columns:
    """The DATA or COMMON block of a subentry, column-major."""

    names: list[str]
    pointers: list[str]
    units: list[str]
    cells: list[list[float | None]]

    @classmethod
    def from_block(cls, block: Mapping[str, Any] | None) -> "_Columns":
        if not block:
            return cls([], [], [], [])
        split = [_split_head(h) for h in block.get("heads", [])]
        return cls(
            [s[0] for s in split],
            [s[1] for s in split],
            [str(u).strip().upper() for u in block.get("units", [])],
            block.get("data", []),
        )

    def find(self, names: Sequence[str], pointer: str) -> list[int]:
        """Indices of the columns named ``names`` that apply to ``pointer``."""
        return [
            i
            for i, (n, p) in enumerate(zip(self.names, self.pointers, strict=True))
            if n in names and p in {"", pointer}
        ]


def _value(column: list[float | None], row: int) -> float | None:
    if len(column) == 1:  # COMMON: one value for all rows
        return column[0]
    return column[row] if row < len(column) else None


def _abs_error(value: float | None, unit: str, sigma: float) -> float | None:
    """Convert an error value to mb (``None`` if not interpretable)."""
    if value is None or not math.isfinite(value):
        return None
    if unit == "PER-CENT":
        return abs(value) / 100.0 * abs(sigma)
    factors = {"MB": 1.0, "MILLI-B": 1.0, "B": 1.0e3, "MICRO-B": 1.0e-3}
    return abs(value) * factors[unit] if unit in factors else None


def _total_uncertainty(
    data: _Columns, common: _Columns, pointer: str, row: int, sigma: float
) -> float | None:
    """Total uncertainty of one point (ERR-T, else DATA-ERR, else partial errors summed)."""
    for block in (data, common):
        for head in _TOTAL_ERROR_HEADS:
            for i in block.find([head], pointer):
                err = _abs_error(_value(block.cells[i], row), block.units[i], sigma)
                if err is not None:
                    return err
    partial: list[float] = []
    for block in (data, common):
        for i, name in enumerate(block.names):
            if block.pointers[i] not in {"", pointer}:
                continue
            if name.startswith(_PARTIAL_ERROR_PREFIXES) and name not in _TOTAL_ERROR_HEADS:
                err = _abs_error(_value(block.cells[i], row), block.units[i], sigma)
                if err is not None:
                    partial.append(err)
    return math.sqrt(sum(e * e for e in partial)) if partial else None


def energy_heading(data: _Columns, common: _Columns, pointer: str) -> str:
    """How the incident energy is given: ``EN`` (photon energy), ``EN-BIN``, ``EN-MAX``, ``""``.

    ``EN-MAX`` alone is a bremsstrahlung end-point energy, i.e. a flux-averaged quantity.
    """
    if data.find(["EN", "EN-MEAN"], pointer) or common.find(["EN", "EN-MEAN"], pointer):
        return "EN"
    if data.find(["EN-MIN"], pointer) and data.find(["EN-MAX"], pointer):
        return "EN-BIN"
    if data.find(["EN-MAX"], pointer) or common.find(["EN-MAX"], pointer):
        return "EN-MAX"
    return ""


def _energy(data: _Columns, common: _Columns, pointer: str, row: int) -> float | None:
    """Incident photon energy (MeV) of one row (centre of the bin for EN-MIN/EN-MAX)."""
    for block in (data, common):
        cols = block.find(["EN", "EN-MEAN"], pointer)
        if cols:
            i = cols[0]
            val = _value(block.cells[i], row)
            if val is not None and block.units[i] in ENERGY_UNITS:
                return val * ENERGY_UNITS[block.units[i]]
    lo, hi = data.find(["EN-MIN"], pointer), data.find(["EN-MAX"], pointer)
    if lo and hi:
        e_lo, e_hi = _value(data.cells[lo[0]], row), _value(data.cells[hi[0]], row)
        f_lo, f_hi = ENERGY_UNITS.get(data.units[lo[0]]), ENERGY_UNITS.get(data.units[hi[0]])
        if None not in (e_lo, e_hi, f_lo, f_hi):
            return 0.5 * (e_lo * f_lo + e_hi * f_hi)  # type: ignore[operator]
    return None


def source_class(entry: Mapping[str, Any], subentry: str) -> str:
    """Photon source of a subentry: LCS, ARAD, BREMS, OTHER or "" (EXFOR INC-SOURCE).

    LCS: laser-Compton photons; ARAD: positron annihilation in flight; BREMS: unfolded or
    tagged bremsstrahlung. The subentry's own code wins over the one of subentry 001. If a
    code list names several sources, the first of LCS, ARAD, BREMS that occurs is taken.
    """
    conditions = entry.get("experimental_conditions") or {}
    for key in (subentry, "001"):
        codes = " ".join(
            item.get("x4_code") or ""
            for block in (conditions.get(key) or {}).values()
            for item in block.get("inc-source") or []
        )
        if codes:
            words = set(re.findall(r"[A-Z]+", codes))
            for word, name in (("LCS", "LCS"), ("ARAD", "ARAD"), ("BRST", "BREMS")):
                if word in words:
                    return name
            return "OTHER"
    return ""


def _entry_metadata(entry: Mapping[str, Any]) -> dict[str, Any]:
    bib = entry.get("bib_record") or {}
    years = [
        int(r["publication_year"]) for r in bib.get("references", []) if r.get("publication_year")
    ]
    authors = bib.get("authors") or []
    return {
        "year": min(years) if years else None,
        "first_author": authors[0]["name"] if authors else "",
    }


# ---------------------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------------------


def iter_entry_points(entry: Mapping[str, Any], config: DataConfig) -> Iterator[dict[str, Any]]:
    """Yield one record per data point of every (gamma,n)-type subentry of an EXFOR entry.

    Nothing is filtered here except "is this a (gamma,n) cross-section table at all";
    selection rules are applied later, so that every rejection can be counted.
    """
    meta = _entry_metadata(entry)
    units = config.selection.accepted_data_units
    for subentry, pointers in (entry.get("reactions") or {}).items():
        for pointer, reaction in pointers.items():
            rclass = classify_reaction(reaction)
            if rclass.quantity is None:
                log.trace(
                    "{}.{}.{}: skipped ({})", entry["entry"], subentry, pointer, rclass.reason
                )
                continue
            tables = (entry.get("data_tables") or {}).get(subentry) or {}
            data = _Columns.from_block(tables.get("data"))
            common = _Columns.from_block(tables.get("common"))
            data_cols = data.find(["DATA"], pointer)
            if not data_cols:
                log.debug("{}.{}.{}: no DATA column", entry["entry"], subentry, pointer)
                continue
            col = data_cols[0]
            unit = data.units[col]
            factor = units.get(unit)
            base = {
                "dataset_id": f"{entry['entry']}-{subentry}-{pointer}",
                "entry": entry["entry"],
                "subentry": subentry,
                "quantity": rclass.quantity.value,
                "z": rclass.z,
                "a": rclass.a,
                "reaction_code": reaction.get("x4_code", ""),
                "sf5": rclass.sf5 or "",
                "sf8": rclass.sf8 or "",
                "sf9": rclass.sf9 or "",
                "data_unit": unit,
                "energy_heading": energy_heading(data, common, pointer),
                "source_class": source_class(entry, subentry),
                **meta,
            }
            n_rows = max((len(c) for c in data.cells), default=0)
            log.trace(
                "{}: {} rows, {}, unit {}, heading {}",
                base["dataset_id"],
                n_rows,
                base["reaction_code"],
                unit,
                base["energy_heading"],
            )
            for row in range(n_rows):
                raw = _value(data.cells[col], row)
                sigma = None if (raw is None or factor is None) else raw * factor
                yield {
                    **base,
                    "row": row,
                    "energy_mev": _energy(data, common, pointer, row),
                    "sigma_mb": sigma,
                    "d_sigma_mb": (
                        _total_uncertainty(data, common, pointer, row, sigma)
                        if sigma is not None
                        else None
                    ),
                }


def read_exfor_gamma_n(config: DataConfig) -> pd.DataFrame:
    """Parse every fetched exfor_json entry into one long table of (gamma,n) data points."""
    root = config.paths.exfor_json_dir / "json"
    files = sorted(root.glob("*/*.json"))
    if not files:
        msg = f"No exfor_json files under {root}; run `vrepro fetch` first"
        raise FileNotFoundError(msg)
    log.info("Reading {} EXFOR entries from {}", len(files), root)
    records: list[dict[str, Any]] = []
    for i, path in enumerate(files, 1):
        entry = json.loads(path.read_text(encoding="utf-8"))
        records.extend(iter_entry_points(entry, config))
        if i % 500 == 0:
            log.debug("  ... {}/{} entries read, {} points so far", i, len(files), len(records))
    frame = pd.DataFrame.from_records(records)
    log.info(
        "Extracted {} (gamma,n) points in {} data sets on {} targets",
        len(frame),
        frame["dataset_id"].nunique(),
        frame[["z", "a"]].drop_duplicates().shape[0],
    )
    return frame


def reaction_census(config: DataConfig) -> pd.DataFrame:
    """Every photon-induced reaction in the fetched entries, with its classification.

    This is the table that answers "why is this EXFOR subentry not in the data?".
    """
    rows = []
    for path in sorted((config.paths.exfor_json_dir / "json").glob("*/*.json")):
        entry = json.loads(path.read_text(encoding="utf-8"))
        for subentry, pointers in (entry.get("reactions") or {}).items():
            for pointer, reaction in pointers.items():
                rclass = classify_reaction(reaction)
                rows.append(
                    {
                        "dataset_id": f"{entry['entry']}-{subentry}-{pointer}",
                        "z": rclass.z,
                        "a": rclass.a,
                        "reaction_code": reaction.get("x4_code", ""),
                        "quantity": rclass.quantity.value if rclass.quantity else "",
                        "reject_reason": rclass.reason,
                    }
                )
    return pd.DataFrame(rows)
