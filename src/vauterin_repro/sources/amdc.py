"""AME2020 masses and NUBASE2020 ground-state properties (Atomic Mass Data Center files).

Both are fixed-width text files. The column positions below are taken from the format
descriptions in the files' own headers (quoted next to each slice).

Two details that the original reproduction got (partly) wrong and that are handled here:
* AME2020 marks values from systematics (not measured) by writing ``#`` *in place of the
  decimal point*: ``28667#`` means 28667. (estimated). We replace ``#`` by ``.`` and keep an
  ``estimated`` flag, instead of deleting the character.
* NUBASE2020 also lists isomers and excited levels; only ground states (``i == 0``) are used.
"""

import math
import re
from pathlib import Path

import pandas as pd
from loguru import logger as log

from vauterin_repro.config.data import DataConfig
from vauterin_repro.physics.constants import LN2
from vauterin_repro.sources.download import LockFile, download_file
from vauterin_repro.utils.inspect import log_frame

# NUBASE half-life units -> seconds
_YEAR_S = 365.2422 * 86400.0
TIME_UNITS_S: dict[str, float] = {
    "ys": 1e-24, "zs": 1e-21, "as": 1e-18, "fs": 1e-15, "ps": 1e-12, "ns": 1e-9,
    "us": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0,
    "y": _YEAR_S, "ky": 1e3 * _YEAR_S, "My": 1e6 * _YEAR_S, "Gy": 1e9 * _YEAR_S,
    "Ty": 1e12 * _YEAR_S, "Py": 1e15 * _YEAR_S, "Ey": 1e18 * _YEAR_S, "Zy": 1e21 * _YEAR_S,
    "Yy": 1e24 * _YEAR_S,
}  # fmt: skip


def fetch_amdc(config: DataConfig, lock: LockFile) -> Path:
    """Download the AME2020 mass table and NUBASE2020 (checksum-verified)."""
    src, root = config.amdc, config.paths.amdc_dir
    for name in (src.mass_file, src.nubase_file):
        download_file(
            f"{src.base_url}/{name}",
            root / name,
            lock=lock,
            key=f"amdc/{name}",
            timeout_s=config.http_timeout_s,
        )
    return root


def _number(text: str) -> tuple[float | None, bool]:
    """Parse an AME/NUBASE number; returns (value, estimated). ``*`` = not calculable."""
    raw = text.strip()
    if not raw or raw == "*":
        return None, False
    estimated = "#" in raw
    try:
        return float(raw.replace("#", ".").rstrip(".")), estimated
    except ValueError:
        return None, estimated


def read_ame2020(config: DataConfig) -> pd.DataFrame:
    """Read ``mass_1.mas20.txt``: mass excess (MeV) and binding energy per nucleon (MeV).

    Format (from the file header): ``a1,i3,i5,i5,i5,1x,a3,a4,1x,f14.6,f12.6,f13.5,...``
    i.e. N at [4:9], Z at [9:14], A at [14:19], element at [20:23], mass excess at [28:42],
    its uncertainty at [42:54], binding energy per nucleon at [54:67] (all keV).
    """
    path = config.paths.amdc_dir / config.amdc.mass_file
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        n_str, z_str, a_str = line[4:9].strip(), line[9:14].strip(), line[14:19].strip()
        if not (n_str.isdigit() and z_str.isdigit() and a_str.isdigit()) or len(line) < 67:
            continue  # header, page feed, or column-title line
        me, me_est = _number(line[28:42])
        bea, _ = _number(line[54:67])
        rows.append(
            {
                "z": int(z_str),
                "a": int(a_str),
                "element": line[20:23].strip(),
                "mass_excess_mev": None if me is None else me / 1000.0,
                "mass_excess_estimated": me_est,
                "bea_mev": None if bea is None else bea / 1000.0,
            }
        )
    frame = pd.DataFrame(rows).drop_duplicates(["z", "a"]).reset_index(drop=True)
    log.info(
        "AME2020: {} nuclides ({} with estimated masses)",
        len(frame),
        int(frame["mass_excess_estimated"].sum()),
    )
    log_frame(frame, "AME2020 masses")
    return frame


_JPI_CLEAN = re.compile(r"[()\[\]#*\s]|T=.*$")


def _spin_parity(text: str) -> tuple[float | None, float | None]:
    """Ground-state spin J and parity (+1/-1) from a NUBASE ``Jpi`` field like ``(3/2-)#``.

    Tentative assignments (in brackets) and systematics (``#``) are accepted as given; when
    several values are listed (``1/2+,3/2+``) the first one is used.
    """
    cleaned = _JPI_CLEAN.sub("", text).split(",")[0]
    if not cleaned:
        return None, None
    parity = 1.0 if cleaned.endswith("+") else (-1.0 if cleaned.endswith("-") else None)
    spin_text = cleaned.rstrip("+-")
    try:
        if "/" in spin_text:
            num, den = spin_text.split("/")[:2]
            return float(num) / float(den), parity
        return (float(spin_text) if spin_text else None), parity
    except ValueError:
        return None, parity


def _half_life_s(value: str, unit: str) -> float | None:
    """Half-life in seconds; ``inf`` for stable nuclides, ``None`` if unknown."""
    raw = value.strip()
    if raw.startswith("stbl"):
        return math.inf
    if not raw or raw.startswith("p-unst"):
        return None
    number, _ = _number(re.sub(r"[<>~]", "", raw))
    factor = TIME_UNITS_S.get(unit.strip())
    if number is None or factor is None or number <= 0:
        return None
    return number * factor


def read_nubase2020(config: DataConfig) -> pd.DataFrame:
    """Read ground-state spin, parity and half-life (-> decay constant) from NUBASE2020.

    Columns (from the file header, 1-based): AAA 1:3, ZZZi 5:8, half-life 70:78,
    unit 79:80, Jpi 89:102.
    """
    path = config.paths.amdc_dir / config.amdc.nubase_file
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        if line.startswith("#") or len(line) < 88:
            continue
        a_str, z_str, state = line[0:3].strip(), line[4:7].strip(), line[7:8]
        if not (a_str.isdigit() and z_str.isdigit()) or state != "0":
            continue  # isomers, levels, resonances
        half_life = _half_life_s(line[69:78], line[78:80])
        spin, parity = _spin_parity(line[88:102])
        rows.append(
            {
                "z": int(z_str),
                "a": int(a_str),
                "spin": spin,
                "parity": parity,
                "half_life_s": half_life,
                # lambda = ln 2 / T1/2; 0 for stable nuclides
                "decay_const_per_s": (
                    None
                    if half_life is None
                    else (0.0 if math.isinf(half_life) else LN2 / half_life)
                ),
            }
        )
    frame = pd.DataFrame(rows).drop_duplicates(["z", "a"]).reset_index(drop=True)
    n_stable = int((frame["decay_const_per_s"] == 0).sum())
    log.info("NUBASE2020: {} ground states ({} stable)", len(frame), n_stable)
    log_frame(frame, "NUBASE2020 ground states")
    return frame
