"""RIPL-4 model tables: FRDM2012 and BSkG3 ground-state properties, BSkG3 densities.

All three are theoretical tables computed for every nucleus between the drip lines, so they
also give features for nuclei that were never measured (the paper's exotic predictions).

Formats (from the RIPL ``*.readme`` files, Fortran notation):
* ``mass-frdm12.dat``  ``(2i4,1x,a2,1x,i1,4f10.3,4f8.3)``:
  Z, A, symbol, flag, Mexp, Err, Mth, Emic, beta2, beta3, beta4, beta6
* ``mass-bskg3.dat``   ``(2i4,1x,a2,1x,i1,3f10.3,7f8.3)``:
  Z, A, symbol, flag, Mexp, Err, Mth, beta20, beta22, Gamma, beta30, beta32, beta4, Rch
* ``Density-bskg3/zZZZ.dat``: per isotope a header ``(2i4,i5,f7.3)`` Z, A, nrho, dr, then
  ``nrho`` lines ``(f7.3,1p,10e13.5)``: r, then two blocks of 5 multipoles.

  The readme says the first block is the neutron density and the second the proton
  density. The data say the opposite: 4 pi int r^2 rho0 dr of the *first* block gives Z
  exactly (28.000 for Ni-60, 82.000 for Pb-208) and the second gives N. We therefore
  identify each block by its integral rather than trusting the readme (checked for every
  nucleus; a mismatch is logged as a warning).
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger as log

from vauterin_repro.config.data import DataConfig
from vauterin_repro.sources.download import LockFile, download_file
from vauterin_repro.utils.inspect import log_frame


def ripl4_files(config: DataConfig) -> list[str]:
    """Relative paths of every RIPL-4 file needed."""
    src = config.ripl4
    densities = [
        src.density_template.format(z=z) for z in range(src.density_z_min, src.density_z_max + 1)
    ]
    return [src.frdm_file, src.bskg3_file, *densities]


def fetch_ripl4(config: DataConfig, lock: LockFile) -> Path:
    """Download the RIPL-4 subset at the pinned commit (cached, checksum-verified)."""
    src, root = config.ripl4, config.paths.ripl4_dir
    files = ripl4_files(config)
    log.info(
        "RIPL-4 @ {}: {} files (FRDM2012, BSkG3, BSkG3 densities)", src.commit[:12], len(files)
    )
    for i, rel in enumerate(files, 1):
        download_file(
            f"{src.raw_base_url}/{src.commit}/{rel}",
            root / rel,
            lock=lock,
            key=f"ripl4/{rel}",
            timeout_s=config.http_timeout_s,
        )
        log.trace("RIPL-4 file {}/{}: {}", i, len(files), rel)
    return root


def _fixed(line: str, start: int, end: int) -> float | None:
    text = line[start:end].strip()
    return float(text) if text else None


def read_frdm2012(config: DataConfig) -> pd.DataFrame:
    """FRDM2012: microscopic energy E_mic (shell + pairing correction, MeV) and beta2."""
    path = config.paths.ripl4_dir / config.ripl4.frdm_file
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or len(line) < 85:
            continue  # comments, and n/H lines without model values
        rows.append(
            {
                "z": int(line[0:4]),
                "a": int(line[4:8]),
                "frdm_emic_mev": _fixed(line, 43, 53),
                "frdm_beta2": _fixed(line, 53, 61),
            }
        )
    frame = pd.DataFrame(rows)
    log.info("FRDM2012: {} nuclides", len(frame))
    log_frame(frame, "FRDM2012")
    return frame


def read_bskg3(config: DataConfig) -> pd.DataFrame:
    """BSkG3 (HFB): axial quadrupole beta20, triaxiality angle gamma (deg), charge radius."""
    path = config.paths.ripl4_dir / config.ripl4.bskg3_file
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or len(line) < 99:
            continue
        rows.append(
            {
                "z": int(line[0:4]),
                "a": int(line[4:8]),
                "bskg3_beta20": _fixed(line, 43, 51),
                "bskg3_beta22": _fixed(line, 51, 59),
                "bskg3_gamma_deg": _fixed(line, 59, 67),
                "bskg3_rch_fm": _fixed(line, 91, 99),
            }
        )
    frame = pd.DataFrame(rows)
    log.info("BSkG3: {} nuclides", len(frame))
    log_frame(frame, "BSkG3 ground-state properties")
    return frame


def _rms(r: np.ndarray, rho0: np.ndarray) -> tuple[float, float]:
    """Rms radius sqrt(<r^2>) and particle number of a monopole density rho0(r).

    <r^2> = int rho0 r^4 dr / int rho0 r^2 dr; any constant normalisation of the multipole
    expansion cancels in the ratio. The particle number int 4 pi r^2 rho0 dr is returned
    only as a sanity check of the parsing.
    """
    norm = np.trapezoid(rho0 * r**2, r)
    if norm <= 0:
        return math.nan, math.nan
    return math.sqrt(np.trapezoid(rho0 * r**4, r) / norm), 4.0 * math.pi * norm


def read_bskg3_rms_radii(config: DataConfig) -> pd.DataFrame:
    """Neutron and proton rms radii (fm) of every nucleus, from the BSkG3 densities."""
    src = config.ripl4
    rows = []
    for z in range(src.density_z_min, src.density_z_max + 1):
        path = config.paths.ripl4_dir / src.density_template.format(z=z)
        lines = path.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            head = lines[i].split()
            if len(head) != 4:
                i += 1
                continue
            zz, a, nrho = int(head[0]), int(head[1]), int(head[2])
            block = np.array([lines[i + 1 + k].split() for k in range(nrho)], dtype=float)
            # columns 1 and 6 are the monopoles of the two blocks; the block whose integral
            # is Z is the proton density (see the module docstring)
            r_1, count_1 = _rms(block[:, 0], block[:, 1])
            r_6, count_6 = _rms(block[:, 0], block[:, 6])
            if abs(count_1 - zz) <= abs(count_6 - zz):
                (r_p, p_count), (r_n, n_count) = (r_1, count_1), (r_6, count_6)
            else:
                (r_n, n_count), (r_p, p_count) = (r_1, count_1), (r_6, count_6)
            rows.append(
                {
                    "z": zz,
                    "a": a,
                    "rms_radius_n_fm": r_n,
                    "rms_radius_p_fm": r_p,
                    "density_n_integral": n_count,
                    "density_p_integral": p_count,
                }
            )
            i += 1 + nrho
        log.trace("densities Z={}: {} isotopes", z, sum(1 for r in rows if r["z"] == z))
    frame = pd.DataFrame(rows)
    # sanity check of the parsing: the integrated densities must give N and Z
    dev_n = (frame["density_n_integral"] - (frame["a"] - frame["z"])).abs().max()
    dev_p = (frame["density_p_integral"] - frame["z"]).abs().max()
    log.info(
        "BSkG3 densities: rms radii of {} nuclides (max |int rho_n - N| = {:.3f}, "
        "max |int rho_p - Z| = {:.3f})",
        len(frame),
        dev_n,
        dev_p,
    )
    if max(dev_n, dev_p) > 0.5:
        log.warning("Integrated BSkG3 densities do not reproduce N/Z; check the parsing")
    log_frame(frame, "BSkG3 rms radii")
    return frame.drop(columns=["density_n_integral", "density_p_integral"])
