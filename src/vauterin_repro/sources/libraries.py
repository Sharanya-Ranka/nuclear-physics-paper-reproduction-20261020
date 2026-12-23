"""Evaluated photonuclear libraries, for comparison only: no model is ever trained on them.

* TENDL-2023 is fetched file by file, for the nuclides that are compared.
* ENDF/B-VIII.1, JENDL-5 and IAEA-2019 are single archives on servers that refuse automated
  downloads. Download them once with a browser and put them, unchanged, into
  ``data/raw/libraries/`` (see ``ARCHIVES``). They are read without being unpacked.

Every file is checked against ``data/libraries.lock.json``. ``build_tables`` reduces the
libraries to two small tables: curves on a 0.1 MeV grid, and the reactions each file gives.
"""

import tarfile
import zipfile
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from loguru import logger as log

from vauterin_repro.physics.nuclide import ELEMENTS, parse_label
from vauterin_repro.sources.download import LockFile, sha256sum
from vauterin_repro.sources.endf6 import read_materials

GRID_MEV = np.round(np.arange(0, 30.05, 0.1), 6)
TENDL_URL = (
    "https://tendl.imperial.ac.uk/tendl_2023/gamma_file/{el}/{name}/lib/endf/g-{name}.tendl"
)
TENDL = "TENDL-2023"


@dataclass(frozen=True)
class Archive:
    """One library that has to be downloaded by hand."""

    library: str
    file: str  # name expected in data/raw/libraries/
    page: str  # where a person can download it
    nuclides: int  # number of nuclides according to the paper's Table 1
    sha256: str = ""  # known in advance from an official source


ARCHIVES: tuple[Archive, ...] = (
    Archive(
        "ENDF/B-VIII.1",
        "endfb-viii.1-gammas.zip",
        "https://www.nndc.bnl.gov/endf-library/B-VIII.1/",
        222,
    ),
    Archive(
        "JENDL-5", "jendl5-g.tar.gz", "https://wwwndc.jaea.go.jp/ftpnd/jendl/jendl-5-g.html", 2684
    ),
    Archive(
        "IAEA-2019",
        "iaea-pd2019.tar.gz",
        "https://www-nds.iaea.org/photonuclear/",
        219,
        # from the git-annex key in github.com/IAEA-NDS/IAEA-PD2019
        "29a1edf72e68f9acfd1c16c00696e23f9c52f8c1191563ed34d9657da57df4a4",
    ),
)


def tendl_name(z: int, a: int) -> str:
    """TENDL's file name of a ground state, e.g. ``Ni060``."""
    return f"{ELEMENTS[z]}{a:03d}"


def _has_end_record(content: bytes) -> bool:
    """True if the last line is the ENDF end-of-tape record (material number -1)."""
    return content.rstrip(b"\r\n").rpartition(b"\n")[2][66:70] == b"  -1"


def fetch_tendl(labels: Iterable[str], raw_dir: Path, lock: LockFile, timeout_s: float) -> None:
    """Download the TENDL-2023 files of ``labels`` one after the other; complete files only."""
    out = raw_dir / "tendl2023"
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    missing = []
    for label in labels:
        nuclide = parse_label(label)
        name = tendl_name(nuclide.z, nuclide.a)
        dest, key = out / f"g-{name}.tendl", f"tendl2023/g-{name}.tendl"
        if dest.is_file() and lock.entries.get(key) == sha256sum(dest):
            continue
        url = TENDL_URL.format(el=ELEMENTS[nuclide.z], name=name)
        response = session.get(url, timeout=timeout_s)
        if response.status_code == 404:
            missing.append(label)
            continue
        response.raise_for_status()
        expected = int(response.headers.get("Content-Length", len(response.content)))
        if len(response.content) < expected or not _has_end_record(response.content):
            msg = f"{url}: incomplete file ({len(response.content)} of {expected} bytes)"
            raise OSError(msg)
        dest.write_bytes(response.content)
        lock.verify_or_record(key, dest)
    if missing:
        log.warning("TENDL-2023 has no file for {}", missing)


def available_archives(raw_dir: Path, lock: LockFile) -> dict[str, Path]:
    """Library -> archive, for the hand-downloaded archives that are present and intact."""
    found = {}
    for item in ARCHIVES:
        path = raw_dir / "libraries" / item.file
        folder = path.with_name(item.file.removesuffix(".zip").removesuffix(".tar.gz"))
        if not path.is_file() and folder.is_dir() and any(folder.iterdir()):
            files = sorted(p for p in folder.iterdir() if p.is_file())
            for file in files:
                lock.verify_or_record(f"libraries/{folder.name}/{file.name}", file)
            if len(files) < item.nuclides:
                log.warning("{}: {} single files, the whole library has {} nuclides",
                            item.library, len(files), item.nuclides)  # fmt: skip
            found[item.library] = folder
            continue
        if not path.is_file():
            log.warning(
                "{} is missing: download it from {} and save it as {} (or single files in {}/)",
                item.library, item.page, path, folder,
            )  # fmt: skip
            continue
        if item.sha256:
            lock.entries.setdefault(f"libraries/{item.file}", item.sha256)
        lock.verify_or_record(f"libraries/{item.file}", path)
        found[item.library] = path
    return found


def archive_texts(path: Path) -> Iterator[str]:
    """Text of every ENDF-6 file in a zip or tar archive, or in a folder of single files."""
    if path.is_dir():
        for file in sorted(p for p in path.iterdir() if p.is_file()):
            yield from _endf_text(file.read_bytes())
        return
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield from _endf_text(archive.read(info))
        return
    with tarfile.open(path) as archive:
        for member in archive:
            if member.isfile():
                handle = archive.extractfile(member)
                if handle is not None:
                    yield from _endf_text(handle.read())


def _endf_text(content: bytes) -> Iterator[str]:
    """Decode one archive member; members that are not ENDF-6 are skipped."""
    if content[:4] == b"PK\x03\x04":
        import io

        with zipfile.ZipFile(io.BytesIO(content)) as inner:
            for info in inner.infolist():
                yield from _endf_text(inner.read(info))
    elif b"1451" in content[:2000]:
        for part in split_materials(content):
            yield part.decode("latin-1")


def split_materials(content: bytes) -> Iterator[bytes]:
    """Cut a file with a whole library into its materials (a file with one is left as it is).

    A material ends with a line whose material, file and section numbers are all zero.
    """
    mark, first, at = b"   0 0  0", 0, 0
    while (at := content.find(mark, at)) >= 0:
        start = content.rfind(b"\n", 0, at) + 1
        end = content.find(b"\n", at) + 1 or len(content)
        if at - start == 66:
            yield content[first:end]
            first = end
        at = end if at - start == 66 else at + 1
    if b"1451" in content[first:]:
        yield content[first:]


def reduce_text(text: str) -> tuple[list[pd.DataFrame], list[dict]]:
    """Curves and reaction list of the materials in one file."""
    curves, coverage = [], []
    for m in read_materials(text):
        sigma, origin = m.gamma_n(GRID_MEV)
        lumped = m.lumped(GRID_MEV)
        reactions = m.mf3_reactions
        coverage.append(
            {
                "z": m.z, "a": m.a, "isomer": m.isomer, "origin": origin,
                "mt4": 4 in reactions, "mt5": 5 in reactions, "mt50": 50 in reactions,
                "n_reactions": len(reactions),
            }
        )  # fmt: skip
        frame = pd.DataFrame({"z": m.z, "a": m.a, "isomer": m.isomer, "energy_mev": GRID_MEV})
        frame["gamma_n_mb"] = np.nan if sigma is None else sigma
        frame["mt5_mb"] = np.nan if lumped is None else lumped
        curves.append(frame.astype({"gamma_n_mb": "float32", "mt5_mb": "float32"}))
    return curves, coverage


def reduce_library(library: str, texts: Iterable[str], workers: int = 4) -> tuple:
    """(curves, coverage) of one library, parsed in a few processes."""
    curves, coverage = [], []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        pending = []
        for text in texts:
            pending.append(pool.submit(reduce_text, text))
            if len(pending) >= 4 * workers:  # keep only a few files in memory
                part = pending.pop(0).result()
                curves += part[0]
                coverage += part[1]
        for future in pending:
            part = future.result()
            curves += part[0]
            coverage += part[1]
    log.info("{}: {} evaluated nuclides", library, len(coverage))
    return (
        pd.concat(curves, ignore_index=True).assign(library=library),
        pd.DataFrame(coverage).assign(library=library),
    )


def build_tables(raw_dir: Path, lock: LockFile) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reduce every library that is present."""
    parts = []
    tendl = sorted((raw_dir / "tendl2023").glob("*.tendl"))
    if tendl:
        texts = (p.read_text(encoding="latin-1") for p in tendl)
        parts.append(reduce_library(TENDL, texts))
    for library, path in available_archives(raw_dir, lock).items():
        parts.append(reduce_library(library, archive_texts(path)))
    if not parts:
        msg = "no evaluated library found"
        raise FileNotFoundError(msg)
    return (
        pd.concat([p[0] for p in parts], ignore_index=True),
        pd.concat([p[1] for p in parts], ignore_index=True),
    )
