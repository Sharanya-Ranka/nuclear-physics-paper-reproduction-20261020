"""Divide the long loops over several computers, and put the parts together again.

``--share 3/20`` computes the third of 20 parts and stores it; ``--join`` reads all parts
instead of computing. Every network and every retraining has its own seed, so the result does
not depend on the number of parts. Joining stops if a part is missing or was computed with
other settings.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from loguru import logger as log

NOT_RESULTS = {"n_workers", "device", "log_every_epochs"}  # settings that may differ


@dataclass(frozen=True)
class Share:
    """Part ``number`` (from 1) of ``total``."""

    number: int
    total: int

    @classmethod
    def parse(cls, text: str) -> "Share":
        """``"3/20"`` -> part 3 of 20."""
        number, slash, total = text.partition("/")
        if not slash or not number.isdigit() or not total.isdigit():
            msg = f"--share must look like 3/20, not '{text}'"
            raise ValueError(msg)
        share = cls(int(number), int(total))
        if not 1 <= share.number <= share.total:
            msg = f"there is no part {share.number} of {share.total}"
            raise ValueError(msg)
        return share

    def of[T](self, items: Sequence[T]) -> list[T]:
        """Every ``total``-th item, so that long and short ones are spread evenly."""
        return list(items[self.number - 1 :: self.total])


def _settings(config: object) -> dict[str, str]:
    return {k: str(v) for k, v in asdict(config).items() if k not in NOT_RESULTS}


def save(folder: Path, share: Share, config: object, result: object) -> Path:
    """Store one part together with its settings."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{share.number}-of-{share.total}.pt"
    torch.save({"settings": _settings(config), "result": result}, path)
    log.success("Part {} of {} stored in {}", share.number, share.total, path)
    return path


def load(folder: Path, config: object) -> list:
    """The results of all parts, in order."""
    found = sorted(folder.glob("*-of-*.pt"))
    totals = {p.stem.split("-of-")[1] for p in found}
    if len(totals) != 1:
        msg = f"{folder} must hold the parts of one division, found {sorted(totals) or 'none'}"
        raise RuntimeError(msg)
    total = int(totals.pop())
    results = []
    for number in range(1, total + 1):
        path = folder / f"{number}-of-{total}.pt"
        if not path.is_file():
            msg = f"part {number} of {total} is missing in {folder}"
            raise RuntimeError(msg)
        part = torch.load(path, weights_only=False)  # written by ``save``
        if part["settings"] != _settings(config):
            msg = f"{path} was computed with other settings"
            raise RuntimeError(msg)
        results.append(part["result"])
    log.info("Joined {} parts from {}", total, folder)
    return results
