"""Logging configuration (no side effects at import time).

Levels, from most to least verbose, and what each is used for in this project:

* ``TRACE``   every single item: each EXFOR subentry read, each PINN epoch, each CI run.
* ``DEBUG``   per-object detail and data samples: one line per isotope / data set,
              ``DataFrame.head()`` samples, loss components every ``log_every_epochs``.
* ``INFO``    progress of the pipeline stages and their summary numbers.
* ``SUCCESS`` a stage finished and its outputs were written.
* ``WARNING`` something suspicious that does not stop the run (an isotope without S_n,
              a NaN monotonicity term, a showcase isotope without data ...).
* ``ERROR``   a unit of work failed (one isotope's fit); the pipeline continues.
* ``CRITICAL``the command failed and the process exits with status 1.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LogConfig:
    """Where and how much to log. The log folder is created by ``setup_logging``."""

    log_dir: Path = Path("logs")
    log_file: Path = Path("logs/vauterin_repro.log")
    console_level: str = "INFO"
    file_level: str = "DEBUG"
    # rotate the human-readable log so repeated full runs do not fill the disk
    rotation: str = "50 MB"
    retention: int = 5
