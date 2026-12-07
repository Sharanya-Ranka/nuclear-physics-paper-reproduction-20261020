"""Consolidated, immutable application configuration.

``AppConfig`` collects the data, model and logging settings. It is a frozen dataclass:
the CLI builds a modified copy with ``dataclasses.replace`` (e.g. for ``--profile clean``)
instead of mutating a global.
"""

from dataclasses import dataclass, field

from vauterin_repro.config.data import DataConfig
from vauterin_repro.config.logs import LogConfig
from vauterin_repro.config.models import ModelConfig


@dataclass(frozen=True)
class AppConfig:
    """All configuration together. Creating one has no side effects."""

    log: LogConfig = field(default_factory=LogConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


cfg = AppConfig()
