"""Loguru logging: a rich console sink and a rotating plain-text file sink.

Adapted from the lanthanides project (``nn_nuclear_xs.utils.logger_setup``). Differences:
* the levels of the console and of the file are set separately (console INFO, file DEBUG
  by default; ``--log-level`` / ``--file-log-level`` on the CLI change them);
* the file rotates (``LogConfig.rotation``);
* ``setup_worker_logging`` configures logging inside the worker processes that fit the
  PINNs in parallel (rich consoles cannot be shared between processes).
"""

import contextlib
import logging
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.logging import RichHandler

from vauterin_repro.config.logs import LogConfig

_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {process.id} | "
    "{name}:{function}:{line} - {message}"
)


class InterceptHandler(logging.Handler):
    """Send records of the standard ``logging`` module (used by libraries) to loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """Re-emit one standard-library record through loguru."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = logging.currentframe(), 0
        # walk up to the frame that actually called logging
        while frame and (depth == 0 or frame.f_code.co_filename == logging.__file__):
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def _add_console(level: str) -> int:
    """Pretty console output through rich (time, level, source line, function name)."""
    # when the output is not a terminal (piped, CI) rich would wrap at 80 columns
    console = Console(stderr=False, width=None if sys.stdout.isatty() else 160)
    handler = RichHandler(
        console=console,
        rich_tracebacks=True,
        show_time=True,
        show_level=True,
        show_path=True,
        markup=False,  # data samples contain brackets; never interpret them as markup
    )

    def rich_sink(message) -> None:
        record = message.record
        log_record = logging.LogRecord(
            name=record["name"] or "",
            level=record["level"].no,
            pathname=record["file"].path,
            lineno=record["line"],
            msg=f"{record['function']}: {record['message']}",
            args=(),
            exc_info=None,
        )
        log_record.levelname = record["level"].name
        handler.emit(log_record)
        exc = record["exception"]
        if exc and exc.type:
            console.print_exception(show_locals=False)

    return logger.add(rich_sink, level=level, format="{message}", colorize=False)


def _add_file(log_file: Path, level: str, config: LogConfig) -> int:
    """Plain-text file log with full tracebacks (variables included) on errors."""
    return logger.add(
        sink=log_file,
        level=level,
        format=_FILE_FORMAT,
        rotation=config.rotation,
        retention=config.retention,
        backtrace=True,
        diagnose=True,
        enqueue=True,
        encoding="utf-8",
    )


def setup_logging(
    config: LogConfig, console_level: str | None = None, file_level: str | None = None
) -> None:
    """Configure the main process: rich console + rotating file, libraries intercepted."""
    with contextlib.suppress(ValueError):
        logger.remove(0)  # the default stderr sink
    config.log_dir.mkdir(parents=True, exist_ok=True)
    _add_console(console_level or config.console_level)
    _add_file(config.log_file, file_level or config.file_level, config)
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    # libraries (matplotlib, urllib3, xgboost ...) only report warnings and errors
    logging.getLogger().setLevel(logging.WARNING)
    logger.debug(
        "Logging set up: console={}, file={} ({})",
        console_level or config.console_level,
        file_level or config.file_level,
        config.log_file,
    )


def setup_worker_logging(config: LogConfig, file_level: str) -> None:
    """Configure a worker process: append to the same file, warnings to stderr.

    Workers are started with the ``spawn`` method, so they begin with loguru's default
    sink only. Interleaving of lines from different workers is possible but harmless:
    every line carries the process id.
    """
    logger.remove()
    logger.add(sys.stderr, level="WARNING", format="{level: <8} | worker {process.id} | {message}")
    _add_file(config.log_file, file_level, config)
