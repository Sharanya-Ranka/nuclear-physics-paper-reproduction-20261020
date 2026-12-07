"""Entry point: ``uv run main.py <command>`` is the same as ``uv run vrepro <command>``."""

import sys

from vauterin_repro.cli import main

if __name__ == "__main__":
    sys.exit(main())
