"""Logging setup: rotating file handler plus rich console output.

WHY THIS EXISTS AS A MODULE
---------------------------
The project standard is "no silent failures". That is only enforceable if
every module logs to the same place with the same format, and if the file log
survives across runs so a failure can be diagnosed after the fact.

Two sinks, deliberately different:

* **File** (``logs/uhi.log``, rotating) -- full detail, plain text, machine
  greppable. This is the forensic record.
* **Console** (rich) -- human-facing, coloured, for watching a long job.

The file sink always records at DEBUG-or-configured level even when the
console is quieter, because the interesting detail is invariably the part
someone chose not to print.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

_CONFIGURED = False

FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-34s | %(message)s"
PLAIN_CONSOLE_FORMAT = "%(levelname)-8s | %(name)-28s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_file: Path | str = "logs/uhi.log",
    max_bytes: int = 10_485_760,
    backup_count: int = 5,
    rich_console: bool = True,
    force: bool = False,
) -> logging.Logger:
    """Configure root logging. Idempotent unless ``force`` is set."""
    global _CONFIGURED
    root = logging.getLogger()

    if _CONFIGURED and not force:
        return root
    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()

    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root.setLevel(numeric)

    # --- File sink ---------------------------------------------------------
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt=DATE_FORMAT))
    file_handler.setLevel(numeric)
    root.addHandler(file_handler)

    # --- Console sink ------------------------------------------------------
    console_handler: logging.Handler
    if rich_console:
        try:
            from rich.logging import RichHandler

            console_handler = RichHandler(
                rich_tracebacks=True,
                show_path=False,
                markup=False,
                log_time_format="[%H:%M:%S]",
            )
            console_handler.setFormatter(logging.Formatter("%(message)s"))
        except ImportError:
            # rich is a nicety, not a dependency of correctness.
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(
                logging.Formatter(PLAIN_CONSOLE_FORMAT, datefmt=DATE_FORMAT)
            )
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(
            logging.Formatter(PLAIN_CONSOLE_FORMAT, datefmt=DATE_FORMAT)
        )
    console_handler.setLevel(numeric)
    root.addHandler(console_handler)

    # Third-party chatter that drowns the signal during raster work.
    for noisy in (
        "rasterio._env",
        "rasterio._filepath",
        "fiona",
        "matplotlib",
        "urllib3",
        "botocore",
        "asyncio",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True
    root.debug("logging configured: level=%s file=%s", level, path)
    return root


def get_logger(name: str) -> logging.Logger:
    """Module-level logger. Use ``get_logger(__name__)``."""
    return logging.getLogger(name)
