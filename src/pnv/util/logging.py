"""Console logging with a single switch."""

from __future__ import annotations

import logging

_CONFIGURED = False


def setup_logging(verbose: bool = False) -> None:
    global _CONFIGURED
    level = logging.DEBUG if verbose else logging.INFO
    if not _CONFIGURED:
        logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
        _CONFIGURED = True
    logging.getLogger("pnv").setLevel(level)


def get(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("pnv") else f"pnv.{name}")
