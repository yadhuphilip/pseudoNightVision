#!/usr/bin/env python3
"""Standalone camera probe, runnable without installing the package."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pnv.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["probe", *sys.argv[1:]]))
