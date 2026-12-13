#!/usr/bin/env python3
"""Render every palette as a ramp strip so the looks can be compared."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pnv.proc.color import list_palettes, palette_strip  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "captures/palettes.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    strip = palette_strip(list_palettes(), width=900, height=72)
    cv2.imwrite(str(out), strip)
    print(f"wrote {out} ({strip.shape[1]}x{strip.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
