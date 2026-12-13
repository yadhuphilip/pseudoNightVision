"""On-screen status overlay."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import PRESETS, Settings

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _line(img, text, y, colour=(200, 255, 200), scale=0.5, thick=1):
    cv2.putText(img, text, (12, y), _FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (12, y), _FONT, scale, colour, thick, cv2.LINE_AA)


def draw(img: np.ndarray, settings: Settings, info: dict) -> np.ndarray:
    """Draw the HUD in place and return the image."""
    h = img.shape[0]
    lines = [
        f"PNV  preset={settings.preset}  palette={settings.palette}  field={settings.field}",
        f"stack={settings.stack:>3}  denoise={settings.denoise:.1f}  k={settings.k_sigma:.1f}  "
        f"gamma={settings.gamma:.2f}",
        f"fps={info.get('fps', 0):5.1f}  pipeline={info.get('ms', 0):5.1f}ms  "
        f"latency={info.get('latency', 0):5.0f}ms",
        f"stacked={info.get('stack_count', 0):>3}  sigma {info.get('sigma_in', 0) * 255:.2f}"
        f" -> {info.get('sigma_out', 0) * 255:.2f} DN  "
        f"snr={info.get('snr', 0):5.1f}dB",
    ]
    if settings.frozen:
        lines.append("FROZEN - press space to resume")
    for i, text in enumerate(lines):
        _line(img, text, 22 + i * 20)

    help_lines = [
        "1 live  2 steady  3 deep  4 ultra",
        "h/palette  f field  c compare  space freeze",
        "d/D denoise  s/S stack  k/K clamp  g gamma  p save  q quit",
    ]
    y0 = h - 12 - 20 * (len(help_lines) - 1)
    for i, text in enumerate(help_lines):
        _line(img, text, y0 + i * 20, (150, 210, 255), 0.42)
    return img


def preset_lines() -> list[str]:
    return [f"{p.name:<7} {p.label:<7} stack={p.stack:<4} {p.note}" for p in PRESETS.values()]
