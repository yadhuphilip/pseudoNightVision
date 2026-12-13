"""Presets, palettes and the mutable runtime settings object.

The MacBook built-in camera exposes no manual exposure, ISO, white balance or
focus control (see ``docs/build.md`` - Phase 0). That removes every "collect
more light" lever except time, so a preset is really just a stacking policy:
how many 1/30 s frames to average and how hard to clean the result.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

PALETTES: tuple[str, ...] = ("green", "ironbow", "inferno", "whitehot", "amber", "gray")


@dataclass(frozen=True)
class Preset:
    """A stacking + rendering policy."""

    name: str
    label: str
    stack: int
    motion: float
    denoise: float
    k_sigma: float
    gamma: float
    clahe: float
    palette: str
    note: str = ""

    @property
    def convergence_s(self) -> float:
        """Rough wall-clock time for the running average to settle at 30 fps."""
        return max(self.stack, 1) / 30.0


PRESETS: dict[str, Preset] = {
    "live": Preset(
        name="live",
        label="Live",
        stack=1,
        motion=0.95,
        denoise=1.0,
        k_sigma=1.2,
        gamma=0.80,
        clahe=1.2,
        palette="green",
        note="no stacking, lowest latency",
    ),
    "steady": Preset(
        name="steady",
        label="Steady",
        stack=8,
        motion=0.75,
        denoise=1.9,
        k_sigma=1.8,
        gamma=0.82,
        clahe=1.5,
        palette="green",
        note="8-frame adaptive average, hold the laptop still",
    ),
    "deep": Preset(
        name="deep",
        label="Deep",
        stack=32,
        motion=0.50,
        denoise=2.7,
        k_sigma=2.2,
        gamma=0.85,
        clahe=1.8,
        palette="green",
        note="32-frame stack, +2.5 stops of cleanliness",
    ),
    "ultra": Preset(
        name="ultra",
        label="Ultra",
        stack=120,
        motion=0.25,
        denoise=3.2,
        k_sigma=2.6,
        gamma=0.88,
        clahe=2.0,
        palette="green",
        note="120-frame stack, static scene only",
    ),
}

DEFAULT_PRESET = "steady"


@dataclass
class Settings:
    """Everything the viewer can change without restarting."""

    preset: str = DEFAULT_PRESET
    palette: str = "green"
    field: str = "luma"
    stack: int = 8
    motion: float = 0.75
    denoise: float = 1.9
    k_sigma: float = 1.8
    gamma: float = 0.82
    clahe: float = 1.5
    align: bool = True
    compare: bool = False
    frozen: bool = False
    hud: bool = True

    def load(self, name: str) -> "Settings":
        """Adopt a preset in place and return self for chaining."""
        if name not in PRESETS:
            raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
        p = PRESETS[name]
        self.preset = p.name
        self.palette = p.palette
        self.field = "luma"
        self.stack = p.stack
        self.motion = p.motion
        self.denoise = p.denoise
        self.k_sigma = p.k_sigma
        self.gamma = p.gamma
        self.clahe = p.clahe
        return self

    def cycle_palette(self, step: int = 1) -> str:
        i = PALETTES.index(self.palette) if self.palette in PALETTES else 0
        self.palette = PALETTES[(i + step) % len(PALETTES)]
        return self.palette

    def clone(self) -> "Settings":
        return replace(self)
