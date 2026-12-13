"""End-to-end pipeline behaviour on a synthetic dark scene."""

from __future__ import annotations

import numpy as np

from pnv.config import PRESETS, Settings
from pnv.proc.color import bgra_to_gray
from pnv.app.engine import Pipeline


def _dark_bgra(scene: np.ndarray, gain: float = 0.12, sigma: float = 0.004,
               seed: int = 0) -> np.ndarray:
    """Compress a scene into the low-code-value band a dark room produces."""
    rng = np.random.default_rng(seed)
    squeezed = scene * gain + sigma * rng.standard_normal(scene.shape)
    squeezed = np.clip(squeezed, 0.0, 1.0)
    u8 = (squeezed * 255).astype(np.uint8)
    bgra = np.dstack([u8, u8, u8, np.full_like(u8, 255)])
    return np.ascontiguousarray(bgra)


def test_bgra_helper_compresses(scene):
    frame = _dark_bgra(scene)
    gray = bgra_to_gray(frame)
    assert gray.max() < 0.1
    assert gray.min() >= 0.0


def test_pipeline_preserves_shape_and_dtype(scene):
    settings = Settings().load("steady")
    pipe = Pipeline()
    out = pipe.process(_dark_bgra(scene), settings)
    assert out.display.dtype == np.uint8
    assert out.display.shape == (scene.shape[0], scene.shape[1], 3)
    assert not np.isnan(out.luma).any()


def test_pipeline_reduces_noise_with_stacking(scene):
    settings = Settings().load("deep")
    pipe = Pipeline()

    single = Settings().load("live")
    pipe.process(_dark_bgra(scene, seed=1), single)
    sigma_single = pipe.process(_dark_bgra(scene, seed=2), single).sigma_out

    pipe.reset()
    sigma_prev = None
    for i in range(40):
        result = pipe.process(_dark_bgra(scene, seed=100 + i), settings)
        sigma_prev = result.sigma_out
    assert sigma_prev is not None
    assert sigma_prev < sigma_single


def test_pipeline_renders_structure_not_black(scene):
    settings = Settings().load("deep")
    pipe = Pipeline()
    for i in range(30):
        result = pipe.process(_dark_bgra(scene, seed=200 + i), settings)
    luma = result.luma
    # The bright block must survive the stretch; the black patch must not.
    block = luma[60:100, 60:120].mean()
    flat = luma[190:220, 30:80].mean()
    assert block > 60
    assert block > flat + 20


def test_heat_field_mode_runs(scene):
    settings = Settings().load("deep")
    settings.field = "heat"
    settings.palette = "ironbow"
    pipe = Pipeline()
    result = None
    for i in range(12):
        result = pipe.process(_dark_bgra(scene, seed=300 + i), settings)
    assert result is not None
    assert result.display.shape[2] == 3
    assert result.luma.dtype == np.uint8


def test_every_preset_processes(scene):
    pipe = Pipeline()
    for name in PRESETS:
        settings = Settings().load(name)
        result = pipe.process(_dark_bgra(scene, seed=1), settings)
        assert result.display.shape[2] == 3
        assert result.stack_count >= 1


def test_settings_palette_cycle_wraps():
    settings = Settings()
    seen = {settings.cycle_palette(1) for _ in range(6)}
    assert "green" in seen
    assert len(seen) >= 5
