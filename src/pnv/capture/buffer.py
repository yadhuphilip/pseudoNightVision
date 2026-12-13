"""Zero-copy helpers for turning CoreVideo pixel buffers into numpy arrays."""

from __future__ import annotations

import numpy as np


def pixel_buffer_to_bgra(pixel_buffer) -> np.ndarray:
    """Copy a locked-or-unlocked ``CVPixelBuffer`` into an HxWx4 uint8 array."""
    from Quartz import (
        CVPixelBufferGetBaseAddress,
        CVPixelBufferGetBytesPerRow,
        CVPixelBufferGetHeight,
        CVPixelBufferGetWidth,
        CVPixelBufferLockBaseAddress,
        CVPixelBufferUnlockBaseAddress,
    )

    CVPixelBufferLockBaseAddress(pixel_buffer, 1)  # 1 == read-only
    try:
        width = int(CVPixelBufferGetWidth(pixel_buffer))
        height = int(CVPixelBufferGetHeight(pixel_buffer))
        stride = int(CVPixelBufferGetBytesPerRow(pixel_buffer))
        base = CVPixelBufferGetBaseAddress(pixel_buffer)
        raw = base.as_buffer(stride * height)
        # Row stride is usually wider than the pixel payload; slice it off.
        flat = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
        return flat[:, : width * 4].reshape(height, width, 4).copy()
    finally:
        CVPixelBufferUnlockBaseAddress(pixel_buffer, 1)


def sample_buffer_to_bgra(sample_buffer) -> np.ndarray | None:
    from CoreMedia import CMSampleBufferGetImageBuffer

    pixel_buffer = CMSampleBufferGetImageBuffer(sample_buffer)
    if pixel_buffer is None:
        return None
    return pixel_buffer_to_bgra(pixel_buffer)
