"""Camera selection.

AVFoundation is the primary source because it delivers full-rate BGRA frames on
its own dispatch queue and reports real capability information. OpenCV is kept
as a fallback so the tool still runs on a machine where pyobjc is missing.
"""

from __future__ import annotations

import atexit

from .avf import AVFCamera, AVFoundationUnavailable, CVCamera, device_report, list_devices

__all__ = [
    "AVFCamera",
    "AVFoundationUnavailable",
    "CVCamera",
    "device_report",
    "list_devices",
    "open_camera",
    "close_all",
]

_OPEN: list[object] = []


def _register(camera):
    _OPEN.append(camera)
    return camera


@atexit.register
def close_all() -> None:
    """Release the camera on any exit path.

    macOS turns the green privacy LED on for as long as *any* process holds an
    AVCaptureSession, so leaking one is both a battery drain and a scary light.
    """
    while _OPEN:
        camera = _OPEN.pop()
        try:
            camera.stop()  # type: ignore[attr-defined]
        except Exception:
            pass


def open_camera(prefer_avf: bool = True, preset: str = "1920x1080",
                fallback_index: int = 0) -> AVFCamera | CVCamera:
    """Open the best available camera, degrading quietly."""
    if prefer_avf:
        try:
            return _register(AVFCamera(preset=preset).start())  # type: ignore[return-value]
        except Exception as exc:
            from ..util.logging import get

            get("capture").warning("AVFoundation unavailable (%s); using OpenCV", exc)
    return _register(CVCamera(index=fallback_index).start())  # type: ignore[return-value]
