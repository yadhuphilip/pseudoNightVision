"""AVFoundation capture for the built-in MacBook camera.

Two things this module exists to work around:

* ``cv2.VideoCapture`` on macOS gives no control over format selection, frame
  pacing or delegate threading. AVFoundation gives all three.
* ``libdispatch`` has no pyobjc binding, so the sample-buffer queue is created
  through ``ctypes`` and wrapped with ``objc.objc_object``.

What it deliberately does *not* do is set manual exposure, ISO, white balance
or focus. Phase 0 of ``docs/build.md`` proved this camera refuses all four, so
the pipeline treats the ISP's decisions as fixed input and compensates
downstream.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..util.logging import get

log = get("capture.avf")

_BGRA = None
_DELEGATE_CLASS = None


class AVFoundationUnavailable(RuntimeError):
    """Raised when pyobjc, the framework, or the camera itself is unavailable."""


def _imports():
    global _BGRA
    try:
        import objc
        from Foundation import NSObject
        from AVFoundation import (
            AVCaptureDevice,
            AVCaptureDeviceInput,
            AVCaptureSession,
            AVCaptureSessionPreset1280x720,
            AVCaptureSessionPreset1920x1080,
            AVCaptureSessionPresetHigh,
            AVCaptureVideoDataOutput,
            AVMediaTypeVideo,
        )
        from CoreMedia import CMSampleBufferGetImageBuffer
        from Quartz import kCVPixelBufferPixelFormatTypeKey, kCVPixelFormatType_32BGRA
    except Exception as exc:  # pragma: no cover - depends on host
        raise AVFoundationUnavailable(f"pyobjc/AVFoundation not available: {exc}") from exc

    if _BGRA is None:
        _BGRA = kCVPixelFormatType_32BGRA
    return {
        "objc": objc,
        "NSObject": NSObject,
        "AVCaptureDevice": AVCaptureDevice,
        "AVCaptureDeviceInput": AVCaptureDeviceInput,
        "AVCaptureSession": AVCaptureSession,
        "AVCaptureVideoDataOutput": AVCaptureVideoDataOutput,
        "AVMediaTypeVideo": AVMediaTypeVideo,
        "presets": {
            "1280x720": AVCaptureSessionPreset1280x720,
            "1920x1080": AVCaptureSessionPreset1920x1080,
            "high": AVCaptureSessionPresetHigh,
        },
        "pixel_format_key": kCVPixelBufferPixelFormatTypeKey,
        "pixel_format": kCVPixelFormatType_32BGRA,
        "CMSampleBufferGetImageBuffer": CMSampleBufferGetImageBuffer,
    }


def _make_queue(name: str = "pnv.capture") -> tuple[object, object]:
    """Create a serial dispatch queue and wrap the raw pointer as an ObjC object."""
    lib = ctypes.CDLL(ctypes.util.find_library("System"))
    lib.dispatch_queue_create.restype = ctypes.c_void_p
    lib.dispatch_queue_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    ptr = lib.dispatch_queue_create(name.encode(), None)
    if not ptr:
        raise AVFoundationUnavailable("dispatch_queue_create returned NULL")
    objc = _imports()["objc"]
    return objc.objc_object(c_void_p=ptr), ptr


def list_devices() -> list[str]:
    mods = _imports()
    devices = mods["AVCaptureDevice"].devicesWithMediaType_(mods["AVMediaTypeVideo"])
    return [str(d.localizedName()) for d in devices]


def device_report() -> dict:
    """Everything AVFoundation will tell us about the selected camera."""
    mods = _imports()
    AVCaptureDevice = mods["AVCaptureDevice"]
    device = AVCaptureDevice.defaultDeviceWithMediaType_(mods["AVMediaTypeVideo"])
    if device is None:
        raise AVFoundationUnavailable("no video capture device found")

    import AVFoundation as AVF

    modes = {
        n: bool(device.isExposureModeSupported_(getattr(AVF, f"AVCaptureExposureMode{n}")))
        for n in ("Locked", "Custom", "ContinuousAuto")
        if hasattr(AVF, f"AVCaptureExposureMode{n}")
    }
    formats = []
    for fmt in device.formats():
        desc = fmt.formatDescription()
        dims = AVF.CMVideoFormatDescriptionGetDimensions(desc)
        ranges = [
            (float(r.minFrameRate()), float(r.maxFrameRate()))
            for r in fmt.videoSupportedFrameRateRanges()
        ]
        formats.append(
            {
                "width": int(dims.width),
                "height": int(dims.height),
                "fps": ranges,
                "min_iso": float(fmt.minISO()),
                "max_iso": float(fmt.maxISO()),
            }
        )
    return {
        "name": str(device.localizedName()),
        "model": str(device.modelID()),
        "unique_id": str(device.uniqueID()),
        "exposure_modes": modes,
        "custom_exposure": modes.get("Custom", False),
        "locked_white_balance": bool(
            device.isWhiteBalanceModeSupported_(AVF.AVCaptureWhiteBalanceModeLocked)
        ),
        "locked_focus": bool(device.isFocusModeSupported_(AVF.AVCaptureFocusModeLocked)),
        "formats": formats,
    }


@dataclass
class Frame:
    image: np.ndarray
    captured_at: float
    index: int


@dataclass
class CaptureStats:
    delivered: int = 0
    dropped: int = 0
    fps: float = 0.0
    shape: tuple[int, ...] = (0, 0, 0)
    errors: list[str] = field(default_factory=list)


class AVFCamera:
    """Threaded AVFoundation frame source with a latest-frame slot."""

    def __init__(self, preset: str = "1920x1080", mirror: bool = True,
                 buffer_depth: int = 2) -> None:
        self.preset = preset
        self.mirror = mirror
        self._frames: deque[Frame] = deque(maxlen=max(1, buffer_depth))
        self._lock = threading.Lock()
        self._session = None
        self._device = None
        self._delegate = None
        self._queue = None
        self._queue_ptr = None
        self._index = 0
        self._running = False
        self._last_arrival = 0.0
        self.stats = CaptureStats()

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "AVFCamera":
        mods = _imports()
        NSObject = mods["NSObject"]

        device = mods["AVCaptureDevice"].defaultDeviceWithMediaType_(
            mods["AVMediaTypeVideo"]
        )
        if device is None:
            raise AVFoundationUnavailable("no camera device")
        self._device = device

        session = mods["AVCaptureSession"].alloc().init()
        preferred = mods["presets"].get(self.preset)
        if preferred is not None:
            try:
                session.setSessionPreset_(preferred)
            except Exception:  # pragma: no cover - preset support varies
                log.debug("session preset %s rejected", self.preset)

        device_input, error = mods["AVCaptureDeviceInput"].deviceInputWithDevice_error_(
            device, None
        )
        if device_input is None:
            raise AVFoundationUnavailable(f"cannot open camera input: {error}")
        if not session.canAddInput_(device_input):
            raise AVFoundationUnavailable("session rejected camera input")
        session.addInput_(device_input)

        output = mods["AVCaptureVideoDataOutput"].alloc().init()
        output.setAlwaysDiscardsLateVideoFrames_(True)
        output.setVideoSettings_(
            {mods["pixel_format_key"]: mods["pixel_format"]}
        )

        queue, queue_ptr = _make_queue()
        self._queue, self._queue_ptr = queue, queue_ptr

        camera = self

        global _DELEGATE_CLASS
        if _DELEGATE_CLASS is None:
            class _Delegate(NSObject):
                def captureOutput_didOutputSampleBuffer_fromConnection_(
                    self, _output, sample_buffer, _connection
                ):
                    try:
                        from .buffer import sample_buffer_to_bgra

                        image = sample_buffer_to_bgra(sample_buffer)
                        if image is not None:
                            camera._on_frame(image)
                    except Exception as exc:  # pragma: no cover - defensive
                        camera.stats.errors.append(str(exc))

            _DELEGATE_CLASS = _Delegate

        delegate = _DELEGATE_CLASS.alloc().init()
        output.setSampleBufferDelegate_queue_(delegate, queue)
        self._delegate = delegate
        session.addOutput_(output)

        self._session = session
        session.startRunning()
        self._running = True
        log.info("camera started (%s)", self.preset)
        return self

    def _on_frame(self, image: np.ndarray) -> None:
        now = time.perf_counter()
        with self._lock:
            if self._frames and len(self._frames) == self._frames.maxlen:
                self.stats.dropped += 1
            self._index += 1
            self._frames.append(Frame(image=image, captured_at=now, index=self._index))
            self.stats.delivered += 1
            gap = now - self._last_arrival if self._last_arrival else 0.0
            self._last_arrival = now
            if gap > 0:
                inst = 1.0 / gap
                self.stats.fps = inst if self.stats.fps == 0 else 0.9 * self.stats.fps + 0.1 * inst
        self.stats.shape = image.shape

    # -- reading -------------------------------------------------------
    def read(self, timeout: float = 2.0) -> Frame | None:
        """Return the newest frame that has not been handed out yet."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            with self._lock:
                if self._frames:
                    return self._frames.pop()
            time.sleep(0.002)
        return None

    def poke(self) -> Frame | None:
        """Non-blocking newest-frame read."""
        with self._lock:
            return self._frames.pop() if self._frames else None

    def stop(self) -> None:
        self._running = False
        if self._session is not None:
            try:
                self._session.stopRunning()
            except Exception:  # pragma: no cover - defensive
                pass
        self._session = None
        self._delegate = None
        with self._lock:
            self._frames.clear()

    @property
    def size(self) -> tuple[int, int]:
        with self._lock:
            if not self._frames:
                return (0, 0)
            h, w = self._frames[-1].image.shape[:2]
            return (w, h)

    def __enter__(self) -> "AVFCamera":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


class CVCamera:
    """Fallback using OpenCV. No delegate control, but it always runs."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 mirror: bool = True) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.mirror = mirror
        self._cap = None
        self._index = 0
        self.stats = CaptureStats()

    def start(self) -> "CVCamera":
        import cv2

        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            raise AVFoundationUnavailable("OpenCV could not open the camera")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        return self

    def read(self, timeout: float = 2.0) -> Frame | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok:
            self.stats.errors.append("read failed")
            return None
        self._index += 1
        self.stats.delivered = self._index
        self.stats.shape = frame.shape
        return Frame(image=frame, captured_at=time.perf_counter(), index=self._index)

    def poke(self) -> Frame | None:
        return self.read(timeout=0.0)

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None

    @property
    def size(self) -> tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(3)) or self.width,
            int(self._cap.get(4)) or self.height,
        )

    def __enter__(self) -> "CVCamera":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()
