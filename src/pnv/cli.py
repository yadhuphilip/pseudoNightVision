"""Command line entry point: probe | calib | run | still | bench."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .capture import device_report, open_camera
from .config import DEFAULT_PRESET, PALETTES, PRESETS, Settings
from .proc import calibrate as cal_mod
from .proc import color, denoise, temporal, tonemap
from .util.logging import get, setup_logging
from .util.stats import estimate_sigma, snr_db, temporal_sigma

log = get("cli")


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #
def cmd_probe(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    print(f"PNV {__version__} - camera capability probe")
    print("=" * 68)

    try:
        report = device_report()
    except Exception as exc:
        print(f"AVFoundation unavailable: {exc}")
        return 1

    print(f"device      : {report['name']}  ({report['model']})")
    print(f"exposure    : {report['exposure_modes']}")
    print(f"WB lock     : {report['locked_white_balance']}")
    print(f"focus lock  : {report['locked_focus']}")
    print(f"formats     : {len(report['formats'])}")
    for fmt in report["formats"]:
        fps = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in fmt["fps"])
        print(f"   {fmt['width']}x{fmt['height']:<5} fps[{fps}]"
              f"  iso {fmt['min_iso']:.0f}-{fmt['max_iso']:.0f}")

    print("-" * 68)
    print("CAPABILITY VERDICT")
    if report["custom_exposure"]:
        print("  custom exposure supported -> long-exposure mode is possible")
    else:
        print("  custom exposure NOT supported -> exposure is fixed by the ISP")
        print("  consequence: the only way to collect more light is stacking frames")
    if not report["locked_white_balance"]:
        print("  white balance cannot be locked -> stack only luma, and normalise gain")

    print("-" * 68)
    print(f"measuring live stream for {args.seconds:g}s ...")
    camera = open_camera(prefer_avf=True, preset=args.camera)
    try:
        deadline = time.perf_counter() + args.seconds
        frames = 0
        sigmas: list[float] = []
        last = None
        while time.perf_counter() < deadline:
            frame = camera.read(timeout=0.5)
            if frame is None:
                continue
            frames += 1
            last = frame.image
            if frames % 10 == 0:
                gray = color.bgra_to_gray(frame.image)
                sigmas.append(estimate_sigma(gray))
        elapsed = args.seconds
        stats = camera.stats
    finally:
        camera.stop()

    if last is None:
        print("no frames received - check Camera permission for this terminal")
        return 1

    gray = color.bgra_to_gray(last)
    sigma = float(np.median(sigmas)) if sigmas else estimate_sigma(gray)
    p01, p50, p99 = np.percentile(gray, [1, 50, 99])
    levels = int((p99 - p01) * 255)

    print(f"frames      : {frames} in {elapsed:g}s  ({frames / elapsed:.1f} fps)")
    print(f"shape       : {last.shape}")
    print(f"luma 1/50/99: {p01 * 255:.1f} / {p50 * 255:.1f} / {p99 * 255:.1f} DN")
    print(f"usable range: ~{levels} DN of 255  (~{np.log2(max(levels, 2)):.1f} bits)")
    print(f"noise sigma : {sigma * 255:.2f} DN")
    print(f"snr (p50)   : {snr_db(max(p50, 1e-6), max(sigma, 1e-6)):.1f} dB")
    print(f"dropped     : {stats.dropped}")
    print()
    print("Interpretation: a single frame carries the signal above. Stacking N")
    print("frames improves snr by 10*log10(N) dB; that is the entire budget.")
    return 0


# --------------------------------------------------------------------------- #
# calib
# --------------------------------------------------------------------------- #
def cmd_calib(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    out = Path(args.out)
    print("Dark-frame calibration: cover the lens completely, then press Enter.")
    if not args.yes:
        input()
    camera = open_camera(preset=args.camera)
    frames: list[np.ndarray] = []
    try:
        deadline = time.perf_counter() + args.seconds
        print(f"capturing for {args.seconds:g}s ...")
        while time.perf_counter() < deadline:
            frame = camera.read(timeout=0.5)
            if frame is None:
                continue
            frames.append(color.bgra_to_gray(frame.image))
    finally:
        camera.stop()

    if len(frames) < 8:
        print(f"only {len(frames)} frames captured; aborting")
        return 1

    cal = cal_mod.build_dark(frames)
    cal_mod.save(out, cal)
    print(f"frames      : {len(frames)}")
    print(f"dark median : {cal.notes['dark_median'] * 255:.2f} DN")
    print(f"sigma       : {cal.sigma * 255:.2f} DN")
    print(f"hot pixels  : {int(cal.notes['hot_pixels'])}  "
          f"({cal.notes['hot_fraction'] * 100:.3f}%)")
    if cal.notes["dark_median"] > 0.1:
        print()
        print("WARNING: the master dark is far brighter than a covered lens")
        print("         should be. If the lens was not fully covered, delete")
        print(f"         {out} and run this again.")
    print(f"saved       : {out}")
    return 0


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def cmd_run(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    from .app import ui

    return ui.run(
        preset=args.preset,
        calib_path=args.calib,
        camera_preset=args.camera,
        save_dir=args.save,
        max_seconds=args.seconds,
        headless=args.headless,
        scale=args.scale,
        palette=args.palette,
    )


# --------------------------------------------------------------------------- #
# still
# --------------------------------------------------------------------------- #
def _collect(camera, count: int, timeout: float = 0.5,
             max_wait: float = 30.0) -> list[np.ndarray]:
    """Grab ``count`` frames, tolerating the camera's start-up gap."""
    frames: list[np.ndarray] = []
    deadline = time.perf_counter() + max_wait
    while len(frames) < count and time.perf_counter() < deadline:
        frame = camera.read(timeout=timeout)
        if frame is None:
            continue
        frames.append(color.bgra_to_gray(frame.image))
    return frames


def cmd_still(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    settings = Settings().load(args.preset)
    calibration = cal_mod.load(Path(args.calib))
    camera = open_camera(preset=args.camera)
    print(f"capturing {args.frames} frames ... hold still")
    try:
        frames = _collect(camera, args.frames)
    finally:
        camera.stop()

    if not frames:
        print("no frames captured")
        return 1

    stack = temporal.ProgressiveStack(max_frames=len(frames))
    aligner = temporal.Aligner()
    reference = None
    for frame in frames:
        f = frame
        if calibration and calibration.valid and calibration.applies_to(f):
            from .proc.calibrate import apply_dark, repair_hot

            f = repair_hot(f, calibration.hot)
            f = apply_dark(f, calibration)
        if reference is None:
            reference = f
        else:
            dx, dy = aligner.estimate(reference, f)
            f = aligner.warp(f, dx, dy)
        stack.add(f)

    averaged = stack.image()
    sigma = estimate_sigma(averaged)
    cleaned = denoise.denoise(averaged, strength=settings.denoise, sigma=sigma)
    luma = tonemap.render(
        cleaned,
        sigma=estimate_sigma(cleaned),
        k_sigma=settings.k_sigma,
        gamma=settings.gamma,
        clahe_clip=settings.clahe,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    display = color.apply_palette(luma, args.palette or settings.palette)
    display = np.ascontiguousarray(display[:, ::-1])
    cv2.imwrite(str(out), display)
    raw = color.apply_palette(
        tonemap.render(averaged, sigma=sigma, k_sigma=settings.k_sigma,
                       gamma=settings.gamma, clahe_clip=0.0, use_snr_weight=False),
        "gray",
    )
    cv2.imwrite(str(out.with_name(out.stem + "_raw.png")), np.ascontiguousarray(raw[:, ::-1]))

    print(f"frames stacked : {stack.count}")
    print(f"sigma  in/out  : {sigma * 255:.2f} -> {estimate_sigma(cleaned) * 255:.2f} DN")
    print(f"snr gain       : {10 * np.log10(max(stack.count, 1)):.1f} dB (theory)")
    print(f"saved          : {out}")
    return 0


# --------------------------------------------------------------------------- #
# bench
# --------------------------------------------------------------------------- #
def cmd_bench(args: argparse.Namespace) -> int:
    setup_logging(args.verbose)
    camera = open_camera(preset=args.camera)
    print(f"collecting {args.frames} frames for the stacking benchmark ...")
    try:
        frames = _collect(camera, args.frames)
    finally:
        camera.stop()

    if len(frames) < 12:
        print(f"only {len(frames)} frames captured; aborting")
        return 1

    # Work on a centre crop. A crop keeps per-pixel noise exactly as the sensor
    # delivered it (unlike a downscale, which averages noise away), and it
    # keeps the group means small enough to hold in memory.
    h, w = frames[0].shape
    size = int(min(args.crop, h, w))
    y0, x0 = (h - size) // 2, (w - size) // 2
    box = (slice(y0, y0 + size), slice(x0, x0 + size))

    # Align and level-match first, so the curve reflects the real pipeline.
    aligner = temporal.Aligner()
    reference = frames[0]
    level = float(np.percentile(reference, 60.0))
    aligned: list[np.ndarray] = []
    for frame in frames:
        dx, dy = aligner.estimate(reference, frame)
        warped = aligner.warp(frame, dx, dy)
        warped, _ = temporal.normalize_exposure(warped, level)
        aligned.append(np.ascontiguousarray(warped[box]))

    # The camera's ISP keeps re-grading the scene while it runs, so raw frames
    # differ by slow gain changes as well as noise. High-pass each frame so
    # that only per-pixel noise survives; that is the thing stacking can beat.
    def highpass(frame: np.ndarray) -> np.ndarray:
        return frame - cv2.GaussianBlur(frame, (0, 0), 2.0)

    hp = [highpass(frame) for frame in aligned]
    level_map = np.mean(aligned, axis=0)
    single = temporal_sigma(hp, level=level_map) * 255.0
    print()
    print(f"scene       : {size}x{size} centre crop, {len(aligned)} frames")
    print(f"single frame: {single:.3f} DN noise sigma (high-passed)")
    print()
    print(f"{'stack':>6} {'sigma DN':>10} {'gain dB':>9} {'theory':>8} {'delta':>7}")
    print("-" * 46)
    rows = []
    n = 1
    while n <= len(aligned) // 6:
        # Split the run into non-overlapping blocks of n frames and treat each
        # block mean as one observation of the same static scene. The spread
        # across block means at each pixel is that pixel's noise, so the
        # median over pixels needs no flat patch and no bright scene.
        groups = [np.mean(hp[i : i + n], axis=0)
                  for i in range(0, len(hp) - n + 1, n)]
        sigma = temporal_sigma(groups, level=level_map) * 255.0
        base = single if single > 1e-9 else max(sigma, 1e-9)
        gain = 20 * np.log10(base / max(sigma, 1e-9))
        theory = 10 * np.log10(n)
        print(f"{n:>6} {sigma:>10.3f} {gain:>9.2f} {theory:>8.2f} {gain - theory:>7.2f}")
        rows.append((n, sigma, gain, theory))
        n *= 2

    print()
    if single < 1.5:
        print("NOTE: single-frame sigma is under 1.5 DN. At this light level 8-bit")
        print("      quantisation (0.29 DN rms) and Apple's own temporal noise")
        print("      reduction dominate, so there is very little left to stack.")
        print("      The curve only tells you the truth when the room is dark.")
        print()
    print("sigma DN is measured per pixel on high-passed frames, then medianed.")
    print("gain dB should track 10*log10(N). A growing negative delta means the")
    print("frame-to-frame differences are not independent: the ISP re-grades the")
    print("scene and its built-in temporal denoise correlates consecutive frames.")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pnv", description="PseudoNightVision - computational low-light camera")
    p.add_argument("--version", action="version", version=f"PNV {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    camera_help = "capture preset: 640x480, 1280x720, 1920x1080"

    s = sub.add_parser("probe", help="report camera capabilities and live noise floor")
    s.add_argument("--seconds", type=float, default=3.0)
    s.add_argument("--camera", default="1920x1080", help=camera_help)
    s.set_defaults(func=cmd_probe)

    s = sub.add_parser("calib", help="build a dark frame and hot-pixel map (lens covered)")
    s.add_argument("--seconds", type=float, default=4.0)
    s.add_argument("--out", default="calib/master_dark.npz")
    s.add_argument("--camera", default="1920x1080")
    s.add_argument("--yes", action="store_true", help="do not wait for Enter")
    s.set_defaults(func=cmd_calib)

    s = sub.add_parser("run", help="live viewer")
    s.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(PRESETS))
    s.add_argument("--palette", default=None, choices=PALETTES,
                   help="override the preset palette")
    s.add_argument("--calib", default="calib/master_dark.npz")
    s.add_argument("--camera", default="1920x1080")
    s.add_argument("--save", default="captures")
    s.add_argument("--seconds", type=float, default=None,
                   help="auto-quit after N seconds (useful for smoke tests)")
    s.add_argument("--headless", action="store_true", help="no window, just run the pipeline")
    s.add_argument("--scale", type=float, default=0.5,
                   help="process at a fraction of sensor size (0.5 ~= 30 fps, 1.0 = full detail at ~8 fps)")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("still", help="stack a still image")
    s.add_argument("-n", "--frames", type=int, default=32)
    s.add_argument("-o", "--out", default="captures/still.png")
    s.add_argument("--preset", default="deep", choices=sorted(PRESETS))
    s.add_argument("--palette", default=None, choices=PALETTES)
    s.add_argument("--calib", default="calib/master_dark.npz")
    s.add_argument("--camera", default="1920x1080")
    s.set_defaults(func=cmd_still)

    s = sub.add_parser("bench", help="measure sigma against stack depth")
    s.add_argument("-n", "--frames", type=int, default=160)
    s.add_argument("--crop", type=int, default=640, help="centre crop used for measurement")
    s.add_argument("--camera", default="1920x1080")
    s.set_defaults(func=cmd_bench)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
