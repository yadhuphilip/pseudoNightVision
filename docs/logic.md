# Logic

The behaviour of every stage and command: what goes in, what comes out, the
defaults, and the edge cases that are handled on purpose.

- [1. Inputs and conventions](#1-inputs-and-conventions)
- [2. Capture](#2-capture)
- [3. Calibration](#3-calibration)
- [4. Luma conversion](#4-luma-conversion)
- [5. Alignment](#5-alignment)
- [6. Exposure normalisation](#6-exposure-normalisation)
- [7. Motion-adaptive average](#7-motion-adaptive-average)
- [8. Denoise](#8-denoise)
- [9. Tone mapping](#9-tone-mapping)
- [10. Palettes](#10-palettes)
- [11. Presets and defaults](#11-presets-and-defaults)
- [12. Commands and their edge cases](#12-commands-and-their-edge-cases)
- [13. Viewer behaviour](#13-viewer-behaviour)
- [14. Measurement](#14-measurement)

---

## 1. Inputs and conventions

- Sensor frames arrive as **BGRA, `uint8`, 1920x1080, top-left origin**.
- All internal maths is **float32 in the 0..1 range**. Conversion to `uint8`
  happens once, at the end of tone mapping.
- "DN" (digital number) means a value on the **0..255** display scale, i.e.
  internal value × 255.
- Luma weights are Rec. 601: `0.299 R + 0.587 G + 0.114 B`.
- No stage writes back to the camera. The capture session is read-only.

## 2. Capture

`AVFCamera.start()`:

1. Create an `AVCaptureSession` and attach the default video device.
2. Install an `AVCaptureVideoDataOutput` with pixel format `BGRA`.
3. Create a serial dispatch queue via `ctypes` (`libSystem.dispatch_queue_create`)
   and wrap it with `objc.objc_object` so pyobjc accepts it.
4. Start the session, then wait until frames actually arrive.

`read(timeout)` returns a `Frame(image, captured_at)` or `None` on timeout. Each
delegate callback copies the pixel buffer immediately; no CoreVideo pointer is
retained downstream.

**Edge cases**

- No frame within the timeout: return `None`, never raise. A dead camera shows
  as a stalled loop, not a crash.
- Dropped buffers increment `stats.dropped`, available to `probe` and the HUD.
- `close_all()` runs from `atexit` and stops any live session.

## 3. Calibration

`build_dark(frames)`:

1. Median-stack the captured luma frames into a master dark `D`.
2. `sigma = MAD(D - median(D)) / 0.6745`, a robust scale estimate.
3. Hot pixel requires **both** `D > median + 6*sigma` **and**
   `D > 0.25` (25% of full scale). The brightness condition is essential: with
   the statistical test alone, a normal lit scene flags ~12% of pixels.
4. Save `{dark, sigma, hot, notes}` to `npz`.

`apply_dark(frame, cal)` subtracts the master dark and clamps at 0.
`repair_hot(frame, mask)` replaces hot pixels with the median of their 3x3
neighbourhood *before* subtraction.

**Edge cases**

- Fewer than 8 captured frames: `calib` aborts rather than build a noisy master.
- `dark_median > 0.1`: warns that the lens probably was not covered. The file is
  still written so the operator can inspect it.
- Calibration on a frame of a different shape: `Calibration.applies_to()` returns
  false and the stage is skipped.
- No calibration at all: pass-through; the k-sigma clamp in tone mapping handles
  the pedestal approximately.

## 4. Luma conversion

`bgra_to_gray(bgra)`:

1. If the array has an alpha channel, ignore it.
2. Weighted sum with Rec. 601 coefficients, computed in float32.
3. Return one plane in 0..1.

**Edge case:** the function accepts 3-channel input too, so tools and tests do
not need to synthesise an alpha channel.

## 5. Alignment

`Aligner.estimate(reference, current)`:

1. Downscale both to 1/4 with area interpolation.
2. `shift = cv2.phaseCorrelate(ref_small, cur_small)`.
3. Negate it (OpenCV returns reference → current).
4. If the response is `< 0.05` **or** either component exceeds **12 px** at full
   scale, return `(0, 0)`.

`Aligner.warp(frame, dx, dy)` applies a bilinear translation with reflected
borders.

**Why the guards exist:** on a textureless dark frame phase correlation returns
a confident-looking random shift. Averaging misaligned garbage is worse than not
aligning at all. The response threshold is what makes "dark and featureless"
behave like "stationary".

**Edge case:** alignment is disabled when `settings.align` is false; the shift
is then reported as `(0, 0)`.

## 6. Exposure normalisation

The camera's auto-exposure changes gain continuously, so each frame is rescaled
before it enters the average:

```
level      = percentile(frame, 60)
gain       = clip(reference / level, 0.5, 2.0)
frame_out  = clip(frame * gain, 0, 1)
reference  = 0.995 * reference + 0.005 * level
```

- The **60th percentile** is used because it sits in the body of the histogram
  and ignores both black clipping and specular highlights.
- The **0.5–2.0 clamp** means a genuine scene change of more than one stop is
  not cancelled out.
- The **0.005 leak** is deliberately slow (~1–2 s at 30 fps, slower in the dark)
  so a flickering lamp cannot pump the whole image.

**Edge case:** a nearly black frame (percentile ≤ 0) leaves the gain at 1.0
instead of dividing by zero.

## 7. Motion-adaptive average

Per pixel, against the running state:

```
diff  = |frame - state|
span  = 2 + 10 * (1 - motion)
w     = clip((diff / sigma - 1) / span, 0, 1)
alpha = 1/window + (1 - 1/window) * w
state += alpha * (frame - state)
```

- `diff < sigma` → `w = 0` → `alpha = 1/window`, i.e. maximal averaging.
- `diff >> sigma` → `w = 1` → `alpha = 1`, i.e. follow the new frame now.
- `motion` is the evidence threshold: `live` 0.95 (trusts movement easily),
  `ultra` 0.25 (only a large change counts).

`configure(window, motion, align)` only zeroes the **count** when a parameter
genuinely changes; calling it every frame with unchanged values is a no-op. That
guard is load-bearing: the original version reset the running average on every
call, which pinned `stacked=` at 1 forever.

`Pipeline.reset()` is what clears the running state, and the viewer calls it on
a preset key (`1`–`4`). A `configure()` change alone changes the filter
constants but deliberately keeps the accumulated image.

**Edge cases:**

- `window = 1`: every frame replaces the state; `count` still increments but no
  averaging happens. This is the `live` preset.
- First frame after reset: state is copied from the frame, `count = 1`.
- Sigma is re-estimated per frame; if it collapses to 0 the code floors it so
  the division cannot produce NaNs.

## 8. Denoise

`denoise(image, strength, sigma, fast)`:

1. Clamp sigma to a small floor; estimate it in the **Anscombe domain** if not
   supplied.
2. Anscombe: `A(x) = 2 * sqrt(x * 255 + 3/8)`.
3. `fast=True` (live, steady): two guided-filter passes.
   `fast=False` (deep, ultra): wavelet soft-threshold, then one guided pass.
4. Restore a fraction of the removed detail band: `0.60 + 0.10 * strength`
   (clamped to 0–1.2), blended against a coarser guided base.
5. Inverse Anscombe: `((v/2)^2 - 3/8) / 255`, clipped to 0..1.

The wavelet path is fixed at level 2 with `db4` and symmetric padding. Threshold
is the universal rule `sigma * sqrt(2 ln n)` per subband, with coefficients
shrunk toward zero (soft threshold).

`fast` is chosen by the engine: `live` and `steady` take the guided-only path;
`deep` and `ultra` take wavelet + guided. When `fast` is left unset, the
function defaults to `strength < 2.3`.

**Edge cases**

- `strength <= 0.05`: returns the input untouched, no transform at all.
- Uniform image: guided filter's variance term is 0; `eps` has a floor so the
  denominator cannot divide by zero.
- NaN or inf from upstream: `np.nan_to_num` before returning.
- Sigma collapses to 0 in the transformed domain: falls back to the supplied
  luma-domain sigma, then to `1e-6`.

## 9. Tone mapping

`render(plane, sigma, k_sigma, gamma, clahe_clip, use_snr_weight=True)`:

1. **Black clamp**: `x = max(x - k_sigma * sigma / 255, 0)`.
2. **SNR weight** (optional): scale by local mean over local noise, so
   noise-only areas are pulled down before stretching.
3. **Percentile stretch**: map the 1st and 99.5th percentiles to 0 and 1,
   estimated on a strided proxy of roughly 300 000 pixels when the frame is
   larger.
4. **asinh + gamma**, baked into one 4096-entry LUT:
   `lut[i] = (asinh(a * t) / asinh(a)) ** gamma`, `t = i / 4095`.
5. **CLAHE** with the preset clip limit, tile grid 8x8, only if clip > 0.

**Edge cases**

- Flat or clipped frame: if `p99 - p01 < 1e-5`, the stretch returns all zeros
  rather than dividing by a near-zero range.
- All-zero frame: returns all zeros; the black clamp has already removed
  everything.
- `use_snr_weight=False` is used for the raw compare view and diagnostics.
- NaN / inf input is sanitised before any arithmetic.

## 10. Palettes

A palette is a 256-entry monotonic BGR ramp built from control points in RGB,
then reversed. `apply_palette(u8, name)` expands the ramp to three channels and
applies `cv2.LUT` to a 3-channel source, returning BGR.

| Name | Source |
|---|---|
| `green` | P43 phosphor control points |
| `ironbow` | black → purple → red → orange → white |
| `amber` | night-vision amber ramp |
| `gray` | identity |
| `inferno`, `whitehot` | OpenCV's built-in tables |

Monotonicity is required and tested: two brightness levels must never map to
the same colour, or the image bands falsely.

**Edge case:** unknown palette name raises `KeyError` at LUT build time, and the
CLI validates the choice before the camera opens.

## 11. Presets and defaults

| Preset | stack | motion | denoise | k_sigma | gamma | CLAHE | denoise path |
|---|---|---|---|---|---|---|---|
| `live` | 1 | 0.95 | 1.0 | 1.2 | 0.80 | 1.2 | fast |
| `steady` *(default)* | 8 | 0.75 | 1.9 | 1.8 | 0.82 | 1.5 | fast |
| `deep` | 32 | 0.50 | 2.7 | 2.2 | 0.85 | 1.8 | full |
| `ultra` | 120 | 0.25 | 3.2 | 2.6 | 0.88 | 2.0 | full |

Other defaults: palette `green`, field `luma`, scale `0.5` for `pnv run`,
calibration `calib/master_dark.npz`, save directory `captures`, HUD on,
alignment on.

Convergence time is not a setting: `Preset.convergence_s` reports `stack / 30`
seconds for display, and the real value stretches when the camera drops to
15 fps in the dark.

## 12. Commands and their edge cases

| Command | Does | Edge cases |
|---|---|---|
| `pnv probe` | prints capabilities, formats, live noise floor | no frames → explicit permission message, exit 1 |
| `pnv calib` | 4 s capture, master dark, hot mask | < 8 frames → abort; bright master → warning |
| `pnv run` | live viewer | `--headless` runs the pipeline with no window; `--seconds` auto-quits |
| `pnv still` | align, average N frames, save PNG | no frames → exit 1; needs a static scene |
| `pnv bench` | sigma versus stack depth | < 12 frames → abort; warns when single-frame sigma is under 1.5 DN |

`pnv still` writes two files: the processed image and a `_raw` gray render for
comparison.

Flags that matter: `--scale` (0.5 default; 1.0 is ~7 fps), `--preset`,
`--palette`, `--camera` (requested format, usually ignored by macOS).

## 13. Viewer behaviour

| Key | Effect |
|---|---|
| `1`–`4` | load preset `live` / `steady` / `deep` / `ultra` |
| `h` / `H` | cycle palette forward / backward |
| `f` | switch luma field ↔ pseudo-thermal field |
| `c` | toggle split compare (raw vs processed) |
| `space` | freeze/unfreeze the **display** |
| `i` | toggle HUD |
| `d` / `D` | denoise +0.2 / −0.2 (clamped 0–4) |
| `s` / `S` | stack depth ×2 / ÷2 (clamped 1–240) |
| `k` / `K` | black clamp +0.2 / −0.2 (clamped 0–6) |
| `g` | gamma +0.05, wrapping to 1.0 above 0.95 |
| `p` | save the current display to `captures/` |
| `?` | print the preset table |
| `q` / `esc` | quit |

Freezing freezes the *display*: the worker keeps processing, but the shown image
stops changing. Averaging repeated copies of one frame adds no information, so
"freeze and keep stacking" would be a lie.

Saving while frozen writes the held frame, not a newer one.

**Edge case:** on quit or `--seconds` expiry, the worker is stopped with a 2 s
join, then the capture session is closed; the window is destroyed before the
process exits.

## 14. Measurement

| Estimator | Formula | Use |
|---|---|---|
| `estimate_sigma` | `MAD(Laplacian) / 4.47`, strided | live HUD, per-stage diagnostics |
| `temporal_sigma` | std down each pixel's time series, medianed | `bench`, drift-immune |
| `difference_sigma` | std of difference between two independent averages | split-half check |
| `snr_db` | `20 * log10(mean / sigma)` | HUD and `probe` |

**Known trap:** on a dark, black-clipped frame a *median*-based spatial
estimator collapses to zero, because more than half the pixels sit at exactly
zero. That is why `probe` and `bench` use temporal estimates on high-passed
frames, and why the HUD sigma is labelled as quantisation-limited (~0.29 DN
floor) rather than absolute.

**Bench procedure:** align and gain-normalise all frames, high-pass each one,
split the run into non-overlapping blocks of N, treat each block mean as one
observation of the static scene, and take the median per-pixel spread of those
means. Requires at least 6 frames per block, so `n ≤ frames // 6`.
