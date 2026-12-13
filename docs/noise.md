# Noise

Noise is the whole problem, so this is the most important document in the repo.
It covers what the noise actually is, which stage removes which part, how the
numbers are measured, what was measured on this machine, and what cannot be
fixed.

- [1. Taxonomy](#1-taxonomy)
- [2. Where each noise source is handled](#2-where-each-noise-source-is-handled)
- [3. How the numbers are measured](#3-how-the-numbers-are-measured)
- [4. Measured results](#4-measured-results)
- [5. The honest limit](#5-the-honest-limit)
- [6. Tuning guide](#6-tuning-guide)
- [7. What cannot be fixed](#7-what-cannot-be-fixed)

---

## 1. Taxonomy

| Noise | Origin | Behaviour | Removable? |
|---|---|---|---|
| **Shot noise** | Poisson arrival of photons | `sigma ∝ sqrt(signal)`; dominates in dim light | Averaging + stabilised denoise |
| **Read noise** | Amplifier and ADC | roughly constant per frame | Averaging |
| **Dark current** | Thermal electrons | grows with exposure time and temperature | Partly - subtract a master dark |
| **Fixed pattern** | Pixel-to-pixel gain and offset | identical every frame | Yes - calibration |
| **Hot pixels** | Defective photosites | always bright, worsen with gain | Yes - calibration mask |
| **Quantisation** | 8-bit output | `1/sqrt(12) ≈ 0.29 DN` rms | No - already in the data |
| **ISP temporal NR** | Apple's own denoiser | correlates consecutive frames | No - and it caps our gain |
| **AE / AWB drift** | Auto-exposure and white balance | slow global re-grading | Partly - gain normalisation |
| **Chroma noise** | weak R/B signal in the dark | large, uncorrelated with luma | Avoided by working in luma |
| **Motion blur** | moving subject during integration | structure loss, not noise | Mitigated by motion adaptation |

The distinction that matters: **random** sources average down as `sqrt(N)`,
**fixed** sources do not, and **drift** is not noise at all but a scene change
that will happily masquerade as noise in any naive measurement.

## 2. Where each noise source is handled

| Stage | Targets |
|---|---|
| `proc/calibrate.py` | hot pixels, dark pedestal, fixed pattern |
| `proc/temporal.py` | shot noise, read noise (the main gain) |
| `proc/denoise.py` | residual shot noise, remaining grain |
| `proc/tonemap.py` | amplification of the noise floor (black clamp, SNR weight) |
| `proc/color.py` | chroma noise (by never measuring it) |

Order matters: fixed-pattern noise is removed *before* averaging, because a
constant offset survives any number of frames; random noise is averaged
*before* denoising, because averaging is cheap and denoising is expensive.

## 3. How the numbers are measured

Three different estimators, because no single one works across the range:

1. **Laplacian sigma** (`util.stats.estimate_sigma`) - Immerkaer-style,
   `MAD(Laplacian) / 4.47`. Cheap, works on a single frame, measures
   high-frequency noise. Used live in the HUD.
2. **Split-half difference** (`util.stats.difference_sigma`) - noise between two
   independent averages of the same scene. Needs no flat patch.
3. **Temporal sigma** (`util.stats.temporal_sigma`) - the standard deviation
   down each pixel's own time series, medianed over the frame. Used by
   `pnv bench`. Immune to scene structure by construction, because each pixel is
   only compared with itself.

Spatial estimators have a specific failure mode on night frames: most pixels sit
at exactly zero, so a *median*-based estimator collapses to zero, and the source
frames are quantised to 8 bits. The temporal estimator avoids both. Even so, it
must be fed **high-passed** frames, or slow auto-exposure drift is counted as
noise. `pnv bench` does that, and `test_temporal_sigma_ignores_slow_drift`
proves a 90% gain ramp across the run is invisible to the estimator while the
real noise is recovered to within 30%.

The bench splits the run into non-overlapping blocks of `N` frames, treats each
block mean as one observation of the static scene, and takes the median
per-pixel spread. No flat patch required, no bright scene required, and any
drift shows up honestly as extra spread.

## 4. Measured results

### Single-frame floor (`pnv probe`)

Normally lit room:

| quantity | value |
|---|---|
| frame rate | 25.3 fps |
| luma median | 129 DN |
| luma 1st / 99th percentile | 20 / 226 DN |
| sigma | 0.66 DN |
| SNR at median | 45.8 dB |

Same laptop after the room went dark mid-build:

| quantity | value |
|---|---|
| frame rate | **15.7 fps** (camera lengthened its own exposure) |
| luma median | **6 DN** |
| luma 1st / 99th percentile | 0 / 77 DN |
| sigma | 0.33 DN |
| SNR at median | 25.1 dB |

That 6 DN median is the entire input range the tone mapper has to work with -
about 2.5 bits of real signal, stretched to 8 bits for display.

### Stacking curve (`pnv bench -n 150`)

640x640 centre crop, high-passed frames, median per-pixel sigma:

| stack | sigma (DN) | measured gain | theory `10log10(N)` |
|---|---|---|---|
| 1 | 0.545 | 0.00 dB | 0.00 |
| 2 | 0.511 | 0.56 dB | 3.01 |
| 4 | 0.470 | 1.28 dB | 6.02 |
| 8 | 0.414 | 2.37 dB | 9.03 |
| 16 | 0.348 | 3.89 dB | 12.04 |

Noise falls monotonically - the stacking works - but the slope is far shallower
than `1/sqrt(N)` (effective exponent ≈ 0.16, not 0.5). This is the important
result, and section 5 explains it.

### Pipeline sigma, as reported by the HUD

In the same lit room: sigma in `0.25 DN` → sigma out `0.016 DN`, a 24 dB
reduction after stacking and denoise. Note that 0.25 DN is almost exactly the
8-bit quantisation floor (`0.29 DN`), so at this light level a large part of
that 24 dB is the average removing quantisation noise, not sensor noise. It is
still real, and it is why the displayed image is smooth rather than boiling.

## 5. The honest limit

The measured slope is shallower than theory for three reasons, all of them
properties of the camera rather than bugs in the code:

1. **Apple's ISP already denoises temporally.** Its noise reduction correlates
   consecutive frames. Averaging `N` correlated frames gains less than
   `sqrt(N)`; at some point you are averaging the same noise twice. This is the
   dominant cap.
2. **Auto-exposure re-grades the scene continuously.** Global gain
   normalisation removes the average brightness change but cannot reproduce the
   ISP's local tone curve, so successive frames differ by a slowly varying
   low-frequency residual. High-passing removes it from the *measurement*, but
   it still perturbs the running average.
3. **Quantisation.** Averaging 8-bit frames in float recovers sub-step
   information, but only up to the point where the quantisation errors
   themselves are independent - they mostly are, which is why the pipeline still
   gains several dB.

Practical consequence, stated plainly: **stacking pays off when the sensor's own
noise dominates the frame.** In a lit room the camera has already removed it and
there is little left to win. In a genuinely dark room, where the camera drops to
15 fps and the frame carries 6 DN of signal, stacking plus motion adaptation is
what makes the picture legible. The tool is designed for the second case.

## 6. Tuning guide

Symptom → knob, in the order to try them (live keys in brackets):

| Symptom | Fix |
|---|---|
| Grainy in the shadows | raise stack depth (`s`), raise denoise (`d`) |
| Black areas "boil" | raise black clamp (`k`), then denoise |
| Image looks plastic, edges mushy | lower denoise (`D`), lower clamp (`K`) |
| Moving objects smear or ghost | lower stack depth, raise preset to `live` (1) |
| Overall too dark / too bright | `g` cycles gamma upward; black clamp dominates the floor |
| Banding in smooth gradients | this is 8-bit output, not noise; lower CLAHE |
| Colours look wrong | they are synthetic - cycle palettes (`h`) |
| Flickering brightness | camera AE; switch to a deeper preset so the average smooths it |

## 7. What cannot be fixed

- **True darkness.** No post-processing creates photons. Roughly 1-3 lux is the
  practical floor on this hardware.
- **Locked exposure or white balance.** Not offered by the camera.
- **ISP temporal denoise.** Cannot be bypassed through AVFoundation.
- **Quantisation.** The frames arrive 8-bit; no amount of maths recovers what
  was rounded away, though averaging recovers the *average* to sub-step
  precision.
- **Chroma fidelity.** There is almost no chroma signal to recover, which is why
  colour is synthesised rather than measured.
