# Approach

Why the pipeline is shaped the way it is. `docs/build.md` records the order of
work; this document records the reasoning and the maths.

- [1. The problem in numbers](#1-the-problem-in-numbers)
- [2. What we can and cannot control](#2-what-we-can-and-cannot-control)
- [3. The pipeline](#3-the-pipeline)
- [4. Luma-only processing](#4-luma-only-processing)
- [5. Registration](#5-registration)
- [6. Motion-adaptive averaging](#6-motion-adaptive-averaging)
- [7. Exposure drift](#7-exposure-drift)
- [8. Variance stabilisation](#8-variance-stabilisation)
- [9. Tone mapping order](#9-tone-mapping-order)
- [10. Colour at the end](#10-colour-at-the-end)
- [11. Latency versus quality](#11-latency-versus-quality)
- [12. Alternatives considered](#12-alternatives-considered)

---

## 1. The problem in numbers

A dark room delivers only a few digital numbers per pixel. `pnv probe` in a
dim room reports a luma median of **6 DN** out of 255, a 99th percentile of
77 DN, and an estimated noise sigma of **0.33 DN** - but that sigma is measured
after Apple's image signal processor (ISP) has already applied its own spatial
and temporal noise reduction.

Three limits stack on top of each other:

1. **Photon starvation.** The sensor receives very few photons per pixel per
   frame, so shot noise (`sigma ∝ sqrt(signal)`) is large relative to the
   signal itself.
2. **Quantisation.** One display step is 1/255 of full scale. Uniform rounding
   alone contributes `1/sqrt(12) ≈ 0.29 DN` rms. When the real signal is a few
   DN, quantisation is a first-order term, not an afterthought.
3. **ISP interference.** Auto-exposure, auto-white-balance, autofocus and the
   ISP's own temporal denoise keep changing the image between frames. That
   breaks the assumption "consecutive frames differ only by independent noise".

Point 3 is the one that surprised us, and `docs/noise.md` quantifies it.

## 2. What we can and cannot control

The built-in camera exposes **no** manual exposure, ISO, white balance or focus,
and reports `maxExposureDuration = 0`. So the usual night-photography playbook
(long exposure, low ISO, fixed WB) is unavailable.

That leaves exactly one physical lever: **time**. Averaging `N` independent
frames of the same static scene reduces noise by `sqrt(N)`, i.e. gains
`10*log10(N)` dB of SNR. Everything in PNV is built to exploit that, and to
protect it from the camera's own instability.

In the dark the camera itself drops from 30 fps to ~15 fps, doubling per-frame
integration time. We accept that gift and normalise its side effects.

Effective integration time is therefore:

| preset | frames | effective exposure at 15 fps | theoretical SNR gain |
|---|---|---|---|
| live | 1 | 0.07 s | 0 dB |
| steady | 8 | 0.53 s | 9.0 dB |
| deep | 32 | 2.1 s | 15.1 dB |
| ultra | 120 | 8.0 s | 20.8 dB |

Theoretical, because drift and motion eat part of it. Measured limits are in
`docs/noise.md`.

## 3. The pipeline

```
BGRA frame
  -> luma                    (single float32 plane, 0..1)
  -> hot-pixel repair        (fixed pattern, from calibration)
  -> dark subtraction        (fixed pedestal, from calibration)
  -> registration            (phase correlation on a 4x proxy)
  -> exposure normalisation  (per-frame gain to a slow reference)
  -> motion-adaptive average (the light budget is won here)
  -> Anscombe transform      (variance stabilisation)
  -> wavelet / guided filter (edge-preserving denoise)
  -> inverse Anscombe
  -> black clamp             (k-sigma pedestal removal)
  -> SNR-weighted stretch    (percentile + asinh + gamma, one LUT)
  -> CLAHE                   (local contrast)
  -> palette                 (luma to colour)
  -> display
```

The ordering is not stylistic. Denoising before stretching means the stretch
never amplifies noise that was about to be removed. Colour last means the
noise-fighting never has to work on three planes.

## 4. Luma-only processing

In visible darkness the red and blue channels are almost empty: the sensor's
Bayer filter passes far less light there than through green. Their chroma is
mostly noise. Processing three channels would triple the cost and make the
denoiser's job harder for no real detail.

So the pipeline collapses to a single luma plane, with the standard Rec. 601
weights (`0.114 B + 0.587 G + 0.299 R`), does all its work there, and
synthesises colour at the end. `test_green_channel_dominates_luma` pins the
weights so a refactor cannot silently change the tonal response.

## 5. Registration

Two consecutive frames of the same scene differ by noise *and* by a small
translation - hand tremor, the laptop settling, a person shifting their weight.
Averaging without alignment blurs the result; the blur is worse than the noise
it removes.

- Phase correlation on a 4x-downscaled proxy gives sub-pixel accuracy cheaply.
- `cv2.phaseCorrelate(a, b)` returns the shift that maps the *reference* to the
  *current*, so the applied correction is negated.
- A response threshold (`< 0.05`) and a shift limit (`12 px`) reject the
  degenerate case: on a textureless dark frame, phase correlation will happily
  return garbage, and averaging garbage misaligned is worse than not averaging.
- Warp with bilinear interpolation and reflected borders, so the frame edge does
  not drag black into the average.

Translation only. Rotation and scale are not modelled, because a laptop camera
bolted to a lid does not rotate relative to its scene in any way that matters,
and estimating them would cost more than it recovers.

## 6. Motion-adaptive averaging

A plain running mean of 32 frames turns anything that moves into a smear. The
filter therefore adapts per pixel, comparing each new frame against the current
state:

```
diff  = |frame - state|
span  = 2 + 10 * (1 - motion)
w     = clip((diff / sigma - 1) / span, 0, 1)     # 0 = noise, 1 = motion
alpha = 1/window + (1 - 1/window) * w
state = state + alpha * (frame - state)
```

Reading it:

- A difference **below one sigma** is indistinguishable from noise, so `w = 0`
  and the pixel averages hard (`alpha = 1/window`).
- A difference of many sigma is real motion, so `w = 1` and the pixel follows
  the new frame immediately.
- The `motion` knob sets how much evidence is needed before the filter believes
  a change. `ultra` (0.25) is stubborn and only suits a static scene;
  `live` (0.95) follows almost anything.

`test_motion_adaptation_tracks_changes` moves a bright block across the frame
and asserts the new position appears while the old one clears.

## 7. Exposure drift

The camera's auto-exposure keeps adjusting while we average, so a raw 32-frame
mean chases a moving gain and never converges. Every frame is rescaled so that
its 60th percentile matches a slow, exponentially updated reference, with the
correction clamped to `[0.5, 2.0]` so a genuine scene change is not cancelled
out.

This is a global gain correction only. It cannot undo the ISP's local tone
curve, which is why `docs/noise.md` reports the residual drift as a real limit
rather than pretending it away.

## 8. Variance stabilisation

Shot noise is Poisson: variance grows with brightness. A denoiser tuned for the
shadows will erase texture in the highlights, and vice versa. The Anscombe
transform

```
A(x) = 2 * sqrt(x * 255 + 3/8)
```

maps Poisson noise of any mean to approximately unit variance. Filter, then
invert:

```
A⁻¹(v) = ((v/2)² - 3/8) / 255
```

The `* 255` converts the 0..1 luma plane to the sensor's digital-number scale,
where the Poisson model actually holds. One consequence is easy to get wrong and
was a real bug: **sigma must be estimated in the transformed domain**, because
Anscombe rescales noise by roughly `1/sqrt(x)`. A luma-domain sigma is wrong by
about a factor of thirty, which makes the filter effectively a no-op.

After stabilisation, two edge-preserving filters do the work:

- **Wavelet soft-threshold** with the universal threshold
  `sigma * sqrt(2 ln n)` per subband, for the incoherent component.
- **Guided filter** (He et al.) for smooth regions that still look grainy. It is
  an integral-image algorithm, so cost is independent of radius - which is why
  it is used instead of bilateral filtering.

Finally a fraction of the removed detail band is added back
(`0.60 + 0.10 * strength`). Pure filtering looks like plastic; partial
restoration keeps edges crisp while leaving flat areas clean.

## 9. Tone mapping order

```
black clamp -> SNR weight -> percentile stretch -> asinh -> gamma -> CLAHE
```

- **Black clamp.** Subtract `k * sigma`. The "boiling" seen when darkness is
  amplified lives *below* the real signal, so cutting there costs a little
  shadow detail and buys stable blacks. This is the single most effective
  cosmetic step in the entire pipeline.
- **SNR weighting.** Compute local mean over local sigma; regions with little
  structure relative to their noise get pulled toward black instead of
  stretched. Without it, an empty room becomes a field of moving grain.
- **Percentile stretch** to the 1st and 99.5th percentile - robust to a single
  hot pixel or a lamp in frame, unlike min/max.
- **asinh** compresses highlights while lifting shadows, the same trick
  astrophotography uses. **Gamma** then matches the display. Together they are
  baked into one 4096-entry LUT, so per-pixel cost is a table lookup.
- **CLAHE** adds local contrast last, after the global curve has already used up
  the range. Doing it earlier would clip regions before the global stretch.

## 10. Colour at the end

Applying a palette is a per-pixel map from luma to BGR. Custom palettes
(green, ironbow, amber, gray) are monotonic control-point ramps, converted to a
256-entry LUT; `inferno` and `whitehot` use OpenCV's own tables.

Monotonicity is a hard requirement: if two brightness levels map to the same
colour, the image bands falsely and detail becomes ambiguous. A test asserts it
for every palette.

The **green** palette is modelled on P43 phosphor: near-black at zero, deep
green in the shadows, mint at the top. The **ironbow** palette is the thermal
look - black, purple, red, orange, white - applied to a field built from
luminance, edge energy and motion energy (`pnv.proc.scalar.heat_field`), so
moving objects and edges glow. It is a heat-*like* look, not a temperature
measurement, and the code says so.

## 11. Latency versus quality

The viewer keeps the window on the main thread and the pipeline on a worker
thread. The worker publishes only the newest result, so display never queues
behind processing: if the pipeline falls behind, the viewer drops intermediate
frames rather than accumulating lag.

Processing resolution is the main quality/latency dial. The camera always
delivers 1920x1080 regardless of the requested preset (verified), so
`--scale` resizes in software:

| scale | pipeline | typical use |
|---|---|---|
| 0.5 | ~30-40 ms/frame | default, smooth live video |
| 0.67 | ~70 ms/frame | sharper, still usable live |
| 1.0 | ~140 ms/frame | saving a still, not for watching |

Denoise is the dominant cost at every scale, which is why the live presets take
the guided-filter-only path and the deep presets pay for the wavelet pass.

## 12. Alternatives considered

| Option | Why rejected |
|---|---|
| Long exposure via `setExposureModeCustom` | Not supported; `maxExposureDuration = 0` |
| Native 720p capture for speed | Camera ignores the preset and delivers 1080p |
| Non-local means denoising | Excellent quality, ~400 ms/frame - offline only |
| Bilateral filter | Cost grows with radius; guided filter dominates it |
| Colour night video | Chroma noise dominates at these light levels |
| Median stacking of 100+ frames | Kills motion entirely; only valid for stills (`pnv still`) |
| Real thermal imaging | A visible-light sensor cannot measure emitted heat |
