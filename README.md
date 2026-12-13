# PseudoNightVision (PNV)

Live low-light video from the MacBook Air built-in camera, using pixel changes
alone - no exposure tricks, no external light, no extra hardware.

[![Validate, Test, and Tag Release](https://github.com/yadhuphilip/pseudoNightVision/actions/workflows/validate-test-and-tag-release.yml/badge.svg)](https://github.com/yadhuphilip/pseudoNightVision/actions/workflows/validate-test-and-tag-release.yml)
![Python 3.10-3.12](https://img.shields.io/badge/python-3.10--3.12-blue)
![macOS](https://img.shields.io/badge/platform-macOS-lightgrey)
![License MIT](https://img.shields.io/badge/license-MIT-green)

A dim room gives the camera almost nothing: a few digital numbers per pixel,
buried in noise. PNV takes those frames exactly as the camera delivers them,
aligns and stacks them, denoises in a variance-stabilised chain, stretches the
surviving signal across the full display range, and maps it through a
phosphor-green palette. The result is continuous video, not a still image, and
the room becomes readable without touching a single camera setting.

- [About](#about)
- [Features](#features)
- [Requirements](#requirements)
- [Setup](#setup)
- [Run](#run)
- [How it works](#how-it-works)
- [Releases](#releases)
- [PR title suggestions](#pr-title-suggestions)
- [Contributing](#contributing)
- [Development and tests](#development-and-tests)
- [License](#license)
- [Documentation](#documentation)

## About

PNV is a computational low-light camera for macOS on Apple Silicon. It runs
against the built-in FaceTime camera, processes every frame in software, and
shows the result in a live OpenCV window.

It is built around one fact discovered during development: the camera exposes
**no manual exposure, ISO, white balance or focus control**, and reports
`maxExposureDuration = 0`. Every normal night-photography lever is unavailable.
The only way to collect more light is **time** - average many short frames into
one clean observation. PNV is that idea, end to end, with the noise work treated
as the product rather than a polish step.

What it writes to disk, and only when asked:

- `calib/master_dark.npz` - the master dark and hot-pixel map from `pnv calib`
- `captures/*.png` - saved frames and palette previews

What it deliberately does not do: change screen brightness, override exposure,
claim true thermal imaging, or invent colour that the sensor did not measure.

## Features

- **Live video**, not a slideshow - roughly 30-40 ms per frame at the default
  `--scale 0.5`.
- **Motion-adaptive stacking** - static areas average hard; moving objects
  update immediately instead of smearing.
- **Sub-pixel registration** - phase correlation keeps the stack sharp.
- **Variance-stabilised denoise** - Anscombe transform, guided filter, and
  optional wavelet shrinkage, with detail restored so edges stay crisp.
- **Tone mapping built for darkness** - black clamp, SNR weighting, percentile
  stretch, asinh + gamma in a cached LUT, then CLAHE.
- **Six palettes** - phosphor green by default, plus ironbow, inferno, whitehot,
  amber and gray. The thermal modes are a *look*, clearly labelled as such.
- **One-key presets** - live, steady, deep and ultra stacking policies.
- **Honest diagnostics** - a HUD with fps, latency, stack depth, sigma in/out and
  SNR, plus `probe` and `bench` commands that measure the real noise floor.
- **Safe shutdown** - the capture session is closed on exit so the privacy LED
  cannot latch on.

## Requirements

- macOS on Apple Silicon. Tested on a MacBook Air M4, macOS 15.7.7.
- Python 3.10-3.12. Python 3.13 is not supported because the pyobjc
  AVFoundation wheels lag behind.
- Camera permission for the terminal you run it from.

## Setup

```sh
brew install python@3.12
cd pseudoNightVision
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

The editable install provides the `pnv` command. Without it, prefix commands
with `PYTHONPATH=src` and use `.venv/bin/python -m pnv`.

## Run

First time only - cover the lens for the dark calibration:

```sh
pnv probe          # reports what the camera will and will not do
pnv calib          # cover the lens, press Enter, wait 4 s
pnv run            # live window
```

Day to day:

```sh
pnv run
```

Useful variants:

```sh
pnv run --preset deep --palette ironbow    # heavier stack, thermal look
pnv run --scale 1.0                        # full resolution, ~7 fps
pnv run --headless --seconds 5             # pipeline only, for smoke tests
pnv still -n 64 -o captures/room.png       # long stack of a static scene
pnv bench -n 200                           # measure sigma vs stack depth
```

### Commands

| Command | Purpose |
|---|---|
| `pnv probe` | camera capabilities, formats and live noise floor |
| `pnv calib` | master dark and hot-pixel map, with the lens covered |
| `pnv run` | the live viewer |
| `pnv still -n 32` | stack a still image to `captures/still.png` |
| `pnv bench -n 160` | measure noise against stack depth |

### Live viewer controls

| Key | Action |
|---|---|
| `1` `2` `3` `4` | preset: live / steady / deep / ultra |
| `h` / `H` | next / previous palette |
| `f` | toggle luma field vs pseudo-thermal field |
| `c` | compare split view (raw vs processed) |
| `space` | freeze the display to inspect a frame |
| `i` | toggle the HUD |
| `d` / `D` | denoise strength up / down |
| `s` / `S` | stack depth up / down |
| `k` / `K` | black clamp up / down |
| `g` | cycle gamma |
| `p` | save the current view to `captures/` |
| `?` | print the preset table |
| `q` / `esc` | quit |

Freezing pauses the *display*. The worker keeps running, but averaging repeated
copies of one frame adds no information, so "freeze and keep stacking" would be a
lie. Press `p` while frozen to save the held frame.

### Presets

A preset is a stacking policy, because exposure is not available as a lever.

| Preset | Stack | Effective exposure | Note |
|---|---|---|---|
| `live` | 1 | 0.07 s | no stacking, lowest latency |
| `steady` | 8 | 0.53 s | default; hold the laptop still |
| `deep` | 32 | 2.1 s | cleaner, static scenes |
| `ultra` | 120 | 8.0 s | tripod-still only |

Effective exposure assumes the camera's dark-room 15 fps. In a lit room at
30 fps the times halve.

### Palettes

| Palette | Look |
|---|---|
| `green` | P43 phosphor - the default |
| `ironbow` | classic thermal ramp |
| `inferno` | high-contrast heat map |
| `whitehot` | monochrome thermal |
| `amber` | night-vision amber |
| `gray` | plain monochrome |

```sh
.venv/bin/python tools/palette_preview.py captures/palettes.png
```

### Measured performance

1920x1080 input, M4 MacBook Air, per-frame pipeline time:

| scale | live | deep | use |
|---|---|---|---|
| 0.5 (default) | ~30 ms | ~39 ms | smooth live video |
| 0.67 | ~68 ms | ~87 ms | sharper, still live |
| 1.0 | ~124 ms | ~166 ms | stills, not video |

Single frame in a dim room: luma median **6 DN**, 99th percentile 77 DN, noise
sigma **0.33 DN**. That is about 2.5 bits of real signal stretched to 8 bits,
which is exactly why the tool exists.

### Honest limits

- **It cannot see in total darkness.** The practical floor is roughly 1-3 lux.
- **Exposure, ISO, white balance and focus cannot be locked** on this camera, so
  the pipeline fights the ISP instead of controlling it.
- **The thermal mode is a look, not a measurement.** A visible-light sensor
  cannot detect emitted heat.
- **Colour is synthesised.** Chroma in a dark frame is almost entirely noise.
- **Apple's ISP already denoises temporally**, which caps how much extra gain
  stacking can deliver. [`docs/noise.md`](docs/noise.md) quantifies this rather
  than hiding it.
- **The green privacy LED stays on while `pnv run` is open.** macOS forces this
  for any active capture session; there is no way around it.

### Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no frames received` | Camera permission missing for this terminal; System Settings → Privacy & Security → Camera |
| Window opens but is black | Room is beyond the floor, or the lens is covered |
| Very low frame rate | Camera dropped to 15 fps because it is dark; expected |
| `pip install` fails on pyobjc | You are on Python 3.13; use 3.12 |
| Green LED stuck on | An orphaned process holds the session; `pnv` registers an `atexit` cleanup, otherwise kill it |

## How it works

```
BGRA -> luma -> calibrate -> register -> stack -> denoise -> stretch -> palette
```

1. **Capture** - AVFoundation delivers 1080p BGRA; each buffer is copied into
   numpy inside the delegate callback so the pool is never starved.
2. **Calibrate** - subtract the master dark, repair hot pixels.
3. **Register and stack** - phase correlation on a 4x proxy, gain
   normalisation, then a motion-adaptive running average.
4. **Denoise** - Anscombe transform, guided filter (plus wavelet on the deep
   presets), detail restoration, inverse transform.
5. **Tone map** - k-sigma black clamp, SNR weighting, percentile stretch,
   asinh + gamma LUT, CLAHE.
6. **Colour** - luma through a monotonic palette LUT, at the very end, because
   chroma in the dark is noise.

Full detail lives in [`docs/architecture.md`](docs/architecture.md) and
[`docs/logic.md`](docs/logic.md). The reasoning and the maths are in
[`docs/approach.md`](docs/approach.md); the measurements and their limits are in
[`docs/noise.md`](docs/noise.md).

## Releases

Every push to `main` runs the tests in
`.github/workflows/validate-test-and-tag-release.yml`. When the merged PR title
(or direct-push commit subject) contains one of these keywords, a new `vX.Y.Z`
tag is created after the tests pass:

| Keyword | Version change | Example |
|---------|----------------|---------|
| `major` | first number   | `v1.2.3` → `v2.0.0` |
| `minor` | second number  | `v1.2.3` → `v1.3.0` |
| `patch` | third number   | `v1.2.3` → `v1.2.4` |

Precedence is `major` > `minor` > `patch`. With no keyword the tests still run but
no tag is created. Tags are the source of truth. The workflow pushes only the
tag, never commits to `main`.

## PR title suggestions

Put the release keyword in the **PR title** when opening a PR into `main`.

| Change type | Suggested PR title | Result from `v1.0.1` |
|-------------|--------------------|----------------------|
| Breaking change | `feat: major replace <API>` | `v2.0.0` |
| New feature | `feat: minor add <feature>` | `v1.1.0` |
| Fix / docs / chore | `fix: patch <fix>` | `v1.0.2` |
| No release needed | `docs: update setup steps` | tests only, no tag |

- Keywords are matched as whole words and are case-insensitive.
- Keep the keyword in the title, not only in the description.
- Check the current version with `git tag --sort=-v:refname | head -1`.

## Contributing

1. Branch from `main` and make one focused change.

   ```sh
   git checkout main
   git pull --ff-only
   git checkout -b feat/my-change
   ```

2. Run the tests, commit, and push.

   ```sh
   .venv/bin/python -m pytest
   git add -A
   git commit -m "feat: minor describe your change"
   git push -u origin feat/my-change
   ```

3. Open a PR into `main` with `major`, `minor`, or `patch` in the title.

Please keep changes consistent with the existing structure: processing in
`src/pnv/proc/`, policy in `config.py`, and every new numerical behaviour
covered by a unit test with synthetic ground truth.

## Development and tests

```sh
.venv/bin/python -m compileall -q src
.venv/bin/python -m pytest          # 56 tests, ~1 s
```

The suite uses synthetic scenes with known ground truth: variance reduction
against `1/sqrt(N)`, edge preservation, palette monotonicity, Anscombe
round-trip, calibration persistence, and end-to-end pipeline behaviour on a
squeezed dark frame.

Project layout:

```
pseudoNightVision/
├── src/pnv/
│   ├── capture/        AVFoundation camera, buffer copy, safe shutdown
│   ├── proc/           color, calibrate, temporal, denoise, tonemap, scalar
│   ├── app/            pipeline engine, viewer worker, UI, HUD
│   ├── util/           stats, timing, logging
│   ├── config.py       presets, palettes, runtime settings
│   └── cli.py          probe | calib | run | still | bench
├── tests/              56 unit tests over the maths
├── tools/              camera probe, palette preview
├── docs/               build, architecture, logic, approach, noise
├── calib/              master dark (generated, gitignored)
└── captures/           saved frames (generated, gitignored)
```

## License

MIT - see [LICENSE](LICENSE).

## Documentation

- [`docs/build.md`](docs/build.md) - build plan phase by phase, including the dead ends
- [`docs/architecture.md`](docs/architecture.md) - components, threads, storage, failure modes
- [`docs/logic.md`](docs/logic.md) - stage behaviour, defaults, edge cases
- [`docs/approach.md`](docs/approach.md) - the signal model and why the pipeline looks like this
- [`docs/noise.md`](docs/noise.md) - noise taxonomy, measurements, limits, tuning
