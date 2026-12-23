# EYE2LASER Architecture (`v1.0.0`)

EYE2LASER is an **agent-first 3D eye-gaze tracking and laser-HUD rendering engine** engineered for deterministic CPU execution, `O(1)` streaming memory usage, and closed-loop AI visual verification.

## 1. Module Layout

```text
scripts/
├── eye2laser_common.py      # Shared schemas, One-Euro/EMA/Slew filters, ray-ellipse math, Eye2LaserScratchPool
├── eye2laser_probe.py       # Stage 1: cast_mode (solo/duo/multi), static-poster filter, scene-cut & profile analyzer
├── eye2laser_gaze.py        # Stage 2A: 5-pt Kåsa iris circle + Purkinje/glasses-masked sub-pixel pupil + MobileGaze ONNX
├── eye2laser_track.py       # Stage 2B: ping-pong LK optical flow + scene-cut reset + template/skin tracker + ray solver
├── eye2laser_render.py      # Stage 2C: ROI-bounded glow lasers, reticles, 6-widget modular tactical HUD & plugin registry
├── eye2laser_calibrate.py   # Stage 3: solo ±4° zeroing, left/right symmetric skimming & cone diagnostic
├── eye2laser_review.py      # Stage 4: 12-frame sheet, 6-frame strip, scene-cut/profile-aware qa_report.json
├── eye2laser_delivery.py    # Stage 5: explicit visual approval recorder & --require-approved gate
├── eye2laser_run.py         # Streaming FFmpeg pipe orchestrator, HUD CLI flags, memory profiler & standalone bundler
└── eye2laser_benchmark.py   # Multi-clip 5-stage benchmark orchestrator & overview board generator
```

## 2. Core Engineering Subsystems

### Sub-Pixel Pupil & MobileGaze Fusion (`eye2laser_gaze.py`)
- Fits a 5-point algebraic Kåsa iris circle to MediaPipe iris landmarks (`468..472`, `473..477`).
- Masks the brightest 12% corneal Purkinje specular glints (and eyeglass reflections) inside the iris disc before refining the dark-pupil centroid.
- Fuses roll-leveled anatomical eyeball micro-deflection with pretrained `mobileone_s0_gaze.onnx` inference.
- Vertical 6-point EAR (`< blink_ear_threshold`) freezes pre-blink angles across eyelid closure to eliminate downward pitch dips.

### Multi-Cast, Profile & Scene-Cut Tracking (`eye2laser_probe.py`, `eye2laser_track.py`)
- Classifies footage into `solo`, `duo`, or `multi` (`max_num_faces=4`) while filtering static/bottom-edge poster faces (`cy > 0.64 * h` or `cy + 0.5 * bh > 0.77 * h`, plus next-frame corner `absdiff < 0.9`).
- Detects hard camera cuts (`scene_cuts_detected`, `is_scene_cut`) to reset optical flow and smoothing states cleanly across shot transitions without jitter penalties.
- Tracks side-profile co-subjects across FaceMesh dropout intervals using forward-backward pyramidal Lucas-Kanade optical flow, normalized template matching, and YCrCb skin-contour priors.
- Solves screen-space laser endpoints (`end_pt`) analytically per frame after smoothing angles, pupils, and target boxes (zero post-ray dragging).

### O(1) Memory-Pooled ROI Rendering (`eye2laser_common.py`, `eye2laser_render.py`)
- `Eye2LaserScratchPool` pre-allocates reusable ONNX NCHW tensors, grayscale ping-pong buffers, and ROI-bounded `float32` glow pools.
- Eliminates per-frame full-canvas `canvas.copy()` and full-frame RGBA allocations.
- Benchmark baseline: `41.15 MB` peak Python heap (`tracemalloc`) on 360 HD frames (`1280×720`).

### Modular 6-Widget SF Tactical HUD (`eye2laser_render.py`)
- Renders 6 built-in widgets across 3 docks (`top_left`: `telemetry`; `bottom_left`: `radar`, `eye_pip`; `bottom_right`: `ocular_gyro`, `kinematic_wave`, `dwell_spectrum`).
- Supports 4 presets (`tactical`, `classic`, `minimal`, `clean`), CLI/JSON toggles (`--hud-preset`, `--hud-widgets`, `--hud-enable`, `--hud-disable`), and Python plugin APIs (`register_widget`, override, `unregister_widget`).
- See [docs/hud-customization.md](hud-customization.md) and [references/hud-widgets.md](../references/hud-widgets.md).

## 3. Standalone Export & Delivery Gate

- `eye2laser_run.py --export-standalone eye2laser_standalone.py` bundles `common + gaze + track + render + run` into a single portable Python script.
- `eye2laser_delivery.py <job_dir> --require-approved` blocks unreviewed exports until an explicit visual `approval.json` decision is recorded.
- Related docs: [docs/validation.md](validation.md) · [docs/licensing.md](licensing.md) · [docs/plan/agent-first/decisions.md](plan/agent-first/decisions.md).
