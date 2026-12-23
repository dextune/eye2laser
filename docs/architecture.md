# EYE2LASER Architecture

EYE2LASER is an **agent-first 3D eye-gaze tracking and laser-HUD rendering engine** engineered for deterministic CPU execution, bounded render memory, and closed-loop AI visual verification.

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
└── eye2laser_benchmark.py   # Batch rendering, technical QA and overview board generation
```

## 2. Core Engineering Subsystems

### Sub-Pixel Pupil & MobileGaze Fusion (`eye2laser_gaze.py`)
- Start with full-frame FaceMesh. On a complete miss in landscape video, retry the center square. The four-face probe and multi-person runner can also check two smaller windows when the center is empty. The retries use one lazily created static mesh. Landmarks return to frame coordinates before pupil refinement, leaving the video tracker's history intact. A single face found only by the retry is rejected when one eye spans less than half the width of the other. The test uses the eye corners and applies only to these new detections.
- Fits a 5-point algebraic Kåsa iris circle to MediaPipe iris landmarks (`468..472`, `473..477`).
- Masks the brightest 12% corneal Purkinje specular glints (and eyeglass reflections) inside the iris disc before refining the dark-pupil centroid.
- Fuses roll-leveled anatomical eyeball micro-deflection with pretrained `mobileone_s0_gaze.onnx` inference.
- A blink holds the last angles in the shot. When the first detection is a blink, its measured angles initialize the hold.

### Multi-Cast, Profile & Scene-Cut Tracking (`eye2laser_probe.py`, `eye2laser_track.py`)
- Classifies footage into `solo`, `duo`, or `multi` (`max_num_faces=4`) while filtering static/bottom-edge poster faces (`cy > 0.64 * h` or `cy + 0.5 * bh > 0.77 * h`, plus next-frame corner `absdiff < 0.9`).
- In automatic solo selection the tracker prefers a face within the probe's framing limits when several faces compete. With three or more faces, stillness alone does not exclude listeners in the upper 58% of the picture. The lower-edge poster filter still applies.
- The probe computes initial target coordinates from the opening shot. It uses samples from the entire clip to estimate the cast.
- The probe stores the selected side and cast mode in its calibration. The runner applies explicit CLI overrides first, then the JSON values. For a missing or automatic cast mode it infers `duo` from a target prior and `solo` otherwise.
- A missing shooter can reuse the previous detection for five frames. Further misses become invalid `TRACKING LOST` frames. They count against coverage. Target tracking has its own fallback path.
- Detects hard camera cuts (`scene_cuts_detected`, `is_scene_cut`) to reset optical flow and smoothing states cleanly across shot transitions without jitter penalties.
- Tracks side-profile co-subjects across FaceMesh dropout intervals using forward-backward pyramidal Lucas-Kanade optical flow, normalized template matching, and YCrCb skin-contour priors.
- Solves screen-space laser endpoints (`end_pt`) analytically per frame after smoothing angles, pupils, and target boxes (zero post-ray dragging).

### Streaming renderer and telemetry

- The estimator owns batched ONNX inputs, the tracker alternates grayscale buffers, and `Eye2LaserScratchPool` serves reusable glow and compositing regions. The renderer copies the input once to preserve it for the eye crop.
- The runner streams raw BGR frames to FFmpeg. With audio, `apad` and `-shortest` keep the video length authoritative. FFmpeg sends errors directly to stderr.
- A requested telemetry file accumulates JSON rows on disk and receives its metadata at the end. A successful encode publishes the complete file. Rendering uses bounded memory at fixed resolution. Offline calibration, review and benchmark summaries load the whole file.

### Modular 6-Widget SF Tactical HUD (`eye2laser_render.py`)
- Renders 6 built-in widgets across 3 docks (`top_left`: `telemetry`; `bottom_left`: `radar`, `eye_pip`; `bottom_right`: `ocular_gyro`, `kinematic_wave`, `dwell_spectrum`).
- Supports 4 presets (`tactical`, `classic`, `minimal`, `clean`), CLI/JSON toggles (`--hud-preset`, `--hud-widgets`, `--hud-enable`, `--hud-disable`), and Python plugin APIs (`register_widget`, override, `unregister_widget`).
- See [docs/hud-customization.md](hud-customization.md) and [references/hud-widgets.md](../references/hud-widgets.md).

## 3. Standalone Export & Delivery Gate

- `eye2laser_run.py --export-standalone eye2laser_standalone.py` bundles `common + gaze + track + render + run` into a single portable Python script.
- Review rejects empty, misindexed or incomplete frame records and compares them against the decoded video. It issues a fresh `review_id` for each successful audit.
- The benchmark checks technical QA only. Delivery requires both current sheets and a matching explicit approval when `--require-approved` is set. See the [automation reference](../references/automation.md).
- Related docs: [docs/validation.md](validation.md) · [docs/licensing.md](licensing.md) · [docs/plan/agent-first/decisions.md](plan/agent-first/decisions.md).
