# EYE2LASER Validation & Memory Benchmark Report

All metrics below were measured on the 12.01-second, 360-frame two-person red-carpet interview clip (`1280×720 @ 29.97 fps`, H.264/AAC) stored in [`examples/interview-demo/`](../examples/interview-demo/README.md).

## 1. End-to-End 5-Stage Pipeline Progression

| Stage | Tool | Key Observed Finding / Action |
| --- | --- | --- |
| **Stage 1: Probe** | `eye2laser_probe.py` | Sampled 24 keyframes: left subject 100% FaceMesh coverage (`iris_r = 5.75 px`, `median_EAR = 0.353 → blink_thresh = 0.145`); right interviewer 75% side-profile dropout → initialized target prior `[773.9, 268.1, 154.1, 195.1]` with LK optical flow + template + skin fallback. |
| **Stage 2: Pass 1** | `eye2laser_run.py` | 360/360 valid frames in `35.72 s` (`99.22 ms/f`), `42.14 MB` peak Python heap, `0` jitter events, `20` blink-hold frames. |
| **Stage 3: Diagnose** | `eye2laser_calibrate.py` + Agent Visual QA | Detected `19` near-face skimming `PASSING` frames (e.g. `f#075` grazing forehead) and 1-frame `CAMERA` hysteresis hold during fast saccades (`f#259`). Updated `face_offset_y_ratio` (`0.00 → -0.10`), `face_ellipse_scale_y` (`0.48 → 0.53`), and enabled fast-saccade `CAMERA` release. |
| **Stage 4: Pass 2** | `eye2laser_run.py` + `eye2laser_review.py` | 360/360 valid frames in `35.60 s` (`98.89 ms/f`), `41.15 MB` peak Python heap; `HIT_FACE` rose from `139 → 149` frames (`f#075` forehead lock & `f#259` instant saccade lock confirmed on `qa_focus_strip.jpg`); `0` jitter, `0` target jumps, `5/5` checks PASS. |
| **Stage 5: Gate** | `eye2laser_delivery.py` | Explicit visual approval recorded in `approval.json` across `probe_sheet.jpg`, `qa_12frames.png`, and `qa_focus_strip.png`; `--require-approved` PASS. |

## 2. Sub-Pixel Pupil & Memory Efficiency Metrics (Pass 2)

- **Sub-pixel dark-pupil shift** (5-pt Kåsa circle + 88th-percentile Purkinje glint mask vs raw landmark `468`/`473`): `mean = 0.501 px`, `p95 = 0.939 px`.
- **Blink-hold stabilization**: `20` low-EAR frames (`EAR < 0.145`) smoothly held pre-blink gaze angles (`max_dpitch = 6.58°/frame`).
- **Memory footprint**: `rss_peak_mb = 217.84 MB` (including TFLite + ONNX Runtime C++ arenas), `python_heap_peak_mb = 41.15 MB` across 360 HD frames.

## 3. Multi-Clip Generalization & Benchmark Suite (`eye2laser_benchmark.py`)

To validate EYE2LASER beyond a single red-carpet interview clip across `solo`, `duo`, glasses-glare, multi-cut, and 3-person panel footage, the pipeline supports:

- **Automatic cast-mode & static-poster filtering (`eye2laser_probe.py`)**: Classifies `"solo"`, `"duo"`, or `"multi"` (`max_num_faces=4`), ignores low-frame static poster faces (`cy > 0.64 * h`), detects hard camera cuts (`scene_cuts_detected`), and recommends `--shooter auto` when `scene_cuts_detected >= 1` or `cast_mode == "multi"`.
- **Mode-aware calibration (`eye2laser_calibrate.py`)**: Applies bounded `±4.0°` frontal zeroing (`yaw_offset_deg`, `pitch_offset_deg`) on `solo` clips and symmetric target-skimming analysis for both `left` (`dx > 0.15`) and `right` (`dx < -0.15`) emitters on `duo`/`multi` clips.
- **Cut-resets & profile/occlusion QA accounting (`eye2laser_review.py`)**: Exempts `is_scene_cut == True` frames from jitter/target-jump audits (`scene_cut_resets_count`) and tracks intentional `PROFILE / OCCLUDED` intervals (`occluded_frames`), passing `valid_ratio_ge_0.95` when `(valid_frames + occluded_frames) / total_frames >= 0.95` and `valid_frame_ratio >= 0.65`.
- **Glasses specular glint defense (`eye2laser_gaze.py`)**: Masks high-luminance Purkinje and eyeglass reflections inside the iris ROI before sub-pixel dark-pupil centroid refinement.
- **Batch orchestration (`eye2laser_benchmark.py`)**: Runs `probe → pass1 → calibrate → pass2 → review → delivery` across all manifest clips and emits `benchmark_summary.json`, `benchmark_summary.md`, and `benchmark_overview.jpg` (`[Probe | Pass-2 Rendered | Zoomed Pupil]`).

### Verified 6-Clip Benchmark Results (1,561 frames, CPU — Release `v1.0.0`, `tactical` 6-Widget HUD)

| Clip | Mode | Shooter | Frames | Valid% | Cuts | Jitter | TgtJump | HIT_FACE | CAMERA | Err(px) | RSS(MB) | ms/f | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `01_red_carpet_duo` | `duo` | `left` | 360 | 100.0% | 0 | 0 | 0 | 149 | 74 | 81.8 | 282.5 | 142.8 | PASS |
| `02_solo_monologue` | `solo` | `left` | 240 | 100.0% | 0 | 0 | 0 | 0 | 240 | 0.0 | 293.6 | 110.1 | PASS |
| `03_glasses_speaker` | `solo` | `left` | 240 | 95.0% | 0 | 0 | 0 | 0 | 0 | 0.0 | 296.4 | 120.4 | PASS |
| `04_right_shooter_duo` | `duo` | `right` | 240 | 98.3% | 0 | 0 | 0 | 0 | 153 | 0.0 | 327.7 | 112.2 | PASS |
| `05_multicut_interview` | `solo` | `auto` | 241 | 99.6% | 1 | 0 | 0 | 0 | 95 | 0.0 | 365.1 | 102.2 | PASS |
| `06_panel_multi` | `multi` | `auto` | 240 | 86.7% | 1 | 0 | 0 | 97 | 54 | 80.5 | 395.3 | 121.6 | PASS |

All 6 clips completed Stages 1–5 with the v1.0.0 6-widget SF tactical HUD console, **0 jitter events**, **0 target jumps**, exact scene-cut reset tracking (`05_multicut_interview`: `cuts=1`, `HIT_FACE=0`; `06_panel_multi`: `cuts=1`), and **6/6 delivery gate PASS**. Visual overview board: [`examples/benchmark-clips/benchmark_overview.jpg`](../examples/benchmark-clips/benchmark_overview.jpg).



