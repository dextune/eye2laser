# Changelog

All notable changes to **EYE2LASER** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Recover faces after full-frame misses in wide shots and keep stationary panelists in group shots.
- Prefer the framed speaker over a low poster in automatic solo mode. Initialize blink hold on the first detection and estimate the initial target from the opening shot.
- Include first detections and scene cuts in the focus strip. Show the actual endpoint when no target exists.
- Preserve all video frames when audio ends early. Validate decoded frame counts and silent inputs.
- Honor probe and calibration settings unless the caller overrides them. Respect empty HUD layouts.
- Stream optional telemetry to disk and skip its construction when disabled.
- Mark prolonged detection failures as lost tracking. Reject calibration without valid samples.
- Require both QA sheets and explicit approval for the current review. Report failed or incomplete benchmarks with a nonzero exit status.

### Automation changes

- Report missing face-hit distances as JSON `null` and display `N/A` when there are no face hits. See the [six-clip rerun](docs/validation.md) and [input manifest](examples/benchmark-clips/manifest.json).
- Use `qa_passed_clips`, `qa_passed` and `qa_errors` for benchmark results. Move `--reviewer` to the separate delivery command.
- QA checks now use `coverage_ok` and `audio_matches_input`. Regenerate old QA reports and approvals before delivery.

## [1.0.0] — 2026-12-23

Initial public production release of **EYE2LASER** — an agent-first 3D eye-gaze laser, reticle, top-down radar, and modular tactical HUD overlay pipeline for video.

### Added

- **Sub-pixel Dark-Pupil + Glare Rejection + MobileGaze ONNX Fusion (`scripts/eye2laser_gaze.py`)**:
  - Combines MediaPipe FaceMesh Attention (478 iris landmarks), Kåsa algebraic circle fitting, sub-pixel dark-pupil centroid refinement, corneal/eyeglass specular glare suppression, Eye Aspect Ratio (EAR) blink gating, and optional `mobileone_s0_gaze.onnx` (Gaze360) 3D gaze vector fusion.
  - One-Euro adaptive low-pass filtering for jitter-free gaze rays during smooth fixation and crisp response during rapid saccades.
- **`O(1)` Memory Pooling Engine (`Eye2LaserScratchPool`, `scripts/eye2laser_render.py`)**:
  - Pre-allocates reusable frame/overlay scratch buffers for bloom, laser-ray compositing, and HUD blitting to eliminate per-frame allocations, achieving approximately **6.5× rendering speedup** on 1280×720 footage.
- **Default SF Tactical HUD Console & Modular Widget Registry (`scripts/eye2laser_render.py`)**:
  - Built-in sci-fi telemetry console featuring `ocular_gyro` (pitch/yaw attitude gauge), `kinematic_wave` (saccade velocity waveform), and `dwell_spectrum` (fixation dwell distribution).
  - Extensible widget registry supporting runtime add, modify, reorder, and delete operations without touching core tracking code.
- **5-Stage Agent-First Inspection, Calibration & Delivery Pipeline**:
  - `eye2laser-probe`: Video stream diagnostics, cast detection (`solo`/`duo`/`multi`), and visual probe sheet generation.
  - `eye2laser-calibrate`: Parameter tuning and shooter/target geometry calibration.
  - `eye2laser-run`: Full 3D gaze tracking, HUD rendering, H.264/AAC FFmpeg muxing, and `--export-standalone` single-file bundling.
  - `eye2laser-review`: Automated contact sheets, focus strips, and telemetry QA auditing.
  - `eye2laser-delivery`: Explicit human/agent visual approval gating (`--require-approved`).
- **6-Scenario Open-Licensed Benchmark Suite (`examples/benchmark-clips/`, `eye2laser-benchmark`)**:
  - Validated across `solo`, `duo`, and `multi` (`>=3` simultaneous faces) real-world videos covering indoor red carpet (`01_red_carpet_duo`), studio monologue (`02_solo_monologue`), backlit stage eyeglasses (`03_glasses_speaker`), outdoor daylight right-shooter duo (`04_right_shooter_duo`), multi-angle hard scene cut with printed-poster false-positive stress test (`05_multicut_interview`, `shooter=auto`), and 4-person conference panel with glasses and mask (`06_panel_multi`, `cast_mode=multi`).
- **Packaging & Release Licensing Compliance**:
  - Added PEP 621 `pyproject.toml` with `pip install -e .` compatibility and 6 console CLI entry points (`eye2laser-run`, `eye2laser-probe`, `eye2laser-calibrate`, `eye2laser-review`, `eye2laser-delivery`, `eye2laser-benchmark`).
  - Added `requirements.txt` with pinned `mediapipe==0.10.21` and host `ffmpeg`/`ffprobe` notes.
  - Completed `MOV2RIG`-grade third-party inventory across `THIRD_PARTY_NOTICES.md`, `LICENSES/` (`Apache-2.0-NOTICE.txt`, `CC-BY-3.0-ATTRIBUTION.txt`, `CC-BY-4.0-ATTRIBUTION.txt`, `PD-USGov-NASA-NOTICE.txt`), `docs/licensing.md`, and `docs/plan/licensing.md`.
  - Documented derived animated preview (`examples/interview-demo/01_videos/eye2laser_preview.gif`) and benchmark overview sheet (`examples/benchmark-clips/benchmark_overview.jpg`) under their respective upstream media licenses.

[1.0.0]: https://github.com/dextune/eye2laser/releases/tag/v1.0.0
