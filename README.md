<h1 align="center">EYE2LASER</h1>

<p align="center">
  <a href="examples/interview-demo/01_videos/eye2laser_interview_demo.mp4">
    <img src="examples/interview-demo/01_videos/eye2laser_preview.gif" alt="EYE2LASER v1.0.0 animated preview: dual converging eye-gaze laser beams, target lock reticle, and 6-widget SF tactical console" width="100%">
  </a>
</p>

<p align="center">
  <a href="examples/interview-demo/01_videos/eye2laser_interview_demo.mp4"><strong>▶ Watch the rendered demo MP4 (`eye2laser_interview_demo.mp4`, 1280×720 H.264/AAC)</strong></a>
  · <a href="examples/interview-demo/01_videos/preview.jpg">Still preview (`preview.jpg`)</a>
</p>

<p align="center">
  <strong>Track 3D eye gaze in video and render calibrated SF tactical laser HUDs with an AI agent.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.0.0-6366F1?style=flat-square&amp;labelColor=172033" alt="Version: v1.0.0">
  <img src="https://img.shields.io/badge/HUD-6--Widget%20Modular%20Console-0E7490?style=flat-square&amp;labelColor=172033" alt="HUD: 6-Widget Modular Console">
  <img src="https://img.shields.io/badge/Render-Streaming-047857?style=flat-square&amp;labelColor=172033" alt="Streaming render">
  <img src="https://img.shields.io/badge/Export-MP4%20%2B%20Telemetry%20JSON-B45309?style=flat-square&amp;labelColor=172033" alt="Export: MP4 and JSON">
</p>

<p align="center">
  <a href="#modular-6-widget-sf-tactical-hud">HUD Widgets</a> ·
  <a href="#interview-3d-gaze-laser-example">Example Pack</a> ·
  <a href="#agent-in-the-loop-5-stage-pipeline">Agent Pipeline</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#architecture-pupil-precision-and-memory-efficiency">Architecture</a> ·
  <a href="#licensing">Licensing</a>
</p>

---

## Overview

The AI agent probes the raw footage, selects the laser emitter and blink threshold, runs a deterministic streaming computer-vision pass, inspects zoomed binocular pupils against laser endpoints, and calibrates geometric alignment before approving the final export. EYE2LASER fuses sub-pixel dark-pupil localization (5-point Kåsa iris circle fit + Purkinje glint rejection + EAR blink-hold) with pretrained MobileGaze ONNX (`mobileone_s0_gaze.onnx`), profile-resilient target tracking, and a **modular 6-widget SF tactical HUD console**. Every tool also runs standalone from the command line with zero LLM calls at runtime.

**Commercial use** is permitted for the [MIT core](LICENSE). Pretrained model weights and the [CC BY 3.0 example footage](LICENSES/CC-BY-3.0-ATTRIBUTION.txt) carry separate terms — check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/licensing.md](docs/licensing.md) before publishing or redistributing outputs.

## What’s inside

| Capability | How it works |
| --- | --- |
| [Pre-flight footage probe](scripts/eye2laser_probe.py) | Samples keyframes before rendering to detect `cast_mode` (`solo`/`duo`/`multi`), static/bottom-edge posters, scene cuts, iris pixel radius, individual EAR blink threshold, and target skin-contour priors. |
| [Sub-pixel pupil + glint rejection](scripts/eye2laser_gaze.py) | Fits a 5-point algebraic circle (`468..472`, `473..477`), masks top-12% corneal Purkinje specular glints inside the iris disc, refines the dark-pupil center of mass, and fuses roll-leveled anatomical eyeball micro-deflection with MobileGaze ONNX. |
| [Blink-hold & fast-saccade release](scripts/eye2laser_track.py) | Vertical 6-point EAR (`< threshold`) freezes pre-blink angles across eyelid closure to eliminate downward pitch dips, while fast saccades (`> cone + 6.5°`) release `CAMERA` hysteresis in 1 frame. |
| [Profile-resilient target tracking](scripts/eye2laser_track.py) | Follows side-profile co-subjects across 75%+ FaceMesh dropout intervals via forward-backward pyramidal Lucas-Kanade optical flow, normalized template matching, and YCrCb skin-contour priors. |
| [Modular 6-widget SF tactical HUD](scripts/eye2laser_render.py) | Renders ROI-bounded glow lasers plus 6 configurable widgets across 3 docks (`telemetry`, `radar`, `eye_pip`, `ocular_gyro`, `kinematic_wave`, `dwell_spectrum`) with 4 presets and a Python plugin registry. |
| [Closed-loop agent calibration & gate](scripts/eye2laser_calibrate.py) | Diagnoses near-face skimming rays and camera-cone offsets into `calibrated_config.json`, builds 12-frame & binocular audit sheets, and blocks unapproved delivery via [`eye2laser_delivery.py --require-approved`](scripts/eye2laser_delivery.py). |

## Modular 6-widget SF tactical HUD

Default preset **`tactical`** renders six synchronized telemetry panels across three docks (`top_left`, `bottom_left`, `bottom_right`) with zero center-frame occlusion:

| Widget ID | Dock | Purpose |
| --- | --- | --- |
| `telemetry` | `top_left` | Timestamp, gaze status label, yaw/pitch readout, target hit distance, and EAR blink readout. |
| `radar` | `bottom_left` | Top-down 3D (`X-Z`) spatial radar with subject/camera markers and live gaze ray. |
| `eye_pip` | `bottom_left` | Zoomed binocular `EYE(S)` crop with pupil crosshairs and `FOCUS LOCK` indicator. |
| `ocular_gyro` | `bottom_right` | 3D spherical ocular gyroscope showing attitude and sub-pixel shift delta. |
| `kinematic_wave` | `bottom_right` | Live yaw/pitch kinematic trace, angular velocity (`ω`), and fixation/saccade state. |
| `dwell_spectrum` | `bottom_right` | 90-bin azimuth dwell spectrum (`-90°..+90°`), dwell timer, and target/camera/other bar. |

Switch presets (`tactical`, `classic`, `minimal`, `clean`), toggle widgets from the CLI, or add/override/remove custom Python widgets via `register_widget` / `unregister_widget`:

```bash
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-preset classic
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-disable dwell_spectrum,ocular_gyro
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-widgets telemetry,radar,eye_pip
```

Full guide and runnable Python plugin examples: [docs/hud-customization.md](docs/hud-customization.md) · Quick lookup: [references/hud-widgets.md](references/hud-widgets.md).

## Interview 3D gaze-laser example

[Watch the demo MP4](examples/interview-demo/01_videos/eye2laser_interview_demo.mp4) · [Browse the example pack](examples/interview-demo/README.md) · [Read the validation report](docs/validation.md)

The animated preview at the top shows `0.8 s – 5.3 s` of a 12.01-second, 360-frame two-person red-carpet interview clip (`1280×720`, `29.97 fps`, H.264/AAC, adapted under [CC BY 3.0](LICENSES/CC-BY-3.0-ATTRIBUTION.txt)).

The [`examples/interview-demo/`](examples/interview-demo/README.md) pack includes the final H.264/AAC render, animated GIF, pre-flight probe sheet, closed-loop agent calibration configs, 360-frame telemetry, visual QA sheets, and portable standalone runner:

| Folder | Contents |
| --- | --- |
| [`01_videos/`](examples/interview-demo/01_videos/eye2laser_interview_demo.mp4) | Archived demo render [`eye2laser_interview_demo.mp4`](examples/interview-demo/01_videos/eye2laser_interview_demo.mp4) (`1280×720`, `29.97 fps`, H.264/AAC), animated [`eye2laser_preview.gif`](examples/interview-demo/01_videos/eye2laser_preview.gif), and [`preview.jpg`](examples/interview-demo/01_videos/preview.jpg). |
| [`02_agent_probe_and_calibration/`](examples/interview-demo/02_agent_probe_and_calibration/probe.json) | Stage-1 [`probe.json`](examples/interview-demo/02_agent_probe_and_calibration/probe.json), [`probe_sheet.jpg`](examples/interview-demo/02_agent_probe_and_calibration/probe_sheet.jpg), [`probe_calibration.json`](examples/interview-demo/02_agent_probe_and_calibration/probe_calibration.json), Stage-3 [`diagnosis.json`](examples/interview-demo/02_agent_probe_and_calibration/diagnosis.json), and [`calibrated_config.json`](examples/interview-demo/02_agent_probe_and_calibration/calibrated_config.json). |
| [`03_telemetry_and_qa/`](examples/interview-demo/03_telemetry_and_qa/qa_report.json) | [`qa_report.json`](examples/interview-demo/03_telemetry_and_qa/qa_report.json), [`telemetry.json`](examples/interview-demo/03_telemetry_and_qa/telemetry.json), [`approval.json`](examples/interview-demo/03_telemetry_and_qa/approval.json), [`qa_12frames.jpg`](examples/interview-demo/03_telemetry_and_qa/qa_12frames.jpg), and [`qa_focus_strip.jpg`](examples/interview-demo/03_telemetry_and_qa/qa_focus_strip.jpg). |
| [`04_render_code/`](examples/interview-demo/04_render_code/eye2laser_standalone.py) | Single-file self-contained [`eye2laser_standalone.py`](examples/interview-demo/04_render_code/eye2laser_standalone.py) exported via `--export-standalone`. |

## Agent-in-the-loop 5-stage pipeline

The following example describes the original v1.0.0 run. Its benchmark wrote the archived approval automatically. For a current delivery, regenerate the QA report and inspect both sheets before approving.

### Stage 1 — Raw footage pre-flight probe (`eye2laser_probe.py`)

![Stage 1 pre-flight probe sheet](examples/interview-demo/02_agent_probe_and_calibration/probe_sheet.jpg)

*`probe_sheet.jpg`: Automatic cast discovery across 24 keyframes. Left speaker has 100% FaceMesh coverage (`iris_r = 5.75 px`, `median_EAR = 0.353 → blink_thresh = 0.145`), while the right interviewer is in side profile for 75% of frames — automatically activating YCrCb skin-prior + optical-flow + template tracking.*

### Stages 2–4 — Pass-1 streaming render, agent diagnosis, and Pass-2 calibration

1. **Pass 1 (`eye2laser_run.py` + `eye2laser_review.py`)**: Rendered all 360 frames with pooled image buffers, `0` jitter events, and `20` blink-hold frames. Visual inspection of Pass-1 sheets alongside `eye2laser_calibrate.py` identified near-face skimming frames (`f#075` grazing forehead) and 1-frame `CAMERA` hysteresis hold during fast `3° → 33°` saccades (`f#259`).
2. **Closed-loop calibration (`calibrated_config.json`)**: Adjusted `face_offset_y_ratio` (`0.000 → -0.100`) and `face_ellipse_scale_y` (`0.480 → 0.530`), enabled immediate `CAMERA` release on decisive saccades, and unified 3D center-to-center distance with the Top-Down 3D radar.
3. **Pass 2 verification (`qa_12frames.jpg` & `qa_focus_strip.jpg`)**: Recovered clean forehead/eye lock (`HIT_FACE`, `149` frames), instant saccade lock, and stable angle hold across all **20 detected blink frames** with **0 jitter events** and **0 target jumps**.

![12-frame verified contact sheet](examples/interview-demo/03_telemetry_and_qa/qa_12frames.jpg)

*`qa_12frames.jpg`: 12-frame contact sheet (`0.5 s` to `11.5 s`) after Stage-4 agent calibration with the v1.0.0 6-widget tactical HUD.*

![6-frame binocular focus comparison strip](examples/interview-demo/03_telemetry_and_qa/qa_focus_strip.jpg)

*`qa_focus_strip.jpg`: Zoomed binocular pupils (`L`/`R`), target ROI intersection vectors, EAR/blink-hold flags, and sub-pixel shift audit.*

## Use it with an agent

Give your AI coding agent (Gemini CLI, Claude Code, Codex, Cursor) the repository (`AGENTS.md`, `scripts/`, `references/`, `docs/`) and attach your video:

> Analyze the attached video from scratch using EYE2LASER. Run `eye2laser_probe.py` first to inspect cast coverage and profile risks, run Pass 1, inspect `qa_12frames.png` and `qa_focus_strip.png` to verify pupil-to-laser focus, apply `eye2laser_calibrate.py` if any rays skim or lag, and approve the final H.264/AAC MP4 with `eye2laser_delivery.py`.

### Keep the agent in control

- **Never trust exit code 0 alone**: A pipeline can finish cleanly while aiming lasers above a taller co-host's forehead. Always inspect `probe_sheet.jpg`, `qa_12frames.png`, and `qa_focus_strip.png`.
- The probe saves `shooter_side` and `cast_mode` in the calibration JSON. Explicit `--shooter` and `--cast-mode` options override those fields. In `multi` mode the detector accepts up to four faces.
- **Enforce explicit approval**: `eye2laser_delivery.py <job_dir> --require-approved` blocks unreviewed exports until an explicit visual `approval.json` decision is recorded.

## Quick start

Requirements: Python 3.10+, FFmpeg (`libx264`, `aac`) and `ffprobe` on `PATH`.

```bash
git clone https://github.com/dextune/eye2laser.git
cd eye2laser
python3 -m venv .venv
source .venv/bin/activate
# Option A: editable install (pyproject.toml)
pip install -e .
# Option B: pinned requirements
pip install -r requirements.txt
```

Run the full 5-stage workflow on `input.mp4` (`mobileone_s0_gaze.onnx` downloads automatically into `models/` on first run):

```bash
# 1. Pre-flight raw video analysis
python3 scripts/eye2laser_probe.py input.mp4 --out-dir jobs/take1/probe

# 2. Pass-1 streaming render (O(1) pooled memory)
python3 scripts/eye2laser_run.py input.mp4 jobs/take1/pass1.mp4 \
  --calibration jobs/take1/probe/probe_calibration.json \
  --telemetry-json jobs/take1/telemetry_pass1.json

# 3. Diagnose focus & generate calibrated config
python3 scripts/eye2laser_calibrate.py jobs/take1/telemetry_pass1.json \
  --base-calibration jobs/take1/probe/probe_calibration.json \
  --out-dir jobs/take1/cal

# 4. Calibrated final render + visual QA packet
python3 scripts/eye2laser_run.py input.mp4 jobs/take1/eye2laser_out.mp4 \
  --calibration jobs/take1/cal/calibrated_config.json \
  --telemetry-json jobs/take1/telemetry.json
python3 scripts/eye2laser_review.py jobs/take1/eye2laser_out.mp4 jobs/take1/telemetry.json \
  --out-dir jobs/take1

# 5. Record visual approval after inspecting qa_12frames.png & qa_focus_strip.png
python3 scripts/eye2laser_delivery.py jobs/take1 --approve --reviewer "agent"
python3 scripts/eye2laser_delivery.py jobs/take1 --require-approved
```

| Common CLI options (`eye2laser_run.py`) | Purpose |
| --- | --- |
| `--shooter left`, `right`, or `auto` | Select which subject emits gaze lasers (`auto` dynamically adapts across camera cuts and multi-person panels) |
| `--cast-mode solo`, `duo`, or `multi` | Optional cast framing mode (`solo` uses camera-frontal zeroing; `multi` enables up to 4 faces) |
| `--hud-preset {tactical,classic,minimal,clean}` | Select HUD preset (default: `tactical` 6-widget SF console) |
| `--hud-widgets <csv>` | Explicitly set the active HUD widget list (e.g., `telemetry,radar,ocular_gyro`) |
| `--hud-enable <csv>` / `--hud-disable <csv>` | Add extra widgets or hide specific widgets from the active preset |
| `--calibration path/to/config.json` | Load probe or calibrated parameters (gaze offsets, blink threshold, ellipse scales, HUD fields) |
| `--telemetry-json path/to/telemetry.json` | Export per-frame gaze angles, `status_label`, `is_scene_cut`, sub-pixel shifts, EAR/blink states, and RSS/heap memory metrics |
| `--export-standalone eye2laser_standalone.py` | Bundle `common + gaze + track + render + run` into a single portable Python file |

The video determines the export length. FFmpeg pads short audio with silence and trims long audio. Silent inputs stay silent. QA compares the decoded frame count with the telemetry and checks that the audio stream presence matches the input. Each new QA run requires a fresh approval.

### Multi-clip benchmark suite (`eye2laser_benchmark.py`)

Create `benchmark_manifest.json` next to your input files. For a single clip, use `{"clips":[{"id":"take1","path":"input.mp4"}]}`. Run automated QA with the following command.

```bash
python3 scripts/eye2laser_benchmark.py --manifest benchmark_manifest.json --work-dir jobs/benchmark
```

The benchmark writes JSON and Markdown summaries plus `benchmark_overview.jpg` for completed clips. Exit code 0 requires every clip to finish and pass technical QA. The benchmark never writes a visual approval. To release a clip, inspect both sheets in `jobs/benchmark/<id>/review/` and run the two delivery commands from Step 5 against that directory.

**Archived v1.0.0 results.** The table uses the original tracking and automated checks. See [validation](docs/validation.md) for the current checks and rerun results.

![EYE2LASER 6-clip multi-scenario benchmark overview](examples/benchmark-clips/benchmark_overview.jpg)

| Clip | Mode | Shooter | Frames | Valid% | Cuts | Jitter | TgtJump | HIT_FACE | CAMERA | Err(px) | RSS(MB) | ms/f | Legacy QA |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `01_red_carpet_duo` | `duo` | `left` | 360 | 100.0% | 0 | 0 | 0 | 149 | 74 | 81.8 | 282.5 | 142.8 | PASS |
| `02_solo_monologue` | `solo` | `left` | 240 | 100.0% | 0 | 0 | 0 | 0 | 240 | 0.0 | 293.6 | 110.1 | PASS |
| `03_glasses_speaker` | `solo` | `left` | 240 | 95.0% | 0 | 0 | 0 | 0 | 0 | 0.0 | 296.4 | 120.4 | PASS |
| `04_right_shooter_duo` | `duo` | `right` | 240 | 98.3% | 0 | 0 | 0 | 0 | 153 | 0.0 | 327.7 | 112.2 | PASS |
| `05_multicut_interview` | `solo` | `auto` | 241 | 99.6% | 1 | 0 | 0 | 0 | 95 | 0.0 | 365.1 | 102.2 | PASS |
| `06_panel_multi` | `multi` | `auto` | 240 | 86.7% | 1 | 0 | 0 | 97 | 54 | 80.5 | 395.3 | 121.6 | PASS |

## Architecture, pupil precision, and memory efficiency

See [docs/architecture.md](docs/architecture.md) for the full subsystem breakdown.


```text
scripts/
├── eye2laser_common.py      # Shared schemas, One-Euro/EMA/Slew filters, ray-ellipse math, Eye2LaserScratchPool
├── eye2laser_probe.py       # Stage 1: cast_mode (solo/duo/multi), static-poster filter, scene-cut & profile analyzer
├── eye2laser_gaze.py        # Stage 2A: 5-pt Kåsa iris circle + glasses/Purkinje-masked sub-pixel pupil + MobileGaze ONNX
├── eye2laser_track.py       # Stage 2B: ping-pong LK optical flow + scene-cut reset + template/skin tracker + analytic ray solver
├── eye2laser_render.py      # Stage 2C: ROI-bounded glow lasers, reticles, 3D X-Z radar, 1:1 EYE(S) PiP
├── eye2laser_calibrate.py   # Stage 3: solo ±4° zeroing, left/right symmetric skimming & cone diagnostic
├── eye2laser_review.py      # Stage 4: 12-frame sheet, 6-frame strip, scene-cut/profile-aware qa_report.json
├── eye2laser_delivery.py    # Stage 5: explicit visual approval recorder & release gate
├── eye2laser_run.py         # Streaming FFmpeg pipe orchestrator (--shooter auto), memory profiler & bundler
└── eye2laser_benchmark.py   # Batch rendering, technical QA and overview board generation
```

### Memory and validation

The renderer reuses image buffers and writes requested telemetry one frame at a time. Without `--telemetry-json` it skips row construction entirely. At a fixed resolution, render memory stays bounded as duration increases. Calibration, review and benchmark reporting still read whole telemetry files. See [measurements and limitations](docs/validation.md).

Run the unit and compliance test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Licensing

| Component | Terms |
| --- | --- |
| Original EYE2LASER core, architecture, tests, and documentation | [MIT](LICENSE) (`Copyright (c) 2026 DEXTUNE`). Include the copyright and permission notice in all copies or substantial portions. |
| Architectural lineage ([`dextune/mov2rig`](https://github.com/dextune/mov2rig)) | [MIT](LICENSE) (`Copyright (c) 2026 DEXTUNE`). |
| Example pack media ([`examples/interview-demo/`](examples/interview-demo/README.md)) | Video and derived stills are adapted from Wikimedia Commons footage by **thembnevents** under [CC BY 3.0](LICENSES/CC-BY-3.0-ATTRIBUTION.txt). Original telemetry JSONs and standalone runner code are [MIT](LICENSE). |
| Pretrained weights (`mobileone_s0_gaze.onnx`) & MediaPipe (`0.10.21`) | MobileGaze code is MIT (trained on Gaze360 — verify dataset/weight terms for commercial redistribution); MediaPipe & OpenCV are [Apache-2.0](LICENSES/Apache-2.0-NOTICE.txt). Check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). |

On-screen credit for EYE2LASER is optional. Suggested wording: “Gaze tracking powered by [EYE2LASER](https://github.com/dextune/eye2laser).” Keep required software notices and third-party media credits when sharing code or example clips. Read the [licensing guide](docs/licensing.md) and [contributor checklist](AGENTS.md) before redistributing builds.
