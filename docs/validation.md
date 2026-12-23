# EYE2LASER Validation & Memory Benchmark Report

## Current regression checks

The 2026-12-23 rerun used the [interview source](../LICENSES/CC-BY-3.0-ATTRIBUTION.txt) from 00:20 to 00:32, normalized to 1280×720 at 30000/1001 fps. The two-pass workflow used MediaPipe 0.10.21, MobileGaze ONNX, OpenCV 4.11 and the tactical HUD. The source was encoded again, so measurements can differ from the archived demo.

| Check | Result |
| --- | --- |
| Probe and calibration | Left shooter, duo mode, EAR threshold 0.157. The first pass found 28 near-face passes. |
| Final render | 360 video frames, 360 telemetry rows, 360 valid decisions, H.264 with AAC audio |
| Motion checks | 0 jitter events above 15° per frame, 0 target jumps above 80 px per frame |
| Batch verification | The single-clip pipeline and batch benchmark produced identical QA sheets. The benchmark left visual approval pending. |
| Visual review | Inspected the probe, contact sheet and binocular strip. The release check failed before explicit approval and passed afterward. |

`HIT_FACE` counts ray intersections with the estimated face ellipse. The reported distance measures the endpoint relative to the tracked face center. Neither quantity establishes gaze accuracy against human annotations.

### Telemetry memory

The following isolated test used 64×64 synthetic frames, a real FFmpeg encoder and substitutes for capture, inference, tracking and drawing. Values are peak traced Python allocations in MiB. They exclude native process memory and the model.

| Frames | Previous runner, telemetry off | Current runner, off | Current runner, on |
| ---: | ---: | ---: | ---: |
| 300 | 0.32 | 0.07 | 0.07 |
| 3,000 | 2.98 | 0.07 | 0.07 |
| 12,000 | 11.85 | 0.07 | 0.07 |

### QA requirements

- The decoded video frame count must equal the number of consecutive telemetry rows, starting at index zero. When present, `meta.frames` must agree.
- The output must be H.264/yuv420p. The audio stream must match `meta.input_has_audio`. Legacy telemetry without this field assumes an audio track.
- At least 95% of frames must be valid or explicitly marked `PROFILE / OCCLUDED`, with at least 65% valid. The tracker labels prolonged unexplained gaps `TRACKING LOST`. Scene cuts are exempt from motion checks.
- Both QA sheets must exist for the current review. Inspect them before running `--approve`. The benchmark performs technical checks only.

## Archived six-clip results

The [v1.0.0 example pack](../examples/benchmark-clips/README.md) used earlier coverage rules and recorded approvals automatically. These historical results cover 1,561 frames. Only the interview was rerun on the current code.

| Clip | Mode | Shooter | Frames | Valid% | Cuts | Jitter | TgtJump | HIT_FACE | CAMERA | Err(px) | RSS(MB) | ms/f | Legacy QA |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `01_red_carpet_duo` | `duo` | `left` | 360 | 100.0% | 0 | 0 | 0 | 149 | 74 | 81.8 | 282.5 | 142.8 | PASS |
| `02_solo_monologue` | `solo` | `left` | 240 | 100.0% | 0 | 0 | 0 | 0 | 240 | 0.0 | 293.6 | 110.1 | PASS |
| `03_glasses_speaker` | `solo` | `left` | 240 | 95.0% | 0 | 0 | 0 | 0 | 0 | 0.0 | 296.4 | 120.4 | PASS |
| `04_right_shooter_duo` | `duo` | `right` | 240 | 98.3% | 0 | 0 | 0 | 0 | 153 | 0.0 | 327.7 | 112.2 | PASS |
| `05_multicut_interview` | `solo` | `auto` | 241 | 99.6% | 1 | 0 | 0 | 0 | 95 | 0.0 | 365.1 | 102.2 | PASS |
| `06_panel_multi` | `multi` | `auto` | 240 | 86.7% | 1 | 0 | 0 | 97 | 54 | 80.5 | 395.3 | 121.6 | PASS |
