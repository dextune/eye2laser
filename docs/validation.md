# EYE2LASER Validation & Memory Benchmark Report

## Source-video regression run · 2026-12-23

The suite uses the six [Wikimedia Commons originals](../examples/benchmark-clips/README.md). The MD5 of each downloaded WebM matched its Wikimedia ETag. The [manifest](../examples/benchmark-clips/manifest.json) records those values and the cast and shooter settings. The runs use newly encoded excerpts, so measurements can differ from the v1.0.0 renders.

| Clip | Valid / decoded | Cut frame | Technical QA | Visual review |
| --- | ---: | ---: | --- | --- |
| 01 · Red carpet | 360 / 360 | — | Pass | Approved |
| 02 · Solo monologue | 240 / 240 | — | Pass | Approved |
| 03 · Speaker with glasses | 229 / 240 | — | Pass | Withheld |
| 04 · Right speaker | 240 / 240 | — | Pass | Approved |
| 05 · Multicut interview | 241 / 241 | 120 | Pass | Approved |
| 06 · Panel | 240 / 240 | 208 | Pass | Approved |

Both render passes matched the input frame counts. All six final videos used H.264/yuv420p with AAC audio. The final pass had 1,550 valid decisions in 1,561 frames, with zero angle jumps above 15° per frame and zero target jumps above 80 px per frame outside cuts. No occlusion exemptions were used.

Codex inspected each probe, contact sheet and focus strip. The delivery check failed before explicit approval on all six clips and passed afterward for the five approved clips. The [benchmark table](../examples/benchmark-clips/benchmark_summary.md) shows technical QA only.

### Tracking checks

The comparison uses the same prepared MP4s before and after the fixes. The baseline is commit [8301eae](https://github.com/dextune/eye2laser/commit/8301eae43b8e9d54e7115fd3fca1c0ccc718d33c). Frame indices start at zero.

- **03 · Glasses and profile.** The baseline lost frames 0–6 and 205–208. A center crop recovered a face, but a source comparison showed a beam starting on the glasses arm. The retry now rejects a lone candidate with a greater than 2:1 eye-width imbalance. The same 11 frames remain invalid and count against coverage. Even among valid frames, check frames 7 and 194 in the focus strip. The primary detector can still place the origin on the eyeglass frame in profile. Visual approval is withheld.
- **05 · Poster and cut.** Coverage alone missed an incorrect speaker on frame 0. The opening rays now start on the interviewee and stay on that side for all 120 frames. The first blink holds its initial estimate. The tracker acquires the second interviewee on frame 120.
- **06 · Wide panel.** The baseline lost all 32 frames from the cut at 208. Smaller crops recovered three seated attendees. An intermediate run switched between still listeners five times. Keeping stationary faces in the group and deriving the initial target from the first shot removed those jumps. The final maximum target step outside the cut was 28.57 px.

### Method and limits

- Python 3.12, NumPy 1.26.4, MediaPipe 0.10.21, OpenCV 4.11, ONNX Runtime 1.32.0 and FFmpeg 8.0.1. The CPU run used MobileGaze `mobileone_s0_gaze.onnx` and the tactical HUD.
- Each input went through a 24-sample probe, full first render, calibration, full second render and review. The [technical summary](../examples/benchmark-clips/benchmark_summary.json) combines second-pass measurements from the suite and the final reruns of 03 and 04. Paths follow the example directory layout. Times and peak RSS reflect local machine load and process history.
- Validity counts tracker decisions, including up to five held frames when detection drops out. Short holds, blink estimates and small or partially hidden eyes limit what coverage can tell us. Visual inspection samples the output. The suite has no human-labeled gaze directions.
- `HIT_FACE` counts intersections with a tracked face ellipse. Distance measures the endpoint relative to the estimated face center. The QA report and benchmark use JSON `null` for distance statistics with zero face hits.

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
