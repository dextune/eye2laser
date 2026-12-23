# Agent Automation Reference

## Single-Clip 5-Stage Loop
1. Run `python3 scripts/eye2laser_probe.py <input.mp4> --out-dir <job>/probe` and inspect `probe_sheet.jpg` + `probe.json` (`cast_mode`: `solo`/`duo`/`multi`, `scene_cuts_detected`, `recommended_shooter`: `left`/`right`/`auto`).
2. Run Pass 1 with `python3 scripts/eye2laser_run.py <input.mp4> <job>/pass1.mp4 --shooter <left|right|auto> --cast-mode <solo|duo|multi> --calibration <job>/probe/probe_calibration.json --telemetry-json <job>/telemetry_pass1.json`.
3. Run `python3 scripts/eye2laser_calibrate.py <job>/telemetry_pass1.json --base-calibration <job>/probe/probe_calibration.json --probe-json <job>/probe/probe.json --out-dir <job>/cal` (`solo` applies `±4.0°` frontal zeroing; `duo`/`multi` runs symmetric left/right skimming analysis).
4. Render Pass 2 using `<job>/cal/calibrated_config.json`, run `eye2laser_review.py` (exempts `is_scene_cut` resets from jitter/jump errors and counts legitimate `PROFILE / OCCLUDED` frames in `accounted_ratio`), inspect `qa_12frames.png` and `qa_focus_strip.png`, and approve with `eye2laser_delivery.py <job> --approve`.

## Multi-Clip Batch Benchmark
- Run `python3 scripts/eye2laser_benchmark.py --manifest <manifest.json> --work-dir <work_dir>` to execute Stages 1–5 across all clips (honoring optional `expected_cast_mode` / `recommended_shooter` hints) and emit `benchmark_summary.json`, `benchmark_summary.md`, and `benchmark_overview.jpg`.

## Modular HUD CLI Flags (`eye2laser_run.py`)
- `--hud-preset {tactical,classic,minimal,clean}` (default: `tactical`)
- `--hud-widgets <csv>` / `--hud-enable <csv>` / `--hud-disable <csv>`
- See [references/hud-widgets.md](hud-widgets.md) and [docs/hud-customization.md](../docs/hud-customization.md).

