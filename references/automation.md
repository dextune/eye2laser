# Agent Automation Reference

## Single clip

1. Run `eye2laser_probe.py <input.mp4> --out-dir <job>/probe`. Inspect the probe sheet and the suggested shooter, cast mode and blink threshold.
2. Run `eye2laser_run.py <input.mp4> <job>/pass1.mp4 --calibration <job>/probe/probe_calibration.json --telemetry-json <job>/telemetry_pass1.json`. Specify `--shooter` or `--cast-mode` only to override the saved settings.
3. Run `eye2laser_calibrate.py <job>/telemetry_pass1.json --base-calibration <job>/probe/probe_calibration.json --out-dir <job>/cal`. Check the proposed adjustments. A clip with no valid samples cannot be calibrated.
4. Render again using `<job>/cal/calibrated_config.json` and fresh output paths. Run `eye2laser_review.py <output.mp4> <telemetry.json> --out-dir <job>` and check technical QA with `eye2laser_delivery.py <job>`.
5. Inspect both `qa_12frames.png` and `qa_focus_strip.png` against the [visual checklist](decisions.md). If satisfactory, run `eye2laser_delivery.py <job> --approve --reviewer <name>`, then `eye2laser_delivery.py <job> --require-approved`. A new review invalidates the previous approval.

## Multi-clip benchmark

Run `eye2laser_benchmark.py --manifest <manifest.json> --work-dir <work_dir>`. See the [manifest example](../README.md#multi-clip-benchmark-suite-eye2laser_benchmarkpy). Each clip gets a separate review directory. For a delivery, perform step 5 in `<work_dir>/<id>/review/`.

The benchmark exits 0 only if every clip completed and passed technical QA. Read `qa_passed_clips` in `benchmark_summary.json` and inspect each clip's `qa_passed` and `qa_errors`. Processing errors appear under `error`. The benchmark never calls `--approve`.

The focus strip includes the first valid decision and up to three valid cut frames. Solo rows show the endpoint without a target marker. If `hit_face_focus_error.count` is zero, its distance statistics and the benchmark fields `hit_face_mean_err_px` and `hit_face_p95_err_px` are JSON `null`. Preserve missing values when aggregating results. The Markdown table shows `N/A`.

## Modular HUD CLI Flags (`eye2laser_run.py`)
- `--hud-preset {tactical,classic,minimal,clean}` (default: `tactical`)
- `--hud-widgets <csv>` / `--hud-enable <csv>` / `--hud-disable <csv>`
- See [references/hud-widgets.md](hud-widgets.md) and [docs/hud-customization.md](../docs/hud-customization.md).

