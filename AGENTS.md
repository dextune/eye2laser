# Contributing to EYE2LASER

EYE2LASER is an **agent-first project** modeled on the engineering principles of [`dextune/mov2rig`](https://github.com/dextune/mov2rig). Design every CLI tool in `scripts/` so an AI agent can invoke it independently, inspect its structured JSON and visual contact sheets, propose declarative calibrations, and gate delivery on explicit visual verification.

## Preserve agent decisions and visual verification

Read [docs/plan/agent-first/decisions.md](docs/plan/agent-first/decisions.md) before modifying pupil localization, target tracking, or state hysteresis:

1. **Always probe before full rendering**: Run `scripts/eye2laser_probe.py` on unfamiliar clips to establish cast coverage, side-profile dropout risk, individual `blink_ear_threshold`, and `target_prior_box`.
2. **Never equate exit code 0 with visual focus accuracy**: Run `scripts/eye2laser_review.py` and visually inspect `qa_12frames.png` and `qa_focus_strip.png` before recording `approval.json` via `scripts/eye2laser_delivery.py --approve`.
3. **Preserve O(1) memory pooling**: Keep reusable arrays inside `Eye2LaserScratchPool`, `Eye2LaserGazeEstimator`, and `Eye2LaserTracker`. Never re-introduce per-frame full-canvas `canvas.copy()` overlays or full-frame Pillow RGBA allocations.

## Licensing and distribution

Read [docs/licensing.md](docs/licensing.md) and [docs/plan/licensing.md](docs/plan/licensing.md) before adding dependencies, weights, or sample footage:

1. Keep pretrained ONNX weights (`models/*.onnx`) and private user videos out of Git.
2. Record every third-party library, academic algorithm reference, weight source, and media file in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
3. Maintain synthetic fixtures in `tests/` so automated tests pass offline without large downloads.
4. Keep modular HUD widgets documented in [docs/hud-customization.md](docs/hud-customization.md) and [references/hud-widgets.md](references/hud-widgets.md), and architecture notes in [docs/architecture.md](docs/architecture.md).
