# HUD Customization & Modular Widget Guide (`eye2laser v1.0.0`)

EYE2LASER features a **modular 6-widget SF tactical HUD console** backed by a runtime plugin registry inside `Eye2LaserRenderer`. You can switch presets, toggle individual widgets from the CLI or `calibration.json`, reorder docks, override built-in renderers, or register custom Python widgets without touching core tracking logic.

## 1. Default 6 Widgets & Dock Layout

| Widget ID | Dock | Default Size (px) | Description |
| --- | --- | --- | --- |
| `telemetry` | `top_left` | auto (header bar) | Timestamp, gaze status label, yaw/pitch readout, target hit distance, and EAR blink readout. |
| `radar` | `bottom_left` | `166 × 138` | Top-down 3D (`X-Z`) spatial radar showing subject positions, camera position, and live gaze ray. |
| `eye_pip` | `bottom_left` | `226 × 138` | Zoomed binocular `EYE(S)` picture-in-picture crop with pupil crosshairs and `FOCUS LOCK` indicator. |
| `ocular_gyro` | `bottom_right` | `134 × 138` | 3D spherical ocular gyroscope displaying roll/yaw/pitch attitude and sub-pixel correction delta. |
| `kinematic_wave` | `bottom_right` | `166 × 138` | Real-time yaw/pitch kinematic trace, angular velocity (`ω`), and fixation/saccade state bar. |
| `dwell_spectrum` | `bottom_right` | `152 × 138` | 90-bin neural azimuth dwell spectrum (`-90°` to `+90°`), live dwell timer, and target/camera/other split bar. |

## 2. Built-in Presets (`HUD_PRESETS`)

| Preset | Enabled Widgets | Recommended Use |
| --- | --- | --- |
| `tactical` *(default)* | `telemetry`, `radar`, `eye_pip`, `ocular_gyro`, `kinematic_wave`, `dwell_spectrum` | Full v1.0.0 SF tactical console for demos, QA, and analytics. |
| `classic` | `telemetry`, `radar`, `eye_pip` | Compact pre-v1.0.0 HUD with top-left telemetry + bottom-left radar/PiP. |
| `minimal` | `telemetry` | Clean single-bar readout maximizing frame visibility. |
| `clean` | *(none)* | Pure gaze laser beams & reticles with zero HUD panels. |

## 3. CLI & `calibration.json` Control

### Command-line flags (`scripts/eye2laser_run.py`)

```bash
# Switch to a built-in preset
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-preset classic

# Clean lasers only (no HUD panels)
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-preset clean

# Start from tactical preset and hide specific widgets
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-disable dwell_spectrum,ocular_gyro

# Start from minimal preset and add extra widgets
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-preset minimal --hud-enable eye_pip,radar

# Explicitly specify the exact active widget list
python3 scripts/eye2laser_run.py input.mp4 out.mp4 --hud-widgets telemetry,radar,ocular_gyro
```

### Declarative `calibration.json` fields

`Eye2LaserCalibration` stores four HUD fields (preserved in `probe_calibration.json`, `calibrated_config.json`, and `--export-standalone` bundles):

```json
{
  "hud_preset": "tactical",
  "hud_widgets": null,
  "hud_enabled_extra": [],
  "hud_disabled_widgets": ["dwell_spectrum"]
}
```

An explicit CLI preset starts a fresh layout and clears saved widget overrides. You can then apply `--hud-widgets`, `--hud-enable` and `--hud-disable`. An empty final layout hides all panels and the scene sync badge.

The renderer resolves the layout in this order.

1. If `hud_widgets` is explicitly set (non-`null`), start from that exact list.
2. Otherwise start from `HUD_PRESETS[hud_preset]` (default `"tactical"`).
3. Append any widgets in `hud_enabled_extra`.
4. Remove any widgets in `hud_disabled_widgets`.

## 4. Python Plugin API (`register_widget`, Override, `unregister_widget`)

Every widget implements the `WidgetFn` signature:

```python
WidgetFn = Callable[[np.ndarray, Any, int, int, int, int, Dict[str, Any]], None]
# Args: (canvas_bgr, sample_row, x, y, w, h, context_dict)
```

### Register a custom widget

```python
import cv2
import numpy as np
from scripts.eye2laser_render import Eye2LaserRenderer

renderer = Eye2LaserRenderer(1280, 720)

def draw_custom_badge(canvas, row, x, y, w, h, ctx):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (24, 30, 42), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 220, 255), 1)
    cv2.putText(
        canvas,
        f"YAW {getattr(row, 'yaw_deg', 0.0):+.1f}",
        (x + 10, y + h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

renderer.register_widget("custom_badge", draw_custom_badge, dock="bottom_right", width_px=140)
renderer.set_active_widgets(["telemetry", "radar", "eye_pip", "custom_badge"])
```

### Override a built-in widget

Calling `register_widget` with an existing name (such as `"dwell_spectrum"` or `"ocular_gyro"`) replaces its renderer cleanly:

```python
def custom_gyro(canvas, row, x, y, w, h, ctx):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (16, 20, 28), -1)
    cv2.putText(canvas, "GYRO v2", (x + 12, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 230, 255), 1)

renderer.register_widget("ocular_gyro", custom_gyro, dock="bottom_right", width_px=134)
```

### Remove a widget

```python
renderer.unregister_widget("custom_badge")
```

To verify custom widget behavior offline without video decoding, see `tests/test_eye2laser_v1_release.py`. For the compact dock lookup sheet, see [references/hud-widgets.md](../references/hud-widgets.md).
