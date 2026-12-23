# HUD Widgets & Presets Reference

## Built-in Widgets

| Name | Dock | Default Width | Data Shown |
| --- | --- | ---: | --- |
| `telemetry` | `top_left` | auto | Timestamp, status label, yaw/pitch, hit distance, EAR |
| `radar` | `bottom_left` | `166 px` | Top-down 3D `X-Z` subject/camera radar & ray |
| `eye_pip` | `bottom_left` | `226 px` | Zoomed binocular pupil PiP & focus lock badge |
| `ocular_gyro` | `bottom_right` | `134 px` | 3D ocular attitude gyro sphere & sub-pixel shift |
| `kinematic_wave` | `bottom_right` | `166 px` | Yaw/pitch kinematic trace, angular velocity `ω`, state |
| `dwell_spectrum` | `bottom_right` | `152 px` | 90-bin `-90°..+90°` dwell histogram & distribution bar |

## Presets (`HUD_PRESETS`)

- `tactical` *(default)*: `telemetry,radar,eye_pip,ocular_gyro,kinematic_wave,dwell_spectrum`
- `classic`: `telemetry,radar,eye_pip`
- `minimal`: `telemetry`
- `clean`: *(empty — laser beams & reticles only)*

## CLI Flags (`scripts/eye2laser_run.py`)

- `--hud-preset {tactical,classic,minimal,clean}` starts a fresh layout. Empty layouts remain empty.
- `--hud-widgets <csv>` (explicit override list)
- `--hud-enable <csv>` (sets the extra widgets)
- `--hud-disable <csv>` (sets the widgets to remove)

## Registry API (`Eye2LaserRenderer`)

- `register_widget(name, renderer_fn, dock="bottom_right", width_px=150)`
- `unregister_widget(name)`
- `set_active_widgets(widget_names)`
- Callback signature: `(canvas, row, x, y, w, h, ctx) -> None`

See [docs/hud-customization.md](../docs/hud-customization.md) for runnable examples.
