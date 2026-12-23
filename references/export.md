# Export & Standalone Bundle Reference

- **MP4 output**: `libx264`, `-pix_fmt yuv420p`, `-movflags +faststart`, a constant output rate from `r_frame_rate` and optional AAC audio (`128k`). Audio is padded or trimmed to the video. Silent input stays silent.
- **Telemetry output**: One JSON object containing the streamed `frames` array and `meta` (frame count, input audio presence, calibration, memory and runtime). Read by key. The runner publishes the file after encoding succeeds.
- **Standalone bundle**: `python3 scripts/eye2laser_run.py --export-standalone eye2laser_standalone.py` produces a single-file portable script containing `common + gaze + track + render + run` (including the 6-widget modular HUD registry and `--hud-*` CLI flags).
