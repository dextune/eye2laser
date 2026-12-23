# Export & Standalone Bundle Reference

- **MP4 output**: `libx264`, `-pix_fmt yuv420p`, `-movflags +faststart`, preserving original framerate (`r_frame_rate`) and AAC audio (`128k`).
- **Telemetry output**: `meta` (version, calibration, `memory_and_runtime` RSS/heap/speed stats) + `frames` array.
- **Standalone bundle**: `python3 scripts/eye2laser_run.py --export-standalone eye2laser_standalone.py` produces a single-file portable script containing `common + gaze + track + render + run` (including the 6-widget modular HUD registry and `--hud-*` CLI flags).
