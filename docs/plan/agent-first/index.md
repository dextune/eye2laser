# Agent-First Architecture Plan

EYE2LASER separates **deterministic O(1)-memory computer vision** from **AI agent visual supervision**:

1. `eye2laser_probe.py` gives the agent structured cast & profile-dropout facts before spending compute on a full render.
2. `eye2laser_run.py` executes neural gaze inference, tracking, and glow compositing with zero LLM tokens and bounded memory.
3. `eye2laser_review.py` and `eye2laser_calibrate.py` translate 360 frames of video into high-density visual inspection sheets (`qa_12frames.png`, `qa_focus_strip.png`) and declarative JSON parameter proposals (`calibrated_config.json`).
4. `eye2laser_delivery.py` ensures uninspected renders cannot silently pass `--require-approved`.
