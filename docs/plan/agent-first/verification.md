# Verification Protocol

Run all three layers when modifying tracking, pupil refinement, or rendering:

1. `python3 -m unittest discover -s tests -v` (offline deterministic unit, memory-reuse, naming, and licensing checks).
2. Full 5-stage run (`probe` → `run` → `calibrate` → `run` → `review` → `delivery --require-approved`).
3. Direct visual inspection of `probe_sheet.jpg`, `qa_12frames.png`, and `qa_focus_strip.png`.
