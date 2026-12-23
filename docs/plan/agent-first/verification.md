# Verification Protocol

Run all three layers when modifying tracking, pupil refinement, or rendering:

1. `python3 -m unittest discover -s tests -v` (offline deterministic unit, memory-reuse, naming, and licensing checks).
2. Run `probe`, inspect `probe_sheet.jpg`, then run `run` → `calibrate` → `run` → `review` → `delivery`. Confirm `delivery --require-approved` fails before approval.
3. Inspect `qa_12frames.png` and `qa_focus_strip.png`. If both pass review, run `delivery --approve` and verify `delivery --require-approved` succeeds.
