# Technical QA · 2026-12-23

| Clip | Mode | Shooter | Frames | Valid% | Cuts | Jitter | TgtJump | HIT_FACE | CAMERA | Err(px) | RSS(MB) | ms/f | QA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01_red_carpet_duo | duo | left | 360 | 100.0% | 0 | 0 | 0 | 157 | 61 | 83.4 | 562.1 | 129.2 | PASS |
| 02_solo_monologue | solo | left | 240 | 100.0% | 0 | 0 | 0 | 0 | 240 | N/A | 536.8 | 92.7 | PASS |
| 03_glasses_speaker | solo | left | 240 | 95.4% | 0 | 0 | 0 | 0 | 0 | N/A | 413.4 | 97.1 | PASS |
| 04_right_shooter_duo | duo | right | 240 | 100.0% | 0 | 0 | 0 | 0 | 136 | N/A | 512.2 | 136.3 | PASS |
| 05_multicut_interview | solo | auto | 241 | 100.0% | 1 | 0 | 0 | 0 | 68 | N/A | 493.1 | 118.4 | PASS |
| 06_panel_multi | multi | auto | 240 | 100.0% | 1 | 0 | 0 | 108 | 50 | 77.8 | 443.0 | 161.2 | PASS |

See [validation](../../docs/validation.md) for visual review. The technical checks passed for clip 03, but the profile view still has unreliable pupil placement.
