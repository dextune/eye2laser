# Pupil Capture & Coordinate Reference

- **Viewer angle signs**: `+yaw` = screen right, `-yaw` = screen left, `0` = camera lens; `+pitch` = up (`-Y`), `-pitch` = down (`+Y`).
- **6-point vertical EAR**: Left `(33, 133, 160, 144, 158, 153)`, Right `(263, 362, 387, 373, 385, 380)`. Frames below `blink_ear_threshold` hold pre-blink angles.
- **Purkinje glint mask**: Top 12% brightest Red-Green luminance pixels inside `0.72 * r_iris` are excluded before computing the quadratic dark-pupil centroid.
