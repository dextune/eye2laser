# Visual Focus Defect Checklist

Before running `eye2laser_delivery.py --approve`, verify on `qa_12frames.png` and `qa_focus_strip.png`:

- **Pupil origin lock**: Both beams originate inside the dark pupil without washing out the iris.
- **Forehead/chin coverage**: Eye contact with taller or shorter co-subjects locks as `HIT_FACE` rather than skimming as `PASSING` (tune `face_offset_y_ratio` and `face_ellipse_scale_y`).
- **Saccade responsiveness**: Rapid glances away from the camera transition cleanly without leaving a sideways `CAMERA` viewfinder ring.
- **Blink stability**: Blink frames (`blink_hold: True`) exhibit zero downward laser dip.
