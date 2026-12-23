# Architectural Design Decisions

1. **Commonized core (`eye2laser_common.py`)**: All dataclasses, temporal filters (`OneEuroFilter1D/2D`, `EMAFilter`, `SlewRateLimiter`), ray-ellipse intersections, and `Eye2LaserScratchPool` live in one shared module.
2. **Sub-pixel dark-pupil refinement with Purkinje glint rejection**: Raw MediaPipe iris centers (`468`, `473`) jitter slightly toward bright studio corneal reflections. Masking the brightest 12% of intra-iris pixels and computing a Gaussian-prior dark-luminance centroid stabilizes laser origins on the true pupil.
3. **Analytic `end_pt` without post-ray smoothing**: Smoothing screen-space endpoints drags reticles through empty air on state changes. EYE2LASER smooths angles, pupils, and target boxes, then solves `end_pt` analytically per frame.
4. **Fast-saccade `CAMERA` release**: While 3-frame hysteresis prevents boundary flicker, decisive saccades (`|yaw| > cone + 6.5°`) exit `CAMERA` immediately so the frontal viewfinder ring never points sideways across the speaker's face.
