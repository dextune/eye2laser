import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eye2laser_calibrate import diagnose_and_propose  # noqa: E402
from eye2laser_common import (  # noqa: E402
    STATE_CAMERA,
    STATE_HIT_FACE,
    STATE_OFF_LEFT,
    Eye2LaserCalibration,
    Eye2LaserFaceSample,
    Eye2LaserPupilMetrics,
)
from eye2laser_delivery import record_eye2laser_approval, verify_eye2laser_delivery  # noqa: E402
from eye2laser_render import Eye2LaserRenderer  # noqa: E402
from eye2laser_track import Eye2LaserTracker  # noqa: E402


def _make_face(cx: float, cy: float, yaw: float, pitch: float, is_blink: bool = False) -> Eye2LaserFaceSample:
    pm = Eye2LaserPupilMetrics(
        left_pupil=(cx - 26.0, cy - 15.0),
        right_pupil=(cx + 26.0, cy - 15.0),
        left_raw_iris=(cx - 26.0, cy - 15.0),
        right_raw_iris=(cx + 26.0, cy - 15.0),
        left_radius_px=5.8,
        right_radius_px=5.8,
        left_ear=0.11 if is_blink else 0.34,
        right_ear=0.11 if is_blink else 0.34,
        mean_ear=0.11 if is_blink else 0.34,
        is_blink=is_blink,
        subpixel_shift_px=0.45,
        pupil_contrast=0.85,
        anatomical_yaw_deg=yaw * 0.4,
        anatomical_pitch_deg=pitch * 0.4,
        roll_deg=0.0,
    )
    return Eye2LaserFaceSample(
        cx=cx,
        cy=cy,
        bw=155.0,
        bh=195.0,
        left_iris=pm.left_pupil,
        right_iris=pm.right_pupil,
        eye_box=(int(cx - 55), int(cy - 38), int(cx + 55), int(cy + 12)),
        yaw_deg=yaw,
        pitch_deg=pitch,
        neural_yaw_deg=yaw,
        neural_pitch_deg=pitch,
        gaze_point_2d=None,
        inout_score=0.6,
        depth_m=1.02,
        confidence=0.30,
        pupil=pm,
    )


class TestEye2LaserTrackerAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((720, 1280, 3), 36, dtype=np.uint8)
        self.target = _make_face(770.0, 272.0, -25.0, 0.0)

    def test_blink_hold_prevents_downward_pitch_spike(self) -> None:
        tr = Eye2LaserTracker(1280, 720, fps=30.0, shooter_side="left")
        d0 = tr.update(0, self.frame, [_make_face(415.0, 330.0, 32.0, 6.0, is_blink=False), self.target])
        # Simulated eyelid closure producing corrupted -38 deg raw pitch
        d1 = tr.update(1, self.frame, [_make_face(415.0, 330.0, 32.0, -38.0, is_blink=True), self.target])
        self.assertTrue(d1.is_blink)
        self.assertAlmostEqual(d1.pitch_deg, d0.pitch_deg, delta=0.5)

    def test_fast_saccade_releases_camera_immediately(self) -> None:
        tr = Eye2LaserTracker(1280, 720, fps=30.0, shooter_side="left", calibration=Eye2LaserCalibration(max_angle_step_deg=40.0))
        d0 = tr.update(0, self.frame, [_make_face(415.0, 330.0, 2.0, 1.0), self.target])
        self.assertEqual(d0.state, STATE_CAMERA)
        # Fast saccade right onto target face (+35 deg > 13 + 6.5) must NOT stay stuck in CAMERA
        d1 = tr.update(1, self.frame, [_make_face(415.0, 330.0, 38.0, 4.0), self.target])
        self.assertNotEqual(d1.state, STATE_CAMERA)

    def test_renderer_pooled_execution_and_calibrate_delivery_loop(self) -> None:
        tr = Eye2LaserTracker(1280, 720, fps=30.0, shooter_side="left")
        ren = Eye2LaserRenderer(1280, 720)
        dec = tr.update(0, self.frame, [_make_face(415.0, 330.0, 34.0, 4.0), self.target])
        out = ren.render_frame(self.frame, dec)
        self.assertEqual(out.shape, (720, 1280, 3))

        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            tele = {
                "frames": [
                    {
                        "frame_idx": i,
                        "time_s": round(i / 30.0, 3),
                        "valid": True,
                        "state": STATE_HIT_FACE if i % 2 == 0 else STATE_OFF_LEFT,
                        "yaw_deg": 32.0,
                        "pitch_deg": 4.0,
                        "is_hit": True,
                        "end_pt": [710.0, 270.0],
                        "left_iris": [390.0, 315.0],
                        "right_iris": [440.0, 315.0],
                        "target_cx": 770.0,
                        "target_cy": 272.0,
                        "is_blink": False,
                    }
                    for i in range(16)
                ]
            }
            tp = job / "telemetry.json"
            tp.write_text(json.dumps(tele), encoding="utf-8")
            diag = diagnose_and_propose(tp, None, job)
            self.assertTrue(Path(diag["output_calibration_path"]).is_file())

            (job / "qa_report.json").write_text(
                json.dumps(
                    {
                        "checks": {
                            "valid_ratio_ge_0.95": True,
                            "h264_yuv420p": True,
                            "audio_stream_present": True,
                            "jitter_events_zero": True,
                            "target_jumps_zero": True,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (job / "qa_12frames.png").write_bytes(b"png")
            ok_unapproved, _ = verify_eye2laser_delivery(job, require_approved=True)
            self.assertFalse(ok_unapproved)
            record_eye2laser_approval(job, "unit-agent", "approved", "verified")
            ok_approved, errs = verify_eye2laser_delivery(job, require_approved=True)
            self.assertTrue(ok_approved, errs)


if __name__ == "__main__":
    unittest.main()
