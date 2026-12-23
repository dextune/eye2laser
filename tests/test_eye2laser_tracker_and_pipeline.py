import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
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
from eye2laser_probe import probe_video  # noqa: E402
from eye2laser_render import Eye2LaserRenderer  # noqa: E402
from eye2laser_track import Eye2LaserTracker  # noqa: E402
from eye2laser_review import run_qa_audit  # noqa: E402
from eye2laser_run import main as run_main, run_eye2laser_pipeline  # noqa: E402
from eye2laser_benchmark import run_benchmark  # noqa: E402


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

    @patch("eye2laser_probe.Eye2LaserGazeEstimator")
    def test_probe_seeds_target_from_first_shot_only(self, estimator) -> None:
        with tempfile.TemporaryDirectory() as td:
            video = Path(td) / "cut.mp4"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
            for i in range(12):
                writer.write(self.frame if i < 6 else 255 - self.frame)
            writer.release()
            estimator.return_value.detect_faces.side_effect = [
                [_make_face(420, 270, 0, 0), _make_face(x, 270, 0, 0)]
                for x in (670, 670, 670, 870, 870, 870)
            ]
            report = probe_video(video, Path(td), num_samples=6)
            self.assertEqual(report["video"]["scene_cut_frames"], [6])
            self.assertEqual(report["cast_analysis"]["target_prior_box"][0], 670)

    def test_auto_solo_prefers_framed_subject_over_low_poster_on_first_frame_and_cut(self) -> None:
        cal = Eye2LaserCalibration(cast_mode="solo", shooter_side="auto")
        tr = Eye2LaserTracker(1280, 720, fps=30.0, calibration=cal, shooter_side="auto")
        poster = _make_face(240, 470, 0, 0)
        speaker = _make_face(800, 235, 30, 0)
        first = tr.update(0, self.frame, [poster, speaker])
        self.assertEqual(first.shooter_cx, speaker.cx)
        cut = tr.update(1, 255 - self.frame, [poster, _make_face(470, 290, 30, 0)])
        self.assertTrue(cut.is_scene_cut)
        self.assertEqual(cut.shooter_cx, 470)
        self.assertEqual(tr._select_shooter_and_targets([poster], "solo")[0], poster)

    def test_blink_hold_prevents_downward_pitch_spike(self) -> None:
        tr = Eye2LaserTracker(1280, 720, fps=30.0, shooter_side="left")
        d0 = tr.update(0, self.frame, [_make_face(415.0, 330.0, 32.0, 6.0, is_blink=False), self.target])
        # Simulated eyelid closure producing corrupted -38 deg raw pitch
        d1 = tr.update(1, self.frame, [_make_face(415.0, 330.0, 32.0, -38.0, is_blink=True), self.target])
        self.assertTrue(d1.is_blink)
        self.assertAlmostEqual(d1.pitch_deg, d0.pitch_deg, delta=0.5)

    def test_blink_on_first_detection_does_not_drift_to_zero(self) -> None:
        for start in (0, 1):
            tr = Eye2LaserTracker(1280, 720, fps=30.0, calibration=Eye2LaserCalibration(cast_mode="solo"))
            if start:
                tr.update(0, self.frame, [])
            for i in range(start, start + 6):
                face = _make_face(420, 300, 8, -35 if i == start else -10, is_blink=True)
                decision = tr.update(i, self.frame, [face])
                self.assertAlmostEqual(decision.pitch_deg, -35)

    def test_stationary_panelists_keep_their_targets_across_the_poster_window(self) -> None:
        cal = Eye2LaserCalibration(cast_mode="multi", shooter_side="auto")
        tr = Eye2LaserTracker(1280, 720, fps=30.0, calibration=cal)
        faces = [_make_face(x, 270, yaw, 0) for x, yaw in [(240, -45), (450, 0), (940, 30)]]
        for i in range(20):
            decision = tr.update(i, self.frame, faces)
            self.assertTrue(decision.valid)
            self.assertEqual(decision.shooter_cx, 450)
            self.assertEqual(decision.target_cx, 240)
            self.assertEqual(len(decision.extra_targets), 1)

    def test_fast_saccade_releases_camera_immediately(self) -> None:
        tr = Eye2LaserTracker(1280, 720, fps=30.0, shooter_side="left", calibration=Eye2LaserCalibration(max_angle_step_deg=40.0))
        d0 = tr.update(0, self.frame, [_make_face(415.0, 330.0, 2.0, 1.0), self.target])
        self.assertEqual(d0.state, STATE_CAMERA)
        # Fast saccade right onto target face (+35 deg > 13 + 6.5) must NOT stay stuck in CAMERA
        d1 = tr.update(1, self.frame, [_make_face(415.0, 330.0, 38.0, 4.0), self.target])
        self.assertNotEqual(d1.state, STATE_CAMERA)

    def test_renderer_pooled_execution_and_calibration(self) -> None:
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

    def test_missing_shooter_is_lost_after_hold_and_resets_on_cut(self) -> None:
        tr = Eye2LaserTracker(1280, 720, calibration=Eye2LaserCalibration(cast_mode="solo"))
        tr.update(0, self.frame, [self.target])
        for i in range(1, 6):
            self.assertTrue(tr.update(i, self.frame, []).valid)
        lost = tr.update(6, self.frame, [])
        self.assertFalse(lost.valid)
        self.assertEqual(lost.status_label, "TRACKING LOST")
        new = tr.update(7, 255 - self.frame, [_make_face(410, 320, 32, 1)])
        self.assertTrue(new.is_scene_cut)
        self.assertAlmostEqual(new.yaw_deg, 32)


class TestStreamingAndDelivery(unittest.TestCase):
    """Use the real encoder, tracker, renderer and QA with synthetic detections."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)
        self.src = self.job / "input.mp4"
        self.out = self.job / "out.mp4"
        self.tele = self.job / "telemetry.json"
        mock = patch("eye2laser_run.Eye2LaserGazeEstimator")
        self.estimator = mock.start()
        self.addCleanup(mock.stop)
        self.estimator.return_value.detect_faces.return_value = [_make_face(160, 72, 1, 0)]

    def make_clip(self, audio: bool) -> None:
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=320x180:r=8:d=1"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=d=0.5", "-c:a", "aac"]
        subprocess.run(cmd + ["-c:v", "libx264", str(self.src)], check=True)

    def test_short_audio_and_current_approval(self) -> None:
        self.make_clip(audio=True)
        run_eye2laser_pipeline(self.src, self.out, telemetry_path=self.tele, hud_preset="clean")
        qa = run_qa_audit(self.out, self.tele, self.job)
        self.assertEqual(qa["decoded_frames"], 8)
        self.assertTrue(qa["ffprobe"]["has_audio"])
        self.assertTrue(verify_eye2laser_delivery(self.job)[0])
        self.assertFalse(verify_eye2laser_delivery(self.job, True)[0])
        record_eye2laser_approval(self.job, "test", "approved", "fixture")
        self.assertTrue(verify_eye2laser_delivery(self.job, True)[0])
        run_qa_audit(self.out, self.tele, self.job)
        self.assertFalse(verify_eye2laser_delivery(self.job, True)[0])
        (self.job / "qa_focus_strip.png").unlink()
        (self.job / "probe_sheet.jpg").touch()
        with self.assertRaisesRegex(ValueError, "focus strip"):
            record_eye2laser_approval(self.job, "test", "approved", "fixture")

        doc = json.loads(self.tele.read_text())
        doc["frames"].pop()
        doc["meta"]["frames"] -= 1
        self.tele.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Frame count mismatch"):
            run_qa_audit(self.out, self.tele, self.job)
        self.assertFalse(verify_eye2laser_delivery(self.job)[0])

    def test_cli_precedence_silent_video_and_optional_telemetry(self) -> None:
        self.make_clip(audio=False)
        config = self.job / "calibration.json"
        Eye2LaserCalibration(shooter_side="right", cast_mode="multi", hud_widgets=("telemetry",)).save_json(config)
        argv = ["run", str(self.src), str(self.out), "--calibration", str(config), "--hud-preset", "clean"]
        with patch("sys.argv", argv + ["--telemetry-json", str(self.tele)]):
            self.assertEqual(run_main(), 0)
        self.assertEqual(self.estimator.call_args.kwargs["max_num_faces"], 4)
        doc = json.loads(self.tele.read_text())
        self.assertEqual(doc["meta"]["calibration"]["shooter_side"], "right")
        self.assertEqual(doc["meta"]["cast_mode"], "multi")
        self.assertEqual([r["frame_idx"] for r in doc["frames"]], list(range(8)))
        qa = run_qa_audit(self.out, self.tele, self.job)
        self.assertTrue(qa["checks"]["audio_matches_input"])
        self.assertFalse(qa["ffprobe"]["has_audio"])
        with patch("sys.argv", argv + ["--shooter", "auto", "--cast-mode", "solo"]), \
                patch("eye2laser_run._telemetry_row") as make_row:
            self.assertEqual(run_main(), 0)
            make_row.assert_not_called()
        cal = self.estimator.call_args.kwargs["calibration"]
        self.assertEqual((cal.shooter_side, cal.cast_mode), ("auto", "solo"))
        self.assertEqual(cal.resolve_active_widgets(), ())

    def test_failed_render_does_not_publish_partial_telemetry(self) -> None:
        self.make_clip(audio=False)
        self.tele.write_text("previous")
        self.estimator.return_value.detect_faces.side_effect = [[_make_face(160, 72, 0, 0)], RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run_eye2laser_pipeline(self.src, self.out, telemetry_path=self.tele, hud_preset="clean")
        self.assertEqual(self.tele.read_text(), "previous")

    def test_clean_preset_suppresses_panels_and_scene_badge(self) -> None:
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        tracker = Eye2LaserTracker(320, 180, calibration=Eye2LaserCalibration(cast_mode="solo"))
        tracker.update(0, frame, [])
        cut = tracker.update(1, 255 - frame, [])
        self.assertTrue(cut.is_scene_cut)
        renderer = Eye2LaserRenderer(320, 180, calibration=Eye2LaserCalibration(hud_preset="clean"))
        np.testing.assert_array_equal(renderer.render_frame(255 - frame, cut), 255 - frame)

    def test_benchmark_never_approves(self) -> None:
        self.make_clip(audio=False)
        manifest = self.job / "clips.json"
        manifest.write_text(json.dumps([{"id": "sample", "path": self.src.name}]))
        with patch("eye2laser_probe.Eye2LaserGazeEstimator", self.estimator):
            summary = run_benchmark(manifest, self.job, probe_samples=4)
        review = self.job / "sample" / "review"
        self.assertEqual(summary["qa_passed_clips"], 1)
        self.assertFalse((review / "approval.json").exists())
        self.assertFalse(verify_eye2laser_delivery(review, True)[0])


if __name__ == "__main__":
    unittest.main()
