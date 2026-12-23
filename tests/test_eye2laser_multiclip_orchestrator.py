import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eye2laser_benchmark import _format_markdown_table, _load_manifest_clips, main as benchmark_main  # noqa: E402
from eye2laser_calibrate import diagnose_and_propose  # noqa: E402
from eye2laser_common import STATE_CAMERA, STATE_PASSING, Eye2LaserCalibration  # noqa: E402
from eye2laser_probe import _detect_scene_cuts  # noqa: E402
from eye2laser_review import _select_focus_frames, run_qa_audit  # noqa: E402


class TestEye2LaserMultiClipOrchestrator(unittest.TestCase):
    def test_focus_shows_acquisition_and_cuts_without_scoring_a_gap_as_motion(self) -> None:
        rows = [
            {"frame_idx": i, "yaw_deg": 0 if i < 12 else 70, "pitch_deg": 0, "is_scene_cut": i == 18}
            for i in range(24) if i != 11
        ]
        reasons = dict(_select_focus_frames(rows))
        self.assertEqual(reasons[0], "first_valid")
        self.assertEqual(reasons[18], "scene_cut")
        self.assertFalse(reasons.get(12, "").startswith("saccade"))

    def test_solo_mode_zeroing_bounded_plus_minus_4_deg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            cal_in = job / "base.json"
            Eye2LaserCalibration(shooter_side="left", target_prior_box=None).save_json(cal_in)
            # Median yaw = +6.5 deg -> offset clamped to -4.0 deg; median pitch = -2.2 deg -> +2.2 deg
            tele = {
                "meta": {"cast_mode": "solo"},
                "frames": [
                    {
                        "frame_idx": i,
                        "time_s": round(i / 30.0, 3),
                        "valid": True,
                        "state": STATE_CAMERA,
                        "yaw_deg": 6.5,
                        "pitch_deg": -2.2,
                        "is_hit": False,
                        "end_pt": [640.0, 360.0],
                        "left_iris": [600.0, 310.0],
                        "right_iris": [660.0, 310.0],
                        "target_cx": 640.0,
                        "target_cy": 360.0,
                        "is_blink": False,
                    }
                    for i in range(15)
                ],
            }
            tp = job / "telemetry.json"
            tp.write_text(json.dumps(tele), encoding="utf-8")

            diag = diagnose_and_propose(tp, cal_in, job / "out", cast_mode="solo")
            self.assertEqual(diag["cast_mode"], "solo")
            self.assertIn("solo_zeroing", diag)
            params = diag["calibrated_parameters"]
            self.assertAlmostEqual(params["yaw_offset_deg"], -4.0, places=2)
            self.assertAlmostEqual(params["pitch_offset_deg"], 2.2, places=2)

    def test_right_shooter_symmetric_skimming_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            cal_in = job / "base.json"
            Eye2LaserCalibration(
                shooter_side="right",
                target_prior_box=(360.0, 300.0, 150.0, 190.0),
                face_offset_y_ratio=0.0,
            ).save_json(cal_in)
            # Shooter on right (x=900) looking left (yaw=-30, dx<0) slightly ABOVE target (pitch=+8 -> dy<0)
            tele = {
                "meta": {"cast_mode": "duo"},
                "frames": [
                    {
                        "frame_idx": i,
                        "time_s": round(i / 30.0, 3),
                        "valid": True,
                        "state": STATE_PASSING,
                        "yaw_deg": -30.0,
                        "pitch_deg": 4.0,
                        "is_hit": False,
                        "end_pt": [360.0, 180.0],
                        "left_iris": [880.0, 300.0],
                        "right_iris": [920.0, 300.0],
                        "target_cx": 360.0,
                        "target_cy": 340.0,
                        "is_blink": False,
                    }
                    for i in range(6)
                ],
            }
            tp = job / "telemetry.json"
            tp.write_text(json.dumps(tele), encoding="utf-8")

            diag = diagnose_and_propose(tp, cal_in, job / "out", cast_mode="duo")
            self.assertEqual(diag["shooter_side"], "right")
            # Ray arrives above target_cy -> negative dy_res -> negative face_offset_y_ratio adjustment
            self.assertLess(diag["calibrated_parameters"]["face_offset_y_ratio"], 0.0)
            tele["meta"]["calibration"] = {"shooter_side": "auto"}
            tp.write_text(json.dumps(tele), encoding="utf-8")
            auto = diagnose_and_propose(tp, cal_in, job / "auto")
            self.assertEqual(auto["calibrated_parameters"]["shooter_side"], "auto")
            self.assertLess(auto["calibrated_parameters"]["face_offset_y_ratio"], 0.0)

    def test_review_exempts_scene_cut_resets_from_jitter_and_target_jumps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            # Create a tiny valid mp4 for OpenCV sequential read
            mp4 = job / "tiny.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(mp4), fourcc, 30.0, (320, 180))
            for i in range(10):
                vw.write(np.full((180, 320, 3), 30 if i < 5 else 200, dtype=np.uint8))
            vw.release()

            rows = []
            for i in range(10):
                after_cut = i >= 5
                rows.append(
                    {
                        "frame_idx": i,
                        "time_s": round(i / 30.0, 3),
                        "valid": True,
                        "state": STATE_CAMERA,
                        "yaw_deg": -20.0 if after_cut else 25.0,
                        "pitch_deg": 5.0 if after_cut else -5.0,
                        "is_hit": False,
                        "end_pt": [100.0, 90.0],
                        "left_iris": [120.0, 80.0],
                        "right_iris": [150.0, 80.0],
                        "target_cx": 260.0 if after_cut else 60.0,
                        "target_cy": 90.0,
                        "is_blink": False,
                        "is_scene_cut": (i == 5),
                    }
                )
            tp = job / "telemetry.json"
            tp.write_text(json.dumps({"frames": rows}), encoding="utf-8")

            fake_media = {
                "video_codec": "h264",
                "pix_fmt": "yuv420p",
                "width": 320,
                "height": 180,
                "r_frame_rate": "30/1",
                "has_audio": True,
                "audio_codec": "aac",
                "audio_sample_rate": 48000,
                "audio_channels": 2,
                "duration_s": 0.333,
                "size_bytes": 1000,
            }
            with patch("eye2laser_review._probe_media", return_value=fake_media):
                rep = run_qa_audit(mp4, tp, job / "qa")

            self.assertEqual(rep["scene_cut_resets_count"], 1)
            self.assertEqual(rep["jitter_audit"]["events_count"], 0)
            self.assertEqual(rep["target_jump_audit"]["events_count"], 0)
            self.assertTrue(rep["checks"]["jitter_events_zero"])
            self.assertTrue(rep["checks"]["target_jumps_zero"])
            self.assertIsNone(rep["hit_face_focus_error"]["mean_px"])
            self.assertIsNone(rep["hit_face_focus_error"]["p95_px"])

    def test_probe_detects_synthetic_scene_cut(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "cut.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(mp4), fourcc, 30.0, (160, 90))
            for i in range(20):
                # Sharp brightness & color cut at frame 10
                frame = np.full((90, 160, 3), (20, 30, 180) if i < 10 else (210, 220, 40), dtype=np.uint8)
                vw.write(frame)
            vw.release()
            count, cut_frames = _detect_scene_cuts(mp4, 20)
            self.assertGreaterEqual(count, 1)
            self.assertIn(10, cut_frames)

    def test_benchmark_manifest_loader_and_markdown_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "manifest.json"
            mp.write_text(json.dumps({"clips": [{"id": "c1", "path": "a.mp4", "shooter": "right"}]}), encoding="utf-8")
            clips = _load_manifest_clips(mp)
            self.assertEqual(len(clips), 1)
            self.assertEqual(clips[0]["id"], "c1")
            self.assertTrue(clips[0]["resolved_path"].endswith("a.mp4"))

            md = _format_markdown_table(
                [
                    {
                        "clip_id": "c1",
                        "status": "ok",
                        "cast_mode": "duo",
                        "shooter_side": "right",
                        "total_frames": 120,
                        "valid_frame_ratio": 0.99,
                        "scene_cut_resets_count": 1,
                        "jitter_events_count": 0,
                        "target_jumps_count": 0,
                        "state_distribution": {"HIT_FACE": 45, "CAMERA": 30},
                        "hit_face_mean_err_px": 18.4,
                        "rss_peak_mb": 240.2,
                        "ms_per_frame": 38.5,
                        "qa_passed": True,
                    }
                ]
            )
            self.assertIn("| c1 | duo | right | 120 | 99.0% | 1 | 0 | 0 | 45 | 30 | 18.4 | 240.2 | 38.5 | PASS |", md)
            no_hits = _format_markdown_table([{"clip_id": "solo", "status": "ok", "hit_face_mean_err_px": None}])
            self.assertIn("| N/A |", no_hits)

    def test_benchmark_exit_requires_all_clips_and_qa_checks(self) -> None:
        for completed, passed, expected in ((2, 2, 0), (2, 0, 1), (2, 1, 1), (1, 1, 1), (0, 0, 1)):
            summary = {"total_clips": 2, "completed_clips": completed, "qa_passed_clips": passed}
            with patch("sys.argv", ["bench", "--manifest", "m.json", "--work-dir", "jobs"]), \
                    patch("eye2laser_benchmark.run_benchmark", return_value=summary):
                self.assertEqual(benchmark_main(), expected)

    def test_calibration_rejects_missing_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "frames.json"
            path.write_text(json.dumps({"frames": [{"valid": False}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "without valid gaze"):
                diagnose_and_propose(path, None, Path(td))

    def test_review_accounts_legitimate_profile_occluded_frames(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            job = Path(td)
            mp4 = job / "occ.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(mp4), fourcc, 30.0, (320, 180))
            for _ in range(20):
                vw.write(np.full((180, 320, 3), 40, dtype=np.uint8))
            vw.release()

            rows = []
            for i in range(20):
                is_profile = i >= 15  # 25% intentional side-profile turn
                rows.append(
                    {
                        "frame_idx": i,
                        "time_s": round(i / 30.0, 3),
                        "valid": not is_profile,
                        "state": "CAMERA" if not is_profile else "OFF_LEFT",
                        "status_label": "DIRECT CAMERA GAZE" if not is_profile else "PROFILE / OCCLUDED",
                        "yaw_deg": 1.0,
                        "pitch_deg": 0.5,
                        "is_hit": False,
                        "end_pt": [160.0, 90.0],
                        "left_iris": [140.0, 80.0],
                        "right_iris": [180.0, 80.0],
                        "target_cx": 260.0,
                        "target_cy": 90.0,
                        "is_blink": False,
                    }
                )
            tp = job / "telemetry.json"
            tp.write_text(json.dumps({"frames": rows}), encoding="utf-8")

            fake_media = {
                "video_codec": "h264",
                "pix_fmt": "yuv420p",
                "width": 320,
                "height": 180,
                "r_frame_rate": "30/1",
                "has_audio": True,
                "audio_codec": "aac",
                "audio_sample_rate": 48000,
                "audio_channels": 2,
                "duration_s": 0.667,
                "size_bytes": 1000,
            }
            with patch("eye2laser_review._probe_media", return_value=fake_media):
                rep = run_qa_audit(mp4, tp, job / "qa_occ")

            self.assertEqual(rep["occluded_frames"], 5)
            self.assertAlmostEqual(rep["valid_frame_ratio"], 0.75, places=3)
            self.assertAlmostEqual(rep["accounted_ratio"], 1.0, places=3)
            self.assertTrue(rep["checks"]["coverage_ok"])

            # Unexplained dropouts (not PROFILE / OCCLUDED) must still FAIL
            for r in rows[15:]:
                r["status_label"] = "TRACKING LOST"
            tp2 = job / "telemetry_lost.json"
            tp2.write_text(json.dumps({"frames": rows}), encoding="utf-8")
            with patch("eye2laser_review._probe_media", return_value=fake_media):
                rep2 = run_qa_audit(mp4, tp2, job / "qa_lost")
            self.assertEqual(rep2["occluded_frames"], 0)
            self.assertFalse(rep2["checks"]["coverage_ok"])

    def test_run_cli_accepts_shooter_auto(self) -> None:
        import subprocess

        script = Path(__file__).resolve().parents[1] / "scripts" / "eye2laser_run.py"
        res = subprocess.run([sys.executable, str(script), "--help"], check=True, capture_output=True, text=True)
        self.assertIn("{left,right,auto}", res.stdout)


if __name__ == "__main__":
    unittest.main()
