import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eye2laser_common import Eye2LaserScratchPool  # noqa: E402
from eye2laser_gaze import Eye2LaserGazeEstimator, _compute_vertical_ear, _fit_iris_circle_5pt, _refine_dark_pupil_subpixel  # noqa: E402


class TestEye2LaserPupilAndMemory(unittest.TestCase):
    @patch("eye2laser_gaze.mp.solutions.face_mesh.FaceMesh")
    def test_crop_retry_keeps_full_frame_coordinates_and_video_state(self, mesh_factory) -> None:
        estimator = Eye2LaserGazeEstimator.__new__(Eye2LaserGazeEstimator)
        estimator.max_num_faces = 4
        estimator._mesh_options = {}
        estimator._face_mesh = Mock()
        estimator._crop_mesh = None
        rgb = np.zeros((90, 180, 3), dtype=np.uint8)
        miss = SimpleNamespace(multi_face_landmarks=None)
        face = SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=0.25)] * 478)
        face.landmark[33] = SimpleNamespace(x=0.4, y=0.25)
        face.landmark[263] = SimpleNamespace(x=0.6, y=0.25)
        hit = SimpleNamespace(multi_face_landmarks=[face])
        estimator._face_mesh.process.side_effect = [hit, miss, miss, miss]
        mesh_factory.return_value.process.side_effect = [hit, miss, hit, hit, miss, miss, miss]

        np.testing.assert_allclose(estimator._landmarks(rgb)[0][0], [90, 22.5])
        mesh_factory.assert_not_called()
        np.testing.assert_allclose(estimator._landmarks(rgb)[0][0], [90, 22.5])
        np.testing.assert_allclose([p[0] for p in estimator._landmarks(rgb)], [[45, 30], [135, 30]])
        self.assertEqual(estimator._landmarks(rgb), [])
        mesh_factory.assert_called_once_with(static_image_mode=True)
        self.assertEqual(estimator._face_mesh.process.call_count, 4)
        face.landmark[263] = SimpleNamespace(x=0.52, y=0.25)
        estimator._face_mesh.process.side_effect = [miss, hit]
        mesh_factory.return_value.process.side_effect = [hit]
        self.assertEqual(estimator._landmarks(rgb), [])
        self.assertEqual(len(estimator._landmarks(rgb)), 1)
        estimator.close()
        mesh_factory.return_value.close.assert_called_once()

    def test_subpixel_pupil_rejects_corneal_purkinje_glint(self) -> None:
        """A bright corneal reflection next to a dark off-center pupil must not pull centroid toward the glint."""
        img = np.full((60, 60, 3), 185, dtype=np.uint8)
        yy, xx = np.mgrid[0:60, 0:60]
        # True dark pupil centered at (32.0, 30.0) while geometric center starts at (30.0, 30.0)
        pupil_mask = ((xx - 32.0) ** 2 + (yy - 30.0) ** 2) <= 3.5 ** 2
        img[pupil_mask] = (22, 22, 22)
        # Bright specular Purkinje glint on the opposite side (27, 29)
        img[28:31, 26:29] = (255, 255, 255)

        px, py, contrast = _refine_dark_pupil_subpixel(img, cx_geo=30.0, cy_geo=30.0, r_iris=8.0, ear=0.34, blink_thresh=0.17)
        self.assertGreater(contrast, 0.5)
        # Refined center must shift RIGHT toward true dark pupil (px > 30.4), NOT left toward bright glint (27)
        self.assertGreater(px, 30.4)
        self.assertAlmostEqual(py, 30.0, delta=0.6)

    def test_blink_gates_subpixel_refinement(self) -> None:
        img = np.zeros((40, 40, 3), dtype=np.uint8)
        px, py, contrast = _refine_dark_pupil_subpixel(img, 20.0, 20.0, 6.0, ear=0.12, blink_thresh=0.17)
        self.assertEqual((px, py, contrast), (20.0, 20.0, 0.0))

    def test_5pt_kasa_circle_fit(self) -> None:
        pts5 = np.array(
            [
                [100.2, 50.1],
                [106.0, 50.0],
                [100.0, 56.0],
                [94.0, 50.0],
                [100.0, 44.0],
            ],
            dtype=np.float32,
        )
        cx, cy, r = _fit_iris_circle_5pt(pts5)
        self.assertAlmostEqual(cx, 100.1, delta=0.3)
        self.assertAlmostEqual(cy, 50.05, delta=0.3)
        self.assertAlmostEqual(r, 6.0, delta=0.3)

    def test_scratch_pool_reuses_preallocated_memory_addresses(self) -> None:
        pool = Eye2LaserScratchPool(640, 360)
        ptr_a = pool.f32_a.__array_interface__["data"][0]
        ptr_u8 = pool.u8_patch.__array_interface__["data"][0]
        canvas = np.full((360, 640, 3), 50, dtype=np.uint8)
        for _ in range(15):
            sa, _, _ = pool.zero_f32_rois(20, 20, 120, 100)
            sa += 1.0
            patch = pool.borrow_bgr_roi(canvas, 10, 10, 90, 70)
            patch[:] = (100, 150, 200)
            pool.blend_borrowed_roi(canvas, 10, 10, 90, 70, 0.5)
        self.assertEqual(pool.f32_a.__array_interface__["data"][0], ptr_a)
        self.assertEqual(pool.u8_patch.__array_interface__["data"][0], ptr_u8)


if __name__ == "__main__":
    unittest.main()
