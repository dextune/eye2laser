#!/usr/bin/env python3
"""EYE2LASER high-precision pupil localization and neural 3D gaze estimator.

Precision & efficiency upgrades:
1. 5-landmark algebraic iris circle fitting (468..472 left, 473..477 right).
2. Sub-pixel photometric dark-pupil centroid refinement inside the iris disc, using
   Red-Green luminance contrast, corneal Purkinje specular glint rejection (top 12%
   brightest pixels masked out), and a Gaussian spatial prior to prevent eyelash drift.
3. Exact vertical 6-point Eye Aspect Ratio (EAR) blink & squint gating.
4. Roll-compensated binocular anatomical eye-in-orbit micro-deflection fused with
   MobileGaze ONNX (`mobileone_s0_gaze.onnx`, Gaze360 90-bin).
5. Zero per-frame ONNX tensor allocations via pre-allocated resize, norm, and NCHW buffers.
"""

from __future__ import annotations

import math
import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

from eye2laser_common import (
    EYE2LASER_DEFAULT_MODEL,
    EYE2LASER_HTTP_USER_AGENT,
    EYE2LASER_MODEL_ENV,
    EYE2LASER_MODEL_URL_BASE,
    Eye2LaserCalibration,
    Eye2LaserFaceSample,
    Eye2LaserPupilMetrics,
    clamp,
)

# MediaPipe FaceMesh 478 landmark indices
_LEFT_IRIS_5 = (468, 469, 470, 471, 472)
_RIGHT_IRIS_5 = (473, 474, 475, 476, 477)

# Properly paired vertical eyelid landmarks: (outer, inner, top1, bot1, top2, bot2)
_LEFT_EAR_6 = (33, 133, 160, 144, 158, 153)
_RIGHT_EAR_6 = (263, 362, 387, 373, 385, 380)

_LEFT_EYE_LIDS = (159, 145)
_RIGHT_EYE_LIDS = (386, 374)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resolve_models_dir() -> Path:
    env_dir = os.environ.get(EYE2LASER_MODEL_ENV)
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1] / "models"


def _fit_iris_circle_5pt(pts5: np.ndarray) -> Tuple[float, float, float]:
    """Fit geometric iris center & radius from center landmark + 4 boundary landmarks."""
    boundary = pts5[1:5]
    bx = float(boundary[:, 0].mean())
    by = float(boundary[:, 1].mean())
    # Least-squares Kasa circle refinement when boundary points are well-conditioned
    x = boundary[:, 0] - bx
    y = boundary[:, 1] - by
    a_mat = np.column_stack([2.0 * x, 2.0 * y, np.ones(4, dtype=np.float64)])
    rhs = x * x + y * y
    cx_fit, cy_fit = bx, by
    try:
        sol, _, rank, _ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        if rank == 3 and math.hypot(sol[0], sol[1]) < 4.0:
            cx_fit = bx + float(sol[0])
            cy_fit = by + float(sol[1])
    except np.linalg.LinAlgError:
        pass

    cx = 0.50 * float(pts5[0, 0]) + 0.50 * cx_fit
    cy = 0.50 * float(pts5[0, 1]) + 0.50 * cy_fit
    radii = np.hypot(boundary[:, 0] - cx, boundary[:, 1] - cy)
    r_px = float(max(np.median(radii), 2.5))
    return cx, cy, r_px


def _compute_vertical_ear(pts: np.ndarray, idx6: Tuple[int, int, int, int, int, int]) -> float:
    """Compute exact 6-point vertical Eye Aspect Ratio (EAR)."""
    c_out, c_in, t1, b1, t2, b2 = (pts[i] for i in idx6)
    horiz = float(np.linalg.norm(c_in - c_out))
    if horiz < 1.0:
        return 0.0
    v1 = float(np.linalg.norm(t1 - b1))
    v2 = float(np.linalg.norm(t2 - b2))
    return (v1 + v2) / (2.0 * horiz)


def _refine_dark_pupil_subpixel_ex(
    frame_bgr: np.ndarray,
    cx_geo: float,
    cy_geo: float,
    r_iris: float,
    ear: float,
    blink_thresh: float,
) -> Tuple[float, float, float, float]:
    """Sub-pixel dark-pupil centroid refinement with low-light recovery & glasses glare defense.

    Returns (px, py, contrast, glint_ratio).
    Operates strictly on a tiny local ROI slice around the iris (~16x16 px), requiring
    zero full-frame grayscale conversions.
    """
    if ear < blink_thresh or r_iris < 3.0:
        return cx_geo, cy_geo, 0.0, 0.0

    h, w = frame_bgr.shape[:2]
    rad = int(math.ceil(r_iris * 0.88)) + 1
    x0 = max(0, int(cx_geo) - rad)
    x1 = min(w, int(cx_geo) + rad + 1)
    y0 = max(0, int(cy_geo) - rad)
    y1 = min(h, int(cy_geo) + rad + 1)
    if (x1 - x0) < 5 or (y1 - y0) < 5:
        return cx_geo, cy_geo, 0.0, 0.0

    roi_bgr = frame_bgr[y0:y1, x0:x1]
    # Red-Green luminance maximizes dark-pupil contrast against iris stroma and sclera
    lum = 0.58 * roi_bgr[:, :, 2].astype(np.float32) + 0.42 * roi_bgr[:, :, 1].astype(np.float32)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist2 = (xx - cx_geo) ** 2 + (yy - cy_geo) ** 2
    inner_mask = dist2 <= (r_iris * 0.72) ** 2
    n_inner = int(np.count_nonzero(inner_mask))
    if n_inner < 6:
        return cx_geo, cy_geo, 0.0, 0.0

    iris_vals = lum[inner_mask]
    iris_med = float(np.median(iris_vals))
    # High-luminance glare mask: absolute bright reflection OR strong spike above local iris median
    glare_mask = inner_mask & ((lum >= 215.0) | ((lum >= iris_med + 58.0) & (lum >= 180.0)))
    glint_ratio = clamp(float(np.count_nonzero(glare_mask)) / float(n_inner), 0.0, 1.0)

    # Heavy glasses lens reflection: fall back safely to 5-point Kasa geometric center
    # so dark boundary shadows adjacent to the glare cannot pull the pupil centroid.
    if glint_ratio > 0.32:
        raw_outer = float(np.percentile(lum, 82.0))
        raw_min = float(iris_vals.min())
        raw_cont = clamp((raw_outer - raw_min) / 62.0, 0.0, 1.0)
        return cx_geo, cy_geo, raw_cont, glint_ratio

    # Mask out bright corneal Purkinje reflections (top 12% brightest pixels in iris) + detected glare
    glint_cut = float(np.percentile(iris_vals, 88.0))
    clean_mask = inner_mask & (lum <= glint_cut) & (~glare_mask)
    if int(np.count_nonzero(clean_mask)) < 5:
        clean_mask = inner_mask & (lum <= glint_cut)
    if int(np.count_nonzero(clean_mask)) < 5:
        clean_mask = inner_mask

    clean_vals = lum[clean_mask]
    p_lo = float(np.percentile(clean_vals, 5.0))
    p_hi = float(np.percentile(clean_vals, 95.0))
    local_span = p_hi - p_lo

    # Lightweight local histogram stretching for low-light / backlit low-contrast eye ROIs
    if 4.0 <= local_span < 38.0:
        lum_work = np.clip((lum - p_lo) * (255.0 / local_span), 0.0, 255.0)
        work_clean_vals = lum_work[clean_mask]
        contrast = clamp(local_span / 38.0, 0.25, 0.85)
    else:
        lum_work = lum
        work_clean_vals = clean_vals
        p_outer = float(np.percentile(lum, 82.0))
        contrast = clamp((p_outer - float(clean_vals.min())) / 62.0, 0.0, 1.0)

    p_dark = float(np.percentile(work_clean_vals, 45.0))

    sigma = max(r_iris * 0.46, 1.5)
    spatial_prior = np.exp(-0.5 * dist2 / (sigma * sigma))
    darkness_weight = np.maximum(0.0, p_dark - lum_work) ** 2
    weights = darkness_weight * spatial_prior * clean_mask.astype(np.float32)
    w_sum = float(weights.sum())
    if w_sum < 1e-4:
        return cx_geo, cy_geo, 0.0, glint_ratio

    px = float((weights * xx).sum() / w_sum)
    py = float((weights * yy).sum() / w_sum)

    # Bound maximum shift to 0.36 * r_iris so shadow artifacts can never pull the ray
    dx = px - cx_geo
    dy = py - cy_geo
    shift = math.hypot(dx, dy)
    max_shift = r_iris * 0.36
    if shift > max_shift:
        scale = max_shift / shift
        px = cx_geo + dx * scale
        py = cy_geo + dy * scale

    openness_gain = clamp((ear - blink_thresh) / 0.10, 0.0, 1.0)
    # Smoothly damp sub-pixel blend as glasses glare approaches the 0.32 fallback cutoff
    if glint_ratio <= 0.22:
        glint_damp = 1.0
    else:
        glint_damp = clamp(1.0 - 0.65 * ((glint_ratio - 0.22) / 0.10), 0.35, 1.0)

    blend = 0.65 * contrast * openness_gain * glint_damp
    return (
        cx_geo * (1.0 - blend) + px * blend,
        cy_geo * (1.0 - blend) + py * blend,
        contrast,
        glint_ratio,
    )


def _refine_dark_pupil_subpixel(
    frame_bgr: np.ndarray,
    cx_geo: float,
    cy_geo: float,
    r_iris: float,
    ear: float,
    blink_thresh: float,
) -> Tuple[float, float, float]:
    """Backward-compatible wrapper returning (px, py, contrast)."""
    px, py, contrast, _ = _refine_dark_pupil_subpixel_ex(
        frame_bgr, cx_geo, cy_geo, r_iris, ear, blink_thresh
    )
    return px, py, contrast


def _compute_anatomical_micro_gaze(
    pts: np.ndarray,
    l_pupil: Tuple[float, float],
    r_pupil: Tuple[float, float],
) -> Tuple[float, float, float]:
    """Compute roll-compensated binocular eye-in-orbit deflection (yaw_deg, pitch_deg, roll_deg)."""
    p_l_out = pts[33]
    p_r_out = pts[263]
    roll_rad = math.atan2(float(p_r_out[1] - p_l_out[1]), max(float(p_r_out[0] - p_l_out[0]), 1.0))
    cos_r = math.cos(-roll_rad)
    sin_r = math.sin(-roll_rad)

    def eye_socket_offset(
        pupil: Tuple[float, float],
        left_id: int,
        right_id: int,
        top_id: int,
        bot_id: int,
    ) -> Tuple[float, float]:
        c_l = pts[left_id]
        c_r = pts[right_id]
        t_p = pts[top_id]
        b_p = pts[bot_id]
        mid_x = 0.5 * float(c_l[0] + c_r[0])
        mid_y = 0.5 * float(t_p[1] + b_p[1])
        ew = max(float(np.linalg.norm(c_r - c_l)), 2.0)
        eh = max(float(np.linalg.norm(b_p - t_p)), 1.5)
        vx = pupil[0] - mid_x
        vy = pupil[1] - mid_y
        # Rotate offset into roll-leveled anatomical eye frame
        rx = (vx * cos_r - vy * sin_r) / (ew * 0.5)
        ry = (vx * sin_r + vy * cos_r) / (eh * 0.5)
        return clamp(rx, -1.0, 1.0), clamp(ry, -1.0, 1.0)

    lx, ly = eye_socket_offset(l_pupil, 33, 133, *_LEFT_EYE_LIDS)
    rx, ry = eye_socket_offset(r_pupil, 362, 263, *_RIGHT_EYE_LIDS)
    dx_norm = 0.5 * (lx + rx)
    dy_norm = 0.5 * (ly + ry)
    # Approximate eyeball angular deflection inside socket
    return (dx_norm * 24.0, -dy_norm * 16.0, math.degrees(roll_rad))


def _select_execution_providers() -> List[str]:
    """Discover best available ONNX Runtime ExecutionProviders in priority order."""
    available = set(ort.get_available_providers())
    preferred = ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
    selected = [p for p in preferred if p in available]
    return selected if selected else ["CPUExecutionProvider"]


def _resolve_optimal_threads(requested: Optional[int]) -> int:
    if requested is not None:
        return max(1, int(requested))
    # Empirically on 2-vCPU x86_64, intra_op_num_threads=1 avoids thread-sync overhead
    # (28.19 ms/face vs 36.28 ms/face with 2 threads on mobileone_s0_gaze.onnx).
    cpus = os.cpu_count() or 1
    if cpus <= 2:
        return 1
    return min(4, max(1, cpus // 2))


def _decode_gaze_logits_with_spectrum(
    yaw_logits: np.ndarray,
    pitch_logits: np.ndarray,
    bins: np.ndarray,
) -> Tuple[float, float, float, Tuple[float, ...]]:
    """Decode single-sample 90-bin Gaze360 logits into (yaw_deg, pitch_deg, conf, yaw_spectrum_30).

    The 90-bin yaw softmax distribution is reversed (matching the yaw_model sign flip for
    viewer perspective), grouped into 30 bins of 3, and peak-normalized to [0.0, 1.0]:
    index 0 = screen LEFT, center (14..15) = camera straight, index 29 = screen RIGHT.
    """
    def _softmax(v: np.ndarray) -> np.ndarray:
        x = v.reshape(-1).astype(np.float32)
        x = x - float(x.max())
        e = np.exp(x)
        return e / float(e.sum() + 1e-9)

    p_yaw = _softmax(yaw_logits)
    p_pitch = _softmax(pitch_logits)
    yaw_model = float(np.sum(p_yaw * bins) * 4.0 - 180.0)
    pitch_model = float(np.sum(p_pitch * bins) * 4.0 - 180.0)
    # Upstream yakhyo/gaze-estimation has yaw_model > 0 for viewer's LEFT -> negate for viewer +X RIGHT
    h_max = math.log(90.0)
    ent_y = -float(np.sum(p_yaw * np.log(np.clip(p_yaw, 1e-9, 1.0)))) / h_max
    ent_p = -float(np.sum(p_pitch * np.log(np.clip(p_pitch, 1e-9, 1.0)))) / h_max
    conf = clamp(1.0 - 0.5 * (ent_y + ent_p), 0.0, 1.0)

    # Reverse yaw bins so left bar = screen LEFT, center = camera, right bar = screen RIGHT
    p30 = p_yaw[::-1].reshape(30, 3).sum(axis=1)
    peak = max(float(p30.max()), 1e-6)
    yaw_spectrum_30 = tuple(float(v / peak) for v in p30)
    return -yaw_model, pitch_model, conf, yaw_spectrum_30


def _decode_gaze_logits(
    yaw_logits: np.ndarray,
    pitch_logits: np.ndarray,
    bins: np.ndarray,
) -> Tuple[float, float, float]:
    """Decode single-sample 90-bin Gaze360 logits into (yaw_deg, pitch_deg, conf)."""
    yaw_deg, pitch_deg, conf, _ = _decode_gaze_logits_with_spectrum(yaw_logits, pitch_logits, bins)
    return yaw_deg, pitch_deg, conf


class Eye2LaserGazeEstimator:
    """Memory-pooled neural 3D gaze & sub-pixel pupil estimator."""

    def __init__(
        self,
        max_num_faces: int = 4,
        model_name: str = EYE2LASER_DEFAULT_MODEL,
        calibration: Optional[Eye2LaserCalibration] = None,
        min_detection_confidence: float = 0.35,
        static_image_mode: bool = False,
        intra_op_num_threads: Optional[int] = None,
    ) -> None:
        self.max_num_faces = max(1, int(max_num_faces))
        self.calibration = calibration or Eye2LaserCalibration()
        models_dir = _resolve_models_dir()
        self.fp32_model_path = models_dir / model_name
        self._ensure_model(self.fp32_model_path, model_name)

        self.providers = _select_execution_providers()
        self.intra_op_num_threads = _resolve_optimal_threads(intra_op_num_threads)
        self._bins = np.arange(90, dtype=np.float32)

        self.model_path, self._session, self.active_precision, self.quant_status = (
            self._init_optimal_session(self.fp32_model_path)
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]
        in_shape = self._session.get_inputs()[0].shape
        dim0 = in_shape[0] if in_shape else 1
        self._supports_dynamic_batch = (not isinstance(dim0, int)) or (dim0 > 1)

        # Pre-allocated reusable batched ONNX buffers (zero per-frame heap allocations!)
        self._resize_u8 = np.empty((448, 448, 3), dtype=np.uint8)
        self._rgb_u8 = np.empty((448, 448, 3), dtype=np.uint8)
        self._norm_f32 = np.empty((448, 448, 3), dtype=np.float32)
        self._batch_nchw = np.empty((self.max_num_faces, 3, 448, 448), dtype=np.float32)
        # Alias for backward compatibility with single-face callers/tests
        self._input_nchw = self._batch_nchw[0:1]
        self._inv_255_std = (1.0 / (255.0 * _IMAGENET_STD)).astype(np.float32)
        self._neg_mean_div_std = (-_IMAGENET_MEAN / _IMAGENET_STD).astype(np.float32)

        self._mesh_options = dict(
            max_num_faces=self.max_num_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.35,
        )
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=static_image_mode, **self._mesh_options)
        self._crop_mesh = None
        self._rgb_frame_buf: Optional[np.ndarray] = None

    def _create_ort_session(self, path: Path) -> ort.InferenceSession:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self.intra_op_num_threads
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(path), sess_options=sess_opts, providers=self.providers)

    def _init_optimal_session(self, fp32_path: Path) -> Tuple[Path, ort.InferenceSession, str, str]:
        """Try dynamic INT8 quantization if requested & supported; verify accuracy <= 1.5 deg & speedup."""
        fp32_sess = self._create_ort_session(fp32_path)
        if not self.calibration.use_int8_onnx:
            return fp32_path, fp32_sess, "FP32", "disabled_by_calibration"

        int8_path = fp32_path.with_name(fp32_path.stem + ".int8.onnx")
        if not int8_path.is_file():
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore
                quantize_dynamic(
                    model_input=str(fp32_path),
                    model_output=str(int8_path),
                    weight_type=QuantType.QUInt8,
                )
            except Exception as exc:
                return fp32_path, fp32_sess, "FP32", f"fallback_fp32 ({type(exc).__name__}: {exc})"

        try:
            import time
            int8_sess = self._create_ort_session(int8_path)
            in_name = fp32_sess.get_inputs()[0].name
            out_names = [o.name for o in fp32_sess.get_outputs()]
            rng = np.random.default_rng(42)
            samples = [rng.standard_normal((1, 3, 448, 448)).astype(np.float32) for _ in range(3)]
            errs: List[float] = []
            # Warmup
            fp32_sess.run(out_names, {in_name: samples[0]})
            int8_sess.run(out_names, {in_name: samples[0]})
            t0 = time.perf_counter()
            fp32_outs = [fp32_sess.run(out_names, {in_name: s}) for s in samples]
            fp32_ms = (time.perf_counter() - t0) * 1000.0 / len(samples)
            t1 = time.perf_counter()
            int8_outs = [int8_sess.run(out_names, {in_name: s}) for s in samples]
            int8_ms = (time.perf_counter() - t1) * 1000.0 / len(samples)
            for (fy, fp), (iy, ip) in zip(fp32_outs, int8_outs):
                y0, p0, _ = _decode_gaze_logits(fy, fp, self._bins)
                y1, p1, _ = _decode_gaze_logits(iy, ip, self._bins)
                errs.append(0.5 * (abs(y1 - y0) + abs(p1 - p0)))
            mean_err = float(np.mean(errs))
            if mean_err <= 1.5 and int8_ms < fp32_ms:
                return int8_path, int8_sess, "INT8", f"active_int8 (err={mean_err:.2f}deg, {int8_ms:.1f}ms vs {fp32_ms:.1f}ms)"
            return fp32_path, fp32_sess, "FP32", f"fallback_fp32 (err={mean_err:.2f}deg, int8={int8_ms:.1f}ms, fp32={fp32_ms:.1f}ms)"
        except Exception as exc:
            return fp32_path, fp32_sess, "FP32", f"fallback_fp32 ({type(exc).__name__}: {exc})"

    @staticmethod
    def _ensure_model(model_path: Path, model_name: str) -> None:
        if model_path.is_file():
            return
        model_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{EYE2LASER_MODEL_URL_BASE}/{model_name}"
        req = urllib.request.Request(url, headers={"User-Agent": EYE2LASER_HTTP_USER_AGENT})
        with urllib.request.urlopen(req, timeout=35) as resp, open(model_path, "wb") as out_f:
            out_f.write(resp.read())

    @staticmethod
    def _softmax_1d(logits: np.ndarray) -> np.ndarray:
        x = logits.reshape(-1).astype(np.float32)
        x = x - float(x.max())
        e = np.exp(x)
        return e / float(e.sum() + 1e-9)

    def _fill_batch_slot(self, slot_idx: int, face_bgr: np.ndarray) -> None:
        """Resize & normalize a face crop directly into self._batch_nchw[slot_idx] with 0 allocations."""
        cv2.resize(face_bgr, (448, 448), dst=self._resize_u8, interpolation=cv2.INTER_LINEAR)
        cv2.cvtColor(self._resize_u8, cv2.COLOR_BGR2RGB, dst=self._rgb_u8)
        np.multiply(self._rgb_u8, self._inv_255_std, out=self._norm_f32, casting="unsafe")
        np.add(self._norm_f32, self._neg_mean_div_std, out=self._norm_f32)
        slot = self._batch_nchw[slot_idx]
        slot[0] = self._norm_f32[:, :, 0]
        slot[1] = self._norm_f32[:, :, 1]
        slot[2] = self._norm_f32[:, :, 2]

    def _predict_neural_gaze(self, face_bgr: np.ndarray) -> Tuple[float, float, float]:
        """Single-face convenience wrapper using pre-allocated slot 0."""
        return self._predict_neural_gaze_batch([face_bgr])[0]

    def _predict_neural_gaze_batch_with_spectrum(
        self, face_crops: List[np.ndarray]
    ) -> List[Tuple[float, float, float, Tuple[float, ...]]]:
        """Run batched MobileGaze ONNX and return (yaw_deg, pitch_deg, conf, yaw_spectrum_30)."""
        n = min(len(face_crops), self.max_num_faces)
        if n == 0:
            return []
        for i in range(n):
            self._fill_batch_slot(i, face_crops[i])

        results: List[Tuple[float, float, float, Tuple[float, ...]]] = []
        if self._supports_dynamic_batch and n > 1:
            yaw_batch, pitch_batch = self._session.run(
                self._output_names, {self._input_name: self._batch_nchw[:n]}
            )
            for i in range(n):
                results.append(
                    _decode_gaze_logits_with_spectrum(yaw_batch[i], pitch_batch[i], self._bins)
                )
        else:
            for i in range(n):
                yaw_logits, pitch_logits = self._session.run(
                    self._output_names, {self._input_name: self._batch_nchw[i : i + 1]}
                )
                results.append(
                    _decode_gaze_logits_with_spectrum(yaw_logits, pitch_logits, self._bins)
                )
        return results

    def _predict_neural_gaze_batch(self, face_crops: List[np.ndarray]) -> List[Tuple[float, float, float]]:
        """Run batched MobileGaze ONNX using pre-allocated (max_num_faces, 3, 448, 448) buffer."""
        return [(y, p, c) for y, p, c, _ in self._predict_neural_gaze_batch_with_spectrum(face_crops)]

    def _landmarks(self, rgb: np.ndarray) -> List[np.ndarray]:
        """Return frame-space landmarks. Retry wide shots only on a complete miss."""
        h, w = rgb.shape[:2]

        def scan(mesh, x, y, width, height):
            faces = mesh.process(rgb[y:y + height, x:x + width]).multi_face_landmarks or []
            return [
                np.array([(x + lm.x * width, y + lm.y * height) for lm in face.landmark], dtype=np.float32)
                for face in faces
            ]

        points = scan(self._face_mesh, 0, 0, w, h)
        if points or w <= h:
            return points

        # Never feed a crop into the video tracker. Its next frame uses full-frame coordinates.
        if self._crop_mesh is None:
            self._crop_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, **self._mesh_options)
        points = scan(self._crop_mesh, (w - h) // 2, 0, h, h)
        if not points and self.max_num_faces > 2:
            # Two disjoint windows for distant groups, one centered in each half.
            size = min(w // 3, h)
            for cx in (w // 4, 3 * w // 4):
                points.extend(scan(self._crop_mesh, cx - size // 2, (h - size) // 2, size, size))
        if len(points) == 1:
            # A lone crop-only profile can put a pupil on the glasses arm.
            # Require two comparable eye spans before acquiring a new shooter.
            pts = points[0]
            left = np.linalg.norm(pts[33] - pts[133])
            right = np.linalg.norm(pts[362] - pts[263])
            if min(left, right) < 0.5 * max(left, right):
                return []
        return points[:self.max_num_faces]

    def detect_faces(self, frame_bgr: np.ndarray) -> List[Eye2LaserFaceSample]:
        h, w = frame_bgr.shape[:2]
        if self._rgb_frame_buf is None or self._rgb_frame_buf.shape != frame_bgr.shape:
            self._rgb_frame_buf = np.empty_like(frame_bgr)
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=self._rgb_frame_buf)

        blink_thresh = self.calibration.blink_ear_threshold
        micro_gain = self.calibration.iris_micro_gain
        pending = []
        face_crops: List[np.ndarray] = []

        for pts in self._landmarks(self._rgb_frame_buf):
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            bw = max(x1 - x0, 2.0)
            bh = max(y1 - y0, 2.0)
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)

            # 1. Exact vertical EAR & blink detection
            ear_l = _compute_vertical_ear(pts, _LEFT_EAR_6)
            ear_r = _compute_vertical_ear(pts, _RIGHT_EAR_6)
            mean_ear = 0.5 * (ear_l + ear_r)
            is_blink = mean_ear < blink_thresh

            # 2. 5-point iris circle fit + glare-resilient sub-pixel dark-pupil refinement
            raw_l = (float(pts[468, 0]), float(pts[468, 1]))
            raw_r = (float(pts[473, 0]), float(pts[473, 1]))
            lcx, lcy, lr = _fit_iris_circle_5pt(pts[list(_LEFT_IRIS_5)])
            rcx, rcy, rr = _fit_iris_circle_5pt(pts[list(_RIGHT_IRIS_5)])

            lpx, lpy, l_cont, l_glint = _refine_dark_pupil_subpixel_ex(
                frame_bgr, lcx, lcy, lr, ear_l, blink_thresh
            )
            rpx, rpy, r_cont, r_glint = _refine_dark_pupil_subpixel_ex(
                frame_bgr, rcx, rcy, rr, ear_r, blink_thresh
            )

            shift_l = math.hypot(lpx - raw_l[0], lpy - raw_l[1])
            shift_r = math.hypot(rpx - raw_r[0], rpy - raw_r[1])
            mean_shift = 0.5 * (shift_l + shift_r)
            mean_cont = 0.5 * (l_cont + r_cont)
            mean_glint = 0.5 * (l_glint + r_glint)

            # 3. Roll-compensated anatomical binocular micro-gaze
            anat_yaw, anat_pitch, roll_deg = _compute_anatomical_micro_gaze(pts, (lpx, lpy), (rpx, rpy))

            # 4. Padded face crop for batched neural 3D gaze inference
            pad_x = 0.08 * bw
            pad_y = 0.10 * bh
            fx0 = max(0, int(x0 - pad_x))
            fy0 = max(0, int(y0 - pad_y))
            fx1 = min(w, int(x1 + pad_x))
            fy1 = min(h, int(y1 + pad_y))
            if (fx1 - fx0) < 16 or (fy1 - fy0) < 16:
                continue

            face_crops.append(frame_bgr[fy0:fy1, fx0:fx1])
            pending.append((
                pts, cx, cy, bw, bh, ear_l, ear_r, mean_ear, is_blink,
                raw_l, raw_r, lr, rr, lpx, lpy, rpx, rpy,
                mean_shift, mean_cont, mean_glint, anat_yaw, anat_pitch, roll_deg,
            ))

        if not pending:
            return []

        neural_preds = self._predict_neural_gaze_batch_with_spectrum(face_crops)
        samples: List[Eye2LaserFaceSample] = []

        for item, (neural_yaw, neural_pitch, conf, yaw_spec30) in zip(pending, neural_preds):
            (
                pts, cx, cy, bw, bh, ear_l, ear_r, mean_ear, is_blink,
                raw_l, raw_r, lr, rr, lpx, lpy, rpx, rpy,
                mean_shift, mean_cont, mean_glint, anat_yaw, anat_pitch, roll_deg,
            ) = item

            # 5. Hybrid Neural + Sub-pixel Anatomical Micro-Saccade Fusion
            # Active mainly in frontal/moderate-yaw poses with open, high-contrast eyes
            frontal_weight = clamp(math.cos(math.radians(clamp(abs(neural_yaw), 0.0, 65.0))), 0.0, 1.0)
            open_weight = 0.0 if is_blink else clamp((mean_ear - blink_thresh) / 0.12, 0.0, 1.0)
            glint_weight = 0.5 if mean_glint > 0.32 else 1.0
            w_micro = micro_gain * frontal_weight * open_weight * glint_weight * (0.4 + 0.6 * mean_cont)

            res_yaw = clamp(anat_yaw - neural_yaw * 0.35, -5.5, 5.5)
            res_pitch = clamp(anat_pitch - neural_pitch * 0.35, -4.5, 4.5)

            fused_yaw = clamp(neural_yaw + w_micro * res_yaw + self.calibration.yaw_offset_deg, -85.0, 85.0)
            fused_pitch = clamp(neural_pitch + w_micro * res_pitch + self.calibration.pitch_offset_deg, -65.0, 65.0)

            # 6. Eye crop box for 1:1 EYE(S) PiP
            ex0 = max(0, int(min(pts[33, 0], pts[263, 0]) - bw * 0.16))
            ex1 = min(w, int(max(pts[33, 0], pts[263, 0]) + bw * 0.16))
            ey_mid = 0.5 * (lpy + rpy)
            eh = max(int((ex1 - ex0) * 0.44), 26)
            ey0 = max(0, int(ey_mid - eh * 0.52))
            ey1 = min(h, int(ey_mid + eh * 0.48))

            # 7. Pinhole depth from inter-pupillary distance (~63mm) corrected for head yaw foreshortening
            ipd_2d = max(math.hypot(rpx - lpx, rpy - lpy), 8.0)
            cos_yaw = max(math.cos(math.radians(clamp(abs(fused_yaw), 0.0, 60.0))), 0.50)
            ipd_unprojected = ipd_2d / cos_yaw
            focal = 0.92 * float(w)
            depth_m = clamp((focal * 0.063) / ipd_unprojected, 0.55, 3.80)

            ang_mag = math.hypot(fused_yaw, fused_pitch)
            inout_score = clamp((ang_mag - 10.0) / 28.0, 0.0, 1.0)

            pupil_metrics = Eye2LaserPupilMetrics(
                left_pupil=(lpx, lpy),
                right_pupil=(rpx, rpy),
                left_raw_iris=raw_l,
                right_raw_iris=raw_r,
                left_radius_px=lr,
                right_radius_px=rr,
                left_ear=ear_l,
                right_ear=ear_r,
                mean_ear=mean_ear,
                is_blink=is_blink,
                subpixel_shift_px=mean_shift,
                pupil_contrast=mean_cont,
                anatomical_yaw_deg=anat_yaw,
                anatomical_pitch_deg=anat_pitch,
                roll_deg=roll_deg,
                glint_ratio=mean_glint,
            )

            samples.append(
                Eye2LaserFaceSample(
                    cx=cx,
                    cy=cy,
                    bw=bw,
                    bh=bh,
                    left_iris=(lpx, lpy),
                    right_iris=(rpx, rpy),
                    eye_box=(ex0, ey0, ex1, ey1),
                    yaw_deg=fused_yaw,
                    pitch_deg=fused_pitch,
                    neural_yaw_deg=neural_yaw,
                    neural_pitch_deg=neural_pitch,
                    gaze_point_2d=None,  # Angle-only neural fusion delegates intersection to Eye2LaserTracker
                    inout_score=inout_score,
                    depth_m=depth_m,
                    confidence=conf,
                    pupil=pupil_metrics,
                    yaw_spectrum_30=yaw_spec30,
                )
            )

        samples.sort(key=lambda s: s.cx)
        return samples

    def close(self) -> None:
        if self._crop_mesh is not None:
            self._crop_mesh.close()
            self._crop_mesh = None
        if self._face_mesh is not None:
            self._face_mesh.close()
            self._face_mesh = None
