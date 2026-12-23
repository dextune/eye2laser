#!/usr/bin/env python3
"""EYE2LASER profile-resilient 3D target tracker and zero-lag analytic ray solver.

Features:
1. Pre-allocated ping-pong grayscale & 32x18 thumbnail buffers for Lucas-Kanade optical flow,
   template matching, and camera scene-cut detection (zero per-frame full-canvas allocations).
2. Scene-cut auto-reset: detects abrupt luma/structure shifts + face-position jumps and resets
   One-Euro filters, Slew-Rate limiters, hysteresis, and optical-flow templates within 1 frame.
3. Adaptive cast modes:
   - `solo`: zero ghost targets (`SUBJ B` never synthesized); emits only CAMERA, OFF_LEFT,
     OFF_RIGHT, DOWN, or PASSING.
   - `duo`: profile-resilient 2-person tracking (FaceMesh -> FB-checked LK flow + template
     -> diverse skin-tone YCrCb contour -> damped hold).
   - `multi`: 3+ person analytic ray-ellipse intersection choosing the earliest positive `t`
     target (`SUBJ B`, `SUBJ C`, ...) and passing remaining targets in `extra_targets`.
   - `auto`: chooses shooter (`shooter_side="auto"`) by visibility/size stability and promotes
     to `solo`/`duo`/`multi` based on observed subjects with no ghost targets.
4. Diverse skin-tone & low-light YCrCb fallback (`Cr: 132..180, Cb: 76..130`) with aspect-ratio
   and geometric face filters.
5. Blink-hold angle stabilization and pre-filter SlewRateLimiter + One-Euro smoothing.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from eye2laser_common import (
    STATE_CAMERA,
    STATE_DOWN,
    STATE_HIT_BODY,
    STATE_HIT_FACE,
    STATE_OFF_LEFT,
    STATE_OFF_RIGHT,
    STATE_PASSING,
    STATUS_LABELS,
    EMAFilter,
    Eye2LaserCalibration,
    Eye2LaserFrameDecision,
    OneEuroFilter1D,
    OneEuroFilter2D,
    SlewRateLimiter,
    clamp,
    clamp_roi,
    nearest_point_on_ellipse,
    ray_direction_2d,
    ray_ellipse_intersection,
    ray_to_frame_border,
)

_DECISION_FIELDS = set(getattr(Eye2LaserFrameDecision, "__dataclass_fields__", {}).keys())


def _reset_oe1d(f: OneEuroFilter1D) -> None:
    if hasattr(f, "reset"):
        f.reset()
    else:
        f._x_prev = None
        f._dx_prev = 0.0
        f._t_prev = None


def _reset_oe2d(f: OneEuroFilter2D) -> None:
    if hasattr(f, "reset"):
        f.reset()
    else:
        _reset_oe1d(f.fx)
        _reset_oe1d(f.fy)


def _reset_slew(f: SlewRateLimiter) -> None:
    if hasattr(f, "reset"):
        f.reset()
    else:
        f._prev = None


def _reset_ema(f: EMAFilter) -> None:
    if hasattr(f, "reset"):
        f.reset()
    else:
        f._val = None


def _make_decision(**kwargs: Any) -> Eye2LaserFrameDecision:
    """Construct Eye2LaserFrameDecision safely whether W2 fields are present or pending."""
    core_kwargs = {k: v for k, v in kwargs.items() if k in _DECISION_FIELDS}
    dec = Eye2LaserFrameDecision(**core_kwargs)
    for k, v in kwargs.items():
        if k not in _DECISION_FIELDS:
            setattr(dec, k, v)
    return dec


class Eye2LaserTracker:
    """Scene-cut-aware solo/duo/multi gaze-to-target tracker with O(1) pre-allocated buffers."""

    def __init__(
        self,
        img_w: int,
        img_h: int,
        fps: float = 30.0,
        shooter_side: Optional[str] = None,
        calibration: Optional[Eye2LaserCalibration] = None,
    ) -> None:
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.fps = max(float(fps), 1.0)
        if calibration is None:
            side = shooter_side if shooter_side in ("left", "right", "auto") else "left"
            self.cal = Eye2LaserCalibration(shooter_side=side)
        else:
            self.cal = calibration
            if shooter_side in ("left", "right", "auto"):
                self.cal.shooter_side = shooter_side

        # Pre-allocated grayscale ping-pong & 32x18 scene-cut thumbnail buffers
        self._gray_prev = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        self._gray_curr = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        self._thumb_prev = np.zeros((18, 32), dtype=np.uint8)
        self._thumb_curr = np.zeros((18, 32), dtype=np.uint8)
        self._has_prev_gray = False

        # Temporal filters & slew-rate guards
        self._slew_yaw = SlewRateLimiter(max_step=self.cal.max_angle_step_deg)
        self._slew_pitch = SlewRateLimiter(max_step=self.cal.max_angle_step_deg)
        self._f_yaw = OneEuroFilter1D(min_cutoff=1.15, beta=0.05, d_cutoff=1.0)
        self._f_pitch = OneEuroFilter1D(min_cutoff=1.15, beta=0.05, d_cutoff=1.0)
        self._f_left_pupil = OneEuroFilter2D(min_cutoff=1.9, beta=0.09, d_cutoff=1.0)
        self._f_right_pupil = OneEuroFilter2D(min_cutoff=1.9, beta=0.09, d_cutoff=1.0)
        self._f_tgt_center = OneEuroFilter2D(min_cutoff=1.0, beta=0.03, d_cutoff=1.0)
        self._f_tgt_size = OneEuroFilter2D(min_cutoff=0.6, beta=0.01, d_cutoff=1.0)

        self._shooter_depth_ema = EMAFilter(alpha=self.cal.depth_ema_alpha)
        self._target_depth_ema = EMAFilter(alpha=self.cal.depth_ema_alpha)

        # Target & cast-mode state
        self._default_side = "left" if self.cal.shooter_side != "right" else "right"
        if self.cal.target_prior_box is not None:
            self._target_box: Tuple[float, float, float, float] = self.cal.target_prior_box
            self._target_initialized = True
        else:
            default_cx = self.img_w * (0.68 if self._default_side == "left" else 0.32)
            self._target_box = (
                default_cx,
                self.img_h * 0.36,
                min(168.0, self.img_w * 0.14),
                min(212.0, self.img_h * 0.29),
            )
            self._target_initialized = False

        self._target_vel: Tuple[float, float] = (0.0, 0.0)
        self._target_tpl: Optional[np.ndarray] = None
        self._last_shooter: Optional[Any] = None
        self._last_shooter_cx: Optional[float] = None
        self._last_shooter_cy: Optional[float] = None
        self._shooter_missing_streak: int = 0
        self._max_shooter_hold_frames: int = 5
        self._face_hist: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = {}
        self._held_yaw: float = 0.0
        self._held_pitch: float = 0.0
        self._target_det_seen_count: int = 0
        self._skin_seen_count: int = 0
        self._active_target_label: str = "SUBJ B"

        # Hysteresis state machine
        self._committed_state: Optional[str] = None
        self._candidate_state: Optional[str] = None
        self._candidate_streak: int = 0

        # Real-time kinematics & dwell telemetry (reset on scene cut)
        self._roll_ema = EMAFilter(alpha=0.22)
        self._prev_smooth_yaw: Optional[float] = None
        self._prev_smooth_pitch: Optional[float] = None
        self._lock_dwell_s: float = 0.0
        self._att_hit_frames: int = 0
        self._att_cam_frames: int = 0
        self._att_off_frames: int = 0

    def _reset_temporal_state(self) -> None:
        """Immediately reset all temporal filters, hysteresis, and optical-flow templates."""
        _reset_slew(self._slew_yaw)
        _reset_slew(self._slew_pitch)
        _reset_oe1d(self._f_yaw)
        _reset_oe1d(self._f_pitch)
        _reset_oe2d(self._f_left_pupil)
        _reset_oe2d(self._f_right_pupil)
        _reset_oe2d(self._f_tgt_center)
        _reset_oe2d(self._f_tgt_size)
        _reset_ema(self._shooter_depth_ema)
        _reset_ema(self._target_depth_ema)
        _reset_ema(self._roll_ema)

        self._target_tpl = None
        self._target_vel = (0.0, 0.0)
        self._target_initialized = self.cal.target_prior_box is not None
        if self.cal.target_prior_box is not None:
            self._target_box = self.cal.target_prior_box
        self._last_shooter = None
        self._last_shooter_cx = None
        self._last_shooter_cy = None
        self._shooter_missing_streak = 0
        self._face_hist.clear()
        self._held_yaw = 0.0
        self._held_pitch = 0.0
        self._target_det_seen_count = 0
        self._skin_seen_count = 0
        self._active_target_label = "SUBJ B"
        self._committed_state = None
        self._candidate_state = None
        self._candidate_streak = 0
        self._prev_smooth_yaw = None
        self._prev_smooth_pitch = None
        self._lock_dwell_s = 0.0
        self._att_hit_frames = 0
        self._att_cam_frames = 0
        self._att_off_frames = 0

    def _detect_scene_cut(self, faces: Sequence[Any]) -> bool:
        """Detect hard camera cuts via 32x18 luma MAD combined with face-position discontinuity."""
        if not bool(getattr(self.cal, "enable_scene_cut_reset", True)):
            return False
        if not self._has_prev_gray:
            return False

        luma_thresh = float(getattr(self.cal, "scene_cut_luma_thresh", 26.0))
        mad_luma = float(np.mean(cv2.absdiff(self._thumb_curr, self._thumb_prev)))
        if mad_luma < luma_thresh:
            return False

        # Very large global scene change is always a cut
        if mad_luma >= luma_thresh * 1.45:
            return True

        # Check face position jump relative to previous shooter
        if self._last_shooter_cx is None or self._last_shooter_cy is None or not faces:
            return True
        nearest_dist = min(
            math.hypot(float(getattr(f, "cx", 0.0)) - self._last_shooter_cx, float(getattr(f, "cy", 0.0)) - self._last_shooter_cy)
            for f in faces
        )
        return nearest_dist > self.img_w * 0.14

    def _detect_skin_prior(
        self,
        frame_bgr: np.ndarray,
        shooter_cx: Optional[float] = None,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Locate profile face on non-shooter region via diverse-tone YCrCb + geometric filters."""
        side_cfg = str(getattr(self.cal, "shooter_side", "left")).lower()
        if side_cfg == "left":
            x0, x1 = int(self.img_w * 0.50), int(self.img_w * 0.94)
        elif side_cfg == "right":
            x0, x1 = int(self.img_w * 0.06), int(self.img_w * 0.50)
        else:
            if shooter_cx is not None and shooter_cx <= self.img_w * 0.5:
                x0, x1 = int(self.img_w * 0.50), int(self.img_w * 0.94)
            else:
                x0, x1 = int(self.img_w * 0.06), int(self.img_w * 0.50)

        y0, y1 = int(self.img_h * 0.08), int(self.img_h * 0.62)
        roi = frame_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return None

        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        # Broad YCrCb skin-tone range covering diverse skin tones and dimmer lighting
        mask = cv2.inRange(ycrcb, (25, 132, 76), (250, 180, 130))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        max_area = float(self.img_w * self.img_h) * 0.18
        min_bh = max(42.0, self.img_h * 0.08)
        max_bh = self.img_h * 0.55

        best_score = -1.0
        best_box: Optional[Tuple[int, int, int, int]] = None
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if area < 900.0 or area > max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh < min_bh or bh > max_bh or bw < 28:
                continue
            aspect = float(bw) / max(float(bh), 1.0)
            if aspect < 0.45 or aspect > 1.35:
                continue
            cx = float(x0 + bx + bw * 0.5)
            if shooter_cx is not None and abs(cx - shooter_cx) < self.img_w * 0.18:
                continue
            # Prefer compact, face-proportioned contours
            aspect_penalty = abs(aspect - 0.78)
            score = area * (1.0 - min(0.6, aspect_penalty * 0.7))
            if score > best_score:
                best_score = score
                best_box = (bx, by, bw, bh)

        if best_box is None:
            return None
        bx, by, bw, bh = best_box
        cx = float(x0 + bx + bw * 0.5)
        cy = float(y0 + by + min(bh, 220) * 0.48)
        return (
            cx,
            cy,
            clamp(float(bw) * 1.15, 110.0, 175.0),
            clamp(float(bh) * 1.10, 145.0, 215.0),
        )

    def _refresh_template(self, cx: float, cy: float, bw: float, bh: float) -> None:
        tw = int(clamp(bw * 0.65, 36.0, 130.0))
        th = int(clamp(bh * 0.65, 44.0, 150.0))
        x0, y0, x1, y1 = clamp_roi(
            int(cx - tw * 0.5),
            int(cy - th * 0.5),
            int(cx + tw * 0.5),
            int(cy + th * 0.5),
            self.img_w,
            self.img_h,
        )
        if (x1 - x0) >= 24 and (y1 - y0) >= 24:
            patch = self._gray_curr[y0:y1, x0:x1]
            if float(np.std(patch)) >= 4.0:
                self._target_tpl = patch.copy()

    def _track_target_fallback(self, can_use_flow: bool) -> Tuple[Tuple[float, float, float, float], str]:
        """Track profile target across FaceMesh dropouts using FB-checked LK optical flow + template."""
        cx, cy, bw, bh = self._target_box
        if not can_use_flow or not self._has_prev_gray:
            return self._target_box, "prior"

        # 1. Forward-Backward Pyramidal Lucas-Kanade Optical Flow inside target ROI
        rx0, ry0, rx1, ry1 = clamp_roi(
            int(cx - bw * 0.45),
            int(cy - bh * 0.45),
            int(cx + bw * 0.45),
            int(cy + bh * 0.45),
            self.img_w,
            self.img_h,
        )
        flow_dx, flow_dy, flow_ok = 0.0, 0.0, False
        if (rx1 - rx0) >= 20 and (ry1 - ry0) >= 20:
            gx = np.linspace(rx0 + 4, rx1 - 4, 6, dtype=np.float32)
            gy = np.linspace(ry0 + 4, ry1 - 4, 6, dtype=np.float32)
            p0 = np.array(np.meshgrid(gx, gy), dtype=np.float32).T.reshape(-1, 1, 2)
            lk_params = dict(
                winSize=(19, 19),
                maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
            )
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._gray_prev, self._gray_curr, p0, None, **lk_params)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(self._gray_curr, self._gray_prev, p1, None, **lk_params)
            if p1 is not None and p0r is not None:
                fb_err = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
                valid = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 1.8)
                if int(np.count_nonzero(valid)) >= 6:
                    disp = (p1 - p0).reshape(-1, 2)[valid]
                    flow_dx = float(np.median(disp[:, 0]))
                    flow_dy = float(np.median(disp[:, 1]))
                    if math.isfinite(flow_dx) and math.isfinite(flow_dy) and math.hypot(flow_dx, flow_dy) < 42.0:
                        flow_ok = True

        # 2. Normalized cross-correlation template matching around predicted target center
        tpl_cx, tpl_cy, tpl_ok = cx, cy, False
        if self._target_tpl is not None:
            th, tw = self._target_tpl.shape[:2]
            margin = 36
            sx0, sy0, sx1, sy1 = clamp_roi(
                int(cx + flow_dx - tw * 0.5 - margin),
                int(cy + flow_dy - th * 0.5 - margin),
                int(cx + flow_dx + tw * 0.5 + margin),
                int(cy + flow_dy + th * 0.5 + margin),
                self.img_w,
                self.img_h,
            )
            search = self._gray_curr[sy0:sy1, sx0:sx1]
            if search.shape[0] > th + 2 and search.shape[1] > tw + 2 and float(np.std(search)) >= 4.0:
                res = cv2.matchTemplate(search, self._target_tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if math.isfinite(max_val) and max_val >= 0.58:
                    tpl_cx = float(sx0 + max_loc[0] + tw * 0.5)
                    tpl_cy = float(sy0 + max_loc[1] + th * 0.5)
                    tpl_ok = True

        if flow_ok and tpl_ok:
            new_cx = 0.55 * (cx + flow_dx) + 0.45 * tpl_cx
            new_cy = 0.55 * (cy + flow_dy) + 0.45 * tpl_cy
            src = "flow+tpl"
        elif flow_ok:
            new_cx, new_cy = cx + flow_dx, cy + flow_dy
            src = "flow"
        elif tpl_ok:
            new_cx, new_cy = tpl_cx, tpl_cy
            src = "tpl"
        else:
            new_cx = cx + self._target_vel[0] * 0.65
            new_cy = cy + self._target_vel[1] * 0.65
            src = "hold"

        side_cfg = str(getattr(self.cal, "shooter_side", "left")).lower()
        if side_cfg == "left":
            new_cx = clamp(new_cx, self.img_w * 0.48, self.img_w * 0.92)
        elif side_cfg == "right":
            new_cx = clamp(new_cx, self.img_w * 0.08, self.img_w * 0.52)
        else:
            new_cx = clamp(new_cx, self.img_w * 0.08, self.img_w * 0.92)
        new_cy = clamp(new_cy, self.img_h * 0.12, self.img_h * 0.65)

        self._target_vel = (
            0.5 * self._target_vel[0] + 0.5 * (new_cx - cx),
            0.5 * self._target_vel[1] + 0.5 * (new_cy - cy),
        )
        return (new_cx, new_cy, bw, bh), src

    def _select_shooter_and_targets(
        self,
        faces: Sequence[Any],
        cfg_cast_mode: str,
    ) -> Tuple[Optional[Any], List[Any]]:
        """Partition detected faces into (shooter, other_target_faces)."""
        ordered = sorted(faces, key=lambda f: float(getattr(f, "cx", 0.0)))
        if not ordered:
            return None, []

        side_cfg = str(getattr(self.cal, "shooter_side", "left")).lower()

        if len(ordered) == 1:
            f0 = ordered[0]
            if cfg_cast_mode == "solo" or side_cfg == "auto":
                return f0, []
            if (side_cfg == "left" and float(f0.cx) < self.img_w * 0.58) or (
                side_cfg == "right" and float(f0.cx) > self.img_w * 0.42
            ):
                return f0, []
            return None, [f0]

        if side_cfg == "auto":
            def _score_face(f: Any) -> float:
                bw = float(getattr(f, "bw", 80.0))
                bh = float(getattr(f, "bh", 100.0))
                conf = float(getattr(f, "confidence", 0.7))
                yaw = abs(float(getattr(f, "yaw_deg", 0.0)))
                area_score = math.sqrt(max(bw * bh, 1.0))
                front_score = 1.0 - 0.35 * min(yaw / 60.0, 1.0)
                cont_bonus = 1.0
                if self._last_shooter_cx is not None:
                    d = abs(float(getattr(f, "cx", 0.0)) - self._last_shooter_cx)
                    if d < self.img_w * 0.14:
                        cont_bonus = 1.18
                return area_score * (0.4 + 0.6 * conf) * front_score * cont_bonus

            shooter = max(ordered, key=_score_face)
            others = [f for f in ordered if f is not shooter]
            return shooter, others

        if side_cfg == "left":
            return ordered[0], ordered[1:]
        return ordered[-1], ordered[:-1]

    def _raycast_targets(
        self,
        mid_eye: Tuple[float, float],
        shooter_cx: float,
        yaw_deg: float,
        pitch_deg: float,
        gp: Optional[Tuple[float, float]],
        inout: float,
        targets: Sequence[Dict[str, Any]],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Classify raw state by raycasting against all targets (earliest positive `t` wins)."""
        if abs(yaw_deg) <= self.cal.camera_yaw_cone_deg and abs(pitch_deg) <= self.cal.camera_pitch_cone_deg:
            return STATE_CAMERA, None

        if not targets:
            if pitch_deg <= self.cal.down_pitch_thresh_deg:
                return STATE_DOWN, None
            if yaw_deg < -self.cal.camera_yaw_cone_deg:
                return STATE_OFF_LEFT, None
            if yaw_deg > self.cal.camera_yaw_cone_deg:
                return STATE_OFF_RIGHT, None
            return STATE_PASSING, None

        ray_dir = ray_direction_2d(yaw_deg, pitch_deg)

        best_face_hit: Optional[Tuple[float, Dict[str, Any]]] = None
        best_body_hit: Optional[Tuple[float, Dict[str, Any]]] = None
        looking_toward_any = False

        for tgt in targets:
            tcx = float(tgt["cx"])
            tcy = float(tgt["cy"])
            tbw = float(tgt["bw"])
            tbh = float(tgt["bh"])

            target_on_right = tcx >= shooter_cx
            looking_toward = (
                (yaw_deg > self.cal.camera_yaw_cone_deg)
                if target_on_right
                else (yaw_deg < -self.cal.camera_yaw_cone_deg)
            )
            if not looking_toward:
                continue
            looking_toward_any = True

            face_cy = tcy + tbh * self.cal.face_offset_y_ratio
            face_rx = tbw * self.cal.face_ellipse_scale_x
            face_ry = tbh * self.cal.face_ellipse_scale_y

            body_cy = tcy + tbh * self.cal.body_offset_y_ratio
            body_rx = tbw * self.cal.body_ellipse_scale_x
            body_ry = tbh * self.cal.body_ellipse_scale_y

            # Optional 2D gaze-point hit (only if ray points toward target side)
            if gp is not None and inout >= 0.45:
                d_eye = math.hypot(tcx - mid_eye[0], face_cy - mid_eye[1])
                if math.hypot((gp[0] - tcx) / max(face_rx, 1.0), (gp[1] - face_cy) / max(face_ry, 1.0)) <= 1.05:
                    if best_face_hit is None or d_eye < best_face_hit[0]:
                        best_face_hit = (d_eye, tgt)
                elif math.hypot((gp[0] - tcx) / max(body_rx, 1.0), (gp[1] - body_cy) / max(body_ry, 1.0)) <= 1.05:
                    if best_body_hit is None or d_eye < best_body_hit[0]:
                        best_body_hit = (d_eye, tgt)

            f_hit = ray_ellipse_intersection(mid_eye, ray_dir, (tcx, face_cy), face_rx, face_ry)
            if f_hit is not None:
                t_val = float(f_hit[2])
                if best_face_hit is None or t_val < best_face_hit[0]:
                    best_face_hit = (t_val, tgt)
                continue

            b_hit = ray_ellipse_intersection(mid_eye, ray_dir, (tcx, body_cy), body_rx, body_ry)
            if b_hit is not None:
                t_val = float(b_hit[2])
                if best_body_hit is None or t_val < best_body_hit[0]:
                    best_body_hit = (t_val, tgt)

        if best_face_hit is not None:
            return STATE_HIT_FACE, best_face_hit[1]
        if best_body_hit is not None:
            return STATE_HIT_BODY, best_body_hit[1]

        if looking_toward_any:
            if pitch_deg <= self.cal.down_pitch_thresh_deg:
                return STATE_DOWN, None
            return STATE_PASSING, None

        if pitch_deg <= self.cal.down_pitch_thresh_deg:
            return STATE_DOWN, None
        return (STATE_OFF_LEFT if yaw_deg < 0.0 else STATE_OFF_RIGHT), None

    def _classify_raw_state(
        self,
        mid_eye: Tuple[float, float],
        yaw_deg: float,
        pitch_deg: float,
        gp: Optional[Tuple[float, float]],
        inout: float,
        tbox: Tuple[float, float, float, float],
    ) -> str:
        """Backward-compatible single-target classifier wrapper."""
        shooter_cx = mid_eye[0]
        tgt = {"label": "SUBJ B", "cx": tbox[0], "cy": tbox[1], "bw": tbox[2], "bh": tbox[3]}
        state, _ = self._raycast_targets(mid_eye, shooter_cx, yaw_deg, pitch_deg, gp, inout, [tgt])
        return state

    def _apply_hysteresis(self, raw_state: str, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> str:
        if self._committed_state is None:
            self._committed_state = raw_state
            return raw_state
        if raw_state == self._committed_state:
            self._candidate_state = None
            self._candidate_streak = 0
            return self._committed_state
        # Fast-saccade immediate release: never hold CAMERA viewfinder ring when gaze exits cone
        if self._committed_state == STATE_CAMERA and (
            abs(yaw_deg) > self.cal.camera_yaw_cone_deg + 6.5
            or abs(pitch_deg) > self.cal.camera_pitch_cone_deg + 6.5
        ):
            self._committed_state = raw_state
            self._candidate_state = None
            self._candidate_streak = 0
            return self._committed_state
        if raw_state == self._candidate_state:
            self._candidate_streak += 1
        else:
            self._candidate_state = raw_state
            self._candidate_streak = 1

        if self._candidate_streak >= max(1, self.cal.hysteresis_frames):
            self._committed_state = raw_state
            self._candidate_state = None
            self._candidate_streak = 0
        return self._committed_state

    def _compute_analytic_endpoint(
        self,
        state: str,
        mid_eye: Tuple[float, float],
        yaw_deg: float,
        pitch_deg: float,
        gp: Optional[Tuple[float, float]],
        inout: float,
        tbox: Tuple[float, float, float, float],
    ) -> Tuple[float, float]:
        """Compute ray endpoint directly from committed state with zero filter lag."""
        ray_dir = ray_direction_2d(yaw_deg, pitch_deg)
        tcx, tcy, tbw, tbh = tbox

        if state == STATE_CAMERA:
            cam_len = clamp(46.0 + 0.9 * math.hypot(yaw_deg, pitch_deg), 46.0, 66.0)
            return (
                clamp(mid_eye[0] + ray_dir[0] * cam_len, 0.0, float(self.img_w - 1)),
                clamp(mid_eye[1] + ray_dir[1] * cam_len, 0.0, float(self.img_h - 1)),
            )

        if state == STATE_HIT_FACE:
            face_center = (tcx, tcy + tbh * self.cal.face_offset_y_ratio)
            rx = tbw * self.cal.face_ellipse_scale_x
            ry = tbh * self.cal.face_ellipse_scale_y
            if gp is not None and inout >= 0.45:
                return nearest_point_on_ellipse(gp, face_center, rx, ry)
            hit = ray_ellipse_intersection(mid_eye, ray_dir, face_center, rx, ry)
            if hit is not None:
                return (hit[0], hit[1])
            proj_t = max(40.0, abs(face_center[0] - mid_eye[0]))
            proj = (mid_eye[0] + ray_dir[0] * proj_t, mid_eye[1] + ray_dir[1] * proj_t)
            return nearest_point_on_ellipse(proj, face_center, rx, ry)

        if state == STATE_HIT_BODY:
            body_center = (tcx, tcy + tbh * self.cal.body_offset_y_ratio)
            rx = tbw * self.cal.body_ellipse_scale_x
            ry = tbh * self.cal.body_ellipse_scale_y
            if gp is not None and inout >= 0.45:
                return nearest_point_on_ellipse(gp, body_center, rx, ry)
            hit = ray_ellipse_intersection(mid_eye, ray_dir, body_center, rx, ry)
            if hit is not None:
                return (hit[0], hit[1])
            proj_t = max(40.0, abs(body_center[0] - mid_eye[0]))
            proj = (mid_eye[0] + ray_dir[0] * proj_t, mid_eye[1] + ray_dir[1] * proj_t)
            return nearest_point_on_ellipse(proj, body_center, rx, ry)

        return ray_to_frame_border(mid_eye, ray_dir, self.img_w, self.img_h)

    def _filter_live_faces(self, faces: Sequence[Any], can_use_flow: bool) -> List[Any]:
        """Reject static printed posters / lower-edge props while preserving real listening people."""
        if not faces:
            return []
        if not can_use_flow:
            return list(faces)

        global_mad = float(np.mean(cv2.absdiff(self._thumb_curr, self._thumb_prev)))
        camera_panning = global_mad >= 6.0

        live: List[Any] = []
        active_buckets = set()
        for f in faces:
            cx = float(getattr(f, "cx", 0.0))
            cy = float(getattr(f, "cy", 0.0))
            bw = max(float(getattr(f, "bw", 80.0)), 16.0)
            bh = max(float(getattr(f, "bh", 100.0)), 16.0)

            x0, y0, x1, y1 = clamp_roi(
                int(cx - bw * 0.42),
                int(cy - bh * 0.42),
                int(cx + bw * 0.42),
                int(cy + bh * 0.42),
                self.img_w,
                self.img_h,
            )
            if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                roi_mad = float(np.mean(cv2.absdiff(self._gray_curr[y0:y1, x0:x1], self._gray_prev[y0:y1, x0:x1])))
            else:
                roi_mad = 2.0

            bk = (int(cx // 40), int(cy // 40))
            active_buckets.add(bk)
            hist = self._face_hist.setdefault(bk, [])
            hist.append((cx, cy, roi_mad))
            if len(hist) > 12:
                del hist[0]

            if not camera_panning:
                # Rule A: Lower-edge static poster / prop face
                if cy > self.img_h * 0.64 and roi_mad < 1.15:
                    continue
                # Rule B: Long-term completely motionless printed face (stricter in upper real-person zone)
                if len(hist) >= 8:
                    xs = [h[0] for h in hist]
                    ys = [h[1] for h in hist]
                    ms = [h[2] for h in hist]
                    pos_std = math.hypot(float(np.std(xs)), float(np.std(ys)))
                    mean_mad = float(np.mean(ms))
                    if cy < self.img_h * 0.58:
                        if len(hist) >= 10 and pos_std < 0.45 and mean_mad < 0.60:
                            continue
                    else:
                        if pos_std < 0.60 and mean_mad < 0.85:
                            continue

            live.append(f)

        # Prune stale buckets to keep memory bounded O(1)
        if len(self._face_hist) > 24:
            for k in list(self._face_hist.keys()):
                if k not in active_buckets:
                    del self._face_hist[k]

        return live

    def update(
        self,
        frame_idx: int,
        frame_bgr: np.ndarray,
        faces: Sequence[Any],
    ) -> Eye2LaserFrameDecision:
        time_s = float(frame_idx) / self.fps
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY, dst=self._gray_curr)
        cv2.resize(self._gray_curr, (32, 18), dst=self._thumb_curr, interpolation=cv2.INTER_AREA)

        # 1. Scene-cut detection & immediate 1-frame reset
        is_scene_cut = self._detect_scene_cut(faces)
        if is_scene_cut:
            self._reset_temporal_state()

        can_use_flow = self._has_prev_gray and (not is_scene_cut)

        # 1b. Filter out static printed posters / lower-edge props
        live_faces = self._filter_live_faces(faces, can_use_flow)

        cfg_cast_mode = str(getattr(self.cal, "cast_mode", "auto")).lower()
        shooter, other_faces = self._select_shooter_and_targets(live_faces, cfg_cast_mode)
        shooter_cx_hint = float(shooter.cx) if shooter is not None else self._last_shooter_cx

        # 2. Determine active cast mode & build target list
        targets_info: List[Dict[str, Any]] = []
        if cfg_cast_mode == "solo":
            effective_cast_mode = "solo"
            tgt_src = "none"
        elif len(other_faces) >= 2:
            effective_cast_mode = "multi"
            other_sorted = sorted(other_faces, key=lambda f: float(getattr(f, "cx", 0.0)))
            for idx, f in enumerate(other_sorted):
                label = f"SUBJ {chr(ord('B') + idx)}"
                targets_info.append(
                    {
                        "label": label,
                        "cx": float(f.cx),
                        "cy": float(f.cy),
                        "bw": clamp(float(f.bw), 80.0, 200.0),
                        "bh": clamp(float(f.bh), 100.0, 250.0),
                        "depth_m": float(getattr(f, "depth_m", 1.05)),
                        "source": "det",
                    }
                )
            self._target_det_seen_count += 1
            tgt_src = "det"
            # Keep primary template warm from first other face
            self._refresh_template(
                targets_info[0]["cx"],
                targets_info[0]["cy"],
                targets_info[0]["bw"],
                targets_info[0]["bh"],
            )
            self._target_initialized = True
        elif len(other_faces) == 1:
            effective_cast_mode = "duo"
            f_t = other_faces[0]
            raw_tbox = (
                float(f_t.cx),
                float(f_t.cy),
                clamp(float(f_t.bw), 100.0, 195.0),
                clamp(float(f_t.bh), 130.0, 240.0),
            )
            self._target_initialized = True
            self._target_det_seen_count += 1
            self._refresh_template(*raw_tbox)
            tgt_src = "det"
            tgt_depth_raw = float(getattr(f_t, "depth_m", 1.05))
            scx, scy = self._f_tgt_center((raw_tbox[0], raw_tbox[1]), time_s)
            sbw, sbh = self._f_tgt_size((raw_tbox[2], raw_tbox[3]), time_s)
            self._target_box = (scx, scy, sbw, sbh)
            tgt_depth = self._target_depth_ema(tgt_depth_raw)
            targets_info.append(
                {
                    "label": "SUBJ B",
                    "cx": scx,
                    "cy": scy,
                    "bw": sbw,
                    "bh": sbh,
                    "depth_m": tgt_depth,
                    "source": tgt_src,
                }
            )
        else:
            # No secondary FaceMesh face detected on this frame
            if cfg_cast_mode == "duo" or self.cal.target_prior_box is not None or self._target_det_seen_count > 0:
                effective_cast_mode = "duo"
                if not self._target_initialized:
                    skin_box = self._detect_skin_prior(frame_bgr, shooter_cx_hint)
                    if skin_box is not None:
                        self._target_box = skin_box
                        self._target_initialized = True
                        self._skin_seen_count += 1
                        self._refresh_template(*skin_box)
                        raw_tbox, tgt_src = skin_box, "skin"
                    else:
                        raw_tbox, tgt_src = self._target_box, "prior"
                else:
                    raw_tbox, tgt_src = self._track_target_fallback(can_use_flow)
                    if self._target_tpl is None:
                        self._refresh_template(*raw_tbox)
                tgt_depth_raw = self._target_depth_ema.value if self._target_depth_ema.value is not None else 1.05
                scx, scy = self._f_tgt_center((raw_tbox[0], raw_tbox[1]), time_s)
                sbw, sbh = self._f_tgt_size((raw_tbox[2], raw_tbox[3]), time_s)
                self._target_box = (scx, scy, sbw, sbh)
                tgt_depth = self._target_depth_ema(tgt_depth_raw)
                targets_info.append(
                    {
                        "label": "SUBJ B",
                        "cx": scx,
                        "cy": scy,
                        "bw": sbw,
                        "bh": sbh,
                        "depth_m": tgt_depth,
                        "source": tgt_src,
                    }
                )
            else:
                # Auto mode with zero prior secondary faces: only promote if diverse skin contour exists
                skin_box = self._detect_skin_prior(frame_bgr, shooter_cx_hint)
                if skin_box is not None:
                    self._skin_seen_count += 1
                    self._target_box = skin_box
                    self._target_initialized = True
                    self._refresh_template(*skin_box)
                    effective_cast_mode = "duo"
                    raw_tbox, tgt_src = skin_box, "skin"
                    tgt_depth_raw = self._target_depth_ema.value if self._target_depth_ema.value is not None else 1.05
                    scx, scy = self._f_tgt_center((raw_tbox[0], raw_tbox[1]), time_s)
                    sbw, sbh = self._f_tgt_size((raw_tbox[2], raw_tbox[3]), time_s)
                    self._target_box = (scx, scy, sbw, sbh)
                    tgt_depth = self._target_depth_ema(tgt_depth_raw)
                    targets_info.append(
                        {
                            "label": "SUBJ B",
                            "cx": scx,
                            "cy": scy,
                            "bw": sbw,
                            "bh": sbh,
                            "depth_m": tgt_depth,
                            "source": tgt_src,
                        }
                    )
                else:
                    effective_cast_mode = "solo"
                    tgt_src = "none"

        # Swap grayscale & thumbnail ping-pong buffers without allocating
        self._gray_prev, self._gray_curr = self._gray_curr, self._gray_prev
        self._thumb_prev, self._thumb_curr = self._thumb_curr, self._thumb_prev
        self._has_prev_gray = True

        if shooter is None:
            self._shooter_missing_streak += 1
            if self._last_shooter is not None and self._shooter_missing_streak <= self._max_shooter_hold_frames:
                shooter = self._last_shooter
            else:
                shooter = None
        else:
            self._shooter_missing_streak = 0
            self._last_shooter = shooter
            self._last_shooter_cx = float(shooter.cx)
            self._last_shooter_cy = float(shooter.cy)

        if shooter is None:
            if targets_info:
                t0 = targets_info[0]
                tcx, tcy, tbw, tbh, td = t0["cx"], t0["cy"], t0["bw"], t0["bh"], t0["depth_m"]
                active_label = t0["label"]
                extra_t = targets_info[1:]
            else:
                tcx, tcy, tbw, tbh, td = 0.0, 0.0, 0.0, 0.0, 1.05
                active_label = ""
                extra_t = []
            missing_status = (
                "PROFILE / OCCLUDED"
                if self._shooter_missing_streak > self._max_shooter_hold_frames
                else "ACQUIRING SUBJECT"
            )
            tot_att = self._att_hit_frames + self._att_cam_frames + self._att_off_frames
            if tot_att > 0:
                att_ratios = (
                    self._att_hit_frames / tot_att,
                    self._att_cam_frames / tot_att,
                    self._att_off_frames / tot_att,
                )
            else:
                att_ratios = (0.0, 0.0, 1.0)
            return _make_decision(
                frame_idx=frame_idx,
                time_s=time_s,
                valid=False,
                left_iris=(0.0, 0.0),
                right_iris=(0.0, 0.0),
                shooter_cx=float(self._last_shooter_cx or 0.0),
                shooter_cy=float(self._last_shooter_cy or 0.0),
                shooter_depth_m=float(self._shooter_depth_ema.value or 1.0),
                target_cx=tcx,
                target_cy=tcy,
                target_bw=tbw,
                target_bh=tbh,
                target_depth_m=td,
                target_source=tgt_src,
                yaw_deg=0.0,
                pitch_deg=0.0,
                end_pt=(tcx, tcy),
                state=STATE_CAMERA,
                status_label=missing_status,
                is_hit=False,
                dist_m=1.0,
                eye_box=(0, 0, 0, 0),
                cast_mode=effective_cast_mode,
                active_target_label=active_label,
                extra_targets=extra_t,
                is_scene_cut=is_scene_cut,
                roll_deg=float(self._roll_ema.value or 0.0),
                glint_ratio=0.0,
                angular_vel_deg_s=0.0,
                lock_dwell_s=0.0,
                attention_ratios=att_ratios,
                yaw_spectrum_30=tuple(0.0 for _ in range(30)),
            )

        pupil_info = getattr(shooter, "pupil", None)
        is_blink = bool(getattr(pupil_info, "is_blink", False)) if pupil_info is not None else False
        mean_ear = float(getattr(pupil_info, "mean_ear", 0.30)) if pupil_info is not None else 0.30
        sub_shift = float(getattr(pupil_info, "subpixel_shift_px", 0.0)) if pupil_info is not None else 0.0
        raw_roll = float(getattr(pupil_info, "roll_deg", 0.0)) if pupil_info is not None else 0.0
        roll_deg = self._roll_ema(raw_roll)
        glint_ratio = clamp(float(getattr(pupil_info, "glint_ratio", 0.0)) if pupil_info is not None else 0.0, 0.0, 1.0)

        # Blink-hold stabilization: prevent downward eyelid closure from causing pitch dips
        if is_blink and frame_idx > 0 and not is_scene_cut:
            raw_yaw = self._held_yaw
            raw_pitch = self._held_pitch
        else:
            raw_yaw = float(shooter.yaw_deg)
            raw_pitch = float(shooter.pitch_deg)

        clamped_yaw = self._slew_yaw(raw_yaw)
        clamped_pitch = self._slew_pitch(raw_pitch)
        smooth_yaw = self._f_yaw(clamped_yaw, time_s)
        smooth_pitch = self._f_pitch(clamped_pitch, time_s)

        if self._prev_smooth_yaw is not None and self._prev_smooth_pitch is not None and not is_scene_cut:
            angular_vel_deg_s = math.hypot(smooth_yaw - self._prev_smooth_yaw, smooth_pitch - self._prev_smooth_pitch) * self.fps
        else:
            angular_vel_deg_s = 0.0
        self._prev_smooth_yaw = smooth_yaw
        self._prev_smooth_pitch = smooth_pitch

        if not is_blink or is_scene_cut:
            self._held_yaw = smooth_yaw
            self._held_pitch = smooth_pitch

        l_pt = self._f_left_pupil(tuple(shooter.left_iris), time_s)
        r_pt = self._f_right_pupil(tuple(shooter.right_iris), time_s)
        mid_eye = (0.5 * (l_pt[0] + r_pt[0]), 0.5 * (l_pt[1] + r_pt[1]))
        sh_depth = self._shooter_depth_ema(float(getattr(shooter, "depth_m", 1.0)))

        gp = getattr(shooter, "gaze_point_2d", None)
        inout = float(getattr(shooter, "inout_score", 0.0))

        # 3. Raycast against active targets (empty list in solo mode -> never hits!)
        raw_state, hit_target = self._raycast_targets(
            mid_eye,
            float(shooter.cx),
            smooth_yaw,
            smooth_pitch,
            gp,
            inout,
            targets_info if effective_cast_mode != "solo" else [],
        )
        state = self._apply_hysteresis(raw_state, smooth_yaw, smooth_pitch)
        is_hit = (state in (STATE_HIT_FACE, STATE_HIT_BODY)) and (effective_cast_mode != "solo") and bool(targets_info)

        # Update dwell timer & cumulative take attention ratios
        if is_hit:
            self._lock_dwell_s += 1.0 / self.fps
            self._att_hit_frames += 1
        else:
            self._lock_dwell_s = 0.0
            if state == STATE_CAMERA:
                self._att_cam_frames += 1
            else:
                self._att_off_frames += 1
        tot_att = max(1, self._att_hit_frames + self._att_cam_frames + self._att_off_frames)
        attention_ratios = (
            self._att_hit_frames / tot_att,
            self._att_cam_frames / tot_att,
            self._att_off_frames / tot_att,
        )

        # 30-bar neural yaw spectrum (Gaussian fallback centered at smooth_yaw if absent)
        raw_spec = getattr(shooter, "yaw_spectrum_30", ())
        if raw_spec is not None and len(raw_spec) == 30:
            s_vals = [max(0.0, float(v)) for v in raw_spec]
            s_max = max(s_vals) if max(s_vals) > 1e-6 else 1.0
            yaw_spectrum_30 = tuple(clamp(v / s_max, 0.0, 1.0) for v in s_vals)
        else:
            sigma = 11.5
            yaw_spectrum_30 = tuple(
                clamp(math.exp(-0.5 * (((-90.0 + (i + 0.5) * 6.0) - smooth_yaw) / sigma) ** 2), 0.0, 1.0)
                for i in range(30)
            )

        if effective_cast_mode == "solo" or not targets_info:
            active_target = None
            active_label = ""
            extra_targets: List[Dict[str, Any]] = []
            scx, scy, sbw, sbh, tgt_depth = 0.0, 0.0, 0.0, 0.0, sh_depth
            end_pt = self._compute_analytic_endpoint(
                state, mid_eye, smooth_yaw, smooth_pitch, gp, inout, (0.0, 0.0, 0.0, 0.0)
            )
        else:
            if hit_target is not None:
                active_target = hit_target
                self._active_target_label = hit_target["label"]
            else:
                active_target = next(
                    (t for t in targets_info if t["label"] == self._active_target_label),
                    targets_info[0],
                )
            active_label = active_target["label"]
            scx = float(active_target["cx"])
            scy = float(active_target["cy"])
            sbw = float(active_target["bw"])
            sbh = float(active_target["bh"])
            tgt_depth = float(active_target["depth_m"])
            tgt_src = str(active_target["source"])
            extra_targets = [t for t in targets_info if t["label"] != active_label]
            end_pt = self._compute_analytic_endpoint(
                state, mid_eye, smooth_yaw, smooth_pitch, gp, inout, (scx, scy, sbw, sbh)
            )

        # True 3D metric distance consistent with Top-Down 3D (X-Z) radar
        mean_d = 0.5 * (sh_depth + tgt_depth)
        ref_x = scx if is_hit else end_pt[0]
        ref_y = scy if is_hit else end_pt[1]
        dx_m = (abs(ref_x - float(shooter.cx)) / max(float(self.img_w), 1.0)) * 1.15 * mean_d
        dy_m = (abs(ref_y - mid_eye[1]) / max(float(self.img_w) * 0.92, 1.0)) * mean_d
        dz_m = (tgt_depth - sh_depth) if is_hit else 0.0
        dist_m = clamp(math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m), 0.32, 3.20)

        return _make_decision(
            frame_idx=frame_idx,
            time_s=time_s,
            valid=True,
            left_iris=l_pt,
            right_iris=r_pt,
            shooter_cx=float(shooter.cx),
            shooter_cy=float(shooter.cy),
            shooter_depth_m=sh_depth,
            target_cx=scx,
            target_cy=scy,
            target_bw=sbw,
            target_bh=sbh,
            target_depth_m=tgt_depth,
            target_source=tgt_src,
            yaw_deg=smooth_yaw,
            pitch_deg=smooth_pitch,
            end_pt=end_pt,
            state=state,
            status_label=STATUS_LABELS.get(state, state),
            is_hit=is_hit,
            dist_m=dist_m,
            eye_box=tuple(shooter.eye_box),
            mean_ear=mean_ear,
            is_blink=is_blink,
            subpixel_shift_px=sub_shift,
            cast_mode=effective_cast_mode,
            active_target_label=active_label,
            extra_targets=extra_targets,
            is_scene_cut=is_scene_cut,
            roll_deg=roll_deg,
            glint_ratio=glint_ratio,
            angular_vel_deg_s=angular_vel_deg_s,
            lock_dwell_s=self._lock_dwell_s,
            attention_ratios=attention_ratios,
            yaw_spectrum_30=yaw_spectrum_30,
        )
