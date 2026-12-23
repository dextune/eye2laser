#!/usr/bin/env python3
"""EYE2LASER shared architecture core: schemas, filters, 2D/3D ray geometry, and memory pools.

All EYE2LASER modules import shared types, filters, and memory utilities from this single
source of truth to eliminate duplicate state definitions, redundant geometry code, and
per-frame full-canvas buffer allocations.

Viewer-perspective coordinate convention:
    - Image coordinates: +X = screen right, +Y = screen down
    - yaw_deg   > 0: looking screen RIGHT
    - yaw_deg   < 0: looking screen LEFT
    - yaw_deg  ~= 0: looking straight at camera lens
    - pitch_deg > 0: looking UP   (dy < 0)
    - pitch_deg < 0: looking DOWN (dy > 0)
"""

from __future__ import annotations

import json
import math
import os
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

EYE2LASER_VERSION = "1.0.0"
EYE2LASER_MODEL_ENV = "EYE2LASER_MODEL_DIR"
EYE2LASER_DEFAULT_MODEL = "mobileone_s0_gaze.onnx"
EYE2LASER_MODEL_URL_BASE = "https://github.com/yakhyo/gaze-estimation/releases/download/weights"
EYE2LASER_HTTP_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

# Canonical gaze states
STATE_HIT_FACE = "HIT_FACE"
STATE_HIT_BODY = "HIT_BODY"
STATE_CAMERA = "CAMERA"
STATE_OFF_LEFT = "OFF_LEFT"
STATE_OFF_RIGHT = "OFF_RIGHT"
STATE_DOWN = "DOWN"
STATE_PASSING = "PASSING"
STATE_SOLO_FREE = "SOLO_FREE"

ALL_EYE2LASER_STATES = (
    STATE_HIT_FACE,
    STATE_HIT_BODY,
    STATE_CAMERA,
    STATE_OFF_LEFT,
    STATE_OFF_RIGHT,
    STATE_DOWN,
    STATE_PASSING,
)

STATUS_LABELS: Dict[str, str] = {
    STATE_HIT_FACE: "INTERSECTS TARGET FACE",
    STATE_HIT_BODY: "INTERSECTS UPPER BODY",
    STATE_CAMERA: "DIRECT CAMERA GAZE",
    STATE_OFF_LEFT: "OFF-CAMERA LEFT",
    STATE_OFF_RIGHT: "OFF-CAMERA RIGHT",
    STATE_DOWN: "DOWN / LOOKING AWAY",
    STATE_PASSING: "PASSING IN FRONT OF TARGET",
    STATE_SOLO_FREE: "FREE GAZE (SOLO)",
}

DEFAULT_TACTICAL_WIDGETS: Tuple[str, ...] = (
    "telemetry",
    "radar",
    "eye_pip",
    "ocular_gyro",
    "kinematic_wave",
    "dwell_spectrum",
)

HUD_PRESETS: Dict[str, Tuple[str, ...]] = {
    "tactical": DEFAULT_TACTICAL_WIDGETS,
    "classic": ("telemetry", "radar", "eye_pip"),
    "minimal": ("telemetry",),
    "clean": (),
}


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


# ---------------------------------------------------------------------------
# Unified Data Schemas
# ---------------------------------------------------------------------------


@dataclass
class Eye2LaserCalibration:
    """Inspectable, JSON-serializable calibration parameters controlled by agent or CLI."""

    shooter_side: str = "left"
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    iris_micro_gain: float = 0.32
    camera_yaw_cone_deg: float = 13.0
    camera_pitch_cone_deg: float = 14.0
    down_pitch_thresh_deg: float = -13.5
    max_angle_step_deg: float = 11.5
    blink_ear_threshold: float = 0.175
    face_ellipse_scale_x: float = 0.50
    face_ellipse_scale_y: float = 0.48
    face_offset_y_ratio: float = 0.0
    body_ellipse_scale_x: float = 0.92
    body_ellipse_scale_y: float = 0.95
    body_offset_y_ratio: float = 1.05
    hysteresis_frames: int = 3
    depth_ema_alpha: float = 0.15
    target_prior_box: Optional[Tuple[float, float, float, float]] = None
    notes: str = "Default EYE2LASER calibration"
    cast_mode: str = "auto"
    enable_scene_cut_reset: bool = True
    scene_cut_luma_thresh: float = 26.0
    use_int8_onnx: bool = True
    hud_preset: str = "tactical"
    hud_widgets: Optional[Tuple[str, ...]] = None
    hud_enabled_extra: Tuple[str, ...] = ()
    hud_disabled_widgets: Tuple[str, ...] = ()

    def resolve_active_widgets(self) -> Tuple[str, ...]:
        """Resolve final ordered tuple of active HUD widgets from preset, overrides, extras, and disables."""
        if self.hud_widgets is not None:
            base = list(self.hud_widgets)
        else:
            base = list(HUD_PRESETS.get(self.hud_preset, DEFAULT_TACTICAL_WIDGETS))
        seen = set(base)
        for name in self.hud_enabled_extra:
            if name not in seen:
                base.append(name)
                seen.add(name)
        disabled = set(self.hud_disabled_widgets)
        return tuple(w for w in base if w not in disabled)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path | str) -> "Eye2LaserCalibration":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if allowed.get("target_prior_box") is not None:
            allowed["target_prior_box"] = tuple(float(x) for x in allowed["target_prior_box"])
        if allowed.get("hud_widgets") is not None:
            allowed["hud_widgets"] = tuple(str(x) for x in allowed["hud_widgets"])
        if allowed.get("hud_enabled_extra") is not None:
            allowed["hud_enabled_extra"] = tuple(str(x) for x in allowed["hud_enabled_extra"])
        if allowed.get("hud_disabled_widgets") is not None:
            allowed["hud_disabled_widgets"] = tuple(str(x) for x in allowed["hud_disabled_widgets"])
        return cls(**allowed)


@dataclass
class Eye2LaserPupilMetrics:
    """High-precision binocular pupil, iris circle, EAR blink, and micro-gaze measurements."""

    left_pupil: Tuple[float, float]
    right_pupil: Tuple[float, float]
    left_raw_iris: Tuple[float, float]
    right_raw_iris: Tuple[float, float]
    left_radius_px: float
    right_radius_px: float
    left_ear: float
    right_ear: float
    mean_ear: float
    is_blink: bool
    subpixel_shift_px: float
    pupil_contrast: float
    anatomical_yaw_deg: float
    anatomical_pitch_deg: float
    roll_deg: float
    glint_ratio: float = 0.0


@dataclass
class Eye2LaserFaceSample:
    """Per-face output produced by Eye2LaserGazeEstimator."""

    cx: float
    cy: float
    bw: float
    bh: float
    left_iris: Tuple[float, float]
    right_iris: Tuple[float, float]
    eye_box: Tuple[int, int, int, int]
    yaw_deg: float
    pitch_deg: float
    neural_yaw_deg: float
    neural_pitch_deg: float
    gaze_point_2d: Optional[Tuple[float, float]]
    inout_score: float
    depth_m: float
    confidence: float
    pupil: Eye2LaserPupilMetrics
    yaw_spectrum_30: Tuple[float, ...] = ()


@dataclass
class Eye2LaserFrameDecision:
    """Per-frame tracker decision consumed by Eye2LaserRenderer and telemetry writers."""

    frame_idx: int
    time_s: float
    valid: bool
    left_iris: Tuple[float, float]
    right_iris: Tuple[float, float]
    shooter_cx: float
    shooter_cy: float
    shooter_depth_m: float
    target_cx: float
    target_cy: float
    target_bw: float
    target_bh: float
    target_depth_m: float
    target_source: str
    yaw_deg: float
    pitch_deg: float
    end_pt: Tuple[float, float]
    state: str
    status_label: str
    is_hit: bool
    dist_m: float
    eye_box: Tuple[int, int, int, int]
    mean_ear: float = 0.30
    is_blink: bool = False
    subpixel_shift_px: float = 0.0
    cast_mode: str = "duo"
    active_target_label: str = "SUBJ B"
    extra_targets: Tuple[Dict[str, Any], ...] = ()
    is_scene_cut: bool = False
    roll_deg: float = 0.0
    glint_ratio: float = 0.0
    angular_vel_deg_s: float = 0.0
    lock_dwell_s: float = 0.0
    attention_ratios: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    yaw_spectrum_30: Tuple[float, ...] = ()


# ---------------------------------------------------------------------------
# Temporal Filters (Shared across gaze, tracking, and depth)
# ---------------------------------------------------------------------------


class OneEuroFilter1D:
    """Casiez et al. (CHI 2012) adaptive low-latency filter."""

    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x_prev", "_dx_prev", "_t_prev")

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = float(x)
            self._t_prev = float(t)
            return float(x)
        dt = max(float(t) - self._t_prev, 1e-3)
        self._t_prev = float(t)
        dx = (float(x) - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * float(x) + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class OneEuroFilter2D:
    """2D wrapper over paired OneEuroFilter1D instances."""

    __slots__ = ("fx", "fy")

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.08, d_cutoff: float = 1.0) -> None:
        self.fx = OneEuroFilter1D(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter1D(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, pt: Tuple[float, float], t: float) -> Tuple[float, float]:
        return (self.fx(pt[0], t), self.fy(pt[1], t))


class EMAFilter:
    """Simple exponential moving average with clean first-sample initialization."""

    __slots__ = ("alpha", "_val")

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = clamp(float(alpha), 1e-3, 1.0)
        self._val: Optional[float] = None

    def reset(self) -> None:
        self._val = None

    @property
    def value(self) -> Optional[float]:
        return self._val

    def __call__(self, x: float) -> float:
        if self._val is None:
            self._val = float(x)
        else:
            self._val = self.alpha * float(x) + (1.0 - self.alpha) * self._val
        return self._val


class SlewRateLimiter:
    """Bounds per-frame angular spikes before downstream filtering."""

    __slots__ = ("max_step", "_prev")

    def __init__(self, max_step: float = 11.5) -> None:
        self.max_step = float(max_step)
        self._prev: Optional[float] = None

    def reset(self) -> None:
        self._prev = None

    def __call__(self, x: float) -> float:
        if self._prev is None:
            self._prev = float(x)
            return self._prev
        delta = clamp(float(x) - self._prev, -self.max_step, self.max_step)
        self._prev += delta
        return self._prev


# ---------------------------------------------------------------------------
# Shared 2D/3D Ray Geometry
# ---------------------------------------------------------------------------


def ray_direction_2d(yaw_deg: float, pitch_deg: float) -> Tuple[float, float]:
    """Project viewer-space (yaw_deg, pitch_deg) into a unit 2D screen ray vector."""
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    dx = math.sin(yr) * math.cos(pr)
    dy = -math.sin(pr)
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0 if yaw_deg >= 0 else -1.0, 0.0)
    return (dx / norm, dy / norm)


def ray_ellipse_intersection(
    origin: Tuple[float, float],
    direction: Tuple[float, float],
    center: Tuple[float, float],
    rx: float,
    ry: float,
    min_t: float = 12.0,
) -> Optional[Tuple[float, float, float]]:
    """Return earliest positive intersection (hx, hy, t) of ray with axis-aligned ellipse."""
    rx_s = max(float(rx), 4.0)
    ry_s = max(float(ry), 4.0)
    ox = origin[0] - center[0]
    oy = origin[1] - center[1]
    dx, dy = direction
    a = (dx * dx) / (rx_s * rx_s) + (dy * dy) / (ry_s * ry_s)
    if a < 1e-9:
        return None
    b = 2.0 * ((ox * dx) / (rx_s * rx_s) + (oy * dy) / (ry_s * ry_s))
    c = (ox * ox) / (rx_s * rx_s) + (oy * oy) / (ry_s * ry_s) - 1.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    t = t1 if t1 >= min_t else (t2 if t2 >= min_t else None)
    if t is None:
        return None
    return (origin[0] + dx * t, origin[1] + dy * t, t)


def nearest_point_on_ellipse(
    pt: Tuple[float, float],
    center: Tuple[float, float],
    rx: float,
    ry: float,
) -> Tuple[float, float]:
    """Clamp or project a 2D point onto/inside an ellipse so reticles never float in empty space."""
    rx_s = max(float(rx), 4.0)
    ry_s = max(float(ry), 4.0)
    dx = pt[0] - center[0]
    dy = pt[1] - center[1]
    norm = math.hypot(dx / rx_s, dy / ry_s)
    if norm <= 1.0:
        return pt
    return (center[0] + dx / norm, center[1] + dy / norm)


def ray_to_frame_border(
    origin: Tuple[float, float],
    direction: Tuple[float, float],
    img_w: int,
    img_h: int,
) -> Tuple[float, float]:
    """Project a 2D ray cleanly all the way to the image boundary."""
    ox, oy = origin
    dx, dy = direction
    candidates: List[float] = []
    if abs(dx) > 1e-6:
        for bx in (0.0, float(img_w - 1)):
            t = (bx - ox) / dx
            if t > 4.0:
                candidates.append(t)
    if abs(dy) > 1e-6:
        for by in (0.0, float(img_h - 1)):
            t = (by - oy) / dy
            if t > 4.0:
                candidates.append(t)
    t_hit = min(candidates) if candidates else math.hypot(img_w, img_h)
    hx = clamp(ox + dx * t_hit, 0.0, float(img_w - 1))
    hy = clamp(oy + dy * t_hit, 0.0, float(img_h - 1))
    return (hx, hy)


# ---------------------------------------------------------------------------
# Memory Efficiency: Pre-Allocated Scratch Pool & Zero-Full-Copy ROI Blending
# ---------------------------------------------------------------------------


def clamp_roi(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> Tuple[int, int, int, int]:
    cx0 = max(0, min(w, int(x0)))
    cy0 = max(0, min(h, int(y0)))
    cx1 = max(cx0, min(w, int(x1)))
    cy1 = max(cy0, min(h, int(y1)))
    return cx0, cy0, cx1, cy1


class Eye2LaserScratchPool:
    """Reusable pre-allocated frame scratch buffers for O(1) streaming memory footprint.

    Eliminates repeated multi-megabyte full-frame allocations during Gaussian glow
    rendering and alpha blending.
    """

    def __init__(self, img_w: int, img_h: int) -> None:
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.f32_a = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        self.f32_b = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        self.f32_c = np.zeros((self.img_h, self.img_w), dtype=np.float32)
        self.u8_patch = np.zeros((self.img_h, self.img_w, 3), dtype=np.uint8)

    def zero_f32_rois(self, x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sa = self.f32_a[y0:y1, x0:x1]
        sb = self.f32_b[y0:y1, x0:x1]
        sc = self.f32_c[y0:y1, x0:x1]
        sa.fill(0.0)
        sb.fill(0.0)
        sc.fill(0.0)
        return sa, sb, sc

    def borrow_bgr_roi(self, canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Copy only a bounded [y0:y1, x0:x1] patch into pre-allocated u8_patch."""
        patch = self.u8_patch[y0:y1, x0:x1]
        np.copyto(patch, canvas[y0:y1, x0:x1])
        return patch

    def blend_borrowed_roi(self, canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, alpha_overlay: float) -> None:
        dst = canvas[y0:y1, x0:x1]
        patch = self.u8_patch[y0:y1, x0:x1]
        cv2.addWeighted(patch, alpha_overlay, dst, 1.0 - alpha_overlay, 0.0, dst=dst)


def read_process_rss_mb() -> float:
    """Read current Linux VmRSS in MiB without external psutil dependency."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        pass
    return 0.0


class Eye2LaserMemoryProfiler:
    """Tracks RSS and Python heap allocations across a streaming pipeline run."""

    def __init__(self) -> None:
        self.rss_start_mb: float = 0.0
        self.rss_peak_mb: float = 0.0
        self.rss_end_mb: float = 0.0
        self.py_peak_mb: float = 0.0
        self._active = False

    def start(self) -> None:
        self.rss_start_mb = read_process_rss_mb()
        self.rss_peak_mb = self.rss_start_mb
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._active = True
        else:
            tracemalloc.reset_peak()

    def sample(self) -> None:
        rss = read_process_rss_mb()
        if rss > self.rss_peak_mb:
            self.rss_peak_mb = rss

    def stop(self) -> Dict[str, float]:
        self.sample()
        self.rss_end_mb = read_process_rss_mb()
        _, peak_bytes = tracemalloc.get_traced_memory()
        self.py_peak_mb = round(peak_bytes / (1024.0 * 1024.0), 2)
        if self._active:
            tracemalloc.stop()
            self._active = False
        return {
            "rss_start_mb": self.rss_start_mb,
            "rss_peak_mb": self.rss_peak_mb,
            "rss_end_mb": self.rss_end_mb,
            "rss_steady_delta_mb": round(max(0.0, self.rss_end_mb - self.rss_start_mb), 2),
            "python_heap_peak_mb": self.py_peak_mb,
        }
