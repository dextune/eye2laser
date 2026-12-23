#!/usr/bin/env python3
"""EYE2LASER v1.0.0 memory-pooled cinematic dual-beam laser & modular HUD console renderer.

Architecture:
- O(1) memory footprint: uses `Eye2LaserScratchPool` pre-allocated buffers sliced strictly to
  tight ROIs + localized Pillow RGBA micro-patches (zero full-screen RGBA allocations).
- Modular Widget Registry (`register_widget`, `unregister_widget`, `set_active_widgets`):
  Built-in 6-widget default tactical suite:
    - top_left:     "telemetry"
    - bottom_left:  "radar" (166x138), "eye_pip" (226x138)
    - bottom_right: "ocular_gyro" (134x138), "kinematic_wave" (166x138), "dwell_spectrum" (152x138)
  Deleting/disabling any widget automatically reflows its dock with zero empty gaps.
- Standby continuity: when `decision.valid` is False (`PROFILE / OCCLUDED`), beams/reticles are
  suppressed while all active HUD panels stay rendered in muted slate-gray STANDBY mode.
"""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

from eye2laser_common import (
    STATE_CAMERA,
    STATE_HIT_FACE,
    Eye2LaserScratchPool,
    clamp,
    clamp_roi,
)

# BGR color palette
_BGR_GOLD = (45, 192, 255)
_BGR_CYAN_CAM = (250, 238, 198)
_BGR_CYAN_ELECTRIC = (255, 206, 52)
_BGR_STANDBY = (162, 174, 192)
_BGR_GLASS = (12, 16, 24)

DEFAULT_ACTIVE_WIDGETS: Tuple[str, ...] = (
    "telemetry",
    "radar",
    "eye_pip",
    "ocular_gyro",
    "kinematic_wave",
    "dwell_spectrum",
)

WidgetFn = Callable[[np.ndarray, Any, int, int, int, int, Dict[str, Any]], None]


def _load_font(size: int, bold: bool = False, mono: bool = False) -> Any:
    if not _HAS_PIL:
        return None
    candidates = []
    if mono:
        candidates.extend(
            [
                "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ]
        )
    candidates.extend(
        [
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _composite_rgba_patch(canvas_bgr: np.ndarray, patch_rgba: "Image.Image", x0: int, y0: int) -> None:
    """Alpha-composite a small localized Pillow RGBA patch onto `canvas_bgr[y0:y1, x0:x1]` in place."""
    pw, ph = patch_rgba.size
    h, w = canvas_bgr.shape[:2]
    cx0, cy0, cx1, cy1 = clamp_roi(x0, y0, x0 + pw, y0 + ph, w, h)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    arr = np.asarray(patch_rgba, dtype=np.uint8)[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    alpha = arr[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    rgb = arr[:, :, :3]
    bgr = rgb[:, :, ::-1].astype(np.float32)
    dst = canvas_bgr[cy0:cy1, cx0:cx1]
    blended = dst.astype(np.float32) * (1.0 - alpha) + bgr * alpha
    np.copyto(dst, blended.astype(np.uint8))


def _odd_ksize(sigma: float) -> int:
    k = max(3, int(round(sigma * 3.2)) * 2 + 1)
    return k if (k % 2 == 1) else k + 1


def _normalize_extra_target(item: Any, fallback_idx: int) -> Optional[Dict[str, Any]]:
    """Accept dict or tuple/list representations for extra_targets seamlessly."""
    if isinstance(item, dict):
        return {
            "label": str(item.get("label") or f"SUBJ {chr(ord('B') + fallback_idx)}"),
            "cx": float(item.get("cx", 0.0)),
            "cy": float(item.get("cy", 0.0)),
            "bw": float(item.get("bw", 0.0)),
            "bh": float(item.get("bh", 0.0)),
            "depth_m": float(item.get("depth_m", 1.05)),
        }
    if isinstance(item, (tuple, list)):
        if len(item) >= 6:
            return {
                "label": str(item[0]),
                "cx": float(item[1]),
                "cy": float(item[2]),
                "bw": float(item[3]),
                "bh": float(item[4]),
                "depth_m": float(item[5]),
            }
        if len(item) >= 2:
            return {
                "label": f"SUBJ {chr(ord('B') + fallback_idx)}",
                "cx": float(item[0]),
                "cy": float(item[1]),
                "bw": 0.0,
                "bh": 0.0,
                "depth_m": 1.05,
            }
    return None


def _rot_xyz(vx: float, vy: float, vz: float, yaw_deg: float, pitch_deg: float, roll_deg: float) -> Tuple[float, float, float]:
    """Rotate 3D point on unit sphere by viewer-perspective (yaw, pitch, roll)."""
    yr = math.radians(yaw_deg)
    pr = math.radians(pitch_deg)
    rr = math.radians(roll_deg)

    # Ry(yaw)
    cy, sy = math.cos(yr), math.sin(yr)
    x1 = cy * vx + sy * vz
    y1 = vy
    z1 = -sy * vx + cy * vz

    # Rx(-pitch): positive pitch rotates front pole UP (+y)
    cp, sp = math.cos(-pr), math.sin(-pr)
    x2 = x1
    y2 = cp * y1 - sp * z1
    z2 = sp * y1 + cp * z1

    # Rz(roll)
    cr, sr = math.cos(rr), math.sin(rr)
    x3 = cr * x2 - sr * y2
    y3 = sr * x2 + cr * y2
    z3 = z2
    return (x3, y3, z3)


class Eye2LaserRenderer:
    """Memory-pooled cinematic laser VFX and modular sci-fi tactical HUD renderer."""

    def __init__(
        self,
        img_w: int,
        img_h: int,
        show_eye_guides: bool = True,
        active_widgets: Optional[Sequence[str]] = None,
        calibration: Optional[Any] = None,
    ) -> None:
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.show_eye_guides = bool(show_eye_guides)
        self.scale = max(0.55, min(self.img_w / 1280.0, self.img_h / 720.0))
        self._pool = Eye2LaserScratchPool(self.img_w, self.img_h)
        self._scene_sync_countdown: int = 0

        # Real-time waveform ring buffer (72 frames ~2.4s @ 30fps)
        self._wave_hist: Deque[Tuple[float, float, bool, bool]] = deque(maxlen=72)

        s = self.scale
        self._f_ts = _load_font(max(11, int(round(16 * s))), bold=True, mono=True)
        self._f_status = _load_font(max(11, int(round(14 * s))), bold=True, mono=False)
        self._f_tele = _load_font(max(10, int(round(12 * s))), bold=False, mono=True)
        self._f_hdr = _load_font(max(9, int(round(10 * s))), bold=True, mono=True)
        self._f_tiny = _load_font(max(8, int(round(9 * s))), bold=False, mono=True)
        self._f_micro = _load_font(max(7, int(round(8 * s))), bold=False, mono=True)
        self._f_pill = _load_font(max(10, int(round(12 * s))), bold=True, mono=True)

        # Modular widget registry
        self._widgets: Dict[str, Dict[str, Any]] = {}
        self._active_widgets: List[str] = []
        self._register_builtin_widgets()

        resolved: Optional[Sequence[str]] = active_widgets
        if resolved is None and calibration is not None and hasattr(calibration, "resolve_active_widgets"):
            try:
                cand = calibration.resolve_active_widgets()
                if cand:
                    resolved = cand
            except Exception:
                resolved = None

        if resolved is not None:
            self.set_active_widgets(resolved)
        else:
            self._active_widgets = list(DEFAULT_ACTIVE_WIDGETS)

    # ------------------------------------------------------------------
    # Public Modular Widget Registry API
    # ------------------------------------------------------------------

    def _register_builtin_widgets(self) -> None:
        self._widgets["telemetry"] = {"fn": self._widget_telemetry, "dock": "top_left", "width_px": 418}
        self._widgets["radar"] = {"fn": self._widget_radar, "dock": "bottom_left", "width_px": 166}
        self._widgets["eye_pip"] = {"fn": self._widget_eye_pip, "dock": "bottom_left", "width_px": 226}
        self._widgets["ocular_gyro"] = {"fn": self._widget_ocular_gyro, "dock": "bottom_right", "width_px": 134}
        self._widgets["kinematic_wave"] = {"fn": self._widget_kinematic_wave, "dock": "bottom_right", "width_px": 166}
        self._widgets["dwell_spectrum"] = {"fn": self._widget_dwell_spectrum, "dock": "bottom_right", "width_px": 152}

    def register_widget(
        self,
        name: str,
        renderer_fn: WidgetFn,
        dock: str = "bottom_right",
        width_px: int = 150,
    ) -> None:
        """Register a custom widget or override an existing widget by name."""
        key = str(name).strip()
        if not key:
            raise ValueError("Widget name must be non-empty")
        if dock not in ("top_left", "bottom_left", "bottom_right"):
            raise ValueError(f"Unsupported dock '{dock}'; expected top_left, bottom_left, or bottom_right")
        self._widgets[key] = {"fn": renderer_fn, "dock": dock, "width_px": max(64, int(width_px))}
        if key not in self._active_widgets:
            self._active_widgets.append(key)

    def unregister_widget(self, name: str) -> None:
        """Remove a widget from the registry and active layout list."""
        key = str(name).strip()
        self._widgets.pop(key, None)
        self._active_widgets = [w for w in self._active_widgets if w != key]

    def set_active_widgets(self, widget_names: Sequence[str]) -> None:
        """Set ordered active widget list (unknown names are safely ignored)."""
        seen = set()
        out: List[str] = []
        for w in widget_names:
            key = str(w).strip()
            if key in self._widgets and key not in seen:
                seen.add(key)
                out.append(key)
        self._active_widgets = out

    # ------------------------------------------------------------------
    # Shared Glass Panel & Corner Brackets Helper
    # ------------------------------------------------------------------

    def _draw_glass_panel(
        self,
        canvas: np.ndarray,
        x0: int,
        y0: int,
        w: int,
        h: int,
        accent_bgr: Tuple[int, int, int],
        alpha: float = 0.82,
    ) -> None:
        """Render translucent dark glass panel with thin border & sci-fi tech corner brackets."""
        s = self.scale
        rx0, ry0, rx1, ry1 = clamp_roi(x0, y0, x0 + w, y0 + h, self.img_w, self.img_h)
        if rx1 <= rx0 or ry1 <= ry0:
            return
        patch = self._pool.borrow_bgr_roi(canvas, rx0, ry0, rx1, ry1)
        patch[:] = _BGR_GLASS
        self._pool.blend_borrowed_roi(canvas, rx0, ry0, rx1, ry1, alpha)

        cv2.rectangle(canvas, (rx0, ry0), (rx1 - 1, ry1 - 1), (58, 72, 92), 1)
        # Subtle top header hairline
        hdr_y = min(ry1 - 1, ry0 + int(round(19 * s)))
        cv2.line(canvas, (rx0 + 4, hdr_y), (rx1 - 5, hdr_y), (34, 46, 62), 1)

        # Precision corner brackets
        bl = max(5, int(round(8 * s)))
        for sx, px in ((1, rx0), (-1, rx1 - 1)):
            for sy, py in ((1, ry0), (-1, ry1 - 1)):
                cv2.line(canvas, (px, py), (px + sx * bl, py), accent_bgr, 1, cv2.LINE_AA)
                cv2.line(canvas, (px, py), (px, py + sy * bl), accent_bgr, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # Laser VFX Primitives (ROI-Pooled)
    # ------------------------------------------------------------------

    def _crop_eye_pip_1to1(
        self,
        clean_bgr: np.ndarray,
        eye_box: Tuple[int, int, int, int],
        l_pt: Tuple[float, float],
        r_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        accent_bgr: Tuple[int, int, int],
        pip_w: int,
        pip_h: int,
    ) -> Optional[np.ndarray]:
        """Crop zoomed EYE(S) viewport preserving strict 1:1 square-pixel aspect ratio."""
        ex0, ey0, ex1, ey1 = eye_box
        if ex1 <= ex0 + 6 or ey1 <= ey0 + 6:
            return None

        cx = 0.5 * (ex0 + ex1)
        cy = 0.5 * (ey0 + ey1)
        src_w = float(ex1 - ex0)
        src_h = float(ey1 - ey0)
        target_aspect = float(pip_w) / max(float(pip_h), 1.0)

        if (src_w / src_h) < target_aspect:
            src_w = src_h * target_aspect
        else:
            src_h = src_w / target_aspect

        x0 = max(0, int(round(cx - src_w * 0.5)))
        x1 = min(self.img_w, int(round(cx + src_w * 0.5)))
        y0 = max(0, int(round(cy - src_h * 0.5)))
        y1 = min(self.img_h, int(round(cy + src_h * 0.5)))
        if (x1 - x0) < 8 or (y1 - y0) < 8:
            return None

        crop = clean_bgr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        fit_scale = min(pip_w / float(cw), pip_h / float(ch))
        nw = max(1, int(round(cw * fit_scale)))
        nh = max(1, int(round(ch * fit_scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)

        out = np.full((pip_h, pip_w, 3), (12, 14, 19), dtype=np.uint8)
        ox = (pip_w - nw) // 2
        oy = (pip_h - nh) // 2
        out[oy : oy + nh, ox : ox + nw] = resized

        if self.show_eye_guides:
            mid_eye = (0.5 * (l_pt[0] + r_pt[0]), 0.5 * (l_pt[1] + r_pt[1]))
            vx, vy = end_pt[0] - mid_eye[0], end_pt[1] - mid_eye[1]
            vn = max(math.hypot(vx, vy), 1e-4)
            ux, uy = vx / vn, vy / vn

            guide_overlay = out.copy()
            for px, py in (l_pt, r_pt):
                gx = int(round(ox + (px - x0) * fit_scale))
                gy = int(round(oy + (py - y0) * fit_scale))
                if 2 <= gx < pip_w - 2 and 2 <= gy < pip_h - 2:
                    cv2.line(guide_overlay, (gx - 6, gy), (gx + 6, gy), (235, 242, 250), 1, cv2.LINE_AA)
                    cv2.line(guide_overlay, (gx, gy - 6), (gx, gy + 6), (235, 242, 250), 1, cv2.LINE_AA)
                    ax = int(round(gx + ux * 16))
                    ay = int(round(gy + uy * 16))
                    cv2.arrowedLine(guide_overlay, (gx, gy), (ax, ay), accent_bgr, 1, cv2.LINE_AA, tipLength=0.32)
            cv2.addWeighted(guide_overlay, 0.62, out, 0.38, 0.0, dst=out)

        return out

    def _draw_dual_glow_beams(
        self,
        canvas: np.ndarray,
        l_pt: Tuple[float, float],
        r_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
    ) -> None:
        s = self.scale
        margin = int(math.ceil(34.0 * s))
        xs = (l_pt[0], r_pt[0], end_pt[0])
        ys = (l_pt[1], r_pt[1], end_pt[1])
        x0, y0, x1, y1 = clamp_roi(
            int(min(xs)) - margin,
            int(min(ys)) - margin,
            int(max(xs)) + margin,
            int(max(ys)) + margin,
            self.img_w,
            self.img_h,
        )
        if (x1 - x0) < 4 or (y1 - y0) < 4:
            return

        wide_m, tight_m, core_m = self._pool.zero_f32_rois(x0, y0, x1, y1)
        shift = 4
        scale_sub = 1 << shift

        def to_sub(pt: Tuple[float, float]) -> Tuple[int, int]:
            return (int(round((pt[0] - x0) * scale_sub)), int(round((pt[1] - y0) * scale_sub)))

        p_l, p_r, p_e = to_sub(l_pt), to_sub(r_pt), to_sub(end_pt)
        w_wide = max(2, int(round(7.5 * s)))
        w_tight = max(2, int(round(3.4 * s)))
        w_core = max(1, int(round(1.6 * s)))

        for p_start in (p_l, p_r):
            cv2.line(wide_m, p_start, p_e, 1.0, w_wide, cv2.LINE_AA, shift=shift)
            cv2.line(tight_m, p_start, p_e, 1.0, w_tight, cv2.LINE_AA, shift=shift)
            cv2.line(core_m, p_start, p_e, 1.0, w_core, cv2.LINE_AA, shift=shift)

        sig_w = max(1.8, 9.5 * s)
        sig_t = max(1.0, 2.8 * s)
        cv2.GaussianBlur(wide_m, (_odd_ksize(sig_w), _odd_ksize(sig_w)), sig_w, dst=wide_m)
        cv2.GaussianBlur(tight_m, (_odd_ksize(sig_t), _odd_ksize(sig_t)), sig_t, dst=tight_m)

        r_clear = 9.0 * s
        r_full = 23.0 * s
        for px, py in (l_pt, r_pt):
            lx0, ly0, lx1, ly1 = clamp_roi(
                int(px - r_full - 2),
                int(py - r_full - 2),
                int(px + r_full + 3),
                int(py + r_full + 3),
                self.img_w,
                self.img_h,
            )
            rx0, ry0 = max(lx0, x0) - x0, max(ly0, y0) - y0
            rx1, ry1 = min(lx1, x1) - x0, min(ly1, y1) - y0
            if rx1 > rx0 and ry1 > ry0:
                yy, xx = np.mgrid[ry0:ry1, rx0:rx1].astype(np.float32)
                d = np.hypot(xx + x0 - px, yy + y0 - py)
                atten = np.clip((d - r_clear) / max(r_full - r_clear, 1.0), 0.18, 1.0)
                wide_m[ry0:ry1, rx0:rx1] *= atten
                tight_m[ry0:ry1, rx0:rx1] *= np.clip(atten + 0.25, 0.0, 1.0)

        glow_intensity = np.clip(wide_m * 1.45 + tight_m * 1.15, 0.0, 1.35)
        core_intensity = np.clip(core_m * 0.95 + tight_m * 0.30, 0.0, 1.0)

        roi_dst = canvas[y0:y1, x0:x1]
        base = roi_dst.astype(np.float32)
        cb, cg, cr = float(color_bgr[0]), float(color_bgr[1]), float(color_bgr[2])
        wb = min(255.0, cb * 0.35 + 175.0)
        wg = min(255.0, cg * 0.35 + 175.0)
        wr = min(255.0, cr * 0.35 + 175.0)

        base[:, :, 0] = np.clip(base[:, :, 0] + glow_intensity * cb * 0.72 + core_intensity * wb * 0.82, 0.0, 255.0)
        base[:, :, 1] = np.clip(base[:, :, 1] + glow_intensity * cg * 0.72 + core_intensity * wg * 0.82, 0.0, 255.0)
        base[:, :, 2] = np.clip(base[:, :, 2] + glow_intensity * cr * 0.72 + core_intensity * wr * 0.82, 0.0, 255.0)
        np.copyto(roi_dst, base.astype(np.uint8))

        for px, py in (l_pt, r_pt):
            ix, iy = int(round(px)), int(round(py))
            ex0, ey0, ex1, ey1 = clamp_roi(ix - 14, iy - 14, ix + 15, iy + 15, self.img_w, self.img_h)
            if ex1 > ex0 and ey1 > ey0:
                patch = self._pool.borrow_bgr_roi(canvas, ex0, ey0, ex1, ey1)
                cx_p, cy_p = ix - ex0, iy - ey0
                cv2.circle(patch, (cx_p, cy_p), max(3, int(round(5 * s))), color_bgr, 1, cv2.LINE_AA)
                cv2.circle(patch, (cx_p, cy_p), max(1, int(round(2 * s))), (255, 255, 255), -1, cv2.LINE_AA)
                self._pool.blend_borrowed_roi(canvas, ex0, ey0, ex1, ey1, 0.78)

    def _draw_hit_reticle(
        self,
        canvas: np.ndarray,
        end_pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
        frame_idx: int,
        dist_m: float,
        state: str,
        shooter_cx: float,
        target_label: str = "SUBJ B",
        cast_mode: str = "duo",
    ) -> None:
        s = self.scale
        ix, iy = int(round(end_pt[0])), int(round(end_pt[1]))
        r_out = int(round((24.0 + 3.0 * math.sin(frame_idx * 0.24)) * s))
        r_in = max(6, int(round(10.0 * s)))
        pad = r_out + int(round(18 * s))
        x0, y0, x1, y1 = clamp_roi(ix - pad, iy - pad, ix + pad + 1, iy + pad + 1, self.img_w, self.img_h)
        if x1 > x0 and y1 > y0:
            patch = self._pool.borrow_bgr_roi(canvas, x0, y0, x1, y1)
            cx, cy = ix - x0, iy - y0
            rot = (frame_idx * 4) % 360
            for seg in range(4):
                a0 = rot + seg * 90 + 12
                a1 = a0 + 66
                cv2.ellipse(patch, (cx, cy), (r_out, r_out), 0, a0, a1, color_bgr, max(1, int(round(2.2 * s))), cv2.LINE_AA)
            cv2.circle(patch, (cx, cy), r_in, (210, 240, 255), max(1, int(round(1.6 * s))), cv2.LINE_AA)
            cv2.circle(patch, (cx, cy), max(2, int(round(2.6 * s))), (255, 255, 255), -1, cv2.LINE_AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(
                    patch,
                    (cx + dx * (r_in + 3), cy + dy * (r_in + 3)),
                    (cx + dx * (r_out + 6), cy + dy * (r_out + 6)),
                    color_bgr,
                    max(1, int(round(1.6 * s))),
                    cv2.LINE_AA,
                )
            self._pool.blend_borrowed_roi(canvas, x0, y0, x1, y1, 0.88)

        if cast_mode == "multi" or (target_label and target_label != "SUBJ B"):
            tag = target_label or ("FACE" if state == STATE_HIT_FACE else "BODY")
            pw = int(round(126 * s))
        else:
            tag = "FACE" if state == STATE_HIT_FACE else "BODY"
            pw = int(round(108 * s))
        label = f"{dist_m:.2f}m  {tag}"
        ph = int(round(22 * s))
        bx = ix + r_out + 8 if end_pt[0] >= shooter_cx else ix - r_out - pw - 8
        bx = int(clamp(bx, 6, self.img_w - pw - 6))
        by = int(clamp(iy - ph // 2, 6, self.img_h - ph - 6))

        if _HAS_PIL and self._f_pill is not None:
            pill = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            d = ImageDraw.Draw(pill)
            d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=4, fill=(14, 16, 22, 215), outline=(255, 192, 55, 225), width=1)
            d.text((int(8 * s), int(3 * s)), label, font=self._f_pill, fill=(255, 218, 110, 255))
            _composite_rgba_patch(canvas, pill, bx, by)

    def _draw_camera_ring(self, canvas: np.ndarray, end_pt: Tuple[float, float], color_bgr: Tuple[int, int, int]) -> None:
        s = self.scale
        ix, iy = int(round(end_pt[0])), int(round(end_pt[1]))
        rad = int(round(17 * s))
        pad = rad + int(round(14 * s))
        x0, y0, x1, y1 = clamp_roi(ix - pad, iy - pad, ix + pad + 1, iy + pad + 1, self.img_w, self.img_h)
        if x1 <= x0 or y1 <= y0:
            return
        patch = self._pool.borrow_bgr_roi(canvas, x0, y0, x1, y1)
        cx, cy = ix - x0, iy - y0
        cv2.circle(patch, (cx, cy), rad, color_bgr, max(1, int(round(1.8 * s))), cv2.LINE_AA)
        cv2.circle(patch, (cx, cy), max(4, int(round(7 * s))), (255, 250, 240), 1, cv2.LINE_AA)
        br = rad + int(round(6 * s))
        bl = max(4, int(round(6 * s)))
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            px_c, py_c = cx + sx * br, cy + sy * br
            cv2.line(patch, (px_c, py_c), (px_c - sx * bl, py_c), color_bgr, 1, cv2.LINE_AA)
            cv2.line(patch, (px_c, py_c), (px_c, py_c - sy * bl), color_bgr, 1, cv2.LINE_AA)
        self._pool.blend_borrowed_roi(canvas, x0, y0, x1, y1, 0.86)

    def _draw_perspective_rings(
        self,
        canvas: np.ndarray,
        mid_eye: Tuple[float, float],
        end_pt: Tuple[float, float],
        color_bgr: Tuple[int, int, int],
    ) -> None:
        s = self.scale
        vx, vy = end_pt[0] - mid_eye[0], end_pt[1] - mid_eye[1]
        length = math.hypot(vx, vy)
        if length < 60.0:
            return
        ang_deg = math.degrees(math.atan2(vy, vx)) + 90.0
        for frac, major in ((0.26, 15.0 * s), (0.48, 22.0 * s)):
            rx = int(round(mid_eye[0] + vx * frac))
            ry = int(round(mid_eye[1] + vy * frac))
            pad = int(round(major + 10 * s))
            x0, y0, x1, y1 = clamp_roi(rx - pad, ry - pad, rx + pad + 1, ry + pad + 1, self.img_w, self.img_h)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = self._pool.borrow_bgr_roi(canvas, x0, y0, x1, y1)
            cx, cy = rx - x0, ry - y0
            axes = (max(3, int(round(major))), max(2, int(round(major * 0.42))))
            cv2.ellipse(patch, (cx, cy), axes, ang_deg, 0, 360, color_bgr, max(1, int(round(2.0 * s))), cv2.LINE_AA)
            cv2.ellipse(patch, (cx, cy), (max(2, axes[0] - 2), max(1, axes[1] - 1)), ang_deg, 0, 360, (255, 245, 220), 1, cv2.LINE_AA)
            self._pool.blend_borrowed_roi(canvas, x0, y0, x1, y1, 0.80)

    def _draw_scene_sync_badge(self, canvas: np.ndarray) -> None:
        s = self.scale
        pw, ph = int(round(108 * s)), int(round(24 * s))
        bx = self.img_w - pw - int(round(18 * s))
        by = int(round(16 * s))
        if _HAS_PIL and self._f_hdr is not None:
            pill = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            d = ImageDraw.Draw(pill)
            d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=4, fill=(14, 18, 28, 220), outline=(88, 214, 255, 235), width=1)
            d.text((int(12 * s), int(5 * s)), "SCENE SYNC", font=self._f_hdr, fill=(145, 230, 255, 255))
            _composite_rgba_patch(canvas, pill, bx, by)

    # ------------------------------------------------------------------
    # Built-in Modular Widgets
    # ------------------------------------------------------------------

    def _widget_telemetry(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        w: int,
        h: int,
        ctx: Dict[str, Any],
    ) -> None:
        s = ctx["scale"]
        accent_rgba = ctx["accent_rgba"]
        cast_mode = str(getattr(dec, "cast_mode", "duo")).lower()
        active_label = str(getattr(dec, "active_target_label", "SUBJ B") or "")

        if not (_HAS_PIL and self._f_ts is not None):
            return
        top = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(top)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=4, fill=(12, 16, 24, 212), outline=(64, 78, 98, 210), width=1)
        d.rectangle([0, 0, max(3, int(round(4 * s))), h - 1], fill=accent_rgba)

        mins = int(dec.time_s // 60)
        secs = dec.time_s % 60
        ts_txt = f"{mins}:{secs:05.2f}"
        d.text((int(14 * s), int(8 * s)), ts_txt, font=self._f_ts, fill=(242, 246, 252, 255))

        status_txt = str(dec.status_label)
        if dec.is_hit and cast_mode == "multi" and active_label:
            status_txt = f"LOCK {active_label} ({dec.state.replace('HIT_', '')})"
        d.text((int(92 * s), int(9 * s)), status_txt, font=self._f_status, fill=accent_rgba)

        if not getattr(dec, "valid", True):
            tele_txt = "TRACKING STANDBY | STANDBY | NO EMITTER LOCK"
        else:
            if dec.is_hit:
                d_str = f"HIT ({dec.dist_m:.2f}m)"
            elif dec.state == STATE_CAMERA:
                d_str = "CAM LENS"
            elif cast_mode == "solo":
                d_str = "SOLO"
            else:
                d_str = f"MISS ({int(dec.dist_m * 100)}cm)"
            blink_str = " | BLINK-HOLD" if getattr(dec, "is_blink", False) else f" | EAR {getattr(dec, 'mean_ear', 0.30):.2f}"
            tele_txt = f"YAW {dec.yaw_deg:+05.1f}° | PITCH {dec.pitch_deg:+05.1f}° | {d_str}{blink_str}"
        d.text((int(14 * s), int(35 * s)), tele_txt, font=self._f_tele, fill=(192, 204, 220, 255))
        _composite_rgba_patch(canvas, top, x0, y0)

    def _widget_radar(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        rad_w: int,
        rad_h: int,
        ctx: Dict[str, Any],
    ) -> None:
        s = ctx["scale"]
        accent_bgr = ctx["accent_bgr"]
        accent_rgba = ctx["accent_rgba"]
        is_valid = bool(getattr(dec, "valid", True))
        cast_mode = str(getattr(dec, "cast_mode", "duo")).lower()
        active_label = str(getattr(dec, "active_target_label", "SUBJ B") or "")
        raw_extras = getattr(dec, "extra_targets", None) or []

        radar_targets: List[Dict[str, Any]] = []
        if cast_mode != "solo":
            act_name = active_label or "SUBJ B"
            radar_targets.append(
                {
                    "label": act_name,
                    "cx": float(dec.target_cx),
                    "depth_m": float(dec.target_depth_m),
                    "is_active": True,
                }
            )
            seen = {act_name}
            for idx, item in enumerate(raw_extras):
                norm = _normalize_extra_target(item, idx + 1)
                if norm is not None and norm["label"] not in seen:
                    seen.add(norm["label"])
                    norm["is_active"] = False
                    radar_targets.append(norm)

        self._draw_glass_panel(canvas, x0, y0, rad_w, rad_h, accent_bgr, alpha=0.82)

        rx0, ry0, rx1, ry1 = clamp_roi(x0, y0, x0 + rad_w, y0 + rad_h, self.img_w, self.img_h)
        sx_n = clamp(dec.shooter_cx / max(float(self.img_w), 1.0), 0.12, 0.88)
        psx = int(24 * s + sx_n * (rad_w - 48 * s))
        psy = int(66 * s)

        if rx1 > rx0 and ry1 > ry0:
            for gx in range(rx0 + int(28 * s), rx1, max(12, int(28 * s))):
                cv2.line(canvas, (gx, ry0 + int(22 * s)), (gx, ry1 - int(20 * s)), (26, 34, 46), 1)
            for gy in range(ry0 + int(42 * s), ry1 - int(20 * s), max(12, int(26 * s))):
                cv2.line(canvas, (rx0 + 6, gy), (rx1 - 6, gy), (26, 34, 46), 1)

            p_s = (rx0 + psx, ry0 + psy)
            if cast_mode == "solo":
                cone_len = 44.0 * s
                for deg in (-13.0, 13.0):
                    cr = math.radians(deg)
                    pc = (int(round(p_s[0] + math.sin(cr) * cone_len)), int(round(p_s[1] + math.cos(cr) * cone_len)))
                    cv2.line(canvas, p_s, pc, (60, 86, 106), 1, cv2.LINE_AA)
                cv2.line(canvas, (p_s[0], p_s[1] + 2), (p_s[0], int(ry1 - 34 * s)), (44, 62, 78), 1, cv2.LINE_AA)

            if is_valid:
                yaw_r = math.radians(dec.yaw_deg)
                ray_l = 44.0 * s
                p_ray = (int(round(p_s[0] + math.sin(yaw_r) * ray_l)), int(round(p_s[1] + math.cos(yaw_r) * ray_l)))
                cv2.arrowedLine(canvas, p_s, p_ray, accent_bgr, max(1, int(round(2.0 * s))), cv2.LINE_AA, tipLength=0.24)
            cv2.circle(canvas, p_s, max(4, int(round(5 * s))), (255, 185, 70) if is_valid else (120, 134, 152), -1, cv2.LINE_AA)

            for rt in radar_targets:
                tx_n = clamp(rt["cx"] / max(float(self.img_w), 1.0), 0.12, 0.88)
                z_off = clamp((rt["depth_m"] - dec.shooter_depth_m) * 28.0 * s, -18.0 * s, 18.0 * s)
                p_t = (int(rx0 + 24 * s + tx_n * (rad_w - 48 * s)), int(ry0 + 66 * s - z_off))
                dot_bgr = (70, 175, 255) if (rt["is_active"] and is_valid) else (112, 132, 154)
                cv2.circle(canvas, p_t, max(4, int(round(5 * s if rt["is_active"] else 4 * s))), dot_bgr, -1, cv2.LINE_AA)
                if rt["is_active"] and dec.is_hit and is_valid:
                    cv2.circle(canvas, p_t, max(7, int(round(9 * s))), _BGR_GOLD, 1, cv2.LINE_AA)

        if _HAS_PIL and self._f_hdr is not None:
            ov = Image.new("RGBA", (rad_w, rad_h), (0, 0, 0, 0))
            db = ImageDraw.Draw(ov)
            db.text((int(8 * s), int(4 * s)), "TOP-DOWN 3D (X-Z)", font=self._f_hdr, fill=(205, 216, 232, 255))
            db.text((max(4, psx - int(18 * s)), int(44 * s)), "SUBJ A", font=self._f_tiny, fill=(175, 215, 255, 255))

            for idx, rt in enumerate(radar_targets):
                tx_n = clamp(rt["cx"] / max(float(self.img_w), 1.0), 0.12, 0.88)
                ptx = int(24 * s + tx_n * (rad_w - 48 * s))
                ly = int((30 if idx % 2 == 0 else 46) * s) if len(radar_targets) >= 2 else int(38 * s)
                lbl_color = (255, 218, 120, 255) if (rt["is_active"] and dec.is_hit and is_valid) else ((255, 210, 150, 255) if rt["is_active"] else (170, 190, 215, 255))
                db.text((int(clamp(ptx - int(18 * s), 4, rad_w - int(42 * s))), ly), rt["label"], font=self._f_tiny, fill=lbl_color)

            db.text((int(rad_w * 0.40), int(rad_h - 32 * s)), "▲ CAM", font=self._f_tiny, fill=(145, 158, 176, 255))
            if not is_valid:
                footer_txt = "STANDBY"
            elif cast_mode == "solo":
                footer_txt = "SOLO / CAM AXIS"
            elif cast_mode == "multi":
                footer_txt = f"MULTI {len(radar_targets) + 1}P | {active_label or 'LOCK'}"
            else:
                tx_n = clamp(dec.target_cx / max(float(self.img_w), 1.0), 0.12, 0.88)
                lat_m = abs(tx_n - sx_n) * 1.15 * 0.5 * (dec.shooter_depth_m + dec.target_depth_m)
                dz_m = dec.target_depth_m - dec.shooter_depth_m
                spacing_cm = int(clamp(math.hypot(lat_m, dz_m) * 100.0, 32.0, 220.0))
                footer_txt = f"spacing ~{spacing_cm}cm"

            db.text((int(8 * s), int(rad_h - 15 * s)), footer_txt, font=self._f_tiny, fill=(162, 176, 194, 255))
            yaw_txt = f"{dec.yaw_deg:+.0f}°" if is_valid else "--"
            db.text((int(rad_w - 34 * s), int(rad_h - 15 * s)), yaw_txt, font=self._f_tiny, fill=accent_rgba)
            _composite_rgba_patch(canvas, ov, x0, y0)

    def _widget_eye_pip(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        pip_w: int,
        pip_h: int,
        ctx: Dict[str, Any],
    ) -> None:
        s = ctx["scale"]
        eye_pip = ctx.get("eye_pip")
        accent_bgr = ctx["accent_bgr"]
        accent_rgba = ctx["accent_rgba"]
        is_valid = bool(getattr(dec, "valid", True))

        ex0, ey0, ex1, ey1 = clamp_roi(x0, y0, x0 + pip_w, y0 + pip_h, self.img_w, self.img_h)
        if eye_pip is not None and (ex1 - ex0) == pip_w and (ey1 - ey0) == pip_h and is_valid:
            canvas[ey0:ey1, ex0:ex1] = eye_pip
            hdr_h = max(16, int(round(20 * s)))
            p_hdr = self._pool.borrow_bgr_roi(canvas, ex0, ey0, ex1, ey0 + hdr_h)
            p_hdr[:] = _BGR_GLASS
            self._pool.blend_borrowed_roi(canvas, ex0, ey0, ex1, ey0 + hdr_h, 0.80)
            cv2.rectangle(canvas, (ex0, ey0), (ex1 - 1, ey1 - 1), (82, 96, 118), 1)
            bl = max(5, int(round(8 * s)))
            for sx, px in ((1, ex0), (-1, ex1 - 1)):
                for sy, py in ((1, ey0), (-1, ey1 - 1)):
                    cv2.line(canvas, (px, py), (px + sx * bl, py), accent_bgr, 1, cv2.LINE_AA)
                    cv2.line(canvas, (px, py), (px, py + sy * bl), accent_bgr, 1, cv2.LINE_AA)
        else:
            self._draw_glass_panel(canvas, x0, y0, pip_w, pip_h, accent_bgr, alpha=0.82)

        if _HAS_PIL and self._f_hdr is not None:
            ov = Image.new("RGBA", (pip_w, pip_h), (0, 0, 0, 0))
            db = ImageDraw.Draw(ov)
            db.text((int(8 * s), int(4 * s)), "EYE(S)", font=self._f_hdr, fill=(232, 238, 248, 255))
            if not is_valid:
                mode_tag = "STANDBY"
                db.text((int(pip_w * 0.34), int(pip_h * 0.46)), "NO EMITTER LOCK", font=self._f_tiny, fill=(138, 152, 172, 255))
            elif getattr(dec, "is_blink", False):
                mode_tag = "BLINK HOLD"
            elif dec.is_hit:
                mode_tag = "FOCUS LOCK"
            elif dec.state == STATE_CAMERA:
                mode_tag = "CAM LOCK"
            else:
                mode_tag = "PUPIL SUBPX"
            db.text((pip_w - int(78 * s), int(5 * s)), mode_tag, font=self._f_tiny, fill=accent_rgba)
            _composite_rgba_patch(canvas, ov, x0, y0)

    def _widget_ocular_gyro(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        w: int,
        h: int,
        ctx: Dict[str, Any],
    ) -> None:
        """Sci-Fi 3D wireframe eyeball gyroscope driven by live (yaw, pitch, roll)."""
        s = ctx["scale"]
        accent_bgr = ctx["accent_bgr"]
        accent_rgba = ctx["accent_rgba"]
        is_valid = bool(getattr(dec, "valid", True))
        is_blink = bool(getattr(dec, "is_blink", False)) and is_valid
        yaw = float(getattr(dec, "yaw_deg", 0.0)) if is_valid else 0.0
        pitch = float(getattr(dec, "pitch_deg", 0.0)) if is_valid else 0.0
        roll = float(getattr(dec, "roll_deg", 0.0))
        sub_shift = float(getattr(dec, "subpixel_shift_px", 0.0))

        self._draw_glass_panel(canvas, x0, y0, w, h, accent_bgr, alpha=0.82)

        cx = x0 + w // 2
        cy = y0 + int(round(68 * s))
        rad = max(18, int(round(36 * s)))

        front_col = tuple(int(c * 0.62) for c in accent_bgr) if is_valid else (92, 106, 124)
        back_col = (34, 48, 62) if is_valid else (44, 52, 64)

        # Outer gimbal housing ring
        cv2.circle(canvas, (cx, cy), rad + max(2, int(round(3 * s))), (48, 62, 80), 1, cv2.LINE_AA)

        def proj(vx: float, vy: float, vz: float) -> Tuple[int, int, float]:
            rx, ry, rz = _rot_xyz(vx, vy, vz, yaw, pitch, roll)
            return (int(round(cx + rx * rad)), int(round(cy - ry * rad)), rz)

        # 3 latitude rings
        for lat_deg in (-42.0, 0.0, 42.0):
            la = math.radians(lat_deg)
            clat, slat = math.cos(la), math.sin(la)
            prev = proj(clat, slat, 0.0)
            for k in range(1, 25):
                th = (k / 24.0) * 2.0 * math.pi
                curr = proj(clat * math.cos(th), slat, clat * math.sin(th))
                col = front_col if (prev[2] + curr[2]) >= 0.0 else back_col
                cv2.line(canvas, (prev[0], prev[1]), (curr[0], curr[1]), col, 1, cv2.LINE_AA)
                prev = curr

        # 4 longitude meridians
        for lon_deg in (0.0, 45.0, 90.0, 135.0):
            lo = math.radians(lon_deg)
            clon, slon = math.cos(lo), math.sin(lo)
            prev = proj(clon, 0.0, slon)
            for k in range(1, 25):
                ph = (k / 24.0) * 2.0 * math.pi
                cp, sp = math.cos(ph), math.sin(ph)
                curr = proj(cp * clon, sp, cp * slon)
                col = front_col if (prev[2] + curr[2]) >= 0.0 else back_col
                cv2.line(canvas, (prev[0], prev[1]), (curr[0], curr[1]), col, 1, cv2.LINE_AA)
                prev = curr

        # Iris ring on front cap
        iris_r = math.sin(math.radians(24.0))
        iris_z = math.cos(math.radians(24.0))
        iris_pts = [proj(iris_r * math.cos(k / 18.0 * 2.0 * math.pi), iris_r * math.sin(k / 18.0 * 2.0 * math.pi), iris_z) for k in range(18)]
        iris_arr = np.array([(p[0], p[1]) for p in iris_pts], dtype=np.int32)
        cv2.polylines(canvas, [iris_arr], True, accent_bgr if is_valid else (112, 126, 144), max(1, int(round(1.6 * s))), cv2.LINE_AA)

        # Pupil + 3D optical gaze axis vector
        tip_x, tip_y, _ = _rot_xyz(0.0, 0.0, 1.32, yaw, pitch, roll)
        pol_x, pol_y, _ = _rot_xyz(0.0, 0.0, 1.0, yaw, pitch, roll)
        p_pole = (int(round(cx + pol_x * rad)), int(round(cy - pol_y * rad)))
        p_tip = (int(round(cx + tip_x * rad)), int(round(cy - tip_y * rad)))
        cv2.circle(canvas, p_pole, max(2, int(round(3 * s))), (255, 255, 255) if is_valid else (130, 142, 158), -1, cv2.LINE_AA)
        if is_valid:
            cv2.arrowedLine(canvas, (cx, cy), p_tip, accent_bgr, max(1, int(round(1.8 * s))), cv2.LINE_AA, tipLength=0.28)

        # Eyelid shutter arc on blink
        if is_blink:
            cv2.ellipse(canvas, (cx, cy), (rad, int(round(rad * 0.28))), 0, 0, 180, (255, 210, 90), 2, cv2.LINE_AA)
            cv2.ellipse(canvas, (cx, cy), (rad, int(round(rad * 0.28))), 0, 180, 360, (255, 210, 90), 2, cv2.LINE_AA)

        if _HAS_PIL and self._f_hdr is not None:
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            d.text((int(7 * s), int(4 * s)), "3D OCULAR GYRO", font=self._f_hdr, fill=(210, 224, 240, 255))
            if not is_valid:
                d.text((int(w * 0.31), int(h * 0.45)), "STANDBY", font=self._f_tiny, fill=(148, 162, 182, 255))
            foot = f"R:{roll:+.1f}° | Δ{sub_shift:.2f}px"
            d.text((int(7 * s), h - int(15 * s)), foot, font=self._f_tiny, fill=accent_rgba if is_valid else (142, 156, 174, 255))
            _composite_rgba_patch(canvas, ov, x0, y0)

    def _widget_kinematic_wave(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        w: int,
        h: int,
        ctx: Dict[str, Any],
    ) -> None:
        """Scrolling dual-channel oscilloscope (YAW cyan, PITCH gold) with SACCADE/BLINK badge."""
        s = ctx["scale"]
        accent_bgr = ctx["accent_bgr"]
        accent_rgba = ctx["accent_rgba"]
        is_valid = bool(getattr(dec, "valid", True))
        is_blink = bool(getattr(dec, "is_blink", False)) and is_valid
        ang_vel = float(getattr(dec, "angular_vel_deg_s", 0.0)) if is_valid else 0.0

        self._wave_hist.append(
            (
                float(getattr(dec, "yaw_deg", 0.0)) if is_valid else 0.0,
                float(getattr(dec, "pitch_deg", 0.0)) if is_valid else 0.0,
                is_blink,
                is_valid,
            )
        )

        self._draw_glass_panel(canvas, x0, y0, w, h, accent_bgr, alpha=0.82)

        px0 = x0 + int(round(8 * s))
        px1 = x0 + w - int(round(8 * s))
        py0 = y0 + int(round(26 * s))
        py1 = y0 + h - int(round(22 * s))
        pw = max(10, px1 - px0)
        ph = max(10, py1 - py0)
        pmid = (py0 + py1) // 2

        # Oscilloscope grid
        cv2.rectangle(canvas, (px0, py0), (px1, py1), (32, 42, 56), 1)
        cv2.line(canvas, (px0, pmid), (px1, pmid), (48, 64, 82), 1)
        for frac in (0.25, 0.75):
            gy = int(round(py0 + ph * frac))
            cv2.line(canvas, (px0, gy), (px1, gy), (26, 36, 48), 1)
        for k in range(1, 4):
            gx = int(round(px0 + pw * (k / 4.0)))
            cv2.line(canvas, (gx, py0), (gx, py1), (26, 36, 48), 1)

        n = len(self._wave_hist)
        if n >= 2:
            yaw_pts: List[Tuple[int, int]] = []
            pitch_pts: List[Tuple[int, int]] = []
            max_len = self._wave_hist.maxlen or 72
            for i, (yv, pv, blk, val) in enumerate(self._wave_hist):
                xx = int(round(px0 + (i / max(max_len - 1, 1)) * pw))
                yy_y = int(round(pmid - clamp(yv / 60.0, -1.0, 1.0) * (ph * 0.45)))
                yy_p = int(round(pmid - clamp(pv / 45.0, -1.0, 1.0) * (ph * 0.45)))
                yaw_pts.append((xx, yy_y))
                pitch_pts.append((xx, yy_p))
                if blk and val:
                    cv2.line(canvas, (xx, py0 + 1), (xx, py0 + max(4, int(round(7 * s)))), (110, 210, 255), 1)

            yaw_col = (255, 212, 62) if is_valid else (96, 114, 134)
            pitch_col = (52, 194, 255) if is_valid else (84, 96, 112)
            cv2.polylines(canvas, [np.array(yaw_pts, dtype=np.int32)], False, yaw_col, max(1, int(round(1.5 * s))), cv2.LINE_AA)
            cv2.polylines(canvas, [np.array(pitch_pts, dtype=np.int32)], False, pitch_col, max(1, int(round(1.4 * s))), cv2.LINE_AA)

        if not is_valid:
            badge_txt, badge_col = "STANDBY", (150, 164, 184, 255)
        elif is_blink:
            badge_txt, badge_col = "BLINK", (255, 200, 88, 255)
        elif ang_vel >= 95.0:
            badge_txt, badge_col = "SACCADE", (255, 112, 112, 255)
        else:
            badge_txt, badge_col = "FIXATION", (112, 232, 182, 255)

        if _HAS_PIL and self._f_hdr is not None:
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            d.text((int(7 * s), int(4 * s)), "KINEMATICS", font=self._f_hdr, fill=(210, 224, 240, 255))
            d.text((w - int(54 * s), int(5 * s)), badge_txt, font=self._f_micro, fill=badge_col)
            # Tiny channel key (bottom-left inside plot to avoid high-yaw wave overlap)
            d.text((int(11 * s), h - int(34 * s)), "YAW", font=self._f_micro, fill=(90, 220, 255, 220))
            d.text((int(34 * s), h - int(34 * s)), "PCH", font=self._f_micro, fill=(255, 200, 75, 220))
            foot = f"ω {ang_vel:4.0f}°/s | Y/P TRACE"
            d.text((int(7 * s), h - int(15 * s)), foot, font=self._f_tiny, fill=accent_rgba if is_valid else (142, 156, 174, 255))
            _composite_rgba_patch(canvas, ov, x0, y0)

    def _widget_dwell_spectrum(
        self,
        canvas: np.ndarray,
        dec: Any,
        x0: int,
        y0: int,
        w: int,
        h: int,
        ctx: Dict[str, Any],
    ) -> None:
        """Top: 30-bar MobileGaze yaw probability spectrum. Bottom: Lock Dwell & 3-segment attention bar."""
        s = ctx["scale"]
        accent_bgr = ctx["accent_bgr"]
        accent_rgba = ctx["accent_rgba"]
        is_valid = bool(getattr(dec, "valid", True))
        dwell_s = float(getattr(dec, "lock_dwell_s", 0.0)) if is_valid else 0.0
        glint_ratio = clamp(float(getattr(dec, "glint_ratio", 0.0)), 0.0, 1.0)
        att = getattr(dec, "attention_ratios", (0.0, 0.0, 1.0))
        if att is None or len(att) != 3:
            att = (0.0, 0.0, 1.0)
        r_hit, r_cam, r_off = (max(0.0, float(att[0])), max(0.0, float(att[1])), max(0.0, float(att[2])))
        r_sum = max(1e-6, r_hit + r_cam + r_off)
        r_hit, r_cam, r_off = r_hit / r_sum, r_cam / r_sum, r_off / r_sum

        spec = getattr(dec, "yaw_spectrum_30", ())
        if spec is None or len(spec) != 30:
            yaw_c = float(getattr(dec, "yaw_deg", 0.0)) if is_valid else 0.0
            spec = tuple(
                math.exp(-0.5 * (((-90.0 + (i + 0.5) * 6.0) - yaw_c) / 11.5) ** 2) if is_valid else 0.05
                for i in range(30)
            )

        self._draw_glass_panel(canvas, x0, y0, w, h, accent_bgr, alpha=0.82)

        # Top half: 30-bar equalizer spectrum
        sx0 = x0 + int(round(9 * s))
        sx1 = x0 + w - int(round(9 * s))
        sy_top = y0 + int(round(25 * s))
        sy_bot = y0 + int(round(68 * s))
        sw = max(30, sx1 - sx0)
        sh = max(16, sy_bot - sy_top)
        cv2.line(canvas, (sx0, sy_bot), (sx1, sy_bot), (56, 72, 92), 1)

        n_bars = 30
        step = sw / float(n_bars)
        bar_w = max(2, int(math.floor(step - 1)))
        peak_idx = int(np.argmax(spec)) if is_valid else -1

        for i in range(n_bars):
            val = clamp(float(spec[i]), 0.0, 1.0)
            bh = max(2, int(round(val * sh))) if is_valid else 2
            bx = int(round(sx0 + i * step))
            by = sy_bot - bh
            if not is_valid:
                col = (74, 86, 102)
            elif i == peak_idx:
                col = _BGR_GOLD if dec.is_hit else (255, 240, 180)
            else:
                gain = 0.35 + 0.65 * val
                col = (int(accent_bgr[0] * gain), int(accent_bgr[1] * gain), int(accent_bgr[2] * gain))
            cv2.rectangle(canvas, (bx, by), (bx + bar_w - 1, sy_bot - 1), col, -1)
            if i == peak_idx and is_valid:
                cv2.circle(canvas, (bx + bar_w // 2, max(sy_top, by - 2)), 2, (255, 255, 255), -1, cv2.LINE_AA)

        # Bottom half: 3-segment proportional attention bar
        ax0 = sx0
        ax1 = sx1
        ay0 = y0 + int(round(104 * s))
        ay1 = ay0 + max(7, int(round(10 * s)))
        aw = max(20, ax1 - ax0)
        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (34, 44, 58), -1)
        w_hit = int(round(aw * r_hit))
        w_cam = int(round(aw * r_cam))
        w_off = max(0, aw - w_hit - w_cam)
        cur_x = ax0
        if w_hit > 0:
            cv2.rectangle(canvas, (cur_x, ay0), (cur_x + w_hit, ay1), _BGR_GOLD if is_valid else (110, 118, 128), -1)
            cur_x += w_hit
        if w_cam > 0:
            cv2.rectangle(canvas, (cur_x, ay0), (cur_x + w_cam, ay1), (242, 224, 140) if is_valid else (92, 102, 114), -1)
            cur_x += w_cam
        if w_off > 0:
            cv2.rectangle(canvas, (cur_x, ay0), (ax1, ay1), (86, 108, 134), -1)
        cv2.rectangle(canvas, (ax0, ay0), (ax1, ay1), (64, 78, 98), 1)

        if _HAS_PIL and self._f_hdr is not None:
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            d.text((int(7 * s), int(4 * s)), "NEURAL & DWELL", font=self._f_hdr, fill=(210, 224, 240, 255))
            # Axis labels under spectrum
            d.text((int(8 * s), int(70 * s)), "-90°", font=self._f_micro, fill=(138, 152, 172, 255))
            d.text((int(w * 0.44), int(70 * s)), "CAM", font=self._f_micro, fill=(170, 186, 206, 255))
            d.text((w - int(28 * s), int(70 * s)), "+90°", font=self._f_micro, fill=(138, 152, 172, 255))

            dwell_col = (255, 218, 112, 255) if (dec.is_hit and is_valid) else (190, 204, 222, 255)
            d.text((int(8 * s), int(86 * s)), f"DWELL {dwell_s:04.2f}s", font=self._f_tiny, fill=dwell_col)
            d.text((w - int(54 * s), int(86 * s)), f"GLT {glint_ratio * 100:2.0f}%", font=self._f_tiny, fill=(156, 182, 210, 255))

            p_hit = int(round(r_hit * 100))
            p_cam = int(round(r_cam * 100))
            p_off = max(0, 100 - p_hit - p_cam)
            d.text((int(8 * s), h - int(15 * s)), f"T{p_hit:02d}%  C{p_cam:02d}%  O{p_off:02d}%", font=self._f_tiny, fill=accent_rgba if is_valid else (142, 156, 174, 255))
            _composite_rgba_patch(canvas, ov, x0, y0)

    # ------------------------------------------------------------------
    # Dock Layout & Reflow Engine
    # ------------------------------------------------------------------

    def _draw_hud_panels(
        self,
        canvas: np.ndarray,
        dec: Any,
        eye_pip: Optional[np.ndarray],
        accent_bgr: Tuple[int, int, int],
    ) -> None:
        s = self.scale
        margin_x = int(round(18 * s))
        top_y = int(round(16 * s))
        dock_h = int(round(138 * s))
        dock_y = self.img_h - dock_h - int(round(18 * s))
        gap_l = int(round(10 * s))
        gap_r = int(round(8 * s))

        ctx: Dict[str, Any] = {
            "eye_pip": eye_pip,
            "accent_bgr": accent_bgr,
            "accent_rgba": (accent_bgr[2], accent_bgr[1], accent_bgr[0], 255),
            "is_standby": not bool(getattr(dec, "valid", True)),
            "scale": s,
        }

        top_left_w: List[str] = []
        bot_left_w: List[str] = []
        bot_right_w: List[str] = []
        for name in self._active_widgets:
            spec = self._widgets.get(name)
            if spec is None:
                continue
            dock = spec["dock"]
            if dock == "top_left":
                top_left_w.append(name)
            elif dock == "bottom_left":
                bot_left_w.append(name)
            elif dock == "bottom_right":
                bot_right_w.append(name)

        # Top-Left dock (vertical stack if multiple)
        cy = top_y
        for name in top_left_w:
            spec = self._widgets[name]
            ww = int(round(spec["width_px"] * s))
            wh = int(round(60 * s))
            spec["fn"](canvas, dec, margin_x, cy, ww, wh, ctx)
            cy += wh + int(round(8 * s))

        # Bottom-Left dock (left -> right reflow)
        cx = margin_x
        for name in bot_left_w:
            spec = self._widgets[name]
            ww = int(round(spec["width_px"] * s))
            spec["fn"](canvas, dec, cx, dock_y, ww, dock_h, ctx)
            cx += ww + gap_l

        # Bottom-Right dock (right-aligned reflow, order preserved left -> right)
        if bot_right_w:
            widths = [int(round(self._widgets[n]["width_px"] * s)) for n in bot_right_w]
            total_w = sum(widths) + gap_r * (len(widths) - 1)
            rx = self.img_w - margin_x - total_w
            for name, ww in zip(bot_right_w, widths):
                spec = self._widgets[name]
                spec["fn"](canvas, dec, rx, dock_y, ww, dock_h, ctx)
                rx += ww + gap_r

    # ------------------------------------------------------------------
    # Frame Entry Point
    # ------------------------------------------------------------------

    def render_frame(self, frame_bgr: np.ndarray, decision: Any) -> np.ndarray:
        canvas = frame_bgr.copy()
        if bool(getattr(decision, "is_scene_cut", False)):
            self._scene_sync_countdown = 4

        if not getattr(decision, "valid", False):
            self._draw_hud_panels(canvas, decision, None, _BGR_STANDBY)
            if self._scene_sync_countdown > 0:
                self._draw_scene_sync_badge(canvas)
                self._scene_sync_countdown -= 1
            return canvas

        state = str(decision.state)
        if decision.is_hit:
            beam_bgr = _BGR_GOLD
        elif state == STATE_CAMERA:
            beam_bgr = _BGR_CYAN_CAM
        else:
            beam_bgr = _BGR_CYAN_ELECTRIC

        s = self.scale
        pip_w, pip_h = int(round(226 * s)), int(round(138 * s))

        # 1. Crop clean 1:1 EYE(S) PiP BEFORE drawing laser beams onto canvas
        eye_pip = None
        if "eye_pip" in self._active_widgets:
            eye_pip = self._crop_eye_pip_1to1(
                frame_bgr,
                tuple(decision.eye_box),
                tuple(decision.left_iris),
                tuple(decision.right_iris),
                tuple(decision.end_pt),
                beam_bgr,
                pip_w,
                pip_h,
            )

        # 2. Draw dual converging glow lasers inside tight ROI
        l_pt = tuple(decision.left_iris)
        r_pt = tuple(decision.right_iris)
        end_pt = tuple(decision.end_pt)
        mid_eye = (0.5 * (l_pt[0] + r_pt[0]), 0.5 * (l_pt[1] + r_pt[1]))
        self._draw_dual_glow_beams(canvas, l_pt, r_pt, end_pt, beam_bgr)

        # 3. State-specific terminal VFX
        cast_mode = str(getattr(decision, "cast_mode", "duo")).lower()
        active_label = str(getattr(decision, "active_target_label", "SUBJ B") or "SUBJ B")
        if decision.is_hit:
            self._draw_hit_reticle(
                canvas,
                end_pt,
                beam_bgr,
                int(decision.frame_idx),
                float(decision.dist_m),
                state,
                float(decision.shooter_cx),
                target_label=active_label,
                cast_mode=cast_mode,
            )
        elif state == STATE_CAMERA:
            self._draw_camera_ring(canvas, end_pt, beam_bgr)
        else:
            self._draw_perspective_rings(canvas, mid_eye, end_pt, beam_bgr)

        # 4. Modular HUD docks (top_left, bottom_left, bottom_right)
        self._draw_hud_panels(canvas, decision, eye_pip, beam_bgr)

        # 5. Subtle SCENE SYNC badge for 4 frames post cut
        if self._scene_sync_countdown > 0:
            self._draw_scene_sync_badge(canvas)
            self._scene_sync_countdown -= 1

        return canvas
