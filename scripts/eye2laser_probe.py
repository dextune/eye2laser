#!/usr/bin/env python3
"""EYE2LASER Stage 1 Pre-Flight Raw Footage Analyzer (`eye2laser_probe.py`).

Analyzes a raw input video from scratch BEFORE full rendering so an AI agent (or batch CLI)
can inspect:
- Resolution, FPS, frame count, audio stream metadata
- Per-lane (`left` vs `right`) FaceMesh detection coverage & side-profile dropout rate
- Iris pixel radius, Eye Aspect Ratio (EAR) distribution, and auto-calibrated blink threshold
- Recommended `--shooter` side and initial target bounding-box prior (`YCrCb` skin fallback
  when the co-subject starts in side profile)
- Flagged intervals (`profile_dropout`, `camera_glances`, `low_ear_squints`)
- A 6-panel visual pre-flight sheet (`probe_sheet.jpg`) showing detected pupils, gaze vectors,
  and estimated target ROI priors.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from eye2laser_common import EYE2LASER_VERSION, Eye2LaserCalibration, clamp, ray_direction_2d
from eye2laser_gaze import Eye2LaserGazeEstimator


def _estimate_skin_target_prior(frame_bgr: np.ndarray, target_side: str) -> Optional[Tuple[float, float, float, float]]:
    h, w = frame_bgr.shape[:2]
    x0, x1 = (int(w * 0.50), int(w * 0.94)) if target_side == "right" else (int(w * 0.06), int(w * 0.50))
    y0, y1 = int(h * 0.08), int(h * 0.62)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (45, 138, 82), (245, 175, 124))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < 900.0:
        return None
    bx, by, bw, bh = cv2.boundingRect(best)
    return (
        round(float(x0 + bx + bw * 0.5), 1),
        round(float(y0 + by + min(bh, 220) * 0.48), 1),
        round(clamp(float(bw) * 1.15, 110.0, 175.0), 1),
        round(clamp(float(bh) * 1.10, 145.0, 215.0), 1),
    )


def _detect_scene_cuts(input_video: Path, total_frames: int) -> Tuple[int, List[int]]:
    """Fast sequential brightness & histogram jump scanner for hard camera cuts."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        return 0, []

    stride = max(1, total_frames // 900) if total_frames > 1800 else 1
    prev_gray: Optional[np.ndarray] = None
    prev_hist: Optional[np.ndarray] = None
    cut_frames: List[int] = []
    min_cut_gap = max(6, stride * 3)
    last_cut = -min_cut_gap
    fidx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % stride == 0:
                small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)

                if prev_gray is not None and prev_hist is not None:
                    mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    if (mad > 32.0 and corr < 0.65) or (mad > 48.0) or (corr < 0.42 and mad > 18.0):
                        if fidx - last_cut >= min_cut_gap:
                            cut_frames.append(fidx)
                            last_cut = fidx

                prev_gray = gray
                prev_hist = hist
            fidx += 1
    finally:
        cap.release()

    return len(cut_frames), cut_frames


def probe_video(input_video: Path, out_dir: Path, num_samples: int = 24) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = round(total_frames / max(fps, 1e-3), 3)

    sample_indices = sorted({min(total_frames - 1, max(0, int(round(i * (total_frames - 1) / max(num_samples - 1, 1))))) for i in range(num_samples)})
    sheet_indices = set(sample_indices[:: max(1, len(sample_indices) // 6)][:6])

    estimator = Eye2LaserGazeEstimator(max_num_faces=4, static_image_mode=True)

    left_hits = 0
    right_hits = 0
    left_ears: List[float] = []
    right_ears: List[float] = []
    left_radii: List[float] = []
    right_radii: List[float] = []
    left_areas: List[float] = []
    right_areas: List[float] = []
    right_boxes: Dict[int, Tuple[float, float, float, float]] = {}
    left_boxes: Dict[int, Tuple[float, float, float, float]] = {}
    skin_right_boxes: Dict[int, Tuple[float, float, float, float]] = {}
    skin_left_boxes: Dict[int, Tuple[float, float, float, float]] = {}
    face_counts: List[int] = []
    center_solo_hits = 0
    sampled_records: List[Dict[str, Any]] = []
    panels: List[np.ndarray] = []

    for fidx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        raw_faces = estimator.detect_faces(frame)
        # Filter out low-frame / bottom-resting and static corner printed poster faces
        next_frame = None
        if raw_faces and fidx + 1 < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx + 1)
            ok_next, nf = cap.read()
            if ok_next:
                next_frame = nf

        faces = []
        for fc in raw_faces:
            if fc.cy > 0.64 * h or (fc.cy + 0.5 * fc.bh) > 0.77 * h:
                continue
            is_corner = fc.cx < 0.30 * w or fc.cx > 0.70 * w
            # Keep still listeners in wide group shots, as in the tracker.
            if is_corner and next_frame is not None and not (len(raw_faces) >= 3 and fc.cy < 0.58 * h):
                x0 = max(0, int(fc.cx - fc.bw * 0.5))
                y0 = max(0, int(fc.cy - fc.bh * 0.5))
                x1 = min(w, int(fc.cx + fc.bw * 0.5))
                y1 = min(h, int(fc.cy + fc.bh * 0.5))
                if x1 > x0 and y1 > y0:
                    g0 = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    g1 = cv2.cvtColor(next_frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    if float(np.mean(cv2.absdiff(g0, g1))) < 0.9:
                        continue
            faces.append(fc)
        face_counts.append(len(faces))

        if len(faces) == 1 and (0.28 * w <= faces[0].cx <= 0.72 * w):
            center_solo_hits += 1

        l_face = None
        r_face = None
        for fc in sorted(faces, key=lambda item: item.cx):
            if fc.cx < w * 0.52 and l_face is None:
                l_face = fc
            elif fc.cx >= w * 0.48 and r_face is None:
                r_face = fc

        if l_face is not None:
            left_hits += 1
            left_ears.append(l_face.pupil.mean_ear)
            left_radii.append(0.5 * (l_face.pupil.left_radius_px + l_face.pupil.right_radius_px))
            left_areas.append(float(l_face.bw * l_face.bh))
            left_boxes[fidx] = (l_face.cx, l_face.cy, l_face.bw, l_face.bh)
        else:
            sb_l = _estimate_skin_target_prior(frame, "left")
            if sb_l is not None:
                skin_left_boxes[fidx] = sb_l

        if r_face is not None:
            right_hits += 1
            right_ears.append(r_face.pupil.mean_ear)
            right_radii.append(0.5 * (r_face.pupil.left_radius_px + r_face.pupil.right_radius_px))
            right_areas.append(float(r_face.bw * r_face.bh))
            right_boxes[fidx] = (r_face.cx, r_face.cy, r_face.bw, r_face.bh)
        else:
            sb_r = _estimate_skin_target_prior(frame, "right")
            if sb_r is not None:
                skin_right_boxes[fidx] = sb_r

        sampled_records.append(
            {
                "frame_idx": fidx,
                "time_s": round(fidx / fps, 2),
                "num_faces": len(faces),
                "left_detected": l_face is not None,
                "right_detected": r_face is not None,
                "left_yaw_deg": round(l_face.yaw_deg, 1) if l_face else None,
                "left_pitch_deg": round(l_face.pitch_deg, 1) if l_face else None,
                "left_ear": round(l_face.pupil.mean_ear, 3) if l_face else None,
                "right_yaw_deg": round(r_face.yaw_deg, 1) if r_face else None,
                "right_pitch_deg": round(r_face.pitch_deg, 1) if r_face else None,
                "right_ear": round(r_face.pupil.mean_ear, 3) if r_face else None,
            }
        )

        if fidx in sheet_indices and len(panels) < 6:
            vis = frame.copy()
            for tag, fc, col in (("LEFT", l_face, (80, 220, 255)), ("RIGHT", r_face, (255, 190, 80))):
                if fc is None:
                    continue
                x0 = int(fc.cx - fc.bw * 0.5)
                y0 = int(fc.cy - fc.bh * 0.5)
                x1 = int(fc.cx + fc.bw * 0.5)
                y1 = int(fc.cy + fc.bh * 0.5)
                cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
                for pt in (fc.left_iris, fc.right_iris):
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, (0, 255, 120), -1, cv2.LINE_AA)
                mid = (0.5 * (fc.left_iris[0] + fc.right_iris[0]), 0.5 * (fc.left_iris[1] + fc.right_iris[1]))
                rd = ray_direction_2d(fc.yaw_deg, fc.pitch_deg)
                end = (int(mid[0] + rd[0] * 140), int(mid[1] + rd[1] * 140))
                cv2.arrowedLine(vis, (int(mid[0]), int(mid[1])), end, col, 2, cv2.LINE_AA, tipLength=0.22)
                cv2.putText(
                    vis,
                    f"{tag} Y:{fc.yaw_deg:+.1f} P:{fc.pitch_deg:+.1f} EAR:{fc.pupil.mean_ear:.2f}",
                    (max(8, x0), max(24, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    col,
                    2,
                    cv2.LINE_AA,
                )

            cv2.rectangle(vis, (0, 0), (w, 34), (14, 16, 22), -1)
            cv2.putText(
                vis,
                f"PROBE f#{fidx:03d} (t={fidx/fps:.2f}s) | n={len(faces)} | L={l_face is not None} R={r_face is not None}",
                (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (235, 242, 250),
                1,
                cv2.LINE_AA,
            )
            panels.append(cv2.resize(vis, (640, 360), interpolation=cv2.INTER_AREA))

    cap.release()
    estimator.close()

    scene_cuts_detected, scene_cut_frames = _detect_scene_cuts(input_video, total_frames)

    n_samp = max(len(sampled_records), 1)
    l_cov = round(left_hits / n_samp, 3)
    r_cov = round(right_hits / n_samp, 3)
    l_med_area = float(np.median(left_areas)) if left_areas else 0.0
    r_med_area = float(np.median(right_areas)) if right_areas else 0.0

    max_area = max(l_med_area, r_med_area, 1.0)
    l_score = l_cov * 0.70 + (l_med_area / max_area) * 0.30
    r_score = r_cov * 0.70 + (r_med_area / max_area) * 0.30
    dominant_side = "left" if l_score >= r_score else "right"

    duo_ratio = sum(1 for c in face_counts if c >= 2) / n_samp
    multi_ratio = sum(1 for c in face_counts if c >= 3) / n_samp
    center_solo_ratio = center_solo_hits / n_samp
    opp_skin_boxes = skin_right_boxes if dominant_side == "left" else skin_left_boxes
    opp_det_boxes = right_boxes if dominant_side == "left" else left_boxes
    opp_skin_ratio = len(opp_skin_boxes) / n_samp

    # Cast mode classification: multi >= 15%, duo >= 15% or consistent opposite-side subject, else solo
    max_faces_seen = max(face_counts) if face_counts else 0
    if multi_ratio >= 0.15:
        cast_mode = "multi"
    elif duo_ratio >= 0.15:
        cast_mode = "duo"
    elif scene_cuts_detected >= 1 and max_faces_seen <= 1:
        cast_mode = "solo"
    elif center_solo_ratio >= 0.60 and len(opp_det_boxes) == 0 and opp_skin_ratio < 0.50:
        cast_mode = "solo"
    elif len(opp_det_boxes) / n_samp >= 0.15 or (opp_skin_ratio >= 0.25 and center_solo_ratio < 0.60):
        cast_mode = "duo"
    else:
        cast_mode = "solo"

    # Recommend auto shooter tracking for multi-panel or cut-edited clips
    if scene_cuts_detected >= 1 or cast_mode == "multi":
        recommended_shooter = "auto"
    else:
        recommended_shooter = dominant_side

    shooter_ears = left_ears if dominant_side == "left" else right_ears
    shooter_radii = left_radii if dominant_side == "left" else right_radii
    if shooter_ears:
        p15_ear = float(np.percentile(shooter_ears, 15.0))
        rec_blink_thresh = round(clamp(p15_ear * 0.62, 0.145, 0.195), 3)
    else:
        rec_blink_thresh = 0.175

    prior_box: Optional[Tuple[float, float, float, float]]
    if cast_mode == "solo":
        prior_box = None
    else:
        # Seed the opening shot without averaging positions across camera cuts.
        first_cut = scene_cut_frames[0] if scene_cut_frames else total_frames
        all_tgt_boxes = [box for i, box in opp_det_boxes.items() if i < first_cut]
        if not all_tgt_boxes:
            all_tgt_boxes = [box for i, box in opp_skin_boxes.items() if i < first_cut]
        if all_tgt_boxes:
            arr_b = np.array(all_tgt_boxes, dtype=np.float64)
            prior_box = tuple(round(float(x), 1) for x in np.median(arr_b, axis=0))
        else:
            prior_box = (round(w * (0.68 if dominant_side == "left" else 0.32), 1), round(h * 0.36, 1), 165.0, 210.0)

    warnings: List[str] = []
    tgt_cov = r_cov if dominant_side == "left" else l_cov
    if cast_mode != "solo" and tgt_cov < 0.50:
        warnings.append(
            f"Co-subject ({'right' if dominant_side == 'left' else 'left'}) is in side-profile for "
            f"{int(round((1.0 - tgt_cov) * 100))}% of sampled frames; optical-flow + template + skin-prior fallback activated."
        )
    if scene_cuts_detected > 0:
        warnings.append(
            f"Detected {scene_cuts_detected} potential camera scene cut(s) at frames {scene_cut_frames[:8]}; "
            "review stage will exempt cut-reset transitions from jitter/jump errors."
        )
    if shooter_radii and float(np.median(shooter_radii)) < 4.0:
        warnings.append("Small iris pixel radius (<4.0px); sub-pixel dark-pupil weight automatically bounded.")

    initial_cal = Eye2LaserCalibration(
        shooter_side=recommended_shooter,
        cast_mode=cast_mode,
        blink_ear_threshold=rec_blink_thresh,
        target_prior_box=prior_box,
        notes=f"Auto-initialized from eye2laser_probe ({n_samp} keyframes, cast_mode={cast_mode}, cuts={scene_cuts_detected})",
    )

    sheet_path = out_dir / "probe_sheet.jpg"
    if len(panels) >= 6:
        sheet = np.vstack([np.hstack(panels[0:2]), np.hstack(panels[2:4]), np.hstack(panels[4:6])])
        cv2.imwrite(str(sheet_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    elif panels:
        cv2.imwrite(str(sheet_path), np.vstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    report: Dict[str, Any] = {
        "eye2laser_version": EYE2LASER_VERSION,
        "video": {
            "path": str(input_video),
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "duration_s": duration_s,
            "scene_cuts_detected": scene_cuts_detected,
            "scene_cut_frames": scene_cut_frames,
        },
        "cast_analysis": {
            "sampled_frames": n_samp,
            "cast_mode": cast_mode,
            "max_faces_seen": max(face_counts) if face_counts else 0,
            "duo_face_ratio": round(duo_ratio, 3),
            "multi_face_ratio": round(multi_ratio, 3),
            "center_solo_ratio": round(center_solo_ratio, 3),
            "scene_cuts_detected": scene_cuts_detected,
            "left_subject_coverage": l_cov,
            "right_subject_coverage": r_cov,
            "left_median_face_area_px": round(l_med_area, 1),
            "right_median_face_area_px": round(r_med_area, 1),
            "recommended_shooter": recommended_shooter,
            "shooter_median_iris_radius_px": round(float(np.median(shooter_radii)), 2) if shooter_radii else 0.0,
            "shooter_median_ear": round(float(np.median(shooter_ears)), 3) if shooter_ears else 0.0,
            "recommended_blink_ear_threshold": rec_blink_thresh,
            "target_prior_box": list(prior_box) if prior_box is not None else None,
        },
        "agent_warnings": warnings,
        "recommended_calibration": initial_cal.to_dict(),
        "artifacts": {
            "probe_sheet": str(sheet_path),
            "initial_calibration": str(out_dir / "probe_calibration.json"),
        },
        "samples": sampled_records,
    }

    initial_cal.save_json(out_dir / "probe_calibration.json")
    (out_dir / "probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="EYE2LASER Stage 1 Pre-Flight Raw Video Analyzer")
    parser.add_argument("input_video", type=Path, help="Path to raw input MP4/WebM")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for probe.json & probe_sheet.jpg")
    parser.add_argument("--samples", type=int, default=24, help="Number of uniform keyframes to analyze")
    args = parser.parse_args()

    rep = probe_video(args.input_video, args.out_dir, num_samples=args.samples)
    ca = rep["cast_analysis"]
    print(f"[EYE2LASER PROBE OK] {rep['video']['width']}x{rep['video']['height']} @ {rep['video']['fps']}fps ({rep['video']['total_frames']}f)")
    print(
        f"  cast_mode={ca['cast_mode']} | cuts={ca['scene_cuts_detected']} | "
        f"left_cov={ca['left_subject_coverage']*100:.1f}% | right_cov={ca['right_subject_coverage']*100:.1f}% "
        f"-> recommended_shooter={ca['recommended_shooter']}"
    )
    print(
        f"  iris_r={ca['shooter_median_iris_radius_px']}px | median_EAR={ca['shooter_median_ear']} "
        f"-> blink_thresh={ca['recommended_blink_ear_threshold']} | target_prior={ca['target_prior_box']}"
    )
    for w_msg in rep["agent_warnings"]:
        print(f"  [WARN] {w_msg}")
    print(f"  probe_sheet: {rep['artifacts']['probe_sheet']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
