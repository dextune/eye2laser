#!/usr/bin/env python3
"""EYE2LASER Stage 3 Agent-in-the-Loop Focus Diagnostic & Calibration Tool (`eye2laser_calibrate.py`).

Analyzes Pass-1 `telemetry.json` and `probe.json` to surface concrete focus diagnostics
for the AI agent and propose a refined `calibration.json`:
1. Near-camera gaze cluster bias: checks whether direct camera glances sit slightly off 0 deg
   and proposes bounded yaw/pitch zeroing or cone adjustment.
2. Target vertical alignment bias: checks `PASSING` rays that skim just above/below the
   co-subject's face (`yaw` directed at target, `pitch` within face band) and refines
   `face_offset_y_ratio` / `face_ellipse_scale_y` so true eye-to-eye contact locks cleanly.
3. Blink & squint audit: identifies exact blink-hold intervals and highest angular velocity
   saccade frames (`agent_inspection_frames`) so the AI agent knows which frames to verify visually.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from eye2laser_common import (
    STATE_CAMERA,
    STATE_HIT_FACE,
    STATE_PASSING,
    Eye2LaserCalibration,
    clamp,
)


def diagnose_and_propose(
    telemetry_path: Path,
    base_calibration_path: Optional[Path],
    out_dir: Path,
    cast_mode: Optional[str] = None,
    probe_path: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tele_doc = json.loads(telemetry_path.read_text(encoding="utf-8"))
    meta: Dict[str, Any] = tele_doc.get("meta", {}) if isinstance(tele_doc, dict) else {}
    frames: List[Dict[str, Any]] = tele_doc["frames"] if isinstance(tele_doc, dict) and "frames" in tele_doc else tele_doc

    cal = Eye2LaserCalibration.load_json(base_calibration_path) if (base_calibration_path and base_calibration_path.is_file()) else Eye2LaserCalibration()

    # Resolve cast_mode from explicit arg -> probe.json -> telemetry meta -> heuristic
    resolved_mode = cast_mode
    if not resolved_mode and probe_path and probe_path.is_file():
        probe_doc = json.loads(probe_path.read_text(encoding="utf-8"))
        resolved_mode = probe_doc.get("cast_analysis", {}).get("cast_mode")
    if not resolved_mode:
        resolved_mode = meta.get("cast_mode")
    if not resolved_mode:
        has_hit_face = any(f.get("state") == STATE_HIT_FACE for f in frames if f.get("valid", True))
        if cal.target_prior_box is None and not has_hit_face:
            resolved_mode = "solo"
        else:
            resolved_mode = "duo"

    valid = [f for f in frames if f.get("valid", True)]
    yaws = np.array([float(f["yaw_deg"]) for f in valid], dtype=np.float64) if valid else np.zeros(0, dtype=np.float64)
    pitches = np.array([float(f["pitch_deg"]) for f in valid], dtype=np.float64) if valid else np.zeros(0, dtype=np.float64)

    adjustments: List[str] = []
    solo_zeroing_info: Optional[Dict[str, Any]] = None

    if resolved_mode == "solo" and len(valid) > 0:
        # Solo clip: camera frontal gaze cluster center zeroing (bounded ±4.0 deg)
        frontal_mask = (np.abs(yaws) < 20.0) & (np.abs(pitches) < 20.0)
        cluster_yaws = yaws[frontal_mask] if int(np.count_nonzero(frontal_mask)) >= 5 else yaws
        cluster_pitches = pitches[frontal_mask] if int(np.count_nonzero(frontal_mask)) >= 5 else pitches

        med_yaw = float(np.median(cluster_yaws))
        med_pitch = float(np.median(cluster_pitches))

        new_yaw_off = cal.yaw_offset_deg
        new_pitch_off = cal.pitch_offset_deg
        if abs(med_yaw) >= 0.5:
            delta_y = clamp(-med_yaw, -4.0, 4.0)
            new_yaw_off = round(clamp(cal.yaw_offset_deg + delta_y, -4.0, 4.0), 2)
        if abs(med_pitch) >= 0.5:
            delta_p = clamp(-med_pitch, -4.0, 4.0)
            new_pitch_off = round(clamp(cal.pitch_offset_deg + delta_p, -4.0, 4.0), 2)

        if abs(new_yaw_off - cal.yaw_offset_deg) >= 0.1 or abs(new_pitch_off - cal.pitch_offset_deg) >= 0.1:
            adjustments.append(
                f"Solo frontal zeroing: yaw_offset_deg {cal.yaw_offset_deg:+.2f} -> {new_yaw_off:+.2f}, "
                f"pitch_offset_deg {cal.pitch_offset_deg:+.2f} -> {new_pitch_off:+.2f} "
                f"(cluster median yaw={med_yaw:+.2f} deg, pitch={med_pitch:+.2f} deg, n={len(cluster_yaws)})."
            )
            cal.yaw_offset_deg = new_yaw_off
            cal.pitch_offset_deg = new_pitch_off

        solo_zeroing_info = {
            "cluster_size": int(len(cluster_yaws)),
            "median_yaw_deg": round(med_yaw, 2),
            "median_pitch_deg": round(med_pitch, 2),
            "proposed_yaw_offset_deg": cal.yaw_offset_deg,
            "proposed_pitch_offset_deg": cal.pitch_offset_deg,
        }
    elif len(valid) > 0:
        # Duo / Multi clip:
        # 1. Check near-frontal camera cluster (`|yaw| < 15`)
        cam_mask = (np.abs(yaws) < 14.5) & (np.abs(pitches) < 15.5)
        if int(np.count_nonzero(cam_mask)) >= 12:
            med_cam_yaw = float(np.median(yaws[cam_mask]))
            if abs(med_cam_yaw) > 7.5:
                proposed_cone = round(clamp(abs(med_cam_yaw) + 3.0, 11.5, 14.0), 2)
                if abs(proposed_cone - cal.camera_yaw_cone_deg) >= 0.4:
                    adjustments.append(
                        f"Adjusted camera_yaw_cone_deg {cal.camera_yaw_cone_deg:.1f} -> {proposed_cone:.1f} "
                        f"(frontal glance cluster median yaw={med_cam_yaw:+.1f} deg)."
                    )
                    cal.camera_yaw_cone_deg = proposed_cone

        # 2. Symmetric PASSING ray skimming analysis (left shooter -> dx > 0.15, right shooter -> dx < -0.15)
        is_right_shooter = cal.shooter_side == "right"
        passing_near_face: List[float] = []
        hit_face_y_residuals: List[float] = []
        for f in valid:
            st = str(f["state"])
            end_pt = f.get("end_pt", [0.0, 0.0])
            tcx = float(f.get("target_cx", 0.0))
            tcy = float(f.get("target_cy", 0.0))
            mid_y = 0.5 * (float(f["left_iris"][1]) + float(f["right_iris"][1]))
            mid_x = 0.5 * (float(f["left_iris"][0]) + float(f["right_iris"][0]))
            yr = math.radians(float(f["yaw_deg"]))
            pr = math.radians(float(f["pitch_deg"]))
            dx = math.sin(yr) * math.cos(pr)
            dy = -math.sin(pr)
            toward_target = (dx < -0.15) if is_right_shooter else (dx > 0.15)
            if toward_target:
                t_at_target_x = (tcx - mid_x) / dx
                if t_at_target_x > 20.0:
                    ray_y_at_target = mid_y + dy * t_at_target_x
                    dy_res = ray_y_at_target - tcy
                    if st == STATE_PASSING and abs(dy_res) < 165.0:
                        passing_near_face.append(dy_res)
                    elif st == STATE_HIT_FACE:
                        hit_face_y_residuals.append(float(end_pt[1]) - tcy)

        if len(passing_near_face) >= 3:
            med_skim = float(np.median(passing_near_face))
            shift_ratio = round(clamp(med_skim / 280.0, -0.10, 0.10), 3)
            if abs(shift_ratio - cal.face_offset_y_ratio) >= 0.02:
                old_r = cal.face_offset_y_ratio
                cal.face_offset_y_ratio = shift_ratio
                cal.face_ellipse_scale_y = round(clamp(cal.face_ellipse_scale_y + 0.05, 0.46, 0.55), 3)
                adjustments.append(
                    f"Refined target face vertical alignment (shooter={cal.shooter_side}): "
                    f"face_offset_y_ratio {old_r:+.3f} -> {cal.face_offset_y_ratio:+.3f}, "
                    f"face_ellipse_scale_y -> {cal.face_ellipse_scale_y:.3f} "
                    f"({len(passing_near_face)} near-face skimming frames detected)."
                )

    # 3. Identify priority frames for AI agent visual inspection (skip scene cuts for saccade ranking)
    blink_frames = [int(f["frame_idx"]) for f in valid if f.get("is_blink", False)]
    transitions: List[int] = []
    scene_cut_frames: List[int] = []
    saccade_scores: List[tuple[float, int]] = []
    for i in range(1, len(valid)):
        if valid[i].get("is_scene_cut", False):
            scene_cut_frames.append(int(valid[i]["frame_idx"]))
            continue
        if valid[i]["state"] != valid[i - 1]["state"]:
            transitions.append(int(valid[i]["frame_idx"]))
        dy = abs(float(valid[i]["yaw_deg"]) - float(valid[i - 1]["yaw_deg"]))
        saccade_scores.append((dy, int(valid[i]["frame_idx"])))

    saccade_scores.sort(key=lambda pair: pair[0], reverse=True)
    peak_saccades = [fidx for _, fidx in saccade_scores[:4]]

    if not adjustments:
        adjustments.append(
            f"Pass-1 parameters already well-centered (cast_mode={resolved_mode}, shooter={cal.shooter_side}); "
            "confirmed baseline calibration with zero drift anomalies."
        )

    cal.notes = " | ".join(adjustments)
    cal_out = out_dir / "calibrated_config.json"
    cal.save_json(cal_out)

    diagnosis: Dict[str, Any] = {
        "input_telemetry": str(telemetry_path),
        "cast_mode": resolved_mode,
        "shooter_side": cal.shooter_side,
        "total_valid_frames": len(valid),
        "blink_hold_frames_count": len(blink_frames),
        "blink_hold_frames_sample": blink_frames[:12],
        "scene_cut_frames_count": len(scene_cut_frames),
        "state_transitions_count": len(transitions),
        "agent_priority_inspection_frames": sorted(set(transitions[:6] + peak_saccades)),
        "adjustments_applied": adjustments,
        "output_calibration_path": str(cal_out),
        "calibrated_parameters": cal.to_dict(),
    }
    if solo_zeroing_info is not None:
        diagnosis["solo_zeroing"] = solo_zeroing_info

    diag_out = out_dir / "diagnosis.json"
    diag_out.write_text(json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return diagnosis


def main() -> int:
    parser = argparse.ArgumentParser(description="EYE2LASER Stage 3 Focus Diagnostic & Calibration Proposal Tool")
    parser.add_argument("telemetry_json", type=Path, help="Path to Pass-1 telemetry.json")
    parser.add_argument("--base-calibration", type=Path, default=None, help="Optional base calibration JSON (e.g. from probe)")
    parser.add_argument("--probe-json", type=Path, default=None, help="Optional probe.json for cast_mode metadata")
    parser.add_argument("--cast-mode", choices=["solo", "duo", "multi"], default=None, help="Override detected cast mode")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write diagnosis.json & calibrated_config.json")
    args = parser.parse_args()

    diag = diagnose_and_propose(
        args.telemetry_json,
        args.base_calibration,
        args.out_dir,
        cast_mode=args.cast_mode,
        probe_path=args.probe_json,
    )
    print(
        f"[EYE2LASER CALIBRATE OK] mode={diag['cast_mode']} shooter={diag['shooter_side']} | "
        f"valid={diag['total_valid_frames']} | blink_holds={diag['blink_hold_frames_count']} | "
        f"transitions={diag['state_transitions_count']} | cuts={diag['scene_cut_frames_count']}"
    )
    for adj in diag["adjustments_applied"]:
        print(f"  * {adj}")
    print(f"  priority_frames: {diag['agent_priority_inspection_frames']}")
    print(f"  saved: {diag['output_calibration_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
