#!/usr/bin/env python3
"""EYE2LASER Stage 4 Visual & Quantitative QA Packet Builder (`eye2laser_review.py`).

Generates:
1. `qa_12frames.png` (1920x1440): 12 evenly spaced frames with state, yaw/pitch, EAR/blink, and HIT badges.
2. `qa_focus_strip.png` (1440x1360): 6 key transition/saccade frames displaying
   `[Zoomed Binocular Pupils | Laser Endpoint vs Target ROI | Sub-pixel & Numeric Audit Card]`.
3. `qa_report.json`: Full quantitative audit including valid frame ratio, jitter (`>15 deg/f`),
   target jumps (`>80 px/f`), `HIT_FACE` endpoint accuracy, sub-pixel pupil shift, blink-hold count,
   streaming memory telemetry (`rss_peak_mb`, `python_heap_peak_mb`), and `ffprobe` codec/audio checks.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple
from uuid import uuid4

import cv2
import numpy as np

from eye2laser_common import ALL_EYE2LASER_STATES, STATE_HIT_FACE, clamp_roi


def _probe_media(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_name,codec_type,width,height,pix_fmt,r_frame_rate,sample_rate,channels",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    raw = json.loads(proc.stdout)
    v_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in raw.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = raw.get("format", {})
    return {
        "video_codec": v_stream.get("codec_name", ""),
        "pix_fmt": v_stream.get("pix_fmt", ""),
        "width": int(v_stream.get("width", 0) or 0),
        "height": int(v_stream.get("height", 0) or 0),
        "r_frame_rate": v_stream.get("r_frame_rate", ""),
        "has_audio": a_stream is not None,
        "audio_codec": a_stream.get("codec_name", "") if a_stream else None,
        "audio_sample_rate": int(a_stream.get("sample_rate", 0) or 0) if a_stream else 0,
        "audio_channels": int(a_stream.get("channels", 0) or 0) if a_stream else 0,
        "duration_s": round(float(fmt.get("duration", 0.0) or 0.0), 3),
        "size_bytes": int(fmt.get("size", 0) or 0),
    }


def _select_focus_frames(frames: List[Dict[str, Any]]) -> List[Tuple[int, str]]:
    selected: List[Tuple[int, str]] = []
    seen = set()

    # Check subject selection at the start and after cuts, even when the state is unchanged.
    for row in frames:
        if not selected or row.get("is_scene_cut"):
            fidx = int(row["frame_idx"])
            selected.append((fidx, "scene_cut" if row.get("is_scene_cut") else "first_valid"))
            seen.add(fidx)
            if len(selected) == 4:
                break

    # 1. Distinct state transitions
    for i in range(1, len(frames)):
        prev_st = str(frames[i - 1].get("state"))
        curr_st = str(frames[i].get("state"))
        if curr_st != prev_st and len(selected) < 4:
            fidx = int(frames[i]["frame_idx"])
            if all(abs(fidx - s) >= 4 for s in seen):
                selected.append((fidx, f"{prev_st}->{curr_st}"))
                seen.add(fidx)

    # 2. Peak angular velocity frames (excluding scene-cut resets)
    deltas: List[Tuple[float, int]] = []
    for i in range(1, len(frames)):
        if frames[i].get("is_scene_cut") or frames[i]["frame_idx"] != frames[i - 1]["frame_idx"] + 1:
            continue
        dy = abs(float(frames[i]["yaw_deg"]) - float(frames[i - 1]["yaw_deg"]))
        dp = abs(float(frames[i]["pitch_deg"]) - float(frames[i - 1]["pitch_deg"]))
        deltas.append((max(dy, dp), int(frames[i]["frame_idx"])))
    for dval, fidx in sorted(deltas, reverse=True):
        if len(selected) >= 6:
            break
        if all(abs(fidx - s) >= 5 for s in seen):
            selected.append((fidx, f"saccade={dval:.1f}deg"))
            seen.add(fidx)

    # 3. Uniform fallback
    if len(selected) < 6 and frames:
        step = max(1, len(frames) // 7)
        for k in range(1, 8):
            if len(selected) >= 6:
                break
            fidx = int(frames[min(len(frames) - 1, k * step)]["frame_idx"])
            if fidx not in seen:
                selected.append((fidx, "uniform_sample"))
                seen.add(fidx)

    selected.sort(key=lambda pair: pair[0])
    return selected[:6]


def run_qa_audit(
    rendered_video: Path,
    telemetry_json: Path,
    out_dir: Path,
    jitter_deg_limit: float = 15.0,
    target_jump_px_limit: float = 80.0,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_rep = out_dir / "qa_report.json"
    # A failed rerun must not leave the previous report eligible for approval.
    p_rep.unlink(missing_ok=True)
    tele_doc = json.loads(telemetry_json.read_text(encoding="utf-8"))
    meta = tele_doc.get("meta", {}) if isinstance(tele_doc, dict) else {}
    rows: List[Dict[str, Any]] = tele_doc["frames"] if isinstance(tele_doc, dict) and "frames" in tele_doc else tele_doc

    total = len(rows)
    if not total or meta.get("frames", total) != total or any(r.get("frame_idx") != i for i, r in enumerate(rows)):
        raise ValueError("Expected non-empty telemetry with consecutive frame indices starting at zero")
    valid_rows = [r for r in rows if r.get("valid", True)]
    occluded_frames = sum(
        1 for r in rows if not r.get("valid", True) and r.get("status_label") == "PROFILE / OCCLUDED"
    )
    valid_ratio = len(valid_rows) / total
    accounted_ratio = (len(valid_rows) + occluded_frames) / total

    state_counts: Dict[str, int] = {st: 0 for st in ALL_EYE2LASER_STATES}
    for r in valid_rows:
        st = str(r.get("state", "UNKNOWN"))
        state_counts[st] = state_counts.get(st, 0) + 1

    jitter_events = []
    target_jumps = []
    dyaws = []
    dpitches = []
    scene_cut_resets_count = sum(1 for r in rows if r.get("is_scene_cut", False))
    for i in range(1, len(valid_rows)):
        p, c = valid_rows[i - 1], valid_rows[i]
        if int(c["frame_idx"]) - int(p["frame_idx"]) != 1:
            continue
        if bool(c.get("is_scene_cut", False)):
            continue
        dy = abs(float(c["yaw_deg"]) - float(p["yaw_deg"]))
        dp = abs(float(c["pitch_deg"]) - float(p["pitch_deg"]))
        dyaws.append(dy)
        dpitches.append(dp)
        if dy > jitter_deg_limit or dp > jitter_deg_limit:
            jitter_events.append({"frame_idx": int(c["frame_idx"]), "dyaw": round(dy, 2), "dpitch": round(dp, 2)})

        dtgt = math.hypot(float(c["target_cx"]) - float(p["target_cx"]), float(c["target_cy"]) - float(p["target_cy"]))
        if dtgt > target_jump_px_limit:
            target_jumps.append({"frame_idx": int(c["frame_idx"]), "jump_px": round(dtgt, 2)})

    hit_errs = [
        math.hypot(float(r["end_pt"][0]) - float(r["target_cx"]), float(r["end_pt"][1]) - float(r["target_cy"]))
        for r in valid_rows
        if r.get("state") == STATE_HIT_FACE
    ]
    sub_shifts = [float(r.get("subpixel_shift_px", 0.0)) for r in valid_rows]
    blink_count = sum(1 for r in valid_rows if r.get("is_blink", False))

    media_info = _probe_media(rendered_video)

    # Read required frames in a single sequential pass over rendered_video (O(1) memory)
    idx_12 = sorted({min(total - 1, max(0, int(round((k + 0.5) * total / 12.0)))) for k in range(12)})
    while len(idx_12) < 12:
        idx_12.append(idx_12[-1])
    focus_pairs = _select_focus_frames(valid_rows)
    focus_map = {fidx: reason for fidx, reason in focus_pairs}
    wanted = set(idx_12) | set(focus_map.keys())

    captured: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(rendered_video))
    f_cur = 0
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        if f_cur in wanted:
            captured[f_cur] = frm
        f_cur += 1
    cap.release()
    if f_cur != total:
        raise ValueError(f"Frame count mismatch: decoded {f_cur} video frames for {total} telemetry rows")

    # Build 12-frame 3x4 contact sheet (1920x1440)
    cells_12 = []
    for fidx in idx_12[:12]:
        frm = captured[fidx]
        thumb = cv2.resize(frm, (640, 360), interpolation=cv2.INTER_AREA)
        r = rows[fidx]
        st = str(r.get("state", "?"))
        hit_s = "HIT" if r.get("is_hit") else "MISS"
        bar_col = (60, 210, 95) if r.get("is_hit") else ((230, 195, 70) if st == "CAMERA" else (240, 165, 65))
        hdr_bar = np.full((28, 640, 3), (12, 14, 19), dtype=np.uint8)
        cv2.rectangle(hdr_bar, (0, 26), (640, 28), bar_col, -1)
        hdr = (
            f"t={r.get('time_s', 0.0):4.1f}s | f#{fidx:03d} | {st} ({hit_s}) | "
            f"y={r.get('yaw_deg', 0.0):+.1f} p={r.get('pitch_deg', 0.0):+.1f} ear={r.get('mean_ear', 0.30):.2f}"
        )
        cv2.putText(hdr_bar, hdr, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_col, 1, cv2.LINE_AA)
        cells_12.append(np.vstack([hdr_bar, thumb]))

    rows_3x4 = [np.hstack(cells_12[r_i * 3 : (r_i + 1) * 3]) for r_i in range(4)]
    sheet_12 = np.vstack(rows_3x4)
    p_12 = out_dir / "qa_12frames.png"
    if not cv2.imwrite(str(p_12), sheet_12):
        raise RuntimeError(f"Failed writing {p_12}")

    # Build 6-frame binocular focus comparison strip (1440x1360)
    strip_rows = []
    title_bar = np.full((40, 1440, 3), (14, 17, 23), dtype=np.uint8)
    cv2.putText(title_bar, "BINOCULAR PUPIL (ZOOMED)", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 232, 242), 1, cv2.LINE_AA)
    cv2.putText(title_bar, "LASER ENDPOINT / TARGET ROI", (496, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 232, 242), 1, cv2.LINE_AA)
    cv2.putText(title_bar, "EYE2LASER SUB-PIXEL & STATE AUDIT", (976, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (225, 232, 242), 1, cv2.LINE_AA)
    strip_rows.append(title_bar)

    for fidx, reason in focus_pairs:
        frm = captured[fidx]
        fh, fw = frm.shape[:2]
        r = rows[fidx]
        li = r.get("left_iris", [fw * 0.3, fh * 0.4])
        ri = r.get("right_iris", [fw * 0.36, fh * 0.4])
        ep = r.get("end_pt", [fw * 0.5, fh * 0.4])
        has_target = r.get("target_source") != "none"
        tcx, tcy = (float(r["target_cx"]), float(r["target_cy"])) if has_target else ep

        # Col 1: Zoomed eyes (480x220)
        mx, my = 0.5 * (li[0] + ri[0]), 0.5 * (li[1] + ri[1])
        ex0, ey0, ex1, ey1 = clamp_roi(int(mx - 88), int(my - 40), int(mx + 88), int(my + 40), fw, fh)
        eye_zoom = cv2.resize(frm[ey0:ey1, ex0:ex1], (480, 220), interpolation=cv2.INTER_CUBIC) if (ex1 > ex0 and ey1 > ey0) else np.zeros((220, 480, 3), dtype=np.uint8)

        # Col 2: Endpoint + target ROI (480x220)
        rx_c = int(0.5 * (ep[0] + tcx))
        ry_c = int(0.5 * (ep[1] + tcy))
        half_w = max(160, int(abs(ep[0] - tcx) * 0.68) + 75)
        half_h = max(int(round(half_w * (220.0 / 480.0))), int(abs(ep[1] - tcy) * 0.5) + 32)
        tx0, ty0, tx1, ty1 = clamp_roi(rx_c - half_w, ry_c - half_h, rx_c + half_w, ry_c + half_h, fw, fh)
        roi_view = frm[ty0:ty1, tx0:tx1].copy() if (tx1 > tx0 and ty1 > ty0) else np.zeros((220, 480, 3), dtype=np.uint8)
        if roi_view.size > 0 and (tx1 > tx0 and ty1 > ty0):
            ep_p = (int(ep[0] - tx0), int(ep[1] - ty0))
            if has_target:
                tg_p = (int(tcx - tx0), int(tcy - ty0))
                cv2.line(roi_view, ep_p, tg_p, (40, 230, 255), 1, cv2.LINE_AA)
                cv2.drawMarker(roi_view, tg_p, (80, 240, 110), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)
            cv2.drawMarker(roi_view, ep_p, (60, 140, 255), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
            roi_zoom = cv2.resize(roi_view, (480, 220), interpolation=cv2.INTER_AREA)
        else:
            roi_zoom = np.zeros((220, 480, 3), dtype=np.uint8)

        # Col 3: Numeric & sub-pixel diagnostic card (480x220)
        card = np.full((220, 480, 3), (18, 21, 28), dtype=np.uint8)
        distance = f"{math.hypot(ep[0] - tcx, ep[1] - tcy):.1f} px" if has_target else "N/A"
        target = f"[{tcx:.1f}, {tcy:.1f}]" if has_target else "none"
        lines = [
            (f"f#{fidx:03d} t={r.get('time_s', 0.0):.2f}s [{r.get('state', '?')}]", (110, 235, 145) if r.get("is_hit") else (120, 215, 250)),
            (f"trigger: {reason}", (195, 205, 220)),
            (f"yaw: {r.get('yaw_deg', 0.0):+.2f} deg | pitch: {r.get('pitch_deg', 0.0):+.2f} deg", (230, 236, 245)),
            (f"EAR: {r.get('mean_ear', 0.30):.3f} | blink_hold: {r.get('is_blink', False)}", (210, 220, 235)),
            (f"subpixel_pupil_shift: {r.get('subpixel_shift_px', 0.0):.2f} px | tgt_src: {r.get('target_source', '?')}", (175, 225, 195)),
            (f"is_hit: {r.get('is_hit', False)} | end<->target: {distance}", (105, 210, 255)),
            (f"end_pt: [{ep[0]:.1f}, {ep[1]:.1f}] | target: {target}", (175, 185, 200)),
        ]
        for li_idx, (txt, col) in enumerate(lines):
            cv2.putText(card, txt, (16, 28 + li_idx * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        row_img = np.hstack([eye_zoom, roi_zoom, card])
        cv2.line(row_img, (0, 219), (1439, 219), (45, 52, 65), 1)
        strip_rows.append(row_img)

    strip_img = np.vstack(strip_rows)
    p_strip = out_dir / "qa_focus_strip.png"
    if not cv2.imwrite(str(p_strip), strip_img):
        raise RuntimeError(f"Failed writing {p_strip}")

    checks = {
        "coverage_ok": accounted_ratio >= 0.95 and valid_ratio >= 0.65,
        "h264_yuv420p": media_info["video_codec"] == "h264" and media_info["pix_fmt"] == "yuv420p",
        "audio_matches_input": media_info["has_audio"] == meta.get("input_has_audio", True),
        "jitter_events_zero": len(jitter_events) == 0,
        "target_jumps_zero": len(target_jumps) == 0,
    }

    report = {
        "review_id": uuid4().hex,
        "decoded_frames": f_cur,
        "video_path": str(rendered_video),
        "telemetry_path": str(telemetry_json),
        "total_frames": total,
        "valid_frames": len(valid_rows),
        "occluded_frames": occluded_frames,
        "valid_frame_ratio": round(valid_ratio, 4),
        "accounted_ratio": round(accounted_ratio, 4),
        "scene_cut_resets_count": scene_cut_resets_count,
        "state_distribution": state_counts,
        "pupil_precision": {
            "mean_subpixel_shift_px": round(float(np.mean(sub_shifts)), 3) if sub_shifts else 0.0,
            "p95_subpixel_shift_px": round(float(np.percentile(sub_shifts, 95)), 3) if sub_shifts else 0.0,
            "blink_hold_frames": blink_count,
        },
        "jitter_audit": {
            "threshold_deg_per_frame": jitter_deg_limit,
            "events_count": len(jitter_events),
            "scene_cut_resets_exempted": scene_cut_resets_count,
            "max_dyaw_deg": round(float(max(dyaws)), 2) if dyaws else 0.0,
            "max_dpitch_deg": round(float(max(dpitches)), 2) if dpitches else 0.0,
            "p95_dyaw_deg": round(float(np.percentile(dyaws, 95)), 2) if dyaws else 0.0,
            "events": jitter_events[:10],
        },
        "target_jump_audit": {
            "threshold_px_per_frame": target_jump_px_limit,
            "events_count": len(target_jumps),
            "scene_cut_resets_exempted": scene_cut_resets_count,
            "events": target_jumps[:10],
        },
        "hit_face_focus_error": {
            "count": len(hit_errs),
            "mean_px": round(float(np.mean(hit_errs)), 2) if hit_errs else None,
            "median_px": round(float(np.median(hit_errs)), 2) if hit_errs else None,
            "p95_px": round(float(np.percentile(hit_errs, 95)), 2) if hit_errs else None,
            "max_px": round(float(np.max(hit_errs)), 2) if hit_errs else None,
        },
        "memory_and_runtime": meta.get("memory_and_runtime", {}),
        "ffprobe": media_info,
        "checks": checks,
        "artifacts": {
            "qa_12frames": str(p_12),
            "qa_focus_strip": str(p_strip),
        },
    }

    p_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="EYE2LASER Stage 4 Visual & Quantitative QA Audit")
    parser.add_argument("rendered_video", type=Path, help="Rendered H.264 MP4")
    parser.add_argument("telemetry_json", type=Path, help="Per-frame telemetry JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for QA sheets & qa_report.json")
    parser.add_argument("--jitter-deg", type=float, default=15.0)
    parser.add_argument("--target-jump-px", type=float, default=80.0)
    args = parser.parse_args()

    rep = run_qa_audit(args.rendered_video, args.telemetry_json, args.out_dir, args.jitter_deg, args.target_jump_px)
    hf = rep["hit_face_focus_error"]
    pp = rep["pupil_precision"]
    mem = rep["memory_and_runtime"]
    print("=== EYE2LASER QA AUDIT REPORT ===")
    print(f"Frames:        {rep['valid_frames']}/{rep['total_frames']} valid ({rep['valid_frame_ratio']*100:.2f}%) | scene_cut_resets={rep['scene_cut_resets_count']}")
    print(f"States:        {rep['state_distribution']}")
    print(f"Pupil sub-px:  mean_shift={pp['mean_subpixel_shift_px']}px (p95={pp['p95_subpixel_shift_px']}px) | blink_holds={pp['blink_hold_frames']}")
    print(f"Jitter (>15°): {rep['jitter_audit']['events_count']} events (max dyaw={rep['jitter_audit']['max_dyaw_deg']}°, max dpitch={rep['jitter_audit']['max_dpitch_deg']}°)")
    print(f"Target jumps:  {rep['target_jump_audit']['events_count']} events")
    if hf["count"]:
        print(f"HIT_FACE err:  mean={hf['mean_px']}px | median={hf['median_px']}px | p95={hf['p95_px']}px | max={hf['max_px']}px (n={hf['count']})")
    else:
        print("HIT_FACE err:  N/A (n=0)")
    if mem:
        print(f"Memory/Speed:  RSS_peak={mem.get('rss_peak_mb')}MB (steady_delta={mem.get('rss_steady_delta_mb')}MB) | py_heap_peak={mem.get('python_heap_peak_mb')}MB | {mem.get('ms_per_frame')}ms/f")
    print(f"Checks:        {rep['checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
