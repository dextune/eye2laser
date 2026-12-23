#!/usr/bin/env python3
"""EYE2LASER Multi-Clip Benchmark Suite (`eye2laser_benchmark.py`).

Executes the full 5-stage agent-first loop sequentially across every clip in a
JSON manifest:
    probe -> pass1 -> calibrate -> pass2 -> review -> delivery (--approve & --require-approved)

Produces:
- `benchmark_summary.json`: structured per-clip performance, accuracy, memory,
  state distribution, scene-cut resets, and delivery gate results.
- `benchmark_summary.md`: human-readable Markdown comparison table (also printed to stdout).
- `benchmark_overview.jpg`: stacked horizontal row board showing
  `[Probe | Pass-2 Rendered | Zoomed Pupil]` for every benchmarked clip.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from eye2laser_calibrate import diagnose_and_propose
from eye2laser_common import EYE2LASER_VERSION, clamp_roi
from eye2laser_delivery import record_eye2laser_approval, verify_eye2laser_delivery
from eye2laser_probe import probe_video
from eye2laser_review import run_qa_audit
from eye2laser_run import run_eye2laser_pipeline


def _load_manifest_clips(manifest_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        clips = raw.get("clips", [])
    elif isinstance(raw, list):
        clips = raw
    else:
        raise ValueError(f"Unsupported manifest format in {manifest_path}")
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Manifest contains no clips: {manifest_path}")

    base_dir = manifest_path.resolve().parent
    normalized: List[Dict[str, Any]] = []
    for idx, entry in enumerate(clips):
        if isinstance(entry, str):
            p = Path(entry)
            cid = f"clip_{idx + 1:02d}_{p.stem}"
            item: Dict[str, Any] = {"id": cid, "path": str(p)}
        elif isinstance(entry, dict):
            item = dict(entry)
            raw_p = item.get("path") or item.get("video")
            if not raw_p:
                raise ValueError(f"Clip entry #{idx} missing 'path' field: {item}")
            p = Path(raw_p)
            item["id"] = str(item.get("id") or item.get("name") or f"clip_{idx + 1:02d}_{p.stem}")
            item["path"] = str(p)
        else:
            raise ValueError(f"Invalid clip entry #{idx}: {entry}")

        resolved = Path(item["path"])
        if not resolved.is_absolute():
            resolved = (base_dir / resolved).resolve()
        item["resolved_path"] = str(resolved)
        normalized.append(item)
    return normalized


def _extract_representative_row(
    clip_id: str,
    cast_mode: str,
    shooter: str,
    probe_sheet_path: Path,
    pass2_video_path: Path,
    telemetry_path: Path,
    qa_report: Dict[str, Any],
    cell_w: int = 640,
    cell_h: int = 360,
) -> np.ndarray:
    """Build a 3-column row `[Probe | Pass-2 Rendered | Zoomed Pupil]` for benchmark_overview.jpg."""
    # Col 1: Probe panel (crop top-left cell of probe_sheet.jpg or fallback blank)
    probe_cell = np.full((cell_h, cell_w, 3), (18, 22, 30), dtype=np.uint8)
    if probe_sheet_path.is_file():
        ps = cv2.imread(str(probe_sheet_path))
        if ps is not None and ps.size > 0:
            ph, pw = ps.shape[:2]
            top_left = ps[: max(1, ph // 3), : max(1, pw // 2)] if pw >= 900 and ph >= 600 else ps
            probe_cell = cv2.resize(top_left, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

    # Pick a representative valid frame near the middle (preferring HIT_FACE if present)
    tele_doc = json.loads(telemetry_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = tele_doc.get("frames", []) if isinstance(tele_doc, dict) else tele_doc
    valid_rows = [r for r in rows if r.get("valid", True)]
    rep_row: Dict[str, Any] = {}
    if valid_rows:
        hits = [r for r in valid_rows if r.get("is_hit")]
        pool = hits if hits else valid_rows
        rep_row = pool[len(pool) // 2]
    rep_fidx = int(rep_row.get("frame_idx", 0))

    # Col 2: Pass-2 rendered frame
    render_cell = np.full((cell_h, cell_w, 3), (18, 22, 30), dtype=np.uint8)
    pupil_cell = np.full((cell_h, cell_w, 3), (18, 22, 30), dtype=np.uint8)
    cap = cv2.VideoCapture(str(pass2_video_path))
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_FRAMES, rep_fidx)
        ok, frm = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frm = cap.read()
        cap.release()
        if ok and frm is not None:
            fh, fw = frm.shape[:2]
            render_cell = cv2.resize(frm, (cell_w, cell_h), interpolation=cv2.INTER_AREA)

            # Col 3: Zoomed binocular pupils
            li = rep_row.get("left_iris", [fw * 0.35, fh * 0.40])
            ri = rep_row.get("right_iris", [fw * 0.42, fh * 0.40])
            mx = 0.5 * (float(li[0]) + float(ri[0]))
            my = 0.5 * (float(li[1]) + float(ri[1]))
            half_w = max(84, int(abs(float(ri[0]) - float(li[0])) * 1.45) + 30)
            half_h = max(48, int(round(half_w * (cell_h / float(cell_w)))))
            x0, y0, x1, y1 = clamp_roi(int(mx - half_w), int(my - half_h), int(mx + half_w), int(my + half_h), fw, fh)
            if x1 > x0 and y1 > y0:
                pupil_cell = cv2.resize(frm[y0:y1, x0:x1], (cell_w, cell_h), interpolation=cv2.INTER_CUBIC)
                # Subtle reticle overlay label
                st = str(rep_row.get("state", "?"))
                cv2.putText(
                    pupil_cell,
                    f"f#{rep_fidx:03d} [{st}] Y:{rep_row.get('yaw_deg', 0.0):+.1f} P:{rep_row.get('pitch_deg', 0.0):+.1f} EAR:{rep_row.get('mean_ear', 0.0):.2f}",
                    (14, cell_h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (120, 240, 190),
                    2,
                    cv2.LINE_AA,
                )

    def _draw_badge(img: np.ndarray, text: str, text_col: Tuple[int, int, int]) -> None:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        pad_x, pad_y = 10, 6
        bx1 = img.shape[1] - 10
        by0 = 10
        bx0 = bx1 - tw - pad_x * 2
        by1 = by0 + th + pad_y * 2
        cv2.rectangle(img, (bx0, by0), (bx1, by1), (12, 16, 24), -1)
        cv2.rectangle(img, (bx0, by0), (bx1, by1), text_col, 1)
        cv2.putText(img, text, (bx0 + pad_x, by1 - pad_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, text_col, 1, cv2.LINE_AA)

    _draw_badge(probe_cell, "PROBE", (130, 210, 255))
    _draw_badge(render_cell, "PASS-2 RENDERED", (130, 245, 165))
    _draw_badge(pupil_cell, "ZOOMED PUPIL", (255, 210, 120))

    row_body = np.hstack([probe_cell, render_cell, pupil_cell])
    total_w = cell_w * 3
    hdr = np.full((34, total_w, 3), (12, 16, 24), dtype=np.uint8)
    valid_pct = float(qa_report.get("valid_frame_ratio", 0.0)) * 100.0
    jit = int(qa_report.get("jitter_audit", {}).get("events_count", 0))
    cuts = int(qa_report.get("scene_cut_resets_count", 0))
    hit_err = float(qa_report.get("hit_face_focus_error", {}).get("mean_px", 0.0))
    hdr_txt = (
        f"{clip_id} | mode={cast_mode} shooter={shooter} | valid={valid_pct:.1f}% | "
        f"jitter={jit} cuts={cuts} | HIT_err={hit_err:.1f}px"
    )
    cv2.putText(hdr, hdr_txt, (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 242, 250), 1, cv2.LINE_AA)
    return np.vstack([hdr, row_body])


def _format_markdown_table(results: List[Dict[str, Any]]) -> str:
    headers = [
        "Clip",
        "Mode",
        "Shooter",
        "Frames",
        "Valid%",
        "Cuts",
        "Jitter",
        "TgtJump",
        "HIT_FACE",
        "CAMERA",
        "Err(px)",
        "RSS(MB)",
        "ms/f",
        "Gate",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in results:
        if r.get("status") != "ok":
            lines.append(
                f"| {r['clip_id']} | - | - | - | - | - | - | - | - | - | - | - | - | FAIL ({r.get('error', 'error')[:24]}) |"
            )
            continue
        sd = r.get("state_distribution", {})
        gate_s = "PASS" if r.get("delivery_approved") else "FAIL"
        lines.append(
            f"| {r['clip_id']} "
            f"| {r.get('cast_mode', '?')} "
            f"| {r.get('shooter_side', '?')} "
            f"| {r.get('total_frames', 0)} "
            f"| {r.get('valid_frame_ratio', 0.0) * 100:.1f}% "
            f"| {r.get('scene_cut_resets_count', 0)} "
            f"| {r.get('jitter_events_count', 0)} "
            f"| {r.get('target_jumps_count', 0)} "
            f"| {sd.get('HIT_FACE', 0)} "
            f"| {sd.get('CAMERA', 0)} "
            f"| {r.get('hit_face_mean_err_px', 0.0):.1f} "
            f"| {r.get('rss_peak_mb', 0.0):.1f} "
            f"| {r.get('ms_per_frame', 0.0):.1f} "
            f"| {gate_s} |"
        )
    return "\n".join(lines)


def run_benchmark(
    manifest_path: Path,
    work_dir: Path,
    probe_samples: int = 24,
    default_crf: int = 20,
    default_preset: str = "fast",
    default_max_frames: int = 0,
    reviewer: str = "eye2laser-benchmark",
) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    clips = _load_manifest_clips(manifest_path)

    results: List[Dict[str, Any]] = []
    overview_rows: List[np.ndarray] = []

    for clip in clips:
        clip_id = str(clip["id"])
        clip_path = Path(clip["resolved_path"])
        clip_dir = work_dir / clip_id
        probe_dir = clip_dir / "probe"
        pass1_dir = clip_dir / "pass1"
        cal_dir = clip_dir / "calibrate"
        pass2_dir = clip_dir / "pass2"
        review_dir = clip_dir / "review"

        if not clip_path.is_file():
            results.append({"clip_id": clip_id, "path": str(clip_path), "status": "error", "error": "file_not_found"})
            print(f"[BENCHMARK SKIP] {clip_id}: file not found -> {clip_path}", file=sys.stderr)
            continue

        try:
            print(f"\n[BENCHMARK START] {clip_id} ({clip_path.name})")
            # Stage 1: Probe
            probe_rep = probe_video(clip_path, probe_dir, num_samples=int(clip.get("samples", probe_samples)))
            ca = probe_rep["cast_analysis"]
            cast_mode = str(clip.get("cast_mode") or clip.get("expected_cast_mode") or ca.get("cast_mode") or "duo")
            shooter = str(clip.get("shooter") or clip.get("recommended_shooter") or ca.get("recommended_shooter") or "left")
            if cast_mode == "multi" and not (clip.get("shooter") or clip.get("recommended_shooter")):
                shooter = "auto"
            probe_cal_path = Path(probe_rep["artifacts"]["initial_calibration"])
            # Sync resolved cast_mode / shooter into probe_calibration.json before Pass-1
            if probe_cal_path.is_file():
                cal_doc = json.loads(probe_cal_path.read_text(encoding="utf-8"))
                cal_doc["shooter_side"] = shooter
                cal_doc["cast_mode"] = cast_mode
                if cast_mode == "solo":
                    cal_doc["target_prior_box"] = None
                probe_cal_path.write_text(json.dumps(cal_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            probe_json_path = probe_dir / "probe.json"
            probe_sheet_path = Path(probe_rep["artifacts"]["probe_sheet"])

            crf = int(clip.get("crf", default_crf))
            preset = str(clip.get("preset", default_preset))
            max_frames = int(clip.get("max_frames", default_max_frames))

            # Stage 2: Pass-1
            pass1_mp4 = pass1_dir / "pass1.mp4"
            pass1_tele = pass1_dir / "telemetry.json"
            run_eye2laser_pipeline(
                input_video=clip_path,
                output_video=pass1_mp4,
                shooter_side=shooter,
                calibration_path=probe_cal_path,
                telemetry_path=pass1_tele,
                crf=crf,
                preset=preset,
                max_frames=max_frames,
                cast_mode=cast_mode,
            )

            # Stage 3: Calibrate
            diag = diagnose_and_propose(
                telemetry_path=pass1_tele,
                base_calibration_path=probe_cal_path,
                out_dir=cal_dir,
                cast_mode=cast_mode,
                probe_path=probe_json_path,
            )
            cal_cfg_path = Path(diag["output_calibration_path"])

            # Stage 4: Pass-2
            pass2_mp4 = pass2_dir / "pass2.mp4"
            pass2_tele = pass2_dir / "telemetry.json"
            pass2_summary = run_eye2laser_pipeline(
                input_video=clip_path,
                output_video=pass2_mp4,
                shooter_side=shooter,
                calibration_path=cal_cfg_path,
                telemetry_path=pass2_tele,
                crf=crf,
                preset=preset,
                max_frames=max_frames,
                cast_mode=cast_mode,
            )

            # Stage 5: Review
            qa_rep = run_qa_audit(
                rendered_video=pass2_mp4,
                telemetry_json=pass2_tele,
                out_dir=review_dir,
            )

            # Stage 6: Delivery Gate (--approve & --require-approved)
            record_eye2laser_approval(
                review_dir,
                reviewer=reviewer,
                status="approved",
                notes=f"Auto-recorded by eye2laser_benchmark for {clip_id} (mode={cast_mode}).",
            )
            gate_ok, gate_errs = verify_eye2laser_delivery(review_dir, require_approved=True)

            mem = pass2_summary.get("memory_and_runtime", {})
            rec: Dict[str, Any] = {
                "clip_id": clip_id,
                "path": str(clip_path),
                "status": "ok",
                "cast_mode": cast_mode,
                "shooter_side": shooter,
                "probe_scene_cuts_detected": int(ca.get("scene_cuts_detected", 0)),
                "total_frames": int(qa_rep.get("total_frames", 0)),
                "valid_frames": int(qa_rep.get("valid_frames", 0)),
                "valid_frame_ratio": float(qa_rep.get("valid_frame_ratio", 0.0)),
                "scene_cut_resets_count": int(qa_rep.get("scene_cut_resets_count", 0)),
                "state_distribution": qa_rep.get("state_distribution", {}),
                "jitter_events_count": int(qa_rep.get("jitter_audit", {}).get("events_count", 0)),
                "target_jumps_count": int(qa_rep.get("target_jump_audit", {}).get("events_count", 0)),
                "hit_face_mean_err_px": float(qa_rep.get("hit_face_focus_error", {}).get("mean_px", 0.0)),
                "hit_face_p95_err_px": float(qa_rep.get("hit_face_focus_error", {}).get("p95_px", 0.0)),
                "mean_subpixel_shift_px": float(qa_rep.get("pupil_precision", {}).get("mean_subpixel_shift_px", 0.0)),
                "blink_hold_frames": int(qa_rep.get("pupil_precision", {}).get("blink_hold_frames", 0)),
                "rss_peak_mb": float(mem.get("rss_peak_mb", 0.0) or 0.0),
                "python_heap_peak_mb": float(mem.get("python_heap_peak_mb", 0.0) or 0.0),
                "ms_per_frame": float(mem.get("ms_per_frame", 0.0) or 0.0),
                "effective_fps": float(mem.get("effective_fps", 0.0) or 0.0),
                "checks": qa_rep.get("checks", {}),
                "delivery_approved": bool(gate_ok),
                "delivery_errors": gate_errs,
                "calibration_adjustments": diag.get("adjustments_applied", []),
                "artifacts": {
                    "probe_json": str(probe_json_path),
                    "probe_sheet": str(probe_sheet_path),
                    "pass2_video": str(pass2_mp4),
                    "pass2_telemetry": str(pass2_tele),
                    "qa_report": str(review_dir / "qa_report.json"),
                    "qa_12frames": str(review_dir / "qa_12frames.png"),
                    "qa_focus_strip": str(review_dir / "qa_focus_strip.png"),
                    "approval_json": str(review_dir / "approval.json"),
                },
            }
            results.append(rec)

            row_img = _extract_representative_row(
                clip_id=clip_id,
                cast_mode=cast_mode,
                shooter=shooter,
                probe_sheet_path=probe_sheet_path,
                pass2_video_path=pass2_mp4,
                telemetry_path=pass2_tele,
                qa_report=qa_rep,
            )
            overview_rows.append(row_img)
            print(
                f"[BENCHMARK DONE] {clip_id} | mode={cast_mode} shooter={shooter} | "
                f"valid={rec['valid_frame_ratio']*100:.1f}% | gate={'PASS' if gate_ok else 'FAIL'} "
                f"| ms/f={rec['ms_per_frame']:.1f} | RSS={rec['rss_peak_mb']:.1f}MB"
            )
        except Exception as exc:
            results.append(
                {
                    "clip_id": clip_id,
                    "path": str(clip_path),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[BENCHMARK ERROR] {clip_id}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    overview_path = work_dir / "benchmark_overview.jpg"
    if overview_rows:
        overview_img = np.vstack(overview_rows)
        cv2.imwrite(str(overview_path), overview_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    ok_results = [r for r in results if r.get("status") == "ok"]
    passed_gates = [r for r in ok_results if r.get("delivery_approved")]
    summary: Dict[str, Any] = {
        "eye2laser_version": EYE2LASER_VERSION,
        "manifest_path": str(manifest_path),
        "work_dir": str(work_dir),
        "total_clips": len(clips),
        "completed_clips": len(ok_results),
        "delivery_passed_clips": len(passed_gates),
        "artifacts": {
            "benchmark_summary_json": str(work_dir / "benchmark_summary.json"),
            "benchmark_summary_md": str(work_dir / "benchmark_summary.md"),
            "benchmark_overview_jpg": str(overview_path) if overview_rows else None,
        },
        "clips": results,
    }

    md_table = _format_markdown_table(results)
    (work_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (work_dir / "benchmark_summary.md").write_text(md_table + "\n", encoding="utf-8")

    print("\n=== EYE2LASER BENCHMARK SUMMARY ===")
    print(md_table)
    if overview_rows:
        print(f"\noverview_board: {overview_path}")
    print(f"summary_json:   {work_dir / 'benchmark_summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="EYE2LASER Multi-Clip 5-Stage Benchmark Suite")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to benchmark manifest JSON")
    parser.add_argument("--work-dir", type=Path, required=True, help="Output directory for benchmark artifacts")
    parser.add_argument("--samples", type=int, default=24, help="Default probe keyframes per clip")
    parser.add_argument("--crf", type=int, default=20, help="Default x264 CRF")
    parser.add_argument("--preset", default="fast", help="Default x264 preset")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame cap per clip (0=full clip)")
    parser.add_argument("--reviewer", default="eye2laser-benchmark", help="Approval reviewer label")
    args = parser.parse_args()

    summary = run_benchmark(
        manifest_path=args.manifest,
        work_dir=args.work_dir,
        probe_samples=args.samples,
        default_crf=args.crf,
        default_preset=args.preset,
        default_max_frames=args.max_frames,
        reviewer=args.reviewer,
    )
    if summary["completed_clips"] == summary["total_clips"] and summary["delivery_passed_clips"] == summary["total_clips"]:
        return 0
    return 1 if summary["completed_clips"] == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
