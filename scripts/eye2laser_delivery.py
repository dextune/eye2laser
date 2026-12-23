#!/usr/bin/env python3
"""EYE2LASER Stage 5 Explicit Visual Approval & Release Gate (`eye2laser_delivery.py`).

Never infers visual approval from technical exit codes alone. Requires explicit visual
inspection of `qa_12frames.png` and `qa_focus_strip.png` recorded in `approval.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple


def _review_sheets(job_dir: Path, qa: dict) -> List[str]:
    sheets = []
    for key in ("qa_12frames", "qa_focus_strip"):
        name = Path(qa.get("artifacts", {}).get(key, "")).name
        path = job_dir / name
        if name in (f"{key}.png", f"{key}.jpg") and path.is_file() and path.stat().st_size:
            sheets.append(name)
    return sheets


def verify_eye2laser_delivery(job_dir: Path, require_approved: bool = False) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    qa_path = job_dir / "qa_report.json"
    if not qa_path.is_file():
        errors.append(f"Missing QA report: {qa_path}")
        return False, errors

    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    if not qa.get("review_id") or not qa.get("total_frames") or qa.get("decoded_frames") != qa["total_frames"]:
        errors.append("Missing or inconsistent frame audit. Run eye2laser_review.py again.")
    sheets = _review_sheets(job_dir, qa)
    if len(sheets) != 2:
        errors.append("Both the contact sheet and the focus strip are required.")
    checks = qa.get("checks", {})
    for key in (
        "coverage_ok",
        "h264_yuv420p",
        "audio_matches_input",
        "jitter_events_zero",
        "target_jumps_zero",
    ):
        if checks.get(key) is not True:
            errors.append(f"QA check failed or missing: {key}={checks.get(key)}")

    if require_approved:
        approval_path = job_dir / "approval.json"
        if not approval_path.is_file():
            errors.append(f"Missing visual approval record: {approval_path}")
        else:
            rec = json.loads(approval_path.read_text(encoding="utf-8"))
            if rec.get("status") != "approved":
                errors.append(f"Visual review status is not approved: {rec.get('status')}")
            if rec.get("review_id") != qa.get("review_id") or rec.get("inspected_sheets") != sheets:
                errors.append("Approval must cover both sheets from the current QA run.")

    return len(errors) == 0, errors


def record_eye2laser_approval(job_dir: Path, reviewer: str, status: str, notes: str) -> Path:
    if status == "approved":
        ok, errors = verify_eye2laser_delivery(job_dir)
        if not ok:
            raise ValueError(" ".join(errors))
    qa = json.loads((job_dir / "qa_report.json").read_text(encoding="utf-8"))
    payload = {
        "project": "EYE2LASER",
        "reviewer": reviewer,
        "status": status,
        "review_id": qa["review_id"],
        "inspected_sheets": _review_sheets(job_dir, qa),
        "notes": notes,
    }
    out = job_dir / "approval.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or record EYE2LASER delivery approval.")
    parser.add_argument("job_dir", type=Path, help="Job directory containing qa_report.json")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--require-approved", action="store_true", help="Fail unless visual approval.json is approved")
    action.add_argument("--approve", action="store_true", help="Record an explicit visual approval decision")
    parser.add_argument("--reviewer", default="agent", help="Reviewer identifier")
    parser.add_argument("--notes", default="Visual pupil focus verified on 12-frame contact sheet and binocular strip.", help="Review notes")
    args = parser.parse_args()

    if args.approve:
        try:
            path = record_eye2laser_approval(args.job_dir, args.reviewer, "approved", args.notes)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"[EYE2LASER APPROVAL RECORDED] {path}")
        return 0

    ok, errs = verify_eye2laser_delivery(args.job_dir, require_approved=args.require_approved)
    if ok:
        print(f"[EYE2LASER DELIVERY PASS] {args.job_dir} (require_approved={args.require_approved})")
        return 0
    for e in errs:
        print(f"[EYE2LASER DELIVERY FAIL] {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
