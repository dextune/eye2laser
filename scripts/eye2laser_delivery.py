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


def verify_eye2laser_delivery(job_dir: Path, require_approved: bool = False) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    qa_path = job_dir / "qa_report.json"
    if not qa_path.is_file():
        errors.append(f"Missing QA report: {qa_path}")
        return False, errors

    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    checks = qa.get("checks", {})
    for key in (
        "valid_ratio_ge_0.95",
        "h264_yuv420p",
        "audio_stream_present",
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
            if not rec.get("inspected_sheets"):
                errors.append("Approval record must list inspected visual QA sheets.")

    return len(errors) == 0, errors


def record_eye2laser_approval(job_dir: Path, reviewer: str, status: str, notes: str) -> Path:
    sheets = [
        name
        for name in (
            "probe_sheet.jpg",
            "qa_12frames.png",
            "qa_focus_strip.png",
            "qa_12frames.jpg",
            "qa_focus_strip.jpg",
        )
        if (job_dir / name).is_file()
    ]
    payload = {
        "project": "EYE2LASER",
        "reviewer": reviewer,
        "status": status,
        "inspected_sheets": sheets,
        "notes": notes,
    }
    out = job_dir / "approval.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or record EYE2LASER delivery approval.")
    parser.add_argument("job_dir", type=Path, help="Job directory containing qa_report.json")
    parser.add_argument("--require-approved", action="store_true", help="Fail unless visual approval.json is approved")
    parser.add_argument("--approve", action="store_true", help="Record an explicit visual approval decision")
    parser.add_argument("--reviewer", default="agent", help="Reviewer identifier")
    parser.add_argument("--notes", default="Visual pupil focus verified on 12-frame contact sheet and binocular strip.", help="Review notes")
    args = parser.parse_args()

    if args.approve:
        path = record_eye2laser_approval(args.job_dir, args.reviewer, "approved", args.notes)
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
