import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class TestEye2LaserNamingAndLicensing(unittest.TestCase):
    def test_no_skill_md_framing(self) -> None:
        self.assertFalse((REPO / "SKILL.md").exists(), "EYE2LASER is an agent-first repo, not a SKILL.md package")

    def test_mov2rig_grade_licensing_and_example_video_attached_in_readme(self) -> None:
        required = [
            "LICENSE",
            "THIRD_PARTY_NOTICES.md",
            "AGENTS.md",
            "README.md",
            "LICENSES/Apache-2.0-NOTICE.txt",
            "LICENSES/CC-BY-3.0-ATTRIBUTION.txt",
            "docs/licensing.md",
            "docs/plan/licensing.md",
            "docs/validation.md",
            "examples/interview-demo/01_videos/eye2laser_interview_demo.mp4",
            "examples/interview-demo/01_videos/preview.jpg",
        ]
        for rel in required:
            self.assertTrue((REPO / rel).is_file(), f"Missing required file: {rel}")

        lic = (REPO / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)
        self.assertIn("Copyright (c) 2026 DEXTUNE", lic)

        readme = (REPO / "README.md").read_text(encoding="utf-8")
        top_chunk = chr(10).join(readme.splitlines()[:20])
        self.assertIn("examples/interview-demo/01_videos/eye2laser_interview_demo.mp4", top_chunk)
        self.assertIn("examples/interview-demo/01_videos/eye2laser_preview.gif", top_chunk)
        self.assertIn("examples/interview-demo/01_videos/preview.jpg", top_chunk)

        notices = (REPO / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        for ref in ("MOV2RIG", "CC BY 3.0", "thembnevents", "mobileone_s0_gaze.onnx", "Gaze360", "MediaPipe", "Apache-2.0", "FFmpeg"):
            self.assertIn(ref, notices)

    def test_consistent_eye2laser_naming_across_scripts(self) -> None:
        banned_legacy = ("gaze_v2", "gaze_laser", "GazeHUDRenderer", "TargetGazeTracker")
        script_files = list((REPO / "scripts").glob("*.py"))
        self.assertGreaterEqual(len(script_files), 9)
        for p in script_files:
            if p.name != "__init__.py":
                self.assertTrue(p.name.startswith("eye2laser_"), f"Non-prefixed script name: {p.name}")
            src = p.read_text(encoding="utf-8")
            for bad in banned_legacy:
                self.assertNotIn(bad, src, f"Legacy identifier '{bad}' leaked in {p.name}")


if __name__ == "__main__":
    unittest.main()
