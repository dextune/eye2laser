import re
import sys
import unittest
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from eye2laser_common import Eye2LaserCalibration, HUD_PRESETS
from eye2laser_render import Eye2LaserRenderer


class TestEye2LaserV1Release(unittest.TestCase):
    def test_widget_registry_crud_and_presets(self) -> None:
        # Presets via Eye2LaserCalibration.resolve_active_widgets()
        cal_tactical = Eye2LaserCalibration(hud_preset="tactical")
        self.assertEqual(
            list(cal_tactical.resolve_active_widgets()),
            list(HUD_PRESETS["tactical"]),
        )
        cal_classic = Eye2LaserCalibration(hud_preset="classic")
        self.assertEqual(
            list(cal_classic.resolve_active_widgets()),
            ["telemetry", "radar", "eye_pip"],
        )
        cal_disabled = Eye2LaserCalibration(
            hud_preset="tactical",
            hud_disabled_widgets=("dwell_spectrum", "ocular_gyro"),
        )
        resolved = list(cal_disabled.resolve_active_widgets())
        self.assertNotIn("dwell_spectrum", resolved)
        self.assertNotIn("ocular_gyro", resolved)
        self.assertIn("kinematic_wave", resolved)

        cal_clean = Eye2LaserCalibration(hud_preset="clean")
        self.assertEqual(list(cal_clean.resolve_active_widgets()), [])
        for empty in (cal_clean, Eye2LaserCalibration(hud_disabled_widgets=HUD_PRESETS["tactical"])):
            self.assertEqual(Eye2LaserRenderer(640, 360, calibration=empty)._active_widgets, [])

        cal_override = Eye2LaserCalibration(
            hud_preset="clean",
            hud_widgets=("telemetry", "radar"),
            hud_enabled_extra=("eye_pip",),
        )
        self.assertEqual(
            list(cal_override.resolve_active_widgets()),
            ["telemetry", "radar", "eye_pip"],
        )

        # Runtime register / override / unregister on Eye2LaserRenderer
        renderer = Eye2LaserRenderer(1280, 720, calibration=cal_tactical)

        def custom_fn(canvas, row, x, y, w, h, ctx):
            pass

        def override_fn(canvas, row, x, y, w, h, ctx):
            pass

        renderer.register_widget("custom_badge", custom_fn, dock="bottom_right", width_px=120)
        renderer.register_widget("ocular_gyro", override_fn, dock="bottom_right", width_px=134)
        self.assertIn("custom_badge", renderer._widgets)
        entry = renderer._widgets["ocular_gyro"]
        fn_ref = entry["fn"] if isinstance(entry, dict) else getattr(entry, "renderer_fn", entry)
        self.assertIs(fn_ref, override_fn)

        renderer.set_active_widgets(["telemetry", "custom_badge"])
        self.assertEqual(list(renderer._active_widgets), ["telemetry", "custom_badge"])

        renderer.unregister_widget("custom_badge")
        self.assertNotIn("custom_badge", renderer._widgets)
        self.assertNotIn("custom_badge", renderer._active_widgets)

    def test_preview_gif_is_multiframe_animated(self) -> None:
        gif_path = REPO / "examples/interview-demo/01_videos/eye2laser_preview.gif"
        self.assertTrue(gif_path.is_file(), f"Missing animated GIF: {gif_path}")
        size_mb = gif_path.stat().st_size / (1024 * 1024)
        self.assertGreaterEqual(size_mb, 1.0, f"GIF too small ({size_mb:.2f} MB)")
        self.assertLessEqual(size_mb, 4.5, f"GIF exceeds 4.5 MB target ({size_mb:.2f} MB)")
        with Image.open(gif_path) as im:
            self.assertEqual(im.format, "GIF")
            n_frames = getattr(im, "n_frames", 1)
            self.assertGreaterEqual(n_frames, 40, f"Expected >=40 frames, got {n_frames}")

    def test_all_markdown_relative_links_exist(self) -> None:
        md_link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        html_attr_re = re.compile(r'(?:src|href)=["\']([^"\']+)["\']')
        broken = []

        for md_file in sorted(REPO.rglob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            # Strip fenced code blocks to avoid false positives on example syntax
            text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            raw_targets = md_link_re.findall(text) + html_attr_re.findall(text)
            for raw in raw_targets:
                target = raw.strip().split("#", 1)[0].split("?", 1)[0]
                if not target:
                    continue
                if re.match(r"^(?:https?|mailto|data):", target):
                    continue
                resolved = (md_file.parent / target).resolve()
                if not resolved.exists():
                    broken.append((str(md_file.relative_to(REPO)), raw))

        self.assertEqual(broken, [], f"Broken relative links found: {broken}")


if __name__ == "__main__":
    unittest.main()
