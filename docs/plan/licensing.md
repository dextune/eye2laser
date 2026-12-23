# Release Licensing Audit Plan

Before tagging a release (including `v1.0.0`) or publishing binary artifacts:

1. **Audit tracked files**: Confirm `git status` / release archive contains zero `.onnx` or `.tflite` model binaries and zero unattributed media clips (including animated `.gif` previews and composite `.jpg` overview sheets).
2. **Verify packaging metadata**: Parse [`pyproject.toml`](../../pyproject.toml) via `tomllib.loads`, verify [`requirements.txt`](../../requirements.txt) matches `[project.dependencies]`, and confirm [`CHANGELOG.md`](../../CHANGELOG.md) documents the release version.
3. **Verify third-party inventory**: Match every `import` in `scripts/` and every media file in `examples/` (including `examples/interview-demo/01_videos/eye2laser_preview.gif` and `examples/benchmark-clips/benchmark_overview.jpg`) against [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md), [`LICENSES/`](../../LICENSES/), and [`docs/licensing.md`](../licensing.md).
4. **Validate relative links**: Confirm every relative Markdown link in licensing and benchmark docs resolves to an existing repository file.
5. **Run automated compliance tests**: Execute `python3 -m unittest discover -s tests -v` (`test_naming_and_licensing.py` enforces license presence, zero legacy naming, and zero `SKILL.md` framing).
