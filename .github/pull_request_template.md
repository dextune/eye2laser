## Summary

- Describe changes across `scripts/eye2laser_*.py`, `docs/`, `references/`, or `tests/`.

## EYE2LASER Agent-First & Licensing Checklist

- [ ] Every script in `scripts/` remains individually runnable from the CLI
- [ ] Zero full-frame transient buffer regressions (`Eye2LaserScratchPool` preserved)
- [ ] Visual approval is never inferred from exit code 0 alone (`eye2laser_delivery.py --require-approved`)
- [ ] `python3 -m unittest discover -s tests -v` passes
- [ ] Any added dependency, pretrained weight, or media clip is documented in `THIRD_PARTY_NOTICES.md`
