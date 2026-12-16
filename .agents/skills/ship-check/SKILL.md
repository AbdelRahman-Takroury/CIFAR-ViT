---
name: ship-check
description: Run all automated and manual integrity checks in CHECKS.md and check.py before submitting a project milestone.
---

# Ship check

1. Run `python check.py` if command execution is available.
2. Go through every item in `CHECKS.md` one by one and report each check clearly as `PASS`, `FAIL`, or `PENDING (not built yet for future milestone)`.
3. Specifically verify academic & scientific integrity:
   - Zero pretrained weights (`pretrained=True` or external weight downloads).
   - Zero black-box ViT shortcuts (`nn.TransformerEncoder` or `timm` inside `src/vit.py`).
   - Zero test-set leakage (`test` split never used during training or model selection).
4. Do **not** auto-fix failures silently: list any `FAIL` items most-serious-first, explain each cause in one plain sentence, and ask the student before fixing.
5. When every check required for the current milestone passes, report **"GREEN — Ready for Milestone Submission"**.
