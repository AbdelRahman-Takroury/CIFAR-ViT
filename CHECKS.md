# Checks

Run these before finishing any milestone. Ask your AI tool:
`"Run python check.py and go through CHECKS.md, reporting each line as PASS or FAIL. Do not fix anything yet."`

All `PASS` means green: you are ready to move to the next milestone or submit. Any `FAIL` means red: fix the root cause (never weaken the check), then run again.

---

## 1. Starter Kit Files in Place

- `AGENTS.md`, `README.md`, `docs/spec.md`, `docs/plan.md`, `docs/guide.md`, and `docs/prompts.md` all exist.
- All six skills (`spec-review`, `one-task`, `explain`, `debug`, `colab-notebook`, `ship-check`) exist under `.agents/skills/`.

## 2. Spec Is Clean and Complete

- `docs/spec.md` has no `[GUESS]` marks left.
- `docs/spec.md` has no unfinished `...` sections, `TODO`, or `FIXME` markers.

## 3. Dataset Integrity (`cifar-100-python/`)

- `cifar-100-python/train`, `cifar-100-python/test`, and `cifar-100-python/meta` exist and are non-empty.
- `meta` contains exactly `100` fine class names and `20` coarse superclass names.
- When `numpy` is available, `train` unpacks to `(50000, 3072)` and `test` unpacks to `(10000, 3072)`.

## 4. Academic & Scientific Integrity (No Shortcuts, No Leaks, No Secrets)

- No Python file or notebook loads external pretrained weights (`pretrained=True` or `weights="IMAGENET..."`).
- `src/vit.py` (once created) implements Vision Transformer blocks from scratch—no `nn.TransformerEncoder`, `torchvision.models.vit_`, or `timm.create_model`.
- `src/train.py` (once created) never trains or selects best checkpoints on the `test` split (`cifar-100-python/test`).
- No hardcoded API keys, tokens, or passwords exist anywhere in the repo, and `.gitignore` excludes `.env`, `cifar-100-python/`, and `*.pt`/`*.pth`.

## 5. Code Quality & Milestone 2 Architecture Verification

- Every `.py` file in `src/` and root parses cleanly with zero Python syntax errors.
- Once Milestone 2 (`src/vit.py`) is built:
  - Every file in `src/` includes tensor shape comments (e.g. `(B, 3, 32, 32)`).
  - Basic `VisionTransformer` maps a dummy batch `(2, 3, 32, 32)` to `(2, 100)` logits cleanly and can return attention maps.
  - Upgraded Small-Data `VisionTransformer` (`stem_type="conv"`, `use_lsa=True`, `pool_type="seqpool"`) also maps `(2, 3, 32, 32)` to `(2, 100)` logits cleanly.
