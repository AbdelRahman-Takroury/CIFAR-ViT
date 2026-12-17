# Rules for the AI working in this repo

Read this file first, every time.

1. **Spec first:** Read `docs/spec.md` before writing or changing any code. If `docs/spec.md` has any `[GUESS]` marks, ask the student before building.
2. **One task at a time:** Work strictly from `docs/plan.md`. Build only the single task asked for—never jump ahead to the next task.
3. **Minimal edits:** Change only the files the current task needs. Never rewrite an entire file just to change a few lines.
4. **Student must understand every line (Beginner-First Rule):**
   - Keep code short, clean, and commented in plain English.
   - Annotate tensor shapes in comments whenever an image or tensor changes shape, for example: `# (B, 3, 32, 32) -> (B, 64, 256)`.
   - Never use black-box shortcuts for the Vision Transformer (do **not** use `timm`, `torchvision.models.vit_*`, or `nn.TransformerEncoder` inside `src/vit.py`). Write Patch Embedding, Multi-Head Self-Attention, and Encoder blocks clearly in PyTorch so the student can explain every line in class.
5. **100% from scratch & zero test leakage:**
   - Never load external pretrained weights (`pretrained=True` or `weights=...` is forbidden).
   - Never use the 10,000 test images (`cifar-100-python/test`) to tune hyperparameters or pick checkpoints. Carve a validation split out of `train` (`45,000` train / `5,000` validation) and keep `test` untouched until final evaluation.
6. **Scope guard:** Nothing listed under "Not in version one" in `docs/spec.md` gets built. Ever. If asked in chat, point to `docs/spec.md` first.
7. **No extra dependencies without asking:** Stick to standard Python + `numpy`, `torch`, `torchvision`, and `matplotlib`. If any new package seems needed, explain why in one sentence and stop for approval.
8. **No secrets in git:** API keys, tokens, or passwords never go into code or notebooks. Put `.env` and large model checkpoints (`*.pt`, `*.pth`) in `.gitignore`.
9. **After finishing each task, always respond with 4 short items:**
   - **What changed:** two plain-English sentences (no unexplained jargon).
   - **Shape trace:** how the tensor shape moves through the new code.
   - **How to test it:** one exact command to run right now.
   - **Quick understanding check:** one simple question to help the student confirm they understood the step.
10. **When an error happens:** Explain the cause in one plain sentence before changing any code.
11. **Checks before shipping a milestone:** When asked to check, go through every line of `CHECKS.md` and run `python check.py`, reporting each check as `PASS` or `FAIL`. Fix the root cause, never weaken a check to make it pass.
12. **Skills for this repo** live in `.agents/skills/`: `spec-review`, `one-task`, `explain`, `debug`, `colab-notebook`, and `ship-check`. Read and follow the matching skill when invoked.
