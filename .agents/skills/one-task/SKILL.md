---
name: one-task
description: Build exactly one task from docs/plan.md with plain-English tensor shape comments, a test command, and a quick student understanding check.
---

# One task

1. Read `AGENTS.md`, `docs/spec.md`, and `docs/plan.md`.
2. Pick the first unticked `[ ]` task in `docs/plan.md`, unless the student explicitly named a specific task.
3. State in one plain sentence which file(s) you will create or edit and why.
4. Write clean, beginner-readable Python code:
   - Comment every tensor shape transformation (e.g., `# (B, 3, 32, 32) -> (B, 64, 256)`).
   - Spell out and briefly explain any new deep-learning term the first time it appears.
   - Never use `timm`, `torchvision.models.vit_*`, `nn.TransformerEncoder`, or `pretrained=True`.
   - Build nothing listed under "Not in version one" in `docs/spec.md`.
5. Run a quick syntax or smoke test if a Python environment is available.
6. Tick `[x]` on that single task in `docs/plan.md` once verified.
7. Reply with the 4 items required by Rule 9 of `AGENTS.md`:
   - **What changed** (2 plain sentences)
   - **Shape trace** (input shape -> intermediate shapes -> output shape)
   - **How to test it** (1 exact command)
   - **Quick understanding check** (1 simple question for the student)
8. Stop immediately. Do not start the next task until asked.
