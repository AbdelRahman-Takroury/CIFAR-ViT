---
name: spec-review
description: Review docs/spec.md before writing code to verify there are no ambiguities, leaks, or rule violations.
---

# Spec review

1. Read `AGENTS.md` and `docs/spec.md`. Do not write or edit any Python code.
2. Check each requirement below and report `OK` or `MISSING`:
   - Section 1 states the one-line goal, dataset (CIFAR-100), and from-scratch constraint.
   - Section 2 defines a leak-free train / validation / test split (`45,000` / `5,000` / `10,000`) and RGB normalization values.
   - Section 3 defines the Basic ViT components, small-data switches, and fair CNN baseline.
   - Section 4 defines clear completion criteria for Milestones 2, 3, and 4.
   - Section 5 lists at least four items under "Not in version one" (including no pretrained weights and no black-box `nn.TransformerEncoder`).
   - Zero `[GUESS]`, `TODO`, or `...` placeholders remain.
3. Ask the student up to 3 clarifying questions if anything could change what gets built, and wait for their reply before editing `docs/spec.md`.
