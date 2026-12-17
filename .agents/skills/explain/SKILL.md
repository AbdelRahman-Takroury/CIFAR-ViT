---
name: explain
description: Explain any file, ViT layer, math step, or experiment result in plain beginner-friendly words and prepare the student for instructor questions.
---

# Explain

1. Start with the one-sentence big picture: what problem this file or component solves inside our CIFAR-100 Vision Transformer.
2. Walk through the logic step by step in plain everyday words—no unexplained jargon or raw equations without an intuitive analogy first (refer to `docs/guide.md` analogies so terminology stays consistent).
3. Trace a concrete example batch (for example `4` CIFAR-100 photos of shape `(4, 3, 32, 32)`) showing how the tensor shape changes at every step and *why*.
4. Point out the #1 mistake or bug beginners usually make in this part (for example: forgetting `LayerNorm`, leaking test data, or mixing up patch count `64` with embedding size `256`).
5. End with 1 or 2 short viva/discussion questions Dr. Eman Omar might ask about this component—and offer to check the student's answer in their own words.
