---
name: debug
description: Find and fix the root cause of a Python, PyTorch tensor shape, GPU memory, or low-accuracy bug.
---

# Debug

1. Read the full error traceback or training log carefully before touching any file.
2. Check the four most common ViT culprits first:
   - **Tensor shape mismatch:** `(B, C, H, W)` vs `(B, N, D)` or `embed_dim` not divisible by `num_heads`.
   - **Device / dtype mismatch:** mixing CPU and CUDA tensors, or `uint8` `[0..255]` vs normalized `float32`.
   - **Training collapse / overfitting:** learning rate too high without warmup, missing normalization, or training without data augmentation.
   - **Data split mistake:** wrong labels (`fine_labels` vs `coarse_labels`) or shuffled validation indices.
3. Explain the root cause to the student in **one plain sentence** before editing any code.
4. Make the smallest change that fixes the cause (never silence an error or weaken `check.py`).
5. Re-run the failing command (and `python check.py`) to prove the fix works, then state in one sentence how to confirm it stays fixed.
