---
name: colab-notebook
description: Package our tested src/ modules into a clean, self-contained Jupyter Notebook ready for free Google Colab or Kaggle T4 GPUs.
---

# Colab / Kaggle Notebook

1. Read `docs/spec.md` and the current `src/` files so the notebook uses the **exact** same verified model and data-split logic—never diverge into a second unverified copy of the architecture.
2. Structure the `.ipynb` notebook into clean, numbered markdown + code cells:
   - **Cell 1:** GPU check (`torch.cuda.get_device_name`), fixed random seed (`42`), and automatic CIFAR-100 acquisition (uses uploaded `cifar-100-python/` on Kaggle/Drive or downloads official `CIFAR-100` if running fresh on Colab).
   - **Cell 2:** Leak-free `45,000` train / `5,000` validation / `10,000` held-out test loader with exact CIFAR-100 RGB normalization and augmentations.
   - **Cell 3:** Clean, heavily commented from-scratch `VisionTransformer` (with switches for Basic ViT vs Improved Small-Data ViT) + `CIFARResNet` baseline.
   - **Cell 4:** Mixed-precision (`torch.amp.autocast('cuda')`) training & validation loop with warmup + cosine schedule, checkpoint saving (best validation Top-1), and live loss/accuracy curves so runs finish within ~25–35 minutes on a free T4 GPU.
   - **Cell 5:** Experiment table runner & plots (saved as `.png` and `.json` so the student can download results directly for Milestone 3 & 4 reports).
3. Keep every markdown cell educational and written in plain words so the notebook doubles as a readable lab walkthrough.
