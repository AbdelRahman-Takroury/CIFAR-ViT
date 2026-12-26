# Plan

Work through **one task at a time**. Start a fresh chat for each task if the conversation gets long. Tick `[x]` only after testing the task and understanding every line.

---

## Milestone 1 — Project Setup & Data Selection (Done)

- [x] Task 1.1: Select Topic 4 (Vision Transformers) and acquire the official `cifar-100-python` dataset locally.
- [x] Task 1.2: Set up the AI Starter Kit (`AGENTS.md`, `docs/spec.md`, `docs/plan.md`, `docs/guide.md`, `CHECKS.md`, `check.py`).

---

## Milestone 2 — Architecture Implementation (Current Milestone)

- [x] Task 2.1: Build `src/dataset.py` to load `cifar-100-python` (100 fine classes + 20 superclasses), create a leak-free `45,000` train / `5,000` validation split, and save a labeled sample image grid to `outputs/sample_grid.png`.
- [x] Task 2.2: Build `PatchEmbedding` in `src/vit/` to slice `32x32x3` images into `64` patches of `4x4`, project each patch to `embed_dim`, and add `[CLS]` + positional embeddings.
- [x] Task 2.3: Build `MultiHeadSelfAttention` from scratch in `src/vit/` using explicit Query, Key, and Value projections, scaled dot-product attention, and an option to return attention maps.
- [x] Task 2.4: Build `TransformerBlock` and the complete Basic `VisionTransformer` in `src/vit/` (stacking encoder blocks + `MLP` + 100-class head) and verify shapes and parameter counts.
- [x] Task 2.5: Add the three simple small-data CIFAR-100 switches (`stem_type="conv"`, `use_lsa=True`, `pool_type="seqpool"`, plus `DropPath`) into `src/vit/` so the same class runs both Basic ViT and Improved ViT.
- [x] Task 2.6: Build the compact `CIFARResNet` baseline in `src/cnn_baseline.py` and `verify_milestone2.py` to verify shapes, gradients, attention outputs, and 16-image sanity learning for all models. *(Built by a teammate on branch `phase2updated`; the ViT code was also split into the `src/vit/` package.)*

---

## Milestone 3 — Model Training & Optimization (Next)

- [x] Task 3.1: Add small-data training augmentations (`RandomCrop`, `HorizontalFlip`, `AutoAugment`, optional `Mixup/CutMix`) to `src/dataset.py` and visualize augmented samples.
- [x] Task 3.2: Build `src/train.py` with `AdamW`, warmup + cosine learning rate schedule, label smoothing, `fp16` mixed precision, Top-1/Top-5 metrics, and CSV/JSON history logging.
- [x] Task 3.3: Package a self-contained Google Colab / Kaggle GPU notebook (`notebooks/train_cifar100_vit.ipynb`) to run our planned experiments (Basic ViT vs. Improved ViT + depth/heads/patch ablations + CNN baseline).

---

## Milestone 4 — Evaluation & Analysis (Final)

- [ ] Task 4.1: Build `src/evaluate.py` to evaluate saved checkpoints once on the `10,000` held-out test images (Top-1 accuracy, Top-5 accuracy, and 20-superclass accuracy).
- [ ] Task 4.2: Build `src/visualize.py` to plot training/validation curves, overlay ViT self-attention heatmaps on real CIFAR-100 images, and compare the most-confused classes between Basic ViT, Improved ViT, and CNN.

---

Rule: Every task must be small enough to read in 2 minutes, test with 1 command, and explain in your own words.
