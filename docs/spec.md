# Spec — Vision Transformer from Scratch on CIFAR-100

## 1. One line

Build, train 100% from scratch, and genuinely understand a Vision Transformer (ViT) that classifies `32x32` colour images from **CIFAR-100** into **100 classes**, then prove how targeted small-data improvements help it compete with a CNN baseline.

## 2. Dataset & Ground Rules

- **Primary dataset:** `./cifar-100-python/` (`train`, `test`, `meta`), official CIFAR-100 Python format (`60,000` RGB `32x32` images across `100` fine classes and `20` coarse superclasses).
- **CIFAR-10 comparison switch (`dataset="cifar100" | "cifar10"`):** Because both datasets are `60,000` RGB `32x32` images, our dataset loader and models accept `dataset="cifar10"` (`num_classes=10`, `5,000` train images/class) for fast debugging and a bonus Milestone 4 experiment comparing `5,000` vs `500` images per class (proving Milestone 1 Section 4 experimentally).
- **Strict split (no test leakage):**
  - **Training split:** `45,000` images (stratified: `450`/class on CIFAR-100, `4,500`/class on CIFAR-10).
  - **Validation split:** `5,000` images (stratified: `50`/class on CIFAR-100, `500`/class on CIFAR-10) — used for tuning hyperparameters and saving the best checkpoint.
  - **Test split:** `10,000` images (`100`/class on CIFAR-100, `1,000`/class on CIFAR-10) — touched **only** in Milestone 4 final evaluation.
- **Normalization (exact training-set RGB channel statistics):**
  - CIFAR-100 Mean / Std: `(0.5071, 0.4866, 0.4409)` / `(0.2673, 0.2564, 0.2762)`
  - CIFAR-10  Mean / Std: `(0.4914, 0.4822, 0.4465)` / `(0.2470, 0.2435, 0.2616)`
- **100% from scratch:** Zero external pretrained weights are allowed anywhere in the project.

## 3. What We Are Building (Architecture & Pipeline)

Everything is built in clean, readable PyTorch inside `src/` so both teammates can trace every tensor shape:

1. **Core Basic Vision Transformer (`src/vit.py`) — Built First:**
   - **Patch Maker & Embedding:** Cuts each `32x32x3` image into `64` non-overlapping `4x4` patches (`8x8` grid) and maps each patch to an embedding vector of size `embed_dim` (default `256`).
   - **Position Tags & Summary Token (`[CLS]`):** Adds learnable position information so the model knows where each patch sits, plus a `[CLS]` token (or optional pooling across all 64 patches).
   - **Multi-Head Self-Attention (written from scratch):** Explicit Query (`Q`), Key (`K`), and Value (`V`) linear layers, scaled dot-product attention scores, multi-head split/merge, and optional return of attention maps for visualization.
   - **Transformer Encoder Blocks:** Stack of `depth` blocks (default `6` blocks, `8` heads, `LayerNorm -> Self-Attention + Residual -> LayerNorm -> MLP (GELU) + Residual`, plus optional `DropPath`).
   - **Classification Head:** Predicts logits across the `100` fine classes (with an optional second head for the `20` superclasses).
2. **Three Simple `True/False` Switches for Small-Data CIFAR-100 Upgrades (inside `src/vit.py`):**
   - `stem_type = "linear" | "conv"`: Replaces hard scissor-cuts with a tiny 2-layer overlapping `3x3` convolution stem (still outputs `64` patch tokens) so a 1-pixel shift does not break object edges.
   - `use_lsa = False | True`: **Sharper Self-Attention (Locality Self-Attention)** — learns attention sharpness and masks self-to-self attention diagonals so patches look at neighbors instead of staring at themselves.
   - `pool_type = "cls" | "seqpool"`: **Sequence Pooling** — takes a learned weighted average of all `64` patch outputs instead of relying on a single `[CLS]` token.
3. **Fair CNN Baseline (`src/cnn_baseline.py`):**
   - A compact CIFAR-adapted ResNet (~3M–5M parameters, `3x3` initial convolution with no early image-shrinking max-pool) trained under the exact same data split for Milestone 4 comparison.
4. **Small-Data Training Pipeline (`src/train.py` & Colab/Kaggle Notebook — Milestone 3):**
   - `RandomCrop(32, padding=4)`, `RandomHorizontalFlip`, `AutoAugment(CIFAR10)`, optional `Mixup/CutMix`, `Label Smoothing (0.1)`, `AdamW`, Cosine learning-rate warmup, and `fp16` mixed precision so 150–200 epochs finish in ~25–35 minutes on a free Colab/Kaggle T4 GPU.

## 4. Done Looks Like (Across the 4 Course Milestones)

- **Milestone 1 (Complete):** Project setup, topic selection (ViT), and local `cifar-100-python` dataset ready.
- **Milestone 2 (Architecture Implementation):** `src/dataset.py`, `src/vit.py`, `src/cnn_baseline.py`, and `verify_milestone2.py` exist, pass `python check.py`, verify exact tensor shapes, count parameters, return attention weights, and successfully overfit a tiny 16-image sanity batch.
- **Milestone 3 (Training & Optimization):** Clean training loop + single Colab/Kaggle GPU notebook runs our controlled ablation experiments (Basic ViT vs. Upgraded Small-Data ViT vs. Hyperparameter variations) and logs train/val loss, Top-1 accuracy, and Top-5 accuracy curves.
- **Milestone 4 (Evaluation & Analysis):** Held-out 10,000-image test evaluation comparing Basic ViT (~50–55%), Upgraded ViT (~70–76%+ Top-1 / ~90%+ Top-5), and CNN baseline (~74–78%), with visual attention heatmaps, confusion insights across the 20 superclasses, and a clear explanation of every result.

## 5. Not in Version One

- Pretrained ImageNet or HuggingFace/timm weights (`pretrained=True` is strictly banned)
- Black-box `nn.TransformerEncoder` or `torchvision.models.vit_*` inside `src/vit.py`
- Tuning hyperparameters on the `10,000` test set
- Huge `ViT-Base` (`86M` parameters) or `2x2` (`256`-token) multi-hour runs that exceed free Colab/Kaggle GPU limits
- Web apps, dashboards, databases, or user logins

## 6. Plain-Language Rule for Terms

- **Always explain alongside code:** patch, token, embedding, Query/Key/Value, self-attention, residual connection, overfitting, Top-1 vs. Top-5 accuracy.
- **Never dump unexplained acronyms:** always spell out and explain `ViT`, `MHSA`, `CLS`, `MLP`, `LSA`, `SeqPool`, `DropPath`, `AMP` the first time they appear in a file or chat.
