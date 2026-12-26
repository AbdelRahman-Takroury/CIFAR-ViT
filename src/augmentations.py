"""Task 3.1 — Small-Data Training Augmentations (Per-Image + Batch Mixup/CutMix).

Why we need this:
    CIFAR-100 only has 450 training images per class. Without augmentations, a 4M-parameter
    Vision Transformer quickly memorizes exact training pixels (overfitting).

Two layers of augmentation:
    1. Per-image transforms (`build_train_transform`): run on 1 image at a time inside
       `CIFARDataset.__getitem__` for the TRAIN split ONLY (never val or test).
         - "none"   : ToTensor() only (Milestone 2 baseline)
         - "basic"  : RandomCrop(32, padding=4) + RandomHorizontalFlip
         - "strong" : basic + AutoAugment(CIFAR10) + post-norm RandomErasing(value=0.0)
    2. Batch-level mixing (`MixupCutMix`): combines 2 training images in the same mini-batch
       and blends their labels into soft probabilities of shape (B, num_classes).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALID_PRESETS = ("none", "basic", "strong")


def build_train_transform(preset: str = "strong") -> Tuple[T.Compose, Optional[T.Compose]]:
    """Build (pil_transform, post_norm_transform) for training images.

    pil_transform       : PIL Image (32, 32, 3) -> float32 Tensor (3, 32, 32) in [0, 1]
    post_norm_transform : normalized Tensor (3, 32, 32) -> (3, 32, 32)
                          (used for RandomErasing so erased boxes fill with 0.0 = dataset mean)
    """
    key = preset.lower()
    if key not in VALID_PRESETS:
        raise ValueError(f"preset must be one of {VALID_PRESETS}, got {preset!r}")

    if key == "none":
        return T.Compose([T.ToTensor()]), None

    if key == "basic":
        pil_tf = T.Compose(
            [
                # Pad 4 pixels around border, then crop back to 32x32 -> teaches shift robustness
                T.RandomCrop(32, padding=4),
                # Mirror left-to-right 50% of the time
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
            ]
        )
        return pil_tf, None

    # preset == "strong": recommended default for ViT trained from scratch on CIFAR
    pil_tf = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(p=0.5),
            # Learned CIFAR policy: random brightness, contrast, colour, rotation, or shear
            T.AutoAugment(policy=T.AutoAugmentPolicy.CIFAR10),
            T.ToTensor(),
        ]
    )
    post_norm_tf = T.Compose(
        [
            # Hides one small random patch (filled with 0.0 = neutral mean after normalization)
            # so the ViT cannot cheat by relying on a single patch
            T.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0.0),
        ]
    )
    return pil_tf, post_norm_tf


class MixupCutMix:
    """Batch-level Mixup and CutMix for training loops.

    Input:
        images : (B, 3, 32, 32) float32 normalized batch
        labels : (B,) int64 class indices (0..num_classes-1)
    Output:
        mixed_images : (B, 3, 32, 32) float32
        soft_labels  : (B, num_classes) float32 probabilities (each row sums to 1.0)
    """

    def __init__(
        self,
        num_classes: int = 100,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        prob: float = 0.5,
        switch_prob: float = 0.5,
    ) -> None:
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.switch_prob = switch_prob

    @staticmethod
    def _sample_beta(alpha: float) -> float:
        if alpha <= 0.0:
            return 1.0
        return float(np.random.beta(alpha, alpha))

    @staticmethod
    def _rand_bbox(H: int, W: int, lam: float) -> Tuple[int, int, int, int]:
        """Choose a random rectangle whose area is roughly (1 - lam) of the image."""
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_h = int(H * cut_ratio)
        cut_w = int(W * cut_ratio)
        cy = int(np.random.randint(0, H))
        cx = int(np.random.randint(0, W))
        y1 = max(0, cy - cut_h // 2)
        y2 = min(H, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(W, cx + cut_w // 2)
        return y1, y2, x1, x2

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        force_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = images.shape  # (B, 3, 32, 32)
        # Convert integer labels (B,) -> one-hot probability vectors (B, num_classes)
        y_onehot = F.one_hot(labels.long(), num_classes=self.num_classes).to(dtype=images.dtype)

        if force_mode is None and (self.prob <= 0.0 or np.random.rand() >= self.prob):
            return images, y_onehot  # leave batch unchanged (still returns soft one-hot labels)

        # Pair each image i with a random partner perm[i] in the same batch
        perm = torch.randperm(B, device=images.device)
        use_cutmix = (
            force_mode == "cutmix"
            if force_mode is not None
            else (np.random.rand() < self.switch_prob)
        )

        if use_cutmix:
            lam = self._sample_beta(self.cutmix_alpha)
            y1, y2, x1, x2 = self._rand_bbox(H, W, lam)
            mixed = images.clone()  # (B, 3, 32, 32)
            mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
            # Exact pixel fraction kept from image A (because integer box bounds round slightly)
            lam = 1.0 - ((y2 - y1) * (x2 - x1) / float(H * W))
        else:
            lam = self._sample_beta(self.mixup_alpha)
            mixed = lam * images + (1.0 - lam) * images[perm]  # (B, 3, 32, 32)

        soft_labels = lam * y_onehot + (1.0 - lam) * y_onehot[perm]  # (B, num_classes)
        return mixed, soft_labels


def _unnormalize_to_hwc(
    tensor_chw: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    """Convert normalized (3, 32, 32) tensor back to [0, 1] (32, 32, 3) for Matplotlib display."""
    m = torch.tensor(mean, dtype=tensor_chw.dtype).view(3, 1, 1)
    s = torch.tensor(std, dtype=tensor_chw.dtype).view(3, 1, 1)
    img = (tensor_chw * s + m).clamp(0.0, 1.0)  # (3, 32, 32) in [0, 1]
    return img.permute(1, 2, 0).cpu().numpy()  # (32, 32, 3)


def save_augmentation_grid(
    output_path: Path = PROJECT_ROOT / "outputs" / "augmented_grid.png",
    num_samples: int = 4,
    seed: int = 42,
) -> Path:
    """Save a side-by-side comparison grid: Original | Basic | Strong | Mixup | CutMix."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.dataset import (
        CIFAR100_MEAN,
        CIFAR100_STD,
        load_cifar100_splits,
        load_metadata,
        normalize_images_numpy,
    )

    fine_names, _ = load_metadata()
    tr_imgs, tr_fine, _ = load_cifar100_splits(seed=seed)["train"]

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tr_imgs), size=num_samples, replace=False)

    basic_pil, _ = build_train_transform("basic")
    strong_pil, strong_post = build_train_transform("strong")
    mean_t = torch.tensor(CIFAR100_MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(CIFAR100_STD, dtype=torch.float32).view(3, 1, 1)

    # Prepare normalized batch of the chosen images for Mixup & CutMix examples
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch_norm = torch.from_numpy(normalize_images_numpy(tr_imgs[chosen], dataset="cifar100"))
    batch_lbls = torch.from_numpy(tr_fine[chosen].copy())
    mixer = MixupCutMix(num_classes=100, prob=1.0)
    mixup_imgs, mixup_soft = mixer(batch_norm, batch_lbls, force_mode="mixup")
    cutmix_imgs, cutmix_soft = mixer(batch_norm, batch_lbls, force_mode="cutmix")

    col_titles = [
        "Original",
        "Basic (Crop + Flip)",
        "Strong (AutoAug + Erase)",
        "Mixup (Blended)",
        "CutMix (Patched)",
    ]
    fig, axes = plt.subplots(num_samples, 5, figsize=(13.5, num_samples * 2.7), squeeze=False)
    fig.suptitle("Task 3.1 — CIFAR-100 Training Augmentations", fontsize=14, fontweight="bold")

    def _soft_caption(soft_row: torch.Tensor) -> str:
        top_vals, top_ids = torch.topk(soft_row, k=2)
        parts = [f"{int(round(v.item() * 100))}% {fine_names[i.item()]}" for v, i in zip(top_vals, top_ids) if v.item() > 0.01]
        return " + ".join(parts)

    for row_i, idx in enumerate(chosen):
        orig_hwc = tr_imgs[idx].transpose(1, 2, 0)  # (32, 32, 3) uint8
        pil_img = Image.fromarray(orig_hwc)
        cls_name = fine_names[int(tr_fine[idx])]

        basic_hwc = basic_pil(pil_img).permute(1, 2, 0).numpy()  # (32, 32, 3) in [0, 1]
        strong_t = (strong_pil(pil_img) - mean_t) / std_t  # normalized (3, 32, 32)
        if strong_post is not None:
            strong_t = strong_post(strong_t)
        strong_hwc = _unnormalize_to_hwc(strong_t, CIFAR100_MEAN, CIFAR100_STD)

        mix_hwc = _unnormalize_to_hwc(mixup_imgs[row_i], CIFAR100_MEAN, CIFAR100_STD)
        cut_hwc = _unnormalize_to_hwc(cutmix_imgs[row_i], CIFAR100_MEAN, CIFAR100_STD)

        row_items = [
            (orig_hwc, cls_name),
            (basic_hwc, cls_name),
            (strong_hwc, cls_name),
            (mix_hwc, _soft_caption(mixup_soft[row_i])),
            (cut_hwc, _soft_caption(cutmix_soft[row_i])),
        ]
        for col_i, (img_disp, sub) in enumerate(row_items):
            ax = axes[row_i, col_i]
            ax.imshow(img_disp, interpolation="nearest")
            title = f"{col_titles[col_i]}\n{sub}" if row_i == 0 else sub
            ax.set_title(title, fontsize=8.5)
            ax.axis("off")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _smoke_test() -> None:
    """Run with: python -m src.augmentations"""
    from src.dataset import get_dataloaders

    torch.manual_seed(0)
    np.random.seed(0)

    # 1. Check all 3 presets on both CIFAR-100 and CIFAR-10
    for ds_name, n_cls in (("cifar100", 100), ("cifar10", 10)):
        for preset in VALID_PRESETS:
            loaders = get_dataloaders(dataset=ds_name, batch_size=16, augment=preset)
            x_tr, y_tr, _ = next(iter(loaders["train"]))
            assert x_tr.shape == (16, 3, 32, 32) and x_tr.dtype == torch.float32
            assert torch.isfinite(x_tr).all()

            # 2. Validation MUST stay 100% deterministic (never augmented!)
            x_val_1, y_val_1, _ = next(iter(loaders["val"]))
            x_val_2, y_val_2, _ = next(iter(loaders["val"]))
            assert torch.equal(x_val_1, x_val_2) and torch.equal(y_val_1, y_val_2)

        # 3. Check Mixup & CutMix shapes and soft-label row sums
        mixer = MixupCutMix(num_classes=n_cls, prob=1.0)
        for mode in ("mixup", "cutmix"):
            xm, ym = mixer(x_tr, y_tr, force_mode=mode)
            assert xm.shape == (16, 3, 32, 32) and torch.isfinite(xm).all()
            assert ym.shape == (16, n_cls)
            assert torch.all((ym >= 0.0) & (ym <= 1.0))
            assert torch.allclose(ym.sum(dim=1), torch.ones(16), atol=1e-5)

        print(f"[PASS] {ds_name:8s}: presets {VALID_PRESETS}, deterministic val, Mixup & CutMix OK")

    grid_path = save_augmentation_grid()
    print(f"[PASS] Saved augmentation comparison grid -> {grid_path}")


if __name__ == "__main__":
    _smoke_test()
