"""Task 3.2 — Training & Optimization Engine for CIFAR-100 / CIFAR-10 (ViT & CNN).

Trains 100% from scratch on the 45,000-image training split and evaluates/checkpoints
ONLY on the 5,000-image validation split (never touches the 10,000-image test set).

Example commands (run from project root):
    # Fast 10-second CPU smoke test:
    python -m src.train --model vit_basic --epochs 2 --max-batches 4 --batch-size 32

    # Full GPU run (Colab / Kaggle T4):
    python -m src.train --model vit_upgraded --dataset cifar100 --augment strong --mixup --epochs 150
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.augmentations import MixupCutMix
from src.cnn_baseline import CIFARResNet
from src.dataset import DATASET_STATS, PROJECT_ROOT, get_dataloaders
from src.vit import VisionTransformer


@dataclass
class TrainConfig:
    """All hyperparameters for one training run, saved to config.json for reproducibility."""

    model: str = "vit_upgraded"  # "vit_basic", "vit_upgraded", or "cnn"
    dataset: str = "cifar100"  # "cifar100" or "cifar10"
    augment: str = "strong"  # "none", "basic", or "strong"
    mixup: bool = False  # True enables batch-level Mixup/CutMix
    mixup_prob: float = 0.5
    epochs: int = 150
    batch_size: int = 128
    lr: float = 1e-3
    min_lr: float = 1e-5
    warmup_epochs: int = 10
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    # ViT architecture knobs (ignored when model == "cnn")
    patch_size: int = 4
    embed_dim: int = 256
    depth: int = 6
    num_heads: int = 8
    mlp_ratio: float = 3.0
    drop_path: float = 0.1  # used only for vit_upgraded unless overridden
    # System / logging
    seed: int = 42
    num_workers: int = 0
    use_amp: bool = True  # automatic fp16 mixed precision on CUDA GPU (fp32 on CPU)
    max_batches: Optional[int] = None  # cap batches per epoch for fast CPU smoke tests
    run_name: Optional[str] = None
    output_dir: str = str(PROJECT_ROOT / "outputs" / "runs")


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: TrainConfig, num_classes: int) -> nn.Module:
    """Create Basic ViT, Upgraded Small-Data ViT, or CIFARResNet from scratch."""
    key = cfg.model.lower()
    if key == "vit_basic":
        return VisionTransformer(
            num_classes=num_classes,
            patch_size=cfg.patch_size,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            stem_type="linear",
            use_lsa=False,
            pool_type="cls",
            drop_path_rate=0.0,
        )
    if key == "vit_upgraded":
        return VisionTransformer(
            num_classes=num_classes,
            patch_size=cfg.patch_size,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            stem_type="conv",
            use_lsa=True,
            pool_type="seqpool",
            drop_path_rate=cfg.drop_path,
        )
    if key == "cnn":
        return CIFARResNet(num_classes=num_classes)
    raise ValueError(f"Unknown model {cfg.model!r}. Choose 'vit_basic', 'vit_upgraded', or 'cnn'.")


def build_optimizer_and_scheduler(
    model: nn.Module, cfg: TrainConfig
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW (no weight decay on biases/norms/embeddings) + Linear Warmup & Cosine Decay."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    no_decay_keywords = ("bias", "norm", "cls_token", "pos_embed", "log_scale")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # 1D parameters (biases, LayerNorm/BatchNorm scales) and position/CLS tags should not be decayed
        if param.ndim <= 1 or any(k in name.lower() for k in no_decay_keywords):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )

    min_ratio = cfg.min_lr / max(cfg.lr, 1e-12)
    warmup = max(0, min(cfg.warmup_epochs, cfg.epochs - 1))

    def lr_lambda(epoch_idx: int) -> float:
        # Linear warmup: gently ramp from 1/warmup -> 1.0 over the first `warmup` epochs
        if warmup > 0 and epoch_idx < warmup:
            return float(epoch_idx + 1) / float(warmup)
        # Cosine annealing: smoothly curve from 1.0 down to min_ratio
        progress = float(epoch_idx - warmup) / float(max(1, cfg.epochs - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def compute_topk_accuracy(
    logits: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1, 5)
) -> List[float]:
    """Return Top-k accuracy percentages (0..100) for a batch of logits (B, C) and targets (B,)."""
    with torch.no_grad():
        max_k = min(max(topk), logits.shape[1])
        _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)  # (B, max_k)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))  # (B, max_k) bool
        batch_size = float(targets.shape[0])
        results: List[float] = []
        for k in topk:
            k_eff = min(k, logits.shape[1])
            correct_k = correct[:, :k_eff].any(dim=1).float().sum().item()
            results.append(100.0 * correct_k / batch_size)
        return results


def _soft_cross_entropy(
    logits: torch.Tensor, soft_targets: torch.Tensor, label_smoothing: float
) -> torch.Tensor:
    """Cross-entropy for soft probability targets (B, C) with optional label smoothing."""
    num_classes = logits.shape[1]
    if label_smoothing > 0.0:
        soft_targets = soft_targets * (1.0 - label_smoothing) + label_smoothing / float(num_classes)
    log_probs = F.log_softmax(logits, dim=-1)  # (B, C)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: TrainConfig,
    mixer: Optional[MixupCutMix],
    scaler: Optional[torch.amp.GradScaler],
) -> Tuple[float, float]:
    """Run one training epoch; returns (avg_train_loss, avg_train_top1_pct)."""
    model.train()
    use_cuda_amp = device.type == "cuda" and cfg.use_amp and scaler is not None

    total_loss = 0.0
    total_top1 = 0.0
    total_samples = 0

    for step, (images, fine_labels, _coarse) in enumerate(loader):
        if cfg.max_batches is not None and step >= cfg.max_batches:
            break

        images = images.to(device, non_blocking=True)  # (B, 3, 32, 32)
        targets = fine_labels.to(device, non_blocking=True)  # (B,)
        bs = int(images.shape[0])

        if mixer is not None:
            images_in, soft_targets = mixer(images, targets)  # (B, 3, 32, 32), (B, C)
        else:
            images_in, soft_targets = images, None

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_cuda_amp):
            logits = model(images_in)  # (B, num_classes)
            if soft_targets is not None:
                loss = _soft_cross_entropy(logits, soft_targets, cfg.label_smoothing)
            else:
                loss = F.cross_entropy(logits, targets, label_smoothing=cfg.label_smoothing)

        if use_cuda_amp and scaler is not None:
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

        # Track approximate Top-1 accuracy (against dominant label when Mixup/CutMix is used)
        ref_targets = soft_targets.argmax(dim=1) if soft_targets is not None else targets
        top1 = compute_topk_accuracy(logits, ref_targets, topk=(1,))[0]
        total_loss += loss.item() * bs
        total_top1 += top1 * bs
        total_samples += bs

    return total_loss / max(1, total_samples), total_top1 / max(1, total_samples)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Evaluate cleanly on the validation split; returns (val_loss, val_top1_pct, val_top5_pct)."""
    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    for step, (images, fine_labels, _coarse) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)  # (B, 3, 32, 32)
        targets = fine_labels.to(device, non_blocking=True)  # (B,)
        bs = int(images.shape[0])

        logits = model(images)  # (B, num_classes)
        loss = F.cross_entropy(logits, targets)
        top1, top5 = compute_topk_accuracy(logits, targets, topk=(1, 5))

        total_loss += loss.item() * bs
        total_top1 += top1 * bs
        total_top5 += top5 * bs
        total_samples += bs

    denom = max(1, total_samples)
    return total_loss / denom, total_top1 / denom, total_top5 / denom


def _save_history(run_dir: Path, history: List[Dict[str, float]]) -> None:
    """Save per-epoch metrics to both history.json and history.csv."""
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if not history:
        return
    fieldnames = list(history[0].keys())
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def run_training(cfg: TrainConfig) -> Dict[str, object]:
    """Full training & validation pipeline. Never loads or touches the held-out test set."""
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_key = cfg.dataset.lower()
    if ds_key not in DATASET_STATS:
        raise ValueError(f"dataset must be 'cifar100' or 'cifar10', got {cfg.dataset!r}")
    _, _, num_classes = DATASET_STATS[ds_key]

    # Strict rule: include_test=False so the 10,000 test images are NEVER loaded during training
    loaders = get_dataloaders(
        dataset=ds_key,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
        include_test=False,
        augment=cfg.augment,
    )

    model = build_model(cfg, num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    mixer = MixupCutMix(num_classes=num_classes, prob=cfg.mixup_prob) if cfg.mixup else None
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and cfg.use_amp) else None

    run_name = cfg.run_name or f"{cfg.model}_{ds_key}_{cfg.augment}{'_mix' if cfg.mixup else ''}"
    run_dir = Path(cfg.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    print(f"=== Training {cfg.model} on {ds_key} ({num_classes} classes) | Device: {device} ===")
    print(f"Params: {n_params:,} | Augment: {cfg.augment} | Mixup/CutMix: {cfg.mixup} | Run dir: {run_dir}")
    print(f"{'Epoch':>5} | {'LR':>8} | {'TrLoss':>7} | {'TrTop1':>6} | {'VaLoss':>7} | {'VaTop1':>6} | {'VaTop5':>6} | {'Sec':>5}")
    print("-" * 72)

    history: List[Dict[str, float]] = []
    best_val_top1 = -1.0
    best_val_top5 = -1.0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        tr_loss, tr_top1 = train_one_epoch(
            model, loaders["train"], optimizer, device, cfg, mixer, scaler
        )
        va_loss, va_top1, va_top5 = evaluate_val(
            model, loaders["val"], device, max_batches=cfg.max_batches
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(tr_loss, 4),
            "train_top1": round(tr_top1, 2),
            "val_loss": round(va_loss, 4),
            "val_top1": round(va_top1, 2),
            "val_top5": round(va_top5, 2),
            "epoch_sec": round(elapsed, 2),
        }
        history.append(row)
        _save_history(run_dir, history)

        marker = ""
        if va_top1 > best_val_top1:
            best_val_top1 = va_top1
            best_val_top5 = va_top5
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "num_classes": num_classes,
                    "epoch": epoch,
                    "best_val_top1": best_val_top1,
                    "best_val_top5": best_val_top5,
                },
                run_dir / "best.pt",
            )
            marker = " *"

        print(
            f"{epoch:5d} | {current_lr:8.6f} | {tr_loss:7.4f} | {tr_top1:5.1f}% | "
            f"{va_loss:7.4f} | {va_top1:5.1f}% | {va_top5:5.1f}% | {elapsed:5.1f}{marker}"
        )

    print(f"\nDone! Best Val Top-1: {best_val_top1:.2f}% | Best Val Top-5: {best_val_top5:.2f}%")
    print(f"Saved checkpoint & logs to: {run_dir}")
    return {
        "run_dir": str(run_dir),
        "best_val_top1": best_val_top1,
        "best_val_top5": best_val_top5,
        "history": history,
    }


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train VisionTransformer or CIFARResNet from scratch.")
    p.add_argument("--model", choices=("vit_basic", "vit_upgraded", "cnn"), default="vit_upgraded")
    p.add_argument("--dataset", choices=("cifar100", "cifar10"), default="cifar100")
    p.add_argument("--augment", choices=("none", "basic", "strong"), default="strong")
    p.add_argument("--mixup", action="store_true", help="Enable batch-level Mixup/CutMix")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-amp", action="store_true", help="Disable fp16 mixed precision on GPU")
    p.add_argument("--max-batches", type=int, default=None, help="Cap batches per epoch (smoke test)")
    p.add_argument("--run-name", type=str, default=None)
    args = p.parse_args()

    return TrainConfig(
        model=args.model,
        dataset=args.dataset,
        augment=args.augment,
        mixup=args.mixup,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        drop_path=args.drop_path,
        seed=args.seed,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        max_batches=args.max_batches,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    run_training(parse_args())
