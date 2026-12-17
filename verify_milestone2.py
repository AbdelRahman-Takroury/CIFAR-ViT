"""Milestone 2 checks: shapes, parameters, gradients, attention maps, 16-image sanity learning.

Run from the project root:
    python verify_milestone2.py

The 16-image test is NOT real training: it only shows that each model is able to learn.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from src.cnn_baseline import CIFARResNet
from src.dataset import load_raw_split, normalize_images_numpy
from src.vit import VisionTransformer

UPGRADES = dict(stem_type="conv", use_lsa=True, pool_type="seqpool", drop_path_rate=0.1)

MODELS = {
    "Basic ViT": lambda: VisionTransformer(num_classes=100),
    "Upgraded ViT": lambda: VisionTransformer(num_classes=100, **UPGRADES),
    "CIFARResNet": lambda: CIFARResNet(num_classes=100),
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  [PASS] {message}")


def verify(name: str, model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> None:
    print(f"\n=== {name} ===")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {n_params:,}")

    # 1) Output shape
    model.eval()
    with torch.no_grad():
        logits = model(x)
    check(tuple(logits.shape) == (16, 100), "output shape is (16, 100)")

    # 2) Attention maps (ViT only)
    if isinstance(model, VisionTransformer):
        with torch.no_grad():
            _, maps = model(x, return_attn=True)
        check(len(maps) == len(model.blocks), f"one attention map per block ({len(maps)})")
        sums_ok = all(torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)), atol=1e-4) for a in maps)
        check(sums_ok, "attention weights of every token add up to 1")

    # 3) Every parameter receives a finite gradient
    model.train()
    model.zero_grad()
    F.cross_entropy(model(x), y).backward()
    bad = [
        n for n, p in model.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all()
    ]
    check(not bad, "all parameters have finite gradients" + (f" (bad: {bad})" if bad else ""))

    # 4) Memorize 16 images
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.0)
    for step in range(1, 201):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(model(x), y).backward()
        optimizer.step()

        if step % 10 == 0:
            model.eval()
            with torch.no_grad():
                out = model(x)
            loss = F.cross_entropy(out, y).item()
            acc = (out.argmax(1) == y).float().mean().item()
            print(f"  step {step:3d}: loss {loss:.3f}, accuracy {acc:.0%}")
            if acc == 1.0 and loss < 0.1:
                break
    check(acc == 1.0, "model memorized the 16 images")


def main() -> int:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 16 images from the TRAIN file only (the test set is never touched)
    images, fine_labels, _ = load_raw_split("train")
    x = torch.from_numpy(normalize_images_numpy(images[:16])).to(device)
    y = torch.from_numpy(fine_labels[:16].copy()).to(device)

    failed = []
    for name, build in MODELS.items():
        try:
            verify(name, build().to(device), x, y)
        except Exception as exc:
            print(f"  [FAIL] {exc!r}")
            failed.append(name)

    if failed:
        print(f"\nRED: failed for {', '.join(failed)}")
        return 1
    print("\nGREEN: all Milestone 2 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())