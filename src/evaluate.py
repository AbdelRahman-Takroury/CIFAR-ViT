"""Task 4.1 — Final Held-Out Test Evaluation (10,000 Test Images).

Evaluates every saved Milestone 3 checkpoint (`best.pt`) ONCE on the untouched
10,000-image test split (`include_test=True`, zero augmentation) and computes:
  - Test Loss
  - Test Top-1 Accuracy (%)
  - Test Top-5 Accuracy (%)
  - 20-Superclass Accuracy (%) for CIFAR-100 runs (N/A for CIFAR-10)
  - Top confused class pairs saved for Milestone 4 analysis & plots

Run from project root:
    python -m src.evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import (
    DATASET_STATS,
    PROJECT_ROOT,
    get_dataloaders,
    load_cifar10_metadata,
    load_metadata,
)
from src.train import TrainConfig, build_model, compute_topk_accuracy


def discover_runs(runs_dir: Path) -> List[Path]:
    """Find all completed run folders with `best.pt`, ignoring `_` smoke-test folders."""
    found: List[Path] = []
    for ckpt in sorted(runs_dir.rglob("best.pt")):
        run_dir = ckpt.parent
        if any(part.startswith("_") for part in run_dir.relative_to(runs_dir).parts):
            continue
        found.append(run_dir)
    # Sort neatly by folder name (exp1, exp2, ..., exp7)
    return sorted(found, key=lambda p: p.name)


def build_fine_to_coarse_map(fine_labels: np.ndarray, coarse_labels: np.ndarray) -> np.ndarray:
    """Build lookup array mapping each fine class (0..99) -> its exact superclass (0..19)."""
    mapping = np.zeros(100, dtype=np.int64)
    for f_id, c_id in zip(fine_labels, coarse_labels):
        mapping[int(f_id)] = int(c_id)
    return mapping


@torch.no_grad()
def evaluate_checkpoint(
    run_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    out_eval_dir: Path = PROJECT_ROOT / "outputs" / "evaluation",
) -> Dict[str, object]:
    """Load `best.pt` and run one clean pass over the 10,000-image held-out test set."""
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    # Keep only valid TrainConfig fields in case config has extra metadata
    valid_keys = TrainConfig.__dataclass_fields__.keys()
    cfg = TrainConfig(**{k: v for k, v in cfg_dict.items() if k in valid_keys})

    ds_key = cfg.dataset.lower()
    _, _, num_classes = DATASET_STATS[ds_key]
    model = build_model(cfg, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Unlock the 10,000-image held-out test split (augment="none" -> clean normalized images)
    loaders = get_dataloaders(
        dataset=ds_key,
        batch_size=batch_size,
        num_workers=0,
        seed=cfg.seed,
        include_test=True,
        augment="none",
    )
    test_loader = loaders["test"]

    t0 = time.perf_counter()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_samples = 0

    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_coarse: List[np.ndarray] = []

    for images, fine_labels, coarse_labels in test_loader:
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

        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(fine_labels.numpy())
        all_coarse.append(coarse_labels.numpy())

    elapsed = time.perf_counter() - t0
    preds_np = np.concatenate(all_preds)  # (10000,)
    targets_np = np.concatenate(all_targets)  # (10000,)
    coarse_np = np.concatenate(all_coarse)  # (10000,)

    # Superclass accuracy only applies to CIFAR-100 (CIFAR-10 has no separate 20-superclass hierarchy)
    superclass_acc: Optional[float] = None
    if ds_key == "cifar100":
        fine_names, coarse_names = load_metadata()
        f2c = build_fine_to_coarse_map(targets_np, coarse_np)
        pred_coarse = f2c[preds_np]
        superclass_acc = round(100.0 * float(np.mean(pred_coarse == coarse_np)), 2)
    else:
        fine_names = load_cifar10_metadata()
        coarse_names = None

    # Find top-5 most confused (true -> predicted) class pairs
    wrong_mask = preds_np != targets_np
    pair_counts = Counter(
        (fine_names[int(t)], fine_names[int(p)])
        for t, p in zip(targets_np[wrong_mask], preds_np[wrong_mask])
    )
    top_confusions = [
        {"true": t, "predicted": p, "count": c} for (t, p), c in pair_counts.most_common(10)
    ]

    # Save raw predictions for Milestone 4 Task 4.2 plots (confusion matrices & error comparisons)
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_eval_dir / f"preds_{run_dir.name}.npz",
        preds=preds_np,
        targets=targets_np,
        coarse_targets=coarse_np,
    )

    return {
        "run_name": run_dir.name,
        "model": cfg.model,
        "dataset": ds_key,
        "augment": cfg.augment,
        "mixup": cfg.mixup,
        "patch_size": cfg.patch_size if cfg.model != "cnn" else None,
        "depth": cfg.depth if cfg.model != "cnn" else None,
        "params": n_params,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "best_val_top1": round(float(ckpt.get("best_val_top1", 0.0)), 2),
        "test_loss": round(total_loss / max(1, total_samples), 4),
        "test_top1": round(total_top1 / max(1, total_samples), 2),
        "test_top5": round(total_top5 / max(1, total_samples), 2),
        "test_superclass_acc": superclass_acc,
        "eval_sec": round(elapsed, 1),
        "top_confusions": top_confusions,
    }


def evaluate_all(
    runs_dir: Path = PROJECT_ROOT / "outputs" / "runs",
    out_dir: Path = PROJECT_ROOT / "outputs" / "evaluation",
    batch_size: int = 256,
) -> List[Dict[str, object]]:
    """Evaluate all discovered checkpoints and save test_summary.json + test_summary.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dirs = discover_runs(runs_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No best.pt checkpoints found under {runs_dir}")

    print(f"=== Milestone 4 Held-Out Test Evaluation (10,000 test images) | Device: {device} ===")
    print(
        f"{'Run Name':<26} | {'DS':<8} | {'Val1':>6} | {'Test1':>6} | {'Test5':>6} | {'Super20':>7} | {'Loss':>6} | {'Sec':>5}"
    )
    print("-" * 92)

    results: List[Dict[str, object]] = []
    for rd in run_dirs:
        res = evaluate_checkpoint(rd, device=device, batch_size=batch_size, out_eval_dir=out_dir)
        results.append(res)
        sup_str = f"{res['test_superclass_acc']:6.2f}%" if res["test_superclass_acc"] is not None else "    N/A"
        print(
            f"{res['run_name']:<26} | {res['dataset']:<8} | {res['best_val_top1']:5.2f}% | "
            f"{res['test_top1']:5.2f}% | {res['test_top5']:5.2f}% | {sup_str} | "
            f"{res['test_loss']:6.4f} | {res['eval_sec']:5.1f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_fields = [
        "run_name", "model", "dataset", "augment", "mixup", "patch_size", "depth",
        "params", "best_epoch", "best_val_top1", "test_loss", "test_top1",
        "test_top5", "test_superclass_acc", "eval_sec",
    ]
    with (out_dir / "test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_fields})

    print(f"\nSaved official test results -> {out_dir / 'test_summary.csv'} & test_summary.json")
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate all saved checkpoints on the 10,000-image test set.")
    p.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "outputs" / "runs")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    evaluate_all(runs_dir=args.runs_dir, out_dir=args.out_dir, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
