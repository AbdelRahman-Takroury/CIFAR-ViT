"""Task 4.2 — Milestone 4 Visualization & Error Analysis Figures.

Generates 4 report-ready figures under `outputs/figures/` using our real
Milestone 3 training logs (`outputs/runs/`) and Milestone 4 held-out test
results (`outputs/evaluation/`):

    1. fig1_training_curves.png            Val Top-1, Val Loss, and Overfitting Gap
    2. fig2_test_comparison_bars.png       Official Test Top-1 / Superclass / Top-5 + CIFAR-10 comparison
    3. fig3_vit_attention_heatmaps.png     Attention Rollout heatmaps (Basic ViT vs Upgraded ViT)
    4. fig4_superclass_confusion.png       20-Superclass confusion matrix + Top confused fine-class pairs

Run from project root:
    python -m src.visualize
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import (
    CIFAR100_MEAN,
    CIFAR100_STD,
    PROJECT_ROOT,
    load_metadata,
    load_raw_split,
    normalize_images_numpy,
)
from src.evaluate import build_fine_to_coarse_map, discover_runs
from src.train import TrainConfig, build_model

RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

SHORT_LABELS = {
    "exp1_vit_basic_none": "Basic ViT (no aug)",
    "exp2_vit_basic_strong": "Basic ViT (+ strong aug)",
    "exp3_vit_upgraded_strong": "Upgraded ViT (patch=4, d=6)",
    "exp4_cnn_baseline": "CNN Baseline (CIFARResNet)",
    "exp5_vit_depth4": "Upgraded ViT (depth=4)",
    "exp6_vit_patch8": "Upgraded ViT (patch=8)",
    "exp7_bonus_cifar10": "Upgraded ViT (CIFAR-10)",
}

COLORS = {
    "exp1_vit_basic_none": "#D93025",
    "exp2_vit_basic_strong": "#F9AB00",
    "exp3_vit_upgraded_strong": "#1A73E8",
    "exp4_cnn_baseline": "#188038",
    "exp5_vit_depth4": "#9334E6",
    "exp6_vit_patch8": "#00ACC1",
    "exp7_bonus_cifar10": "#E37400",
}


def _load_histories(runs_dir: Path) -> Dict[str, List[Dict[str, float]]]:
    histories: Dict[str, List[Dict[str, float]]] = {}
    for rd in discover_runs(runs_dir):
        hp = rd / "history.json"
        if hp.is_file():
            histories[rd.name] = json.loads(hp.read_text(encoding="utf-8"))
    return histories


def plot_training_curves(runs_dir: Path = RUNS_DIR, out_dir: Path = FIG_DIR) -> Path:
    """Figure 1: Validation Top-1, Validation Loss, and Overfitting Gap (Train vs Val)."""
    histories = _load_histories(runs_dir)
    c100_order = [
        "exp1_vit_basic_none",
        "exp2_vit_basic_strong",
        "exp3_vit_upgraded_strong",
        "exp4_cnn_baseline",
        "exp5_vit_depth4",
        "exp6_vit_patch8",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    fig.suptitle("Milestone 3–4 — CIFAR-100 Training & Validation Dynamics (150 Epochs)", fontsize=14, fontweight="bold")

    for name in c100_order:
        if name not in histories:
            continue
        h = histories[name]
        ep = [r["epoch"] for r in h]
        va1 = [r["val_top1"] for r in h]
        val_loss = [r["val_loss"] for r in h]
        lbl = SHORT_LABELS.get(name, name)
        col = COLORS.get(name, None)
        lw = 2.3 if name in ("exp3_vit_upgraded_strong", "exp4_cnn_baseline") else 1.7
        axes[0].plot(ep, va1, label=lbl, color=col, linewidth=lw)
        axes[1].plot(ep, val_loss, label=lbl, color=col, linewidth=lw)

    axes[0].set_title("Validation Top-1 Accuracy (%)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("Validation Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)

    # Panel C: Overfitting contrast (exp1 no aug vs exp3 upgraded + strong aug)
    for name, title_tag in (
        ("exp1_vit_basic_none", "Basic ViT (no aug)"),
        ("exp3_vit_upgraded_strong", "Upgraded ViT (strong aug)"),
    ):
        if name not in histories:
            continue
        h = histories[name]
        ep = [r["epoch"] for r in h]
        tr1 = [r["train_top1"] for r in h]
        va1 = [r["val_top1"] for r in h]
        col = COLORS[name]
        axes[2].plot(ep, tr1, linestyle="--", color=col, alpha=0.75, linewidth=1.6, label=f"{title_tag} — Train")
        axes[2].plot(ep, va1, linestyle="-", color=col, linewidth=2.2, label=f"{title_tag} — Val")

    axes[2].set_title("Overfitting Check: Train (dashed) vs Val (solid)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Top-1 Accuracy (%)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8, loc="lower right")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig1_training_curves.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_test_comparison_bars(eval_dir: Path = EVAL_DIR, out_dir: Path = FIG_DIR) -> Path:
    """Figure 2: Official 10,000-image Test Top-1 / Superclass / Top-5 + CIFAR-100 vs CIFAR-10."""
    summary = json.loads((eval_dir / "test_summary.json").read_text(encoding="utf-8"))
    by_name = {r["run_name"]: r for r in summary}

    c100_names = [
        "exp1_vit_basic_none",
        "exp2_vit_basic_strong",
        "exp3_vit_upgraded_strong",
        "exp4_cnn_baseline",
        "exp5_vit_depth4",
        "exp6_vit_patch8",
    ]
    c100_rows = [by_name[n] for n in c100_names if n in by_name]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [2.2, 1.0]})
    fig.suptitle("Milestone 4 — Official Held-Out Test Set Performance (10,000 Unseen Images)", fontsize=14, fontweight="bold")

    x = np.arange(len(c100_rows))
    w = 0.26
    top1 = [r["test_top1"] for r in c100_rows]
    sup = [r["test_superclass_acc"] for r in c100_rows]
    top5 = [r["test_top5"] for r in c100_rows]

    b1 = ax1.bar(x - w, top1, width=w, label="Test Top-1 (100 classes)", color="#1A73E8")
    b2 = ax1.bar(x, sup, width=w, label="20-Superclass Acc", color="#F9AB00")
    b3 = ax1.bar(x + w, top5, width=w, label="Test Top-5", color="#188038")

    for bars in (b1, b2, b3):
        for bar in bars:
            h_val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h_val + 0.8, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[r["run_name"]] for r in c100_rows], rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("CIFAR-100 Ablation Ladder & CNN Baseline")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Panel B: Same Upgraded ViT on CIFAR-100 (450/class) vs CIFAR-10 (4,500/class)
    if "exp3_vit_upgraded_strong" in by_name and "exp7_bonus_cifar10" in by_name:
        r100 = by_name["exp3_vit_upgraded_strong"]
        r10 = by_name["exp7_bonus_cifar10"]
        xb = np.arange(2)
        wb = 0.32
        t1_pair = [r100["test_top1"], r10["test_top1"]]
        t5_pair = [r100["test_top5"], r10["test_top5"]]
        p1 = ax2.bar(xb - wb / 2, t1_pair, width=wb, label="Test Top-1", color="#1A73E8")
        p2 = ax2.bar(xb + wb / 2, t5_pair, width=wb, label="Test Top-5", color="#188038")
        for bars in (p1, p2):
            for bar in bars:
                hv = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.9, f"{hv:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(["CIFAR-100\n(450 train/class)", "CIFAR-10\n(4,500 train/class)"], fontsize=9)
        ax2.set_ylim(0, 108)
        ax2.set_title("Effect of Samples per Class\n(Same Upgraded ViT)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8.5, loc="lower right")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig2_test_comparison_bars.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


@torch.no_grad()
def _compute_attention_rollout(model: torch.nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Attention Rollout spatial map (B, 8, 8) and class probabilities (B, 100).

    Attention Rollout multiplies (0.5 * I + 0.5 * mean_head_attn) across all encoder blocks
    to account for residual shortcuts, producing a clean map of which 8x8 patches drove the guess.
    """
    logits, attn_maps = model(x, return_attn=True)  # attn_maps: list of 6 x (B, H, N, N)
    probs = logits.softmax(dim=-1)  # (B, 100)

    B, _, N, _ = attn_maps[0].shape
    eye = torch.eye(N, device=x.device).unsqueeze(0).expand(B, -1, -1)  # (B, N, N)
    rollout = eye.clone()
    for attn in attn_maps:
        a_mean = attn.mean(dim=1)  # average across 8 heads -> (B, N, N)
        a_res = 0.5 * a_mean + 0.5 * eye  # add residual identity path
        a_res = a_res / a_res.sum(dim=-1, keepdim=True)  # re-normalize rows to sum to 1
        rollout = a_res @ rollout  # (B, N, N)

    if model.pool is None:
        # Basic ViT: row 0 is [CLS] attending to the 64 patch tokens (indices 1..64)
        patch_importance = rollout[:, 0, 1:]  # (B, 64)
    else:
        # Upgraded ViT (SeqPool): weight each token's rollout row by SeqPool's learned weights
        # Get final token representations before SeqPool to read exact SeqPool weights
        tok = model.patch_embed(x)
        for blk in model.blocks:
            tok = blk(tok)
        tok = model.norm(tok)
        seq_w = model.pool.score(tok).softmax(dim=1).squeeze(-1)  # (B, 64)
        patch_importance = torch.bmm(seq_w.unsqueeze(1), rollout).squeeze(1)  # (B, 64)

    g = int(round(patch_importance.shape[1] ** 0.5))  # 8
    maps = patch_importance.reshape(B, 1, g, g)  # (B, 1, 8, 8)
    # Upsample smoothly to 32x32 for overlay on original image
    maps_up = F.interpolate(maps, size=(32, 32), mode="bilinear", align_corners=False).squeeze(1)  # (B, 32, 32)
    # Normalize each image's heatmap cleanly to [0, 1]
    mins = maps_up.amin(dim=(1, 2), keepdim=True)
    maxs = maps_up.amax(dim=(1, 2), keepdim=True)
    maps_up = (maps_up - mins) / (maxs - mins + 1e-8)
    return maps_up.cpu(), probs.cpu()


def plot_attention_heatmaps(runs_dir: Path = RUNS_DIR, out_dir: Path = FIG_DIR) -> Path:
    """Figure 3: Side-by-side Attention Rollout heatmaps (Basic ViT vs Upgraded ViT) on real test photos."""
    run_map = {rd.name: rd for rd in discover_runs(runs_dir)}
    basic_dir = run_map["exp2_vit_basic_strong"]
    up_dir = run_map["exp3_vit_upgraded_strong"]

    def _load_vit(rd: Path) -> torch.nn.Module:
        ckpt = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
        valid = TrainConfig.__dataclass_fields__.keys()
        cfg = TrainConfig(**{k: v for k, v in ckpt["config"].items() if k in valid})
        m = build_model(cfg, num_classes=100)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        return m

    m_basic = _load_vit(basic_dir)
    m_up = _load_vit(up_dir)

    fine_names, _ = load_metadata()
    te_imgs, te_fine, _ = load_raw_split("test")

    # Pick 6 recognizable, visually distinct CIFAR-100 test classes
    target_classes = ["tiger", "rocket", "apple", "castle", "rose", "motorcycle"]
    chosen_indices: List[int] = []
    for cname in target_classes:
        cid = fine_names.index(cname)
        idx = int(np.where(te_fine == cid)[0][0])
        chosen_indices.append(idx)

    sel_imgs = te_imgs[chosen_indices]  # (6, 3, 32, 32) uint8
    sel_lbls = te_fine[chosen_indices]  # (6,)
    x_norm = torch.from_numpy(normalize_images_numpy(sel_imgs, dataset="cifar100"))

    basic_maps, basic_probs = _compute_attention_rollout(m_basic, x_norm)
    up_maps, up_probs = _compute_attention_rollout(m_up, x_norm)

    fig, axes = plt.subplots(3, 6, figsize=(15.5, 8.2))
    fig.suptitle("Milestone 4 — ViT Self-Attention Rollout Heatmaps on Held-Out CIFAR-100 Test Images", fontsize=14, fontweight="bold")
    row_labels = ["Original Test Image", "Basic ViT (exp2)\nAttention Rollout", "Upgraded ViT (exp3)\nAttention Rollout"]

    for col in range(6):
        img_hwc = sel_imgs[col].transpose(1, 2, 0)  # (32, 32, 3) uint8
        true_name = fine_names[int(sel_lbls[col])]

        b_pred = int(basic_probs[col].argmax().item())
        b_conf = 100.0 * float(basic_probs[col, b_pred].item())
        u_pred = int(up_probs[col].argmax().item())
        u_conf = 100.0 * float(up_probs[col, u_pred].item())

        axes[0, col].imshow(img_hwc, interpolation="nearest")
        axes[0, col].set_title(f"True: {true_name}", fontsize=9.5, fontweight="bold")

        axes[1, col].imshow(img_hwc, interpolation="nearest")
        axes[1, col].imshow(basic_maps[col].numpy(), cmap="inferno", alpha=0.55)
        b_ok = "✓" if b_pred == int(sel_lbls[col]) else "✗"
        axes[1, col].set_title(f"{b_ok} {fine_names[b_pred]} ({b_conf:.0f}%)", fontsize=8.5,
                               color=("#188038" if b_ok == "✓" else "#D93025"))

        axes[2, col].imshow(img_hwc, interpolation="nearest")
        axes[2, col].imshow(up_maps[col].numpy(), cmap="inferno", alpha=0.55)
        u_ok = "✓" if u_pred == int(sel_lbls[col]) else "✗"
        axes[2, col].set_title(f"{u_ok} {fine_names[u_pred]} ({u_conf:.0f}%)", fontsize=8.5,
                               color=("#188038" if u_ok == "✓" else "#D93025"))

        for r in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    for r, rlab in enumerate(row_labels):
        axes[r, 0].set_ylabel(rlab, fontsize=9.5, fontweight="bold")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig3_vit_attention_heatmaps.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_superclass_confusion_and_errors(eval_dir: Path = EVAL_DIR, out_dir: Path = FIG_DIR) -> Path:
    """Figure 4: 20-Superclass Confusion Matrix (Upgraded ViT) + Top Confused Fine-Class Pairs."""
    _, coarse_names = load_metadata()
    summary = json.loads((eval_dir / "test_summary.json").read_text(encoding="utf-8"))
    by_name = {r["run_name"]: r for r in summary}

    # Load saved test predictions for Upgraded ViT (exp3)
    npz = np.load(eval_dir / "preds_exp3_vit_upgraded_strong.npz")
    preds_f = npz["preds"]
    targets_f = npz["targets"]
    targets_c = npz["coarse_targets"]
    f2c = build_fine_to_coarse_map(targets_f, targets_c)
    preds_c = f2c[preds_f]

    # Build 20 x 20 row-normalized superclass confusion matrix (%)
    cm = np.zeros((20, 20), dtype=np.float32)
    for tc, pc in zip(targets_c, preds_c):
        cm[int(tc), int(pc)] += 1.0
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle("Milestone 4 — Error Analysis: 20-Superclass Confusion & Top Fine-Class Confusions", fontsize=14, fontweight="bold")

    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    short_coarse = [c.replace("_", " ").replace("large man-made outdoor things", "outdoor structures")
                    .replace("large natural outdoor scenes", "natural scenes")
                    .replace("non-insect invertebrates", "invertebrates") for c in coarse_names]
    ax1.set_xticks(range(20))
    ax1.set_yticks(range(20))
    ax1.set_xticklabels(short_coarse, rotation=45, ha="right", fontsize=7.5)
    ax1.set_yticklabels(short_coarse, fontsize=7.5)
    ax1.set_xlabel("Predicted Superclass")
    ax1.set_ylabel("True Superclass")
    ax1.set_title(f"Upgraded ViT (exp3) — 20-Superclass Confusion Matrix ({by_name['exp3_vit_upgraded_strong']['test_superclass_acc']:.2f}% acc)")
    for i in range(20):
        ax1.text(i, i, f"{cm_pct[i, i]:.0f}", ha="center", va="center", fontsize=6.5,
                 color="white" if cm_pct[i, i] > 50 else "black", fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03, label="Row %")

    # Panel B: Top-10 confused fine-class pairs for Upgraded ViT vs exact CNN counts from saved preds
    fine_names, _ = load_metadata()
    top_vit = by_name["exp3_vit_upgraded_strong"]["top_confusions"][:10]
    cnn_npz = np.load(eval_dir / "preds_exp4_cnn_baseline.npz")
    cnn_preds_f, cnn_targets_f = cnn_npz["preds"], cnn_npz["targets"]
    name_to_id = {n: i for i, n in enumerate(fine_names)}

    labels = [f"{c['true']} -> {c['predicted']}" for c in top_vit][::-1]
    vit_counts = [c["count"] for c in top_vit][::-1]
    cnn_counts = [
        int(np.sum((cnn_targets_f == name_to_id[c["true"]]) & (cnn_preds_f == name_to_id[c["predicted"]])))
        for c in top_vit
    ][::-1]

    y = np.arange(len(labels))
    h = 0.38
    ax2.barh(y + h / 2, vit_counts, height=h, label="Upgraded ViT (exp3)", color="#1A73E8")
    ax2.barh(y - h / 2, cnn_counts, height=h, label="CNN Baseline (exp4)", color="#188038", alpha=0.85)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.set_xlabel("Misclassified Test Images (out of 100 per class)")
    ax2.set_title("Top-10 Most Confused Fine-Class Pairs\n(Almost All Within the Same Superclass!)")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig4_superclass_confusion.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def generate_all() -> List[Path]:
    paths = [
        plot_training_curves(),
        plot_test_comparison_bars(),
        plot_attention_heatmaps(),
        plot_superclass_confusion_and_errors(),
    ]
    print("=== Milestone 4 Figures Generated ===")
    for p in paths:
        print(f"  [PASS] {p}")
    return paths


if __name__ == "__main__":
    generate_all()
