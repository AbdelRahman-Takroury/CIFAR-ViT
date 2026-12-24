"""Draw the model architecture diagrams for the Milestone 2 deliverable.

Run from the project root:
    python docs/architecture/make_architecture_diagram.py

Creates (next to this script):
    vit_architecture.png / .pdf        the Vision Transformer (basic model + the three upgrades)
    cnn_baseline_architecture.png/.pdf the CIFAR ResNet baseline

Every number in the diagrams comes from the code in src/vit/ and src/cnn_baseline.py:
    embed_dim D=256, depth=6, heads=8 (head_dim 32), MLP hidden 768 (ratio 3), patch size 4 -> 64 patches.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent

# Colours: grey = shared by every model, blue = basic ViT choice, orange = small-data upgrade choice
GREY, BLUE, ORANGE, GREEN, PURPLE = "#E8EAED", "#D2E3FC", "#FCE8B2", "#CEEAD6", "#E9D2FD"
EDGE = "#3C4043"


def box(ax, x, y, w, h, text, color=GREY, fs=9.5, bold_first=True, ls="-"):
    """Rounded box with centered text; the first line is bold. (x, y) is the lower-left corner."""
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                       fc=color, ec=EDGE, lw=1.3, ls=ls, zorder=2)
    )
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        n = len(lines)
        line_h = min(2.0, h / (n + 0.6))
        top = y + h / 2 + line_h * (n - 1) / 2
        ax.text(x + w / 2, top, lines[0], ha="center", va="center", fontsize=fs + 0.5, fontweight="bold", zorder=3)
        for i, ln in enumerate(lines[1:], start=1):
            ax.text(x + w / 2, top - i * line_h, ln, ha="center", va="center", fontsize=fs, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3,
                fontweight="bold" if bold_first else "normal")


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.8, ly=0.0, style="-|>", color=EDGE, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, lw=1.4,
                                 color=color, zorder=1, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8.5, color="#5F6368",
                ha="left", va="center", style="italic", zorder=3)


def vit_figure() -> None:
    fig, ax = plt.subplots(figsize=(24, 15))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 75)
    ax.axis("off")

    ax.text(60, 73.2, "Vision Transformer from scratch (CIFAR-100): architecture, Milestone 2",
            ha="center", fontsize=20, fontweight="bold")
    ax.text(60, 70.7,
            "Defaults: embed_dim D = 256, depth = 6 encoder blocks, 8 heads (32 numbers each), MLP hidden = 768, "
            "patch 4x4 -> 64 patches, 100 classes.     B = batch size",
            ha="center", fontsize=11.5, color="#3C4043")

    # ---------------------------------------------------------------- A: full pipeline
    ax.text(2, 67.2, "A. Whole model", fontsize=15, fontweight="bold", color="#174EA6")

    box(ax, 18, 61.5, 24, 4.2, "Input image\n(B, 3, 32, 32)", GREY)

    ax.text(2.5, 58.3, "stem_type = \"linear\" (basic)", fontsize=10, color="#174EA6", fontweight="bold", ha="left")
    ax.text(57.5, 58.3, "stem_type = \"conv\" (upgrade)", fontsize=10, color="#B06000", fontweight="bold", ha="right")
    box(ax, 2.5, 45.2, 26, 12.2,
        "Patchify + Linear\ncut into 4x4 patches\n(B,3,32,32) -> (B,64,48)\nLinear 48 -> 256\n(B, 64, 256)", BLUE)
    box(ax, 31.5, 45.2, 26, 12.2,
        "Overlapping conv stem\nConv 3x3, stride 2: 3 -> 128\nBatchNorm + GELU\nConv 3x3, stride 2: 128 -> 256\nflatten 8x8 grid: (B, 64, 256)", ORANGE)
    arrow(ax, 25, 61.5, 16.5, 57.7)
    arrow(ax, 35, 61.5, 43.5, 57.7)

    ax.text(2.5, 42.3, "pool_type = \"cls\" (basic)", fontsize=10, color="#174EA6", fontweight="bold", ha="left")
    ax.text(57.5, 42.3, "pool_type = \"seqpool\" (upgrade)", fontsize=10, color="#B06000", fontweight="bold", ha="right")
    box(ax, 2.5, 35.2, 26, 5.6, "Prepend [CLS] token\n(learnable, 256 numbers)\n(B, 65, 256)", BLUE, fs=9)
    box(ax, 31.5, 35.2, 26, 5.6, "No [CLS] token\nkeep the 64 patch tokens\n(B, 64, 256)", ORANGE, fs=9)
    arrow(ax, 25.5, 45.2, 25.5, 41.0)
    arrow(ax, 34.5, 45.2, 34.5, 41.0)

    box(ax, 10, 28.4, 40, 4.6, "+ Learnable positional embedding\n(1, N, 256) added to every image;  N = 65 (basic) or 64 (seqpool)", GREY, fs=9)
    arrow(ax, 18, 35.2, 22, 33.2)
    arrow(ax, 42, 35.2, 38, 33.2)

    box(ax, 10, 17.8, 40, 8.2,
        "Transformer encoder  x 6\n6 identical blocks (detail in B)\nshape never changes: (B, N, 256)", GREEN, fs=10)
    arrow(ax, 30, 28.4, 30, 26.0, "(B, N, 256)")

    box(ax, 10, 12.0, 40, 3.8, "LayerNorm", GREY, bold_first=False, fs=10.5)
    arrow(ax, 30, 17.8, 30, 15.8)

    box(ax, 2.5, 3.6, 26, 6.6, "Take token 0 = [CLS]\n(B, 65, 256) -> (B, 256)", BLUE, fs=9.5)
    box(ax, 31.5, 3.6, 26, 6.6, "SeqPool\nLinear 256 -> 1 score per token,\nsoftmax over 64 tokens,\nweighted average -> (B, 256)", ORANGE, fs=9)
    arrow(ax, 22, 12.0, 15.5, 10.2)
    arrow(ax, 38, 12.0, 44.5, 10.2)

    box(ax, 10, -3.2, 40, 4.4, "Classification head: Linear 256 -> 100\nlogits (B, 100)", PURPLE, fs=9.5)
    arrow(ax, 15.5, 3.6, 22, 1.2)
    arrow(ax, 44.5, 3.6, 38, 1.2)

    # ---------------------------------------------------------------- B: encoder block
    ax.text(63, 67.2, "B. One encoder block (x 6)", fontsize=15, fontweight="bold", color="#188038")
    bx = 66
    box(ax, bx, 61.5, 22, 4.0, "Input x\n(B, N, 256)", GREY)
    box(ax, bx, 53.6, 22, 3.6, "LayerNorm", GREY, bold_first=False)
    box(ax, bx - 2, 44.0, 26, 6.6, "Multi-head self-attention\n(detail in C)\nuse_lsa = True: Locality Self-Attention", GREEN, fs=9)
    box(ax, bx, 38.6, 22, 3.6, "DropPath (training only)", ORANGE, bold_first=False, fs=9)
    ax.add_patch(plt.Circle((bx + 11, 33.4), 1.5, fc="white", ec=EDGE, lw=1.4, zorder=2))
    ax.text(bx + 11, 33.4, "+", ha="center", va="center", fontsize=15, fontweight="bold", zorder=3)
    box(ax, bx, 26.0, 22, 3.6, "LayerNorm", GREY, bold_first=False)
    box(ax, bx - 2, 15.6, 26, 7.4, "MLP (each token alone)\nLinear 256 -> 768\nGELU\nLinear 768 -> 256", GREEN, fs=9)
    box(ax, bx, 10.0, 22, 3.6, "DropPath (training only)", ORANGE, bold_first=False, fs=9)
    ax.add_patch(plt.Circle((bx + 11, 5.2), 1.5, fc="white", ec=EDGE, lw=1.4, zorder=2))
    ax.text(bx + 11, 5.2, "+", ha="center", va="center", fontsize=15, fontweight="bold", zorder=3)
    box(ax, bx, -3.2, 22, 4.0, "Output\n(B, N, 256)", GREY)

    arrow(ax, bx + 11, 61.5, bx + 11, 57.2)
    arrow(ax, bx + 11, 53.6, bx + 11, 50.6)
    arrow(ax, bx + 11, 44.0, bx + 11, 42.2)
    arrow(ax, bx + 11, 38.6, bx + 11, 34.9)
    arrow(ax, bx + 11, 31.9, bx + 11, 29.6)
    arrow(ax, bx + 11, 26.0, bx + 11, 23.0)
    arrow(ax, bx + 11, 15.6, bx + 11, 13.6)
    arrow(ax, bx + 11, 10.0, bx + 11, 6.7)
    arrow(ax, bx + 11, 3.7, bx + 11, 0.8)
    # residual shortcuts (skip connections)
    arrow(ax, bx, 63.5, bx - 3.2, 63.5, style="-", rad=0)
    arrow(ax, bx - 3.2, 63.5, bx - 3.2, 33.4, style="-")
    arrow(ax, bx - 3.2, 33.4, bx + 9.5, 33.4)
    ax.text(bx - 3.6, 48, "residual\nshortcut", fontsize=8.5, color="#5F6368", ha="right", va="center", style="italic")
    arrow(ax, bx - 3.2, 33.4, bx - 3.2, 5.2, style="-")
    arrow(ax, bx - 3.2, 5.2, bx + 9.5, 5.2)
    ax.text(bx - 3.6, 19, "residual\nshortcut", fontsize=8.5, color="#5F6368", ha="right", va="center", style="italic")

    # ---------------------------------------------------------------- C: attention
    cx = 96
    ax.text(95, 67.2, "C. Multi-head self-attention", fontsize=15, fontweight="bold", color="#188038")
    box(ax, cx, 61.5, 22, 4.0, "Input (B, N, 256)", GREY)
    box(ax, cx - 1, 54.0, 24, 4.0, "3 x Linear 256 -> 256\nQuery, Key, Value", GREEN, fs=9)
    box(ax, cx - 1, 47.4, 24, 4.2, "Split into 8 heads\n(B, 8, N, 32) each", GREY, fs=9)
    box(ax, cx - 1, 39.0, 24, 6.2, "Scores = Q K^T x scale\n(B, 8, N, N)\nbasic: scale = 1/sqrt(32)", BLUE, fs=9)
    box(ax, cx - 1, 31.6, 24, 5.4, "LSA upgrade:\nlearnable scale and diagonal\nmasked (token never sees itself)", ORANGE, fs=8.5)
    box(ax, cx - 1, 25.8, 24, 3.8, "Softmax over last axis\nrows sum to 1", GREY, fs=9)
    box(ax, cx - 1, 19.4, 24, 4.2, "Attention x Value\n(B, 8, N, 32)", GREY, fs=9)
    box(ax, cx - 1, 12.8, 24, 4.2, "Merge heads\n(B, N, 256)", GREY, fs=9)
    box(ax, cx - 1, 6.6, 24, 4.0, "Linear 256 -> 256\noutput (B, N, 256)", GREEN, fs=9)
    ys = [(61.5, 58.0), (54.0, 51.6), (47.4, 45.2), (39.0, 37.0), (31.6, 29.6), (25.8, 23.6), (19.4, 17.0), (12.8, 10.6)]
    for a, b in ys:
        arrow(ax, cx + 11, a, cx + 11, b)
    ax.text(cx + 11, 3.3, "attention maps (B, 8, N, N) can be returned\nfor the heatmaps in Milestone 4", ha="center",
            fontsize=8.5, color="#5F6368", style="italic")

    # ---------------------------------------------------------------- legend + parameters
    ax.text(63, -1.6, "", fontsize=1)
    lx, ly = 93, -7.4
    for i, (c, t) in enumerate([(GREY, "shared by every model"), (BLUE, "basic ViT choice"),
                                (ORANGE, "small-data upgrade (switch)"), (GREEN, "attention / MLP layers")]):
        ax.add_patch(FancyBboxPatch((lx + (i % 2) * 17, ly - (i // 2) * 2.6), 2.2, 1.6, boxstyle="round,pad=0.1",
                                    fc=c, ec=EDGE, lw=1.0))
        ax.text(lx + (i % 2) * 17 + 3.0, ly - (i // 2) * 2.6 + 0.8, t, fontsize=8.5, va="center")

    ax.text(52, -7.4,
            "Parameters: basic ViT 4,006,244   |   all upgrades (conv stem + LSA + SeqPool + DropPath) 4,292,459",
            fontsize=10.5, ha="center", color="#3C4043", fontweight="bold")
    ax.text(52, -9.4, "Switches in code: VisionTransformer(stem_type, use_lsa, pool_type, drop_path_rate)   |   "
                      "source: src/vit/", fontsize=9.5, ha="center", color="#5F6368")

    ax.set_ylim(-12, 75)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"vit_architecture.{ext}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def cnn_figure() -> None:
    fig, ax = plt.subplots(figsize=(22, 6.2))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 30)
    ax.axis("off")
    ax.text(55, 28.2, "CNN baseline: CIFAR ResNet (built from scratch, no pretrained weights)",
            ha="center", fontsize=19, fontweight="bold")
    ax.text(55, 25.6, "3x3 first convolution and no max-pool, so the small 32x32 image is not shrunk too early.  "
                      "4,350,884 parameters.", ha="center", fontsize=11.5, color="#3C4043")

    blocks = [
        ("Input image", "(B, 3, 32, 32)", GREY),
        ("Stem", "Conv 3x3, 3 -> 64\nBatchNorm + ReLU\n(B, 64, 32, 32)", GREY),
        ("Stage 1", "3 residual blocks\n64 channels\n(B, 64, 32, 32)", BLUE),
        ("Stage 2", "3 residual blocks\n128 channels, stride 2\n(B, 128, 16, 16)", BLUE),
        ("Stage 3", "3 residual blocks\n256 channels, stride 2\n(B, 256, 8, 8)", BLUE),
        ("Global average pool", "mean over 8x8\n(B, 256)", GREY),
        ("Linear 256 -> 100", "logits (B, 100)", PURPLE),
    ]
    w, gap, x0, y0, h = 12.6, 2.6, 2, 7.5, 11.5
    for i, (title, body, col) in enumerate(blocks):
        x = x0 + i * (w + gap)
        box(ax, x, y0, w, h, f"{title}\n{body}", col, fs=9.5)
        if i:
            arrow(ax, x - gap + 0.3, y0 + h / 2, x - 0.3, y0 + h / 2)

    # zoom on one residual block
    ax.text(2, 4.6, "Residual block:", fontsize=11, fontweight="bold")
    ax.text(18.5, 4.6,
            "Conv 3x3 -> BatchNorm -> ReLU -> Conv 3x3 -> BatchNorm   ( + shortcut: identity, or 1x1 conv when the shape changes )   -> ReLU",
            fontsize=10.5, color="#3C4043")
    ax.text(2, 1.8, "Source: src/cnn_baseline.py (CIFARResNet, BasicBlock)", fontsize=9.5, color="#5F6368")
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"cnn_baseline_architecture.{ext}", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    vit_figure()
    cnn_figure()
    print("Saved diagrams to", OUT_DIR)
