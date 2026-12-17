"""Task 2.2: PatchEmbedding
    image -> cut into patches -> flatten -> linear projection -> add [CLS] token -> add position tags

Vocabulary:
    B = batch size (how many images the model sees at once)
    N = number of patches per image (64 for a 32x32 image with 4x4 patches)
    D = embed_dim (how many numbers describe each patch after embedding, default 256)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Turn a batch of images into a sequence of tokens the Transformer can read.

    Steps (shapes for a 32x32 image, patch_size=4, embed_dim=256):
        1. Cut      : (B, 3, 32, 32) -> (B, 64, 48)     64 patches, each with 4*4*3 = 48 pixel values
        2. Project  : (B, 64, 48)    -> (B, 64, 256)    one Linear layer describes each patch with 256 numbers
        3. [CLS]    : (B, 64, 256)   -> (B, 65, 256)    put one extra learnable "summary" token at the front
        4. Position : (B, 65, 256)   -> (B, 65, 256)    add a learnable position tag to every token
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 256,
        use_cls_token: bool = True,
        stem_type: str = "linear",
    ) -> None:
        super().__init__()
        if stem_type not in ("linear", "conv"):
            raise ValueError(f"stem_type must be 'linear' or 'conv', got {stem_type!r}")
        self.stem_type = stem_type
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")

        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token

        self.grid_size = img_size // patch_size  # 32 // 4 = 8 patches per row/column
        self.num_patches = self.grid_size**2  # 8 * 8 = 64 patches
        self.patch_dim = in_chans * patch_size * patch_size  # 3 * 4 * 4 = 48 numbers per patch

        if stem_type == "linear":
            # Step 2 (basic): one Linear layer that turns 48 raw numbers into D=256 learned features.
            # The SAME layer is used for every patch (weights are shared across all 64 patches).
            self.proj = nn.Linear(self.patch_dim, embed_dim)
        else:
            # Step 2 (upgrade): a small convolutional stem instead of hard scissor cuts.
            # Each 3x3 convolution with stride 2 looks at a window that OVERLAPS its neighbours' windows
            # and halves the image size. Two of them: 32 -> 16 -> 8, so we still get an 8x8 = 64 token grid.
            # patch_size 2 / 4 / 8 -> 1 / 2 / 3 stride-2 convolutions.
            n_down = {2: 1, 4: 2, 8: 3}.get(patch_size)
            if n_down is None:
                raise ValueError("conv stem supports patch_size 2, 4 or 8")
            chans = [in_chans] + [embed_dim // 2] * (n_down - 1) + [embed_dim]  # e.g. [3, 128, 256]
            layers: list = []
            for i in range(n_down):
                layers.append(nn.Conv2d(chans[i], chans[i + 1], kernel_size=3, stride=2, padding=1))
                if i < n_down - 1:
                    layers += [nn.BatchNorm2d(chans[i + 1]), nn.GELU()]
            self.stem = nn.Sequential(*layers)

        # Step 3: the [CLS] token is a learnable vector of D numbers (starts random, training improves it).
        # Shape (1, 1, D): "1 token" that we will copy for every image in the batch.
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Step 4: one learnable position tag per token. Shape (1, N(+1), D), shared by all images.
        num_tokens = self.num_patches + (1 if use_cls_token else 0)  # 65 with [CLS], else 64
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))

        # Start with small random numbers so training begins stably.
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if use_cls_token:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Cut images into flat patches. (B, 3, 32, 32) -> (B, 64, 48)."""
        B, C, H, W = x.shape
        if H != self.img_size or W != self.img_size or C != self.in_chans:
            raise ValueError(
                f"Expected input (B, {self.in_chans}, {self.img_size}, {self.img_size}), got {tuple(x.shape)}"
            )
        p, g = self.patch_size, self.grid_size

        # Split height 32 into (8 rows of patches, 4 pixels each) and width 32 into (8 columns, 4 pixels each)
        x = x.reshape(B, C, g, p, g, p)  # (B, 3, 8, 4, 8, 4)
        # Reorder axes so each patch's pixels sit together: (B, patch_row, patch_col, C, pixel_row, pixel_col)
        x = x.permute(0, 2, 4, 1, 3, 5)  # (B, 8, 8, 3, 4, 4)
        # Merge the 8x8 patch grid into one list of 64 patches, and flatten each patch to 3*4*4 = 48 numbers
        x = x.reshape(B, g * g, C * p * p)  # (B, 64, 48)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, 32, 32) -> (B, 65, D) with [CLS], or (B, 64, D) without."""
        if self.stem_type == "linear":
            x = self.patchify(x)  # (B, 64, 48)
            x = self.proj(x)  # (B, 64, D)
        else:
            if tuple(x.shape[1:]) != (self.in_chans, self.img_size, self.img_size):
                raise ValueError(f"Expected (B, {self.in_chans}, {self.img_size}, {self.img_size}), got {tuple(x.shape)}")
            x = self.stem(x)  # (B, 3, 32, 32) -> (B, D, 8, 8)
            x = x.flatten(2).transpose(1, 2)  # (B, D, 8, 8) -> (B, D, 64) -> (B, 64, D)

        if self.use_cls_token:
            cls = self.cls_token.expand(x.shape[0], -1, -1)  # (1, 1, D) -> (B, 1, D), one copy per image
            x = torch.cat([cls, x], dim=1)  # (B, 65, D), [CLS] goes in front

        x = x + self.pos_embed  # (B, 65, D) + (1, 65, D): same position tags added to every image
        return x
