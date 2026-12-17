"""Task 2.4 (part 2) + 2.5: the full VisionTransformer with the small-data switches."""

from __future__ import annotations

from typing import List, Tuple, Union

import torch
import torch.nn as nn

from .layers import SeqPool
from .patch_embedding import PatchEmbedding
from .transformer_block import TransformerBlock


class VisionTransformer(nn.Module):
    """The complete basic ViT: image -> patches -> encoder blocks -> class scores.

        (B, 3, 32, 32)
          -> PatchEmbedding        -> (B, 65, D)    64 patch tokens + [CLS], with position tags
          -> depth x TransformerBlock -> (B, 65, D)
          -> LayerNorm             -> (B, 65, D)
          -> take the [CLS] token  -> (B, D)
          -> Linear(D -> num_classes) -> (B, num_classes)   one score (logit) per class
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 100,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 3.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        stem_type: str = "linear",  # "linear" (basic) or "conv" (overlapping conv stem)
        use_lsa: bool = False,  # True = Locality Self-Attention
        pool_type: str = "cls",  # "cls" (basic) or "seqpool" (sequence pooling)
        drop_path_rate: float = 0.0,  # max stochastic-depth probability (grows with block index)
    ) -> None:
        super().__init__()
        if pool_type not in ("cls", "seqpool"):
            raise ValueError(f"pool_type must be 'cls' or 'seqpool', got {pool_type!r}")
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.pool_type = pool_type

        # Defaults (stem_type='linear', use_lsa=False, pool_type='cls', drop_path_rate=0) = the BASIC ViT.
        self.patch_embed = PatchEmbedding(
            img_size, patch_size, in_chans, embed_dim, use_cls_token=(pool_type == "cls"), stem_type=stem_type
        )
        # Stochastic depth rate grows linearly: first block ~0, last block = drop_path_rate
        dpr = [drop_path_rate * i / max(depth - 1, 1) for i in range(depth)]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio, drop, attn_drop, dpr[i], use_lsa)
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.pool = SeqPool(embed_dim) if pool_type == "seqpool" else None
        self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        """Small random start for Linear layers; LayerNorm starts as 'do nothing' (scale 1, shift 0)."""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        x = self.patch_embed(x)  # (B, 65, D)

        attn_maps: List[torch.Tensor] = []
        for block in self.blocks:
            if return_attn:
                x, attn = block(x, return_attn=True)  # attn: (B, H, 65, 65)
                attn_maps.append(attn)
            else:
                x = block(x)  # (B, 65, D)

        x = self.norm(x)  # (B, 65, D) with [CLS], or (B, 64, D) with seqpool
        if self.pool is None:
            summary = x[:, 0]  # (B, D): token 0 is [CLS], the summary of the whole image
        else:
            summary = self.pool(x)  # (B, D): learned weighted average over all 64 patch tokens
        logits = self.head(summary)  # (B, num_classes)

        if return_attn:
            return logits, attn_maps  # list of `depth` tensors, one per block
        return logits
