"""Task 2.4 (part 1): one Transformer encoder block."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn

from .attention import MultiHeadSelfAttention
from .layers import MLP, DropPath


class TransformerBlock(nn.Module):
    """One encoder block = 'tokens talk' then 'each token thinks', each wrapped in a residual shortcut.

        x = x + Attention(LayerNorm(x))     # communication between tokens
        x = x + MLP(LayerNorm(x))           # individual processing

    LayerNorm: rescales each token's D numbers to a steady range so training stays stable.
    Residual (the `x = x + ...`): the block only has to learn a small CORRECTION to x, and gradients
    can flow straight back through the `+`, which makes deep stacks trainable.
    Shape never changes: (B, N, D) -> (B, N, D).
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: float = 3.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        use_lsa: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_drop=attn_drop, proj_drop=drop, use_lsa=use_lsa)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, drop=drop)
        self.drop_path = DropPath(drop_path)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        attn_out = self.attn(self.norm1(x), return_attn=return_attn)
        if return_attn:
            attn_out, attn = attn_out  # attn: (B, H, N, N)
        x = x + self.drop_path(attn_out)  # (B, N, D) residual shortcut around attention
        x = x + self.drop_path(self.mlp(self.norm2(x)))  # (B, N, D) residual shortcut around MLP
        if return_attn:
            return x, attn
        return x
