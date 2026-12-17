"""Task 2.3: MultiHeadSelfAttention."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn


class MultiHeadSelfAttention(nn.Module):
    """Let every token look at every other token and mix in the useful information.

    Idea in plain words (for one head):
        Each token makes three vectors with three Linear layers:
            Query (Q): "what am I looking for?"
            Key   (K): "what do I contain?"
            Value (V): "what will I hand over if someone picks me?"
        score(i, j) = how well token i's Query matches token j's Key   (a dot product)
        softmax turns each token's scores into weights that add up to 1
        new token i = weighted sum of all Values, using those weights

    "Multi-head": the D numbers are split into `num_heads` smaller groups (head_dim each),
    and each group does its own attention in parallel, so different heads can look for different things.

    Shapes (B=batch, N=tokens, D=embed_dim, H=heads, hd=head_dim=D/H):
        input  x : (B, N, D)
        output   : (B, N, D)   (same shape, so blocks can be stacked)
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_lsa: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 256 // 8 = 32 numbers per head
        # Divide scores by sqrt(head_dim) so they do not grow too large (large scores make softmax too "spiky").
        self.scale = self.head_dim**-0.5

        # Locality Self-Attention (LSA), two small changes for small datasets:
        #   (1) the scale becomes LEARNABLE (the model can make attention sharper or softer), and
        #   (2) a token may not attend to ITSELF (diagonal is masked), so it must look at other tokens.
        #       (Its own information is still kept by the residual shortcut `x + ...` in the block.)
        self.use_lsa = use_lsa
        if use_lsa:
            # stored as a log so the scale always stays positive: scale = exp(log_scale)
            self.log_scale = nn.Parameter(torch.log(torch.tensor(self.head_dim**-0.5)))

        # Three separate Linear layers, written explicitly so each role is easy to see.
        self.q_proj = nn.Linear(dim, dim)  # makes Queries
        self.k_proj = nn.Linear(dim, dim)  # makes Keys
        self.v_proj = nn.Linear(dim, dim)  # makes Values
        self.out_proj = nn.Linear(dim, dim)  # mixes the heads' results back together

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(B, N, D) -> (B, H, N, hd): cut the D numbers into H groups, one group per head."""
        B, N, _ = t.shape
        t = t.reshape(B, N, self.num_heads, self.head_dim)  # (B, N, H, hd)
        return t.transpose(1, 2)  # (B, H, N, hd)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, N, D = x.shape  # e.g. (B, 65, 256)

        q = self._split_heads(self.q_proj(x))  # (B, H, N, hd)
        k = self._split_heads(self.k_proj(x))  # (B, H, N, hd)
        v = self._split_heads(self.v_proj(x))  # (B, H, N, hd)

        # Scores between every pair of tokens, for every head:
        # (B, H, N, hd) @ (B, H, hd, N) -> (B, H, N, N).   scores[b, h, i, j] = how much token i wants token j
        scale = self.log_scale.exp() if self.use_lsa else self.scale
        scores = (q @ k.transpose(-2, -1)) * scale  # (B, H, N, N)

        if self.use_lsa:
            # Forbid token i -> token i: put a hugely negative score on the diagonal, so softmax gives it weight 0
            diag = torch.eye(N, dtype=torch.bool, device=x.device)  # (N, N), True on the diagonal
            scores = scores.masked_fill(diag, -torch.finfo(scores.dtype).max)  # (B, H, N, N)

        # softmax over the LAST axis (j): each token's weights over all tokens add up to 1
        attn = scores.softmax(dim=-1)  # (B, H, N, N)
        attn = self.attn_drop(attn)

        # Weighted sum of Values: (B, H, N, N) @ (B, H, N, hd) -> (B, H, N, hd)
        out = attn @ v  # (B, H, N, hd)

        # Put the heads back side by side: (B, H, N, hd) -> (B, N, H, hd) -> (B, N, D)
        out = out.transpose(1, 2).reshape(B, N, D)  # (B, N, D)
        out = self.proj_drop(self.out_proj(out))  # (B, N, D)

        if return_attn:
            return out, attn  # attn: (B, H, N, N), used later to draw attention heatmaps
        return out
