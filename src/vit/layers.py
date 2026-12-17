"""Small building blocks: MLP, DropPath (stochastic depth) and SeqPool."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """The 'individual thinking' step: each token is processed on its own (no mixing between tokens).

    (B, N, D) -> Linear(D -> hidden) -> GELU -> Linear(hidden -> D) -> (B, N, D)
    hidden = D * mlp_ratio (e.g. 256 * 3 = 768): first widen, then squeeze back.
    GELU is a smooth activation: it lets the network learn curved (non-linear) rules, not just straight-line ones.
    """

    def __init__(self, dim: int, mlp_ratio: float = 3.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)  # 768
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))  # (B, N, D) -> (B, N, hidden)
        x = self.drop(self.fc2(x))  # (B, N, hidden) -> (B, N, D)
        return x


class DropPath(nn.Module):
    """Stochastic depth: during training, randomly SKIP a whole block's contribution for some images.

    For each image in the batch we flip a coin: with probability `drop_prob` the block's output is replaced by 0
    (so only the residual shortcut `x` passes through); otherwise it is kept and scaled by 1/(1-drop_prob) so the
    average stays the same. This acts like training many shallower networks at once and reduces overfitting.
    At test time (eval mode) it does nothing.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        # one coin per image: shape (B, 1, 1) so it broadcasts over all tokens and features
        mask = (torch.rand(x.shape[0], 1, 1, device=x.device, dtype=x.dtype) < keep).to(x.dtype)
        return x * mask / keep


class SeqPool(nn.Module):
    """Sequence pooling: summarize ALL tokens with learned importance weights (instead of using only [CLS]).

        (B, N, D) -> Linear(D -> 1) gives one score per token -> softmax over tokens -> weighted average -> (B, D)
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.score(x).softmax(dim=1)  # (B, N, 1), weights over the N tokens add up to 1
        return (w.transpose(1, 2) @ x).squeeze(1)  # (B, 1, N) @ (B, N, D) -> (B, 1, D) -> (B, D)
