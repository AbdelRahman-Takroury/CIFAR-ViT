"""Vision Transformer (ViT) built from scratch in PyTorch.

Task 2.2 (this step): PatchEmbedding
    image -> cut into patches -> flatten -> linear projection -> add [CLS] token -> add position tags

Later tasks will add (in this same file):
    2.3 MultiHeadSelfAttention, 2.4 TransformerBlock + VisionTransformer, 2.5 small-data switches.

Vocabulary used below:
    B = batch size (how many images the model sees at once)
    N = number of patches per image (64 for a 32x32 image with 4x4 patches)
    D = embed_dim (how many numbers describe each patch after embedding, default 256)
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def _smoke_test_vit() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)  # (B=2, 3, 32, 32)

    model = VisionTransformer(num_classes=100)  # defaults: D=256, depth=6, heads=8, mlp_ratio=3
    logits = model(x)
    assert logits.shape == (2, 100), logits.shape

    logits, maps = model(x, return_attn=True)
    assert len(maps) == 6 and maps[0].shape == (2, 8, 65, 65)

    # The same class must also work for CIFAR-10 (only the last layer changes)
    assert VisionTransformer(num_classes=10)(x).shape == (2, 10)

    # Training sanity: one backward pass must give every parameter a finite gradient
    model.train()
    loss = F.cross_entropy(model(x), torch.tensor([3, 42]))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"bad gradient in {name}"
    # Untrained 100-class model should score about -ln(1/100) = 4.605
    print(f"initial loss {loss.item():.3f} (random guessing over 100 classes = {torch.log(torch.tensor(100.)).item():.3f})")

    # Parameter count per part
    n_total = sum(p.numel() for p in model.parameters())
    n_embed = sum(p.numel() for p in model.patch_embed.parameters())
    n_block = sum(p.numel() for p in model.blocks[0].parameters())
    n_head = sum(p.numel() for p in model.head.parameters()) + sum(p.numel() for p in model.norm.parameters())
    print(f"VisionTransformer: logits {tuple(logits.shape)}, {len(maps)} attention maps of {tuple(maps[0].shape)}")
    print(f"  parameters: total {n_total:,} = patch_embed {n_embed:,} + 6 blocks x {n_block:,} + norm/head {n_head:,}")
    print("OK: all VisionTransformer checks passed")


def _smoke_test_upgrades() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)

    # conv stem: same token grid as the linear patches, for every patch size
    for p in (2, 4, 8):
        e = PatchEmbedding(patch_size=p, stem_type="conv", use_cls_token=False)
        assert e(x).shape == (2, (32 // p) ** 2, 256), (p, e(x).shape)

    # LSA: the diagonal (token looking at itself) must be exactly 0, rows still sum to 1, scale is learnable
    lsa = MultiHeadSelfAttention(dim=256, num_heads=8, use_lsa=True)
    out, a = lsa(torch.randn(2, 10, 256), return_attn=True)
    assert torch.all(a.diagonal(dim1=-2, dim2=-1) == 0), "self-attention diagonal should be 0"
    assert torch.allclose(a.sum(-1), torch.ones(2, 8, 10), atol=1e-5)
    out.sum().backward()
    assert lsa.log_scale.grad is not None and torch.isfinite(lsa.log_scale.grad)

    # DropPath: identity in eval; in training some images are zeroed and the rest scaled by 1/(1-p)
    dp = DropPath(0.5)
    ones = torch.ones(10000, 1, 1)
    dp.eval()
    assert torch.equal(dp(ones), ones)
    dp.train()
    d = dp(ones)
    assert set(d.unique().tolist()) <= {0.0, 2.0}, d.unique()
    assert abs(d.mean().item() - 1.0) < 0.05, "average should be preserved"

    # SeqPool: (B, N, D) -> (B, D)
    assert SeqPool(256)(torch.randn(2, 64, 256)).shape == (2, 256)

    # Full upgraded model (all three switches + DropPath), and every switch alone
    configs = {
        "basic": {},
        "conv stem": dict(stem_type="conv"),
        "LSA": dict(use_lsa=True),
        "seqpool": dict(pool_type="seqpool"),
        "ALL upgrades": dict(stem_type="conv", use_lsa=True, pool_type="seqpool", drop_path_rate=0.1),
    }
    for name, kw in configs.items():
        m = VisionTransformer(num_classes=100, **kw)
        m.train()
        logits, maps = m(x, return_attn=True)
        n_tok = 64 if kw.get("pool_type") == "seqpool" else 65
        assert logits.shape == (2, 100), (name, logits.shape)
        assert maps[0].shape == (2, 8, n_tok, n_tok), (name, maps[0].shape)
        F.cross_entropy(logits, torch.tensor([3, 42])).backward()
        for pn, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (name, pn)
        n = sum(p.numel() for p in m.parameters())
        print(f"  {name:13s}: logits {tuple(logits.shape)}, tokens {n_tok}, parameters {n:,}")
    print("OK: all upgrade checks passed (conv stem, LSA, DropPath, SeqPool)")


def _smoke_test_attention() -> None:
    torch.manual_seed(0)
    B, N, D, H = 2, 65, 256, 8
    x = torch.randn(B, N, D)  # (2, 65, 256) fake tokens
    mhsa = MultiHeadSelfAttention(dim=D, num_heads=H).eval()

    out, attn = mhsa(x, return_attn=True)
    assert out.shape == (B, N, D), out.shape
    assert attn.shape == (B, H, N, N), attn.shape

    # 1) every token's attention weights must add up to 1
    assert torch.allclose(attn.sum(dim=-1), torch.ones(B, H, N), atol=1e-5), "attention rows must sum to 1"

    # 2) our hand-written math must match PyTorch's reference implementation (used ONLY here, as a test)
    q = mhsa._split_heads(mhsa.q_proj(x))
    k = mhsa._split_heads(mhsa.k_proj(x))
    v = mhsa._split_heads(mhsa.v_proj(x))
    ref = F.scaled_dot_product_attention(q, k, v)  # (B, H, N, hd)
    ref = mhsa.out_proj(ref.transpose(1, 2).reshape(B, N, D))
    assert torch.allclose(out, ref, atol=1e-5), "our attention differs from the reference"

    # 3) why position tags are needed: shuffling the tokens just shuffles the outputs the same way,
    #    so attention alone cannot tell where a patch was.
    perm = torch.randperm(N)
    out_perm = mhsa(x[:, perm, :])
    assert torch.allclose(out[:, perm, :], out_perm, atol=1e-5), "expected permutation equivariance"

    # 4) bad head count must fail loudly
    try:
        MultiHeadSelfAttention(dim=256, num_heads=7)
        raise AssertionError("dim=256 with 7 heads should have raised an error")
    except ValueError:
        pass

    n_params = sum(p.numel() for p in mhsa.parameters())
    assert n_params == 4 * (D * D + D)
    print(f"MultiHeadSelfAttention: out {tuple(out.shape)}, attention map {tuple(attn.shape)}, "
          f"parameters {n_params:,} (4 Linear layers of 256*256+256)")
    print(f"  attention of token 0 (the [CLS]) in head 0, first 5 weights: {attn[0, 0, 0, :5].detach().numpy().round(4)}")
    print("OK: all MultiHeadSelfAttention checks passed")


def _smoke_test() -> None:
    """Run with: python -m src.vit"""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 32, 32)  # (B=2, 3, 32, 32) fake images
    emb = PatchEmbedding(img_size=32, patch_size=4, embed_dim=256, use_cls_token=True)

    patches = emb.patchify(x)  # (2, 64, 48)
    out = emb(x)  # (2, 65, 256)
    assert patches.shape == (2, 64, 48), patches.shape
    assert out.shape == (2, 65, 256), out.shape

    # Proof the cutting is correct: patch #0 must equal the top-left 4x4 corner of the image,
    # and patch #1 must be the next 4x4 block to the right (columns 4..7).
    top_left = x[0, :, 0:4, 0:4].reshape(-1)  # (3, 4, 4) -> 48 numbers
    next_right = x[0, :, 0:4, 4:8].reshape(-1)
    assert torch.equal(patches[0, 0], top_left), "patch 0 is not the top-left corner"
    assert torch.equal(patches[0, 1], next_right), "patch 1 is not the block to the right"

    # Other patch sizes used in Milestone 3 experiments
    for p in (2, 4, 8):
        e = PatchEmbedding(patch_size=p, embed_dim=256)
        o = e(x)
        print(f"patch_size={p}: {e.num_patches:3d} patches x {e.patch_dim:3d} values -> output {tuple(o.shape)}")

    # Without [CLS] (used later by the sequence-pooling option)
    o2 = PatchEmbedding(use_cls_token=False)(x)
    assert o2.shape == (2, 64, 256), o2.shape

    n_params = sum(p.numel() for p in emb.parameters())
    print(f"PatchEmbedding parameters: {n_params:,} "
          f"(Linear 48*256+256 = {48*256+256:,}, CLS 256, positions 65*256 = {65*256:,})")
    print("OK: all PatchEmbedding checks passed")
    _smoke_test_attention()
    _smoke_test_vit()
    _smoke_test_upgrades()


if __name__ == "__main__":
    _smoke_test()
