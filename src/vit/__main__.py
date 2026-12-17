"""Smoke tests. Run from the project folder with: python -m src.vit"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import DropPath, MultiHeadSelfAttention, PatchEmbedding, SeqPool, VisionTransformer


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
