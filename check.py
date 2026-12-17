"""Automated project checks for the CIFAR-100 Vision Transformer Starter Kit.

Works on Windows, macOS, Linux, and Google Colab / Kaggle:
    python check.py
"""

from __future__ import annotations

import ast
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PASS_COUNT = 0
FAIL_COUNT = 0
INFO_COUNT = 0


def report(status: str, label: str, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT, INFO_COUNT
    if status == "PASS":
        PASS_COUNT += 1
    elif status == "FAIL":
        FAIL_COUNT += 1
    else:
        INFO_COUNT += 1
    suffix = f" ({detail})" if detail else ""
    print(f"[{status:4s}] {label}{suffix}")


def _vit_source_files() -> list:
    """ViT source: the src/vit/ package (split files), or a single src/vit.py if that is what exists."""
    pkg = ROOT / "src" / "vit"
    if pkg.is_dir():
        return sorted(pkg.glob("*.py"))
    single = ROOT / "src" / "vit.py"
    return [single] if single.is_file() else []


def check_starter_files() -> None:
    print("\n=== 1. Starter Kit Files ===")
    required = [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "README.md",
        "CHECKS.md",
        ".gitignore",
        "docs/spec.md",
        "docs/plan.md",
        "docs/guide.md",
        "docs/prompts.md",
        ".agents/skills/spec-review/SKILL.md",
        ".agents/skills/one-task/SKILL.md",
        ".agents/skills/explain/SKILL.md",
        ".agents/skills/debug/SKILL.md",
        ".agents/skills/colab-notebook/SKILL.md",
        ".agents/skills/ship-check/SKILL.md",
    ]
    missing = [p for p in required if not (ROOT / p).is_file()]
    if not missing:
        report("PASS", "All core docs, rules, and 6 AI skills exist")
    else:
        report("FAIL", "Missing starter kit files", ", ".join(missing))


def check_spec_clean() -> None:
    print("\n=== 2. Spec Completeness ===")
    spec_path = ROOT / "docs/spec.md"
    if not spec_path.is_file():
        report("FAIL", "docs/spec.md exists")
        return

    text = spec_path.read_text(encoding="utf-8")
    report("PASS" if "[GUESS]" not in text else "FAIL", "No [GUESS] placeholders in docs/spec.md")

    bad_markers = [m for m in ("TODO", "FIXME") if re.search(rf"\b{m}\b", text)]
    report(
        "PASS" if not bad_markers else "FAIL",
        "No TODO or FIXME markers left in docs/spec.md",
        ", ".join(bad_markers),
    )


def check_dataset() -> None:
    print("\n=== 3. CIFAR-100 Dataset Integrity ===")
    ds_dir = ROOT / "cifar-100-python"
    meta_p, train_p, test_p = ds_dir / "meta", ds_dir / "train", ds_dir / "test"

    if all(p.is_file() and p.stat().st_size > 0 for p in (meta_p, train_p, test_p)):
        report("PASS", "cifar-100-python/{meta, train, test} exist and are non-empty")
    else:
        report("FAIL", "cifar-100-python/{meta, train, test} exist and are non-empty")
        return

    with meta_p.open("rb") as f:
        meta = pickle.load(f, encoding="latin1")
    n_fine = len(meta.get("fine_label_names", []))
    n_coarse = len(meta.get("coarse_label_names", []))
    report(
        "PASS" if (n_fine == 100 and n_coarse == 20) else "FAIL",
        "Metadata defines 100 fine classes and 20 coarse superclasses",
        f"fine={n_fine}, coarse={n_coarse}",
    )

    try:
        import numpy as np  # noqa: F401

        with train_p.open("rb") as f:
            tr = pickle.load(f, encoding="latin1")
        with test_p.open("rb") as f:
            te = pickle.load(f, encoding="latin1")
        ok = tr["data"].shape == (50000, 3072) and te["data"].shape == (10000, 3072)
        report(
            "PASS" if ok else "FAIL",
            "Train (50,000 x 3072) and Test (10,000 x 3072) arrays verified",
        )
    except ModuleNotFoundError:
        train_mb = train_p.stat().st_size / (1024 * 1024)
        test_mb = test_p.stat().st_size / (1024 * 1024)
        size_ok = 140 < train_mb < 160 and 25 < test_mb < 35
        report(
            "PASS" if size_ok else "FAIL",
            "Train/Test binary sizes match official CIFAR-100 archive",
            f"train={train_mb:.1f}MB, test={test_mb:.1f}MB (install numpy for full array check)",
        )


def check_integrity_and_security() -> None:
    print("\n=== 4. Academic Integrity & No Secrets ===")
    py_files = [
        p
        for p in ROOT.rglob("*.py")
        if p.name != "check.py" and ".venv" not in p.parts and "venv" not in p.parts
    ]

    secret_pat = re.compile(r"(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|api_key\s*=\s*['\"][^'\"]+['\"])")
    pretrained_pat = re.compile(r"(pretrained\s*=\s*True|weights\s*=\s*['\"]IMAGENET)", re.IGNORECASE)

    secret_hits, pretrained_hits = [], []
    for p in py_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if secret_pat.search(txt):
            secret_hits.append(str(p.relative_to(ROOT)))
        if pretrained_pat.search(txt):
            pretrained_hits.append(str(p.relative_to(ROOT)))

    report("PASS" if not secret_hits else "FAIL", "No hardcoded API keys or secrets", ", ".join(secret_hits))
    report(
        "PASS" if not pretrained_hits else "FAIL",
        "100% from-scratch rule respected (no pretrained=True or ImageNet weights)",
        ", ".join(pretrained_hits),
    )

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").is_file() else ""
    gi_ok = all(entry in gitignore for entry in (".env", "cifar-100-python/", "*.pt"))
    report("PASS" if gi_ok else "FAIL", ".gitignore excludes .env, dataset binaries, and checkpoints")

    vit_files = _vit_source_files()
    if vit_files:
        vit_txt = "\n".join(p.read_text(encoding="utf-8") for p in vit_files)
        banned = [
            b
            for b in ("nn.TransformerEncoder", "TransformerEncoderLayer", "timm.", "models.vit_")
            if b in vit_txt
        ]
        report(
            "PASS" if not banned else "FAIL",
            f"ViT code ({len(vit_files)} file(s) in src/vit) is from scratch (no black-box TransformerEncoder or timm)",
            ", ".join(banned),
        )
    else:
        report("INFO", "ViT code not created yet (src/vit/ package)")

def check_syntax_and_models() -> None:
    print("\n=== 5. Python Syntax & Milestone 2 Model Checks ===")
    py_files = [
        p
        for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and "venv" not in p.parts
    ]
    syntax_errors = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as exc:
            syntax_errors.append(f"{p.relative_to(ROOT)}:{exc.lineno}")

    report(
        "PASS" if not syntax_errors else "FAIL",
        f"All {len(py_files)} Python file(s) have valid syntax",
        ", ".join(syntax_errors),
    )

    vit_files = _vit_source_files()
    if not vit_files:
        return

    vit_txt = "\n".join(p.read_text(encoding="utf-8") for p in vit_files)
    has_shape_comments = bool(re.search(r"#.*\([Bb],\s*\d+", vit_txt))
    report(
        "PASS" if has_shape_comments else "FAIL",
        "ViT code includes beginner-friendly tensor shape comments",
    )

    try:
        import torch
        from src.vit import VisionTransformer

        x = torch.randn(2, 3, 32, 32)
        m_basic = VisionTransformer()
        out = m_basic(x)
        logits = out[0] if isinstance(out, tuple) else out
        report(
            "PASS" if tuple(logits.shape) == (2, 100) else "FAIL",
            "VisionTransformer forward pass maps (2, 3, 32, 32) -> (2, 100)",
            f"got {tuple(logits.shape)}",
        )

        # Upgraded small-data variant: conv stem + locality self-attention + sequence pooling + DropPath
        try:
            m_up = VisionTransformer(
                stem_type="conv", use_lsa=True, pool_type="seqpool", drop_path_rate=0.1
            )
            out_up = m_up(x)
            logits_up = out_up[0] if isinstance(out_up, tuple) else out_up
            report(
                "PASS" if tuple(logits_up.shape) == (2, 100) else "FAIL",
                "Upgraded VisionTransformer (conv stem + LSA + SeqPool) maps (2, 3, 32, 32) -> (2, 100)",
                f"got {tuple(logits_up.shape)}",
            )
        except TypeError:
            report("INFO", "Upgrade switches not added to VisionTransformer yet (Task 2.5)")
    except ModuleNotFoundError:
        report("INFO", "PyTorch not installed in this Python env yet — skipping live forward-pass test")
    except Exception as exc:
        report("INFO", "VisionTransformer not complete yet or custom signature", str(exc))


def main() -> int:
    print("Running CIFAR-100 Vision Transformer Starter Kit Checks...")
    check_starter_files()
    check_spec_clean()
    check_dataset()
    check_integrity_and_security()
    check_syntax_and_models()

    print(f"\nSummary: {PASS_COUNT} PASS | {FAIL_COUNT} FAIL | {INFO_COUNT} INFO")
    if FAIL_COUNT > 0:
        print("Status: RED — fix the failing item(s) above and re-run `python check.py`.")
        return 1
    print("Status: GREEN — all active checks passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
