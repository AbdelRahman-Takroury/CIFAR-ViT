"""Automated project checks for the CIFAR-100 Vision Transformer Starter Kit.

Works on Windows, macOS, Linux, and Google Colab / Kaggle:
    python check.py
"""

from __future__ import annotations

import ast
import inspect
import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".ipynb_checkpoints", "site-packages"}

SECRET_PAT = re.compile(
    r"(\bsk-[A-Za-z0-9_-]{20,}|\bAKIA[0-9A-Z]{16}|(?i:api_key)\s*=\s*['\"][^'\"]+['\"])"
)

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


def project_files(*suffixes: str) -> list[Path]:
    return [
        p
        for p in ROOT.rglob("*")
        if p.suffix in suffixes
        and p.is_file()
        and not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)
    ]


def code_blocks(path: Path) -> list[str]:
    """Return the source of a .py file, or each code cell of a notebook."""
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    if path.suffix != ".ipynb":
        return [text]
    try:
        cells = json.loads(text)["cells"]
        blocks = []
        for cell in cells:
            if cell.get("cell_type") != "code":
                continue
            lines = "".join(cell.get("source", [])).splitlines()
            # Neutralize IPython magics / shell commands so the cell can be parsed
            blocks.append(
                "\n".join(
                    re.sub(r"^(\s*)[%!].*", r"\1pass", line) for line in lines
                )
            )
        return blocks
    except (ValueError, KeyError, TypeError, AttributeError):
        return [text]


def dotted_name(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def uses_pretrained(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.keyword):
            continue
        value = node.value
        if node.arg == "pretrained" and isinstance(value, ast.Constant) and value.value is True:
            return True
        if node.arg == "weights":
            if isinstance(value, ast.Constant):
                name = str(value.value)
            else:
                name = dotted_name(value)
            if "IMAGENET" in name.upper() or name.split(".")[-1] == "DEFAULT":
                return True
    return False


def banned_model_usage(tree: ast.AST) -> set[str]:
    hits = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Attribute):
            names = [dotted_name(node)]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if (
                parts[0] == "timm"
                or parts[-1] in ("TransformerEncoder", "TransformerEncoderLayer")
                or ("models" in parts and parts[-1].startswith("vit_"))
            ):
                hits.add(name)
    return hits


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

    try:
        with meta_p.open("rb") as f:
            meta = pickle.load(f, encoding="latin1")
        n_fine = len(meta.get("fine_label_names", []))
        n_coarse = len(meta.get("coarse_label_names", []))
        report(
            "PASS" if (n_fine == 100 and n_coarse == 20) else "FAIL",
            "Metadata defines 100 fine classes and 20 coarse superclasses",
            f"fine={n_fine}, coarse={n_coarse}",
        )
    except Exception as exc:
        report("FAIL", "Could not read dataset metadata", repr(exc))

    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        train_mb = train_p.stat().st_size / (1024 * 1024)
        test_mb = test_p.stat().st_size / (1024 * 1024)
        size_ok = 140 < train_mb < 160 and 25 < test_mb < 35
        report(
            "PASS" if size_ok else "FAIL",
            "Train/Test binary sizes match official CIFAR-100 archive",
            f"train={train_mb:.1f}MB, test={test_mb:.1f}MB (install numpy for full array check)",
        )
        return

    # Only the array shapes are checked here; test data is never used for training
    try:
        with train_p.open("rb") as f:
            tr = pickle.load(f, encoding="latin1")
        with test_p.open("rb") as f:
            te = pickle.load(f, encoding="latin1")
        ok = tr["data"].shape == (50000, 3072) and te["data"].shape == (10000, 3072)
        report(
            "PASS" if ok else "FAIL",
            "Train (50,000 x 3072) and Test (10,000 x 3072) arrays verified",
        )
    except Exception as exc:
        report("FAIL", "Could not read train/test arrays", repr(exc))


def check_integrity_and_security() -> None:
    print("\n=== 4. Academic Integrity & No Secrets ===")
    secret_hits, pretrained_hits, unparsed = [], [], []

    for p in project_files(".py", ".ipynb"):
        if p == Path(__file__).resolve():
            continue
        rel = str(p.relative_to(ROOT))
        # Secrets are searched in the raw file (includes comments and notebook outputs)
        if SECRET_PAT.search(p.read_text(encoding="utf-8", errors="ignore")):
            secret_hits.append(rel)
        for block in code_blocks(p):
            try:
                tree = ast.parse(block)
            except SyntaxError:
                unparsed.append(rel)
                continue
            if uses_pretrained(tree):
                pretrained_hits.append(rel)

    report("PASS" if not secret_hits else "FAIL", "No hardcoded API keys or secrets", ", ".join(secret_hits))
    report(
        "PASS" if not pretrained_hits else "FAIL",
        "100% from-scratch rule respected (no pretrained=True or ImageNet weights)",
        ", ".join(sorted(set(pretrained_hits))),
    )
    if unparsed:
        report("FAIL", "Some code could not be parsed for pretrained checks", ", ".join(sorted(set(unparsed))))

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").is_file() else ""
    gi_ok = all(entry in gitignore for entry in (".env", "cifar-100-python/", "*.pt"))
    report("PASS" if gi_ok else "FAIL", ".gitignore excludes .env, dataset binaries, and checkpoints")

    vit_path = ROOT / "src/vit.py"
    if not vit_path.is_file():
        report("INFO", "src/vit.py not created yet (scheduled in Milestone 2 Tasks 2.2-2.5)")
        return
    try:
        banned = banned_model_usage(ast.parse(vit_path.read_text(encoding="utf-8-sig")))
    except SyntaxError as exc:
        report("FAIL", "src/vit.py cannot be parsed", f"line {exc.lineno}")
        return
    report(
        "PASS" if not banned else "FAIL",
        "src/vit.py builds ViT from scratch (no black-box TransformerEncoder or timm)",
        ", ".join(sorted(banned)),
    )


def check_forward(model, x, label: str) -> None:
    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    report(
        "PASS" if tuple(logits.shape) == (2, 100) else "FAIL",
        label,
        f"got {tuple(logits.shape)}",
    )


def check_syntax_and_models() -> None:
    print("\n=== 5. Python Syntax & Milestone 2 Model Checks ===")
    py_files = project_files(".py")
    syntax_errors = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
        except (SyntaxError, UnicodeDecodeError) as exc:
            syntax_errors.append(f"{p.relative_to(ROOT)}:{getattr(exc, 'lineno', '?')}")

    report(
        "PASS" if not syntax_errors else "FAIL",
        f"All {len(py_files)} Python file(s) have valid syntax",
        ", ".join(syntax_errors),
    )

    vit_path = ROOT / "src/vit.py"
    if not vit_path.is_file():
        return

    vit_txt = vit_path.read_text(encoding="utf-8", errors="ignore")
    has_shape_comments = bool(re.search(r"#.*\([Bb],\s*\w+", vit_txt))
    report(
        "PASS" if has_shape_comments else "FAIL",
        "src/vit.py includes beginner-friendly tensor shape comments",
    )

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    try:
        import torch
        from src.vit import VisionTransformer

        x = torch.randn(2, 3, 32, 32)
        check_forward(
            VisionTransformer(), x,
            "VisionTransformer forward pass maps (2, 3, 32, 32) -> (2, 100)",
        )

        # Look at the signature, so a TypeError inside the model is not mistaken for "not added"
        params = inspect.signature(VisionTransformer).parameters
        upgrades = {"stem_type": "conv", "use_lsa": True, "pool_type": "seqpool", "drop_path_rate": 0.1}
        has_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        if has_kwargs or all(name in params for name in upgrades):
            check_forward(
                VisionTransformer(**upgrades), x,
                "Upgraded VisionTransformer (conv stem + LSA + SeqPool) maps (2, 3, 32, 32) -> (2, 100)",
            )
        else:
            report("INFO", "Upgrade switches not added to VisionTransformer yet (Task 2.5)")
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            report("INFO", "PyTorch not installed, skipping live forward-pass test")
        else:
            report("FAIL", "Could not import a module", str(exc))
    except Exception as exc:
        report("FAIL", "VisionTransformer forward pass crashed", repr(exc))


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