# Vision Transformer on CIFAR-100 — AI Starter Kit

A disciplined, beginner-friendly starter kit for building, understanding, training, and analyzing a **Vision Transformer (ViT) from scratch on CIFAR-100** using **any AI coding tool**.

**Rule:** spec first, one task at a time, understand every piece, check before you submit.

- **Course:** Computer Vision (`2010042424`) — The Hashemite University
- **Instructor:** Dr. Eman Omar
- **Team:** Motaz Salih Ayoub (`2338188`) & Abdel Rahman Takrouri (`2332712`)

---

## What is in this folder

1. `AGENTS.md` (`+ CLAUDE.md`, `GEMINI.md`): Rules every AI coding tool reads automatically before touching any file. Forces plain-English explanations, tensor shape comments, one-task-at-a-time building, and zero black-box shortcuts.
2. `docs/spec.md`: Exact specification of what we are building, the rules of the dataset, the architecture, and what is out of scope.
3. `docs/plan.md`: Bite-sized task checklist organized across Milestones 2, 3, and 4. One small task per chat turn.
4. `docs/guide.md`: **Plain-English Beginner's Guide** — explains how a Vision Transformer works, why small `32x32` photos are tricky, what our upgrades do without scary math jargon, and how to interpret accuracy on 100 classes.
5. `docs/prompts.md`: Copy-paste prompts for building tasks, getting tutored for a viva/discussion, debugging errors, and exporting to Google Colab / Kaggle.
6. `.agents/skills/`: Six reusable AI skills (`spec-review`, `one-task`, `explain`, `debug`, `colab-notebook`, `ship-check`).
7. `CHECKS.md` & `check.py` (`+ check.sh`): Automated & plain-English checks that prevent test-set leakage, banned shortcuts, missing files, and broken model shapes.
8. `cifar-100-python/`: Official CIFAR-100 dataset. If it is missing, `src/dataset.py` downloads it automatically on the first run (about 169 MB, internet required).
9. `src/`: The code.
    - `dataset.py`: loading, leak-free `45,000 / 5,000` train/validation split (test set only on request), DataLoaders for CIFAR-100 and CIFAR-10.
    - `vit/`: the Vision Transformer, split into small files: `patch_embedding.py`, `attention.py`, `layers.py` (MLP, DropPath, SeqPool), `transformer_block.py`, `model.py`. Run `python -m src.vit` for its self-test.
    - `cnn_baseline.py`: compact CIFAR ResNet for comparison.
10. `verify_milestone2.py`: Milestone 2 checks (shapes, attention maps, gradients, memorizing 16 images). `Milestone_2_Verification.pdf` holds screenshots of a run.
11. `requirements.txt`: Python packages (`pip install -r requirements.txt`).
12. `docs/architecture/`: Model architecture diagrams for the Milestone 2 deliverable (`vit_architecture.png/.pdf`, `cnn_baseline_architecture.png/.pdf`) and the script that draws them (`python docs/architecture/make_architecture_diagram.py`).

---

## Works with any AI coding tool

Because your project memory lives in `AGENTS.md`, `docs/spec.md`, and `docs/plan.md` (not locked inside one chat window), you can switch tools anytime if a free quota runs out:

| Tool | How to open and work |
| :--- | :--- |
| **Google Antigravity** | Open this `project` folder and paste a prompt from `docs/prompts.md` |
| **Cursor** | Open this `project` folder, open Agent chat, paste from `docs/prompts.md` |
| **VS Code + GitHub Copilot** | Open folder in VS Code, use Copilot Agent mode |
| **Claude Code / Codex** | `cd` into this `project` folder and run `claude` or `codex` |

**Tip:** Start a fresh chat for each task in `docs/plan.md` so the AI stays sharp and never forgets `AGENTS.md`.

---

## Quick check command

On Windows, Mac, Linux, or Colab, run:

```bash
python check.py
```

Or ask your AI tool:
> `"Run the checks in CHECKS.md and python check.py, and report each one as PASS or FAIL."`
