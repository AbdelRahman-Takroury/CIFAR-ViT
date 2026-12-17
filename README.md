# Vision Transformer on CIFAR-100

A Vision Transformer (ViT) implemented from scratch in PyTorch for image classification on CIFAR-100.

- **Course:** Computer Vision (`2010042424`), The Hashemite University
- **Instructor:** Dr. Eman Omar
- **Team:** Motaz Salih Ayoub (`2338188`) & Abdel Rahman Takrouri (`2332712`)

## Milestone 2

- CIFAR-100 data pipeline: automatic download, normalization, deterministic stratified train/validation split
- Vision Transformer model
- Verification of the data pipeline and the model

## Project structure

```text
.
├── src/
│   ├── __init__.py
│   ├── dataset.py          # Data download, loading, splits, DataLoaders
│   ├── vit.py              # Vision Transformer model
│   └── cnn_baseline.py     # CNN baseline
├── verify_milestone2.py    # Model checks
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Tested with Python 3.12. Run all commands from the project root.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

No manual setup is needed. If the `cifar-100-python/` folder is missing, it is downloaded automatically (about 169 MB) on the first run, which requires an internet connection.

To download it manually instead, get [cifar-100-python.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) and extract it in the project root.

| Split | Images | Per class |
| :--- | ---: | ---: |
| Train | 45,000 | 450 |
| Validation | 5,000 | 50 |
| Test (held out) | 10,000 | 100 |

## How to run

### 1. Verify the data pipeline

```bash
python -m src.dataset
```

Expected: `=== CIFAR-100 Pipeline Verified ===`. A grid of sample images is saved to `outputs/sample_grid.png`.

### 2. Verify the model

```bash
python verify_milestone2.py
```

This checks that:

1. The output shape is `(16, 100)`
2. All parameters have finite gradients
3. The model can memorize a batch of 16 images (overfitting sanity check)

Expected: `GREEN: all Milestone 2 checks passed`

> The 100% accuracy printed by this script is measured on the same 16 images used for training. It is not the model's accuracy on CIFAR-100.