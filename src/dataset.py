"""Task 2.1 — CIFAR-100 Dataset Loader, Leak-Free Split, and Sample Grid.

Loads the official local `cifar-100-python/` files directly so we get BOTH:
  - 100 fine-grained class labels (0..99, e.g. 'tiger', 'apple', 'rocket')
  - 20 coarse superclass labels   (0..19, e.g. 'large_carnivores', 'fruit_and_vegetables')

Also creates a deterministic, stratified split:
  - Train split:      45,000 images (exactly 450 per fine class)
  - Validation split:  5,000 images (exactly  50 per fine class)
  - Held-out Test:    10,000 images (exactly 100 per fine class — NEVER touch until Milestone 4!)
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Exact training-set RGB normalization stats (values in [0, 1] scale)
CIFAR100_MEAN = (0.5071, 0.4866, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

DATASET_STATS = {
    "cifar100": (CIFAR100_MEAN, CIFAR100_STD, 100),
    "cifar10": (CIFAR10_MEAN, CIFAR10_STD, 10),
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "cifar-100-python"
DEFAULT_CIFAR10_DIR = PROJECT_ROOT / "cifar-10-batches-py"

# Optional PyTorch import: works with pure NumPy right now, and automatically
# activates PyTorch Dataset / DataLoader once `torch` is installed or on Colab/Kaggle.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False
    Dataset = object  # type: ignore[misc,assignment]


def _unpickle(file_path: Path) -> dict:
    """Read one official CIFAR-100 Python2 pickle file safely in Python 3."""
    with file_path.open("rb") as f:
        # encoding='latin1' converts old Python 2 byte-keys cleanly into Python 3 strings
        return pickle.load(f, encoding="latin1")


def load_metadata(data_dir: Path = DEFAULT_DATA_DIR) -> Tuple[List[str], List[str]]:
    """Return (fine_label_names [100], coarse_label_names [20]) from `meta`."""
    meta = _unpickle(Path(data_dir) / "meta")
    return list(meta["fine_label_names"]), list(meta["coarse_label_names"])


def load_raw_split(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 'train' (50,000) or 'test' (10,000) and reshape flat rows into RGB images.

    Shape journey:
        raw['data']  : (N, 3072) uint8  -> [1024 Red | 1024 Green | 1024 Blue]
        reshaped     : (N, 3, 32, 32) uint8  -> (Batch, Channels, Height, Width)
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    raw = _unpickle(Path(data_dir) / split)

    # IMPORTANT: CIFAR stores all 1024 Red pixels first, then 1024 Green, then 1024 Blue.
    # So we MUST reshape to (N, 3, 32, 32) — never (N, 32, 32, 3) directly!
    images = raw["data"].reshape(-1, 3, 32, 32)  # (N, 3072) -> (N, 3, 32, 32) uint8
    fine_labels = np.asarray(raw["fine_labels"], dtype=np.int64)  # (N,) values 0..99
    coarse_labels = np.asarray(raw["coarse_labels"], dtype=np.int64)  # (N,) values 0..19
    return images, fine_labels, coarse_labels


def make_stratified_train_val_indices(
    fine_labels: np.ndarray,
    val_per_class: int = 50,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split 50,000 training images into 45,000 train + 5,000 val with exact class balance.

    Every one of the 100 fine classes has 500 images in `train`:
      - 450 go to `train_indices` (100 * 450 = 45,000)
      -  50 go to `val_indices`   (100 *  50 =  5,000)
    """
    rng = np.random.default_rng(seed)
    train_idx_list: List[np.ndarray] = []
    val_idx_list: List[np.ndarray] = []

    num_classes = int(fine_labels.max()) + 1  # 100 classes
    for cls_id in range(num_classes):
        cls_indices = np.where(fine_labels == cls_id)[0]  # (500,) indices for this class
        cls_indices = rng.permutation(cls_indices)  # shuffle deterministically with `seed`
        val_idx_list.append(cls_indices[:val_per_class])  # first 50 -> validation
        train_idx_list.append(cls_indices[val_per_class:])  # remaining 450 -> train

    train_indices = np.concatenate(train_idx_list)  # (45000,)
    val_indices = np.concatenate(val_idx_list)  # (5000,)

    # Shuffle the combined index arrays so classes are mixed across batches
    train_indices = rng.permutation(train_indices)
    val_indices = rng.permutation(val_indices)
    return train_indices, val_indices


def load_cifar100_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    val_per_class: int = 50,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return leak-free 'train' (45k), 'val' (5k), and 'test' (10k) splits as NumPy tuples.

    Each dictionary entry holds: (images [N, 3, 32, 32] uint8, fine_labels [N], coarse_labels [N]).
    """
    full_train_imgs, full_train_fine, full_train_coarse = load_raw_split("train", data_dir)
    test_imgs, test_fine, test_coarse = load_raw_split("test", data_dir)

    tr_idx, va_idx = make_stratified_train_val_indices(
        full_train_fine, val_per_class=val_per_class, seed=seed
    )

    return {
        "train": (full_train_imgs[tr_idx], full_train_fine[tr_idx], full_train_coarse[tr_idx]),
        "val": (full_train_imgs[va_idx], full_train_fine[va_idx], full_train_coarse[va_idx]),
        "test": (test_imgs, test_fine, test_coarse),
    }


def normalize_images_numpy(images_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 [0..255] images to normalized float32 using CIFAR-100 RGB mean/std.

    Shape stays unchanged: (N, 3, 32, 32) uint8 -> (N, 3, 32, 32) float32.
    """
    x = images_uint8.astype(np.float32) / 255.0  # [0..255] -> [0.0..1.0], shape (N, 3, 32, 32)
    mean = np.asarray(CIFAR100_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)  # broadcast over N, H, W
    std = np.asarray(CIFAR100_STD, dtype=np.float32).reshape(1, 3, 1, 1)
    return (x - mean) / std  # centered ~0.0, spread ~1.0, shape (N, 3, 32, 32)


class CIFAR100Dataset(Dataset):
    """PyTorch Dataset wrapping one CIFAR-100 split ('train', 'val', or 'test').

    Each item returns:
        image_tensor : (3, 32, 32) float32 normalized tensor
        fine_label   : int (0..99)
        coarse_label : int (0..19)
    """

    def __init__(
        self,
        images: np.ndarray,
        fine_labels: np.ndarray,
        coarse_labels: np.ndarray,
        transform: Optional[object] = None,
        normalize: bool = True,
        mean: Tuple[float, float, float] = CIFAR100_MEAN,
        std: Tuple[float, float, float] = CIFAR100_STD,
    ) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("Install PyTorch (`pip install torch torchvision`) to use CIFAR100Dataset.")
        self.images = images  # (N, 3, 32, 32) uint8
        self.fine_labels = fine_labels  # (N,) int64
        self.coarse_labels = coarse_labels  # (N,) int64
        self.transform = transform
        self.normalize = normalize
        self._mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> Tuple["torch.Tensor", int, int]:
        img_chw = self.images[idx]  # (3, 32, 32) uint8

        if self.transform is not None:
            # Torchvision PIL transforms expect (Height, Width, Channels) = (32, 32, 3)
            from PIL import Image

            pil_img = Image.fromarray(img_chw.transpose(1, 2, 0))  # (3, 32, 32) -> (32, 32, 3)
            x = self.transform(pil_img)  # back to (3, 32, 32) float32 tensor
        else:
            # Convert (3, 32, 32) uint8 -> (3, 32, 32) float32 in [0.0, 1.0]
            x = torch.from_numpy(img_chw).to(dtype=torch.float32) / 255.0
            if self.normalize:
                x = (x - self._mean) / self._std  # (3, 32, 32) normalized

        return x, int(self.fine_labels[idx]), int(self.coarse_labels[idx])


def load_cifar10_splits(
    data_dir: Path = DEFAULT_CIFAR10_DIR,
    val_per_class: int = 500,
    seed: int = 42,
    download_if_missing: bool = True,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], List[str]]:
    """Load CIFAR-10 (10 classes, 5,000 train/class) with the exact same 45k/5k/10k split layout.

    Uses local `cifar-10-batches-py/` if present, or downloads automatically via torchvision
    when running on Google Colab / Kaggle (or locally once torchvision is installed).
    """
    data_dir = Path(data_dir)
    if not (data_dir / "batches.meta").is_file() and download_if_missing:
        import torchvision

        # Torchvision extracts `cifar-10-batches-py/` inside `root`
        torchvision.datasets.CIFAR10(root=str(data_dir.parent), train=True, download=True)

    meta = _unpickle(data_dir / "batches.meta")
    class_names = list(meta["label_names"])  # 10 class names

    # CIFAR-10 stores 50,000 train images across 5 batch files: data_batch_1 .. data_batch_5
    tr_chunks, tr_labels_list = [], []
    for i in range(1, 6):
        batch = _unpickle(data_dir / f"data_batch_{i}")
        tr_chunks.append(batch["data"].reshape(-1, 3, 32, 32))  # (10000, 3, 32, 32) uint8
        tr_labels_list.extend(batch["labels"])
    full_tr_imgs = np.concatenate(tr_chunks, axis=0)  # (50000, 3, 32, 32) uint8
    full_tr_lbls = np.asarray(tr_labels_list, dtype=np.int64)  # (50000,) values 0..9

    te_batch = _unpickle(data_dir / "test_batch")
    te_imgs = te_batch["data"].reshape(-1, 3, 32, 32)  # (10000, 3, 32, 32) uint8
    te_lbls = np.asarray(te_batch["labels"], dtype=np.int64)  # (10000,) values 0..9

    # Stratified split: 4,500 train + 500 val per class -> 45,000 train / 5,000 val
    tr_idx, va_idx = make_stratified_train_val_indices(
        full_tr_lbls, val_per_class=val_per_class, seed=seed
    )
    # CIFAR-10 has no separate 20-superclass level, so coarse_labels mirrors fine_labels
    splits = {
        "train": (full_tr_imgs[tr_idx], full_tr_lbls[tr_idx], full_tr_lbls[tr_idx]),
        "val": (full_tr_imgs[va_idx], full_tr_lbls[va_idx], full_tr_lbls[va_idx]),
        "test": (te_imgs, te_lbls, te_lbls),
    }
    return splits, class_names


def get_dataloaders(
    dataset: str = "cifar100",
    data_dir: Optional[Path] = None,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
) -> Dict[str, "DataLoader"]:
    """Build PyTorch DataLoaders for 'cifar100' (default) or 'cifar10' yielding (B, 3, 32, 32)."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("Install PyTorch (`pip install torch torchvision`) to create DataLoaders.")
    dataset_key = dataset.lower()
    if dataset_key not in DATASET_STATS:
        raise ValueError(f"dataset must be 'cifar100' or 'cifar10', got {dataset!r}")

    mean, std, _ = DATASET_STATS[dataset_key]
    if dataset_key == "cifar100":
        splits = load_cifar100_splits(data_dir=data_dir or DEFAULT_DATA_DIR, seed=seed)
    else:
        splits, _ = load_cifar10_splits(data_dir=data_dir or DEFAULT_CIFAR10_DIR, seed=seed)

    loaders: Dict[str, DataLoader] = {}
    for name in ("train", "val", "test"):
        ds = CIFAR100Dataset(*splits[name], mean=mean, std=std)
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),  # shuffle ONLY training batches!
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def save_sample_grid(
    images: np.ndarray,
    fine_labels: np.ndarray,
    coarse_labels: np.ndarray,
    fine_names: List[str],
    coarse_names: List[str],
    output_path: Path = PROJECT_ROOT / "outputs" / "sample_grid.png",
    rows: int = 4,
    cols: int = 5,
    seed: int = 42,
) -> Path:
    """Save a labeled grid of real 32x32 CIFAR-100 training images showing fine + coarse names."""
    import matplotlib

    matplotlib.use("Agg")  # headless-safe backend so saving PNG works without opening a window
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    chosen = rng.choice(images.shape[0], size=rows * cols, replace=False)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.7))
    fig.suptitle("CIFAR-100 Training Samples — Fine Class (Superclass)", fontsize=13, fontweight="bold")

    for ax, idx in zip(axes.flat, chosen):
        # Matplotlib expects (Height, Width, Channels), so transpose (3, 32, 32) -> (32, 32, 3)
        img_hwc = images[idx].transpose(1, 2, 0)  # (3, 32, 32) -> (32, 32, 3) uint8
        f_name = fine_names[int(fine_labels[idx])]
        c_name = coarse_names[int(coarse_labels[idx])]

        ax.imshow(img_hwc, interpolation="nearest")
        ax.set_title(f"{f_name}\n({c_name})", fontsize=8.5)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _verify_and_demo() -> None:
    """Smoke test run when executing `python -m src.dataset` or `python src/dataset.py`."""
    fine_names, coarse_names = load_metadata()
    splits = load_cifar100_splits()

    tr_x, tr_f, tr_c = splits["train"]
    va_x, va_f, _ = splits["val"]
    te_x, te_f, _ = splits["test"]

    # Verify exact stratified counts: every class must have 450 in train, 50 in val, 100 in test
    tr_counts = np.bincount(tr_f, minlength=100)
    va_counts = np.bincount(va_f, minlength=100)
    te_counts = np.bincount(te_f, minlength=100)
    assert tr_x.shape == (45000, 3, 32, 32) and np.all(tr_counts == 450)
    assert va_x.shape == (5000, 3, 32, 32) and np.all(va_counts == 50)
    assert te_x.shape == (10000, 3, 32, 32) and np.all(te_counts == 100)

    # Verify normalization centers a mini-batch near mean=0, std=1
    sample_norm = normalize_images_numpy(tr_x[:512])  # (512, 3, 32, 32) float32
    ch_mean = sample_norm.mean(axis=(0, 2, 3)).round(3)
    ch_std = sample_norm.std(axis=(0, 2, 3)).round(3)

    grid_path = save_sample_grid(tr_x, tr_f, tr_c, fine_names, coarse_names)

    print("=== CIFAR-100 Dataset Pipeline Verified ===")
    print(f"Fine classes   : {len(fine_names)} (e.g. {fine_names[:5]})")
    print(f"Superclasses   : {len(coarse_names)} (e.g. {coarse_names[:4]})")
    print(f"Train split    : {tr_x.shape} uint8 | {tr_counts.min()}..{tr_counts.max()} images per class")
    print(f"Val split      : {va_x.shape}  uint8 |  {va_counts.min()}..{va_counts.max()} images per class")
    print(f"Test split     : {te_x.shape} uint8 | {te_counts.min()}..{te_counts.max()} images per class (HELD OUT)")
    print(f"Normalized 512-batch RGB mean={ch_mean.tolist()}, std={ch_std.tolist()}")
    print(f"Saved sample grid -> {grid_path}")


if __name__ == "__main__":
    _verify_and_demo()
