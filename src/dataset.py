"""
CIFAR Dataset Loader

Supports:
- CIFAR-100
- CIFAR-10

Features:
- Load official local dataset files.
- Keep fine and coarse labels.
- Create deterministic stratified Train/Validation splits.
- Load Test set only when requested.
- Support PyTorch Dataset and DataLoader.
- Normalize images.
- Save sample image grids.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------
# 1. Dataset settings
# --------------------------------------------------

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


# --------------------------------------------------
# 2. PyTorch imports
# --------------------------------------------------

try:
    import torch
    from torch.utils.data import Dataset, DataLoader

    TORCH_AVAILABLE = True

except ModuleNotFoundError:
    TORCH_AVAILABLE = False
    Dataset = object


# --------------------------------------------------
# 3. Load pickle files
# --------------------------------------------------

def _unpickle(file_path: Path) -> dict:
    """Read an official CIFAR pickle file."""

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    with file_path.open("rb") as file:
        return pickle.load(file, encoding="latin1")


# --------------------------------------------------
# 4. CIFAR-100 loading
# --------------------------------------------------

def _ensure_cifar100(data_dir: Path) -> None:
    """Download CIFAR-100 with torchvision if its files are missing."""

    data_dir = Path(data_dir)

    if all((data_dir / name).is_file() for name in ("meta", "train", "test")):
        return

    # torchvision always extracts into <root>/cifar-100-python
    if data_dir.name != "cifar-100-python":
        raise FileNotFoundError(
            f"CIFAR-100 files not found in {data_dir}. "
            "For auto-download the folder must be named 'cifar-100-python'."
        )

    try:
        import torchvision
    except ImportError as error:
        raise RuntimeError(
            "CIFAR-100 not found. Run: pip install -r requirements.txt"
        ) from error

    print(f"CIFAR-100 not found, downloading to {data_dir} ...")

    torchvision.datasets.CIFAR100(
        root=str(data_dir.parent),
        train=True,
        download=True,
    )


def load_metadata(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[List[str], List[str]]:
    """Load CIFAR-100 fine and coarse class names."""

    _ensure_cifar100(data_dir)

    meta = _unpickle(Path(data_dir) / "meta")

    fine_names = list(meta["fine_label_names"])
    coarse_names = list(meta["coarse_label_names"])

    if len(fine_names) != 100 or len(coarse_names) != 20:
        raise ValueError("Invalid CIFAR-100 metadata.")

    return fine_names, coarse_names


def load_raw_split(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-100 train or test data."""

    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'.")

    _ensure_cifar100(data_dir)

    raw = _unpickle(Path(data_dir) / split)

    images = raw["data"].reshape(-1, 3, 32, 32)

    fine_labels = np.asarray(
        raw["fine_labels"], dtype=np.int64
    )

    coarse_labels = np.asarray(
        raw["coarse_labels"], dtype=np.int64
    )

    if not (
        len(images) == len(fine_labels) == len(coarse_labels)
    ):
        raise ValueError("Images and labels have different lengths.")

    if images.dtype != np.uint8:
        raise ValueError("Expected uint8 images.")

    if not np.all((fine_labels >= 0) & (fine_labels < 100)):
        raise ValueError("Invalid CIFAR-100 fine labels.")

    if not np.all((coarse_labels >= 0) & (coarse_labels < 20)):
        raise ValueError("Invalid CIFAR-100 coarse labels.")

    return images, fine_labels, coarse_labels


# --------------------------------------------------
# 5. CIFAR-10 loading
# --------------------------------------------------

def load_cifar10_metadata(
    data_dir: Path = DEFAULT_CIFAR10_DIR,
) -> List[str]:
    """Load CIFAR-10 class names."""

    meta = _unpickle(Path(data_dir) / "batches.meta")

    return list(meta["label_names"])


def load_cifar10_raw_split(
    split: str,
    data_dir: Path = DEFAULT_CIFAR10_DIR,
    download_if_missing: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 train or test data."""

    data_dir = Path(data_dir)

    if not (data_dir / "batches.meta").is_file():
        if not download_if_missing:
            raise FileNotFoundError(
                f"CIFAR-10 dataset not found: {data_dir}"
            )

        try:
            import torchvision

            torchvision.datasets.CIFAR10(
                root=str(data_dir.parent),
                train=True,
                download=True,
            )

        except ImportError as error:
            raise RuntimeError(
                "Install torchvision to download CIFAR-10."
            ) from error

    if split == "train":

        images_list = []
        labels_list = []

        for i in range(1, 6):

            batch = _unpickle(
                data_dir / f"data_batch_{i}"
            )

            images_list.append(
                batch["data"].reshape(-1, 3, 32, 32)
            )

            labels_list.extend(batch["labels"])

        images = np.concatenate(images_list, axis=0)

        fine_labels = np.asarray(
            labels_list, dtype=np.int64
        )

    elif split == "test":

        batch = _unpickle(data_dir / "test_batch")

        images = batch["data"].reshape(-1, 3, 32, 32)

        fine_labels = np.asarray(
            batch["labels"], dtype=np.int64
        )

    else:
        raise ValueError("split must be 'train' or 'test'.")

    if len(images) != len(fine_labels):
        raise ValueError("Images and labels have different lengths.")

    if images.dtype != np.uint8:
        raise ValueError("Expected uint8 images.")

    if not np.all((fine_labels >= 0) & (fine_labels < 10)):
        raise ValueError("Invalid CIFAR-10 labels.")

    # CIFAR-10 does not have coarse labels.
    # Use fine labels as placeholders for a common data format.
    coarse_labels = fine_labels.copy()

    return images, fine_labels, coarse_labels


# --------------------------------------------------
# 6. Stratified Train / Validation split
# --------------------------------------------------

def make_stratified_train_val_indices(
    fine_labels: np.ndarray,
    val_per_class: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a deterministic stratified split."""

    fine_labels = np.asarray(fine_labels)

    if fine_labels.ndim != 1 or len(fine_labels) == 0:
        raise ValueError("fine_labels must be a non-empty 1D array.")

    if not isinstance(val_per_class, (int, np.integer)) or val_per_class <= 0:
        raise ValueError("val_per_class must be a positive integer.")

    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")

    classes = np.unique(fine_labels)

    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Class labels must be consecutive starting from 0.")

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for class_id in classes:

        class_indices = np.where(
            fine_labels == class_id
        )[0]

        if len(class_indices) <= val_per_class:
            raise ValueError(
                f"Not enough samples for class {class_id}."
            )

        class_indices = rng.permutation(class_indices)

        val_indices.extend(
            class_indices[:val_per_class]
        )

        train_indices.extend(
            class_indices[val_per_class:]
        )

    train_indices = rng.permutation(
        np.asarray(train_indices, dtype=np.int64)
    )

    val_indices = rng.permutation(
        np.asarray(val_indices, dtype=np.int64)
    )

    if np.intersect1d(train_indices, val_indices).size != 0:
        raise RuntimeError("Train/Validation overlap detected.")

    return train_indices, val_indices


# --------------------------------------------------
# 7. Load CIFAR-100 splits
# --------------------------------------------------

def load_cifar100_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    val_per_class: int = 50,
    seed: int = 42,
    include_test: bool = False,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load CIFAR-100 Train, Validation, and optionally Test."""

    images, fine_labels, coarse_labels = load_raw_split(
        "train", data_dir
    )

    train_idx, val_idx = make_stratified_train_val_indices(
        fine_labels,
        val_per_class=val_per_class,
        seed=seed,
    )

    splits = {
        "train": (
            images[train_idx],
            fine_labels[train_idx],
            coarse_labels[train_idx],
        ),

        "val": (
            images[val_idx],
            fine_labels[val_idx],
            coarse_labels[val_idx],
        ),
    }

    if include_test:

        test_images, test_fine, test_coarse = load_raw_split(
            "test", data_dir
        )

        splits["test"] = (
            test_images,
            test_fine,
            test_coarse,
        )

    return splits


# --------------------------------------------------
# 8. Load CIFAR-10 splits
# --------------------------------------------------

def load_cifar10_splits(
    data_dir: Path = DEFAULT_CIFAR10_DIR,
    val_per_class: int = 500,
    seed: int = 42,
    include_test: bool = False,
    download_if_missing: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load CIFAR-10 Train, Validation, and optionally Test."""

    images, fine_labels, coarse_labels = load_cifar10_raw_split(
        "train",
        data_dir,
        download_if_missing,
    )

    train_idx, val_idx = make_stratified_train_val_indices(
        fine_labels,
        val_per_class=val_per_class,
        seed=seed,
    )

    splits = {
        "train": (
            images[train_idx],
            fine_labels[train_idx],
            coarse_labels[train_idx],
        ),

        "val": (
            images[val_idx],
            fine_labels[val_idx],
            coarse_labels[val_idx],
        ),
    }

    if include_test:

        test_images, test_fine, test_coarse = load_cifar10_raw_split(
            "test",
            data_dir,
            download_if_missing,
        )

        splits["test"] = (
            test_images,
            test_fine,
            test_coarse,
        )

    return splits


# --------------------------------------------------
# 9. NumPy normalization
# --------------------------------------------------

def normalize_images_numpy(
    images_uint8: np.ndarray,
    dataset: str = "cifar100",
) -> np.ndarray:
    """Normalize images using the selected dataset statistics."""

    dataset = dataset.lower()

    if dataset not in DATASET_STATS:
        raise ValueError("dataset must be 'cifar100' or 'cifar10'.")

    mean, std, _ = DATASET_STATS[dataset]

    x = images_uint8.astype(np.float32) / 255.0

    mean = np.asarray(
        mean, dtype=np.float32
    ).reshape(1, 3, 1, 1)

    std = np.asarray(
        std, dtype=np.float32
    ).reshape(1, 3, 1, 1)

    return (x - mean) / std


# --------------------------------------------------
# 10. PyTorch Dataset
# --------------------------------------------------

class CIFARDataset(Dataset):
    """
    PyTorch Dataset for CIFAR-10 and CIFAR-100.

    Returns:
        image_tensor: (3, 32, 32)
        fine_label:   integer
        coarse_label: integer

    Note:
        CIFAR-10 has no real coarse labels.
        Its coarse_label is a copy of fine_label.
    """

    def __init__(
        self,
        images: np.ndarray,
        fine_labels: np.ndarray,
        coarse_labels: np.ndarray,
        transform: Optional[object] = None,
        post_norm_transform: Optional[object] = None,
        normalize: bool = True,
        mean: Tuple[float, float, float] = CIFAR100_MEAN,
        std: Tuple[float, float, float] = CIFAR100_STD,
    ) -> None:

        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "Install PyTorch to use CIFARDataset."
            )

        if not (
            len(images) == len(fine_labels) == len(coarse_labels)
        ):
            raise ValueError("Images and labels have different lengths.")

        self.images = images
        self.fine_labels = fine_labels
        self.coarse_labels = coarse_labels

        self.transform = transform
        self.post_norm_transform = post_norm_transform
        self.normalize = normalize

        self._mean = torch.tensor(
            mean, dtype=torch.float32
        ).view(3, 1, 1)

        self._std = torch.tensor(
            std, dtype=torch.float32
        ).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):

        img = self.images[idx]

        if self.transform is not None:

            from PIL import Image

            pil_img = Image.fromarray(
                img.transpose(1, 2, 0)
            )

            x = self.transform(pil_img)

            if not torch.is_tensor(x):
                raise TypeError(
                    "Transform must return a PyTorch Tensor. "
                    "Use ToTensor() in your transform."
                )

            if x.ndim != 3 or x.shape[0] != 3:
                raise ValueError(
                    "Transform must return a (3, H, W) tensor."
                )

            if x.dtype == torch.uint8:
                x = x.float() / 255.0
            else:
                x = x.float()

        else:

            x = torch.from_numpy(img.copy()).float() / 255.0

        # Normalize after transforms in both cases.
        if self.normalize:
            x = (x - self._mean) / self._std

        # Post-normalization tensor transforms (e.g. RandomErasing filling with 0.0 = mean)
        if self.post_norm_transform is not None:
            x = self.post_norm_transform(x)  # (3, 32, 32) -> (3, 32, 32)

        return (
            x,
            int(self.fine_labels[idx]),
            int(self.coarse_labels[idx]),
        )


# --------------------------------------------------
# 11. DataLoaders
# --------------------------------------------------

def get_dataloaders(
    dataset: str = "cifar100",
    data_dir: Optional[Path] = None,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
    include_test: bool = False,
    transform: Optional[object] = None,
    augment: str = "none",
) -> Dict[str, "DataLoader"]:
    """Create PyTorch DataLoaders for CIFAR-10 or CIFAR-100."""

    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "Install PyTorch to create DataLoaders."
        )

    dataset = dataset.lower()

    if dataset not in DATASET_STATS:
        raise ValueError(
            "dataset must be 'cifar100' or 'cifar10'."
        )

    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Invalid batch_size or num_workers.")

    mean, std, num_classes = DATASET_STATS[dataset]

    if dataset == "cifar100":

        splits = load_cifar100_splits(
            data_dir=data_dir or DEFAULT_DATA_DIR,
            seed=seed,
            include_test=include_test,
        )

    else:

        splits = load_cifar10_splits(
            data_dir=data_dir or DEFAULT_CIFAR10_DIR,
            seed=seed,
            include_test=include_test,
        )

    post_norm_transform = None
    if transform is None and augment != "none":
        from src.augmentations import build_train_transform

        transform, post_norm_transform = build_train_transform(augment)

    generator = torch.Generator().manual_seed(seed)
    loaders = {}

    for name, (images, fine, coarse) in splits.items():

        ds = CIFARDataset(
            images=images,
            fine_labels=fine,
            coarse_labels=coarse,
            transform=transform if name == "train" else None,
            post_norm_transform=post_norm_transform if name == "train" else None,
            mean=mean,
            std=std,
        )

        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        )

    return loaders


# --------------------------------------------------
# 12. Save sample image grid
# --------------------------------------------------

def save_sample_grid(
    images: np.ndarray,
    fine_labels: np.ndarray,
    coarse_labels: np.ndarray,
    fine_names: List[str],
    coarse_names: Optional[List[str]] = None,
    output_path: Path = PROJECT_ROOT / "outputs" / "sample_grid.png",
    rows: int = 4,
    cols: int = 5,
    seed: int = 42,
) -> Path:
    """Save a grid of sample images."""

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if len(images) < rows * cols:
        raise ValueError("Not enough images to create the sample grid.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    chosen = rng.choice(
        len(images),
        size=rows * cols,
        replace=False,
    )

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(cols * 2.5, rows * 2.7),
        squeeze=False,
    )

    title = "CIFAR Sample Images"

    if coarse_names is not None:
        title += " — Fine Class (Superclass)"

    fig.suptitle(title, fontsize=13, fontweight="bold")

    for ax, idx in zip(axes.flat, chosen):

        img = images[idx].transpose(1, 2, 0)

        fine_name = fine_names[int(fine_labels[idx])]

        if coarse_names is not None:
            coarse_name = coarse_names[int(coarse_labels[idx])]
            label = f"{fine_name}\n({coarse_name})"
        else:
            label = fine_name

        ax.imshow(img, interpolation="nearest")
        ax.set_title(label, fontsize=8.5)
        ax.axis("off")

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


# --------------------------------------------------
# 13. Verification and demo
# --------------------------------------------------

def _verify_and_demo() -> None:
    """Verify the CIFAR-100 data pipeline."""

    fine_names, coarse_names = load_metadata()

    splits = load_cifar100_splits()

    tr_x, tr_f, tr_c = splits["train"]
    va_x, va_f, va_c = splits["val"]

    train_counts = np.bincount(tr_f, minlength=100)
    val_counts = np.bincount(va_f, minlength=100)

    assert tr_x.shape == (45000, 3, 32, 32)
    assert va_x.shape == (5000, 3, 32, 32)

    assert np.all(train_counts == 450)
    assert np.all(val_counts == 50)

    sample_norm = normalize_images_numpy(
        tr_x[:512],
        dataset="cifar100",
    )

    ch_mean = sample_norm.mean(
        axis=(0, 2, 3)
    ).round(3)

    ch_std = sample_norm.std(
        axis=(0, 2, 3)
    ).round(3)

    grid_path = save_sample_grid(
        tr_x,
        tr_f,
        tr_c,
        fine_names,
        coarse_names,
    )

    print("=== CIFAR-100 Pipeline Verified ===")

    print(f"Fine classes: {len(fine_names)}")
    print(f"Coarse classes: {len(coarse_names)}")

    print(f"Train images: {len(tr_x)}")
    print(f"Validation images: {len(va_x)}")

    print(f"Train per class: {train_counts.min()}..{train_counts.max()}")
    print(f"Validation per class: {val_counts.min()}..{val_counts.max()}")

    print(f"Normalized mean: {ch_mean}")
    print(f"Normalized std: {ch_std}")

    print(f"Sample grid saved: {grid_path}")


if __name__ == "__main__":
    _verify_and_demo()