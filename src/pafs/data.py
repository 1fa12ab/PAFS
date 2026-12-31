"""Dataset loading, preprocessing, IID client partitioning, and stratified auxiliary sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ArrayDataset(Dataset):
    """In-memory image dataset backed by NumPy RGB arrays (e.g., CIFAR-100)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

    def get_image_tensor(self, idx: int) -> torch.Tensor:
        image = Image.fromarray(self.images[idx])
        return self.transform(image) if self.transform is not None else transforms.ToTensor()(image)


class PathLabelDataset(Dataset):
    """Disk-backed image dataset defined by image file paths and integer labels (e.g., ImageNet)."""

    def __init__(self, image_paths: Sequence[str], labels: Sequence[int], transform=None):
        self.images = list(image_paths)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = Image.open(self.images[idx]).convert("RGB")
        label = int(self.labels[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

    def get_image_tensor(self, idx: int) -> torch.Tensor:
        image = Image.open(self.images[idx]).convert("RGB")
        return self.transform(image) if self.transform is not None else transforms.ToTensor()(image)


def build_transform(image_size: int = 224, resize_before_to_tensor: bool = True):
    """Build standard [0, 1] RGB preprocessing transform.

    Note:
        Historical scripts differed in whether ``Resize`` ran before or after
        ``ToTensor``. Setting ``resize_before_to_tensor`` explicitly records
        which order is used for a given run.
    """
    if resize_before_to_tensor:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((image_size, image_size)),
        ]
    )


def get_cifar100(
    root: str | Path,
    image_size: int = 224,
    train: bool = True,
    resize_before_to_tensor: bool = True,
) -> datasets.CIFAR100:
    """Load CIFAR-100 with explicit preprocessing."""
    transform = build_transform(image_size=image_size, resize_before_to_tensor=resize_before_to_tensor)
    return datasets.CIFAR100(root=str(root), train=train, download=True, transform=transform)


def get_imagenet(
    root: str | Path,
    image_size: int = 224,
    split: str = "train",
    resize_before_to_tensor: bool = True,
) -> datasets.ImageFolder:
    """Load ImageNet split from a standard ``root/{train,val}`` ImageFolder layout."""
    split_dir = Path(root) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f"ImageNet split directory not found: {split_dir}. "
            "Prepare ImageNet locally and set paths.data_root accordingly."
        )
    transform = build_transform(image_size=image_size, resize_before_to_tensor=resize_before_to_tensor)
    return datasets.ImageFolder(root=str(split_dir), transform=transform)


def load_dataset(cfg: Dict, train: bool = True):
    """Load the primary dataset configured in ``cfg``."""
    ds_cfg = cfg.get("dataset", {})
    name = str(ds_cfg.get("name", "cifar100")).lower()
    image_size = int(ds_cfg.get("image_size", cfg["model"]["image_size"]))
    resize_first = bool(ds_cfg.get("resize_before_to_tensor", True))
    root = cfg["paths"]["data_root"]
    if name == "cifar100":
        return get_cifar100(root, image_size=image_size, train=train, resize_before_to_tensor=resize_first)
    if name == "imagenet":
        return get_imagenet(
            root,
            image_size=image_size,
            split="train" if train else "val",
            resize_before_to_tensor=resize_first,
        )
    raise ValueError(f"Unsupported dataset: {name}")


def _extract_source_arrays(dataset):
    """Extract raw image source (array or path list), labels, transform, and kind."""
    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = np.asarray(dataset.indices)
        if isinstance(base, datasets.CIFAR100):
            return np.asarray(base.data)[indices], np.asarray(base.targets)[indices], base.transform, "array"
        if isinstance(base, datasets.ImageFolder):
            samples = [base.samples[int(i)] for i in indices]
            paths = [s[0] for s in samples]
            labels = np.asarray([s[1] for s in samples], dtype=np.int64)
            return paths, labels, base.transform, "path"
    if isinstance(dataset, datasets.CIFAR100):
        return np.asarray(dataset.data), np.asarray(dataset.targets), dataset.transform, "array"
    if isinstance(dataset, datasets.ImageFolder):
        paths = [s[0] for s in dataset.samples]
        labels = np.asarray([s[1] for s in dataset.samples], dtype=np.int64)
        return paths, labels, dataset.transform, "path"
    raise TypeError(
        "Expected torchvision CIFAR100, ImageFolder (ImageNet), or a Subset of either."
    )


def sample_iid_clients(
    dataset,
    num_clients: int,
    each_dataset_size: int,
    seed: int,
) -> List[Dataset]:
    """Sample IID client datasets with replacement for CIFAR-100 or ImageNet."""
    source, labels, transform, kind = _extract_source_arrays(dataset)
    rng = np.random.default_rng(seed)
    total_size = int(num_clients) * int(each_dataset_size)
    sampled = rng.choice(len(labels), size=total_size, replace=True)
    clients: List[Dataset] = []
    for client_id in range(num_clients):
        start = client_id * each_dataset_size
        end = (client_id + 1) * each_dataset_size
        idx = sampled[start:end]
        if kind == "array":
            clients.append(ArrayDataset(source[idx], labels[idx], transform=transform))
        else:
            clients.append(PathLabelDataset([source[int(i)] for i in idx], labels[idx], transform=transform))
    return clients


def sample_without_target(
    dataset,
    target_class: int,
    size: int,
    seed: int,
) -> Dataset:
    """Sample an attacker dataset excluding all samples from ``target_class``."""
    source, labels, transform, kind = _extract_source_arrays(dataset)
    rng = np.random.default_rng(seed)
    valid_indices = np.where(labels != int(target_class))[0]
    if len(valid_indices) == 0:
        raise ValueError(f"No samples remain after excluding target_class={target_class}.")
    chosen = rng.choice(valid_indices, size=int(size), replace=True)
    if kind == "array":
        return ArrayDataset(source[chosen], labels[chosen], transform=transform)
    return PathLabelDataset([source[int(i)] for i in chosen], labels[chosen], transform=transform)


def stratified_subset_indices(labels: Sequence[int], sample_rate: float, seed: int) -> np.ndarray:
    """Return stratified subset indices preserving per-class proportions."""
    labels_arr = np.asarray(labels)
    if sample_rate >= 1.0:
        return np.arange(len(labels_arr))
    try:
        from sklearn.model_selection import train_test_split

        indices = np.arange(len(labels_arr))
        subset_idx, _ = train_test_split(
            indices,
            train_size=float(sample_rate),
            stratify=labels_arr,
            random_state=int(seed),
        )
        return np.asarray(subset_idx, dtype=np.int64)
    except Exception:
        rng = np.random.default_rng(seed)
        chosen: List[np.ndarray] = []
        for cls in np.unique(labels_arr):
            cls_idx = np.where(labels_arr == cls)[0]
            take = max(1, int(round(len(cls_idx) * float(sample_rate))))
            take = min(take, len(cls_idx))
            chosen.append(rng.choice(cls_idx, size=take, replace=False))
        return np.concatenate(chosen)


def get_imagenet_subset_loaders(
    imagenet_root: str | Path,
    batch_size: int,
    image_size: int = 224,
    sample_rate: float = 0.2,
    seed: int = 1225,
    num_workers: int = 4,
    pin_memory: bool = True,
    resize_before_to_tensor: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Create stratified ImageNet train/val DataLoaders for HFF generator training."""
    full_train = get_imagenet(
        imagenet_root,
        image_size=image_size,
        split="train",
        resize_before_to_tensor=resize_before_to_tensor,
    )
    full_val = get_imagenet(
        imagenet_root,
        image_size=image_size,
        split="val",
        resize_before_to_tensor=resize_before_to_tensor,
    )
    train_indices = stratified_subset_indices(full_train.targets, sample_rate=sample_rate, seed=seed)
    val_indices = stratified_subset_indices(full_val.targets, sample_rate=sample_rate, seed=seed)

    train_subset = Subset(full_train, train_indices.tolist())
    val_subset = Subset(full_val, val_indices.tolist())

    train_dl = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_dl = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_dl, val_dl


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a standard PyTorch DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def choose_target_indices(
    labels: np.ndarray,
    target_class: int,
    batch_size: int,
    seed: int,
    fixed_target_occurrence: int | None = None,
) -> Tuple[np.ndarray, int | None]:
    """Select one target-class index and ``batch_size - 1`` non-target indices.

    By default, the target sample is selected randomly with ``seed`` rather
    than using a hard-coded dataset index.
    """
    rng = np.random.default_rng(seed)
    target_indices = np.where(labels == int(target_class))[0]
    non_target_indices = np.where(labels != int(target_class))[0]
    if len(target_indices) == 0:
        selected = rng.choice(non_target_indices, size=batch_size, replace=True)
        return selected, None
    if fixed_target_occurrence is not None:
        if fixed_target_occurrence < 0 or fixed_target_occurrence >= len(target_indices):
            raise IndexError(
                f"fixed_target_occurrence={fixed_target_occurrence} out of range "
                f"for {len(target_indices)} target samples."
            )
        target_idx = int(target_indices[fixed_target_occurrence])
    else:
        target_idx = int(rng.choice(target_indices, size=1)[0])
    other = rng.choice(non_target_indices, size=batch_size - 1, replace=True)
    selected = np.concatenate([[target_idx], other])
    return selected, target_idx
