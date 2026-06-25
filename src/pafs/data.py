from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        image = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


def get_cifar100(root: str, image_size: int, train: bool = True):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return datasets.CIFAR100(root=root, train=train, download=True, transform=transform)


def sample_iid_clients(dataset, num_clients: int, each_dataset_size: int, seed: int) -> List[ArrayDataset]:
    if not isinstance(dataset, datasets.CIFAR100):
        raise TypeError("This demo currently supports torchvision.datasets.CIFAR100.")
    rng = np.random.default_rng(seed)
    images = np.asarray(dataset.data)
    labels = np.asarray(dataset.targets)
    total_size = int(num_clients) * int(each_dataset_size)
    sampled = rng.choice(len(labels), size=total_size, replace=True)
    clients = []
    for client_id in range(num_clients):
        start = client_id * each_dataset_size
        end = (client_id + 1) * each_dataset_size
        idx = sampled[start:end]
        clients.append(ArrayDataset(images[idx], labels[idx], transform=dataset.transform))
    return clients


def sample_without_target(dataset, target_class: int, size: int, seed: int) -> ArrayDataset:
    if not isinstance(dataset, datasets.CIFAR100):
        raise TypeError("This demo currently supports torchvision.datasets.CIFAR100.")
    rng = np.random.default_rng(seed)
    images = np.asarray(dataset.data)
    labels = np.asarray(dataset.targets)
    mask = labels != int(target_class)
    filtered_images = images[mask]
    filtered_labels = labels[mask]
    idx = rng.choice(len(filtered_labels), size=int(size), replace=True)
    return ArrayDataset(filtered_images[idx], filtered_labels[idx], transform=dataset.transform)


def make_loader(dataset, batch_size: int, shuffle: bool = True) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def choose_target_indices(labels: np.ndarray, target_class: int, batch_size: int, seed: int):
    rng = np.random.default_rng(seed)
    target_indices = np.where(labels == target_class)[0]
    non_target_indices = np.where(labels != target_class)[0]
    if len(target_indices) == 0:
        selected = rng.choice(non_target_indices, size=batch_size, replace=True)
        return selected, None
    # Important: random choice instead of a fixed hard-coded index.
    target_idx = rng.choice(target_indices, size=1)[0]
    other = rng.choice(non_target_indices, size=batch_size - 1, replace=True)
    selected = np.concatenate([[target_idx], other])
    return selected, target_idx
