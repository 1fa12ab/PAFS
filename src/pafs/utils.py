"""Shared utilities for seeding, logging, checkpoints, discrepancy metrics, and plotting."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch


def get_device(device_name: str | None = None) -> torch.device:
    """Resolve the requested torch device with CPU fallback."""
    if device_name is None or device_name == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_seed(seed: int) -> None:
    """Compatibility wrapper for the original project API."""
    set_seed(seed)


def make_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_dir_if_not_exist(path: str | Path) -> Path:
    """Compatibility wrapper for the original project API."""
    return make_dir(path)


def setup_logger(name: str = "pafs", log_file: str | Path | None = None) -> logging.Logger:
    """Create a clean console (and optional file) logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    return logger


def save_state_dict(state: Dict[str, torch.Tensor], path: str | Path) -> None:
    """Save a model state dictionary to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_state_dict(path: str | Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load a model state dictionary with weights_only=True when supported."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def compute_model_discrepancy(
    state_a: Dict[str, torch.Tensor],
    state_b: Dict[str, torch.Tensor],
    param_names: Iterable[str] = ("fc.weight", "fc.bias"),
) -> Tuple[float, float]:
    """Compute model-level cosine similarity and RMS L2 distance (Section IV-D).

    Returns:
        Tuple of ``(cosine_similarity, dist_l2)``, where
        ``dist_l2 = sqrt((1 / d) * ||W_a - W_b||_2^2)``.
    """
    vecs_a = []
    vecs_b = []
    for name in param_names:
        if name in state_a and name in state_b:
            vecs_a.append(state_a[name].detach().float().reshape(-1))
            vecs_b.append(state_b[name].detach().float().reshape(-1))
    if not vecs_a:
        raise ValueError("No overlapping parameters found to compute model discrepancy.")
    flat_a = torch.cat(vecs_a)
    flat_b = torch.cat(vecs_b)
    denom = float(torch.norm(flat_a).item() * torch.norm(flat_b).item())
    cos_sim = float(torch.dot(flat_a, flat_b).item() / (denom + 1e-12))
    dist_l2 = float(torch.sqrt(torch.mean((flat_a - flat_b) ** 2)).item())
    return cos_sim, dist_l2


def show_imgs(
    imgs: torch.Tensor,
    true_imgs: torch.Tensor,
    save: bool,
    dir_path: str | Path,
    filename: str,
) -> None:
    """Save or display generated images alongside reference images."""
    import matplotlib.pyplot as plt

    imgs = imgs.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1)
    true_imgs = true_imgs.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1)
    img_num = min(len(imgs), len(true_imgs), 8)
    plt.figure(figsize=(4, max(2, 2 * img_num)))
    for idx in range(img_num):
        plt.subplot(img_num, 2, 2 * idx + 1)
        plt.axis("off")
        plt.imshow(true_imgs[idx])
        plt.subplot(img_num, 2, 2 * idx + 2)
        plt.axis("off")
        plt.imshow(imgs[idx])
    if save:
        out_dir = make_dir(dir_path)
        plt.savefig(out_dir / f"{filename}.png", bbox_inches="tight", dpi=200)
    else:
        plt.show()
    plt.close()


def save_comparison_image(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    output_path: str | Path,
) -> None:
    """Save a side-by-side comparison figure of original and reconstructed images."""
    import matplotlib.pyplot as plt

    orig_np = original.squeeze(0).detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    rec_np = reconstructed.squeeze(0).detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 3))
    plt.subplot(1, 2, 1)
    plt.imshow(orig_np)
    plt.title("Original")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(rec_np)
    plt.title("Reconstructed")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
