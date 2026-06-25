from __future__ import annotations

import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch


def get_device(device_name: str | None = None) -> torch.device:
    if device_name is None or device_name == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_state_dict(state: Dict[str, torch.Tensor], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_state_dict(path: str | Path, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)



def setup_seed(seed: int) -> None:
    """Compatibility wrapper for the original project API."""
    set_seed(seed)


def make_dir_if_not_exist(path: str | Path) -> Path:
    """Compatibility wrapper for the original project API."""
    return make_dir(path)


def show_imgs(imgs: torch.Tensor, true_imgs: torch.Tensor, save: bool, dir_path: str | Path, filename: str) -> None:
    """Save or display generated images beside reference images."""
    import matplotlib.pyplot as plt

    imgs = imgs.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1)
    true_imgs = true_imgs.detach().cpu().clamp(0, 1).permute(0, 2, 3, 1)
    img_num = len(imgs)
    plt.figure(figsize=(4, max(2, 2 * img_num)))
    for idx, img in enumerate(true_imgs):
        plt.subplot(img_num, 2, 2 * idx + 1)
        plt.axis("off")
        plt.imshow(img)
    for idx, img in enumerate(imgs):
        plt.subplot(img_num, 2, 2 * idx + 2)
        plt.axis("off")
        plt.imshow(img)
    if save:
        out_dir = make_dir(dir_path)
        plt.savefig(out_dir / f"{filename}.png", bbox_inches="tight", dpi=200)
    else:
        plt.show()
    plt.close()
