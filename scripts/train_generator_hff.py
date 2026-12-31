"""Train the HFF-guided feature-to-image generator."""

from __future__ import annotations

import argparse
from pathlib import Path

from pafs.config import ensure_dirs, load_config
from pafs.generator import train_generator_hff
from pafs.models import load_resnet50_frozen
from pafs.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the HFF-guided PAFS generator.")
    parser.add_argument("--config", default="configs/cifar100_demo.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg.get("device"))
    backbone = load_resnet50_frozen(int(cfg["model"]["num_classes"]), device)
    default_out = Path(cfg["paths"]["checkpoint_dir"]) / "generator_hff.pth"
    out = Path(cfg["generator"].get("checkpoint_path") or default_out)
    path = train_generator_hff(cfg, backbone, device, out)
    print(f"Saved generator to: {path}")


if __name__ == "__main__":
    main()
