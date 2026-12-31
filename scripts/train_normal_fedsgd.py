"""Run normal FedSGD training for the global classifier."""

from __future__ import annotations

import argparse

from pafs.config import ensure_dirs, load_config
from pafs.federated import train_normal_fedsgd
from pafs.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the normal FedSGD global model.")
    parser.add_argument("--config", default="configs/cifar100_demo.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg.get("device"))
    out = train_normal_fedsgd(cfg, device)
    print(f"Saved normal global model to: {out}")


if __name__ == "__main__":
    main()
