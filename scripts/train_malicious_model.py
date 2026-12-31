"""Train the local malicious model excluding the target class."""

from __future__ import annotations

import argparse

from pafs.config import ensure_dirs, load_config
from pafs.federated import train_malicious_model
from pafs.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the non-target malicious model.")
    parser.add_argument("--config", default="configs/cifar100_demo.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg.get("device"))
    out = train_malicious_model(cfg, device)
    print(f"Saved malicious model to: {out}")


if __name__ == "__main__":
    main()
