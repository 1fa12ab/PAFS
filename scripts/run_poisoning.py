"""Run poisoning rounds under none, Multi-Krum, or Fang aggregation."""

from __future__ import annotations

import argparse

from pafs.config import ensure_dirs, load_config
from pafs.federated import run_poisoning
from pafs.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run federated poisoning rounds.")
    parser.add_argument("--config", default="configs/cifar100_demo.yaml")
    parser.add_argument("--defense", default="none", choices=["none", "multikrum", "fang"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg.get("device"))
    old_path, new_path = run_poisoning(cfg, device, defense=args.defense)
    print(f"Initial model: {old_path}")
    print(f"Poisoned model: {new_path}")


if __name__ == "__main__":
    main()
