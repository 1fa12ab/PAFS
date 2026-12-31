"""Run analytical feature separation and one-pass image reconstruction."""

from __future__ import annotations

import argparse

from pafs.config import ensure_dirs, load_config
from pafs.reconstruction import reconstruct_one_target
from pafs.utils import get_device, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct a target-class image from FC gradients.")
    parser.add_argument("--config", default="configs/cifar100_demo.yaml")
    parser.add_argument("--defense", default="none", choices=["none", "multikrum", "fang"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg.get("device"))
    out_dir = reconstruct_one_target(cfg, device, defense=args.defense)
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
