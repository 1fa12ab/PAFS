"""Validate one or more PAFS YAML configuration files."""

from __future__ import annotations

import argparse
from pathlib import Path

from pafs.config import get_hff_weights, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate PAFS YAML configuration files.")
    parser.add_argument(
        "--config",
        nargs="+",
        default=["configs/cifar100_demo.yaml"],
        help="Path(s) to YAML configuration file(s).",
    )
    args = parser.parse_args()
    for cfg_path in args.config:
        cfg = load_config(Path(cfg_path))
        w = get_hff_weights(cfg)
        lambda_h = float(cfg["generator"].get("lambda_h", 0.01))
        print(
            f"[OK] {cfg_path} | dataset={cfg.get('dataset', {}).get('name', 'cifar100')} "
            f"| lambda_h={lambda_h} | weights(w1..w5)={w}"
        )


if __name__ == "__main__":
    main()
