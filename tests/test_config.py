"""Unit tests for YAML configuration loading and schema validation."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pafs.config import get_hff_weights, load_config, resolve_generator_init_source, validate_config


class TestConfigValidation(unittest.TestCase):
    def test_all_shipped_configs_are_valid(self) -> None:
        config_dir = ROOT / "configs"
        yaml_files = sorted(config_dir.glob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 4)
        for path in yaml_files:
            with self.subTest(config=path.name):
                cfg = load_config(path)
                weights = get_hff_weights(cfg)
                self.assertEqual(weights, (5.0, 5.0, 5.0, 5.0, 1.0))

    def test_rejects_wrong_hff_weight_count(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_demo.yaml")
        bad = copy.deepcopy(cfg)
        bad["generator"].pop("hff_weights", None)
        bad["generator"]["hff_stage_weights"] = [5.0, 5.0, 1.0]
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_rejects_mismatched_hff_dict_and_list(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_demo.yaml")
        bad = copy.deepcopy(cfg)
        bad["generator"]["hff_weights"]["w5"] = 2.0
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_rejects_invalid_malicious_ratio(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_demo.yaml")
        bad = copy.deepcopy(cfg)
        bad["federated"]["malicious_ratio"] = 1.5
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_rejects_non_int_seed(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_demo.yaml")
        bad = copy.deepcopy(cfg)
        bad["seed"] = "42"
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_rejects_pretrained_init_source_without_path(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_paper.yaml")
        bad = copy.deepcopy(cfg)
        bad["generator"]["pretrained_path"] = None
        bad["generator"]["init_source"] = "pretrained_ref21"
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_rejects_random_init_source_with_pretrained_path(self) -> None:
        cfg = load_config(ROOT / "configs/cifar100_paper.yaml")
        bad = copy.deepcopy(cfg)
        bad["generator"]["pretrained_path"] = "./checkpoints/ref21.pth"
        bad["generator"]["init_source"] = "random"
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_auto_init_source_resolves_truthfully(self) -> None:
        cfg = load_config(ROOT / "configs/generator_hff_imagenet.yaml")
        self.assertEqual(resolve_generator_init_source(cfg), ("random", None))
        with_path = copy.deepcopy(cfg)
        with_path["generator"]["pretrained_path"] = "./checkpoints/ref21.pth"
        self.assertEqual(
            resolve_generator_init_source(with_path),
            ("pretrained", "./checkpoints/ref21.pth"),
        )


if __name__ == "__main__":
    unittest.main()
