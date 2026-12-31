"""Repository hygiene, syntax, documentation, and missing-weight guard tests."""

from __future__ import annotations

import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestRepositoryIntegrity(unittest.TestCase):
    def test_required_top_level_files_exist(self) -> None:
        required = [
            "README.md",
            "RESEARCH_USE_ONLY.md",
            "pyproject.toml",
            "requirements.txt",
            ".gitignore",
        ]
        for rel in required:
            self.assertTrue((ROOT / rel).is_file(), f"Missing required file: {rel}")

    def test_all_python_files_compile(self) -> None:
        py_files = sorted(ROOT.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        for py_file in py_files:
            with self.subTest(file=str(py_file.relative_to(ROOT))):
                py_compile.compile(str(py_file), doraise=True)

    def test_no_personal_absolute_paths_or_weights(self) -> None:
        import re

        forbidden_patterns = [
            re.compile(r"/(?:data_disk|home|Users|root)/[A-Za-z0-9._-]+"),
            re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+"),
        ]
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            self.assertNotIn(path.suffix.lower(), {".pth", ".pt", ".npy"}, f"Unexpected artifact: {path}")
            if path.suffix.lower() in {".py", ".yaml", ".yml", ".md", ".toml", ".txt"}:
                content = path.read_text(encoding="utf-8", errors="ignore")
                for pattern in forbidden_patterns:
                    match = pattern.search(content)
                    self.assertIsNone(
                        match,
                        f"Personal absolute path {match.group(0) if match else ''!r} "
                        f"found in {path.relative_to(ROOT)}",
                    )

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
    def test_missing_generator_checkpoint_raises(self) -> None:
        from pafs.config import load_config
        from pafs.reconstruction import resolve_generator_checkpoint

        cfg = load_config(ROOT / "configs/cifar100_demo.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            cfg["paths"]["checkpoint_dir"] = tmp
            cfg["generator"]["checkpoint_path"] = str(Path(tmp) / "missing.pth")
            cfg["generator"]["pretrained_path"] = None
            cfg["reconstruction"]["allow_random_generator"] = False
            with self.assertRaises(FileNotFoundError):
                resolve_generator_checkpoint(cfg)


if __name__ == "__main__":
    unittest.main()
