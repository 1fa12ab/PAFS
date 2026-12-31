"""Numerical equivalence tests for Eq. (23) five-stage HFF loss and weight naming."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestHFFMathematicalEquivalence(unittest.TestCase):
    def test_scalar_hff_equivalence_with_legacy_expression(self) -> None:
        """Verify unified Eq. (23) matches legacy alpha=0.01, eta=0.05, beta=0.0."""
        rng = np.random.default_rng(2026)
        for _ in range(20):
            pixel_mse = float(rng.uniform(0.01, 2.0))
            l1, l2, l3, l4, l5 = [float(x) for x in rng.uniform(0.001, 5.0, size=5)]

            # Historical expression: pixel + alpha * L_layer4 + eta * sum(L_maxpool..L_layer3) + beta * TV
            alpha = 0.01
            eta = 0.05
            beta = 0.0
            tv_val = float(rng.uniform(0.0, 1.0))
            legacy_total = pixel_mse + alpha * l5 + eta * (l1 + l2 + l3 + l4) + beta * tv_val

            # Unified Eq. (23) expression: pixel + lambda_h * (w1*L1 + w2*L2 + w3*L3 + w4*L4 + w5*L5)
            lambda_h = 0.01
            w1, w2, w3, w4, w5 = 5.0, 5.0, 5.0, 5.0, 1.0
            unified_total = pixel_mse + lambda_h * (w1 * l1 + w2 * l2 + w3 * l3 + w4 * l4 + w5 * l5)

            self.assertTrue(
                math.isclose(legacy_total, unified_total, rel_tol=1e-12, abs_tol=1e-12),
                f"Mismatch: legacy={legacy_total}, unified={unified_total}",
            )

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
    def test_torch_hff_loss_and_checkpoint_key_compatibility(self) -> None:
        from pafs.generator import (
            Generator,
            adapt_generator_state_dict,
            compute_hff_loss,
        )

        torch.manual_seed(0)
        reconstructed = torch.rand(2, 3, 16, 16)
        target = torch.rand(2, 3, 16, 16)
        rec_feats = [torch.rand(2, 4, 8, 8) for _ in range(5)]
        real_feats = [torch.rand(2, 4, 8, 8) for _ in range(5)]

        total, comp = compute_hff_loss(
            reconstructed,
            target,
            rec_feats,
            real_feats,
            lambda_h=0.01,
            w1=5.0,
            w2=5.0,
            w3=5.0,
            w4=5.0,
            w5=1.0,
        )
        criterion = torch.nn.MSELoss()
        legacy = (
            criterion(reconstructed, target)
            + 0.01 * criterion(rec_feats[4], real_feats[4])
            + 0.05 * sum(criterion(r, g) for r, g in zip(rec_feats[:4], real_feats[:4]))
        )
        self.assertTrue(torch.allclose(total, legacy, atol=1e-6))
        self.assertAlmostEqual(comp["total_loss"], float(legacy.item()), places=6)

        # Verify legacy 'net.*' keys adapt cleanly to 'conv.*'
        gen = Generator()
        native_sd = gen.state_dict()
        self.assertTrue(any(k.startswith("conv.") for k in native_sd))
        legacy_net_sd = {k.replace("conv.", "net.", 1): v for k, v in native_sd.items()}
        adapted = adapt_generator_state_dict(legacy_net_sd)
        gen.load_state_dict(adapted, strict=True)


if __name__ == "__main__":
    unittest.main()
