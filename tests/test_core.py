from __future__ import annotations

import unittest

import torch

from parc_st import PARCST


class PARCSTTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2025)
        self.raw = torch.randn(3, 24, 7, requires_grad=True)

    def test_identity_initialization(self) -> None:
        module = PARCST(num_vars=7, pred_len=24)
        calibrated = module(self.raw, drift_mag=0.3)
        self.assertTrue(torch.allclose(calibrated, self.raw.detach(), atol=2e-6, rtol=1e-6))

    def test_gradient_isolation(self) -> None:
        module = PARCST(num_vars=7, pred_len=24)
        loss = module(self.raw, drift_mag=0.3).square().mean()
        loss.backward()
        self.assertIsNone(self.raw.grad)
        self.assertTrue(any(parameter.grad is not None for parameter in module.parameters()))

    def test_single_branch_shapes(self) -> None:
        spectral = PARCST(7, 24, temporal=False)(self.raw)
        temporal = PARCST(7, 24, spectral=False)(self.raw)
        self.assertEqual(spectral.shape, self.raw.shape)
        self.assertEqual(temporal.shape, self.raw.shape)


if __name__ == "__main__":
    unittest.main()
