"""Small deterministic checks for the SitePairNet architecture and metrics."""

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment" / "src"))
from ubipred.site_pair_network import SitePairNetwork  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "run_site_pair_hcksaap", ROOT / "experiment/scripts/run_site_pair_hcksaap.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class SitePairTests(unittest.TestCase):
    def test_forward_backward_and_matched_parameterization(self):
        lookup = torch.rand(21, 31)
        lookup[20] = 0
        tokens = torch.randint(0, 20, (4, 49))
        tokens[:, 24] = 11
        pair = SitePairNetwork(lookup, mode="pair", hidden=32, pair_dim=16)
        unary = SitePairNetwork(lookup, mode="unary", hidden=32, pair_dim=16)
        self.assertEqual(sum(p.numel() for p in pair.parameters()),
                         sum(p.numel() for p in unary.parameters()))
        for model in (pair, unary):
            output = model(tokens)
            self.assertEqual(tuple(output.shape), (4,))
            self.assertTrue(torch.isfinite(output).all())
            output.sum().backward()
            self.assertIsNotNone(model.pair_left.weight.grad)
            self.assertTrue(torch.isfinite(model.pair_left.weight.grad).all())

    def test_center_validation(self):
        model = SitePairNetwork(torch.zeros(21, 31), hidden=32, pair_dim=16)
        tokens = torch.zeros((2, 49), dtype=torch.long)
        with self.assertRaises(ValueError):
            model(tokens)

    def test_metrics(self):
        perfect = runner.metrics(np.array([0, 0, 1, 1]),
                                 np.array([0.1, 0.2, 0.8, 0.9]))
        self.assertAlmostEqual(perfect["mcc"], 1.0)
        self.assertAlmostEqual(perfect["auroc"], 1.0)
        self.assertAlmostEqual(perfect["auprc"], 1.0)
        ties = runner.metrics(np.array([0, 0, 1, 1]), np.array([0.5] * 4))
        self.assertAlmostEqual(ties["mcc"], 0.0)
        self.assertAlmostEqual(ties["auroc"], 0.5)
        self.assertAlmostEqual(ties["auprc"], 0.5)


if __name__ == "__main__":
    unittest.main()
