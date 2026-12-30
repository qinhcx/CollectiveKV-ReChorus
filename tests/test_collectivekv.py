# -*- coding: UTF-8 -*-
"""Lightweight unit tests for the ReChorus CollectiveKV attention layer."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ReChorus-master" / "src"))

from models.sequential.CollectiveKV import CollectiveKVMultiHeadAttention  # noqa: E402
from scripts.cache_accounting import accounting  # noqa: E402


class TestCollectiveKV(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.attn = CollectiveKVMultiHeadAttention(
            d_model=64, n_heads=1, user_kv_dim=1, pool_size=32,
            share_k=True, share_v=True,
        )

    def test_forward_shapes_and_router_stats(self):
        self.attn.train()
        x = torch.randn(2, 5, 64, requires_grad=True)
        valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        mask = torch.tril(torch.ones(1, 1, 5, 5))
        out, stats = self.attn(x, mask, valid)
        self.assertEqual(tuple(out.shape), (2, 5, 64))
        self.assertEqual(len(stats), 2)  # one router for K, one for V
        for peak_sum, balance, count in stats:
            self.assertGreaterEqual(float(peak_sum), 0.0)
            self.assertGreaterEqual(float(balance), -1e-6)
            self.assertEqual(int(count), 8)

    def test_routing_gradient_reaches_router_and_pool(self):
        self.attn.train()
        x = torch.randn(3, 4, 64)
        valid = torch.ones(3, 4)
        mask = torch.tril(torch.ones(1, 1, 4, 4))
        out, stats = self.attn(x, mask, valid)
        aux = sum(p + b for p, b, _ in stats)
        (out.square().mean() + 0.01 * aux).backward()
        for name in ["k_router.weight", "v_router.weight", "k_pool", "v_pool",
                     "k_u_linear.weight", "v_u_linear.weight", "q_linear.weight"]:
            p = self.attn.get_parameter(name)
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().sum()), 0.0, name)

    def test_eval_is_ungated_and_has_no_aux_stats(self):
        self.attn.eval()
        x = torch.randn(2, 5, 64)
        mask = torch.tril(torch.ones(1, 1, 5, 5))
        out, stats = self.attn(x, mask, None)
        self.assertEqual(stats, [])
        # No parameter or buffer is changed by switching from train to eval
        # forward, and eval output is deterministic for identical inputs.
        out2, _ = self.attn(x, mask, None)
        self.assertTrue(torch.allclose(out, out2))

    def test_cache_accounting(self):
        v = accounting(d_model=64, n_heads=1, user_kv_dim=1, pool_size=1024)
        self.assertEqual(v["original_bits_per_token"], 4096)
        self.assertEqual(v["compressed_bits_per_token"], 84)  # 64 + 2*10 index bits
        self.assertAlmostEqual(v["compression_rate_bitpacked"], 84 / 4096)
        self.assertEqual(v["compressed_bits_per_token_uint16_index"], 96)


if __name__ == "__main__":
    unittest.main()
