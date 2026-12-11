"""Behavior checks for the trainable attention replacing uniform pooling."""

import unittest

import torch

from transformers.cross_attention_block import CrossAttentionBlock


class CrossAttentionLearningTests(unittest.TestCase):
    def test_weights_change_when_query_changes(self):
        # Uniform pooling ignores the query, so this test catches that shortcut.
        torch.manual_seed(7)
        block = CrossAttentionBlock(emb_dim=4)
        key_value = torch.tensor(
            [[[1.0, 0.0, -1.0, 0.5],
              [-1.0, 2.0, 0.5, 1.0],
              [0.5, -0.5, 2.0, -1.0]]]
        )
        query_a = torch.tensor([[[2.0, 1.0, -1.0, 0.5]]])
        query_b = torch.tensor([[[-1.0, 0.5, 2.0, -2.0]]])

        _, weights_a = block(query_a, key_value)
        _, weights_b = block(query_b, key_value)

        self.assertGreater((weights_a - weights_b).abs().max().item(), 1e-5)

    def test_two_heads_return_one_weight_per_key(self):
        block = CrossAttentionBlock(emb_dim=4)
        query = torch.zeros(2, 1, 4)
        key_value = torch.zeros(2, 3, 4)

        features, weights = block(query, key_value)

        self.assertEqual(features.shape, (2, 1, 4))
        self.assertEqual(weights.shape, (2, 2, 1, 3))

    def test_masked_key_cannot_change_features(self):
        torch.manual_seed(13)
        block = CrossAttentionBlock(emb_dim=4)
        query = torch.randn(1, 1, 4)
        key_value = torch.randn(1, 3, 4)
        valid = torch.tensor([[True, False, True]])
        changed = key_value.clone()
        changed[0, 1] = 1000.0

        features, weights = block(query, key_value, valid)
        changed_features, changed_weights = block(query, changed, valid)

        torch.testing.assert_close(features, changed_features)
        torch.testing.assert_close(weights, changed_weights)
        torch.testing.assert_close(weights[..., 1], torch.zeros_like(weights[..., 1]))

    def test_key_order_does_not_change_features(self):
        torch.manual_seed(17)
        block = CrossAttentionBlock(emb_dim=4)
        query = torch.randn(1, 1, 4)
        key_value = torch.randn(1, 3, 4)
        valid = torch.tensor([[True, False, True]])
        order = [2, 0, 1]

        features, weights = block(query, key_value, valid)
        reordered_features, reordered_weights = block(
            query, key_value[:, order], valid[:, order]
        )

        torch.testing.assert_close(features, reordered_features)
        torch.testing.assert_close(reordered_weights, weights[..., order])

    def test_empty_and_all_masked_keys_are_finite(self):
        torch.manual_seed(19)
        block = CrossAttentionBlock(emb_dim=4)
        query = torch.randn(2, 1, 4)
        key_value = torch.randn(2, 3, 4)

        for keys, mask in (
            (key_value, torch.zeros(2, 3, dtype=torch.bool)),
            (key_value[:, :0], torch.zeros(2, 0, dtype=torch.bool)),
        ):
            features, weights = block(query, keys, mask)
            self.assertTrue(torch.isfinite(features).all())
            self.assertTrue(torch.isfinite(weights).all())
            torch.testing.assert_close(weights, torch.zeros_like(weights))

    def test_qkv_and_output_projections_receive_gradients(self):
        torch.manual_seed(23)
        block = CrossAttentionBlock(emb_dim=4)
        query = torch.randn(2, 1, 4)
        key_value = torch.randn(2, 3, 4)
        features, weights = block(query, key_value)
        target = torch.tensor([[[1.0, -1.0, 0.25, 0.5]]])

        loss = (features * target).sum() + weights[:, 0, 0, 0].sum()
        loss.backward()

        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            grad = getattr(block, name).weight.grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 1e-9, name)


if __name__ == "__main__":
    unittest.main()
