"""Figure 6 data-flow checks for the teaching extractor interface."""

import unittest

import torch

from extractors import HierarchicalFeatureExtractor


class ThreeStageExtractorTests(unittest.TestCase):
    def test_stage_two_features_use_visible_neighbors(self):
        # The flat baseline's first D features ignore neighbors entirely.
        torch.manual_seed(29)
        model = HierarchicalFeatureExtractor(emb_dim=8)
        own = torch.tensor([[0.6, 0.5, 0.5, 0.2]])
        poi = torch.tensor(
            [[[0.2, 0.2, 0.1, 0.0],
              [0.8, 0.8, 0.3, 0.0],
              [0.3, 0.7, 0.5, 0.0]]]
        )
        neighbors = torch.tensor(
            [[[0.1, 0.1, 0.14, 0.8, 1.0],
              [-0.2, 0.1, 0.22, 0.5, 1.0]]]
        )
        changed = neighbors.clone()
        changed[0, 0, :4] += torch.tensor([0.7, -0.5, 0.2, -0.4])

        stage_two = model(own, poi, neighbors)[:, 4:12]
        changed_stage_two = model(own, poi, changed)[:, 4:12]

        self.assertGreater((stage_two - changed_stage_two).abs().max().item(), 1e-6)

    def test_poi_and_neighbor_order_do_not_change_features(self):
        torch.manual_seed(31)
        model = HierarchicalFeatureExtractor(emb_dim=8)
        own = torch.randn(2, 4)
        poi = torch.randn(2, 4, 4)
        neighbors = torch.randn(2, 3, 5)
        neighbors[..., 4] = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])

        features = model(own, poi, neighbors)
        reordered = model(own, poi[:, [3, 1, 0, 2]], neighbors[:, [2, 0, 1]])

        torch.testing.assert_close(features, reordered)

    def test_masked_neighbor_values_do_not_change_features(self):
        torch.manual_seed(33)
        model = HierarchicalFeatureExtractor(emb_dim=8)
        own = torch.randn(1, 4)
        poi = torch.randn(1, 3, 4)
        neighbors = torch.randn(1, 2, 5)
        neighbors[..., 4] = torch.tensor([[1.0, 0.0]])
        changed = neighbors.clone()
        changed[0, 1, :4] = 1000.0

        torch.testing.assert_close(
            model(own, poi, neighbors), model(own, poi, changed)
        )

    def test_variable_entity_counts_and_no_visible_neighbor(self):
        torch.manual_seed(35)
        model = HierarchicalFeatureExtractor(emb_dim=8)
        for batch, poi_count, neighbor_count in ((2, 3, 0), (4, 9, 3)):
            own = torch.randn(batch, 4)
            poi = torch.randn(batch, poi_count, 4)
            neighbors = torch.randn(batch, neighbor_count, 5)
            neighbors[..., 4] = 0.0

            features = model(own, poi, neighbors)

            self.assertEqual(features.shape, (batch, 20))
            self.assertTrue(torch.isfinite(features).all())

    def test_each_stage_qkv_and_output_projections_receive_gradients(self):
        torch.manual_seed(37)
        model = HierarchicalFeatureExtractor(emb_dim=8)
        own = torch.randn(2, 4)
        poi = torch.randn(2, 5, 4)
        neighbors = torch.randn(2, 3, 5)
        neighbors[..., 4] = 1.0

        features = model(own, poi, neighbors)
        loss = (features[:, 4:] * torch.randn_like(features[:, 4:])).sum()
        loss.backward()

        for stage_name in ("stage1", "stage2", "stage3"):
            stage = getattr(model, stage_name)
            for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
                grad = getattr(stage, projection).weight.grad
                label = f"{stage_name}.{projection}"
                self.assertIsNotNone(grad, label)
                self.assertTrue(torch.isfinite(grad).all(), label)
                self.assertGreater(grad.abs().sum().item(), 1e-9, label)

    def test_mean_pooling_baseline_remains_available(self):
        from extractors import MeanPoolingFeatureExtractor

        model = MeanPoolingFeatureExtractor(emb_dim=8)
        own = torch.zeros(2, 4)
        poi = torch.zeros(2, 3, 4)
        neighbors = torch.zeros(2, 1, 5)

        self.assertEqual(model(own, poi, neighbors).shape, (2, 20))


if __name__ == "__main__":
    unittest.main()
