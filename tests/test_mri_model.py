"""Unit tests for Phase 2 MRI Deep Learning Model components."""

import unittest
import torch
import torch.nn as nn
from ml.models.mri_classifier import MRIClassifier, MRINetwork
from ml.models.mri_encoder import MRIEncoder
from ml.utils.seed import set_seed


class TestMRIModel(unittest.TestCase):
    """Test suite for 3D MRI Encoder, Classifier, and MRINetwork."""

    def setUp(self):
        set_seed(42)
        self.batch_size = 2
        self.in_channels = 1
        self.spatial_shape = (16, 16, 16)
        self.feature_dim = 64
        self.num_classes = 3

        self.dummy_mri = torch.randn(self.batch_size, self.in_channels, *self.spatial_shape)
        self.dummy_labels = torch.tensor([0, 2], dtype=torch.long)

    def test_mri_encoder_initialization_and_forward(self):
        encoder = MRIEncoder(
            in_channels=self.in_channels,
            channels_list=[8, 16, 32],
            feature_dim=self.feature_dim,
            dropout=0.1,
        )

        embedding = encoder(self.dummy_mri)
        self.assertEqual(tuple(embedding.shape), (self.batch_size, self.feature_dim))
        self.assertEqual(embedding.dtype, torch.float32)

        encoder.eval()
        with torch.no_grad():
            embedding = encoder(self.dummy_mri)
            extracted = encoder.extract_features(self.dummy_mri)
            self.assertTrue(torch.equal(embedding, extracted))

    def test_mri_classifier_forward(self):
        classifier = MRIClassifier(feature_dim=self.feature_dim, num_classes=self.num_classes, dropout=0.1)
        dummy_embedding = torch.randn(self.batch_size, self.feature_dim)

        logits = classifier(dummy_embedding)
        self.assertEqual(tuple(logits.shape), (self.batch_size, self.num_classes))
        self.assertEqual(logits.dtype, torch.float32)

    def test_mri_network_end_to_end(self):
        net = MRINetwork(
            in_channels=self.in_channels,
            feature_dim=self.feature_dim,
            num_classes=self.num_classes,
        )

        logits = net(self.dummy_mri)
        self.assertEqual(tuple(logits.shape), (self.batch_size, self.num_classes))

        embedding = net.extract_features(self.dummy_mri)
        self.assertEqual(tuple(embedding.shape), (self.batch_size, self.feature_dim))

    def test_mri_network_training_step(self):
        net = MRINetwork(
            in_channels=self.in_channels,
            feature_dim=self.feature_dim,
            num_classes=self.num_classes,
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        initial_param = next(net.parameters()).clone()

        optimizer.zero_grad()
        logits = net(self.dummy_mri)
        loss = criterion(logits, self.dummy_labels)
        self.assertFalse(torch.isnan(loss).item())
        loss.backward()

        for p in net.parameters():
            if p.requires_grad and p.grad is not None:
                self.assertFalse(torch.isnan(p.grad).any().item())

        optimizer.step()

        updated_param = next(net.parameters())
        self.assertFalse(torch.equal(initial_param, updated_param))


if __name__ == "__main__":
    unittest.main()
