"""Unit tests for Phase 3 Clinical/Cognitive Model components."""

import unittest
import torch
import torch.nn as nn
from ml.models.clinical_classifier import ClinicalClassifier, ClinicalNetwork
from ml.models.clinical_encoder import ClinicalEncoder
from ml.utils.seed import set_seed


class TestClinicalModel(unittest.TestCase):
    """Test suite for Tabular Clinical Encoder, Classifier, and ClinicalNetwork."""

    def setUp(self):
        set_seed(42)
        self.batch_size = 4
        self.in_features = 7
        self.feature_dim = 32
        self.num_classes = 3

        self.dummy_clinical = torch.randn(self.batch_size, self.in_features)
        self.dummy_labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    def test_clinical_encoder_initialization_and_forward(self):
        encoder = ClinicalEncoder(
            in_features=self.in_features,
            hidden_dims=[64, 32],
            feature_dim=self.feature_dim,
            dropout=0.1,
        )

        embedding = encoder(self.dummy_clinical)
        self.assertEqual(tuple(embedding.shape), (self.batch_size, self.feature_dim))
        self.assertEqual(embedding.dtype, torch.float32)

        encoder.eval()
        with torch.no_grad():
            embedding = encoder(self.dummy_clinical)
            extracted = encoder.extract_features(self.dummy_clinical)
            self.assertTrue(torch.equal(embedding, extracted))

    def test_clinical_classifier_forward(self):
        classifier = ClinicalClassifier(feature_dim=self.feature_dim, num_classes=self.num_classes, dropout=0.1)
        dummy_embedding = torch.randn(self.batch_size, self.feature_dim)

        logits = classifier(dummy_embedding)
        self.assertEqual(tuple(logits.shape), (self.batch_size, self.num_classes))
        self.assertEqual(logits.dtype, torch.float32)

    def test_clinical_network_end_to_end(self):
        net = ClinicalNetwork(
            in_features=self.in_features,
            feature_dim=self.feature_dim,
            num_classes=self.num_classes,
        )

        logits = net(self.dummy_clinical)
        self.assertEqual(tuple(logits.shape), (self.batch_size, self.num_classes))

        embedding = net.extract_features(self.dummy_clinical)
        self.assertEqual(tuple(embedding.shape), (self.batch_size, self.feature_dim))

    def test_clinical_network_training_step(self):
        net = ClinicalNetwork(
            in_features=self.in_features,
            feature_dim=self.feature_dim,
            num_classes=self.num_classes,
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        initial_param = next(net.parameters()).clone()

        optimizer.zero_grad()
        logits = net(self.dummy_clinical)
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
