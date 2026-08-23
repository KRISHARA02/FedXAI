"""Unit tests for Phase 4 Multimodal Feature Fusion Model."""

import unittest
import torch
import torch.nn as nn

from ml.models.clinical_encoder import ClinicalEncoder
from ml.models.fusion import MultimodalFusionModel
from ml.models.mri_encoder import MRIEncoder
from ml.utils.seed import set_seed


class TestMultimodalFusionModel(unittest.TestCase):
    """Test suite for MultimodalFusionModel."""

    def setUp(self):
        set_seed(42)
        self.batch_size = 2
        self.mri_shape = (1, 16, 16, 16)
        self.clinical_in_features = 7
        self.mri_feature_dim = 64
        self.clinical_feature_dim = 32
        self.num_classes = 3

        self.dummy_mri = torch.randn(self.batch_size, *self.mri_shape)
        self.dummy_clinical = torch.randn(self.batch_size, self.clinical_in_features)
        self.dummy_labels = torch.tensor([0, 2], dtype=torch.long)

    def test_fusion_model_initialization_and_embedding_extraction(self):
        """Test sub-network encoder embedding extractions and concatenation dims."""
        mri_enc = MRIEncoder(
            in_channels=1, channels_list=[8, 16], feature_dim=self.mri_feature_dim
        )
        clinical_enc = ClinicalEncoder(
            in_features=self.clinical_in_features, feature_dim=self.clinical_feature_dim
        )

        model = MultimodalFusionModel(
            mri_encoder=mri_enc,
            clinical_encoder=clinical_enc,
            fusion_hidden_dims=[32],
            num_classes=self.num_classes,
        )

        # 1. Test separate MRI embedding
        mri_emb = model.extract_mri_features(self.dummy_mri)
        self.assertEqual(tuple(mri_emb.shape), (self.batch_size, self.mri_feature_dim))

        # 2. Test separate Clinical embedding
        clinical_emb = model.extract_clinical_features(self.dummy_clinical)
        self.assertEqual(
            tuple(clinical_emb.shape), (self.batch_size, self.clinical_feature_dim)
        )

        # 3. Test fused concatenated embedding
        fused = model.extract_features(self.dummy_mri, self.dummy_clinical)
        expected_fused_dim = self.mri_feature_dim + self.clinical_feature_dim
        self.assertEqual(tuple(fused.shape), (self.batch_size, expected_fused_dim))

    def test_fusion_model_forward_and_predict(self):
        """Test forward pass output logits and prediction method."""
        model = MultimodalFusionModel(
            mri_in_channels=1,
            mri_feature_dim=self.mri_feature_dim,
            clinical_in_features=self.clinical_in_features,
            clinical_feature_dim=self.clinical_feature_dim,
            num_classes=self.num_classes,
        )

        # Forward pass
        logits = model(self.dummy_mri, self.dummy_clinical)
        self.assertEqual(tuple(logits.shape), (self.batch_size, self.num_classes))
        self.assertEqual(logits.dtype, torch.float32)

        # Predict method
        preds, probs = model.predict(self.dummy_mri, self.dummy_clinical)
        self.assertEqual(tuple(preds.shape), (self.batch_size,))
        self.assertEqual(tuple(probs.shape), (self.batch_size, self.num_classes))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_fusion_model_training_step(self):
        """Test gradient backpropagation step on Multimodal Fusion model."""
        model = MultimodalFusionModel(
            mri_in_channels=1,
            mri_feature_dim=self.mri_feature_dim,
            clinical_in_features=self.clinical_in_features,
            clinical_feature_dim=self.clinical_feature_dim,
            num_classes=self.num_classes,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        initial_param = next(model.parameters()).clone()

        optimizer.zero_grad()
        logits = model(self.dummy_mri, self.dummy_clinical)
        loss = criterion(logits, self.dummy_labels)
        self.assertFalse(torch.isnan(loss).item())
        loss.backward()

        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                self.assertFalse(torch.isnan(p.grad).any().item())

        optimizer.step()

        updated_param = next(model.parameters())
        self.assertFalse(torch.equal(initial_param, updated_param))


if __name__ == "__main__":
    unittest.main()
