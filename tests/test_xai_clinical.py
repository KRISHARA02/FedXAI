"""Unit tests for clinical feature attributions in FedXAI Phase 7."""

import unittest
import torch

from ml.explainability.clinical_shap import ClinicalExplainer
from ml.models import MultimodalFusionModel


class TestClinicalExplainer(unittest.TestCase):
    """Test suite for ClinicalExplainer feature attribution."""

    def test_clinical_explainer_feature_attributions(self):
        """Verify ClinicalExplainer returns valid feature contribution list."""
        model = MultimodalFusionModel(
            mri_in_channels=1,
            mri_feature_dim=128,
            clinical_in_features=7,
            clinical_feature_dim=32,
            fusion_hidden_dims=[64, 32],
            num_classes=3,
        )

        explainer = ClinicalExplainer(model)

        mri = torch.randn(1, 1, 32, 32, 32)
        clinical = torch.randn(1, 7)

        attributions = explainer.explain_sample(clinical_tensor=clinical, mri_tensor=mri)

        self.assertEqual(len(attributions), 7)

        for feat in attributions:
            self.assertIn("feature", feat)
            self.assertIn("value", feat)
            self.assertIn("importance", feat)
            self.assertIn(feat["direction"], ["positive", "negative"])
            self.assertFalse(torch.isnan(torch.tensor(feat["importance"])))


if __name__ == "__main__":
    unittest.main()
