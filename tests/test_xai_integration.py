"""Integration test for MultimodalXAIExplainer with real global checkpoints."""

import os
import unittest
import torch

from ml.explainability.multimodal_explainer import MultimodalXAIExplainer
from ml.federated.coordinator import FederatedCoordinator


class TestMultimodalXAIIntegration(unittest.TestCase):
    """Integration test suite for MultimodalXAIExplainer."""

    @classmethod
    def setUpClass(cls):
        """Run a 3-client, 1-round FL simulation to generate a global checkpoint."""
        cls.save_dir = "experiments/test_xai_sim"
        coordinator = FederatedCoordinator(
            num_clients=3,
            clients_per_round=3,
            num_rounds=1,
            local_epochs=1,
            save_dir=cls.save_dir,
            seed=42,
        )
        coordinator.run_federated_simulation()
        cls.ckpt_path = os.path.join(cls.save_dir, "checkpoints", "global_round_001.pt")

    def test_multimodal_xai_explainer_full_pipeline(self):
        """Verify MultimodalXAIExplainer generates prediction, 3D Grad-CAM, SHAP, and modality shares."""
        self.assertTrue(os.path.exists(self.ckpt_path))

        explainer = MultimodalXAIExplainer(checkpoint_path=self.ckpt_path)

        mri = torch.randn(1, 1, 32, 32, 32)
        clinical = torch.randn(1, 7)

        report = explainer.explain_sample(mri_tensor=mri, clinical_tensor=clinical)

        # Assert prediction report structure
        self.assertIn("prediction", report)
        self.assertIn("confidence", report["prediction"])
        self.assertIn("class_name", report["prediction"])

        # Assert Model Info
        self.assertEqual(report["model_info"]["model_type"], "global_federated")
        self.assertEqual(report["model_info"]["federated_round"], 1)

        # Assert 3D Grad-CAM
        self.assertIn("imaging_explanation", report)
        self.assertIn("axial", report["imaging_explanation"]["slice_images"])

        # Assert Clinical SHAP
        self.assertIn("clinical_explanation", report)
        self.assertEqual(len(report["clinical_explanation"]["features"]), 7)

        # Assert Modality Ablation
        self.assertIn("multimodal_explanation", report)
        mri_pct = report["multimodal_explanation"]["contributions"]["mri_percentage"]
        clin_pct = report["multimodal_explanation"]["contributions"]["clinical_percentage"]
        self.assertAlmostEqual(mri_pct + clin_pct, 100.0, places=1)


if __name__ == "__main__":
    unittest.main()
