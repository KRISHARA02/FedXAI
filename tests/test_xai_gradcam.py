"""Unit tests for 3D Grad-CAM implementation in FedXAI Phase 7."""

import unittest
import numpy as np
import torch

from ml.explainability.gradcam_3d import GradCAM3D
from ml.models import MultimodalFusionModel


class TestGradCAM3D(unittest.TestCase):
    """Test suite for 3D Grad-CAM generator."""

    def test_gradcam_3d_heatmap_generation_and_rendering(self):
        """Verify 3D Grad-CAM outputs valid normalized 3D heatmap and base64 slice images."""
        model = MultimodalFusionModel(
            mri_in_channels=1,
            mri_feature_dim=128,
            clinical_in_features=7,
            clinical_feature_dim=32,
            fusion_hidden_dims=[64, 32],
            num_classes=3,
        )

        gradcam = GradCAM3D(model)

        mri = torch.randn(1, 1, 32, 32, 32)
        clinical = torch.randn(1, 7)

        heatmap, target_class, confidence = gradcam.generate_heatmap(
            mri_tensor=mri, clinical_tensor=clinical
        )

        self.assertEqual(heatmap.shape, (32, 32, 32))
        self.assertTrue(np.all(np.isfinite(heatmap)))
        self.assertGreaterEqual(np.min(heatmap), 0.0)
        self.assertLessEqual(np.max(heatmap), 1.0)
        self.assertIn(target_class, [0, 1, 2])

        # Test rendering slices with detached tensor
        mri_np = mri[0, 0].detach().numpy()
        slice_images = gradcam.render_slices_base64(mri_np, heatmap)

        self.assertIn("axial", slice_images)
        self.assertIn("sagittal", slice_images)
        self.assertIn("coronal", slice_images)
        self.assertTrue(slice_images["axial"].startswith("data:image/png;base64,"))


if __name__ == "__main__":
    unittest.main()
