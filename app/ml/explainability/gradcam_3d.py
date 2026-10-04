"""3D Grad-CAM implementation for MRI neuroimaging models in FedXAI Phase 7."""

import base64
import io
from typing import Dict, Tuple, Optional, Any
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM3D:
    """3D Gradient-weighted Class Activation Mapping (Grad-CAM) for 3D Convolutional Encoders."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.model.eval()

        # Identify target 3D Conv layer dynamically if not provided
        if target_layer is None:
            target_layer = self._find_last_conv_layer(self.model)

        if target_layer is None:
            raise ValueError("GradCAM3D failed: Could not locate a 3D Conv layer in target model.")

        self.target_layer = target_layer
        self.target_layer_name = str(target_layer)

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        # Register forward and backward hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _find_last_conv_layer(self, module: nn.Module) -> Optional[nn.Module]:
        """Traverse model to locate the last 3D Conv layer."""
        last_conv = None
        for name, sub_module in module.named_modules():
            if isinstance(sub_module, (nn.Conv3d, nn.BatchNorm3d)):
                if isinstance(sub_module, nn.Conv3d):
                    last_conv = sub_module
        return last_conv

    def _forward_hook(self, module: nn.Module, input: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(self, module: nn.Module, grad_input: Tuple[torch.Tensor, ...], grad_output: Tuple[torch.Tensor, ...]) -> None:
        self.gradients = grad_output[0].detach()

    def generate_heatmap(
        self,
        mri_tensor: torch.Tensor,
        clinical_tensor: Optional[torch.Tensor] = None,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Generate normalized 3D Grad-CAM heatmap tensor (D, H, W).

        Args:
            mri_tensor: Input 3D MRI volume tensor shape (1, 1, D, H, W).
            clinical_tensor: Optional clinical tensor for multimodal models.
            target_class: Target class index to explain (if None, uses predicted class).

        Returns:
            Tuple containing (3D heatmap numpy array, target_class_idx, prediction_prob).
        """
        mri_tensor = mri_tensor.requires_grad_(True)
        self.model.zero_grad()

        # Forward pass
        if clinical_tensor is not None:
            logits = self.model(mri_tensor, clinical_tensor)
        else:
            logits = self.model(mri_tensor)

        probs = F.softmax(logits, dim=-1)

        if target_class is None:
            target_class = int(torch.argmax(probs, dim=-1).item())

        score = logits[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM3D failed: Activations or gradients were not captured by hooks.")

        # Compute channel weights alpha_k
        gradients = self.gradients[0]  # (C, D', H', W')
        activations = self.activations[0]  # (C, D', H', W')

        weights = torch.mean(gradients, dim=(1, 2, 3), keepdim=True)  # (C, 1, 1, 1)

        # Weighted combination of activation channels
        cam = torch.sum(weights * activations, dim=0)  # (D', H', W')
        cam = F.relu(cam)

        # Interpolate back to original 3D MRI input dimensions
        target_shape = mri_tensor.shape[2:]  # (D, H, W)
        cam_4d = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, D', H', W')
        cam_upsampled = F.interpolate(cam_4d, size=target_shape, mode="trilinear", align_corners=False)
        cam_numpy = cam_upsampled.squeeze().cpu().numpy()

        # Sanity check: Handle zero/constant gradients
        cam_max = np.max(cam_numpy)
        cam_min = np.min(cam_numpy)
        if cam_max > cam_min:
            cam_normalized = (cam_numpy - cam_min) / (cam_max - cam_min)
        else:
            cam_normalized = np.zeros_like(cam_numpy)

        # Ensure finite non-NaN heatmap values
        cam_normalized = np.nan_to_num(cam_normalized, nan=0.0)

        pred_prob = float(probs[0, target_class].item())

        return cam_normalized, target_class, pred_prob

    def render_slices_base64(self, mri_numpy: np.ndarray, heatmap_numpy: np.ndarray) -> Dict[str, str]:
        """Render Axial, Sagittal, and Coronal 2D slice overlays as base64 PNG images."""
        if mri_numpy.ndim == 4:
            mri_numpy = mri_numpy[0]  # Remove channel dim -> (D, H, W)

        D, H, W = mri_numpy.shape
        slices = {
            "axial": (D // 2, mri_numpy[D // 2, :, :], heatmap_numpy[D // 2, :, :]),
            "sagittal": (W // 2, mri_numpy[:, :, W // 2], heatmap_numpy[:, :, W // 2]),
            "coronal": (H // 2, mri_numpy[:, H // 2, :], heatmap_numpy[:, H // 2, :]),
        }

        rendered_images = {}

        for view_name, (_, mri_slice, heat_slice) in slices.items():
            fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
            ax.imshow(mri_slice, cmap="gray", origin="lower")
            ax.imshow(heat_slice, cmap="jet", alpha=0.45, origin="lower")
            ax.axis("off")
            plt.tight_layout(pad=0)

            buf = io.BytesIO()
            plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, facecolor="black")
            plt.close(fig)

            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode("utf-8")
            rendered_images[view_name] = f"data:image/png;base64,{img_b64}"

        return rendered_images
