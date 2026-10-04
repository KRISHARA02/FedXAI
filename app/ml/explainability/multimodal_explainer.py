"""Multimodal XAI Explainer unifying 3D Grad-CAM, SHAP feature attributions, and Modality Ablation for FedXAI Phase 7."""

import os
from typing import Dict, Any, Optional
import numpy as np
import torch

from ml.config import load_config
from ml.explainability.clinical_shap import ClinicalExplainer
from ml.explainability.gradcam_3d import GradCAM3D
from ml.models import MultimodalFusionModel
from ml.utils.logger import setup_logger


class MultimodalXAIExplainer:
    """Unified Explainable AI Orchestrator for FedXAI Global Models."""

    def __init__(self, checkpoint_path: str, device: str = "auto") -> None:
        self.checkpoint_path = checkpoint_path
        self.device = "cuda" if torch.cuda.is_available() and device != "cpu" else "cpu"
        self.logger = setup_logger("MultimodalXAIExplainer")

        # Load global model from checkpoint
        self.model, self.checkpoint_meta = self._load_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

        self.gradcam = GradCAM3D(self.model)
        self.clinical_explainer = ClinicalExplainer(self.model)

    def _load_checkpoint(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint file '{path}' does not exist.")

        config = load_config()
        num_classes = config.dataset.get("target", {}).get("num_classes", 3)

        model = MultimodalFusionModel(
            mri_in_channels=config.model.get("mri_encoder", {}).get("in_channels", 1),
            mri_feature_dim=config.model.get("mri_encoder", {}).get("feature_dim", 128),
            clinical_in_features=config.model.get("clinical_net", {}).get("in_features", 7),
            clinical_feature_dim=config.model.get("clinical_net", {}).get("feature_dim", 32),
            fusion_hidden_dims=config.model.get("fusion", {}).get("fusion_hidden_dims", [64, 32]),
            num_classes=num_classes,
        )

        payload = torch.load(path, weights_only=True, map_location=self.device)  # no pickled code runs (SEC-16)

        if "global_state_dict" in payload:
            model.load_state_dict(payload["global_state_dict"])
            meta = {
                "type": "global_federated",
                "round": payload.get("round", "unknown"),
                "num_clients": payload.get("num_clients", 3),
            }
        elif "model_state_dict" in payload:
            model.load_state_dict(payload["model_state_dict"])
            meta = {
                "type": "centralized",
                "round": payload.get("epoch", "unknown"),
            }
        else:
            model.load_state_dict(payload)
            meta = {"type": "raw_state_dict", "round": "unknown"}

        return model, meta

    def explain_sample(
        self,
        mri_tensor: torch.Tensor,
        clinical_tensor: torch.Tensor,
        class_names: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Generate comprehensive multimodal explanation report.

        Args:
            mri_tensor: MRI volume tensor (1, 1, 32, 32, 32) or (1, 32, 32, 32).
            clinical_tensor: Tabular tensor (1, 7) or (7,).
            class_names: Diagnostic class names (default: ['CN', 'MCI', 'AD']).

        Returns:
            Dict containing predictions, Grad-CAM heatmaps, SHAP features, and modality contributions.
        """
        class_names = class_names or ["CN (Cognitive Normal)", "MCI (Mild Cognitive Impairment)", "AD (Alzheimer's Disease)"]

        if mri_tensor.ndim == 4:
            mri_tensor = mri_tensor.unsqueeze(0)
        if clinical_tensor.ndim == 1:
            clinical_tensor = clinical_tensor.unsqueeze(0)

        mri_tensor = mri_tensor.to(self.device)
        clinical_tensor = clinical_tensor.to(self.device)

        # 1. Forward prediction
        with torch.no_grad():
            preds, probs = self.model.predict(mri_tensor, clinical_tensor)
            pred_class_idx = int(preds[0].item())
            prob_list = [float(p) for p in probs[0].cpu().numpy()]
            confidence = prob_list[pred_class_idx]

        target_class_name = class_names[pred_class_idx] if pred_class_idx < len(class_names) else f"Class_{pred_class_idx}"

        # 2. 3D Grad-CAM Imaging Explanation
        cam_heatmap, _, _ = self.gradcam.generate_heatmap(
            mri_tensor=mri_tensor,
            clinical_tensor=clinical_tensor,
            target_class=pred_class_idx,
        )

        mri_numpy = mri_tensor[0, 0].detach().cpu().numpy()
        slice_images = self.gradcam.render_slices_base64(mri_numpy, cam_heatmap)

        # 3. Clinical Tabular Feature Attribution
        clinical_features = self.clinical_explainer.explain_sample(
            clinical_tensor=clinical_tensor,
            mri_tensor=mri_tensor,
            target_class=pred_class_idx,
        )

        # 4. Modality Ablation (Modality Contribution Estimation)
        zero_mri = torch.zeros_like(mri_tensor)
        zero_clinical = torch.zeros_like(clinical_tensor)

        with torch.no_grad():
            full_prob = float(probs[0, pred_class_idx].item())

            _, mri_only_probs = self.model.predict(mri_tensor, zero_clinical)
            mri_only_score = float(mri_only_probs[0, pred_class_idx].item())

            _, clin_only_probs = self.model.predict(zero_mri, clinical_tensor)
            clin_only_score = float(clin_only_probs[0, pred_class_idx].item())

        delta_mri_drop = max(full_prob - clin_only_score, 0.001)
        delta_clin_drop = max(full_prob - mri_only_score, 0.001)
        total_delta = delta_mri_drop + delta_clin_drop

        mri_share = round((delta_mri_drop / total_delta) * 100.0, 1)
        clinical_share = round((delta_clin_drop / total_delta) * 100.0, 1)

        return {
            "prediction": {
                "class_index": pred_class_idx,
                "class_name": target_class_name,
                "confidence": round(confidence, 4),
                "probabilities": {class_names[i]: round(prob_list[i], 4) for i in range(len(prob_list))},
            },
            "model_info": {
                "checkpoint_path": self.checkpoint_path,
                "model_type": self.checkpoint_meta.get("type", "multimodal"),
                "federated_round": self.checkpoint_meta.get("round", "N/A"),
                "xai_methods": {
                    "imaging": "3D Grad-CAM (features[12])",
                    "clinical": "Baseline Perturbation Attribution",
                    "multimodal": "Modality Ablation Estimate",
                },
            },
            "imaging_explanation": {
                "method": "3D Grad-CAM",
                "target_layer": self.gradcam.target_layer_name,
                "slice_images": slice_images,
            },
            "clinical_explanation": {
                "method": "Feature Attribution",
                "features": clinical_features,
            },
            "multimodal_explanation": {
                "method": "Modality Ablation Estimate",
                "contributions": {
                    "mri_percentage": mri_share,
                    "clinical_percentage": clinical_share,
                },
                "explanation_note": "Estimated modality contribution ratio derived via feature masking.",
            },
        }
