"""Clinical tabular feature explainability (SHAP / Pertribution Attribution) for FedXAI Phase 7."""

from typing import List, Dict, Optional, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.config import load_config


class ClinicalExplainer:
    """Computes feature attribution and directional importance for clinical tabular variables."""

    def __init__(
        self,
        model: nn.Module,
        feature_names: Optional[List[str]] = None,
        baseline: Optional[torch.Tensor] = None,
    ) -> None:
        self.model = model
        self.model.eval()

        config = load_config()
        num_cfg = config.dataset.get("clinical", {}).get("numerical_features", ["age", "mmse", "cdr_sb", "adas_cog13", "faq"])
        cat_cfg = config.dataset.get("clinical", {}).get("categorical_features", ["gender", "apoe4"])
        self.feature_names = feature_names or (num_cfg + cat_cfg)

        if baseline is None:
            self.baseline = torch.zeros(1, len(self.feature_names))
        else:
            self.baseline = baseline.detach()

    def explain_sample(
        self,
        clinical_tensor: torch.Tensor,
        mri_tensor: Optional[torch.Tensor] = None,
        target_class: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Compute feature attributions for a single clinical sample.

        Args:
            clinical_tensor: Tensor shape (1, 7) or (7,).
            mri_tensor: Optional MRI volume tensor for multimodal models.
            target_class: Target class index to explain.

        Returns:
            List of feature contribution dictionaries.
        """
        if clinical_tensor.ndim == 1:
            clinical_tensor = clinical_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        clinical_tensor = clinical_tensor.to(device)
        baseline = self.baseline.to(device)

        # Baseline evaluation
        with torch.no_grad():
            if mri_tensor is not None:
                mri_tensor = mri_tensor.to(device)
                base_logits = self.model(mri_tensor, baseline)
                full_logits = self.model(mri_tensor, clinical_tensor)
            else:
                base_logits = self.model(baseline)
                full_logits = self.model(clinical_tensor)

            full_probs = F.softmax(full_logits, dim=-1)
            if target_class is None:
                target_class = int(torch.argmax(full_probs, dim=-1).item())

            base_score = float(base_logits[0, target_class].item())
            full_score = float(full_logits[0, target_class].item())

        attributions = []
        num_features = len(self.feature_names)

        # Feature-by-feature ablation / perturbation analysis
        for idx in range(num_features):
            perturbed = clinical_tensor.clone()
            perturbed[0, idx] = baseline[0, idx]

            with torch.no_grad():
                if mri_tensor is not None:
                    p_logits = self.model(mri_tensor, perturbed)
                else:
                    p_logits = self.model(perturbed)

                p_score = float(p_logits[0, target_class].item())

            # Feature marginal contribution = Full Score - Perturbed Score
            importance = full_score - p_score
            feat_val = float(clinical_tensor[0, idx].item())
            direction = "positive" if importance >= 0 else "negative"

            attributions.append({
                "feature": self.feature_names[idx],
                "value": round(feat_val, 4),
                "importance": float(np.round(importance, 4)),
                "direction": direction,
            })

        # Sort features by absolute contribution magnitude descending
        attributions.sort(key=lambda x: abs(x["importance"]), reverse=True)
        return attributions
