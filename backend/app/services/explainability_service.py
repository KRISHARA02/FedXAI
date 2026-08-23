"""Explainability service managing model checkpoint discovery and XAI generation for FedXAI Phase 7."""

import os
from typing import Dict, List, Optional
import torch

from backend.app.schemas.explainability import (
    ClinicalExplanation,
    ExplainabilityRequest,
    ExplainabilityResponse,
    FeatureContribution,
    ImagingExplanation,
    ModelDetailInfo,
    MultimodalExplanation,
    PredictionDetail,
)
from ml.config import load_config
from ml.data import MockADNIDataset
from ml.explainability.multimodal_explainer import MultimodalXAIExplainer


class ExplainabilityService:
    """Service discovering checkpoints and rendering multimodal XAI reports."""

    def list_available_checkpoints(self) -> List[Dict[str, str]]:
        """Scan experiments/ directory for all trained model checkpoint files."""
        checkpoints = []
        base_exp_dir = "experiments"

        if not os.path.exists(base_exp_dir):
            return checkpoints

        for root, _, files in os.walk(base_exp_dir):
            for file in files:
                if file.endswith(".pt"):
                    rel_path = os.path.relpath(os.path.join(root, file))
                    exp_folder = os.path.basename(os.path.dirname(os.path.dirname(rel_path)))

                    label = f"{exp_folder} - {file}"
                    if "global_round" in file:
                        round_num = file.replace("global_round_", "").replace(".pt", "")
                        label = f"{exp_folder} - Federated Round {round_num} Checkpoint"
                    elif file == "best.pt":
                        label = f"{exp_folder} - Best Model Checkpoint"

                    checkpoints.append({
                        "id": rel_path,
                        "label": label,
                        "path": rel_path,
                        "filename": file,
                    })

        checkpoints.sort(key=lambda x: x["path"], reverse=True)
        return checkpoints

    def explain_sample(self, request: ExplainabilityRequest) -> ExplainabilityResponse:
        """Generate structured XAI explanation for target sample and model checkpoint."""
        checkpoint_path = request.checkpoint_path

        # If no checkpoint specified, find latest/best available checkpoint
        if not checkpoint_path:
            avail = self.list_available_checkpoints()
            if not avail:
                raise ValueError("No trained model checkpoints found in 'experiments/'. Train a model first.")
            checkpoint_path = avail[0]["path"]

        if not os.path.exists(checkpoint_path):
            raise ValueError(f"Checkpoint file '{checkpoint_path}' not found.")

        # Load dataset sample
        config = load_config()
        dataset_cfg = config.dataset
        mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))

        dataset = MockADNIDataset(
            num_subjects=dataset_cfg.get("num_subjects", 60),
            visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
            mri_shape=mri_shape,
            seed=config.seed,
        )

        sample_idx = request.sample_index % len(dataset)
        sample = dataset[sample_idx]

        mri_tensor = sample["mri"]
        clinical_tensor = sample["clinical"]

        # Instantiate Explainer and run explanation
        explainer = MultimodalXAIExplainer(checkpoint_path=checkpoint_path)
        raw_res = explainer.explain_sample(mri_tensor=mri_tensor, clinical_tensor=clinical_tensor)

        # Convert to Pydantic response
        pred = PredictionDetail(**raw_res["prediction"])
        model_info = ModelDetailInfo(**raw_res["model_info"])
        img_exp = ImagingExplanation(**raw_res["imaging_explanation"])

        clin_feats = [FeatureContribution(**f) for f in raw_res["clinical_explanation"]["features"]]
        clin_exp = ClinicalExplanation(
            method=raw_res["clinical_explanation"]["method"],
            features=clin_feats,
        )

        multi_exp = MultimodalExplanation(**raw_res["multimodal_explanation"])

        return ExplainabilityResponse(
            prediction=pred,
            model_info=model_info,
            imaging_explanation=img_exp,
            clinical_explanation=clin_exp,
            multimodal_explanation=multi_exp,
        )
