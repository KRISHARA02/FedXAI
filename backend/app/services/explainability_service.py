import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch

from backend.app.schemas.explainability import (
    ClinicalExplanation,
    ExplainabilityRequest,
    ExplainabilityResponse,
    FeatureContribution,
    ImagingExplanation,
    ModelDetailInfo,
    MultimodalExplanation,
    PatientDiagnosisRequest,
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

    def _validate_checkpoint_path(self, checkpoint_path: str) -> str:
        """Validate and sanitize checkpoint path to prevent directory traversal outside authorized folders."""
        if ".." in checkpoint_path or "%2e%2e" in checkpoint_path.lower():
            raise ValueError(f"Access denied: Directory traversal detected in path '{checkpoint_path}'.")

        allowed_dirs = [
            os.path.abspath("experiments"),
            os.path.abspath(os.path.join("data", "jobs")),
            os.path.abspath("checkpoints"),
        ]
        abs_path = os.path.abspath(os.path.realpath(checkpoint_path))

        is_allowed = any(
            abs_path == allowed_dir or abs_path.startswith(allowed_dir + os.sep)
            for allowed_dir in allowed_dirs
        )

        if not is_allowed:
            raise ValueError(f"Access denied: Checkpoint path '{checkpoint_path}' is outside allowed directories.")

        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Checkpoint file '{checkpoint_path}' not found.")

        return abs_path


    def explain_sample(self, request: ExplainabilityRequest) -> ExplainabilityResponse:
        """Generate structured XAI explanation for target sample and model checkpoint."""
        checkpoint_path = request.checkpoint_path

        # If no checkpoint specified, find latest/best available checkpoint
        if not checkpoint_path:
            avail = self.list_available_checkpoints()
            if not avail:
                raise ValueError("No trained model checkpoints found in 'experiments/'. Train a model first.")
            checkpoint_path = avail[0]["path"]

        checkpoint_path = self._validate_checkpoint_path(checkpoint_path)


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

    def diagnose_patient(self, request: PatientDiagnosisRequest) -> ExplainabilityResponse:
        """Run multimodal diagnosis and dual-modality XAI report on user-supplied clinical vitals & MRI."""
        checkpoint_path = request.checkpoint_path
        if not checkpoint_path:
            avail = self.list_available_checkpoints()
            if not avail:
                raise ValueError("No trained model checkpoints found in 'experiments/'. Train a model first.")
            checkpoint_path = avail[0]["path"]

        checkpoint_path = self._validate_checkpoint_path(checkpoint_path)

        # 1. Prepare clinical tensor
        config = load_config()
        dataset_cfg = config.dataset
        mri_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))

        dataset = MockADNIDataset(
            num_subjects=dataset_cfg.get("num_subjects", 60),
            visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
            mri_shape=mri_shape,
            seed=config.seed,
        )

        gender_num = 1.0 if request.gender.lower() in ("male", "m", "1") else 0.0
        patient_df = pd.DataFrame([{
            "age": float(request.age),
            "gender": gender_num,
            "mmse": float(request.mmse),
            "cdr_sb": float(request.cdr_sb),
            "adas_cog13": float(request.adas_cog13),
            "faq": float(request.faq),
            "apoe4": float(request.apoe4),
        }])

        clinical_tensor = dataset.clinical_preprocessor.transform(patient_df)

        # 2. Prepare 3D MRI volume tensor
        if request.mri_source == "sample_index" and request.sample_index is not None:
            sample_idx = request.sample_index % len(dataset)
            mri_tensor = dataset[sample_idx]["mri"]
        else:
            # Generate synthetic 3D MRI scan correlated with diagnosis risk profile
            risk_score = (
                (30.0 - request.mmse) / 30.0 * 0.4
                + (request.cdr_sb / 18.0) * 0.3
                + (request.adas_cog13 / 85.0) * 0.2
                + (request.apoe4 / 2.0) * 0.1
            )
            # 3D spatial pattern with atrophy simulation in hippocampus region
            rng = np.random.RandomState(int(request.age * 10 + request.mmse))
            mri_np = rng.normal(0.5, 0.15, size=mri_shape).astype(np.float32)
            # Create higher contrast in central ventricles
            d, h, w = mri_shape[1], mri_shape[2], mri_shape[3]
            center_slice = slice(d // 4, 3 * d // 4)
            mri_np[0, center_slice, center_slice, center_slice] *= (1.0 + risk_score * 0.5)
            mri_np = np.clip(mri_np, 0.0, 1.0)
            mri_tensor = torch.from_numpy(mri_np)

        # 3. Instantiate Explainer and run explanation
        explainer = MultimodalXAIExplainer(checkpoint_path=checkpoint_path)
        raw_res = explainer.explain_sample(mri_tensor=mri_tensor, clinical_tensor=clinical_tensor)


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

    def diagnose_from_file(
        self,
        mri_bytes: Optional[bytes] = None,
        mri_filename: Optional[str] = None,
        report_bytes: Optional[bytes] = None,
        report_filename: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        default_age: float = 72.0,
        default_gender: str = "female",
        default_mmse: float = 24.0,
        default_cdr_sb: float = 1.5,
        default_adas_cog13: float = 18.0,
        default_faq: float = 4.0,
        default_apoe4: int = 1,
    ) -> ExplainabilityResponse:
        """Run multimodal diagnosis on uploaded medical files (NIfTI, CSV, PT, JSON)."""
        import io
        import json
        import torch.nn.functional as F

        # 1. Parse clinical data from report file or form defaults
        clinical_dict = {
            "age": default_age,
            "gender": 1.0 if default_gender.lower() in ("male", "m", "1") else 0.0,
            "mmse": default_mmse,
            "cdr_sb": default_cdr_sb,
            "adas_cog13": default_adas_cog13,
            "faq": default_faq,
            "apoe4": default_apoe4,
        }

        if report_bytes and report_filename:
            fn_lower = report_filename.lower()
            if fn_lower.endswith(".csv"):
                df_upload = pd.read_csv(io.BytesIO(report_bytes))
                # Grab first row or match column names
                row = df_upload.iloc[0].to_dict()
                for key in clinical_dict.keys():
                    for col in row.keys():
                        if col.lower() == key.lower():
                            val = row[col]
                            if key == "gender" and isinstance(val, str):
                                clinical_dict[key] = 1.0 if val.lower() in ("male", "m", "1") else 0.0
                            else:
                                clinical_dict[key] = float(val)
            elif fn_lower.endswith(".json"):
                parsed_json = json.loads(report_bytes.decode("utf-8"))
                for k, v in parsed_json.items():
                    if k.lower() in clinical_dict:
                        clinical_dict[k.lower()] = float(v)

        patient_req = PatientDiagnosisRequest(
            checkpoint_path=checkpoint_path,
            age=float(clinical_dict["age"]),
            gender="male" if clinical_dict["gender"] == 1.0 else "female",
            mmse=float(clinical_dict["mmse"]),
            cdr_sb=float(clinical_dict["cdr_sb"]),
            adas_cog13=float(clinical_dict["adas_cog13"]),
            faq=float(clinical_dict["faq"]),
            apoe4=int(clinical_dict["apoe4"]),
            mri_source="uploaded" if mri_bytes else "synthetic",
        )

        if not mri_bytes:
            return self.diagnose_patient(patient_req)

        # 2. Parse 3D MRI from uploaded bytes
        config = load_config()
        dataset_cfg = config.dataset
        target_shape = tuple(dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]))
        mri_fn_lower = (mri_filename or "").lower()

        if mri_fn_lower.endswith((".nii", ".nii.gz")):
            import nibabel as nib
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".nii.gz" if mri_fn_lower.endswith(".gz") else ".nii", delete=False) as tmp:
                tmp.write(mri_bytes)
                tmp_path = tmp.name
            try:
                img = nib.load(tmp_path)
                data = img.get_fdata().astype(np.float32)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            # Normalize and convert to 5D tensor (1, 1, D, H, W)
            data = (data - data.min()) / (data.max() - data.min() + 1e-8)
            tensor_raw = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)
            # Resample to target shape
            mri_tensor = F.interpolate(tensor_raw, size=target_shape[1:], mode="trilinear", align_corners=False)[0]
        elif mri_fn_lower.endswith(".pt"):
            loaded = torch.load(io.BytesIO(mri_bytes), weights_only=False, map_location="cpu")
            if isinstance(loaded, torch.Tensor):
                t = loaded.float()
                while t.ndim < 4:
                    t = t.unsqueeze(0)
                if t.ndim == 4 and t.shape[0] != 1:
                    t = t.unsqueeze(0)
                if t.shape != target_shape:
                    t_5d = t.unsqueeze(0) if t.ndim == 4 else t
                    mri_tensor = F.interpolate(t_5d, size=target_shape[1:], mode="trilinear", align_corners=False)[0]
                else:
                    mri_tensor = t
            else:
                mri_tensor = torch.zeros(target_shape)
        elif mri_fn_lower.endswith(".npy"):
            arr = np.load(io.BytesIO(mri_bytes)).astype(np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            t = torch.from_numpy(arr)
            while t.ndim < 5:
                t = t.unsqueeze(0)
            mri_tensor = F.interpolate(t, size=target_shape[1:], mode="trilinear", align_corners=False)[0]
        else:
            mri_tensor = torch.zeros(target_shape)

        # 3. Transform clinical dataframe
        dataset = MockADNIDataset(
            num_subjects=dataset_cfg.get("num_subjects", 60),
            visits_per_subject=dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"]),
            mri_shape=target_shape,
            seed=config.seed,
        )
        patient_df = pd.DataFrame([{
            "age": float(patient_req.age),
            "gender": clinical_dict["gender"],
            "mmse": float(patient_req.mmse),
            "cdr_sb": float(patient_req.cdr_sb),
            "adas_cog13": float(patient_req.adas_cog13),
            "faq": float(patient_req.faq),
            "apoe4": float(patient_req.apoe4),
        }])
        clinical_tensor = dataset.clinical_preprocessor.transform(patient_df)

        checkpoint_path = checkpoint_path or (self.list_available_checkpoints()[0]["path"] if self.list_available_checkpoints() else None)
        checkpoint_path = self._validate_checkpoint_path(checkpoint_path)

        explainer = MultimodalXAIExplainer(checkpoint_path=checkpoint_path)
        raw_res = explainer.explain_sample(mri_tensor=mri_tensor, clinical_tensor=clinical_tensor)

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


