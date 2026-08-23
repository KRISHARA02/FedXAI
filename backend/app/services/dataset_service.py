"""Dataset service providing status and metadata abstractions over dataset pipeline."""

from typing import List
from backend.app.schemas.datasets import DatasetDetail, DatasetStatusResponse
from ml.config import load_config


class DatasetService:
    """Service handling dataset queries and configuration metadata retrieval."""

    def get_dataset_statuses(self) -> DatasetStatusResponse:
        """Fetch metadata for active datasets."""
        config = load_config()
        dataset_cfg = config.dataset

        num_subjects = dataset_cfg.get("num_subjects", 60)
        visits = dataset_cfg.get("visits_per_subject", ["m00", "m06", "m12"])
        total_samples = num_subjects * len(visits)

        mock_adni = DatasetDetail(
            id="mock_adni_dataset",
            name="Synthetic Mock ADNI Dataset",
            is_mock=dataset_cfg.get("use_mock", True),
            num_subjects=num_subjects,
            num_samples=total_samples,
            visits=visits,
            mri_shape=dataset_cfg.get("mri", {}).get("image_shape", [1, 32, 32, 32]),
            clinical_features=dataset_cfg.get("clinical", {}).get(
                "numerical_features", ["age", "mmse", "cdr_sb", "adas_cog13", "faq"]
            )
            + dataset_cfg.get("clinical", {}).get("categorical_features", ["gender", "apoe4"]),
            num_classes=dataset_cfg.get("target", {}).get("num_classes", 3),
            class_names=dataset_cfg.get("target", {}).get("class_names", ["CN", "MCI", "AD"]),
        )

        return DatasetStatusResponse(datasets=[mock_adni])
