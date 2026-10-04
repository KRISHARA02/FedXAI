"""Synthetic Mock ADNI Dataset generator for FedXAI Phase 1."""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
from ml.data.base import BaseMultimodalDataset
from ml.data.clinical_preprocessor import ClinicalPreprocessor
from ml.data.mri_preprocessor import MRIPreprocessor


class MockADNIDataset(BaseMultimodalDataset):
    """Synthetic ADNI-style dataset supporting 3D MRI volumes and longitudinal tabular clinical features.

    Fully compatible with BaseMultimodalDataset. Allows developing and testing downstream models,
    trainers, and federated learning algorithms before real ADNI dataset integration.
    """

    def __init__(
        self,
        num_subjects: int = 60,
        visits_per_subject: Optional[List[str]] = None,
        mri_shape: Tuple[int, int, int, int] = (1, 32, 32, 32),
        seed: int = 42,
        mri_preprocessor: Optional[MRIPreprocessor] = None,
        clinical_preprocessor: Optional[ClinicalPreprocessor] = None,
    ) -> None:
        """Initialize Mock ADNI Dataset."""
        self.num_subjects = num_subjects
        self.visits_per_subject = visits_per_subject or ["m00", "m06", "m12"]
        self.mri_shape = mri_shape
        self.seed = seed

        self.mri_preprocessor = mri_preprocessor or MRIPreprocessor(normalization="minmax")
        self.clinical_preprocessor = clinical_preprocessor or ClinicalPreprocessor()

        # Generate synthetic data
        self.samples_meta: List[Dict[str, Union[str, int]]] = []
        self.clinical_df: pd.DataFrame = pd.DataFrame()
        self.raw_mri_tensors: List[torch.Tensor] = []

        self._generate_synthetic_data()

        # Fit clinical preprocessor if not already fitted
        if not self.clinical_preprocessor.is_fitted_:
            self.clinical_preprocessor.fit(self.clinical_df)

        self.clinical_tensors = self.clinical_preprocessor.transform(self.clinical_df)

    def _generate_synthetic_data(self) -> None:
        """Generate reproducible synthetic subjects, clinical features, and 3D MRI volumes."""
        rng = np.random.RandomState(self.seed)

        subject_ids = [f"SUBJ_{i+1:03d}" for i in range(self.num_subjects)]
        # Distribute subjects equally across diagnostic classes: 0 (CN), 1 (MCI), 2 (AD)
        subject_labels = {sub_id: i % 3 for i, sub_id in enumerate(subject_ids)}

        records = []
        mri_list = []

        for sub_id in subject_ids:
            label = subject_labels[sub_id]
            base_age = rng.normal(loc=72.0, scale=6.0)
            gender = rng.choice([0, 1])  # 0: Female, 1: Male
            apoe4 = rng.choice([0, 1, 2], p=[0.6, 0.3, 0.1] if label == 0 else [0.2, 0.5, 0.3])

            for visit_idx, visit in enumerate(self.visits_per_subject):
                visit_age = base_age + (visit_idx * 0.5)

                if label == 0:  # CN
                    mmse = rng.normal(loc=29.0, scale=1.0)
                    cdr_sb = rng.normal(loc=0.2, scale=0.2)
                    adas_cog13 = rng.normal(loc=9.0, scale=2.0)
                    faq = rng.normal(loc=0.5, scale=0.5)
                    mri_intensity_bias = 1.0
                elif label == 1:  # MCI
                    mmse = rng.normal(loc=26.0, scale=1.5)
                    cdr_sb = rng.normal(loc=1.8, scale=0.8)
                    adas_cog13 = rng.normal(loc=18.0, scale=3.0)
                    faq = rng.normal(loc=4.0, scale=2.0)
                    mri_intensity_bias = 0.85
                else:  # AD
                    mmse = rng.normal(loc=19.0, scale=2.5)
                    cdr_sb = rng.normal(loc=5.5, scale=1.5)
                    adas_cog13 = rng.normal(loc=32.0, scale=4.0)
                    faq = rng.normal(loc=14.0, scale=3.0)
                    mri_intensity_bias = 0.70

                mmse = float(np.clip(mmse, 0.0, 30.0))
                cdr_sb = float(np.clip(cdr_sb, 0.0, 18.0))
                adas_cog13 = float(np.clip(adas_cog13, 0.0, 85.0))
                faq = float(np.clip(faq, 0.0, 30.0))

                record = {
                    "subject_id": sub_id,
                    "visit": visit,
                    "age": visit_age,
                    "gender": gender,
                    "apoe4": apoe4,
                    "mmse": mmse,
                    "cdr_sb": cdr_sb,
                    "adas_cog13": adas_cog13,
                    "faq": faq,
                    "label": label,
                }
                records.append(record)
                self.samples_meta.append({"subject_id": sub_id, "visit": visit, "label": label})

                C, D, H, W = self.mri_shape
                raw_mri = rng.randn(C, D, H, W).astype(np.float32) * 0.1 + mri_intensity_bias
                mri_list.append(torch.from_numpy(raw_mri))

        self.clinical_df = pd.DataFrame(records)
        self.raw_mri_tensors = mri_list

    def __len__(self) -> int:
        """Return total sample count across all subjects and visits."""
        return len(self.samples_meta)

    def __getitem__(self, idx: int) -> Dict[str, Union[str, torch.Tensor]]:
        """Return sample dictionary containing subject ID, visit, MRI tensor, clinical tensor, and label."""
        meta = self.samples_meta[idx]
        raw_mri = self.raw_mri_tensors[idx]

        mri_tensor = self.mri_preprocessor.transform(raw_mri)
        clinical_tensor = self.clinical_tensors[idx]
        label_tensor = torch.tensor(meta["label"], dtype=torch.long)

        return {
            "subject_id": meta["subject_id"],
            "visit": meta["visit"],
            "mri": mri_tensor,
            "clinical": clinical_tensor,
            "label": label_tensor,
        }

    def get_subject_ids(self) -> np.ndarray:
        """Return numpy array of subject IDs for all samples in the dataset."""
        return np.array([sample["subject_id"] for sample in self.samples_meta])
