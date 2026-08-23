"""Unit tests for Phase 1 Data Pipeline components."""

import unittest
import numpy as np
import pandas as pd
import torch
from ml.data.base import BaseMultimodalDataset
from ml.data.clinical_preprocessor import ClinicalPreprocessor
from ml.data.dataloader import create_dataloaders
from ml.data.dataset_splitter import split_dataset_by_subject
from ml.data.mock_dataset import MockADNIDataset
from ml.data.mri_preprocessor import MRIPreprocessor


class TestDataPipeline(unittest.TestCase):
    """Test suite for FedXAI dataset abstractions, preprocessors, and dataloaders."""

    def setUp(self):
        self.num_subjects = 30
        self.visits = ["m00", "m06"]
        self.mri_shape = (1, 16, 16, 16)
        self.dataset = MockADNIDataset(
            num_subjects=self.num_subjects,
            visits_per_subject=self.visits,
            mri_shape=self.mri_shape,
            seed=42,
        )

    def test_dataset_interface_and_length(self):
        self.assertIsInstance(self.dataset, BaseMultimodalDataset)
        expected_len = self.num_subjects * len(self.visits)
        self.assertEqual(len(self.dataset), expected_len)

    def test_sample_output_structure_and_shapes(self):
        sample = self.dataset[0]
        self.assertIn("subject_id", sample)
        self.assertIn("visit", sample)
        self.assertIn("mri", sample)
        self.assertIn("clinical", sample)
        self.assertIn("label", sample)

        self.assertEqual(tuple(sample["mri"].shape), self.mri_shape)
        self.assertEqual(sample["mri"].dtype, torch.float32)
        self.assertEqual(sample["clinical"].dtype, torch.float32)
        self.assertIsInstance(sample["label"], torch.Tensor)
        self.assertIn(sample["label"].item(), [0, 1, 2])

    def test_mri_preprocessor(self):
        raw_mri = np.random.randn(16, 16, 16).astype(np.float32) * 10.0 + 50.0

        preprocessor_minmax = MRIPreprocessor(normalization="minmax")
        tensor_minmax = preprocessor_minmax.transform(raw_mri)
        self.assertEqual(tuple(tensor_minmax.shape), (1, 16, 16, 16))
        self.assertAlmostEqual(float(tensor_minmax.min()), 0.0, places=5)
        self.assertAlmostEqual(float(tensor_minmax.max()), 1.0, places=5)

        preprocessor_zscore = MRIPreprocessor(normalization="zscore")
        tensor_zscore = preprocessor_zscore.transform(raw_mri)
        self.assertAlmostEqual(float(tensor_zscore.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(tensor_zscore.std()), 1.0, places=4)

    def test_clinical_preprocessor(self):
        raw_df = pd.DataFrame(
            {
                "age": [70.0, np.nan, 80.0],
                "mmse": [28.0, 24.0, 18.0],
                "cdr_sb": [0.5, 2.0, 6.0],
                "adas_cog13": [10.0, 20.0, 35.0],
                "faq": [1.0, 5.0, 15.0],
                "gender": [0, 1, 1],
                "apoe4": [0, 1, 2],
            }
        )
        preprocessor = ClinicalPreprocessor(scaling_method="standard", impute_strategy="median")
        tensor = preprocessor.fit_transform(raw_df)

        self.assertEqual(tensor.shape, (3, 7))
        self.assertFalse(torch.isnan(tensor).any().item())

    def test_subject_level_splitting_and_no_leakage(self):
        train_ds, val_ds, test_ds = split_dataset_by_subject(
            self.dataset, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
        )

        train_subjs = set(self.dataset.get_subject_ids()[train_ds.indices])
        val_subjs = set(self.dataset.get_subject_ids()[val_ds.indices])
        test_subjs = set(self.dataset.get_subject_ids()[test_ds.indices])

        self.assertEqual(len(train_subjs.intersection(val_subjs)), 0)
        self.assertEqual(len(train_subjs.intersection(test_subjs)), 0)
        self.assertEqual(len(val_subjs.intersection(test_subjs)), 0)

        total_unique = len(train_subjs) + len(val_subjs) + len(test_subjs)
        self.assertEqual(total_unique, self.num_subjects)

    def test_create_dataloaders(self):
        train_ds, val_ds, test_ds = split_dataset_by_subject(
            self.dataset, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        train_loader, val_loader, test_loader = create_dataloaders(
            train_ds, val_ds, test_ds, batch_size=8, shuffle_train=True
        )

        batch = next(iter(train_loader))
        self.assertEqual(tuple(batch["mri"].shape), (8, 1, 16, 16, 16))
        self.assertEqual(batch["clinical"].shape[0], 8)
        self.assertEqual(batch["label"].shape[0], 8)
        self.assertEqual(len(batch["subject_id"]), 8)


if __name__ == "__main__":
    unittest.main()
