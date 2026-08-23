"""Abstract Base Classes for Multimodal Datasets and Preprocessors in FedXAI."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Union
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BaseMultimodalDataset(Dataset, ABC):
    """Abstract Base Class for Multimodal Alzheimer's Disease Datasets.

    All downstream models and training pipelines MUST rely strictly on this interface.
    Whether backed by synthetic mock data (MockADNIDataset) or real ADNI NIfTI files
    and clinical CSVs (ADNIDataset), the output item structure remains identical.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return total number of samples (visits) in the dataset."""
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, Union[str, torch.Tensor]]:
        """Fetch a multimodal data sample by index.

        Args:
            idx: Index of sample.

        Returns:
            Dict containing:
                - 'subject_id' (str): Unique subject identification string.
                - 'visit' (str): Visit code (e.g. 'm00', 'm06', 'm12').
                - 'mri' (torch.Tensor): 3D MRI volume tensor of shape (C, D, H, W).
                - 'clinical' (torch.Tensor): Tabular clinical feature tensor of shape (Num_Features,).
                - 'label' (torch.Tensor): Diagnosis class index scalar tensor (0: CN, 1: MCI, 2: AD).
        """
        pass

    @abstractmethod
    def get_subject_ids(self) -> np.ndarray:
        """Return array of subject IDs corresponding to each index in the dataset."""
        pass


class BaseMRIPreprocessor(ABC):
    """Abstract Base Class for 3D structural MRI preprocessing pipelines."""

    @abstractmethod
    def transform(self, mri: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Preprocess 3D MRI volume (intensity normalization, scaling, type casting).

        Args:
            mri: Raw or synthetic 3D MRI data.

        Returns:
            Preprocessed torch.Tensor of shape (Channels, Depth, Height, Width) and dtype float32.
        """
        pass


class BaseClinicalPreprocessor(ABC):
    """Abstract Base Class for tabular clinical/cognitive feature preprocessors."""

    @abstractmethod
    def fit(self, df: pd.DataFrame) -> "BaseClinicalPreprocessor":
        """Fit preprocessing transformations (missing value statistics, scalers) on training data.

        Args:
            df: Clinical pandas DataFrame containing feature columns.

        Returns:
            Self instance.
        """
        pass

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> torch.Tensor:
        """Transform clinical DataFrame into scaled feature tensor.

        Args:
            df: Clinical pandas DataFrame.

        Returns:
            torch.Tensor of shape (Num_Samples, Num_Features) and dtype float32.
        """
        pass

    def fit_transform(self, df: pd.DataFrame) -> torch.Tensor:
        """Fit preprocessor on DataFrame and return transformed feature tensor.

        Args:
            df: Clinical pandas DataFrame.

        Returns:
            torch.Tensor of shape (Num_Samples, Num_Features) and dtype float32.
        """
        return self.fit(df).transform(df)
