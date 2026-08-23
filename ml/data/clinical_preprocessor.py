"""Clinical and cognitive tabular feature preprocessor for FedXAI."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd
import torch
from ml.data.base import BaseClinicalPreprocessor


class ClinicalPreprocessor(BaseClinicalPreprocessor):
    """Clinical and cognitive tabular feature preprocessor handling missing values, scaling, and encoding."""

    def __init__(
        self,
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
        scaling_method: str = "standard",
        impute_strategy: str = "median",
    ) -> None:
        """Initialize Clinical Preprocessor.

        Args:
            numerical_features: Column names of continuous/numerical features.
            categorical_features: Column names of discrete/categorical features.
            scaling_method: Numerical feature scaling method ('standard' or 'minmax').
            impute_strategy: Imputation strategy for missing values ('mean', 'median', or 'zero').
        """
        self.numerical_features = numerical_features or ["age", "mmse", "cdr_sb", "adas_cog13", "faq"]
        self.categorical_features = categorical_features or ["gender", "apoe4"]
        self.scaling_method = scaling_method
        self.impute_strategy = impute_strategy

        # Fitted statistics
        self.impute_values_ = {}
        self.means_ = {}
        self.stds_ = {}
        self.mins_ = {}
        self.maxs_ = {}
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame) -> "ClinicalPreprocessor":
        """Fit imputation statistics and feature scaling parameters on training DataFrame.

        Args:
            df: Clinical pandas DataFrame containing feature columns.

        Returns:
            Self instance.
        """
        df_clean = df.copy()

        # 1. Fit numerical features
        for col in self.numerical_features:
            if col not in df_clean.columns:
                continue

            vals = df_clean[col].dropna()
            if len(vals) == 0:
                imp_val = 0.0
                mean_val = 0.0
                std_val = 1.0
                min_val = 0.0
                max_val = 1.0
            else:
                if self.impute_strategy == "mean":
                    imp_val = float(vals.mean())
                elif self.impute_strategy == "median":
                    imp_val = float(vals.median())
                else:
                    imp_val = 0.0

                mean_val = float(vals.mean())
                std_val = float(vals.std()) if len(vals) > 1 and vals.std() > 0 else 1.0
                min_val = float(vals.min())
                max_val = float(vals.max()) if vals.max() > vals.min() else vals.min() + 1.0

            self.impute_values_[col] = imp_val
            self.means_[col] = mean_val
            self.stds_[col] = std_val
            self.mins_[col] = min_val
            self.maxs_[col] = max_val

        # 2. Fit categorical features
        for col in self.categorical_features:
            if col not in df_clean.columns:
                continue
            vals = df_clean[col].dropna()
            if len(vals) == 0:
                imp_val = 0
            else:
                imp_val = int(vals.mode()[0])
            self.impute_values_[col] = imp_val

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> torch.Tensor:
        """Transform clinical DataFrame into scaled PyTorch tensor.

        Args:
            df: Clinical pandas DataFrame.

        Returns:
            torch.Tensor of shape (Num_Samples, Num_Features) and dtype torch.float32.

        Raises:
            RuntimeError: If transform is called before fit.
        """
        if not self.is_fitted_:
            raise RuntimeError("ClinicalPreprocessor must be fitted before calling transform().")

        df_transformed = df.copy()
        processed_cols = []

        # Process numerical features
        for col in self.numerical_features:
            if col in df_transformed.columns:
                series = df_transformed[col].fillna(self.impute_values_.get(col, 0.0))
                if self.scaling_method == "standard":
                    scaled = (series - self.means_[col]) / self.stds_[col]
                elif self.scaling_method == "minmax":
                    denom = self.maxs_[col] - self.mins_[col]
                    denom = denom if denom > 0 else 1.0
                    scaled = (series - self.mins_[col]) / denom
                else:
                    scaled = series
                df_transformed[col] = scaled.astype(np.float32)
                processed_cols.append(col)

        # Process categorical features (normalized numeric encoding)
        for col in self.categorical_features:
            if col in df_transformed.columns:
                series = df_transformed[col].fillna(self.impute_values_.get(col, 0))
                vals = series.astype(np.float32)
                df_transformed[col] = vals
                processed_cols.append(col)

        # Convert to numpy matrix then PyTorch tensor
        feature_matrix = df_transformed[processed_cols].values.astype(np.float32)
        return torch.from_numpy(feature_matrix)
