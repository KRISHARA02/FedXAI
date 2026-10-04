"""Feature preprocessing for the structured-feature model (FR-07, FR-08).

Pipeline for one record:
  1. ICV adjustment: every brain volume is rescaled to a reference intracranial volume.
  2. Site harmonisation: a ComBat-style location/scale correction per site, after
     removing the age and sex effect estimated across the whole consortium.
     This is the ComBat model without its empirical-Bayes shrinkage step.
  3. Standardisation with consortium mean/std; missing values become 0 plus a
     missing-value indicator column.

Steps 2 and 3 are fitted from per-site *sums* (counts, sums, sums of squares,
X^T X and X^T y). No site ever shares a patient row; the sums are the
"harmonisation sums" allowed by the egress guard (PRD figure 9).
The fitted parameters are frozen into the model artefact.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.data.cohort import LEGACY_MODEL_FEATURES, MODEL_FEATURES, REQUIRED_FEATURES, VOLUMETRIC_FEATURES

REFERENCE_ICV = 1_500_000.0


class MissingDataError(ValueError):
    """Raised when a record cannot be assessed because too much is missing (FR-08)."""


def icv_adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Rescale volumes to a 1,500 cm3 head. Volumes without an ICV are treated as missing."""
    out = df.copy()
    icv = pd.to_numeric(out.get("icv"), errors="coerce") if "icv" in out else pd.Series(np.nan, index=out.index)
    for name in VOLUMETRIC_FEATURES:
        if name in out:
            out[name] = pd.to_numeric(out[name], errors="coerce") / icv * REFERENCE_ICV
    return out


def _design(df: pd.DataFrame) -> np.ndarray:
    """Covariates whose effect harmonisation must keep: intercept, age (centred), sex."""
    return np.column_stack([np.ones(len(df)), df["age"].to_numpy(float) - 73.0, df["sex"].to_numpy(float)])


# --- Site side: each function returns sums only -------------------------------------------

def regression_sums(df: pd.DataFrame) -> Dict[str, Dict[str, list]]:
    """Per volumetric feature: X^T X, X^T y and n over the site's complete rows."""
    adjusted = icv_adjust(df)
    sums = {}
    for name in VOLUMETRIC_FEATURES:
        rows = adjusted[[name, "age", "sex"]].dropna()
        X, y = _design(rows), rows[name].to_numpy(float)
        sums[name] = {"xtx": (X.T @ X).tolist(), "xty": (X.T @ y).tolist(), "n": float(len(rows))}
    return sums


def residual_sums(df: pd.DataFrame, beta: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """Per volumetric feature: count, sum and sum of squares of the covariate residuals."""
    adjusted = icv_adjust(df)
    sums = {}
    for name in VOLUMETRIC_FEATURES:
        rows = adjusted[[name, "age", "sex"]].dropna()
        resid = rows[name].to_numpy(float) - _design(rows) @ np.asarray(beta[name])
        sums[name] = {"n": float(len(resid)), "sum": float(resid.sum()), "sum_sq": float((resid ** 2).sum())}
    return sums


def moment_sums(df: pd.DataFrame, harmoniser: "FeaturePreprocessor", site_id: str) -> Dict[str, Dict[str, float]]:
    """Per model feature: count, sum and sum of squares after ICV adjustment and harmonisation."""
    values = harmoniser.harmonise(df, site_id)
    sums = {}
    for name in MODEL_FEATURES:
        col = values[name].dropna().to_numpy(float)
        sums[name] = {"n": float(len(col)), "sum": float(col.sum()), "sum_sq": float((col ** 2).sum())}
    return sums


# --- Server side: combine the sums --------------------------------------------------------

def solve_regression(site_sums: Dict[str, dict]) -> Dict[str, List[float]]:
    beta = {}
    for name in VOLUMETRIC_FEATURES:
        xtx = sum(np.asarray(s[name]["xtx"]) for s in site_sums.values())
        xty = sum(np.asarray(s[name]["xty"]) for s in site_sums.values())
        beta[name] = np.linalg.lstsq(xtx + 1e-6 * np.eye(3), xty, rcond=None)[0].tolist()
    return beta


def site_location_scale(site_sums: Dict[str, dict]) -> Tuple[Dict[str, Dict[str, List[float]]], Dict[str, float]]:
    """Site mean/std of residuals (gamma, delta) and the pooled within-site residual std."""
    site_params: Dict[str, Dict[str, List[float]]] = {}
    pooled_std: Dict[str, float] = {}
    for name in VOLUMETRIC_FEATURES:
        within_ss, total_n = 0.0, 0.0
        for site_id, sums in site_sums.items():
            s = sums[name]
            if s["n"] < 2:
                continue
            mean = s["sum"] / s["n"]
            var = max(s["sum_sq"] / s["n"] - mean ** 2, 1e-9)
            site_params.setdefault(site_id, {})[name] = [mean, float(np.sqrt(var))]
            within_ss += var * s["n"]
            total_n += s["n"]
        pooled_std[name] = float(np.sqrt(within_ss / max(total_n, 1.0)))
    return site_params, pooled_std


def pooled_missing_rates(site_sums: Dict[str, dict]) -> Dict[str, float]:
    """Share of records missing each feature, from the moment counts.

    The record count is the largest feature count: age and sex are present in every record.
    """
    counts = {name: sum(s[name]["n"] for s in site_sums.values()) for name in MODEL_FEATURES}
    total = max(counts.values())
    return {name: float(1 - n / total) if total else 0.0 for name, n in counts.items()}


def pooled_moments(site_sums: Dict[str, dict]) -> Tuple[Dict[str, float], Dict[str, float]]:
    means, stds = {}, {}
    for name in MODEL_FEATURES:
        n = sum(s[name]["n"] for s in site_sums.values())
        total = sum(s[name]["sum"] for s in site_sums.values())
        total_sq = sum(s[name]["sum_sq"] for s in site_sums.values())
        mean = total / n if n else 0.0
        var = total_sq / n - mean ** 2 if n else 1.0
        means[name] = float(mean)
        stds[name] = float(np.sqrt(var)) if var > 1e-12 else 1.0
    return means, stds


class FeaturePreprocessor:
    """Frozen preprocessing parameters, shipped inside every model artefact."""

    def __init__(
        self,
        beta: Dict[str, List[float]],
        site_params: Dict[str, Dict[str, List[float]]],
        pooled_std: Dict[str, float],
        means: Optional[Dict[str, float]] = None,
        stds: Optional[Dict[str, float]] = None,
        max_missing_fraction: float = 0.5,
        missing_rates: Optional[Dict[str, float]] = None,
        features: Optional[List[str]] = None,
    ) -> None:
        self.beta = beta
        self.site_params = site_params
        self.pooled_std = pooled_std
        self.means = means or {}
        self.stds = stds or {}
        self.max_missing_fraction = max_missing_fraction
        self.missing_rates = missing_rates or {}
        # The model inputs this preprocessor (and the model trained with it) uses, in order.
        self.features: List[str] = list(features) if features is not None else list(MODEL_FEATURES)

    @property
    def num_inputs(self) -> int:
        return 2 * len(self.features)

    def input_columns(self, feature: str) -> List[int]:
        """Model input columns that belong to one clinical feature: its value and its missing flag."""
        i = self.features.index(feature)
        return [i, len(self.features) + i]

    def reference_input(self) -> np.ndarray:
        """The consortium-average patient as a model input, used as the SHAP reference.

        Standardised values are 0 (the consortium mean); each missing-value flag is the share
        of consortium records missing that feature. With the flags at 0 instead, a measurement
        that is almost never taken (e.g. plasma p-tau217) would be blamed in every explanation
        for being "not measured".
        """
        flags = [self.missing_rates.get(name, 0.0) for name in self.features]
        return np.concatenate([np.zeros(len(self.features)), flags]).astype(np.float32)

    def harmonise(self, df: pd.DataFrame, site_id: str) -> pd.DataFrame:
        """ICV-adjust and site-harmonise. Records from a site without parameters are only ICV-adjusted."""
        out = icv_adjust(df)
        params = self.site_params.get(site_id)
        for name in VOLUMETRIC_FEATURES:
            if not params or name not in params:
                continue
            gamma, delta = params[name]
            fitted = _design(out) @ np.asarray(self.beta[name])
            resid = out[name].to_numpy(float) - fitted
            out[name] = fitted + (resid - gamma) / delta * self.pooled_std[name]
        return out

    def transform(self, df: pd.DataFrame, site_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (model inputs, missing mask). Inputs are [standardised values | missing flags]."""
        values = self.harmonise(df, site_id)
        raw = np.column_stack([pd.to_numeric(values[n], errors="coerce").to_numpy(float) for n in self.features])
        missing = np.isnan(raw)
        means = np.array([self.means[n] for n in self.features])
        stds = np.array([self.stds[n] for n in self.features])
        scaled = np.where(missing, 0.0, (raw - means) / stds)
        return np.hstack([scaled, missing.astype(float)]).astype(np.float32), missing

    def check_record(self, record: Dict[str, Optional[float]]) -> List[str]:
        """Validate one record for assessment. Returns the list of missing features (FR-08)."""
        absent_required = [n for n in REQUIRED_FEATURES if record.get(n) is None]
        if absent_required:
            raise MissingDataError(f"Required values missing: {', '.join(absent_required)}")
        has_volume = any(record.get(n) is not None for n in VOLUMETRIC_FEATURES if n in self.features)
        if has_volume and record.get("icv") is None:
            raise MissingDataError("Intracranial volume is required to adjust the brain volumes")
        missing = [n for n in self.features if record.get(n) is None]
        fraction = len(missing) / len(self.features)
        if fraction > self.max_missing_fraction:
            raise MissingDataError(
                f"{len(missing)} of {len(self.features)} values are missing "
                f"({fraction:.0%}); the limit is {self.max_missing_fraction:.0%}"
            )
        return missing

    def to_dict(self) -> dict:
        return {
            "method": "icv_adjust + combat_location_scale(age, sex) + standardise",
            "reference_icv": REFERENCE_ICV,
            "beta": self.beta,
            "site_params": self.site_params,
            "pooled_std": self.pooled_std,
            "means": self.means,
            "stds": self.stds,
            "max_missing_fraction": self.max_missing_fraction,
            "missing_rates": self.missing_rates,
            "features": self.features,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeaturePreprocessor":
        return cls(
            beta=data["beta"],
            site_params=data["site_params"],
            pooled_std=data["pooled_std"],
            means=data["means"],
            stds=data["stds"],
            max_missing_fraction=data.get("max_missing_fraction", 0.5),
            missing_rates=data.get("missing_rates"),
            # Artefacts saved before the feature list was stored were trained on the original 18 inputs.
            features=data.get("features", LEGACY_MODEL_FEATURES),
        )
