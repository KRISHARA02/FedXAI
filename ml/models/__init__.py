"""Model Architecture Package for FedXAI."""

from ml.models.base import BaseClinicalNet, BaseMRIEncoder, BaseMultimodalFusionModel
from ml.models.clinical_classifier import ClinicalClassifier, ClinicalNetwork
from ml.models.clinical_encoder import ClinicalEncoder
from ml.models.fusion import MultimodalFusionModel
from ml.models.mri_classifier import MRIClassifier, MRINetwork
from ml.models.mri_encoder import MRIEncoder

__all__ = [
    "BaseMRIEncoder",
    "BaseClinicalNet",
    "BaseMultimodalFusionModel",
    "MRIEncoder",
    "MRIClassifier",
    "MRINetwork",
    "ClinicalEncoder",
    "ClinicalClassifier",
    "ClinicalNetwork",
    "MultimodalFusionModel",
]
