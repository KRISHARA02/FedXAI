"""Test patient diagnosis endpoint and real-time multimodal XAI generation."""

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)


def test_diagnose_patient_success():
    """Test POST /api/v1/explainability/diagnose returns multimodal prediction, Grad-CAM, and SHAP."""
    payload = {
        "age": 74.0,
        "gender": "female",
        "mmse": 24.0,
        "cdr_sb": 2.0,
        "adas_cog13": 22.0,
        "faq": 5.0,
        "apoe4": 1,
        "mri_source": "synthetic",
    }
    response = client.post(
        "/api/explainability/diagnose",
        json=payload,
        headers={"Authorization": "Bearer fedxai_demo_key_2026"},
    )
    assert response.status_code == 200, response.text
    data = response.json()

    # Check prediction block
    assert "prediction" in data
    assert "class_name" in data["prediction"]
    assert "confidence" in data["prediction"]
    assert "probabilities" in data["prediction"]

    # Check 3D Grad-CAM imaging block
    assert "imaging_explanation" in data
    assert "slice_images" in data["imaging_explanation"]
    assert "axial" in data["imaging_explanation"]["slice_images"]
    assert "sagittal" in data["imaging_explanation"]["slice_images"]
    assert "coronal" in data["imaging_explanation"]["slice_images"]

    # Check tabular SHAP block
    assert "clinical_explanation" in data
    assert "features" in data["clinical_explanation"]
    assert len(data["clinical_explanation"]["features"]) > 0

    # Check multimodal contribution block
    assert "multimodal_explanation" in data
    assert "contributions" in data["multimodal_explanation"]
    assert "mri_percentage" in data["multimodal_explanation"]["contributions"]
    assert "clinical_percentage" in data["multimodal_explanation"]["contributions"]


def test_diagnose_patient_validation_error():
    """Test validation reject on invalid clinical scores (e.g. MMSE > 30)."""
    payload = {
        "age": 74.0,
        "gender": "female",
        "mmse": 35.0,  # Invalid: max is 30
        "cdr_sb": 2.0,
        "adas_cog13": 22.0,
        "faq": 5.0,
        "apoe4": 1,
    }
    response = client.post(
        "/api/explainability/diagnose",
        json=payload,
        headers={"Authorization": "Bearer fedxai_demo_key_2026"},
    )
    assert response.status_code == 422
