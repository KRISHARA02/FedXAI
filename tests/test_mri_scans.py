"""MRI scan upload (imaging Option A, step 1): DICOM zip -> NIfTI per scan type, slices, safety checks."""

import io
import json
import os
import zipfile

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from backend.core.config import settings
from ml.imaging.scans import classify


def _series(description: str, slices: int, size: int, thickness: float, series_number: int):
    """A small synthetic axial MR series as (filename, bytes) pairs. Patient name is fake PHI."""
    series_uid, study_uid, frame_uid = generate_uid(), "1.2.3.4", generate_uid()
    files = []
    for k in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
        ds.Modality, ds.Manufacturer, ds.MagneticFieldStrength = "MR", "TestVendor", 3
        ds.PatientName, ds.PatientID, ds.StudyDate = "Doe^Jane", "PHI-123", "20240101"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.SeriesDescription, ds.SeriesNumber, ds.InstanceNumber = description, series_number, k + 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, k * thickness]
        ds.PixelSpacing, ds.SliceThickness = [1.0, 1.0], thickness
        ds.Rows = ds.Columns = size
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        yy, xx = np.mgrid[:size, :size]
        ds.PixelData = ((np.hypot(yy - size / 2, xx - size / 2) < size / 3) * (100 + k)).astype(np.uint16).tobytes()
        buf = io.BytesIO()
        pydicom.dcmwrite(buf, ds, enforce_file_format=True)
        files.append((f"{description}/{k}.dcm", buf.getvalue()))
    return files


def _zip(files) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files:
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = settings.DATA_DIR
    settings.DATA_DIR = str(tmp_path_factory.mktemp("node"))
    from backend import main

    with TestClient(main.app) as test_client:
        yield test_client
    settings.DATA_DIR = original
    main._rate_limit_store.clear()


def test_series_names_from_adni_are_classified():
    assert classify("MPRAGE") == classify("MP-RAGE_REPEAT") == classify("Accelerated Sagittal MPRAGE") == "t1"
    assert classify("Axial T2-FLAIR") == classify("Sagittal 3D FLAIR") == "flair"
    assert classify("Axial T2-Star") == classify("Axial_T2_STAR") == "t2star"
    assert classify("Axial PD/T2 FSE") == classify("Double_TSE") == "pd_t2"
    assert classify("3 Plane Localizer") is classify("Field Mapping") is classify("Calibration Scan") is None


def _clinician_and_visit(client):
    headers = {"Authorization": "Bearer " + client.post(
        "/api/auth/login", json={"username": "dr.rao", "password": settings.DEMO_PASSWORD}).json()["token"]}
    patient_id = client.get("/api/patients", headers=headers).json()[0]["id"]
    return headers, client.get(f"/api/patients/{patient_id}", headers=headers).json()["visits"][0]["id"]


def test_upload_converts_scans_and_drops_identifiers(client):
    headers, visit_id = _clinician_and_visit(client)
    assert client.get(f"/api/visits/{visit_id}/scans", headers=headers).json()["scans"] == []
    upload = _zip(_series("MPRAGE", 24, 64, 1.0, 2) + _series("Axial T2-FLAIR", 8, 64, 5.0, 3)
                  + _series("3 Plane Localizer", 3, 32, 10.0, 1))
    r = client.post(f"/api/visits/{visit_id}/scans", headers=headers, files={"file": ("visit.zip", upload, "application/zip")})
    assert r.status_code == 201, r.text
    scans = {s["kind"]: s for s in r.json()["scans"]}
    assert set(scans) == {"t1", "flair"}  # the localizer is dropped
    assert scans["t1"]["warnings"]  # 24 slices of 64 px is not a usable 3D T1
    assert scans["flair"]["slices"]["axial"] == 8

    png = client.get(f"/api/visits/{visit_id}/scans/flair.nii.gz/slice?plane=axial&index=3", headers=headers)
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get(f"/api/visits/{visit_id}/scans/other.nii.gz/slice", headers=headers).status_code == 400

    # Only the converted images and the manifest are kept; no DICOM header text survives.
    stored = os.path.join(settings.DATA_DIR, "scans", f"visit_{visit_id}")
    assert sorted(os.listdir(stored)) == ["flair.nii.gz", "manifest.json", "t1.nii.gz"]
    manifest = open(os.path.join(stored, "manifest.json"), encoding="utf-8").read()
    assert "Doe" not in manifest and "PHI-123" not in manifest


def test_brain_volumes_are_measured_from_t1(client, monkeypatch):
    import sys
    import time

    headers, visit_id = _clinician_and_visit(client)
    fake = os.path.join(os.path.dirname(__file__), "fake_fastsurfer.py")
    monkeypatch.setattr(settings, "FASTSURFER_CMD", f'"{sys.executable}" "{fake}" {{args}}')
    upload = _zip(_series("MPRAGE", 24, 64, 1.0, 2))
    assert client.post(f"/api/visits/{visit_id}/scans", headers=headers,
                       files={"file": ("visit.zip", upload, "application/zip")}).status_code == 201

    started = client.post(f"/api/visits/{visit_id}/scans/measure", headers=headers)
    assert started.status_code == 202 and started.json()["measurement"]["status"] == "running"
    deadline = time.time() + 60
    while (m := client.get(f"/api/visits/{visit_id}/scans", headers=headers).json()["measurement"])["status"] == "running":
        assert time.time() < deadline
        time.sleep(0.2)
    assert m["status"] == "done", m
    assert m["volumes"] == {"hippocampus": 3000, "entorhinal": 1500, "ventricles": 20000,
                            "whole_brain": 504500, "icv": 1000000}
    assert m["calibrated"] is False
    ranges = client.get(f"/api/visits/{visit_id}/scans", headers=headers).json()["normal_ranges"]
    hippo = ranges["volumes"]["hippocampus"]
    assert hippo["low"] < hippo["median"] < hippo["high"] and hippo["n"] >= 30

    # With a calibration fitted on this node, new measurements are put on the model's scale.
    calib_dir = os.path.join(settings.DATA_DIR, "calibration")
    os.makedirs(calib_dir, exist_ok=True)
    with open(os.path.join(calib_dir, "fastsurfer.json"), "w", encoding="utf-8") as f:
        json.dump({"fitted_at": "2026-10-03T00:00:00+00:00",
                   "regions": {r: {"slope": 1.1, "intercept": 100.0} for r in m["volumes"]}}, f)
    try:
        client.post(f"/api/visits/{visit_id}/scans/measure", headers=headers)
        deadline = time.time() + 60
        while (m := client.get(f"/api/visits/{visit_id}/scans", headers=headers).json()["measurement"])["status"] == "running":
            assert time.time() < deadline
            time.sleep(0.2)
    finally:
        os.remove(os.path.join(calib_dir, "fastsurfer.json"))
    assert m["calibrated"] is True and m["raw_volumes"]["hippocampus"] == 3000
    assert m["volumes"]["hippocampus"] == 3400  # 100 + 1.1 * 3000

    flair_only = _zip(_series("Axial T2-FLAIR", 8, 64, 5.0, 3))
    client.post(f"/api/visits/{visit_id}/scans", headers=headers, files={"file": ("v.zip", flair_only, "application/zip")})
    assert client.post(f"/api/visits/{visit_id}/scans/measure", headers=headers).status_code == 400  # no T1


def test_registration_is_prefilled_from_a_scan_header(client):
    headers, _ = _clinician_and_visit(client)
    upload = _zip(_series("MPRAGE", 2, 16, 1.0, 2))
    r = client.post("/api/patients/details-from-scan", headers=headers, files={"file": ("scan.zip", upload, "application/zip")})
    assert r.status_code == 200, r.text
    assert r.json() == {"full_name": "Jane Doe", "patient_code": "PHI-123", "sex": None, "birth_year": None}
    stored = os.path.join(settings.DATA_DIR, "scans")
    assert not os.path.exists(stored) or not any("Doe" in open(os.path.join(d, f), errors="ignore").read()
                                                  for d, _, fs in os.walk(stored) for f in fs if f.endswith(".json"))
    bad = client.post("/api/patients/details-from-scan", headers=headers, files={"file": ("x.zip", _zip([("a.txt", b"hi")]), "application/zip")})
    assert bad.status_code == 400


def test_dicom_header_fields_are_mapped():
    from pydicom.dataset import Dataset
    from backend.services.scan_service import dicom_patient_details

    ds = Dataset()
    ds.PatientName, ds.PatientSex, ds.PatientBirthDate, ds.PatientID = "VERMA^ASHA", "F", "19480312", "../../etc"
    assert dicom_patient_details(ds) == {"full_name": "Asha Verma", "patient_code": None, "sex": 0, "birth_year": 1948}
    anonymised = Dataset()
    anonymised.PatientAge, anonymised.StudyDate, anonymised.PatientSex = "072Y", "20240101", "M"
    assert dicom_patient_details(anonymised) == {"full_name": None, "patient_code": None, "sex": 1, "birth_year": 1952}


def test_normal_ranges_match_sex_and_age():
    import pandas as pd
    from backend.services.scan_service import normal_ranges

    rows = [{"diagnosis": "CN", "sex": 0, "age": 70 + i % 10, "hippocampus": 3000 + i, "entorhinal": None, "ventricles": None,
             "whole_brain": None, "icv": None} for i in range(40)]
    rows += [{"diagnosis": "CN", "sex": 1, "age": 72, "hippocampus": 9000, "entorhinal": None, "ventricles": None,
              "whole_brain": None, "icv": None} for _ in range(40)]  # other sex: must be ignored
    rows += [{"diagnosis": "AD", "sex": 0, "age": 72, "hippocampus": 100, "entorhinal": None, "ventricles": None,
              "whole_brain": None, "icv": None} for _ in range(40)]  # not cognitively normal: ignored
    result = normal_ranges(pd.DataFrame(rows), age=74, sex=0)
    hippo = result["volumes"]["hippocampus"]
    assert result["age_window"] == 5 and hippo["n"] == 40 and 3000 <= hippo["low"] < hippo["high"] <= 3039
    assert "entorhinal" not in result["volumes"]  # nobody measured: no range rather than a made-up one


def test_bad_uploads_are_rejected(client):
    headers, visit_id = _clinician_and_visit(client)
    not_zip = client.post(f"/api/visits/{visit_id}/scans", headers=headers, files={"file": ("x.zip", b"hello", "application/zip")})
    assert not_zip.status_code == 400
    only_localizer = _zip(_series("3 Plane Localizer", 3, 32, 10.0, 1))
    r = client.post(f"/api/visits/{visit_id}/scans", headers=headers, files={"file": ("x.zip", only_localizer, "application/zip")})
    assert r.status_code == 400 and "No usable MRI series" in r.json()["detail"]
    assert client.post("/api/visits/999999/scans", headers=headers,
                       files={"file": ("x.zip", only_localizer, "application/zip")}).status_code == 404
