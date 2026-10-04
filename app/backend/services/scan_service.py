"""MRI scans attached to a visit. They stay on this node: data/scans/visit_<id>/.

Upload: one zip of the visit's DICOM files. It is converted to NIfTI, the useful series are kept
(T1, FLAIR, T2-Star, PD/T2) and the raw DICOM is discarded.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
from typing import BinaryIO

import numpy as np
import pandas as pd
import pydicom

from backend.core import audit
from backend.core.config import settings
from backend.core.database import get_connection
from backend.services.clinical_service import get_visit
from ml.data.cohort import load_site_records
from ml.imaging.scans import PLANES, convert_dicom, render_slice, slice_count
from ml.imaging import calibration
from ml.imaging.volumes import run_fastsurfer

MAX_FILES = 20_000
_gpu = threading.Lock()  # one FastSurfer run at a time on this node
_measuring: set = set()  # visit ids measured by this process (a restart interrupts them)
_manifest_lock = threading.Lock()
MAX_UNZIPPED_BYTES = 3 * 1024 ** 3  # guards against zip bombs


def _visit_dir(visit_id: int) -> str:
    return os.path.join(settings.DATA_DIR, "scans", f"visit_{visit_id}")


def _manifest_path(visit_id: int) -> str:
    return os.path.join(_visit_dir(visit_id), "manifest.json")


def _read(visit_id: int) -> dict:
    path = _manifest_path(visit_id)
    if not os.path.exists(path):
        return {"visit_id": visit_id, "scans": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _update(visit_id: int, **fields) -> dict:
    with _manifest_lock:
        manifest = _read(visit_id)
        manifest.update(fields)
        with open(_manifest_path(visit_id), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return manifest


def get_scans(visit_id: int) -> dict:
    visit = get_visit(visit_id)  # 404 for an unknown visit
    manifest = _read(visit_id)
    m = manifest.get("measurement")
    if m and m["status"] == "running" and visit_id not in _measuring:
        manifest["measurement"] = {**m, "status": "failed", "error": "Interrupted: the server restarted. Measure again."}
    if m:
        with get_connection() as conn:
            patient = conn.execute("SELECT sex, birth_year FROM patients WHERE id = ?", (visit["patient_id"],)).fetchone()
        age = int(visit["visit_date"][:4]) - patient["birth_year"]
        records = load_site_records(settings.NODE_SITE_ID, settings.DATA_DIR)
        manifest["normal_ranges"] = normal_ranges(records, age, patient["sex"])
    return manifest


VOLUME_FIELDS = ("hippocampus", "entorhinal", "ventricles", "whole_brain", "icv")


def normal_ranges(records: pd.DataFrame, age: float, sex: int, min_people: int = 30) -> dict:
    """Per brain volume, the 5th / 50th / 95th percentile among cognitively normal people of this node's
    cohort of the same sex and similar age (within 5 years, widened to 10, then any age, until at least
    `min_people` qualify). Local records only; nothing leaves the node."""
    normal = records[(records["diagnosis"] == "CN") & (records["sex"] == sex)]
    for window in (5, 10, None):
        group = normal if window is None else normal[(normal["age"] - age).abs() <= window]
        if len(group.dropna(subset=list(VOLUME_FIELDS), how="all")) >= min_people or window is None:
            break
    result = {}
    for name in VOLUME_FIELDS:
        values = group[name].dropna()
        if len(values):
            low, median, high = np.percentile(values, [5, 50, 95])
            result[name] = {"low": round(float(low)), "median": round(float(median)), "high": round(float(high)), "n": int(len(values))}
    return {"age_window": window, "age": age, "sex": sex, "volumes": result}


def _calibration() -> dict | None:
    """FastSurfer -> FreeSurfer v6 lines from scripts/calibrate_fastsurfer.py, if fitted on this node."""
    path = os.path.join(settings.DATA_DIR, "calibration", "fastsurfer.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def measure(visit_id: int, user: dict) -> dict:
    """Start measuring brain volumes from the visit's T1 scan in the background."""
    manifest = get_scans(visit_id)
    t1 = next((s for s in manifest["scans"] if s["kind"] == "t1"), None)
    if t1 is None:
        raise ValueError("This visit has no T1 (MP-RAGE) scan to measure.")
    if visit_id in _measuring:
        raise ValueError("This scan is already being measured.")
    if not _gpu.acquire(blocking=False):
        raise ValueError("Another scan is being measured on this node. Try again in a few minutes.")
    _measuring.add(visit_id)
    started = _update(visit_id, measurement={"status": "running", "started_at": _now(), "by": user["username"]})

    def work() -> None:
        folder = _visit_dir(visit_id)
        try:
            raw = run_fastsurfer(os.path.join(folder, t1["file"]), os.path.join(folder, "fastsurfer"),
                                 settings.FASTSURFER_CMD, os.path.join(folder, "fastsurfer.log"))
            calib = _calibration()
            volumes = calibration.apply(raw, calib) if calib else raw
            result = {"status": "done", "volumes": {k: round(v) for k, v in volumes.items()},
                      "raw_volumes": {k: round(v) for k, v in raw.items()},
                      "calibrated": bool(calib) and set(calib["regions"]) >= set(raw),
                      "calibration_fitted_at": calib.get("fitted_at") if calib else None}
            audit.record(user["username"], "scans_measured", f"visit:{visit_id}")
        except Exception as exc:  # reported on the visit; the node keeps serving
            result = {"status": "failed", "error": str(exc)}
        try:
            _update(visit_id, measurement={**started["measurement"], **result, "finished_at": _now()})
        finally:
            _measuring.discard(visit_id)
            _gpu.release()

    threading.Thread(target=work, daemon=True, name=f"fastsurfer-visit-{visit_id}").start()
    return started


def upload_scans(visit_id: int, stream: BinaryIO, user: dict) -> dict:
    """Replace the visit's scans with the DICOM series in an uploaded zip."""
    get_visit(visit_id)
    if visit_id in _measuring:
        raise ValueError("This visit's scan is being measured. Upload again when it has finished.")
    with tempfile.TemporaryDirectory() as tmp:
        dicom_dir = _unpack(stream, tmp)
        staging = os.path.join(tmp, "nifti")
        scans = convert_dicom(dicom_dir, staging)
        if not scans:
            raise ValueError("No usable MRI series found. Expected T1 (MP-RAGE), FLAIR, T2-Star or PD/T2 scans.")
        for scan in scans:
            scan["slices"] = slice_count(os.path.join(staging, scan["file"]))
        manifest = {"visit_id": visit_id, "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "uploaded_by": user["username"], "scans": scans}
        with open(os.path.join(staging, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        target = _visit_dir(visit_id)
        if os.path.isdir(target):
            shutil.rmtree(target)  # a new upload replaces the visit's earlier scans
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.move(staging, target)
    audit.record(user["username"], "scans_uploaded", f"visit:{visit_id}", kinds=[s["kind"] for s in scans])
    return manifest


def scan_slice(visit_id: int, file: str, plane: str, index: int | None) -> bytes:
    if plane not in PLANES:
        raise ValueError(f"Plane must be one of {', '.join(PLANES)}")
    if file not in {s["file"] for s in get_scans(visit_id)["scans"]}:
        raise ValueError(f"Visit {visit_id} has no scan {file}")
    return render_slice(os.path.join(_visit_dir(visit_id), file), plane, index)


def _unpack(stream: BinaryIO, tmp: str) -> str:
    """Save an uploaded zip of DICOM files into `tmp`, with the size and file-count limits; returns the folder."""
    archive = os.path.join(tmp, "upload.zip")
    written = 0
    with open(archive, "wb") as out:
        while chunk := stream.read(1024 * 1024):
            written += len(chunk)
            if written > settings.MAX_SCAN_UPLOAD_BYTES:
                raise ValueError(f"The upload is larger than {settings.MAX_SCAN_UPLOAD_BYTES // 1024 ** 2} MB.")
            out.write(chunk)
    if not zipfile.is_zipfile(archive):
        raise ValueError("Upload a .zip file containing the visit's DICOM files.")
    dicom_dir = os.path.join(tmp, "dicom")
    os.makedirs(dicom_dir)
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > MAX_FILES or sum(m.file_size for m in members) > MAX_UNZIPPED_BYTES:
            raise ValueError("The zip has too many files or is too large once unpacked.")
        for i, member in enumerate(members):  # flat, generated names: no path from the zip is used
            with zf.open(member) as src, open(os.path.join(dicom_dir, f"{i:05d}.dcm"), "wb") as dst:
                shutil.copyfileobj(src, dst)
    return dicom_dir


def patient_details_from_scan(stream: BinaryIO, user: dict) -> dict:
    """Read the patient fields of a DICOM header to pre-fill registration. Nothing is stored; the clinician
    checks and saves. Fields the header does not carry come back as None."""
    with tempfile.TemporaryDirectory() as tmp:
        dicom_dir = _unpack(stream, tmp)
        header = None
        for name in sorted(os.listdir(dicom_dir)):
            try:
                ds = pydicom.dcmread(os.path.join(dicom_dir, name), stop_before_pixels=True)
            except Exception:  # not a DICOM file (e.g. a DICOMDIR or a readme in the zip)
                continue
            if "PatientName" in ds or "PatientID" in ds:
                header = ds
                break
    if header is None:
        raise ValueError("No DICOM file with patient details was found in the zip.")
    details = dicom_patient_details(header)
    audit.record(user["username"], "scan_details_read", None, fields=[k for k, v in details.items() if v is not None])
    return details


def dicom_patient_details(ds) -> dict:
    name = ds.get("PatientName")
    full_name = " ".join(p.strip().title() for p in [name.given_name, name.family_name] if p and p.strip()) if name else ""
    sex = {"F": 0, "M": 1}.get(str(ds.get("PatientSex", "")).upper())
    birth = str(ds.get("PatientBirthDate", "") or "")
    birth_year = int(birth[:4]) if len(birth) >= 4 and birth[:4].isdigit() else None
    age = str(ds.get("PatientAge", "") or "")  # e.g. "072Y"; used when the birth date was removed
    study = str(ds.get("StudyDate", "") or "")
    if birth_year is None and age.endswith("Y") and age[:-1].isdigit() and study[:4].isdigit():
        birth_year = int(study[:4]) - int(age[:-1])
    code = str(ds.get("PatientID", "") or "").strip()
    return {
        "full_name": full_name or None,
        "patient_code": code if re.fullmatch(r"[A-Za-z0-9\-]{3,20}", code) else None,
        "sex": sex,
        "birth_year": birth_year if birth_year and 1910 <= birth_year <= 2000 else None,
    }
