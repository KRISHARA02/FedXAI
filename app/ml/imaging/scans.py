"""MRI scans for a visit: DICOM -> NIfTI, which series is which, basic quality checks, slice images.

Option A, step 1 of the imaging pipeline. Later steps measure the scans (brain volumes from T1,
white matter damage from FLAIR) and feed the numbers to the risk model.

Only the converted images and a minimal manifest are kept. Raw DICOM files and the converter's
sidecars carry identifying header fields (name, institution, dates) and are discarded.
"""

import glob
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional

import nibabel as nib
import numpy as np
from PIL import Image

KIND_LABELS: Dict[str, str] = {
    "t1": "T1 (MP-RAGE): brain shrinkage",
    "flair": "FLAIR: white matter damage",
    "t2star": "T2-Star: microbleeds",
    "pd_t2": "PD/T2: white matter damage, old strokes (older protocol)",
}

# Setup and calibration series that carry no diagnostic information.
_SKIP = re.compile(r"locali[sz]er|scout|survey|calibration|field[ _-]?map|\bb1\b|cal[ _-]|smartbrain|aahead", re.I)
_RULES = [  # first match wins
    ("flair", re.compile(r"flair", re.I)),
    ("t2star", re.compile(r"t2[ _-]?\*|t2[ _-]?star|\bswi\b|\bgre\b", re.I)),
    ("t1", re.compile(r"mp[ _-]?rage|ir[ _-]?f?spgr|bravo|t1", re.I)),
    ("pd_t2", re.compile(r"\bpd|double[ _-]?tse|dual|t2", re.I)),
]
_REPEAT = re.compile(r"repeat", re.I)


def classify(description: str) -> Optional[str]:
    """Scan type from the DICOM series description, or None for series we do not use."""
    if not description or _SKIP.search(description):
        return None
    return next((kind for kind, pattern in _RULES if pattern.search(description)), None)


def _quality(kind: str, shape: List[int], zooms: List[float]) -> List[str]:
    if kind == "t1" and (min(shape) < 100 or max(zooms) > 1.5):
        return ["Not a 3D scan with about 1 mm voxels: brain volumes cannot be measured reliably from it."]
    if kind != "t1" and max(zooms) > 6:
        return ["Very thick slices: small lesions may be missed."]
    return []


def convert_dicom(dicom_dir: str, out_dir: str, converter: Optional[str] = None) -> List[dict]:
    """Convert every DICOM series under dicom_dir and keep one series per scan type in out_dir.

    Returns the manifest: one entry per kept image (several for a multi-echo series). A repeated
    acquisition (e.g. "MPRAGE_REPEAT") is used only when the original is missing.
    """
    if converter is None:
        import dcm2niix
        converter = dcm2niix.bin
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([converter, "-z", "y", "-ba", "y", "-f", "%s_%d", "-o", tmp, dicom_dir],
                                capture_output=True, text=True)
        if result.returncode not in (0, 8):  # 8 = some files were not images, which is fine
            raise ValueError(f"The DICOM files could not be converted (dcm2niix exit code {result.returncode}).")

        # kind -> series number -> images of that series
        series: Dict[str, Dict[str, List[dict]]] = {}
        for sidecar in sorted(glob.glob(os.path.join(tmp, "*.json"))):
            nifti = sidecar[:-5] + ".nii.gz"
            if not os.path.exists(nifti):
                continue
            with open(sidecar, encoding="utf-8") as f:
                meta = json.load(f)
            description = meta.get("SeriesDescription") or meta.get("ProtocolName") or ""
            kind = classify(description)
            if kind is None:
                continue
            img = nib.load(nifti)
            series.setdefault(kind, {}).setdefault(str(meta.get("SeriesNumber")), []).append({
                "src": nifti, "kind": kind, "label": KIND_LABELS[kind], "series_description": description,
                "echo": meta.get("EchoNumber"),
                "shape": [int(s) for s in img.shape[:3]],
                "voxel_mm": [round(float(z), 2) for z in img.header.get_zooms()[:3]],
                "manufacturer": meta.get("Manufacturer"), "field_strength_t": meta.get("MagneticFieldStrength"),
            })

        manifest = []
        for kind in sorted(series):
            # Originals before repeats, then the earliest series.
            pick = min(series[kind].values(), key=lambda imgs: (bool(_REPEAT.search(imgs[0]["series_description"])), imgs[0]["src"]))
            for i, entry in enumerate(sorted(pick, key=lambda e: e["echo"] or 0)):
                entry["file"] = f"{kind}.nii.gz" if i == 0 else f"{kind}_echo{i + 1}.nii.gz"
                shutil.move(entry.pop("src"), os.path.join(out_dir, entry["file"]))
                entry["warnings"] = _quality(kind, entry["shape"], entry["voxel_mm"])
                manifest.append(entry)
    return manifest


PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}


def _canonical(nifti_path: str):
    return nib.as_closest_canonical(nib.load(nifti_path))  # RAS: x right, y anterior, z superior


def slice_count(nifti_path: str) -> Dict[str, int]:
    shape = _canonical(nifti_path).shape
    return {plane: int(shape[axis]) for plane, axis in PLANES.items()}


def render_slice(nifti_path: str, plane: str, index: Optional[int] = None) -> bytes:
    """One slice as a greyscale PNG in radiological view, stretched to true proportions."""
    img = _canonical(nifti_path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    axis = PLANES[plane]
    index = data.shape[axis] // 2 if index is None else max(0, min(data.shape[axis] - 1, index))
    sl = np.take(data, index, axis=axis)
    lo, hi = np.percentile(sl, (1, 99.5)) if sl.any() else (0.0, 1.0)
    sl = np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1)
    # Superior (or anterior) at the top; patient's right on the viewer's left; sagittal faces left.
    sl = np.fliplr(np.rot90(sl))
    zooms = [float(z) for i, z in enumerate(img.header.get_zooms()[:3]) if i != axis]
    pixel_mm = min(zooms)
    size = (round(sl.shape[1] * zooms[0] / pixel_mm), round(sl.shape[0] * zooms[1] / pixel_mm))
    buf = io.BytesIO()
    Image.fromarray((sl * 255).astype(np.uint8)).resize(size, Image.BILINEAR).save(buf, format="PNG")
    return buf.getvalue()
