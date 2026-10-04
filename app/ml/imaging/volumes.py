"""Brain volumes from a T1 scan (imaging Option A, step 2), measured with FastSurfer.

FastSurfer (Deep-MI, Henschel et al. 2020) is a deep-learning FreeSurfer: same label numbers,
about a minute per scan on a GPU. It runs on Linux; on Windows it runs inside WSL. The command is
configurable with FEDXAI_FASTSURFER_CMD (see backend.core.config).

The volumes follow the definitions used for the ADNI cohort (app/ml/data/adni.py). Raw FastSurfer
numbers are not yet on the scale of the FreeSurfer releases the model was trained on: they are
reported as "uncalibrated" until step A3 fits that mapping on ADNI participants.
"""

import os
import shlex
import subprocess
from typing import Dict

import nibabel as nib
import numpy as np

# FreeSurfer colour-table labels (FreeSurferColorLUT), as written by FastSurfer's aparc.DKTatlas+aseg.
HIPPOCAMPUS = (17, 53)
ENTORHINAL = (1006, 2006)
VENTRICLES = (4, 5, 43, 44)  # lateral + inferior lateral, as in the ADNI cohort
NOT_BRAIN = (0, 4, 5, 14, 15, 24, 31, 43, 44, 63, 72)  # background, ventricles, CSF, choroid plexus

SEGMENTATION = os.path.join("mri", "aparc.DKTatlas+aseg.deep.mgz")
MASK = os.path.join("mri", "mask.mgz")


def volumes_from_segmentation(seg_path: str, mask_path: str) -> Dict[str, float]:
    """Volumes in mm3 from voxel counts of a FastSurfer segmentation and its brain mask."""
    seg = nib.load(seg_path)
    labels = np.asarray(seg.dataobj).astype(np.int32)
    voxel = float(np.prod(seg.header.get_zooms()[:3]))
    counts = dict(zip(*np.unique(labels, return_counts=True)))
    total = lambda ids: float(sum(counts.get(i, 0) for i in ids)) * voxel
    mask = nib.load(mask_path)
    return {
        "hippocampus": total(HIPPOCAMPUS),
        "entorhinal": total(ENTORHINAL),
        "ventricles": total(VENTRICLES),
        "whole_brain": float(sum(n for label, n in counts.items() if label not in NOT_BRAIN)) * voxel,
        # ponytail: brain-mask volume as an ICV stand-in; eTIV needs FreeSurfer's talairach step (licence)
        "icv": float(np.count_nonzero(np.asarray(mask.dataobj))) * float(np.prod(mask.header.get_zooms()[:3])),
    }


def _wsl_path(path: str) -> str:
    """C:\\a\\b -> /mnt/c/a/b, for a FastSurfer that runs inside WSL."""
    path = os.path.abspath(path)
    return f"/mnt/{path[0].lower()}{path[2:].replace(os.sep, '/')}"


def run_fastsurfer(t1_path: str, out_dir: str, command: str, log_path: str) -> Dict[str, float]:
    """Segment one T1 scan into out_dir/<sid>/ and return its volumes. Takes minutes."""
    os.makedirs(out_dir, exist_ok=True)
    sid = "subject"
    in_wsl = os.name == "nt" and command.lstrip().startswith("wsl")
    if os.name != "nt" or in_wsl:  # a bash command line
        path = lambda p: shlex.quote(_wsl_path(p) if in_wsl else os.path.abspath(p))
    else:  # a cmd.exe command line
        path = lambda p: subprocess.list2cmdline([os.path.abspath(p)])
    args = (f"--t1 {path(t1_path)} --sid {sid} --sd {path(out_dir)} "
            "--seg_only --no_cereb --no_hypothal --no_cc --threads 4")
    with open(log_path, "w", encoding="utf-8") as log:
        result = subprocess.run(command.format(args=args), shell=True, stdout=log, stderr=subprocess.STDOUT)
    subject = os.path.join(out_dir, sid)
    if result.returncode != 0 or not os.path.exists(os.path.join(subject, SEGMENTATION)):
        raise RuntimeError(f"FastSurfer failed (exit code {result.returncode}); see {os.path.basename(log_path)}")
    return volumes_from_segmentation(os.path.join(subject, SEGMENTATION), os.path.join(subject, MASK))
