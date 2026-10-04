"""Stand-in for run_fastsurfer.sh in tests: writes a known segmentation and brain mask.

Volumes (1 mm voxels): hippocampus 3000, entorhinal 1500, ventricles 20000, mask 1_000_000 mm3;
whole brain = every labelled voxel except ventricles = 3000 + 1500 + 500_000 (white matter 2).
"""

import argparse
import os

import nibabel as nib
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--t1")
parser.add_argument("--sid")
parser.add_argument("--sd")
args, _ = parser.parse_known_args()
assert os.path.exists(args.t1), args.t1

mri = os.path.join(args.sd, args.sid, "mri")
os.makedirs(mri, exist_ok=True)
seg = np.zeros(1_100_000, dtype=np.int32)
seg[:1500], seg[1500:3000] = 17, 53  # hippocampi
seg[3000:3750], seg[3750:4500] = 1006, 2006  # entorhinal cortex
seg[4500:24500] = 4  # lateral ventricle
seg[24500:524500] = 2  # white matter
affine = np.eye(4)
nib.save(nib.MGHImage(seg.reshape(110, 100, 100), affine), os.path.join(mri, "aparc.DKTatlas+aseg.deep.mgz"))
mask = np.zeros(1_100_000, dtype=np.uint8)
mask[:1_000_000] = 1
nib.save(nib.MGHImage(mask.reshape(110, 100, 100), affine), os.path.join(mri, "mask.mgz"))
print("fake FastSurfer done")
