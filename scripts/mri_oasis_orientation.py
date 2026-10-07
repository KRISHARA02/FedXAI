"""How OASIS_PERM / OASIS_FLIP in train_adni_mri.py were chosen: every axis order / flip of one OASIS-2 raw scan is
registered to the template; the best mutual-information score wins (run from the repo root, needs the OASIS tar)."""
import sys, io, tarfile, itertools; sys.path.insert(0, "scripts")
import numpy as np, nibabel as nib, train_adni_mri as t
from PIL import Image
tf = tarfile.open("../Dataset/OAS2_RAW_PART1.tar.gz", "r|gz"); got = {}
for m in tf:
    if m.name.endswith(("mpr-1.nifti.hdr", "mpr-1.nifti.img")): got[m.name[-3:]] = tf.extractfile(m).read()
    if len(got) == 2: break
img = nib.AnalyzeImage.from_file_map({"header": nib.FileHolder(fileobj=io.BytesIO(got["hdr"])), "image": nib.FileHolder(fileobj=io.BytesIO(got["img"]))})
raw = np.asarray(img.dataobj).squeeze().astype(np.float32); zooms = np.array(img.header.get_zooms()[:3])
tpl = np.load(t.MODEL_DIR / "template.npy")
res = []
for perm in [(2, 0, 1), (2, 1, 0)]:                       # x = axis 2 (128 sagittal slices); y,z from axes 0/1
    for flips in itertools.product([0, 1], repeat=3):
        v = raw.transpose(perm); sp = zooms[list(perm)]
        for i, f in enumerate(flips):
            if f: v = np.flip(v, i)
        cube = t.fit_cube(np.ascontiguousarray(v), sp)
        out, mi = t._register((cube, tpl))
        res.append((mi, perm, flips, out))
        print(perm, flips, round(mi, 3), flush=True)
res.sort(key=lambda r: r[0])
print("BEST", res[0][1], res[0][2], round(res[0][0], 3), "next", round(res[1][0], 3), res[1][1], res[1][2])
b = res[0][3].astype(float)
ims = [np.concatenate([b[40].T[::-1], b[:, 40].T[::-1], b[:, :, 40].T[::-1]], 1), np.concatenate([tpl[40].T[::-1], tpl[:, 40].T[::-1], tpl[:, :, 40].T[::-1]], 1)]
Image.fromarray((np.clip(np.concatenate(ims, 0), 0, 1) * 255).astype(np.uint8)).save(str(t.EXP / "oasis_check.png"))
