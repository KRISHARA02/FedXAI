"""3D Grad-CAM of the MRI ResNet (model_<tag>.pt) on the held-out test scans: where does it look?

    python scripts/mri_gradcam_iou.py --tag v4_resnet        (WSL / CUDA)

Grad-CAM on layer4 for the predicted class, upsampled to the brain crop. Its top 10 % brain voxels are compared
with the FastSurfer atlas regions Alzheimer's disease affects first (hippocampus, amygdala, entorhinal,
parahippocampal, inferior/middle temporal cortex, inferior lateral ventricles):
  region IoU      |top-10% ∩ AD regions| / |top-10% ∪ AD regions|, mean over test scans
  in AD regions   fraction of the top-10% voxels inside AD regions (chance = AD share of the brain)
  between sites   IoU of the top-10% masks of each dataset's mean Grad-CAM (ADNI, OASIS-2, OASIS-1)
Writes experiments/adni_mri/gradcam_<tag>.json.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_adni_mri as T  # noqa: E402

AD_LABELS = [17, 53, 18, 54, 1006, 2006, 1016, 2016, 1009, 2009, 1015, 2015, 5, 44]
TOP = 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v4_resnet")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    x, meta, use = T.load()
    fam = np.array([T.FAMILIES.index(m["family"]) for m in meta])
    test, _ = T.split(meta, use)
    te = np.where(use & np.array([m["subject"] in test for m in meta]))[0]
    ck = torch.load(T.EXP / f"model_{a.tag}.pt", map_location="cpu", weights_only=False)
    tab = T.tabular(x, meta, fam)
    mu, sd = ck["tab_norm"]
    tz = np.nan_to_num((tab - mu) / sd).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = T.make_resnet(tab.shape[1]); model.load_state_dict(ck["state"]); model.to(dev).eval()

    mask = np.load(T.MODEL_DIR / "brain_mask.npy")
    box = tuple(slice(max(i.min() - 2, 0), i.max() + 3) for i in np.nonzero(mask))
    brain = mask[box].astype(bool)
    ad = np.isin(np.load(T.MODEL_DIR / "template_atlas.npy")[box], AD_LABELS) & brain

    feats = {}
    model.layer4.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    ious, inside, mean_cam = [], [], {}
    for i in te:
        v = torch.from_numpy(x[[i]].astype(np.float32)).unsqueeze(1).to(dev)
        nz = v > 0
        m_ = (v * nz).sum() / nz.sum().clamp(min=1)
        s_ = (((v - m_) * nz) ** 2).sum() / nz.sum().clamp(min=1)
        v = (v - m_) / (s_.sqrt() + 1e-6) * nz
        logits = model(v, torch.from_numpy(tz[[i]]).to(dev))
        act = feats["a"]
        g, = torch.autograd.grad(logits[0, logits[0].argmax()], act)
        cam = F.relu((g.mean((2, 3, 4), keepdim=True) * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=brain.shape, mode="trilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = np.where(brain, cam, 0)
        if cam.max() <= 0:
            continue
        top = cam >= np.quantile(cam[brain], 1 - TOP)
        top &= brain
        ious.append((top & ad).sum() / (top | ad).sum())
        inside.append((top & ad).sum() / top.sum())
        src = meta[i].get("source", "ADNI")
        mean_cam.setdefault(src, []).append(cam / cam.max())

    tops = {s: (lambda c: (c >= np.quantile(c[brain], 1 - TOP)) & brain)(np.mean(c, 0)) for s, c in mean_cam.items()}
    between = {f"{a_}-{b_}": float((tops[a_] & tops[b_]).sum() / (tops[a_] | tops[b_]).sum())
               for a_, b_ in itertools.combinations(sorted(tops), 2)}
    out = {"scans": len(ious), "region_iou": float(np.mean(ious)), "region_iou_std": float(np.std(ious)),
           "in_ad_regions": float(np.mean(inside)), "chance_in_ad_regions": float(ad.sum() / brain.sum()),
           "between_sites_iou": between, "between_sites_iou_mean": float(np.mean(list(between.values())))}
    (T.EXP / f"gradcam_{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
