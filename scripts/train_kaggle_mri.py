"""2D MRI-slice classifier for the 4-class Kaggle Alzheimer set (No / Very Mild / Mild / Moderate Impairment).

The set is balanced by augmentation: nearly every image has a near-copy (flip, shift or neighbouring slice) in
its class, so a random split puts copies of test images in training. This script splits by near-duplicate group:
images whose 32x32 thumbnails correlate above GROUP_CORR (mirror images included) are linked, and each
connected group goes wholly to train, val or test. The Moderate class is one augmented cluster at that level
(99% of its images), so it is grouped at MODERATE_CORR instead and its test score still reflects memorised
copies. Use --random-split to see how much a naive split inflates the numbers.

Train (WSL, GPU):  python scripts/train_kaggle_mri.py train [--epochs 40] [--random-split]
Predict:           python scripts/train_kaggle_mri.py predict slice.jpg folder/ [--csv out.csv]
"""

import argparse
import csv
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT.parent / "Dataset" / "Kaggle.zip"
OUT = ROOT / "experiments" / "kaggle4_mri" / "model.pt"
SIZE, GROUP_CORR, MODERATE_CORR = 128, 0.99, 0.998
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def net(n_classes):
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))


def load_img(f):
    return np.asarray(Image.open(f).convert("L").resize((SIZE, SIZE)), dtype=np.float32) / 255.0


def load_zip():
    z = zipfile.ZipFile(ZIP)
    files = sorted(i.filename for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in EXTS)
    classes = sorted({f.split("/")[0] for f in files})
    x = np.stack([load_img(io.BytesIO(z.read(f))) for f in files])
    y = np.array([classes.index(f.split("/")[0]) for f in files])
    return x, y, classes, files


def groups(x, y, classes):
    """Near-duplicate group id per image (unique across classes)."""
    g, next_id = np.zeros(len(y), int), 0
    for c in range(len(classes)):
        idx = np.flatnonzero(y == c)
        t = torch.from_numpy(x[idx]).unsqueeze(1)
        small = F.adaptive_avg_pool2d(t, 32).flatten(1).numpy()
        flip = F.adaptive_avg_pool2d(t.flip(-1), 32).flatten(1).numpy()
        def norm(a):
            a = a - a.mean(1, keepdims=True); return a / np.linalg.norm(a, axis=1, keepdims=True)
        a, af = norm(small), norm(flip)
        sim = np.maximum(a @ a.T, a @ af.T)
        thr = MODERATE_CORR if classes[c].lower().startswith("moderate") else GROUP_CORR
        k, lab = connected_components(csr_matrix(sim > thr), directed=False)
        g[idx] = lab + next_id; next_id += k
    return g


def split(y, g, random_split, seed=0):
    """70/15/15 per class, by group (or by image with random_split)."""
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        units = [np.array([i]) for i in idx] if random_split else [idx[g[idx] == u] for u in np.unique(g[idx])]
        units = [units[i] for i in rng.permutation(len(units))]
        n, acc = len(idx), 0
        for u in units:  # fill test, then val, then train, by image count
            k = "test" if acc < 0.15 * n else "val" if acc < 0.30 * n else "train"
            out[k].extend(u.tolist()); acc += len(u)
    return {k: np.array(v) for k, v in out.items()}


def augment(x):
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    dx, dy = np.random.randint(-8, 9, 2)
    x = F.pad(x, (8, 8, 8, 8))[..., 8 + dy:8 + dy + SIZE, 8 + dx:8 + dx + SIZE]
    return x * (0.9 + 0.2 * torch.rand(len(x), 1, 1, 1, device=x.device))


@torch.no_grad()
def predict_probs(model, x, bs=256):
    model.eval()
    return torch.cat([F.softmax(model(x[i:i + bs].to(DEV)), 1).cpu() for i in range(0, len(x), bs)])


def train(a):
    torch.manual_seed(0); np.random.seed(0)
    t0 = time.time()
    x, y, classes, files = load_zip()
    g = groups(x, y, classes)
    sp = split(y, g, a.random_split)
    print(f"{len(y)} images, classes {classes}; split {'RANDOM (leaky)' if a.random_split else 'by near-duplicate group'}: "
          + ", ".join(f"{k} {len(v)}" for k, v in sp.items()) + f" ({time.time() - t0:.0f}s to load and group)", flush=True)
    X = torch.from_numpy(x)[:, None]; Y = torch.from_numpy(y)
    xtr, ytr = X[sp["train"]].to(DEV), Y[sp["train"]].to(DEV)
    model = net(len(classes)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = a.epochs * (len(ytr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss()  # classes are balanced
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for ep in range(1, a.epochs + 1):
        t1 = time.time(); model.train(); perm = torch.randperm(len(ytr), device=DEV); tot = 0.0
        for i in range(0, len(ytr) - a.bs + 1, a.bs):  # drop the small last batch (BatchNorm stats)
            idx = perm[i:i + a.bs]
            loss = loss_fn(model(augment(xtr[idx])), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        pv = predict_probs(model, X[sp["val"]]).argmax(1)
        f1 = f1_score(Y[sp["val"]], pv, average="macro")
        print(f"ep {ep:2d} loss {tot / len(ytr):.4f} val_acc {(pv == Y[sp['val']]).float().mean():.4f} val_macroF1 {f1:.4f} ({time.time() - t1:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            torch.save({"state": model.state_dict(), "classes": classes, "size": SIZE, "val_macro_f1": f1,
                        "split": "random" if a.random_split else "group"}, out)
    model.load_state_dict(torch.load(out, map_location=DEV)["state"])
    pt = predict_probs(model, X[sp["test"]]).argmax(1)
    print(f"\nbest val macro-F1 {best:.4f}; held-out TEST ({len(sp['test'])} images):")
    print(classification_report(Y[sp["test"]], pt, target_names=classes, digits=4))
    print("confusion matrix (rows=true):\n", confusion_matrix(Y[sp["test"]], pt))
    print(f"saved -> {out}")


def predict(a):
    ck = torch.load(a.model, map_location=DEV)
    model = net(len(ck["classes"])).to(DEV); model.load_state_dict(ck["state"])
    paths = []
    for p in map(Path, a.inputs):
        paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in EXTS) if p.is_dir() else [p]
    if not paths:
        sys.exit("no images found")
    probs = predict_probs(model, torch.from_numpy(np.stack([load_img(p) for p in paths]))[:, None])
    rows = [[str(p), ck["classes"][int(pr.argmax())], f"{pr.max():.4f}"] + [f"{v:.4f}" for v in pr] for p, pr in zip(paths, probs)]
    for r in rows:
        print(f"{r[1]:<22} {r[2]}  {r[0]}")
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            csv.writer(f).writerows([["file", "prediction", "confidence"] + [f"p_{c}" for c in ck["classes"]]] + rows)
        print(f"wrote {a.csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=40); t.add_argument("--bs", type=int, default=64)
    t.add_argument("--random-split", action="store_true", help="naive image-level split, to measure leakage")
    t.add_argument("--out", default=str(OUT))
    p = sub.add_parser("predict"); p.add_argument("inputs", nargs="+"); p.add_argument("--csv"); p.add_argument("--model", default=str(OUT))
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)
