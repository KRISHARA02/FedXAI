"""Render paper Tables I-IV in the paper's IEEE layout, filled with the measured values only.

The numbers are the ones in scripts/render_paper_tables.py (measured on 2026-10-12). Rows or columns of the
earlier draft that no experiment measured (centralised benchmark, multimodal fusion, Dirichlet splits,
round-to-round SHAP) are replaced by what was measured instead; nothing is estimated.

    python scripts/render_ieee_tables.py   ->  docs/reports/paper_tables/ieee/table_*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "reports" / "paper_tables" / "ieee"
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FAMILY = next(f for f in ("Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif") if f in _INSTALLED)
plt.rcParams.update({"font.family": FAMILY, "mathtext.fontset": "stix"})
SIZE, DPI, PAD = 9.0, 300, 14.0  # font pt, resolution, column gap pt

B = "**"  # a cell starting with ** is set in bold

TABLES = {
    "table_I_hyperparameters": (
        "TABLE I", "System Hyperparameters and Execution Settings",
        ["Parameter", "Configuration"], "ll", [
            ["Image Backbone", "3D ResNet-10 (MedicalNet, pretrained), 512-d Embedding"],
            ["Image Input", "80³ Volume, Affine-Registered, Skull-Stripped, Brain Crop"],
            ["Image Tabular Branch", "MLP (d → 64), Dropout 0.3 (Age, Sex, Region Features)"],
            ["Image Head", "FC (576 → 3), Dropout 0.5"],
            ["Image Optimization", "AdamW (η = $10^{-4}$ Backbone / $10^{-3}$ Head, Weight Decay $10^{-2}$)"],
            ["Image Training", "30 Epochs, Batch Size 8, Label Smoothing 0.1, Centralized"],
            ["Clinical Net", "MLP (27 → 32 → C), Dropout 0.1"],
            ["Clinical Optimization", "SGD (η = 0.05), Batch Size 16"],
            ["Local Training", "Local Epochs E = 1"],
            ["Federation Bounds", "Rounds R = 10 (ADNI) / 20 (Heterogeneity), Clients K = 3"],
            ["Differential Privacy", "L₂ Clip Norm C = 2.0, Noise Multiplier σ = 1.8, δ = $10^{-5}$"],
            ["Data Skew Bounds", "IID vs. Moderate / Strong / Quantity / Severe Non-IID"],
            ["FL Framework", "PyTorch + gRPC"],
            ["Aggregator", "FedAvg (Weighted); FedProx, SCAFFOLD, FedXAI-Adaptive Compared"],
        ], None),
    "table_II_modalities": (
        "TABLE II", "Performance Across Modalities (Held-Out Test Patients)",
        ["Architecture Modality", "Bal. Acc. (%)", "Macro-F1", "ROC-AUC"], "lccc", [
            ["Clinical Vector Only (MLP, FedAvg + DP)", B + "83.4", B + "0.83", B + "0.950"],
            ["3D MRI Only (Logistic Regression)", "42.6", "0.40", "0.599"],
            ["3D MRI Only (Pretrained 3D ResNet-10)", "45.6", "0.42", "0.653"],
        ], "CN / MCI / AD staging; macro ROC-AUC one-vs-rest. Clinical: 3 synthetic sites (900 / 600 / 300),\n"
           "ε ≤ 3.21, 5 seeds. MRI: ADNI + OASIS, centralized, 215 test visits / 105 patients.\n"
           "Multimodal fusion was not measured."),
    "table_III_heterogeneity": (
        "TABLE III", "Federated Diagnostic Performance Under Data Skew (FedAvg Aggregation)",
        ["Data Distribution", "ROC-AUC", "PR-AUC", "F1", "Sens.", "Spec."], "lccccc", [
            ["Federated IID (600 / 600 / 600)", "0.845", "0.758", "0.671", "0.816", "0.694"],
            ["Moderate Non-IID", "0.835", "0.746", "0.672", "0.806", "0.692"],
            ["Strong Non-IID", "0.812", "0.711", "0.676", "0.771", "0.699"],
            ["Quantity Skew (1000 / 500 / 200)", "0.829", "0.730", "0.667", "0.775", "0.730"],
            ["Severe (Strong + Quantity)", "0.826", "0.667", "0.594", "0.776", "0.692"],
        ], "MCI → AD progression, synthetic cohort, no DP, 20 rounds, mean of 10 seeds, test patients."),
    "table_IV_explanations": (
        "TABLE IV", "Explanation Consistency Across Institutional Nodes (FedAvg)",
        ["Stability Metric", "Model", "Value"], "llc", [
            ["SHAP Rank Correlation Between Sites (Spearman ρ)", "Clinical MLP, no DP", "0.915"],
            ["SHAP Rank Correlation Between Sites (Spearman ρ)", "Clinical MLP, with DP", "0.911"],
            ["SHAP Rank Correlation Between Runs (Spearman ρ)", "Clinical MLP, no DP", "0.506"],
            ["SHAP Rank Correlation Between Runs (Spearman ρ)", "Clinical MLP, with DP", "0.233"],
            ["3D Grad-CAM Region IoU (AD Regions, Top 10 %)", "3D ResNet-10", "0.025"],
            ["Grad-CAM Top-10 % Voxels in AD Regions (Chance 0.015)", "3D ResNet-10", "0.027"],
            ["Grad-CAM Map IoU Between Datasets", "3D ResNet-10", "0.415"],
        ], "SHAP: clinical MLP, synthetic sites, 5 seeds. Grad-CAM: 3D ResNet-10 (centralized, no DP),\n"
           "layer4, 911 test scans; ADNI / OASIS-2 / OASIS-1."),
}


def width(text, size, bold=False, italic=False):
    prop = FontProperties(family=FAMILY, size=size, weight="bold" if bold else "normal",
                          style="italic" if italic else "normal")
    return TextPath((0, 0), text, prop=prop).get_extents().width  # points


def small_caps(fig, x, y, text, size):
    """Draw centred small caps: capital letters at full size, lower-case letters upper-cased at 80 %."""
    parts = []
    for word in text.split(" "):
        for ch in word:
            s = size * 0.8 if ch.islower() else size if ch.isupper() or not parts or parts[-1][0] == " " else parts[-1][1]
            if parts and parts[-1][1] == s and parts[-1][0] != " ":
                parts[-1] = (parts[-1][0] + ch.upper(), s)
            else:
                parts.append((ch.upper(), s))
        parts.append((" ", size))
    parts.pop()
    total = sum(width(t, s) if t != " " else size * 0.25 for t, s in parts)
    cx = x - total / 2
    for t, s in parts:
        if t != " ":
            fig.text(cx / 72, y / 72, t, fontsize=s, transform=fig.dpi_scale_trans, va="baseline")
        cx += width(t, s) if t != " " else size * 0.25


def render(name, label, title, header, align, rows, note):
    bold = lambda s: s.startswith(B)
    plain = lambda s: s[len(B):] if bold(s) else s
    cols = list(zip(header, *rows))
    colw = [max(max(width(plain(c), SIZE, bold(c)) for c in col[1:]), width(col[0], SIZE, True)) for col in cols]
    table_w = sum(colw) + PAD * (len(colw) - 1)
    note_lines = note.split("\n") if note else []
    title_w = width(title.upper(), SIZE * 0.8) * 1.02
    content_w = max(table_w, title_w, *(width(n, SIZE * 0.8, italic=True) for n in note_lines))
    margin, row_h = 8.0, SIZE * 1.32

    h = margin + SIZE * 2.6 + 6 + row_h * 1.25 + row_h * len(rows) + 6 + len(note_lines) * SIZE * 1.1 + margin
    w = content_w + 2 * margin
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=DPI)
    fig.patch.set_facecolor("white")

    def rule(y, lw):
        fig.add_artist(plt.Line2D([x0 / w, (x0 + table_w) / w], [y / h, y / h], color="black", lw=lw))

    y = h - margin - SIZE
    fig.text(0.5, y / h, label, fontsize=SIZE, ha="center", va="baseline")
    y -= SIZE * 1.25
    small_caps(fig, w / 2, y, title, SIZE)
    y -= SIZE * 0.9 + 6
    x0 = (w - table_w) / 2
    xs = [x0]
    for cw in colw[:-1]:
        xs.append(xs[-1] + cw + PAD)

    def cell(y, i, text, is_header=False):
        b = is_header or bold(text)
        t = plain(text)
        if align[i] == "l":
            x, ha = xs[i], "left"
        else:
            x, ha = xs[i] + colw[i] / 2, "center"
        fig.text(x / w, y / h, t, fontsize=SIZE, ha=ha, va="baseline", weight="bold" if b else "normal")

    rule(y, 1.0)
    y -= row_h * 0.95
    for i, hdr in enumerate(header):
        cell(y, i, hdr, True)
    y -= SIZE * 0.45
    rule(y, 0.5)
    for r in rows:
        y -= row_h
        for i, c in enumerate(r):
            cell(y, i, c)
    y -= SIZE * 0.5
    rule(y, 1.0)
    for line in note_lines:
        y -= SIZE * 1.1
        fig.text(x0 / w, y / h, line, fontsize=SIZE * 0.8, style="italic", va="baseline")
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in TABLES.items():
        render(name, *spec)
    print(f"wrote {len(TABLES)} tables to {OUT}")
