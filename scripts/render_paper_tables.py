"""Render the paper tables (docs/reports/paper_tables.tex, measured values only) as PNG images.

    python scripts/render_paper_tables.py   ->  docs/reports/paper_tables/table_*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "reports" / "paper_tables"
plt.rcParams["font.family"] = "serif"

TABLES = {
    "table_1_hyperparameters": ("TABLE I\nSYSTEM HYPERPARAMETERS AND EXECUTION SETTINGS", ["Parameter", "Configuration"], [
        ["Image backbone", "3D ResNet-10 (MedicalNet, pretrained), 512-d"],
        ["Image input", "80³ volume, affine-registered, skull-stripped, brain crop"],
        ["Image tabular branch", "MLP (d → 64), dropout 0.3 (age, sex, region features)"],
        ["Image head", "FC (576 → 3), dropout 0.5"],
        ["Image optimisation", "AdamW, η = 1e-4 backbone / 1e-3 head, wd 1e-2, one-cycle"],
        ["Image training", "30 epochs, batch 8, label smoothing 0.1, centralised"],
        ["Clinical net", "MLP (27 → 32 → C), dropout 0.1"],
        ["Clinical optimisation", "SGD, η = 0.05, batch 16"],
        ["Local training", "E = 1 local epoch"],
        ["Federation", "R = 10 rounds (ADNI), R = 20 (heterogeneity study); K = 3 clients"],
        ["Differential privacy", "DP-SGD, per-patient clip C = 2.0, σ = 1.8, δ = 1e-5"],
        ["Data heterogeneity", "ADNI sites grouped (1,478 / 986 / 493); 5 controlled synthetic settings"],
        ["Transport", "PyTorch + gRPC"],
        ["Aggregator", "FedAvg (sample-weighted); FedProx, SCAFFOLD compared"],
    ], None),
    "table_2_modalities": ("TABLE II\nPERFORMANCE PER MODALITY (HELD-OUT TEST PATIENTS)",
        ["Model", "Data", "Task", "Bal. Acc.", "Macro-F1", "AUROC", "AUPRC"], [
        ["3D MRI, logistic regression", "ADNI + OASIS (real)", "CN/MCI/AD", "0.426", "0.395", "0.599", "0.402"],
        ["3D MRI, pretrained 3D ResNet-10", "ADNI + OASIS (real)", "CN/MCI/AD", "0.456", "0.421", "0.653", "0.479"],
        ["Clinical MLP, FedAvg + DP (ε ≤ 3.21)", "synthetic sites", "CN/MCI/AD", "0.834", "0.825", "0.950", "0.913"],
        ["Clinical MLP, FedAvg + DP (ε ≤ 4.34)", "synthetic sites", "MCI→AD", "0.707", "0.688", "0.769", "0.655"],
        ["Clinical MLP, FedAvg, no DP", "synthetic sites", "MCI→AD", "0.736", "0.710", "0.799", "0.683"],
    ], "MRI: 215 visits / 105 patients. Clinical: 3 synthetic hospitals (900/600/300), 10 seeds (staging 5). Macro AUROC/AUPRC one-vs-rest."),
    "table_3_heterogeneity": ("TABLE III\nFEDERATED PERFORMANCE UNDER CONTROLLED DATA HETEROGENEITY (FEDAVG)",
        ["Setting", "AUROC", "AUPRC", "F1", "Sens.", "Spec."], [
        ["IID (600/600/600)", "0.845", "0.758", "0.671", "0.816", "0.694"],
        ["Moderate non-IID", "0.835", "0.746", "0.672", "0.806", "0.692"],
        ["Strong non-IID", "0.812", "0.711", "0.676", "0.771", "0.699"],
        ["Quantity skew (1000/500/200)", "0.829", "0.730", "0.667", "0.775", "0.730"],
        ["Severe (strong + quantity)", "0.826", "0.667", "0.594", "0.776", "0.692"],
    ], "Synthetic cohort, MCI→AD progression, no DP, 10 seeds, 20 rounds, test patients."),
    "table_4_aggregation": ("TABLE IV\nAGGREGATION ALGORITHMS COMPARED (CONSORTIUM AUPRC)",
        ["Algorithm", "IID", "Strong", "Quantity", "Severe", "Sites, DP", "Sites, no DP"], [
        ["FedAvg", "0.758", "0.711", "0.730", "0.667", "0.655", "0.683"],
        ["FedProx (μ = 0.01)", "0.758", "0.711", "0.730", "0.667", "0.655", "0.683"],
        ["SCAFFOLD", "0.759", "0.710", "0.721", "0.666", "0.643", "0.683"],
        ["FedProx + SCAFFOLD", "0.759", "0.710", "0.721", "0.667", "0.643", "0.682"],
        ["FedXAI-Adaptive", "0.759", "0.710", "0.721", "0.667", "0.643", "0.683"],
    ], "Synthetic. Settings: no DP, 20 rounds. Sites: hospitals 900/600/300, 10 rounds, DP ε ≤ 4.34. 10 seeds each."),
    "table_5_privacy": ("TABLE V\nPRIVACY–UTILITY TRADE-OFF (FEDXAI-ADAPTIVE)",
        ["Noise σ", "ε (strong)", "AUPRC (strong)", "ε (severe)", "AUPRC (severe)"], [
        ["no DP", "∞", "0.704", "∞", "0.649"],
        ["0.8", "19.2", "0.715", "28.3", "0.642"],
        ["1.2", "9.2", "0.709", "14.4", "0.627"],
        ["1.8", "4.9", "0.701", "7.8", "0.590"],
        ["3.0", "2.6", "0.661", "4.1", "0.546"],
    ], "Synthetic, 5 seeds, 20 rounds; ε = largest site ε at δ = 1e-5."),
    "table_6_explanations": ("TABLE VI\nEXPLANATION STABILITY AND LOCALISATION",
        ["Metric", "Model / data", "Value"], [
        ["SHAP rank correlation between sites (Spearman ρ)", "clinical MLP, no DP", "0.915"],
        ["SHAP rank correlation between sites (Spearman ρ)", "clinical MLP, DP", "0.911"],
        ["SHAP rank correlation between training runs (Spearman ρ)", "clinical MLP, no DP", "0.506"],
        ["SHAP rank correlation between training runs (Spearman ρ)", "clinical MLP, DP", "0.233"],
        ["3D Grad-CAM region IoU with AD regions (top 10 %)", "MRI ResNet, 911 test scans", "0.025"],
        ["Grad-CAM top-10 % voxels inside AD regions (chance 0.015)", "MRI ResNet, 911 test scans", "0.027"],
        ["Grad-CAM map IoU between datasets", "MRI ResNet, ADNI / OASIS-2 / OASIS-1", "0.415"],
    ], "SHAP: synthetic sites, 5 seeds. Grad-CAM: layer4, predicted class; AD regions = FastSurfer hippocampus, amygdala, entorhinal, parahippocampal, temporal."),
    "table_7_adni": ("TABLE VII\nCLINICAL MODEL ON REAL ADNI (3 NODES, 73 SITES)",
        ["Configuration", "Task", "PR-AUC", "Sens.", "Spec.", "ε"], [
        ["FedAvg + DP (27 inputs)", "MCI→AD", "0.719", "0.84", "0.68", "4.57"],
        ["FedAvg, no DP (27 inputs)", "MCI→AD", "0.759", "0.88", "0.69", "∞"],
        ["FedAvg + DP (19 inputs)", "MCI→AD", "0.694", "0.83", "0.69", "4.57"],
    ], "ADNI: 929 MCI patients, 26.8 % converters, 10 seeds (README §7).\nSens./spec. at the validation-chosen threshold.\n19 inputs + DP: FedProx 0.693, SCAFFOLD 0.691 PR-AUC."),
}


def render(name, title, header, rows, note):
    ncol = len(header)
    widths = [max(len(str(r[i])) for r in rows + [header]) + 3 for i in range(ncol)]
    fig_w = max(6.0, sum(widths) * 0.085 + 0.6)
    fig_h = 0.55 + 0.24 * (len(rows) + 1) + (0.25 if note else 0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")
    ax.set_title(title, fontsize=10, pad=8)
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center",
                 colWidths=[w / sum(widths) for w in widths])
    t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        if c == 0:
            cell.set_text_props(ha="left"); cell.PAD = 0.03
        if r == 0:
            cell.set_text_props(weight="bold")
    # booktabs-style rules
    fig.canvas.draw()
    bb = [t[0, c].get_window_extent() for c in range(ncol)]
    inv = ax.transAxes.inverted()
    x0, x1 = inv.transform((bb[0].x0, 0))[0], inv.transform((bb[-1].x1, 0))[0]
    top, mid = inv.transform((0, bb[0].y1))[1], inv.transform((0, bb[0].y0))[1]
    bot = inv.transform((0, t[len(rows), 0].get_window_extent().y0))[1]
    for y, lw in ((top, 1.2), (mid, 0.6), (bot, 1.2)):
        ax.plot([x0, x1], [y, y], color="black", lw=lw, transform=ax.transAxes, clip_on=False)
    if note:
        ax.text(x0, bot - 0.04, note, transform=ax.transAxes, fontsize=7, va="top", style="italic")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in TABLES.items():
        render(name, *spec)
    print(f"wrote {len(TABLES)} tables to {OUT}")
