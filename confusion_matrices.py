"""
Generate confusion_matrices.png — 2x2 grid layout (square).
Reads evaluation_report.json from each model's logs folder.

Run this AFTER all four evaluation scripts have been run.
Output: logs/confusion_matrices.png
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ============================================================
# PATHS — adjust SCRIPT_DIR to fl_main_project root
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

REPORT_PATHS = {
    "Isolated MLP\n(Bank 1 Only)": {
        "path":  os.path.join(SCRIPT_DIR, "isolated", "logs",
                              "isolated_test", "evaluation_report.json"),
        "color": "#60a5fa",
    },
    "FedAvg MLP\n(No Privacy Masking)": {
        "path":  os.path.join(SCRIPT_DIR, "federated", "logs",
                              "test", "evaluation_report.json"),
        "color": "#34d399",
    },
    "SecureAgg MLP\n(Proposed System)": {
        "path":  os.path.join(SCRIPT_DIR, "adv_federated", "logs",
                              "secureagg_test", "evaluation_report.json"),
        "color": "#c084fc",
    },
    "Centralised XGBoost\n(Upper Bound)": {
        "path":  os.path.join(SCRIPT_DIR, "baseline", "logs",
                              "test", "evaluation_report.json"),
        "color": "#f97316",
    },
}

OUTPUT_PATH = os.path.join(SCRIPT_DIR, "logs", "confusion_matrices.png")
os.makedirs(os.path.join(SCRIPT_DIR, "logs"), exist_ok=True)

# ============================================================
# LOAD REPORTS
# ============================================================

reports = {}
for name, cfg in REPORT_PATHS.items():
    path = cfg["path"]
    if os.path.exists(path):
        with open(path) as f:
            reports[name] = json.load(f)
        print(f"✓ Loaded : {path}")
    else:
        print(f"✗ Missing: {path}")
        reports[name] = None

# ============================================================
# PLOT — 2x2 grid
# ============================================================

cmap = LinearSegmentedColormap.from_list(
    "fraud_cm", ["#f0f7ff", "#1a56a0"], N=256
)

fig, axes = plt.subplots(2, 2, figsize=(12, 11))
fig.suptitle(
    "Confusion Matrices — All Four Models\n"
    "Global Test Set  ·  250,000 rows  ·  1.1% fraud rate",
    fontsize=14, fontweight="bold", y=1.01
)

model_items = list(REPORT_PATHS.items())

for idx, ax in enumerate(axes.flat):

    name, cfg  = model_items[idx]
    report     = reports[name]

    if report is None:
        ax.text(0.5, 0.5,
                "No results yet\nRun evaluator first",
                ha="center", va="center", fontsize=12,
                color="#94a3b8", transform=ax.transAxes)
        ax.set_title(name, fontsize=11, fontweight="bold",
                     pad=12, color=cfg["color"])
        ax.axis("off")
        continue

    cm_data = report["confusion_matrix"]
    tn = cm_data["tn"]
    fp = cm_data["fp"]
    fn = cm_data["fn"]
    tp = cm_data["tp"]

    cm = np.array([[tn, fp],
                   [fn, tp]])

    m       = report["metrics"]
    acc     = m["accuracy"]
    prec    = m["precision"]
    rec     = m["recall"]
    f1      = m["f1_score"]
    roc_auc = m["roc_auc"]
    pr_auc  = m["pr_auc"]

    # ── heatmap ──────────────────────────────────────────────
    ax.imshow(cm, interpolation="nearest", cmap=cmap)

    # ── cell text ─────────────────────────────────────────────
    thresh = cm.max() / 2.0
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            txt_color = "white" if cm[i, j] > thresh else "#1e293b"
            ax.text(j, i,
                    f"{labels[i][j]}\n{cm[i, j]:,}",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold",
                    color=txt_color)

    # ── axis labels ───────────────────────────────────────────
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted\nLegitimate",
                         "Predicted\nFraud"], fontsize=10)
    ax.set_yticklabels(["Actual\nLegitimate",
                         "Actual\nFraud"], fontsize=10)

    # ── title ─────────────────────────────────────────────────
    ax.set_title(name, fontsize=11, fontweight="bold",
                 pad=12, color=cfg["color"])

    # ── metrics below ─────────────────────────────────────────
    ax.set_xlabel(
        f"Accuracy={acc:.4f}   Precision={prec:.4f}   "
        f"Recall={rec:.4f}\n"
        f"F1={f1:.4f}   ROC-AUC={roc_auc:.4f}   "
        f"PR-AUC={pr_auc:.4f}",
        fontsize=9, labelpad=12, color="#334155"
    )

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white")
plt.close()

print(f"\n✓ Saved: {OUTPUT_PATH}")
print("Use as confusion_matrices.png in your PPT and IEEE paper.")
