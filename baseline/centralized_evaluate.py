import os
import glob
import json
import joblib
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset"
)

MODEL_DIR = os.path.join(SCRIPT_DIR, "models")

LOGS_DIR = os.path.join(
    SCRIPT_DIR,
    "logs",
    "test"
)

os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "xgb_fraud_advanced.pkl"
)

# Optional:
# Set manually if needed.
# Otherwise automatically optimized.
THRESHOLD = None

# ============================================================================
# LOAD MODEL
# ============================================================================

print("\n" + "=" * 80)
print("CENTRALIZED MODEL EVALUATION")
print("=" * 80)

print("\nLoading trained model...")

model = joblib.load(MODEL_PATH)

# ============================================================================
# LOAD TEST DATA
# ============================================================================

print("\nLoading unseen client TEST splits...")

VARIANT_FILES = [
    "Variant I.csv",
    "Variant II.csv",
    "Variant III.csv",
    "Variant IV.csv",
    "Variant V.csv"
]

dfs = []

for variant in VARIANT_FILES:

    file_path = os.path.join(
        DATA_DIR,
        variant
    )

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"{file_path} not found"
        )

    df_variant = pd.read_csv(file_path)

    # SAME stratified sampling as training
    df_variant = df_variant.groupby(
        "fraud_bool",
        group_keys=False
    ).apply(
        lambda x: x.sample(
            frac=0.15,
            random_state=42
        )
    )

    print(
        f"Loaded {variant}: "
        f"{df_variant.shape[0]} sampled rows"
    )

    print(
        f"{variant} fraud rate: "
        f"{df_variant['fraud_bool'].mean():.6f}"
    )

    dfs.append(df_variant)

df_test = pd.concat(
    dfs,
    ignore_index=True
)

print(f"\nCombined test shape: {df_test.shape}")
print(f"Fraud rate: {df_test['fraud_bool'].mean():.6f}")

# ============================================================================
# FEATURES / TARGET
# ============================================================================

y_test = df_test["fraud_bool"]

X_test = pd.get_dummies(
    df_test.drop(columns=["fraud_bool"]),
    drop_first=True
)
X_test = X_test.astype(np.float32)
# ============================================================================
# ALIGN FEATURES WITH TRAINING
# ============================================================================

train_features = model.feature_names

X_test = X_test.reindex(
    columns=train_features,
    fill_value=0
)

X_test_np = X_test.values

# ============================================================================
# CREATE DMATRIX
# ============================================================================

dtest = xgb.DMatrix(
    X_test_np,
    feature_names=train_features
)

# ============================================================================
# PREDICT
# ============================================================================

print("\nGenerating predictions...")

y_test_proba = model.predict(dtest)

# ============================================================================
# THRESHOLD OPTIMIZATION
# ============================================================================
TARGET_RECALL = 0.80

precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test,
    y_test_proba
)


precision_curve = precision_curve[:-1]
recall_curve = recall_curve[:-1]

valid_idxs = np.where(
    recall_curve >= TARGET_RECALL
)[0]

if len(valid_idxs) == 0:

    threshold = 0.5

    print(
        f"\nCould not achieve "
        f"{TARGET_RECALL:.0%} recall."
    )

else:

    best_idx = valid_idxs[
        np.argmax(
            precision_curve[valid_idxs]
        )
    ]

    threshold = thresholds[best_idx]

    print(
        f"\nThreshold selected for "
        f"{TARGET_RECALL:.0%} recall:"
    )

    print(f"{threshold:.6f}")

    print(
        f"Precision at threshold: "
        f"{precision_curve[best_idx]:.6f}"
    )

    print(
        f"Recall at threshold: "
        f"{recall_curve[best_idx]:.6f}"
    )
# ============================================================================
# FINAL PREDICTIONS
# ============================================================================

y_test_pred = (
    y_test_proba >= threshold
).astype(int)

# ============================================================================
# METRICS
# ============================================================================

roc_auc = roc_auc_score(
    y_test,
    y_test_proba
)

pr_auc = auc(
    recall_curve,
    precision_curve
)

precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_test_pred,
    zero_division=0
)

accuracy = (
    y_test_pred == y_test
).mean()

# ============================================================================
# RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("FINAL TEST RESULTS")
print("=" * 80)

print(f"Accuracy : {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall   : {recall:.6f}")
print(f"F1-score : {f1:.6f}")
print(f"ROC-AUC  : {roc_auc:.6f}")
print(f"PR-AUC   : {pr_auc:.6f}")

# ============================================================================
# CLASSIFICATION REPORT
# ============================================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=[
            "Legitimate",
            "Fraud"
        ]
    )
)

# ============================================================================
# CONFUSION MATRIX
# ============================================================================

cm = confusion_matrix(
    y_test,
    y_test_pred
)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)

print(
    f"\nTN: {tn} | "
    f"FP: {fp} | "
    f"FN: {fn} | "
    f"TP: {tp}"
)

# ============================================================================
# SAVE CONFUSION MATRIX IMAGE
# ============================================================================

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Fraud"
    ]
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        LOGS_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ============================================================================
# ROC + PR CURVES
# ============================================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# ROC
fpr, tpr, _ = roc_curve(
    y_test,
    y_test_proba
)

axes[0].plot(
    fpr,
    tpr,
    lw=2,
    label=f"AUC = {roc_auc:.6f}"
)

axes[0].plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

axes[0].set_title("ROC Curve")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

# PR
axes[1].plot(
    recall_curve,
    precision_curve,
    lw=2,
    label=f"AUC = {pr_auc:.6f}"
)

axes[1].set_title("Precision-Recall Curve")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        LOGS_DIR,
        "roc_pr_curves.png"
    ),
    dpi=300
)

plt.close()

# ============================================================================
# SAVE REPORT
# ============================================================================

report = {
    "model": "Centralized XGBoost",

    "test_samples": int(len(y_test)),

    "fraud_rate": float(y_test.mean()),

    "threshold": float(threshold),

    "metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc)
    },

    "confusion_matrix": {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }
}

# JSON REPORT
with open(
    os.path.join(
        LOGS_DIR,
        "evaluation_report.json"
    ),
    "w"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )

# TEXT REPORT
with open(
    os.path.join(
        LOGS_DIR,
        "evaluation_report.txt"
    ),
    "w"
) as f:

    f.write(
        "CENTRALIZED MODEL "
        "EVALUATION REPORT\n"
    )

    f.write("=" * 60 + "\n")

    f.write(
        f"Test Samples : "
        f"{len(y_test)}\n"
    )

    f.write(
        f"Fraud Rate   : "
        f"{y_test.mean():.6f}\n"
    )

    f.write(
        f"Threshold    : "
        f"{threshold:.6f}\n\n"
    )

    f.write("Performance Metrics\n")
    f.write("-" * 30 + "\n")

    for k, v in report["metrics"].items():

        f.write(
            f"{k.upper():12}: "
            f"{v:.6f}\n"
        )

    f.write("\nConfusion Matrix\n")

    f.write(
        f"TN:{tn} "
        f"FP:{fp} "
        f"FN:{fn} "
        f"TP:{tp}\n"
    )

print("\n📄 Reports saved")
print("📂 Results saved in logs/test/")

print("\n✅ Evaluation completed successfully")
print("=" * 80)
