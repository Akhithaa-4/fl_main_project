import os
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

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
LOGS_DIR  = os.path.join(SCRIPT_DIR, "logs", "test")

os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH       = os.path.join(MODEL_DIR, "xgb_fraud_advanced.pkl")
GLOBAL_TEST_PATH = os.path.join(PROJECT_ROOT, "dataset", "global_test.csv")

# Match FL evaluation target for fair comparison
TARGET_RECALL = 0.80
THRESHOLD     = None   # None = auto-select for TARGET_RECALL

# ============================================================================
# LOAD MODEL
# ============================================================================

print("\n" + "=" * 80)
print("CENTRALIZED MODEL EVALUATION (GLOBAL TEST SET)")
print("=" * 80)

print("\nLoading trained model...")
model = joblib.load(MODEL_PATH)

# ============================================================================
# LOAD GLOBAL TEST DATA
# ============================================================================

print("\nLoading global unseen test set...")

df_test = pd.read_csv(GLOBAL_TEST_PATH)

print(f"Loaded global test set: {df_test.shape}")
print(f"Fraud rate            : {df_test['fraud_bool'].mean():.6f}")

# ============================================================================
# FEATURES / TARGET
# ============================================================================

y_test = df_test["fraud_bool"]

X_test = pd.get_dummies(
    df_test.drop(columns=["fraud_bool"]),
    drop_first=True
).astype(np.float32)

# ============================================================================
# ALIGN FEATURES WITH TRAINING
# ============================================================================

train_features = model.feature_names

X_test = X_test.reindex(
    columns=train_features,
    fill_value=0
)

X_test_np = X_test.values

print(f"\nTest set: {X_test_np.shape[0]} samples x {X_test_np.shape[1]} features")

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

precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test,
    y_test_proba
)

precision_curve = precision_curve[:-1]
recall_curve    = recall_curve[:-1]

if THRESHOLD is not None:
    threshold = THRESHOLD
    best_idx  = np.argmin(np.abs(thresholds - threshold))
    print(f"\nUsing fixed threshold: {threshold:.6f}")
else:
    valid_idxs = np.where(recall_curve >= TARGET_RECALL)[0]

    if len(valid_idxs) == 0:
        threshold = 0.5
        best_idx  = np.argmin(np.abs(thresholds - threshold))
        print(
            f"\nCould not achieve {TARGET_RECALL:.0%} recall. "
            f"Using default 0.5."
        )
    else:
        best_idx  = valid_idxs[np.argmax(precision_curve[valid_idxs])]
        threshold = thresholds[best_idx]
        print(
            f"\nThreshold selected for "
            f"{TARGET_RECALL:.0%} recall: {threshold:.6f}"
        )
        print(f"Precision at threshold: {precision_curve[best_idx]:.6f}")
        print(f"Recall at threshold   : {recall_curve[best_idx]:.6f}")

# ============================================================================
# THRESHOLD ANALYSIS TABLE (matches FL evaluator format)
# ============================================================================

print("\nThreshold Analysis:")
print(
    f"{'Threshold':>10} {'Recall':>8} {'Precision':>10} "
    f"{'Accuracy':>10} {'F2':>8}"
)
print("-" * 52)

beta      = 2.0
f2_scores = (
    (1 + beta**2) * precision_curve * recall_curve
) / (
    beta**2 * precision_curve + recall_curve + 1e-10
)

for i in np.linspace(0, len(thresholds) - 1, 12, dtype=int):
    y_tmp   = (y_test_proba >= thresholds[i]).astype(int)
    acc_tmp = (y_tmp == y_test).mean()
    marker  = " <- selected" if i == best_idx else ""
    print(
        f"{thresholds[i]:>10.4f} {recall_curve[i]:>8.4f} "
        f"{precision_curve[i]:>10.4f} {acc_tmp:>10.4f} "
        f"{f2_scores[i]:>8.4f}{marker}"
    )

# ============================================================================
# FINAL PREDICTIONS
# ============================================================================

y_test_pred = (y_test_proba >= threshold).astype(int)

# ============================================================================
# METRICS
# ============================================================================

roc_auc   = roc_auc_score(y_test, y_test_proba)
pr_auc    = auc(recall_curve, precision_curve)
precision = precision_score(y_test, y_test_pred, zero_division=0)
recall    = recall_score(y_test, y_test_pred, zero_division=0)
f1        = f1_score(y_test, y_test_pred, zero_division=0)
accuracy  = (y_test_pred == y_test).mean()

# ============================================================================
# RESULTS
# ============================================================================

print("\n" + "=" * 80)
print("FINAL TEST RESULTS (UNSEEN DATA)")
print("=" * 80)

print(f"Accuracy : {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall   : {recall:.6f}")
print(f"F1-score : {f1:.6f}")
print(f"ROC-AUC  : {roc_auc:.6f}")
print(f"PR-AUC   : {pr_auc:.6f}")

print("\nClassification Report:\n")
print(classification_report(
    y_test, y_test_pred,
    target_names=["Legitimate", "Fraud"]
))

cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)
print(f"\nTN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

# ============================================================================
# SAVE CONFUSION MATRIX IMAGE
# ============================================================================

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Centralized XGBoost (Global Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(LOGS_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# ============================================================================
# ROC + PR CURVES
# ============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fpr, tpr, _ = roc_curve(y_test, y_test_proba)
axes[0].plot(fpr, tpr, lw=2, color="steelblue", label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("ROC Curve - Centralized XGBoost (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    recall_curve, precision_curve,
    lw=2, color="darkorange",
    label=f"PR-AUC = {pr_auc:.4f}"
)
axes[1].set_title("Precision-Recall Curve - Centralized XGBoost (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(LOGS_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()

# ============================================================================
# SAVE REPORT
# ============================================================================

report = {
    "model":         "Centralized XGBoost",
    "test_samples":  int(len(y_test)),
    "fraud_rate":    float(y_test.mean()),
    "target_recall": TARGET_RECALL,
    "threshold":     float(threshold),
    "metrics": {
        "accuracy":  float(accuracy),
        "precision": float(precision),
        "recall":    float(recall),
        "f1_score":  float(f1),
        "roc_auc":   float(roc_auc),
        "pr_auc":    float(pr_auc)
    },
    "confusion_matrix": {
        "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp)
    }
}

with open(os.path.join(LOGS_DIR, "evaluation_report.json"), "w") as f:
    json.dump(report, f, indent=4)

with open(os.path.join(LOGS_DIR, "evaluation_report.txt"), "w",
          encoding="utf-8") as f:
    f.write("CENTRALIZED MODEL EVALUATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Test Samples  : {len(y_test)}\n")
    f.write(f"Fraud Rate    : {y_test.mean():.6f}\n")
    f.write(f"Target Recall : {TARGET_RECALL}\n")
    f.write(f"Threshold     : {threshold:.6f}\n\n")
    f.write("Performance Metrics\n")
    f.write("-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.6f}\n")
    f.write(f"\nConfusion Matrix\nTN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("\n Reports saved")
print(" Results saved in logs/test/")
print("\n Evaluation completed successfully")
print("=" * 80)
