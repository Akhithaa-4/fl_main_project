import os
import glob
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import json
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

import warnings
warnings.filterwarnings("ignore")


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "federated_clients")
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
LOGS_DIR = os.path.join(SCRIPT_DIR, "logs", "test")

os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "xgb_fraud_advanced.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

THRESHOLD = 0.40  # If None → auto-optimize on test PR curve (report clearly)

print("\n" + "=" * 80)
print("CENTRALIZED MODEL EVALUATION (UNSEEN TEST DATA)")
print("=" * 80)

#
print("Loading trained model and scaler...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


print("\nLoading centralized client TEST splits...")

test_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "Client_*", "test.csv"))
)

if not test_files:
    raise FileNotFoundError("No Client_*/test.csv files found")

dfs = []
for file in test_files:
    client_name = os.path.basename(os.path.dirname(file))
    df_client = pd.read_csv(file)
    print(f"Loaded {client_name} test data: {df_client.shape[0]} rows")
    dfs.append(df_client)

df_test = pd.concat(dfs, ignore_index=True)

print(f"\nCombined TEST set shape: {df_test.shape}")
print(f"Fraud rate: {df_test['fraud_bool'].mean():.4f}")


y_test = df_test["fraud_bool"]

X_test = pd.get_dummies(
    df_test.drop(columns=["fraud_bool"]),
    drop_first=True
)


train_features = model.feature_names
X_test = X_test.reindex(columns=train_features, fill_value=0)


X_test_scaled = scaler.transform(X_test)

dtest = xgb.DMatrix(
    X_test_scaled,
    feature_names=train_features
)


y_test_proba = model.predict(dtest)


precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test, y_test_proba
)

if THRESHOLD is None:
    idx = np.argmin(np.abs(recall_curve - 0.75))
    threshold = thresholds[idx]
    print(f"\nOptimal threshold selected for ~75% recall: {threshold:.4f}")
else:
    threshold = THRESHOLD

y_test_pred = (y_test_proba >= threshold).astype(int)


roc_auc = roc_auc_score(y_test, y_test_proba)
pr_auc = auc(recall_curve, precision_curve)

precision = precision_score(y_test, y_test_pred, zero_division=0)
recall = recall_score(y_test, y_test_pred, zero_division=0)
f1 = f1_score(y_test, y_test_pred, zero_division=0)
accuracy = (y_test_pred == y_test).mean()

print("\n" + "=" * 80)
print("FINAL TEST SET RESULTS (UNSEEN DATA)")
print("=" * 80)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=["Legitimate", "Fraud"]
))


cm = confusion_matrix(y_test, y_test_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)
print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Blues", values_format="d")

plt.title("Confusion Matrix – Unseen Test Set")
plt.tight_layout()
plt.savefig(os.path.join(LOGS_DIR, "confusion_matrix.png"), dpi=300)
plt.close()


report = {
    "model": "Centralized XGBoost",
    "test_samples": int(len(y_test)),
    "fraud_rate": float(y_test.mean()),
    "threshold": float(threshold),
    "metrics": {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    },
    "confusion_matrix": {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }
}

os.makedirs(LOGS_DIR, exist_ok=True)

# JSON
with open(os.path.join(LOGS_DIR, "evaluation_report.json"), "w") as f:
    json.dump(report, f, indent=4)

# TXT
with open(os.path.join(LOGS_DIR, "evaluation_report.txt"), "w") as f:
    f.write("CENTRALIZED MODEL EVALUATION REPORT\n")
    f.write("="*60 + "\n")
    f.write(f"Test Samples : {len(y_test)}\n")
    f.write(f"Fraud Rate   : {y_test.mean():.4f}\n")
    f.write(f"Threshold   : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n")
    f.write("-"*30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write("\nConfusion Matrix\n")
    f.write(f"TN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("📄 Evaluation report saved in logs/test/")


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ROC
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], linestyle="--")
axes[0].set_title("ROC Curve (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

# PR
axes[1].plot(recall_curve, precision_curve, lw=2, label=f"AUC = {pr_auc:.4f}")
axes[1].set_title("Precision-Recall Curve (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(LOGS_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()

print("\n✅ Evaluation completed successfully")
print("📂 Results saved in: logs/test/")
print("=" * 80)
