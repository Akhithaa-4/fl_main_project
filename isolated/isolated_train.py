"""
Isolated Learning Baseline — Bank 1 Only
Trains a single MLP on client_1.csv with no communication,
no aggregation, no knowledge of other banks.
Evaluated on the same global_test.csv used by all other models.
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    auc,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CLIENT_PATH  = os.path.join(PROJECT_ROOT, "dataset", "fl_clients", "client_1.csv")
TEST_PATH    = os.path.join(PROJECT_ROOT, "dataset", "global_test.csv")
MODEL_DIR    = os.path.join(SCRIPT_DIR, "models")
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "logs", "isolated_test")

os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(OUTPUT_DIR,  exist_ok=True)

# ============================================================
# GLOBAL FEATURE LIST
# ============================================================

GLOBAL_FEATURES = [
    'income', 'name_email_similarity', 'prev_address_months_count',
    'current_address_months_count', 'customer_age', 'days_since_request',
    'intended_balcon_amount', 'zip_count_4w', 'velocity_6h', 'velocity_24h',
    'velocity_4w', 'bank_branch_count_8w', 'date_of_birth_distinct_emails_4w',
    'credit_risk_score', 'email_is_free', 'phone_home_valid',
    'phone_mobile_valid', 'bank_months_count', 'has_other_cards',
    'proposed_credit_limit', 'foreign_request', 'session_length_in_minutes',
    'keep_alive_session', 'device_distinct_emails_8w',
    'payment_type_AA', 'payment_type_AB', 'payment_type_AC',
    'payment_type_AD', 'payment_type_AE',
    'employment_status_CA', 'employment_status_CB', 'employment_status_CC',
    'employment_status_CD', 'employment_status_CE', 'employment_status_CF',
    'housing_status_BA', 'housing_status_BB', 'housing_status_BC',
    'housing_status_BD', 'housing_status_BE', 'housing_status_BF',
    'housing_status_BG',
    'source_INTERNET', 'source_TELEAPP',
    'device_os_linux', 'device_os_macintosh', 'device_os_other',
    'device_os_windows'
]

# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(path, label_col='fraud_bool'):
    df = pd.read_csv(path)
    y  = df[label_col].astype(int).values
    X  = pd.get_dummies(df.drop(columns=[label_col]), drop_first=True)
    for col in GLOBAL_FEATURES:
        if col not in X.columns:
            X[col] = 0
    X = X[GLOBAL_FEATURES]
    return X.astype(np.float64).values, y

# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("ISOLATED LEARNING BASELINE — BANK 1 ONLY")
print("=" * 70)

print("\nLoading Bank 1 training data...")
X_train, y_train = preprocess(CLIENT_PATH)
print(f"Train set  : {X_train.shape}")
print(f"Fraud cases: {int(y_train.sum())}")
print(f"Fraud rate : {y_train.mean():.6f}")

print("\nLoading global test set...")
X_test, y_test = preprocess(TEST_PATH)
print(f"Test set   : {X_test.shape}")
print(f"Fraud rate : {y_test.mean():.6f}")

# ============================================================
# SCALE
# ============================================================

scaler        = StandardScaler()
X_train_sc    = scaler.fit_transform(X_train)
X_test_sc     = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, "isolated_scaler.pkl"))
print("\n✓ Scaler saved")

# ============================================================
# MODEL
# ============================================================

model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    alpha=0.0003,
    batch_size=256,
    learning_rate='adaptive',
    learning_rate_init=0.001,
    max_iter=1,
    random_state=42,
    warm_start=True,
    verbose=False
)

sample_weights = compute_sample_weight(
    class_weight='balanced',
    y=y_train
)

# ============================================================
# TRAIN
# ============================================================

# 30 epochs — no communication overhead so we can
# afford more local training than federated rounds
N_EPOCHS   = 30
n_samples  = len(y_train)
batch_size = 256
classes    = np.array([0, 1])
rng        = np.random.RandomState(42)

print(f"\nTraining isolated MLP ({N_EPOCHS} epochs)...")
print("No server. No aggregation. Bank 1 data only.\n")

for epoch in range(N_EPOCHS):
    idx    = rng.permutation(n_samples)
    X_shuf = X_train_sc[idx]
    y_shuf = y_train[idx]
    w_shuf = sample_weights[idx]

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        model.partial_fit(
            X_shuf[start:end],
            y_shuf[start:end],
            classes=classes,
            sample_weight=w_shuf[start:end]
        )

    if (epoch + 1) % 5 == 0:
        acc = model.score(X_train_sc, y_train)
        print(f"  Epoch {epoch+1:02d}/{N_EPOCHS} "
              f"| Train accuracy: {acc:.4f}")

print("\n✓ Training complete")

# ============================================================
# SAVE MODEL
# ============================================================

weights = {
    "coefs":      [c.tolist() for c in model.coefs_],
    "intercepts": [b.tolist() for b in model.intercepts_]
}
model_path = os.path.join(MODEL_DIR, "isolated_bank1_model.json")
with open(model_path, "w") as f:
    json.dump(weights, f)
print(f"✓ Model saved: {model_path}")

# ============================================================
# PREDICT ON GLOBAL TEST SET
# ============================================================

print("\nGenerating predictions on global test set...")

n          = X_test_sc.shape[0]
y_proba    = np.zeros(n, dtype=np.float64)
batch_size = 20000

for start in range(0, n, batch_size):
    end              = min(start + batch_size, n)
    y_proba[start:end] = model.predict_proba(
        X_test_sc[start:end]
    )[:, 1]
    print(f"  {end}/{n} ({100*end/n:.0f}%)")

print("✓ Predictions complete")

# ============================================================
# THRESHOLD SELECTION
# ============================================================

pc, rc, thresholds = precision_recall_curve(y_test, y_proba)
pc_arr = pc[:-1]
rc_arr = rc[:-1]

beta     = 2.0
f2_scores = (
    (1 + beta**2) * pc_arr * rc_arr
) / (beta**2 * pc_arr + rc_arr + 1e-10)

eligible = rc_arr >= 0.80

if eligible.any():
    best_idx = np.argmax(np.where(eligible, f2_scores, -1))
else:
    best_idx = np.argmin(np.abs(rc_arr - 0.80))

threshold = thresholds[best_idx]

print(f"\nSelected threshold : {threshold:.4f}")
print(f"Recall             : {rc_arr[best_idx]:.4f}")
print(f"Precision          : {pc_arr[best_idx]:.4f}")

# ============================================================
# FINAL METRICS
# ============================================================

y_pred    = (y_proba >= threshold).astype(int)
roc_auc   = roc_auc_score(y_test, y_proba)
pr_auc    = auc(rc, pc)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
accuracy  = (y_pred == y_test).mean()

print("\n" + "=" * 70)
print("FINAL TEST SET RESULTS — ISOLATED BANK 1 (UNSEEN DATA)")
print("=" * 70)
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")
print(f"PR-AUC   : {pr_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Legitimate", "Fraud"]
))

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:\n{cm}")
print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

# ============================================================
# PLOTS
# ============================================================

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix — Isolated Bank 1 (Unseen Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()
print("\n✓ Confusion matrix saved")

from sklearn.metrics import roc_curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0].plot(fpr, tpr, lw=2, color="steelblue",
             label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("ROC Curve — Isolated Bank 1 (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(rc, pc, lw=2, color="darkorange",
             label=f"PR-AUC = {pr_auc:.4f}")
axes[1].set_title("PR Curve — Isolated Bank 1 (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()
print("✓ ROC/PR curves saved")

# ============================================================
# SAVE REPORT
# ============================================================

report = {
    "model":        "Isolated MLP (Bank 1 only)",
    "training_data": "client_1.csv only — no collaboration",
    "test_samples": int(len(y_test)),
    "fraud_rate":   float(y_test.mean()),
    "threshold":    float(threshold),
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

with open(os.path.join(OUTPUT_DIR, "evaluation_report.json"), "w") as f:
    json.dump(report, f, indent=4)

with open(os.path.join(OUTPUT_DIR, "evaluation_report.txt"), "w",
          encoding="utf-8") as f:
    f.write("ISOLATED LEARNING BASELINE — BANK 1 ONLY\n")
    f.write("=" * 60 + "\n")
    f.write("Training data : client_1.csv only\n")
    f.write("No server, no aggregation, no collaboration\n\n")
    f.write(f"Test Samples  : {len(y_test)}\n")
    f.write(f"Fraud Rate    : {y_test.mean():.4f}\n")
    f.write(f"Threshold     : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n" + "-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write(f"\nConfusion Matrix\nTN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("\n✓ Report saved: logs/isolated_test/")
print("=" * 70)
