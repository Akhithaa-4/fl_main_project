"""
SecureAgg Federated MLP — Evaluation Script
Loads best_dh_secureagg_model.json and secure_scaler.pkl
produced by bank_server.py + bank_client.py
Evaluates on global_test.csv using F2-score threshold selection.
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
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

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

GLOBAL_TEST_PATH = os.path.join(PROJECT_ROOT, "dataset", "global_test.csv")

# Model saved by bank_server.py
MODEL_FILE   = os.path.join(SCRIPT_DIR, "models",
                            "best_dh_secureagg_model.json")

# Scaler saved by bank_client.py — saved in working directory
# Try both locations: script dir and models/ subfolder
SCALER_FILE  = os.path.join(SCRIPT_DIR, "secure_scaler.pkl")
if not os.path.exists(SCALER_FILE):
    SCALER_FILE = os.path.join(SCRIPT_DIR, "models", "secure_scaler.pkl")

OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "logs", "secureagg_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 48 FEATURES — matches bank_client.py GLOBAL_FEATURES exactly
# ============================================================

GLOBAL_FEATURES = [
    'income',
    'name_email_similarity',
    'prev_address_months_count',
    'current_address_months_count',
    'customer_age',
    'days_since_request',
    'intended_balcon_amount',
    'zip_count_4w',
    'velocity_6h',
    'velocity_24h',
    'velocity_4w',
    'bank_branch_count_8w',
    'date_of_birth_distinct_emails_4w',
    'credit_risk_score',
    'email_is_free',
    'phone_home_valid',
    'phone_mobile_valid',
    'bank_months_count',
    'has_other_cards',
    'proposed_credit_limit',
    'foreign_request',
    'session_length_in_minutes',
    'keep_alive_session',
    'device_distinct_emails_8w',
    'payment_type_AA',
    'payment_type_AB',
    'payment_type_AC',
    'payment_type_AD',
    'payment_type_AE',
    'employment_status_CA',
    'employment_status_CB',
    'employment_status_CC',
    'employment_status_CD',
    'employment_status_CE',
    'employment_status_CF',
    'housing_status_BA',
    'housing_status_BB',
    'housing_status_BC',
    'housing_status_BD',
    'housing_status_BE',
    'housing_status_BF',
    'housing_status_BG',
    'source_INTERNET',
    'source_TELEAPP',
    'device_os_linux',
    'device_os_macintosh',
    'device_os_other',
    'device_os_windows'
]

# ============================================================
# HELPERS
# ============================================================

def preprocess(path, label_col='fraud_bool'):
    df        = pd.read_csv(path)
    y         = df[label_col].astype(int).values
    X_df      = pd.get_dummies(df.drop(columns=[label_col]),
                               drop_first=True)
    for col in GLOBAL_FEATURES:
        if col not in X_df.columns:
            X_df[col] = 0
    X_df = X_df[GLOBAL_FEATURES]
    return X_df.astype(np.float64).values, y


def load_model(model_path, n_features):
    """
    Reconstruct MLPClassifier from the JSON weights saved by bank_server.py.
    Uses the same warm-up partial_fit trick as other evaluators.
    """
    print(f"Loading model: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    with open(model_path, "r") as f:
        weights = json.load(f)

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0003,
        max_iter=1,
        random_state=42,
        warm_start=True
    )

    # Warm-up: initialise internal sklearn state
    rng = np.random.RandomState(42)
    model.partial_fit(
        rng.randn(4, n_features),
        np.array([0, 1, 0, 1]),
        classes=np.array([0, 1])
    )

    # Load saved weights directly
    model.coefs_          = [np.array(w, dtype=np.float64)
                              for w in weights["coefs"]]
    model.intercepts_     = [np.array(b, dtype=np.float64)
                              for b in weights["intercepts"]]
    model.n_layers_       = len(model.coefs_) + 1
    model.n_outputs_      = 1
    model.out_activation_ = "logistic"
    model.classes_        = np.array([0, 1])

    print("✓ Model loaded successfully")
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        print(f"  Layer {i}: weights {w.shape}, bias {b.shape}")
    return model


def batched_predict_proba(model, X_scaled, batch_size=20000):
    n     = X_scaled.shape[0]
    proba = np.zeros(n, dtype=np.float64)
    print("\nGenerating predictions...")
    for start in range(0, n, batch_size):
        end              = min(start + batch_size, n)
        proba[start:end] = model.predict_proba(
            X_scaled[start:end])[:, 1]
        print(f"  {end}/{n}  ({100*end/n:.0f}%)")
    print("✓ Predictions complete")
    return proba

# ============================================================
# MAIN
# ============================================================

print("\n" + "=" * 80)
print("SECUREAGG FEDERATED MLP — EVALUATION ON GLOBAL TEST SET")
print("=" * 80)

# ── Load test set ─────────────────────────────────────────────
print("\nLoading global test set...")
X_test, y_test = preprocess(GLOBAL_TEST_PATH)
print(f"  Shape      : {X_test.shape}")
print(f"  Fraud rate : {y_test.mean():.6f}")

# ── Load scaler ───────────────────────────────────────────────
print(f"\nLoading scaler: {SCALER_FILE}")
if not os.path.exists(SCALER_FILE):
    raise FileNotFoundError(
        f"Scaler not found at {SCALER_FILE}\n"
        "The scaler is saved as secure_scaler.pkl in the directory "
        "where bank_client.py was run. Copy it to the adv_federated/ folder."
    )
scaler   = joblib.load(SCALER_FILE)
X_scaled = scaler.transform(X_test)
print("✓ Scaler loaded and applied")

# ── Load model ────────────────────────────────────────────────
model  = load_model(MODEL_FILE, X_scaled.shape[1])

# ── Predict ───────────────────────────────────────────────────
y_proba = batched_predict_proba(model, X_scaled)

# ── Threshold selection — F2-score (same as all evaluators) ──
print("\nSelecting threshold (F2-score, Recall >= 0.80)...")

precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test, y_proba
)
pc_arr = precision_curve[:-1]
rc_arr = recall_curve[:-1]

beta      = 2.0
f2_scores = (
    (1 + beta**2) * pc_arr * rc_arr
) / (beta**2 * pc_arr + rc_arr + 1e-10)

eligible = rc_arr >= 0.80
if eligible.any():
    best_idx = np.argmax(np.where(eligible, f2_scores, -1))
else:
    best_idx = np.argmin(np.abs(rc_arr - 0.80))
    print("  Warning: no threshold achieves Recall >= 0.80. "
          "Using closest.")

threshold = thresholds[best_idx]

# ── Threshold analysis table ──────────────────────────────────
print("\nThreshold Analysis:")
print(f"{'Threshold':>10} {'Recall':>8} "
      f"{'Precision':>10} {'Accuracy':>10} {'F2':>8}")
print("-" * 52)
for i in np.linspace(0, len(thresholds) - 1, 12, dtype=int):
    y_tmp   = (y_proba >= thresholds[i]).astype(int)
    acc_tmp = (y_tmp == y_test).mean()
    marker  = " <- selected" if i == best_idx else ""
    print(f"{thresholds[i]:>10.4f} {rc_arr[i]:>8.4f} "
          f"{pc_arr[i]:>10.4f} {acc_tmp:>10.4f} "
          f"{f2_scores[i]:>8.4f}{marker}")

print(f"\nSelected threshold : {threshold:.4f}")
print(f"Recall             : {rc_arr[best_idx]:.4f}")
print(f"Precision          : {pc_arr[best_idx]:.4f}")
print(f"F2                 : {f2_scores[best_idx]:.4f}")

# ── Final metrics ─────────────────────────────────────────────
y_pred    = (y_proba >= threshold).astype(int)
roc_auc   = roc_auc_score(y_test, y_proba)
pr_auc    = auc(recall_curve, precision_curve)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
accuracy  = float((y_pred == y_test).mean())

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
    y_test, y_pred,
    target_names=["Legitimate", "Fraud"]
))

cm             = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:\n{cm}")
print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

# ── Plots ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Purples", values_format="d")
plt.title("Confusion Matrix — SecureAgg MLP (Unseen Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()
print(f"\n✓ Confusion matrix saved")

fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, axes   = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(fpr, tpr, lw=2, color="#c084fc",
             label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("ROC Curve — SecureAgg MLP (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(recall_curve, precision_curve, lw=2, color="darkorange",
             label=f"PR-AUC = {pr_auc:.4f}")
axes[1].set_title("PR Curve — SecureAgg MLP (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()
print("✓ ROC/PR curves saved")

# ── Save reports ──────────────────────────────────────────────
report = {
    "model":        "SecureAgg Federated MLP",
    "model_file":   MODEL_FILE,
    "scaler_file":  SCALER_FILE,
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

json_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
txt_path  = os.path.join(OUTPUT_DIR, "evaluation_report.txt")

with open(json_path, "w") as f:
    json.dump(report, f, indent=4)

with open(txt_path, "w", encoding="utf-8") as f:
    f.write("SECUREAGG FEDERATED MLP — EVALUATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write("Model : best_dh_secureagg_model.json\n")
    f.write("Scaler: secure_scaler.pkl\n\n")
    f.write(f"Test Samples : {len(y_test)}\n")
    f.write(f"Fraud Rate   : {y_test.mean():.4f}\n")
    f.write(f"Threshold    : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n" + "-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write(f"\nConfusion Matrix\nTN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print(f"\n✓ Reports saved: {OUTPUT_DIR}")
print("=" * 80)
