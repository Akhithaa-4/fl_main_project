import os
import json
import warnings
import joblib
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
MODEL_FILE       = os.path.join(SCRIPT_DIR, "models", "isolated_bank1_model.json")
SCALER_FILE      = os.path.join(SCRIPT_DIR, "models", "isolated_scaler.pkl")
OUTPUT_DIR       = os.path.join(SCRIPT_DIR, "logs", "isolated_test")

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD        = None   # None = auto-select for recall >= 0.80
LABEL_CANDIDATES = ["fraud_bool", "fraud"]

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


def detect_label_column(df):
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"Label column not found. Expected one of {LABEL_CANDIDATES}"
    )


def preprocess_dataframe(df, label_col):
    df = df.copy()
    y    = df[label_col].astype(int).values
    X_df = df.drop(columns=[label_col])
    X_df = pd.get_dummies(X_df, drop_first=True)
    for col in GLOBAL_FEATURES:
        if col not in X_df.columns:
            X_df[col] = 0
    X_df = X_df[GLOBAL_FEATURES]
    return X_df.astype(np.float64).values, y, list(X_df.columns)


def build_and_load_model(model_file, n_features):
    print(f"\nLoading model: {model_file}")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")

    with open(model_file, "r") as f:
        weights = json.load(f)

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation="relu",
        solver="adam", alpha=0.0003, max_iter=1,
        random_state=42, warm_start=True
    )
    rng = np.random.RandomState(42)
    model.partial_fit(
        rng.randn(4, n_features),
        np.array([0, 1, 0, 1]),
        classes=np.array([0, 1])
    )
    model.coefs_          = [np.array(w, dtype=np.float64) for w in weights["coefs"]]
    model.intercepts_     = [np.array(b, dtype=np.float64) for b in weights["intercepts"]]
    model.n_layers_       = len(model.coefs_) + 1
    model.n_outputs_      = 1
    model.out_activation_ = "logistic"
    model.classes_        = np.array([0, 1])

    print("✓ Isolated model loaded successfully")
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
            X_scaled[start:end]
        )[:, 1]
        print(
            f"  Batch {start//batch_size+1}: "
            f"{end}/{n} ({100*end/n:.0f}%)"
        )
    print("✓ Predictions complete!")
    return proba


# ── MAIN ─────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("ISOLATED MODEL EVALUATION (BANK 1 ONLY — UNSEEN TEST DATA)")
print("=" * 80)

df_test   = pd.read_csv(GLOBAL_TEST_PATH)
label_col = detect_label_column(df_test)
print(f"Loaded test set : {df_test.shape}")
print(f"Fraud rate      : {df_test[label_col].mean():.6f}")

X_test, y_test, _ = preprocess_dataframe(df_test, label_col)
print(f"Features        : {X_test.shape[1]}")

scaler   = joblib.load(SCALER_FILE)
X_scaled = scaler.transform(X_test)
model    = build_and_load_model(MODEL_FILE, X_scaled.shape[1])
y_proba  = batched_predict_proba(model, X_scaled)

# ── Threshold selection ───────────────────────────────────────
precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_test, y_proba
)
precision_arr = precision_curve[:-1]
recall_arr    = recall_curve[:-1]

beta      = 2.0
f2_scores = (
    (1 + beta**2) * precision_arr * recall_arr
) / (beta**2 * precision_arr + recall_arr + 1e-10)

if THRESHOLD is None:
    eligible = recall_arr >= 0.80
    if eligible.any():
        best_idx = np.argmax(np.where(eligible, f2_scores, -1))
    else:
        best_idx = np.argmin(np.abs(recall_arr - 0.80))
    threshold = thresholds[best_idx]
else:
    threshold = THRESHOLD
    best_idx  = np.argmin(np.abs(thresholds - threshold))

print("\nThreshold Analysis:")
print(
    f"{'Threshold':>10} {'Recall':>8} "
    f"{'Precision':>10} {'Accuracy':>10} {'F2':>8}"
)
print("-" * 52)
for i in np.linspace(0, len(thresholds) - 1, 12, dtype=int):
    y_tmp   = (y_proba >= thresholds[i]).astype(int)
    acc_tmp = (y_tmp == y_test).mean()
    marker  = " <- selected" if i == best_idx else ""
    print(
        f"{thresholds[i]:>10.4f} {recall_arr[i]:>8.4f} "
        f"{precision_arr[i]:>10.4f} {acc_tmp:>10.4f} "
        f"{f2_scores[i]:>8.4f}{marker}"
    )

print(f"\nSelected threshold : {threshold:.4f}")
print(
    f"Recall={recall_arr[best_idx]:.4f}  "
    f"Precision={precision_arr[best_idx]:.4f}  "
    f"F2={f2_scores[best_idx]:.4f}"
)

# ── Final metrics ─────────────────────────────────────────────
y_pred    = (y_proba >= threshold).astype(int)
roc_auc   = roc_auc_score(y_test, y_proba)
pr_auc    = auc(recall_curve, precision_curve)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
accuracy  = (y_pred == y_test).mean()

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

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion Matrix:\n{cm}")
print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

# ── Plots ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Isolated Bank 1 (Unseen Test Set)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[0].plot(
    fpr, tpr, lw=2, color="steelblue",
    label=f"AUC = {roc_auc:.4f}"
)
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("ROC Curve - Isolated Bank 1 (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    recall_curve, precision_curve, lw=2, color="darkorange",
    label=f"PR-AUC = {pr_auc:.4f}"
)
axes[1].set_title("PR Curve - Isolated Bank 1 (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()

# ── Save report ───────────────────────────────────────────────
report = {
    "model":         "Isolated MLP (Bank 1 only — no collaboration)",
    "training_data": "client_1.csv only",
    "test_samples":  int(len(y_test)),
    "fraud_rate":    float(np.mean(y_test)),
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

with open(os.path.join(OUTPUT_DIR, "evaluation_report.json"), "w") as f:
    json.dump(report, f, indent=4)

with open(
    os.path.join(OUTPUT_DIR, "evaluation_report.txt"),
    "w", encoding="utf-8"
) as f:
    f.write("ISOLATED MODEL EVALUATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write("Training data : client_1.csv only\n")
    f.write("No server, no aggregation, no collaboration\n\n")
    f.write(f"Test Samples  : {len(y_test)}\n")
    f.write(f"Fraud Rate    : {np.mean(y_test):.4f}\n")
    f.write(f"Threshold     : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n" + "-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write(f"\nConfusion Matrix\nTN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("\n Evaluation completed successfully")
print("Results saved in: logs/isolated_test/")
print("=" * 80)
