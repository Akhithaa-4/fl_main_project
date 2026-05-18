import os
import json
import glob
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
from pandas.api.types import is_numeric_dtype
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

GLOBAL_TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "global_test.csv"
)

MODEL_FILE = os.path.join(
    SCRIPT_DIR,
    "models",
    "best_fedavg_model.json"
)

SCALER_FILE = os.path.join(
    SCRIPT_DIR,
    "fedavg_production_scaler.pkl"
)

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "logs",
    "test"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLD = None  # Auto-select like centralized
LABEL_CANDIDATES = ["fraud_bool", "fraud"]

def detect_label_column(df):
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f"None of the label columns {LABEL_CANDIDATES} found in dataframe.")

def preprocess_dataframe(df, label_col):

    df = df.copy()

    y = df[label_col].astype(int).values

    X_df = df.drop(
        columns=[label_col]
    )

    # SAME AS TRAINING
    X_df = pd.get_dummies(
        X_df,
        drop_first=True
    )

    # --------------------------------------------------
    # GLOBAL FEATURE ALIGNMENT
    # --------------------------------------------------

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

    # Add missing columns
    for col in GLOBAL_FEATURES:

        if col not in X_df.columns:

            X_df[col] = 0

    # Keep exact same order
    X_df = X_df[GLOBAL_FEATURES]

    X = X_df.astype(np.float64).values

    return X, y, list(X_df.columns)
def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        max_iter=1,
        random_state=42,
        warm_start=True
    )

def initialize_model(model, n_features):
    rng = np.random.RandomState(42)
    X_dummy = rng.randn(4, n_features)
    y_dummy = np.array([0, 1, 0, 1])
    model.partial_fit(X_dummy, y_dummy, classes=np.array([0, 1]))
    return model

def load_fedavg_model(model_file, n_features):
    print(f"\nLoading model: {model_file}")
    
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    with open(model_file, "r") as f:
        weights = json.load(f)
    
    coefs = [np.array(w, dtype=np.float64) for w in weights["coefs"]]
    intercepts = [np.array(b, dtype=np.float64) for b in weights["intercepts"]]
    
    model = build_model()
    model = initialize_model(model, n_features)
    
    model.coefs_ = coefs
    model.intercepts_ = intercepts
    model.n_layers_ = len(coefs) + 1
    model.n_outputs_ = 1
    model.out_activation_ = "logistic"
    model.classes_ = np.array([0, 1])
    
    print("✓ FedAvg model loaded successfully")
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        print(f" Layer {i}: weights {w.shape}, bias {b.shape}")
    
    return model

def load_scaler(scaler_file):
    print(f"\nLoading scaler: {scaler_file}")
    if not os.path.exists(scaler_file):
        raise FileNotFoundError(f"Scaler file not found: {scaler_file}")
    scaler = joblib.load(scaler_file)
    print("✓ Scaler loaded successfully")
    return scaler

def batched_predict_proba(model, X_scaled, batch_size=20000):
    n_samples = X_scaled.shape[0]
    all_proba = np.zeros(n_samples, dtype=np.float64)
    
    print("\nGenerating predictions with batching...")
    
    for i in range(0, n_samples, batch_size):
        batch_end = min(i + batch_size, n_samples)
        batch = X_scaled[i:batch_end]
        batch_proba = model.predict_proba(batch)[:, 1]
        all_proba[i:batch_end] = batch_proba
        
        progress = (batch_end / n_samples) * 100
        print(f" Batch {i // batch_size + 1}: {batch_end}/{n_samples} ({progress:.1f}%)")
    
    print("✓ All predictions complete!")
    return all_proba

print("\n" + "=" * 80)
print("FEDERATED MODEL EVALUATION (UNSEEN TEST DATA)")
print("=" * 80)

print("Loading global unseen test set...")

df_test = pd.read_csv(
    GLOBAL_TEST_PATH
)

label_col = detect_label_column(
    df_test
)

print(
    f"Loaded global test set: "
    f"{df_test.shape}"
)

print(
    f"Fraud rate: "
    f"{df_test[label_col].mean():.6f}"
)

X_test, y_test, feature_names = preprocess_dataframe(df_test, label_col)

print(f"\nPreprocessed TEST set: {X_test.shape[0]} samples × {X_test.shape[1]} features")

scaler = load_scaler(SCALER_FILE)
X_test_scaled = scaler.transform(X_test)

model = load_fedavg_model(MODEL_FILE, X_test_scaled.shape[1])
y_test_proba = batched_predict_proba(model, X_test_scaled, batch_size=20000)

# CENTRALIZED-STYLE AUTO-THRESHOLD (exact match)
precision_curve, recall_curve, thresholds = precision_recall_curve(y_test, y_test_proba)

if THRESHOLD is None:
    idx = np.argmin(np.abs(recall_curve - 0.80))
    threshold = thresholds[idx]
    print(
        f"\nOptimal threshold selected "
        f"for ~80% recall: {threshold:.4f}"
    )
else:
    threshold = THRESHOLD

y_test_pred = (y_test_proba >= threshold).astype(int)

# Compute metrics (exact centralized format)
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

# Confusion matrix plot
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
).plot(ax=ax, cmap="Blues", values_format="d")

plt.title("Confusion Matrix – Unseen Test Set")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# Report (exact centralized format)
report = {
    "model": "FedAvg (Best Model)",
    "test_samples": int(len(y_test)),
    "fraud_rate": float(np.mean(y_test)),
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

# Save outputs
json_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
txt_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")

with open(json_path, "w") as f:
    json.dump(report, f, indent=4)

with open(txt_path, "w", encoding="utf-8") as f:
    f.write("FEDERATED MODEL EVALUATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Test Samples : {len(y_test)}\n")
    f.write(f"Fraud Rate : {np.mean(y_test):.4f}\n")
    f.write(f"Threshold : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n")
    f.write("-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write("\nConfusion Matrix\n")
    f.write(f"TN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("📄 Evaluation report saved in logs/test/")

# ROC/PR curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fpr, tpr, _ = roc_curve(y_test, y_test_proba)
axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
axes[0].plot([0, 1], [0, 1], linestyle="--")
axes[0].set_title("ROC Curve (Test Set)")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(recall_curve, precision_curve, lw=2, label=f"AUC = {pr_auc:.4f}")
axes[1].set_title("Precision-Recall Curve (Test Set)")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()

print("\n✅ Evaluation completed successfully")
print("📂 Results saved in: logs/test/")
print("=" * 80)