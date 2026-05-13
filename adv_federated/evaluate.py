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

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "federated_clients")
MODEL_DIR = os.path.join(SCRIPT_DIR, "models")
LOGS_DIR = os.path.join(SCRIPT_DIR, "logs", "test")

os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "best_fedavg_model.json")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

THRESHOLD = None
LABEL_CANDIDATES = ["fraud_bool", "fraud"]


def detect_label_column(df):
    for col in LABEL_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(f"None of the label columns {LABEL_CANDIDATES} found in dataframe.")


def preprocess_dataframe(df, label_col):
    df = df.copy()

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found.")

    y = df[label_col].astype(int).values
    X_df = df.drop(columns=[label_col])

    for col in X_df.columns:
        if not is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype("category").cat.codes

    X = X_df.values.astype(np.float64)
    return X, y, list(X_df.columns)


def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0005,
        batch_size=256,
        learning_rate="adaptive",
        learning_rate_init=0.002,
        max_iter=5,
        random_state=42,
        warm_start=True,
        verbose=False
    )


def initialize_model(model, n_features):
    rng = np.random.RandomState(42)
    X_dummy = rng.randn(4, n_features)
    y_dummy = np.array([0, 1, 0, 1])
    model.partial_fit(X_dummy, y_dummy, classes=np.array([0, 1]))
    return model


def load_global_model(model_path, n_features):
    print(f"\nLoading model: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, "r") as f:
        weights = json.load(f)

    loaded_coefs = [np.array(w, dtype=np.float64) for w in weights["coefs"]]
    loaded_intercepts = [np.array(b, dtype=np.float64) for b in weights["intercepts"]]

    model = build_model()
    model = initialize_model(model, n_features)

    model.coefs_ = loaded_coefs
    model.intercepts_ = loaded_intercepts
    model.n_layers_ = len(model.coefs_) + 1
    model.n_outputs_ = 1
    model.out_activation_ = "logistic"
    model.classes_ = np.array([0, 1])

    print("✓ Model loaded successfully")
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        print(f" Layer {i}: weights {w.shape}, bias {b.shape}")

    return model


def load_scaler(scaler_path):
    print(f"\nLoading scaler: {scaler_path}")

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

    scaler = joblib.load(scaler_path)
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
print("ADVANCED FEDERATED MODEL EVALUATION (UNSEEN TEST DATA)")
print("=" * 80)

print("Loading merged client TEST splits...")
test_files = sorted(glob.glob(os.path.join(DATA_DIR, "Client_*", "test.csv")))

if not test_files:
    raise FileNotFoundError(f"No Client_*/test.csv files found in {DATA_DIR}")

dfs = []
for file in test_files:
    client_name = os.path.basename(os.path.dirname(file))
    df_client = pd.read_csv(file)
    label_col = detect_label_column(df_client)
    print(f"Loaded {client_name} test data: {df_client.shape[0]} rows")
    dfs.append(df_client)

df_test = pd.concat(dfs, ignore_index=True)
label_col = detect_label_column(df_test)

print(f"\nCombined TEST set shape: {df_test.shape}")
print(f"Fraud rate: {df_test[label_col].mean():.4f}")

X_test, y_test, feature_names = preprocess_dataframe(df_test, label_col)

print(f"\nPreprocessed TEST set: {X_test.shape[0]} samples × {X_test.shape[1]} features")

scaler = load_scaler(SCALER_PATH)
X_test_scaled = scaler.transform(X_test)

model = load_global_model(MODEL_PATH, X_test_scaled.shape[1])
y_test_proba = batched_predict_proba(model, X_test_scaled, batch_size=20000)

precision_curve, recall_curve, thresholds = precision_recall_curve(y_test, y_test_proba)

if THRESHOLD is None:
    idx = np.argmin(np.abs(recall_curve - 0.75))
    idx = min(idx, len(thresholds) - 1)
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
    "model": "Advanced Federated Learning (Secure Aggregation)",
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

json_path = os.path.join(LOGS_DIR, "evaluation_report.json")
txt_path = os.path.join(LOGS_DIR, "evaluation_report.txt")

with open(json_path, "w") as f:
    json.dump(report, f, indent=4)

with open(txt_path, "w", encoding="utf-8") as f:
    f.write("ADVANCED FEDERATED MODEL EVALUATION REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Test Samples : {len(y_test)}\n")
    f.write(f"Fraud Rate   : {np.mean(y_test):.4f}\n")
    f.write(f"Threshold    : {threshold:.4f}\n\n")
    f.write("Performance Metrics\n")
    f.write("-" * 30 + "\n")
    for k, v in report["metrics"].items():
        f.write(f"{k.upper():12}: {v:.4f}\n")
    f.write("\nConfusion Matrix\n")
    f.write(f"TN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

print("📄 Evaluation report saved in logs/test/")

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
plt.savefig(os.path.join(LOGS_DIR, "roc_pr_curves.png"), dpi=300)
plt.close()

print("\n✅ Evaluation completed successfully")
print("📂 Results saved in: logs/test/")
print("=" * 80)