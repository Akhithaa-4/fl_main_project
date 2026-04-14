import os
import json
import glob
import warnings

import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    average_precision_score
)
from pandas.api.types import is_numeric_dtype

warnings.filterwarnings("ignore")

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_fedavg_model.json")
DATA_PATH = os.path.join(BASE_DIR, "..", "dataset", "federated_clients")
OUTPUT_DIR = os.path.join(BASE_DIR, "logs", "test")

os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_COL = "fraud_bool"
THRESHOLD = 0.40


# =========================
# Utility functions
# =========================
def preprocess_dataframe(df, label_col=LABEL_COL):
    df = df.copy()

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found.")

    y = df[label_col].values
    X_df = df.drop(columns=[label_col])

    for col in X_df.columns:
        if not is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype("category").cat.codes

    return X_df.values.astype(np.float64), y.astype(int), list(X_df.columns)


def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        alpha=0.0005,
        batch_size=256,
        learning_rate='adaptive',
        learning_rate_init=0.002,
        max_iter=5,
        random_state=42,
        warm_start=True,
        verbose=False
    )


def initialize_model_for_loaded_weights(model, n_features):
    X_dummy = np.random.RandomState(42).randn(4, n_features)
    y_dummy = np.array([0, 1, 0, 1])
    model.partial_fit(X_dummy, y_dummy, classes=np.array([0, 1]))
    return model


def load_global_model(model_path, n_features):
    print("\nLoading federated global model weights...")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, "r") as f:
        weights = json.load(f)

    model = build_model()
    model = initialize_model_for_loaded_weights(model, n_features)

    loaded_coefs = [np.array(w, dtype=np.float64) for w in weights["coefs"]]
    loaded_intercepts = [np.array(b, dtype=np.float64) for b in weights["intercepts"]]

    model.coefs_ = loaded_coefs
    model.intercepts_ = loaded_intercepts

    model.n_layers_ = len(model.coefs_) + 1
    model.n_outputs_ = 1
    model.out_activation_ = "logistic"
    model.classes_ = np.array([0, 1])

    print("✓ Model loaded successfully")
    for i, (w, b) in enumerate(zip(model.coefs_, model.intercepts_)):
        print(f"  Layer {i}: weights {w.shape}, bias {b.shape}")

    return model


def evaluate_predictions(y_true, y_proba, threshold=THRESHOLD):
    y_pred = (y_proba >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, y_proba)
    pr = average_precision_score(y_true, y_proba)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    return {
        "threshold": float(threshold),
        "metrics": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "roc_auc": float(roc),
            "pr_auc": float(pr)
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }


def print_report(title, sample_count, fraud_rate, result):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"Samples     : {sample_count}")
    print(f"Fraud rate  : {fraud_rate:.6f}")
    print(f"Threshold   : {result['threshold']:.2f}")

    print("\nMETRICS")
    print("-" * 40)
    print(f"Accuracy    : {result['metrics']['accuracy']:.6f}")
    print(f"Precision   : {result['metrics']['precision']:.6f}")
    print(f"Recall      : {result['metrics']['recall']:.6f}")
    print(f"F1 Score    : {result['metrics']['f1_score']:.6f}")
    print(f"ROC AUC     : {result['metrics']['roc_auc']:.6f}")
    print(f"PR AUC      : {result['metrics']['pr_auc']:.6f}")

    cm = result["confusion_matrix"]
    print("\nCONFUSION MATRIX")
    print("-" * 40)
    print(f"TN: {cm['tn']}  FP: {cm['fp']}")
    print(f"FN: {cm['fn']}  TP: {cm['tp']}")


# =========================
# Data loading
# =========================
def get_client_dirs():
    client_dirs = sorted(glob.glob(os.path.join(DATA_PATH, "Client_*")))
    if not client_dirs:
        raise FileNotFoundError(f"No client folders found under: {DATA_PATH}")
    return client_dirs


def load_client_train_test(client_dir):
    train_path = os.path.join(client_dir, "train.csv")
    test_path = os.path.join(client_dir, "test.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train file: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing test file: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


# =========================
# Evaluation modes
# =========================
def evaluate_each_client():
    client_dirs = get_client_dirs()
    per_client_results = []

    print("\nEvaluating each client separately (closest to bank_client.py logic)...")

    for client_dir in client_dirs:
        client_name = os.path.basename(client_dir)
        train_df, test_df = load_client_train_test(client_dir)

        X_train, y_train, feature_names = preprocess_dataframe(train_df)
        X_test, y_test, _ = preprocess_dataframe(test_df)

        scaler = StandardScaler()
        scaler.fit(X_train)

        X_test_scaled = scaler.transform(X_test)

        model = load_global_model(MODEL_PATH, X_train.shape[1])
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        result = evaluate_predictions(y_test, y_proba, threshold=THRESHOLD)

        report = {
            "client": client_name,
            "test_samples": int(len(y_test)),
            "fraud_rate": float(np.mean(y_test)),
            "threshold": result["threshold"],
            "metrics": result["metrics"],
            "confusion_matrix": result["confusion_matrix"]
        }
        per_client_results.append(report)

        print_report(
            title=f"{client_name} EVALUATION",
            sample_count=len(y_test),
            fraud_rate=float(np.mean(y_test)),
            result=result
        )

    avg_acc = float(np.mean([r["metrics"]["accuracy"] for r in per_client_results]))
    avg_rec = float(np.mean([r["metrics"]["recall"] for r in per_client_results]))
    avg_auc = float(np.mean([r["metrics"]["roc_auc"] for r in per_client_results]))

    summary = {
        "model": "Advanced Federated Learning (Secure Aggregation)",
        "evaluation_mode": "per_client",
        "threshold": THRESHOLD,
        "num_clients": len(per_client_results),
        "average_metrics": {
            "accuracy": avg_acc,
            "recall": avg_rec,
            "roc_auc": avg_auc
        },
        "client_results": per_client_results
    }

    out_file = os.path.join(OUTPUT_DIR, "adv_fed_evaluation_per_client.json")
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("AVERAGE CLIENT METRICS")
    print("=" * 70)
    print(f"Accuracy    : {avg_acc:.6f}")
    print(f"Recall      : {avg_rec:.6f}")
    print(f"ROC AUC     : {avg_auc:.6f}")
    print(f"\nSaved: {out_file}")

    return summary


def evaluate_merged_global():
    client_dirs = get_client_dirs()

    print("\nEvaluating merged global test set...")

    train_parts = []
    test_parts = []

    for client_dir in client_dirs:
        client_name = os.path.basename(client_dir)
        train_df, test_df = load_client_train_test(client_dir)
        print(f"✓ {client_name}: train={len(train_df)} test={len(test_df)}")
        train_parts.append(train_df)
        test_parts.append(test_df)

    merged_train = pd.concat(train_parts, ignore_index=True)
    merged_test = pd.concat(test_parts, ignore_index=True)

    X_train, y_train, feature_names = preprocess_dataframe(merged_train)
    X_test, y_test, _ = preprocess_dataframe(merged_test)

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_test_scaled = scaler.transform(X_test)

    model = load_global_model(MODEL_PATH, X_train.shape[1])
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    result = evaluate_predictions(y_test, y_proba, threshold=THRESHOLD)

    report = {
        "model": "Advanced Federated Learning (Secure Aggregation)",
        "evaluation_mode": "merged_global",
        "test_samples": int(len(y_test)),
        "fraud_rate": float(np.mean(y_test)),
        "threshold": result["threshold"],
        "metrics": result["metrics"],
        "confusion_matrix": result["confusion_matrix"]
    }

    print_report(
        title="MERGED GLOBAL TEST EVALUATION",
        sample_count=len(y_test),
        fraud_rate=float(np.mean(y_test)),
        result=result
    )

    out_file = os.path.join(OUTPUT_DIR, "adv_fed_evaluation_merged.json")
    with open(out_file, "w") as f:
        json.dump(report, f, indent=4)

    print(f"\nSaved: {out_file}")
    return report


# =========================
# Main
# =========================
def main():
    print("\n" + "=" * 70)
    print("ADVANCED FEDERATED MODEL EVALUATION")
    print("=" * 70)

    per_client_summary = evaluate_each_client()
    merged_summary = evaluate_merged_global()

    final_summary = {
        "model": "Advanced Federated Learning (Secure Aggregation)",
        "threshold": THRESHOLD,
        "saved_model": MODEL_PATH,
        "notes": [
            "Per-client evaluation matches the bank_client.py evaluation style more closely.",
            "Merged evaluation is a stricter global test across all client test sets.",
            "Scaling is now applied before inference, consistent with training."
        ],
        "per_client_file": os.path.join(OUTPUT_DIR, "adv_fed_evaluation_per_client.json"),
        "merged_file": os.path.join(OUTPUT_DIR, "adv_fed_evaluation_merged.json"),
        "per_client_average_metrics": per_client_summary["average_metrics"],
        "merged_metrics": merged_summary["metrics"]
    }

    final_out = os.path.join(OUTPUT_DIR, "adv_fed_evaluation_summary.json")
    with open(final_out, "w") as f:
        json.dump(final_summary, f, indent=4)

    print(f"\nFinal summary saved: {final_out}")


if __name__ == "__main__":
    main()