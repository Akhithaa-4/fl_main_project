import os
import json
import glob
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc,
    average_precision_score
)
from pandas.api.types import is_numeric_dtype

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CLIENTS_DIR = os.path.join(PROJECT_ROOT, "dataset", "federated_clients")
MODEL_FILE = os.path.join(SCRIPT_DIR, "best_fedavg_model.json")
SCALER_FILE = os.path.join(SCRIPT_DIR, "fedavg_production_scaler.pkl")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "logs", "test")

DEFAULT_THRESHOLD = 0.40
LABEL_CANDIDATES = ["fraud_bool", "fraud"]


def print_block(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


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
    print(f"\n📂 Loading model: {model_file}")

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
        print(f"  Layer {i}: weights {w.shape}, bias {b.shape}")

    return model


def load_scaler(scaler_file):
    print(f"\n📦 Loading scaler: {scaler_file}")
    if not os.path.exists(scaler_file):
        raise FileNotFoundError(f"Scaler file not found: {scaler_file}")
    scaler = joblib.load(scaler_file)
    print("✓ Scaler loaded successfully")
    return scaler


def batched_predict_proba(model, X_scaled, batch_size=20000, prefix=""):
    n_samples = X_scaled.shape[0]
    all_proba = np.zeros(n_samples, dtype=np.float64)

    print(f"\n🔮 {prefix}Generating predictions with batching...")

    for i in range(0, n_samples, batch_size):
        batch_end = min(i + batch_size, n_samples)
        batch = X_scaled[i:batch_end]
        batch_proba = model.predict_proba(batch)[:, 1]
        all_proba[i:batch_end] = batch_proba

        progress = (batch_end / n_samples) * 100
        print(f"  Batch {i // batch_size + 1}: {batch_end}/{n_samples} ({progress:.1f}%)")

    print("✓ All predictions complete!")
    return all_proba


def merge_client_test_sets(clients_dir=CLIENTS_DIR):
    print_block("MERGING CLIENT TEST SETS")

    test_files = sorted(glob.glob(os.path.join(clients_dir, "Client_*", "test.csv")))
    if not test_files:
        raise FileNotFoundError(f"No test.csv files found in {clients_dir}")

    dfs = []
    client_info = []

    for test_file in test_files:
        client_name = os.path.basename(os.path.dirname(test_file))
        df = pd.read_csv(test_file)
        label_col = detect_label_column(df)

        fraud_rate = float(df[label_col].mean())
        dfs.append(df)

        info = {
            "client": client_name,
            "samples": int(len(df)),
            "fraud_rate": fraud_rate,
            "test_file": test_file
        }
        client_info.append(info)

        print(f"✓ {client_name}: {len(df)} samples | Fraud rate: {fraud_rate:.6f}")

    merged_df = pd.concat(dfs, ignore_index=True)
    label_col = detect_label_column(merged_df)

    print(f"\n✓ MERGED TEST SET: {len(merged_df)} samples")
    print(f"✓ Overall Fraud Rate: {merged_df[label_col].mean():.6f}")

    return merged_df, client_info


def find_best_threshold_fast(y_true, y_proba, sample_size=20000, max_thresholds=50):
    print("\n🔍 Finding optimal thresholds (fast mode)...")

    n = len(y_true)
    if n > sample_size:
        rng = np.random.RandomState(42)
        idx = rng.choice(n, sample_size, replace=False)
        y_eval = y_true[idx]
        p_eval = y_proba[idx]
        print(f"  Using sample of {sample_size}/{n} rows for threshold search")
    else:
        y_eval = y_true
        p_eval = y_proba
        print(f"  Using full set of {n} rows for threshold search")

    precision_arr, recall_arr, pr_thresholds = precision_recall_curve(y_eval, p_eval)
    fpr, tpr, roc_thresholds = roc_curve(y_eval, p_eval)

    youden_scores = tpr - fpr
    best_roc_idx = int(np.argmax(youden_scores))
    best_roc_threshold = float(roc_thresholds[best_roc_idx])

    if len(pr_thresholds) == 0:
        return {
            "best_youden_threshold": best_roc_threshold,
            "best_f1_threshold": DEFAULT_THRESHOLD,
            "best_f1_value": 0.0
        }

    step = max(1, len(pr_thresholds) // max_thresholds)
    sampled_thresholds = pr_thresholds[::step]

    best_f1 = -1.0
    best_f1_threshold = DEFAULT_THRESHOLD

    for thr in sampled_thresholds:
        y_pred = (p_eval >= thr).astype(int)
        f1 = f1_score(y_eval, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_f1_threshold = float(thr)

    print(f"✓ Best F1 threshold    : {best_f1_threshold:.6f}")
    print(f"✓ Best Youden threshold: {best_roc_threshold:.6f}")

    return {
        "best_youden_threshold": best_roc_threshold,
        "best_f1_threshold": best_f1_threshold,
        "best_f1_value": best_f1
    }


def compute_metrics(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_proba)

    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall_curve, precision_curve)
    avg_precision = average_precision_score(y_true, y_proba)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr_value = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr_value = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "average_precision": float(avg_precision),
            "specificity": float(specificity),
            "false_positive_rate": float(fpr_value),
            "false_negative_rate": float(fnr_value)
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }


def print_metric_report(title, result, samples, fraud_rate):
    print_block(title)
    print(f"Samples      : {samples}")
    print(f"Fraud rate   : {fraud_rate:.6f}")
    print(f"Threshold    : {result['threshold']:.6f}")

    print("\nMETRICS")
    print("-" * 40)
    for k, v in result["metrics"].items():
        print(f"{k.upper():20}: {v:.6f}")

    cm = result["confusion_matrix"]
    print("\nCONFUSION MATRIX")
    print("-" * 40)
    print(f"TN: {cm['tn']} | FP: {cm['fp']}")
    print(f"FN: {cm['fn']} | TP: {cm['tp']}")


def evaluate_each_client(model, scaler, clients_dir=CLIENTS_DIR):
    print_block("PER-CLIENT DIAGNOSTICS")

    test_files = sorted(glob.glob(os.path.join(clients_dir, "Client_*", "test.csv")))
    if not test_files:
        raise FileNotFoundError(f"No test.csv files found in {clients_dir}")

    client_reports = []

    for test_file in test_files:
        client_name = os.path.basename(os.path.dirname(test_file))
        df = pd.read_csv(test_file)
        label_col = detect_label_column(df)

        X, y, _ = preprocess_dataframe(df, label_col)
        X_scaled = scaler.transform(X)

        batch_size_client = min(5000, max(1000, len(X_scaled) // 4))
        y_proba = batched_predict_proba(
            model,
            X_scaled,
            batch_size=batch_size_client,
            prefix=f"{client_name} - "
        )

        fixed_result = compute_metrics(y, y_proba, DEFAULT_THRESHOLD)
        threshold_info = find_best_threshold_fast(y, y_proba, sample_size=min(10000, len(y)), max_thresholds=30)

        tuned_threshold = threshold_info["best_f1_threshold"]
        tuned_result = compute_metrics(y, y_proba, tuned_threshold)

        report = {
            "client": client_name,
            "samples": int(len(y)),
            "fraud_rate": float(np.mean(y)),
            "fixed_threshold_result": fixed_result,
            "best_thresholds": threshold_info,
            "tuned_result": tuned_result
        }
        client_reports.append(report)

        print(f"\n{client_name}")
        print("-" * 40)
        print(f"Samples          : {len(y)}")
        print(f"Fraud rate       : {np.mean(y):.6f}")
        print(f"Fixed acc @0.40  : {fixed_result['metrics']['accuracy']:.6f}")
        print(f"Tuned acc        : {tuned_result['metrics']['accuracy']:.6f}")
        print(f"Fixed recall     : {fixed_result['metrics']['recall']:.6f}")
        print(f"Tuned recall     : {tuned_result['metrics']['recall']:.6f}")
        print(f"ROC-AUC          : {fixed_result['metrics']['roc_auc']:.6f}")

    return client_reports


def evaluate_best_model_on_merged_test():
    print_block("FEDERATED MODEL EVALUATION (UNSEEN TEST DATA)")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    merged_df, client_info = merge_client_test_sets(CLIENTS_DIR)
    label_col = detect_label_column(merged_df)

    y = merged_df[label_col].astype(int).values
    X, _, feature_names = preprocess_dataframe(merged_df, label_col)

    print(f"\n✓ Preprocessed: {X.shape[0]} samples × {X.shape[1]} features")

    scaler = load_scaler(SCALER_FILE)
    X_scaled = scaler.transform(X)

    model = load_fedavg_model(MODEL_FILE, X_scaled.shape[1])

    y_proba = batched_predict_proba(model, X_scaled, batch_size=20000)

    print("\n📊 Computing baseline metrics...")
    fixed_result = compute_metrics(y, y_proba, DEFAULT_THRESHOLD)

    threshold_info = find_best_threshold_fast(y, y_proba, sample_size=20000, max_thresholds=50)

    best_f1_threshold = threshold_info["best_f1_threshold"]
    best_youden_threshold = threshold_info["best_youden_threshold"]

    tuned_f1_result = compute_metrics(y, y_proba, best_f1_threshold)
    tuned_youden_result = compute_metrics(y, y_proba, best_youden_threshold)

    print_metric_report(
        "MERGED TEST RESULTS - FIXED THRESHOLD (0.40)",
        fixed_result,
        len(y),
        float(np.mean(y))
    )

    print_metric_report(
        "MERGED TEST RESULTS - AUTO THRESHOLD (BEST F1)",
        tuned_f1_result,
        len(y),
        float(np.mean(y))
    )

    print_metric_report(
        "MERGED TEST RESULTS - AUTO THRESHOLD (YOUDEN)",
        tuned_youden_result,
        len(y),
        float(np.mean(y))
    )

    client_reports = evaluate_each_client(model, scaler, CLIENTS_DIR)

    summary = {
        "model": "FedAvg (Best Model)",
        "test_samples": int(len(y)),
        "fraud_rate": float(np.mean(y)),
        "feature_count": int(X.shape[1]),
        "feature_names": feature_names,
        "files_used": {
            "model_file": MODEL_FILE,
            "scaler_file": SCALER_FILE,
            "clients_dir": CLIENTS_DIR
        },
        "client_test_overview": client_info,
        "fixed_threshold_evaluation": fixed_result,
        "best_thresholds": threshold_info,
        "best_f1_threshold_evaluation": tuned_f1_result,
        "best_youden_threshold_evaluation": tuned_youden_result,
        "per_client_diagnostics": client_reports,
        "notes": [
            "Merged evaluation is usually harder than round-wise client-average validation.",
            "A low fraud rate can make accuracy misleading.",
            "ROC-AUC and PR-AUC are often more informative for fraud detection.",
            "Threshold 0.40 strongly affects the precision-recall tradeoff."
        ]
    }

    json_path = os.path.join(OUTPUT_DIR, "fedavg_evaluation_report.json")
    txt_path = os.path.join(OUTPUT_DIR, "fedavg_evaluation_report.txt")

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("FEDERATED MODEL EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Model File   : {MODEL_FILE}\n")
        f.write(f"Scaler File  : {SCALER_FILE}\n")
        f.write(f"Test Samples : {len(y)}\n")
        f.write(f"Fraud Rate   : {np.mean(y):.6f}\n")
        f.write(f"Features     : {X.shape[1]}\n\n")

        f.write("FIXED THRESHOLD RESULT (0.40)\n")
        f.write("-" * 40 + "\n")
        for k, v in fixed_result["metrics"].items():
            f.write(f"{k.upper():20}: {v:.6f}\n")
        cm = fixed_result["confusion_matrix"]
        f.write(f"TN: {cm['tn']} FP: {cm['fp']} FN: {cm['fn']} TP: {cm['tp']}\n\n")

        f.write("AUTO THRESHOLD RESULT (BEST F1)\n")
        f.write("-" * 40 + "\n")
        f.write(f"BEST_F1_THRESHOLD    : {best_f1_threshold:.6f}\n")
        for k, v in tuned_f1_result["metrics"].items():
            f.write(f"{k.upper():20}: {v:.6f}\n")
        cm = tuned_f1_result["confusion_matrix"]
        f.write(f"TN: {cm['tn']} FP: {cm['fp']} FN: {cm['fn']} TP: {cm['tp']}\n\n")

        f.write("AUTO THRESHOLD RESULT (YOUDEN)\n")
        f.write("-" * 40 + "\n")
        f.write(f"BEST_YOUDEN_THRESHOLD: {best_youden_threshold:.6f}\n")
        for k, v in tuned_youden_result["metrics"].items():
            f.write(f"{k.upper():20}: {v:.6f}\n")
        cm = tuned_youden_result["confusion_matrix"]
        f.write(f"TN: {cm['tn']} FP: {cm['fp']} FN: {cm['fn']} TP: {cm['tp']}\n\n")

        f.write("PER-CLIENT DIAGNOSTICS\n")
        f.write("-" * 40 + "\n")
        for client_report in client_reports:
            f.write(f"Client       : {client_report['client']}\n")
            f.write(f"Samples      : {client_report['samples']}\n")
            f.write(f"Fraud Rate   : {client_report['fraud_rate']:.6f}\n")
            f.write(f"Fixed Acc    : {client_report['fixed_threshold_result']['metrics']['accuracy']:.6f}\n")
            f.write(f"Tuned Acc    : {client_report['tuned_result']['metrics']['accuracy']:.6f}\n")
            f.write(f"ROC-AUC      : {client_report['fixed_threshold_result']['metrics']['roc_auc']:.6f}\n")
            f.write(f"Best F1 Thr  : {client_report['best_thresholds']['best_f1_threshold']:.6f}\n")
            f.write("\n")

    print(f"\n📄 JSON report saved : {json_path}")
    print(f"📄 TXT report saved  : {txt_path}")

    scaler_export_path = os.path.join(SCRIPT_DIR, "fedavg_scaler.pkl")
    joblib.dump(scaler, scaler_export_path)
    print(f"📦 Scaler copy saved : {scaler_export_path}")


if __name__ == "__main__":
    evaluate_best_model_on_merged_test()