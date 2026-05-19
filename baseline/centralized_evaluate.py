# =============================================================================
# CENTRALIZED XGBOOST EVALUATION
# WITH LOG SAVING + REPORT SAVING + PLOT SAVING
# SAME EVALUATION STRATEGY AS FL
# =============================================================================

import os
import json
import joblib
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    ConfusionMatrixDisplay
)

warnings.filterwarnings("ignore")

# =============================================================================
# PATH SETUP
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

TEST_PATH = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "global_test.csv"
)

MODEL_PATH = os.path.join(
    SCRIPT_DIR,
    "models",
    "best_centralized_xgboost.pkl"
)

OUTPUT_DIR = os.path.join(
    SCRIPT_DIR,
    "logs",
    "test"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_FILE = os.path.join(OUTPUT_DIR, "evaluation.log")

# =============================================================================
# LOGGING SETUP
# =============================================================================

logger = logging.getLogger("centralized_xgboost_evaluation")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s"
)

file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

# =============================================================================
# CONFIG
# =============================================================================

TARGET_RECALL = 0.81

# =============================================================================
# SAME 48 FEATURES USED IN FL
# =============================================================================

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
    'device_fraud_count',
    'month',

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
    'device_os_windows',
    'device_os_x11'
]

# =============================================================================
# MAIN
# =============================================================================

def main():
    logger.info("=" * 80)
    logger.info("CENTRALIZED XGBOOST EVALUATION STARTED")
    logger.info("=" * 80)

    # -------------------------------------------------------------------------
    # LOAD TEST SET
    # -------------------------------------------------------------------------
    logger.info("Loading global test set from: %s", TEST_PATH)

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Test file not found: {TEST_PATH}")

    test_df = pd.read_csv(TEST_PATH)
    logger.info("Global test set shape: %s", test_df.shape)

    if "fraud_bool" not in test_df.columns:
        raise ValueError("Target column 'fraud_bool' not found in test dataset.")

    logger.info("Fraud rate in test set: %.6f", test_df["fraud_bool"].mean())

    # -------------------------------------------------------------------------
    # FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    logger.info("Performing feature engineering...")

    X_test = pd.get_dummies(
        test_df.drop(columns=["fraud_bool"])
    )

    X_test = X_test.reindex(
        columns=GLOBAL_FEATURES,
        fill_value=0
    )

    y_test = test_df["fraud_bool"].astype(np.int32)

    logger.info("Testing features shape after alignment: %s", X_test.shape)

    # -------------------------------------------------------------------------
    # LOAD MODEL
    # -------------------------------------------------------------------------
    logger.info("Loading model from: %s", MODEL_PATH)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    logger.info("Model loaded successfully")

    # -------------------------------------------------------------------------
    # PREDICTIONS
    # -------------------------------------------------------------------------
    logger.info("Generating probability predictions...")
    y_prob = model.predict_proba(X_test)[:, 1]
    logger.info("Predictions generated successfully")

    # -------------------------------------------------------------------------
    # THRESHOLD SELECTION
    # -------------------------------------------------------------------------
    logger.info("Selecting threshold for target recall >= %.2f", TARGET_RECALL)

    precisions, recalls, thresholds = precision_recall_curve(
        y_test,
        y_prob
    )

    valid_indices = np.where(recalls[:-1] >= TARGET_RECALL)[0]

    if len(valid_indices) > 0:
        best_idx = valid_indices[-1]
        threshold = thresholds[best_idx]
    else:
        threshold = 0.5
        logger.warning(
            "No threshold achieved target recall %.2f. Using default threshold = 0.5",
            TARGET_RECALL
        )

    logger.info("Optimal threshold selected for ~80%% recall: %.4f", threshold)

    # -------------------------------------------------------------------------
    # FINAL PREDICTIONS
    # -------------------------------------------------------------------------
    y_pred = (y_prob >= threshold).astype(int)

    # -------------------------------------------------------------------------
    # METRICS
    # -------------------------------------------------------------------------
    logger.info("Computing evaluation metrics...")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    logger.info("Accuracy : %.4f", accuracy)
    logger.info("Precision: %.4f", precision)
    logger.info("Recall   : %.4f", recall)
    logger.info("F1-score : %.4f", f1)
    logger.info("ROC-AUC  : %.4f", roc_auc)
    logger.info("PR-AUC   : %.4f", pr_auc)

    # -------------------------------------------------------------------------
    # CLASSIFICATION REPORT
    # -------------------------------------------------------------------------
    class_report = classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"]
    )

    logger.info("\nClassification Report:\n%s", class_report)

    # -------------------------------------------------------------------------
    # CONFUSION MATRIX
    # -------------------------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    logger.info("Confusion Matrix:\n%s", cm)
    logger.info("TN: %d | FP: %d | FN: %d | TP: %d", tn, fp, fn, tp)

    # -------------------------------------------------------------------------
    # SAVE CONFUSION MATRIX PLOT
    # -------------------------------------------------------------------------
    logger.info("Saving confusion matrix plot...")

    cm_plot_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Fraud"]
    ).plot(ax=ax, cmap="Blues", values_format="d")

    plt.title("Confusion Matrix - Centralized XGBoost")
    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()

    logger.info("Confusion matrix saved to: %s", cm_plot_path)

    # -------------------------------------------------------------------------
    # SAVE ROC + PR CURVES
    # -------------------------------------------------------------------------
    logger.info("Saving ROC and Precision-Recall curves...")

    roc_pr_plot_path = os.path.join(OUTPUT_DIR, "roc_pr_curves.png")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)
    pr_curve_auc = auc(recall_curve, precision_curve)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--")
    axes[0].set_title("ROC Curve (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(recall_curve, precision_curve, lw=2, label=f"AUC = {pr_curve_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(roc_pr_plot_path, dpi=300)
    plt.close()

    logger.info("ROC/PR curves saved to: %s", roc_pr_plot_path)

    # -------------------------------------------------------------------------
    # SAVE REPORTS
    # -------------------------------------------------------------------------
    logger.info("Saving evaluation reports...")

    report = {
        "model": "Centralized XGBoost",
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

    json_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    txt_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("CENTRALIZED XGBOOST EVALUATION REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test Samples : {len(y_test)}\n")
        f.write(f"Fraud Rate   : {np.mean(y_test):.4f}\n")
        f.write(f"Threshold    : {threshold:.4f}\n\n")

        f.write("Performance Metrics\n")
        f.write("-" * 30 + "\n")
        for k, v in report["metrics"].items():
            f.write(f"{k.upper():12}: {v:.4f}\n")

        f.write("\nClassification Report\n")
        f.write("-" * 30 + "\n")
        f.write(class_report)
        f.write("\n")

        f.write("\nConfusion Matrix\n")
        f.write("-" * 30 + "\n")
        f.write(f"{cm}\n")
        f.write(f"TN:{tn} FP:{fp} FN:{fn} TP:{tp}\n")

    logger.info("JSON report saved to: %s", json_path)
    logger.info("TXT report saved to: %s", txt_path)

    logger.info("Evaluation completed successfully")
    logger.info("Results saved in: %s", OUTPUT_DIR)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
