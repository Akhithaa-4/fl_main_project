"""
Generate roc_comparison.png — ROC and PR curves for all 4 models
on the same axes for direct visual comparison.

Reads the global test set predictions by re-running inference
for each model, then plots both curves side by side.

Run this AFTER all four models have been trained.

Output: logs/roc_comparison.png
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    precision_recall_curve, auc
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

GLOBAL_TEST_PATH = os.path.join(SCRIPT_DIR, "dataset", "global_test.csv")
OUTPUT_PATH      = os.path.join(SCRIPT_DIR, "logs", "roc_comparison.png")
os.makedirs(os.path.join(SCRIPT_DIR, "logs"), exist_ok=True)

MODEL_CONFIGS = {
    "Isolated MLP (Bank 1 Only)": {
        "type":   "mlp",
        "model":  os.path.join(SCRIPT_DIR, "isolated", "models",
                               "isolated_bank1_model.json"),
        "scaler": os.path.join(SCRIPT_DIR, "isolated", "models",
                               "isolated_scaler.pkl"),
        "color":  "#60a5fa",
        "ls":     "dotted",
        "lw":     2.0,
    },
    "FedAvg MLP": {
        "type":   "mlp",
        "model":  os.path.join(SCRIPT_DIR, "federated", "models",
                               "best_fedavg_model.json"),
        "scaler": os.path.join(SCRIPT_DIR, "federated",
                               "fedavg_production_scaler.pkl"),
        "color":  "#34d399",
        "ls":     "dashed",
        "lw":     2.0,
    },
    "SecureAgg MLP (Proposed)": {
        "type":   "mlp",
        "model":  os.path.join(SCRIPT_DIR, "adv_federated", "models",
                               "best_dh_secureagg_model.json"),
        "scaler": os.path.join(SCRIPT_DIR, "adv_federated", "secure_scaler.pkl"),
        "color":  "#c084fc",
        "ls":     "solid",
        "lw":     2.5,
    },
    "Centralised XGBoost": {
        "type":   "xgb",
        "model":  os.path.join(SCRIPT_DIR,
                               "baseline", "models",
                               "best_centralized_xgboost.pkl"),
        "scaler": None,
        "color":  "#f97316",
        "ls":     "dashdot",
        "lw":     2.0,
    },
}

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
# HELPERS
# ============================================================

def load_test_set(path):
    df = pd.read_csv(path)
    label_col = "fraud_bool" if "fraud_bool" in df.columns else "fraud"
    y  = df[label_col].astype(int).values
    X  = pd.get_dummies(df.drop(columns=[label_col]), drop_first=True)
    missing_xgb_features = [
        'device_fraud_count',
        'month',
        'device_os_x11'
    ]

    for col in missing_xgb_features:
        if col not in X.columns:
            X[col] = 0
        for col in GLOBAL_FEATURES:
            if col not in X.columns:
                X[col] = 0
        X = X[GLOBAL_FEATURES]
    return X.astype(np.float64).values, y


def load_mlp(model_path, n_features):
    with open(model_path) as f:
        weights = json.load(f)
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation="relu",
        solver="adam", alpha=0.0003, max_iter=1,
        random_state=42, warm_start=True
    )
    rng = np.random.RandomState(42)
    model.partial_fit(rng.randn(4, n_features),
                      np.array([0, 1, 0, 1]),
                      classes=np.array([0, 1]))
    model.coefs_          = [np.array(w, dtype=np.float64)
                              for w in weights["coefs"]]
    model.intercepts_     = [np.array(b, dtype=np.float64)
                              for b in weights["intercepts"]]
    model.n_layers_       = len(model.coefs_) + 1
    model.n_outputs_      = 1
    model.out_activation_ = "logistic"
    model.classes_        = np.array([0, 1])
    return model


def predict_proba_batched(model_obj, X, model_type,
                          feature_names=None, batch=20000):
    n     = X.shape[0]
    proba = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        if model_type == "xgb":
            import xgboost as xgb
            df_batch = pd.DataFrame(X[start:end],
                                    columns=feature_names)
            df_batch = df_batch.reindex(
                columns=model_obj.feature_names, fill_value=0)
            dmat = xgb.DMatrix(df_batch.values,
                               feature_names=model_obj.feature_names)
            proba[start:end] = model_obj.predict(dmat)
        else:
            proba[start:end] = model_obj.predict_proba(
                X[start:end])[:, 1]
    return proba

# ============================================================
# LOAD TEST SET
# ============================================================

print("Loading global test set...")
X_test, y_test = load_test_set(GLOBAL_TEST_PATH)
print(f"  Shape      : {X_test.shape}")
print(f"  Fraud rate : {y_test.mean():.4f}")
fraud_baseline = y_test.mean()   # random PR-AUC baseline

# ============================================================
# RUN INFERENCE FOR EACH MODEL
# ============================================================

results = {}

for name, cfg in MODEL_CONFIGS.items():
    print(f"\nProcessing: {name}")

    if not os.path.exists(cfg["model"]):
        print(f"  ✗ Model not found: {cfg['model']}")
        results[name] = None
        continue

    try:
        if cfg["type"] == "mlp":
            scaler    = joblib.load(cfg["scaler"])
            X_scaled  = scaler.transform(X_test)
            model_obj = load_mlp(cfg["model"], X_scaled.shape[1])
            y_proba   = predict_proba_batched(
                model_obj, X_scaled, "mlp")

        else:
            model_obj = joblib.load(cfg["model"])

            xgb_features = list(model_obj.feature_names_in_)

            df_batch = pd.DataFrame(X_test)

            if len(df_batch.columns) != len(xgb_features):
                df_batch.columns = GLOBAL_FEATURES[:len(df_batch.columns)]

            for col in xgb_features:
                if col not in df_batch.columns:
                    df_batch[col] = 0

            df_batch = df_batch[xgb_features]

            y_proba = model_obj.predict_proba(df_batch)[:, 1]

        fpr, tpr, _   = roc_curve(y_test, y_proba)
        roc_auc       = roc_auc_score(y_test, y_proba)
        pc, rc, _     = precision_recall_curve(y_test, y_proba)
        pr_auc        = auc(rc, pc)

        results[name] = {
            "fpr":     fpr,
            "tpr":     tpr,
            "roc_auc": roc_auc,
            "pc":      pc,
            "rc":      rc,
            "pr_auc":  pr_auc,
        }
        print(f"  ✓ ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        results[name] = None

# ============================================================
# PLOT
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle(
    "ROC and Precision-Recall Curves — All Four Models\n"
    "Global Test Set (250,000 rows · 1.1% fraud rate)",
    fontsize=13, fontweight="bold"
)

legend_handles = []

for name, cfg in MODEL_CONFIGS.items():
    res = results.get(name)
    if res is None:
        continue

    label_roc = f"{name}  (AUC={res['roc_auc']:.4f})"
    label_pr  = f"{name}  (PR-AUC={res['pr_auc']:.4f})"

    axes[0].plot(res["fpr"], res["tpr"],
                 color=cfg["color"],
                 linestyle=cfg["ls"],
                 linewidth=cfg["lw"],
                 label=label_roc)

    axes[1].plot(res["rc"], res["pc"],
                 color=cfg["color"],
                 linestyle=cfg["ls"],
                 linewidth=cfg["lw"],
                 label=label_pr)

    handle = mlines.Line2D(
        [], [],
        color=cfg["color"],
        linestyle=cfg["ls"],
        linewidth=cfg["lw"],
        label=name
    )
    legend_handles.append(handle)

# ── ROC plot formatting ───────────────────────────────────────
axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4,
             label="Random (AUC=0.5000)")
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.02])
axes[0].set_xlabel("False Positive Rate", fontsize=11)
axes[0].set_ylabel("True Positive Rate", fontsize=11)
axes[0].set_title("ROC Curve", fontsize=12, fontweight="bold")
axes[0].legend(fontsize=8, loc="lower right")
axes[0].grid(alpha=0.3)
axes[0].set_facecolor("#f8fafc")

# ── PR plot formatting ────────────────────────────────────────
axes[1].axhline(y=fraud_baseline, color="k", linestyle="--",
                lw=1, alpha=0.4,
                label=f"Random (PR-AUC≈{fraud_baseline:.4f})")
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.02])
axes[1].set_xlabel("Recall", fontsize=11)
axes[1].set_ylabel("Precision", fontsize=11)
axes[1].set_title("Precision-Recall Curve", fontsize=12,
                  fontweight="bold")
axes[1].legend(fontsize=8, loc="upper right")
axes[1].grid(alpha=0.3)
axes[1].set_facecolor("#f8fafc")

# ── operating point marker at Recall=0.80 ────────────────────
for name, cfg in MODEL_CONFIGS.items():
    res = results.get(name)
    if res is None:
        continue
    idx = np.argmin(np.abs(res["rc"][:-1] - 0.80))
    axes[1].scatter(res["rc"][idx], res["pc"][idx],
                    color=cfg["color"], s=60,
                    zorder=5, marker="o")

axes[1].annotate("Operating\npoint\n(Recall=0.80)",
                 xy=(0.80, 0.01), xytext=(0.65, 0.15),
                 fontsize=7.5, color="#475569",
                 arrowprops=dict(arrowstyle="->",
                                 color="#475569", lw=0.8))

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight",
            facecolor="white")
plt.close()

print(f"\n✓ Saved: {OUTPUT_PATH}")
print("Use this as roc_comparison.png in your PPT and IEEE paper.")
