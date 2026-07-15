"""
Find correct thresholds for temperature-scaled FL model outputs.
Run from the fraud_app/ folder.

The evaluation thresholds were computed on raw sigmoid outputs.
Temperature scaling changes the probability distribution, so the
thresholds need to be recalibrated on the scaled outputs.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PATHS = {
    "fedavg_model":     os.path.join(PROJECT_ROOT, "federated", "models", "best_fedavg_model.json"),
    "fedavg_scaler":    os.path.join(PROJECT_ROOT, "federated", "fedavg_production_scaler.pkl"),
    "secureagg_model":  os.path.join(PROJECT_ROOT, "adv_federated", "models", "best_dh_secureagg_model.json"),
    "secureagg_scaler": os.path.join(PROJECT_ROOT, "adv_federated", "secure_scaler.pkl"),
    "isolated_model":   os.path.join(PROJECT_ROOT, "isolated", "models", "isolated_bank1_model.json"),
    "isolated_scaler":  os.path.join(PROJECT_ROOT, "isolated", "models", "isolated_scaler.pkl"),
    "global_test":      os.path.join(PROJECT_ROOT, "dataset", "global_test.csv"),
}

MLP_FEATURES = [
    'income','name_email_similarity','prev_address_months_count',
    'current_address_months_count','customer_age','days_since_request',
    'intended_balcon_amount','zip_count_4w','velocity_6h','velocity_24h',
    'velocity_4w','bank_branch_count_8w','date_of_birth_distinct_emails_4w',
    'credit_risk_score','email_is_free','phone_home_valid','phone_mobile_valid',
    'bank_months_count','has_other_cards','proposed_credit_limit','foreign_request',
    'session_length_in_minutes','keep_alive_session','device_distinct_emails_8w',
    'payment_type_AA','payment_type_AB','payment_type_AC','payment_type_AD','payment_type_AE',
    'employment_status_CA','employment_status_CB','employment_status_CC',
    'employment_status_CD','employment_status_CE','employment_status_CF',
    'housing_status_BA','housing_status_BB','housing_status_BC','housing_status_BD',
    'housing_status_BE','housing_status_BF','housing_status_BG',
    'source_INTERNET','source_TELEAPP',
    'device_os_linux','device_os_macintosh','device_os_other','device_os_windows'
]

TEMPERATURE = {"fedavg": 100.0, "secureagg": 70.0, "isolated": 1.0}
TARGET_RECALL = 0.80

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def load_mlp(path, n):
    with open(path) as f:
        w = json.load(f)
    m = MLPClassifier(hidden_layer_sizes=(256,128,64), activation='relu',
                      solver='adam', max_iter=1, random_state=42, warm_start=True)
    rng = np.random.RandomState(42)
    m.partial_fit(rng.randn(4, n), [0,1,0,1], classes=np.array([0,1]))
    m.coefs_          = [np.array(c, dtype=np.float64) for c in w["coefs"]]
    m.intercepts_     = [np.array(b, dtype=np.float64) for b in w["intercepts"]]
    m.n_layers_       = len(m.coefs_) + 1
    m.n_outputs_      = 1
    m.out_activation_ = "logistic"
    m.classes_        = np.array([0,1])
    return m

def predict_batch(model, X_scaled, T):
    """Run forward pass with temperature scaling on full batch."""
    a = X_scaled.copy()
    for i in range(len(model.coefs_) - 1):
        a = np.maximum(0, np.dot(a, model.coefs_[i]) + model.intercepts_[i])
    logit = np.dot(a, model.coefs_[-1]) + model.intercepts_[-1]
    probs = sigmoid(logit / T)
    if probs.ndim == 2:
        return probs[:, 0]
    return probs

# Load test set
print("Loading test set...")
df   = pd.read_csv(PATHS["global_test"])
X_df = pd.get_dummies(df.drop(columns=['fraud_bool']))
for col in MLP_FEATURES:
    if col not in X_df.columns:
        X_df[col] = 0
X_df = X_df[MLP_FEATURES]
y    = df['fraud_bool'].values
print(f"Test set: {len(y)} rows, fraud={y.mean():.4f}")

n = len(MLP_FEATURES)

CONFIGS = {
    "fedavg":    (PATHS["fedavg_model"],    PATHS["fedavg_scaler"]),
    "secureagg": (PATHS["secureagg_model"], PATHS["secureagg_scaler"]),
    "isolated":  (PATHS["isolated_model"],  PATHS["isolated_scaler"]),
}

results = {}
for name, (mpath, spath) in CONFIGS.items():
    print(f"\n{'='*50}")
    print(f"Model: {name}  T={TEMPERATURE[name]}")

    model  = load_mlp(mpath, n)
    scaler = joblib.load(spath)

    X_scaled = scaler.transform(X_df.values)
    T        = TEMPERATURE[name]

    if T != 1.0:
        probs = predict_batch(model, X_scaled, T)
    else:
        probs = model.predict_proba(X_scaled)[:, 1]

    print(f"  Prob range : {probs.min():.4f} to {probs.max():.4f}")
    print(f"  Mean prob  : {probs.mean():.4f}")
    print(f"  ROC-AUC    : {roc_auc_score(y, probs):.4f}")

    # Find threshold for recall >= 0.80
    precisions, recalls, thresholds = precision_recall_curve(y, probs)
    valid = np.where(recalls[:-1] >= TARGET_RECALL)[0]

    if len(valid) > 0:
        best_idx  = valid[-1]
        threshold = float(thresholds[best_idx])
        precision = float(precisions[best_idx])
        recall    = float(recalls[best_idx])
    else:
        threshold = 0.5
        precision = 0.0
        recall    = 0.0

    y_pred = (probs >= threshold).astype(int)
    acc    = (y_pred == y).mean()

    print(f"  New threshold : {threshold:.4f}  ({threshold*100:.2f}%)")
    print(f"  Precision     : {precision:.4f}")
    print(f"  Recall        : {recall:.4f}")
    print(f"  Accuracy      : {acc:.4f}")

    results[name] = {"threshold": threshold, "precision": precision,
                     "recall": recall, "accuracy": acc}

print("\n" + "="*50)
print("COPY THESE THRESHOLDS INTO app.py TEMPERATURE dict section:")
print("="*50)
for name, r in results.items():
    print(f'  "{name}": {r["threshold"]:.4f},  '
          f'# recall={r["recall"]:.4f} acc={r["accuracy"]:.4f}')
    