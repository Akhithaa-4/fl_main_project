"""
XGB-FL Fraud Detection Web App
Serves four models: Centralized XGBoost, FedAvg MLP,
SecureAgg MLP, Isolated MLP (Bank 1 only)

Sample cases are always loaded from the global test set
so the demo always uses real unseen data.
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd

from flask import Flask, request, jsonify, render_template
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ============================================================
# PATHS
# ============================================================

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

PATHS = {
    "xgb_model":        os.path.join(PROJECT_ROOT, "baseline",
                                     "models", "best_centralized_xgboost.pkl"),
    "fedavg_model":     os.path.join(PROJECT_ROOT, "federated",
                                     "models", "best_fedavg_model.json"),
    "fedavg_scaler":    os.path.join(PROJECT_ROOT, "federated",
                                     "fedavg_production_scaler.pkl"),
    "secureagg_model":  os.path.join(PROJECT_ROOT, "adv_federated",
                                     "models", "best_dh_secureagg_model.json"),
    "secureagg_scaler": os.path.join(PROJECT_ROOT, "adv_federated",
                                     "secure_scaler.pkl"),
    "isolated_model":   os.path.join(PROJECT_ROOT, "isolated",
                                     "models", "isolated_bank1_model.json"),
    "isolated_scaler":  os.path.join(PROJECT_ROOT, "isolated",
                                     "models", "isolated_scaler.pkl"),
    "global_test":      os.path.join(PROJECT_ROOT, "dataset",
                                     "global_test.csv"),
    "xgb_report":       os.path.join(PROJECT_ROOT, "baseline",
                                     "logs", "test",
                                     "evaluation_report.json"),
    "fedavg_report":    os.path.join(PROJECT_ROOT, "federated",
                                     "logs", "test",
                                     "evaluation_report.json"),
    "secureagg_report": os.path.join(PROJECT_ROOT, "adv_federated",
                                     "logs", "secureagg_test",
                                     "evaluation_report.json"),
    "isolated_report":  os.path.join(PROJECT_ROOT, "isolated",
                                     "logs", "isolated_test",
                                     "evaluation_report.json"),
}

# ============================================================
# FEATURE LIST — 48 features, same for all models
# ============================================================

MLP_FEATURES = [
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
# TEMPERATURE SCALING
# FL model weights are saturated — temperature scaling divides
# the pre-sigmoid logit by T to spread probabilities.
# T=100 for FedAvg, T=70 for SecureAgg (tuned to logit scale).
# ============================================================

TEMPERATURE = {
    "fedavg":    100.0,
    "secureagg": 70.0,
    "isolated":  1.0,
    "xgboost":   1.0,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def mlp_predict_with_temperature(model, X_scaled, temperature=1.0):
    activation = X_scaled.copy()
    for i in range(len(model.coefs_) - 1):
        activation = np.dot(activation, model.coefs_[i]) + model.intercepts_[i]
        activation = np.maximum(0, activation)
    logit = np.dot(activation, model.coefs_[-1]) + model.intercepts_[-1]
    prob  = sigmoid(logit / temperature)
    return float(prob[0, 0]) if prob.ndim == 2 else float(prob[0])

# ============================================================
# MODEL + THRESHOLD STORAGE
# ============================================================

models     = {}
scalers    = {}
thresholds = {
    "xgboost":   0.35,
    "fedavg":    0.35,
    "secureagg": 0.35,
    "isolated":  0.35,
}

# ============================================================
# HELPERS
# ============================================================

def load_threshold_from_report(report_path, fallback=0.35):
    try:
        if os.path.exists(report_path):
            with open(report_path) as f:
                report = json.load(f)
            return float(report.get("threshold", fallback))
    except Exception:
        pass
    return fallback


def load_mlp_from_json(model_path, n_features):
    with open(model_path, "r") as f:
        weights = json.load(f)
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation="relu",
        solver="adam", max_iter=1, random_state=42, warm_start=True
    )
    rng = np.random.RandomState(42)
    model.partial_fit(rng.randn(4, n_features),
                      [0, 1, 0, 1],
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

# ============================================================
# MODEL LOADING
# ============================================================

def init_models():
    global thresholds

    try:
        models["xgboost"] = joblib.load(PATHS["xgb_model"])
        thresholds["xgboost"] = load_threshold_from_report(
            PATHS["xgb_report"], fallback=0.35)
        print(f"✓ XGBoost loaded   (threshold={thresholds['xgboost']:.4f})")
    except Exception as e:
        print(f"✗ XGBoost: {e}")
        models["xgboost"] = None

    try:
        models["fedavg"]     = load_mlp_from_json(
            PATHS["fedavg_model"], len(MLP_FEATURES))
        scalers["fedavg"]    = joblib.load(PATHS["fedavg_scaler"])
        thresholds["fedavg"] = 0.4965  # recalibrated for T=100 scaled outputs
        print(f"✓ FedAvg loaded    (threshold={thresholds['fedavg']:.4f}  T={TEMPERATURE['fedavg']})")
    except Exception as e:
        print(f"✗ FedAvg: {e}")
        models["fedavg"] = None

    try:
        models["secureagg"]     = load_mlp_from_json(
            PATHS["secureagg_model"], len(MLP_FEATURES))
        scalers["secureagg"]    = joblib.load(PATHS["secureagg_scaler"])
        thresholds["secureagg"] = 0.4980  # recalibrated for T=70 scaled outputs
        print(f"✓ SecureAgg loaded (threshold={thresholds['secureagg']:.4f}  T={TEMPERATURE['secureagg']})")
    except Exception as e:
        print(f"✗ SecureAgg: {e}")
        models["secureagg"] = None

    try:
        models["isolated"]     = load_mlp_from_json(
            PATHS["isolated_model"], len(MLP_FEATURES))
        scalers["isolated"]    = joblib.load(PATHS["isolated_scaler"])
        thresholds["isolated"] = load_threshold_from_report(
            PATHS["isolated_report"], fallback=0.35)
        print(f"✓ Isolated loaded  (threshold={thresholds['isolated']:.4f})")
    except Exception as e:
        print(f"✗ Isolated: {e}")
        models["isolated"] = None

# ============================================================
# FEATURE BUILDER — single function for all models
# ============================================================

def build_feature_vector(data: dict) -> np.ndarray:
    row = {}
    numeric = [
        'income', 'name_email_similarity', 'prev_address_months_count',
        'current_address_months_count', 'customer_age', 'days_since_request',
        'intended_balcon_amount', 'zip_count_4w', 'velocity_6h', 'velocity_24h',
        'velocity_4w', 'bank_branch_count_8w', 'date_of_birth_distinct_emails_4w',
        'credit_risk_score', 'email_is_free', 'phone_home_valid',
        'phone_mobile_valid', 'bank_months_count', 'has_other_cards',
        'proposed_credit_limit', 'foreign_request', 'session_length_in_minutes',
        'keep_alive_session', 'device_distinct_emails_8w'
    ]
    for f in numeric:
        row[f] = float(data.get(f, 0))
    for pt in ['AA', 'AB', 'AC', 'AD', 'AE']:
        row[f'payment_type_{pt}'] = (
            1.0 if data.get('payment_type') == pt else 0.0)
    for es in ['CA', 'CB', 'CC', 'CD', 'CE', 'CF']:
        row[f'employment_status_{es}'] = (
            1.0 if data.get('employment_status') == es else 0.0)
    for hs in ['BA', 'BB', 'BC', 'BD', 'BE', 'BF', 'BG']:
        row[f'housing_status_{hs}'] = (
            1.0 if data.get('housing_status') == hs else 0.0)
    row['source_INTERNET'] = (
        1.0 if data.get('source') == 'INTERNET' else 0.0)
    row['source_TELEAPP']  = (
        1.0 if data.get('source') == 'TELEAPP'  else 0.0)
    for dos in ['linux', 'macintosh', 'other', 'windows']:
        row[f'device_os_{dos}'] = (
            1.0 if data.get('device_os') == dos else 0.0)
    return np.array([row.get(f, 0.0) for f in MLP_FEATURES],
                    dtype=np.float64)

# ============================================================
# PREDICTION
# ============================================================

def predict_single(model_name: str, data: dict):
    model = models.get(model_name)
    if model is None:
        return None, None, "Model not loaded"

    try:
        vec = build_feature_vector(data)

        if model_name == "xgboost":
            df   = pd.DataFrame([vec], columns=MLP_FEATURES)
            prob = float(model.predict_proba(df)[0, 1])
        else:
            scaler = scalers.get(model_name)
            X      = scaler.transform(vec.reshape(1, -1))
            T      = TEMPERATURE.get(model_name, 1.0)
            if T != 1.0:
                prob = mlp_predict_with_temperature(model, X, T)
            else:
                prob = float(model.predict_proba(X)[0, 1])

        threshold = thresholds[model_name]
        verdict   = "FRAUD" if prob >= threshold else "LEGITIMATE"
        return prob, verdict, None

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, None, str(e)

# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No data received"}), 400

    selected_models = data.get(
        "models", ["isolated", "fedavg", "secureagg", "xgboost"])

    results = {}
    for m in selected_models:
        prob, verdict, err = predict_single(m, data)
        results[m] = {
            "probability": round(prob * 100, 2) if prob is not None else None,
            "verdict":     verdict,
            "threshold":   round(thresholds.get(m, 0.35) * 100, 2),
            "error":       err
        }

    return jsonify({"results": results})


@app.route("/sample_cases")
def sample_cases():
    """
    Loads 20 real cases (10 fraud + 10 legit) directly from the
    global test CSV. Supports ?page=N for pagination — each page
    uses a different random seed so you always get fresh cases.
    """
    try:
        page = int(request.args.get("page", 1))
        seed = 42 + (page - 1) * 17   # different seed per page

        df   = pd.read_csv(PATHS["global_test"])
        X_df = pd.get_dummies(df.drop(columns=['fraud_bool']))
        for col in MLP_FEATURES:
            if col not in X_df.columns:
                X_df[col] = 0
        X_df               = X_df[MLP_FEATURES]
        X_df['fraud_bool'] = df['fraud_bool'].values

        fraud    = X_df[X_df['fraud_bool'] == 1].sample(10, random_state=seed)
        legit    = X_df[X_df['fraud_bool'] == 0].sample(10, random_state=seed)
        combined = pd.concat([fraud, legit]).sample(frac=1, random_state=seed)

        cases = []
        for _, row in combined.iterrows():
            case = {col: float(row[col]) if not pd.isna(row[col]) else 0.0
                    for col in MLP_FEATURES}
            case['actual_label'] = int(row['fraud_bool'])

            for pt in ['AA', 'AB', 'AC', 'AD', 'AE']:
                if row.get(f'payment_type_{pt}', 0) == 1:
                    case['payment_type'] = pt
                    break
            else:
                case['payment_type'] = 'AC'

            for es in ['CA', 'CB', 'CC', 'CD', 'CE', 'CF']:
                if row.get(f'employment_status_{es}', 0) == 1:
                    case['employment_status'] = es
                    break
            else:
                case['employment_status'] = 'CB'

            for hs in ['BA', 'BB', 'BC', 'BD', 'BE', 'BF', 'BG']:
                if row.get(f'housing_status_{hs}', 0) == 1:
                    case['housing_status'] = hs
                    break
            else:
                case['housing_status'] = 'BB'

            case['source'] = (
                'INTERNET' if row.get('source_INTERNET', 0) == 1
                else 'TELEAPP')
            case['device_os'] = next(
                (dos for dos in ['linux', 'macintosh', 'other', 'windows']
                 if row.get(f'device_os_{dos}', 0) == 1), 'windows')

            cases.append(case)

        return jsonify({"cases": cases, "page": page})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model_status")
def model_status():
    return jsonify({
        m: {
            "status":    "loaded" if models.get(m) is not None
                         else "not loaded",
            "threshold": round(thresholds.get(m, 0.35) * 100, 2)
        }
        for m in ["isolated", "fedavg", "secureagg", "xgboost"]
    })


if __name__ == "__main__":
    init_models()
    app.run(debug=True, port=5001)
    