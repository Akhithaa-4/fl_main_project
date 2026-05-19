"""
Fraud Detection Web App
Serves three models: Centralized XGBoost, FedAvg MLP, SecureAgg MLP
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ============================================================
# PATHS — adjust to your project structure
# ============================================================

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

PATHS = {
    "xgb_model":        os.path.join(PROJECT_ROOT, "baseline",   "models", "xgb_fraud_advanced.pkl"),
    "fedavg_model":     os.path.join(PROJECT_ROOT, "federated", "models", "best_fedavg_model.json"),
    "secureagg_model":  os.path.join(PROJECT_ROOT, "adv_federated", "models", "best_secureagg_model.json"),
    "fedavg_scaler":    os.path.join(PROJECT_ROOT, "federated", "fedavg_production_scaler.pkl"),
    "secureagg_scaler": os.path.join(PROJECT_ROOT, "adv_federated", "secure_scaler.pkl"),
    "global_test":      os.path.join(PROJECT_ROOT, "dataset",       "global_test.csv"),
}

# ============================================================
# GLOBAL FEATURE LIST (must match training)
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
# MODEL LOADING
# ============================================================

models  = {}
scalers = {}

def load_mlp_from_json(model_path, n_features):
    from sklearn.neural_network import MLPClassifier
    with open(model_path, "r") as f:
        weights = json.load(f)
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), activation="relu",
        solver="adam", max_iter=1, random_state=42, warm_start=True
    )
    rng = np.random.RandomState(42)
    model.partial_fit(rng.randn(4, n_features), [0,1,0,1], classes=np.array([0,1]))
    model.coefs_          = [np.array(w, dtype=np.float64) for w in weights["coefs"]]
    model.intercepts_     = [np.array(b, dtype=np.float64) for b in weights["intercepts"]]
    model.n_layers_       = len(model.coefs_) + 1
    model.n_outputs_      = 1
    model.out_activation_ = "logistic"
    model.classes_        = np.array([0, 1])
    return model

def init_models():
    n = len(GLOBAL_FEATURES)

    # XGBoost
    try:
        import xgboost as xgb
        models["xgboost"] = joblib.load(PATHS["xgb_model"])
        print("✓ XGBoost model loaded")
    except Exception as e:
        print(f"✗ XGBoost: {e}")
        models["xgboost"] = None

    # FedAvg MLP
    try:
        models["fedavg"] = load_mlp_from_json(PATHS["fedavg_model"], n)
        scalers["fedavg"] = joblib.load(PATHS["fedavg_scaler"])
        print("✓ FedAvg model loaded")
    except Exception as e:
        print(f"✗ FedAvg: {e}")
        models["fedavg"] = None

    # SecureAgg MLP
    try:
        models["secureagg"] = load_mlp_from_json(PATHS["secureagg_model"], n)
        scalers["secureagg"] = joblib.load(PATHS["secureagg_scaler"])
        print("✓ SecureAgg model loaded")
    except Exception as e:
        print(f"✗ SecureAgg: {e}")
        models["secureagg"] = None

# ============================================================
# FEATURE BUILDER
# ============================================================

def build_feature_vector(data: dict) -> np.ndarray:
    row = {}

    # Numeric fields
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

    # One-hot: payment_type
    for pt in ['AA','AB','AC','AD','AE']:
        row[f'payment_type_{pt}'] = 1.0 if data.get('payment_type') == pt else 0.0

    # One-hot: employment_status
    for es in ['CA','CB','CC','CD','CE','CF']:
        row[f'employment_status_{es}'] = 1.0 if data.get('employment_status') == es else 0.0

    # One-hot: housing_status
    for hs in ['BA','BB','BC','BD','BE','BF','BG']:
        row[f'housing_status_{hs}'] = 1.0 if data.get('housing_status') == hs else 0.0

    # One-hot: source
    row['source_INTERNET'] = 1.0 if data.get('source') == 'INTERNET' else 0.0
    row['source_TELEAPP']  = 1.0 if data.get('source') == 'TELEAPP'  else 0.0

    # One-hot: device_os
    for dos in ['linux','macintosh','other','windows']:
        row[f'device_os_{dos}'] = 1.0 if data.get('device_os') == dos else 0.0

    # Build ordered array
    vec = np.array([row.get(f, 0.0) for f in GLOBAL_FEATURES], dtype=np.float64)
    return vec

# ============================================================
# PREDICTION
# ============================================================

THRESHOLDS = {
    "xgboost":  0.35,
    "fedavg":   0.35,
    "secureagg": 0.35,
}

def predict_single(model_name: str, feature_vec: np.ndarray):
    model = models.get(model_name)
    if model is None:
        return None, None, "Model not loaded"

    try:
        if model_name == "xgboost":
            import xgboost as xgb
            df = pd.DataFrame([feature_vec], columns=GLOBAL_FEATURES)
            df = df.reindex(columns=model.feature_names, fill_value=0)
            dmat = xgb.DMatrix(df.values, feature_names=model.feature_names)
            prob = float(model.predict(dmat)[0])
        else:
            scaler = scalers.get(model_name)
            X = scaler.transform(feature_vec.reshape(1, -1))
            prob = float(model.predict_proba(X)[0, 1])

        threshold = THRESHOLDS[model_name]
        verdict   = "FRAUD" if prob >= threshold else "LEGITIMATE"
        return prob, verdict, None

    except Exception as e:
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

    selected_models = data.get("models", ["xgboost", "fedavg", "secureagg"])
    feature_vec = build_feature_vector(data)

    results = {}
    for m in selected_models:
        prob, verdict, err = predict_single(m, feature_vec)
        results[m] = {
            "probability": round(prob * 100, 2) if prob is not None else None,
            "verdict": verdict,
            "threshold": THRESHOLDS[m] * 100,
            "error": err
        }

    return jsonify({"results": results})

@app.route("/sample_cases")
def sample_cases():
    """
    Return curated sample transactions.
    First tries pre-generated sample_cases.json (fast),
    then falls back to reading global_test.csv directly.
    Run generate_samples.py once to create the JSON.
    """
    # Fast path — pre-generated JSON
    json_path = os.path.join(BASE_DIR, "sample_cases.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return jsonify(json.load(f))

    # Fallback — read live from CSV
    try:
        df = pd.read_csv(PATHS["global_test"])
        X_df = pd.get_dummies(df.drop(columns=['fraud_bool']), drop_first=True)
        for col in GLOBAL_FEATURES:
            if col not in X_df.columns:
                X_df[col] = 0
        X_df = X_df[GLOBAL_FEATURES]
        X_df['fraud_bool'] = df['fraud_bool'].values

        fraud    = X_df[X_df['fraud_bool'] == 1].sample(10, random_state=42)
        legit    = X_df[X_df['fraud_bool'] == 0].sample(10, random_state=42)
        combined = pd.concat([fraud, legit]).sample(frac=1, random_state=42)

        cases = []
        for _, row in combined.iterrows():
            case = {col: float(row[col]) if not pd.isna(row[col]) else 0.0
                    for col in GLOBAL_FEATURES}
            case['actual_label'] = int(row['fraud_bool'])

            # Reverse one-hot for UI dropdowns
            for pt in ['AA','AB','AC','AD','AE']:
                if row.get(f'payment_type_{pt}', 0) == 1:
                    case['payment_type'] = pt; break
            else:
                case['payment_type'] = 'AC'

            for es in ['CA','CB','CC','CD','CE','CF']:
                if row.get(f'employment_status_{es}', 0) == 1:
                    case['employment_status'] = es; break
            else:
                case['employment_status'] = 'CB'

            for hs in ['BA','BB','BC','BD','BE','BF','BG']:
                if row.get(f'housing_status_{hs}', 0) == 1:
                    case['housing_status'] = hs; break
            else:
                case['housing_status'] = 'BB'

            case['source']    = 'INTERNET' if row.get('source_INTERNET',0)==1 else 'TELEAPP'
            case['device_os'] = next(
                (dos for dos in ['linux','macintosh','other','windows']
                 if row.get(f'device_os_{dos}',0)==1), 'windows')

            cases.append(case)

        return jsonify({"cases": cases})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/model_status")
def model_status():
    return jsonify({
        m: ("loaded" if models.get(m) is not None else "not loaded")
        for m in ["xgboost", "fedavg", "secureagg"]
    })

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    init_models()
    app.run(debug=True, port=5001)
