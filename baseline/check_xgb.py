"""
Check retrained XGBoost model — feature names and test prediction.
Run from the baseline/ folder.
"""
import os
import joblib
import numpy as np
import pandas as pd

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

MODEL_PATH = os.path.join(SCRIPT_DIR, "models",
                          "best_centralized_xgboost.pkl")
TEST_PATH  = os.path.join(PROJECT_ROOT, "dataset", "global_test.csv")

model = joblib.load(MODEL_PATH)
print(f"Model type        : {type(model)}")
print(f"Feature names     : {model.feature_names_in_[:5]} ... ({len(model.feature_names_in_)} total)")

# Build the exact same fraud vector the web app would send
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

# Clear fraud transaction
fraud_row = {f: 0.0 for f in MLP_FEATURES}
fraud_row.update({
    'income': 0.90,
    'name_email_similarity': 0.10,
    'prev_address_months_count': 2,
    'current_address_months_count': 3,
    'customer_age': 50,
    'days_since_request': 20,
    'intended_balcon_amount': 500,
    'zip_count_4w': 500,
    'velocity_6h': 9000,
    'velocity_24h': 16000,
    'velocity_4w': 25000,
    'bank_branch_count_8w': 1,
    'date_of_birth_distinct_emails_4w': 3,
    'credit_risk_score': -100,
    'email_is_free': 1,
    'phone_home_valid': 0,
    'phone_mobile_valid': 0,
    'bank_months_count': 2,
    'has_other_cards': 0,
    'proposed_credit_limit': 1500,
    'foreign_request': 1,
    'session_length_in_minutes': 1,
    'keep_alive_session': 0,
    'device_distinct_emails_8w': 4,
    'payment_type_AA': 1,
    'employment_status_CA': 1,
    'housing_status_BA': 1,
    'source_TELEAPP': 1,
    'device_os_other': 1,
})

df = pd.DataFrame([fraud_row], columns=MLP_FEATURES)
prob = float(model.predict_proba(df)[0, 1])
print(f"\nFraud probability : {prob:.6f}")
print(f"Threshold (69.7%) : 0.697")
print(f"Verdict           : {'FRAUD' if prob >= 0.697 else 'LEGITIMATE'}")

# Also check on a sample from the test set
print("\n--- Test set sample ---")
test_df = pd.read_csv(TEST_PATH)
X_test  = pd.get_dummies(test_df.drop(columns=['fraud_bool']))
for col in MLP_FEATURES:
    if col not in X_test.columns:
        X_test[col] = 0
X_test = X_test[MLP_FEATURES]
y_test = test_df['fraud_bool'].values

fraud_idx = np.where(y_test == 1)[0][:10]
probs = model.predict_proba(X_test.iloc[fraud_idx])[: , 1]
print(f"Probs on 10 real fraud cases: {probs.round(4)}")
print(f"Any above threshold 0.697?  : {(probs >= 0.697).any()}")
print(f"Mean prob on fraud cases    : {probs.mean():.4f}")
