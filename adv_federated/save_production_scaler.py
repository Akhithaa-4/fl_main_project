# Run this once after training completes
# save_production_scaler.py

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = r"C:\Users\Akhitha P\OneDrive\Desktop\fl_main_project"
DATA_DIR     = os.path.join(PROJECT_ROOT, "dataset", "fl_clients")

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

dfs = []
for i in range(1, 6):
    df = pd.read_csv(os.path.join(DATA_DIR, f"client_{i}.csv"))
    X  = pd.get_dummies(df.drop(columns=["fraud_bool"]), drop_first=True)
    for col in GLOBAL_FEATURES:
        if col not in X.columns:
            X[col] = 0
    X = X[GLOBAL_FEATURES]
    dfs.append(X.values)
    print(f"Loaded client_{i}.csv")

X_all  = np.vstack(dfs)
scaler = StandardScaler()
scaler.fit(X_all)

# Save to both locations used by the web app
out1 = os.path.join(PROJECT_ROOT, "federated", "fedavg_production_scaler.pkl")
out2 = os.path.join(PROJECT_ROOT, "adv_federated", "secure_scaler.pkl")

joblib.dump(scaler, out1)
joblib.dump(scaler, out2)

print(f"\n✓ Production scaler saved to:")
print(f"  {out1}")
print(f"  {out2}")
print(f"\nMean[:5]  : {scaler.mean_[:5].round(4)}")
print(f"Scale[:5] : {scaler.scale_[:5].round(4)}")
print(f"n_features: {scaler.n_features_in_}")
