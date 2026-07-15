# =============================================================================
# CENTRALIZED XGBOOST TRAINING
# 48 FEATURES — MATCHED WITH FL MODELS
# ORIGINAL HYPERPARAMETERS + VALIDATION SPLIT + EARLY STOPPING
# =============================================================================

import os
import joblib
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================

DATA_DIR  = r"C:\Users\Akhitha P\OneDrive\Desktop\fl_main_project\dataset\fl_clients"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# 48 FEATURES — SAME AS FL MODELS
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
    'device_os_windows'
]

# =============================================================================
# LOAD ALL 5 CLIENT DATASETS
# =============================================================================

client_files = [
    "client_1.csv", "client_2.csv", "client_3.csv",
    "client_4.csv", "client_5.csv"
]

dfs = []
print("\nLoading datasets...")
for file in client_files:
    path = os.path.join(DATA_DIR, file)
    df   = pd.read_csv(path)
    print(f"  {file}: {df.shape}")
    dfs.append(df)

train_df = pd.concat(dfs, ignore_index=True)
print(f"\nCombined: {train_df.shape}")
print(f"Fraud rate: {train_df['fraud_bool'].mean():.4f}")

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

X = pd.get_dummies(train_df.drop(columns=["fraud_bool"]))
X = X.reindex(columns=GLOBAL_FEATURES, fill_value=0)
y = train_df["fraud_bool"].astype(np.int32)

print(f"Features : {X.shape[1]}")

# =============================================================================
# TRAIN / VALIDATION SPLIT (stratified 80:20)
# =============================================================================

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print(f"\nTrain : {X_train.shape}  fraud={y_train.mean():.4f}")
print(f"Val   : {X_val.shape}   fraud={y_val.mean():.4f}")

# =============================================================================
# CLASS IMBALANCE
# =============================================================================

neg = (y_train == 0).sum()
pos = (y_train == 1).sum()
scale_pos_weight = neg / pos
print(f"\nscale_pos_weight = {scale_pos_weight:.2f}")

# =============================================================================
# MODEL — original hyperparameters that gave 96.53% accuracy
# =============================================================================

model = XGBClassifier(
    n_estimators=1500,
    max_depth=8,
    learning_rate=0.05,

    subsample=0.8,
    colsample_bytree=0.8,

    objective='binary:logistic',
    eval_metric='auc',

    scale_pos_weight=scale_pos_weight,

    tree_method='hist',
    early_stopping_rounds=100,

    random_state=42,
    n_jobs=-1,
    verbosity=1
)

# =============================================================================
# TRAIN WITH EARLY STOPPING ON VALIDATION AUC
# =============================================================================

print("\nTraining with early stopping (patience=100 on val AUC)...\n")

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

print(f"\nBest iteration : {model.best_iteration}")
print(f"Best val AUC   : {model.best_score:.4f}")

# =============================================================================
# SAVE
# =============================================================================

save_path = os.path.join(MODEL_DIR, "best_centralized_xgboost.pkl")
joblib.dump(model, save_path)
print(f"\n✓ Model saved: {save_path}")
print(f"  Features   : {len(GLOBAL_FEATURES)}")
print(f"  Trees used : {model.best_iteration + 1}")
print("\nDone! Run centralized_evaluate.py next.")
