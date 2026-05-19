# ==========================================================
# DISPLAY RAW VARIANT FEATURES vs FINAL CLIENT FEATURES
# ==========================================================

import pandas as pd

# ----------------------------------------------------------
# RAW VARIANT FILES
# ----------------------------------------------------------

variant_files = {
    "Variant I": "dataset/Variant I.csv",
    "Variant II": "dataset/Variant II.csv",
    "Variant III": "dataset/Variant III.csv",
    "Variant IV": "dataset/Variant IV.csv",
    "Variant V": "dataset/Variant V.csv"
}

print("\n" + "="*70)
print("RAW VARIANT FEATURE COUNTS")
print("="*70)

raw_feature_summary = []

for name, path in variant_files.items():

    df = pd.read_csv(path, nrows=5)

    total_cols = len(df.columns)

    feature_cols = total_cols - 1   # remove fraud_bool

    raw_feature_summary.append({
        "Dataset": name,
        "Raw Columns": total_cols,
        "Raw Features": feature_cols
    })

    print(f"\n{name}")
    print(f"Total Columns : {total_cols}")
    print(f"Feature Count : {feature_cols}")

    print("\nFeature Names:")
    print(list(df.columns))


# ==========================================================
# GLOBAL FEATURE ALIGNMENT (48 FEATURES)
# ==========================================================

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

print("\n" + "="*70)
print("GLOBAL ALIGNED FEATURE SPACE")
print("="*70)

print(f"\nFinal Global Feature Count: {len(GLOBAL_FEATURES)}")

print("\nAligned Feature Names:\n")

for i, feature in enumerate(GLOBAL_FEATURES, 1):
    print(f"{i:02d}. {feature}")

# ==========================================================
# CLIENT FEATURE ALIGNMENT CHECK
# ==========================================================

print("\n" + "="*70)
print("CLIENT FEATURE ALIGNMENT CHECK")
print("="*70)

client_files = {
    "Client 1": "dataset/fl_clients/client_1.csv",
    "Client 2": "dataset/fl_clients/client_2.csv",
    "Client 3": "dataset/fl_clients/client_3.csv",
    "Client 4": "dataset/fl_clients/client_4.csv",
    "Client 5": "dataset/fl_clients/client_5.csv"
}

for client_name, path in client_files.items():

    df = pd.read_csv(path, nrows=5)

    X_df = df.drop(columns=['fraud_bool'])

    # One-hot encoding
    X_df = pd.get_dummies(
        X_df,
        drop_first=True
    )

    original_encoded = len(X_df.columns)

    # Add missing columns
    for col in GLOBAL_FEATURES:

        if col not in X_df.columns:
            X_df[col] = 0

    # Force same order
    X_df = X_df[GLOBAL_FEATURES]

    final_features = len(X_df.columns)

    print(f"\n{client_name}")
    print(f"Encoded Features Before Alignment : {original_encoded}")
    print(f"Final Features After Alignment   : {final_features}")

# ==========================================================
# FINAL SUMMARY TABLE
# ==========================================================

print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)

summary_df = pd.DataFrame(raw_feature_summary)

summary_df["Final Aligned Features"] = 48

print(summary_df)

print("""
Explanation:
- Raw variants contain different feature distributions
- One-hot encoding creates different column counts
- GLOBAL_FEATURES aligns all clients to 48 dimensions
- Missing columns are zero-filled
- This enables federated aggregation
""")
