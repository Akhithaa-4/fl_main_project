"""
Generate sample test cases for the fraud detection demo.
Run this ONCE to create sample_cases.json in the app folder.
It reads from global_test.csv — 10 fraud + 10 legitimate cases.
"""

import os, json, pandas as pd, numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_PATH    = os.path.join(PROJECT_ROOT, "dataset", "global_test.csv")
OUT_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_cases.json")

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

print(f"Reading: {TEST_PATH}")
df = pd.read_csv(TEST_PATH)
print(f"Loaded: {df.shape} | Fraud: {df['fraud_bool'].sum()}")

# One-hot encode
X_df = pd.get_dummies(df.drop(columns=['fraud_bool']), drop_first=True)
for col in GLOBAL_FEATURES:
    if col not in X_df.columns:
        X_df[col] = 0
X_df = X_df[GLOBAL_FEATURES]
X_df['fraud_bool'] = df['fraud_bool'].values

# Pick diverse cases
fraud = X_df[X_df['fraud_bool']==1].sample(10, random_state=42)
legit = X_df[X_df['fraud_bool']==0].sample(10, random_state=42)
cases_df = pd.concat([fraud, legit]).sample(frac=1, random_state=42).reset_index(drop=True)

cases = []
for _, row in cases_df.iterrows():
    case = {}
    for col in GLOBAL_FEATURES:
        val = row[col]
        case[col] = float(val) if not pd.isna(val) else 0.0
    case['actual_label'] = int(row['fraud_bool'])

    # Reverse one-hot for categorical display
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

    if row.get('source_INTERNET', 0) == 1:
        case['source'] = 'INTERNET'
    elif row.get('source_TELEAPP', 0) == 1:
        case['source'] = 'TELEAPP'
    else:
        case['source'] = 'INTERNET'

    for dos in ['linux','macintosh','other','windows']:
        if row.get(f'device_os_{dos}', 0) == 1:
            case['device_os'] = dos; break
    else:
        case['device_os'] = 'windows'

    cases.append(case)

with open(OUT_PATH, 'w') as f:
    json.dump({"cases": cases}, f, indent=2)

print(f"\n✓ Saved {len(cases)} sample cases to: {OUT_PATH}")
print(f"  Fraud cases  : {sum(c['actual_label']==1 for c in cases)}")
print(f"  Legit cases  : {sum(c['actual_label']==0 for c in cases)}")

# Print summary of fraud cases for quick reference
print("\n── Fraud case highlights ───────────────────────────────")
for i, c in enumerate(cases):
    if c['actual_label'] == 1:
        print(f"  Case {i+1:02d} FRAUD | "
              f"income={c['income']:.2f} | "
              f"credit={c['credit_risk_score']:.0f} | "
              f"vel6h={c['velocity_6h']:.0f} | "
              f"foreign={int(c['foreign_request'])} | "
              f"free_email={int(c['email_is_free'])}")

print("\n── Legit case highlights ───────────────────────────────")
for i, c in enumerate(cases):
    if c['actual_label'] == 0:
        print(f"  Case {i+1:02d} LEGIT | "
              f"income={c['income']:.2f} | "
              f"credit={c['credit_risk_score']:.0f} | "
              f"vel6h={c['velocity_6h']:.0f} | "
              f"foreign={int(c['foreign_request'])} | "
              f"free_email={int(c['email_is_free'])}")
        