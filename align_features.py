"""
ALIGN FEATURES ACROSS ALL 5 CLIENTS
Removes extra columns (x1, x2) from Client_3 and Client_5
Ensures all clients have identical 32 features for FedAvg
"""

import pandas as pd
import os

# Standard columns (32 features from Client_1, Client_2, Client_4)
STANDARD_COLS = [
    'fraud_bool', 'income', 'name_email_similarity', 'prev_address_months_count',
    'current_address_months_count', 'customer_age', 'days_since_request',
    'intended_balcon_amount', 'payment_type', 'zip_count_4w', 'velocity_6h',
    'velocity_24h', 'velocity_4w', 'bank_branch_count_8w',
    'date_of_birth_distinct_emails_4w', 'employment_status', 'credit_risk_score',
    'email_is_free', 'housing_status', 'phone_home_valid', 'phone_mobile_valid',
    'bank_months_count', 'has_other_cards', 'proposed_credit_limit',
    'foreign_request', 'source', 'session_length_in_minutes', 'device_os',
    'keep_alive_session', 'device_distinct_emails_8w', 'device_fraud_count', 'month'
]

print("\n" + "="*60)
print("ALIGNING FEATURES ACROSS ALL 5 CLIENTS")
print("="*60)

for client_id in range(1, 6):
    train_path = f'dataset/federated_clients/Client_{client_id}/train.csv'
    test_path = f'dataset/federated_clients/Client_{client_id}/test.csv'
    
    # Read files
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    before_cols = train_df.shape[1]
    
    # Keep only standard columns
    train_df = train_df[STANDARD_COLS]
    test_df = test_df[STANDARD_COLS]
    
    after_cols = train_df.shape[1]
    
    # Save aligned files (overwrite)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    status = "✓" if before_cols == after_cols else "✓ FIXED"
    print(f"{status} Client_{client_id}: {before_cols} → {after_cols} features")
    
    if before_cols != after_cols:
        removed = before_cols - after_cols
        print(f"    Removed {removed} extra columns (x1, x2, etc.)")

print("\n✅ ALL CLIENTS ALIGNED TO 32 FEATURES")
print("Ready for FedAvg training!\n")