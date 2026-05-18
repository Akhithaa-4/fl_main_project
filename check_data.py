import os
import pandas as pd

DATASET_DIR = "dataset"

VARIANT_FILES = [
    "Variant I.csv",
    "Variant II.csv",
    "Variant III.csv",
    "Variant IV.csv",
    "Variant V.csv"
]

print("\n" + "=" * 60)
print("VARIANT FILES — FULL SIZE")
print("=" * 60)

total_fraud = 0
total_rows  = 0

for file in VARIANT_FILES:
    path = os.path.join(DATASET_DIR, file)
    df   = pd.read_csv(path)
    n_fraud = int(df['fraud_bool'].sum())
    n_total = len(df)
    total_fraud += n_fraud
    total_rows  += n_total
    print(f"\n{file}:")
    print(f"  Total rows : {n_total:,}")
    print(f"  Fraud cases: {n_fraud:,}")
    print(f"  Fraud rate : {df['fraud_bool'].mean():.4f}")

print("\n" + "=" * 60)
print(f"TOTAL across 5 variants:")
print(f"  Total rows : {total_rows:,}")
print(f"  Fraud cases: {total_fraud:,}")
print("=" * 60)

print("\n" + "=" * 60)
print("CLIENT FILES — CURRENT SIZE")
print("=" * 60)

CLIENT_DIR = "dataset/fl_clients"

for i in range(1, 6):
    path = os.path.join(CLIENT_DIR, f"client_{i}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        n_fraud = int(df['fraud_bool'].sum())
        print(f"\nclient_{i}.csv:")
        print(f"  Total rows : {len(df):,}")
        print(f"  Fraud cases: {n_fraud:,}")
        print(f"  Fraud rate : {df['fraud_bool'].mean():.4f}")
    else:
        print(f"\nclient_{i}.csv: NOT FOUND")

print("\n" + "=" * 60)
print("GLOBAL TEST SET")
print("=" * 60)

test_path = os.path.join(DATASET_DIR, "global_test.csv")
if os.path.exists(test_path):
    df = pd.read_csv(test_path)
    print(f"  Total rows : {len(df):,}")
    print(f"  Fraud cases: {int(df['fraud_bool'].sum()):,}")
    print(f"  Fraud rate : {df['fraud_bool'].mean():.4f}")
else:
    print("  NOT FOUND")

print("\n" + "=" * 60)
print("UNUSED DATA CALCULATION")
print("=" * 60)

for i, file in enumerate(VARIANT_FILES):
    path        = os.path.join(DATASET_DIR, file)
    df_full     = pd.read_csv(path)
    client_path = os.path.join(CLIENT_DIR, f"client_{i+1}.csv")
    if os.path.exists(client_path):
        df_client = pd.read_csv(client_path)
        unused_rows  = len(df_full) - len(df_client)
        unused_fraud = int(df_full['fraud_bool'].sum()) - \
                       int(df_client['fraud_bool'].sum())
        print(f"\nVariant {i+1} vs client_{i+1}:")
        print(f"  Unused rows  : {unused_rows:,}")
        print(f"  Unused fraud : {unused_fraud:,}")
        