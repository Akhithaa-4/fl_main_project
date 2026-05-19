# ==========================================================
# CHECK NON-IID / HETEROGENEITY ACROSS BAF VARIANTS
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# LOAD ALL VARIANTS
# ----------------------------------------------------------

variant_files = {
    "Bank 1": "dataset/Variant I.csv",
    "Bank 2": "dataset/Variant II.csv",
    "Bank 3": "dataset/Variant III.csv",
    "Bank 4": "dataset/Variant IV.csv",
    "Bank 5": "dataset/Variant V.csv"
}

datasets = {}

for bank, path in variant_files.items():
    print(f"\nLoading {bank}...")
    
    # Load only first 100k rows for faster analysis
    df = pd.read_csv(path, nrows=100000)
    
    datasets[bank] = df
    
    print(f"Shape       : {df.shape}")
    print(f"Fraud Rate  : {df['fraud_bool'].mean():.6f}")

# ==========================================================
# 1. FRAUD RATE COMPARISON
# ==========================================================

print("\n" + "="*60)
print("FRAUD RATE COMPARISON")
print("="*60)

fraud_rates = {}

for bank, df in datasets.items():
    fraud_rates[bank] = df["fraud_bool"].mean()
    print(f"{bank}: {fraud_rates[bank]:.6f}")

# Plot
plt.figure(figsize=(8,5))
plt.bar(fraud_rates.keys(), fraud_rates.values())
plt.title("Fraud Rate Across Banks")
plt.ylabel("Fraud Rate")
plt.grid(axis='y', alpha=0.3)
plt.show()

# ==========================================================
# 2. FEATURE DISTRIBUTION COMPARISON
# ==========================================================

features_to_compare = [
    "income",
    "velocity_24h",
    "credit_risk_score",
    "customer_age"
]

for feature in features_to_compare:

    print("\n" + "="*60)
    print(f"FEATURE DISTRIBUTION: {feature}")
    print("="*60)

    plt.figure(figsize=(10,5))

    for bank, df in datasets.items():

        print(
            f"{bank}: "
            f"mean={df[feature].mean():.4f}, "
            f"std={df[feature].std():.4f}"
        )

        df[feature].plot(
            kind='kde',
            label=bank
        )

    plt.title(f"Distribution Comparison - {feature}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

# ==========================================================
# 3. CATEGORICAL DISTRIBUTION DIFFERENCES
# ==========================================================

categorical_features = [
    "payment_type",
    "employment_status",
    "housing_status"
]

for feature in categorical_features:

    print("\n" + "="*60)
    print(f"CATEGORICAL FEATURE: {feature}")
    print("="*60)

    combined = pd.DataFrame()

    for bank, df in datasets.items():

        counts = (
            df[feature]
            .value_counts(normalize=True)
            .sort_index()
        )

        combined[bank] = counts

    print(combined)

    combined.plot(
        kind='bar',
        figsize=(10,5)
    )

    plt.title(f"{feature} Distribution Across Banks")
    plt.ylabel("Proportion")
    plt.grid(axis='y', alpha=0.3)
    plt.show()

# ==========================================================
# 4. FRAUD BEHAVIOR DIFFERENCE
# ==========================================================

print("\n" + "="*60)
print("FRAUD BEHAVIOR DIFFERENCE")
print("="*60)

for bank, df in datasets.items():

    fraud_df = df[df["fraud_bool"] == 1]

    print(f"\n{bank}")

    print(
        "Fraud avg velocity_24h:",
        fraud_df["velocity_24h"].mean()
    )

    print(
        "Fraud avg income:",
        fraud_df["income"].mean()
    )

    print(
        "Fraud avg credit_risk_score:",
        fraud_df["credit_risk_score"].mean()
    )

# ==========================================================
# FINAL CONCLUSION
# ==========================================================

print("\n" + "="*60)
print("NON-IID CHECK COMPLETE")
print("="*60)

print("""
If:
- fraud rates differ
- feature distributions differ
- categorical proportions differ
- fraud behavior differs

Then the client datasets are heterogeneous and non-IID.
""")
