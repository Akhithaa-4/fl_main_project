import os
import pandas as pd

from sklearn.model_selection import train_test_split

# ==========================================================
# CONFIG
# ==========================================================

DATASET_DIR = "dataset"

VARIANT_FILES = [

    "Variant I.csv",
    "Variant II.csv",
    "Variant III.csv",
    "Variant IV.csv",
    "Variant V.csv"
]

CLIENT_OUTPUT_DIR = "dataset/fl_clients"

GLOBAL_TEST_PATH = "dataset/global_test.csv"

RANDOM_STATE = 42

# ----------------------------------------------------------
# HOW MUCH OF EACH VARIANT GOES TO THE GLOBAL TEST SET
# (kept at original ~1.1% fraud rate — realistic distribution)
# ----------------------------------------------------------

TEST_HOLDOUT_FRAC = 0.05   # 5% of each variant → ~50,000 rows per variant for test

# ----------------------------------------------------------
# TRAINING DATA REBALANCING
# Keep ALL fraud cases, downsample legitimate to NEG_POS_RATIO : 1
# ----------------------------------------------------------

NEG_POS_RATIO = 10   # 10 legitimate : 1 fraud → ~9% fraud rate in training

# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================

os.makedirs(
    CLIENT_OUTPUT_DIR,
    exist_ok=True
)

global_test_parts = []

# ==========================================================
# PROCESS EACH VARIANT
# ==========================================================

for i, file in enumerate(VARIANT_FILES):

    print("\n" + "=" * 70)
    print(f"PROCESSING {file}")
    print("=" * 70)

    path = os.path.join(
        DATASET_DIR,
        file
    )

    # ------------------------------------------------------
    # LOAD ORIGINAL VARIANT
    # ------------------------------------------------------

    df = pd.read_csv(path)

    print("\n[1] ORIGINAL DATASET")

    print(
        f"Shape       : {df.shape}"
    )

    print(
        f"Fraud Rate  : "
        f"{df['fraud_bool'].mean():.6f}"
    )

    # ------------------------------------------------------
    # STEP 1: HOLD OUT A REALISTIC TEST SET FIRST
    # This keeps the natural 1.1% fraud rate for honest evaluation
    # ------------------------------------------------------

    pool_df, test_df = train_test_split(
        df,
        test_size=TEST_HOLDOUT_FRAC,
        stratify=df["fraud_bool"],
        random_state=RANDOM_STATE
    )

    print("\n[2] GLOBAL TEST CONTRIBUTION (REALISTIC FRAUD RATE)")

    print(
        f"Shape       : {test_df.shape}"
    )

    print(
        f"Fraud Rate  : "
        f"{test_df['fraud_bool'].mean():.6f}"
    )

    # ------------------------------------------------------
    # STEP 2: BUILD REBALANCED TRAINING SET FOR THIS CLIENT
    # Keep ALL fraud cases, downsample legitimate to 10:1
    # ------------------------------------------------------

    fraud_df = pool_df[pool_df["fraud_bool"] == 1]
    legit_df = pool_df[pool_df["fraud_bool"] == 0]

    n_fraud = len(fraud_df)
    n_legit_target = n_fraud * NEG_POS_RATIO

    # Safety check (legitimate is always far larger than fraud here)
    n_legit_target = min(n_legit_target, len(legit_df))

    legit_sampled = legit_df.sample(
        n=n_legit_target,
        random_state=RANDOM_STATE
    )

    train_df = pd.concat(
        [fraud_df, legit_sampled],
        ignore_index=True
    ).sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("\n[3] CLIENT TRAIN SPLIT (REBALANCED 10:1)")

    print(
        f"Shape       : {train_df.shape}"
    )

    print(
        f"Fraud Cases : {train_df['fraud_bool'].sum()}"
    )

    print(
        f"Legit Cases : {(train_df['fraud_bool'] == 0).sum()}"
    )

    print(
        f"Fraud Rate  : "
        f"{train_df['fraud_bool'].mean():.6f}"
    )

    # ------------------------------------------------------
    # SAVE CLIENT DATA
    # ------------------------------------------------------

    client_path = os.path.join(

        CLIENT_OUTPUT_DIR,

        f"client_{i+1}.csv"
    )

    train_df.to_csv(
        client_path,
        index=False
    )

    print(
        f"\n✓ Saved client dataset:"
    )

    print(client_path)

    # ------------------------------------------------------
    # STORE TEST PART
    # ------------------------------------------------------

    global_test_parts.append(test_df)

# ==========================================================
# CREATE GLOBAL TEST SET
# ==========================================================

print("\n" + "=" * 70)
print("CREATING GLOBAL TEST SET")
print("=" * 70)

global_test_df = pd.concat(

    global_test_parts,

    ignore_index=True
).sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("\n[FINAL GLOBAL TEST SET]")

print(
    f"Shape       : {global_test_df.shape}"
)

print(
    f"Fraud Cases : {global_test_df['fraud_bool'].sum()}"
)

print(
    f"Fraud Rate  : "
    f"{global_test_df['fraud_bool'].mean():.6f}"
)

# ==========================================================
# SAVE GLOBAL TEST
# ==========================================================

global_test_df.to_csv(
    GLOBAL_TEST_PATH,
    index=False
)

print("\n✓ Saved global test set:")

print(GLOBAL_TEST_PATH)

# ==========================================================
# FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FEDERATED DATA PREPARATION COMPLETED")
print("=" * 70)

print("\nCreated datasets:")

for i in range(len(VARIANT_FILES)):

    print(
        f" - fl_clients/client_{i+1}.csv  (rebalanced 10:1 for training)"
    )

print(" - global_test.csv  (realistic ~1.1% fraud rate for evaluation)")

print("\nNo train/test leakage (held out BEFORE rebalancing).")
print("All fraud cases preserved in training.")
print("Test set reflects real-world fraud distribution.")
