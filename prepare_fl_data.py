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

# SAMPLE ONLY 20% OF EACH HUGE VARIANT
SAMPLE_FRAC = 0.20

# SPLIT INSIDE SAMPLED DATA
TEST_SIZE = 0.20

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
    # STRATIFIED SAMPLING
    # ------------------------------------------------------

    sampled_df = df.groupby(
        "fraud_bool",
        group_keys=False
    ).apply(
        lambda x: x.sample(
            frac=SAMPLE_FRAC,
            random_state=RANDOM_STATE
        )
    )

    sampled_df = sampled_df.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    print("\n[2] SAMPLED DATASET")

    print(
        f"Shape       : {sampled_df.shape}"
    )

    print(
        f"Fraud Rate  : "
        f"{sampled_df['fraud_bool'].mean():.6f}"
    )

    # ------------------------------------------------------
    # TRAIN / TEST SPLIT
    # ------------------------------------------------------

    train_df, test_df = train_test_split(

        sampled_df,

        test_size=TEST_SIZE,

        stratify=sampled_df["fraud_bool"],

        random_state=RANDOM_STATE
    )

    print("\n[3] CLIENT TRAIN SPLIT")

    print(
        f"Shape       : {train_df.shape}"
    )

    print(
        f"Fraud Rate  : "
        f"{train_df['fraud_bool'].mean():.6f}"
    )

    print("\n[4] GLOBAL TEST CONTRIBUTION")

    print(
        f"Shape       : {test_df.shape}"
    )

    print(
        f"Fraud Rate  : "
        f"{test_df['fraud_bool'].mean():.6f}"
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
)

print("\n[FINAL GLOBAL TEST SET]")

print(
    f"Shape       : {global_test_df.shape}"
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
        f" - fl_clients/client_{i+1}.csv"
    )

print(" - global_test.csv")

print("\nNo train/test leakage.")
print("Client heterogeneity preserved.")
print("Fraud ratios preserved using stratified sampling.")
