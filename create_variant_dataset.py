import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

OUTPUT_DIR = "dataset/federated_clients"
TARGET_COL = "fraud_bool"
RANDOM_SEED = 42
TEST_SIZE = 0.2

CLIENT_CONFIG = {
    "Client_1": {"dataset": "dataset/Variant I.csv", "size": 300_000, "fraud_ratio": 0.020},
    "Client_2": {"dataset": "dataset/Variant II.csv", "size": 250_000, "fraud_ratio": 0.015},
    "Client_3": {"dataset": "dataset/Variant III.csv", "size": 200_000, "fraud_ratio": 0.010},
    "Client_4": {"dataset": "dataset/Variant IV.csv", "size": 150_000, "fraud_ratio": 0.006},
    "Client_5": {"dataset": "dataset/Variant V.csv", "size": 100_000, "fraud_ratio": 0.003},
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)

for client, cfg in CLIENT_CONFIG.items():
    # Load variant
    df = pd.read_csv(cfg["dataset"])

    fraud_df = df[df[TARGET_COL] == 1]
    legit_df = df[df[TARGET_COL] == 0]

    fraud_count = int(cfg["size"] * cfg["fraud_ratio"])
    legit_count = cfg["size"] - fraud_count

    if fraud_count > len(fraud_df):
        raise ValueError(f"Not enough fraud samples in {cfg['dataset']}")

    fraud_sample = fraud_df.sample(
        n=fraud_count,
        random_state=RANDOM_SEED,
        replace=False
    )
    legit_sample = legit_df.sample(
        n=legit_count,
        random_state=RANDOM_SEED,
        replace=False
    )

    client_df = pd.concat([fraud_sample, legit_sample])
    client_df = client_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # ✅ Train–test split (STRATIFIED)
    train_df, test_df = train_test_split(
        client_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=client_df[TARGET_COL]
    )

    # Create client folder
    client_dir = os.path.join(OUTPUT_DIR, client)
    os.makedirs(client_dir, exist_ok=True)

    # Save splits
    train_df.to_csv(os.path.join(client_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(client_dir, "test.csv"), index=False)

    print(
        f"{client} | "
        f"train={len(train_df)}, test={len(test_df)}, "
        f"fraud_rate={client_df[TARGET_COL].mean():.4f}"
    )
