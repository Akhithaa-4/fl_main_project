import pandas as pd

for i in range(1, 6):
    train_path = f'dataset/federated_clients/Client_{i}/train.csv'
    df = pd.read_csv(train_path)
    print(f'Client_{i}: {df.shape[1]} features')
    print(f'  Columns: {df.columns.tolist()}')
    print()
