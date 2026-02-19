
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import json
import os
import pickle
from pandas.api.types import is_numeric_dtype
import glob


def merge_client_test_sets(clients_dir="../dataset/federated_clients", label_col="fraud_bool"):
    """
    Merge test.csv from all 5 clients into single evaluation set
    """
    print(f"\n{'='*60}")
    print("MERGING CLIENT TEST SETS")
    print(f"{'='*60}")
    
    # You are currently in .../fl_main_project/federated
    # So clients are at ../dataset/federated_clients/Client_k/test.csv
    test_files = sorted(glob.glob(os.path.join(clients_dir, "Client_*/test.csv")))
    
    if not test_files:
        print(f"❌ No test.csv files found in {clients_dir}")
        return None
    
    dfs = []
    for test_file in test_files:
        client_name = os.path.basename(os.path.dirname(test_file))
        df = pd.read_csv(test_file)
        dfs.append(df)
        print(f"✓ {client_name}: {len(df)} samples | Fraud: {df[label_col].mean():.4f}")
    
    merged_df = pd.concat(dfs, ignore_index=True)
    print(f"\n✓ MERGED TEST SET: {len(merged_df)} samples")
    print(f"  Overall Fraud Rate: {merged_df[label_col].mean():.4f}")
    
    return merged_df


def evaluate_best_model_on_merged_test():
   
    model_file = "best_fedavg_model.json"
    
    print(f"\n{'='*60}")
    print("FEDERATED MODEL EVALUATION")
    print(f"{'='*60}")
    
    # Step 1: Merge test sets
    merged_df = merge_client_test_sets()
    if merged_df is None:
        return
    
    label_col = next(col for col in ['fraud_bool', 'fraud'] if col in merged_df.columns)
    
    # Step 2: Preprocess (encode categorical)
    y = merged_df[label_col].values
    X_df = merged_df.drop(columns=[label_col])
    
    for col in X_df.columns:
        if not is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].astype('category').cat.codes
    
    X = X_df.values
    
    print(f"\n✓ Preprocessed: {X.shape[0]} samples × {X.shape[1]} features")
    
    # Step 3: Create scaler and fit on full test set
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Step 4: Load FedAvg model weights
    print(f"\n📂 Loading model: {model_file}")
    if not os.path.exists(model_file):
        print(f"❌ Model file not found: {model_file}")
        return
    
    with open(model_file, 'r') as f:
        weights = json.load(f)
    
    coefs = [np.array(w) for w in weights['coefs']]
    intercepts = [np.array(w) for w in weights['intercepts']]
    
    # Initialize & load model
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1, random_state=42)
    model.fit(X_scaled[:100], y[:100])  # Initialize internal state
    model.coefs_ = coefs
    model.intercepts_ = intercepts
    model.n_layers_ = len(coefs) + 1
    model.n_outputs_ = 1
    model.classes_ = np.array([0, 1])
    
    print("✓ FedAvg model loaded!")
    
    # Step 5: Predict with optimized threshold
    print(f"\n{'='*60}")
    print("PREDICTIONS & METRICS")
    print(f"{'='*60}")
    
    y_proba = model.predict_proba(X_scaled)[:, 1]
    threshold = 0.40
    y_pred = (y_proba >= threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'auc': roc_auc_score(y, y_proba)
    }
    
    true_fraud = np.sum(y == 1)
    caught_fraud = np.sum((y == 1) & (y_pred == 1))
    
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    
    os.makedirs("logs/test", exist_ok=True)
    
    report = {
        "model": "FedAvg (Best Model)",
        "test_set": "Merged from Client_1 to Client_5 test.csv",
        "test_samples": int(len(y)),
        "fraud_rate": float(np.mean(y)),
        "threshold": threshold,
        "metrics": {
            "accuracy": float(metrics["accuracy"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1_score": float(metrics["f1"]),
            "auc_roc": float(metrics["auc"])
        },
        "fraud_detection": {
            "caught": int(caught_fraud),
            "total_fraud": int(true_fraud),
            "catch_rate": float(caught_fraud / true_fraud) if true_fraud > 0 else 0
        },
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
    }
    
    with open("logs/test/fedavg_evaluation_report.json", "w") as f:
        json.dump(report, f, indent=4)
    
    with open("logs/test/fedavg_evaluation_report.txt", "w") as f:
        f.write("FEDERATED MODEL EVALUATION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Test Set: Merged Client_1 to Client_5 test.csv\n")
        f.write(f"Total Samples: {len(y):,}\n")
        f.write(f"Fraud Rate: {np.mean(y):.4f}\n\n")
        f.write("PERFORMANCE METRICS\n")
        f.write("-"*60 + "\n")
        for k, v in report["metrics"].items():
            f.write(f"{k.upper():15}: {v:.4f}\n")
        f.write("\nFRAUD DETECTION\n")
        f.write("-"*60 + "\n")
        f.write(f"Frauds Caught: {caught_fraud}/{true_fraud} ({100*metrics['recall']:.1f}%)\n")
        f.write(f"\nCONFUSION MATRIX\n")
        f.write(f"TN: {tn:,} | FP: {fp:,}\n")
        f.write(f"FN: {fn:,} | TP: {tp:,}\n")
    
    print(f"\nAccuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print(f"ROC-AUC  : {metrics['auc']:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"TN: {tn:,} | FP: {fp:,}")
    print(f"FN: {fn:,} | TP: {tp:,}")
    
    print(f"\n📄 Evaluation report saved in logs/test/")
    print(f"✅ Evaluation completed successfully")
    
    scaler_file = "fedavg_production_scaler.pkl"
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"✓ Production scaler: {scaler_file}")


if __name__ == "__main__":
    evaluate_best_model_on_merged_test()
