import os
import glob
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    auc, roc_curve, precision_recall_curve, f1_score,
    precision_score, recall_score, ConfusionMatrixDisplay
)
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = SCRIPT_DIR
PROJECT_ROOT = os.path.dirname(BASE_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "federated_clients")

MODEL_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "xgb_fraud_advanced.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
EVALUATION_REPORT = os.path.join(LOGS_DIR, "evaluation_report.txt")

RANDOM_STATE = 42
VAL_SIZE = 0.25


print("\n" + "=" * 80)
print("LOADING CENTRALIZED CLIENT TRAIN DATA")
print("=" * 80)

client_train_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "Client_*", "train.csv"))
)

if not client_train_files:
    raise FileNotFoundError(f"No train.csv files found in {DATA_DIR}")

dfs = []
for file in client_train_files:
    client_name = os.path.basename(os.path.dirname(file))
    df_client = pd.read_csv(file)
    print(f"Loaded {client_name}: {df_client.shape[0]} rows")
    dfs.append(df_client)

df = pd.concat(dfs, ignore_index=True)

print(f"\nCombined dataset shape: {df.shape}")
print(f"Fraud rate: {df['fraud_bool'].mean():.4f}")

y = df["fraud_bool"]
X = pd.get_dummies(df.drop(columns=["fraud_bool"]), drop_first=True)


X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=VAL_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

print(f"Train samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")



X_test = X_val.copy()
y_test = y_val.copy()

print("⚠️  INTERNAL TEST SET = VALIDATION SET (TRAINING SCRIPT ONLY)")


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = 200

params = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "max_depth": 5,
    "min_child_weight": 15,
    "gamma": 1.0,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "colsample_bylevel": 0.85,
    "lambda": 3.0,
    "alpha": 1.5,
    "eta": 0.04,
    "scale_pos_weight": scale_pos_weight,
    "seed": RANDOM_STATE,
    "tree_method": "hist",
    "device": "cpu"
}


dtrain = xgb.DMatrix(X_train_scaled, label=y_train, feature_names=list(X.columns))
dval = xgb.DMatrix(X_val_scaled, label=y_val, feature_names=list(X.columns))
dtest = xgb.DMatrix(X_test_scaled, label=y_test, feature_names=list(X.columns))


print("\n" + "=" * 80)
print("CREATING XGBOOST DMATRIX")
print("=" * 80)

feature_names = list(X.columns)

dtrain = xgb.DMatrix(
    X_train_scaled,
    label=y_train,
    feature_names=feature_names
)

dval = xgb.DMatrix(
    X_val_scaled,
    label=y_val,
    feature_names=feature_names
)

dtest = xgb.DMatrix(
    X_test_scaled,
    label=y_test,
    feature_names=feature_names
)

print("DMatrix created for train, validation, and internal test sets")

evals = [(dtrain, "train"), (dval, "validation")]
evals_result = {}

model = xgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    evals=evals,
    evals_result=evals_result,
    early_stopping_rounds=50,
    verbose_eval=100,
    maximize=True
)

best_iteration = model.best_iteration
best_auc_pr = model.best_score


y_train_pred_proba = model.predict(dtrain)
y_val_pred_proba = model.predict(dval)
y_test_pred_proba = model.predict(dtest)


precision, recall, thresholds = precision_recall_curve(y_val, y_val_pred_proba)
idx_75 = np.argmin(np.abs(recall - 0.75))
optimal_threshold = thresholds[idx_75]

y_test_pred_optimal = (y_test_pred_proba >= optimal_threshold).astype(int)


def evaluate(y_true, y_pred, y_proba):
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    return {
        "accuracy": (y_pred == y_true).mean(),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": auc(recall_curve, precision_curve)
    }

train_metrics = evaluate(y_train, (y_train_pred_proba >= 0.5).astype(int), y_train_pred_proba)
val_metrics = evaluate(y_val, (y_val_pred_proba >= 0.5).astype(int), y_val_pred_proba)
test_metrics = evaluate(y_test, y_test_pred_optimal, y_test_pred_proba)


cm = confusion_matrix(y_test, y_test_pred_optimal)


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = []

for fold, (tr, va) in enumerate(skf.split(X_train_scaled, y_train), 1):
    dtr = xgb.DMatrix(X_train_scaled[tr], label=y_train.iloc[tr])
    dva = xgb.DMatrix(X_train_scaled[va], label=y_train.iloc[va])
    m = xgb.train(params, dtr, num_boost_round=best_iteration, verbose_eval=False)
    cv_scores.append(roc_auc_score(y_train.iloc[va], m.predict(dva)))


joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)


with open(EVALUATION_REPORT, "w") as f:
    f.write(f"""
NOTE:
-----
This training script uses centralized per-client TRAIN splits.
The internal "test" results shown here are derived from the VALIDATION set
and are intended only for diagnostics and threshold tuning.
Final unbiased evaluation is performed separately using unseen test data.
""")

print("\n✅ TRAINING SCRIPT COMPLETED CORRECTLY")
print("👉 REAL TESTING MUST BE DONE VIA centralized_evaluate.py")
