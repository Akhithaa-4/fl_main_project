import os
import joblib
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
BASE_DIR     = SCRIPT_DIR
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# ----------------------------------------------------------------------------
# KEY CHANGE: Train on the same FL client CSVs (already test-set-held-out
# and rebalanced 1:5 by prepare_fl_data.py).
# This guarantees:
#   - NO leakage with global_test.csv
#   - SAME training data as the FL model collectively sees
#   - Fair head-to-head comparison: centralized vs federated
# ----------------------------------------------------------------------------

CLIENT_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "fl_clients"
)

CLIENT_FILES = [
    "client_1.csv",
    "client_2.csv",
    "client_3.csv",
    "client_4.csv",
    "client_5.csv"
]

MODEL_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR  = os.path.join(BASE_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

MODEL_PATH        = os.path.join(MODEL_DIR, "xgb_fraud_advanced.pkl")
EVALUATION_REPORT = os.path.join(LOGS_DIR, "evaluation_report.txt")

RANDOM_STATE = 42
VAL_SIZE     = 0.20

# Match FL evaluation target
TARGET_RECALL = 0.80

# ============================================================================
# LOAD CLIENT DATASETS (same data FL trains on)
# ============================================================================

print("\n" + "=" * 80)
print("LOADING FL CLIENT DATASETS FOR CENTRALIZED TRAINING")
print("=" * 80)

dfs = []

for client_file in CLIENT_FILES:

    file_path = os.path.join(CLIENT_DIR, client_file)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"{file_path} not found. "
            f"Run prepare_fl_data.py first."
        )

    df_client = pd.read_csv(file_path)

    print(
        f"Loaded {client_file}: "
        f"{df_client.shape[0]} rows, "
        f"fraud rate {df_client['fraud_bool'].mean():.6f}"
    )

    dfs.append(df_client)

df = pd.concat(dfs, ignore_index=True)

# Shuffle so banks don't cluster
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

print(f"\nCombined dataset shape: {df.shape}")
print(f"Total fraud cases     : {int(df['fraud_bool'].sum())}")
print(f"Fraud rate            : {df['fraud_bool'].mean():.6f}")

# ============================================================================
# FEATURES / TARGET
# ============================================================================

y = df["fraud_bool"]

X = pd.get_dummies(
    df.drop(columns=["fraud_bool"]),
    drop_first=True
)

feature_names = list(X.columns)

print(f"Features              : {len(feature_names)}")

# ============================================================================
# TRAIN / VALIDATION SPLIT
# ============================================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=VAL_SIZE,
    stratify=y,
    random_state=RANDOM_STATE
)

print(f"\nTrain samples     : {len(X_train)}")
print(f"Validation samples: {len(X_val)}")

X_train_np = X_train.values
X_val_np   = X_val.values

# ============================================================================
# CLASS IMBALANCE HANDLING
# ============================================================================

n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()

scale_pos_weight = n_neg / n_pos

print(f"\nNegative samples : {n_neg}")
print(f"Positive samples : {n_pos}")
print(f"scale_pos_weight : {scale_pos_weight:.2f}")

# ============================================================================
# XGBOOST PARAMETERS
# ============================================================================

params = {
    "objective":        "binary:logistic",
    "eval_metric":      "aucpr",

    "max_depth":        5,
    "min_child_weight": 15,

    "gamma":            1.5,

    "subsample":        0.8,
    "colsample_bytree": 0.8,

    "eta":              0.015,

    "lambda":           8.0,
    "alpha":            4.0,

    "scale_pos_weight": scale_pos_weight,

    "tree_method":      "hist",
    "seed":             RANDOM_STATE
}

# ============================================================================
# CREATE DMATRIX
# ============================================================================

print("\n" + "=" * 80)
print("CREATING DMATRIX")
print("=" * 80)

dtrain = xgb.DMatrix(
    X_train_np,
    label=y_train,
    feature_names=feature_names
)

dval = xgb.DMatrix(
    X_val_np,
    label=y_val,
    feature_names=feature_names
)

# ============================================================================
# TRAIN MODEL
# ============================================================================

evals        = [(dtrain, "train"), (dval, "validation")]
evals_result = {}

print("\n" + "=" * 80)
print("TRAINING MODEL")
print("=" * 80)

model = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=1500,
    evals=evals,
    evals_result=evals_result,
    early_stopping_rounds=100,
    verbose_eval=100,
    maximize=True
)

best_iteration = model.best_iteration
best_score     = model.best_score

print(f"\nBest iteration         : {best_iteration}")
print(f"Best validation PR-AUC : {best_score:.6f}")

# ============================================================================
# PREDICTIONS
# ============================================================================

y_train_proba = model.predict(dtrain)
y_val_proba   = model.predict(dval)

# ============================================================================
# THRESHOLD TUNING (match FL: recall >= 0.80, max precision)
# ============================================================================

precision_curve, recall_curve, thresholds = precision_recall_curve(
    y_val,
    y_val_proba
)

precision_curve = precision_curve[:-1]
recall_curve    = recall_curve[:-1]

valid_idxs = np.where(recall_curve >= TARGET_RECALL)[0]

if len(valid_idxs) == 0:
    print(f"\nCould not achieve {TARGET_RECALL:.0%} recall.")
    optimal_threshold = 0.5
else:
    best_idx           = valid_idxs[np.argmax(precision_curve[valid_idxs])]
    optimal_threshold  = thresholds[best_idx]
    selected_precision = precision_curve[best_idx]
    selected_recall    = recall_curve[best_idx]

    print(
        f"\nThreshold selected for "
        f"{TARGET_RECALL:.0%} recall: "
        f"{optimal_threshold:.6f}"
    )
    print(f"Precision at threshold: {selected_precision:.6f}")
    print(f"Recall at threshold   : {selected_recall:.6f}")

# ============================================================================
# FINAL PREDICTIONS
# ============================================================================

y_train_pred = (y_train_proba >= optimal_threshold).astype(int)
y_val_pred   = (y_val_proba   >= optimal_threshold).astype(int)

# ============================================================================
# EVALUATION FUNCTION
# ============================================================================

def evaluate(y_true, y_pred, y_proba):

    pc, rc, _ = precision_recall_curve(y_true, y_proba)

    return {
        "accuracy":  (y_pred == y_true).mean(),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_proba),
        "pr_auc":    auc(rc, pc)
    }

# ============================================================================
# METRICS
# ============================================================================

train_metrics = evaluate(y_train, y_train_pred, y_train_proba)
val_metrics   = evaluate(y_val,   y_val_pred,   y_val_proba)

print("\n" + "=" * 80)
print("TRAIN METRICS")
print("=" * 80)
for k, v in train_metrics.items():
    print(f"{k:12}: {v:.6f}")

print("\n" + "=" * 80)
print("VALIDATION METRICS")
print("=" * 80)
for k, v in val_metrics.items():
    print(f"{k:12}: {v:.6f}")

# ============================================================================
# CONFUSION MATRIX
# ============================================================================

cm = confusion_matrix(y_val, y_val_pred)
print("\nValidation Confusion Matrix:")
print(cm)

# ============================================================================
# CROSS VALIDATION
# ============================================================================

print("\n" + "=" * 80)
print("CROSS VALIDATION")
print("=" * 80)

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_scores = []

for fold, (tr, va) in enumerate(skf.split(X_train_np, y_train), 1):

    print(f"Fold {fold}")

    dtr = xgb.DMatrix(X_train_np[tr], label=y_train.iloc[tr])
    dva = xgb.DMatrix(X_train_np[va], label=y_train.iloc[va])

    fold_model = xgb.train(
        params,
        dtr,
        num_boost_round=best_iteration,
        verbose_eval=False
    )

    preds = fold_model.predict(dva)
    score = roc_auc_score(y_train.iloc[va], preds)
    cv_scores.append(score)

print(f"\nCV ROC-AUC Mean: {np.mean(cv_scores):.6f}")
print(f"CV ROC-AUC Std : {np.std(cv_scores):.6f}")

# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

print("\n" + "=" * 80)
print("TOP 20 FEATURE IMPORTANCE")
print("=" * 80)

importance = model.get_score(importance_type="gain")

importance_df = pd.DataFrame({
    "feature":    importance.keys(),
    "importance": importance.values()
}).sort_values(by="importance", ascending=False)

print(importance_df.head(20))

plt.figure(figsize=(10, 8))
xgb.plot_importance(
    model,
    importance_type="gain",
    max_num_features=20
)
plt.tight_layout()
plt.savefig(
    os.path.join(LOGS_DIR, "feature_importance.png"),
    dpi=200
)
plt.close()

# ============================================================================
# SAVE MODEL
# ============================================================================

joblib.dump(model, MODEL_PATH)

# ============================================================================
# SAVE REPORT
# ============================================================================

with open(EVALUATION_REPORT, "w") as f:

    f.write("XGBoost Fraud Detection Report (Centralized Baseline)\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Training data       : 5 FL client CSVs (no test leakage)\n")
    f.write(f"Total training rows : {len(df)}\n")
    f.write(f"Best Iteration      : {best_iteration}\n")
    f.write(f"Best PR-AUC (val)   : {best_score:.6f}\n")
    f.write(f"Target Recall       : {TARGET_RECALL}\n")
    f.write(f"Optimal Threshold   : {optimal_threshold:.6f}\n\n")

    f.write("Validation Metrics\n")
    f.write("-" * 30 + "\n")
    for k, v in val_metrics.items():
        f.write(f"{k:12}: {v:.6f}\n")

    f.write(f"\nCV ROC-AUC Mean: {np.mean(cv_scores):.6f}\n")
    f.write(f"CV ROC-AUC Std : {np.std(cv_scores):.6f}\n")

print("\n✅ TRAINING COMPLETED SUCCESSFULLY")
print("✅ MODEL SAVED")
print("✅ REPORT SAVED")
print(
    "\nNext: run centralized_evaluate.py to test on global_test.csv "
    "(unseen data)"
)
