"""
Isolated Learning Baseline — Bank 1 Only
Trains a single MLP on client_1.csv with no communication,
no aggregation, no knowledge of other banks.

Evaluation is handled separately by isolated_evaluate.py
"""

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, f1_score

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CLIENT_PATH  = os.path.join(PROJECT_ROOT, "dataset", "fl_clients", "client_1.csv")
MODEL_DIR    = os.path.join(SCRIPT_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# GLOBAL FEATURE LIST
# ============================================================

GLOBAL_FEATURES = [
    'income', 'name_email_similarity', 'prev_address_months_count',
    'current_address_months_count', 'customer_age', 'days_since_request',
    'intended_balcon_amount', 'zip_count_4w', 'velocity_6h', 'velocity_24h',
    'velocity_4w', 'bank_branch_count_8w', 'date_of_birth_distinct_emails_4w',
    'credit_risk_score', 'email_is_free', 'phone_home_valid',
    'phone_mobile_valid', 'bank_months_count', 'has_other_cards',
    'proposed_credit_limit', 'foreign_request', 'session_length_in_minutes',
    'keep_alive_session', 'device_distinct_emails_8w',
    'payment_type_AA', 'payment_type_AB', 'payment_type_AC',
    'payment_type_AD', 'payment_type_AE',
    'employment_status_CA', 'employment_status_CB', 'employment_status_CC',
    'employment_status_CD', 'employment_status_CE', 'employment_status_CF',
    'housing_status_BA', 'housing_status_BB', 'housing_status_BC',
    'housing_status_BD', 'housing_status_BE', 'housing_status_BF',
    'housing_status_BG',
    'source_INTERNET', 'source_TELEAPP',
    'device_os_linux', 'device_os_macintosh', 'device_os_other',
    'device_os_windows'
]

# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(path, label_col='fraud_bool'):
    df = pd.read_csv(path)
    y  = df[label_col].astype(int).values
    X  = pd.get_dummies(df.drop(columns=[label_col]), drop_first=True)
    for col in GLOBAL_FEATURES:
        if col not in X.columns:
            X[col] = 0
    X = X[GLOBAL_FEATURES]
    return X.astype(np.float64).values, y

# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("ISOLATED LEARNING BASELINE — BANK 1 ONLY")
print("=" * 70)

print("\nLoading Bank 1 training data...")
X_all, y_all = preprocess(CLIENT_PATH)
print(f"Total samples : {X_all.shape[0]}")
print(f"Fraud cases   : {int(y_all.sum())}")
print(f"Fraud rate    : {y_all.mean():.4f}")

# ── Train / Validation split (80:20 stratified) ──────────────
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all,
    test_size=0.20,
    stratify=y_all,
    random_state=42
)
print(f"\nTrain split   : {X_train.shape[0]} samples")
print(f"Val split     : {X_val.shape[0]} samples")

# ============================================================
# SCALE
# ============================================================

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)

joblib.dump(scaler, os.path.join(MODEL_DIR, "isolated_scaler.pkl"))
print("✓ Scaler fitted and saved")

# ============================================================
# MODEL
# ============================================================

model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    alpha=0.0003,
    batch_size=256,
    learning_rate='adaptive',
    learning_rate_init=0.001,
    max_iter=1,
    random_state=42,
    warm_start=True,
    verbose=False
)

sample_weights = compute_sample_weight(
    class_weight='balanced',
    y=y_train
)

# ============================================================
# TRAINING LOOP WITH PER-EPOCH ACCURACY TRACKING
# ============================================================

N_EPOCHS   = 30
n_samples  = len(y_train)
batch_size = 256
classes    = np.array([0, 1])
rng        = np.random.RandomState(42)

history = {
    "epoch":       [],
    "train_acc":   [],
    "val_acc":     [],
    "val_roc_auc": [],
    "val_f1":      []
}

print(f"\nTraining isolated MLP ({N_EPOCHS} epochs)...")
print("No server. No aggregation. Bank 1 data only.")
print(f"\n{'Epoch':>6} {'Train Acc':>10} {'Val Acc':>10} "
      f"{'Val ROC-AUC':>12} {'Val F1':>8}")
print("-" * 52)

for epoch in range(N_EPOCHS):

    # ── shuffle and train one epoch ──────────────────────────
    idx    = rng.permutation(n_samples)
    X_shuf = X_train_sc[idx]
    y_shuf = y_train[idx]
    w_shuf = sample_weights[idx]

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        model.partial_fit(
            X_shuf[start:end],
            y_shuf[start:end],
            classes=classes,
            sample_weight=w_shuf[start:end]
        )

    # ── compute metrics after each epoch ────────────────────
    train_acc = model.score(X_train_sc, y_train)
    val_acc   = model.score(X_val_sc,   y_val)

    val_proba = model.predict_proba(X_val_sc)[:, 1]
    val_pred  = (val_proba >= 0.5).astype(int)
    val_roc   = roc_auc_score(y_val, val_proba)
    val_f1    = f1_score(y_val, val_pred, zero_division=0)

    history["epoch"].append(epoch + 1)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)
    history["val_roc_auc"].append(val_roc)
    history["val_f1"].append(val_f1)

    print(f"{epoch+1:>6} {train_acc:>10.4f} {val_acc:>10.4f} "
          f"{val_roc:>12.4f} {val_f1:>8.4f}")

print("\n✓ Training complete")

# ============================================================
# SAVE MODEL
# ============================================================

weights = {
    "coefs":      [c.tolist() for c in model.coefs_],
    "intercepts": [b.tolist() for b in model.intercepts_]
}
model_path = os.path.join(MODEL_DIR, "isolated_bank1_model.json")
with open(model_path, "w") as f:
    json.dump(weights, f)
print(f"✓ Model saved : {model_path}")

# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = os.path.join(MODEL_DIR, "isolated_training_history.json")
with open(history_path, "w") as f:
    json.dump(history, f, indent=2)
print(f"✓ History saved: {history_path}")

# ============================================================
# TRAINING CURVES PLOT
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history["epoch"], history["train_acc"],
             label="Train Accuracy", color="steelblue", lw=2)
axes[0].plot(history["epoch"], history["val_acc"],
             label="Val Accuracy", color="darkorange",
             lw=2, linestyle="--")
axes[0].set_title("Training vs Validation Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(history["epoch"], history["val_roc_auc"],
             label="Val ROC-AUC", color="green", lw=2)
axes[1].plot(history["epoch"], history["val_f1"],
             label="Val F1", color="purple",
             lw=2, linestyle="--")
axes[1].set_title("Validation ROC-AUC and F1 over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle("Isolated MLP (Bank 1 Only) — Training Curves",
             fontsize=13, fontweight='bold')
plt.tight_layout()

curves_path = os.path.join(MODEL_DIR, "isolated_training_curves.png")
plt.savefig(curves_path, dpi=300)
plt.close()
print(f"✓ Training curves saved: {curves_path}")

# ============================================================
# FINAL SUMMARY
# ============================================================

best_roc_epoch = history["val_roc_auc"].index(
    max(history["val_roc_auc"])) + 1
best_f1_epoch  = history["val_f1"].index(
    max(history["val_f1"])) + 1

print("\n" + "=" * 70)
print("TRAINING SUMMARY")
print("=" * 70)
print(f"Final Train Accuracy : {history['train_acc'][-1]:.4f}")
print(f"Final Val Accuracy   : {history['val_acc'][-1]:.4f}")
print(f"Best Val ROC-AUC     : {max(history['val_roc_auc']):.4f} "
      f"(epoch {best_roc_epoch})")
print(f"Best Val F1          : {max(history['val_f1']):.4f} "
      f"(epoch {best_f1_epoch})")
print("\nNext step: run isolated_evaluate.py for full test set evaluation.")
print("=" * 70)
