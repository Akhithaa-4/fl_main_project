import joblib
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

scalers_to_check = {
    "fedavg":    os.path.join(SCRIPT_DIR, "fedavg_production_scaler.pkl"),
    "secureagg": os.path.join(SCRIPT_DIR, "secure_scaler.pkl"),
    "isolated":  os.path.join(SCRIPT_DIR, "models", "isolated_scaler.pkl"),
}

for name, path in scalers_to_check.items():
    print(f"\n{'='*50}")
    print(f"Scaler: {name}")
    if not os.path.exists(path):
        print(f"  ✗ NOT FOUND: {path}")
        continue
    s = joblib.load(path)
    print(f"  ✓ Loaded from: {path}")
    print(f"  n_features : {s.n_features_in_}")
    print(f"  mean[:5]   : {s.mean_[:5].round(4)}")
    print(f"  scale[:5]  : {s.scale_[:5].round(4)}")
    print(f"  mean range : {s.mean_.min():.4f} to {s.mean_.max():.4f}")
    print(f"  scale range: {s.scale_.min():.4f} to {s.scale_.max():.4f}")
    