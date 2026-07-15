import socket
import json
import numpy as np
import pandas as pd
import sys
import time
import warnings
import joblib
import hashlib

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

DH_P = 2147483647
DH_G = 5


class BankClient:
    def __init__(
        self,
        bank_id,
        dataset_path,
        label_column='fraud_bool',
        server_host='localhost',
        server_port=5000
    ):
        self.bank_id = bank_id
        self.dataset_path = dataset_path
        self.label_column = label_column
        self.server_host = server_host
        self.server_port = server_port

        self.socket = None
        self.recv_buffer = b""

        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.scaler = StandardScaler()

        self.local_model = MLPClassifier(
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

        self.current_global_weights = None
        self.round_num = 0

        self.private_key = None
        self.public_key = None
        self.peer_public_keys = {}

        self.GLOBAL_FEATURES = [
            'income',
            'name_email_similarity',
            'prev_address_months_count',
            'current_address_months_count',
            'customer_age',
            'days_since_request',
            'intended_balcon_amount',
            'zip_count_4w',
            'velocity_6h',
            'velocity_24h',
            'velocity_4w',
            'bank_branch_count_8w',
            'date_of_birth_distinct_emails_4w',
            'credit_risk_score',
            'email_is_free',
            'phone_home_valid',
            'phone_mobile_valid',
            'bank_months_count',
            'has_other_cards',
            'proposed_credit_limit',
            'foreign_request',
            'session_length_in_minutes',
            'keep_alive_session',
            'device_distinct_emails_8w',
            'payment_type_AA',
            'payment_type_AB',
            'payment_type_AC',
            'payment_type_AD',
            'payment_type_AE',
            'employment_status_CA',
            'employment_status_CB',
            'employment_status_CC',
            'employment_status_CD',
            'employment_status_CE',
            'employment_status_CF',
            'housing_status_BA',
            'housing_status_BB',
            'housing_status_BC',
            'housing_status_BD',
            'housing_status_BE',
            'housing_status_BF',
            'housing_status_BG',
            'source_INTERNET',
            'source_TELEAPP',
            'device_os_linux',
            'device_os_macintosh',
            'device_os_other',
            'device_os_windows'
        ]

    # ========================================================
    # DATA
    # ========================================================

    def preprocess_csv(self, filepath):
        df = pd.read_csv(filepath)

        if self.label_column not in df.columns:
            raise ValueError(f"Label column '{self.label_column}' not found")

        y = df[self.label_column].astype(int).values
        X_df = df.drop(columns=[self.label_column])
        X_df = pd.get_dummies(X_df, drop_first=True)

        for col in self.GLOBAL_FEATURES:
            if col not in X_df.columns:
                X_df[col] = 0

        X_df = X_df[self.GLOBAL_FEATURES]
        X = X_df.astype(np.float64).values
        return X, y

    def load_data(self):
        print(f"\n{'=' * 60}")
        print(f"BANK {self.bank_id}: Loading Client Dataset")
        print(f"{'=' * 60}")

        try:
            X, y = self.preprocess_csv(self.dataset_path)

            print(f"Loaded       : {len(X)} rows")
            print(f"Fraud        : {int(np.sum(y == 1))}")
            print(f"Legitimate   : {int(np.sum(y == 0))}")
            print(f"Fraud rate   : {np.mean(y):.6f}")

            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X, y,
                test_size=0.20,
                stratify=y,
                random_state=42
            )

            self.scaler.fit(self.X_train)
            joblib.dump(self.scaler, "secure_scaler.pkl")

            print("✓ Scaler saved: secure_scaler.pkl")
            print(f"Train        : {len(self.X_train)}")
            print(f"Validation   : {len(self.X_val)}")
            return True

        except Exception as e:
            print(f"✗ Error loading data: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================
    # SOCKET
    # ========================================================

    def connect_to_server(self):
        print(f"\n{'=' * 60}")
        print(f"BANK {self.bank_id}: Connecting to Server")
        print(f"{'=' * 60}")

        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.server_host, self.server_port))
            print(f"✓ Connected to {self.server_host}:{self.server_port}")

            self.send_message({
                'type': 'bank_join',
                'bank_id': self.bank_id
            })

            ack = self.receive_message()
            if ack and ack.get('type') == 'joined':
                print("✓ Join confirmed")
                return True
            return False

        except Exception as e:
            print(f"✗ Connection failed: {e}")
            return False

    def send_message(self, message):
        try:
            payload = json.dumps(message, default=str).encode('utf-8') + b'\n'
            self.socket.sendall(payload)
            return True
        except Exception as e:
            print(f"✗ Error sending: {e}")
            return False

    def receive_message(self):
        try:
            while b'\n' not in self.recv_buffer:
                chunk = self.socket.recv(65536)
                if not chunk:
                    return None
                self.recv_buffer += chunk

            line, self.recv_buffer = self.recv_buffer.split(b'\n', 1)
            return json.loads(line.decode('utf-8', errors='ignore').strip())

        except Exception as e:
            print(f"✗ Error receiving: {e}")
            return None

    # ========================================================
    # DH HELPERS
    # ========================================================

    def generate_dh_keys(self):
        rng = np.random.default_rng(int(time.time()) + self.bank_id * 1000 + self.round_num)
        self.private_key = int(rng.integers(2, DH_P - 2))
        self.public_key = pow(DH_G, self.private_key, DH_P)
        return self.public_key

    def derive_shared_seed(self, peer_public_key, round_num, layer_name, layer_idx):
        shared_secret = pow(int(peer_public_key), int(self.private_key), DH_P)
        seed_material = f"{shared_secret}|round={round_num}|layer={layer_name}|idx={layer_idx}"
        digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**32 - 1)
        return seed

    def initialize_model_if_needed(self):
        if not hasattr(self.local_model, 'coefs_'):
            rng = np.random.RandomState(42)
            n_features = self.X_train.shape[1]
            self.local_model.partial_fit(
                rng.randn(4, n_features),
                np.array([0, 1, 0, 1]),
                classes=np.array([0, 1])
            )

    def get_model_weights(self):
        self.initialize_model_if_needed()
        return {
            'coefs': [np.array(w, dtype=np.float64) for w in self.local_model.coefs_],
            'intercepts': [np.array(b, dtype=np.float64) for b in self.local_model.intercepts_]
        }

    def set_model_weights(self, weights):
        self.initialize_model_if_needed()
        self.local_model.coefs_ = [np.array(w, dtype=np.float64) for w in weights['coefs']]
        self.local_model.intercepts_ = [np.array(b, dtype=np.float64) for b in weights['intercepts']]

    def serialize_weights(self, weights):
        return {
            'coefs': [w.tolist() for w in weights['coefs']],
            'intercepts': [b.tolist() for b in weights['intercepts']]
        }

    def deserialize_weights(self, weights):
        return {
            'coefs': [np.array(w, dtype=np.float64) for w in weights['coefs']],
            'intercepts': [np.array(b, dtype=np.float64) for b in weights['intercepts']]
        }

    def zeros_like_weights(self, ref):
        return {
            'coefs': [np.zeros_like(w) for w in ref['coefs']],
            'intercepts': [np.zeros_like(b) for b in ref['intercepts']]
        }

    def add_weights(self, a, b):
        return {
            'coefs': [a['coefs'][i] + b['coefs'][i] for i in range(len(a['coefs']))],
            'intercepts': [a['intercepts'][i] + b['intercepts'][i] for i in range(len(a['intercepts']))]
        }

    def subtract_weights(self, a, b):
        return {
            'coefs': [a['coefs'][i] - b['coefs'][i] for i in range(len(a['coefs']))],
            'intercepts': [a['intercepts'][i] - b['intercepts'][i] for i in range(len(a['intercepts']))]
        }

    def generate_model_mask(self, weights, round_num):
        mask = {'coefs': [], 'intercepts': []}
        peer_ids = sorted(self.peer_public_keys.keys())

        for layer_idx, w in enumerate(weights['coefs']):
            layer_mask = np.zeros_like(w, dtype=np.float64)

            for peer_id in peer_ids:
                if peer_id == self.bank_id:
                    continue

                seed = self.derive_shared_seed(
                    self.peer_public_keys[peer_id],
                    round_num,
                    "coef",
                    layer_idx
                )

                rng = np.random.default_rng(seed)
                pair_mask = rng.normal(0, 0.01, size=w.shape)

                if self.bank_id < peer_id:
                    layer_mask += pair_mask
                else:
                    layer_mask -= pair_mask

            mask['coefs'].append(layer_mask)

        for layer_idx, b in enumerate(weights['intercepts']):
            bias_mask = np.zeros_like(b, dtype=np.float64)

            for peer_id in peer_ids:
                if peer_id == self.bank_id:
                    continue

                seed = self.derive_shared_seed(
                    self.peer_public_keys[peer_id],
                    round_num,
                    "bias",
                    layer_idx
                )

                rng = np.random.default_rng(seed)
                pair_mask = rng.normal(0, 0.01, size=b.shape)

                if self.bank_id < peer_id:
                    bias_mask += pair_mask
                else:
                    bias_mask -= pair_mask

            mask['intercepts'].append(bias_mask)

        return mask

    # ========================================================
    # TRAINING
    # ========================================================

    def train_local_model(self):
        print(f"\n[Bank {self.bank_id}] Training local model...")

        X_train_scaled = self.scaler.transform(self.X_train)
        y = self.y_train
        classes = np.array([0, 1])

        fraud_count = int(np.sum(y == 1))
        legit_count = int(np.sum(y == 0))
        print(
            f"Training set: {len(y)} samples "
            f"({fraud_count} fraud / {legit_count} legit, {np.mean(y)*100:.1f}% fraud)"
        )

        sample_weights = compute_sample_weight(class_weight='balanced', y=y)

        n_epochs = 5
        n_samples = len(y)
        batch_size = 256
        rng = np.random.RandomState(42)

        for _ in range(n_epochs):
            idx = rng.permutation(n_samples)
            X_shuffled = X_train_scaled[idx]
            y_shuffled = y[idx]
            w_shuffled = sample_weights[idx]

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                self.local_model.partial_fit(
                    X_shuffled[start:end],
                    y_shuffled[start:end],
                    classes=classes,
                    sample_weight=w_shuffled[start:end]
                )

        acc = self.local_model.score(X_train_scaled, y)
        print(f"Training complete ({n_epochs} epochs)")
        print(f"✓ Local Accuracy: {acc:.4f}")

    # ========================================================
    # SECURE AGGREGATION SEND
    # ========================================================

    def send_masked_update(self, round_num):
        print(f"\n[Bank {self.bank_id}] Sending masked update...")

        local_weights = self.get_model_weights()

        if self.current_global_weights is None:
            base_weights = self.zeros_like_weights(local_weights)
        else:
            base_weights = self.deserialize_weights(self.current_global_weights)

        local_delta = self.subtract_weights(local_weights, base_weights)
        mask = self.generate_model_mask(local_delta, round_num)
        masked_delta = self.add_weights(local_delta, mask)

        self.send_message({
            "type": "masked_update",
            "bank_id": self.bank_id,
            "round": round_num,
            "masked_delta": self.serialize_weights(masked_delta),
            "data_size": len(self.X_train)
        })

        print("✓ Masked update sent")

    # ========================================================
    # EVALUATION
    # ========================================================

    def evaluate_model(self, round_num):
        print(f"\n[Bank {self.bank_id}] Evaluating local model...")

        X_val_scaled = self.scaler.transform(self.X_val)
        y_proba = self.local_model.predict_proba(X_val_scaled)[:, 1]

        precision_curve, recall_curve, thresholds = precision_recall_curve(self.y_val, y_proba)
        precision_curve = precision_curve[:-1]
        recall_curve = recall_curve[:-1]

        valid_idxs = np.where(recall_curve >= 0.80)[0]

        if len(valid_idxs) > 0:
            best_idx = valid_idxs[np.argmax(precision_curve[valid_idxs])]
            threshold = thresholds[best_idx]
        else:
            threshold = 0.5

        y_pred = (y_proba >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(self.y_val, y_pred),
            "precision": precision_score(self.y_val, y_pred, zero_division=0),
            "recall": recall_score(self.y_val, y_pred, zero_division=0),
            "f1": f1_score(self.y_val, y_pred, zero_division=0),
            "auc": roc_auc_score(self.y_val, y_proba)
        }

        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"F1-score : {metrics['f1']:.4f}")
        print(f"ROC-AUC  : {metrics['auc']:.4f}")

        self.send_message({
            "type": "metrics",
            "bank_id": self.bank_id,
            "round": round_num,
            "metrics": metrics
        })

    # ========================================================
    # MAIN LOOP
    # ========================================================

    def run(self):
        print(f"\n{'#' * 60}")
        print(f"# BANK {self.bank_id}: NEURAL NETWORK CLIENT (DH SecureAgg)")
        print(f"{'#' * 60}")

        while True:
            msg = self.receive_message()
            if not msg:
                break

            msg_type = msg.get("type")

            if msg_type == 'start_round':
                self.round_num = msg['round']
                self.peer_public_keys = {}

                print(f"\n{'=' * 60}\nROUND {self.round_num}\n{'=' * 60}")
                self.current_global_weights = msg.get('global_weights')

                if self.current_global_weights:
                    self.set_model_weights(self.current_global_weights)

                self.train_local_model()

                pubkey = self.generate_dh_keys()
                self.send_message({
                    "type": "dh_public_key",
                    "bank_id": self.bank_id,
                    "round": self.round_num,
                    "public_key": pubkey
                })

            elif msg_type == 'peer_public_keys':
                self.peer_public_keys = {
                    int(k): int(v) for k, v in msg['public_keys'].items()
                }
                self.send_masked_update(self.round_num)
                # No unmask phase needed — masks cancel automatically

            elif msg_type == 'request_metrics':
                if 'global_weights' in msg and msg['global_weights']:
                    self.current_global_weights = msg['global_weights']
                    self.set_model_weights(self.current_global_weights)

                self.evaluate_model(msg['round'])

            elif msg_type == 'stop':
                print("Server requested stop.")
                break

            time.sleep(0.1)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(
            "Usage:\n"
            "python secureagg_bank_client.py [bank_id] [dataset_path]\n\n"
            "Example:\n"
            "python secureagg_bank_client.py 1 ..\\dataset\\fl_clients\\client_1.csv"
        )
        sys.exit()

    bank_id = int(sys.argv[1])
    dataset_path = sys.argv[2]

    client = BankClient(bank_id, dataset_path)

    if client.load_data() and client.connect_to_server():
        try:
            client.run()
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            if client.socket:
                client.socket.close()
                