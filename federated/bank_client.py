import socket
import json
import numpy as np
import pandas as pd
import sys
import time
import warnings
import joblib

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
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.scaler = StandardScaler()

        # ----------------------------------------------------
        # Neural Network — matches SecureAgg baseline
        # warm_start=True so partial_fit accumulates across
        # rounds rather than re-initializing.
        # ----------------------------------------------------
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

        # ----------------------------------------------------
        # GLOBAL FEATURE LIST (must match evaluator)
        # ----------------------------------------------------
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
    # PREPROCESSING
    # ========================================================

    def preprocess_csv(self, filepath):
        """
        Loads a client CSV that has ALREADY been:
          - held out from global_test.csv (no leakage)
          - rebalanced to 1:5 fraud ratio by prepare_fl_data.py
        No sampling, no rebalancing here.
        """

        df = pd.read_csv(filepath)

        if self.label_column not in df.columns:
            raise ValueError(
                f"Label column '{self.label_column}' not found"
            )

        y = df[self.label_column].astype(int).values

        X_df = df.drop(columns=[self.label_column])
        X_df = pd.get_dummies(X_df, drop_first=True)

        for col in self.GLOBAL_FEATURES:
            if col not in X_df.columns:
                X_df[col] = 0

        X_df = X_df[self.GLOBAL_FEATURES]

        X = X_df.astype(np.float64).values

        return X, y

    # ========================================================
    # LOAD DATA
    # ========================================================

    def load_data(self):

        print(f"\n{'=' * 60}")
        print(f"BANK {self.bank_id}: Loading Client Dataset")
        print(f"{'=' * 60}")

        try:
            X, y = self.preprocess_csv(self.dataset_path)

            n_fraud = int(np.sum(y == 1))
            n_legit = int(np.sum(y == 0))

            print(f"Loaded     : {len(X)} rows")
            print(f"Fraud      : {n_fraud}")
            print(f"Legitimate : {n_legit}")
            print(f"Fraud rate : {np.mean(y):.6f}")

            # Local train/validation split for per-round metrics
            (
                self.X_train, self.X_val,
                self.y_train, self.y_val
            ) = train_test_split(
                X, y,
                test_size=0.20,
                stratify=y,
                random_state=42
            )

            self.scaler.fit(self.X_train)

            # All banks save the scaler — last writer wins,
            # but since all banks rebalanced consistently,
            # the scaler statistics are similar.
            scaler_path = "fedavg_production_scaler.pkl"
            joblib.dump(self.scaler, scaler_path)
            print(f"✓ Scaler saved: {scaler_path}")

            print(f"Train      : {len(self.X_train)}")
            print(f"Validation : {len(self.X_val)}")

            return True

        except Exception as e:
            print(f"✗ Error loading data: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ========================================================
    # SERVER CONNECTION
    # ========================================================

    def connect_to_server(self):
        print(f"\n{'=' * 60}")
        print(f"BANK {self.bank_id}: Connecting to Server")
        print(f"{'=' * 60}")

        try:
            self.socket = socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            )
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

    # ========================================================
    # SEND / RECEIVE
    # ========================================================

    def send_message(self, message):
        try:
            msg = json.dumps(message, default=str)
            self.socket.sendall(msg.encode('utf-8') + b'\n')
            return True
        except Exception as e:
            print(f"✗ Error sending: {e}")
            return False

    def receive_message(self):
        try:
            data = b''
            while True:
                chunk = self.socket.recv(65536 * 4)
                if not chunk:
                    return None
                data += chunk
                if b'\n' in data:
                    break

            line, _, _ = data.partition(b'\n')
            return json.loads(
                line.decode('utf-8', errors='ignore').strip()
            )

        except Exception as e:
            print(f"✗ Error receiving: {e}")
            return None

    # ========================================================
    # WEIGHTS DISPLAY
    # ========================================================

    def print_weights_summary(self, weights, title="Weights"):
        print(f"\n{title}:")
        print(f"  {'=' * 53}")
        if weights is None:
            print("  [None - Initial Round]")
            return

        for layer_idx, (coef, intercept) in enumerate(
            zip(weights['coefs'], weights['intercepts'])
        ):
            coef_arr = np.array(coef)
            intercept_arr = np.array(intercept)

            print(f"  Layer {layer_idx}:")
            print(f"    Weights shape: {coef_arr.shape}")
            print(
                f"    - Mean: {np.mean(coef_arr):.6f}, "
                f"Std: {np.std(coef_arr):.6f}"
            )
            print(f"    Biases shape: {intercept_arr.shape}")
            print(
                f"    - Mean: {np.mean(intercept_arr):.6f}, "
                f"Std: {np.std(intercept_arr):.6f}"
            )

    # ========================================================
    # SET / GET WEIGHTS
    # ========================================================

    def set_global_weights(self, global_weights):
        if not global_weights:
            return

        print(
            f"\n ✓ [Bank {self.bank_id}] "
            f"Loading global weights (FedAvg update)..."
        )

        coefs = [np.array(w) for w in global_weights['coefs']]
        intercepts = [np.array(b) for b in global_weights['intercepts']]

        # If model not yet initialized, do a tiny partial_fit to set up
        # the architecture, then overwrite with global weights.
        if not hasattr(self.local_model, 'coefs_'):
            rng = np.random.RandomState(42)
            n_features = self.X_train.shape[1]
            self.local_model.partial_fit(
                rng.randn(4, n_features),
                np.array([0, 1, 0, 1]),
                classes=np.array([0, 1])
            )

        self.local_model.coefs_ = coefs
        self.local_model.intercepts_ = intercepts

        self.print_weights_summary(
            global_weights,
            title=(
                f"[Bank {self.bank_id}] "
                f"Received Global Weights from FedAvg"
            )
        )

    # ========================================================
    # TRAIN LOCAL MODEL
    # ========================================================

    def train_local_model(self):

        print(
            f"\n[Bank {self.bank_id}] "
            f"Training local Neural Network..."
        )

        X_train_scaled = self.scaler.transform(self.X_train)
        y = self.y_train
        classes = np.array([0, 1])

        sample_weights = compute_sample_weight(
            class_weight='balanced',
            y=y
        )

        # ----------------------------------------------------
        # 5 epochs of mini-batch SGD via partial_fit
        # Matches SecureAgg client. More than 1 epoch per round
        # gives the model time to actually learn; too many would
        # cause local divergence in FL.
        # ----------------------------------------------------
        n_epochs = 5
        n_samples = len(y)
        batch_size = 256
        rng = np.random.RandomState(42)

        for epoch in range(n_epochs):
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

        print(
            f" ✓ Training finished ({n_epochs} epochs). "
            f"Local Accuracy: {acc:.4f}"
        )

    # ========================================================
    # SEND LOCAL WEIGHTS
    # ========================================================

    def send_local_weights(self, round_num):
        print(
            f"\n[Bank {self.bank_id}] "
            f"Preparing local parameters for transmission..."
        )

        weights = {
            'coefs': [c.tolist() for c in self.local_model.coefs_],
            'intercepts': [
                i.tolist() for i in self.local_model.intercepts_
            ]
        }

        self.print_weights_summary(
            weights,
            title=(
                f"[Bank {self.bank_id}] "
                f"Local Weights (Before Sending)"
            )
        )

        self.send_message({
            "type": "local_update",
            "bank_id": self.bank_id,
            "round": round_num,
            "weights": weights,
            "data_size": len(self.X_train)
        })

        print(
            f" ✓ [Bank {self.bank_id}] "
            f"Parameters sent to server"
        )

    # ========================================================
    # EVALUATE LOCAL MODEL
    # ========================================================

    def evaluate_model(self, round_num):

        print(
            f"\n[Bank {self.bank_id}] "
            f"Evaluating on local validation set..."
        )

        X_val_scaled = self.scaler.transform(self.X_val)
        y_proba = self.local_model.predict_proba(X_val_scaled)[:, 1]

        precision_curve, recall_curve, thresholds = (
            precision_recall_curve(self.y_val, y_proba)
        )

        precision_curve = precision_curve[:-1]
        recall_curve = recall_curve[:-1]

        # Target recall >= 0.80, maximise precision
        valid_idxs = np.where(recall_curve >= 0.80)[0]

        if len(valid_idxs) > 0:
            best_idx = valid_idxs[
                np.argmax(precision_curve[valid_idxs])
            ]
            threshold = thresholds[best_idx]
        else:
            threshold = 0.5

        y_pred = (y_proba >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(self.y_val, y_pred),
            "precision": precision_score(
                self.y_val, y_pred, zero_division=0
            ),
            "recall": recall_score(
                self.y_val, y_pred, zero_division=0
            ),
            "f1": f1_score(
                self.y_val, y_pred, zero_division=0
            ),
            "auc": roc_auc_score(self.y_val, y_proba)
        }

        print(f" Accuracy : {metrics['accuracy']:.4f}")
        print(f" Precision: {metrics['precision']:.4f}")
        print(f" Recall   : {metrics['recall']:.4f}")
        print(f" F1-score : {metrics['f1']:.4f}")
        print(f" ROC-AUC  : {metrics['auc']:.4f}")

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
        print(f"# BANK {self.bank_id}: NEURAL NETWORK CLIENT (FedAvg)")
        print(f"{'#' * 60}")

        while True:
            msg = self.receive_message()
            if not msg:
                break

            if msg['type'] == 'start_round':
                round_num = msg['round']
                print(f"\n{'=' * 60}\nROUND {round_num}\n{'=' * 60}")

                if 'global_weights' in msg and msg['global_weights']:
                    self.set_global_weights(msg['global_weights'])

                self.train_local_model()
                self.send_local_weights(round_num)

            elif msg['type'] == 'request_metrics':
                if 'global_weights' in msg:
                    self.set_global_weights(msg['global_weights'])

                self.evaluate_model(msg['round'])

            time.sleep(0.5)


if __name__ == "__main__":

    if len(sys.argv) < 3:
        print(
            "Usage:\n"
            "python bank_client.py [bank_id] [dataset_path]\n\n"
            "Example:\n"
            "python bank_client.py 1 "
            "../dataset/fl_clients/client_1.csv"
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
                