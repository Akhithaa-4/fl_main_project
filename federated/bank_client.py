import socket
import json
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from pandas.api.types import is_numeric_dtype
import sys
import time
import warnings

warnings.filterwarnings("ignore")

class BankClient:
    def __init__(self, bank_id, train_path, val_path, label_column='fraud_bool',
                 server_host='localhost', server_port=5000):
        self.bank_id = bank_id
        self.train_path = train_path
        self.val_path = val_path
        self.label_column = label_column
        self.server_host = server_host
        self.server_port = server_port
        self.socket = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.scaler = StandardScaler()

        # Neural Network Model (MLP)
        self.local_model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            alpha=0.0005,
            batch_size=256,
            learning_rate='adaptive',
            learning_rate_init=0.002,
            max_iter=5,  # 5 Epochs per round
            random_state=42,
            warm_start=True,
            verbose=False
        )

    def preprocess_csv(self, filepath):
        """Load and encode CSV data"""
        df = pd.read_csv(filepath)
        if self.label_column not in df.columns:
            print(f"✗ Label column '{self.label_column}' not found")
            return None, None

        y = df[self.label_column].values
        X_df = df.drop(columns=[self.label_column])

        # Encode non-numeric columns
        for col in X_df.columns:
            if not is_numeric_dtype(X_df[col]):
                X_df[col] = X_df[col].astype("category").cat.codes

        X = X_df.values
        return X, y

    def load_data(self):
        """Load pre-split train.csv and test.csv (NO internal split)"""
        print(f"\n{'='*60}")
        print(f"BANK {self.bank_id}: Loading Pre-Split Data")
        print(f"{'='*60}")

        try:
            # Load training data
            X_train, y_train = self.preprocess_csv(self.train_path)
            if X_train is None:
                return False

            print(f"✓ Train data loaded: {self.train_path}")
            print(f" Samples: {len(X_train)} | Fraud: {np.sum(y_train == 1)}")

            # Load validation/test data
            X_val, y_val = self.preprocess_csv(self.val_path)
            if X_val is None:
                return False

            print(f"✓ Val/Test data loaded: {self.val_path}")
            print(f" Samples: {len(X_val)} | Fraud: {np.sum(y_val == 1)}")

            self.X_train = X_train
            self.y_train = y_train
            self.X_val = X_val
            self.y_val = y_val

            # Fit scaler ONLY on training data
            self.scaler.fit(self.X_train)
            print(f"✓ Scaler fitted on {len(X_train)} training samples")
            print("✓ Data ready for training (NO internal split applied)")

            return True

        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return False

    def connect_to_server(self):
        print(f"\n{'='*60}")
        print(f"BANK {self.bank_id}: Connecting to Server")
        print(f"{'='*60}")

        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.server_host, self.server_port))
            print(f"✓ Connected to {self.server_host}:{self.server_port}")

            self.send_message({'type': 'bank_join', 'bank_id': self.bank_id})
            ack = self.receive_message()

            if ack and ack.get('type') == 'joined':
                print(f"✓ Join confirmed")
                return True

            return False

        except Exception as e:
            print(f"✗ Connection failed: {e}")
            return False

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

            return json.loads(data.decode('utf-8', errors='ignore').strip())

        except Exception as e:
            print(f"✗ Error receiving: {e}")
            return None

    def print_weights_summary(self, weights, title="Weights"):
        """Display summary of weights/biases"""
        print(f"\n{title}:")
        print(f"  {'='*53}")
        if weights is None:
            print("  [None - Initial Round]")
            return

        coefs = weights['coefs']
        intercepts = weights['intercepts']

        for layer_idx, (coef, intercept) in enumerate(zip(coefs, intercepts)):
            coef_arr = np.array(coef)
            intercept_arr = np.array(intercept)

            print(f"  Layer {layer_idx}:")
            print(f"    Weights shape: {coef_arr.shape}")
            print(f"    - Min: {np.min(coef_arr):.6f}, Max: {np.max(coef_arr):.6f}")
            print(f"    - Mean: {np.mean(coef_arr):.6f}, Std: {np.std(coef_arr):.6f}")
            print(f"    Biases shape: {intercept_arr.shape}")
            print(f"    - Min: {np.min(intercept_arr):.6f}, Max: {np.max(intercept_arr):.6f}")
            print(f"    - Mean: {np.mean(intercept_arr):.6f}, Std: {np.std(intercept_arr):.6f}")

    def set_global_weights(self, global_weights):
        """Load aggregated weights into local model"""
        if not global_weights:
            return

        print(f"\n ✓ [Bank {self.bank_id}] Loading global weights (FedAvg update)...")
        coefs = [np.array(w) for w in global_weights['coefs']]
        intercepts = [np.array(b) for b in global_weights['intercepts']]

        self.local_model.coefs_ = coefs
        self.local_model.intercepts_ = intercepts
        
        # Show loaded weights
        self.print_weights_summary(global_weights, 
                                  title=f"[Bank {self.bank_id}] Received Global Weights from FedAvg")

    def train_local_model(self):
        print(f"\n[Bank {self.bank_id}] Training local Neural Network...")
        X_train_scaled = self.scaler.transform(self.X_train)

        classes = np.unique(self.y_train)

        # Manual class balancing
        fraud_idx = np.where(self.y_train == 1)[0]
        legit_idx = np.where(self.y_train == 0)[0]

        n_samples = len(self.X_train)
        n_batch = min(n_samples, 50000)

        batch_fraud_idx = np.random.choice(fraud_idx, n_batch // 2, replace=True)
        batch_legit_idx = np.random.choice(legit_idx, n_batch // 2, replace=False)

        batch_idx = np.concatenate([batch_fraud_idx, batch_legit_idx])
        np.random.shuffle(batch_idx)

        X_batch = X_train_scaled[batch_idx]
        y_batch = self.y_train[batch_idx]

        self.local_model.partial_fit(X_batch, y_batch, classes=classes)

        acc = self.local_model.score(X_train_scaled, self.y_train)
        print(f" ✓ Training finished. Local Accuracy: {acc:.4f}")

    def send_local_weights(self, round_num):
        print(f"\n[Bank {self.bank_id}] Preparing local parameters for transmission...")
        
        weights = {
            'coefs': [c.tolist() for c in self.local_model.coefs_],
            'intercepts': [i.tolist() for i in self.local_model.intercepts_]
        }
        
        # Show local weights before sending
        self.print_weights_summary(weights, 
                                  title=f"[Bank {self.bank_id}] Local Weights (Before Sending)")

        self.send_message({
            "type": "local_update",
            "bank_id": self.bank_id,
            "round": round_num,
            "weights": weights,
            "data_size": len(self.X_train)
        })

        print(f" ✓ [Bank {self.bank_id}] Parameters sent to server")

    def evaluate_model(self, round_num):
        print(f"\n[Bank {self.bank_id}] Evaluating on local validation set...")
        X_val_scaled = self.scaler.transform(self.X_val)

        y_proba = self.local_model.predict_proba(X_val_scaled)[:, 1]

        threshold = 0.40
        y_pred = (y_proba >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(self.y_val, y_pred),
            "precision": precision_score(self.y_val, y_pred, zero_division=0),
            "recall": recall_score(self.y_val, y_pred, zero_division=0),
            "f1": f1_score(self.y_val, y_pred, zero_division=0),
            "auc": roc_auc_score(self.y_val, y_proba)
        }

        print(f" Accuracy: {metrics['accuracy']:.4f}")
        print(f" Recall: {metrics['recall']:.4f}")
        print(f" AUC-ROC: {metrics['auc']:.4f}")

        self.send_message({
            "type": "metrics",
            "bank_id": self.bank_id,
            "round": round_num,
            "metrics": metrics
        })

    def run(self):
        print(f"\n{'#'*60}")
        print(f"# BANK {self.bank_id}: NEURAL NETWORK CLIENT")
        print(f"{'#'*60}")

        while True:
            msg = self.receive_message()
            if not msg:
                break

            if msg['type'] == 'start_round':
                round_num = msg['round']
                print(f"\n{'='*60}\nROUND {round_num}\n{'='*60}")

                if 'global_weights' in msg and msg['global_weights']:
                    self.set_global_weights(msg['global_weights'])

                self.train_local_model()
                self.send_local_weights(round_num)

            elif msg['type'] == 'request_metrics':
                if 'global_weights' in msg:
                    self.set_global_weights(msg['global_weights'])

                self.evaluate_model(msg['round'])

            time.sleep(0.5)

    def main(self):
        if len(sys.argv) < 3:
            print("Usage: python bank_client.py [bank_id] [train_path] [val_path] [label_column]")
            print("Example: python bank_client.py 0 'dataset/federated_clients/Client_1/train.csv' 'dataset/federated_clients/Client_1/test.csv' fraud_bool")
            return

        bank_id = int(sys.argv[1])
        train_path = sys.argv[2]
        val_path = sys.argv[3]
        label_col = sys.argv[4] if len(sys.argv) > 4 else 'fraud_bool'

        client = BankClient(bank_id, train_path, val_path, label_col)

        if client.load_data() and client.connect_to_server():
            try:
                client.run()
            except KeyboardInterrupt:
                print("\nStopped.")
            finally:
                if client.socket:
                    client.socket.close()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python bank_client.py [bank_id] [train_path] [val_path] [label_column]")
        print("Example: python bank_client.py 0 'dataset/federated_clients/Client_1/train.csv' 'dataset/federated_clients/Client_1/test.csv' fraud_bool")
    else:
        bank_id = int(sys.argv[1])
        train_path = sys.argv[2]
        val_path = sys.argv[3]
        label_col = sys.argv[4] if len(sys.argv) > 4 else 'fraud_bool'

        client = BankClient(bank_id, train_path, val_path, label_col)

        if client.load_data() and client.connect_to_server():
            try:
                client.run()
            except KeyboardInterrupt:
                print("\nStopped.")
            finally:
                if client.socket:
                    client.socket.close()