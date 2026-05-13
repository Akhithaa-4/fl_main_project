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
import hashlib
import secrets
import os
import joblib
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")


class BankClient:
    DH_PRIME = int("FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
                   "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
                   "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
                   "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
                   "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
                   "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
                   "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
                   "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
                   "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
                   "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
                   "15728E5A8AACAA68FFFFFFFFFFFFFFFF", 16)
    DH_GENERATOR = 2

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

        self.round_dh_private = None
        self.round_peer_pubkeys = None

        self.local_model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            alpha=0.0005,
            batch_size=256,
            learning_rate='adaptive',
            learning_rate_init=0.002,
            max_iter=5,
            random_state=42,
            warm_start=True,
            verbose=False
        )

    def preprocess_csv(self, filepath):
        df = pd.read_csv(filepath)
        if self.label_column not in df.columns:
            print(f"✗ Label column '{self.label_column}' not found")
            return None, None

        y = df[self.label_column].values
        X_df = df.drop(columns=[self.label_column])

        for col in X_df.columns:
            if not is_numeric_dtype(X_df[col]):
                X_df[col] = X_df[col].astype("category").cat.codes

        X = X_df.values
        return X, y

    def load_data(self):
        print(f"\n{'='*60}")
        print(f"BANK {self.bank_id}: Loading Pre-Split Data")
        print(f"{'='*60}")

        try:
            X_train, y_train = self.preprocess_csv(self.train_path)
            if X_train is None:
                return False

            print(f"✓ Train data loaded: {self.train_path}")
            print(f" Samples: {len(X_train)} | Fraud: {np.sum(y_train == 1)}")

            X_val, y_val = self.preprocess_csv(self.val_path)
            if X_val is None:
                return False

            print(f"✓ Val/Test data loaded: {self.val_path}")
            print(f" Samples: {len(X_val)} | Fraud: {np.sum(y_val == 1)}")

            self.X_train = X_train
            self.y_train = y_train
            self.X_val = X_val
            self.y_val = y_val

            self.scaler.fit(self.X_train)
            print(f"✓ Scaler fitted on {len(X_train)} training samples")

            scaler_dir = os.path.join(os.path.dirname(__file__), "models")
            os.makedirs(scaler_dir, exist_ok=True)
            scaler_path = os.path.join(scaler_dir, "scaler.pkl")
            joblib.dump(self.scaler, scaler_path)
            print(f"✓ Scaler saved to {scaler_path}")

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
                print("✓ Join confirmed")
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
        print(f"\n{title}:")
        print(f"  {'='*53}")
        if weights is None:
            print("  [None - Initial Round]")
            return

        for layer_idx, (coef, intercept) in enumerate(zip(weights['coefs'], weights['intercepts'])):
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
        if not global_weights:
            return

        print(f"\n ✓ [Bank {self.bank_id}] Loading global weights (FedAvg update)...")
        self.local_model.coefs_ = [np.array(w) for w in global_weights['coefs']]
        self.local_model.intercepts_ = [np.array(b) for b in global_weights['intercepts']]
        self.print_weights_summary(global_weights, title=f"[Bank {self.bank_id}] Received Global Weights")

    def train_local_model(self):
        print(f"\n[Bank {self.bank_id}] Training local Neural Network...")
        X_train_scaled = self.scaler.transform(self.X_train)
        classes = np.unique(self.y_train)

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

    def _zero_like_weights(self, weights):
        return {
            'coefs': [np.zeros_like(np.array(c), dtype=float) for c in weights['coefs']],
            'intercepts': [np.zeros_like(np.array(i), dtype=float) for i in weights['intercepts']]
        }

    def _generate_dh_keypair(self):
        self.round_dh_private = secrets.randbelow(self.DH_PRIME - 3) + 2
        pub = pow(self.DH_GENERATOR, self.round_dh_private, self.DH_PRIME)
        return pub

    def _pairwise_mask_from_peer(self, round_num, peer_id, peer_pub, weights):
        shared_secret = pow(int(peer_pub), self.round_dh_private, self.DH_PRIME)
        sid_a, sid_b = sorted([self.bank_id, int(peer_id)])
        seed_bytes = hashlib.sha256(
            f"{round_num}:{sid_a}:{sid_b}:{shared_secret}".encode('utf-8')
        ).digest()[:8]
        seed = int(np.frombuffer(seed_bytes, dtype=np.uint64)[0])

        rng = np.random.default_rng(seed=seed)
        sign = 1.0 if self.bank_id < int(peer_id) else -1.0

        mask = self._zero_like_weights(weights)
        for layer in range(len(weights['coefs'])):
            m_c = rng.normal(0, 1e-3, size=np.array(weights['coefs'][layer]).shape)
            m_i = rng.normal(0, 1e-3, size=np.array(weights['intercepts'][layer]).shape)
            mask['coefs'][layer] = sign * m_c
            mask['intercepts'][layer] = sign * m_i
        return mask

    def _self_mask(self, round_num, weights):
        seed_bytes = hashlib.sha256(
            f"self:{self.bank_id}:{round_num}:{self.round_dh_private}".encode('utf-8')
        ).digest()[:8]
        seed = int(np.frombuffer(seed_bytes, dtype=np.uint64)[0])
        rng = np.random.default_rng(seed=seed)

        mask = self._zero_like_weights(weights)
        for layer in range(len(weights['coefs'])):
            mask['coefs'][layer] = rng.normal(0, 1e-3, size=np.array(weights['coefs'][layer]).shape)
            mask['intercepts'][layer] = rng.normal(0, 1e-3, size=np.array(weights['intercepts'][layer]).shape)
        return mask

    def _add_mask(self, weights, mask):
        out = {'coefs': [], 'intercepts': []}
        for layer in range(len(weights['coefs'])):
            out['coefs'].append((np.array(weights['coefs'][layer]) + np.array(mask['coefs'][layer])).tolist())
            out['intercepts'].append((np.array(weights['intercepts'][layer]) + np.array(mask['intercepts'][layer])).tolist())
        return out

    def _sum_masks(self, base, other):
        for layer in range(len(base['coefs'])):
            base['coefs'][layer] = np.array(base['coefs'][layer], dtype=float) + np.array(other['coefs'][layer], dtype=float)
            base['intercepts'][layer] = np.array(base['intercepts'][layer], dtype=float) + np.array(other['intercepts'][layer], dtype=float)

    def send_masked_local_update(self, round_num, peer_pubkeys):
        print(f"\n[Bank {self.bank_id}] Preparing Bonawitz masked parameters...")

        weights = {
            'coefs': [c.tolist() for c in self.local_model.coefs_],
            'intercepts': [i.tolist() for i in self.local_model.intercepts_]
        }

        total_pairwise = self._zero_like_weights(weights)
        for peer_id, peer_pub in peer_pubkeys.items():
            pid = int(peer_id)
            if pid == self.bank_id:
                continue
            pmask = self._pairwise_mask_from_peer(round_num, pid, peer_pub, weights)
            self._sum_masks(total_pairwise, pmask)

        self_mask = self._self_mask(round_num, weights)

        masked = self._add_mask(weights, total_pairwise)
        masked = self._add_mask(masked, self_mask)

        # cache for unmask assistance
        self.round_peer_pubkeys = {int(k): int(v) for k, v in peer_pubkeys.items()}

        self.send_message({
            'type': 'local_update_masked',
            'bank_id': self.bank_id,
            'round': round_num,
            'weights': masked,
            'data_size': len(self.X_train)
        })

        print(f" ✓ [Bank {self.bank_id}] Masked update sent")

    def send_unmask_contribution(self, round_num, dropped_clients):
        weights_ref = {
            'coefs': [c.tolist() for c in self.local_model.coefs_],
            'intercepts': [i.tolist() for i in self.local_model.intercepts_]
        }

        self_mask = self._self_mask(round_num, weights_ref)
        dropped_pairwise = self._zero_like_weights(weights_ref)

        for dropped in dropped_clients:
            dropped = int(dropped)
            if dropped == self.bank_id:
                continue
            peer_pub = self.round_peer_pubkeys.get(dropped)
            if peer_pub is None:
                continue
            pmask = self._pairwise_mask_from_peer(round_num, dropped, peer_pub, weights_ref)
            self._sum_masks(dropped_pairwise, pmask)

        self.send_message({
            'type': 'secagg_unmask_contrib',
            'bank_id': self.bank_id,
            'round': round_num,
            'self_mask': {
                'coefs': [np.array(x).tolist() for x in self_mask['coefs']],
                'intercepts': [np.array(x).tolist() for x in self_mask['intercepts']]
            },
            'dropped_pairwise_mask': {
                'coefs': [np.array(x).tolist() for x in dropped_pairwise['coefs']],
                'intercepts': [np.array(x).tolist() for x in dropped_pairwise['intercepts']]
            }
        })
        print(f" ✓ [Bank {self.bank_id}] Unmask contribution sent")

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

                if msg.get('secure_aggregation', False):
                    pub = self._generate_dh_keypair()
                    self.send_message({
                        'type': 'secagg_pubkey',
                        'bank_id': self.bank_id,
                        'round': round_num,
                        'pubkey': pub
                    })
                else:
                    self.send_message({
                        'type': 'local_update_masked',
                        'bank_id': self.bank_id,
                        'round': round_num,
                        'weights': {
                            'coefs': [c.tolist() for c in self.local_model.coefs_],
                            'intercepts': [i.tolist() for i in self.local_model.intercepts_]
                        },
                        'data_size': len(self.X_train)
                    })

            elif msg['type'] == 'secagg_pubkeys':
                self.send_masked_local_update(msg['round'], msg['pubkeys'])

            elif msg['type'] == 'secagg_unmask_request':
                self.send_unmask_contribution(msg['round'], msg.get('dropped_clients', []))

            elif msg['type'] == 'request_metrics':
                if 'global_weights' in msg:
                    self.set_global_weights(msg['global_weights'])
                self.evaluate_model(msg['round'])

            time.sleep(0.5)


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
