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
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

class BankClient:
    def __init__(self, bank_id, dataset_path, label_column='fraud_bool',
                 server_host='localhost', server_port=5000):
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

        # Neural Network Model (MLP)
        self.local_model = MLPClassifier(

        hidden_layer_sizes=(256, 128, 64),

        activation='relu',

        solver='adam',

        alpha=0.001,

        batch_size=512,

        learning_rate='adaptive',

        learning_rate_init=0.001,

        max_iter=10,

        random_state=42,

        warm_start=True,

        verbose=False
    )
    def preprocess_csv(self, filepath):

        df = pd.read_csv(filepath)

        # SAME sampling as centralized
        df = df.groupby(
            "fraud_bool",
            group_keys=False
        ).apply(
            lambda x: x.sample(
                frac=0.15,
                random_state=42
            )
        )

        y = df[self.label_column].values

        X_df = df.drop(
            columns=[self.label_column]
        )

        # SAME encoding as centralized
        X_df = pd.get_dummies(
            X_df,
            drop_first=True
        )

        # --------------------------------------------------
        # GLOBAL FEATURE ALIGNMENT
        # --------------------------------------------------

        GLOBAL_FEATURES = [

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

        # Add missing columns
        for col in GLOBAL_FEATURES:

            if col not in X_df.columns:

                X_df[col] = 0

        # Keep exact order
        X_df = X_df[GLOBAL_FEATURES]

        X = X_df.astype(np.float32).values

        return X, y

    def load_data(self):

        print(f"\n{'='*60}")
        print(f"BANK {self.bank_id}: Loading Variant Dataset")
        print(f"{'='*60}")

        try:

            df = pd.read_csv(self.dataset_path)

            
            print(f"Loaded: {len(df)} rows")

            print(
                f"Fraud rate: "
                f"{df['fraud_bool'].mean():.6f}"
            )

            X, y = self.preprocess_csv(
                self.dataset_path
            )

            from sklearn.model_selection import train_test_split

            self.X_train, self.X_val, \
            self.y_train, self.y_val = train_test_split(
                X,
                y,
                test_size=0.25,
                stratify=y,
                random_state=42
            )

            self.scaler.fit(self.X_train)
            import joblib

            if self.bank_id == 1:

                joblib.dump(
                    self.scaler,
                    "fedavg_production_scaler.pkl"
                )

                print(
                    "✓ Production scaler saved"
                )

            print(
                f"Train: {len(self.X_train)}"
            )

            print(
                f"Validation: {len(self.X_val)}"
            )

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

        print(
            f"\n[Bank {self.bank_id}] "
            f"Training local Neural Network..."
        )

        X_train_scaled = self.scaler.transform(
            self.X_train
        )

        classes = np.unique(
            self.y_train
        )

        sample_weights = compute_sample_weight(

            class_weight='balanced',

            y=self.y_train
        )

        self.local_model.partial_fit(

            X_train_scaled,

            self.y_train,

            classes=classes,

            sample_weight=sample_weights
        )

        acc = self.local_model.score(

            X_train_scaled,

            self.y_train
        )

        print(
            f" ✓ Training finished. "
            f"Local Accuracy: {acc:.4f}"
        )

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

        print(
            f"\n[Bank {self.bank_id}] "
            f"Evaluating on local validation set..."
        )

        X_val_scaled = self.scaler.transform(
            self.X_val
        )

        y_proba = self.local_model.predict_proba(
            X_val_scaled
        )[:, 1]

        from sklearn.metrics import precision_recall_curve

        precision_curve, recall_curve, thresholds = (

            precision_recall_curve(
                self.y_val,
                y_proba
            )
        )

        precision_curve = precision_curve[:-1]
        recall_curve = recall_curve[:-1]

        valid_idxs = np.where(
            recall_curve >= 0.80
        )[0]

        if len(valid_idxs) > 0:

            best_idx = valid_idxs[
                np.argmax(
                    precision_curve[valid_idxs]
                )
            ]

            threshold = thresholds[best_idx]

        else:

            threshold = 0.5

        y_pred = (
            y_proba >= threshold
        ).astype(int)

        metrics = {

            "accuracy": accuracy_score(
                self.y_val,
                y_pred
            ),

            "precision": precision_score(
                self.y_val,
                y_pred,
                zero_division=0
            ),

            "recall": recall_score(
                self.y_val,
                y_pred,
                zero_division=0
            ),

            "f1": f1_score(
                self.y_val,
                y_pred,
                zero_division=0
            ),

            "auc": roc_auc_score(
                self.y_val,
                y_proba
            )
        }

        print(
            f" Accuracy : "
            f"{metrics['accuracy']:.4f}"
        )

        print(
            f" Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f" Recall   : "
            f"{metrics['recall']:.4f}"
        )

        print(
            f" F1-score : "
            f"{metrics['f1']:.4f}"
        )

        print(
            f" ROC-AUC  : "
            f"{metrics['auc']:.4f}"
        )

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

    


if __name__ == "__main__":

    if len(sys.argv) < 3:

        print(
            "Usage:\n"
            "python bank_client.py "
            "[bank_id] [dataset_path]"
        )

        sys.exit()

    bank_id = int(sys.argv[1])

    dataset_path = sys.argv[2]

    client = BankClient(
        bank_id,
        dataset_path
    )

    if client.load_data() and client.connect_to_server():

        try:

            client.run()

        except KeyboardInterrupt:

            print("\nStopped.")

        finally:

            if client.socket:
                client.socket.close()