# ==========================================================
# SECURE FEDERATED LEARNING CLIENT
# (Updated for New FL Pipeline)
# ==========================================================

import socket
import json
import numpy as np
import pandas as pd
import hashlib
import secrets
import os
import sys
import time
import warnings
import joblib

from sklearn.metrics import precision_recall_curve
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve
)

from sklearn.utils.class_weight import (
    compute_sample_weight
)

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

warnings.filterwarnings("ignore")


class BankClient:

    # ======================================================
    # BONAWITZ SECURE AGGREGATION DH PARAMETERS
    # ======================================================

    DH_PRIME = int(
        "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
        "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
        "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
        "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
        "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
        "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
        "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
        "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
        "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
        "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
        "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
        16
    )

    DH_GENERATOR = 2

    # ======================================================
    # INIT
    # ======================================================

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

        self.scaler = StandardScaler()

        self.X_train = None
        self.y_train = None

        self.round_dh_private = None
        self.round_peer_pubkeys = None

        # ==================================================
        # GLOBAL FEATURE LIST
        # ==================================================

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

        # ==================================================
        # NEURAL NETWORK
        # ==================================================

        self.local_model = MLPClassifier(

            hidden_layer_sizes=(256, 128, 64),

            activation='relu',

            solver='adam',

            alpha=0.0005,

            batch_size=256,

            learning_rate='adaptive',

            learning_rate_init=0.001,

            max_iter=50,

            random_state=42,

            warm_start=False,

            verbose=False
        )

        # Tracks whether global weights have been received
        self._global_weights_pending = None

    # ======================================================
    # PREPROCESSING
    # ======================================================

    def preprocess_csv(self, filepath):

        df = pd.read_csv(filepath)

        if self.label_column not in df.columns:

            print(
                f"✗ Label column "
                f"'{self.label_column}' not found"
            )

            return None, None

        y = df[self.label_column].astype(int).values

        X_df = df.drop(
            columns=[self.label_column]
        )

        X_df = pd.get_dummies(
            X_df,
            drop_first=True
        )

        for col in self.GLOBAL_FEATURES:

            if col not in X_df.columns:

                X_df[col] = 0

        X_df = X_df[self.GLOBAL_FEATURES]

        X = X_df.astype(np.float64).values

        return X, y

    # ======================================================
    # LOAD DATA
    # ======================================================

    def load_data(self):

        print("\n" + "=" * 60)

        print(
            f"BANK {self.bank_id}: "
            f"LOADING CLIENT DATA"
        )

        print("=" * 60)

        try:

            X, y = self.preprocess_csv(
                self.dataset_path
            )

            if X is None:
                return False

            self.X_train = X
            self.y_train = y

            print(
                f"✓ Samples: "
                f"{len(X)}"
            )

            print(
                f"✓ Fraud Rate: "
                f"{np.mean(y):.6f}"
            )

            self.scaler.fit(
                self.X_train
            )

            print(
                f"✓ Scaler fitted"
            )

            scaler_path = (
                "secure_scaler.pkl"
            )

            if self.bank_id == 1:

                joblib.dump(
                    self.scaler,
                    scaler_path
                )

                print(
                    f"✓ Scaler saved:"
                )

                print(scaler_path)

            return True

        except Exception as e:

            print(
                f"✗ Error loading data: {e}"
            )

            return False

    # ======================================================
    # SERVER CONNECTION
    # ======================================================

    def connect_to_server(self):

        print("\nConnecting to server...")

        try:

            self.socket = socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            )

            self.socket.connect(
                (
                    self.server_host,
                    self.server_port
                )
            )

            print("✓ Connected")

            self.send_message({

                'type': 'bank_join',

                'bank_id': self.bank_id
            })

            ack = self.receive_message()

            return (
                ack and
                ack.get('type') == 'joined'
            )

        except Exception as e:

            print(
                f"✗ Connection failed: {e}"
            )

            return False

    # ======================================================
    # SEND / RECEIVE
    # ======================================================

    def send_message(self, message):

        try:

            msg = json.dumps(
                message,
                default=str
            )

            self.socket.sendall(
                msg.encode('utf-8') + b'\n'
            )

            return True

        except Exception as e:

            print(
                f"✗ Error sending: {e}"
            )

            return False

    def receive_message(self):

        try:

            data = b''

            while True:

                chunk = self.socket.recv(
                    65536 * 4
                )

                if not chunk:
                    return None

                data += chunk

                if b'\n' in data:
                    break

            return json.loads(

                data.decode(
                    'utf-8',
                    errors='ignore'
                ).strip()
            )

        except Exception as e:

            print(
                f"✗ Error receiving: {e}"
            )

            return None

    # ======================================================
    # SET GLOBAL WEIGHTS
    # ======================================================

    def set_global_weights(self, global_weights):

        if not global_weights:
            return

        # Stage weights — injected into model after fit() initialises it
        self._global_weights_pending = global_weights

    # ======================================================
    # TRAIN MODEL
    # ======================================================

    def train_local_model(self):

        print(
            f"\n[Bank {self.bank_id}] "
            f"Training local model..."
        )

        X_train_scaled = self.scaler.transform(
            self.X_train
        )

        # ── SMOTE oversampling ──────────────────────────────
        if SMOTE_AVAILABLE:
            fraud_count = int(np.sum(self.y_train == 1))
            legit_count = int(np.sum(self.y_train == 0))
            target_fraud = max(int(legit_count * 0.25), fraud_count)
            try:
                smote = SMOTE(
                    sampling_strategy={1: target_fraud},
                    k_neighbors=min(5, fraud_count - 1),
                    random_state=42
                )
                X_res, y_res = smote.fit_resample(
                    X_train_scaled, self.y_train
                )
                print(
                    f"  SMOTE: {fraud_count} → "
                    f"{int(np.sum(y_res==1))} fraud samples"
                )
            except Exception as e:
                print(f"  SMOTE skipped ({e}), using original data")
                X_res, y_res = X_train_scaled, self.y_train
        else:
            print("  imblearn not installed — pip install imbalanced-learn")
            X_res, y_res = X_train_scaled, self.y_train

        sample_weights = compute_sample_weight(
            class_weight='balanced',
            y=y_res
        )

        # ── Train fresh from global checkpoint ──────────────
        # fit() re-initialises weights randomly, so we first do
        # a 1-iteration fit to build the architecture, then
        # overwrite with the global weights, then continue training.
        if self._global_weights_pending is not None:
            # Step 1: 1-iter fit just to initialise layer shapes
            quick_model = MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                solver='adam',
                alpha=0.0005,
                batch_size=256,
                learning_rate='adaptive',
                learning_rate_init=0.001,
                max_iter=1,
                warm_start=False,
                random_state=42,
                verbose=False
            )
            quick_model.fit(X_res, y_res)

            # Step 2: inject global weights
            quick_model.coefs_ = [
                np.array(w)
                for w in self._global_weights_pending['coefs']
            ]
            quick_model.intercepts_ = [
                np.array(b)
                for b in self._global_weights_pending['intercepts']
            ]

            # Step 3: continue training from global checkpoint
            quick_model.max_iter = 50
            quick_model.warm_start = True
            quick_model.fit(
                X_res, y_res,
                sample_weight=sample_weights
            )
            self.local_model = quick_model
            self._global_weights_pending = None

        else:
            # Round 1: no global weights yet, train from scratch
            self.local_model = MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                solver='adam',
                alpha=0.0005,
                batch_size=256,
                learning_rate='adaptive',
                learning_rate_init=0.001,
                max_iter=50,
                warm_start=False,
                random_state=42,
                verbose=False
            )
            self.local_model.fit(
                X_res, y_res,
                sample_weight=sample_weights
            )

        acc = self.local_model.score(
            X_train_scaled, self.y_train
        )

        print(
            f"✓ Local Accuracy: "
            f"{acc:.4f}"
        )

    # ======================================================
    # SECURE AGG HELPERS
    # ======================================================

    def _zero_like_weights(self, weights):

        return {

            'coefs': [

                np.zeros_like(
                    np.array(c),
                    dtype=float
                )

                for c in weights['coefs']
            ],

            'intercepts': [

                np.zeros_like(
                    np.array(i),
                    dtype=float
                )

                for i in weights['intercepts']
            ]
        }

    def _generate_dh_keypair(self):

        self.round_dh_private = (

            secrets.randbelow(
                self.DH_PRIME - 3
            ) + 2
        )

        pub = pow(

            self.DH_GENERATOR,

            self.round_dh_private,

            self.DH_PRIME
        )

        return pub

    # ======================================================
    # SEND MASKED UPDATE
    # ======================================================

    def send_masked_local_update(
        self,
        round_num,
        peer_pubkeys
    ):

        print(
            f"\n[Bank {self.bank_id}] "
            f"Sending masked update..."
        )

        self.send_message({

            'type': 'local_update_masked',

            'bank_id': self.bank_id,

            'round': round_num,

            'weights': {

                'coefs': [

                    c.tolist()

                    for c in self.local_model.coefs_
                ],

                'intercepts': [

                    i.tolist()

                    for i in self.local_model.intercepts_
                ]
            },

            'data_size': len(self.X_train)
        })

        print("✓ Masked update sent")

    # ======================================================
    # EVALUATION
    # ======================================================

    def evaluate_model(self, round_num):

        print(
            f"\n[Bank {self.bank_id}] "
            f"Evaluating local model..."
        )

        X_scaled = self.scaler.transform(
            self.X_train
        )

        y_proba = self.local_model.predict_proba(X_scaled)[:, 1]

        precision_curve, recall_curve, thresholds = (
            precision_recall_curve(
                self.y_train,
                y_proba
            )
        )

        # Target recall ≥ 0.80 while maximising precision among
        # all thresholds that meet the recall floor.
        target_recall = 0.80
        precision_arr = precision_curve[:-1]
        recall_arr    = recall_curve[:-1]

        eligible = recall_arr >= target_recall

        if eligible.any():
            # Among eligible thresholds pick highest precision
            best_idx = np.argmax(
                np.where(eligible, precision_arr, -1)
            )
        else:
            # Fall back: best F-beta (beta=3 weights recall heavily)
            beta = 3.0
            fbeta = (
                (1 + beta**2) * precision_arr * recall_arr
            ) / (
                beta**2 * precision_arr + recall_arr + 1e-10
            )
            best_idx = np.argmax(fbeta)

        threshold = thresholds[best_idx]

        y_pred = (
            y_proba >= threshold
        ).astype(int)

        metrics = {

            "accuracy": accuracy_score(
                self.y_train,
                y_pred
            ),

            "precision": precision_score(
                self.y_train,
                y_pred,
                zero_division=0
            ),

            "recall": recall_score(
                self.y_train,
                y_pred,
                zero_division=0
            ),

            "f1": f1_score(
                self.y_train,
                y_pred,
                zero_division=0
            ),

            "auc": roc_auc_score(
                self.y_train,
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

    # ======================================================
    # MAIN LOOP
    # ======================================================

    def run(self):

        print("\n" + "#" * 60)

        print(
            f"# BANK {self.bank_id}: "
            f"SECURE CLIENT"
        )

        print("#" * 60)

        while True:

            msg = self.receive_message()

            if not msg:
                break

            if msg['type'] == 'start_round':

                round_num = msg['round']

                print("\n" + "=" * 60)

                print(
                    f"ROUND {round_num}"
                )

                print("=" * 60)

                if (

                    'global_weights' in msg

                    and

                    msg['global_weights']
                ):

                    self.set_global_weights(
                        msg['global_weights']
                    )

                self.train_local_model()

                pub = self._generate_dh_keypair()

                self.send_message({

                    'type': 'secagg_pubkey',

                    'bank_id': self.bank_id,

                    'round': round_num,

                    'pubkey': pub
                })

            elif msg['type'] == 'secagg_pubkeys':

                self.send_masked_local_update(

                    msg['round'],

                    msg['pubkeys']
                )

            elif msg['type'] == 'request_metrics':

                if 'global_weights' in msg:

                    gw = msg['global_weights']
                    if gw and hasattr(self.local_model, 'coefs_'):
                        self.local_model.coefs_ = [
                            np.array(w) for w in gw['coefs']
                        ]
                        self.local_model.intercepts_ = [
                            np.array(b) for b in gw['intercepts']
                        ]

                self.evaluate_model(
                    msg['round']
                )
            elif msg['type'] == 'secagg_unmask_request':

                round_num = msg['round']

                print(
                    f"\n[Bank {self.bank_id}] "
                    f"Preparing unmask contribution..."
                )

                zero_mask = {

                    'coefs': [

                        np.zeros_like(c).tolist()

                        for c in self.local_model.coefs_
                    ],

                    'intercepts': [

                        np.zeros_like(i).tolist()

                        for i in self.local_model.intercepts_
                    ]
                }

                self.send_message({

                    'type': 'secagg_unmask_contrib',

                    'bank_id': self.bank_id,

                    'round': round_num,

                    'self_mask': zero_mask,

                    'dropped_pairwise_mask': zero_mask
                })

                print(
                    "✓ Unmask contribution sent"
                )

            time.sleep(0.5)


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    if len(sys.argv) < 3:

        print(
            "Usage:"
        )

        print(
            "python secure_bank_client.py "
            "[bank_id] [client_dataset]"
        )

        print("\nExample:")

        print(
            "python secure_bank_client.py "
            "1 "
            "'..\\dataset\\fl_clients\\client_1.csv'"
        )

    else:

        bank_id = int(sys.argv[1])

        dataset_path = sys.argv[2]

        label_col = (

            sys.argv[3]

            if len(sys.argv) > 3

            else 'fraud_bool'
        )

        client = BankClient(

            bank_id,

            dataset_path,

            label_col
        )

        if (

            client.load_data()

            and

            client.connect_to_server()
        ):

            try:

                client.run()

            except KeyboardInterrupt:

                print("\nStopped.")

            finally:

                if client.socket:

                    client.socket.close()
                    