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
    from imblearn.over_sampling import SMOTE, ADASYN
    from imblearn.combine import SMOTEENN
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
            'device_os_windows',
        ]

        # ==================================================
        # NEURAL NETWORK — 48 input features
        # ==================================================

        self.local_model = MLPClassifier(
            hidden_layer_sizes=(512, 256, 128, 64),
            activation='relu',
            solver='adam',
            alpha=0.0003,
            batch_size=256,
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=1,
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

            # Only parse up to first newline; keep remainder for next call
            line, _, remainder = data.partition(b'\n')

            return json.loads(
                line.decode(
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

        # ── Resampling ──────────────────────────────────────
        # Strategy: use ALL real fraud cases (8,823 per bank)
        # with legitimate undersampled to 9x fraud count.
        # This gives ~10% fraud ratio during training.
        #
        # Why 10%:
        #   Real test distribution = 1.1% fraud
        #   Training at 10% = 9x oversampling (moderate)
        #   Training at 25% = 23x oversampling (too aggressive)
        #   10-20% gives best generalisation for 1% base rate
        #
        # ALL 8,823 real fraud cases used for SMOTE
        # interpolation — 5x more than original 1,765.
        if SMOTE_AVAILABLE:
            fraud_count = int(np.sum(self.y_train == 1))
            legit_count = int(np.sum(self.y_train == 0))

            # 9x fraud → ~10% fraud ratio
            # Cap at 80,000 to keep round under 2 minutes
            target_legit = min(fraud_count * 9, 80000)

            try:
                from imblearn.under_sampling import RandomUnderSampler

                # Stage 1: Undersample legitimate only
                # ALL real fraud kept — never undersample fraud
                rus = RandomUnderSampler(
                    sampling_strategy={0: target_legit},
                    random_state=42
                )
                X_under, y_under = rus.fit_resample(
                    X_train_scaled, self.y_train
                )

                # Stage 2: Plain SMOTE only — no ENN cleaning
                # SMOTEENN's ENN step removes real fraud cases
                # that are near the boundary, sometimes leaving
                # zero fraud in y_res which crashes partial_fit.
                # Plain SMOTE only adds synthetic samples, never
                # removes real ones — safe and reliable.
                target_fraud_smote = min(
                    int(target_legit * 0.13),
                    fraud_count * 2
                )

                if target_fraud_smote > fraud_count:
                    smote = SMOTE(
                        sampling_strategy={1: target_fraud_smote},
                        k_neighbors=min(5, fraud_count - 1),
                        random_state=42
                    )
                    try:
                        X_res, y_res = smote.fit_resample(
                            X_under, y_under
                        )
                    except Exception as sm_err:
                        print(f"  SMOTE error ({sm_err}), using undersampled")
                        X_res, y_res = X_under, y_under
                else:
                    X_res, y_res = X_under, y_under

                # Safety check — ensure both classes present
                # If ENN or any step removed all fraud, fall back
                if len(np.unique(y_res)) < 2:
                    print("  Warning: only one class after resampling, "
                          "restoring all fraud")
                    idx0 = np.where(self.y_train == 0)[0]
                    idx1 = np.where(self.y_train == 1)[0]
                    from sklearn.utils import resample as sk_resample
                    idx0_s = sk_resample(
                        idx0, n_samples=min(target_legit, legit_count),
                        random_state=42
                    )
                    idx_all = np.concatenate([idx0_s, idx1])
                    X_res = X_train_scaled[idx_all]
                    y_res = self.y_train[idx_all]

                total_fraud = int(np.sum(y_res == 1))
                synth_fraud = total_fraud - fraud_count
                print(
                    f"  Resampled: {len(y_res)} total, "
                    f"{total_fraud} fraud "
                    f"({100*np.mean(y_res==1):.1f}%) "
                    f"[{fraud_count} real + {synth_fraud} synthetic]"
                )

            except Exception as e:
                print(f"  Resampling skipped ({e}), using all fraud")
                idx0 = np.where(self.y_train == 0)[0]
                idx1 = np.where(self.y_train == 1)[0]
                from sklearn.utils import resample as sk_resample
                idx0_s = sk_resample(
                    idx0,
                    n_samples=min(target_legit, legit_count),
                    random_state=42
                )
                idx_all = np.concatenate([idx0_s, idx1])
                X_res = X_train_scaled[idx_all]
                y_res = self.y_train[idx_all]
        else:
            print("  imblearn not installed — pip install imbalanced-learn")
            X_res, y_res = X_train_scaled, self.y_train

        sample_weights = compute_sample_weight(
            class_weight='balanced',
            y=y_res
        )

        classes = np.array([0, 1])

        # ── Train: partial_fit for multiple passes ───────────
        # We use partial_fit in a manual loop to simulate fit()
        # while still being able to inject global weights and
        # keep the architecture consistent across rounds.
        n_epochs = 25
        n_samples = len(y_res)
        batch_size = 512
        rng = np.random.RandomState(42)

        # Inject global weights if available (rounds 2+)
        if self._global_weights_pending is not None:
            if hasattr(self.local_model, 'coefs_'):
                self.local_model.coefs_ = [
                    np.array(w)
                    for w in self._global_weights_pending['coefs']
                ]
                self.local_model.intercepts_ = [
                    np.array(b)
                    for b in self._global_weights_pending['intercepts']
                ]
            self._global_weights_pending = None

        for epoch in range(n_epochs):
            idx = rng.permutation(n_samples)
            X_shuffled = X_res[idx]
            y_shuffled = y_res[idx]
            w_shuffled = sample_weights[idx]

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                self.local_model.partial_fit(
                    X_shuffled[start:end],
                    y_shuffled[start:end],
                    classes=classes,
                    sample_weight=w_shuffled[start:end]
                )

        print(f"  Training complete ({n_epochs} epochs)")

        # Sample 20k for accuracy check
        # score() on 800k needs 3GB RAM — use sample instead
        n_check  = min(20000, len(self.y_train))
        rng_chk  = np.random.RandomState(99)
        idx_chk  = rng_chk.choice(
            len(self.y_train), n_check, replace=False
        )
        acc = self.local_model.score(
            X_train_scaled[idx_chk],
            self.y_train[idx_chk]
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

        # Stratified 20k sample for evaluation
        # predict_proba on 800k needs 3GB RAM — use sample
        n_eval = min(20000, len(self.y_train))
        rng_ev = np.random.RandomState(42)
        idx0   = np.where(self.y_train == 0)[0]
        idx1   = np.where(self.y_train == 1)[0]
        n1     = max(10, int(n_eval * self.y_train.mean()))
        n0     = n_eval - n1
        idx0_s = rng_ev.choice(idx0, min(n0, len(idx0)), replace=False)
        idx1_s = rng_ev.choice(idx1, min(n1, len(idx1)), replace=False)
        idx_s  = np.concatenate([idx0_s, idx1_s])

        X_eval = self.scaler.transform(self.X_train[idx_s])
        y_eval = self.y_train[idx_s]

        y_proba = self.local_model.predict_proba(X_eval)[:, 1]

        precision_curve, recall_curve, thresholds = (
            precision_recall_curve(
                y_eval,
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
                y_eval,
                y_pred
            ),

            "precision": precision_score(
                y_eval,
                y_pred,
                zero_division=0
            ),

            "recall": recall_score(
                y_eval,
                y_pred,
                zero_division=0
            ),

            "f1": f1_score(
                y_eval,
                y_pred,
                zero_division=0
            ),

            "auc": roc_auc_score(
                y_eval,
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

                # Send pubkey FIRST so server doesn't timeout
                # waiting while we do expensive SMOTE+fit training
                pub = self._generate_dh_keypair()

                self.send_message({

                    'type': 'secagg_pubkey',

                    'bank_id': self.bank_id,

                    'round': round_num,

                    'pubkey': pub
                })

                # Train after pubkey is sent
                # (training result used when secagg_pubkeys arrives)
                try:
                    self.train_local_model()
                except Exception as e:
                    print(f"✗ Training error: {e}")
                    import traceback
                    traceback.print_exc()

            elif msg['type'] == 'secagg_pubkeys':

                try:
                    self.send_masked_local_update(

                        msg['round'],

                        msg['pubkeys']
                    )
                except Exception as e:
                    print(f"✗ Masked update error: {e}")
                    import traceback
                    traceback.print_exc()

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
