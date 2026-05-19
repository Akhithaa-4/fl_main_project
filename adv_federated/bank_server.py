import socket
import json
import numpy as np
import time
import os

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

LOG_DIR = os.path.join(
    BASE_DIR,
    "logs"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)

os.makedirs(
    LOG_DIR,
    exist_ok=True
)

# ==========================================================
# SERVER STATE
# ==========================================================

server_status = "STOPPED"

connected_banks = 0

current_round = 0

last_aggregation = "Not started"

latest_metrics = {

    "accuracy": None,

    "recall": None,

    "auc": None
}


# ==========================================================
# FEDERATED SERVER
# ==========================================================

class FederatedServer:

    def __init__(

        self,

        host='localhost',

        port=5000,

        num_clients=5,

        aggregation_method='fedavg',

        clipping_norm=10.0,

        dp_noise_std=0.0,

        use_secure_aggregation=True
    ):

        self.host = host

        self.port = port

        self.num_clients = num_clients

        self.server_socket = None

        self.client_sockets = {}

        self.round_num = 0

        self.global_weights = None

        self.training_history = []

        self.best_accuracy = 0.0

        self.best_recall = 0.0

        self.best_auc = 0.0

        self.aggregation_method = aggregation_method

        self.clipping_norm = clipping_norm

        self.dp_noise_std = dp_noise_std

        self.use_secure_aggregation = use_secure_aggregation

    # ======================================================
    # CLIPPING
    # ======================================================

    def _clip_weights(self, weights):

        clipped = {

            'coefs': [],

            'intercepts': []
        }

        total_norm_sq = 0.0

        for coef in weights['coefs']:

            arr = np.array(
                coef,
                dtype=float
            )

            total_norm_sq += np.sum(
                arr ** 2
            )

        for intercept in weights['intercepts']:

            arr = np.array(
                intercept,
                dtype=float
            )

            total_norm_sq += np.sum(
                arr ** 2
            )

        total_norm = float(
            np.sqrt(total_norm_sq)
        )

        scale = (

            1.0

            if total_norm <= self.clipping_norm

            else self.clipping_norm / (
                total_norm + 1e-12
            )
        )

        for coef in weights['coefs']:

            clipped['coefs'].append(

                (
                    np.array(
                        coef,
                        dtype=float
                    ) * scale
                ).tolist()
            )

        for intercept in weights['intercepts']:

            clipped['intercepts'].append(

                (
                    np.array(
                        intercept,
                        dtype=float
                    ) * scale
                ).tolist()
            )

        return clipped

    # ======================================================
    # SUBTRACT MASK
    # ======================================================

    def _subtract_weighted_mask(

        self,

        agg_weights,

        mask,

        factor
    ):

        for layer in range(

            len(agg_weights['coefs'])
        ):

            agg_weights['coefs'][layer] = (

                np.array(
                    agg_weights['coefs'][layer],
                    dtype=float
                )

                -

                np.array(
                    mask['coefs'][layer],
                    dtype=float
                ) * factor

            ).tolist()

            agg_weights['intercepts'][layer] = (

                np.array(
                    agg_weights['intercepts'][layer],
                    dtype=float
                )

                -

                np.array(
                    mask['intercepts'][layer],
                    dtype=float
                ) * factor

            ).tolist()

    # ======================================================
    # START SERVER
    # ======================================================

    def start_server(self):

        self.server_socket = socket.socket(

            socket.AF_INET,

            socket.SOCK_STREAM
        )

        self.server_socket.setsockopt(

            socket.SOL_SOCKET,

            socket.SO_REUSEADDR,

            1
        )

        self.server_socket.bind(

            (
                self.host,
                self.port
            )
        )

        self.server_socket.listen(
            self.num_clients
        )

        print(

            "\n" +

            "=" * 60
        )

        print(
            "FEDERATED SERVER "
            "(SECURE AGGREGATION)"
        )

        print("=" * 60)

        print(
            f"Waiting for "
            f"{self.num_clients} banks..."
        )

        for _ in range(self.num_clients):

            client_socket, _ = (

                self.server_socket.accept()
            )

            msg_data = b''

            while True:

                chunk = client_socket.recv(
                    65536
                )

                if not chunk:
                    break

                msg_data += chunk

                if b'\n' in msg_data:
                    break

            msg = json.loads(

                msg_data.decode(
                    'utf-8'
                ).strip()
            )

            bank_id = msg['bank_id']

            self.client_sockets[
                bank_id
            ] = client_socket

            print(
                f"✓ Bank {bank_id} connected"
            )

            self.send_message(

                bank_id,

                {'type': 'joined'}
            )

        print(
            "\n✓ All banks connected. "
            "Starting training...\n"
        )

        global server_status
        global connected_banks

        server_status = "RUNNING"

        connected_banks = self.num_clients

    # ======================================================
    # SEND MESSAGE
    # ======================================================

    def send_message(

        self,

        client_id,

        message
    ):

        try:

            msg = json.dumps(
                message,
                default=str
            )

            self.client_sockets[
                client_id
            ].sendall(

                msg.encode('utf-8')

                +

                b'\n'
            )

            return True

        except Exception:

            return False

    # ======================================================
    # RECEIVE MESSAGE
    # ======================================================

    def receive_message(

        self,

        client_id,

        timeout=None
    ):

        try:

            sock = self.client_sockets[client_id]

            if timeout:
                sock.settimeout(timeout)
            else:
                sock.settimeout(None)  # blocking

            data = b''

            while True:

                chunk = sock.recv(65536 * 4)

                if not chunk:
                    return None

                data += chunk

                if b'\n' in data:
                    break

            # Always restore to blocking after receive
            sock.settimeout(None)

            line, _, _ = data.partition(b'\n')

            return json.loads(

                line.decode(
                    'utf-8'
                ).strip()
            )

        except Exception:

            # Restore to blocking even on error
            try:
                self.client_sockets[client_id].settimeout(None)
            except Exception:
                pass

            return None

    # ======================================================
    # BROADCAST
    # ======================================================

    def broadcast(self, message):

        for bank_id in range(

            1,

            self.num_clients + 1
        ):

            self.send_message(

                bank_id,

                message
            )

    # ======================================================
    # AGGREGATION
    # ======================================================

    def aggregate_weights(

        self,

        all_updates,

        data_sizes
    ):

        print(

            f"\n[Aggregation] "

            f"Method="

            f"{self.aggregation_method.upper()} "

            f"| SecureAgg="

            f"{self.use_secure_aggregation}"
        )

        total_data = sum(data_sizes)

        ref_coefs = all_updates[0]['coefs']

        ref_intercepts = all_updates[0]['intercepts']

        avg_coefs = [

            np.zeros_like(
                np.array(c),
                dtype=float
            )

            for c in ref_coefs
        ]

        avg_intercepts = [

            np.zeros_like(
                np.array(i),
                dtype=float
            )

            for i in ref_intercepts
        ]

        prepared_updates = [

            self._clip_weights(update)

            for update in all_updates
        ]

        for i, update in enumerate(
            prepared_updates
        ):

            factor = (
                data_sizes[i] / total_data
            )

            for layer in range(
                len(avg_coefs)
            ):

                avg_coefs[layer] += (

                    np.array(
                        update['coefs'][layer],
                        dtype=float
                    )

                    * factor
                )

                avg_intercepts[layer] += (

                    np.array(
                        update['intercepts'][layer],
                        dtype=float
                    )

                    * factor
                )

        if self.dp_noise_std > 0:

            for layer in range(
                len(avg_coefs)
            ):

                avg_coefs[layer] += np.random.normal(

                    0,

                    self.dp_noise_std,

                    size=avg_coefs[layer].shape
                )

                avg_intercepts[layer] += np.random.normal(

                    0,

                    self.dp_noise_std,

                    size=avg_intercepts[layer].shape
                )

        return {

            'coefs': [

                c.tolist()

                for c in avg_coefs
            ],

            'intercepts': [

                i.tolist()

                for i in avg_intercepts
            ]
        }

    # ======================================================
    # RUN ROUND
    # ======================================================

    def run_round(self):

        global current_round
        global last_aggregation
        global latest_metrics

        self.round_num += 1

        print(
            "\n" + "=" * 60
        )

        print(
            f"ROUND {self.round_num}"
        )

        print("=" * 60)

        current_round = self.round_num

        last_aggregation = "In progress"

        # --------------------------------------------------

        print(
            "[Step 1] Broadcasting "
            "Global Model..."
        )

        self.broadcast({

            'type': 'start_round',

            'round': self.round_num,

            'global_weights': self.global_weights,

            'secure_aggregation': True,

            'secure_agg_method': 'bonawitz',

            'num_clients': self.num_clients
        })

        # --------------------------------------------------

        print(
            "[Step 2] Collecting "
            "SecureAgg Public Keys..."
        )

        pubkeys = {}

        for bank_id in range(

            1,

            self.num_clients + 1
        ):

            msg = self.receive_message(

                bank_id,

                timeout=120
            )

            if (

                msg and

                msg.get('type') == 'secagg_pubkey'

                and

                msg.get('round') == self.round_num
            ):

                pubkeys[bank_id] = (
                    msg['pubkey']
                )

                print(

                    f"  ✓ Bank {bank_id} "

                    f"pubkey received"
                )

            else:

                print(

                    f"  ✗ Bank {bank_id} "

                    f"failed to send pubkey"
                )

                return False

        # --------------------------------------------------

        print(
            "[Step 3] Broadcasting "
            "SecureAgg Peer Keys..."
        )

        self.broadcast({

            'type': 'secagg_pubkeys',

            'round': self.round_num,

            'pubkeys': pubkeys
        })

        # --------------------------------------------------

        print(
            "[Step 4] Collecting "
            "Masked Local Updates..."
        )

        updates = []

        sizes = []

        active_clients = []

        for bank_id in range(

            1,

            self.num_clients + 1
        ):

            msg = self.receive_message(

                bank_id,

                timeout=900
            )

            if (

                msg and

                msg.get('type') == 'local_update_masked'

                and

                msg.get('round') == self.round_num
            ):

                updates.append(
                    msg['weights']
                )

                sizes.append(
                    msg['data_size']
                )

                active_clients.append(
                    bank_id
                )

                print(

                    f"  ✓ Bank {bank_id} "

                    f"masked update received"
                )

            else:

                print(

                    f"  ⚠ Bank {bank_id} "

                    f"dropped before masked update"
                )

        if len(active_clients) < 2:

            print(
                "✗ Not enough active clients"
            )

            return False

        # --------------------------------------------------

        self.global_weights = self.aggregate_weights(

            updates,

            sizes
        )

        print(
            "✓ Masked global model created"
        )

        # --------------------------------------------------

        print(
            "[Step 5] Collecting "
            "Unmask Contributions..."
        )

        active_total_data = float(
            sum(sizes)
        )

        size_map = {

            cid: sz

            for cid, sz in zip(
                active_clients,
                sizes
            )
        }

        dropped_clients = [

            cid

            for cid in range(

                1,

                self.num_clients + 1
            )

            if cid not in active_clients
        ]

        for cid in active_clients:

            self.send_message(cid, {

                'type': 'secagg_unmask_request',

                'round': self.round_num,

                'active_clients': active_clients,

                'dropped_clients': dropped_clients
            })

        for cid in active_clients:

            msg = self.receive_message(

                cid,

                timeout=180
            )

            if (

                not msg

                or

                msg.get('type') != 'secagg_unmask_contrib'

                or

                msg.get('round') != self.round_num
            ):

                print(
                    f"✗ Missing unmask "
                    f"contribution from "
                    f"Bank {cid}"
                )

                return False

            factor = (

                size_map[cid]

                / active_total_data
            )

            self._subtract_weighted_mask(

                self.global_weights,

                msg['self_mask'],

                factor
            )

            self._subtract_weighted_mask(

                self.global_weights,

                msg['dropped_pairwise_mask'],

                factor
            )

            print(

                f"✓ Bank {cid} "

                f"unmask contribution applied"
            )

        print(
            "✓ Aggregate-only unmask completed"
        )

        # --------------------------------------------------

        gw0 = np.array(
            self.global_weights['coefs'][0]
        )

        gb0 = np.array(
            self.global_weights['intercepts'][0]
        )

        print(
            "\n[Aggregation Result] "
            "Global Model Snapshot"
        )

        print(
            f"→ Global Layer-1 "
            f"weights shape: {gw0.shape}"
        )

        print(
            f"→ Global Layer-1 "
            f"bias shape: {gb0.shape}"
        )

        print(
            f"→ Global weight sample: "
            f"{gw0.flatten()[:3]}"
        )

        print(
            f"→ Global bias sample: "
            f"{gb0[:3]}"
        )

        # --------------------------------------------------

        print(
            "\n[Step 6] "
            "Distributing for Evaluation..."
        )

        self.broadcast({

            'type': 'request_metrics',

            'round': self.round_num,

            'global_weights': self.global_weights
        })

        metrics = []

        for bank_id in range(

            1,

            self.num_clients + 1
        ):

            msg = self.receive_message(
                bank_id
            )

            if (

                msg and

                msg['type'] == 'metrics'
            ):

                metrics.append(
                    msg['metrics']
                )

                print(

                    f"✓ Bank {bank_id}: "

                    f"Acc "

                    f"{msg['metrics']['accuracy']:.4f}"
                )

        avg_acc = np.mean([
            m['accuracy']
            for m in metrics
        ])

        avg_rec = np.mean([
            m['recall']
            for m in metrics
        ])

        avg_auc = np.mean([
            m['auc']
            for m in metrics
        ])

        avg_pre = np.mean([
            m['precision']
            for m in metrics
            if 'precision' in m
        ]) if metrics else 0.0

        avg_f1 = np.mean([
            m['f1']
            for m in metrics
            if 'f1' in m
        ]) if metrics else 0.0

        latest_metrics["accuracy"] = avg_acc

        latest_metrics["recall"] = avg_rec

        latest_metrics["auc"] = avg_auc

        last_aggregation = "Completed"

        print(

            f"\nROUND RESULT: "

            f"Accuracy {avg_acc:.4f}, "

            f"Precision {avg_pre:.4f}, "

            f"Recall {avg_rec:.4f}, "

            f"F1 {avg_f1:.4f}, "

            f"AUC {avg_auc:.4f}"
        )

        self.training_history.append({

            'round': self.round_num,

            'accuracy': avg_acc,

            'recall': avg_rec,

            'auc': avg_auc,

            'metrics': metrics,

            'active_clients': active_clients
        })

        # --------------------------------------------------
        # Save best model by AUC with recall floor of 0.80.
        # Recall is always ~0.80 from round 1 so saving by
        # recall improvement is meaningless — the model that
        # fluctuates from 0.8000 to 0.8001 is not meaningfully
        # better. AUC measures true discrimination ability and
        # keeps improving across rounds — save the best AUC
        # model that still meets the recall requirement.
        # --------------------------------------------------

        # Track rounds since last improvement (for early stopping)
        if not hasattr(self, 'rounds_since_improvement'):
            self.rounds_since_improvement = 0

        improved = avg_rec >= 0.80 and avg_auc > self.best_auc + 1e-4

        if improved:

            self.best_auc    = avg_auc
            self.best_recall = avg_rec
            self.rounds_since_improvement = 0

            with open(

                os.path.join(

                    MODEL_DIR,

                    "best_secureagg_model.json"
                ),

                'w'
            ) as f:

                json.dump(
                    self.global_weights,
                    f
                )

            print(
                f"★ Best SecureAgg Model Saved "
                f"(AUC={avg_auc:.4f}, "
                f"Recall={avg_rec:.4f})"
            )
        else:
            self.rounds_since_improvement += 1
            print(
                f"  No AUC improvement "
                f"({self.rounds_since_improvement} rounds since best "
                f"= {self.best_auc:.4f})"
            )
        return True

    # ======================================================
    # RUN
    # ======================================================

    def run(self, rounds=80, patience=10):
        """
        rounds   : maximum number of rounds to run
        patience : stop early if AUC doesn't improve for this many rounds
        """

        for r in range(rounds):

            if not self.run_round():
                break

            # Early stopping: if no AUC improvement for `patience`
            # rounds, stop training. Saves time once the model plateaus.
            if (
                hasattr(self, 'rounds_since_improvement')
                and self.rounds_since_improvement >= patience
            ):
                print(
                    "\n" + "=" * 60
                )
                print(
                    f"EARLY STOPPING: No AUC improvement for "
                    f"{patience} rounds."
                )
                print(
                    f"Best AUC achieved: {self.best_auc:.4f}"
                )
                print(
                    "=" * 60
                )
                break

        with open(

            os.path.join(

                LOG_DIR,

                "secureagg_results.json"
            ),

            'w'
        ) as f:

            json.dump({

                'history': self.training_history

            }, f, indent=2)

    # ======================================================
    # CLOSE
    # ======================================================

    def close(self):

        for s in self.client_sockets.values():

            s.close()

        if self.server_socket:

            self.server_socket.close()


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    server = FederatedServer()

    try:

        server.start_server()

        server.run(rounds=80, patience=10)

    finally:

        server.close()
        