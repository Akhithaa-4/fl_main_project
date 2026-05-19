import socket
import json
import os
import numpy as np

# ---- SERVER STATE (for UI monitoring) ----
server_status     = "STOPPED"
connected_banks   = 0
current_round     = 0
last_aggregation  = "Not started"
latest_metrics = {
    "accuracy": None,
    "recall":   None,
    "auc":      None
}


class FederatedServer:
    def __init__(self, host='localhost', port=5000, num_clients=5):
        self.host        = host
        self.port        = port
        self.num_clients = num_clients

        self.server_socket = None
        self.client_sockets = {}

        self.round_num = 0
        self.global_weights = None
        self.training_history = []

        self.best_accuracy = 0.0
        self.best_recall   = 0.0
        self.best_auc      = 0.0

        # Early stopping tracker
        self.rounds_since_improvement = 0

    # ========================================================
    # SERVER STARTUP
    # ========================================================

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
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_clients)

        print(f"\n{'=' * 60}\nFEDERATED SERVER (True FedAvg)\n{'=' * 60}")
        print(f"Waiting for {self.num_clients} banks...")

        for bank_id in range(1, self.num_clients + 1):
            client_socket, _ = self.server_socket.accept()

            msg_data = b''
            while True:
                chunk = client_socket.recv(65536)
                if not chunk:
                    break
                msg_data += chunk
                if b'\n' in msg_data:
                    break

            msg = json.loads(msg_data.decode('utf-8').strip())

            bank_id = msg['bank_id']
            self.client_sockets[bank_id] = client_socket

            print(f"✓ Bank {bank_id} connected")

            self.send_message(bank_id, {'type': 'joined'})

        print("\n✓ All banks connected. Starting training...\n")

        global server_status, connected_banks
        server_status   = "RUNNING"
        connected_banks = self.num_clients

    # ========================================================
    # SEND / RECEIVE
    # ========================================================

    def send_message(self, client_id, message):
        try:
            msg = json.dumps(message, default=str)
            self.client_sockets[client_id].sendall(
                msg.encode('utf-8') + b'\n'
            )
            return True
        except Exception:
            return False

    def receive_message(self, client_id, timeout=None):
        try:
            if timeout:
                self.client_sockets[client_id].settimeout(timeout)

            data = b''
            while True:
                chunk = self.client_sockets[client_id].recv(65536 * 4)
                if not chunk:
                    return None
                data += chunk
                if b'\n' in data:
                    break

            return json.loads(data.decode('utf-8').strip())
        except Exception:
            return None

    def broadcast(self, message):
        for bank_id in range(1, self.num_clients + 1):
            self.send_message(bank_id, message)

    # ========================================================
    # FEDAVG AGGREGATION
    # ========================================================

    def aggregate_weights(self, all_updates, data_sizes):
        """True FedAvg: Weighted Average of Neural Net Parameters"""
        print("\n[Aggregation] Averaging Weights...")

        total_data = sum(data_sizes)

        ref_coefs      = all_updates[0]['coefs']
        ref_intercepts = all_updates[0]['intercepts']

        avg_coefs      = [np.zeros_like(np.array(c)) for c in ref_coefs]
        avg_intercepts = [np.zeros_like(np.array(i)) for i in ref_intercepts]

        for i, update in enumerate(all_updates):
            factor = data_sizes[i] / total_data

            for layer in range(len(avg_coefs)):
                avg_coefs[layer] += (
                    np.array(update['coefs'][layer]) * factor
                )
                avg_intercepts[layer] += (
                    np.array(update['intercepts'][layer]) * factor
                )

        return {
            'coefs':      [c.tolist() for c in avg_coefs],
            'intercepts': [i.tolist() for i in avg_intercepts]
        }

    # ========================================================
    # ROUND
    # ========================================================

    def run_round(self):
        global current_round, last_aggregation, latest_metrics

        self.round_num += 1
        print(f"\n{'=' * 60}\nROUND {self.round_num}\n{'=' * 60}")

        current_round    = self.round_num
        last_aggregation = "In progress"

        # 1. Broadcast global model
        print("[Step 1] Broadcasting Global Model...")
        self.broadcast({
            'type':           'start_round',
            'round':          self.round_num,
            'global_weights': self.global_weights
        })

        # 2. Collect local updates
        print("[Step 2] Collecting Local Updates...")
        updates = []
        sizes   = []

        for bank_id in range(1, self.num_clients + 1):
            msg = self.receive_message(bank_id, timeout=600)

            if msg and msg['type'] == 'local_update':
                updates.append(msg['weights'])
                sizes.append(msg['data_size'])

                print(f"  ✓ Bank {bank_id} update received")
                print(f"    → Data size: {msg['data_size']}")

                w0 = np.array(msg['weights']['coefs'][0])
                b0 = np.array(msg['weights']['intercepts'][0])

                print(f"    → Layer-1 weights shape: {w0.shape}")
                print(f"    → Weight sample        : {w0.flatten()[:3]}")
                print(f"    → Bias sample          : {b0[:3]}")
            else:
                print(f"  ✗ Bank {bank_id} failed")
                return False

        # 3. Aggregate
        self.global_weights = self.aggregate_weights(updates, sizes)
        print("  ✓ New Global Model created")

        gw0 = np.array(self.global_weights['coefs'][0])
        gb0 = np.array(self.global_weights['intercepts'][0])

        print("\n[Aggregation Result] Global Model Snapshot")
        print(f"  → Global Layer-1 weights shape: {gw0.shape}")
        print(f"  → Global weight sample        : {gw0.flatten()[:3]}")
        print(f"  → Global bias sample          : {gb0[:3]}")

        # 4. Evaluate
        print("\n[Step 4] Distributing for Evaluation...")
        self.broadcast({
            'type':           'request_metrics',
            'round':          self.round_num,
            'global_weights': self.global_weights
        })

        metrics = []
        for bank_id in range(1, self.num_clients + 1):
            msg = self.receive_message(bank_id)
            if msg and msg['type'] == 'metrics':
                metrics.append(msg['metrics'])
                print(
                    f"  ✓ Bank {bank_id}: "
                    f"Acc {msg['metrics']['accuracy']:.4f}"
                )

        # 5. Summary
        avg_acc = np.mean([m['accuracy']  for m in metrics])
        avg_prec = np.mean([m['precision'] for m in metrics])
        avg_rec = np.mean([m['recall']    for m in metrics])
        avg_f1  = np.mean([m['f1']        for m in metrics])
        avg_auc = np.mean([m['auc']       for m in metrics])

        latest_metrics["accuracy"] = avg_acc
        latest_metrics["recall"]   = avg_rec
        latest_metrics["auc"]      = avg_auc
        last_aggregation           = "Completed"

        print(
            f"\nROUND RESULT: "
            f"Accuracy {avg_acc:.4f}, "
            f"Precision {avg_prec:.4f}, "
            f"Recall {avg_rec:.4f}, "
            f"F1 {avg_f1:.4f}, "
            f"AUC {avg_auc:.4f}"
        )

        self.training_history.append({
            'round':     self.round_num,
            'accuracy':  avg_acc,
            'precision': avg_prec,
            'recall':    avg_rec,
            'f1':        avg_f1,
            'auc':       avg_auc,
            'metrics':   metrics
        })

        os.makedirs('models', exist_ok=True)

        # ----------------------------------------------------
        # Save best model by AUC with recall floor.
        # Recall is always ~0.80 because of threshold tuning,
        # so saving by recall picks random rounds. AUC measures
        # true discrimination ability and is the right metric
        # to optimize.
        # ----------------------------------------------------
        improved = avg_rec >= 0.78 and avg_auc > self.best_auc + 1e-4

        if improved:
            self.best_auc    = avg_auc
            self.best_recall = avg_rec
            self.rounds_since_improvement = 0

            with open('models/best_fedavg_model.json', 'w') as f:
                json.dump(self.global_weights, f)

            print(
                f"  ★ Best FedAvg Model Saved "
                f"(AUC={avg_auc:.4f}, Recall={avg_rec:.4f})"
            )
        else:
            self.rounds_since_improvement += 1
            print(
                f"  No AUC improvement "
                f"({self.rounds_since_improvement} rounds since best "
                f"= {self.best_auc:.4f})"
            )

        return True

    # ========================================================
    # MAIN LOOP WITH EARLY STOPPING
    # ========================================================

    def run(self, rounds=80, patience=10):
        """
        rounds   : maximum number of rounds to run
        patience : stop early if AUC doesn't improve for this many rounds
        """

        for r in range(rounds):
            if not self.run_round():
                break

            if self.rounds_since_improvement >= patience:
                print("\n" + "=" * 60)
                print(
                    f"EARLY STOPPING: No AUC improvement for "
                    f"{patience} rounds."
                )
                print(f"Best AUC achieved: {self.best_auc:.4f}")
                print("=" * 60)
                break

        # Save history
        with open('fedavg_results.json', 'w') as f:
            json.dump(
                {'history': self.training_history},
                f,
                indent=2
            )

        print(f"\n✓ Training history saved to fedavg_results.json")
        print(f"✓ Best model saved to models/best_fedavg_model.json")

    def close(self):
        for s in self.client_sockets.values():
            s.close()
        if self.server_socket:
            self.server_socket.close()


if __name__ == "__main__":
    server = FederatedServer()
    try:
        server.start_server()
        server.run(rounds=80, patience=10)
    finally:
        server.close()
        