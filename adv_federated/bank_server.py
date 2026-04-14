import socket
import json
import numpy as np
import time
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
# ---- SERVER STATE (for UI monitoring) ----
server_status = "STOPPED"
connected_banks = 0
current_round = 0
last_aggregation = "Not started"
latest_metrics = {
    "accuracy": None,
    "recall": None,
    "auc": None
}


class FederatedServer:
    def __init__(self, host='localhost', port=5000, num_clients=5,
                 aggregation_method='fedavg', clipping_norm=10.0,
                 dp_noise_std=0.0, use_secure_aggregation=True):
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
        self.aggregation_method = aggregation_method
        self.clipping_norm = clipping_norm
        self.dp_noise_std = dp_noise_std
        self.use_secure_aggregation = use_secure_aggregation

    def _clip_weights(self, weights):
        clipped = {'coefs': [], 'intercepts': []}
        total_norm_sq = 0.0

        for coef in weights['coefs']:
            arr = np.array(coef, dtype=float)
            total_norm_sq += np.sum(arr ** 2)
        for intercept in weights['intercepts']:
            arr = np.array(intercept, dtype=float)
            total_norm_sq += np.sum(arr ** 2)

        total_norm = float(np.sqrt(total_norm_sq))
        scale = 1.0 if total_norm <= self.clipping_norm else self.clipping_norm / (total_norm + 1e-12)

        for coef in weights['coefs']:
            clipped['coefs'].append((np.array(coef, dtype=float) * scale).tolist())
        for intercept in weights['intercepts']:
            clipped['intercepts'].append((np.array(intercept, dtype=float) * scale).tolist())

        return clipped

    def _initialize_zeros(self, ref_weights):
        return {
            'coefs': [np.zeros_like(np.array(c), dtype=float) for c in ref_weights['coefs']],
            'intercepts': [np.zeros_like(np.array(i), dtype=float) for i in ref_weights['intercepts']]
        }

    def _subtract_weighted_mask(self, agg_weights, mask, factor):
        for layer in range(len(agg_weights['coefs'])):
            agg_weights['coefs'][layer] = (
                np.array(agg_weights['coefs'][layer], dtype=float) -
                np.array(mask['coefs'][layer], dtype=float) * factor
            ).tolist()
            agg_weights['intercepts'][layer] = (
                np.array(agg_weights['intercepts'][layer], dtype=float) -
                np.array(mask['intercepts'][layer], dtype=float) * factor
            ).tolist()

    def start_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_clients)

        print(f"\n{'='*60}\nFEDERATED SERVER (Bonawitz-style SecureAgg)\n{'='*60}")
        print(f"Waiting for {self.num_clients} banks...")

        for i in range(self.num_clients):
            client_socket, _ = self.server_socket.accept()
            self.client_sockets[i] = client_socket
            print(f"✓ Bank {i} connected")

            msg = self.receive_message(i)
            if msg and msg.get('type') == 'bank_join':
                self.send_message(i, {'type': 'joined'})

        print("\n✓ All banks connected. Starting training...\n")
        global server_status, connected_banks
        server_status = "RUNNING"
        connected_banks = self.num_clients

    def send_message(self, client_id, message):
        try:
            msg = json.dumps(message, default=str)
            self.client_sockets[client_id].sendall(msg.encode('utf-8') + b'\n')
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
        for i in range(self.num_clients):
            self.send_message(i, message)

    def aggregate_weights(self, all_updates, data_sizes):
        """Advanced aggregation over masked updates (later unmasked at aggregate level)."""
        print(f"\n[Aggregation] Method={self.aggregation_method.upper()} | SecureAgg={self.use_secure_aggregation}")

        total_data = sum(data_sizes)
        ref_coefs = all_updates[0]['coefs']
        ref_intercepts = all_updates[0]['intercepts']

        avg_coefs = [np.zeros_like(np.array(c), dtype=float) for c in ref_coefs]
        avg_intercepts = [np.zeros_like(np.array(i), dtype=float) for i in ref_intercepts]

        prepared_updates = [self._clip_weights(update) for update in all_updates]

        if self.aggregation_method == 'trimmed_mean' and len(prepared_updates) > 2:
            trim_k = max(1, int(0.1 * len(prepared_updates)))
            for layer in range(len(avg_coefs)):
                stacked_c = np.stack([np.array(u['coefs'][layer], dtype=float) for u in prepared_updates], axis=0)
                stacked_i = np.stack([np.array(u['intercepts'][layer], dtype=float) for u in prepared_updates], axis=0)
                sorted_c = np.sort(stacked_c, axis=0)
                sorted_i = np.sort(stacked_i, axis=0)
                avg_coefs[layer] = np.mean(sorted_c[trim_k:-trim_k], axis=0)
                avg_intercepts[layer] = np.mean(sorted_i[trim_k:-trim_k], axis=0)
        else:
            for i, update in enumerate(prepared_updates):
                factor = data_sizes[i] / total_data
                for layer in range(len(avg_coefs)):
                    avg_coefs[layer] += np.array(update['coefs'][layer], dtype=float) * factor
                    avg_intercepts[layer] += np.array(update['intercepts'][layer], dtype=float) * factor

        if self.dp_noise_std > 0:
            for layer in range(len(avg_coefs)):
                avg_coefs[layer] += np.random.normal(0, self.dp_noise_std, size=avg_coefs[layer].shape)
                avg_intercepts[layer] += np.random.normal(0, self.dp_noise_std, size=avg_intercepts[layer].shape)

        return {
            'coefs': [c.tolist() for c in avg_coefs],
            'intercepts': [i.tolist() for i in avg_intercepts]
        }

    def run_round(self):
        global current_round, last_aggregation, latest_metrics

        self.round_num += 1
        print(f"\n{'='*60}\nROUND {self.round_num}\n{'='*60}")

        current_round = self.round_num
        last_aggregation = "In progress"

        print("[Step 1] Broadcasting Global Model...")
        self.broadcast({
            'type': 'start_round',
            'round': self.round_num,
            'global_weights': self.global_weights,
            'secure_aggregation': self.use_secure_aggregation,
            'secure_agg_method': 'bonawitz',
            'num_clients': self.num_clients
        })

        # Step 2: Collect public keys
        print("[Step 2] Collecting SecureAgg Public Keys...")
        pubkeys = {}
        for i in range(self.num_clients):
            msg = self.receive_message(i, timeout=120)
            if msg and msg.get('type') == 'secagg_pubkey' and msg.get('round') == self.round_num:
                pubkeys[i] = msg['pubkey']
                print(f"  ✓ Bank {i} pubkey received")
            else:
                print(f"  ✗ Bank {i} failed to send pubkey")
                return False

        print("[Step 3] Broadcasting SecureAgg Peer Keys...")
        self.broadcast({
            'type': 'secagg_pubkeys',
            'round': self.round_num,
            'pubkeys': pubkeys
        })

        # Step 4: Collect masked updates (active clients)
        print("[Step 4] Collecting Masked Local Updates...")
        updates = []
        sizes = []
        active_clients = []

        for i in range(self.num_clients):
            msg = self.receive_message(i, timeout=300)
            if msg and msg.get('type') == 'local_update_masked' and msg.get('round') == self.round_num:
                updates.append(msg['weights'])
                sizes.append(msg['data_size'])
                active_clients.append(i)
                print(f"  ✓ Bank {i} masked update received")
            else:
                print(f"  ⚠ Bank {i} dropped before masked update")

        if len(active_clients) < 2:
            print("  ✗ Not enough active clients for secure aggregation")
            return False

        # Step 5: Aggregate masked model
        self.global_weights = self.aggregate_weights(updates, sizes)
        print("  ✓ Masked global model created")

        # Step 6: Aggregate-only unmask assistance from active clients
        print("[Step 5] Collecting unmask contributions from active clients...")
        active_total_data = float(sum(sizes))
        size_map = {cid: sz for cid, sz in zip(active_clients, sizes)}
        dropped_clients = [cid for cid in range(self.num_clients) if cid not in active_clients]

        for cid in active_clients:
            self.send_message(cid, {
                'type': 'secagg_unmask_request',
                'round': self.round_num,
                'active_clients': active_clients,
                'dropped_clients': dropped_clients
            })

        for cid in active_clients:
            msg = self.receive_message(cid, timeout=180)
            if not msg or msg.get('type') != 'secagg_unmask_contrib' or msg.get('round') != self.round_num:
                print(f"  ✗ Missing unmask contribution from Bank {cid}")
                return False

            factor = size_map[cid] / active_total_data
            self._subtract_weighted_mask(self.global_weights, msg['self_mask'], factor)
            self._subtract_weighted_mask(self.global_weights, msg['dropped_pairwise_mask'], factor)
            print(f"  ✓ Bank {cid} unmask contribution applied")

        print("  ✓ Aggregate-only unmask completed")

        gw0 = np.array(self.global_weights['coefs'][0])
        gb0 = np.array(self.global_weights['intercepts'][0])
        print("\n[Aggregation Result] Global Model Snapshot")
        print(f"  → Global Layer-1 weights shape: {gw0.shape}")
        print(f"  → Global Layer-1 bias shape   : {gb0.shape}")
        print(f"  → Global weight sample       : {gw0.flatten()[:3]}")
        print(f"  → Global bias sample         : {gb0[:3]}")

        print("\n[Step 6] Distributing for Evaluation...")
        self.broadcast({
            'type': 'request_metrics',
            'round': self.round_num,
            'global_weights': self.global_weights
        })

        metrics = []
        for i in range(self.num_clients):
            msg = self.receive_message(i)
            if msg and msg['type'] == 'metrics':
                metrics.append(msg['metrics'])
                print(f"  ✓ Bank {i}: Acc {msg['metrics']['accuracy']:.4f}")

        avg_acc = np.mean([m['accuracy'] for m in metrics])
        avg_rec = np.mean([m['recall'] for m in metrics])
        avg_auc = np.mean([m['auc'] for m in metrics])

        latest_metrics["accuracy"] = avg_acc
        latest_metrics["recall"] = avg_rec
        latest_metrics["auc"] = avg_auc
        last_aggregation = "Completed"

        print(f"\nROUND RESULT: Accuracy {avg_acc:.4f}, Recall {avg_rec:.4f}, AUC {avg_auc:.4f}")

        self.training_history.append({
            'round': self.round_num,
            'accuracy': avg_acc,
            'recall': avg_rec,
            'auc': avg_auc,
            'metrics': metrics,
            'active_clients': active_clients
        })

        if avg_rec > self.best_recall:
            self.best_recall = avg_rec
            with open(os.path.join(MODEL_DIR, "best_fedavg_model.json"), 'w') as f:
                json.dump(self.global_weights, f)
            print("  ★ Best Model Saved (by Recall)")

        return True

    def run(self, rounds=20):
        for _ in range(rounds):
            if not self.run_round():
                break

        with open(os.path.join(LOG_DIR, "fedavg_results.json"), 'w') as f:
          json.dump({'history': self.training_history}, f, indent=2)

    def close(self):
        for s in self.client_sockets.values():
            s.close()
        if self.server_socket:
            self.server_socket.close()


if __name__ == "__main__":
    server = FederatedServer()
    try:
        server.start_server()
        server.run(rounds=20)
    finally:
        server.close()
