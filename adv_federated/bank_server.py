import socket
import json
import os
import numpy as np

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
    def __init__(self, host='localhost', port=5000, num_clients=5):
        self.host = host
        self.port = port
        self.num_clients = num_clients

        self.server_socket = None
        self.client_sockets = {}
        self.recv_buffers = {}

        self.round_num = 0
        self.global_weights = None
        self.training_history = []

        self.best_accuracy = 0.0
        self.best_recall = 0.0
        self.best_auc = 0.0
        self.rounds_since_improvement = 0

        self.round_public_keys = {}

    # ========================================================
    # SERVER STARTUP
    # ========================================================

    def start_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_clients)

        print(f"\n{'=' * 60}\nFEDERATED SERVER (DH SecureAgg)\n{'=' * 60}")
        print(f"Waiting for {self.num_clients} banks...")

        for _ in range(self.num_clients):
            client_socket, _ = self.server_socket.accept()

            bank_id = None
            buffer = b""

            while b"\n" not in buffer:
                chunk = client_socket.recv(65536)
                if not chunk:
                    break
                buffer += chunk

            if b"\n" not in buffer:
                client_socket.close()
                continue

            line, remainder = buffer.split(b"\n", 1)
            msg = json.loads(line.decode("utf-8", errors="ignore").strip())

            bank_id = msg["bank_id"]
            self.client_sockets[bank_id] = client_socket
            self.recv_buffers[bank_id] = remainder

            print(f"✓ Bank {bank_id} connected")
            self.send_message(bank_id, {"type": "joined"})

        print("\n✓ All banks connected. Starting training...\n")

        global server_status, connected_banks
        server_status = "RUNNING"
        connected_banks = len(self.client_sockets)

    # ========================================================
    # SOCKET HELPERS
    # ========================================================

    def send_message(self, client_id, message):
        try:
            payload = json.dumps(message, default=str).encode("utf-8") + b"\n"
            self.client_sockets[client_id].sendall(payload)
            return True
        except Exception as e:
            print(f"✗ Send failed to Bank {client_id}: {e}")
            return False

    def receive_message(self, client_id, timeout=None):
        try:
            sock = self.client_sockets[client_id]
            sock.settimeout(timeout)

            if client_id not in self.recv_buffers:
                self.recv_buffers[client_id] = b""

            while b"\n" not in self.recv_buffers[client_id]:
                chunk = sock.recv(65536)
                if not chunk:
                    return None
                self.recv_buffers[client_id] += chunk

            line, self.recv_buffers[client_id] = self.recv_buffers[client_id].split(b"\n", 1)
            return json.loads(line.decode("utf-8", errors="ignore").strip())

        except Exception as e:
            print(f"✗ Receive failed from Bank {client_id}: {e}")
            return None
        finally:
            try:
                self.client_sockets[client_id].settimeout(None)
            except Exception:
                pass

    def broadcast(self, message):
        for bank_id in sorted(self.client_sockets.keys()):
            self.send_message(bank_id, message)

    def broadcast_stop(self):
        for bank_id in sorted(self.client_sockets.keys()):
            try:
                self.send_message(bank_id, {"type": "stop"})
            except Exception:
                pass

    # ========================================================
    # WEIGHT HELPERS
    # ========================================================

    def deserialize_weights(self, weights):
        return {
            "coefs": [np.array(w, dtype=np.float64) for w in weights["coefs"]],
            "intercepts": [np.array(b, dtype=np.float64) for b in weights["intercepts"]]
        }

    def serialize_weights(self, weights):
        return {
            "coefs": [w.tolist() for w in weights["coefs"]],
            "intercepts": [b.tolist() for b in weights["intercepts"]]
        }

    def zeros_like_weights(self, ref):
        return {
            "coefs": [np.zeros_like(w) for w in ref["coefs"]],
            "intercepts": [np.zeros_like(b) for b in ref["intercepts"]]
        }

    def add_weights(self, a, b):
        return {
            "coefs": [a["coefs"][i] + b["coefs"][i] for i in range(len(a["coefs"]))],
            "intercepts": [a["intercepts"][i] + b["intercepts"][i] for i in range(len(a["intercepts"]))]
        }

    def subtract_weights(self, a, b):
        return {
            "coefs": [a["coefs"][i] - b["coefs"][i] for i in range(len(a["coefs"]))],
            "intercepts": [a["intercepts"][i] - b["intercepts"][i] for i in range(len(a["intercepts"]))]
        }

    # ========================================================
    # AGGREGATION
    # ========================================================

    def aggregate_masked_updates(self, all_updates, data_sizes):
        total_data = sum(data_sizes)
        ref = self.deserialize_weights(all_updates[0])
        agg = self.zeros_like_weights(ref)

        for i, upd in enumerate(all_updates):
            factor = data_sizes[i] / total_data
            upd_np = self.deserialize_weights(upd)

            for layer in range(len(agg["coefs"])):
                agg["coefs"][layer] += upd_np["coefs"][layer] * factor
                agg["intercepts"][layer] += upd_np["intercepts"][layer] * factor

        return agg

    def aggregate_masks(self, all_masks, data_sizes):
        total_data = sum(data_sizes)
        ref = self.deserialize_weights(all_masks[0])
        agg = self.zeros_like_weights(ref)

        for i, m in enumerate(all_masks):
            factor = data_sizes[i] / total_data
            mask_np = self.deserialize_weights(m)

            for layer in range(len(agg["coefs"])):
                agg["coefs"][layer] += mask_np["coefs"][layer] * factor
                agg["intercepts"][layer] += mask_np["intercepts"][layer] * factor

        return agg

    # ========================================================
    # ROUND
    # ========================================================

    def run_round(self):
        global current_round, last_aggregation, latest_metrics

        self.round_num += 1
        print(f"\n{'=' * 60}\nROUND {self.round_num}\n{'=' * 60}")

        current_round = self.round_num
        last_aggregation = "In progress"
        self.round_public_keys = {}

        print("[Step 1] Broadcasting Global Model...")
        self.broadcast({
            "type": "start_round",
            "round": self.round_num,
            "global_weights": self.global_weights
        })

        print("[Step 2] Collecting DH Public Keys...")
        for bank_id in sorted(self.client_sockets.keys()):
            msg = self.receive_message(bank_id, timeout=600)

            if msg and msg.get("type") == "dh_public_key":
                self.round_public_keys[bank_id] = int(msg["public_key"])
                print(f"✓ Bank {bank_id} public key received")
            else:
                print(f"✗ Bank {bank_id} failed to send public key")
                return False

        print("[Step 3] Broadcasting Peer Public Keys...")
        self.broadcast({
            "type": "peer_public_keys",
            "round": self.round_num,
            "public_keys": {str(k): int(v) for k, v in self.round_public_keys.items()}
        })

        print("[Step 4] Collecting Masked Updates...")
        masked_updates = []
        sizes = []

        for bank_id in sorted(self.client_sockets.keys()):
            msg = self.receive_message(bank_id, timeout=600)

            if msg and msg.get("type") == "masked_update":
                masked_updates.append(msg["masked_delta"])
                sizes.append(msg["data_size"])
                print(f"✓ Bank {bank_id} masked update received")
            else:
                print(f"✗ Bank {bank_id} failed during masked upload")
                return False

        # Masks cancel automatically — no unmask phase needed
        true_delta = self.aggregate_masked_updates(masked_updates, sizes)

        if self.global_weights is None:
            self.global_weights = self.serialize_weights(true_delta)
        else:
            global_np = self.deserialize_weights(self.global_weights)
            updated = self.add_weights(global_np, true_delta)
            self.global_weights = self.serialize_weights(updated)

        print("✓ New Global Model created")

        print("[Step 5] Distributing for Evaluation...")
        self.broadcast({
            "type": "request_metrics",
            "round": self.round_num,
            "global_weights": self.global_weights
        })

        metrics = []
        for bank_id in sorted(self.client_sockets.keys()):
            msg = self.receive_message(bank_id, timeout=600)
            if msg and msg.get("type") == "metrics":
                metrics.append(msg["metrics"])
                print(f"✓ Bank {bank_id}: Acc {msg['metrics']['accuracy']:.4f}")
            else:
                print(f"✗ Bank {bank_id} failed during metrics phase")
                return False

        avg_acc = np.mean([m["accuracy"] for m in metrics])
        avg_prec = np.mean([m["precision"] for m in metrics])
        avg_rec = np.mean([m["recall"] for m in metrics])
        avg_f1 = np.mean([m["f1"] for m in metrics])
        avg_auc = np.mean([m["auc"] for m in metrics])

        latest_metrics["accuracy"] = avg_acc
        latest_metrics["recall"] = avg_rec
        latest_metrics["auc"] = avg_auc
        last_aggregation = "Completed"

        print(
            f"\nROUND RESULT: "
            f"Accuracy {avg_acc:.4f}, "
            f"Precision {avg_prec:.4f}, "
            f"Recall {avg_rec:.4f}, "
            f"F1 {avg_f1:.4f}, "
            f"AUC {avg_auc:.4f}"
        )

        self.training_history.append({
            "round": self.round_num,
            "accuracy": avg_acc,
            "precision": avg_prec,
            "recall": avg_rec,
            "f1": avg_f1,
            "auc": avg_auc,
            "metrics": metrics
        })

        os.makedirs("models", exist_ok=True)

        improved = avg_rec >= 0.78 and avg_auc > self.best_auc + 1e-4

        if improved:
            self.best_auc = avg_auc
            self.best_recall = avg_rec
            self.rounds_since_improvement = 0

            with open("models/best_dh_secureagg_model.json", "w") as f:
                json.dump(self.global_weights, f)

            print(f"★ Best DH SecureAgg Model Saved (AUC={avg_auc:.4f}, Recall={avg_rec:.4f})")
        else:
            self.rounds_since_improvement += 1
            print(f"No AUC improvement ({self.rounds_since_improvement} rounds since best = {self.best_auc:.4f})")

        return True

    # ========================================================
    # MAIN LOOP
    # ========================================================

    def run(self, rounds=80, patience=10):
        try:
            for _ in range(rounds):
                ok = self.run_round()
                if not ok:
                    print("Stopping due to round failure.")
                    break

                if self.rounds_since_improvement >= patience:
                    print("\n" + "=" * 60)
                    print(f"EARLY STOPPING: No AUC improvement for {patience} rounds.")
                    print(f"Best AUC achieved: {self.best_auc:.4f}")
                    print("=" * 60)
                    break
        finally:
            self.broadcast_stop()

        with open("dh_secureagg_results.json", "w") as f:
            json.dump({"history": self.training_history}, f, indent=2)

        print("\n✓ Training history saved to dh_secureagg_results.json")
        print("✓ Best model saved to models/best_dh_secureagg_model.json")

    def close(self):
        for s in self.client_sockets.values():
            try:
                s.close()
            except Exception:
                pass
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass


if __name__ == "__main__":
    server = FederatedServer()
    try:
        server.start_server()
        server.run(rounds=80, patience=10)
    finally:
        server.close()
        