import socket
import json
import numpy as np
import os
from typing import Dict, List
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
    def __init__(self, host='localhost', port=5000, num_clients=5):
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


    def start_server(self):
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(self.num_clients)

        print(f"\n{'='*60}\nFEDERATED SERVER (True FedAvg)\n{'='*60}")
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

            msg = json.loads(
                msg_data.decode('utf-8').strip()
            )

            bank_id = msg['bank_id']

            self.client_sockets[bank_id] = client_socket

            print(f"✓ Bank {bank_id} connected")

            self.send_message(
                bank_id,
                {'type': 'joined'}
            )

        print(f"\n✓ All banks connected. Starting training...\n")
        global server_status, connected_banks
        server_status = "RUNNING"
        connected_banks = self.num_clients


    def send_message(self, client_id, message):
        try:
            msg = json.dumps(message, default=str)
            self.client_sockets[client_id].sendall(msg.encode('utf-8') + b'\n')
            return True
        except: return False

    def receive_message(self, client_id, timeout=None):
        try:
            if timeout: self.client_sockets[client_id].settimeout(timeout)
            data = b''
            while True:
                chunk = self.client_sockets[client_id].recv(65536 * 4)
                if not chunk: return None
                data += chunk
                if b'\n' in data: break
            return json.loads(data.decode('utf-8').strip())
        except: return None

    def broadcast(self, message):

        for bank_id in range(1, self.num_clients + 1):

            self.send_message(
                bank_id,
                message
            )
    def aggregate_weights(self, all_updates, data_sizes):
        """True FedAvg: Weighted Average of Neural Net Parameters"""
        print("\n[Aggregation] Averaging Weights...")
        
        total_data = sum(data_sizes)
        
        # Initialize zero weights based on first client's structure
        ref_coefs = all_updates[0]['coefs'] # List of arrays
        ref_intercepts = all_updates[0]['intercepts']
        
        avg_coefs = [np.zeros_like(np.array(c)) for c in ref_coefs]
        avg_intercepts = [np.zeros_like(np.array(i)) for i in ref_intercepts]
        
        # Weighted Sum
        for i, update in enumerate(all_updates):
            factor = data_sizes[i] / total_data
            
            for layer in range(len(avg_coefs)):
                avg_coefs[layer] += np.array(update['coefs'][layer]) * factor
                avg_intercepts[layer] += np.array(update['intercepts'][layer]) * factor
                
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

        # --------------------------------------------------
        # 1. Start Round (Send Global Weights)
        # --------------------------------------------------
        print("[Step 1] Broadcasting Global Model...")
        self.broadcast({
            'type': 'start_round',
            'round': self.round_num,
            'global_weights': self.global_weights  # None in Round 1
        })

        # --------------------------------------------------
        # 2. Collect Updates
        # --------------------------------------------------
        print("[Step 2] Collecting Local Updates...")
        updates = []
        sizes = []

        for bank_id in range(1, self.num_clients + 1):

            msg = self.receive_message(
                bank_id,
                timeout=300
            )
            if msg and msg['type'] == 'local_update':
                updates.append(msg['weights'])
                sizes.append(msg['data_size'])

                print(f"  ✓ Bank {bank_id} update received")
                print(f"    → Data size: {msg['data_size']}")

                # 🔍 EASY VISIBILITY OF WEIGHTS (Layer 1 sample)
                w0 = np.array(msg['weights']['coefs'][0])
                b0 = np.array(msg['weights']['intercepts'][0])

                print(f"    → Layer-1 weights shape: {w0.shape}")
                print(f"    → Layer-1 bias shape   : {b0.shape}")
                print(f"    → Weight sample       : {w0.flatten()[:3]}")
                print(f"    → Bias sample         : {b0[:3]}")

            else:
                print(f"  ✗ Bank {bank_id} failed")
                return False

        # --------------------------------------------------
        # 3. Aggregate (FedAvg)
        # --------------------------------------------------
        self.global_weights = self.aggregate_weights(updates, sizes)
        print("  ✓ New Global Model created")

        # 🔍 SHOW GLOBAL WEIGHTS AFTER FEDAVG
        gw0 = np.array(self.global_weights['coefs'][0])
        gb0 = np.array(self.global_weights['intercepts'][0])

        print("\n[Aggregation Result] Global Model Snapshot")
        print(f"  → Global Layer-1 weights shape: {gw0.shape}")
        print(f"  → Global Layer-1 bias shape   : {gb0.shape}")
        print(f"  → Global weight sample       : {gw0.flatten()[:3]}")
        print(f"  → Global bias sample         : {gb0[:3]}")

        # --------------------------------------------------
        # 4. Evaluation
        # --------------------------------------------------
        print("\n[Step 4] Distributing for Evaluation...")
        self.broadcast({
            'type': 'request_metrics',
            'round': self.round_num,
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
        # --------------------------------------------------
        # 5. Summary
        # --------------------------------------------------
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
            'metrics': metrics
        })
        os.makedirs(
            'models',
            exist_ok=True
        )
        # Save Best Model
        if avg_rec > self.best_recall:
            self.best_recall = avg_rec
            with open('models/best_fedavg_model.json', 'w') as f:
                json.dump(self.global_weights, f)
            print("  ★ Best Model Saved (by Recall)")

        return True



    def run(self, rounds=20):
        for _ in range(rounds):
            if not self.run_round(): break
        
        # Save History
        with open('fedavg_results.json', 'w') as f:
            json.dump({'history': self.training_history}, f, indent=2)
            
    def close(self):
        for s in self.client_sockets.values(): s.close()
        self.server_socket.close()

if __name__ == "__main__":
    server = FederatedServer()
    try:
        server.start_server()
        server.run(rounds=20)
    finally:
        server.close()
