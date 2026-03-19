# 🛡️ Federated vs Centralized Fraud Detection System

This project implements and compares:

* 🧪 **Centralized (Baseline) Machine Learning Model**
* 🤝 **Federated Learning Model (FedAvg)**

The goal is to evaluate whether **federated learning can achieve comparable performance while preserving data privacy**.

---

## 🚀 Overview

Fraud detection systems require large-scale data, often distributed across multiple institutions (e.g., banks). Sharing raw data is not feasible due to privacy constraints.

This project simulates a real-world setup where:

* Each client (bank) trains locally
* A central server aggregates models using **FedAvg**
* A baseline model is trained on centralized data for comparison

---

## ✨ Key Features

* 🔗 Federated Learning (Client-Server architecture)
* 🧠 Neural Network (MLPClassifier)
* 🏦 Multi-client simulation (bank clients)
* 📊 Baseline centralized ML model
* ⚖️ Performance comparison (Baseline vs Federated)
* 📈 Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC
* 📉 Confusion Matrix & fraud detection insights
* 📄 Report generation (JSON + TXT)
* 📊 Server dashboard for monitoring

---

## 📁 Project Structure

```bash id="yd3l7v"
fl_main_project/
│
├── baseline/                        # Centralized ML model
│   ├── centralized_train.py
│   ├── centralized_evaluate.py
│   ├── models/
│   ├── logs/
│   └── reports/
│
├── federated/                      # Federated Learning system
│   ├── bank_client.py
│   ├── bank_server.py
│   ├── federated_evaluate.py
│   ├── server_dashboard.py
│   ├── best_fedavg_model.json
│   ├── fedavg_production_scaler.pkl
│   ├── fedavg_results.json
│   └── logs/
│       └── test/
│
├── dataset/
│   └── federated_clients/
│       ├── Client_1/test.csv
│       ├── Client_2/test.csv
│       ├── Client_3/test.csv
│       ├── Client_4/test.csv
│       └── Client_5/test.csv
│
├── align_features.py
├── check_features.py
├── create_variant_dataset.py
└── .gitignore
```

---

## ⚙️ System Architecture

### 🧪 Baseline (Centralized Model)

* Trained on combined dataset
* Traditional ML approach
* No privacy preservation

### 🤝 Federated Learning (FedAvg)

* Each client trains locally
* Only model weights are shared
* Server aggregates models

---

## 🔄 Workflow

1. Prepare dataset and distribute to clients
2. Train baseline model (centralized)
3. Train federated clients locally
4. Aggregate models using FedAvg
5. Merge test datasets
6. Evaluate global model
7. Compare results

---

## ▶️ Usage

### 🔹 Run Baseline Model

```bash id="6c4mec"
python baseline/centralized_train.py
python baseline/centralized_evaluate.py
```

---

### 🔹 Run Federated Training

```bash id="wz9p0p"
python federated/bank_server.py
```

(In separate terminals, run clients)

```bash id="q8u7j2"
python federated/bank_client.py
```

---

### 🔹 Evaluate Federated Model

```bash id="m5w2gs"
python federated/federated_evaluate.py
```

---

## 📊 Sample Federated Results

```json id="b7f8bq"
{
    "accuracy": 0.7466,
    "precision": 0.0391,
    "recall": 0.7888,
    "f1_score": 0.0746,
    "auc_roc": 0.8487
}
```

---

## 📊 Baseline vs Federated (Comparison)

| Metric    | Baseline Model | Federated Model |
| --------- | -------------- | --------------- |
| Accuracy  | —              | 0.7466          |
| Precision | —              | 0.0391          |
| Recall    | —              | 0.7888          |
| F1-score  | —              | 0.0746          |
| ROC-AUC   | —              | 0.8487          |

👉 Baseline results will be added after evaluation.

---

## 🔍 Key Insights

* ✅ Federated model achieves **high recall (~78%)**
* ⚠️ Precision is low due to class imbalance
* 🎯 Suitable for fraud detection where missing fraud is costly
* 🔐 Federated learning ensures **data privacy across clients**

---

## 🚧 Project Status

### ✅ Completed

* Federated Learning pipeline (client-server)
* Global model aggregation (FedAvg)
* Evaluation on merged dataset
* Logging & report system

### 🔄 In Progress

* Baseline model evaluation
* Performance comparison

### 🔮 Planned

* Improve precision (SMOTE / class weights)
* Hyperparameter tuning
* Model optimization
* Deployment as API

---

## 🧠 Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* Federated Learning (FedAvg)

---

## 👩‍💻 Author

**Akhitha**



