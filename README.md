# Fraud Detection using Machine Learning vs Federated Learning

## Overview

This project explores **financial fraud detection** by comparing two approaches:

1. **Traditional Machine Learning (Centralized Learning)**
2. **Federated Learning (Privacy-Preserving Distributed Learning)**

The goal is to evaluate how **federated learning can detect fraud while preserving data privacy**, compared with traditional centralized machine learning models.

The project simulates multiple banks collaboratively training a model without sharing their raw transaction data.

---

## Project Objectives

* Detect fraudulent financial transactions using machine learning
* Compare centralized ML with federated learning approaches
* Evaluate performance differences between the models
* Demonstrate privacy-preserving collaborative learning

---

## Project Architecture

### Centralized Machine Learning

In the centralized approach:

* All bank transaction data is collected in one location
* A single model is trained on the combined dataset
* High accuracy but **data privacy risks**

### Federated Learning

In federated learning:

* Each bank trains a local model using its own data
* Only **model updates** are shared with a central server
* Raw data **never leaves the client**

This enables collaborative learning while maintaining **data privacy and security**.

---

## Project Structure

```
fl_main_project/
│
├── baseline/                 # Centralized ML implementation
├── dataset/                  # Transaction datasets
├── federated/                # Federated learning implementation
│
├── adv_federated/
│   ├── bank_client.py        # Client-side federated training
│   ├── bank_server.py        # Federated aggregation server
│
├── federated_evaluate.py     # Model evaluation script
├── server_dashboard.py       # Server-side monitoring
│
├── federated/
│   ├── best_fedavg_model.json
│   ├── fedavg_results.json
│
└── reports/                  # Evaluation reports
```

---

## Technologies Used

* Python
* Machine Learning
* Federated Learning
* NumPy
* Pandas
* Scikit-learn

---

## Federated Learning Workflow

1. Initialize a **global fraud detection model**
2. Distribute the model to multiple banks (clients)
3. Each bank trains the model locally on its transaction data
4. Clients send **model updates** to the central server
5. The server aggregates updates using **Federated Averaging (FedAvg)**
6. The updated global model is redistributed

---

## Model Evaluation

The models are evaluated using common fraud detection metrics such as:

* Accuracy
* Precision
* Recall
* F1-score
* RMSE (for prediction evaluation)

Results are stored in:

```
fedavg_results.json
fedavg_evaluation_report.json
```

---

## Key Advantages of Federated Learning

* Preserves **data privacy**
* Enables **collaborative model training**
* Reduces risk of **sensitive data exposure**
* Suitable for **financial institutions and healthcare systems**

---

## Future Improvements

* Implement **Secure Aggregation**
* Improve **model robustness against adversarial attacks**
* Introduce **differential privacy techniques**
* Expand the number of participating clients

---

## Author

Akhitha
M.Tech in AI and Data Science
