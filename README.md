# 🛡️ Fraud Detection — Databricks Lakehouse Pipeline

> End-to-end real-time fraud detection system built on the **Databricks Lakehouse** architecture using a **Medallion (Bronze → Silver → Gold)** pipeline, **XGBoost** ML model with **SHAP explainability**, and a live **Databricks Dashboard** monitor.

![Pipeline](docs/architecture/pipeline_banner.png)

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Dataset](#dataset)
5. [Medallion Layers](#medallion-layers)
6. [ML Model](#ml-model)
7. [Dashboard & Genie Space](#dashboard--genie-space)
8. [Setup & Installation](#setup--installation)
9. [Running the Pipeline](#running-the-pipeline)
10. [Notebook Guide](#notebook-guide)
11. [Configuration](#configuration)
12. [Tools & Technologies](#tools--technologies)
13. [Pipeline / Workflow Documentation](#pipeline--workflow-documentation)
14. [Contributing](#contributing)

---

## Project Overview

This project implements a production-grade **fraud transaction detection system** on Databricks. Starting from raw synthetic transaction data, it processes records through a three-layer Medallion architecture, trains an XGBoost classifier, generates SHAP-based explanations, and surfaces results in a live Databricks Dashboard.

| Metric | Value |
|---|---|
| Total transactions | ~200,000 |
| Fraud rate (synthetic) | ~0.64% |
| Model precision | ~94% |
| Model F1 score | ~0.91 |
| Top fraud feature (SHAP) | `transaction_amount` |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                                │
│        CSV / Streaming Events / Synthetic Generator            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  BRONZE LAYER  (Raw Ingestion)                                  │
│  • Auto Loader / batch CSV ingest                               │
│  • Schema enforcement, nulls preserved                          │
│  • Delta table: fraud_detection.bronze.raw_transactions         │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  SILVER LAYER  (Cleaned & Feature-Engineered)                   │
│  • Deduplication, null handling, type casting                   │
│  • Feature engineering (velocity, geo, time features)           │
│  • Delta table: fraud_detection.silver.transactions_features    │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  GOLD LAYER  (Aggregated / Business-Ready)                      │
│  • Fraud summary by category, hour, geography                   │
│  • Delta tables: fraud_detection.gold.*                         │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  ML LAYER  (XGBoost + SHAP)                                     │
│  • Training, evaluation, MLflow tracking                        │
│  • SHAP explainability per prediction                           │
│  • Model registry: fraud_detection_xgboost                      │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  DASHBOARD  (Databricks Live Monitor)                           │
│  • KPI widgets, trend charts, alert table                       │
│  • Genie Space: natural-language query interface                │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
fraud-detection-databricks/
│
├── README.md                          ← You are here
├── .gitignore
├── requirements.txt                   ← Python dependencies
├── config/
│   ├── cluster_config.json            ← Databricks cluster spec
│   ├── pipeline_config.yaml           ← Pipeline parameters
│   └── catalog_config.yaml            ← Unity Catalog settings
│
├── notebooks/                         ← All Databricks notebooks (.py source format)
│   ├── 01_bronze/
│   │   ├── 01_generate_raw_dataset.py
│   │   └── 02_bronze_ingestion.py
│   ├── 02_silver/
│   │   ├── 01_silver_cleaning.py
│   │   └── 02_silver_feature_engineering.py
│   ├── 03_gold/
│   │   ├── 01_gold_aggregations.py
│   │   └── 02_gold_fraud_summary.py
│   ├── 04_ml/
│   │   ├── 01_model_training.py
│   │   ├── 02_model_evaluation.py
│   │   ├── 03_shap_explainability.py
│   │   └── 04_batch_inference.py
│   └── 05_dashboard/
│       └── 01_dashboard_queries.py
│
├── src/                               ← Reusable Python modules
│   ├── data_generation/
│   │   └── generate_fraud_dataset.py
│   ├── feature_engineering/
│   │   └── feature_transformers.py
│   ├── ml/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   └── shap_explainer.py
│   └── utils/
│       ├── delta_utils.py
│       └── catalog_utils.py
│
├── data/
│   └── sample/
│       └── sample_transactions.csv    ← 500-row sample for local testing
│
├── docs/
│   ├── architecture/
│   │   └── ARCHITECTURE.md
│   ├── setup/
│   │   └── SETUP.md
│   └── pipeline/
│       └── PIPELINE.md
│
├── tests/
│   ├── test_feature_engineering.py
│   └── test_model.py
│
└── .github/
    └── workflows/
        └── ci.yml                     ← GitHub Actions CI
```

---

## Dataset

### Schema — Raw Transactions (Bronze)

| Column | Type | Description |
|---|---|---|
| `transaction_id` | string | Unique transaction identifier |
| `user_id` | string | Customer identifier |
| `transaction_amount` | double | Transaction value (INR) |
| `transaction_type` | string | `card_not_present`, `wire`, `atm`, `pos` |
| `merchant_id` | string | Merchant identifier |
| `merchant_category` | string | MCC category code |
| `transaction_timestamp` | timestamp | UTC timestamp |
| `user_location_lat` | double | Latitude of transaction |
| `user_location_lon` | double | Longitude of transaction |
| `device_type` | string | `mobile`, `web`, `atm` |
| `ip_address` | string | Originating IP |
| `is_fraud` | int | Ground truth label (0/1) |

### Engineered Features (Silver)

| Feature | Description |
|---|---|
| `amount_zscore` | Z-score of amount per user (30-day rolling) |
| `txn_velocity_1h` | # transactions by user in last 1 hour |
| `txn_velocity_24h` | # transactions by user in last 24 hours |
| `geo_distance_km` | Km from user's last known location |
| `hour_of_day` | Hour extracted from timestamp |
| `is_weekend` | Weekend flag |
| `device_mismatch` | Device type differs from user's usual device |
| `high_risk_merchant` | Merchant in high-risk MCC list |

---

## Medallion Layers

### 🥉 Bronze — Raw Ingestion
- Ingests raw CSV / Auto Loader stream into Delta
- Preserves all nulls and raw values
- Adds `_ingestion_timestamp` and `_source_file` metadata columns
- Table: `fraud_detection.bronze.raw_transactions`

### 🥈 Silver — Cleaning & Features
- Deduplicates on `transaction_id`
- Casts and validates types
- Handles missing values (median imputation for amounts, mode for categoricals)
- Runs feature engineering transformations
- Table: `fraud_detection.silver.transactions_features`

### 🥇 Gold — Aggregations
- `fraud_detection.gold.fraud_by_category` — fraud counts/rates by transaction type
- `fraud_detection.gold.fraud_by_hour` — hourly trend aggregation
- `fraud_detection.gold.high_risk_users` — users with >2 fraud flags
- `fraud_detection.gold.merchant_risk_scores` — merchant-level risk profiling

---

## ML Model

| Component | Details |
|---|---|
| Algorithm | XGBoost (`xgboost==2.0.3`) |
| Training split | 80/20 stratified |
| Class imbalance | SMOTE oversampling on minority class |
| Tracking | MLflow (Databricks managed) |
| Registry | Unity Catalog Model Registry |
| Explainability | SHAP TreeExplainer |
| Inference | Batch (Delta Live Tables) + optional real-time (Model Serving) |

### Key Hyperparameters

```python
params = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 150,   # handles class imbalance
    "eval_metric": "aucpr",
    "use_label_encoder": False
}
```

---

## Dashboard & Genie Space

The live monitor dashboard (`Fraud Detection — Live Monitor`) consists of:

| Widget | Type | Query |
|---|---|---|
| Total Transactions | KPI | `SELECT COUNT(*) FROM gold.fraud_by_hour` |
| Fraud Detected | KPI | `SELECT SUM(fraud_count) FROM gold.fraud_by_hour` |
| Fraud Rate | KPI | Derived from above |
| 24h Trend | Line chart | Hourly agg from gold layer |
| Fraud by Category | Donut | `gold.fraud_by_category` |
| High-Risk Alerts | Table | Inference results where `fraud_score > 0.8` |

**Genie Space** is configured to allow natural-language queries over the Gold layer tables.

---

## Setup & Installation

See [`docs/setup/SETUP.md`](docs/setup/SETUP.md) for the full guide. Quick start below.

### Prerequisites

- Databricks workspace (AWS / Azure / GCP)
- Unity Catalog enabled
- Cluster: DBR 14.3 LTS ML (Python 3.10, Spark 3.5)
- Git integration configured in Databricks

### 1. Clone the repository

```bash
git clone https://github.com/<your-org>/fraud-detection-databricks.git
cd fraud-detection-databricks
```

### 2. Install Python dependencies (local dev)

```bash
pip install -r requirements.txt
```

### 3. Configure the catalog

Edit `config/catalog_config.yaml`:

```yaml
catalog: fraud_detection
schemas:
  bronze: bronze
  silver: silver
  gold: gold
  ml: ml_results
```

### 4. Import notebooks to Databricks

Use the Databricks CLI:

```bash
databricks workspace import_dir notebooks /Workspace/fraud-detection --overwrite
```

Or use **Databricks Git Folders** (Repos) to sync directly from this GitHub repo.

### 5. Create the Unity Catalog schemas

Run `notebooks/01_bronze/01_generate_raw_dataset.py` first — it creates all required schemas.

---

## Running the Pipeline

### Option A — Run notebooks manually (sequential)

```
01_bronze/01_generate_raw_dataset.py
01_bronze/02_bronze_ingestion.py
02_silver/01_silver_cleaning.py
02_silver/02_silver_feature_engineering.py
03_gold/01_gold_aggregations.py
03_gold/02_gold_fraud_summary.py
04_ml/01_model_training.py
04_ml/02_model_evaluation.py
04_ml/03_shap_explainability.py
04_ml/04_batch_inference.py
05_dashboard/01_dashboard_queries.py
```

### Option B — Databricks Workflow (recommended)

Import `config/pipeline_config.yaml` as a Databricks Workflow job. It defines all tasks, dependencies, and cluster settings automatically.

```bash
databricks jobs create --json @config/pipeline_config.yaml
```

### Option C — Delta Live Tables (streaming)

Bronze and Silver layers can be converted to a DLT pipeline. See [`docs/pipeline/PIPELINE.md`](docs/pipeline/PIPELINE.md).

---

## Notebook Guide

| Notebook | Layer | Purpose |
|---|---|---|
| `01_bronze/01_generate_raw_dataset.py` | Bronze | Generates 200k synthetic fraud transactions, writes raw CSV + Delta |
| `01_bronze/02_bronze_ingestion.py` | Bronze | Auto Loader ingestion into `bronze.raw_transactions` Delta table |
| `02_silver/01_silver_cleaning.py` | Silver | Deduplication, null handling, type casting |
| `02_silver/02_silver_feature_engineering.py` | Silver | Velocity, geo, time, device features |
| `03_gold/01_gold_aggregations.py` | Gold | Hourly, category, merchant aggregations |
| `03_gold/02_gold_fraud_summary.py` | Gold | High-risk user and merchant scoring |
| `04_ml/01_model_training.py` | ML | XGBoost training with MLflow tracking |
| `04_ml/02_model_evaluation.py` | ML | Precision, recall, F1, AUC-PR evaluation |
| `04_ml/03_shap_explainability.py` | ML | SHAP TreeExplainer, feature importance plots |
| `04_ml/04_batch_inference.py` | ML | Batch scoring of silver table, writes to `ml_results` |
| `05_dashboard/01_dashboard_queries.py` | Dashboard | SQL views powering live dashboard widgets |

---

## Configuration

### `config/pipeline_config.yaml`

```yaml
job_name: fraud_detection_pipeline
max_concurrent_runs: 1
tasks:
  - task_key: generate_data
    notebook_task:
      notebook_path: /notebooks/01_bronze/01_generate_raw_dataset
  - task_key: bronze_ingest
    depends_on: [generate_data]
    notebook_task:
      notebook_path: /notebooks/01_bronze/02_bronze_ingestion
  - task_key: silver_clean
    depends_on: [bronze_ingest]
    ...
```

### `config/cluster_config.json`

```json
{
  "cluster_name": "fraud-detection-cluster",
  "spark_version": "14.3.x-ml-scala2.12",
  "node_type_id": "Standard_DS3_v2",
  "num_workers": 2,
  "spark_conf": {
    "spark.databricks.delta.preview.enabled": "true"
  }
}
```

---

## Tools & Technologies

| Tool | Version | Purpose |
|---|---|---|
| Databricks Runtime | 14.3 LTS ML | Unified analytics platform |
| Apache Spark | 3.5 | Distributed data processing |
| Delta Lake | 3.x | ACID-compliant storage layer |
| XGBoost | 2.0.3 | Gradient boosted tree classifier |
| SHAP | 0.44 | Model explainability |
| MLflow | 2.x | Experiment tracking & model registry |
| Unity Catalog | — | Data governance & lineage |
| Databricks Genie | — | Natural-language BI interface |
| Python | 3.10 | Primary language |
| PySpark | 3.5 | Spark Python API |
| pandas | 2.x | Local data manipulation |
| scikit-learn | 1.4 | Preprocessing, metrics |
| imbalanced-learn | 0.12 | SMOTE for class imbalance |
| GitHub Actions | — | CI/CD |

---

## Pipeline / Workflow Documentation

See [`docs/pipeline/PIPELINE.md`](docs/pipeline/PIPELINE.md) for:
- Full DAG diagram
- Data lineage map
- SLA / refresh schedule
- Error handling and retry logic
- Monitoring and alerting setup

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Commit with conventional commits: `git commit -m "feat: add velocity feature"`
4. Push and open a Pull Request

---

## License

MIT License — see `LICENSE` for details.
