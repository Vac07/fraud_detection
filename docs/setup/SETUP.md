# Setup & Installation Guide

Complete instructions for deploying the Fraud Detection Databricks pipeline from scratch.

---

## Prerequisites

| Requirement | Version / Notes |
|---|---|
| Databricks workspace | AWS / Azure / GCP — Unity Catalog enabled |
| Databricks Runtime | 14.3 LTS ML (Python 3.10, Spark 3.5) |
| Python (local) | 3.10+ |
| Databricks CLI | v0.200+ |
| Git | 2.x |

---

## Step 1 — Clone the Repository

```bash
git clone https://github.com/<your-org>/fraud-detection-databricks.git
cd fraud-detection-databricks
```

---

## Step 2 — Local Python Environment (optional, for dev/testing)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Step 3 — Configure Databricks CLI

```bash
databricks configure --token
# Enter: Databricks workspace URL (e.g. https://adb-xxxx.azuredatabricks.net)
# Enter: Personal Access Token (Settings → Developer → Access Tokens)
```

Verify:
```bash
databricks workspace list /
```

---

## Step 4 — Enable Unity Catalog

In your Databricks workspace:
1. Go to **Admin Console → Unity Catalog**
2. Create a **Metastore** if not already present
3. Assign your workspace to the metastore

---

## Step 5 — Create Compute Cluster

Option A — via Databricks UI:
1. Go to **Compute → Create Cluster**
2. Runtime: `14.3 LTS ML`
3. Worker type: `Standard_DS3_v2` (or equivalent)
4. Workers: 2

Option B — via CLI using the config file:
```bash
databricks clusters create --json @config/cluster_config.json
```

---

## Step 6 — Create a Unity Catalog Volume (for raw data files)

```sql
-- Run in a Databricks notebook
CREATE CATALOG IF NOT EXISTS fraud_detection;
CREATE SCHEMA IF NOT EXISTS fraud_detection.bronze;
CREATE VOLUME IF NOT EXISTS fraud_detection.bronze.raw_data;
CREATE VOLUME IF NOT EXISTS fraud_detection.bronze.checkpoints;
```

---

## Step 7 — Import Notebooks via Git Folders (Repos)

**Recommended: Databricks Git Folders** (native GitHub sync)

1. In your workspace, go to **Workspace → Repos → Add Repo**
2. Enter your GitHub repo URL
3. Authenticate with GitHub OAuth or a Personal Access Token
4. Click **Create Repo**

The full `notebooks/` directory is now live-synced with GitHub.

**Alternative: CLI import**

```bash
databricks workspace import_dir notebooks /Workspace/fraud-detection --overwrite
```

---

## Step 8 — Install Library Dependencies on Cluster

Either:
- Add libraries in **Cluster → Libraries → Install New → PyPI**
- Or they are auto-installed per-notebook via `%pip install` (already in notebooks)

Libraries needed:
```
xgboost==2.0.3
shap==0.44.1
imbalanced-learn==0.12.3
```

---

## Step 9 — Run the Pipeline

### Manual (sequential notebook execution)

Open each notebook in order and click **Run All**:

```
01_bronze/01_generate_raw_dataset
01_bronze/02_bronze_ingestion
02_silver/01_silver_cleaning
02_silver/02_silver_feature_engineering
03_gold/01_gold_aggregations
03_gold/02_gold_fraud_summary
04_ml/01_model_training
04_ml/02_model_evaluation
04_ml/03_shap_explainability
04_ml/04_batch_inference
05_dashboard/01_dashboard_queries
```

### Automated Workflow (recommended)

```bash
databricks jobs create --json-file config/pipeline_config.yaml
databricks jobs run-now --job-id <returned-job-id>
```

---

## Step 10 — Build the Dashboard

1. In Databricks, go to **Dashboards → New Dashboard**
2. Name it `Fraud Detection — Live Monitor`
3. Add widgets using the SQL views created in `05_dashboard/01_dashboard_queries`:
   - KPI widget → `SELECT * FROM gold.vw_kpi_summary`
   - Line chart  → `SELECT * FROM gold.vw_24h_trend`
   - Donut chart → `SELECT * FROM gold.vw_fraud_by_category`
   - Table       → `SELECT * FROM gold.vw_high_risk_alerts LIMIT 100`

---

## Step 11 — Set Up Genie Space (optional)

1. Go to **Genie → New Genie Space**
2. Add data sources: all `fraud_detection.gold.*` views
3. Add context: paste in the project description from README
4. Users can now query fraud data in plain English

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `CATALOG_NOT_FOUND` | Run `CREATE CATALOG IF NOT EXISTS fraud_detection` in a notebook |
| `Volume path not found` | Create the volume in Step 6 before running Bronze notebooks |
| `ModuleNotFoundError: shap` | Install on cluster: Cluster → Libraries → PyPI → `shap==0.44.1` |
| Auto Loader checkpoint error | Delete checkpoint path: `dbutils.fs.rm("/Volumes/.../checkpoints/", True)` |
| MLflow `RESOURCE_ALREADY_EXISTS` | Model already registered — this is safe to ignore |

---

## Environment Variables (optional)

You can parameterise catalog/schema names via Databricks Job Parameters:

```bash
databricks jobs run-now --job-id <id> \
  --notebook-params '{"catalog": "fraud_detection_dev", "env": "dev"}'
```
