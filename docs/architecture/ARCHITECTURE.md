# Architecture Documentation

Detailed technical architecture of the Fraud Detection Lakehouse system.

---

## Platform: Databricks Lakehouse

The project uses the **Lakehouse** pattern — combining the scalability of a data lake with the reliability and performance of a data warehouse, all on top of **Delta Lake**.

### Why Databricks?

- Unified platform for data engineering, ML, and BI
- Delta Lake provides ACID transactions and time travel on object storage
- MLflow is natively integrated for experiment tracking and model registry
- Unity Catalog provides centralised governance and lineage
- Genie Space enables natural-language querying for non-technical users

---

## Medallion Architecture

### Bronze — Raw Zone

Purpose: land data exactly as received, with no transformation.

- Source: synthetic CSV generator (or real-time event stream via Kafka/Event Hubs)
- Ingestion: **Auto Loader** (`cloudFiles`) for incremental, schema-evolving ingestion
- Storage: Delta Lake on ADLS Gen2 / S3
- Schema: all source columns + metadata columns (`_ingestion_timestamp`, `_source_file`)
- Retention: 90 days of raw data

### Silver — Curated Zone

Purpose: clean, validated, feature-rich records ready for analytics and ML.

Stage 1 — Cleaning (`01_silver_cleaning.py`):
- Deduplication via `ROW_NUMBER()` window on `transaction_id`
- Null imputation: median for numeric, mode for categorical
- Business rule validation (valid transaction types, amount ranges)
- Type normalisation and standardisation

Stage 2 — Feature Engineering (`02_silver_feature_engineering.py`):
- **Time features**: `hour_of_day`, `day_of_week`, `is_weekend`, `is_night`
- **Velocity features**: `txn_velocity_1h`, `txn_velocity_24h` — rolling window counts per user
- **Amount features**: `amount_zscore` — rolling 30-day z-score per user
- **Geo features**: `geo_distance_km` — Haversine distance from user's previous transaction
- **Risk flags**: `high_risk_merchant`, `device_mismatch`

### Gold — Consumption Zone

Purpose: pre-aggregated, business-ready tables optimised for dashboards and reporting.

| Table | Granularity | Primary consumer |
|---|---|---|
| `fraud_by_category` | Per transaction type | Dashboard donut chart |
| `fraud_by_hour` | Per hour of day | Dashboard trend chart |
| `fraud_by_merchant_category` | Per MCC | Analyst queries |
| `daily_summary` | Per day | KPI widgets |
| `high_risk_users` | Per user | Fraud ops team |
| `merchant_risk_scores` | Per merchant | Fraud ops team |

---

## ML Architecture

### Model: XGBoost Classifier

XGBoost was selected over alternatives (LightGBM, Random Forest, Logistic Regression) because:
- Strong performance on tabular data with mixed feature types
- Native handling of missing values
- Fast `hist` tree method scales to 200k rows on a small cluster
- TreeExplainer for exact SHAP values (vs approximate for neural nets)

### Class Imbalance Strategy

Fraud rate is ~0.64%, creating a severe class imbalance. Two strategies are combined:

1. **SMOTE** (Synthetic Minority Over-sampling Technique): oversample fraud cases in the training set to 50/50 balance
2. `scale_pos_weight` parameter set to 1 post-SMOTE (would be ~156 without SMOTE)

### Feature Importance (SHAP)

Top features ranked by mean absolute SHAP value:

1. `transaction_amount` — high amounts strongly predict fraud
2. `geo_distance_km` — large geo jumps indicate account takeover
3. `txn_velocity_1h` — rapid successive transactions
4. `high_risk_merchant` — gambling/crypto merchants
5. `amount_zscore` — unusual amounts relative to user history
6. `is_night` — transactions at unusual hours
7. `device_mismatch` — new/unfamiliar device used

### MLflow Tracking

Every training run logs:
- Hyperparameters
- Metrics (precision, recall, F1, ROC-AUC, PR-AUC)
- Model artifact (registered in Unity Catalog Model Registry)
- SHAP summary plots
- Feature importance JSON

---

## Security & Governance

- **Unity Catalog**: all tables, schemas, and models governed centrally
- **Row-level security**: can be applied via column masking policies on `user_id` / `ip_address` for PII
- **Column masking**: `ip_address` masked for non-admin roles
- **Audit logs**: all access logged via Databricks audit log delivery
- **Model access control**: only `fraud_ops` group can promote models to `Production` stage

---

## Scalability

The current design on a 2-worker cluster handles 200k transactions/day. Scaling path:

| Volume | Configuration |
|---|---|
| 200k txns/day (current) | 2 × Standard_DS3_v2 |
| 2M txns/day | 4 × Standard_DS4_v2 + Auto Scaling |
| 20M txns/day | Delta Live Tables + Photon runtime |
| Real-time (<1s latency) | Kafka → DLT streaming + Model Serving endpoint |
