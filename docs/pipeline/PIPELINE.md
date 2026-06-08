# Pipeline & Workflow Documentation

Architecture, data lineage, DAG, scheduling, error handling, and monitoring for the Fraud Detection pipeline.

---

## Pipeline DAG

```
generate_raw_data
       │
       ▼
bronze_ingestion
       │
       ▼
silver_cleaning
       │
       ▼
silver_features
  ┌────┴────────────────┐─────────────────┐
  ▼                     ▼                 ▼
gold_aggregations  gold_fraud_summary  ml_training
  │                     │            ┌────┴────────────┐
  │                     │            ▼                 ▼
  │                     │     ml_evaluation     shap_explainability
  │                     │            │                 │
  └─────────────────────┴────────────┼─────────────────┘
                                     ▼
                               batch_inference
                                     │
                                     ▼
                               dashboard_views
```

**Parallelism**: `gold_aggregations`, `gold_fraud_summary`, `ml_training` all run concurrently after `silver_features`. Within ML, `ml_evaluation`, `shap_explainability`, and `batch_inference` run concurrently after training.

---

## Data Flow & Lineage

```
Raw CSV / Synthetic Generator
    │
    ├─► bronze.raw_transactions          (Auto Loader Delta, ~200k rows)
    │
    ├─► silver.transactions_clean        (deduped, nulls handled, types fixed)
    │
    ├─► silver.transactions_features     (16 engineered features + original cols)
    │
    ├─► gold.fraud_by_category           (aggregation by txn type)
    ├─► gold.fraud_by_hour               (hourly trend)
    ├─► gold.fraud_by_merchant_category  (merchant-level fraud rates)
    ├─► gold.daily_summary               (KPI feed per day)
    ├─► gold.high_risk_users             (users with ≥2 fraud flags)
    ├─► gold.merchant_risk_scores        (merchant risk tier + score)
    │
    ├─► ml_results.fraud_predictions     (fraud_score, risk_tier per transaction)
    ├─► ml_results.shap_values           (SHAP feature contributions per transaction)
    │
    └─► gold.vw_*                        (SQL views feeding dashboard widgets)
```

---

## Refresh Schedule

| Layer | Schedule | Trigger |
|---|---|---|
| Bronze | Daily 02:00 IST | Workflow cron |
| Silver | Daily after Bronze | Task dependency |
| Gold | Daily after Silver | Task dependency |
| ML Training | Weekly (Monday 03:00 IST) | Separate workflow |
| ML Inference | Daily after Gold | Task dependency |
| Dashboard views | Daily after Inference | Task dependency |

---

## SLAs

| Task | Expected Duration | Alert Threshold |
|---|---|---|
| generate_raw_data | 5 min | 10 min |
| bronze_ingestion | 3 min | 8 min |
| silver_cleaning | 8 min | 20 min |
| silver_features | 15 min | 40 min |
| gold_aggregations | 5 min | 12 min |
| ml_training | 20 min | 60 min |
| batch_inference | 15 min | 45 min |
| dashboard_views | 2 min | 5 min |
| **End-to-end total** | **~60 min** | **120 min** |

---

## Error Handling & Retries

All tasks in `pipeline_config.yaml` are configured with:

```yaml
max_retries: 2
min_retry_interval_millis: 60000   # 1 minute between retries
retry_on_timeout: true
timeout_seconds: 7200              # task-specific (see config)
```

Notebook-level error handling pattern used throughout:

```python
try:
    # main operation
    df.write.format("delta").saveAsTable(output_table)
except Exception as e:
    print(f"❌ Failed: {e}")
    raise   # re-raise so Databricks marks task as failed
```

---

## Monitoring & Alerting

### Job-level alerts (configure in Databricks Workflows UI)

- On failure → email to `data-eng@yourorg.com`
- On timeout → PagerDuty / Slack webhook

### Data quality checks (add to each notebook)

```python
# Example: assert no empty output
assert df_out.count() > 0, "Output table is empty — aborting"

# Example: fraud rate sanity check
fraud_rate = df.filter(col("is_fraud")==1).count() / df.count()
assert 0.001 < fraud_rate < 0.10, f"Unexpected fraud rate: {fraud_rate}"
```

### MLflow model drift detection

After each batch inference run, compare:
- Current PR-AUC vs baseline (alert if drops >5%)
- Fraud rate vs rolling 7-day average (alert if deviates >2 std devs)

---

## Delta Lake Maintenance

Run weekly to keep tables performant:

```sql
-- Compact small files
OPTIMIZE fraud_detection.silver.transactions_features ZORDER BY (user_id, transaction_timestamp);
OPTIMIZE fraud_detection.ml_results.fraud_predictions ZORDER BY (fraud_score);

-- Remove old versions (keep 7 days of history)
VACUUM fraud_detection.bronze.raw_transactions RETAIN 168 HOURS;
VACUUM fraud_detection.silver.transactions_features RETAIN 168 HOURS;
```

---

## Incremental Processing (future enhancement)

The pipeline currently runs in **full-refresh** mode (overwrite). To switch to incremental:

1. Bronze: already incremental via Auto Loader checkpointing
2. Silver: use `MERGE INTO` on `transaction_id` for upserts
3. Gold: use `MERGE INTO` on partition keys (`txn_date`, `transaction_type`)
4. ML Inference: filter `WHERE scored_at IS NULL` or use a watermark timestamp

---

## Delta Live Tables (DLT) — Optional Upgrade

Bronze and Silver layers can be converted to a DLT pipeline for fully managed streaming:

```python
import dlt
from pyspark.sql.functions import *

@dlt.table(name="raw_transactions", comment="Bronze — raw ingestion")
def raw_transactions():
    return (spark.readStream.format("cloudFiles")
                  .option("cloudFiles.format", "csv")
                  .load("/Volumes/fraud_detection/bronze/raw_data/"))

@dlt.table(name="transactions_clean", comment="Silver — cleaned")
@dlt.expect_or_drop("valid_amount", "transaction_amount > 0")
@dlt.expect_or_drop("non_null_user", "user_id IS NOT NULL")
def transactions_clean():
    return dlt.read_stream("raw_transactions").dropDuplicates(["transaction_id"])
```

DLT provides automatic data quality enforcement, lineage tracking, and managed retries.
